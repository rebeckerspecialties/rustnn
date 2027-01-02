/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Finds the expert layers of a mixture-of-experts model in a graph and rewrites each into the
//! form that suits a device.
//!
//! Such a layer computes, for every token `t`, a sum over the `k` experts that `topK` chose:
//!
//! ```text
//! y[t] = sum_j mixing[t, j] * expert(x[t], weights[ids[t, j]])
//! ```
//!
//! WebNN has no operation for it, so a graph spells out one way to compute it, and which one is
//! fast depends on the device ([`Form`]). [`find`] does not look for a fixed sequence of
//! operations. It follows the values that depend on both a token and an expert from the `topK` to
//! the sum and records what computes them, so the body of the expert, the router and the origin of
//! the mixing weights are free. A shared expert is a term outside the sum and stays as it is.
//!
//! The rewrite relies on these properties, and [`find`] leaves a graph alone that lacks one:
//!
//! - the ids come from `topK` over all experts, so they are in range and a token has no expert twice;
//! - every operation of the body works on each token and expert by itself: a product with the
//!   expert's own matrix, or an elementwise function of such values and of scalar constants;
//! - the results are multiplied by one weight per token and chosen expert and summed over those;
//! - nothing outside the layer reads a value from inside it, and all shapes are static.

use std::collections::{HashMap, HashSet};

use crate::graph::{
    ConstantData, DataType, Dimension, GraphInfo, Operand, OperandDescriptor, OperandKind,
};
use crate::operator_options::{
    MLConv2dOptions, MLDimension, MLGatherOptions, MLReduceOptions, MLScatterOptions,
    MLTransposeOptions,
};
use crate::operators::Operation;

/// A way to compute an expert layer. All of them return the same values up to rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// `gather` the matrices of the chosen experts for every token, then multiply. Reads
    /// `tokens * k` experts.
    Chosen,
    /// Multiply every token by every expert, then `gatherElements` the chosen results. Reads each
    /// expert once.
    All,
    /// Every expert for every token as convolutions with the experts side by side in the channels,
    /// then a sum over all experts with weight 0 for those not chosen.
    Convolutions {
        /// The largest filter in bytes, as stored. At least one expert goes into a filter.
        largest_filter: usize,
        /// The largest number of channels.
        most_channels: usize,
    },
}

/// The matrices of all experts: `[experts, inputs, outputs]`, or `[experts, outputs, inputs]`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Stack {
    /// A constant, or the `dequantizeLinear` of constants.
    operand: u32,
    inputs_first: bool,
    inputs: usize,
    outputs: usize,
}

impl Stack {
    /// The two dimensions after the experts.
    fn shape(&self) -> [usize; 2] {
        if self.inputs_first {
            [self.inputs, self.outputs]
        } else {
            [self.outputs, self.inputs]
        }
    }
}

/// An operand of a [`Step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    /// One row per token, the same for every expert: an operand with `tokens * size` elements.
    Rows(u32),
    /// The result of an earlier step.
    Step(usize),
    /// A constant with one element.
    Scalar(u32),
}

/// One operation of the expert, for one token and one expert.
#[derive(Clone, Debug)]
enum Step {
    Product {
        input: Input,
        stack: usize,
    },
    Elementwise {
        operation: Box<Operation>,
        inputs: Vec<Input>,
    },
}

/// An expert layer found in a graph.
#[derive(Clone, Debug)]
pub(crate) struct ExpertLayer {
    pub(crate) tokens: usize,
    pub(crate) experts: usize,
    /// Experts per token.
    pub(crate) k: usize,
    pub(crate) data_type: DataType,
    /// How the graph computes it: [`Form::Chosen`] or [`Form::All`].
    pub(crate) written: Form,
    ids: u32,
    mixing: u32,
    stacks: Vec<Stack>,
    /// In order of execution, with the size of each result. The last one is the expert's output.
    steps: Vec<(Step, usize)>,
    /// The operation that computes the sum, and the last one of the layer.
    sum: usize,
}

/// Rewrites every expert layer of `graph` for which `choose` returns another form than the written
/// one, and returns how many it rewrote. A layer whose matrices do not fit the form stays as it is.
pub(crate) fn rewrite(graph: &mut GraphInfo, choose: impl Fn(&ExpertLayer) -> Form) -> usize {
    let layers = find(graph);
    let chosen: Vec<(ExpertLayer, Form)> = layers
        .into_iter()
        .filter_map(|layer| {
            let form = choose(&layer);
            let possible = match form {
                Form::Convolutions { .. } => layer.fits_convolutions(graph),
                _ => layer.inputs_first().is_some(),
            };
            (possible && form != layer.written).then_some((layer, form))
        })
        .collect();
    if chosen.is_empty() {
        return 0;
    }
    let count = chosen.len();
    let mut live = Live::new(graph);
    let mut replacements = HashMap::new();
    for (layer, form) in chosen {
        log::debug!(
            "expert layer: {} of {} experts for {} tokens, {:?} -> {form:?}",
            layer.k,
            layer.experts,
            layer.tokens,
            layer.written
        );
        let operations = Emitter::new(graph, &layer).emit(form);
        live.add(graph, &operations);
        live.remove(graph, layer.sum);
        replacements.insert(layer.sum, operations);
    }
    graph.operations = std::mem::take(&mut graph.operations)
        .into_iter()
        .enumerate()
        .flat_map(|(index, operation)| match replacements.remove(&index) {
            Some(operations) => operations,
            None if live.removed[index] => Vec::new(),
            None => vec![operation],
        })
        .collect();
    count
}

/// Which operations and constants a graph still needs while layers are replaced.
struct Live {
    producer: Vec<Option<usize>>,
    readers: Vec<usize>,
    removed: Vec<bool>,
}

impl Live {
    fn new(graph: &GraphInfo) -> Self {
        let mut live = Self {
            producer: vec![None; graph.operands.len()],
            readers: vec![0; graph.operands.len()],
            removed: vec![false; graph.operations.len()],
        };
        for (index, operation) in graph.operations.iter().enumerate() {
            for &output in operation.output_operands() {
                live.producer[output as usize] = Some(index);
            }
        }
        live.add(graph, &graph.operations);
        for &output in &graph.output_operands {
            live.readers[output as usize] += 1;
        }
        live
    }

    fn add(&mut self, graph: &GraphInfo, operations: &[Operation]) {
        self.producer.resize(graph.operands.len(), None);
        self.readers.resize(graph.operands.len(), 0);
        for id in operations.iter().flat_map(Operation::all_input_operands) {
            self.readers[id as usize] += 1;
        }
    }

    /// Removes an operation, and then the operations and constants that only it needed.
    fn remove(&mut self, graph: &mut GraphInfo, operation: usize) {
        let mut pending = vec![operation];
        while let Some(index) = pending.pop() {
            if std::mem::replace(&mut self.removed[index], true) {
                continue;
            }
            for id in graph.operations[index].all_input_operands() {
                self.readers[id as usize] -= 1;
                if self.readers[id as usize] > 0 {
                    continue;
                }
                graph.constant_operand_ids_to_handles.remove(&id);
                let Some(producer) = self.producer[id as usize] else {
                    continue;
                };
                let outputs = graph.operations[producer].output_operands();
                if outputs.iter().all(|&id| self.readers[id as usize] == 0) {
                    pending.push(producer);
                }
            }
        }
    }
}

/// Where the dimensions of a value are, counted from the last one, so that broadcasting against a
/// value of another rank does not move them. `None` stands for a dimension of size 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Axes {
    token: Option<usize>,
    /// The expert, or its place among the chosen ones.
    expert: Option<usize>,
    width: Option<usize>,
}

impl Axes {
    fn each(self) -> [Option<usize>; 3] {
        [self.token, self.expert, self.width]
    }

    fn map(self, mut to: impl FnMut(usize) -> Option<usize>) -> Option<Self> {
        let mut axis = |axis: Option<usize>| match axis {
            Some(axis) => to(axis).map(Some),
            None => Some(None),
        };
        Some(Self {
            token: axis(self.token)?,
            expert: axis(self.expert)?,
            width: axis(self.width)?,
        })
    }

    /// Whether `shape` has these dimensions with these sizes, and otherwise only ones.
    fn describe(self, shape: &[usize], token: usize, expert: usize, width: usize) -> bool {
        let sizes = [token, expert, width];
        let named = self.each();
        let sized = named.iter().zip(sizes).all(|(axis, size)| match axis {
            Some(axis) => size > 1 && from_last(shape, *axis) == Some(size),
            None => size == 1,
        });
        sized
            && shape
                .iter()
                .rev()
                .enumerate()
                .all(|(axis, &size)| size == 1 || named.contains(&Some(axis)))
    }

    /// The same elements in the same order with another shape.
    fn reshaped(self, from: &[usize], to: &[usize]) -> Option<Self> {
        let large = |shape: &[usize]| -> Vec<(usize, usize)> {
            let axes = shape.iter().rev().copied().enumerate();
            axes.filter(|&(_, size)| size > 1).collect()
        };
        let (from, to) = (large(from), large(to));
        let same = from.len() == to.len() && from.iter().zip(&to).all(|(a, b)| a.1 == b.1);
        same.then_some(())?;
        self.map(|axis| {
            let place = from.iter().position(|&(from, _)| from == axis)?;
            Some(to[place].0)
        })
    }

    fn transposed(self, permutation: &[u32]) -> Option<Self> {
        let last = permutation.len().checked_sub(1)?;
        self.map(|axis| {
            let source = last.checked_sub(axis)?;
            let place = permutation.iter().position(|&p| p as usize == source)?;
            Some(last - place)
        })
    }
}

fn from_last(shape: &[usize], axis: usize) -> Option<usize> {
    shape.iter().rev().nth(axis).copied()
}

/// What an operand holds, for one `topK`.
#[derive(Clone, Debug)]
enum Seen {
    /// The chosen ids.
    Ids(Axes),
    /// The chosen ids, repeated along the width of a result.
    WideIds(Axes),
    /// The mixing weights at the places of the chosen experts among all, and 0 elsewhere.
    Shares { axes: Axes, mixing: u32 },
    /// The matrices of the chosen experts: `[.., tokens, .., k, rows, columns]`.
    Matrices { stack: u32, axes: Axes },
    /// A result of the expert, for all experts or the chosen ones.
    Value { step: usize, all: bool, axes: Axes },
    /// The output of the expert times its weight.
    Weighted {
        step: usize,
        axes: Axes,
        mixing: u32,
    },
}

impl Seen {
    fn with_axes(&self, axes: Axes) -> Option<Self> {
        let mut seen = self.clone();
        match &mut seen {
            Self::Ids(old)
            | Self::Shares { axes: old, .. }
            | Self::Value { axes: old, .. }
            | Self::Weighted { axes: old, .. } => *old = axes,
            Self::WideIds(_) | Self::Matrices { .. } => return None,
        }
        Some(seen)
    }

    fn axes(&self) -> Axes {
        match self {
            Self::Ids(axes)
            | Self::WideIds(axes)
            | Self::Shares { axes, .. }
            | Self::Matrices { axes, .. }
            | Self::Value { axes, .. }
            | Self::Weighted { axes, .. } => *axes,
        }
    }
}

/// Every expert layer of `graph` that [`rewrite`] can handle, in the order of their sums.
pub(crate) fn find(graph: &GraphInfo) -> Vec<ExpertLayer> {
    let is_top_k = |operation: &Operation| matches!(operation, Operation::TopK { .. });
    if !graph.operations.iter().any(is_top_k) {
        return Vec::new();
    }
    let Some(index) = Index::new(graph) else {
        return Vec::new();
    };
    let mut layers: Vec<ExpertLayer> = (0..graph.operations.len())
        .filter_map(|top_k| Trace::new(graph, &index, top_k)?.run(top_k))
        .collect();
    layers.sort_by_key(|layer| layer.sum);
    layers.dedup_by_key(|layer| layer.sum);
    layers
}

/// The static shape of every operand, and who writes and reads it.
struct Index {
    shapes: Vec<Option<Vec<usize>>>,
    producer: Vec<Option<usize>>,
    readers: Vec<Vec<usize>>,
}

impl Index {
    /// `None` for a graph with an operand index out of range or an operand with two producers.
    fn new(graph: &GraphInfo) -> Option<Self> {
        let count = graph.operands.len();
        let mut index = Self {
            shapes: graph.operands.iter().map(static_shape).collect(),
            producer: vec![None; count],
            readers: vec![Vec::new(); count],
        };
        for (at, operation) in graph.operations.iter().enumerate() {
            for id in operation.all_input_operands() {
                index.readers.get_mut(id as usize)?.push(at);
            }
            for &id in operation.output_operands() {
                if index.producer.get_mut(id as usize)?.replace(at).is_some() {
                    return None;
                }
            }
        }
        graph
            .output_operands
            .iter()
            .all(|&id| (id as usize) < count)
            .then_some(index)
    }

    fn shape(&self, id: u32) -> Option<&[usize]> {
        self.shapes[id as usize].as_deref()
    }
}

fn static_shape(operand: &Operand) -> Option<Vec<usize>> {
    let descriptor = &operand.descriptor;
    descriptor.pending_permutation.is_empty().then_some(())?;
    descriptor
        .shape
        .iter()
        .map(|dimension| match dimension {
            Dimension::Static(size) => Some(*size as usize),
            Dimension::Dynamic(_) => None,
        })
        .collect()
}

/// Follows the values of one layer from its `topK` to its sum.
struct Trace<'graph> {
    graph: &'graph GraphInfo,
    index: &'graph Index,
    ids: u32,
    tokens: usize,
    experts: usize,
    k: usize,
    seen: HashMap<u32, Seen>,
    stacks: Vec<Stack>,
    steps: Vec<(Step, usize)>,
}

/// The sum of a layer: its operation, the step it sums, and the mixing weights.
struct Sum {
    operation: usize,
    step: usize,
    mixing: u32,
}

impl<'graph> Trace<'graph> {
    fn new(graph: &'graph GraphInfo, index: &'graph Index, top_k: usize) -> Option<Self> {
        let Operation::TopK {
            input,
            k,
            options,
            outputs,
        } = &graph.operations[top_k]
        else {
            return None;
        };
        let &[_, ids] = outputs.as_slice() else {
            return None;
        };
        let scores = index.shape(*input)?;
        let (&experts, tokens) = scores.split_last()?;
        let axis = options.as_ref().and_then(|options| options.axis);
        let last = axis.is_none_or(|axis| axis as usize == tokens.len());
        let (tokens, k) = (tokens.iter().product(), *k as usize);
        let chosen = [tokens, k];
        let shape: Vec<usize> = index.shape(ids)?.to_vec();
        // The tokens are one dimension, so that the other dimensions tell them from the experts.
        let axes = sole_dimensions(&shape, &chosen)?;
        (last && experts > 1 && tokens > 0 && k > 0).then_some(())?;
        let axes = Axes {
            token: axes[0],
            expert: axes[1],
            width: None,
        };
        Some(Self {
            graph,
            index,
            ids,
            tokens,
            experts,
            k,
            seen: HashMap::from([(ids, Seen::Ids(axes))]),
            stacks: Vec::new(),
            steps: Vec::new(),
        })
    }

    fn run(mut self, top_k: usize) -> Option<ExpertLayer> {
        for at in top_k + 1..self.graph.operations.len() {
            let operation = &self.graph.operations[at];
            if let Some(sum) = self.sum(at, operation) {
                if let Some(layer) = self.layer(&sum) {
                    return Some(layer);
                }
                continue;
            }
            if let (Some(seen), &[output]) = (self.step(operation), operation.output_operands()) {
                self.seen.insert(output, seen);
            }
        }
        None
    }

    fn shape(&self, id: u32) -> Option<&'graph [usize]> {
        self.index.shape(id)
    }

    fn describes(&self, id: u32, axes: Axes, expert: usize, width: usize) -> bool {
        self.shape(id)
            .is_some_and(|shape| axes.describe(shape, self.tokens, expert, width))
    }

    /// The number of experts a value has results for.
    fn results(&self, all: bool) -> usize {
        if all { self.experts } else { self.k }
    }

    /// What the operation returns, if it belongs to the layer.
    fn step(&mut self, operation: &Operation) -> Option<Seen> {
        let &[output] = operation.output_operands() else {
            return None;
        };
        match operation {
            Operation::Reshape { input, .. }
            | Operation::Squeeze { input, .. }
            | Operation::Unsqueeze { input, .. }
            | Operation::Identity { input, .. } => {
                let seen = self.seen.get(input)?;
                let (from, to) = (self.shape(*input)?, self.shape(output)?);
                seen.with_axes(seen.axes().reshaped(from, to)?)
            }
            Operation::Transpose { input, options, .. } => {
                let seen = self.seen.get(input)?;
                let permutation = permutation(options.as_ref(), self.shape(*input)?.len());
                seen.with_axes(seen.axes().transposed(&permutation)?)
            }
            Operation::Cast {
                input, data_type, ..
            } => match self.seen.get(input)? {
                seen @ Seen::Ids(_) if is_index(*data_type) => Some(seen.clone()),
                _ => None,
            },
            Operation::Expand { input, .. } => self.widened(*input, output),
            Operation::Gather {
                input,
                indices,
                batch_dimensions,
                options,
                ..
            } => {
                let Seen::Ids(axes) = self.seen.get(indices)? else {
                    return None;
                };
                let axis = options.as_ref().map_or(0, |options| options.axis);
                (axis == 0 && batch_dimensions.unwrap_or(0) == 0).then_some(())?;
                self.matrices(*input)?;
                let axes = axes.map(|axis| Some(axis + 2))?;
                Some(Seen::Matrices {
                    stack: *input,
                    axes,
                })
            }
            Operation::GatherElements {
                input,
                indices,
                batch_dimensions,
                options,
                ..
            } => {
                let &Seen::Value {
                    step,
                    all: true,
                    axes,
                } = self.seen.get(input)?
                else {
                    return None;
                };
                let (Seen::WideIds(ids) | Seen::Ids(ids)) = self.seen.get(indices)? else {
                    return None;
                };
                let axis = options.as_ref().map_or(0, |options| options.axis) as usize;
                let axis = self.shape(*input)?.len().checked_sub(axis + 1)?;
                let along = axes.expert == Some(axis)
                    && (ids.token, ids.width) == (axes.token, axes.width)
                    && self.describes(output, *ids, self.k, self.steps[step].1)
                    && batch_dimensions.unwrap_or(0) == 0;
                along.then_some(Seen::Value {
                    step,
                    all: false,
                    axes: *ids,
                })
            }
            Operation::ScatterElements {
                input,
                indices,
                updates,
                options,
                ..
            } => self.shares(*input, *indices, *updates, options.as_ref()),
            Operation::Matmul { a, b, .. } => self.product(*a, *b, output),
            Operation::Mul { a, b, .. } => self
                .weighted(*a, *b)
                .or_else(|| self.weighted(*b, *a))
                .or_else(|| self.elementwise(operation, output)),
            _ => self.elementwise(operation, output),
        }
    }

    /// The ids repeated along one more dimension.
    fn widened(&self, input: u32, output: u32) -> Option<Seen> {
        let Seen::Ids(axes) = self.seen.get(&input)? else {
            return None;
        };
        let shape = self.shape(output)?;
        let mut wide = shape.iter().rev().enumerate();
        let width = wide.find(|&(axis, &size)| size > 1 && !axes.each().contains(&Some(axis)));
        let Some((axis, &width)) = width else {
            return self
                .describes(output, *axes, self.k, 1)
                .then_some(Seen::Ids(*axes));
        };
        let axes = Axes {
            width: Some(axis),
            ..*axes
        };
        self.describes(output, axes, self.k, width)
            .then_some(Seen::WideIds(axes))
    }

    /// The mixing weights scattered over zeros.
    fn shares(
        &self,
        zeros: u32,
        indices: u32,
        updates: u32,
        options: Option<&MLScatterOptions>,
    ) -> Option<Seen> {
        let Seen::Ids(ids) = self.seen.get(&indices)? else {
            return None;
        };
        let shape = self.shape(zeros)?;
        let axis = options.map_or(0, |options| options.axis) as usize;
        let axis = shape.len().checked_sub(axis + 1)?;
        let axes = Axes {
            expert: Some(axis),
            ..*ids
        };
        let data = &self.graph.constant_operand_ids_to_handles.get(&zeros)?.data;
        let fits = ids.expert.is_none_or(|expert| expert == axis)
            && self.describes(zeros, axes, self.experts, 1)
            && self.shape(updates)? == self.shape(indices)?
            && self.in_order(*ids)
            && !self.seen.contains_key(&updates)
            && data.iter().all(|&byte| byte == 0);
        fits.then_some(Seen::Shares {
            axes,
            mixing: updates,
        })
    }

    /// Whether the elements go through the experts of one token before the next token.
    fn in_order(&self, axes: Axes) -> bool {
        match (axes.token, axes.expert) {
            (Some(token), Some(expert)) => token > expert,
            _ => true,
        }
    }

    /// The shape of the matrices of all experts that `operand` holds.
    fn matrices(&self, operand: u32) -> Option<[usize; 2]> {
        let &[experts, rows, columns] = self.shape(operand)? else {
            return None;
        };
        self.graph.stored(operand)?;
        (experts == self.experts && rows > 0 && columns > 0).then_some([rows, columns])
    }

    /// A product of rows with the matrices of the experts, in either order.
    fn product(&mut self, a: u32, b: u32, output: u32) -> Option<Seen> {
        for (matrices, rows, inputs_first) in [(b, a, true), (a, b, false)] {
            let (stack, place) = match self.seen.get(&matrices) {
                Some(&Seen::Matrices { stack, axes }) => (stack, Some(axes)),
                Some(_) => continue,
                None => (matrices, None),
            };
            let Some([first, second]) = self.matrices(stack) else {
                continue;
            };
            let (inputs, outputs) = if inputs_first {
                (first, second)
            } else {
                (second, first)
            };
            let all = place.is_none();
            // Along the last dimension, or along the one before if the matrix comes first.
            let (along, across) = if inputs_first { (0, 1) } else { (1, 0) };
            let large = |size: usize, axis: usize| (size > 1).then_some(axis);
            let expected = |expert: bool, width: usize| match place {
                Some(place) => Axes {
                    token: place.token,
                    expert: place.expert.filter(|_| expert),
                    width: large(width, along),
                },
                None => Axes {
                    token: large(self.tokens, across),
                    expert: expert.then_some(2),
                    width: large(width, along),
                },
            };
            let input = match self.seen.get(&rows) {
                Some(&Seen::Value {
                    step,
                    all: of_all,
                    axes,
                }) if of_all == all && axes == expected(true, inputs) => Input::Step(step),
                Some(_) => continue,
                None => match self.rows(rows, expected(false, inputs), inputs) {
                    Some(rows) => Input::Rows(rows),
                    None => continue,
                },
            };
            let axes = expected(true, outputs);
            if !self.describes(output, axes, self.results(all), outputs) {
                continue;
            }
            let stack = Stack {
                operand: stack,
                inputs_first,
                inputs,
                outputs,
            };
            self.stacks.push(stack);
            let stack = self.stacks.len() - 1;
            let step = self.add(Step::Product { input, stack }, outputs);
            return Some(Seen::Value { step, all, axes });
        }
        None
    }

    /// The operand with the rows that `operand` repeats for every expert, if it holds one row of
    /// `size` per token where `axes` says.
    fn rows(&self, operand: u32, axes: Axes, size: usize) -> Option<u32> {
        let mut rows = operand;
        if !self.describes(rows, axes, 1, size) {
            let producer = self.index.producer[rows as usize]?;
            let Operation::Expand { input, .. } = &self.graph.operations[producer] else {
                return None;
            };
            rows = *input;
            self.describes(rows, axes, 1, size).then_some(())?;
        }
        // Back to the operand that the graph reshaped or transposed, so that products of the same
        // rows share one. Its elements must go through one token before the next.
        let (mut axes, mut found) = (axes, None);
        loop {
            if axes
                .token
                .is_none_or(|token| axes.width.is_none_or(|width| token > width))
            {
                found = Some(rows);
            }
            let Some(source) = self.index.producer[rows as usize]
                .and_then(|producer| self.viewed(&self.graph.operations[producer], axes))
            else {
                return found;
            };
            (rows, axes) = source;
        }
    }

    /// The operand that `operation` only reshapes or transposes, and where the dimensions at
    /// `axes` of the result are in it.
    fn viewed(&self, operation: &Operation, axes: Axes) -> Option<(u32, Axes)> {
        match operation {
            Operation::Reshape { input, outputs, .. }
            | Operation::Squeeze { input, outputs, .. }
            | Operation::Unsqueeze { input, outputs, .. } => {
                let (from, to) = (self.shape(outputs[0])?, self.shape(*input)?);
                Some((*input, axes.reshaped(from, to)?))
            }
            Operation::Transpose { input, options, .. } => {
                let permutation = permutation(options.as_ref(), self.shape(*input)?.len());
                let last = permutation.len().checked_sub(1)?;
                let source = |axis: usize| {
                    let source = *permutation.get(last.checked_sub(axis)?)?;
                    last.checked_sub(source as usize)
                };
                Some((*input, axes.map(source)?))
            }
            _ => None,
        }
    }

    /// `value` times one weight per token and expert.
    fn weighted(&self, value: u32, weights: u32) -> Option<Seen> {
        let &Seen::Value { step, all, axes } = self.seen.get(&value)? else {
            return None;
        };
        let places = Axes {
            width: None,
            ..axes
        };
        let mixing = match self.seen.get(&weights) {
            Some(Seen::Shares { axes, mixing }) if all && *axes == places => *mixing,
            None if !all && self.in_order(places) && self.describes(weights, places, self.k, 1) => {
                // One token with one expert: a scalar constant is part of the expert.
                let constant = self.graph.operands[weights as usize].kind == OperandKind::Constant;
                (!constant).then_some(weights)?
            }
            _ => return None,
        };
        Some(Seen::Weighted { step, axes, mixing })
    }

    /// An elementwise function of results and scalar constants.
    fn elementwise(&mut self, operation: &Operation, output: u32) -> Option<Seen> {
        elementwise(operation, &operation.input_operands(), output)?;
        let mut of = None;
        let mut inputs = Vec::new();
        for id in operation.all_input_operands() {
            match self.seen.get(&id) {
                Some(&Seen::Value { all, axes, .. }) if of.is_none_or(|of| of == (all, axes)) => {
                    of = Some((all, axes));
                }
                Some(_) => return None,
                None => {
                    let constant = self.graph.operands[id as usize].kind == OperandKind::Constant;
                    let one = self.shape(id)?.iter().product::<usize>() == 1;
                    (constant && one).then_some(())?;
                }
            }
        }
        let (all, axes) = of?;
        for id in operation.input_operands() {
            inputs.push(match self.seen.get(&id) {
                Some(&Seen::Value { step, .. }) => Input::Step(step),
                _ => Input::Scalar(id),
            });
        }
        let width = inputs.iter().find_map(|input| match input {
            Input::Step(step) => Some(self.steps[*step].1),
            _ => None,
        })?;
        self.describes(output, axes, self.results(all), width)
            .then_some(())?;
        let operation = Box::new(operation.clone());
        let step = self.add(Step::Elementwise { operation, inputs }, width);
        Some(Seen::Value { step, all, axes })
    }

    fn add(&mut self, step: Step, size: usize) -> usize {
        self.steps.push((step, size));
        self.steps.len() - 1
    }

    /// Whether the operation is the sum over the experts, as `reduceSum` of weighted results or as
    /// a product of the weights `[.., 1, k]` with the results `[.., k, width]`.
    fn sum(&self, at: usize, operation: &Operation) -> Option<Sum> {
        let (step, axes, mixing) = match operation {
            Operation::ReduceSum { input, options, .. } => {
                let &Seen::Weighted {
                    step, axes, mixing, ..
                } = self.seen.get(input)?
                else {
                    return None;
                };
                let shape = self.shape(*input)?;
                let summed: Vec<usize> = match options.as_ref().and_then(|o| o.axes.as_ref()) {
                    Some(axes) => axes
                        .iter()
                        .map(|&axis| shape.len().checked_sub(axis as usize + 1))
                        .collect::<Option<_>>()?,
                    None => (0..shape.len()).collect(),
                };
                let others = [axes.token, axes.width];
                let over_experts = axes.expert.is_none_or(|expert| summed.contains(&expert));
                let only = summed.iter().all(|&axis| !others.contains(&Some(axis)));
                (over_experts && only).then_some(())?;
                (step, axes, mixing)
            }
            Operation::Matmul { a, b, .. } => {
                let &Seen::Value { step, all, axes } = self.seen.get(b)? else {
                    return None;
                };
                let places = Axes {
                    token: axes.token,
                    expert: axes.expert.map(|_| 0),
                    width: None,
                };
                let placed = axes.expert.is_none_or(|expert| expert == 1)
                    && axes.width.is_none_or(|width| width == 0)
                    && axes.token.is_none_or(|token| token > 1)
                    && self.shape(*b)?.len() >= 2;
                let mixing = match self.seen.get(a) {
                    Some(Seen::Shares { axes, mixing }) if all && *axes == places => *mixing,
                    None if !all && self.describes(*a, places, self.k, 1) => *a,
                    _ => return None,
                };
                placed.then_some(())?;
                (step, axes, mixing)
            }
            _ => return None,
        };
        if let (Some(token), Some(width)) = (axes.token, axes.width) {
            (token > width).then_some(())?;
        }
        Some(Sum {
            operation: at,
            step,
            mixing,
        })
    }

    /// The layer that ends in `sum`, unless something else reads a value from inside it.
    fn layer(&self, sum: &Sum) -> Option<ExpertLayer> {
        let mut inside = HashSet::from([sum.operation]);
        let mut pending = vec![sum.operation];
        let mut written = Form::All;
        while let Some(at) = pending.pop() {
            for id in self.graph.operations[at].all_input_operands() {
                let belongs = match self.seen.get(&id) {
                    Some(Seen::Matrices { .. }) => {
                        written = Form::Chosen;
                        true
                    }
                    Some(Seen::Value { .. } | Seen::Weighted { .. }) => true,
                    _ => false,
                };
                let producer = self.index.producer[id as usize].filter(|_| belongs);
                if let Some(producer) = producer
                    && inside.insert(producer)
                {
                    pending.push(producer);
                }
            }
        }
        let private = inside.iter().all(|&at| {
            at == sum.operation
                || self.graph.operations[at]
                    .output_operands()
                    .iter()
                    .all(|id| {
                        !self.graph.output_operands.contains(id)
                            && self.index.readers[*id as usize]
                                .iter()
                                .all(|reader| inside.contains(reader))
                    })
        });
        private.then_some(())?;

        // The steps that lead to the sum, in order, with new numbers.
        let mut needed = vec![false; self.steps.len()];
        needed[sum.step] = true;
        for at in (0..self.steps.len()).rev().filter(|&at| at <= sum.step) {
            if needed[at] {
                for input in self.steps[at].0.inputs() {
                    if let Input::Step(step) = input {
                        needed[*step] = true;
                    }
                }
            }
        }
        let mut number = vec![0; self.steps.len()];
        let mut stacks = Vec::new();
        let mut steps = Vec::new();
        for (at, (step, size)) in self.steps.iter().enumerate().filter(|(at, _)| needed[*at]) {
            let mut step = step.clone();
            for input in step.inputs_mut() {
                if let Input::Step(step) = input {
                    *step = number[*step];
                }
            }
            if let Step::Product { stack, .. } = &mut step {
                stacks.push(self.stacks[*stack].clone());
                *stack = stacks.len() - 1;
            }
            number[at] = steps.len();
            steps.push((step, *size));
        }
        let output = self.graph.operations[sum.operation].output_operand()?;
        let data_type = self.graph.operands[output as usize].descriptor.data_type;
        let float = matches!(data_type, DataType::Float16 | DataType::Float32);
        (float && !stacks.is_empty()).then_some(ExpertLayer {
            tokens: self.tokens,
            experts: self.experts,
            k: self.k,
            data_type,
            written,
            ids: self.ids,
            mixing: sum.mixing,
            stacks,
            steps,
            sum: sum.operation,
        })
    }
}

impl Step {
    fn inputs(&self) -> &[Input] {
        match self {
            Self::Product { input, .. } => std::slice::from_ref(input),
            Self::Elementwise { inputs, .. } => inputs,
        }
    }

    fn inputs_mut(&mut self) -> &mut [Input] {
        match self {
            Self::Product { input, .. } => std::slice::from_mut(input),
            Self::Elementwise { inputs, .. } => inputs,
        }
    }
}

/// The places of `sizes` in `shape`, which has them in this order and otherwise only ones.
fn sole_dimensions(shape: &[usize], sizes: &[usize]) -> Option<Vec<Option<usize>>> {
    let large = |sizes: &[usize]| -> Vec<usize> {
        sizes.iter().copied().filter(|&size| size > 1).collect()
    };
    (large(shape) == large(sizes)).then_some(())?;
    let mut places = (0..shape.len()).filter(|&at| shape[at] > 1);
    let place = |&size: &usize| (size > 1).then(|| places.next().map(|at| shape.len() - 1 - at));
    Some(sizes.iter().map(place).map(Option::flatten).collect())
}

fn is_index(data_type: crate::operator_enums::MLOperandDataType) -> bool {
    use crate::operator_enums::MLOperandDataType as Type;
    matches!(
        data_type,
        Type::Int32 | Type::Uint32 | Type::Int64 | Type::Uint64
    )
}

fn permutation(options: Option<&MLTransposeOptions>, rank: usize) -> Vec<u32> {
    match options {
        Some(options) if !options.permutation.is_empty() => options.permutation.clone(),
        _ => (0..rank as u32).rev().collect(),
    }
}

/// `operation` with other operands, if it computes every element from the same element of its
/// operands.
fn elementwise(operation: &Operation, inputs: &[u32], output: u32) -> Option<Operation> {
    let mut operation = operation.clone();
    match (&mut operation, inputs) {
        (
            Operation::Abs { input, outputs, .. }
            | Operation::Clamp { input, outputs, .. }
            | Operation::Elu { input, outputs, .. }
            | Operation::Erf { input, outputs, .. }
            | Operation::Exp { input, outputs, .. }
            | Operation::Gelu { input, outputs, .. }
            | Operation::HardSigmoid { input, outputs, .. }
            | Operation::HardSwish { input, outputs, .. }
            | Operation::LeakyRelu { input, outputs, .. }
            | Operation::Linear { input, outputs, .. }
            | Operation::Neg { input, outputs, .. }
            | Operation::Reciprocal { input, outputs, .. }
            | Operation::Relu { input, outputs, .. }
            | Operation::Sigmoid { input, outputs, .. }
            | Operation::Softplus { input, outputs, .. }
            | Operation::Softsign { input, outputs, .. }
            | Operation::Sqrt { input, outputs, .. }
            | Operation::Tanh { input, outputs, .. },
            &[x],
        ) => {
            *input = x;
            *outputs = vec![output];
        }
        (
            Operation::Add { a, b, outputs, .. }
            | Operation::Sub { a, b, outputs, .. }
            | Operation::Mul { a, b, outputs, .. }
            | Operation::Div { a, b, outputs, .. }
            | Operation::Pow { a, b, outputs, .. }
            | Operation::Max { a, b, outputs, .. }
            | Operation::Min { a, b, outputs, .. },
            &[x, y],
        ) => {
            (*a, *b) = (x, y);
            *outputs = vec![output];
        }
        _ => return None,
    }
    Some(operation)
}

/// The constants behind a matrix stack.
#[derive(Clone, Copy, Debug)]
struct Stored {
    values: u32,
    scale: Option<u32>,
    zero_point: Option<u32>,
}

impl Stored {
    fn each(self) -> impl Iterator<Item = u32> {
        [Some(self.values), self.scale, self.zero_point]
            .into_iter()
            .flatten()
    }
}

impl GraphInfo {
    /// The constants that `operand` is made of: itself, or those of its `dequantizeLinear`.
    fn stored(&self, operand: u32) -> Option<Stored> {
        if self.constant_operand_ids_to_handles.contains_key(&operand) {
            return Some(Stored {
                values: operand,
                scale: None,
                zero_point: None,
            });
        }
        self.operations
            .iter()
            .find_map(|operation| match operation {
                Operation::DequantizeLinear {
                    input,
                    scale,
                    zero_point,
                    outputs,
                    ..
                } if outputs.as_slice() == [operand] => Some(Stored {
                    values: *input,
                    scale: Some(*scale),
                    zero_point: *zero_point,
                }),
                _ => None,
            })
            .filter(|stored| {
                stored
                    .each()
                    .all(|id| self.constant_operand_ids_to_handles.contains_key(&id))
            })
    }
}

/// Bytes per element of a type that a filter can be cut from.
fn element_size(data_type: DataType) -> Option<usize> {
    match data_type {
        DataType::Int8 | DataType::Uint8 => Some(1),
        DataType::Float16 => Some(2),
        DataType::Float32 => Some(4),
        _ => None,
    }
}

impl ExpertLayer {
    /// The order of inputs and outputs in the matrices; `None` if it is not the same in all.
    fn inputs_first(&self) -> Option<bool> {
        let first = self.stacks.first()?.inputs_first;
        let same = self.stacks.iter().all(|stack| stack.inputs_first == first);
        same.then_some(first)
    }

    /// Whether the matrices can be stored as filters, which have one scale per output.
    fn fits_convolutions(&self, graph: &GraphInfo) -> bool {
        self.stacks.iter().all(|stack| {
            let Some(stored) = graph.stored(stack.operand) else {
                return false;
            };
            let sized = stored.each().all(|id| {
                let descriptor = &graph.operands[id as usize].descriptor;
                element_size(descriptor.data_type).is_some()
            });
            let per_output =
                [stored.scale, stored.zero_point].into_iter().flatten().all(
                    |id| match static_shape(&graph.operands[id as usize]).as_deref() {
                        Some(&[_, first, second]) => {
                            1 == if stack.inputs_first { first } else { second }
                        }
                        _ => false,
                    },
                );
            sized && per_output
        })
    }
}

/// Appends the operands of one layer to a graph and collects its new operations.
struct Emitter<'a> {
    graph: &'a mut GraphInfo,
    layer: &'a ExpertLayer,
    operations: Vec<Operation>,
}

impl<'a> Emitter<'a> {
    fn new(graph: &'a mut GraphInfo, layer: &'a ExpertLayer) -> Self {
        Self {
            graph,
            layer,
            operations: Vec::new(),
        }
    }

    fn emit(mut self, form: Form) -> Vec<Operation> {
        let summed = match form {
            Form::Chosen => self.chosen(),
            Form::All => self.all(),
            Form::Convolutions {
                largest_filter,
                most_channels,
            } => self.convolutions(largest_filter, most_channels),
        };
        // The last operation writes the operand that the written sum did.
        let output = self.graph.operations[self.layer.sum].output_operands()[0];
        let shape = static_shape(&self.graph.operands[output as usize])
            .expect("the output of a layer has a static shape");
        self.operations.push(Operation::Reshape {
            input: summed,
            new_shape: dimensions(&shape),
            options: None,
            outputs: vec![output],
        });
        self.operations
    }

    fn operand(&mut self, kind: OperandKind, data_type: DataType, shape: &[usize]) -> u32 {
        self.graph.operands.push(Operand {
            kind,
            descriptor: OperandDescriptor {
                data_type,
                shape: shape.iter().map(|&d| Dimension::Static(d as u32)).collect(),
                pending_permutation: Vec::new(),
            },
            name: None,
        });
        (self.graph.operands.len() - 1) as u32
    }

    fn constant(&mut self, data_type: DataType, shape: &[usize], data: Vec<u8>) -> u32 {
        let id = self.operand(OperandKind::Constant, data_type, shape);
        let data = ConstantData { data, label: None };
        self.graph.constant_operand_ids_to_handles.insert(id, data);
        id
    }

    fn push(&mut self, shape: &[usize], operation: impl FnOnce(Vec<u32>) -> Operation) -> u32 {
        self.push_as(self.layer.data_type, shape, operation)
    }

    fn push_as(
        &mut self,
        data_type: DataType,
        shape: &[usize],
        operation: impl FnOnce(Vec<u32>) -> Operation,
    ) -> u32 {
        let output = self.operand(OperandKind::Intermediate, data_type, shape);
        self.operations.push(operation(vec![output]));
        output
    }

    fn type_of(&self, id: u32) -> DataType {
        self.graph.operands[id as usize].descriptor.data_type
    }

    fn reshape(&mut self, input: u32, shape: &[usize]) -> u32 {
        let current = static_shape(&self.graph.operands[input as usize]);
        if current.as_deref() == Some(shape) {
            return input;
        }
        self.push_as(self.type_of(input), shape, |outputs| Operation::Reshape {
            input,
            new_shape: dimensions(shape),
            options: None,
            outputs,
        })
    }

    fn transpose(&mut self, input: u32, permutation: &[u32], shape: &[usize]) -> u32 {
        self.push_as(self.type_of(input), shape, |outputs| Operation::Transpose {
            input,
            options: Some(MLTransposeOptions {
                permutation: permutation.to_vec(),
                ..Default::default()
            }),
            outputs,
        })
    }

    fn mul(&mut self, a: u32, b: u32, shape: &[usize]) -> u32 {
        self.push(shape, |outputs| Operation::Mul {
            a,
            b,
            options: None,
            outputs,
        })
    }

    fn matmul(&mut self, a: u32, b: u32, shape: &[usize]) -> u32 {
        self.push(shape, |outputs| Operation::Matmul {
            a,
            b,
            options: None,
            outputs,
        })
    }

    fn sum_over(&mut self, input: u32, axis: u32, shape: &[usize]) -> u32 {
        self.push(shape, |outputs| Operation::ReduceSum {
            input,
            options: Some(MLReduceOptions {
                axes: Some(vec![axis]),
                keep_dimensions: false,
                ..Default::default()
            }),
            outputs,
        })
    }

    /// Runs the steps of the expert. `rows` and `product` bring the rows and a matrix stack into
    /// the form at hand; `shape` is that of a result of a given size.
    fn body(
        &mut self,
        mut rows: impl FnMut(&mut Self, u32, usize) -> u32,
        mut product: impl FnMut(&mut Self, u32, &Stack) -> u32,
        shape: impl Fn(usize) -> Vec<usize>,
    ) -> u32 {
        let layer = self.layer;
        let mut results: Vec<u32> = Vec::with_capacity(layer.steps.len());
        for (step, size) in &layer.steps {
            let result = match step {
                Step::Product { input, stack } => {
                    let stack = &layer.stacks[*stack];
                    let input = match *input {
                        Input::Step(step) => results[step],
                        Input::Rows(operand) | Input::Scalar(operand) => {
                            rows(self, operand, stack.inputs)
                        }
                    };
                    product(self, input, stack)
                }
                Step::Elementwise { operation, inputs } => {
                    let shape = shape(*size);
                    let inputs: Vec<u32> = inputs
                        .iter()
                        .map(|input| match *input {
                            Input::Step(step) => results[step],
                            Input::Rows(operand) | Input::Scalar(operand) => {
                                self.scalar(operand, shape.len())
                            }
                        })
                        .collect();
                    self.push(&shape, |outputs| {
                        elementwise(operation, &inputs, outputs[0])
                            .expect("find only records elementwise operations")
                    })
                }
            };
            results.push(result);
        }
        *results.last().expect("a layer has steps")
    }

    /// A constant with one element, as a constant of the given rank.
    fn scalar(&mut self, operand: u32, rank: usize) -> u32 {
        let data = self.graph.constant_operand_ids_to_handles[&operand]
            .data
            .clone();
        self.constant(self.type_of(operand), &vec![1; rank], data)
    }

    /// `sum_j mixing[t, j] * selected[t, j, :]` for `selected [tokens, k, size]`.
    fn mixed(&mut self, selected: u32, size: usize) -> u32 {
        let (tokens, k) = (self.layer.tokens, self.layer.k);
        let mixing = self.reshape(self.layer.mixing, &[tokens, k, 1]);
        let scaled = self.mul(selected, mixing, &[tokens, k, size]);
        self.sum_over(scaled, 1, &[tokens, size])
    }

    fn output_size(&self) -> usize {
        self.layer.steps.last().map_or(0, |(_, size)| *size)
    }

    /// `rows * matrices`, or `matrices * columns` for matrices with the outputs first.
    fn product(&mut self, values: u32, matrices: u32, by_row: bool, shape: &[usize]) -> u32 {
        if by_row {
            self.matmul(values, matrices, shape)
        } else {
            self.matmul(matrices, values, shape)
        }
    }

    fn by_row(&self) -> bool {
        let order = self.layer.inputs_first();
        order.expect("rewrite checked the order of the matrices")
    }

    fn chosen(&mut self) -> u32 {
        let (tokens, k) = (self.layer.tokens, self.layer.k);
        let by_row = self.by_row();
        let vector = move |experts: usize, size: usize| {
            if by_row {
                vec![tokens, experts, 1, size]
            } else {
                vec![tokens, experts, size, 1]
            }
        };
        let ids = self.reshape(self.layer.ids, &[tokens, k]);
        let mut known = HashMap::new();
        let result = self.body(
            |emitter, operand, size| {
                *known
                    .entry(operand)
                    .or_insert_with(|| emitter.reshape(operand, &vector(1, size)))
            },
            |emitter, rows, stack| {
                let [first, second] = stack.shape();
                let shape = [tokens, k, first, second];
                let matrices = emitter.push(&shape, |outputs| Operation::Gather {
                    input: stack.operand,
                    indices: ids,
                    batch_dimensions: None,
                    options: Some(MLGatherOptions::default()),
                    outputs,
                });
                emitter.product(rows, matrices, by_row, &vector(k, stack.outputs))
            },
            |size| vector(k, size),
        );
        let size = self.output_size();
        let selected = self.reshape(result, &[tokens, k, size]);
        self.mixed(selected, size)
    }

    fn all(&mut self) -> u32 {
        let (tokens, k, experts) = (self.layer.tokens, self.layer.k, self.layer.experts);
        let by_row = self.by_row();
        let matrix = move |size: usize| {
            if by_row {
                vec![experts, tokens, size]
            } else {
                vec![experts, size, tokens]
            }
        };
        let mut known = HashMap::new();
        let result = self.body(
            |emitter, operand, size| {
                *known.entry(operand).or_insert_with(|| {
                    let rows = emitter.reshape(operand, &[tokens, size]);
                    if by_row {
                        rows
                    } else {
                        emitter.transpose(rows, &[1, 0], &[size, tokens])
                    }
                })
            },
            |emitter, rows, stack| {
                emitter.product(rows, stack.operand, by_row, &matrix(stack.outputs))
            },
            matrix,
        );
        let size = self.output_size();
        let order = if by_row { [1, 0, 2] } else { [2, 0, 1] };
        let by_token = self.transpose(result, &order, &[tokens, experts, size]);
        let ids = self.reshape(self.layer.ids, &[tokens, k, 1]);
        let wide = [tokens, k, size];
        let indices = self.push_as(self.type_of(ids), &wide, |outputs| Operation::Expand {
            input: ids,
            new_shape: dimensions(&wide),
            options: None,
            outputs,
        });
        let selected = self.push(&wide, |outputs| Operation::GatherElements {
            input: by_token,
            indices,
            batch_dimensions: None,
            options: Some(MLGatherOptions {
                axis: 1,
                ..Default::default()
            }),
            outputs,
        });
        self.mixed(selected, size)
    }

    fn convolutions(&mut self, largest_filter: usize, most_channels: usize) -> u32 {
        let layer = self.layer;
        let (tokens, k, experts) = (layer.tokens, layer.k, layer.experts);
        let data_type = layer.data_type;
        let zero = vec![0; element_size(data_type).expect("find only accepts floats")];

        // [experts, tokens]: the weight of every expert for every token.
        let zeros = zero.repeat(tokens * experts);
        let zeros = self.constant(data_type, &[tokens, experts], zeros);
        let indices = self.reshape(layer.ids, &[tokens, k]);
        let updates = self.reshape(layer.mixing, &[tokens, k]);
        let shares = self.push(&[tokens, experts], |outputs| Operation::ScatterElements {
            input: zeros,
            indices,
            updates,
            options: Some(MLScatterOptions {
                axis: 1,
                ..Default::default()
            }),
            outputs,
        });
        let shares = self.transpose(shares, &[1, 0], &[experts, tokens]);
        let zero = self.constant(data_type, &[1; 4], zero);

        // As many experts per filter as the limits allow, or fewer, but more than half of that, if
        // all filters are then of one size.
        let most = layer
            .stacks
            .iter()
            .map(|stack| {
                let values = self.graph.stored(stack.operand).map(|stored| stored.values);
                let bytes = values.and_then(|id| element_size(self.type_of(id)));
                let bytes = stack.inputs * stack.outputs * bytes.unwrap_or(1);
                (largest_filter / bytes).min(most_channels / stack.inputs.max(stack.outputs))
            })
            .min()
            .unwrap_or(1)
            .clamp(1, experts);
        let count = (most / 2 + 1..=most)
            .rev()
            .find(|&count| experts.is_multiple_of(count))
            .unwrap_or(most);

        let size = self.output_size();
        let mut known = HashMap::new();
        let mut total = None;
        for first in (0..experts).step_by(count) {
            let count = count.min(experts - first);
            let result = self.body(
                |emitter, operand, size| {
                    *known.entry(operand).or_insert_with(|| {
                        let rows = emitter.reshape(operand, &[tokens, size]);
                        let columns = emitter.transpose(rows, &[1, 0], &[size, tokens]);
                        emitter.reshape(columns, &[1, size, 1, tokens])
                    })
                },
                |emitter, input, stack| {
                    let filter = emitter.filter(stack, first, count);
                    let channels = static_shape(&emitter.graph.operands[input as usize])
                        .map_or(0, |shape| shape[1]);
                    let shape = [1, count * stack.outputs, 1, tokens];
                    emitter.push(&shape, |outputs| Operation::Conv2d {
                        input,
                        filter,
                        options: Some(MLConv2dOptions {
                            groups: (channels / stack.inputs) as u32,
                            ..Default::default()
                        }),
                        outputs,
                    })
                },
                |size| vec![1, count * size, 1, tokens],
            );
            let result = self.reshape(result, &[1, count, size, tokens]);
            let share = self.push(&[count, tokens], |outputs| Operation::Slice {
                input: shares,
                starts: vec![first as u32, 0],
                sizes: dimensions(&[count, tokens]),
                options: None,
                outputs,
            });
            let share = self.reshape(share, &[1, count, 1, tokens]);
            let scaled = self.mul(result, share, &[1, count, size, tokens]);
            // An expert that was not chosen may overflow, and infinity times 0 is not 0.
            let unused = self.push_as(DataType::Uint8, &[1, count, 1, tokens], |outputs| {
                Operation::Equal {
                    a: share,
                    b: zero,
                    options: None,
                    outputs,
                }
            });
            let scaled = self.push(&[1, count, size, tokens], |outputs| Operation::Where {
                condition: unused,
                true_value: zero,
                false_value: scaled,
                options: None,
                outputs,
            });
            let sum = self.sum_over(scaled, 1, &[1, size, tokens]);
            total = Some(match total {
                Some(total) => self.push(&[1, size, tokens], |outputs| Operation::Add {
                    a: total,
                    b: sum,
                    options: None,
                    outputs,
                }),
                None => sum,
            });
        }
        let total = self.reshape(total.expect("a layer has experts"), &[size, tokens]);
        self.transpose(total, &[1, 0], &[tokens, size])
    }

    /// The matrices of `count` experts from `first` as a filter `[count * outputs, inputs, 1, 1]`.
    fn filter(&mut self, stack: &Stack, first: usize, count: usize) -> u32 {
        let stored = self
            .graph
            .stored(stack.operand)
            .expect("fits_convolutions checked the constants");
        let mut cut = |id: u32| {
            let descriptor = &self.graph.operands[id as usize].descriptor;
            let data_type = descriptor.data_type;
            let shape = static_shape(&self.graph.operands[id as usize])
                .expect("fits_convolutions checked the shapes");
            let data = &self.graph.constant_operand_ids_to_handles[&id].data;
            let bytes = element_size(data_type).expect("fits_convolutions checked the types");
            let (inputs, data) = filter_rows(data, bytes, &shape, stack, first, count);
            self.constant(data_type, &[count * stack.outputs, inputs, 1, 1], data)
        };
        let values = cut(stored.values);
        let Some(scale) = stored.scale.map(&mut cut) else {
            return values;
        };
        let zero_point = stored.zero_point.map(&mut cut);
        let shape = [count * stack.outputs, stack.inputs, 1, 1];
        self.push(&shape, |outputs| Operation::DequantizeLinear {
            input: values,
            scale,
            zero_point,
            options: None,
            outputs,
        })
    }
}

/// One row per output of `count` experts from `first`, out of a constant with the given `shape`:
/// the values of `stack`, or its scales, whose dimensions may be 1. Returns the elements per row.
fn filter_rows(
    data: &[u8],
    bytes: usize,
    shape: &[usize],
    stack: &Stack,
    first: usize,
    count: usize,
) -> (usize, Vec<u8>) {
    let &[experts, rows, columns] = shape else {
        unreachable!("the constants of a stack have three dimensions");
    };
    let (inputs, outputs) = if stack.inputs_first {
        (rows, columns)
    } else {
        (columns, rows)
    };
    let mut filter = vec![0; count * stack.outputs * inputs * bytes];
    let row = inputs * bytes;
    for (expert, filter) in filter.chunks_exact_mut(stack.outputs * row).enumerate() {
        let start = if experts == 1 { 0 } else { first + expert } * rows * columns * bytes;
        let block = &data[start..][..rows * columns * bytes];
        if !stack.inputs_first && outputs == stack.outputs {
            filter.copy_from_slice(block);
            continue;
        }
        // In tiles, so that neither side leaves the cache after every element.
        const TILE: usize = 64;
        for first_output in (0..stack.outputs).step_by(TILE) {
            let last_output = (first_output + TILE).min(stack.outputs);
            for first_input in (0..inputs).step_by(TILE) {
                for output in first_output..last_output {
                    let source = if outputs == 1 { 0 } else { output };
                    for input in first_input..(first_input + TILE).min(inputs) {
                        let from = if stack.inputs_first {
                            input * columns + source
                        } else {
                            source * columns + input
                        } * bytes;
                        let to = output * row + input * bytes;
                        filter[to..to + bytes].copy_from_slice(&block[from..from + bytes]);
                    }
                }
            }
        }
    }
    (inputs, filter)
}

fn dimensions(shape: &[usize]) -> Vec<MLDimension> {
    shape
        .iter()
        .map(|&size| MLDimension::Static(size as u32))
        .collect()
}

#[cfg(test)]
mod tests;
