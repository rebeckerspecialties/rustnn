//! The `scan` operation: a loop of a fixed number of steps with carried state.
//!
//! This is a prototype for the loop that WebNN lacks
//! (<https://github.com/webmachinelearning/webnn/issues/559>), not a specified operation. The
//! recurrences of gated linear attention and state-space models carry a matrix from step to
//! step, which `cumulativeSum`, `gru` and `lstm` cannot express. Without a loop such a graph is
//! unrolled: its size grows with the sequence length.
//!
//! ```text
//! state = states
//! for t in 0..steps {                       // steps = leading dimension of every sequence
//!     (state, y[t]) = body(state, sequences[t], captures)
//! }
//! return (state, y)
//! ```
//!
//! * The number of steps is static, so every shape is known at build time and a device can
//!   compile the loop ahead of time. There is no condition and no early exit.
//! * The body is a graph of its own. It sees the outer graph only through its inputs; values
//!   that stay the same in every step are passed as `captures`.
//! * A state keeps its data type and shape in every step.
//!
//! [`MLGraphBuilder::scan`](crate::mlgraphbuilder::MLGraphBuilder::scan) records the operation.
//! ONNX Runtime runs it as `Scan` and CoreML as `while_loop`. For every other backend, and for
//! `.webnn` files, [`unroll`] replaces it by the equivalent WebNN operations.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize};

use crate::error::GraphError;
use crate::graph::{
    ConstantData, DataType, Dimension, GraphInfo, Operand, OperandDescriptor, OperandKind,
};
use crate::operator_options::MLDimension;
use crate::operators::Operation;

/// The graph that one step of a `scan` runs.
///
/// Its inputs, in declaration order, are the states, then one slice of every sequence, then the
/// captures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanBody {
    /// The step graph.
    pub graph: GraphInfo,
    /// Operands of `graph` that hold the next states and then the step outputs. They are
    /// distinct, and each is the output of an operation.
    pub outputs: Vec<u32>,
}

impl Hash for ScanBody {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.graph.input_operands.hash(state);
        self.graph.operands.hash(state);
        self.graph.operations.hash(state);
        let constants = &self.graph.constant_operand_ids_to_handles;
        let mut ids: Vec<_> = constants.keys().collect();
        ids.sort_unstable();
        for id in ids {
            (id, &constants[id]).hash(state);
        }
        self.outputs.hash(state);
    }
}

fn invalid(reason: String) -> GraphError {
    GraphError::ShapeInferenceFailed {
        reason: format!("scan: {reason}"),
    }
}

fn is_static(descriptor: &OperandDescriptor) -> bool {
    let fixed = |dimension: &Dimension| matches!(dimension, Dimension::Static(_));
    descriptor.shape.iter().all(fixed)
}

fn check(
    role: &str,
    index: usize,
    found: (DataType, &[Dimension]),
    expected: &OperandDescriptor,
) -> Result<(), GraphError> {
    if found == (expected.data_type, &expected.shape) {
        return Ok(());
    }
    Err(invalid(format!(
        "{role} {index} is {:?} {:?} but the body has {:?} {:?}",
        found.0, found.1, expected.data_type, expected.shape
    )))
}

/// Number of steps and the descriptors of the outputs: the final states, then every step output
/// stacked along a new leading dimension.
pub(crate) fn infer(
    states: &[&OperandDescriptor],
    sequences: &[&OperandDescriptor],
    captures: &[&OperandDescriptor],
    body: &ScanBody,
) -> Result<(u32, Vec<OperandDescriptor>), GraphError> {
    let Some(first) = sequences.first() else {
        return Err(invalid(
            "at least one sequence sets the number of steps".into(),
        ));
    };
    let Some(&Dimension::Static(steps @ 1..)) = first.shape.first() else {
        return Err(invalid(format!(
            "sequence 0 needs a static leading dimension of at least 1, not {:?}",
            first.shape
        )));
    };
    if let Some(operand) = body
        .graph
        .operands
        .iter()
        .find(|o| !is_static(&o.descriptor))
    {
        return Err(invalid(format!(
            "the body needs static shapes, not {:?}",
            operand.descriptor.shape
        )));
    }

    let inputs = &body.graph.input_operands;
    let given = states.len() + sequences.len() + captures.len();
    if inputs.len() != given {
        return Err(invalid(format!(
            "the body has {} inputs for {given} states, sequences and captures",
            inputs.len()
        )));
    }
    let operand = |&id: &u32| {
        let found = body.graph.operand(id);
        found.ok_or_else(|| invalid(format!("the body has no operand {id}")))
    };
    let inputs: Vec<_> = inputs.iter().map(operand).collect::<Result<_, _>>()?;
    let (state_inputs, rest) = inputs.split_at(states.len());
    let (slices, capture_inputs) = rest.split_at(sequences.len());
    for (i, (state, input)) in states.iter().zip(state_inputs).enumerate() {
        check(
            "state",
            i,
            (state.data_type, &state.shape),
            &input.descriptor,
        )?;
    }
    for (i, (sequence, input)) in sequences.iter().zip(slices).enumerate() {
        if sequence.shape.first() != Some(&Dimension::Static(steps)) {
            return Err(invalid(format!(
                "sequence {i} has shape {:?}, not {steps} steps like sequence 0",
                sequence.shape
            )));
        }
        let step = (sequence.data_type, &sequence.shape[1..]);
        check("a step of sequence", i, step, &input.descriptor)?;
    }
    for (i, (capture, input)) in captures.iter().zip(capture_inputs).enumerate() {
        check(
            "capture",
            i,
            (capture.data_type, &capture.shape),
            &input.descriptor,
        )?;
    }

    let mut seen = std::collections::HashSet::new();
    for id in &body.outputs {
        let computed = body
            .graph
            .operations
            .iter()
            .any(|op| op.outputs().contains(id));
        if !computed || !seen.insert(id) {
            return Err(invalid(format!(
                "body output {id} is not the output of an operation, or is listed twice"
            )));
        }
    }
    let outputs: Vec<_> = body.outputs.iter().map(operand).collect::<Result<_, _>>()?;
    if outputs.len() < states.len() {
        return Err(invalid(format!(
            "the body returns {} operands for {} states",
            outputs.len(),
            states.len()
        )));
    }
    let (next, stacked) = outputs.split_at(states.len());
    for (i, (state, next)) in states.iter().zip(next).enumerate() {
        check(
            "state",
            i,
            (state.data_type, &state.shape),
            &next.descriptor,
        )?;
    }
    let states = next.iter().map(|operand| operand.descriptor.clone());
    let stacked = stacked.iter().map(|operand| {
        let mut descriptor = operand.descriptor.clone();
        descriptor.shape.insert(0, Dimension::Static(steps));
        descriptor
    });
    Ok((steps, states.chain(stacked).collect()))
}

/// Replaces every `scan` by one copy of its body per step, with `slice` and `reshape` for the
/// sequences and `concat` for the stacked outputs. The operands of `graph` keep their ids.
pub fn unroll(graph: &GraphInfo) -> Result<GraphInfo, GraphError> {
    let mut unrolled = graph.clone();
    for operation in std::mem::take(&mut unrolled.operations) {
        match operation {
            Operation::Scan {
                states,
                sequences,
                captures,
                body,
                outputs,
                ..
            } => unroll_one(
                &mut unrolled,
                [&states, &sequences, &captures],
                &body,
                &outputs,
            )?,
            operation => unrolled.operations.push(operation),
        }
    }
    Ok(unrolled)
}

/// Appends an operand that some operation of `graph` computes.
fn intermediate(graph: &mut GraphInfo, descriptor: OperandDescriptor) -> u32 {
    graph.operands.push(Operand {
        kind: OperandKind::Intermediate,
        descriptor,
        name: None,
    });
    graph.operands.len() as u32 - 1
}

fn reshape(graph: &mut GraphInfo, input: u32, output: u32) {
    let shape = graph.operands[output as usize]
        .descriptor
        .static_or_max_shape();
    graph.operations.push(Operation::Reshape {
        input,
        new_shape: shape.into_iter().map(MLDimension::Static).collect(),
        options: Some(Default::default()),
        outputs: vec![output],
    });
}

/// [`infer`] for operands of `graph`.
fn infer_in(
    graph: &GraphInfo,
    operands: [&[u32]; 3],
    body: &ScanBody,
) -> Result<(u32, Vec<OperandDescriptor>), GraphError> {
    let find = |&id: &u32| graph.operand(id).map(|operand| &operand.descriptor);
    let missing = || invalid("an input operand does not exist".into());
    let descriptors = |ids: &[u32]| -> Result<Vec<_>, GraphError> {
        ids.iter().map(|id| find(id).ok_or_else(missing)).collect()
    };
    let [states, sequences, captures] = operands.map(descriptors);
    infer(&states?, &sequences?, &captures?, body)
}

/// Copies the constants of `body` into `graph` and maps their ids.
fn copy_constants(graph: &mut GraphInfo, body: &GraphInfo, ids: &mut HashMap<u32, u32>) {
    let mut constants: Vec<_> = body.constant_operand_ids_to_handles.iter().collect();
    constants.sort_unstable_by_key(|&(&id, _)| id);
    for (&id, data) in constants {
        let constant = graph.operands.len() as u32;
        graph.operands.push(Operand {
            name: None,
            ..body.operands[id as usize].clone()
        });
        let handles = &mut graph.constant_operand_ids_to_handles;
        handles.insert(constant, data.clone());
        ids.insert(id, constant);
    }
}

/// Copies the operations of `body` into `graph`. `ids` maps the operands of `body` that already
/// have a counterpart, and gets the others.
fn copy_operations(
    graph: &mut GraphInfo,
    body: &GraphInfo,
    ids: &mut HashMap<u32, u32>,
) -> Result<(), GraphError> {
    for operation in &body.operations {
        for &output in operation.outputs() {
            ids.entry(output).or_insert_with(|| {
                intermediate(graph, body.operands[output as usize].descriptor.clone())
            });
        }
        let mut operation = operation.clone();
        for id in operation.operand_ids_mut() {
            let copy = ids.get(id).copied();
            *id = copy.ok_or_else(|| invalid(format!("body operand {id} has no value")))?;
        }
        graph.operations.push(operation);
    }
    Ok(())
}

fn unroll_one(
    graph: &mut GraphInfo,
    [states, sequences, captures]: [&[u32]; 3],
    body: &ScanBody,
    outputs: &[u32],
) -> Result<(), GraphError> {
    let (steps, inferred) = infer_in(graph, [states, sequences, captures], body)?;
    if inferred.len() != outputs.len() {
        return Err(invalid(format!(
            "{} outputs for {} results of the body",
            outputs.len(),
            inferred.len()
        )));
    }
    let step_graph = unroll(&body.graph)?;
    let inputs = &step_graph.input_operands;
    let (final_states, stacked) = outputs.split_at(states.len());
    let (next_states, step_outputs) = body.outputs.split_at(states.len());

    // Body operand -> operand of `graph`: constants and captures are the same in every step.
    let mut shared: HashMap<u32, u32> = HashMap::new();
    let first_capture = states.len() + sequences.len();
    shared.extend(
        inputs[first_capture..]
            .iter()
            .copied()
            .zip(captures.iter().copied()),
    );
    copy_constants(graph, &step_graph, &mut shared);

    let mut current = states.to_vec();
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); stacked.len()];
    for step in 0..steps {
        let mut ids = shared.clone();
        ids.extend(inputs.iter().copied().zip(current.iter().copied()));
        for (&sequence, &input) in sequences.iter().zip(&inputs[states.len()..]) {
            let mut descriptor = graph.operands[sequence as usize].descriptor.clone();
            descriptor.shape[0] = Dimension::Static(1);
            let sizes = descriptor.static_or_max_shape();
            let mut starts = vec![0; sizes.len()];
            starts[0] = step;
            let row = intermediate(graph, descriptor);
            graph.operations.push(Operation::Slice {
                input: sequence,
                starts,
                sizes: sizes.into_iter().map(MLDimension::Static).collect(),
                options: Some(Default::default()),
                outputs: vec![row],
            });
            let slice = intermediate(
                graph,
                step_graph.operands[input as usize].descriptor.clone(),
            );
            reshape(graph, row, slice);
            ids.insert(input, slice);
        }
        if step + 1 == steps {
            ids.extend(
                next_states
                    .iter()
                    .copied()
                    .zip(final_states.iter().copied()),
            );
        }
        copy_operations(graph, &step_graph, &mut ids)?;
        current = next_states.iter().map(|id| ids[id]).collect();
        for ((rows, &output), &stack) in rows.iter_mut().zip(step_outputs).zip(stacked) {
            let row = if steps == 1 {
                stack
            } else {
                let mut descriptor = graph.operands[stack as usize].descriptor.clone();
                descriptor.shape[0] = Dimension::Static(1);
                intermediate(graph, descriptor)
            };
            reshape(graph, ids[&output], row);
            rows.push(row);
        }
    }
    if steps > 1 {
        for (rows, &stack) in rows.into_iter().zip(stacked) {
            graph.operations.push(Operation::Concat {
                inputs: rows,
                axis: 0,
                options: Some(Default::default()),
                outputs: vec![stack],
            });
        }
    }
    Ok(())
}

/// One step of a `scan` in the form that a counted loop runs, for a device whose loop only
/// carries variables. The loop variables come first, both in the inputs and in `outputs`: the
/// int32 step number of shape `[1]`, the states, and the stacked outputs, of which every step
/// writes one row. The other inputs are the whole sequences and the captures.
#[cfg_attr(not(feature = "coreml-converter"), allow(dead_code))]
pub(crate) fn counted_body(
    outer: &GraphInfo,
    [states, sequences, captures]: [&[u32]; 3],
    body: &ScanBody,
) -> Result<(u32, ScanBody), GraphError> {
    let (steps, results) = infer_in(outer, [states, sequences, captures], body)?;
    let stacked = &results[states.len()..];
    let int32 = |shape: &[u32]| OperandDescriptor {
        data_type: DataType::Int32,
        shape: crate::graph::to_dimension_vector(shape),
        pending_permutation: Vec::new(),
    };
    let mut graph = GraphInfo::default();
    let mut inputs = |name: &str, descriptors: Vec<&OperandDescriptor>| -> Vec<u32> {
        let input = |(i, descriptor): (usize, &OperandDescriptor)| {
            graph.operands.push(Operand {
                kind: OperandKind::Input,
                descriptor: descriptor.clone(),
                name: Some(format!("{name}_{i}")),
            });
            let id = graph.operands.len() as u32 - 1;
            graph.input_operands.push(id);
            id
        };
        descriptors.into_iter().enumerate().map(input).collect()
    };
    let of = |ids: &[u32]| -> Vec<&OperandDescriptor> {
        let descriptor = |&id: &u32| &outer.operands[id as usize].descriptor;
        ids.iter().map(descriptor).collect()
    };
    let step = inputs("step", vec![&int32(&[1])])[0];
    let current = inputs("current", of(states));
    let stacks = inputs("stack", stacked.iter().collect());
    let whole = inputs("sequence", of(sequences));
    let shared = inputs("capture", of(captures));

    let looped = states.len() + sequences.len();
    let (looped, captured) = body.graph.input_operands.split_at(looped);
    let (state_inputs, slices) = looped.split_at(states.len());
    let mut ids: HashMap<u32, u32> = HashMap::new();
    ids.extend(state_inputs.iter().copied().zip(current));
    ids.extend(captured.iter().copied().zip(shared));
    copy_constants(&mut graph, &body.graph, &mut ids);
    for (&input, sequence) in slices.iter().zip(whole) {
        let slice = body.graph.operands[input as usize].descriptor.clone();
        let mut row = slice.clone();
        row.shape.insert(0, Dimension::Static(1));
        let row = intermediate(&mut graph, row);
        graph.operations.push(Operation::Gather {
            input: sequence,
            indices: step,
            batch_dimensions: None,
            options: Some(Default::default()),
            outputs: vec![row],
        });
        let slice = intermediate(&mut graph, slice);
        reshape(&mut graph, row, slice);
        ids.insert(input, slice);
    }
    copy_operations(&mut graph, &body.graph, &mut ids)?;

    let one = graph.operands.len() as u32;
    graph.operands.push(Operand {
        kind: OperandKind::Constant,
        descriptor: int32(&[1]),
        name: None,
    });
    let data = ConstantData {
        data: 1i32.to_le_bytes().to_vec(),
        label: None,
    };
    graph.constant_operand_ids_to_handles.insert(one, data);
    let next = intermediate(&mut graph, int32(&[1]));
    graph.operations.push(Operation::Add {
        a: step,
        b: one,
        options: Some(Default::default()),
        outputs: vec![next],
    });

    let (next_states, step_outputs) = body.outputs.split_at(states.len());
    let mut outputs = vec![next];
    outputs.extend(next_states.iter().map(|id| ids[id]));
    for ((stack, output), descriptor) in stacks.into_iter().zip(step_outputs).zip(stacked) {
        let index = intermediate(&mut graph, int32(&[1, 1]));
        reshape(&mut graph, step, index);
        let mut row = descriptor.clone();
        row.shape[0] = Dimension::Static(1);
        let row = intermediate(&mut graph, row);
        reshape(&mut graph, ids[output], row);
        let written = intermediate(&mut graph, descriptor.clone());
        graph.operations.push(Operation::ScatterND {
            input: stack,
            indices: index,
            updates: row,
            options: Some(Default::default()),
            outputs: vec![written],
        });
        outputs.push(written);
    }
    for (position, &id) in outputs.iter().enumerate() {
        let operand = &mut graph.operands[id as usize];
        operand.kind = OperandKind::Output;
        operand.name = Some(format!("next_{position}"));
    }
    graph.output_operands = outputs.clone();
    graph.output_operands.sort_unstable();
    Ok((steps, ScanBody { graph, outputs }))
}
