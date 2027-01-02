//! The forms that [`find`] accepts, graphs that only resemble them, and the values of every
//! rewrite, computed by a small interpreter.

use super::*;
use crate::mlcontext::{MLNamedOperands, MLOperand, MLOperandDescriptor};
use crate::mlgraphbuilder::MLGraphBuilder;
use crate::operator_enums::MLOperandDataType;
use crate::operator_options::MLTopKOptions;

type Builder = MLGraphBuilder<'static, 'static>;

/// What a test layer looks like.
#[derive(Clone, Copy, Debug)]
struct Shape {
    tokens: usize,
    experts: usize,
    k: usize,
    dim: usize,
    hidden: usize,
}

const SHAPE: Shape = Shape {
    tokens: 3,
    experts: 5,
    k: 2,
    dim: 4,
    hidden: 6,
};

/// How a graph computes the layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Written {
    /// `gather` of the matrices, `matmul` with rows.
    Gather,
    /// The same with the outputs first in the matrices, and columns.
    GatherColumns,
    /// `gather` of the matrices, and a `matmul` with the weights as the sum.
    GatherMatmulSum,
    /// Every expert, then `gatherElements`.
    AllGathered,
    /// Every expert with the outputs first in the matrices, then `gatherElements`.
    AllGatheredColumns,
    /// Every expert, times the weights scattered over zeros.
    AllScattered,
}

const WRITTEN: [Written; 6] = [
    Written::Gather,
    Written::GatherColumns,
    Written::GatherMatmulSum,
    Written::AllGathered,
    Written::AllGatheredColumns,
    Written::AllScattered,
];

impl Written {
    fn form(self) -> Form {
        match self {
            Self::Gather | Self::GatherColumns | Self::GatherMatmulSum => Form::Chosen,
            Self::AllGathered | Self::AllGatheredColumns | Self::AllScattered => Form::All,
        }
    }

    fn outputs_first(self) -> bool {
        matches!(self, Self::GatherColumns | Self::AllGatheredColumns)
    }
}

/// The function between the matrices of an expert.
#[derive(Clone, Copy, Debug)]
enum Body {
    /// `down(relu(up(x)))`
    Relu,
    /// `down(silu(gate(x)) * up(x))`
    SwiGlu,
    /// `down(a * tanh(gate(x) / a) * sigmoid(gate(x)) * b * tanh(up(x) / b))`
    Bounded,
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn values(&mut self, count: usize) -> Vec<f32> {
        let value = |random: &mut Self| (random.next() % 2001) as f32 / 1000.0 - 1.0;
        (0..count).map(|_| value(self)).collect()
    }

    fn of<T: Copy>(&mut self, options: &[T]) -> T {
        options[(self.next() % options.len() as u64) as usize]
    }
}

fn recorder() -> Builder {
    MLGraphBuilder::new_uncompiled()
}

fn constant(builder: &mut Builder, shape: &[usize], values: &[f32]) -> MLOperand {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    stored(builder, MLOperandDataType::Float32, shape, bytes)
}

fn stored(
    builder: &mut Builder,
    data_type: MLOperandDataType,
    shape: &[usize],
    bytes: Vec<u8>,
) -> MLOperand {
    let descriptor = descriptor(data_type, shape);
    builder.constant_from_bytes(&descriptor, bytes).unwrap()
}

fn descriptor(data_type: MLOperandDataType, shape: &[usize]) -> MLOperandDescriptor {
    MLOperandDescriptor::new(data_type, shape.iter().map(|&d| d as u64).collect())
}

fn reshape(builder: &mut Builder, x: MLOperand, shape: &[usize]) -> MLOperand {
    builder.reshape(x, dimensions(shape)).unwrap()
}

fn transpose(builder: &mut Builder, x: MLOperand, permutation: &[u32]) -> MLOperand {
    let options = MLTransposeOptions {
        permutation: permutation.to_vec(),
        ..Default::default()
    };
    builder.transpose_with_options(x, options).unwrap()
}

fn sum(builder: &mut Builder, x: MLOperand, axes: &[u32], keep_dimensions: bool) -> MLOperand {
    let options = MLReduceOptions {
        axes: Some(axes.to_vec()),
        keep_dimensions,
        ..Default::default()
    };
    builder.reduce_sum_with_options(x, options).unwrap()
}

fn finish(mut builder: Builder, outputs: &[(&str, MLOperand)]) -> GraphInfo {
    let mut named = MLNamedOperands::new();
    for &(name, operand) in outputs {
        named.insert(name, operand);
    }
    builder.finish_graph_info(&named).unwrap()
}

/// The matrices of all experts, as float32 or as 8-bit values with one scale per output.
fn matrices(
    builder: &mut Builder,
    random: &mut Random,
    [experts, inputs, outputs]: [usize; 3],
    outputs_first: bool,
    quantized: bool,
) -> MLOperand {
    let order = |a, b| if outputs_first { [b, a] } else { [a, b] };
    let [rows, columns] = order(inputs, outputs);
    let count = experts * inputs * outputs;
    if !quantized {
        let values = random.values(count);
        return constant(builder, &[experts, rows, columns], &values);
    }
    let bytes = (0..count).map(|_| random.next() as u8).collect();
    let shape = [experts, rows, columns];
    let values = stored(builder, MLOperandDataType::Int8, &shape, bytes);
    let [rows, columns] = order(1, outputs);
    let scales: Vec<f32> = (0..experts * outputs)
        .map(|_| (random.next() % 100 + 1) as f32 / 10000.0)
        .collect();
    let scale = constant(builder, &[experts, rows, columns], &scales);
    builder.dequantize_linear(values, scale).unwrap()
}

struct Layer {
    shape: Shape,
    written: Written,
    body: Body,
    quantized: bool,
}

/// `x [tokens, dim]`, and the ids and weights `[tokens, k]` of a softmax router.
fn routed(builder: &mut Builder, random: &mut Random, shape: Shape) -> [MLOperand; 3] {
    let Shape {
        tokens,
        experts,
        k,
        dim,
        ..
    } = shape;
    let x = descriptor(MLOperandDataType::Float32, &[tokens, dim]);
    let x = builder.input("x", &x).unwrap();
    let router = constant(builder, &[dim, experts], &random.values(dim * experts));
    let scores = builder.matmul(x, router).unwrap();
    let chosen = builder.top_k(scores, k as u32).unwrap();
    let weights = builder.softmax(chosen[0], 1).unwrap();
    [x, chosen[1], weights]
}

/// The output `[tokens, dim]` of the experts.
fn experts(
    builder: &mut Builder,
    random: &mut Random,
    layer: &Layer,
    [x, ids, weights]: [MLOperand; 3],
) -> MLOperand {
    let Shape {
        tokens,
        experts,
        k,
        dim,
        hidden,
    } = layer.shape;
    let written = layer.written;
    let columns = written.outputs_first();
    let gathered = written.form() == Form::Chosen;
    let rows = match (gathered, columns) {
        (true, false) => reshape(builder, x, &[tokens, 1, 1, dim]),
        (true, true) => reshape(builder, x, &[tokens, 1, dim, 1]),
        (false, false) => x,
        (false, true) => transpose(builder, x, &[1, 0]),
    };
    let mut product = |builder: &mut Builder, rows, inputs, outputs| {
        let sizes = [experts, inputs, outputs];
        let mut stack = matrices(builder, random, sizes, columns, layer.quantized);
        if gathered {
            stack = builder.gather(stack, ids).unwrap();
        }
        if columns {
            builder.matmul(stack, rows).unwrap()
        } else {
            builder.matmul(rows, stack).unwrap()
        }
    };
    let inner = match layer.body {
        Body::Relu => {
            let up = product(builder, rows, dim, hidden);
            builder.relu(up).unwrap()
        }
        Body::SwiGlu => {
            let gate = product(builder, rows, dim, hidden);
            let up = product(builder, rows, dim, hidden);
            let sigmoid = builder.sigmoid(gate).unwrap();
            let silu = builder.mul(gate, sigmoid).unwrap();
            builder.mul(silu, up).unwrap()
        }
        Body::Bounded => {
            let gate = product(builder, rows, dim, hidden);
            let up = product(builder, rows, dim, hidden);
            let bounded = |builder: &mut Builder, x, bound: f32| {
                let bound = constant(builder, &[1], &[bound]);
                let share = builder.div(x, bound).unwrap();
                let tanh = builder.tanh(share).unwrap();
                builder.mul(tanh, bound).unwrap()
            };
            let (gate_bounded, up) = (bounded(builder, gate, 1.5), bounded(builder, up, 2.5));
            let sigmoid = builder.sigmoid(gate).unwrap();
            let opened = builder.mul(gate_bounded, sigmoid).unwrap();
            builder.mul(opened, up).unwrap()
        }
    };
    let out = product(builder, inner, hidden, dim);
    let along = |axis| MLGatherOptions {
        axis,
        ..Default::default()
    };
    match written {
        Written::Gather | Written::GatherColumns => {
            let out = reshape(builder, out, &[tokens, k, dim]);
            let weights = reshape(builder, weights, &[tokens, k, 1]);
            let scaled = builder.mul(out, weights).unwrap();
            sum(builder, scaled, &[1], false)
        }
        Written::GatherMatmulSum => {
            let out = reshape(builder, out, &[tokens, k, dim]);
            let weights = reshape(builder, weights, &[tokens, 1, k]);
            let y = builder.matmul(weights, out).unwrap();
            reshape(builder, y, &[tokens, dim])
        }
        Written::AllGathered | Written::AllGatheredColumns => {
            let order = if columns { [2, 0, 1] } else { [1, 0, 2] };
            let out = transpose(builder, out, &order);
            let index = reshape(builder, ids, &[tokens, k, 1]);
            let wide = dimensions(&[tokens, k, dim]);
            let index = builder.expand(index, wide).unwrap();
            let out = builder
                .gather_elements_with_options(out, index, along(1))
                .unwrap();
            let weights = reshape(builder, weights, &[tokens, k, 1]);
            let scaled = builder.mul(weights, out).unwrap();
            sum(builder, scaled, &[1], false)
        }
        Written::AllScattered => {
            let zeros = constant(builder, &[tokens, experts], &vec![0.0; tokens * experts]);
            let options = MLScatterOptions {
                axis: 1,
                ..Default::default()
            };
            let shares = builder
                .scatter_elements_with_options(zeros, ids, weights, options)
                .unwrap();
            let shares = transpose(builder, shares, &[1, 0]);
            let shares = reshape(builder, shares, &[experts, tokens, 1]);
            let scaled = builder.mul(out, shares).unwrap();
            let y = sum(builder, scaled, &[0], true);
            reshape(builder, y, &[tokens, dim])
        }
    }
}

fn graph(random: &mut Random, layer: &Layer) -> GraphInfo {
    let mut builder = recorder();
    let routing = routed(&mut builder, random, layer.shape);
    let y = experts(&mut builder, random, layer, routing);
    finish(builder, &[("y", y)])
}

fn filters(experts_per_filter: usize, shape: Shape) -> Form {
    Form::Convolutions {
        largest_filter: experts_per_filter * shape.dim * shape.hidden * 4,
        most_channels: 1 << 20,
    }
}

/// A tensor of the interpreter, whatever its type in the graph.
#[derive(Clone, Debug)]
struct Tensor {
    shape: Vec<usize>,
    data: Vec<f64>,
}

impl Tensor {
    fn strides(&self) -> Vec<usize> {
        let mut strides = vec![1; self.shape.len()];
        for axis in (1..self.shape.len()).rev() {
            strides[axis - 1] = strides[axis] * self.shape[axis];
        }
        strides
    }

    /// The element at `index`, which may have more dimensions or go past a dimension of size 1.
    fn at(&self, index: &[usize]) -> f64 {
        let index = &index[index.len() - self.shape.len()..];
        let places = index.iter().zip(&self.shape).zip(self.strides());
        let offset: usize = places
            .map(|((&i, &size), stride)| if size == 1 { 0 } else { i * stride })
            .sum();
        self.data[offset]
    }

    fn generate(shape: &[usize], mut value: impl FnMut(&[usize]) -> f64) -> Self {
        let mut index = vec![0; shape.len()];
        let mut data = Vec::new();
        for _ in 0..shape.iter().product() {
            data.push(value(&index));
            for axis in (0..shape.len()).rev() {
                index[axis] += 1;
                if index[axis] < shape[axis] {
                    break;
                }
                index[axis] = 0;
            }
        }
        let shape = shape.to_vec();
        Self { shape, data }
    }
}

fn read_constant(graph: &GraphInfo, id: u32) -> Vec<f64> {
    let data = &graph.constant_operand_ids_to_handles[&id].data;
    match graph.operands[id as usize].descriptor.data_type {
        DataType::Float32 => {
            let values = data.chunks_exact(4);
            values
                .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())))
                .collect()
        }
        DataType::Int8 => data.iter().map(|&b| f64::from(b as i8)).collect(),
        other => panic!("no constant of type {other:?} in these tests"),
    }
}

/// Runs a graph on `x` and returns `y`. Also checks that every operand is written before it is
/// read and has the shape that its descriptor says.
fn run(graph: &GraphInfo, x: &[f32]) -> Vec<f64> {
    let shape = |id: u32| static_shape(&graph.operands[id as usize]).unwrap();
    let mut values: HashMap<u32, Tensor> = HashMap::new();
    for &id in graph.constant_operand_ids_to_handles.keys() {
        let (shape, data) = (shape(id), read_constant(graph, id));
        values.insert(id, Tensor { shape, data });
    }
    let data = x.iter().map(|&v| f64::from(v)).collect();
    let input = graph.input_operands[0];
    let shape_x = shape(input);
    values.insert(
        input,
        Tensor {
            shape: shape_x,
            data,
        },
    );
    for operation in &graph.operations {
        let inputs: Vec<&Tensor> = operation
            .input_operands()
            .iter()
            .map(|id| {
                values.get(id).unwrap_or_else(|| {
                    panic!("{} reads {id} before it is set", operation.op_type())
                })
            })
            .collect();
        let outputs = operation.output_operands();
        let results = evaluate(operation, &inputs, &shape(outputs[0]));
        for (&id, result) in outputs.iter().zip(results) {
            assert_eq!(result.shape, shape(id), "shape of {}", operation.op_type());
            values.insert(id, result);
        }
    }
    values[&graph.output_operands[0]].data.clone()
}

fn evaluate(operation: &Operation, inputs: &[&Tensor], shape: &[usize]) -> Vec<Tensor> {
    let unary = |f: &dyn Fn(f64) -> f64| Tensor {
        shape: inputs[0].shape.clone(),
        data: inputs[0].data.iter().map(|&x| f(x)).collect(),
    };
    let binary = |f: &dyn Fn(f64, f64) -> f64| {
        Tensor::generate(shape, |i| f(inputs[0].at(i), inputs[1].at(i)))
    };
    let result = match operation {
        Operation::Relu { .. } => unary(&|x| x.max(0.0)),
        Operation::Sigmoid { .. } => unary(&|x| 1.0 / (1.0 + (-x).exp())),
        Operation::Tanh { .. } => unary(&f64::tanh),
        Operation::Add { .. } => binary(&|a, b| a + b),
        Operation::Mul { .. } => binary(&|a, b| a * b),
        Operation::Div { .. } => binary(&|a, b| a / b),
        Operation::Equal { .. } => binary(&|a, b| f64::from(a == b)),
        Operation::Where { .. } => Tensor::generate(shape, |i| {
            inputs[if inputs[0].at(i) != 0.0 { 1 } else { 2 }].at(i)
        }),
        Operation::DequantizeLinear {
            zero_point: None, ..
        } => binary(&|value, scale| value * scale),
        Operation::Expand { .. } => Tensor::generate(shape, |i| inputs[0].at(i)),
        Operation::Reshape { .. } => Tensor {
            shape: shape.to_vec(),
            data: inputs[0].data.clone(),
        },
        Operation::Transpose { options, .. } => {
            let permutation = permutation(options.as_ref(), shape.len());
            Tensor::generate(shape, |i| {
                let mut source = vec![0; i.len()];
                for (&axis, &at) in permutation.iter().zip(i) {
                    source[axis as usize] = at;
                }
                inputs[0].at(&source)
            })
        }
        Operation::Slice { starts, .. } => Tensor::generate(shape, |i| {
            let source: Vec<usize> = i.iter().zip(starts).map(|(i, &s)| i + s as usize).collect();
            inputs[0].at(&source)
        }),
        Operation::Softmax { axis, .. } => {
            let (x, axis) = (inputs[0], *axis as usize);
            Tensor::generate(shape, |i| {
                let mut other = i.to_vec();
                let total: f64 = (0..x.shape[axis])
                    .map(|at| {
                        other[axis] = at;
                        x.at(&other).exp()
                    })
                    .sum();
                x.at(i).exp() / total
            })
        }
        Operation::ReduceSum { options, .. } => {
            let x = inputs[0];
            let options = options.as_ref().unwrap();
            let axes = options.axes.clone().unwrap();
            let kept = |axis: &usize| !axes.contains(&(*axis as u32));
            let mut data = vec![0.0; shape.iter().product()];
            let names: Vec<usize> = (0..x.shape.len()).filter(kept).collect();
            let output: Vec<usize> = names.iter().map(|&axis| x.shape[axis]).collect();
            Tensor::generate(&x.shape, |i| {
                let at = names
                    .iter()
                    .zip(&output)
                    .fold(0, |at, (&axis, size)| at * size + i[axis]);
                data[at] += x.at(i);
                0.0
            });
            Tensor {
                shape: shape.to_vec(),
                data,
            }
        }
        Operation::Matmul { .. } => {
            let (a, b) = (inputs[0], inputs[1]);
            let inner = *a.shape.last().unwrap();
            let last = shape.len() - 1;
            Tensor::generate(shape, |i| {
                let (mut left, mut right) = (i.to_vec(), i.to_vec());
                (0..inner)
                    .map(|at| {
                        left[last] = at;
                        right[last - 1] = at;
                        a.at(&left) * b.at(&right)
                    })
                    .sum()
            })
        }
        Operation::Gather { .. } => {
            let (x, ids) = (inputs[0], inputs[1]);
            Tensor::generate(shape, |i| {
                let (place, rest) = i.split_at(ids.shape.len());
                let mut source = vec![ids.at(place) as usize];
                source.extend(rest);
                x.at(&source)
            })
        }
        Operation::GatherElements { options, .. } => {
            let axis = options.as_ref().map_or(0, |options| options.axis) as usize;
            Tensor::generate(shape, |i| {
                let mut source = i.to_vec();
                source[axis] = inputs[1].at(i) as usize;
                inputs[0].at(&source)
            })
        }
        Operation::ScatterElements { options, .. } => {
            let axis = options.as_ref().map_or(0, |options| options.axis) as usize;
            let mut result = inputs[0].clone();
            let strides = result.strides();
            Tensor::generate(&inputs[1].shape, |i| {
                let mut target = i.to_vec();
                target[axis] = inputs[1].at(i) as usize;
                let at: usize = target.iter().zip(&strides).map(|(i, s)| i * s).sum();
                result.data[at] = inputs[2].at(i);
                0.0
            });
            result
        }
        Operation::Conv2d { options, .. } => {
            let (x, filter) = (inputs[0], inputs[1]);
            let groups = options.as_ref().map_or(1, |options| options.groups) as usize;
            let per_group = shape[1] / groups;
            assert_eq!(filter.shape[1] * groups, x.shape[1], "channels of a filter");
            assert_eq!(filter.shape[2..], [1, 1]);
            Tensor::generate(shape, |i| {
                let group = i[1] / per_group * filter.shape[1];
                (0..filter.shape[1])
                    .map(|c| x.at(&[i[0], group + c, i[2], i[3]]) * filter.at(&[i[1], c, 0, 0]))
                    .sum()
            })
        }
        Operation::TopK { k, .. } => {
            let (x, k) = (inputs[0], *k as usize);
            let n = *x.shape.last().unwrap();
            let (mut values, mut ids) = (Vec::new(), Vec::new());
            for row in x.data.chunks_exact(n) {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                values.extend(order[..k].iter().map(|&i| row[i]));
                ids.extend(order[..k].iter().map(|&i| i as f64));
            }
            let tensor = |data| Tensor {
                shape: shape.to_vec(),
                data,
            };
            return vec![tensor(values), tensor(ids)];
        }
        other => panic!("the tests do not use {}", other.op_type()),
    };
    vec![result]
}

fn assert_close(expected: &[f64], actual: &[f64], what: &str) {
    assert_eq!(expected.len(), actual.len(), "{what}");
    for (at, (a, b)) in expected.iter().zip(actual).enumerate() {
        assert!((a - b).abs() < 1e-9, "{what}: {b} at {at}, not {a}");
    }
}

#[test]
fn every_form_is_found() {
    for written in WRITTEN {
        for body in [Body::Relu, Body::SwiGlu, Body::Bounded] {
            for quantized in [false, true] {
                let layer = Layer {
                    shape: SHAPE,
                    written,
                    body,
                    quantized,
                };
                let found = find(&graph(&mut Random(7), &layer));
                let [found] = found.as_slice() else {
                    panic!("{written:?} {body:?}: {} layers", found.len());
                };
                assert_eq!(
                    (found.tokens, found.experts, found.k),
                    (SHAPE.tokens, SHAPE.experts, SHAPE.k)
                );
                assert_eq!(found.written, written.form(), "{written:?}");
                let products = if matches!(body, Body::Relu) { 2 } else { 3 };
                assert_eq!(found.stacks.len(), products, "{written:?} {body:?}");
            }
        }
    }
}

/// Every written form, rewritten into every other, returns the same values, for sizes that include
/// 1 and sizes that are equal to each other.
#[test]
fn every_rewrite_returns_the_same_values() {
    let mut random = Random(1);
    for round in 0..600 {
        let experts = random.of(&[2, 3, 4, 5, 8]);
        let shape = Shape {
            tokens: random.of(&[1, 2, 3, 4, 5]),
            experts,
            k: random.of(&[1, 2, 3, 4]).min(experts),
            dim: random.of(&[1, 2, 3, 4, 5]),
            hidden: random.of(&[1, 2, 3, 4, 7]),
        };
        let layer = Layer {
            shape,
            written: random.of(&WRITTEN),
            body: random.of(&[Body::Relu, Body::SwiGlu, Body::Bounded]),
            quantized: random.of(&[false, true]),
        };
        let what = format!(
            "round {round}: {shape:?} {:?} {:?} quantized {}",
            layer.written, layer.body, layer.quantized
        );
        let graph = graph(&mut random, &layer);
        let x = random.values(shape.tokens * shape.dim);
        let expected = run(&graph, &x);
        let per_filter = random.of(&[1, 2, 3, 100]);
        for form in [Form::Chosen, Form::All, filters(per_filter, shape)] {
            let mut rewritten = graph.clone();
            let count = rewrite(&mut rewritten, |_| form);
            assert_eq!(count, usize::from(form != layer.written.form()), "{what}");
            assert_close(
                &expected,
                &run(&rewritten, &x),
                &format!("{what} to {form:?}"),
            );
        }
    }
}

/// Only what the new form needs stays in the graph.
#[test]
fn a_rewrite_leaves_nothing_behind() {
    let layer = Layer {
        shape: SHAPE,
        written: Written::Gather,
        body: Body::SwiGlu,
        quantized: true,
    };
    let mut graph = graph(&mut Random(3), &layer);
    let form = Form::Convolutions {
        largest_filter: 2 * SHAPE.dim * SHAPE.hidden,
        most_channels: 1 << 20,
    };
    assert_eq!(rewrite(&mut graph, |_| form), 1);
    let count = |op: &str| {
        let of_type = |operation: &&Operation| operation.op_type() == op;
        graph.operations.iter().filter(of_type).count()
    };
    // Five experts in filters of two: three parts with three matrices each.
    assert_eq!((count("conv2d"), count("dequantizeLinear")), (9, 9));
    assert_eq!((count("gather"), count("topK")), (0, 1));
    let read: HashSet<u32> = graph
        .operations
        .iter()
        .flat_map(Operation::all_input_operands)
        .collect();
    for id in graph.constant_operand_ids_to_handles.keys() {
        assert!(read.contains(id), "constant {id} is not read");
    }
}

#[test]
fn filters_are_of_one_size_if_more_than_half_of_the_limit_allows_it() {
    for (experts, limit, parts) in [(16, 6, 4), (16, 7, 4), (16, 4, 4), (16, 3, 8), (5, 2, 3)] {
        let layer = Layer {
            shape: Shape { experts, ..SHAPE },
            written: Written::Gather,
            body: Body::SwiGlu,
            quantized: false,
        };
        let mut graph = graph(&mut Random(3), &layer);
        let form = Form::Convolutions {
            largest_filter: limit * SHAPE.dim * SHAPE.hidden * 4,
            most_channels: 1 << 20,
        };
        assert_eq!(rewrite(&mut graph, |_| form), 1);
        let convolutions = graph.operations.iter();
        let convolutions = convolutions.filter(|operation| operation.op_type() == "conv2d");
        // Three matrices per expert.
        assert_eq!(
            convolutions.count(),
            3 * parts,
            "{experts} experts, {limit} per filter"
        );
    }
}

/// Two layers in a row, a shared expert next to the first, and the router's output in use.
#[test]
fn layers_of_one_graph_are_rewritten_together() {
    let mut random = Random(5);
    let mut builder = recorder();
    let layer = |written| Layer {
        shape: SHAPE,
        written,
        body: Body::SwiGlu,
        quantized: false,
    };
    let [x, ids, weights] = routed(&mut builder, &mut random, SHAPE);
    let y = experts(
        &mut builder,
        &mut random,
        &layer(Written::Gather),
        [x, ids, weights],
    );
    let square = [SHAPE.dim, SHAPE.dim];
    let shared = constant(&mut builder, &square, &random.values(SHAPE.dim * SHAPE.dim));
    let shared = builder.matmul(x, shared).unwrap();
    let next = builder.add(y, shared).unwrap();
    let router = [SHAPE.dim, SHAPE.experts];
    let values = random.values(SHAPE.dim * SHAPE.experts);
    let router = constant(&mut builder, &router, &values);
    let scores = builder.matmul(next, router).unwrap();
    let scores = builder.sigmoid(scores).unwrap();
    let chosen = builder.top_k(scores, SHAPE.k as u32).unwrap();
    let routing = [next, chosen[1], chosen[0]];
    let z = experts(
        &mut builder,
        &mut random,
        &layer(Written::AllGathered),
        routing,
    );
    let z = builder.add(z, next).unwrap();
    let graph = finish(builder, &[("z", z)]);
    let x = random.values(SHAPE.tokens * SHAPE.dim);
    let expected = run(&graph, &x);

    assert_eq!(find(&graph).len(), 2);
    for (form, count) in [(Form::Chosen, 1), (Form::All, 1), (filters(2, SHAPE), 2)] {
        let mut rewritten = graph.clone();
        assert_eq!(rewrite(&mut rewritten, |_| form), count);
        assert_close(&expected, &run(&rewritten, &x), &format!("{form:?}"));
    }
    let mut same = graph.clone();
    assert_eq!(rewrite(&mut same, |layer| layer.written), 0);
    assert_eq!(same.operations.len(), graph.operations.len());
}

/// An expert that no token chose does not reach the output, whatever it returns.
#[test]
fn an_unused_expert_may_overflow() {
    let layer = Layer {
        shape: SHAPE,
        written: Written::Gather,
        body: Body::Relu,
        quantized: false,
    };
    let mut random = Random(11);
    let mut graph = graph(&mut random, &layer);
    let x = random.values(SHAPE.tokens * SHAPE.dim);
    let expected = run(&graph, &x);
    let ids = {
        let mut probe = graph.clone();
        let found = find(&graph);
        probe.output_operands = vec![found[0].ids];
        run(&probe, &x)
    };
    let unused = (0..SHAPE.experts)
        .find(|&expert| !ids.contains(&(expert as f64)))
        .expect("an expert that no token chose");
    let down = find(&graph)[0].stacks[1].operand;
    let data = &mut graph
        .constant_operand_ids_to_handles
        .get_mut(&down)
        .unwrap()
        .data;
    let block = SHAPE.hidden * SHAPE.dim * 4;
    for value in data[unused * block..][..block].chunks_exact_mut(4) {
        value.copy_from_slice(&f32::NAN.to_le_bytes());
    }
    for form in [Form::All, filters(2, SHAPE)] {
        let mut rewritten = graph.clone();
        assert_eq!(rewrite(&mut rewritten, |_| form), 1);
        assert_close(&expected, &run(&rewritten, &x), &format!("{form:?}"));
    }
}

/// The pieces of a gathered layer, for the graphs that change one of them.
struct Pieces {
    builder: Builder,
    random: Random,
    x: MLOperand,
    ids: MLOperand,
    weights: MLOperand,
}

impl Pieces {
    fn new() -> Self {
        let (mut builder, mut random) = (recorder(), Random(9));
        let [x, ids, weights] = routed(&mut builder, &mut random, SHAPE);
        Self {
            builder,
            random,
            x,
            ids,
            weights,
        }
    }

    fn rows(&mut self) -> MLOperand {
        reshape(&mut self.builder, self.x, &[SHAPE.tokens, 1, 1, SHAPE.dim])
    }

    fn product(&mut self, rows: MLOperand, ids: MLOperand, sizes: [usize; 2]) -> MLOperand {
        let sizes = [SHAPE.experts, sizes[0], sizes[1]];
        let stack = matrices(&mut self.builder, &mut self.random, sizes, false, false);
        let chosen = self.builder.gather(stack, ids).unwrap();
        self.builder.matmul(rows, chosen).unwrap()
    }

    fn up(&mut self) -> MLOperand {
        let (rows, ids) = (self.rows(), self.ids);
        self.product(rows, ids, [SHAPE.dim, SHAPE.hidden])
    }

    /// The layer from its hidden values on.
    fn rest(&mut self, hidden: MLOperand) -> MLOperand {
        let out = self.product(hidden, self.ids, [SHAPE.hidden, SHAPE.dim]);
        let out = reshape(&mut self.builder, out, &[SHAPE.tokens, SHAPE.k, SHAPE.dim]);
        let scaled = self.scaled(out);
        sum(&mut self.builder, scaled, &[1], false)
    }

    fn scaled(&mut self, out: MLOperand) -> MLOperand {
        let weights = [SHAPE.tokens, SHAPE.k, 1];
        let weights = reshape(&mut self.builder, self.weights, &weights);
        self.builder.mul(out, weights).unwrap()
    }

    fn layers(self, outputs: &[(&str, MLOperand)]) -> usize {
        find(&finish(self.builder, outputs)).len()
    }
}

#[test]
fn the_pieces_make_a_layer() {
    let mut p = Pieces::new();
    let up = p.up();
    let hidden = p.builder.relu(up).unwrap();
    let y = p.rest(hidden);
    assert_eq!(p.layers(&[("y", y)]), 1);
}

#[test]
fn values_that_leave_the_layer_keep_it() {
    let mut p = Pieces::new();
    let up = p.up();
    let hidden = p.builder.relu(up).unwrap();
    let y = p.rest(hidden);
    assert_eq!(p.layers(&[("y", y), ("hidden", hidden)]), 0, "an output");

    let mut p = Pieces::new();
    let up = p.up();
    let hidden = p.builder.relu(up).unwrap();
    let y = p.rest(hidden);
    let load = p.builder.abs(up).unwrap();
    assert_eq!(p.layers(&[("y", y), ("load", load)]), 0, "another reader");
}

#[test]
fn ids_that_may_repeat_or_leave_the_range_are_refused() {
    // From outside the graph.
    let mut p = Pieces::new();
    let ids = descriptor(MLOperandDataType::Int32, &[SHAPE.tokens, SHAPE.k]);
    p.ids = p.builder.input("ids", &ids).unwrap();
    let hidden = p.up();
    let y = p.rest(hidden);
    assert_eq!(p.layers(&[("y", y)]), 0, "an input");

    // The neighbour of a chosen expert.
    let mut p = Pieces::new();
    let one = 1i32.to_le_bytes().to_vec();
    let one = stored(&mut p.builder, MLOperandDataType::Int32, &[1], one);
    p.ids = p.builder.add(p.ids, one).unwrap();
    let hidden = p.up();
    let y = p.rest(hidden);
    assert_eq!(p.layers(&[("y", y)]), 0, "ids plus one");

    // The best tokens per expert. With as many tokens as experts only the axis tells, and a row
    // of the ids may hold an expert twice.
    let mut random = Random(9);
    let shape = Shape {
        tokens: 3,
        experts: 3,
        k: 3,
        ..SHAPE
    };
    for (axis, layers) in [(1, 1), (0, 0)] {
        let mut builder = recorder();
        let scores = constant(&mut builder, &[3, 3], &random.values(9));
        let x = descriptor(MLOperandDataType::Float32, &[3, shape.dim]);
        let x = builder.input("x", &x).unwrap();
        let options = MLTopKOptions {
            axis: Some(axis),
            ..Default::default()
        };
        let best = builder.top_k_with_options(scores, 3, options).unwrap();
        let layer = Layer {
            shape,
            written: Written::Gather,
            body: Body::Relu,
            quantized: false,
        };
        let routing = [x, best[1], best[0]];
        let y = experts(&mut builder, &mut random, &layer, routing);
        let graph = finish(builder, &[("y", y)]);
        assert_eq!(find(&graph).len(), layers, "topK along {axis}");
    }
}

#[test]
fn other_reductions_are_refused() {
    type Reduce = fn(&mut Pieces, MLOperand) -> MLOperand;
    let reductions: [(&str, Reduce); 6] = [
        ("the largest", |p, out| {
            let scaled = p.scaled(out);
            let options = MLReduceOptions {
                axes: Some(vec![1]),
                ..Default::default()
            };
            p.builder.reduce_max_with_options(scaled, options).unwrap()
        }),
        ("the mean", |p, out| {
            let scaled = p.scaled(out);
            let options = MLReduceOptions {
                axes: Some(vec![1]),
                ..Default::default()
            };
            p.builder.reduce_mean_with_options(scaled, options).unwrap()
        }),
        ("no weights", |p, out| sum(&mut p.builder, out, &[1], false)),
        ("over the tokens", |p, out| {
            let scaled = p.scaled(out);
            sum(&mut p.builder, scaled, &[0], false)
        }),
        ("over the experts and the tokens", |p, out| {
            let scaled = p.scaled(out);
            sum(&mut p.builder, scaled, &[0, 1], false)
        }),
        ("over a dimension of size 1", |p, out| {
            let scaled = p.scaled(out);
            let shape = [SHAPE.tokens, SHAPE.k, 1, SHAPE.dim];
            let scaled = reshape(&mut p.builder, scaled, &shape);
            sum(&mut p.builder, scaled, &[2], false)
        }),
    ];
    for (what, reduce) in reductions {
        let mut p = Pieces::new();
        let hidden = p.up();
        let out = p.product(hidden, p.ids, [SHAPE.hidden, SHAPE.dim]);
        let out = reshape(&mut p.builder, out, &[SHAPE.tokens, SHAPE.k, SHAPE.dim]);
        let y = reduce(&mut p, out);
        assert_eq!(p.layers(&[("y", y)]), 0, "{what}");
    }
}

#[test]
fn bodies_that_mix_experts_or_tokens_are_refused() {
    type Change = fn(&mut Pieces, MLOperand) -> MLOperand;
    let changes: [(&str, Change); 6] = [
        ("softmax over the chosen experts", |p, up| {
            p.builder.softmax(up, 1).unwrap()
        }),
        ("weights before the last matrix", |p, up| {
            let weights = reshape(&mut p.builder, p.weights, &[SHAPE.tokens, SHAPE.k, 1, 1]);
            p.builder.mul(up, weights).unwrap()
        }),
        ("a vector per hidden value", |p, up| {
            let values = p.random.values(SHAPE.hidden);
            let bias = constant(&mut p.builder, &[SHAPE.hidden], &values);
            p.builder.add(up, bias).unwrap()
        }),
        ("a scalar from outside the graph", |p, up| {
            let scalar = descriptor(MLOperandDataType::Float32, &[1]);
            let scalar = p.builder.input("scalar", &scalar).unwrap();
            p.builder.mul(up, scalar).unwrap()
        }),
        ("the sum over the chosen experts", |p, up| {
            let total = sum(&mut p.builder, up, &[1], true);
            p.builder.sub(up, total).unwrap()
        }),
        ("the chosen experts in another order", |p, up| {
            let reversed = transpose(&mut p.builder, up, &[1, 0, 2, 3]);
            let shape = [SHAPE.tokens, SHAPE.k, 1, SHAPE.hidden];
            reshape(&mut p.builder, reversed, &shape)
        }),
    ];
    for (what, change) in changes {
        let mut p = Pieces::new();
        let up = p.up();
        let hidden = change(&mut p, up);
        let y = p.rest(hidden);
        assert_eq!(p.layers(&[("y", y)]), 0, "{what}");
    }
}

#[test]
fn other_uses_of_top_k_are_refused() {
    // Nearest neighbours: the weighted sum of the chosen vectors, without a matrix.
    let mut p = Pieces::new();
    let values = p.random.values(SHAPE.experts * SHAPE.dim);
    let vectors = constant(&mut p.builder, &[SHAPE.experts, SHAPE.dim], &values);
    let chosen = p.builder.gather(vectors, p.ids).unwrap();
    let scaled = p.scaled(chosen);
    let y = sum(&mut p.builder, scaled, &[1], false);
    assert_eq!(p.layers(&[("y", y)]), 0, "nearest neighbours");

    // Matrices from outside the graph, as of adapters that are loaded later.
    let mut p = Pieces::new();
    let adapters = [SHAPE.experts, SHAPE.dim, SHAPE.dim];
    let adapters = descriptor(MLOperandDataType::Float32, &adapters);
    let adapters = p.builder.input("adapters", &adapters).unwrap();
    let chosen = p.builder.gather(adapters, p.ids).unwrap();
    let rows = p.rows();
    let out = p.builder.matmul(rows, chosen).unwrap();
    let out = reshape(&mut p.builder, out, &[SHAPE.tokens, SHAPE.k, SHAPE.dim]);
    let scaled = p.scaled(out);
    let y = sum(&mut p.builder, scaled, &[1], false);
    assert_eq!(p.layers(&[("y", y)]), 0, "matrices as an input");

    // Another row per chosen expert.
    let mut p = Pieces::new();
    let rows = [SHAPE.tokens, SHAPE.k, 1, SHAPE.dim];
    let values = p.random.values(SHAPE.tokens * SHAPE.k * SHAPE.dim);
    let rows = constant(&mut p.builder, &rows, &values);
    let hidden = p.product(rows, p.ids, [SHAPE.dim, SHAPE.hidden]);
    let y = p.rest(hidden);
    assert_eq!(p.layers(&[("y", y)]), 0, "rows per expert");

    // The same, equal for all tokens.
    let mut p = Pieces::new();
    let values = p.random.values(SHAPE.k * SHAPE.dim);
    let rows = constant(&mut p.builder, &[1, SHAPE.k, 1, SHAPE.dim], &values);
    let wide = dimensions(&[SHAPE.tokens, SHAPE.k, 1, SHAPE.dim]);
    let rows = p.builder.expand(rows, wide).unwrap();
    let hidden = p.product(rows, p.ids, [SHAPE.dim, SHAPE.hidden]);
    let y = p.rest(hidden);
    assert_eq!(p.layers(&[("y", y)]), 0, "expanded rows per expert");

    // More matrices than scores.
    let mut p = Pieces::new();
    let sizes = [SHAPE.experts + 1, SHAPE.dim, SHAPE.hidden];
    let stack = matrices(&mut p.builder, &mut p.random, sizes, false, false);
    let chosen = p.builder.gather(stack, p.ids).unwrap();
    let rows = p.rows();
    let hidden = p.builder.matmul(rows, chosen).unwrap();
    let y = p.rest(hidden);
    assert_eq!(p.layers(&[("y", y)]), 0, "more matrices than scores");
}

/// A matrix quantized with a scale per input does not fit a filter with one per output.
#[test]
fn scales_per_input_rule_out_convolutions() {
    let mut p = Pieces::new();
    let sizes = [SHAPE.experts, SHAPE.dim, SHAPE.hidden];
    let bytes = vec![1; sizes.iter().product()];
    let values = stored(&mut p.builder, MLOperandDataType::Int8, &sizes, bytes);
    let scale = [SHAPE.experts, SHAPE.dim, 1];
    let scales = p.random.values(SHAPE.experts * SHAPE.dim);
    let scale = constant(&mut p.builder, &scale, &scales);
    let stack = p.builder.dequantize_linear(values, scale).unwrap();
    let chosen = p.builder.gather(stack, p.ids).unwrap();
    let rows = p.rows();
    let hidden = p.builder.matmul(rows, chosen).unwrap();
    let y = p.rest(hidden);
    let x = p.random.values(SHAPE.tokens * SHAPE.dim);
    let graph = finish(p.builder, &[("y", y)]);
    let mut rewritten = graph.clone();
    assert_eq!(rewrite(&mut rewritten, |_| filters(2, SHAPE)), 0);
    assert_eq!(rewrite(&mut rewritten, |_| Form::All), 1);
    assert_close(&run(&graph, &x), &run(&rewritten, &x), "every expert");
}

/// Weights scattered over anything but zeros give every expert a share.
#[test]
fn shares_of_every_expert_are_refused() {
    for (base, layers) in [(0.0, 1), (0.5, 0)] {
        let mut p = Pieces::new();
        let sizes = [SHAPE.experts, SHAPE.dim, SHAPE.dim];
        let stack = matrices(&mut p.builder, &mut p.random, sizes, false, false);
        let out = p.builder.matmul(p.x, stack).unwrap();
        let base = vec![base; SHAPE.tokens * SHAPE.experts];
        let base = constant(&mut p.builder, &[SHAPE.tokens, SHAPE.experts], &base);
        let options = MLScatterOptions {
            axis: 1,
            ..Default::default()
        };
        let shares = p
            .builder
            .scatter_elements_with_options(base, p.ids, p.weights, options)
            .unwrap();
        let shares = transpose(&mut p.builder, shares, &[1, 0]);
        let shares = reshape(&mut p.builder, shares, &[SHAPE.experts, SHAPE.tokens, 1]);
        let scaled = p.builder.mul(out, shares).unwrap();
        let y = sum(&mut p.builder, scaled, &[0], false);
        assert_eq!(p.layers(&[("y", y)]), layers);
    }
}
