//! An expert layer returns the same values on every device whether or not rustnn changes its form.
#![cfg(all(target_os = "macos", feature = "coreml-runtime"))]

use half::f16;
use rustnn::backend_selection::Backend;
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands, MLNamedTensors, MLOperand,
    MLOperandDescriptor, MLPowerPreference, MLTensorDescriptor,
};
use rustnn::mlcontextoptions::RustNNOptions;
use rustnn::operator_enums::MLOperandDataType;
use rustnn::operator_options::{MLDimension, MLGatherOptions, MLReduceOptions, MLTransposeOptions};

const EXPERTS: usize = 16;
const K: usize = 4;
const DIM: usize = 64;
const HIDDEN: usize = 128;
/// No token chooses this expert, and its output overflows float16.
const UNUSED: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Written {
    /// The matrices of the chosen experts for every token.
    Chosen,
    /// Every expert for every token.
    All,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Device {
    Cpu,
    Gpu,
    NeuralEngine,
}

fn context(device: Device, rewrite: bool) -> MLContext<'static> {
    let mut rustnn = RustNNOptions::default();
    rustnn.coreml.rewrite_expert_layers = rewrite;
    let power = match device {
        Device::NeuralEngine => MLPowerPreference::LowPower,
        _ => MLPowerPreference::Default,
    };
    let options = MLContextOptions::new(power, device != Device::Cpu)
        .with_rustnn_options(rustnn)
        .with_rustnn_backend_hint(Backend::Coreml);
    MLContext::create(&options).unwrap()
}

fn descriptor(data_type: MLOperandDataType, shape: &[usize]) -> MLOperandDescriptor {
    MLOperandDescriptor::new(data_type, shape.iter().map(|&d| d as u64).collect())
}

fn dims(shape: &[usize]) -> Vec<MLDimension> {
    let dimension = |&d: &usize| MLDimension::Static(d as u32);
    shape.iter().map(dimension).collect()
}

/// Values between -1 and 1 that do not repeat within a matrix.
fn noise(seed: usize, at: usize) -> f32 {
    let value = (at as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (seed as u64) << 32;
    let value = (value ^ value >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (value >> 40) as f32 / (1 << 23) as f32 - 1.0
}

fn run(device: Device, written: Written, tokens: usize, quantized: bool, rewrite: bool) -> Run {
    let mut context = context(device, rewrite);
    let mut builder = MLGraphBuilder::new(&mut context).unwrap();
    let x = descriptor(MLOperandDataType::Float16, &[tokens, DIM]);
    let x = builder.input("x", &x).unwrap();

    // The router works in float32. The last input is 1 and keeps one expert out.
    let router: Vec<u8> = (0..DIM * EXPERTS)
        .flat_map(|at| {
            let keeps_out = at / EXPERTS == DIM - 1 && at % EXPERTS == UNUSED;
            let value = if keeps_out { -100.0 } else { noise(1, at) };
            value.to_le_bytes()
        })
        .collect();
    let router_type = descriptor(MLOperandDataType::Float32, &[DIM, EXPERTS]);
    let router = builder.constant_from_bytes(&router_type, router).unwrap();
    let wide = builder.cast(x, MLOperandDataType::Float32).unwrap();
    let scores = builder.matmul(wide, router).unwrap();
    let chosen = builder.top_k(scores, K as u32).unwrap();
    let weights = builder.softmax(chosen[0], 1).unwrap();
    let weights = builder.cast(weights, MLOperandDataType::Float16).unwrap();
    let ids = chosen[1];

    let stack = |builder: &mut MLGraphBuilder, seed, inputs: usize, outputs: usize| {
        let shape = [EXPERTS, inputs, outputs];
        let scale = |expert| if expert == UNUSED { 400.0 } else { 0.2 };
        let values = (0..EXPERTS * inputs * outputs).map(|at| noise(seed, at));
        let block = inputs * outputs;
        let float = MLOperandDataType::Float16;
        let bytes = |values: Vec<f32>| -> Vec<u8> {
            let values = values.into_iter().map(f16::from_f32);
            values.flat_map(|v| v.to_le_bytes()).collect()
        };
        let stack = if quantized {
            let values = values.map(|v| (v * 127.0) as i8 as u8).collect();
            let stored = descriptor(MLOperandDataType::Int8, &shape);
            let stored = builder.constant_from_bytes(&stored, values).unwrap();
            let scales = (0..EXPERTS * outputs).map(|at| scale(at / outputs) / 127.0);
            let scales = bytes(scales.collect());
            let shape = descriptor(float, &[EXPERTS, 1, outputs]);
            let scales = builder.constant_from_bytes(&shape, scales).unwrap();
            builder.dequantize_linear(stored, scales).unwrap()
        } else {
            let values = values.enumerate().map(|(at, v)| v * scale(at / block));
            let values = bytes(values.collect());
            let shape = descriptor(float, &shape);
            builder.constant_from_bytes(&shape, values).unwrap()
        };
        match written {
            Written::Chosen => builder.gather(stack, ids).unwrap(),
            Written::All => stack,
        }
    };
    let rows = match written {
        Written::Chosen => builder.reshape(x, dims(&[tokens, 1, 1, DIM])).unwrap(),
        Written::All => x,
    };
    let gate = stack(&mut builder, 2, DIM, HIDDEN);
    let up = stack(&mut builder, 3, DIM, HIDDEN);
    let down = stack(&mut builder, 4, HIDDEN, DIM);
    let gate = builder.matmul(rows, gate).unwrap();
    let up = builder.matmul(rows, up).unwrap();
    let sigmoid = builder.sigmoid(gate).unwrap();
    let silu = builder.mul(gate, sigmoid).unwrap();
    let hidden = builder.mul(silu, up).unwrap();
    let out = builder.matmul(hidden, down).unwrap();
    let selected = match written {
        Written::Chosen => builder.reshape(out, dims(&[tokens, K, DIM])).unwrap(),
        Written::All => select(&mut builder, out, ids, tokens),
    };
    let weights = builder.reshape(weights, dims(&[tokens, K, 1])).unwrap();
    let scaled = builder.mul(selected, weights).unwrap();
    let over_experts = MLReduceOptions {
        axes: Some(vec![1]),
        ..Default::default()
    };
    let y = builder
        .reduce_sum_with_options(scaled, over_experts)
        .unwrap();
    let mut outputs = MLNamedOperands::new();
    outputs.insert("y", y);
    let mut graph = builder.build(&outputs).unwrap();
    drop(builder);

    let convolutions = match graph.rustnn_coreml_compute_plan() {
        Some(Ok(plan)) => Some(plan.iter().filter(|p| p.operator.contains("conv")).count()),
        _ => None,
    };
    let mut tensor = |readable, writable| {
        let shape = vec![tokens as u64, DIM as u64];
        let mut descriptor = MLTensorDescriptor::new(MLOperandDataType::Float16, shape);
        descriptor.set_readable(readable);
        descriptor.set_writable(writable);
        context.create_tensor(&descriptor).unwrap()
    };
    let (input, output) = (tensor(false, true), tensor(true, false));
    let values: Vec<f16> = (0..tokens * DIM)
        .map(|at| {
            if at % DIM == DIM - 1 {
                1.0
            } else {
                noise(5, at)
            }
        })
        .map(f16::from_f32)
        .collect();
    context.write_tensor(&input, &values).unwrap();
    let mut inputs = MLNamedTensors::new();
    inputs.insert("x", &input);
    let mut outputs = MLNamedTensors::new();
    outputs.insert("y", &output);
    context.dispatch(&mut graph, &inputs, &outputs).unwrap();
    let mut y = vec![f16::ZERO; tokens * DIM];
    context.read_tensor(&output, &mut y).unwrap();
    Run {
        y: y.into_iter().map(f16::to_f32).collect(),
        convolutions,
    }
}

struct Run {
    y: Vec<f32>,
    /// Convolutions in Core ML's compute plan, where it gives one.
    convolutions: Option<usize>,
}

fn select(
    builder: &mut MLGraphBuilder,
    out: MLOperand,
    ids: MLOperand,
    tokens: usize,
) -> MLOperand {
    let by_token = MLTransposeOptions {
        permutation: vec![1, 0, 2],
        ..Default::default()
    };
    let out = builder.transpose_with_options(out, by_token).unwrap();
    let index = builder.reshape(ids, dims(&[tokens, K, 1])).unwrap();
    let index = builder.expand(index, dims(&[tokens, K, DIM])).unwrap();
    let along = MLGatherOptions {
        axis: 1,
        ..Default::default()
    };
    builder
        .gather_elements_with_options(out, index, along)
        .unwrap()
}

#[test]
fn a_rewritten_layer_returns_the_same_values() {
    for quantized in [false, true] {
        for tokens in [1, 16] {
            let expected = run(Device::Cpu, Written::Chosen, tokens, quantized, false).y;
            let largest = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(largest > 0.05 && largest.is_finite(), "{largest}");
            for device in [Device::Cpu, Device::Gpu, Device::NeuralEngine] {
                for written in [Written::Chosen, Written::All] {
                    let what = format!("{device:?}, {written:?}, {tokens} tokens, {quantized}");
                    let run = run(device, written, tokens, quantized, true);
                    for (at, (a, b)) in expected.iter().zip(&run.y).enumerate() {
                        let error = (a - b).abs() / largest;
                        assert!(error < 5e-3, "{what}: {b} at {at}, not {a}");
                    }
                    let form = device == Device::NeuralEngine && cfg!(target_arch = "aarch64");
                    if let Some(convolutions) = run.convolutions {
                        assert_eq!(
                            convolutions > 0,
                            form,
                            "{what}: {convolutions} convolutions"
                        );
                    }
                }
            }
        }
    }
}
