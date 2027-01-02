//! Values of the functions the Neural Engine approximates, in a graph Core ML runs there.
#![cfg(all(
    target_os = "macos",
    feature = "coreml-runtime",
    feature = "coreml-export"
))]

use half::f16;
use rustnn::backend_selection::Backend;
use rustnn::mlcontext::{
    CoremlCompileRoute, MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands,
    MLNamedTensors, MLOperand, MLOperandDescriptor, MLPowerPreference, MLTensorDescriptor,
    RustNNOptions,
};
use rustnn::operator_enums::MLOperandDataType::Float16;
use rustnn::operator_options::MLEluOptions;

const CHANNELS: usize = 2048;
const WIDTH: usize = (1 << 16) / CHANNELS;

type Build = fn(&mut MLGraphBuilder, MLOperand) -> MLOperand;

struct Function {
    name: &'static str,
    build: Build,
    exact: fn(f64) -> f64,
    /// Distance in float16 values. The WebNN conformance tests allow it for each operation.
    tolerance: u32,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `x` times the normal distribution function, by the continued fraction of its tail from 2 on.
fn gelu(x: f64) -> f64 {
    let t = x.abs();
    let density = (-t * t / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let tail = if t > 2.0 {
        density / (1..=200).rev().fold(t, |c, k| t + f64::from(k) / c)
    } else {
        let mut term = t;
        let mut sum = t;
        for k in 1..60 {
            term *= t * t / f64::from(2 * k + 1);
            sum += term;
        }
        0.5 - density * sum
    };
    x.max(0.0) - if t.is_finite() { t * tail } else { 0.0 }
}

const FUNCTIONS: [Function; 6] = [
    Function {
        name: "sigmoid",
        build: |b, x| b.sigmoid(x).unwrap(),
        exact: sigmoid,
        tolerance: 10,
    },
    Function {
        name: "gelu",
        build: |b, x| b.gelu(x).unwrap(),
        exact: gelu,
        tolerance: 18,
    },
    Function {
        name: "elu",
        build: |b, x| b.elu(x).unwrap(),
        exact: |x| if x > 0.0 { x } else { x.exp_m1() },
        tolerance: 18,
    },
    Function {
        name: "elu with alpha",
        build: |b, x| {
            let options = MLEluOptions {
                alpha: -2.5,
                ..Default::default()
            };
            b.elu_with_options(x, options).unwrap()
        },
        exact: |x| if x > 0.0 { x } else { -2.5 * x.exp_m1() },
        tolerance: 18,
    },
    Function {
        name: "softplus",
        build: |b, x| b.softplus(x).unwrap(),
        exact: |x| x.max(0.0) + (-x.abs()).exp().ln_1p(),
        tolerance: 18,
    },
    // Two operations, so their tolerances add up. Core ML has a function of its own for them.
    Function {
        name: "x sigmoid(x)",
        build: |b, x| {
            let y = b.sigmoid(x).unwrap();
            b.mul(x, y).unwrap()
        },
        exact: |x| {
            if x == f64::NEG_INFINITY {
                0.0
            } else {
                x * sigmoid(x)
            }
        },
        tolerance: 20,
    },
];

fn bytes(values: impl Iterator<Item = f16>) -> Vec<u8> {
    values.flat_map(f16::to_le_bytes).collect()
}

/// The position of a value among the float16 values in increasing order; the zeros share one.
fn position(value: f16) -> i32 {
    let magnitude = i32::from(value.to_bits() & 0x7fff);
    if value.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

/// The results of every function for `values` on the Neural Engine, and `None` where Core ML does
/// not run the graph there. Two convolutions on a branch of their own come with them: Core ML gives
/// the Neural Engine no graph of a file without such work.
fn on_neural_engine(values: &[f16], extensions: RustNNOptions) -> Option<Vec<Vec<f16>>> {
    let options = MLContextOptions::new(MLPowerPreference::LowPower, true)
        .with_rustnn_options(extensions)
        .with_rustnn_backend_hint(Backend::Coreml);
    let mut context = MLContext::create(&options).unwrap();
    let [channels, width] = [CHANNELS as u64, WIDTH as u64];
    let shape = vec![1, channels, 1, width];
    let reversed = bytes((0..CHANNELS * CHANNELS).map(|i| {
        let (row, column) = (i / CHANNELS, i % CHANNELS);
        f16::from_f32(f32::from(u8::from(row + column == CHANNELS - 1)))
    }));

    let mut builder = MLGraphBuilder::new(&mut context).unwrap();
    let descriptor = MLOperandDescriptor::new(Float16, shape.clone());
    let x = builder.input("x", &descriptor).unwrap();
    let descriptor = MLOperandDescriptor::new(Float16, vec![channels, channels, 1, 1]);
    let mut work = x;
    for _ in 0..2 {
        let filter = builder.constant_from_slice(&descriptor, &reversed).unwrap();
        work = builder.conv2d(work, filter).unwrap();
    }
    let mut outputs = MLNamedOperands::from([("work", work)]);
    for function in &FUNCTIONS {
        outputs.insert(function.name, (function.build)(&mut builder, x));
    }
    let mut graph = builder.build(&outputs).unwrap();
    // Core ML gives no plan for a cached bundle; the uncached routes come first and check it.
    if let Some(Ok(plan)) = graph.rustnn_coreml_compute_plan()
        && !plan
            .iter()
            .filter(|p| p.operator.contains("conv"))
            .all(|p| p.preferred == Some("ane"))
    {
        return None;
    }

    let descriptor = MLTensorDescriptor::new(Float16, shape);
    let input = context.create_tensor(&descriptor.to_writable()).unwrap();
    context
        .write_tensor(&input, &bytes(values.iter().copied()))
        .unwrap();
    let names = FUNCTIONS.iter().map(|function| function.name);
    let tensors: Vec<_> = std::iter::once("work")
        .chain(names)
        .map(|name| {
            let tensor = context.create_tensor(&descriptor.to_readable()).unwrap();
            (name, tensor)
        })
        .collect();
    let mut outputs = MLNamedTensors::new();
    for (name, tensor) in &tensors {
        outputs.insert(*name, tensor);
    }
    let inputs = MLNamedTensors::from([("x", &input)]);
    context.dispatch(&mut graph, &inputs, &outputs).unwrap();
    let results = tensors.iter().skip(1).map(|(_, tensor)| {
        let mut result = vec![0; 2 * values.len()];
        context.read_tensor(tensor, &mut result).unwrap();
        let values = result.chunks_exact(2);
        values.map(|y| f16::from_le_bytes([y[0], y[1]])).collect()
    });
    Some(results.collect())
}

/// On an M4 Max, Core ML's own functions are further off for 1,749 to 31,508 of the values, `softplus`
/// and `x sigmoid(x)` only from a compiled file.
#[test]
fn functions_are_accurate_on_the_neural_engine_for_every_float16_value() {
    let values: Vec<f16> = (0..=u16::MAX)
        .map(f16::from_bits)
        .map(|x| if x.is_nan() { f16::ZERO } else { x })
        .collect();
    let in_memory = RustNNOptions::default();
    let mut exported = RustNNOptions::default();
    exported.coreml.compile_route = CoremlCompileRoute::RustExport;
    let directory = tempfile::tempdir().unwrap();
    let mut cached = exported.clone();
    cached.coreml.compiled_bundle_cache = Some(directory.path().to_path_buf());
    let routes = [
        ("in memory", in_memory),
        ("exported", exported),
        ("cached", cached),
    ];
    let mut failures = Vec::new();
    for (route, options) in routes {
        let Some(results) = on_neural_engine(&values, options) else {
            eprintln!("skipped: Core ML does not run this graph on a Neural Engine here");
            return;
        };
        for (function, results) in FUNCTIONS.iter().zip(results) {
            let off: Vec<_> = values
                .iter()
                .zip(results)
                .filter_map(|(&x, y)| {
                    let exact = f16::from_f64((function.exact)(x.to_f64()));
                    let distance = position(y).abs_diff(position(exact));
                    (y.is_nan() || distance > function.tolerance).then_some((distance, x, y, exact))
                })
                .collect();
            if let Some((distance, x, y, exact)) = off.iter().max_by_key(|(distance, ..)| distance)
            {
                failures.push(format!(
                    "{route}, {}: {} values are off, by up to {distance} ULP: {y} at {x}, not {exact}",
                    function.name,
                    off.len()
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
