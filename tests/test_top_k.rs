//! topK (draft, webnn PR 987) through the public MLContext API on every runtime of this build.
//!
//! Fixtures with unambiguous values compare values and indices exactly on every backend.
//! Tie and NaN fixtures only assert what the draft guarantees (the selected value multiset
//! and that each index points at its value), because their order is implementation-defined.
//! CoreML also runs a sweep of shapes in float16 and float32 for every compute-unit request.

#![cfg(any(
    feature = "burn-cpu-runtime",
    feature = "onnx-runtime",
    feature = "migraphx-runtime",
    all(feature = "coreml-runtime", target_vendor = "apple")
))]

use half::f16;
use rustnn::backend_selection::Backend;
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands, MLNamedTensors,
    MLOperandDescriptor, MLPowerPreference, MLTensorDescriptor,
};
use rustnn::operator_enums::MLOperandDataType;
use rustnn::operator_options::MLTopKOptions;

fn backends() -> Vec<Backend> {
    let mut backends = Vec::new();
    if cfg!(feature = "burn-cpu-runtime") {
        backends.push(Backend::BurnCpu);
    }
    // The ONNX Runtime library is located through ORT_DYLIB_PATH.
    if cfg!(feature = "onnx-runtime") && std::env::var_os("ORT_DYLIB_PATH").is_some() {
        backends.push(Backend::Onnx);
    }
    if cfg!(all(feature = "coreml-runtime", target_vendor = "apple")) {
        backends.push(Backend::Coreml);
    }
    // Without the variable MIGraphX may still be installed, but nothing says a GPU is.
    if cfg!(feature = "migraphx-runtime") && std::env::var_os("MIGRAPHX_DYLIB_PATH").is_some() {
        backends.push(Backend::Migraphx);
    }
    backends
}

struct TopK {
    values: Vec<f32>,
    indices: Vec<i32>,
    shape: Vec<u64>,
}

fn run_top_k(
    backend: Backend,
    shape: &[u64],
    data: &[f32],
    k: u32,
    options: MLTopKOptions,
) -> TopK {
    let context_options =
        MLContextOptions::new(MLPowerPreference::Default, backend == Backend::Migraphx)
            .with_rustnn_backend_hint(backend);
    let mut context = MLContext::create(&context_options).expect("context");
    assert_eq!(context.rustnn_backend(), backend);
    run_in(
        &mut context,
        MLOperandDataType::Float32,
        shape,
        data,
        k,
        options,
    )
}

/// Runs one topK of `float` values, float32 or float16, and returns the values widened.
fn run_in(
    context: &mut MLContext,
    float: MLOperandDataType,
    shape: &[u64],
    data: &[f32],
    k: u32,
    options: MLTopKOptions,
) -> TopK {
    let half = float == MLOperandDataType::Float16;
    let mut builder = MLGraphBuilder::new(context).expect("builder");
    let descriptor = MLOperandDescriptor::new(float, shape.to_vec());
    let x = builder.input("x", &descriptor).expect("input");
    let selected = builder.top_k_with_options(x, k, options).expect("topK");
    assert_eq!(selected.len(), 2);
    let mut graph_outputs = MLNamedOperands::new();
    graph_outputs.insert("values", selected[0]);
    graph_outputs.insert("indices", selected[1]);
    let out_shape = builder
        .rustnn_operand_shape(selected[0])
        .expect("values shape");
    assert_eq!(
        builder
            .rustnn_operand_shape(selected[1])
            .expect("indices shape"),
        out_shape
    );
    assert_eq!(
        builder.rustnn_operand_data_type(selected[0]).unwrap(),
        float
    );
    assert_eq!(
        builder.rustnn_operand_data_type(selected[1]).unwrap(),
        MLOperandDataType::Int32
    );
    let mut graph = builder.build(&graph_outputs).expect("build");
    drop(builder);

    let x_tensor = context
        .create_tensor(&MLTensorDescriptor::new(float, shape.to_vec()).to_writable())
        .unwrap();
    let values_tensor = context
        .create_tensor(&MLTensorDescriptor::new(float, out_shape.clone()).to_readable())
        .unwrap();
    let indices_tensor = context
        .create_tensor(
            &MLTensorDescriptor::new(MLOperandDataType::Int32, out_shape.clone()).to_readable(),
        )
        .unwrap();
    if half {
        let data: Vec<f16> = data.iter().map(|&v| f16::from_f32(v)).collect();
        context.write_tensor(&x_tensor, &data).unwrap();
    } else {
        context.write_tensor(&x_tensor, data).unwrap();
    }
    let mut inputs = MLNamedTensors::new();
    inputs.insert("x", &x_tensor);
    let mut outputs = MLNamedTensors::new();
    outputs.insert("values", &values_tensor);
    outputs.insert("indices", &indices_tensor);
    context
        .dispatch(&mut graph, &inputs, &outputs)
        .expect("dispatch");

    let count = out_shape.iter().product::<u64>() as usize;
    let mut values = vec![0f32; count];
    let mut indices = vec![0i32; count];
    if half {
        let mut read = vec![f16::ZERO; count];
        context.read_tensor(&values_tensor, &mut read).unwrap();
        values = read.into_iter().map(f16::to_f32).collect();
    } else {
        context.read_tensor(&values_tensor, &mut values).unwrap();
    }
    context.read_tensor(&indices_tensor, &mut indices).unwrap();
    TopK {
        values,
        indices,
        shape: out_shape,
    }
}

#[test]
fn router_logits_select_top_two_experts_per_token() {
    // [tokens = 3, experts = 5], no equal scores within a token.
    let logits = [
        0.1, 2.5, -1.0, 0.7, 1.9, //
        -3.0, -0.5, -0.25, -4.0, -2.0, //
        9.0, 8.0, 7.0, 6.0, 5.0,
    ];
    for backend in backends() {
        let out = run_top_k(backend, &[3, 5], &logits, 2, MLTopKOptions::default());
        assert_eq!(out.shape, [3, 2], "{backend:?}");
        assert_eq!(out.indices, [1, 4, 2, 1, 0, 1], "{backend:?}");
        assert_eq!(out.values, [2.5, 1.9, -0.25, -0.5, 9.0, 8.0], "{backend:?}");
    }
}

#[test]
fn axis_and_ascending_options_are_honoured() {
    // [2, 3, 2]: select the 2 smallest along axis 1.
    let data = [
        5.0, -1.0, 3.0, 4.0, 1.0, 0.5, //
        10.0, 30.0, 20.0, 10.5, 15.0, 20.5,
    ];
    let options = MLTopKOptions {
        axis: Some(1),
        ascending: true,
        ..Default::default()
    };
    for backend in backends() {
        let out = run_top_k(backend, &[2, 3, 2], &data, 2, options.clone());
        assert_eq!(out.shape, [2, 2, 2], "{backend:?}");
        assert_eq!(out.indices, [2, 0, 1, 2, 0, 1, 2, 2], "{backend:?}");
        assert_eq!(
            out.values,
            [1.0, -1.0, 3.0, 0.5, 10.0, 10.5, 15.0, 20.5],
            "{backend:?}"
        );
    }
}

#[test]
fn k_equal_to_axis_size_sorts() {
    let data = [3.0, -2.0, 8.0, 0.0, 1.5, 7.0];
    for backend in backends() {
        let out = run_top_k(backend, &[6], &data, 6, MLTopKOptions::default());
        assert_eq!(out.indices, [2, 5, 0, 4, 3, 1], "{backend:?}");
        assert_eq!(out.values, [8.0, 7.0, 3.0, 1.5, 0.0, -2.0], "{backend:?}");
    }
}

#[test]
fn ties_keep_the_value_multiset_and_index_value_consistency() {
    // Experts 1, 3 and 4 tie for second place; which of them wins is implementation-defined.
    let logits = [0.5, 1.0, 4.0, 1.0, 1.0, -2.0];
    for backend in backends() {
        let out = run_top_k(backend, &[1, 6], &logits, 3, MLTopKOptions::default());
        assert_eq!(out.values, [4.0, 1.0, 1.0], "{backend:?}");
        assert_eq!(out.indices[0], 2, "{backend:?}");
        let mut seen = std::collections::HashSet::new();
        for (&index, &value) in out.indices.iter().zip(&out.values) {
            assert_eq!(logits[index as usize], value, "{backend:?}");
            assert!(seen.insert(index), "{backend:?} repeated index {index}");
        }
    }
}

#[test]
fn nan_scores_keep_index_value_consistency() {
    let logits = [0.5, f32::NAN, 4.0, 1.0];
    for backend in backends() {
        let out = run_top_k(backend, &[4], &logits, 2, MLTopKOptions::default());
        let mut seen = std::collections::HashSet::new();
        for (&index, &value) in out.indices.iter().zip(&out.values) {
            let source = logits[index as usize];
            assert!(
                source == value || (source.is_nan() && value.is_nan()),
                "{backend:?}: index {index} does not point at {value}"
            );
            assert!(seen.insert(index), "{backend:?} repeated index {index}");
        }
    }
}

#[test]
fn invalid_k_and_axis_are_rejected_at_build_time() {
    for backend in backends() {
        let context_options = MLContextOptions::new(MLPowerPreference::Default, false)
            .with_rustnn_backend_hint(backend);
        let mut context = MLContext::create(&context_options).expect("context");
        let mut builder = MLGraphBuilder::new(&mut context).expect("builder");
        let descriptor = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4, 8]);
        let x = builder.input("x", &descriptor).expect("input");
        assert!(builder.top_k(x, 0).is_err());
        assert!(builder.top_k(x, 9).is_err());
        let bad_axis = MLTopKOptions {
            axis: Some(2),
            ..Default::default()
        };
        assert!(builder.top_k_with_options(x, 1, bad_axis).is_err());
        assert!(builder.top_k(x, 8).is_ok());
    }
}

/// Core ML plans `topk` for the GPU and the Neural Engine as well as the CPU, each with a kernel
/// of its own. Every shape runs in both float types under every compute-unit request.
#[cfg(all(feature = "coreml-runtime", target_vendor = "apple"))]
mod coreml_compute_units {
    use super::*;

    fn contexts() -> [(&'static str, MLContext<'static>); 3] {
        [
            ("cpu", false, MLPowerPreference::Default),
            ("gpu", true, MLPowerPreference::HighPerformance),
            ("npu", true, MLPowerPreference::LowPower),
        ]
        .map(|(name, accelerated, power)| {
            let options =
                MLContextOptions::new(power, accelerated).with_rustnn_backend_hint(Backend::Coreml);
            (name, MLContext::create(&options).expect("context"))
        })
    }

    /// Checks one selection against a sort of every slice along the axis: the values, in order,
    /// and that the indices of a slice are distinct and point at those values.
    fn check(what: &str, shape: &[u64], data: &[f32], k: usize, axis: usize, ascending: bool) {
        let options = MLTopKOptions {
            axis: Some(axis as u32),
            ascending,
            ..Default::default()
        };
        let size = shape[axis] as usize;
        let inner: usize = shape[axis + 1..].iter().product::<u64>() as usize;
        let outer: usize = shape[..axis].iter().product::<u64>() as usize;
        for (unit, context) in &mut contexts() {
            for float in [MLOperandDataType::Float32, MLOperandDataType::Float16] {
                let label = format!("{what} {shape:?} k={k} axis={axis} {unit} {float:?}");
                let out = run_in(context, float, shape, data, k as u32, options.clone());
                let mut expected_shape = shape.to_vec();
                expected_shape[axis] = k as u64;
                assert_eq!(out.shape, expected_shape, "{label}");
                for slice in 0..outer * inner {
                    let (o, i) = (slice / inner, slice % inner);
                    let source: Vec<f32> = (0..size)
                        .map(|j| data[(o * size + j) * inner + i])
                        .collect();
                    let at = |j: usize| (o * k + j) * inner + i;
                    let values: Vec<f32> = (0..k).map(|j| out.values[at(j)]).collect();
                    let indices: Vec<i32> = (0..k).map(|j| out.indices[at(j)]).collect();
                    let mut seen = std::collections::HashSet::new();
                    for (&index, &value) in indices.iter().zip(&values) {
                        let found = source.get(index as usize).copied();
                        assert!(
                            found == Some(value)
                                || (value.is_nan() && found.is_some_and(f32::is_nan)),
                            "{label}: index {index} does not point at {value} in {source:?}"
                        );
                        assert!(seen.insert(index), "{label}: index {index} repeats");
                    }
                    if source.iter().any(|v| v.is_nan()) {
                        continue; // Which side a NaN sorts to is implementation-defined.
                    }
                    let mut sorted = source;
                    sorted.sort_unstable_by(f32::total_cmp);
                    if !ascending {
                        sorted.reverse();
                    }
                    assert_eq!(values, sorted[..k], "{label}");
                }
            }
        }
    }

    /// Distinct multiples of 1/4, exact in float16, in a scrambled order.
    fn distinct(count: usize) -> Vec<f32> {
        let step = (count / 3 + 1..).find(|&s| gcd(s, count) == 1).unwrap();
        (0..count)
            .map(|i| ((i * step) % count) as f32 / 4.0 - count as f32 / 8.0)
            .collect()
    }

    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 { a } else { gcd(b, a % b) }
    }

    #[test]
    fn every_axis_direction_and_k() {
        let shapes: [&[u64]; 4] = [&[7], &[5, 32], &[3, 6, 4], &[2, 3, 5, 4]];
        for shape in shapes {
            let data = distinct(shape.iter().product::<u64>() as usize);
            for axis in 0..shape.len() {
                let size = shape[axis] as usize;
                for k in [1, size.div_ceil(2), size] {
                    for ascending in [false, true] {
                        check("distinct", shape, &data, k, axis, ascending);
                    }
                }
            }
        }
    }

    /// The router shapes of the MoE examples: k of the experts for every token.
    #[test]
    fn router_shapes() {
        for (tokens, experts, k) in [(1, 32, 8), (64, 32, 8), (16, 256, 8)] {
            let data = distinct(tokens * experts);
            check(
                "router",
                &[tokens as u64, experts as u64],
                &data,
                k,
                1,
                false,
            );
        }
    }

    #[test]
    fn ties() {
        let equal = vec![1.5; 24];
        let few: Vec<f32> = (0..24).map(|i| (i % 3) as f32).collect();
        for data in [&equal, &few] {
            for k in [1, 3, 8] {
                for ascending in [false, true] {
                    check("ties", &[3, 8], data, k, 1, ascending);
                }
            }
        }
    }

    #[test]
    fn nan_and_infinities() {
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        let data = [
            0.5, nan, 4.0, 1.0, -2.0, 3.0, //
            nan, nan, 1.0, nan, nan, nan, //
            inf, -inf, 0.0, 7.0, -7.0, 1.0,
        ];
        for k in [1, 2, 6] {
            for ascending in [false, true] {
                check("nan", &[3, 6], &data, k, 1, ascending);
            }
        }
    }
}
