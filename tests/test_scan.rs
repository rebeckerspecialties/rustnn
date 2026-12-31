//! `scan` (prototype for webnn issue 559) through the public MLContext API.
//!
//! Every graph runs with the loop of the backend, where it has one, and unrolled; both must
//! equal a scalar reference. Values are small integers, so every backend and float16 are exact.

#![cfg(any(
    feature = "burn-cpu-runtime",
    feature = "onnx-runtime",
    all(target_vendor = "apple", feature = "coreml-runtime")
))]

use half::f16;
use rustnn::backend_selection::Backend;
use rustnn::error::Error;
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands, MLNamedTensors, MLOperand,
    MLOperandDescriptor, MLPowerPreference, MLTensorDescriptor,
};
use rustnn::mlcontextoptions::{RustNNOptions, ScanForm};
use rustnn::mlgraphbuilder::{MLScanOutputs, MLScanStep};
use rustnn::operator_enums::MLOperandDataType;
use rustnn::operators::Operation;

type StepBuilder = MLGraphBuilder<'static, 'static>;
type Shaped = (Vec<u64>, Vec<f32>);

fn backends() -> Vec<Backend> {
    let mut backends = Vec::new();
    if cfg!(feature = "burn-cpu-runtime") {
        backends.push(Backend::BurnCpu);
    }
    // The ONNX Runtime library is located through ORT_DYLIB_PATH.
    if cfg!(feature = "onnx-runtime") && std::env::var_os("ORT_DYLIB_PATH").is_some() {
        backends.push(Backend::Onnx);
    }
    if cfg!(all(target_vendor = "apple", feature = "coreml-runtime")) {
        backends.push(Backend::Coreml);
    }
    backends
}

/// Runs a graph over float32 or float16 inputs; returns the outputs in name order.
fn run(
    backend: Backend,
    form: ScanForm,
    float: MLOperandDataType,
    inputs: &[(&str, &[u64], &[f32])],
    author: impl FnOnce(&mut MLGraphBuilder, &[MLOperand]) -> Vec<(&'static str, MLOperand)>,
) -> Vec<Shaped> {
    let half = float == MLOperandDataType::Float16;
    let mut options = RustNNOptions::default();
    options.scan_form = form;
    let options = MLContextOptions::new(MLPowerPreference::Default, false)
        .with_rustnn_backend_hint(backend)
        .with_rustnn_options(options);
    let mut context = MLContext::create(&options).expect("context");
    assert_eq!(context.rustnn_backend(), backend);

    let mut builder = MLGraphBuilder::new(&mut context).expect("builder");
    let operands: Vec<_> = inputs
        .iter()
        .map(|(name, shape, _)| {
            let descriptor = MLOperandDescriptor::new(float, shape.to_vec());
            builder.input(name, &descriptor).expect("input")
        })
        .collect();
    let mut outputs = author(&mut builder, &operands);
    outputs.sort_unstable_by_key(|&(name, _)| name);
    let shapes: Vec<_> = outputs
        .iter()
        .map(|&(_, output)| builder.rustnn_operand_shape(output).expect("shape"))
        .collect();
    let named: MLNamedOperands = outputs.iter().copied().collect();
    let mut graph = builder.build(&named).expect("build");
    drop(builder);

    let mut tensor = |shape: &[u64], readable: bool| {
        let mut descriptor = MLTensorDescriptor::new(float, shape.to_vec());
        descriptor.set_readable(readable);
        descriptor.set_writable(!readable);
        context.create_tensor(&descriptor).expect("tensor")
    };
    let input_tensors: Vec<_> = inputs.iter().map(|i| tensor(i.1, false)).collect();
    let output_tensors: Vec<_> = shapes.iter().map(|s| tensor(s, true)).collect();
    for (tensor, (_, _, values)) in input_tensors.iter().zip(inputs) {
        if half {
            let values: Vec<f16> = values.iter().map(|&v| f16::from_f32(v)).collect();
            context.write_tensor(tensor, &values).expect("write");
        } else {
            context.write_tensor(tensor, values).expect("write");
        }
    }
    let named_inputs: MLNamedTensors = inputs.iter().map(|i| i.0).zip(&input_tensors).collect();
    let named_outputs: MLNamedTensors = outputs.iter().map(|o| o.0).zip(&output_tensors).collect();
    // Twice: nothing may carry over from one dispatch to the next.
    for _ in 0..2 {
        context
            .dispatch(&mut graph, &named_inputs, &named_outputs)
            .expect("dispatch");
    }
    let read = |(shape, tensor): (Vec<u64>, _)| {
        let count = shape.iter().product::<u64>() as usize;
        let values = if half {
            let mut values = vec![f16::ZERO; count];
            context.read_tensor(tensor, &mut values).expect("read");
            values.into_iter().map(f16::to_f32).collect()
        } else {
            let mut values = vec![0f32; count];
            context.read_tensor(tensor, &mut values).expect("read");
            values
        };
        (shape, values)
    };
    shapes.into_iter().zip(&output_tensors).map(read).collect()
}

fn check(
    inputs: &[(&str, &[u64], &[f32])],
    author: impl Fn(&mut MLGraphBuilder, &[MLOperand]) -> Vec<(&'static str, MLOperand)>,
    expected: &[Shaped],
) {
    assert!(!backends().is_empty());
    for backend in backends() {
        for float in [MLOperandDataType::Float32, MLOperandDataType::Float16] {
            for form in [ScanForm::Auto, ScanForm::Loop, ScanForm::Unrolled] {
                let found = run(backend, form, float, inputs, &author);
                assert_eq!(found, expected, "{backend:?} {float:?} {form:?}");
            }
        }
    }
}

fn step(states: Vec<MLOperand>, outputs: Vec<MLOperand>) -> Result<MLScanOutputs, Error> {
    Ok(MLScanOutputs { states, outputs })
}

#[test]
fn an_affine_recurrence_carries_its_state() {
    // s = s * g[t] + x[t], y[t] = s: neither cumulativeSum nor gru expresses it.
    let (g, x) = ([2., 0., 1., 3.], [1., 2., 3., 4., 5., 6., 7., 8.]);
    let mut state = [1f32, -1.];
    let mut stacked = Vec::new();
    for t in 0..4 {
        for (i, s) in state.iter_mut().enumerate() {
            *s = *s * g[t] + x[t * 2 + i];
        }
        stacked.extend(state);
    }
    check(
        &[("g", &[4], &g), ("s", &[2], &[1., -1.]), ("x", &[4, 2], &x)],
        |builder, o| {
            let result = builder
                .scan(&[o[1]], &[o[0], o[2]], &[], |body, at: MLScanStep| {
                    let kept = body.mul(at.states[0], at.slices[0])?;
                    let next = body.add(kept, at.slices[1])?;
                    // One operand is both the next state and the step output.
                    step(vec![next], vec![next])
                })
                .expect("scan");
            vec![("final", result.states[0]), ("stacked", result.outputs[0])]
        },
        &[(vec![2], state.to_vec()), (vec![4, 2], stacked)],
    );
}

/// Enough steps for a backend that does several per iteration of its loop: 40 divide into blocks,
/// 37 do not, and 67 have neither a divisor nor a block of their own size.
#[test]
fn long_scans_keep_every_step_and_row() {
    for steps in [40usize, 37, 67] {
        let gate: Vec<f32> = (0..steps).map(|t| [1., 1., -1., 0.][t * 7 % 4]).collect();
        let x: Vec<f32> = (0..steps * 6).map(|i| (i * 5 % 13) as f32 - 6.).collect();
        let bias = [1f32, 0., -1., 2., 0., 1.];
        let mut state = [0f32, 1., 2., 3., 4., 5.];
        let initial = state;
        let mut stacked = Vec::new();
        for t in 0..steps {
            for i in 0..6 {
                state[i] = state[i] * gate[t] + x[t * 6 + i];
                stacked.push(state[i] + bias[i]);
            }
        }
        let steps = steps as u64;
        check(
            &[
                ("bias", &[2, 3], &bias),
                ("gate", &[steps, 1, 1], &gate),
                ("state", &[2, 3], &initial),
                ("x", &[steps, 2, 3], &x),
            ],
            |builder, o| {
                let scanned = builder
                    .scan(&[o[2]], &[o[1], o[3]], &[o[0]], |body, at: MLScanStep| {
                        let kept = body.mul(at.states[0], at.slices[0])?;
                        let next = body.add(kept, at.slices[1])?;
                        let shown = body.add(next, at.captures[0])?;
                        step(vec![next], vec![shown])
                    })
                    .expect("scan");
                vec![
                    ("final", scanned.states[0]),
                    ("stacked", scanned.outputs[0]),
                ]
            },
            &[(vec![2, 3], state.to_vec()), (vec![steps, 2, 3], stacked)],
        );
    }
}

#[test]
fn a_body_uses_captures_constants_and_passes_inputs_through() {
    // Delta rule: S += k^T (v - k S); W is captured, the bias is a constant of the body.
    let (k, v) = ([1., 0., 1., 1., 2., 1.], [3., 1., 2., 2., 1., 0.]);
    let w = [1f32, 2., 0., 1.];
    let mut s = [0f32; 4];
    let mut reads = Vec::new();
    for t in 0..3 {
        let (k, v) = (&k[t * 2..][..2], &v[t * 2..][..2]);
        let error = [0, 1].map(|j| v[j] - (k[0] * s[j] + k[1] * s[2 + j]));
        for i in 0..4 {
            s[i] += k[i / 2] * error[i % 2];
        }
        reads.extend([0, 1].map(|j| s[0] * w[j] + s[1] * w[2 + j] + 5.));
        reads.extend([0, 1].map(|j| s[2] * w[j] + s[3] * w[2 + j] + 5.));
    }
    check(
        &[
            ("k", &[3, 1, 2], &k),
            ("s", &[2, 2], &[0.; 4]),
            ("v", &[3, 1, 2], &v),
            ("w", &[2, 2], &w),
        ],
        |builder, o| {
            let float = builder.rustnn_operand_data_type(o[3]).unwrap();
            let result = builder
                .scan(
                    &[o[1], o[3]],
                    &[o[0], o[2]],
                    &[o[3]],
                    |body: &mut StepBuilder, at: MLScanStep| {
                        let (state, k, v) = (at.states[0], at.slices[0], at.slices[1]);
                        let read = body.matmul(k, state)?;
                        let error = body.sub(v, read)?;
                        let k_t = body.transpose(k)?;
                        let update = body.matmul(k_t, error)?;
                        let next = body.add(state, update)?;
                        let descriptor = MLOperandDescriptor::new(float, vec![2, 2]);
                        let bias = if float == MLOperandDataType::Float16 {
                            body.constant_from_vec(&descriptor, vec![f16::from_f32(5.); 4])?
                        } else {
                            body.constant_from_vec(&descriptor, vec![5f32; 4])?
                        };
                        let mixed = body.matmul(next, at.captures[0])?;
                        let mixed = body.add(mixed, bias)?;
                        // The second state never changes; the slice of k is an output as is.
                        step(vec![next, at.states[1]], vec![mixed, k])
                    },
                )
                .expect("scan");
            vec![
                ("a_final", result.states[0]),
                ("b_same", result.states[1]),
                ("c_reads", result.outputs[0]),
                ("d_keys", result.outputs[1]),
            ]
        },
        &[
            (vec![2, 2], s.to_vec()),
            (vec![2, 2], w.to_vec()),
            (vec![3, 2, 2], reads),
            (vec![3, 1, 2], k.to_vec()),
        ],
    );
}

/// `total[i] = sum of row 0..=i`, with an inner scan that sums one row.
fn nested(builder: &mut MLGraphBuilder, o: &[MLOperand]) -> Vec<(&'static str, MLOperand)> {
    let result = builder
        .scan(&[o[1]], &[o[0]], &[], |body, at: MLScanStep| {
            let inner = body.scan(&[at.states[0]], &[at.slices[0]], &[], |b, at| {
                step(vec![b.add(at.states[0], at.slices[0])?], vec![])
            })?;
            step(inner.states.clone(), inner.states)
        })
        .expect("scan");
    // Later operations read both results.
    let twice = builder
        .add(result.outputs[0], result.states[0])
        .expect("add");
    vec![("out", twice)]
}

#[test]
fn scans_nest_and_feed_later_operations() {
    check(
        &[
            ("rows", &[3, 2], &[1., 2., 3., 4., 5., 6.]),
            ("s", &[], &[1.]),
        ],
        nested,
        &[(vec![3], vec![4. + 22., 11. + 22., 22. + 22.])],
    );
}

#[test]
fn a_scan_takes_computed_operands_and_scalar_constants() {
    // s = s * scale + sum(2 x[t]) * bias from s = 1, scale = 2, bias = 3.
    check(
        &[("x", &[3, 2], &[1., 2., 3., 4., 5., 6.])],
        |builder, o| {
            let float = builder.rustnn_operand_data_type(o[0]).unwrap();
            let mut scalar = |value: f32| {
                let descriptor = MLOperandDescriptor::new(float, vec![]);
                if float == MLOperandDataType::Float16 {
                    builder.constant_from_vec(&descriptor, vec![f16::from_f32(value)])
                } else {
                    builder.constant_from_vec(&descriptor, vec![value])
                }
                .expect("constant")
            };
            let (state, scale, bias) = (scalar(1.), scalar(2.), scalar(3.));
            let doubled = builder.add(o[0], o[0]).unwrap();
            let bias = builder.identity(bias).unwrap();
            let result = builder
                .scan(
                    &[state],
                    &[doubled],
                    &[scale, bias],
                    |body, at: MLScanStep| {
                        let sum = body.reduce_sum(at.slices[0])?;
                        let added = body.mul(sum, at.captures[1])?;
                        let kept = body.mul(at.states[0], at.captures[0])?;
                        let next = body.add(kept, added)?;
                        step(vec![next], vec![at.states[0]])
                    },
                )
                .expect("scan");
            vec![("final", result.states[0]), ("seen", result.outputs[0])]
        },
        &[(vec![], vec![230.]), (vec![3], vec![1., 20., 82.])],
    );
}

/// One graph of four steps takes prompts of any length: chunks hand the state on, and a mask
/// keeps the state unchanged in the unused steps of the last one.
#[test]
fn chunks_with_a_mask_cover_every_length() {
    const CHUNK: usize = 4;
    let author = |builder: &mut MLGraphBuilder, o: &[MLOperand]| {
        let descriptor = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1]);
        let zero = builder.constant_from_vec(&descriptor, vec![0f32]).unwrap();
        let result = builder
            .scan(&[o[0]], &[o[1], o[2]], &[zero], |body, at: MLScanStep| {
                let doubled = body.add(at.states[0], at.states[0])?;
                let next = body.add(doubled, at.slices[1])?;
                let used = body.greater(at.slices[0], at.captures[0])?;
                step(vec![body.where_(used, next, at.states[0])?], vec![])
            })
            .expect("scan");
        vec![("next", result.states[0])]
    };
    for backend in backends() {
        for form in [ScanForm::Auto, ScanForm::Loop, ScanForm::Unrolled] {
            for length in 1..=9usize {
                let prompt: Vec<f32> = (1..=length).map(|token| token as f32).collect();
                let expected = prompt.iter().fold(0f32, |state, token| 2. * state + token);
                let mut state = vec![0f32];
                for tokens in prompt.chunks(CHUNK) {
                    let mut x = [99f32; CHUNK];
                    let mut used = [0f32; CHUNK];
                    x[..tokens.len()].copy_from_slice(tokens);
                    used[..tokens.len()].fill(1.);
                    let inputs: [(&str, &[u64], &[f32]); 3] = [
                        ("state", &[1], &state),
                        ("used", &[CHUNK as u64, 1], &used),
                        ("x", &[CHUNK as u64, 1], &x),
                    ];
                    let float = MLOperandDataType::Float32;
                    state = run(backend, form, float, &inputs, author).remove(0).1;
                }
                assert_eq!(state, [expected], "{backend:?} {form:?} {length}");
            }
        }
    }
}

#[test]
fn one_step_is_the_body_alone() {
    check(
        &[("rows", &[1, 2], &[1., 2.]), ("s", &[], &[1.])],
        nested,
        &[(vec![1], vec![8.])],
    );
}

#[test]
fn invalid_scans_are_rejected_at_build_time() {
    let descriptor =
        |shape: &[u64]| MLOperandDescriptor::new(MLOperandDataType::Float32, shape.to_vec());
    let mut builder = MLGraphBuilder::new_uncompiled();
    let state = builder.input("s", &descriptor(&[2])).unwrap();
    let x = builder.input("x", &descriptor(&[4, 2])).unwrap();
    let short = builder.input("short", &descriptor(&[3, 2])).unwrap();
    let scalar = builder.input("scalar", &descriptor(&[])).unwrap();
    let mut message = |sequences: &[MLOperand], grow: bool, drop_state: bool| {
        let result = builder.scan(&[state], sequences, &[], |body, at: MLScanStep| {
            let next = if grow {
                body.concat(&[at.states[0], at.states[0]], 0)?
            } else {
                body.identity(at.states[0])?
            };
            step(if drop_state { vec![] } else { vec![next] }, vec![next])
        });
        rustnn::error::format_error_chain(&result.expect_err("must be rejected"))
    };
    for (sequences, grow, drop_state, expected) in [
        (vec![], false, false, "at least one sequence"),
        (vec![scalar], false, false, "static leading dimension"),
        (vec![x, short], false, false, "not 4 steps like sequence 0"),
        (vec![x], true, false, "state 0 is"),
        (vec![x], false, true, "returns 0 states for 1"),
    ] {
        let found = message(&sequences, grow, drop_state);
        assert!(found.contains(expected), "{expected}: {found}");
    }
}

#[test]
fn a_scan_is_one_operation_that_survives_json_and_exports_unrolled() {
    let mut builder = MLGraphBuilder::new_uncompiled();
    let descriptor =
        |shape: &[u64]| MLOperandDescriptor::new(MLOperandDataType::Float32, shape.to_vec());
    let rows = builder.input("rows", &descriptor(&[3, 2])).unwrap();
    let state = builder.input("s", &descriptor(&[])).unwrap();
    let outputs = nested(&mut builder, &[rows, state]);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scan.webnn");
    let named: MLNamedOperands = outputs.into_iter().collect();
    builder.rustnn_save_webnn(&named, &path).unwrap();
    let graph = builder.finish_graph_info(&named).unwrap();
    let is_scan = |op: &Operation| matches!(op, Operation::Scan { .. });
    assert_eq!(
        (
            graph.operations.len(),
            graph.operations.iter().filter(|op| is_scan(op)).count()
        ),
        (2, 1)
    );

    // Import fills in default options, so compare what both write.
    let json = serde_json::to_value(&graph).unwrap();
    let back: rustnn::GraphInfo = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(serde_json::to_value(&back).unwrap(), json);
    assert!(back.operations.iter().any(is_scan));

    let unrolled = rustnn::scan::unroll(&graph).unwrap();
    assert!(!unrolled.operations.iter().any(is_scan));
    let loaded = rustnn::load_graph_from_path(&path).unwrap();
    assert_eq!(loaded.operations.len(), unrolled.operations.len());
}

#[test]
#[cfg(feature = "onnx-converter")]
fn the_onnx_model_holds_one_scan_and_shares_the_weights_of_its_body() {
    use prost::Message;
    let descriptor =
        |shape: &[u64]| MLOperandDescriptor::new(MLOperandDataType::Float32, shape.to_vec());
    let mut builder = MLGraphBuilder::new_uncompiled();
    let x = builder.input("x", &descriptor(&[9, 1, 32])).unwrap();
    let state = builder.input("s", &descriptor(&[1, 32])).unwrap();
    let scanned = builder
        .scan(&[state], &[x], &[], |body: &mut StepBuilder, at| {
            let weight = body.constant_from_vec(&descriptor(&[32, 32]), vec![0f32; 1024])?;
            let next = body.matmul(at.states[0], weight)?;
            step(vec![body.add(next, at.slices[0])?], vec![])
        })
        .unwrap();
    let graph = builder
        .finish_graph_info(&MLNamedOperands::from([("y", scanned.states[0])]))
        .unwrap();
    let registry = rustnn::ConverterRegistry::with_defaults();
    let converted = registry.convert("onnx", &graph).unwrap();
    let model = rustnn::protos::onnx::ModelProto::decode(converted.data.as_slice()).unwrap();
    let graph = model.graph.unwrap();
    let kinds: Vec<_> = graph
        .node
        .iter()
        .map(|node| node.op_type.as_str())
        .collect();
    assert_eq!(kinds, ["Scan"]);
    assert_eq!(graph.initializer.len(), 1);
    assert_eq!(converted.weights_data.unwrap().len(), 4096);
    let body = graph.node[0]
        .attribute
        .iter()
        .find_map(|a| a.g.as_ref())
        .unwrap();
    assert_eq!((body.input.len(), body.output.len()), (2, 1));
    assert!(body.initializer.is_empty());
    assert!(
        body.node
            .iter()
            .any(|node| node.input.contains(&graph.initializer[0].name))
    );
}
