//! Values of functions the Neural Engine approximates, in a graph Core ML runs there.
#![cfg(all(
    target_os = "macos",
    feature = "coreml-runtime",
    feature = "coreml-export"
))]

use half::f16;
use rustnn::backend_selection::Backend;
use rustnn::mlcontext::{
    CoremlCompileRoute, MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands,
    MLNamedTensors, MLOperandDescriptor, MLPowerPreference, MLTensorDescriptor, RustNNOptions,
};
use rustnn::operator_enums::MLOperandDataType::Float16;

const CHANNELS: usize = 1024;
const WIDTH: usize = 1024;

fn bytes(values: impl Iterator<Item = f16>) -> Vec<u8> {
    values.flat_map(f16::to_le_bytes).collect()
}

/// `sigmoid(x)`, or `x * sigmoid(x)`, of `values` on the Neural Engine, and `None` where Core ML
/// does not run the graph there. Two convolutions that reverse the channels come first: Core ML
/// gives the Neural Engine no graph without such work.
fn on_neural_engine(values: &[f16], silu: bool, extensions: RustNNOptions) -> Option<Vec<f16>> {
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
    let mut x = builder.input("x", &descriptor).unwrap();
    let descriptor = MLOperandDescriptor::new(Float16, vec![channels, channels, 1, 1]);
    for _ in 0..2 {
        let filter = builder.constant_from_slice(&descriptor, &reversed).unwrap();
        x = builder.conv2d(x, filter).unwrap();
    }
    let mut y = builder.sigmoid(x).unwrap();
    if silu {
        y = builder.mul(x, y).unwrap();
    }
    let mut graph = builder.build(&MLNamedOperands::from([("y", y)])).unwrap();
    // Core ML gives no plan for a cached bundle; the uncached routes come first and check it.
    if let Some(Ok(plan)) = graph.rustnn_coreml_compute_plan()
        && !plan
            .iter()
            .all(|p| matches!(p.preferred, Some("ane") | None))
    {
        return None;
    }

    let descriptor = MLTensorDescriptor::new(Float16, shape);
    let input = context.create_tensor(&descriptor.to_writable()).unwrap();
    let output = context.create_tensor(&descriptor.to_readable()).unwrap();
    context
        .write_tensor(&input, &bytes(values.iter().copied()))
        .unwrap();
    let inputs = MLNamedTensors::from([("x", &input)]);
    let outputs = MLNamedTensors::from([("y", &output)]);
    context.dispatch(&mut graph, &inputs, &outputs).unwrap();
    let mut result = vec![0; 2 * values.len()];
    context.read_tensor(&output, &mut result).unwrap();
    let values = result.chunks_exact(2);
    Some(values.map(|y| f16::from_le_bytes([y[0], y[1]])).collect())
}

/// From a compiled file, Core ML's own `sigmoid` and SiLU are 3.4e-3 and 1.5e-2 off on an M4 Max.
#[test]
fn sigmoid_and_silu_are_accurate_on_the_neural_engine() {
    let count = CHANNELS * WIDTH;
    let values: Vec<f16> = (0..count)
        .map(|i| f16::from_f64(24.0 * i as f64 / count as f64 - 12.0))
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
    for (route, options) in routes {
        for silu in [false, true] {
            let Some(results) = on_neural_engine(&values, silu, options.clone()) else {
                eprintln!("skipped: Core ML does not run this graph on a Neural Engine here");
                return;
            };
            for (x, y) in values.iter().zip(results) {
                let (x, y) = (x.to_f64(), y.to_f64());
                let sigmoid = 1.0 / (1.0 + (-x).exp());
                // Two float16 steps at the size of `x`, or of 1.
                let (exact, tolerance) = if silu {
                    (x * sigmoid, 2e-3 * x.abs().max(1.0))
                } else {
                    (sigmoid, 2e-3)
                };
                assert!(
                    (y - exact).abs() <= tolerance,
                    "{route}, silu {silu}: {y} at {x}, not {exact}"
                );
            }
        }
    }
}
