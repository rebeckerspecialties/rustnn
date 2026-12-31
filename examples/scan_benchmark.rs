//! Times a stack of gated linear attention layers whose recurrence is one `scan` per layer,
//! with the loop of the backend or unrolled.
//!
//! Every layer projects its input to queries, keys and values and updates a matrix state per
//! head and token with the gated delta rule: `S = g S + b k^T (v - k S)`, `y = q S`.
//!
//! ```bash
//! cargo run --release --features onnx-runtime --example scan_benchmark -- \
//!     --backend onnx --steps 256 --layers 4
//! ```
//!
//! Compare runs with and without `--unroll`: each run is a process of its own, because the
//! peak memory is that of the process. `--check` runs both and compares the results.

use std::time::Instant;

use half::f16;
use rustnn::backend_selection::Backend;
use rustnn::error::Error;
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands, MLNamedTensors, MLOperand,
    MLOperandDescriptor, MLPowerPreference, MLTensorDescriptor,
};
use rustnn::mlcontextoptions::RustNNOptions;
use rustnn::mlgraphbuilder::{MLScanOutputs, MLScanStep};
use rustnn::operator_enums::MLOperandDataType::{self, Float16, Float32};
use rustnn::operator_options::{MLDimension, MLTransposeOptions};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone)]
struct Arguments {
    backend: Backend,
    accelerated: bool,
    float: MLOperandDataType,
    unroll: bool,
    check: bool,
    steps: u64,
    layers: usize,
    heads: u64,
    head_size: u64,
    runs: usize,
    save_onnx: Option<String>,
    save_coreml: Option<String>,
}

fn arguments() -> Result<Arguments> {
    let mut parsed = Arguments {
        backend: Backend::Onnx,
        accelerated: false,
        float: Float32,
        unroll: false,
        check: false,
        steps: 256,
        layers: 4,
        heads: 8,
        head_size: 64,
        runs: 5,
        save_onnx: None,
        save_coreml: None,
    };
    let mut arguments = std::env::args().skip(1);
    while let Some(name) = arguments.next() {
        let mut value = || arguments.next().ok_or(format!("{name} needs a value"));
        match name.as_str() {
            "--backend" => {
                parsed.backend = match value()?.as_str() {
                    "onnx" => Backend::Onnx,
                    "coreml" => Backend::Coreml,
                    "burn" => Backend::BurnCpu,
                    other => return Err(format!("unknown backend {other}").into()),
                }
            }
            "--accelerated" => parsed.accelerated = true,
            "--float16" => parsed.float = Float16,
            "--unroll" => parsed.unroll = true,
            "--check" => parsed.check = true,
            "--steps" => parsed.steps = value()?.parse()?,
            "--layers" => parsed.layers = value()?.parse()?,
            "--heads" => parsed.heads = value()?.parse()?,
            "--head-size" => parsed.head_size = value()?.parse()?,
            "--runs" => parsed.runs = value()?.parse::<usize>()?.max(1),
            "--save-onnx" => parsed.save_onnx = Some(value()?),
            "--save-coreml" => parsed.save_coreml = Some(value()?),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(parsed)
}

/// Reproducible values in `-scale..scale`.
struct Noise(u64);

impl Noise {
    fn values(&mut self, count: u64, scale: f32) -> Vec<f32> {
        let next = |_| {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
        };
        (0..count).map(next).collect()
    }
}

fn fixed(shape: &[u32]) -> Vec<MLDimension> {
    shape
        .iter()
        .map(|&size| MLDimension::Static(size))
        .collect()
}

fn layer(
    builder: &mut MLGraphBuilder,
    noise: &mut Noise,
    a: &Arguments,
    x: MLOperand,
) -> std::result::Result<MLOperand, Error> {
    let (steps, heads, size) = (a.steps as u32, a.heads as u32, a.head_size as u32);
    let width = a.heads * a.head_size;
    let mut weight = |builder: &mut MLGraphBuilder, columns: u64| {
        let descriptor = MLOperandDescriptor::new(a.float, vec![width, columns]);
        let values = noise.values(width * columns, 1.0 / (width as f32).sqrt());
        if a.float == Float16 {
            let values: Vec<f16> = values.into_iter().map(f16::from_f32).collect();
            builder.constant_from_vec(&descriptor, values)
        } else {
            builder.constant_from_vec(&descriptor, values)
        }
    };
    let mut project = |builder: &mut MLGraphBuilder, columns: u64, shape: &[u32]| {
        let weight = weight(builder, columns)?;
        let projected = builder.matmul(x, weight)?;
        Ok::<_, Error>(builder.reshape(projected, fixed(shape))?)
    };
    let row = [steps, heads, 1, size];
    let q = project(builder, width, &row)?;
    let k = project(builder, width, &row)?;
    let v = project(builder, width, &row)?;
    let gate = project(builder, a.heads, &[steps, heads, 1, 1])?;
    let gate = builder.sigmoid(gate)?;
    let rate = project(builder, a.heads, &[steps, heads, 1, 1])?;
    let rate = builder.sigmoid(rate)?;

    let state = MLOperandDescriptor::new(a.float, vec![a.heads, a.head_size, a.head_size]);
    let count = (a.heads * a.head_size * a.head_size) as usize;
    let state = if a.float == Float16 {
        builder.constant_from_vec(&state, vec![f16::ZERO; count])?
    } else {
        builder.constant_from_vec(&state, vec![0f32; count])?
    };
    let rule = |body: &mut MLGraphBuilder<'static, 'static>, at: MLScanStep| {
        let [q, k, v, gate, rate] = at.slices[..] else {
            unreachable!("five sequences")
        };
        let read = body.matmul(k, at.states[0])?;
        let error = body.sub(v, read)?;
        let error = body.mul(error, rate)?;
        let options = MLTransposeOptions {
            permutation: vec![0, 2, 1],
            ..Default::default()
        };
        let k = body.transpose_with_options(k, options)?;
        let update = body.matmul(k, error)?;
        let kept = body.mul(at.states[0], gate)?;
        let next = body.add(kept, update)?;
        let y = body.matmul(q, next)?;
        Ok(MLScanOutputs {
            states: vec![next],
            outputs: vec![y],
        })
    };
    let scanned = builder.scan(&[state], &[q, k, v, gate, rate], &[], rule)?;
    let y = builder.reshape(scanned.outputs[0], fixed(&[steps, width as u32]))?;
    let weight = weight(builder, width)?;
    let y = builder.matmul(y, weight)?;
    Ok(builder.add(x, y)?)
}

fn author(a: &Arguments, mut builder: MLGraphBuilder) -> Result<(rustnn::GraphInfo, f64)> {
    let start = Instant::now();
    let shape = vec![a.steps, a.heads * a.head_size];
    let mut x = builder.input("x", &MLOperandDescriptor::new(a.float, shape))?;
    let mut noise = Noise(0x9E37_79B9_7F4A_7C15);
    for _ in 0..a.layers {
        x = layer(&mut builder, &mut noise, a, x)?;
    }
    let outputs = MLNamedOperands::from([("y", x)]);
    let graph = builder.finish_graph_info(&outputs)?;
    Ok((graph, start.elapsed().as_secs_f64()))
}

/// Writes the converted model, and its weights next to it.
fn save(a: &Arguments, format: &str, path: &str) -> Result<()> {
    let (mut graph, _) = author(a, MLGraphBuilder::new_uncompiled())?;
    if a.unroll {
        graph = rustnn::scan::unroll(&graph)?;
    }
    let start = Instant::now();
    let converted = rustnn::ConverterRegistry::with_defaults().convert(format, &graph)?;
    println!(
        "{path}: {} bytes and {} bytes of weights, converted in {:.0} ms",
        converted.data.len(),
        converted.weights_data.as_ref().map_or(0, Vec::len),
        start.elapsed().as_secs_f64() * 1e3
    );
    std::fs::write(path, converted.data)?;
    if let Some(weights) = converted.weights_data {
        let name = match format {
            "onnx" => rustnn::converters::ONNX_EXTERNAL_WEIGHTS_FILENAME,
            _ => "weights.bin",
        };
        std::fs::write(std::path::Path::new(path).with_file_name(name), weights)?;
    }
    Ok(())
}

fn run(a: &Arguments) -> Result<Vec<f32>> {
    let mut tuning = RustNNOptions::default();
    tuning.unroll_scan = a.unroll;
    let power = MLPowerPreference::Default;
    let options = MLContextOptions::new(power, a.accelerated)
        .with_rustnn_backend_hint(a.backend)
        .with_rustnn_options(tuning);
    let mut context = MLContext::create(&options)?;
    let (graph, recorded) = author(a, MLGraphBuilder::new(&mut context)?)?;
    let start = Instant::now();
    let mut graph = MLGraphBuilder::new(&mut context)?.build_graph_info(graph)?;
    let built = start.elapsed().as_secs_f64();

    let shape = vec![a.steps, a.heads * a.head_size];
    let mut input = MLTensorDescriptor::new(a.float, shape.clone());
    input.set_writable(true);
    let input = context.create_tensor(&input)?;
    let mut output = MLTensorDescriptor::new(a.float, shape.clone());
    output.set_readable(true);
    let output = context.create_tensor(&output)?;
    let count = shape.iter().product::<u64>();
    let values = Noise(42).values(count, 1.0);
    let mut result = vec![0f32; count as usize];
    let half: Vec<f16> = values.iter().map(|&v| f16::from_f32(v)).collect();
    let mut times = Vec::new();
    for _ in 0..=a.runs {
        let start = Instant::now();
        if a.float == Float16 {
            context.write_tensor(&input, &half)?;
        } else {
            context.write_tensor(&input, &values)?;
        }
        context.dispatch(
            &mut graph,
            &MLNamedTensors::from([("x", &input)]),
            &MLNamedTensors::from([("y", &output)]),
        )?;
        if a.float == Float16 {
            let mut read = vec![f16::ZERO; count as usize];
            context.read_tensor(&output, &mut read)?;
            result = read.into_iter().map(f16::to_f32).collect();
        } else {
            context.read_tensor(&output, &mut result)?;
        }
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let first = times.remove(0);
    times.sort_unstable_by(f64::total_cmp);
    println!(
        "{:?} {} steps={} layers={}: record {:.1} ms, build {:.1} ms, first run {first:.1} ms, \
         median run {:.1} ms, peak memory {:.0} MB",
        a.backend,
        if a.unroll { "unrolled" } else { "loop" },
        a.steps,
        a.layers,
        recorded * 1e3,
        built * 1e3,
        times[times.len() / 2],
        peak_memory(),
    );
    Ok(result)
}

/// Peak resident memory of this process in megabytes.
fn peak_memory() -> f64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    // Bytes on Apple platforms, kilobytes elsewhere.
    let unit = if cfg!(target_vendor = "apple") {
        1.0
    } else {
        1024.0
    };
    usage.ru_maxrss as f64 * unit / 1e6
}

fn main() -> Result<()> {
    let arguments = arguments()?;
    let saved = [
        ("onnx", &arguments.save_onnx),
        ("coreml", &arguments.save_coreml),
    ];
    if saved.iter().any(|(_, path)| path.is_some()) {
        for (format, path) in saved {
            if let Some(path) = path {
                save(&arguments, format, path)?;
            }
        }
        return Ok(());
    }
    let result = run(&arguments)?;
    if arguments.check {
        let other = run(&Arguments {
            unroll: !arguments.unroll,
            ..arguments
        })?;
        let scale = result.iter().fold(0f32, |m, v| m.max(v.abs()));
        let pairs = result.iter().zip(&other);
        let error = pairs.fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        println!(
            "largest difference relative to the largest value: {:.1e}",
            error / scale
        );
    }
    Ok(())
}
