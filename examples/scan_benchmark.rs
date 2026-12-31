//! Times a stack of gated linear attention layers whose recurrence is one `scan` per layer,
//! as the backend prefers, with its loop (`--loop`) or unrolled (`--unroll`).
//!
//! Every layer projects its input to queries, keys and values and updates a matrix state per
//! head and token with the gated delta rule: `S = g S + b k^T (v - k S)`, `y = q S`.
//!
//! ```bash
//! cargo run --release --features onnx-runtime --example scan_benchmark -- \
//!     --backend onnx --steps 1024 --chunk 256 --check
//! ```
//!
//! `--chunk` is the length the graph is built for: a prompt of `--steps` tokens takes
//! `steps / chunk` dispatches that hand the states on. `--unroll --chunk 1` is a prompt fed
//! token by token without a loop, which WebNN can do today; `--check` runs it as well and
//! compares the results. Peak memory is that of the process so far, so compare the memory of
//! two forms in two processes. `--plan` measures nothing and reports instead where CoreML plans to
//! run the operations, those inside the loop included.
//!
//! `scan_benchmark_device.rs` is the same program for the iOS app host.

use std::time::Instant;

use half::f16;
use rustnn::backend_selection::Backend;
use rustnn::error::Error;
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands, MLNamedTensors, MLOperand,
    MLOperandDescriptor, MLPowerPreference, MLTensor, MLTensorDescriptor,
};
use rustnn::mlcontextoptions::{RustNNOptions, ScanForm};
use rustnn::mlgraphbuilder::{MLScanOutputs, MLScanStep};
use rustnn::operator_enums::MLOperandDataType::{self, Float16, Float32};
use rustnn::operator_options::{MLDimension, MLTransposeOptions};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone)]
struct Arguments {
    backend: Backend,
    device: Device,
    float: MLOperandDataType,
    form: ScanForm,
    check: bool,
    steps: u64,
    chunk: Option<u64>,
    layers: usize,
    heads: u64,
    head_size: u64,
    runs: usize,
    save_onnx: Option<String>,
    save_coreml: Option<String>,
    receipt: Option<String>,
    plan: bool,
}

#[derive(Clone, Copy, Debug)]
enum Device {
    Cpu,
    Gpu,
    Npu,
}

impl Arguments {
    /// The length that the graph is built for.
    fn chunk(&self) -> u64 {
        self.chunk.unwrap_or(self.steps)
    }

    fn state(&self) -> MLOperandDescriptor {
        MLOperandDescriptor::new(self.float, vec![self.heads, self.head_size, self.head_size])
    }
}

fn arguments() -> Result<Arguments> {
    let mut parsed = Arguments {
        backend: Backend::Onnx,
        device: Device::Cpu,
        float: Float32,
        form: ScanForm::Auto,
        check: false,
        steps: 256,
        chunk: None,
        layers: 4,
        heads: 8,
        head_size: 64,
        runs: 5,
        save_onnx: None,
        save_coreml: None,
        receipt: None,
        plan: false,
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
            "--device" => {
                parsed.device = match value()?.as_str() {
                    "cpu" => Device::Cpu,
                    "gpu" => Device::Gpu,
                    "npu" => Device::Npu,
                    other => return Err(format!("unknown device {other}").into()),
                }
            }
            "--float16" => parsed.float = Float16,
            "--loop" => parsed.form = ScanForm::Loop,
            "--unroll" => parsed.form = ScanForm::Unrolled,
            "--check" => parsed.check = true,
            "--steps" => parsed.steps = value()?.parse()?,
            "--chunk" => parsed.chunk = Some(value()?.parse()?),
            "--layers" => parsed.layers = value()?.parse()?,
            "--heads" => parsed.heads = value()?.parse()?,
            "--head-size" => parsed.head_size = value()?.parse()?,
            "--runs" => parsed.runs = value()?.parse::<usize>()?.max(1),
            "--save-onnx" => parsed.save_onnx = Some(value()?),
            "--save-coreml" => parsed.save_coreml = Some(value()?),
            "--receipt" => parsed.receipt = Some(value()?),
            "--plan" => parsed.plan = true,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let chunk = parsed.chunk();
    if chunk == 0 || !parsed.steps.is_multiple_of(chunk) {
        return Err("--steps must be a multiple of --chunk".into());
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
    state: MLOperand,
) -> std::result::Result<[MLOperand; 2], Error> {
    let (steps, heads, size) = (a.chunk() as u32, a.heads as u32, a.head_size as u32);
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
    Ok([builder.add(x, y)?, scanned.states[0]])
}

fn state_name(layer: usize) -> String {
    format!("state_{layer}")
}

/// Records the graph: `x` and the states in, `y` and the next states out.
fn author(a: &Arguments, mut builder: MLGraphBuilder) -> Result<(rustnn::GraphInfo, f64)> {
    let start = Instant::now();
    let shape = vec![a.chunk(), a.heads * a.head_size];
    let mut x = builder.input("x", &MLOperandDescriptor::new(a.float, shape))?;
    let mut noise = Noise(0x9E37_79B9_7F4A_7C15);
    let names: Vec<_> = (0..a.layers).map(state_name).collect();
    let next_names: Vec<_> = names.iter().map(|name| format!("next_{name}")).collect();
    let mut outputs = MLNamedOperands::new();
    for (name, next_name) in names.iter().zip(&next_names) {
        let state = builder.input(name, &a.state())?;
        let [y, next] = layer(&mut builder, &mut noise, a, x, state)?;
        outputs.insert(next_name, next);
        x = y;
    }
    outputs.insert("y", x);
    let graph = builder.finish_graph_info(&outputs)?;
    Ok((graph, start.elapsed().as_secs_f64()))
}

/// Writes the converted model, and its weights next to it.
fn save(a: &Arguments, format: &str, path: &str) -> Result<()> {
    let (mut graph, _) = author(a, MLGraphBuilder::new_uncompiled())?;
    if a.form == ScanForm::Unrolled {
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

fn write(context: &mut MLContext, tensor: &MLTensor, half: bool, values: &[f32]) -> Result<()> {
    if half {
        let values: Vec<f16> = values.iter().map(|&v| f16::from_f32(v)).collect();
        context.write_tensor(tensor, &values)?;
    } else {
        context.write_tensor(tensor, values)?;
    }
    Ok(())
}

fn read(context: &mut MLContext, tensor: &MLTensor, half: bool, values: &mut [f32]) -> Result<()> {
    if half {
        let mut read = vec![f16::ZERO; values.len()];
        context.read_tensor(tensor, &mut read)?;
        for (value, read) in values.iter_mut().zip(read) {
            *value = read.to_f32();
        }
    } else {
        context.read_tensor(tensor, values)?;
    }
    Ok(())
}

fn context(a: &Arguments) -> Result<(MLContext<'static>, String)> {
    let mut tuning = RustNNOptions::default();
    tuning.scan_form = a.form;
    let (accelerated, power) = match a.device {
        Device::Cpu => (false, MLPowerPreference::Default),
        Device::Gpu => (true, MLPowerPreference::HighPerformance),
        Device::Npu => (true, MLPowerPreference::LowPower),
    };
    let options = MLContextOptions::new(power, accelerated)
        .with_rustnn_backend_hint(a.backend)
        .with_rustnn_options(tuning);
    let context = MLContext::create(&options)?;
    let device = format!("{:?}", context.rustnn_device());
    Ok((context, device))
}

fn run(a: &Arguments) -> Result<(Vec<f32>, serde_json::Value)> {
    let (mut context, device) = context(a)?;
    let (graph, recorded) = author(a, MLGraphBuilder::new(&mut context)?)?;
    let start = Instant::now();
    let mut graph = MLGraphBuilder::new(&mut context)?.build_graph_info(graph)?;
    let built = start.elapsed().as_secs_f64();

    let half = a.float == Float16;
    let width = a.heads * a.head_size;
    let mut tensor = |shape: &[u64]| {
        let mut descriptor = MLTensorDescriptor::new(a.float, shape.to_vec());
        descriptor.set_writable(true);
        descriptor.set_readable(true);
        context.create_tensor(&descriptor)
    };
    let input = tensor(&[a.chunk(), width])?;
    let output = tensor(&[a.chunk(), width])?;
    let shape = [a.heads, a.head_size, a.head_size];
    let mut states = Vec::new();
    for layer in 0..a.layers {
        let name = state_name(layer);
        let pair = [tensor(&shape)?, tensor(&shape)?];
        states.push((format!("next_{name}"), name, pair));
    }
    let zeros = vec![0f32; shape.iter().product::<u64>() as usize];
    let values = Noise(42).values(a.steps * width, 1.0);
    let mut result = vec![0f32; values.len()];
    let chunk = (a.chunk() * width) as usize;
    let mut times = Vec::new();
    for _ in 0..=a.runs {
        for (_, _, pair) in &states {
            write(&mut context, &pair[0], half, &zeros)?;
        }
        let start = Instant::now();
        let chunks = values.chunks(chunk).zip(result.chunks_mut(chunk));
        for (position, (values, result)) in chunks.enumerate() {
            write(&mut context, &input, half, values)?;
            let (current, next) = (position % 2, 1 - position % 2);
            let mut inputs = MLNamedTensors::from([("x", &input)]);
            let mut outputs = MLNamedTensors::from([("y", &output)]);
            for (next_name, name, pair) in &states {
                inputs.insert(name, &pair[current]);
                outputs.insert(next_name, &pair[next]);
            }
            context.dispatch(&mut graph, &inputs, &outputs)?;
            read(&mut context, &output, half, result)?;
        }
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    if !result.iter().all(|value| value.is_finite()) {
        return Err("the result has NaN or infinite values".into());
    }
    let first = times.remove(0);
    times.sort_unstable_by(f64::total_cmp);
    let median = times[times.len() / 2];
    let report = serde_json::json!({
        "backend": format!("{:?}", a.backend),
        "device": device,
        "float": format!("{:?}", a.float),
        "form": format!("{:?}", a.form),
        "steps": a.steps,
        "chunk": a.chunk(),
        "layers": a.layers,
        "heads": a.heads,
        "head_size": a.head_size,
        "record_ms": recorded * 1e3,
        "build_ms": built * 1e3,
        "first_run_ms": first,
        "median_run_ms": median,
        "runs_ms": times,
        "tokens_per_second": a.steps as f64 / median * 1e3,
        "peak_memory_mb": peak_memory(),
        "load": format!("{:?}", graph.rustnn_load_diagnostics()),
    });
    Ok((result, report))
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

/// Counts the operations that CoreML plans for each device, by enclosing block and operator.
fn plan(a: &Arguments) -> Result<serde_json::Value> {
    let (mut context, _) = context(a)?;
    let (graph, _) = author(a, MLGraphBuilder::new(&mut context)?)?;
    let graph = MLGraphBuilder::new(&mut context)?.build_graph_info(graph)?;
    planned(&graph)
}

#[cfg(feature = "coreml-runtime")]
fn planned(graph: &rustnn::mlcontext::MLGraph) -> Result<serde_json::Value> {
    let placements = graph
        .rustnn_coreml_compute_plan()
        .ok_or("only CoreML has a compute plan")??;
    let mut devices = std::collections::BTreeMap::<String, u32>::new();
    let mut operators = std::collections::BTreeMap::<String, u32>::new();
    for placement in &placements {
        let depth = placement.block.matches('/').count();
        let place = if depth == 0 { "outside" } else { "in the loop" };
        let device = placement.preferred.unwrap_or("none");
        let supported = placement.supported.join("+");
        *devices.entry(format!("{place}: {device}")).or_default() += 1;
        let key = format!("{place}: {} on {device} of {supported}", placement.operator);
        *operators.entry(key).or_default() += 1;
    }
    Ok(serde_json::json!({ "devices": devices, "operators": operators }))
}

#[cfg(not(feature = "coreml-runtime"))]
fn planned(_: &rustnn::mlcontext::MLGraph) -> Result<serde_json::Value> {
    Err("only CoreML has a compute plan".into())
}

/// Runs the benchmark; with `--check` also token by token without a loop.
fn measure(a: &Arguments) -> Result<serde_json::Value> {
    if a.plan {
        return Ok(serde_json::json!({ "plan": plan(a)? }));
    }
    let (result, report) = run(a)?;
    if !a.check {
        return Ok(serde_json::json!({ "run": report }));
    }
    let baseline = Arguments {
        form: ScanForm::Unrolled,
        chunk: Some(1),
        ..a.clone()
    };
    let (expected, baseline) = run(&baseline)?;
    let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
    let pairs = result.iter().zip(&expected);
    let error = pairs.fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    Ok(serde_json::json!({
        "run": report,
        "token_by_token": baseline,
        "relative_error": error / scale,
    }))
}

/// Runs the command line; on a device the receipt goes to the app's caches.
pub fn entry() -> Result<()> {
    let arguments = arguments()?;
    for (format, path) in [
        ("onnx", &arguments.save_onnx),
        ("coreml", &arguments.save_coreml),
    ] {
        if let Some(path) = path {
            return save(&arguments, format, path);
        }
    }
    let measured = measure(&arguments);
    let report = match &measured {
        Ok(report) => report.clone(),
        Err(error) => serde_json::json!({ "error": error.to_string() }),
    };
    let text = serde_json::to_string_pretty(&report)?;
    println!("{text}");
    if let Some(name) = &arguments.receipt {
        let mut path = std::path::PathBuf::from(name);
        if cfg!(target_os = "ios") {
            path = std::path::Path::new(&std::env::var("HOME")?)
                .join("Library/Caches")
                .join(path);
        }
        std::fs::write(path, text)?;
    }
    measured.map(|_| ())
}

#[allow(dead_code)] // The device build enters through `entry`.
fn main() -> Result<()> {
    entry()
}
