//! A published MoE checkpoint through the routed-layer strategies of `moe_routed_layer`.
//!
//! Loads a GraniteMoe checkpoint (`ibm-granite/granite-3.1-1b-a400m-instruct`: stacked
//! expert weights, router `topk` on raw logits, softmax over the selected logits) and a
//! reference trace written by `scripts/moe_granite_reference_trace.py`, then:
//!
//! * **replay**: feeds every layer's traced MoE input to each strategy and compares the
//!   expert ids and the block output with the trace, for the prompt (prefill) and for one
//!   decode step;
//! * **generate**: runs the whole decoder greedily from the traced prompt, MoE blocks
//!   through the chosen strategy and everything else in plain Rust, and compares the
//!   generated token ids with the trace.
//!
//! ```text
//! python scripts/moe_granite_reference_trace.py <model-dir> <trace-dir> 8 "What is the capital of France?"
//! cargo run --release --example moe_granite --features onnx-runtime -- \
//!     --model-dir <model-dir> --trace <trace-dir>/granite_trace.safetensors --backend onnx
//! ```
//!
//! The trace may hold several chat turns; later turns reuse the KV cache of the common
//! token prefix and are checked on their token ids. `--weights mapped` leaves the weights
//! as stored in a read-only file mapping and runs a routed kernel directly on them, so
//! the process allocates activations and the KV cache only. Memory is sampled after the
//! load, at the first and last token of each turn.
//!
//! `--write-int8 DIR` stores the checkpoint with 8-bit weights, one scale per output row.
//! Rounded weights do not reproduce the float32 trace, so with such a checkpoint the trace
//! only measures agreement, graph strategies are checked against the kernel on the same
//! weights, and `--expect REPORT` requires the token ids of an earlier run of that file.
//!
//! Real router logits come close to ties at the selection edge. A token whose ids differ
//! from the trace is reported with its margin; below [`NEAR_TIE`] the difference is the
//! implementation-defined order of topK, not an error.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use rustnn::mlcontext::MLContext;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

mod decoder;
#[path = "../moe_routed_layer/device.rs"]
mod device;
mod int8;
// The shared modules also serve `moe_routed_layer`; this example uses a subset.
#[allow(dead_code)]
#[path = "../moe_routed_layer/graphs.rs"]
mod graphs;
#[allow(dead_code)]
#[path = "../moe_routed_layer/kernels.rs"]
mod kernels;
#[allow(dead_code)]
#[path = "../moe_routed_layer/model.rs"]
mod model;

use device::Usage;
use graphs::{DenseConv, Meter, Part, Precision, Strategy, Target};
use model::{MoeLayer, RouterNorm, Routing, silu};

/// Router-logit gap under which a different selection is a tie-order difference.
const NEAR_TIE: f32 = 1e-4;
/// Relative tolerance of a block output against the float32 PyTorch trace.
const TOLERANCE: f32 = 2e-3;
/// The same two bounds for float16 graphs, whose router logits are rounded as well.
const NEAR_TIE_F16: f32 = 2e-2;
const TOLERANCE_F16: f32 = 2e-2;
const KERNEL: &str = "kernel";
const DENSE_CONV: &str = "graph-dense-conv";
const DECODER: &str = "graph-decoder";

#[derive(Parser, Debug, Clone)]
#[command(about = "GraniteMoe checkpoint through the routed MoE strategies")]
struct Args {
    /// Directory with `config.json`, `model.safetensors` and optionally `tokenizer.json`.
    #[arg(long)]
    model_dir: PathBuf,
    /// Trace written by `scripts/moe_granite_reference_trace.py`.
    #[arg(long, required_unless_present = "write_int8")]
    trace: Option<PathBuf>,
    #[command(flatten)]
    target: Target,
    /// Comma separated strategies to replay: kernel, graph-dense-all, graph-gather-matmul,
    /// graph-binned-matmul (`:N` sets the bin width), graph-split-grouped. `none` skips the
    /// replay.
    #[arg(
        long,
        default_value = "kernel,graph-dense-all,graph-gather-matmul,graph-binned-matmul,graph-split-grouped"
    )]
    replay: String,
    /// Layers to replay (first N); 0 replays all.
    #[arg(long, default_value_t = 0)]
    replay_layers: usize,
    /// Strategy that runs the MoE blocks during generation, or `none` to skip it.
    /// `graph-decoder` runs whole layers in graphs, attention and the key/value cache included,
    /// on mapped 8-bit weights.
    #[arg(long, default_value = KERNEL)]
    generate: String,
    /// Bucket slots per expert of the split strategy, as a multiple of the balanced load.
    #[arg(long, default_value_t = 1.5)]
    bucket_slack: f64,
    /// Packed scratch rows of the grouped kernel; 0 uses the balanced bucket total.
    #[arg(long, default_value_t = 0)]
    scratch_rows: usize,
    /// `f32` widens every weight to float32 (needed by the graph strategies); `mapped`
    /// computes on the stored weights in the file mapping, with the routed kernel or, for
    /// 8-bit weights, with `graph-dense-conv`.
    #[arg(long, default_value = "f32")]
    weights: String,
    /// Build the graph of each layer's decode step once and keep it. Needs the memory of
    /// all layers at once; without it every block evaluation builds its graph again.
    #[arg(long)]
    keep_graphs: bool,
    /// Prompt tokens per forward pass during generation; 0 runs the prompt at once. With 1
    /// the prompt uses the decode graphs too, so `--keep-graphs` builds one graph per layer.
    #[arg(long, default_value_t = 0)]
    prefill_chunk: usize,
    /// Layers per graph of `graph-decoder`.
    #[arg(long, default_value_t = 6)]
    chunk_layers: usize,
    /// Let the backend carry the cache of `graph-decoder` inside the model where it can, instead
    /// of swapping two tensors per cache between passes. Core ML then runs the graphs on the CPU.
    #[arg(long)]
    carry_cache: bool,
    /// After the conversation, generate the first answer again and again for this many seconds and
    /// report each round: speed once the device is warm, or beside other work.
    #[arg(long, default_value_t = 0.0)]
    sustain: f64,
    /// Milliseconds between the tokens of `--sustain`, for an answer no faster than it is read. The
    /// device rests for what a token leaves of them; 0 generates as fast as it can.
    #[arg(long, default_value_t = 0.0)]
    pace: f64,
    /// Before generating with `graph-decoder`, run each of its graphs on the kernel's activations
    /// for the first prompt tokens and report the error of what its layers add.
    #[arg(long)]
    compare: bool,
    /// Build the first graph of `graph-decoder` and the one for the logits, report where Core ML
    /// plans to run them, and stop.
    #[arg(long)]
    plan: bool,
    /// Positions of the key/value cache of `graph-decoder`.
    #[arg(long, default_value_t = 512)]
    context: usize,
    /// Tokens per dispatch of `graph-decoder`, and of `graph-dense-conv` on mapped weights. The prompt and the decode
    /// steps share one graph per layer; unused rows are padding.
    #[arg(long, default_value_t = 8)]
    graph_tokens: usize,
    /// Threads of the mapped kernel and the host attention; 0 uses 2 on iOS and all cores
    /// elsewhere. The result does not depend on it.
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Store the checkpoint with 8-bit weights in this directory and exit.
    #[arg(long)]
    write_int8: Option<PathBuf>,
    /// Report of an earlier run whose generated token ids this run must reproduce.
    #[arg(long)]
    expect: Option<PathBuf>,
    /// Also write the report to this file.
    #[arg(long)]
    json: Option<PathBuf>,
}

#[derive(Deserialize, Debug, Clone)]
struct Config {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    num_local_experts: usize,
    num_experts_per_tok: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    embedding_multiplier: f32,
    attention_multiplier: f32,
    residual_multiplier: f32,
    logits_scaling: f32,
}

/// Float tensor of a safetensors archive as `f32` (bfloat16 widens exactly).
fn float_tensor(archive: &SafeTensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let view = archive
        .tensor(name)
        .with_context(|| format!("tensor {name}"))?;
    ensure!(
        view.shape() == shape,
        "{name}: shape {:?}, expected {shape:?}",
        view.shape()
    );
    let data = view.data();
    Ok(match view.dtype() {
        Dtype::BF16 => data.chunks_exact(2).map(bf16_to_f32).collect(),
        Dtype::F32 => data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::I8 => {
            let columns = shape.last().copied().unwrap_or(1);
            let scales = row_scales(archive, name, data.len() / columns)?;
            data.chunks_exact(columns)
                .zip(scales.chunks_exact(4))
                .flat_map(|(row, scale)| {
                    let scale = le_f32(scale);
                    row.iter().map(move |&b| f32::from(b as i8) * scale)
                })
                .collect()
        }
        other => bail!("{name}: unsupported dtype {other:?}"),
    })
}

/// Little-endian float32 row scales stored next to an 8-bit tensor.
fn row_scales<'a>(archive: &SafeTensors<'a>, name: &str, rows: usize) -> Result<&'a [u8]> {
    let view = archive
        .tensor(&scale_name(name))
        .with_context(|| format!("scales of {name}"))?;
    ensure!(
        view.dtype() == Dtype::F32 && view.data().len() == rows * 4,
        "{name}: expected {rows} float32 row scales"
    );
    Ok(view.data())
}

fn scale_name(name: &str) -> String {
    format!("{name}.row_scale")
}

fn le_f32(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Symmetric 8-bit rows: the largest magnitude of each row maps to 127.
fn quantize_rows(values: &[f32], columns: usize) -> (Vec<u8>, Vec<u8>) {
    let mut weights = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(values.len() / columns * 4);
    for row in values.chunks_exact(columns) {
        let largest = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = largest.max(1e-12) / 127.0;
        weights.extend(row.iter().map(|v| (v / scale).round() as i8 as u8));
        scales.extend(scale.to_le_bytes());
    }
    (weights, scales)
}

/// Name, type, shape and bytes.
type StoredTensor<'a> = (String, Dtype, Vec<usize>, Cow<'a, [u8]>);

/// Writes `config.json`, `tokenizer.json` and the checkpoint with every weight matrix except
/// the routers as 8-bit rows. Routers and norms keep their stored type: they are small, and
/// the selection margin of a router can be far below an 8-bit step.
fn write_int8(source: &Path, target: &Path) -> Result<Value> {
    ensure!(source != target, "the target directory must be another one");
    std::fs::create_dir_all(target)?;
    let checkpoint = FileMap::open(&source.join("model.safetensors"))?;
    let archive = SafeTensors::deserialize(checkpoint.bytes())?;
    let mut tensors: Vec<StoredTensor> = Vec::new();
    for (name, view) in archive.iter() {
        let shape = view.shape().to_vec();
        if shape.len() < 2 || name.contains("router") {
            tensors.push((name.into(), view.dtype(), shape, view.data().into()));
            continue;
        }
        let values = float_tensor(&archive, name, &shape)?;
        let (weights, scales) = quantize_rows(&values, shape[shape.len() - 1]);
        tensors.push((
            scale_name(name),
            Dtype::F32,
            vec![scales.len() / 4],
            scales.into(),
        ));
        tensors.push((name.into(), Dtype::I8, shape, weights.into()));
    }
    let views = tensors
        .iter()
        .map(|(name, dtype, shape, data)| {
            Ok((name.as_str(), TensorView::new(*dtype, shape.clone(), data)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let path = target.join("model.safetensors");
    safetensors::serialize_to_file(views, None, &path)?;
    std::fs::copy(source.join("config.json"), target.join("config.json"))?;
    if source.join("tokenizer.json").exists() {
        std::fs::copy(source.join("tokenizer.json"), target.join("tokenizer.json"))?;
    }
    let bytes = std::fs::metadata(&path)?.len();
    println!("wrote {} ({:.0} MB)", path.display(), megabytes(bytes));
    Ok(json!({"example": "moe_granite", "written": path, "bytes": bytes}))
}

fn bf16_to_f32(bytes: &[u8]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16)
}

fn int_tensor(archive: &SafeTensors, name: &str) -> Result<(Vec<usize>, Vec<i32>)> {
    let view = archive
        .tensor(name)
        .with_context(|| format!("tensor {name}"))?;
    ensure!(view.dtype() == Dtype::I32, "{name}: expected int32");
    let values = view
        .data()
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((view.shape().to_vec(), values))
}

/// Read-only mapping of a file: pages load on first touch and stay clean, so the system
/// can drop them without writing anything back.
struct FileMap {
    #[cfg(unix)]
    pointer: *mut libc::c_void,
    #[cfg(unix)]
    len: usize,
    #[cfg(not(unix))]
    bytes: Vec<u8>,
}

impl FileMap {
    #[cfg(unix)]
    fn open(path: &Path) -> Result<Self> {
        use std::os::fd::AsRawFd;
        let file = std::fs::File::open(path).with_context(|| format!("{}", path.display()))?;
        let len = file.metadata()?.len() as usize;
        // SAFETY: a private read-only mapping of a file that stays open for the call.
        let pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        ensure!(pointer != libc::MAP_FAILED, "mapping {}", path.display());
        Ok(Self { pointer, len })
    }

    #[cfg(not(unix))]
    fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            bytes: std::fs::read(path)?,
        })
    }

    fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        // SAFETY: the mapping is `len` readable bytes until `drop`.
        unsafe {
            std::slice::from_raw_parts(self.pointer.cast(), self.len)
        }
        #[cfg(not(unix))]
        &self.bytes
    }
}

#[cfg(unix)]
impl Drop for FileMap {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly what `open` mapped.
        unsafe { libc::munmap(self.pointer, self.len) };
    }
}

/// Process memory at one point of the run.
#[derive(Serialize, Debug, Clone, Copy, Default)]
struct Memory {
    /// Resident bytes: anonymous memory plus the file pages touched and still in memory.
    resident_bytes: u64,
    /// Anonymous resident bytes on Linux; the physical footprint on Apple platforms, the
    /// figure iOS holds an app to. Clean pages of a file mapping are not part of either.
    private_bytes: u64,
    /// Linux: peak resident bytes since the previous sample. Apple: lifetime peak footprint.
    peak_bytes: u64,
}

/// Samples the counters; on Linux it also restarts the peak for the next phase.
fn sample_memory() -> Memory {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let field = |name: &str| {
            status
                .lines()
                .find_map(|line| {
                    line.strip_prefix(name)?
                        .split_whitespace()
                        .next()?
                        .parse()
                        .ok()
                })
                .unwrap_or(0u64)
                * 1024
        };
        let memory = Memory {
            resident_bytes: field("VmRSS:"),
            private_bytes: field("RssAnon:"),
            peak_bytes: field("VmHWM:"),
        };
        // "5" resets the peak resident set size.
        let _ = std::fs::write("/proc/self/clear_refs", "5");
        memory
    }
    #[cfg(target_vendor = "apple")]
    // SAFETY: `proc_pid_rusage` fills the buffer of the flavor it is given.
    unsafe {
        // In libSystem on every Apple platform; the `libc` crate declares it for macOS only.
        unsafe extern "C" {
            fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
        }
        let mut info: libc::rusage_info_v4 = std::mem::zeroed();
        if proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, (&raw mut info).cast()) == 0 {
            return Memory {
                resident_bytes: info.ri_resident_size,
                private_bytes: info.ri_phys_footprint,
                peak_bytes: info.ri_lifetime_max_phys_footprint,
            };
        }
        Memory::default()
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    Memory::default()
}

/// Threads of [`for_each_row`]; set once from `--threads`.
static THREADS: AtomicUsize = AtomicUsize::new(1);

fn set_threads(requested: usize) -> usize {
    let threads = match requested {
        0 if cfg!(target_os = "ios") => 2,
        0 => std::thread::available_parallelism().map_or(1, usize::from),
        n => n,
    };
    THREADS.store(threads, Ordering::Relaxed);
    threads
}

/// Multiplications below which starting threads costs more than it saves.
const PARALLEL_WORK: usize = 1 << 19;

/// Calls `compute(row, out_row)` for every `width`-wide row of `out`, over several threads
/// when `work`, the multiplications of all rows together, is worth it. Each row is written
/// by one call, so the result does not depend on the number of threads.
fn for_each_row(
    out: &mut [f32],
    width: usize,
    work: usize,
    compute: impl Fn(usize, &mut [f32]) + Sync,
) {
    let rows = out.len() / width;
    let threads = THREADS.load(Ordering::Relaxed).min(rows);
    if threads < 2 || work < PARALLEL_WORK {
        for (row, out) in out.chunks_exact_mut(width).enumerate() {
            compute(row, out);
        }
        return;
    }
    let share = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (part, out) in out.chunks_mut(share * width).enumerate() {
            let compute = &compute;
            let mut run = move || {
                for (row, out) in out.chunks_exact_mut(width).enumerate() {
                    compute(part * share + row, out);
                }
            };
            // The calling thread takes the last part.
            if (part + 1) * share >= rows {
                run();
            } else {
                scope.spawn(run);
            }
        }
    });
}

/// `[rows, columns]` weights in the `nn.Linear` layout: widened to float32, or bytes of the
/// mapped checkpoint as bfloat16 or as 8-bit rows with little-endian float32 scales.
enum Matrix<'a> {
    F32(Vec<f32>),
    Bf16(&'a [u8]),
    I8 { weights: &'a [u8], scales: &'a [u8] },
}

impl Matrix<'_> {
    fn element_bytes(&self) -> usize {
        match self {
            Matrix::F32(_) => 4,
            Matrix::Bf16(_) => 2,
            Matrix::I8 { .. } => 1,
        }
    }

    fn elements(&self) -> usize {
        match self {
            Matrix::F32(weights) => weights.len(),
            Matrix::Bf16(bytes) => bytes.len() / 2,
            Matrix::I8 { weights, .. } => weights.len(),
        }
    }

    /// Rows `first..first + out.len()` applied to one input vector.
    fn apply(&self, first: usize, x: &[f32], out: &mut [f32]) {
        self.apply_prepared(first, x, &self.prepare(x), out);
    }

    /// The form of `x` that 8-bit rows multiply with; the other types use `x` itself.
    fn prepare<'x>(&self, x: &'x [f32]) -> Option<int8::Input<'x>> {
        matches!(self, Matrix::I8 { .. }).then(|| int8::Input::new(x))
    }

    fn apply_prepared(
        &self,
        first: usize,
        x: &[f32],
        prepared: &Option<int8::Input>,
        out: &mut [f32],
    ) {
        let columns = x.len();
        match self {
            Matrix::F32(weights) => {
                let rows = weights[first * columns..].chunks_exact(columns);
                out.iter_mut().zip(rows).for_each(|(o, w)| *o = dot(w, x));
            }
            Matrix::Bf16(bytes) => {
                let rows = bytes[first * columns * 2..].chunks_exact(columns * 2);
                out.iter_mut()
                    .zip(rows)
                    .for_each(|(o, w)| *o = dot_bf16(w, x));
            }
            Matrix::I8 { weights, scales } => {
                let rows = weights[first * columns..].chunks_exact(columns);
                let scales = scales[first * 4..].chunks_exact(4);
                let x = prepared.as_ref().expect("prepared for 8-bit rows");
                out.iter_mut()
                    .zip(rows.zip(scales))
                    .for_each(|(o, (w, scale))| *o = x.dot(w) * le_f32(scale));
            }
        }
    }

    /// `x [n, input] @ self^T`: every row applied to every input vector.
    fn linear(&self, x: &[f32], input: usize) -> Vec<f32> {
        let rows = self.elements() / input;
        let vectors = x.len() / input;
        let mut out = vec![0.0f32; vectors * rows];
        let work = vectors * rows * input;
        if vectors == 1 {
            // Split the rows of the matrix instead of the input vectors.
            let prepared = self.prepare(x);
            for_each_row(&mut out, 1, work, |row, out| {
                self.apply_prepared(row, x, &prepared, out);
            });
        } else {
            for_each_row(&mut out, rows, work, |vector, out| {
                self.apply(0, &x[vector * input..(vector + 1) * input], out);
            });
        }
        out
    }

    /// One row as float32 values.
    fn row(&self, row: usize, columns: usize) -> Vec<f32> {
        let range = row * columns..(row + 1) * columns;
        match self {
            Matrix::F32(weights) => weights[range].to_vec(),
            Matrix::Bf16(bytes) => bytes[range.start * 2..range.end * 2]
                .chunks_exact(2)
                .map(bf16_to_f32)
                .collect(),
            Matrix::I8 { weights, scales } => {
                let scale = le_f32(&scales[row * 4..]);
                weights[range]
                    .iter()
                    .map(|&b| f32::from(b as i8) * scale)
                    .collect()
            }
        }
    }
}

fn matrix<'a>(
    archive: &SafeTensors<'a>,
    name: &str,
    shape: &[usize],
    mapped: bool,
) -> Result<Matrix<'a>> {
    let view = archive
        .tensor(name)
        .with_context(|| format!("tensor {name}"))?;
    if mapped {
        ensure!(view.shape() == shape, "{name}: shape {:?}", view.shape());
        let weights = view.data();
        match view.dtype() {
            Dtype::BF16 => return Ok(Matrix::Bf16(weights)),
            Dtype::I8 => {
                let rows = weights.len() / shape.last().copied().unwrap_or(1);
                let scales = row_scales(archive, name, rows)?;
                return Ok(Matrix::I8 { weights, scales });
            }
            _ => {}
        }
    }
    Ok(Matrix::F32(float_tensor(archive, name, shape)?))
}

/// The MoE block on the checkpoint's own layout: `router [experts, dim]`,
/// `input [experts * 2 * hidden, dim]` (gate rows, then up rows, per expert) and
/// `output [experts * dim, hidden]`.
struct MappedMoe<'a> {
    router: Matrix<'a>,
    input: Matrix<'a>,
    output: Matrix<'a>,
    experts: usize,
    dim: usize,
    hidden: usize,
    k: usize,
}

/// Largest logits first, equal logits by ascending expert id; softmax over the selection.
fn route_over_top_k(logits: &[f32], experts: usize, k: usize) -> Routing {
    let mut ids = Vec::new();
    let mut weights = Vec::new();
    for row in logits.chunks_exact(experts) {
        let mut order: Vec<usize> = (0..experts).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        let max = row[order[0]];
        let sum: f32 = order[..k].iter().map(|&e| (row[e] - max).exp()).sum();
        for &expert in &order[..k] {
            ids.push(expert as i32);
            weights.push((row[expert] - max).exp() / sum);
        }
    }
    Routing { k, ids, weights }
}

/// Expert outputs the mapped kernel holds at once when `--scratch-rows` is 0.
const MAPPED_SCRATCH_ROWS: usize = 256;

impl MappedMoe<'_> {
    /// Routed evaluation grouped by expert: each selected block is read where it is
    /// mapped, nothing is packed or copied, and unselected experts are never touched.
    ///
    /// At most `scratch_rows` expert outputs are held at a time. They are computed in
    /// parallel and added in expert order, so neither the bound nor the thread count
    /// changes a result. Returns the output, the routing, experts executed and passes.
    fn run(&self, x: &[f32], scratch_rows: usize) -> (Vec<f32>, Routing, usize, usize) {
        let (dim, hidden, k) = (self.dim, self.hidden, self.k);
        let routing = route_over_top_k(&self.router.linear(x, dim), self.experts, k);
        let sorted = kernels::expert_order(&routing, self.experts);
        let mut y = vec![0.0f32; x.len()];
        let mut scratch = vec![0.0f32; scratch_rows.min(sorted.order.len()) * dim];
        let mut passes = 0;
        for window in sorted.order.chunks(scratch_rows) {
            passes += 1;
            let outputs = &mut scratch[..window.len() * dim];
            let work = window.len() * 3 * hidden * dim;
            for_each_row(outputs, dim, work, |row, out| {
                let assignment = window[row] as usize;
                let expert = routing.ids[assignment] as usize;
                let token = assignment / k;
                let mut projected = vec![0.0f32; 2 * hidden];
                self.input.apply(
                    expert * 2 * hidden,
                    &x[token * dim..(token + 1) * dim],
                    &mut projected,
                );
                let (gate, up) = projected.split_at(hidden);
                let mixed: Vec<f32> = gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect();
                self.output.apply(expert * dim, &mixed, out);
            });
            for (&assignment, output) in window.iter().zip(outputs.chunks_exact(dim)) {
                let assignment = assignment as usize;
                let token = assignment / k;
                let weight = routing.weights[assignment];
                for (y, o) in y[token * dim..(token + 1) * dim].iter_mut().zip(output) {
                    *y += weight * o;
                }
            }
        }
        let executed = routing.distinct_experts(self.experts);
        (y, routing, executed, passes)
    }
}

/// MoE block weights in the form the selected `--weights` mode keeps them.
enum Moe<'a> {
    Dense(MoeLayer),
    Mapped(MappedMoe<'a>),
}

impl Moe<'_> {
    /// `(experts, dim, hidden, k)`.
    fn shape(&self) -> (usize, usize, usize, usize) {
        match self {
            Moe::Dense(layer) => (layer.experts, layer.dim, layer.hidden, layer.k),
            Moe::Mapped(moe) => (moe.experts, moe.dim, moe.hidden, moe.k),
        }
    }

    fn logits(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Moe::Dense(layer) => layer.logits(x),
            Moe::Mapped(moe) => moe.router.linear(x, moe.dim),
        }
    }

    /// Bytes of one expert's three weight blocks as stored.
    fn expert_weight_bytes(&self) -> usize {
        let (_, dim, hidden, _) = self.shape();
        3 * dim
            * hidden
            * match self {
                Moe::Dense(_) => 4,
                Moe::Mapped(moe) => moe.input.element_bytes(),
            }
    }
}

/// Converts the checkpoint's stacked `nn.Linear` layout to the [`MoeLayer`] layout.
///
/// `router [experts, dim]`, `input_linear [experts, 2 * hidden, dim]` (gate rows, then up
/// rows) and `output_linear [experts, dim, hidden]` are `[out, in]` matrices; `MoeLayer`
/// multiplies row vectors, so each becomes `[in, out]`.
fn moe_layer_from_linear(
    router: &[f32],
    input_linear: &[f32],
    output_linear: &[f32],
    (experts, dim, hidden, k): (usize, usize, usize, usize),
) -> MoeLayer {
    let mut layer = MoeLayer {
        dim,
        hidden,
        experts,
        k,
        norm: RouterNorm::SoftmaxOverTopK,
        router: vec![0.0; dim * experts],
        gate: vec![0.0; experts * dim * hidden],
        up: vec![0.0; experts * dim * hidden],
        down: vec![0.0; experts * hidden * dim],
    };
    for e in 0..experts {
        for d in 0..dim {
            layer.router[d * experts + e] = router[e * dim + d];
        }
        let input = &input_linear[e * 2 * hidden * dim..(e + 1) * 2 * hidden * dim];
        let output = &output_linear[e * dim * hidden..(e + 1) * dim * hidden];
        let block = e * dim * hidden;
        for h in 0..hidden {
            for d in 0..dim {
                layer.gate[block + d * hidden + h] = input[h * dim + d];
                layer.up[block + d * hidden + h] = input[(hidden + h) * dim + d];
                layer.down[block + h * dim + d] = output[d * hidden + h];
            }
        }
    }
    layer
}

struct DecoderLayer<'a> {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    moe: Moe<'a>,
}

struct Granite<'a> {
    config: Config,
    embed: Matrix<'a>,
    layers: Vec<DecoderLayer<'a>>,
    norm: Vec<f32>,
    /// The weights were rounded to 8 bits, so the float32 trace is not reproduced exactly.
    quantized: bool,
}

impl<'a> Granite<'a> {
    /// Loads the first `layers` layers, or all of them and the embedding for `None`.
    fn load(dir: &Path, bytes: &'a [u8], mapped: bool, layers: Option<usize>) -> Result<Self> {
        let config: Config = serde_json::from_slice(
            &std::fs::read(dir.join("config.json")).context("reading config.json")?,
        )?;
        let archive = SafeTensors::deserialize(bytes)?;
        let (d, i, e) = (
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
        );
        let k = config.num_experts_per_tok;
        let kv = d / config.num_attention_heads * config.num_key_value_heads;
        let complete = layers.is_none();
        let count = layers.map_or(config.num_hidden_layers, |n| {
            n.min(config.num_hidden_layers)
        });
        let experts = archive.tensor("model.layers.0.block_sparse_moe.input_linear.weight")?;
        let quantized = experts.dtype() == Dtype::I8;
        let mut layers = Vec::with_capacity(count);
        for index in 0..count {
            let name = |suffix: &str| format!("model.layers.{index}.{suffix}");
            let get = |suffix: &str, shape: &[usize]| float_tensor(&archive, &name(suffix), shape);
            let weights =
                |suffix: &str, shape: &[usize]| matrix(&archive, &name(suffix), shape, mapped);
            let (router, input, output) = (
                "block_sparse_moe.router.layer.weight",
                "block_sparse_moe.input_linear.weight",
                "block_sparse_moe.output_linear.weight",
            );
            let moe = if mapped {
                Moe::Mapped(MappedMoe {
                    router: weights(router, &[e, d])?,
                    input: weights(input, &[e, 2 * i, d])?,
                    output: weights(output, &[e, d, i])?,
                    experts: e,
                    dim: d,
                    hidden: i,
                    k,
                })
            } else {
                Moe::Dense(moe_layer_from_linear(
                    &get(router, &[e, d])?,
                    &get(input, &[e, 2 * i, d])?,
                    &get(output, &[e, d, i])?,
                    (e, d, i, k),
                ))
            };
            layers.push(DecoderLayer {
                input_norm: get("input_layernorm.weight", &[d])?,
                post_norm: get("post_attention_layernorm.weight", &[d])?,
                q: weights("self_attn.q_proj.weight", &[d, d])?,
                k: weights("self_attn.k_proj.weight", &[kv, d])?,
                v: weights("self_attn.v_proj.weight", &[kv, d])?,
                o: weights("self_attn.o_proj.weight", &[d, d])?,
                moe,
            });
        }
        Ok(Self {
            embed: if complete {
                matrix(
                    &archive,
                    "model.embed_tokens.weight",
                    &[config.vocab_size, d],
                    mapped,
                )?
            } else {
                Matrix::F32(Vec::new())
            },
            quantized,
            norm: float_tensor(&archive, "model.norm.weight", &[d])?,
            layers,
            config,
        })
    }
}

/// Dot product of bfloat16 weights with float32 values.
fn dot_bf16(weights: &[u8], x: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (w_chunks, x_chunks) = (weights.chunks_exact(16), x.chunks_exact(8));
    let tail: f32 = w_chunks
        .remainder()
        .chunks_exact(2)
        .zip(x_chunks.remainder())
        .map(|(w, x)| bf16_to_f32(w) * x)
        .sum();
    for (w, x) in w_chunks.zip(x_chunks) {
        for lane in 0..8 {
            lanes[lane] += bf16_to_f32(&w[2 * lane..]) * x[lane];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (a_chunks, b_chunks) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = a_chunks
        .remainder()
        .iter()
        .zip(b_chunks.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in a_chunks.zip(b_chunks) {
        for lane in 0..8 {
            lanes[lane] += x[lane] * y[lane];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let dim = weight.len();
    x.chunks_exact(dim)
        .flat_map(|row| {
            let variance = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let scale = 1.0 / (variance + eps).sqrt();
            row.iter().zip(weight).map(move |(v, w)| v * scale * w)
        })
        .collect()
}

/// Rotary position embedding of one head vector in place (`rotate_half` convention).
fn rotate(head: &mut [f32], position: usize, theta: f32) {
    let half = head.len() / 2;
    for i in 0..half {
        let inverse_frequency = 1.0 / theta.powf((2 * i) as f32 / head.len() as f32);
        let (sin, cos) = (position as f32 * inverse_frequency).sin_cos();
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * cos - b * sin;
        head[i + half] = b * cos + a * sin;
    }
}

/// Rotated keys and values of one layer, `[positions, kv_heads * head_dim]` each.
#[derive(Default)]
struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// Causal grouped-query attention for new rows `x [rows, dim]` starting at `start`.
fn attention(
    config: &Config,
    layer: &DecoderLayer,
    cache: &mut KvCache,
    x: &[f32],
    start: usize,
) -> Vec<f32> {
    let dim = config.hidden_size;
    let heads = config.num_attention_heads;
    let head_dim = dim / heads;
    let kv_heads = config.num_key_value_heads;
    let kv_dim = kv_heads * head_dim;
    let rows = x.len() / dim;
    let mut q = layer.q.linear(x, dim);
    let mut k = layer.k.linear(x, dim);
    let v = layer.v.linear(x, dim);
    for row in 0..rows {
        for head in q[row * dim..(row + 1) * dim].chunks_exact_mut(head_dim) {
            rotate(head, start + row, config.rope_theta);
        }
        for head in k[row * kv_dim..(row + 1) * kv_dim].chunks_exact_mut(head_dim) {
            rotate(head, start + row, config.rope_theta);
        }
    }
    cache.keys.extend_from_slice(&k);
    cache.values.extend_from_slice(&v);

    let mut mixed = vec![0.0f32; rows * dim];
    let mut scores = Vec::new();
    for row in 0..rows {
        let visible = start + row + 1;
        for head in 0..heads {
            let kv_head = head / (heads / kv_heads);
            let query = &q[row * dim + head * head_dim..][..head_dim];
            scores.clear();
            scores.extend((0..visible).map(|p| {
                let key = &cache.keys[p * kv_dim + kv_head * head_dim..][..head_dim];
                dot(query, key) * config.attention_multiplier
            }));
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = scores.iter().map(|s| (s - max).exp()).sum();
            let out = &mut mixed[row * dim + head * head_dim..][..head_dim];
            for (p, score) in scores.iter().enumerate() {
                let probability = (score - max).exp() / sum;
                let value = &cache.values[p * kv_dim + kv_head * head_dim..][..head_dim];
                for (o, v) in out.iter_mut().zip(value) {
                    *o += probability * v;
                }
            }
        }
    }
    layer.o.linear(&mixed, dim)
}

/// One MoE block evaluation and what it cost.
struct MoeRun {
    y: Vec<f32>,
    routing: Routing,
    build_us: f64,
    step_us: f64,
    meter: Meter,
    experts_executed: usize,
    rows_computed: usize,
    passes: usize,
    weight_bytes_materialized_if_copied: usize,
}

/// The context and the decode graphs `--keep-graphs` keeps, by layer.
struct Runner {
    // Dropped before the context they were built on.
    decode_graphs: BTreeMap<(usize, String), Box<dyn Strategy>>,
    /// `graph-dense-conv` on mapped weights, by layer: built once, `--graph-tokens` wide.
    mapped_graphs: BTreeMap<usize, DenseConv<'static>>,
    /// The whole decoder for `graph-decoder`.
    decoder: Option<decoder::GraphDecoder>,
    context: MLContext<'static>,
    precision: Precision,
}

impl Runner {
    /// Near-tie margin and output tolerance of a strategy; the kernels compute in float32,
    /// or in float16 on 8-bit weights that are not compared with the trace.
    fn limits(&self, strategy: &str) -> (f32, f32) {
        if strategy != KERNEL && self.precision != Precision::F32 {
            (NEAR_TIE_F16, TOLERANCE_F16)
        } else {
            (NEAR_TIE, TOLERANCE)
        }
    }
}

fn run_moe(
    args: &Args,
    runner: &mut Runner,
    strategy: &str,
    layer_index: usize,
    moe: &Moe,
    x: &[f32],
) -> Result<MoeRun> {
    let layer = match moe {
        Moe::Dense(layer) => layer,
        Moe::Mapped(mapped) if strategy == DENSE_CONV => {
            return run_mapped_graph(args, runner, layer_index, mapped, x);
        }
        Moe::Mapped(mapped) => {
            ensure!(
                strategy == KERNEL,
                "--weights mapped runs the mapped kernel or {DENSE_CONV}, not {strategy}"
            );
            let start = Instant::now();
            let scratch = match args.scratch_rows {
                0 => MAPPED_SCRATCH_ROWS,
                rows => rows,
            };
            let (y, routing, experts_executed, passes) = mapped.run(x, scratch);
            return Ok(MoeRun {
                y,
                rows_computed: routing.ids.len(),
                routing,
                build_us: 0.0,
                step_us: start.elapsed().as_secs_f64() * 1e6,
                meter: Meter::default(),
                experts_executed,
                passes,
                weight_bytes_materialized_if_copied: 0,
            });
        }
    };
    let tokens = x.len() / layer.dim;
    let bucket = graphs::balanced_bucket(tokens, layer.k, layer.experts, args.bucket_slack);
    if strategy == KERNEL {
        let scratch = match args.scratch_rows {
            0 => bucket * layer.experts,
            rows => rows,
        };
        let start = Instant::now();
        let routing = layer.route(x);
        // Decode indexes the selected weight blocks; prefill groups rows per expert.
        let (y, counters) = if tokens == 1 {
            kernels::decode_direct(layer, x, &routing)
        } else {
            kernels::prefill_grouped(layer, x, &routing, scratch)
        };
        return Ok(MoeRun {
            y,
            routing,
            build_us: 0.0,
            step_us: start.elapsed().as_secs_f64() * 1e6,
            meter: Meter::default(),
            experts_executed: counters.experts_executed,
            rows_computed: counters.rows_processed,
            passes: counters.passes.max(1),
            weight_bytes_materialized_if_copied: 0,
        });
    }
    let context = &mut runner.context;
    let key = (layer_index, strategy.to_string());
    let start = Instant::now();
    let mut graph = match runner.decode_graphs.remove(&key) {
        Some(graph) if tokens == 1 => graph,
        kept => {
            if let Some(kept) = kept {
                runner.decode_graphs.insert(key.clone(), kept);
            }
            graphs::build(strategy, context, runner.precision, layer, tokens, bucket)?
        }
    };
    let build_us = start.elapsed().as_secs_f64() * 1e6;
    let mut meter = Meter::default();
    let start = Instant::now();
    let y = graph.step(context, x, &mut meter)?;
    let step_us = start.elapsed().as_secs_f64() * 1e6;
    let routing = graph.routing(context)?;
    let counters = graph.counters();
    if args.keep_graphs && tokens == 1 {
        runner.decode_graphs.insert(key, graph);
    }
    Ok(MoeRun {
        y,
        routing,
        build_us,
        step_us,
        meter,
        experts_executed: counters.experts_evaluated,
        rows_computed: counters.expert_rows_computed,
        passes: counters.passes,
        weight_bytes_materialized_if_copied: counters.weight_bytes_materialized_if_copied,
    })
}

/// Builds the graph of one mapped layer from the 8-bit rows as they are stored.
fn mapped_graph(
    args: &Args,
    runner: &mut Runner,
    mapped: &MappedMoe,
) -> Result<DenseConv<'static>> {
    let (
        Matrix::I8 {
            weights: input,
            scales: input_scales,
        },
        Matrix::I8 {
            weights: output,
            scales: output_scales,
        },
    ) = (&mapped.input, &mapped.output)
    else {
        bail!("{DENSE_CONV} on mapped weights needs 8-bit weights; see --write-int8");
    };
    let (experts, dim, hidden) = (mapped.experts, mapped.dim, mapped.hidden);
    let mut router = vec![0.0; dim * experts];
    for expert in 0..experts {
        for (d, weight) in mapped.router.row(expert, dim).into_iter().enumerate() {
            router[d * experts + expert] = weight;
        }
    }
    let layer = MoeLayer {
        dim,
        hidden,
        experts,
        k: mapped.k,
        norm: RouterNorm::SoftmaxOverTopK,
        router,
        gate: Vec::new(),
        up: Vec::new(),
        down: Vec::new(),
    };
    // Rows of the parts within an expert: `input` holds the gate rows, then the up rows.
    let rows = |part: Part, first: usize, count: usize| {
        let (weights, scales, columns, stride, skip, taken) = match part {
            Part::Gate => (input, input_scales, dim, 2 * hidden, 0, hidden),
            Part::Up => (input, input_scales, dim, 2 * hidden, hidden, hidden),
            Part::Down => (output, output_scales, hidden, dim, 0, dim),
        };
        let mut stored = Vec::with_capacity(count * taken * columns);
        let mut row_scales = Vec::with_capacity(count * taken);
        for expert in first..first + count {
            let begin = expert * stride + skip;
            let bytes = &weights[begin * columns..][..taken * columns];
            stored.extend(bytes.iter().map(|&b| b as i8));
            row_scales.extend(scales[begin * 4..][..taken * 4].chunks_exact(4).map(le_f32));
        }
        (stored, row_scales)
    };
    DenseConv::from_rows(&mut runner.context, &layer, args.graph_tokens, rows)
}

/// Runs `graph-dense-conv` over `x` in dispatches of `--graph-tokens` rows.
fn run_mapped_graph(
    args: &Args,
    runner: &mut Runner,
    layer_index: usize,
    mapped: &MappedMoe,
    x: &[f32],
) -> Result<MoeRun> {
    let start = Instant::now();
    let mut graph = match runner.mapped_graphs.remove(&layer_index) {
        Some(graph) => graph,
        None => mapped_graph(args, runner, mapped)?,
    };
    let build_us = start.elapsed().as_secs_f64() * 1e6;
    let mut run = MoeRun {
        y: Vec::with_capacity(x.len()),
        routing: Routing {
            k: mapped.k,
            ids: Vec::new(),
            weights: Vec::new(),
        },
        build_us,
        step_us: 0.0,
        meter: Meter::default(),
        experts_executed: mapped.experts,
        rows_computed: 0,
        passes: 0,
        weight_bytes_materialized_if_copied: 0,
    };
    for rows in x.chunks(args.graph_tokens * mapped.dim) {
        let tokens = rows.len() / mapped.dim;
        let mut padded = rows.to_vec();
        padded.resize(args.graph_tokens * mapped.dim, 0.0);
        let start = Instant::now();
        let y = graph.step(&mut runner.context, &padded, &mut run.meter)?;
        run.step_us += start.elapsed().as_secs_f64() * 1e6;
        let routing = graph.routing(&mut runner.context)?;
        run.y.extend_from_slice(&y[..rows.len()]);
        run.routing.ids.extend(&routing.ids[..tokens * mapped.k]);
        run.routing
            .weights
            .extend(&routing.weights[..tokens * mapped.k]);
        run.rows_computed += mapped.experts * args.graph_tokens;
        run.passes += 1;
    }
    runner.mapped_graphs.insert(layer_index, graph);
    Ok(run)
}

/// Reference values of one MoE block from the trace.
struct TraceBlock {
    x: Vec<f32>,
    y: Vec<f32>,
    ids: Vec<i32>,
    weights: Vec<f32>,
}

struct Trace<'a> {
    archive: SafeTensors<'a>,
    /// Prompt and reference token ids of each chat turn; a later prompt holds the whole
    /// conversation so far.
    turns: Vec<(Vec<i32>, Vec<i32>)>,
    /// Next-token logits of the first turn, one row per generated token.
    step_logits: Vec<f32>,
}

impl<'a> Trace<'a> {
    fn open(bytes: &'a [u8], config: &Config) -> Result<Self> {
        let archive = SafeTensors::deserialize(bytes)?;
        let mut turns = Vec::new();
        while let Ok((_, prompt)) = int_tensor(&archive, &format!("turn{}.prompt_ids", turns.len()))
        {
            let name = format!("turn{}.generated_ids", turns.len());
            turns.push((prompt, int_tensor(&archive, &name)?.1));
        }
        if turns.is_empty() {
            // Single-turn traces of the first script version.
            turns.push((
                int_tensor(&archive, "prompt_ids")?.1,
                int_tensor(&archive, "generated_ids")?.1,
            ));
        }
        let step_logits = float_tensor(
            &archive,
            "step_logits",
            &[turns[0].1.len(), config.vocab_size],
        )?;
        Ok(Self {
            archive,
            turns,
            step_logits,
        })
    }

    /// Forward call 0 is the prompt; call `n` is the decode step after `n` generated tokens.
    ///
    /// `rows` selects tokens of the call; `None` returns all of them.
    fn block(
        &self,
        config: &Config,
        call: usize,
        layer: usize,
        rows: Option<Range<usize>>,
    ) -> Result<TraceBlock> {
        let name = |part: &str| format!("call{call}.layer{layer}.{part}");
        let (shape, ids) = int_tensor(&self.archive, &name("ids"))?;
        let (tokens, k) = (shape[0], shape[1]);
        let dim = config.hidden_size;
        let mut block = TraceBlock {
            x: float_tensor(&self.archive, &name("x"), &[tokens, dim])?,
            y: float_tensor(&self.archive, &name("y"), &[tokens, dim])?,
            weights: float_tensor(&self.archive, &name("weights"), &[tokens, k])?,
            ids,
        };
        if let Some(rows) = rows {
            let cut = |values: &mut Vec<f32>, width: usize| {
                *values = values[rows.start * width..rows.end * width].to_vec();
            };
            cut(&mut block.x, dim);
            cut(&mut block.y, dim);
            cut(&mut block.weights, k);
            block.ids = block.ids[rows.start * k..rows.end * k].to_vec();
        }
        Ok(block)
    }
}

/// Agreement of one block evaluation with the trace.
#[derive(Default, Debug, Clone, PartialEq)]
struct BlockCheck {
    tokens: usize,
    /// Tokens whose selected expert set differs from the trace.
    id_mismatch_tokens: usize,
    /// Of those, tokens whose selection margin is no near tie of the strategy's type.
    unexplained_mismatch_tokens: usize,
    min_margin: f32,
    /// Largest selection margin among the mismatched tokens.
    mismatch_margin: f32,
    /// Largest output error over tokens with the same expert set, relative to the block's
    /// largest reference magnitude.
    relative_error: f32,
    weight_error: f32,
}

fn sorted(ids: &[i32]) -> Vec<i32> {
    let mut ids = ids.to_vec();
    ids.sort_unstable();
    ids
}

fn check_block(
    moe: &Moe,
    x: &[f32],
    run: &MoeRun,
    reference: &TraceBlock,
    near_tie: f32,
) -> BlockCheck {
    let (experts, dim, _, k) = moe.shape();
    let tokens = x.len() / dim;
    let logits = moe.logits(x);
    let scale = reference.y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let mut check = BlockCheck {
        tokens,
        min_margin: f32::INFINITY,
        ..Default::default()
    };
    for t in 0..tokens {
        let mut row = logits[t * experts..(t + 1) * experts].to_vec();
        row.sort_by(|a, b| b.total_cmp(a));
        let margin = if k < experts {
            row[k - 1] - row[k]
        } else {
            f32::INFINITY
        };
        check.min_margin = check.min_margin.min(margin);
        let (ours, theirs) = (
            &run.routing.ids[t * k..(t + 1) * k],
            &reference.ids[t * k..(t + 1) * k],
        );
        if sorted(ours) != sorted(theirs) {
            check.id_mismatch_tokens += 1;
            check.mismatch_margin = check.mismatch_margin.max(margin);
            check.unexplained_mismatch_tokens += usize::from(margin >= near_tie);
            continue;
        }
        for (j, expert) in ours.iter().enumerate() {
            let position = theirs.iter().position(|e| e == expert).expect("same set");
            let error =
                (run.routing.weights[t * k + j] - reference.weights[t * k + position]).abs();
            check.weight_error = check.weight_error.max(error);
        }
        let error = run.y[t * dim..(t + 1) * dim]
            .iter()
            .zip(&reference.y[t * dim..(t + 1) * dim])
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        check.relative_error = check
            .relative_error
            .max(error / scale.max(f32::MIN_POSITIVE));
    }
    check
}

/// Totals of one strategy over many block evaluations.
#[derive(Serialize, Debug, Clone, Default)]
struct Summary {
    strategy: String,
    phase: &'static str,
    blocks: usize,
    tokens: usize,
    id_mismatch_tokens: usize,
    unexplained_mismatch_tokens: usize,
    min_selection_margin: f32,
    largest_mismatch_margin: f32,
    max_relative_error: f32,
    max_weight_error: f32,
    experts_available: usize,
    experts_executed: usize,
    expert_rows_computed: usize,
    expert_rows_needed: usize,
    passes: usize,
    /// Largest number of tokens of one block routed to a single expert.
    largest_expert_load: usize,
    dispatches: usize,
    sync_points: usize,
    routing_read_bytes: usize,
    routing_write_bytes: usize,
    weight_bytes_materialized_if_copied: usize,
    step_ms: f64,
    build_ms: f64,
    correct: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<String>,
}

impl Summary {
    fn new(strategy: &str, phase: &'static str) -> Self {
        Self {
            strategy: strategy.to_string(),
            phase,
            min_selection_margin: f32::INFINITY,
            correct: true,
            ..Default::default()
        }
    }

    fn add(&mut self, moe: &Moe, run: &MoeRun, check: &BlockCheck) {
        let (experts, _, _, k) = moe.shape();
        self.blocks += 1;
        self.tokens += check.tokens;
        self.id_mismatch_tokens += check.id_mismatch_tokens;
        self.unexplained_mismatch_tokens += check.unexplained_mismatch_tokens;
        self.min_selection_margin = self.min_selection_margin.min(check.min_margin);
        self.largest_mismatch_margin = self.largest_mismatch_margin.max(check.mismatch_margin);
        self.max_relative_error = self.max_relative_error.max(check.relative_error);
        self.max_weight_error = self.max_weight_error.max(check.weight_error);
        self.experts_available += experts;
        self.experts_executed += run.experts_executed;
        self.expert_rows_computed += run.rows_computed;
        self.expert_rows_needed += check.tokens * k;
        self.passes += run.passes;
        let load = run.routing.counts(experts).into_iter().max();
        self.largest_expert_load = self.largest_expert_load.max(load.unwrap_or(0));
        self.dispatches += run.meter.dispatches;
        self.sync_points += run.meter.sync_points;
        self.routing_read_bytes += run.meter.routing_read_bytes;
        self.routing_write_bytes += run.meter.routing_write_bytes;
        self.weight_bytes_materialized_if_copied += run.weight_bytes_materialized_if_copied;
        self.step_ms += run.step_us / 1e3;
        self.build_ms += run.build_us / 1e3;
    }

    fn fail(&mut self, message: String) {
        self.correct = false;
        self.failure.get_or_insert(message);
    }
}

/// Replays traced MoE inputs: call 0 (prefill) and call 1 (one decode step) of each layer.
fn replay(
    args: &Args,
    runner: &mut Runner,
    model: &Granite,
    trace: &Trace,
) -> Result<Vec<Summary>> {
    let strategies: Vec<&str> = args
        .replay
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty() && *name != "none")
        .collect();
    let layers = match args.replay_layers {
        0 => model.layers.len(),
        n => n.min(model.layers.len()),
    };
    let mut summaries = Vec::new();
    for strategy in strategies {
        let (near_tie, tolerance) = runner.limits(strategy);
        for (phase, call) in [("replay-prefill", 0), ("replay-decode", 1)] {
            let mut summary = Summary::new(strategy, phase);
            for (index, layer) in model.layers.iter().take(layers).enumerate() {
                let mut reference = trace.block(&model.config, call, index, None)?;
                // Rounded weights are not expected to give the trace: the kernel measures
                // how far they are from it, and a graph must agree with the kernel.
                let measure_only = model.quantized && strategy == KERNEL;
                if model.quantized && !measure_only {
                    let kernel = run_moe(args, runner, KERNEL, index, &layer.moe, &reference.x)?;
                    reference.y = kernel.y;
                    reference.ids = kernel.routing.ids;
                    reference.weights = kernel.routing.weights;
                }
                match run_moe(args, runner, strategy, index, &layer.moe, &reference.x) {
                    Ok(run) => {
                        let check =
                            check_block(&layer.moe, &reference.x, &run, &reference, near_tie);
                        summary.add(&layer.moe, &run, &check);
                        if measure_only {
                            continue;
                        }
                        if check.unexplained_mismatch_tokens > 0 {
                            summary.fail(format!("layer {index}: expert ids differ off a tie"));
                        } else if check.relative_error.is_nan() || check.relative_error > tolerance
                        {
                            summary.fail(format!(
                                "layer {index}: output differs by {} (relative)",
                                check.relative_error
                            ));
                        }
                    }
                    Err(error) => summary.fail(format!("layer {index}: {error:#}")),
                }
            }
            eprintln!(
                "{phase} {strategy}: {}",
                if summary.correct { "ok" } else { "FAILED" }
            );
            summaries.push(summary);
        }
    }
    Ok(summaries)
}

/// One chat turn of the generation.
#[derive(Serialize, Debug, Clone)]
struct Turn {
    /// Tokens of the whole conversation up to this turn's generation prompt.
    prompt_tokens: usize,
    /// Leading prompt tokens whose keys and values were already cached.
    reused_tokens: usize,
    generated_ids: Vec<i32>,
    reference_ids: Vec<i32>,
    tokens_match: bool,
    /// Generated tokens before the first one that differs from the reference.
    matching_prefix: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    generated_text: Option<String>,
    /// Wall time to the first token: the pass over the new prompt tokens, including host
    /// attention and per-block graph builds.
    first_token_wall_ms: f64,
    /// Wall time per decode step, including host attention and per-block graph builds.
    decode_wall_ms_per_token: f64,
    /// Memory when the first token is known; its peak covers the prompt pass.
    memory_first_token: Memory,
    /// Memory when the last token is known; its peak covers the decode steps.
    memory_last_token: Memory,
    /// Processor time and energy per decode step.
    decode_per_token: Value,
    /// Counters when the last token is known, with the Neural Engine's share of the memory.
    usage_last_token: Usage,
    /// Key and value bytes held at the end of the turn; what a state round trip through
    /// the host would move per step.
    kv_cache_bytes: usize,
}

/// The rest after `done` tokens in `elapsed`, for one token every `pace` milliseconds.
fn rest(pace: f64, done: usize, elapsed: Duration) -> Duration {
    Duration::from_secs_f64(pace.max(0.0) * done as f64 / 1e3).saturating_sub(elapsed)
}

/// One more generation of the first answer, with `--sustain`.
#[derive(Serialize, Debug, Clone)]
struct Round {
    /// Start, from the end of the conversation.
    seconds: f64,
    ms_per_token: f64,
    /// Without the rests of `--pace`.
    busy_ms_per_token: f64,
    /// Processor time and energy.
    per_token: Value,
    /// The answer was the one of the conversation.
    same_tokens: bool,
}

#[derive(Serialize, Debug, Clone)]
struct Generation {
    strategy: String,
    tokens_match: bool,
    /// Building or loading the graphs of the mapped layers, before the first turn.
    graph_build_seconds: f64,
    /// Relative error of what the layers of each `graph-decoder` graph add, with `--compare`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    graph_errors: Vec<f32>,
    usage_after_build: Usage,
    turns: Vec<Turn>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    rounds: Vec<Round>,
    /// Largest absolute next-token logit difference from the trace, per step of turn 0.
    logit_max_abs_error: Vec<f32>,
    /// Key and value bytes appended per decode step across all layers.
    kv_append_bytes_per_step: usize,
    /// Block agreement with the trace over the first turn.
    prefill: Summary,
    decode: Summary,
}

struct Decoder<'m> {
    model: &'m Granite<'m>,
    caches: Vec<KvCache>,
    /// Tokens whose keys and values are cached, in order.
    cached: Vec<i32>,
    /// Collects the activations before every layer and after the last one.
    trail: Option<Vec<Vec<f32>>>,
}

impl Decoder<'_> {
    /// Keeps the cache of the first `tokens` positions and drops the rest.
    fn truncate(&mut self, tokens: usize) {
        let config = &self.model.config;
        let row = config.hidden_size / config.num_attention_heads * config.num_key_value_heads;
        for cache in &mut self.caches {
            cache.keys.truncate(tokens * row);
            cache.values.truncate(tokens * row);
        }
        self.cached.truncate(tokens);
    }

    /// Runs new tokens through the decoder and returns the next-token logits.
    fn forward(
        &mut self,
        args: &Args,
        runner: &mut Runner,
        strategy: &str,
        tokens: &[i32],
        // Trace, forward call and the first traced row of these tokens.
        reference: Option<(&Trace, usize, usize)>,
        summary: &mut Summary,
    ) -> Result<Vec<f32>> {
        let config = &self.model.config;
        let dim = config.hidden_size;
        let mut hidden: Vec<f32> = tokens
            .iter()
            .flat_map(|&token| self.model.embed.row(token as usize, dim))
            .map(|v| v * config.embedding_multiplier)
            .collect();
        if let Some(graphs) = &mut runner.decoder {
            let logits = graphs.forward(&mut runner.context, config, &hidden, self.cached.len())?;
            self.cached.extend_from_slice(tokens);
            return Ok(logits);
        }
        for (index, layer) in self.model.layers.iter().enumerate() {
            if let Some(trail) = &mut self.trail {
                trail.push(hidden.clone());
            }
            let normed = rms_norm(&hidden, &layer.input_norm, config.rms_norm_eps);
            let attended = attention(
                config,
                layer,
                &mut self.caches[index],
                &normed,
                self.cached.len(),
            );
            for (h, a) in hidden.iter_mut().zip(&attended) {
                *h += a * config.residual_multiplier;
            }
            let normed = rms_norm(&hidden, &layer.post_norm, config.rms_norm_eps);
            let run = run_moe(args, runner, strategy, index, &layer.moe, &normed)
                .with_context(|| format!("MoE block of layer {index}"))?;
            if let Some((trace, call, first)) = reference {
                let rows = first..first + tokens.len();
                let block = trace.block(config, call, index, Some(rows))?;
                let (near_tie, _) = runner.limits(strategy);
                summary.add(
                    &layer.moe,
                    &run,
                    &check_block(&layer.moe, &normed, &run, &block, near_tie),
                );
            }
            for (h, m) in hidden.iter_mut().zip(&run.y) {
                *h += m * config.residual_multiplier;
            }
        }
        if let Some(trail) = &mut self.trail {
            trail.push(hidden.clone());
        }
        self.cached.extend_from_slice(tokens);
        let last = rms_norm(
            &hidden[hidden.len() - dim..],
            &self.model.norm,
            config.rms_norm_eps,
        );
        let mut logits = self.model.embed.linear(&last, dim);
        logits.iter_mut().for_each(|v| *v /= config.logits_scaling);
        Ok(logits)
    }
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(index, _)| index)
}

/// Text of byte-level BPE token ids from `tokenizer.json`, for display only.
fn decode_text(dir: &Path, ids: &[i32]) -> Option<String> {
    let tokenizer: Value =
        serde_json::from_slice(&std::fs::read(dir.join("tokenizer.json")).ok()?).ok()?;
    let by_id: BTreeMap<i64, &str> = tokenizer["model"]["vocab"]
        .as_object()?
        .iter()
        .filter_map(|(token, id)| Some((id.as_i64()?, token.as_str())))
        .collect();
    let tokens = ids
        .iter()
        .map(|id| by_id.get(&i64::from(*id)).copied().unwrap_or("?"));
    Some(bytes_of_byte_level(tokens))
}

/// Byte-level BPE spells each byte as one character: itself where printable, otherwise
/// the character 256 code points above it.
fn bytes_of_byte_level<'a>(tokens: impl Iterator<Item = &'a str>) -> String {
    let bytes: Vec<u8> = tokens
        .flat_map(str::chars)
        .map(|c| (c as u32 % 256) as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Errors of the graphs of `graph-decoder` against the kernel on the first prompt tokens.
fn compare_graphs(
    args: &Args,
    runner: &mut Runner,
    model: &Granite,
    prompt: &[i32],
) -> Result<Vec<f32>> {
    let mut graphs = runner.decoder.take().context("no decoder graphs")?;
    let mut host = Decoder {
        model,
        caches: model.layers.iter().map(|_| KvCache::default()).collect(),
        cached: Vec::new(),
        trail: Some(Vec::new()),
    };
    let tokens = &prompt[..args.graph_tokens.min(prompt.len())];
    let mut summary = Summary::new(KERNEL, "compare");
    host.forward(args, runner, KERNEL, tokens, None, &mut summary)?;
    let trail = host.trail.take().unwrap_or_default();
    let config = &model.config;
    let errors = graphs.compare(&mut runner.context, config, args.chunk_layers, &trail);
    runner.decoder = Some(graphs);
    errors
}

fn generate(
    args: &Args,
    model_dir: &Path,
    runner: &mut Runner,
    model: &Granite,
    trace: &Trace,
) -> Result<Generation> {
    let strategy = args.generate.as_str();
    let config = &model.config;
    let mut decoder = Decoder {
        model,
        caches: model.layers.iter().map(|_| KvCache::default()).collect(),
        cached: Vec::new(),
        trail: None,
    };
    let kv_row = 2
        * size_of::<f32>()
        * config.num_key_value_heads
        * (config.hidden_size / config.num_attention_heads)
        * config.num_hidden_layers;
    let mut prefill = Summary::new(strategy, "generate-prefill");
    let mut decode = Summary::new(strategy, "generate-decode");
    let mut logit_errors = Vec::new();
    let mut turns = Vec::new();
    let start = Instant::now();
    let mut graph_errors = Vec::new();
    if strategy == DECODER {
        runner.decoder = Some(decoder::GraphDecoder::new(
            &mut runner.context,
            model,
            args.chunk_layers,
            args.graph_tokens,
            args.context,
            |layers| eprintln!("{layers} layers: {:?}", Usage::now()),
        )?);
        if args.compare {
            graph_errors = compare_graphs(args, runner, model, &trace.turns[0].0)?;
            println!("error of each graph: {graph_errors:.4?}");
        }
    }
    if strategy == DENSE_CONV {
        for (index, layer) in model.layers.iter().enumerate() {
            if let Moe::Mapped(mapped) = &layer.moe
                && !runner.mapped_graphs.contains_key(&index)
            {
                let graph = mapped_graph(args, runner, mapped)
                    .with_context(|| format!("MoE block of layer {index}"))?;
                runner.mapped_graphs.insert(index, graph);
                eprintln!("layer {index}: {:?}", Usage::now());
            }
        }
    }
    let graph_build_seconds = start.elapsed().as_secs_f64();
    let usage_after_build = Usage::now();
    sample_memory();
    for (turn, (prompt, expected_ids)) in trace.turns.iter().enumerate() {
        // Only the first turn has per-block and per-step reference values.
        let mut generated: Vec<i32> = Vec::new();
        let reused = decoder
            .cached
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
            // The last prompt token must run to produce logits.
            .min(prompt.len() - 1);
        decoder.truncate(reused);
        let start = Instant::now();
        let fresh = &prompt[reused..];
        let chunk = match args.prefill_chunk {
            0 => fresh.len(),
            n => n,
        };
        let mut logits = Vec::new();
        for (index, tokens) in fresh.chunks(chunk).enumerate() {
            let reference = (turn == 0).then_some((trace, 0, index * chunk));
            logits = decoder.forward(args, runner, strategy, tokens, reference, &mut prefill)?;
        }
        let first_token_wall_ms = start.elapsed().as_secs_f64() * 1e3;
        let memory_first_token = sample_memory();
        let before_decode = Usage::now();
        let start = Instant::now();
        for step in 0..expected_ids.len() {
            // Once a token differs the inputs differ too, and the trace says nothing more.
            let comparable = turn == 0 && generated[..] == expected_ids[..step];
            if comparable {
                let expected = &trace.step_logits[step * config.vocab_size..][..config.vocab_size];
                logit_errors.push(
                    logits
                        .iter()
                        .zip(expected)
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs())),
                );
            }
            let token = argmax(&logits) as i32;
            generated.push(token);
            if step + 1 < expected_ids.len() {
                // The trace holds one decode call per generated token but the last.
                let reference =
                    (comparable && token == expected_ids[step]).then_some((trace, step + 1, 0));
                logits =
                    decoder.forward(args, runner, strategy, &[token], reference, &mut decode)?;
            }
        }
        let decode_steps = expected_ids.len().saturating_sub(1).max(1);
        let decode_ms = start.elapsed().as_secs_f64() * 1e3;
        let usage_last_token = Usage::now();
        let report = Turn {
            prompt_tokens: prompt.len(),
            reused_tokens: reused,
            tokens_match: &generated == expected_ids,
            matching_prefix: generated
                .iter()
                .zip(expected_ids)
                .take_while(|(a, b)| a == b)
                .count(),
            generated_text: decode_text(model_dir, &generated),
            generated_ids: generated,
            reference_ids: expected_ids.clone(),
            first_token_wall_ms,
            decode_wall_ms_per_token: decode_ms / decode_steps as f64,
            decode_per_token: usage_last_token.per_step(&before_decode, decode_steps),
            usage_last_token,
            memory_first_token,
            memory_last_token: sample_memory(),
            kv_cache_bytes: kv_row * decoder.cached.len(),
        };
        eprintln!(
            "turn {turn}: {} prompt tokens ({reused} cached), {} generated, tokens match: {}",
            report.prompt_tokens,
            report.generated_ids.len(),
            report.tokens_match
        );
        turns.push(report);
    }
    let mut rounds = Vec::new();
    let sustain = Instant::now();
    while sustain.elapsed().as_secs_f64() < args.sustain {
        let prompt = &trace.turns[0].0;
        if rounds.is_empty() {
            // The conversation went on after this prompt. Later rounds find it in the cache.
            decoder.truncate(0);
            decoder.forward(args, runner, strategy, prompt, None, &mut prefill)?;
        }
        let answer = &turns[0].generated_ids;
        decoder.truncate(prompt.len());
        let (seconds, before, start) = (sustain.elapsed(), Usage::now(), Instant::now());
        let mut token = answer[0];
        let mut same = true;
        let mut busy = Duration::ZERO;
        for (step, expected) in answer[1..].iter().enumerate() {
            let begin = Instant::now();
            let logits = decoder.forward(args, runner, strategy, &[token], None, &mut decode)?;
            token = argmax(&logits) as i32;
            same &= token == *expected;
            busy += begin.elapsed();
            std::thread::sleep(rest(args.pace, step + 1, start.elapsed()));
        }
        let steps = answer.len().saturating_sub(1).max(1);
        rounds.push(Round {
            seconds: seconds.as_secs_f64(),
            ms_per_token: start.elapsed().as_secs_f64() * 1e3 / steps as f64,
            busy_ms_per_token: busy.as_secs_f64() * 1e3 / steps as f64,
            per_token: Usage::now().per_step(&before, steps),
            same_tokens: same,
        });
    }
    Ok(Generation {
        strategy: strategy.to_string(),
        tokens_match: turns.iter().all(|turn| turn.tokens_match),
        graph_build_seconds,
        graph_errors,
        usage_after_build,
        turns,
        rounds,
        logit_max_abs_error: logit_errors,
        kv_append_bytes_per_step: kv_row,
        prefill,
        decode,
    })
}

fn print_summary(summaries: &[&Summary]) {
    println!(
        "{:<17} {:<20} {:>6} {:>6} {:>8} {:>9} {:>10} {:>13} {:>6} {:>5} {:>9} {:>10} {:>9}",
        "phase",
        "strategy",
        "blocks",
        "tokens",
        "id-diff",
        "rel-err",
        "experts",
        "rows",
        "passes",
        "sync",
        "route-B",
        "step-ms",
        "correct"
    );
    for s in summaries {
        println!(
            "{:<17} {:<20} {:>6} {:>6} {:>8} {:>9.1e} {:>10} {:>13} {:>6} {:>5} {:>9} {:>10.1} {:>9}",
            s.phase,
            s.strategy,
            s.blocks,
            s.tokens,
            format!("{}/{}", s.unexplained_mismatch_tokens, s.id_mismatch_tokens),
            s.max_relative_error,
            format!("{}/{}", s.experts_executed, s.experts_available),
            format!("{}/{}", s.expert_rows_computed, s.expert_rows_needed),
            s.passes,
            s.sync_points,
            s.routing_read_bytes + s.routing_write_bytes,
            s.step_ms,
            if s.correct { "yes" } else { "NO" },
        );
    }
    println!("id-diff: tokens whose expert set differs from the trace, off-a-tie/all");
}

fn megabytes(bytes: u64) -> f64 {
    bytes as f64 / 1e6
}

/// Generated token ids of every turn in a report.
fn report_tokens(report: &Value) -> Vec<Vec<i64>> {
    let turns = report["generation"]["turns"].as_array();
    turns
        .into_iter()
        .flatten()
        .map(|turn| {
            let ids = turn["generated_ids"].as_array().into_iter().flatten();
            ids.filter_map(Value::as_i64).collect()
        })
        .collect()
}

/// The only type `graph-decoder` has, 8-bit weights and float16 values, or `None` for a strategy that
/// follows `--precision`.
fn decoder_precision(generate: &str, requested: &str) -> Result<Option<Precision>> {
    match (generate, requested) {
        (DECODER, "auto" | "w8") => Ok(Some(Precision::W8)),
        (DECODER, other) => bail!(
            "--generate {DECODER} runs on 8-bit weights and float16 values: --precision {other} has no \
             effect on it, use w8 or auto"
        ),
        _ => Ok(None),
    }
}

fn run(args: &Args) -> Result<Value> {
    let threads = set_threads(args.threads);
    if let Some(target) = &args.write_int8 {
        return write_int8(&args.model_dir, target);
    }
    let mapped = match args.weights.as_str() {
        "f32" => false,
        "mapped" => true,
        other => bail!("unknown --weights {other}"),
    };
    let model_dir = device::input_path(&args.model_dir);
    let start = Instant::now();
    let checkpoint = FileMap::open(&model_dir.join("model.safetensors"))?;
    // A replay of a few layers must not pay for the whole model.
    let layers = (args.generate == "none" && args.replay_layers > 0).then_some(args.replay_layers);
    let model = Granite::load(&model_dir, checkpoint.bytes(), mapped, layers)?;
    let load_seconds = start.elapsed().as_secs_f64();
    let memory_after_load = sample_memory();
    eprintln!("loaded checkpoint in {load_seconds:.1} s");
    let trace_path = args.trace.as_ref().context("--trace is required")?;
    let trace_file = FileMap::open(&device::input_path(trace_path))?;
    let trace = Trace::open(trace_file.bytes(), &model.config)?;
    let mut target = args.target.clone();
    target.carry_state = args.generate == DECODER && args.carry_cache;
    let fixed_precision = decoder_precision(&args.generate, &args.target.precision)?;
    let context = target.create_context()?;
    if args.plan {
        let mut context = context;
        let sizes = (args.chunk_layers, args.graph_tokens, args.context);
        return Ok(json!({ "plan": decoder::plan(&mut context, &model, sizes)? }));
    }
    let mut runner = Runner {
        decode_graphs: BTreeMap::new(),
        mapped_graphs: BTreeMap::new(),
        decoder: None,
        precision: match fixed_precision {
            Some(precision) => precision,
            None => args.target.precision(&context)?,
        },
        context,
    };
    let replayed = replay(args, &mut runner, &model, &trace)?;
    let memory_after_replay = sample_memory();
    let generation = match args.generate.as_str() {
        "none" => None,
        _ => Some(generate(args, &model_dir, &mut runner, &model, &trace)?),
    };
    let expected = match &args.expect {
        Some(path) => {
            let path = device::input_path(path);
            let text = std::fs::read(&path).with_context(|| format!("{}", path.display()))?;
            Some(report_tokens(&serde_json::from_slice(&text)?))
        }
        None => None,
    };

    let mut rows: Vec<&Summary> = replayed.iter().collect();
    if let Some(generation) = &generation {
        rows.extend([&generation.prefill, &generation.decode]);
    }
    print_summary(&rows);
    println!(
        "memory MB (resident / private / peak): after load {:.0} / {:.0} / {:.0}",
        megabytes(memory_after_load.resident_bytes),
        megabytes(memory_after_load.private_bytes),
        megabytes(memory_after_load.peak_bytes)
    );
    for (index, turn) in generation.iter().flat_map(|g| g.turns.iter().enumerate()) {
        let memory = |m: &Memory| {
            format!(
                "{:.0} / {:.0} / {:.0}",
                megabytes(m.resident_bytes),
                megabytes(m.private_bytes),
                megabytes(m.peak_bytes)
            )
        };
        println!(
            "turn {index}: {} prompt tokens ({} cached), first token {:.0} ms [{}], {} tokens at {:.0} ms each [{}], match: {}{}",
            turn.prompt_tokens,
            turn.reused_tokens,
            turn.first_token_wall_ms,
            memory(&turn.memory_first_token),
            turn.generated_ids.len(),
            turn.decode_wall_ms_per_token,
            memory(&turn.memory_last_token),
            turn.tokens_match,
            turn.generated_text
                .as_ref()
                .map(|text| format!("\n  {text:?}"))
                .unwrap_or_default(),
        );
    }
    let config = &model.config;
    let context = &runner.context;
    let mut report = json!({
        "schema": 1,
        "example": "moe_granite",
        "backend": format!("{:?}", context.rustnn_backend()),
        "device_hint": args.target.device,
        "route": args.target.route,
        "device_type": format!("{:?}", context.rustnn_device_type()),
        "target": format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        "debug_build": cfg!(debug_assertions),
        "precision": runner.precision.name(),
        "tolerance": {"f32": TOLERANCE, "f16": TOLERANCE_F16},
        "near_tie": {"f32": NEAR_TIE, "f16": NEAR_TIE_F16},
        "weights": args.weights,
        "quantized": model.quantized,
        "threads": threads,
        "memory_after_replay": memory_after_replay,
        "load_seconds": load_seconds,
        "memory_after_load": memory_after_load,
        "model": {
            "layers": config.num_hidden_layers,
            "dim": config.hidden_size,
            "hidden": config.intermediate_size,
            "experts": config.num_local_experts,
            "k": config.num_experts_per_tok,
            "expert_weight_bytes": model.layers[0].moe.expert_weight_bytes(),
        },
        "replay": replayed,
        "generation": generation,
    });
    if let Some(expected) = expected {
        let matches = !expected.is_empty() && report_tokens(&report) == expected;
        println!("token ids equal the expected report: {matches}");
        report["tokens_match_expected"] = json!(matches);
    }
    Ok(report)
}

/// Fails on the first check of the report that did not hold.
fn verdict(report: &Value) -> Result<()> {
    let replays = report["replay"].as_array();
    ensure!(
        replays.is_none_or(|rows| rows.iter().all(|row| row["correct"] == json!(true))),
        "a replayed strategy is incorrect"
    );
    ensure!(
        report["quantized"] == json!(true) || report["generation"]["tokens_match"] != json!(false),
        "generated tokens differ from the reference"
    );
    ensure!(
        report["tokens_match_expected"] != json!(false),
        "generated tokens differ from the expected report"
    );
    Ok(())
}

/// Runs the command line `arguments` (program name first) and reports the result.
pub fn entry(arguments: impl IntoIterator<Item = OsString>) {
    let args = Args::parse_from(arguments);
    device::finish(run(&args), args.json.as_deref(), verdict);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_decoder_refuses_a_precision_it_would_ignore() {
        for requested in ["auto", "w8"] {
            assert_eq!(
                decoder_precision(DECODER, requested).unwrap(),
                Some(Precision::W8)
            );
        }
        for requested in ["f16", "f32"] {
            assert!(decoder_precision(DECODER, requested).is_err());
            assert_eq!(decoder_precision(KERNEL, requested).unwrap(), None);
        }
    }

    #[test]
    fn a_paced_answer_rests_only_for_the_time_it_is_ahead() {
        let ms = Duration::from_millis;
        assert_eq!(rest(150.0, 1, ms(60)), ms(90));
        assert_eq!(rest(150.0, 2, ms(210)), ms(90));
        assert_eq!(rest(150.0, 2, ms(400)), Duration::ZERO);
        assert_eq!(rest(0.0, 5, ms(1)), Duration::ZERO);
    }

    #[test]
    fn bfloat16_widens_exactly() {
        assert_eq!(bf16_to_f32(&0x3f80u16.to_le_bytes()), 1.0);
        assert_eq!(bf16_to_f32(&0xc020u16.to_le_bytes()), -2.5);
    }

    #[test]
    fn linear_layout_converts_to_row_vector_layout() {
        let (experts, dim, hidden, k) = (2, 3, 2, 1);
        let mut rng = model::Rng::new(7);
        let router = rng.fill(experts * dim, 1.0);
        let input = rng.fill(experts * 2 * hidden * dim, 1.0);
        let output = rng.fill(experts * dim * hidden, 1.0);
        let layer = moe_layer_from_linear(&router, &input, &output, (experts, dim, hidden, k));
        let x = [0.5f32, -1.0, 2.0];
        // nn.Linear semantics computed directly on the [out, in] matrices.
        let linear = |weights: &[f32], x: &[f32], input: usize| {
            Matrix::F32(weights.to_vec()).linear(x, input)
        };
        let logits = linear(&router, &x, dim);
        for (ours, theirs) in layer.logits(&x).iter().zip(&logits) {
            assert!((ours - theirs).abs() < 1e-6);
        }
        for e in 0..experts {
            let projected = linear(&input[e * 2 * hidden * dim..][..2 * hidden * dim], &x, dim);
            let mixed: Vec<f32> = (0..hidden)
                .map(|h| model::silu(projected[h]) * projected[hidden + h])
                .collect();
            let expected = linear(&output[e * dim * hidden..][..dim * hidden], &mixed, hidden);
            let mut actual = vec![0.0f32; dim];
            layer.expert(e, &x, &mut actual);
            for (a, b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-5, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn rotation_preserves_norm_and_is_identity_at_position_zero() {
        let original = [1.0f32, 2.0, 3.0, 4.0];
        let mut head = original;
        rotate(&mut head, 0, 10000.0);
        assert_eq!(head, original);
        rotate(&mut head, 5, 10000.0);
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>();
        assert!((norm(&head) - norm(&original)).abs() < 1e-4);
        // Pair (0, 2) rotates by the full angle: 5 radians.
        let (sin, cos) = 5.0f32.sin_cos();
        assert!((head[0] - (cos - 3.0 * sin)).abs() < 1e-5);
        assert!((head[2] - (3.0 * cos + sin)).abs() < 1e-5);
    }

    #[test]
    fn rms_norm_scales_to_unit_mean_square() {
        let out = rms_norm(&[3.0, 4.0], &[1.0, 2.0], 0.0);
        let rms = (12.5f32).sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-6);
        assert!((out[1] - 8.0 / rms).abs() < 1e-6);
    }

    #[test]
    fn near_tie_mismatch_is_explained_and_other_mismatch_is_not() {
        let layer = Moe::Dense(MoeLayer {
            dim: 2,
            hidden: 1,
            experts: 3,
            k: 1,
            norm: RouterNorm::SoftmaxOverTopK,
            // logits = x @ router: token [1, 0] scores [1, 1, 0]; token [0, 1] scores [0, 0, 5].
            router: vec![1.0, 1.0, 0.0, 0.0, 0.0, 5.0],
            gate: vec![0.0; 6],
            up: vec![0.0; 6],
            down: vec![0.0; 6],
        });
        let x = [1.0f32, 0.0, 0.0, 1.0];
        let run = |ids: Vec<i32>| MoeRun {
            y: vec![0.0; 4],
            routing: Routing {
                k: 1,
                ids,
                weights: vec![1.0; 2],
            },
            build_us: 0.0,
            step_us: 0.0,
            meter: Meter::default(),
            experts_executed: 0,
            rows_computed: 0,
            passes: 1,
            weight_bytes_materialized_if_copied: 0,
        };
        let reference = TraceBlock {
            x: x.to_vec(),
            y: vec![0.0; 4],
            ids: vec![0, 2],
            weights: vec![1.0; 2],
        };
        let tie = check_block(&layer, &x, &run(vec![1, 2]), &reference, NEAR_TIE);
        assert_eq!(
            (tie.id_mismatch_tokens, tie.unexplained_mismatch_tokens),
            (1, 0)
        );
        let wrong = check_block(&layer, &x, &run(vec![0, 1]), &reference, NEAR_TIE);
        assert_eq!(
            (wrong.id_mismatch_tokens, wrong.unexplained_mismatch_tokens),
            (1, 1)
        );
    }

    #[test]
    fn mapped_kernel_matches_the_dense_reference_on_the_same_bfloat16_weights() {
        let (experts, dim, hidden, k, tokens) = (5, 12, 7, 2, 9);
        let mut rng = model::Rng::new(11);
        // Values representable in bfloat16, as bytes and as the float32 they widen to.
        let mut tensor = |len: usize| {
            let bytes: Vec<u8> = rng
                .fill(len, 1.0)
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            let values: Vec<f32> = bytes.chunks_exact(2).map(bf16_to_f32).collect();
            (bytes, values)
        };
        let (router_bytes, router) = tensor(experts * dim);
        let (input_bytes, input) = tensor(experts * 2 * hidden * dim);
        let (output_bytes, output) = tensor(experts * dim * hidden);
        let x = model::Rng::new(3).fill(tokens * dim, 1.0);

        let dense = moe_layer_from_linear(&router, &input, &output, (experts, dim, hidden, k));
        let routing = dense.route(&x);
        let expected = dense.reference(&x, &routing);
        let mapped = MappedMoe {
            router: Matrix::Bf16(&router_bytes),
            input: Matrix::Bf16(&input_bytes),
            output: Matrix::Bf16(&output_bytes),
            experts,
            dim,
            hidden,
            k,
        };
        let (y, mapped_routing, executed, passes) = mapped.run(&x, 256);
        assert_eq!(passes, 1);
        assert_eq!(mapped_routing.ids, routing.ids);
        assert_eq!(executed, routing.distinct_experts(experts));
        let (error, scale) = model::max_abs_error(&y, &expected);
        assert!(error <= 1e-5 * scale.max(1.0), "{error} at scale {scale}");
        for (a, b) in mapped_routing.weights.iter().zip(&routing.weights) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn a_later_turn_reuses_the_cached_prefix_only() {
        let cached = [1, 2, 3, 4];
        let prefix = |prompt: &[i32]| {
            cached
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count()
                .min(prompt.len() - 1)
        };
        assert_eq!(prefix(&[1, 2, 3, 4, 5, 6]), 4);
        assert_eq!(prefix(&[1, 2, 9, 4]), 2);
        // An identical prompt still runs its last token to produce logits.
        assert_eq!(prefix(&[1, 2, 3, 4]), 3);
    }

    #[test]
    fn byte_level_tokens_decode_to_utf8() {
        // "\u{120}" is a space, "\u{c3}\u{a9}" the two bytes of e-acute.
        let text = bytes_of_byte_level(["\u{120}Mus", "\u{c3}\u{a9}", "e"].into_iter());
        assert_eq!(text, " Mus\u{e9}e");
    }

    #[test]
    fn mapped_kernel_result_depends_on_neither_threads_nor_scratch() {
        // Large enough for `for_each_row` to start threads.
        let (experts, dim, hidden, k, tokens) = (6, 96, 64, 3, 40);
        let mut rng = model::Rng::new(5);
        let mut stored =
            |rows: usize, columns: usize| quantize_rows(&rng.fill(rows * columns, 1.0), columns);
        let router = stored(experts, dim);
        let input = stored(experts * 2 * hidden, dim);
        let output = stored(experts * dim, hidden);
        let i8 = |(weights, scales): &'static (Vec<u8>, Vec<u8>)| Matrix::I8 { weights, scales };
        let leak = |stored: (Vec<u8>, Vec<u8>)| -> &'static _ { Box::leak(Box::new(stored)) };
        let moe = MappedMoe {
            router: i8(leak(router)),
            input: i8(leak(input)),
            output: i8(leak(output)),
            experts,
            dim,
            hidden,
            k,
        };
        let x = model::Rng::new(9).fill(tokens * dim, 1.0);
        let run = |threads: usize, scratch: usize| {
            THREADS.store(threads, Ordering::Relaxed);
            let result = moe.run(&x, scratch);
            THREADS.store(1, Ordering::Relaxed);
            result
        };
        let (expected, routing, executed, _) = run(1, tokens * k);
        for (threads, scratch) in [(4, tokens * k), (3, 50), (1, 1)] {
            let (y, other, ran, passes) = run(threads, scratch);
            assert_eq!(y, expected, "{threads} threads, {scratch} scratch rows");
            assert_eq!(other.ids, routing.ids);
            assert_eq!(ran, executed);
            assert_eq!(passes, (tokens * k).div_ceil(scratch));
        }
    }

    #[test]
    fn eight_bit_rows_stay_within_half_a_step() {
        let values = model::Rng::new(2).fill(4 * 33, 3.0);
        let (weights, scales) = quantize_rows(&values, 33);
        let matrix = Matrix::I8 {
            weights: &weights,
            scales: &scales,
        };
        let x = model::Rng::new(4).fill(33, 1.0);
        for row in 0..4 {
            let restored = matrix.row(row, 33);
            let step = le_f32(&scales[row * 4..]);
            for (a, b) in restored.iter().zip(&values[row * 33..]) {
                assert!((a - b).abs() <= 0.501 * step);
            }
            let mut product = [0.0];
            matrix.apply(row, &x, &mut product);
            // Float16 products on Arm.
            assert!((product[0] - dot(&restored, &x)).abs() < 2e-2);
        }
        // A row of zeros keeps a usable scale.
        let (weights, scales) = quantize_rows(&[0.0; 3], 3);
        assert!(weights.iter().all(|&w| w == 0) && le_f32(&scales) > 0.0);
    }

    #[test]
    fn verdict_requires_the_trace_only_for_unrounded_weights() {
        let report = |quantized: bool, matched: bool, expected: Value| {
            json!({
                "replay": [{"correct": true}],
                "quantized": quantized,
                "generation": {"tokens_match": matched},
                "tokens_match_expected": expected,
            })
        };
        assert!(verdict(&report(false, true, Value::Null)).is_ok());
        assert!(verdict(&report(false, false, Value::Null)).is_err());
        assert!(verdict(&report(true, false, Value::Null)).is_ok());
        assert!(verdict(&report(true, false, json!(true))).is_ok());
        assert!(verdict(&report(true, false, json!(false))).is_err());
        assert!(verdict(&json!({"replay": [{"correct": false}]})).is_err());
    }
}
