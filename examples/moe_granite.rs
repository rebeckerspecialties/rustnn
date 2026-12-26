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
//! Real router logits come close to ties at the selection edge. A token whose ids differ
//! from the trace is reported with its margin; below [`NEAR_TIE`] the difference is the
//! implementation-defined order of topK, not an error.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use rustnn::mlcontext::MLContext;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

// The shared modules also serve `moe_routed_layer`; this example uses a subset.
#[allow(dead_code)]
#[path = "moe_routed_layer/graphs.rs"]
mod graphs;
#[allow(dead_code)]
#[path = "moe_routed_layer/kernels.rs"]
mod kernels;
#[allow(dead_code)]
#[path = "moe_routed_layer/model.rs"]
mod model;

use graphs::Meter;
use model::{MoeLayer, RouterNorm, Routing};

/// Router-logit gap under which a different selection is a tie-order difference.
const NEAR_TIE: f32 = 1e-4;
/// Relative tolerance of a block output against the float32 PyTorch trace.
const TOLERANCE: f32 = 2e-3;
const KERNEL: &str = "kernel";

#[derive(Parser, Debug, Clone)]
#[command(about = "GraniteMoe checkpoint through the routed MoE strategies")]
struct Args {
    /// Directory with `config.json`, `model.safetensors` and optionally `tokenizer.json`.
    #[arg(long)]
    model_dir: PathBuf,
    /// Trace written by `scripts/moe_granite_reference_trace.py`.
    #[arg(long)]
    trace: PathBuf,
    /// Runtime: auto, burn-cpu, onnx, coreml, litert or trtx (must be compiled in).
    #[arg(long, default_value = "auto")]
    backend: String,
    #[arg(long)]
    accelerated: bool,
    /// Comma separated strategies to replay: kernel, graph-dense-all, graph-gather-matmul,
    /// graph-split-grouped. `none` skips the replay.
    #[arg(
        long,
        default_value = "kernel,graph-dense-all,graph-gather-matmul,graph-split-grouped"
    )]
    replay: String,
    /// Layers to replay (first N); 0 replays all.
    #[arg(long, default_value_t = 0)]
    replay_layers: usize,
    /// Strategy that runs the MoE blocks during generation, or `none` to skip it.
    #[arg(long, default_value = KERNEL)]
    generate: String,
    /// Bucket slots per expert of the split strategy, as a multiple of the balanced load.
    #[arg(long, default_value_t = 1.5)]
    bucket_slack: f64,
    /// Packed scratch rows of the grouped kernel; 0 uses the balanced bucket total.
    #[arg(long, default_value_t = 0)]
    scratch_rows: usize,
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
        other => bail!("{name}: unsupported dtype {other:?}"),
    })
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

struct DecoderLayer {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    moe: MoeLayer,
}

struct Granite {
    config: Config,
    embed: Vec<f32>,
    layers: Vec<DecoderLayer>,
    norm: Vec<f32>,
}

impl Granite {
    fn load(dir: &Path) -> Result<Self> {
        let config: Config = serde_json::from_slice(
            &std::fs::read(dir.join("config.json")).context("reading config.json")?,
        )?;
        let bytes = std::fs::read(dir.join("model.safetensors")).context("reading weights")?;
        let archive = SafeTensors::deserialize(&bytes)?;
        let (d, i, e) = (
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
        );
        let kv = d / config.num_attention_heads * config.num_key_value_heads;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let name = |suffix: &str| format!("model.layers.{index}.{suffix}");
            let get = |suffix: &str, shape: &[usize]| float_tensor(&archive, &name(suffix), shape);
            let moe = moe_layer_from_linear(
                &get("block_sparse_moe.router.layer.weight", &[e, d])?,
                &get("block_sparse_moe.input_linear.weight", &[e, 2 * i, d])?,
                &get("block_sparse_moe.output_linear.weight", &[e, d, i])?,
                (e, d, i, config.num_experts_per_tok),
            );
            layers.push(DecoderLayer {
                input_norm: get("input_layernorm.weight", &[d])?,
                post_norm: get("post_attention_layernorm.weight", &[d])?,
                q: get("self_attn.q_proj.weight", &[d, d])?,
                k: get("self_attn.k_proj.weight", &[kv, d])?,
                v: get("self_attn.v_proj.weight", &[kv, d])?,
                o: get("self_attn.o_proj.weight", &[d, d])?,
                moe,
            });
        }
        Ok(Self {
            embed: float_tensor(
                &archive,
                "model.embed_tokens.weight",
                &[config.vocab_size, d],
            )?,
            norm: float_tensor(&archive, "model.norm.weight", &[d])?,
            layers,
            config,
        })
    }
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

/// `x [rows, input] @ weight[out, input]^T`, the `nn.Linear` convention without bias.
fn linear(weight: &[f32], x: &[f32], input: usize) -> Vec<f32> {
    x.chunks_exact(input)
        .flat_map(|row| weight.chunks_exact(input).map(move |w| dot(w, row)))
        .collect()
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
    let mut q = linear(&layer.q, x, dim);
    let mut k = linear(&layer.k, x, dim);
    let v = linear(&layer.v, x, dim);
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
    linear(&layer.o, &mixed, dim)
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

fn run_moe(
    args: &Args,
    context: &mut MLContext,
    strategy: &str,
    layer: &MoeLayer,
    x: &[f32],
) -> Result<MoeRun> {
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
    let start = Instant::now();
    let mut graph = graphs::build(strategy, context, layer, tokens, bucket)?;
    let build_us = start.elapsed().as_secs_f64() * 1e6;
    let mut meter = Meter::default();
    let start = Instant::now();
    let y = graph.step(context, x, &mut meter)?;
    let step_us = start.elapsed().as_secs_f64() * 1e6;
    let routing = graph.routing(context)?;
    let counters = graph.counters();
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

/// Reference values of one MoE block from the trace.
struct TraceBlock {
    x: Vec<f32>,
    y: Vec<f32>,
    ids: Vec<i32>,
    weights: Vec<f32>,
}

struct Trace<'a> {
    archive: SafeTensors<'a>,
    prompt: Vec<i32>,
    generated: Vec<i32>,
    step_logits: Vec<f32>,
}

impl<'a> Trace<'a> {
    fn open(bytes: &'a [u8], config: &Config) -> Result<Self> {
        let archive = SafeTensors::deserialize(bytes)?;
        let prompt = int_tensor(&archive, "prompt_ids")?.1;
        let generated = int_tensor(&archive, "generated_ids")?.1;
        let step_logits = float_tensor(
            &archive,
            "step_logits",
            &[generated.len(), config.vocab_size],
        )?;
        Ok(Self {
            archive,
            prompt,
            generated,
            step_logits,
        })
    }

    /// Forward call 0 is the prompt; call `n` is the decode step after `n` generated tokens.
    fn block(&self, config: &Config, call: usize, layer: usize) -> Result<TraceBlock> {
        let name = |part: &str| format!("call{call}.layer{layer}.{part}");
        let (shape, ids) = int_tensor(&self.archive, &name("ids"))?;
        let (tokens, k) = (shape[0], shape[1]);
        let dim = config.hidden_size;
        Ok(TraceBlock {
            x: float_tensor(&self.archive, &name("x"), &[tokens, dim])?,
            y: float_tensor(&self.archive, &name("y"), &[tokens, dim])?,
            weights: float_tensor(&self.archive, &name("weights"), &[tokens, k])?,
            ids,
        })
    }
}

/// Agreement of one block evaluation with the trace.
#[derive(Default, Debug, Clone, PartialEq)]
struct BlockCheck {
    tokens: usize,
    /// Tokens whose selected expert set differs from the trace.
    id_mismatch_tokens: usize,
    /// Of those, tokens whose selection margin is at least [`NEAR_TIE`].
    unexplained_mismatch_tokens: usize,
    min_margin: f32,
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

fn check_block(layer: &MoeLayer, x: &[f32], run: &MoeRun, reference: &TraceBlock) -> BlockCheck {
    let (dim, k, experts) = (layer.dim, layer.k, layer.experts);
    let tokens = x.len() / dim;
    let logits = layer.logits(x);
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
            check.unexplained_mismatch_tokens += usize::from(margin >= NEAR_TIE);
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

    fn add(&mut self, layer: &MoeLayer, run: &MoeRun, check: &BlockCheck) {
        self.blocks += 1;
        self.tokens += check.tokens;
        self.id_mismatch_tokens += check.id_mismatch_tokens;
        self.unexplained_mismatch_tokens += check.unexplained_mismatch_tokens;
        self.min_selection_margin = self.min_selection_margin.min(check.min_margin);
        self.max_relative_error = self.max_relative_error.max(check.relative_error);
        self.max_weight_error = self.max_weight_error.max(check.weight_error);
        self.experts_available += layer.experts;
        self.experts_executed += run.experts_executed;
        self.expert_rows_computed += run.rows_computed;
        self.expert_rows_needed += check.tokens * layer.k;
        self.passes += run.passes;
        let load = run.routing.counts(layer.experts).into_iter().max();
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
    context: &mut MLContext,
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
        for (phase, call) in [("replay-prefill", 0), ("replay-decode", 1)] {
            let mut summary = Summary::new(strategy, phase);
            for (index, layer) in model.layers.iter().take(layers).enumerate() {
                let reference = trace.block(&model.config, call, index)?;
                match run_moe(args, context, strategy, &layer.moe, &reference.x) {
                    Ok(run) => {
                        let check = check_block(&layer.moe, &reference.x, &run, &reference);
                        summary.add(&layer.moe, &run, &check);
                        if check.unexplained_mismatch_tokens > 0 {
                            summary.fail(format!("layer {index}: expert ids differ off a tie"));
                        } else if check.relative_error.is_nan() || check.relative_error > TOLERANCE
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

#[derive(Serialize, Debug, Clone)]
struct Generation {
    strategy: String,
    prompt_tokens: usize,
    generated_ids: Vec<i32>,
    reference_ids: Vec<i32>,
    tokens_match: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    generated_text: Option<String>,
    /// Largest absolute next-token logit difference from the trace, per step.
    logit_max_abs_error: Vec<f32>,
    /// Wall time of the prompt pass, including host attention and per-block graph builds.
    prefill_wall_ms: f64,
    /// Wall time per decode step, including host attention and per-block graph builds.
    decode_wall_ms_per_token: f64,
    /// Key and value bytes appended per decode step across all layers.
    kv_append_bytes_per_step: usize,
    /// Key and value bytes held at the end; what a non-aliased state round trip would move.
    kv_cache_bytes_at_end: usize,
    prefill: Summary,
    decode: Summary,
}

struct Decoder<'m> {
    model: &'m Granite,
    caches: Vec<KvCache>,
    position: usize,
}

impl Decoder<'_> {
    /// Runs new tokens through the decoder and returns the next-token logits.
    fn forward(
        &mut self,
        args: &Args,
        context: &mut MLContext,
        strategy: &str,
        tokens: &[i32],
        reference: Option<(&Trace, usize)>,
        summary: &mut Summary,
    ) -> Result<Vec<f32>> {
        let config = &self.model.config;
        let dim = config.hidden_size;
        let mut hidden: Vec<f32> = tokens
            .iter()
            .flat_map(|&token| {
                self.model.embed[token as usize * dim..][..dim]
                    .iter()
                    .map(|v| v * config.embedding_multiplier)
            })
            .collect();
        for (index, layer) in self.model.layers.iter().enumerate() {
            let normed = rms_norm(&hidden, &layer.input_norm, config.rms_norm_eps);
            let attended = attention(
                config,
                layer,
                &mut self.caches[index],
                &normed,
                self.position,
            );
            for (h, a) in hidden.iter_mut().zip(&attended) {
                *h += a * config.residual_multiplier;
            }
            let normed = rms_norm(&hidden, &layer.post_norm, config.rms_norm_eps);
            let run = run_moe(args, context, strategy, &layer.moe, &normed)
                .with_context(|| format!("MoE block of layer {index}"))?;
            if let Some((trace, call)) = reference {
                let block = trace.block(config, call, index)?;
                summary.add(
                    &layer.moe,
                    &run,
                    &check_block(&layer.moe, &normed, &run, &block),
                );
            }
            for (h, m) in hidden.iter_mut().zip(&run.y) {
                *h += m * config.residual_multiplier;
            }
        }
        self.position += tokens.len();
        let last = rms_norm(
            &hidden[hidden.len() - dim..],
            &self.model.norm,
            config.rms_norm_eps,
        );
        let mut logits = linear(&self.model.embed, &last, dim);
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

/// Best-effort text of byte-level BPE token ids from `tokenizer.json`, for display only.
fn decode_text(dir: &Path, ids: &[i32]) -> Option<String> {
    let tokenizer: Value =
        serde_json::from_slice(&std::fs::read(dir.join("tokenizer.json")).ok()?).ok()?;
    let by_id: BTreeMap<i64, &str> = tokenizer["model"]["vocab"]
        .as_object()?
        .iter()
        .filter_map(|(token, id)| Some((id.as_i64()?, token.as_str())))
        .collect();
    let text: String = ids
        .iter()
        .map(|id| by_id.get(&i64::from(*id)).copied().unwrap_or("?"))
        .collect();
    Some(text.replace('\u{120}', " ").replace('\u{10a}', "\n"))
}

fn generate(
    args: &Args,
    context: &mut MLContext,
    model: &Granite,
    trace: &Trace,
) -> Result<Generation> {
    let strategy = args.generate.as_str();
    let config = &model.config;
    let mut decoder = Decoder {
        model,
        caches: model.layers.iter().map(|_| KvCache::default()).collect(),
        position: 0,
    };
    let mut prefill = Summary::new(strategy, "generate-prefill");
    let mut decode = Summary::new(strategy, "generate-decode");
    let mut generated = Vec::new();
    let mut logit_errors = Vec::new();
    let start = Instant::now();
    let mut logits = decoder.forward(
        args,
        context,
        strategy,
        &trace.prompt,
        Some((trace, 0)),
        &mut prefill,
    )?;
    let prefill_wall_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    for step in 0..trace.generated.len() {
        let expected = &trace.step_logits[step * config.vocab_size..][..config.vocab_size];
        logit_errors.push(
            logits
                .iter()
                .zip(expected)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs())),
        );
        let token = argmax(&logits) as i32;
        generated.push(token);
        eprintln!(
            "token {step}: {token} (reference {})",
            trace.generated[step]
        );
        if step + 1 < trace.generated.len() {
            // The trace holds one decode call per generated token but the last.
            logits = decoder.forward(
                args,
                context,
                strategy,
                &[token],
                Some((trace, step + 1)),
                &mut decode,
            )?;
        }
    }
    let decode_steps = trace.generated.len().saturating_sub(1).max(1);
    let kv_row = 2
        * size_of::<f32>()
        * config.num_key_value_heads
        * (config.hidden_size / config.num_attention_heads)
        * config.num_hidden_layers;
    Ok(Generation {
        strategy: strategy.to_string(),
        prompt_tokens: trace.prompt.len(),
        tokens_match: generated == trace.generated,
        generated_text: decode_text(&args.model_dir, &generated),
        generated_ids: generated,
        reference_ids: trace.generated.clone(),
        logit_max_abs_error: logit_errors,
        prefill_wall_ms,
        decode_wall_ms_per_token: start.elapsed().as_secs_f64() * 1e3 / decode_steps as f64,
        kv_append_bytes_per_step: kv_row,
        kv_cache_bytes_at_end: kv_row * decoder.position,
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
    println!(
        "id-diff: tokens whose expert set differs from the trace, off-a-tie/all (margin {NEAR_TIE})"
    );
}

fn run(args: &Args) -> Result<Value> {
    let start = Instant::now();
    let model = Granite::load(&args.model_dir)?;
    eprintln!(
        "loaded checkpoint in {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let trace_bytes = std::fs::read(&args.trace).context("reading the trace")?;
    let trace = Trace::open(&trace_bytes, &model.config)?;
    let mut context = graphs::create_context(&args.backend, args.accelerated)?;
    let replayed = replay(args, &mut context, &model, &trace)?;
    let generation = match args.generate.as_str() {
        "none" => None,
        _ => Some(generate(args, &mut context, &model, &trace)?),
    };

    let mut rows: Vec<&Summary> = replayed.iter().collect();
    if let Some(generation) = &generation {
        rows.extend([&generation.prefill, &generation.decode]);
    }
    print_summary(&rows);
    if let Some(generation) = &generation {
        println!(
            "generated {:?} {}; reference {:?}; tokens match: {}",
            generation.generated_ids,
            generation
                .generated_text
                .as_ref()
                .map(|text| format!("{text:?}"))
                .unwrap_or_default(),
            generation.reference_ids,
            generation.tokens_match
        );
    }
    let config = &model.config;
    Ok(json!({
        "schema": 1,
        "example": "moe_granite",
        "backend": format!("{:?}", context.rustnn_backend()),
        "device_type": format!("{:?}", context.rustnn_device_type()),
        "target": format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        "debug_build": cfg!(debug_assertions),
        "near_tie_margin": NEAR_TIE,
        "tolerance": TOLERANCE,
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
    }))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let report = run(&args)?;
    if let Some(path) = &args.json {
        std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
        println!("wrote {}", path.display());
    }
    let replay_ok = report["replay"]
        .as_array()
        .is_none_or(|rows| rows.iter().all(|row| row["correct"] == json!(true)));
    let tokens_ok = report["generation"]["tokens_match"] != json!(false);
    ensure!(replay_ok, "a replayed strategy disagrees with the trace");
    ensure!(tokens_ok, "generated tokens differ from the reference");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let layer = MoeLayer {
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
        };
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
        let tie = check_block(&layer, &x, &run(vec![1, 2]), &reference);
        assert_eq!(
            (tie.id_mismatch_tokens, tie.unexplained_mismatch_tokens),
            (1, 0)
        );
        let wrong = check_block(&layer, &x, &run(vec![0, 1]), &reference);
        assert_eq!(
            (wrong.id_mismatch_tokens, wrong.unexplained_mismatch_tokens),
            (1, 1)
        );
    }
}
