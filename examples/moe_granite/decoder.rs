//! The whole decoder as WebNN graphs that need the host only between tokens.
//!
//! `graph-dense-conv` leaves attention to the host and crosses between host and graph once per
//! layer. Here a graph holds `--chunk-layers` complete layers: attention with its key and value
//! cache, the router, and every expert. The forms are the ones Core ML places on the neural
//! engine:
//!
//! * activations are `[1, channels, 1, tokens]` and every matrix is a 1x1 convolution on 8-bit
//!   weights;
//! * the router selects by comparing every pair of logits, because Core ML runs `topk` on the
//!   CPU: an expert is kept when fewer than `k` others have a larger logit;
//! * the output matrices of all experts are one matrix with `experts * hidden` inputs, so the
//!   convolution also sums the experts. An unselected expert has a share of zero;
//! * the cache is a `past_*` input and a `present_*` output of the same shape, and two tensors
//!   swap places between passes. With `--carry-cache` the pair becomes a state inside the Core ML
//!   model (`CoremlOptions::carry_state_automatically`), and Core ML then plans the whole graph
//!   on the CPU.
//!
//! A pass always has `--graph-tokens` columns. `place` says where in the cache a column goes, so
//! a pass may use fewer columns, and dropping the last positions of a conversation needs no work.

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use rustnn::mlcontext::{MLContext, MLGraph, MLNamedOperands, MLNamedTensors, MLOperand, MLTensor};
use rustnn::mlgraphbuilder::MLGraphBuilder;
use rustnn::operator_options::{MLClampOptions, MLReduceOptions, MLTransposeOptions};
use serde_json::json;

use super::graphs::{Precision, dequantized, dims, tensor};
use super::{Config, DecoderLayer, Granite, MappedMoe, Matrix, Moe, le_f32};

/// Subtracted from the logits of unselected experts and from the scores of hidden positions.
const EXCLUDED: f32 = 3e4;
/// Largest number of channels a convolution takes on the neural engine.
const LARGEST_EXTENT: usize = 16384;
/// Hidden units, over several experts, of one expert convolution.
const LARGEST_BLOCK: usize = 8192;
const PRECISION: Precision = Precision::W8;
/// Activations enter a matrix divided by a gain that its weight scales contain. The neural engine
/// adds up products with the stored 8-bit values in float16 and scales the sum, so a result
/// beyond 65504 steps of its row becomes infinite. Granite reaches that on the first token of a
/// conversation, where layers 5 and 23 write values of several thousand.
const GAIN: f32 = 16.0;
/// The gain of the expert output matrices, which write those values.
const OUTPUT_GAIN: f32 = 256.0;

type Key = String;

/// Consecutive layers in one graph, and the cache tensors of a backend that does not carry them.
struct Chunk {
    graph: MLGraph<'static>,
    /// `past_*` name to the tensor read next and the one written next.
    caches: BTreeMap<Key, [MLTensor; 2]>,
}

/// Tensors every chunk reads: the rotation of each column, the positions it sees, where its keys
/// and values go in the cache, and the cache rows that stay.
struct Shared {
    cos: MLTensor,
    sin: MLTensor,
    mask: MLTensor,
    place: MLTensor,
    keep: MLTensor,
}

pub struct GraphDecoder {
    chunks: Vec<Chunk>,
    head: MLGraph<'static>,
    shared: Shared,
    /// Activations between chunks: the input of the first and the output of each.
    hidden: Vec<MLTensor>,
    last: MLTensor,
    logits: Vec<(MLTensor, usize)>,
    tokens: usize,
    positions: usize,
}

fn axes(axes: &[u32]) -> MLReduceOptions {
    MLReduceOptions {
        axes: Some(axes.to_vec()),
        keep_dimensions: true,
        ..Default::default()
    }
}

fn between_zero_and_one(builder: &mut MLGraphBuilder, x: MLOperand) -> Result<MLOperand> {
    let options = MLClampOptions {
        min_value: Some(json!(0.0)),
        max_value: Some(json!(1.0)),
        ..Default::default()
    };
    Ok(builder.clamp_with_options(x, options)?)
}

fn scalar(builder: &mut MLGraphBuilder, value: f32) -> Result<MLOperand> {
    PRECISION.constant(builder, &[1, 1, 1, 1], &[value])
}

/// Swaps the last two dimensions.
fn swap(builder: &mut MLGraphBuilder, x: MLOperand) -> Result<MLOperand> {
    let options = MLTransposeOptions {
        permutation: vec![0, 1, 3, 2],
        ..Default::default()
    };
    Ok(builder.transpose_with_options(x, options)?)
}

/// `gain * weights [outputs, inputs]` applied to every column of `x [1, inputs, 1, tokens]`.
fn linear(
    builder: &mut MLGraphBuilder,
    weights: &Matrix,
    rows: std::ops::Range<usize>,
    inputs: usize,
    gain: f32,
    x: MLOperand,
) -> Result<MLOperand> {
    let shape = [rows.len(), inputs, 1, 1];
    let filter = match weights {
        Matrix::I8 { weights, scales } => {
            let stored = &weights[rows.start * inputs..rows.end * inputs];
            let stored = stored.iter().map(|&b| b as i8).collect();
            let scales = &scales[rows.start * 4..rows.end * 4];
            let scales: Vec<f32> = scales.chunks_exact(4).map(|s| gain * le_f32(s)).collect();
            let per_row = [rows.len(), 1, 1, 1];
            dequantized(builder, PRECISION, &shape, &per_row, stored, &scales)?
        }
        _ => {
            let rows = rows.flat_map(|row| weights.row(row, inputs));
            let values: Vec<f32> = rows.map(|v| gain * v).collect();
            PRECISION.constant(builder, &shape, &values)?
        }
    };
    Ok(builder.conv2d(x, filter)?)
}

/// `x / rms(x) * weight / GAIN` over the channels. Dividing by the largest magnitude first keeps
/// the squares inside float16.
fn rms_norm(builder: &mut MLGraphBuilder, x: MLOperand, weight: &[f32]) -> Result<MLOperand> {
    let magnitude = builder.abs(x)?;
    let largest = builder.reduce_max_with_options(magnitude, axes(&[1]))?;
    let x = builder.div(x, largest)?;
    let square = builder.mul(x, x)?;
    let mean = builder.reduce_mean_with_options(square, axes(&[1]))?;
    let rms = builder.sqrt(mean)?;
    let x = builder.div(x, rms)?;
    let weight: Vec<f32> = weight.iter().map(|w| w / GAIN).collect();
    let weight = PRECISION.constant(builder, &[1, weight.len(), 1, 1], &weight)?;
    Ok(builder.mul(x, weight)?)
}

/// Inputs of a chunk graph that are the same for each of its layers.
#[derive(Clone, Copy)]
struct Inputs {
    cos: MLOperand,
    sin: MLOperand,
    mask: MLOperand,
    /// `[1, 1, positions, tokens]` and its transpose.
    place: MLOperand,
    place_rows: MLOperand,
    /// `[1, 1, positions, 1]` and its transpose.
    keep: MLOperand,
    keep_rows: MLOperand,
}

struct Shape {
    tokens: usize,
    positions: usize,
}

/// Rotates heads `[1, heads, head_dim, tokens]` to their positions.
fn rotate(
    builder: &mut MLGraphBuilder,
    x: MLOperand,
    half: usize,
    at: Inputs,
) -> Result<MLOperand> {
    let parts = builder.split_with_options(
        x,
        &[half as u32, half as u32],
        rustnn::operator_options::MLSplitOptions {
            axis: 2,
            ..Default::default()
        },
    )?;
    let negative = builder.neg(parts[1])?;
    let turned = builder.concat(&[negative, parts[0]], 2)?;
    let straight = builder.mul(x, at.cos)?;
    let turned = builder.mul(turned, at.sin)?;
    Ok(builder.add(straight, turned)?)
}

/// Grouped-query attention. `outputs` receives the new cache.
fn attention(
    builder: &mut MLGraphBuilder,
    config: &Config,
    (index, layer): (usize, &DecoderLayer),
    size: &Shape,
    x: MLOperand,
    at: Inputs,
    outputs: &mut Vec<(String, MLOperand)>,
) -> Result<MLOperand> {
    let (dim, heads, groups) = (
        config.hidden_size,
        config.num_attention_heads,
        config.num_key_value_heads,
    );
    let (head_dim, tokens, positions) = (dim / heads, size.tokens, size.positions);
    let q = linear(builder, &layer.q, 0..dim, dim, GAIN, x)?;
    let k = linear(builder, &layer.k, 0..groups * head_dim, dim, GAIN, x)?;
    // The values stay divided by the gain, for the output matrix.
    let v = linear(builder, &layer.v, 0..groups * head_dim, dim, 1.0, x)?;
    let q = builder.reshape(q, dims(&[1, heads, head_dim, tokens]))?;
    let k = builder.reshape(k, dims(&[1, groups, head_dim, tokens]))?;
    let v = builder.reshape(v, dims(&[1, groups, head_dim, tokens]))?;
    let q = rotate(builder, q, head_dim / 2, at)?;
    let k = rotate(builder, k, head_dim / 2, at)?;

    // Keys are stored as columns and values as rows: the two products below need them so.
    let past = PRECISION.descriptor(&[1, groups, head_dim, positions]);
    let past_k = builder.input(&format!("past_k{index}"), &past)?;
    let past = PRECISION.descriptor(&[1, groups, positions, head_dim]);
    let past_v = builder.input(&format!("past_v{index}"), &past)?;
    let kept = builder.mul(past_k, at.keep_rows)?;
    let new = builder.matmul(k, at.place_rows)?;
    let keys = builder.add(kept, new)?;
    let kept = builder.mul(past_v, at.keep)?;
    let v = swap(builder, v)?;
    let new = builder.matmul(at.place, v)?;
    let values = builder.add(kept, new)?;
    outputs.push((format!("present_k{index}"), keys));
    outputs.push((format!("present_v{index}"), values));

    // The query heads of a group follow each other, so they are more rows against its keys.
    let q = swap(builder, q)?;
    let rows = heads / groups * tokens;
    let q = builder.reshape(q, dims(&[1, groups, rows, head_dim]))?;
    let multiplier = scalar(builder, config.attention_multiplier)?;
    let q = builder.mul(q, multiplier)?;
    let scores = builder.matmul(q, keys)?;
    let scores = builder.add(scores, at.mask)?;
    let shares = builder.softmax(scores, 3)?;
    let mixed = builder.matmul(shares, values)?;
    let mixed = builder.reshape(mixed, dims(&[1, heads, tokens, head_dim]))?;
    let mixed = swap(builder, mixed)?;
    let mixed = builder.reshape(mixed, dims(&[1, dim, 1, tokens]))?;
    linear(builder, &layer.o, 0..dim, dim, GAIN, mixed)
}

/// Softmax over the `k` largest of the logits `[1, experts, 1, tokens]`, zero for the others.
fn shares(
    builder: &mut MLGraphBuilder,
    logits: MLOperand,
    (experts, k, tokens): (usize, usize, usize),
) -> Result<MLOperand> {
    let others = builder.reshape(logits, dims(&[1, 1, experts, tokens]))?;
    let above = builder.sub(others, logits)?;
    // One for a larger logit: neighbouring float16 values from 1 up differ by 1/1024 or more.
    let steep = scalar(builder, 1024.0)?;
    let above = builder.mul(above, steep)?;
    let above = between_zero_and_one(builder, above)?;
    let rank = builder.reduce_sum_with_options(above, axes(&[2]))?;
    let count = scalar(builder, k as f32)?;
    let selected = builder.sub(count, rank)?;
    let selected = between_zero_and_one(builder, selected)?;
    let one = scalar(builder, 1.0)?;
    let unselected = builder.sub(one, selected)?;
    let excluded = scalar(builder, EXCLUDED)?;
    let penalty = builder.mul(unselected, excluded)?;
    let logits = builder.sub(logits, penalty)?;
    Ok(builder.softmax(logits, 1)?)
}

/// The three matrices of `experts` experts from `first` as convolution filters over all of them.
///
/// The output matrices become one `[dim, experts * hidden]` matrix. Its rows run over all
/// experts and share one 8-bit scale, so each column is first divided by its own magnitude; the
/// scale of the matching `up` row takes that factor back.
fn expert_filters(
    builder: &mut MLGraphBuilder,
    moe: &MappedMoe,
    first: usize,
    experts: usize,
) -> Result<(MLOperand, MLOperand, MLOperand)> {
    let (
        Matrix::I8 {
            weights: input,
            scales: input_scales,
        },
        Matrix::I8 {
            weights: output,
            scales: output_scales,
        },
    ) = (&moe.input, &moe.output)
    else {
        anyhow::bail!("the graph decoder needs 8-bit weights; see --write-int8");
    };
    let (dim, hidden) = (moe.dim, moe.hidden);
    let width = experts * hidden;
    let mut down = vec![0.0f32; dim * width];
    for expert in 0..experts {
        for d in 0..dim {
            let row = (first + expert) * dim + d;
            let scale = le_f32(&output_scales[row * 4..]);
            let to = &mut down[d * width + expert * hidden..][..hidden];
            for (to, &from) in to.iter_mut().zip(&output[row * hidden..][..hidden]) {
                *to = f32::from(from as i8) * scale;
            }
        }
    }
    let mut factors = vec![0.0f32; width];
    for row in down.chunks_exact(width) {
        for (factor, value) in factors.iter_mut().zip(row) {
            *factor += value * value;
        }
    }
    factors.iter_mut().for_each(|f| *f = f.sqrt());
    let mean = factors.iter().sum::<f32>() / width as f32;
    for factor in &mut factors {
        *factor = if *factor > 0.0 { *factor / mean } else { 1.0 };
    }
    let mut stored = Vec::with_capacity(dim * width);
    let mut scales = Vec::with_capacity(dim);
    for row in down.chunks_exact_mut(width) {
        row.iter_mut().zip(&factors).for_each(|(v, f)| *v /= f);
        let largest = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        // The scale is stored in float16: round with the value the graph will use.
        let scale = half::f16::from_f32(OUTPUT_GAIN * largest.max(1e-6) / 127.0).to_f32();
        stored.extend(row.iter().map(|v| (OUTPUT_GAIN * v / scale).round() as i8));
        scales.push(scale);
    }
    drop(down);
    let down = dequantized(
        builder,
        PRECISION,
        &[dim, width, 1, 1],
        &[dim, 1, 1, 1],
        stored,
        &scales,
    )?;
    // `input` holds the gate rows of an expert, then its up rows.
    let mut part = |skip: usize, factors: Option<&[f32]>| {
        let mut stored = Vec::with_capacity(width * dim);
        let mut scales = Vec::with_capacity(width);
        for row in 0..width {
            let from = (first + row / hidden) * 2 * hidden + skip + row % hidden;
            stored.extend(input[from * dim..][..dim].iter().map(|&b| b as i8));
            scales.push(GAIN * le_f32(&input_scales[from * 4..]) * factors.map_or(1.0, |f| f[row]));
        }
        let shape = [width, dim, 1, 1];
        dequantized(
            builder,
            PRECISION,
            &shape,
            &[width, 1, 1, 1],
            stored,
            &scales,
        )
    };
    Ok((part(0, None)?, part(hidden, Some(&factors))?, down))
}

fn experts(
    builder: &mut MLGraphBuilder,
    moe: &MappedMoe,
    tokens: usize,
    x: MLOperand,
) -> Result<MLOperand> {
    let (experts, dim, hidden) = (moe.experts, moe.dim, moe.hidden);
    let logits = linear(builder, &moe.router, 0..experts, dim, GAIN, x)?;
    let shares = shares(builder, logits, (experts, moe.k, tokens))?;
    let down_scale = scalar(builder, 1.0 / OUTPUT_GAIN)?;
    let shares = builder.mul(shares, down_scale)?;
    let block = (LARGEST_BLOCK / hidden).clamp(1, experts);
    let mut total = None;
    for first in (0..experts).step_by(block) {
        let count = block.min(experts - first);
        let (gate, up, down) = expert_filters(builder, moe, first, count)?;
        let gated = builder.conv2d(x, gate)?;
        let sigmoid = builder.sigmoid(gated)?;
        let silu = builder.mul(gated, sigmoid)?;
        let raised = builder.conv2d(x, up)?;
        let mixed = builder.mul(silu, raised)?;
        let mixed = builder.reshape(mixed, dims(&[1, count, hidden, tokens]))?;
        let (from, size) = ([0, first as u32, 0, 0], dims(&[1, count, 1, tokens]));
        let share = builder.slice(shares, &from, &size)?;
        let mixed = builder.mul(mixed, share)?;
        let mixed = builder.reshape(mixed, dims(&[1, count * hidden, 1, tokens]))?;
        let sum = builder.conv2d(mixed, down)?;
        total = Some(match total {
            Some(total) => builder.add(total, sum)?,
            None => sum,
        });
    }
    total.context("no experts")
}

fn chunk(
    context: &mut MLContext<'static>,
    model: &Granite,
    layers: std::ops::Range<usize>,
    size: &Shape,
) -> Result<Chunk> {
    let config = &model.config;
    let (dim, tokens, positions) = (config.hidden_size, size.tokens, size.positions);
    let head_dim = dim / config.num_attention_heads;
    let rows = config.num_attention_heads / config.num_key_value_heads * tokens;
    let mut builder = MLGraphBuilder::new(context)?;
    let b = &mut builder;
    let mut x = b.input("x", &PRECISION.descriptor(&[1, dim, 1, tokens]))?;
    let place = b.input("place", &PRECISION.descriptor(&[1, 1, positions, tokens]))?;
    let keep = b.input("keep", &PRECISION.descriptor(&[1, 1, positions, 1]))?;
    let at = Inputs {
        cos: b.input("cos", &PRECISION.descriptor(&[1, 1, head_dim, tokens]))?,
        sin: b.input("sin", &PRECISION.descriptor(&[1, 1, head_dim, tokens]))?,
        mask: b.input("mask", &PRECISION.descriptor(&[1, 1, rows, positions]))?,
        place,
        place_rows: swap(b, place)?,
        keep,
        keep_rows: swap(b, keep)?,
    };
    let mut present = Vec::new();
    let residual = scalar(b, config.residual_multiplier)?;
    for index in layers {
        let layer = &model.layers[index];
        let Moe::Mapped(moe) = &layer.moe else {
            anyhow::bail!("the graph decoder needs --weights mapped");
        };
        let normed = rms_norm(b, x, &layer.input_norm)?;
        let attended = attention(b, config, (index, layer), size, normed, at, &mut present)?;
        let attended = b.mul(attended, residual)?;
        x = b.add(x, attended)?;
        let normed = rms_norm(b, x, &layer.post_norm)?;
        let mixed = experts(b, moe, tokens, normed)?;
        let mixed = b.mul(mixed, residual)?;
        x = b.add(x, mixed)?;
    }
    let mut outputs = MLNamedOperands::new();
    outputs.insert("y", x);
    for (name, operand) in &present {
        outputs.insert(name, *operand);
    }
    let graph = builder.build(&outputs)?;
    drop(builder);
    let mut caches = BTreeMap::new();
    for (name, descriptor) in &graph.input_descriptors {
        if name.starts_with("past_") {
            let shape: Vec<usize> = descriptor
                .static_or_max_shape()
                .iter()
                .map(|&d| d as usize)
                .collect();
            let float = PRECISION.data_type();
            let mut cache = || tensor(context, float, &shape, false, true);
            caches.insert(name.clone(), [cache()?, cache()?]);
        }
    }
    let zeros = |shape: &[u64]| vec![0.0f32; shape.iter().product::<u64>() as usize];
    for pair in caches.values() {
        PRECISION.write(context, &pair[0], &zeros(pair[0].shape()))?;
    }
    Ok(Chunk { graph, caches })
}

/// Final norm and the logits of one column, in parts the neural engine takes.
fn head(context: &mut MLContext<'static>, model: &Granite) -> Result<MLGraph<'static>> {
    let (dim, vocabulary) = (model.config.hidden_size, model.config.vocab_size);
    let mut builder = MLGraphBuilder::new(context)?;
    let x = builder.input("x", &PRECISION.descriptor(&[1, dim, 1, 1]))?;
    let x = rms_norm(&mut builder, x, &model.norm)?;
    let mut parts = Vec::new();
    for (part, first) in (0..vocabulary).step_by(LARGEST_EXTENT).enumerate() {
        let rows = first..vocabulary.min(first + LARGEST_EXTENT);
        let logits = linear(&mut builder, &model.embed, rows, dim, GAIN, x)?;
        parts.push((format!("logits{part}"), logits));
    }
    let mut outputs = MLNamedOperands::new();
    for (name, operand) in &parts {
        outputs.insert(name, *operand);
    }
    Ok(builder.build(&outputs)?)
}

/// Where Core ML plans to run the first `layers` layers and the logits.
pub fn plan(
    context: &mut MLContext<'static>,
    model: &Granite,
    (layers, tokens, positions): (usize, usize, usize),
) -> Result<serde_json::Value> {
    let size = Shape { tokens, positions };
    let first = chunk(context, model, 0..layers.min(model.layers.len()), &size)?;
    let head = head(context, model)?;
    let roles = [("layers", &first.graph), ("logits", &head)];
    super::graphs::plan(&roles).context("only the CoreML backend reports a plan")
}

impl GraphDecoder {
    /// Builds graphs of `layers_per_graph` layers for passes of `tokens` columns over a cache of
    /// `positions` rows. `built` runs after each graph.
    pub fn new(
        context: &mut MLContext<'static>,
        model: &Granite,
        layers_per_graph: usize,
        tokens: usize,
        positions: usize,
        mut built: impl FnMut(usize),
    ) -> Result<Self> {
        ensure!(layers_per_graph > 0 && tokens > 0 && positions >= tokens);
        let size = Shape { tokens, positions };
        let config = &model.config;
        let mut chunks = Vec::new();
        for first in (0..model.layers.len()).step_by(layers_per_graph) {
            let layers = first..model.layers.len().min(first + layers_per_graph);
            let last = layers.end;
            chunks.push(
                chunk(context, model, layers, &size)
                    .with_context(|| format!("building the graph of layers from {first}"))?,
            );
            built(last);
        }
        let head = head(context, model).context("building the logits graph")?;
        let dim = config.hidden_size;
        let head_dim = dim / config.num_attention_heads;
        let rows = config.num_attention_heads / config.num_key_value_heads * tokens;
        let float = PRECISION.data_type();
        let mut host = |shape: &[usize]| tensor(context, float, shape, true, true);
        let shared = Shared {
            cos: host(&[1, 1, head_dim, tokens])?,
            sin: host(&[1, 1, head_dim, tokens])?,
            mask: host(&[1, 1, rows, positions])?,
            place: host(&[1, 1, positions, tokens])?,
            keep: host(&[1, 1, positions, 1])?,
        };
        let hidden = (0..=chunks.len())
            .map(|_| host(&[1, dim, 1, tokens]))
            .collect::<Result<_>>()?;
        let logits = (0..config.vocab_size)
            .step_by(LARGEST_EXTENT)
            .map(|first| {
                let rows = LARGEST_EXTENT.min(config.vocab_size - first);
                Ok((host(&[1, rows, 1, 1])?, rows))
            })
            .collect::<Result<_>>()?;
        let last = host(&[1, dim, 1, 1])?;
        Ok(Self {
            chunks,
            head,
            shared,
            hidden,
            last,
            logits,
            tokens,
            positions,
        })
    }

    /// Runs each graph on the activations another implementation had before its first layer, for
    /// the first tokens of a conversation, and returns the relative error of what its layers add.
    /// `trail` holds the rows before every layer and after the last one. The first token must
    /// come out finite but is left out of the error: next to its activations of over 1000 a
    /// float16 sum rounds away much of what a layer adds.
    pub fn compare(
        &mut self,
        context: &mut MLContext<'static>,
        config: &Config,
        layers_per_graph: usize,
        trail: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        let (dim, tokens) = (config.hidden_size, self.tokens);
        let used = (trail[0].len() / dim).min(tokens);
        let mut errors = Vec::new();
        for index in 0..self.chunks.len() {
            let first = index * layers_per_graph;
            let last = (first + layers_per_graph).min(trail.len() - 1);
            self.write_pass(context, config, &trail[first][..used * dim], 0, index)?;
            self.dispatch(context, index)?;
            let (y, _) = PRECISION.read(context, &self.hidden[index + 1], dim * tokens)?;
            let (mut difference, mut magnitude) = (0.0f64, 0.0f64);
            let finite = |row: usize| (0..dim).all(|d| y[d * tokens + row].is_finite());
            if !(0..used).all(finite) {
                errors.push(f32::INFINITY);
                continue;
            }
            for row in 1..used {
                for d in 0..dim {
                    // What the layers added: the residual stream itself would hide the error.
                    let before = trail[first][row * dim + d];
                    let expected = f64::from(trail[last][row * dim + d] - before);
                    let actual = f64::from(y[d * tokens + row] - before);
                    difference += (actual - expected).powi(2);
                    magnitude += expected.powi(2);
                }
            }
            errors.push((difference / magnitude).sqrt() as f32);
        }
        Ok(errors)
    }

    /// Runs the rows `x [n, dim]` of new tokens from position `start` and returns the scaled
    /// logits after the last one.
    pub fn forward(
        &mut self,
        context: &mut MLContext<'static>,
        config: &Config,
        x: &[f32],
        start: usize,
    ) -> Result<Vec<f32>> {
        let dim = config.hidden_size;
        let mut position = start;
        let mut last = 0;
        for rows in x.chunks(self.tokens * dim) {
            self.pass(context, config, rows, position)?;
            last = rows.len() / dim - 1;
            position += rows.len() / dim;
        }
        let y = &self.hidden[self.chunks.len()];
        let (y, _) = PRECISION.read(context, y, dim * self.tokens)?;
        let column: Vec<f32> = y.iter().skip(last).step_by(self.tokens).copied().collect();
        PRECISION.write(context, &self.last, &column)?;
        let mut inputs = MLNamedTensors::new();
        inputs.insert("x", &self.last);
        let mut outputs = MLNamedTensors::new();
        let names: Vec<String> = (0..self.logits.len())
            .map(|p| format!("logits{p}"))
            .collect();
        for (name, (part, _)) in names.iter().zip(&self.logits) {
            outputs.insert(name.as_str(), part);
        }
        context.dispatch(&mut self.head, &inputs, &outputs)?;
        let mut logits = Vec::with_capacity(config.vocab_size);
        for (part, rows) in &self.logits {
            logits.extend(PRECISION.read(context, part, *rows)?.0);
        }
        logits.iter_mut().for_each(|v| *v /= config.logits_scaling);
        Ok(logits)
    }

    /// One pass over at most `tokens` rows.
    fn pass(
        &mut self,
        context: &mut MLContext<'static>,
        config: &Config,
        x: &[f32],
        start: usize,
    ) -> Result<()> {
        self.write_pass(context, config, x, start, 0)?;
        (0..self.chunks.len()).try_for_each(|index| self.dispatch(context, index))
    }

    /// Writes the rows `x` as the input of graph `index`, and what the graphs share.
    fn write_pass(
        &mut self,
        context: &mut MLContext<'static>,
        config: &Config,
        x: &[f32],
        start: usize,
        index: usize,
    ) -> Result<()> {
        let (tokens, positions, dim) = (self.tokens, self.positions, config.hidden_size);
        let used = x.len() / dim;
        ensure!(
            start + used <= positions,
            "the conversation is longer than the {positions} positions of --context"
        );
        let head_dim = dim / config.num_attention_heads;
        let per_group = config.num_attention_heads / config.num_key_value_heads;
        let mut columns = vec![0.0; dim * tokens];
        let (mut cos, mut sin) = (vec![0.0; head_dim * tokens], vec![0.0; head_dim * tokens]);
        let mut mask = vec![-EXCLUDED; per_group * tokens * positions];
        let mut place = vec![0.0; positions * tokens];
        let mut keep = vec![1.0; positions];
        for column in 0..tokens {
            // Unused columns repeat the last token: any finite values do, nothing reads them.
            let row = column.min(used - 1);
            let position = start + row;
            for d in 0..dim {
                columns[d * tokens + column] = x[row * dim + d];
            }
            for d in 0..head_dim {
                let pair = (d % (head_dim / 2) * 2) as f32 / head_dim as f32;
                let (s, c) = (position as f32 / config.rope_theta.powf(pair)).sin_cos();
                cos[d * tokens + column] = c;
                sin[d * tokens + column] = s;
            }
            for head in 0..per_group {
                mask[(head * tokens + column) * positions..][..=position].fill(0.0);
            }
            if column < used {
                place[position * tokens + column] = 1.0;
                keep[position] = 0.0;
            }
        }
        PRECISION.write(context, &self.hidden[index], &columns)?;
        for (tensor, values) in [
            (&self.shared.cos, &cos),
            (&self.shared.sin, &sin),
            (&self.shared.mask, &mask),
            (&self.shared.place, &place),
            (&self.shared.keep, &keep),
        ] {
            PRECISION.write(context, tensor, values)?;
        }
        Ok(())
    }

    /// Runs graph `index` from its input activations to those of the next one.
    fn dispatch(&mut self, context: &mut MLContext<'static>, index: usize) -> Result<()> {
        let chunk = &mut self.chunks[index];
        let mut inputs = MLNamedTensors::new();
        inputs.insert("x", &self.hidden[index]);
        inputs.insert("cos", &self.shared.cos);
        inputs.insert("sin", &self.shared.sin);
        inputs.insert("mask", &self.shared.mask);
        inputs.insert("place", &self.shared.place);
        inputs.insert("keep", &self.shared.keep);
        let mut outputs = MLNamedTensors::new();
        outputs.insert("y", &self.hidden[index + 1]);
        let present: Vec<String> = chunk
            .caches
            .keys()
            .map(|name| name.replace("past_", "present_"))
            .collect();
        for ((name, [read, write]), present) in chunk.caches.iter().zip(&present) {
            inputs.insert(name.as_str(), read);
            outputs.insert(present.as_str(), write);
        }
        context.dispatch(&mut chunk.graph, &inputs, &outputs)?;
        for pair in chunk.caches.values_mut() {
            pair.swap(0, 1);
        }
        Ok(())
    }
}
