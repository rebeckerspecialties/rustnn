//! The routed expert layer as WebNN graphs, executed through `MLContext`.
//!
//! Three graph strategies over the same weights:
//!
//! * [`DenseAll`]: one graph; every expert runs for every token and `gatherElements`
//!   selects the k results. What a lowering that "evaluates every expert" costs.
//! * [`GatherMatmul`]: one graph; `gather` selects the k weight blocks per token and
//!   `matmul` applies them. This is the portable indexed-matmul reference: correct on any
//!   backend, but a backend that lowers `gather` as a copy materializes
//!   `tokens * k` weight blocks.
//! * [`SplitGrouped`]: two graphs split at topK. The host reads the expert ids, packs token
//!   slots per expert, and a second graph runs one batched multiply over fixed per-expert
//!   buckets. This is the partitioned form: a synchronization point per layer although only
//!   the ids cross it, and static buckets that overflow into extra passes under skew.
//!
//! Every float of a graph, its inputs and its outputs has one working type, [`Precision`]:
//! float16 is the native type of Apple's neural engine, GPU and CPU vector units and of the
//! GPU runtimes, and halves what crosses the host boundary; most x86 processors emulate it.
//! The block input is a normalized vector, so its products stay far inside the float16 range.
//!
//! Router, topK and routing weights always stay in the graph. [`Meter`] counts what
//! crosses the host boundary; nothing here can see copies inside a backend or driver.

use anyhow::{Context, Result, bail, ensure};
use half::slice::HalfFloatSliceExt;
use half::vec::HalfFloatVecExt;
use rustnn::backend_selection::{Backend, DeviceType};
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraph, MLGraphBuilder, MLNamedOperands, MLNamedTensors,
    MLOperand, MLOperandDescriptor, MLPowerPreference, MLTensor, MLTensorDescriptor,
};
use rustnn::mlcontextoptions::{CoremlCompileRoute, RustNNOptions};
use rustnn::operator_enums::MLOperandDataType;
use rustnn::operator_options::{MLDimension, MLGatherOptions, MLReduceOptions, MLTransposeOptions};

use super::kernels::expert_order;
use super::model::{MoeLayer, RouterNorm, Routing};

/// Host-boundary traffic of one layer evaluation, counted at the call sites.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Meter {
    /// Layer input bytes written by the host. In a full model the previous layer's output
    /// is already resident, so this is boundary traffic of the fixture, not of routing.
    pub boundary_write_bytes: usize,
    /// Layer output bytes read by the host (fixture boundary, as above).
    pub boundary_read_bytes: usize,
    /// Routing bytes read back mid-layer (expert ids, routing weights).
    pub routing_read_bytes: usize,
    /// Routing bytes uploaded mid-layer (slot tables, pass weights).
    pub routing_write_bytes: usize,
    /// Graph dispatches.
    pub dispatches: usize,
    /// Mid-layer host reads that force the device to finish before the layer can continue.
    pub sync_points: usize,
}

/// What a graph strategy computed, from its static structure and the observed routing.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct GraphCounters {
    /// Experts whose multiply is part of the executed graph work.
    pub experts_evaluated: usize,
    /// Token rows pushed through an expert, including padding rows.
    pub expert_rows_computed: usize,
    /// Rows that were needed: tokens * k.
    pub expert_rows_needed: usize,
    /// Weight bytes a copying `gather` lowering would materialize per evaluation.
    pub weight_bytes_materialized_if_copied: usize,
    /// Passes over the grouped graph (1 unless a bucket overflowed).
    pub passes: usize,
}

/// One way of running the layer through `MLContext`.
pub trait Strategy {
    fn name(&self) -> &'static str;
    /// Evaluates the layer once and returns `y [tokens, dim]`.
    fn step(&mut self, context: &mut MLContext, x: &[f32], meter: &mut Meter) -> Result<Vec<f32>>;
    /// Routing of the last step, read for verification only (not metered).
    fn routing(&mut self, context: &mut MLContext) -> Result<Routing>;
    fn counters(&self) -> GraphCounters;
}

/// Where the graphs run and in which type.
#[derive(clap::Args, Clone, Debug)]
pub struct Target {
    /// Runtime: auto, burn-cpu, onnx, coreml, migraphx, litert or trtx (must be compiled in).
    #[arg(long, default_value = "auto")]
    pub backend: String,
    /// WebNN hint: cpu (not accelerated), gpu (accelerated) or npu (accelerated, low power).
    /// CoreML adds the CPU to the GPU or the neural engine and places each operation itself.
    #[arg(long, default_value = "cpu")]
    pub device: String,
    /// Type of the graphs: f16, f32, or auto for float16 on CoreML, MIGraphX, TensorRT-RTX
    /// and any GPU or NPU. The host kernels do not depend on it.
    #[arg(long, default_value = "auto")]
    pub precision: String,
    /// CoreML compile route: auto, native or export (needs the `coreml-export` feature).
    #[arg(long, default_value = "auto")]
    pub route: String,
}

impl Target {
    pub fn create_context(&self) -> Result<MLContext<'static>> {
        let (accelerated, power) = match self.device.as_str() {
            "cpu" => (false, MLPowerPreference::Default),
            "gpu" => (true, MLPowerPreference::Default),
            "npu" => (true, MLPowerPreference::LowPower),
            other => bail!("unknown device {other}"),
        };
        let hint = match self.backend.as_str() {
            "auto" => None,
            "burn-cpu" => Some(Backend::BurnCpu),
            "onnx" => Some(Backend::Onnx),
            "coreml" => Some(Backend::Coreml),
            "migraphx" => Some(Backend::Migraphx),
            "litert" => Some(Backend::Litert),
            "trtx" => Some(Backend::Trtx),
            other => bail!("unknown backend {other}"),
        };
        let mut rustnn = RustNNOptions::default();
        rustnn.coreml.reuse_tensor_storage = true;
        rustnn.coreml.output_backings = true;
        rustnn.coreml.compile_route = match self.route.as_str() {
            "auto" => CoremlCompileRoute::Auto,
            "native" => CoremlCompileRoute::Native,
            "export" => CoremlCompileRoute::RustExport,
            other => bail!("unknown route {other}"),
        };
        // MIGraphX compiles for seconds to minutes; a second run loads the programs.
        rustnn.migraphx.program_caching = true;
        let mut options = MLContextOptions::new(power, accelerated).with_rustnn_options(rustnn);
        if let Some(hint) = hint {
            options = options.with_rustnn_backend_hint(hint);
        }
        MLContext::create(&options).context("creating the MLContext")
    }

    pub fn precision(&self, context: &MLContext) -> Result<Precision> {
        Ok(match self.precision.as_str() {
            "f16" => Precision::F16,
            "f32" => Precision::F32,
            "auto" => {
                let native = matches!(
                    context.rustnn_backend(),
                    Backend::Coreml | Backend::Migraphx | Backend::Trtx
                );
                if native || context.rustnn_device_type() != DeviceType::Cpu {
                    Precision::F16
                } else {
                    Precision::F32
                }
            }
            other => bail!("unknown precision {other}"),
        })
    }
}

/// Type of every float in a graph and in its inputs and outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F16,
    F32,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    fn data_type(self) -> MLOperandDataType {
        match self {
            Self::F16 => MLOperandDataType::Float16,
            Self::F32 => MLOperandDataType::Float32,
        }
    }

    fn descriptor(self, shape: &[usize]) -> MLOperandDescriptor {
        MLOperandDescriptor::new(self.data_type(), shape.iter().map(|&d| d as u64).collect())
    }

    fn constant(
        self,
        builder: &mut MLGraphBuilder,
        shape: &[usize],
        values: &[f32],
    ) -> Result<MLOperand> {
        let descriptor = self.descriptor(shape);
        Ok(match self {
            Self::F16 => builder.constant_from_slice(&descriptor, &to_f16(values))?,
            Self::F32 => builder.constant_from_slice(&descriptor, values)?,
        })
    }

    /// Writes `values` in this type and returns the bytes that crossed.
    fn write(self, context: &mut MLContext, tensor: &MLTensor, values: &[f32]) -> Result<usize> {
        Ok(match self {
            Self::F16 => {
                let values = to_f16(values);
                context.write_tensor(tensor, &values)?;
                size_of_val(values.as_slice())
            }
            Self::F32 => {
                context.write_tensor(tensor, values)?;
                size_of_val(values)
            }
        })
    }

    /// Reads `len` values of this type; returns them widened and the bytes that crossed.
    fn read(
        self,
        context: &mut MLContext,
        tensor: &MLTensor,
        len: usize,
    ) -> Result<(Vec<f32>, usize)> {
        Ok(match self {
            Self::F16 => {
                let mut values = vec![half::f16::ZERO; len];
                context.read_tensor(tensor, &mut values)?;
                (values.to_f32_vec(), size_of_val(values.as_slice()))
            }
            Self::F32 => {
                let mut values = vec![0.0f32; len];
                context.read_tensor(tensor, &mut values)?;
                let bytes = size_of_val(values.as_slice());
                (values, bytes)
            }
        })
    }
}

fn to_f16(values: &[f32]) -> Vec<half::f16> {
    Vec::from_f32_slice(values)
}

fn dims(shape: &[usize]) -> Vec<MLDimension> {
    shape
        .iter()
        .map(|&d| MLDimension::Static(d as u32))
        .collect()
}

fn tensor(
    context: &mut MLContext,
    data_type: MLOperandDataType,
    shape: &[usize],
    readable: bool,
    writable: bool,
) -> Result<MLTensor> {
    let mut descriptor =
        MLTensorDescriptor::new(data_type, shape.iter().map(|&d| d as u64).collect());
    descriptor.set_readable(readable);
    descriptor.set_writable(writable);
    Ok(context.create_tensor(&descriptor)?)
}

/// `logits -> topK -> routing weights`; returns `(ids, weights)`, both `[tokens, k]`.
fn router(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    layer: &MoeLayer,
    x: MLOperand,
) -> Result<(MLOperand, MLOperand)> {
    let weights = precision.constant(builder, &[layer.dim, layer.experts], &layer.router)?;
    let logits = builder.matmul(x, weights)?;
    let k = layer.k as u32;
    Ok(match layer.norm {
        RouterNorm::SoftmaxOverTopK => {
            let selected = builder.top_k(logits, k)?;
            (selected[1], builder.softmax(selected[0], 1)?)
        }
        RouterNorm::SoftmaxThenTopK => {
            let probabilities = builder.softmax(logits, 1)?;
            let selected = builder.top_k(probabilities, k)?;
            (selected[1], selected[0])
        }
        RouterNorm::SoftmaxThenTopKRenormalized => {
            let probabilities = builder.softmax(logits, 1)?;
            let selected = builder.top_k(probabilities, k)?;
            let sum = builder.reduce_sum_with_options(
                selected[0],
                MLReduceOptions {
                    axes: Some(vec![1]),
                    keep_dimensions: true,
                    ..Default::default()
                },
            )?;
            (selected[1], builder.div(selected[0], sum)?)
        }
    })
}

/// `(silu(rows @ gate) * (rows @ up)) @ down` for broadcast-compatible operands.
fn expert_ffn(
    builder: &mut MLGraphBuilder,
    rows: MLOperand,
    gate: MLOperand,
    up: MLOperand,
    down: MLOperand,
) -> Result<MLOperand> {
    let gated = builder.matmul(rows, gate)?;
    let sigmoid = builder.sigmoid(gated)?;
    let silu = builder.mul(gated, sigmoid)?;
    let raised = builder.matmul(rows, up)?;
    let hidden = builder.mul(silu, raised)?;
    Ok(builder.matmul(hidden, down)?)
}

struct ExpertConstants {
    gate: MLOperand,
    up: MLOperand,
    down: MLOperand,
}

fn expert_constants(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    layer: &MoeLayer,
) -> Result<ExpertConstants> {
    let (e, d, h) = (layer.experts, layer.dim, layer.hidden);
    Ok(ExpertConstants {
        gate: precision.constant(builder, &[e, d, h], &layer.gate)?,
        up: precision.constant(builder, &[e, d, h], &layer.up)?,
        down: precision.constant(builder, &[e, h, d], &layer.down)?,
    })
}

/// `sum_j weights[t, j] * selected[t, j, :]` for `selected [tokens, k, dim]`.
fn weighted_sum(
    builder: &mut MLGraphBuilder,
    selected: MLOperand,
    weights: MLOperand,
    tokens: usize,
    k: usize,
) -> Result<MLOperand> {
    let weights = builder.reshape(weights, dims(&[tokens, k, 1]))?;
    let scaled = builder.mul(selected, weights)?;
    Ok(builder.reduce_sum_with_options(
        scaled,
        MLReduceOptions {
            axes: Some(vec![1]),
            keep_dimensions: false,
            ..Default::default()
        },
    )?)
}

/// Tensors and graph shared by the two single-graph strategies.
struct SingleGraph<'context> {
    graph: MLGraph<'context>,
    x: MLTensor,
    y: MLTensor,
    ids: MLTensor,
    weights: MLTensor,
    precision: Precision,
    tokens: usize,
    dim: usize,
    k: usize,
}

impl<'context> SingleGraph<'context> {
    fn build(
        context: &mut MLContext<'context>,
        precision: Precision,
        layer: &MoeLayer,
        tokens: usize,
        body: impl FnOnce(&mut MLGraphBuilder, MLOperand, MLOperand, MLOperand) -> Result<MLOperand>,
    ) -> Result<Self> {
        let mut builder = MLGraphBuilder::new(context)?;
        let x = builder.input("x", &precision.descriptor(&[tokens, layer.dim]))?;
        let (ids, weights) = router(&mut builder, precision, layer, x)?;
        let y = body(&mut builder, x, ids, weights)?;
        let mut outputs = MLNamedOperands::new();
        outputs.insert("y", y);
        outputs.insert("ids", ids);
        outputs.insert("weights", weights);
        let graph = builder.build(&outputs)?;
        drop(builder);
        let float = precision.data_type();
        Ok(Self {
            graph,
            x: tensor(context, float, &[tokens, layer.dim], false, true)?,
            y: tensor(context, float, &[tokens, layer.dim], true, false)?,
            ids: tensor(
                context,
                MLOperandDataType::Int32,
                &[tokens, layer.k],
                true,
                false,
            )?,
            weights: tensor(context, float, &[tokens, layer.k], true, false)?,
            precision,
            tokens,
            dim: layer.dim,
            k: layer.k,
        })
    }

    fn step(&mut self, context: &mut MLContext, x: &[f32], meter: &mut Meter) -> Result<Vec<f32>> {
        meter.boundary_write_bytes += self.precision.write(context, &self.x, x)?;
        let mut inputs = MLNamedTensors::new();
        inputs.insert("x", &self.x);
        let mut outputs = MLNamedTensors::new();
        outputs.insert("y", &self.y);
        outputs.insert("ids", &self.ids);
        outputs.insert("weights", &self.weights);
        context.dispatch(&mut self.graph, &inputs, &outputs)?;
        meter.dispatches += 1;
        let (y, bytes) = self
            .precision
            .read(context, &self.y, self.tokens * self.dim)?;
        meter.boundary_read_bytes += bytes;
        Ok(y)
    }

    fn routing(&mut self, context: &mut MLContext) -> Result<Routing> {
        let mut ids = vec![0i32; self.tokens * self.k];
        context.read_tensor(&self.ids, &mut ids)?;
        let (weights, _) = self.precision.read(context, &self.weights, ids.len())?;
        Ok(Routing {
            k: self.k,
            ids,
            weights,
        })
    }
}

/// Every expert for every token, then select.
pub struct DenseAll<'context> {
    inner: SingleGraph<'context>,
    experts: usize,
}

impl<'context> DenseAll<'context> {
    pub fn new(
        context: &mut MLContext<'context>,
        precision: Precision,
        layer: &MoeLayer,
        tokens: usize,
    ) -> Result<Self> {
        let (k, dim) = (layer.k, layer.dim);
        let inner = SingleGraph::build(
            context,
            precision,
            layer,
            tokens,
            |builder, x, ids, weights| {
                let constants = expert_constants(builder, precision, layer)?;
                // x [tokens, dim] broadcasts against [experts, dim, hidden] -> [experts, tokens, dim].
                let all = expert_ffn(builder, x, constants.gate, constants.up, constants.down)?;
                let per_token = builder.transpose_with_options(
                    all,
                    MLTransposeOptions {
                        permutation: vec![1, 0, 2],
                        ..Default::default()
                    },
                )?;
                let index = builder.reshape(ids, dims(&[tokens, k, 1]))?;
                let index = builder.expand(index, dims(&[tokens, k, dim]))?;
                let selected = builder.gather_elements_with_options(
                    per_token,
                    index,
                    MLGatherOptions {
                        axis: 1,
                        ..Default::default()
                    },
                )?;
                weighted_sum(builder, selected, weights, tokens, k)
            },
        )
        .context("building the dense-all graph")?;
        Ok(Self {
            inner,
            experts: layer.experts,
        })
    }
}

impl Strategy for DenseAll<'_> {
    fn name(&self) -> &'static str {
        "graph-dense-all"
    }
    fn step(&mut self, context: &mut MLContext, x: &[f32], meter: &mut Meter) -> Result<Vec<f32>> {
        self.inner.step(context, x, meter)
    }
    fn routing(&mut self, context: &mut MLContext) -> Result<Routing> {
        self.inner.routing(context)
    }
    fn counters(&self) -> GraphCounters {
        GraphCounters {
            experts_evaluated: self.experts,
            expert_rows_computed: self.experts * self.inner.tokens,
            expert_rows_needed: self.inner.tokens * self.inner.k,
            weight_bytes_materialized_if_copied: 0,
            passes: 1,
        }
    }
}

/// Gather the selected weight blocks, then multiply: the portable indexed matmul.
pub struct GatherMatmul<'context> {
    inner: SingleGraph<'context>,
    expert_weight_bytes: usize,
    distinct: usize,
    experts: usize,
}

impl<'context> GatherMatmul<'context> {
    pub fn new(
        context: &mut MLContext<'context>,
        precision: Precision,
        layer: &MoeLayer,
        tokens: usize,
    ) -> Result<Self> {
        let (k, dim) = (layer.k, layer.dim);
        let inner = SingleGraph::build(
            context,
            precision,
            layer,
            tokens,
            |builder, x, ids, weights| {
                let constants = expert_constants(builder, precision, layer)?;
                // gather(axis 0) on [experts, a, b] with ids [tokens, k] -> [tokens, k, a, b].
                let gate = builder.gather(constants.gate, ids)?;
                let up = builder.gather(constants.up, ids)?;
                let down = builder.gather(constants.down, ids)?;
                let rows = builder.reshape(x, dims(&[tokens, 1, 1, dim]))?;
                let out = expert_ffn(builder, rows, gate, up, down)?;
                let selected = builder.reshape(out, dims(&[tokens, k, dim]))?;
                weighted_sum(builder, selected, weights, tokens, k)
            },
        )
        .context("building the gather-matmul graph")?;
        Ok(Self {
            inner,
            expert_weight_bytes: layer.expert_weight_bytes(),
            distinct: 0,
            experts: layer.experts,
        })
    }
}

impl Strategy for GatherMatmul<'_> {
    fn name(&self) -> &'static str {
        "graph-gather-matmul"
    }
    fn step(&mut self, context: &mut MLContext, x: &[f32], meter: &mut Meter) -> Result<Vec<f32>> {
        self.inner.step(context, x, meter)
    }
    fn routing(&mut self, context: &mut MLContext) -> Result<Routing> {
        let routing = self.inner.routing(context)?;
        self.distinct = routing.distinct_experts(self.experts);
        Ok(routing)
    }
    fn counters(&self) -> GraphCounters {
        let needed = self.inner.tokens * self.inner.k;
        GraphCounters {
            experts_evaluated: self.distinct,
            expert_rows_computed: needed,
            expert_rows_needed: needed,
            weight_bytes_materialized_if_copied: needed * self.expert_weight_bytes,
            passes: 1,
        }
    }
}

/// Router graph, host packing, grouped expert graph with fixed per-expert buckets.
pub struct SplitGrouped<'context> {
    router_graph: MLGraph<'context>,
    expert_graph: MLGraph<'context>,
    x: MLTensor,
    ids: MLTensor,
    weights: MLTensor,
    slot_token: MLTensor,
    slot_of: MLTensor,
    pass_weights: MLTensor,
    carry: MLTensor,
    accumulators: [MLTensor; 2],
    precision: Precision,
    tokens: usize,
    dim: usize,
    k: usize,
    experts: usize,
    bucket: usize,
    last: Option<Routing>,
    last_passes: usize,
}

impl<'context> SplitGrouped<'context> {
    /// `bucket` is the number of token slots each expert gets per pass.
    pub fn new(
        context: &mut MLContext<'context>,
        precision: Precision,
        layer: &MoeLayer,
        tokens: usize,
        bucket: usize,
    ) -> Result<Self> {
        ensure!(bucket >= 1, "bucket must hold at least one slot");
        let (k, dim, experts) = (layer.k, layer.dim, layer.experts);
        let float = precision.data_type();
        let int = MLOperandDataType::Int32;

        let router_graph = {
            let mut builder = MLGraphBuilder::new(context)?;
            let x = builder.input("x", &precision.descriptor(&[tokens, dim]))?;
            let (ids, weights) = router(&mut builder, precision, layer, x)?;
            let mut outputs = MLNamedOperands::new();
            outputs.insert("ids", ids);
            outputs.insert("weights", weights);
            builder
                .build(&outputs)
                .context("building the router graph")?
        };

        let expert_graph = {
            let mut builder = MLGraphBuilder::new(context)?;
            let x = builder.input("x", &precision.descriptor(&[tokens, dim]))?;
            let slot_token = builder.input(
                "slot_token",
                &MLOperandDescriptor::new(int, vec![experts as u64, bucket as u64]),
            )?;
            let slot_of = builder.input(
                "slot_of",
                &MLOperandDescriptor::new(int, vec![tokens as u64, k as u64]),
            )?;
            let pass_weights =
                builder.input("pass_weights", &precision.descriptor(&[tokens, k]))?;
            let carry = builder.input("carry", &precision.descriptor(&[1]))?;
            let accumulated =
                builder.input("accumulated", &precision.descriptor(&[tokens, dim]))?;
            let constants = expert_constants(&mut builder, precision, layer)?;
            // Pack: gather(axis 0) on x [tokens, dim] with [experts, bucket] -> [experts, bucket, dim].
            let packed = builder.gather(x, slot_token)?;
            let out = expert_ffn(
                &mut builder,
                packed,
                constants.gate,
                constants.up,
                constants.down,
            )?;
            let flat = builder.reshape(out, dims(&[experts * bucket, dim]))?;
            // Combine: each (token, selection) reads its slot back, [tokens, k, dim].
            let selected = builder.gather(flat, slot_of)?;
            let pass = weighted_sum(&mut builder, selected, pass_weights, tokens, k)?;
            let carried = builder.mul(accumulated, carry)?;
            let total = builder.add(carried, pass)?;
            let mut outputs = MLNamedOperands::new();
            outputs.insert("total", total);
            builder
                .build(&outputs)
                .context("building the grouped expert graph")?
        };

        Ok(Self {
            router_graph,
            expert_graph,
            x: tensor(context, float, &[tokens, dim], false, true)?,
            ids: tensor(context, int, &[tokens, k], true, false)?,
            weights: tensor(context, float, &[tokens, k], true, false)?,
            slot_token: tensor(context, int, &[experts, bucket], false, true)?,
            slot_of: tensor(context, int, &[tokens, k], false, true)?,
            pass_weights: tensor(context, float, &[tokens, k], false, true)?,
            carry: tensor(context, float, &[1], false, true)?,
            accumulators: [
                tensor(context, float, &[tokens, dim], true, true)?,
                tensor(context, float, &[tokens, dim], true, true)?,
            ],
            precision,
            tokens,
            dim,
            k,
            experts,
            bucket,
            last: None,
            last_passes: 0,
        })
    }
}

impl Strategy for SplitGrouped<'_> {
    fn name(&self) -> &'static str {
        "graph-split-grouped"
    }

    fn step(&mut self, context: &mut MLContext, x: &[f32], meter: &mut Meter) -> Result<Vec<f32>> {
        let assignments = self.tokens * self.k;
        meter.boundary_write_bytes += self.precision.write(context, &self.x, x)?;

        let mut inputs = MLNamedTensors::new();
        inputs.insert("x", &self.x);
        let mut outputs = MLNamedTensors::new();
        outputs.insert("ids", &self.ids);
        outputs.insert("weights", &self.weights);
        context.dispatch(&mut self.router_graph, &inputs, &outputs)?;
        meter.dispatches += 1;

        // The split: the host needs the ids to pack, so the device must finish first.
        let mut ids = vec![0i32; assignments];
        context.read_tensor(&self.ids, &mut ids)?;
        let (weights, bytes) = self.precision.read(context, &self.weights, assignments)?;
        meter.routing_read_bytes += size_of_val(ids.as_slice()) + bytes;
        meter.sync_points += 1;
        let routing = Routing {
            k: self.k,
            ids,
            weights,
        };

        let sorted = expert_order(&routing, self.experts);
        let passes = sorted
            .counts
            .iter()
            .map(|&count| (count as usize).div_ceil(self.bucket))
            .max()
            .unwrap_or(0)
            .max(1);
        for pass in 0..passes {
            // Slots of this pass: ranks [pass * bucket, (pass + 1) * bucket) of each expert.
            let mut slot_token = vec![0i32; self.experts * self.bucket];
            let mut slot_of = vec![0i32; assignments];
            let mut pass_weights = vec![0.0f32; assignments];
            for expert in 0..self.experts {
                let begin = sorted.offsets[expert] as usize;
                let end = sorted.offsets[expert + 1] as usize;
                let first = begin + pass * self.bucket;
                for rank in first..end.min(first + self.bucket) {
                    let assignment = sorted.order[rank] as usize;
                    let slot = expert * self.bucket + (rank - first);
                    slot_token[slot] = (assignment / self.k) as i32;
                    slot_of[assignment] = slot as i32;
                    pass_weights[assignment] = routing.weights[assignment];
                }
            }
            let carry = [if pass == 0 { 0.0f32 } else { 1.0 }];
            context.write_tensor(&self.slot_token, &slot_token)?;
            context.write_tensor(&self.slot_of, &slot_of)?;
            meter.routing_write_bytes += size_of_val(slot_token.as_slice())
                + size_of_val(slot_of.as_slice())
                + self
                    .precision
                    .write(context, &self.pass_weights, &pass_weights)?
                + self.precision.write(context, &self.carry, &carry)?;

            let mut inputs = MLNamedTensors::new();
            inputs.insert("x", &self.x);
            inputs.insert("slot_token", &self.slot_token);
            inputs.insert("slot_of", &self.slot_of);
            inputs.insert("pass_weights", &self.pass_weights);
            inputs.insert("carry", &self.carry);
            inputs.insert("accumulated", &self.accumulators[pass % 2]);
            let mut outputs = MLNamedTensors::new();
            outputs.insert("total", &self.accumulators[(pass + 1) % 2]);
            context.dispatch(&mut self.expert_graph, &inputs, &outputs)?;
            meter.dispatches += 1;
        }

        let result = &self.accumulators[passes % 2];
        let (y, bytes) = self
            .precision
            .read(context, result, self.tokens * self.dim)?;
        meter.boundary_read_bytes += bytes;
        self.last = Some(routing);
        self.last_passes = passes;
        Ok(y)
    }

    fn routing(&mut self, _context: &mut MLContext) -> Result<Routing> {
        self.last.clone().context("no step has run yet")
    }

    fn counters(&self) -> GraphCounters {
        GraphCounters {
            // The grouped graph multiplies every bucket of every expert in every pass.
            experts_evaluated: self.experts,
            expert_rows_computed: self.last_passes * self.experts * self.bucket,
            expert_rows_needed: self.tokens * self.k,
            weight_bytes_materialized_if_copied: 0,
            passes: self.last_passes,
        }
    }
}

/// Names accepted by [`build`], in report order.
pub const GRAPH_STRATEGIES: [&str; 3] = [
    "graph-dense-all",
    "graph-gather-matmul",
    "graph-split-grouped",
];

/// Builds one graph strategy by name; `bucket` only matters to the split strategy.
pub fn build<'context>(
    name: &str,
    context: &mut MLContext<'context>,
    precision: Precision,
    layer: &MoeLayer,
    tokens: usize,
    bucket: usize,
) -> Result<Box<dyn Strategy + 'context>> {
    Ok(match name {
        "graph-dense-all" => Box::new(DenseAll::new(context, precision, layer, tokens)?),
        "graph-gather-matmul" => Box::new(GatherMatmul::new(context, precision, layer, tokens)?),
        "graph-split-grouped" => Box::new(SplitGrouped::new(
            context, precision, layer, tokens, bucket,
        )?),
        other => bail!("unknown graph strategy {other}"),
    })
}

/// Bucket slots per expert: the balanced load `tokens * k / experts` times `slack`.
pub fn balanced_bucket(tokens: usize, k: usize, experts: usize, slack: f64) -> usize {
    let balanced = (tokens * k) as f64 / experts as f64;
    ((balanced * slack).ceil() as usize).max(1)
}
