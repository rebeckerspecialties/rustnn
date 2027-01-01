//! The routed expert layer as WebNN graphs, executed through `MLContext`.
//!
//! Four graph strategies over the same weights:
//!
//! * [`DenseAll`]: one graph; every expert runs for every token and `gatherElements`
//!   selects the k results. What a lowering that "evaluates every expert" costs.
//! * [`GatherMatmul`]: one graph; `gather` selects the k weight blocks per token and
//!   `matmul` applies them. This is the portable indexed-matmul reference: correct on any
//!   backend, but a backend that lowers `gather` as a copy materializes
//!   `tokens * k` weight blocks.
//! * [`BinnedMatmul`]: one graph; packs the token slots of each expert into fixed-width bins
//!   and runs one batched `matmul` over them. It copies about one weight block per bin
//!   instead of one per token and expert, needs no host read, and its shape holds every
//!   routing, however skewed.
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
use rustnn::operator_options::{
    MLConv2dOptions, MLCumulativeSumOptions, MLDimension, MLGatherOptions, MLReduceOptions,
    MLScatterOptions, MLTransposeOptions,
};

use super::kernels::expert_order;
pub use super::model::Part;
use super::model::{Activation, MoeLayer, RouterNorm, Routing, SharedExpert};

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
    /// The graphs of one step, by role.
    fn graphs(&self) -> Vec<(&'static str, &MLGraph<'_>)>;
}

/// Where Core ML plans to run a graph: the number of operations per device, the devices of
/// `topk`, and the estimated share of the cost per device.
#[cfg(feature = "coreml-runtime")]
pub fn plan(roles: &[(&'static str, &MLGraph<'_>)]) -> Option<serde_json::Value> {
    use std::collections::BTreeMap;
    let mut graphs = serde_json::Map::new();
    for &(role, graph) in roles {
        let placements = match graph.rustnn_coreml_compute_plan()? {
            Ok(placements) => placements,
            Err(error) => {
                graphs.insert(role.into(), error.to_string().into());
                continue;
            }
        };
        let mut devices = BTreeMap::<&str, u32>::new();
        let mut cost = BTreeMap::<&str, f64>::new();
        let mut operators = BTreeMap::<String, u32>::new();
        for placement in &placements {
            let Some(device) = placement.preferred else {
                continue;
            };
            *devices.entry(device).or_default() += 1;
            *cost.entry(device).or_default() += placement.cost.unwrap_or(0.0);
            let operator = format!("{} on {device}", placement.operator);
            *operators.entry(operator).or_default() += 1;
        }
        graphs.insert(
            role.into(),
            serde_json::json!({ "operations": devices, "cost": cost, "operators": operators }),
        );
    }
    Some(graphs.into())
}

#[cfg(not(feature = "coreml-runtime"))]
pub fn plan(_roles: &[(&'static str, &MLGraph<'_>)]) -> Option<serde_json::Value> {
    None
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
    /// Keep compiled CoreML bundles in this directory (under the app's caches on a device), so
    /// that a later run loads them instead of compiling.
    #[arg(long)]
    pub cache: Option<std::path::PathBuf>,
    /// Keep float16 tensors in IOSurface memory, which the neural engine uses without a copy
    /// (CoreML).
    #[arg(long)]
    pub surfaces: bool,
    /// Keep `past_*`/`present_*` pairs of a graph inside the CoreML model.
    #[arg(skip)]
    pub carry_state: bool,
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
        rustnn.coreml.surface_tensors = self.surfaces;
        rustnn.coreml.compile_route = match self.route.as_str() {
            "auto" => CoremlCompileRoute::Auto,
            "native" => CoremlCompileRoute::Native,
            "export" => CoremlCompileRoute::RustExport,
            other => bail!("unknown route {other}"),
        };
        rustnn.coreml.compiled_bundle_cache = self.cache.as_deref().map(super::device::output_path);
        rustnn.coreml.carry_state_automatically = self.carry_state;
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
            "w8" => Precision::W8,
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
    /// Float16 with the expert weights stored as int8 constants, one scale per output.
    W8,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::W8 => "w8",
        }
    }

    pub fn data_type(self) -> MLOperandDataType {
        match self {
            Self::F16 | Self::W8 => MLOperandDataType::Float16,
            Self::F32 => MLOperandDataType::Float32,
        }
    }

    pub fn descriptor(self, shape: &[usize]) -> MLOperandDescriptor {
        MLOperandDescriptor::new(self.data_type(), shape.iter().map(|&d| d as u64).collect())
    }

    pub fn constant(
        self,
        builder: &mut MLGraphBuilder,
        shape: &[usize],
        values: &[f32],
    ) -> Result<MLOperand> {
        let descriptor = self.descriptor(shape);
        Ok(match self {
            Self::F16 | Self::W8 => builder.constant_from_slice(&descriptor, &to_f16(values))?,
            Self::F32 => builder.constant_from_slice(&descriptor, values)?,
        })
    }

    /// An expert weight. `scales` has the rank of `shape`, with 1 along the inputs of the
    /// matrix: the 8-bit form has one scale for the rest, which is one per output.
    fn weight(
        self,
        builder: &mut MLGraphBuilder,
        shape: &[usize],
        scales: &[usize],
        values: &[f32],
    ) -> Result<MLOperand> {
        if self != Self::W8 {
            return self.constant(builder, shape, values);
        }
        let (stored, scale) = quantize(shape, scales, values);
        dequantized(builder, self, shape, scales, stored, &scale)
    }

    /// Writes `values` in this type and returns the bytes that crossed.
    pub fn write(
        self,
        context: &mut MLContext,
        tensor: &MLTensor,
        values: &[f32],
    ) -> Result<usize> {
        Ok(match self {
            Self::F16 | Self::W8 => {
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
    pub fn read(
        self,
        context: &mut MLContext,
        tensor: &MLTensor,
        len: usize,
    ) -> Result<(Vec<f32>, usize)> {
        Ok(match self {
            Self::F16 | Self::W8 => {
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

/// `scale * stored` as a constant expression, which CoreML keeps in 8 bits.
pub fn dequantized(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    shape: &[usize],
    scales: &[usize],
    stored: Vec<i8>,
    scale: &[f32],
) -> Result<MLOperand> {
    let shape = shape.iter().map(|&d| d as u64).collect();
    let descriptor = MLOperandDescriptor::new(MLOperandDataType::Int8, shape);
    let stored = builder.constant_from_vec(&descriptor, stored)?;
    let scale = precision.constant(builder, scales, scale)?;
    Ok(builder.dequantize_linear(stored, scale)?)
}

fn to_f16(values: &[f32]) -> Vec<half::f16> {
    Vec::from_f32_slice(values)
}

/// Rounds to `scale * int8` with one symmetric scale per element of `scales`, whose
/// dimensions are those of `shape` or 1. The largest magnitude of a scale maps to 127, so
/// values that already are such products come back unchanged. The scales are float16 values.
pub fn quantize(shape: &[usize], scales: &[usize], values: &[f32]) -> (Vec<i8>, Vec<f32>) {
    // The position of an element's scale, walking the elements in order.
    let mut index = vec![0usize; shape.len()];
    let mut positions = Vec::with_capacity(values.len());
    for _ in 0..values.len() {
        let at = index.iter().zip(scales).fold(0, |at, (&i, &count)| {
            at * count + if count == 1 { 0 } else { i }
        });
        positions.push(at);
        for (axis, i) in index.iter_mut().enumerate().rev() {
            *i += 1;
            if *i < shape[axis] {
                break;
            }
            *i = 0;
        }
    }
    let mut scale = vec![0.0f32; scales.iter().product()];
    for (&at, value) in positions.iter().zip(values) {
        scale[at] = scale[at].max(value.abs());
    }
    for value in &mut scale {
        *value = half::f16::from_f32(value.max(1e-4) / 127.0).to_f32();
    }
    let stored = positions
        .iter()
        .zip(values)
        .map(|(&at, value)| (value / scale[at]).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (stored, scale)
}

/// The layer whose expert weights are exactly what [`Precision::W8`] stores.
pub fn rounded_to_int8(layer: &MoeLayer) -> MoeLayer {
    let (e, d, h) = (layer.experts, layer.dim, layer.hidden);
    let round = |values: &[f32], [inputs, outputs]: [usize; 2]| {
        let (stored, scale) = quantize(&[e, inputs, outputs], &[e, 1, outputs], values);
        stored
            .iter()
            .enumerate()
            .map(|(i, &v)| f32::from(v) * scale[i / (inputs * outputs) * outputs + i % outputs])
            .collect()
    };
    MoeLayer {
        gate: round(&layer.gate, [d, h]),
        up: round(&layer.up, [d, h]),
        down: round(&layer.down, [h, d]),
        ..layer.clone()
    }
}

pub fn dims(shape: &[usize]) -> Vec<MLDimension> {
    shape
        .iter()
        .map(|&d| MLDimension::Static(d as u32))
        .collect()
}

pub fn tensor(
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
///
/// The router works in float32 whatever the graph's type: accumulating `dim` products in float16
/// moved routing weights by 1e-2. It is one small matmul. On Core ML it pays twice: `topk` runs
/// on the CPU only, and with a float16 router Core ML kept the experts there as well.
fn router(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    layer: &MoeLayer,
    x: MLOperand,
) -> Result<(MLOperand, MLOperand)> {
    let x = match precision {
        Precision::F16 | Precision::W8 => builder.cast(x, MLOperandDataType::Float32)?,
        Precision::F32 => x,
    };
    let weights = Precision::F32.constant(builder, &[layer.dim, layer.experts], &layer.router)?;
    let logits = builder.matmul(x, weights)?;
    let k = layer.k as u32;
    let (ids, weights) = match layer.norm {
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
        RouterNorm::SigmoidThenTopKRenormalized => {
            let shares = builder.sigmoid(logits)?;
            let bias = &layer.form.selection_bias;
            let scores = if bias.is_empty() {
                shares
            } else {
                let bias = Precision::F32.constant(builder, &[1, layer.experts], bias)?;
                builder.add(shares, bias)?
            };
            let ids = builder.top_k(scores, k)?[1];
            let along = MLGatherOptions {
                axis: 1,
                ..Default::default()
            };
            let chosen = builder.gather_elements_with_options(shares, ids, along)?;
            let sum = builder.reduce_sum_with_options(
                chosen,
                MLReduceOptions {
                    axes: Some(vec![1]),
                    keep_dimensions: true,
                    ..Default::default()
                },
            )?;
            (ids, builder.div(chosen, sum)?)
        }
    };
    Ok(match precision {
        Precision::F16 | Precision::W8 => (ids, builder.cast(weights, MLOperandDataType::Float16)?),
        Precision::F32 => (ids, weights),
    })
}

/// [`Activation::apply`] of `gated` and `raised`. `sigmoid` multiplies its first operand by the
/// sigmoid of its second.
fn activated(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    activation: Activation,
    [gated, raised]: [MLOperand; 2],
    sigmoid: impl FnOnce(&mut MLGraphBuilder, MLOperand, MLOperand) -> Result<MLOperand>,
) -> Result<MLOperand> {
    let Activation::SituGlu { gate, up } = activation else {
        let silu = sigmoid(builder, gated, gated)?;
        return Ok(builder.mul(silu, raised)?);
    };
    // bound * tanh(values / bound)
    let mut bounded = |values: MLOperand, bound: f32| -> Result<MLOperand> {
        let inverse = precision.constant(builder, &[1], &[1.0 / bound])?;
        let bound = precision.constant(builder, &[1], &[bound])?;
        let scaled = builder.mul(values, inverse)?;
        let tanh = builder.tanh(scaled)?;
        Ok(builder.mul(tanh, bound)?)
    };
    let (bounded_gate, bounded_up) = (bounded(gated, gate)?, bounded(raised, up)?);
    let opened = sigmoid(builder, bounded_gate, gated)?;
    Ok(builder.mul(opened, bounded_up)?)
}

/// `activation(rows @ gate, rows @ up) @ down` for broadcast-compatible operands.
fn expert_ffn(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    activation: Activation,
    rows: MLOperand,
    [gate, up, down]: [MLOperand; 3],
) -> Result<MLOperand> {
    let gated = builder.matmul(rows, gate)?;
    let raised = builder.matmul(rows, up)?;
    let both = [gated, raised];
    let hidden = activated(builder, precision, activation, both, |builder, by, x| {
        let sigmoid = builder.sigmoid(x)?;
        Ok(builder.mul(by, sigmoid)?)
    })?;
    Ok(builder.matmul(hidden, down)?)
}

/// `y` plus the output of the layer's shared expert, if it has one.
fn plus_shared(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    layer: &MoeLayer,
    x: MLOperand,
    y: MLOperand,
) -> Result<MLOperand> {
    Ok(match shared_output(builder, precision, layer, x)? {
        Some(out) => builder.add(y, out)?,
        None => y,
    })
}

fn shared_output(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    layer: &MoeLayer,
    x: MLOperand,
) -> Result<Option<MLOperand>> {
    let Some(shared) = &layer.form.shared else {
        return Ok(None);
    };
    let expert = &*shared.expert;
    let constants = expert_constants(builder, precision, expert)?;
    let mut matrices = [constants.gate, constants.up, constants.down];
    for (matrix, part) in matrices.iter_mut().zip([Part::Gate, Part::Up, Part::Down]) {
        *matrix = builder.reshape(*matrix, dims(&part.shape(expert)))?;
    }
    let out = expert_ffn(builder, precision, expert.form.activation, x, matrices)?;
    Ok(Some(match shared_gate(builder, precision, shared, x)? {
        Some(share) => builder.mul(out, share)?,
        None => out,
    }))
}

/// `sigmoid(x @ gate)`, `[tokens, 1]`, of a gated shared expert. In float32, as the router.
fn shared_gate(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    shared: &SharedExpert,
    x: MLOperand,
) -> Result<Option<MLOperand>> {
    if shared.gate.is_empty() {
        return Ok(None);
    }
    let x = builder.cast(x, MLOperandDataType::Float32)?;
    let gate = Precision::F32.constant(builder, &[shared.gate.len(), 1], &shared.gate)?;
    let logit = builder.matmul(x, gate)?;
    let share = builder.sigmoid(logit)?;
    Ok(Some(builder.cast(share, precision.data_type())?))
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
    let experts = layer.experts;
    let mut constant = |part: Part| {
        let [inputs, outputs] = part.shape(layer);
        let (shape, scales) = ([experts, inputs, outputs], [experts, 1, outputs]);
        match &layer.stored {
            Some(stored) if precision == Precision::W8 => {
                let (rows, scale) = stored.rows(layer, part, 0, experts);
                let columns = transposed(rows, inputs, outputs);
                dequantized(builder, precision, &shape, &scales, columns, scale)
            }
            _ => {
                let values = layer.floats(part, 0, experts);
                precision.weight(builder, &shape, &scales, &values)
            }
        }
    };
    Ok(ExpertConstants {
        gate: constant(Part::Gate)?,
        up: constant(Part::Up)?,
        down: constant(Part::Down)?,
    })
}

/// Blocks of `[outputs, inputs]` to blocks of `[inputs, outputs]`.
fn transposed(rows: &[i8], inputs: usize, outputs: usize) -> Vec<i8> {
    let mut columns = Vec::with_capacity(rows.len());
    for block in rows.chunks_exact(inputs * outputs) {
        for input in 0..inputs {
            columns.extend(block[input..].iter().step_by(inputs));
        }
    }
    columns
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
                let matrices = [constants.gate, constants.up, constants.down];
                let all = expert_ffn(builder, precision, layer.form.activation, x, matrices)?;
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
                let y = weighted_sum(builder, selected, weights, tokens, k)?;
                plus_shared(builder, precision, layer, x, y)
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
    fn graphs(&self) -> Vec<(&'static str, &MLGraph<'_>)> {
        vec![("layer", &self.inner.graph)]
    }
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

/// Every expert for every token as convolutions, the form the Neural Engine runs.
///
/// With the experts side by side in the channels, `gate` and `up` are 1x1 convolutions and
/// `down` is one with a group per expert. The routing weights, scattered over all experts, are
/// zero for those a token did not select, so a sum over the experts replaces the selection.
pub struct DenseConv<'context> {
    inner: SingleGraph<'context>,
    experts: usize,
}

/// The largest extent of a dimension that the Neural Engine accepts.
const LARGEST_EXTENT: usize = 16384;

impl<'context> DenseConv<'context> {
    /// `hidden` is the size of each expert's hidden vector in the graph: that of the layer, or
    /// more, which adds zeros. The Neural Engine of an M4 Max reads the filters of some sizes,
    /// 1024 and 1088 among them, several times slower than those of their neighbours.
    pub fn new(
        context: &mut MLContext<'context>,
        precision: Precision,
        layer: &MoeLayer,
        tokens: usize,
        hidden: usize,
    ) -> Result<Self> {
        ensure!(
            hidden >= layer.hidden,
            "an expert has {} hidden values",
            layer.hidden
        );
        let wide = MoeLayer {
            hidden,
            router: Vec::new(),
            gate: Vec::new(),
            up: Vec::new(),
            down: Vec::new(),
            stored: None,
            form: layer.form.clone(),
            ..*layer
        };
        let inner = SingleGraph::build(
            context,
            precision,
            layer,
            tokens,
            |builder, x, ids, weights| {
                let filter = |builder: &mut MLGraphBuilder, part, first, count| {
                    dense_filter(builder, precision, [layer, &wide], part, first, count)
                };
                let routing = [x, ids, weights];
                let y = dense_conv_body(builder, precision, &wide, tokens, routing, filter)?;
                let Some(shared) = &layer.form.shared else {
                    return Ok(y);
                };
                // Wider than the layer's experts only where those are padded as well.
                let expert = &*shared.expert;
                let size = if hidden > layer.hidden { hidden } else { 0 };
                let wide = MoeLayer {
                    hidden: expert.hidden.max(size),
                    stored: None,
                    ..expert.clone()
                };
                let mut filter =
                    |part| dense_filter(builder, precision, [expert, &wide], part, 0, 1);
                let filters = [filter(Part::Gate)?, filter(Part::Up)?, filter(Part::Down)?];
                let columns = as_columns(builder, x, [tokens, layer.dim])?;
                let activation = expert.form.activation;
                let out = conv_experts(builder, precision, activation, 1, columns, filters)?;
                let out = builder.reshape(out, dims(&[layer.dim, tokens]))?;
                let out = builder.transpose(out)?;
                let out = match shared_gate(builder, precision, shared, x)? {
                    Some(share) => builder.mul(out, share)?,
                    None => out,
                };
                Ok(builder.add(y, out)?)
            },
        )
        .context("building the dense-conv graph")?;
        Ok(Self {
            inner,
            experts: layer.experts,
        })
    }

    /// The same graph with 8-bit filters that `filter(part, first, count)` hands out as stored:
    /// `[count * outputs, inputs]` bytes of the experts from `first`, and one scale per row.
    /// `layer` gives the sizes and the router; its expert weights are not read.
    #[allow(dead_code)] // Used by moe_granite, which shares this file.
    pub fn from_rows(
        context: &mut MLContext<'context>,
        layer: &MoeLayer,
        tokens: usize,
        rows: impl Fn(Part, usize, usize) -> (Vec<i8>, Vec<f32>),
    ) -> Result<Self> {
        let precision = Precision::W8;
        let inner = SingleGraph::build(
            context,
            precision,
            layer,
            tokens,
            |builder, x, ids, weights| {
                let filter = |builder: &mut MLGraphBuilder, part: Part, first, count| {
                    let [inputs, outputs] = part.shape(layer);
                    let (stored, scales) = rows(part, first, count);
                    let shape = [count * outputs, inputs, 1, 1];
                    dequantized(
                        builder,
                        precision,
                        &shape,
                        &[shape[0], 1, 1, 1],
                        stored,
                        &scales,
                    )
                };
                dense_conv_body(builder, precision, layer, tokens, [x, ids, weights], filter)
            },
        )
        .context("building the dense-conv graph")?;
        Ok(Self {
            inner,
            experts: layer.experts,
        })
    }
}

/// The matrices of `count` experts from `first` as filters `[count * outputs, inputs, 1, 1]`, with
/// the zeros that widen every expert of `layer` to the hidden size of `wide`.
fn dense_filter(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    [layer, wide]: [&MoeLayer; 2],
    part: Part,
    first: usize,
    count: usize,
) -> Result<MLOperand> {
    let [inputs, outputs] = part.shape(layer);
    let [wide_inputs, wide_outputs] = part.shape(wide);
    let (shape, scales) = (
        [count * wide_outputs, wide_inputs, 1, 1],
        [count * wide_outputs, 1, 1, 1],
    );
    let row = |expert: usize, output: usize| (expert * wide_outputs + output) * wide_inputs;
    if let (Some(stored), Precision::W8) = (&layer.stored, precision) {
        let (rows, scale) = stored.rows(layer, part, first, count);
        let mut filter = vec![0; shape[0] * wide_inputs];
        let mut wide_scale = vec![1.0; shape[0]];
        for (at, (values, scale)) in rows.chunks_exact(inputs).zip(scale).enumerate() {
            let (expert, output) = (at / outputs, at % outputs);
            filter[row(expert, output)..][..inputs].copy_from_slice(values);
            wide_scale[expert * wide_outputs + output] = *scale;
        }
        return dequantized(builder, precision, &shape, &scales, filter, &wide_scale);
    }
    let mut filter = vec![0.0; shape[0] * wide_inputs];
    let values = layer.floats(part, first, count);
    for (expert, values) in values.chunks_exact(inputs * outputs).enumerate() {
        for (input, values) in values.chunks_exact(outputs).enumerate() {
            for (output, &value) in values.iter().enumerate() {
                filter[row(expert, output) + input] = value;
            }
        }
    }
    precision.weight(builder, &shape, &scales, &filter)
}

/// `values / (1 + exp(-x))`, which is `values * sigmoid(x)`.
///
/// The Neural Engine approximates `sigmoid` coarsely: an M4 Max returns values up to 0.03 off near
/// 0.5, which put the output of a trained layer 2% off. It computes `exp` and the division to
/// float16 accuracy. Where `exp` overflows float16, below -11, the quotient is 0 and the exact
/// `sigmoid` is below 2e-5.
pub fn times_sigmoid(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    values: MLOperand,
    x: MLOperand,
) -> Result<MLOperand> {
    let one = precision.constant(builder, &[1, 1, 1, 1], &[1.0])?;
    let negative = builder.neg(x)?;
    let exp = builder.exp(negative)?;
    let divisor = builder.add(exp, one)?;
    Ok(builder.div(values, divisor)?)
}

/// `[tokens, dim]` to one column of `dim` channels per token.
fn as_columns(
    builder: &mut MLGraphBuilder,
    x: MLOperand,
    [tokens, dim]: [usize; 2],
) -> Result<MLOperand> {
    let columns = builder.transpose(x)?;
    Ok(builder.reshape(columns, dims(&[1, dim, 1, tokens]))?)
}

/// `count` experts on `columns`: `[1, count * dim, 1, tokens]`.
fn conv_experts(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    activation: Activation,
    count: usize,
    columns: MLOperand,
    [gate, up, down]: [MLOperand; 3],
) -> Result<MLOperand> {
    let both = [builder.conv2d(columns, gate)?, builder.conv2d(columns, up)?];
    let hidden = activated(builder, precision, activation, both, |builder, by, x| {
        times_sigmoid(builder, precision, by, x)
    })?;
    let per_expert = MLConv2dOptions {
        groups: count as u32,
        ..Default::default()
    };
    Ok(builder.conv2d_with_options(hidden, down, per_expert)?)
}

fn dense_conv_body(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    layer: &MoeLayer,
    tokens: usize,
    [x, ids, weights]: [MLOperand; 3],
    filter: impl Fn(&mut MLGraphBuilder, Part, usize, usize) -> Result<MLOperand>,
) -> Result<MLOperand> {
    let (dim, hidden, experts) = (layer.dim, layer.hidden, layer.experts);
    let zeros = vec![0.0; tokens * experts];
    let none = precision.constant(builder, &[tokens, experts], &zeros)?;
    let along = MLScatterOptions {
        axis: 1,
        ..Default::default()
    };
    let share = builder.scatter_elements_with_options(none, ids, weights, along)?;
    let share = builder.transpose(share)?;
    let columns = as_columns(builder, x, [tokens, dim])?;

    let block = (LARGEST_EXTENT / dim.max(hidden)).clamp(1, experts);
    let mut total = None;
    for first in (0..experts).step_by(block) {
        let count = block.min(experts - first);
        let gate = filter(builder, Part::Gate, first, count)?;
        let up = filter(builder, Part::Up, first, count)?;
        let down = filter(builder, Part::Down, first, count)?;
        let filters = [gate, up, down];
        let activation = layer.form.activation;
        let out = conv_experts(builder, precision, activation, count, columns, filters)?;
        let out = builder.reshape(out, dims(&[1, count, dim, tokens]))?;
        let share = builder.slice(share, &[first as u32, 0], &dims(&[count, tokens]))?;
        let share = builder.reshape(share, dims(&[1, count, 1, tokens]))?;
        let out = builder.mul(out, share)?;
        let sum = builder.reduce_sum_with_options(
            out,
            MLReduceOptions {
                axes: Some(vec![1]),
                keep_dimensions: false,
                ..Default::default()
            },
        )?;
        total = Some(match total {
            Some(total) => builder.add(total, sum)?,
            None => sum,
        });
    }
    let total = builder.reshape(total.context("no experts")?, dims(&[dim, tokens]))?;
    Ok(builder.transpose(total)?)
}

impl Strategy for DenseConv<'_> {
    fn name(&self) -> &'static str {
        "graph-dense-conv"
    }
    fn graphs(&self) -> Vec<(&'static str, &MLGraph<'_>)> {
        vec![("layer", &self.inner.graph)]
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

/// A bound for a native grouped or indexed matmul, not a way to run the layer.
///
/// Router, inputs and outputs are those of the layer, and the experts multiply exactly
/// `tokens * k` rows, but which rows go to which expert is fixed when the graph is built. That is
/// the time left when routing the rows and selecting the weights cost nothing.
pub struct Ideal<'context> {
    inner: SingleGraph<'context>,
    experts: usize,
}

impl<'context> Ideal<'context> {
    pub fn new(
        context: &mut MLContext<'context>,
        precision: Precision,
        layer: &MoeLayer,
        tokens: usize,
    ) -> Result<Self> {
        let (k, dim, hidden) = (layer.k, layer.dim, layer.hidden);
        let rows = tokens * k;
        // As many experts as divide the rows evenly.
        let experts = (1..=layer.experts.min(rows))
            .rev()
            .find(|experts| rows.is_multiple_of(*experts))
            .unwrap_or(1);
        let inner = SingleGraph::build(
            context,
            precision,
            layer,
            tokens,
            |builder, x, _, weights| {
                let block = experts * dim * hidden;
                let constant = |builder: &mut MLGraphBuilder, values: &[f32], shape: [usize; 3]| {
                    let scales = [shape[0], 1, shape[2]];
                    precision.weight(builder, &shape, &scales, &values[..block])
                };
                let gate = constant(
                    builder,
                    &layer.floats(Part::Gate, 0, experts),
                    [experts, dim, hidden],
                )?;
                let up = constant(
                    builder,
                    &layer.floats(Part::Up, 0, experts),
                    [experts, dim, hidden],
                )?;
                let down = constant(
                    builder,
                    &layer.floats(Part::Down, 0, experts),
                    [experts, hidden, dim],
                )?;
                let all = builder.reshape(x, dims(&[tokens, 1, dim]))?;
                let all = builder.expand(all, dims(&[tokens, k, dim]))?;
                let all = builder.reshape(all, dims(&[experts, rows / experts, dim]))?;
                let matrices = [gate, up, down];
                let out = expert_ffn(builder, precision, layer.form.activation, all, matrices)?;
                let out = builder.reshape(out, dims(&[tokens, k, dim]))?;
                let y = weighted_sum(builder, out, weights, tokens, k)?;
                plus_shared(builder, precision, layer, x, y)
            },
        )
        .context("building the ideal graph")?;
        Ok(Self { inner, experts })
    }
}

impl Strategy for Ideal<'_> {
    fn name(&self) -> &'static str {
        IDEAL
    }
    fn graphs(&self) -> Vec<(&'static str, &MLGraph<'_>)> {
        vec![("layer", &self.inner.graph)]
    }
    fn step(&mut self, context: &mut MLContext, x: &[f32], meter: &mut Meter) -> Result<Vec<f32>> {
        self.inner.step(context, x, meter)
    }
    fn routing(&mut self, context: &mut MLContext) -> Result<Routing> {
        self.inner.routing(context)
    }
    fn counters(&self) -> GraphCounters {
        let needed = self.inner.tokens * self.inner.k;
        GraphCounters {
            experts_evaluated: self.experts,
            expert_rows_computed: needed,
            expert_rows_needed: needed,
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
                let matrices = [gate, up, down];
                let out = expert_ffn(builder, precision, layer.form.activation, rows, matrices)?;
                let selected = builder.reshape(out, dims(&[tokens, k, dim]))?;
                let y = weighted_sum(builder, selected, weights, tokens, k)?;
                plus_shared(builder, precision, layer, x, y)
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
    fn graphs(&self) -> Vec<(&'static str, &MLGraph<'_>)> {
        vec![("layer", &self.inner.graph)]
    }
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

/// Slots per bin for a mean load of `rows / experts` rows.
///
/// A bin copies one expert's weight block and multiplies `bin` rows by it, so narrow bins
/// copy more blocks and wide bins compute more padding. The minimum of
/// `(rows / bin + experts) * (bin + a)` is at `sqrt(a * mean load)`; `a = 16` weighs one
/// copied weight like sixteen multiplies, rounded to a power of two.
pub fn default_bin(tokens: usize, k: usize, experts: usize) -> usize {
    let mean_load = (tokens * k) as f64 / experts.min(tokens * k) as f64;
    let ideal = (16.0 * mean_load).sqrt().log2().round();
    (1usize << ideal as u32).min(tokens.max(1))
}

/// Bins that hold any routing: an expert with `n` rows needs `ceil(n / bin)` of them, and
/// `n` sums to `tokens * k` over at most `experts` experts with `n <= tokens`.
pub fn bin_bound(tokens: usize, k: usize, experts: usize, bin: usize) -> usize {
    let rows = tokens * k;
    ((rows + experts.min(rows) * (bin - 1)) / bin).min(experts * tokens.div_ceil(bin))
}

/// The grouped indexed matmul composed from WebNN operators, without a host round trip.
///
/// Token slots are packed into bins of `bin` rows that belong to one expert, and one batched
/// `matmul` multiplies every bin by its expert's gathered weights. The number of bins has a
/// static bound for every routing, so skew cannot overflow it. The packing is integer
/// arithmetic on the ids: exclusive `cumulativeSum`s give each token its position in its
/// expert's run and each expert its first bin. It needs no sort, division or modulo.
pub struct BinnedMatmul<'context> {
    inner: SingleGraph<'context>,
    expert_weight_bytes: usize,
    experts: usize,
    bin: usize,
    bins: usize,
}

impl<'context> BinnedMatmul<'context> {
    pub fn new(
        context: &mut MLContext<'context>,
        precision: Precision,
        layer: &MoeLayer,
        tokens: usize,
        bin: usize,
    ) -> Result<Self> {
        ensure!(bin > 0, "a bin needs at least one slot");
        let bins = bin_bound(tokens, layer.k, layer.experts, bin);
        let inner = SingleGraph::build(
            context,
            precision,
            layer,
            tokens,
            |builder, x, ids, weights| {
                binned_body(
                    builder,
                    precision,
                    layer,
                    [tokens, bin, bins],
                    x,
                    ids,
                    weights,
                )
            },
        )
        .context("building the binned-matmul graph")?;
        Ok(Self {
            inner,
            expert_weight_bytes: layer.expert_weight_bytes(),
            experts: layer.experts,
            bin,
            bins,
        })
    }
}

fn binned_body(
    builder: &mut MLGraphBuilder,
    precision: Precision,
    layer: &MoeLayer,
    [tokens, bin, bins]: [usize; 3],
    x: MLOperand,
    ids: MLOperand,
    weights: MLOperand,
) -> Result<MLOperand> {
    let (k, dim, experts) = (layer.k, layer.dim, layer.experts);
    let slots = bins * bin;
    let int32 = MLOperandDataType::Int32;
    let reduce = |axis, keep_dimensions| MLReduceOptions {
        axes: Some(vec![axis]),
        keep_dimensions,
        ..Default::default()
    };
    let before = || MLCumulativeSumOptions {
        exclusive: true,
        ..Default::default()
    };
    let filled = |builder: &mut MLGraphBuilder, value: usize, count: usize| -> Result<_> {
        let descriptor = MLOperandDescriptor::new(int32, vec![count as u64]);
        let values = vec![value as i32; count];
        Ok(builder.constant_from_vec(&descriptor, values)?)
    };
    let range = |builder: &mut MLGraphBuilder, shape: &[usize], step: usize| -> Result<_> {
        let values: Vec<i32> = (0..shape.iter().product::<usize>())
            .map(|i| (i * step) as i32)
            .collect();
        let shape = shape.iter().map(|&d| d as u64).collect();
        let descriptor = MLOperandDescriptor::new(int32, shape);
        Ok(builder.constant_from_vec(&descriptor, values)?)
    };

    // member[t, e] = 1 when token t selected expert e.
    let columns = range(builder, &[experts], 1)?;
    let selected = builder.reshape(ids, dims(&[tokens, k, 1]))?;
    let hits = builder.equal(selected, columns)?;
    let hits = builder.cast(hits, int32)?;
    let member = builder.reduce_max_with_options(hits, reduce(1, false))?;
    let load = builder.reduce_sum_with_options(member, reduce(0, true))?;
    // used[e] = ceil(load / bin), counted as the thresholds 0, bin, 2 bin, ... below load.
    let thresholds = range(builder, &[tokens.div_ceil(bin), 1], bin)?;
    let used = builder.greater(load, thresholds)?;
    let used = builder.cast(used, int32)?;
    let used = builder.reduce_sum_with_options(used, reduce(0, true))?;
    let first_bin = builder.cumulative_sum_with_options(used, 1, before())?;

    // slot[t, e]: the runs are contiguous, so a token's slot is its expert's first slot plus
    // the number of earlier tokens of that expert.
    let earlier = builder.cumulative_sum_with_options(member, 0, before())?;
    let width = filled(builder, bin, 1)?;
    let first_slot = builder.mul(first_bin, width)?;
    let slot = builder.add(first_slot, earlier)?;
    let slot = builder.gather_elements_with_options(
        slot,
        ids,
        MLGatherOptions {
            axis: 1,
            ..Default::default()
        },
    )?;

    // The inverse table: which token fills each slot. Padding slots compute token 0, unread.
    let token = range(builder, &[tokens, 1], 1)?;
    let token = builder.expand(token, dims(&[tokens, k]))?;
    let token = builder.reshape(token, dims(&[tokens * k]))?;
    let target = builder.reshape(slot, dims(&[tokens * k, 1]))?;
    let empty = filled(builder, 0, slots)?;
    let token_of_slot = builder.scatter_nd(empty, target, token)?;
    let rows = builder.gather(x, token_of_slot)?;
    let rows = builder.reshape(rows, dims(&[bins, bin, dim]))?;

    // A bin belongs to the first expert whose bins end after it; unused bins take the last.
    let end_bin = builder.add(first_bin, used)?;
    let number = range(builder, &[bins, 1], 1)?;
    let past = builder.greater_or_equal(number, end_bin)?;
    let past = builder.cast(past, int32)?;
    let owner = builder.reduce_sum_with_options(past, reduce(1, false))?;
    let last = filled(builder, experts - 1, 1)?;
    let owner = builder.min(owner, last)?;

    let constants = expert_constants(builder, precision, layer)?;
    let gate = builder.gather(constants.gate, owner)?;
    let up = builder.gather(constants.up, owner)?;
    let down = builder.gather(constants.down, owner)?;
    let matrices = [gate, up, down];
    let out = expert_ffn(builder, precision, layer.form.activation, rows, matrices)?;
    let out = builder.reshape(out, dims(&[slots, dim]))?;
    let selected = builder.gather(out, slot)?;
    let y = weighted_sum(builder, selected, weights, tokens, k)?;
    plus_shared(builder, precision, layer, x, y)
}

impl Strategy for BinnedMatmul<'_> {
    fn graphs(&self) -> Vec<(&'static str, &MLGraph<'_>)> {
        vec![("layer", &self.inner.graph)]
    }
    fn name(&self) -> &'static str {
        "graph-binned-matmul"
    }
    fn step(&mut self, context: &mut MLContext, x: &[f32], meter: &mut Meter) -> Result<Vec<f32>> {
        self.inner.step(context, x, meter)
    }
    fn routing(&mut self, context: &mut MLContext) -> Result<Routing> {
        self.inner.routing(context)
    }
    fn counters(&self) -> GraphCounters {
        GraphCounters {
            experts_evaluated: self.experts.min(self.bins),
            expert_rows_computed: self.bins * self.bin,
            expert_rows_needed: self.inner.tokens * self.inner.k,
            weight_bytes_materialized_if_copied: self.bins * self.expert_weight_bytes,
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
                precision,
                layer.form.activation,
                packed,
                [constants.gate, constants.up, constants.down],
            )?;
            let flat = builder.reshape(out, dims(&[experts * bucket, dim]))?;
            // Combine: each (token, selection) reads its slot back, [tokens, k, dim].
            let selected = builder.gather(flat, slot_of)?;
            let pass = weighted_sum(&mut builder, selected, pass_weights, tokens, k)?;
            let carried = builder.mul(accumulated, carry)?;
            let mut total = builder.add(carried, pass)?;
            if let Some(out) = shared_output(&mut builder, precision, layer, x)? {
                // Once: in the first pass, which carries nothing.
                let one = precision.constant(&mut builder, &[1], &[1.0])?;
                let first = builder.sub(one, carry)?;
                let out = builder.mul(out, first)?;
                total = builder.add(total, out)?;
            }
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
    fn graphs(&self) -> Vec<(&'static str, &MLGraph<'_>)> {
        vec![
            ("router", &self.router_graph),
            ("experts", &self.expert_graph),
        ]
    }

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
pub const GRAPH_STRATEGIES: [&str; 4] = [
    "graph-dense-all",
    "graph-gather-matmul",
    "graph-binned-matmul",
    "graph-split-grouped",
];

/// Built only when `--strategies` names them. The convolutions suit the Neural Engine; on Core ML's
/// CPU they accumulate in float16 and exceed the float16 limit.
pub const NAMED_STRATEGIES: [&str; 2] = ["graph-dense-conv", IDEAL];

/// The bound that [`Ideal`] measures; its output is not the output of the layer.
pub const IDEAL: &str = "graph-ideal";

/// Builds one graph strategy by name; `bucket` only matters to the split strategy.
///
/// `graph-binned-matmul:N` sets the bin width, which is [`default_bin`] otherwise, and
/// `graph-dense-conv:N` the padded hidden size.
pub fn build<'context>(
    name: &str,
    context: &mut MLContext<'context>,
    precision: Precision,
    layer: &MoeLayer,
    tokens: usize,
    bucket: usize,
) -> Result<Box<dyn Strategy + 'context>> {
    let (name, width) = match name.split_once(':') {
        Some((name @ ("graph-binned-matmul" | "graph-dense-conv"), width)) => {
            (name, Some(width.parse()?))
        }
        _ => (name, None),
    };
    Ok(match name {
        "graph-dense-all" => Box::new(DenseAll::new(context, precision, layer, tokens)?),
        IDEAL => Box::new(Ideal::new(context, precision, layer, tokens)?),
        "graph-dense-conv" => {
            let hidden = width.unwrap_or(layer.hidden);
            Box::new(DenseConv::new(context, precision, layer, tokens, hidden)?)
        }
        "graph-gather-matmul" => Box::new(GatherMatmul::new(context, precision, layer, tokens)?),
        "graph-binned-matmul" => {
            let bin = width.unwrap_or_else(|| default_bin(tokens, layer.k, layer.experts));
            Box::new(BinnedMatmul::new(context, precision, layer, tokens, bin)?)
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The most bins any split of `tokens * k` rows over the experts can use.
    fn most_bins(tokens: usize, k: usize, experts: usize, bin: usize) -> usize {
        let rows = tokens * k;
        let mut most = vec![None; rows + 1];
        most[0] = Some(0);
        for _ in 0..experts {
            most = (0..=rows)
                .map(|total| {
                    (0..=tokens.min(total))
                        .filter_map(|load| Some(most[total - load]? + load.div_ceil(bin)))
                        .max()
                })
                .collect();
        }
        most[rows].expect("k is at most the number of experts")
    }

    #[test]
    fn the_bin_bound_holds_every_routing() {
        for (tokens, k, experts) in [(1, 8, 64), (5, 2, 3), (12, 2, 6), (9, 3, 4), (16, 4, 16)] {
            for bin in 1..=tokens {
                let (most, bound) = (
                    most_bins(tokens, k, experts, bin),
                    bin_bound(tokens, k, experts, bin),
                );
                assert!(
                    most <= bound,
                    "{tokens} {k} {experts} {bin}: {most} > {bound}"
                );
            }
        }
        // One token: a bin per selected expert, which is the gather-matmul graph.
        assert_eq!((default_bin(1, 8, 64), bin_bound(1, 8, 64, 1)), (1, 8));
    }
}
