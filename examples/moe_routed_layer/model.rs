//! Routed expert layer definition, deterministic fixtures and the scalar reference.
//!
//! The layer is the feed-forward block of a mixture-of-experts transformer:
//!
//! ```text
//! logits  = x @ router                       [tokens, experts]
//! values, ids = topK(logits, k)              [tokens, k] each
//! weights = normalize(values)                [tokens, k]
//! y[t]    = sum_j weights[t, j] * expert(ids[t, j], x[t])
//! expert(e, v) = (silu(v @ gate[e]) * (v @ up[e])) @ down[e]
//! ```
//!
//! [`RouterNorm`] and [`Form`] describe where a model differs from that.
//!
//! The reference evaluates exactly that, one token and one selected expert at a time.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context, Result, bail, ensure};
use safetensors::{Dtype, SafeTensors};

use super::device::FileMap;

/// How routing weights are derived from router scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterNorm {
    /// `softmax` over the k selected logits (Mixtral style).
    SoftmaxOverTopK,
    /// `softmax` over all experts, then select; the k probabilities are used as they are.
    SoftmaxThenTopK,
    /// As [`Self::SoftmaxThenTopK`], then divided by their sum (`norm_topk_prob`).
    SoftmaxThenTopKRenormalized,
    /// A `sigmoid` per expert, then select, then divided by their sum. [`Form::selection_bias`]
    /// is added to the scores that `topK` compares, not to those that become weights.
    SigmoidThenTopKRenormalized,
}

impl RouterNorm {
    pub fn name(self) -> &'static str {
        match self {
            Self::SoftmaxOverTopK => "softmax-over-topk",
            Self::SoftmaxThenTopK => "softmax-then-topk",
            Self::SoftmaxThenTopKRenormalized => "softmax-then-topk-renormalized",
            Self::SigmoidThenTopKRenormalized => "sigmoid-then-topk-renormalized",
        }
    }

    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "softmax-over-topk" => Self::SoftmaxOverTopK,
            "softmax-then-topk" => Self::SoftmaxThenTopK,
            "softmax-then-topk-renormalized" => Self::SoftmaxThenTopKRenormalized,
            "sigmoid-then-topk-renormalized" => Self::SigmoidThenTopKRenormalized,
            other => anyhow::bail!("unknown router normalization {other}"),
        })
    }
}

/// What an expert computes from `g = v @ gate` and `u = v @ up`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Activation {
    /// `silu(g) * u`.
    #[default]
    Silu,
    /// `gate * tanh(g / gate) * sigmoid(g) * up * tanh(u / up)`: `silu(g) * u` with both factors
    /// bounded.
    SituGlu { gate: f32, up: f32 },
}

impl Activation {
    pub fn apply(self, g: f32, u: f32) -> f32 {
        match self {
            Self::Silu => silu(g) * u,
            Self::SituGlu { gate, up } => {
                gate * (g / gate).tanh() / (1.0 + (-g).exp()) * (up * (u / up).tanh())
            }
        }
    }
}

/// An expert that every token uses beside the routed ones.
#[derive(Clone, Debug)]
pub struct SharedExpert {
    /// A layer of one expert; its router is not used.
    pub expert: Rc<MoeLayer>,
    /// `[dim]`: the output counts `sigmoid(x @ gate)` times. Once where this is empty.
    pub gate: Vec<f32>,
}

/// The parts of a layer that not every model has.
#[derive(Clone, Debug, Default)]
pub struct Form {
    pub activation: Activation,
    /// `[experts]` or empty, for [`RouterNorm::SigmoidThenTopKRenormalized`].
    pub selection_bias: Vec<f32>,
    pub shared: Option<SharedExpert>,
}

/// One of the three matrices of every expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Gate,
    Up,
    Down,
}

impl Part {
    /// `[inputs, outputs]` of one expert's matrix.
    pub fn shape(self, layer: &MoeLayer) -> [usize; 2] {
        match self {
            Self::Gate | Self::Up => [layer.dim, layer.hidden],
            Self::Down => [layer.hidden, layer.dim],
        }
    }
}

/// Expert weights as `scale * int8` in a mapped file, so that a phone holds neither their float32
/// values nor a second copy of the bytes. Every matrix is stored by output: `[experts, outputs,
/// inputs]` with a scale per output.
#[derive(Debug)]
pub struct StoredExperts {
    file: Rc<FileMap>,
    /// Position of the bytes and the scales, in the order of [`Part`].
    parts: [(Range<usize>, Vec<f32>); 3],
}

impl StoredExperts {
    /// The rows of `count` experts from `first`, with the scale of each row.
    pub fn rows(
        &self,
        layer: &MoeLayer,
        part: Part,
        first: usize,
        count: usize,
    ) -> (&[i8], &[f32]) {
        let [inputs, outputs] = part.shape(layer);
        let (bytes, scales) = &self.parts[part as usize];
        let block = inputs * outputs;
        let bytes = &self.file.bytes()[bytes.clone()][first * block..][..count * block];
        // SAFETY: `i8` has the size, the alignment and the valid values of `u8`.
        let rows = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) };
        (rows, &scales[first * outputs..][..count * outputs])
    }
}

/// Weights of one routed expert layer, row-major.
#[derive(Clone, Debug)]
pub struct MoeLayer {
    pub dim: usize,
    pub hidden: usize,
    pub experts: usize,
    pub k: usize,
    pub norm: RouterNorm,
    pub form: Form,
    /// `[dim, experts]`.
    pub router: Vec<f32>,
    /// `[experts, dim, hidden]`.
    pub gate: Vec<f32>,
    /// `[experts, dim, hidden]`.
    pub up: Vec<f32>,
    /// `[experts, hidden, dim]`.
    pub down: Vec<f32>,
    /// The weights of a layer read from a file. `gate`, `up` and `down` are then empty until
    /// [`Self::load_floats`].
    pub stored: Option<Rc<StoredExperts>>,
}

/// Routing decision for a batch of tokens, `[tokens, k]` each.
#[derive(Clone, Debug, PartialEq)]
pub struct Routing {
    pub k: usize,
    pub ids: Vec<i32>,
    pub weights: Vec<f32>,
}

impl Routing {
    /// Number of assignments per expert.
    pub fn counts(&self, experts: usize) -> Vec<usize> {
        let mut counts = vec![0; experts];
        for &id in &self.ids {
            counts[id as usize] += 1;
        }
        counts
    }

    /// Experts with at least one assignment.
    pub fn distinct_experts(&self, experts: usize) -> usize {
        self.counts(experts).iter().filter(|&&c| c > 0).count()
    }
}

/// SplitMix64: a small deterministic generator, so fixtures need no dependency or seed file.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1, 1)`.
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    pub fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }

    pub fn fill(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.unit() * scale).collect()
    }
}

/// Which routing pattern a fixture produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixtureKind {
    /// Every token has well separated logits: expert ids compare exactly across backends.
    Unambiguous,
    /// The k-th and (k+1)-th score of every token are equal: selection is
    /// implementation-defined, so only routing-consistent results can be compared.
    Ties,
    /// Every token selects the same k experts: the worst case for grouped scratch space.
    Skew,
    /// A dense random router: no designed margin, the measured margin is reported.
    Random,
    /// A layer of a published model with an input that the model computed.
    Model,
}

impl FixtureKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Unambiguous => "unambiguous",
            Self::Ties => "ties",
            Self::Skew => "skew",
            Self::Random => "random",
            Self::Model => "model",
        }
    }
}

/// A layer plus an input batch `[tokens, dim]`.
#[derive(Clone, Debug)]
pub struct Fixture {
    pub kind: FixtureKind,
    pub layer: MoeLayer,
    pub x: Vec<f32>,
    /// What another implementation computed for `x`, with the same rounded weights.
    pub expected: Option<Expected>,
}

/// Results that came with a layer file.
#[derive(Clone, Debug)]
pub struct Expected {
    pub routing: Routing,
    /// `[tokens, dim]`.
    pub y: Vec<f32>,
    /// The output before the weights were rounded to 8 bits.
    pub y_unrounded: Vec<f32>,
}

/// Shape parameters of a fixture.
#[derive(Clone, Copy, Debug)]
pub struct FixtureShape {
    pub tokens: usize,
    pub dim: usize,
    pub hidden: usize,
    pub experts: usize,
    pub k: usize,
}

impl Fixture {
    /// Builds a deterministic fixture.
    ///
    /// Designed kinds route through an identity router: the first `experts` features of a
    /// token are its logits exactly (`1.0 * score + 0.0 * rest`), so the intended routing does
    /// not depend on floating-point accumulation order in any backend's matmul.
    pub fn new(
        kind: FixtureKind,
        shape: FixtureShape,
        norm: RouterNorm,
        seed: u64,
    ) -> Result<Self> {
        let FixtureShape {
            tokens,
            dim,
            hidden,
            experts,
            k,
        } = shape;
        ensure!(k >= 1 && k <= experts, "k must be in [1, experts]");
        ensure!(tokens >= 1 && dim >= 1 && hidden >= 1, "empty shape");
        let designed = kind != FixtureKind::Random;
        ensure!(
            !designed || dim >= experts,
            "designed fixtures need dim >= experts for the identity router"
        );
        ensure!(
            kind != FixtureKind::Ties || k < experts,
            "the ties fixture needs k < experts"
        );
        let mut rng = Rng::new(seed);
        let weight_scale = 1.0 / (dim as f32).sqrt();
        let router = if designed {
            let mut router = vec![0.0; dim * experts];
            for e in 0..experts {
                router[e * experts + e] = 1.0;
            }
            router
        } else {
            rng.fill(dim * experts, weight_scale * 4.0)
        };
        let gate = rng.fill(experts * dim * hidden, weight_scale);
        let up = rng.fill(experts * dim * hidden, weight_scale);
        let down = rng.fill(experts * hidden * dim, 1.0 / (hidden as f32).sqrt());
        let mut x = rng.fill(tokens * dim, 1.0);
        if designed {
            // Scores are multiples of 0.75 (exact in float32), descending by rank.
            let score = |rank: usize| (experts - rank) as f32 * 0.75;
            let skew_order: Vec<usize> = shuffled(experts, &mut rng);
            for t in 0..tokens {
                let order = match kind {
                    FixtureKind::Skew => skew_order.clone(),
                    _ => shuffled(experts, &mut rng),
                };
                for (rank, &expert) in order.iter().enumerate() {
                    // Ties: rank k shares the score of rank k - 1, across the selection edge.
                    let rank = if kind == FixtureKind::Ties && rank == k {
                        k - 1
                    } else {
                        rank
                    };
                    x[t * dim + expert] = score(rank);
                }
            }
        }
        Ok(Self {
            kind,
            layer: MoeLayer {
                dim,
                hidden,
                experts,
                k,
                norm,
                router,
                gate,
                up,
                down,
                stored: None,
                form: Form::default(),
            },
            x,
            expected: None,
        })
    }

    /// Reads a layer file of `scripts/moe_layer_from_checkpoint.py`: the router, the expert
    /// weights as 8-bit rows, an input and the results another implementation computed for it.
    pub fn open(path: &Path) -> Result<Self> {
        let file = Rc::new(FileMap::open(path)?);
        let (header, metadata) = SafeTensors::read_metadata(file.bytes())?;
        let values: &HashMap<String, String> =
            metadata.metadata().as_ref().context("no metadata")?;
        let text = |key: &str| values.get(key).with_context(|| format!("metadata {key}"));
        let number = |key: &str| -> Result<usize> { Ok(text(key)?.parse()?) };
        let (experts, k, dim, hidden) = (
            number("experts")?,
            number("k")?,
            number("dim")?,
            number("hidden")?,
        );
        ensure!(k >= 1 && k <= experts, "k must be in [1, experts]");
        // Offsets in the header count from its end.
        let data = 8 + header;
        let find = |name: &str, dtype: Dtype, shape: &[usize]| -> Result<Range<usize>> {
            let info = metadata
                .info(name)
                .with_context(|| format!("tensor {name}"))?;
            if info.dtype != dtype || info.shape != shape {
                bail!("{name}: {:?} {:?}", info.dtype, info.shape);
            }
            let (from, to) = info.data_offsets;
            Ok(data + from..data + to)
        };
        let words = |name: &str, dtype, shape: &[usize]| -> Result<Vec<[u8; 4]>> {
            let bytes = &file.bytes()[find(name, dtype, shape)?];
            Ok(bytes
                .chunks_exact(4)
                .map(|b| [b[0], b[1], b[2], b[3]])
                .collect())
        };
        let floats = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let words = words(name, Dtype::F32, shape)?;
            Ok(words.into_iter().map(f32::from_le_bytes).collect())
        };
        let tokens = metadata.info("x").context("tensor x")?.shape[0];
        let stored = |prefix: &str, experts: usize, hidden: usize| -> Result<_> {
            let part = |name: &str, outputs: usize, inputs: usize| -> Result<_> {
                let name = format!("{prefix}{name}");
                Ok((
                    find(&name, Dtype::I8, &[experts, outputs, inputs])?,
                    floats(&format!("{name}.row_scale"), &[experts, outputs])?,
                ))
            };
            Ok(Some(Rc::new(StoredExperts {
                file: file.clone(),
                parts: [
                    part("gate", hidden, dim)?,
                    part("up", hidden, dim)?,
                    part("down", dim, hidden)?,
                ],
            })))
        };
        let activation = match values.get("activation").map(String::as_str) {
            None | Some("silu") => Activation::Silu,
            Some("situ-glu") => Activation::SituGlu {
                gate: text("situ_gate")?.parse()?,
                up: text("situ_up")?.parse()?,
            },
            Some(other) => bail!("unknown activation {other}"),
        };
        // Tensors that a layer may lack are read as empty.
        let optional = |name: &str, shape: &[usize]| match metadata.info(name) {
            Some(_) => floats(name, shape),
            None => Ok(Vec::new()),
        };
        let router = floats("router", &[dim, experts])?;
        let x = floats("x", &[tokens, dim])?;
        let ids = words("ids", Dtype::I32, &[tokens, k])?;
        let expected = Expected {
            routing: Routing {
                k,
                ids: ids.into_iter().map(i32::from_le_bytes).collect(),
                weights: floats("weights", &[tokens, k])?,
            },
            y: floats("y", &[tokens, dim])?,
            y_unrounded: floats("y_unrounded", &[tokens, dim])?,
        };
        let norm = RouterNorm::parse(text("norm")?)?;
        let selection_bias = optional("selection_bias", &[experts])?;
        ensure!(
            selection_bias.is_empty() || norm == RouterNorm::SigmoidThenTopKRenormalized,
            "a selection bias needs the sigmoid router"
        );
        let shared = match values.get("shared_hidden") {
            None => None,
            Some(hidden) => {
                let hidden = hidden.parse()?;
                let expert = MoeLayer {
                    dim,
                    hidden,
                    experts: 1,
                    k: 1,
                    norm,
                    form: Form {
                        activation,
                        ..Form::default()
                    },
                    router: Vec::new(),
                    gate: Vec::new(),
                    up: Vec::new(),
                    down: Vec::new(),
                    stored: stored("shared.", 1, hidden)?,
                };
                Some(SharedExpert {
                    expert: Rc::new(expert),
                    gate: optional("shared.router", &[dim])?,
                })
            }
        };
        Ok(Self {
            kind: FixtureKind::Model,
            layer: MoeLayer {
                dim,
                hidden,
                experts,
                k,
                norm,
                router,
                gate: Vec::new(),
                up: Vec::new(),
                down: Vec::new(),
                stored: stored("", experts, hidden)?,
                form: Form {
                    activation,
                    selection_bias,
                    shared,
                },
            },
            x,
            expected: Some(expected),
        })
    }

    /// The first `tokens` rows of the input and of the results that came with it.
    pub fn first(&self, tokens: usize) -> Result<Self> {
        let (dim, k) = (self.layer.dim, self.layer.k);
        ensure!(
            tokens * dim <= self.x.len(),
            "the layer file has {} tokens",
            self.x.len() / dim
        );
        Ok(Self {
            kind: self.kind,
            layer: self.layer.clone(),
            x: self.x[..tokens * dim].to_vec(),
            expected: self.expected.as_ref().map(|all| Expected {
                routing: Routing {
                    k,
                    ids: all.routing.ids[..tokens * k].to_vec(),
                    weights: all.routing.weights[..tokens * k].to_vec(),
                },
                y: all.y[..tokens * dim].to_vec(),
                y_unrounded: all.y_unrounded[..tokens * dim].to_vec(),
            }),
        })
    }
}

fn shuffled(len: usize, rng: &mut Rng) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    for i in (1..len).rev() {
        order.swap(i, rng.below(i + 1));
    }
    order
}

pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn softmax_in_place(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in values.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in values.iter_mut() {
        *v /= sum;
    }
}

impl MoeLayer {
    /// Router logits `[tokens, experts]`.
    pub fn logits(&self, x: &[f32]) -> Vec<f32> {
        let tokens = x.len() / self.dim;
        let mut logits = vec![0.0; tokens * self.experts];
        for t in 0..tokens {
            for d in 0..self.dim {
                let v = x[t * self.dim + d];
                for e in 0..self.experts {
                    logits[t * self.experts + e] += v * self.router[d * self.experts + e];
                }
            }
        }
        logits
    }

    /// Reference routing: largest score first, equal scores by ascending expert id.
    pub fn route(&self, x: &[f32]) -> Routing {
        let logits = self.logits(x);
        let scores = self.scores(&logits);
        let tokens = x.len() / self.dim;
        let mut ids = Vec::with_capacity(tokens * self.k);
        for t in 0..tokens {
            let row = &scores[t * self.experts..(t + 1) * self.experts];
            let mut order: Vec<usize> = (0..self.experts).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            ids.extend(order[..self.k].iter().map(|&e| e as i32));
        }
        let weights = self.weights_for(&logits, &ids);
        Routing {
            k: self.k,
            ids,
            weights,
        }
    }

    /// What the selection compares: the logits, or what ranks differently from them.
    fn scores(&self, logits: &[f32]) -> Vec<f32> {
        let mut scores = logits.to_vec();
        if self.norm == RouterNorm::SigmoidThenTopKRenormalized {
            scores.iter_mut().for_each(|v| *v = sigmoid(*v));
            for row in scores.chunks_mut(self.experts) {
                for (score, bias) in row.iter_mut().zip(&self.form.selection_bias) {
                    *score += bias;
                }
            }
        }
        scores
    }

    /// Routing weights for a given selection, following [`RouterNorm`].
    pub fn weights_for(&self, logits: &[f32], ids: &[i32]) -> Vec<f32> {
        let tokens = logits.len() / self.experts;
        let mut weights = Vec::with_capacity(ids.len());
        for t in 0..tokens {
            let row = &logits[t * self.experts..(t + 1) * self.experts];
            let selected = &ids[t * self.k..(t + 1) * self.k];
            match self.norm {
                RouterNorm::SoftmaxOverTopK => {
                    let mut values: Vec<f32> = selected.iter().map(|&e| row[e as usize]).collect();
                    softmax_in_place(&mut values);
                    weights.extend(values);
                }
                RouterNorm::SoftmaxThenTopK | RouterNorm::SoftmaxThenTopKRenormalized => {
                    let mut probabilities = row.to_vec();
                    softmax_in_place(&mut probabilities);
                    let mut values: Vec<f32> = selected
                        .iter()
                        .map(|&e| probabilities[e as usize])
                        .collect();
                    if self.norm == RouterNorm::SoftmaxThenTopKRenormalized {
                        let sum: f32 = values.iter().sum();
                        values.iter_mut().for_each(|v| *v /= sum);
                    }
                    weights.extend(values);
                }
                RouterNorm::SigmoidThenTopKRenormalized => {
                    let values = selected.iter().map(|&e| sigmoid(row[e as usize]));
                    let sum: f32 = values.clone().sum();
                    weights.extend(values.map(|v| v / sum));
                }
            }
        }
        weights
    }

    /// Smallest gap between the k-th and (k+1)-th score over all tokens: the margin by which
    /// the selection is unambiguous. `None` when `k == experts`.
    pub fn selection_margin(&self, x: &[f32]) -> Option<f32> {
        if self.k == self.experts {
            return None;
        }
        let scores = self.scores(&self.logits(x));
        scores
            .chunks(self.experts)
            .map(|row| {
                let mut sorted = row.to_vec();
                sorted.sort_by(|a, b| b.total_cmp(a));
                sorted[self.k - 1] - sorted[self.k]
            })
            .min_by(f32::total_cmp)
    }

    /// Float32 values of one matrix of `count` experts from `first`, `[count, inputs, outputs]`.
    pub fn floats(&self, part: Part, first: usize, count: usize) -> Cow<'_, [f32]> {
        let [inputs, outputs] = part.shape(self);
        let values = match part {
            Part::Gate => &self.gate,
            Part::Up => &self.up,
            Part::Down => &self.down,
        };
        let block = inputs * outputs;
        match &self.stored {
            Some(stored) if values.is_empty() => {
                let (rows, scales) = stored.rows(self, part, first, count);
                let mut values = vec![0.0; count * block];
                for (at, (row, scale)) in rows.chunks_exact(inputs).zip(scales).enumerate() {
                    let (expert, output) = (at / outputs, at % outputs);
                    for (input, &value) in row.iter().enumerate() {
                        values[expert * block + input * outputs + output] =
                            f32::from(value) * scale;
                    }
                }
                Cow::Owned(values)
            }
            _ => Cow::Borrowed(&values[first * block..][..count * block]),
        }
    }

    /// Fills `gate`, `up` and `down` of a layer read from a file.
    pub fn load_floats(&mut self) {
        let [gate, up, down] = [Part::Gate, Part::Up, Part::Down]
            .map(|p| self.floats(p, 0, self.experts).into_owned());
        (self.gate, self.up, self.down) = (gate, up, down);
    }

    /// One expert applied to one token; `out` is overwritten.
    pub fn expert(&self, expert: usize, token: &[f32], out: &mut [f32]) {
        let (dim, hidden) = (self.dim, self.hidden);
        let [gate, up, down] =
            [Part::Gate, Part::Up, Part::Down].map(|p| self.floats(p, expert, 1));
        let mut gated = vec![0.0f32; hidden];
        let mut raised = vec![0.0f32; hidden];
        for (d, &v) in token.iter().enumerate() {
            for h in 0..hidden {
                gated[h] += v * gate[d * hidden + h];
                raised[h] += v * up[d * hidden + h];
            }
        }
        out.fill(0.0);
        for h in 0..hidden {
            let activation = self.form.activation.apply(gated[h], raised[h]);
            for d in 0..dim {
                out[d] += activation * down[h * dim + d];
            }
        }
    }

    /// The known-correct result for a given routing: token by token, selection by selection.
    pub fn reference(&self, x: &[f32], routing: &Routing) -> Vec<f32> {
        let tokens = x.len() / self.dim;
        let mut y = vec![0.0; tokens * self.dim];
        let mut out = vec![0.0; self.dim];
        for t in 0..tokens {
            let token = &x[t * self.dim..(t + 1) * self.dim];
            for j in 0..self.k {
                let expert = routing.ids[t * self.k + j] as usize;
                let weight = routing.weights[t * self.k + j];
                self.expert(expert, token, &mut out);
                for d in 0..self.dim {
                    y[t * self.dim + d] += weight * out[d];
                }
            }
        }
        self.add_shared(x, &mut y);
        y
    }

    /// Adds the output of the shared expert, if the layer has one.
    pub fn add_shared(&self, x: &[f32], y: &mut [f32]) {
        let Some(SharedExpert { expert, gate }) = &self.form.shared else {
            return;
        };
        let mut out = vec![0.0; self.dim];
        for (token, y) in x.chunks_exact(self.dim).zip(y.chunks_exact_mut(self.dim)) {
            expert.expert(0, token, &mut out);
            let share = if gate.is_empty() {
                1.0
            } else {
                sigmoid(token.iter().zip(gate).map(|(v, g)| v * g).sum())
            };
            for (y, out) in y.iter_mut().zip(&out) {
                *y += share * out;
            }
        }
    }

    /// Checks that `ids` is a valid top-k selection of the router scores: no repeated expert
    /// per token and no unselected expert scoring above a selected one. Holds for every
    /// implementation-defined tie order. Scores less than `slack` apart count as equal, for
    /// a router evaluated in a narrower type.
    pub fn validate_selection(&self, x: &[f32], ids: &[i32], slack: f32) -> Result<()> {
        let scores = self.scores(&self.logits(x));
        for (t, (row, selected)) in scores
            .chunks(self.experts)
            .zip(ids.chunks(self.k))
            .enumerate()
        {
            let mut chosen = vec![false; self.experts];
            for &id in selected {
                ensure!(
                    (0..self.experts as i32).contains(&id),
                    "token {t}: expert id {id} out of range"
                );
                ensure!(
                    !chosen[id as usize],
                    "token {t}: expert {id} selected twice"
                );
                chosen[id as usize] = true;
            }
            let weakest = selected
                .iter()
                .map(|&id| row[id as usize])
                .fold(f32::INFINITY, f32::min);
            for (e, &score) in row.iter().enumerate() {
                ensure!(
                    chosen[e] || score <= weakest + slack,
                    "token {t}: unselected expert {e} ({score}) beats a selected one ({weakest})"
                );
            }
        }
        Ok(())
    }

    /// Bytes of all three weight blocks of one expert.
    pub fn expert_weight_bytes(&self) -> usize {
        3 * self.dim * self.hidden * size_of::<f32>()
    }
}

/// Largest absolute difference and the scale it is judged against.
pub fn max_abs_error(actual: &[f32], expected: &[f32]) -> (f32, f32) {
    let mut error = 0.0f32;
    let mut scale = 0.0f32;
    for (a, e) in actual.iter().zip(expected) {
        error = error.max((a - e).abs());
        scale = scale.max(e.abs());
    }
    (error, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: FixtureShape = FixtureShape {
        tokens: 6,
        dim: 12,
        hidden: 5,
        experts: 8,
        k: 2,
    };

    #[test]
    fn unambiguous_fixture_has_exact_designed_margin() {
        let f = Fixture::new(
            FixtureKind::Unambiguous,
            SHAPE,
            RouterNorm::SoftmaxOverTopK,
            7,
        )
        .unwrap();
        assert_eq!(f.layer.selection_margin(&f.x), Some(0.75));
        let routing = f.layer.route(&f.x);
        f.layer.validate_selection(&f.x, &routing.ids, 0.0).unwrap();
        // Different tokens route differently.
        assert!(routing.distinct_experts(SHAPE.experts) > SHAPE.k);
    }

    #[test]
    fn ties_fixture_ties_exactly_at_the_selection_edge() {
        let f = Fixture::new(FixtureKind::Ties, SHAPE, RouterNorm::SoftmaxOverTopK, 7).unwrap();
        assert_eq!(f.layer.selection_margin(&f.x), Some(0.0));
        // Both tie orders are valid selections; anything else is not.
        let routing = f.layer.route(&f.x);
        f.layer.validate_selection(&f.x, &routing.ids, 0.0).unwrap();
        let logits = f.layer.logits(&f.x);
        let mut swapped = routing.ids.clone();
        let row = &logits[..SHAPE.experts];
        let tied = (0..SHAPE.experts)
            .find(|&e| e as i32 != swapped[1] && row[e] == row[swapped[1] as usize])
            .unwrap();
        swapped[1] = tied as i32;
        f.layer.validate_selection(&f.x, &swapped, 0.0).unwrap();
        let mut wrong = routing.ids.clone();
        wrong[0] = (0..SHAPE.experts as i32)
            .find(|e| row[*e as usize] < row[routing.ids[1] as usize])
            .unwrap();
        assert!(f.layer.validate_selection(&f.x, &wrong, 0.0).is_err());
    }

    #[test]
    fn skew_fixture_routes_every_token_to_the_same_experts() {
        let f = Fixture::new(FixtureKind::Skew, SHAPE, RouterNorm::SoftmaxOverTopK, 7).unwrap();
        let routing = f.layer.route(&f.x);
        assert_eq!(routing.distinct_experts(SHAPE.experts), SHAPE.k);
        assert_eq!(
            routing.counts(SHAPE.experts).iter().max(),
            Some(&SHAPE.tokens)
        );
    }

    #[test]
    fn router_normalizations_differ_only_as_specified() {
        let mut f =
            Fixture::new(FixtureKind::Random, SHAPE, RouterNorm::SoftmaxOverTopK, 3).unwrap();
        let over = f.layer.route(&f.x);
        f.layer.norm = RouterNorm::SoftmaxThenTopKRenormalized;
        let renormalized = f.layer.route(&f.x);
        f.layer.norm = RouterNorm::SoftmaxThenTopK;
        let plain = f.layer.route(&f.x);
        assert_eq!(over.ids, renormalized.ids);
        assert_eq!(over.ids, plain.ids);
        for t in 0..SHAPE.tokens {
            let range = t * SHAPE.k..(t + 1) * SHAPE.k;
            let sum = |w: &[f32]| w[range.clone()].iter().sum::<f32>();
            assert!((sum(&over.weights) - 1.0).abs() < 1e-6);
            assert!((sum(&renormalized.weights) - 1.0).abs() < 1e-6);
            assert!(sum(&plain.weights) < 1.0);
            // Softmax over the selection equals the renormalized global softmax.
            for i in range {
                assert!((over.weights[i] - renormalized.weights[i]).abs() < 1e-6);
            }
        }
    }
}
