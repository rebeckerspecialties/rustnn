//! Routed expert kernels: what a device kernel does once it holds the k expert ids.
//!
//! These run on the host and stand in for a device kernel: they define the access pattern
//! (which weight blocks are read, what is packed, how much scratch is needed) and give exact
//! counters for it. Two strategies with different costs:
//!
//! * [`decode_direct`]: for a few tokens, index the selected weight blocks in place. No sort,
//!   no packing, no scratch.
//! * [`prefill_grouped`]: for many tokens, count assignments per expert, prefix-sum the
//!   counts, pack token rows by expert, run one grouped matrix multiply per expert and
//!   combine by token and routing weight. Scratch is bounded; when the assignments do not
//!   fit, they are processed in several passes, never dropped or rerouted.

use super::model::{MoeLayer, Routing};

/// What a kernel run touched.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct KernelCounters {
    /// Experts with at least one assignment: the experts that actually ran.
    pub experts_executed: usize,
    /// Expert evaluations issued: one per (token, selection) for the direct kernel, one per
    /// contiguous expert group per pass for the grouped kernel.
    pub expert_invocations: usize,
    /// Token rows pushed through an expert (always tokens * k).
    pub rows_processed: usize,
    /// Distinct expert weight bytes read.
    pub weight_bytes_read: usize,
    /// Bytes of expert weights copied or materialized before use (always 0 here: the
    /// kernels index weight blocks in place).
    pub weight_bytes_copied: usize,
    /// Token rows copied into packed scratch.
    pub rows_packed: usize,
    /// Peak scratch bytes (packed input, hidden activations, packed output, sort tables).
    pub scratch_bytes: usize,
    /// Passes over the scratch space; more than one means the scratch bound was exceeded.
    pub passes: usize,
}

/// Single-token (or few-token) path: each selection indexes its weight blocks directly.
pub fn decode_direct(layer: &MoeLayer, x: &[f32], routing: &Routing) -> (Vec<f32>, KernelCounters) {
    let (dim, hidden, k) = (layer.dim, layer.hidden, layer.k);
    let tokens = x.len() / dim;
    let mut y = vec![0.0f32; tokens * dim];
    let mut gated = vec![0.0f32; hidden];
    let mut raised = vec![0.0f32; hidden];
    for t in 0..tokens {
        let token = &x[t * dim..(t + 1) * dim];
        for j in 0..k {
            let expert = routing.ids[t * k + j] as usize;
            let weight = routing.weights[t * k + j];
            let gate = &layer.gate[expert * dim * hidden..(expert + 1) * dim * hidden];
            let up = &layer.up[expert * dim * hidden..(expert + 1) * dim * hidden];
            let down = &layer.down[expert * hidden * dim..(expert + 1) * hidden * dim];
            gated.fill(0.0);
            raised.fill(0.0);
            for (d, &v) in token.iter().enumerate() {
                let (gate_row, up_row) =
                    (&gate[d * hidden..][..hidden], &up[d * hidden..][..hidden]);
                for h in 0..hidden {
                    gated[h] += v * gate_row[h];
                    raised[h] += v * up_row[h];
                }
            }
            let out = &mut y[t * dim..(t + 1) * dim];
            for h in 0..hidden {
                // The routing weight is folded into the activation: no per-expert output row.
                let activation = weight * layer.form.activation.apply(gated[h], raised[h]);
                let down_row = &down[h * dim..][..dim];
                for d in 0..dim {
                    out[d] += activation * down_row[d];
                }
            }
        }
    }
    layer.add_shared(x, &mut y);
    let distinct = routing.distinct_experts(layer.experts);
    let counters = KernelCounters {
        experts_executed: distinct,
        expert_invocations: tokens * k,
        rows_processed: tokens * k,
        weight_bytes_read: distinct * layer.expert_weight_bytes(),
        weight_bytes_copied: 0,
        rows_packed: 0,
        scratch_bytes: 2 * hidden * size_of::<f32>(),
        passes: 1,
    };
    (y, counters)
}

/// Assignments sorted by expert with a counting sort: `counts`, exclusive prefix sums and the
/// assignment order. Assignment `a` is `(token a / k, selection a % k)`.
pub struct ExpertOrder {
    pub counts: Vec<u32>,
    /// `offsets[e]..offsets[e + 1]` is the slice of `order` owned by expert `e`.
    pub offsets: Vec<u32>,
    pub order: Vec<u32>,
}

pub fn expert_order(routing: &Routing, experts: usize) -> ExpertOrder {
    let mut counts = vec![0u32; experts];
    for &id in &routing.ids {
        counts[id as usize] += 1;
    }
    let mut offsets = vec![0u32; experts + 1];
    for e in 0..experts {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let mut cursor = offsets[..experts].to_vec();
    let mut order = vec![0u32; routing.ids.len()];
    for (assignment, &id) in routing.ids.iter().enumerate() {
        let slot = &mut cursor[id as usize];
        order[*slot as usize] = assignment as u32;
        *slot += 1;
    }
    ExpertOrder {
        counts,
        offsets,
        order,
    }
}

/// Many-token path with at most `scratch_rows` packed rows of scratch.
///
/// A scratch bound below `tokens * k` is not an error: the sorted assignments are consumed
/// in windows of `scratch_rows`, so every token still gets exactly its selected experts with
/// its routing weights. The all-tokens-pick-one-expert case therefore only costs passes.
pub fn prefill_grouped(
    layer: &MoeLayer,
    x: &[f32],
    routing: &Routing,
    scratch_rows: usize,
) -> (Vec<f32>, KernelCounters) {
    assert!(scratch_rows >= 1, "scratch must hold at least one row");
    let (dim, hidden, k) = (layer.dim, layer.hidden, layer.k);
    let tokens = x.len() / dim;
    let assignments = tokens * k;
    let rows = scratch_rows.min(assignments);
    let sorted = expert_order(routing, layer.experts);

    let mut packed = vec![0.0f32; rows * dim];
    let mut gated = vec![0.0f32; rows * hidden];
    let mut raised = vec![0.0f32; rows * hidden];
    let mut produced = vec![0.0f32; rows * dim];
    let mut y = vec![0.0f32; tokens * dim];
    let mut counters = KernelCounters {
        experts_executed: sorted.counts.iter().filter(|&&c| c > 0).count(),
        rows_processed: assignments,
        scratch_bytes: (packed.len() + gated.len() + raised.len() + produced.len())
            * size_of::<f32>()
            + (sorted.counts.len() + sorted.offsets.len() + sorted.order.len()) * size_of::<u32>(),
        ..Default::default()
    };
    counters.weight_bytes_read = counters.experts_executed * layer.expert_weight_bytes();

    let mut window_start = 0;
    while window_start < assignments {
        let window_end = (window_start + rows).min(assignments);
        counters.passes += 1;
        // Pack: one contiguous row per assignment, already grouped by expert.
        for (row, &assignment) in sorted.order[window_start..window_end].iter().enumerate() {
            let token = assignment as usize / k;
            packed[row * dim..(row + 1) * dim].copy_from_slice(&x[token * dim..(token + 1) * dim]);
        }
        counters.rows_packed += window_end - window_start;
        // One grouped multiply per expert segment inside the window.
        for expert in 0..layer.experts {
            let begin = (sorted.offsets[expert] as usize).max(window_start);
            let end = (sorted.offsets[expert + 1] as usize).min(window_end);
            if begin >= end {
                continue;
            }
            counters.expert_invocations += 1;
            let (first, count) = (begin - window_start, end - begin);
            grouped_expert(
                layer,
                expert,
                &packed[first * dim..(first + count) * dim],
                &mut gated[first * hidden..(first + count) * hidden],
                &mut raised[first * hidden..(first + count) * hidden],
                &mut produced[first * dim..(first + count) * dim],
            );
        }
        // Combine by token and routing weight.
        for (row, &assignment) in sorted.order[window_start..window_end].iter().enumerate() {
            let token = assignment as usize / k;
            let weight = routing.weights[assignment as usize];
            let out = &mut y[token * dim..(token + 1) * dim];
            for (o, &p) in out.iter_mut().zip(&produced[row * dim..(row + 1) * dim]) {
                *o += weight * p;
            }
        }
        window_start = window_end;
    }
    layer.add_shared(x, &mut y);
    (y, counters)
}

/// `rows [n, dim]` through one expert as two matrix-matrix products.
fn grouped_expert(
    layer: &MoeLayer,
    expert: usize,
    rows: &[f32],
    gated: &mut [f32],
    raised: &mut [f32],
    produced: &mut [f32],
) {
    let (dim, hidden) = (layer.dim, layer.hidden);
    let gate = &layer.gate[expert * dim * hidden..(expert + 1) * dim * hidden];
    let up = &layer.up[expert * dim * hidden..(expert + 1) * dim * hidden];
    let down = &layer.down[expert * hidden * dim..(expert + 1) * hidden * dim];
    gated.fill(0.0);
    raised.fill(0.0);
    produced.fill(0.0);
    for (n, row) in rows.chunks(dim).enumerate() {
        let (g, r) = (
            &mut gated[n * hidden..][..hidden],
            &mut raised[n * hidden..][..hidden],
        );
        for (d, &v) in row.iter().enumerate() {
            let (gate_row, up_row) = (&gate[d * hidden..][..hidden], &up[d * hidden..][..hidden]);
            for h in 0..hidden {
                g[h] += v * gate_row[h];
                r[h] += v * up_row[h];
            }
        }
        let out = &mut produced[n * dim..][..dim];
        for h in 0..hidden {
            let activation = layer.form.activation.apply(g[h], r[h]);
            let down_row = &down[h * dim..][..dim];
            for d in 0..dim {
                out[d] += activation * down_row[d];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::model::{Fixture, FixtureKind, FixtureShape, RouterNorm, max_abs_error};
    use super::*;

    const SHAPE: FixtureShape = FixtureShape {
        tokens: 33,
        dim: 16,
        hidden: 24,
        experts: 8,
        k: 2,
    };

    fn fixture(kind: FixtureKind, shape: FixtureShape) -> (Fixture, Routing, Vec<f32>) {
        let f = Fixture::new(kind, shape, RouterNorm::SoftmaxOverTopK, 11).unwrap();
        let routing = f.layer.route(&f.x);
        let reference = f.layer.reference(&f.x, &routing);
        (f, routing, reference)
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        let (error, scale) = max_abs_error(actual, expected);
        assert!(
            error <= 1e-5 * scale.max(1.0),
            "error {error} at scale {scale}"
        );
    }

    #[test]
    fn counting_sort_groups_every_assignment_once() {
        let (f, routing, _) = fixture(FixtureKind::Unambiguous, SHAPE);
        let sorted = expert_order(&routing, f.layer.experts);
        assert_eq!(sorted.offsets[f.layer.experts] as usize, routing.ids.len());
        let mut seen = vec![false; routing.ids.len()];
        for e in 0..f.layer.experts {
            for &a in &sorted.order[sorted.offsets[e] as usize..sorted.offsets[e + 1] as usize] {
                assert_eq!(routing.ids[a as usize] as usize, e);
                assert!(!std::mem::replace(&mut seen[a as usize], true));
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn decode_direct_matches_the_reference_for_one_token() {
        let (f, routing, reference) = fixture(
            FixtureKind::Unambiguous,
            FixtureShape { tokens: 1, ..SHAPE },
        );
        let (y, counters) = decode_direct(&f.layer, &f.x, &routing);
        assert_close(&y, &reference);
        assert_eq!(counters.experts_executed, 2);
        assert_eq!(counters.expert_invocations, 2);
        assert_eq!(
            counters.weight_bytes_read,
            2 * f.layer.expert_weight_bytes()
        );
        assert_eq!(counters.rows_packed, 0);
    }

    #[test]
    fn prefill_grouped_matches_the_reference_in_one_pass_with_full_scratch() {
        for kind in [
            FixtureKind::Unambiguous,
            FixtureKind::Random,
            FixtureKind::Ties,
        ] {
            let (f, routing, reference) = fixture(kind, SHAPE);
            let (y, counters) = prefill_grouped(&f.layer, &f.x, &routing, SHAPE.tokens * SHAPE.k);
            assert_close(&y, &reference);
            assert_eq!(counters.passes, 1, "{kind:?}");
            assert_eq!(counters.rows_packed, SHAPE.tokens * SHAPE.k);
            // One grouped multiply per executed expert, not per token.
            assert_eq!(counters.expert_invocations, counters.experts_executed);
        }
    }

    #[test]
    fn every_token_choosing_the_same_experts_runs_only_those_experts() {
        let (f, routing, reference) = fixture(FixtureKind::Skew, SHAPE);
        let (y, counters) = prefill_grouped(&f.layer, &f.x, &routing, SHAPE.tokens * SHAPE.k);
        assert_close(&y, &reference);
        assert_eq!(counters.experts_executed, SHAPE.k);
        assert_eq!(counters.expert_invocations, SHAPE.k);
        assert_eq!(
            counters.weight_bytes_read,
            SHAPE.k * f.layer.expert_weight_bytes()
        );
    }

    #[test]
    fn scratch_overflow_preserves_routing_semantics() {
        // A balanced budget (tokens * k / experts rows) is far too small when every token
        // picks the same experts. The result must still be exact for every scratch size.
        for kind in [FixtureKind::Skew, FixtureKind::Unambiguous] {
            let (f, routing, reference) = fixture(kind, SHAPE);
            let assignments = SHAPE.tokens * SHAPE.k;
            for scratch_rows in [1, 3, assignments / SHAPE.experts, assignments - 1] {
                let (y, counters) = prefill_grouped(&f.layer, &f.x, &routing, scratch_rows);
                assert_close(&y, &reference);
                assert_eq!(counters.passes, assignments.div_ceil(scratch_rows));
                assert_eq!(counters.rows_packed, assignments);
                assert_eq!(counters.rows_processed, assignments);
                let row_bytes = (2 * SHAPE.dim + 2 * SHAPE.hidden) * size_of::<f32>();
                let tables = (2 * SHAPE.experts + 1 + assignments) * size_of::<u32>();
                assert_eq!(counters.scratch_bytes, scratch_rows * row_bytes + tables);
            }
        }
    }

    #[test]
    fn both_kernels_agree_on_any_valid_tie_order() {
        let (f, mut routing, _) = fixture(FixtureKind::Ties, SHAPE);
        // Flip every token to the other valid tie order and recompute its weights.
        let logits = f.layer.logits(&f.x);
        for t in 0..SHAPE.tokens {
            let row = &logits[t * SHAPE.experts..(t + 1) * SHAPE.experts];
            let last = &mut routing.ids[t * SHAPE.k + SHAPE.k - 1];
            let other = (0..SHAPE.experts)
                .find(|&e| e as i32 != *last && row[e] == row[*last as usize])
                .unwrap();
            *last = other as i32;
        }
        f.layer.validate_selection(&f.x, &routing.ids, 0.0).unwrap();
        routing.weights = f.layer.weights_for(&logits, &routing.ids);
        let reference = f.layer.reference(&f.x, &routing);
        assert_close(&decode_direct(&f.layer, &f.x, &routing).0, &reference);
        assert_close(&prefill_grouped(&f.layer, &f.x, &routing, 7).0, &reference);
    }
}
