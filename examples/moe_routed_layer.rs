//! Routed mixture-of-experts layer on topK: execution strategies, correctness and traffic.
//!
//! Runs one MoE feed-forward block (router -> topK -> selected experts -> weighted output)
//! several ways against a scalar reference and reports, per strategy: whether the expert
//! ids and the output are correct, how many experts actually ran, what crossed the host
//! boundary, how many mid-layer synchronization points there were, and the step time.
//!
//! ```text
//! cargo run --release --example moe_routed_layer -- --json target/moe.json
//! cargo run --release --example moe_routed_layer --features onnx-runtime -- --backend onnx
//! cargo run --release --example moe_routed_layer --features coreml-runtime -- --backend coreml --accelerated
//! cargo test --example moe_routed_layer
//! ```
//!
//! topK is the draft operation of <https://github.com/webmachinelearning/webnn/pull/987>.
//! Step times on a CPU backend order the strategies; they are not device measurements.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use rustnn::backend_selection::Backend;
use rustnn::mlcontext::{MLContext, MLContextOptions, MLPowerPreference};
use rustnn::mlcontextoptions::BackendStatistics;
use serde::Serialize;
use serde_json::{Value, json};

#[path = "moe_routed_layer/graphs.rs"]
mod graphs;
#[path = "moe_routed_layer/kernels.rs"]
mod kernels;
#[path = "moe_routed_layer/model.rs"]
mod model;

use graphs::{DenseAll, GatherMatmul, GraphCounters, Meter, SplitGrouped, Strategy};
use kernels::KernelCounters;
use model::{Fixture, FixtureKind, FixtureShape, MoeLayer, RouterNorm, Routing, max_abs_error};

/// Relative tolerance against the largest reference magnitude: strategies sum in different
/// orders, backends use different matmul kernels.
const TOLERANCE: f32 = 2e-4;

#[derive(Parser, Debug, Clone)]
#[command(about = "Routed MoE layer strategies on WebNN topK")]
struct Args {
    /// Runtime: auto, burn-cpu, onnx, coreml, litert or trtx (must be compiled in).
    #[arg(long, default_value = "auto")]
    backend: String,
    /// WebNN `accelerated` hint for automatic selection and device choice.
    #[arg(long)]
    accelerated: bool,
    /// Tokens of the prefill scenarios; decode always uses one token.
    #[arg(long, default_value_t = 128)]
    tokens: usize,
    #[arg(long, default_value_t = 64)]
    dim: usize,
    #[arg(long, default_value_t = 128)]
    hidden: usize,
    #[arg(long, default_value_t = 8)]
    experts: usize,
    #[arg(long, default_value_t = 2)]
    k: usize,
    /// softmax-over-topk, softmax-then-topk or softmax-then-topk-renormalized.
    #[arg(long, default_value = "softmax-over-topk")]
    norm: String,
    /// Bucket slots per expert of the split strategy, as a multiple of the balanced load
    /// `tokens * k / experts`.
    #[arg(long, default_value_t = 1.5)]
    bucket_slack: f64,
    /// Packed scratch rows of the grouped kernel; 0 uses the balanced bucket total.
    #[arg(long, default_value_t = 0)]
    scratch_rows: usize,
    #[arg(long, default_value_t = 3)]
    warmup: usize,
    #[arg(long, default_value_t = 20)]
    iterations: usize,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Comma separated subset of scenarios: decode, prefill, prefill-skew, prefill-random, ties.
    #[arg(long)]
    scenarios: Option<String>,
    /// Comma separated subset of strategies by name.
    #[arg(long)]
    strategies: Option<String>,
    /// Write the JSON report here as well as printing the table.
    #[arg(long)]
    json: Option<PathBuf>,
}

#[derive(Serialize, Debug, Clone)]
struct Timing {
    iterations: usize,
    mean_us: f64,
    min_us: f64,
    p50_us: f64,
    p95_us: f64,
}

fn timing(mut samples: Vec<f64>) -> Timing {
    samples.sort_by(f64::total_cmp);
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
    Timing {
        iterations: samples.len(),
        mean_us: samples.iter().sum::<f64>() / samples.len() as f64,
        min_us: samples[0],
        p50_us: at(0.5),
        p95_us: at(0.95),
    }
}

#[derive(Serialize, Debug, Clone)]
struct StrategyReport {
    name: String,
    /// `kernel` (host stand-in for a device kernel) or `graph` (WebNN through MLContext).
    kind: &'static str,
    /// Selection is a valid top-k of the router scores and the output matches the reference
    /// evaluated with this strategy's own routing.
    correct: bool,
    /// Expert ids equal the reference ids element for element.
    ids_match_reference: bool,
    selection_valid: bool,
    max_abs_error: f32,
    weight_max_abs_error: f32,
    error_scale: f32,
    /// Experts that ran: distinct routed experts for kernels, graph-evaluated for graphs.
    experts_executed: usize,
    expert_rows_computed: usize,
    expert_rows_needed: usize,
    /// Host-boundary traffic of one step.
    meter: Meter,
    counters: Value,
    timing: Timing,
    /// Backend-reported I/O counter deltas for one step, when the backend reports any.
    #[serde(skip_serializing_if = "Option::is_none")]
    backend_statistics_per_step: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<String>,
}

#[derive(Serialize, Debug, Clone)]
struct ScenarioReport {
    name: String,
    fixture: &'static str,
    tokens: usize,
    dim: usize,
    hidden: usize,
    experts: usize,
    k: usize,
    router_norm: &'static str,
    /// Gap between the k-th and (k+1)-th router score; 0 means implementation-defined ties.
    selection_margin: Option<f32>,
    /// Whether exact expert-id equality with the reference is required for this fixture.
    ids_must_match: bool,
    distinct_experts_routed: usize,
    largest_expert_load: usize,
    expert_weight_bytes: usize,
    strategies: Vec<StrategyReport>,
}

struct Scenario {
    name: &'static str,
    kind: FixtureKind,
    tokens: usize,
}

fn coreml_statistics(
    context: &MLContext,
) -> Option<rustnn::mlcontextoptions::CoremlTensorStatistics> {
    match context.rustnn_backend_statistics()? {
        BackendStatistics::Coreml(statistics) => Some(statistics),
        _ => None,
    }
}

fn statistics_delta(
    before: Option<rustnn::mlcontextoptions::CoremlTensorStatistics>,
    after: Option<rustnn::mlcontextoptions::CoremlTensorStatistics>,
    steps: u64,
) -> Option<Value> {
    let (b, a) = (before?, after?);
    let per = |after: u64, before: u64| (after - before) as f64 / steps as f64;
    Some(json!({
        "backend": "coreml",
        "last_compute_units": a.last_compute_units,
        "native_allocations": per(a.native_allocations, b.native_allocations),
        "host_read_bytes": per(a.host_read_bytes, b.host_read_bytes),
        "host_write_bytes": per(a.host_write_bytes, b.host_write_bytes),
        "native_input_bindings": per(a.native_input_bindings, b.native_input_bindings),
        "input_copy_bytes": per(a.input_copy_bytes, b.input_copy_bytes),
        "output_backings_requested": per(a.output_backings_requested, b.output_backings_requested),
        "output_backings_accepted": per(a.output_backings_accepted, b.output_backings_accepted),
        "output_copy_bytes": per(a.output_copy_bytes, b.output_copy_bytes),
        "proven_copy_outputs": per(a.proven_copy_outputs, b.proven_copy_outputs),
    }))
}

/// Result of checking one strategy output against the reference.
struct Verdict {
    selection_valid: bool,
    ids_match_reference: bool,
    max_abs_error: f32,
    weight_max_abs_error: f32,
    error_scale: f32,
    correct: bool,
    failure: Option<String>,
}

/// NaN counts as exceeding every limit.
fn exceeds(value: f32, limit: f32) -> bool {
    value.is_nan() || value > limit
}

fn verify(
    fixture: &Fixture,
    reference_routing: &Routing,
    ids_must_match: bool,
    routing: &Routing,
    y: &[f32],
) -> Verdict {
    let layer = &fixture.layer;
    let selection = layer.validate_selection(&fixture.x, &routing.ids);
    let ids_match_reference = routing.ids == reference_routing.ids;
    let mut failure = selection.as_ref().err().map(|e| format!("{e:#}"));
    let (mut max_abs, mut weight_error, mut scale) = (f32::NAN, f32::NAN, f32::NAN);
    if selection.is_ok() {
        // Judge the output against the reference evaluated with the strategy's own ids, so
        // a different but valid tie order is not reported as a numeric error.
        let logits = layer.logits(&fixture.x);
        let expected_weights = layer.weights_for(&logits, &routing.ids);
        weight_error = max_abs_error(&routing.weights, &expected_weights).0;
        let expected = layer.reference(
            &fixture.x,
            &Routing {
                k: layer.k,
                ids: routing.ids.clone(),
                weights: expected_weights,
            },
        );
        (max_abs, scale) = max_abs_error(y, &expected);
        if exceeds(weight_error, TOLERANCE) {
            failure = Some(format!("routing weights differ by {weight_error}"));
        } else if exceeds(max_abs, TOLERANCE * scale.max(1.0)) {
            failure = Some(format!("output differs by {max_abs} at scale {scale}"));
        } else if ids_must_match && !ids_match_reference {
            failure = Some("expert ids differ from the reference on an unambiguous fixture".into());
        }
    }
    Verdict {
        selection_valid: selection.is_ok(),
        ids_match_reference,
        max_abs_error: max_abs,
        weight_max_abs_error: weight_error,
        error_scale: scale,
        correct: failure.is_none(),
        failure,
    }
}

fn measure<T>(args: &Args, mut step: impl FnMut() -> Result<T>) -> Result<(T, Timing)> {
    for _ in 0..args.warmup {
        step()?;
    }
    let mut samples = Vec::with_capacity(args.iterations);
    let mut last = None;
    for _ in 0..args.iterations.max(1) {
        let start = Instant::now();
        last = Some(step()?);
        samples.push(start.elapsed().as_secs_f64() * 1e6);
    }
    Ok((last.expect("at least one iteration"), timing(samples)))
}

fn kernel_report(
    args: &Args,
    name: &str,
    fixture: &Fixture,
    reference_routing: &Routing,
    ids_must_match: bool,
    kernel: impl Fn(&MoeLayer, &[f32], &Routing) -> (Vec<f32>, KernelCounters),
) -> Result<StrategyReport> {
    let layer = &fixture.layer;
    // The router runs on the host here: the kernel under test starts from the k ids.
    let ((routing, y, counters), timing) = measure(args, || {
        let routing = layer.route(&fixture.x);
        let (y, counters) = kernel(layer, &fixture.x, &routing);
        Ok((routing, y, counters))
    })?;
    let verdict = verify(fixture, reference_routing, ids_must_match, &routing, &y);
    Ok(StrategyReport {
        name: name.to_string(),
        kind: "kernel",
        correct: verdict.correct,
        ids_match_reference: verdict.ids_match_reference,
        selection_valid: verdict.selection_valid,
        max_abs_error: verdict.max_abs_error,
        weight_max_abs_error: verdict.weight_max_abs_error,
        error_scale: verdict.error_scale,
        experts_executed: counters.experts_executed,
        expert_rows_computed: counters.rows_processed,
        expert_rows_needed: routing.ids.len(),
        meter: Meter::default(),
        counters: serde_json::to_value(&counters)?,
        timing,
        backend_statistics_per_step: None,
        failure: verdict.failure,
    })
}

fn graph_report(
    args: &Args,
    context: &mut MLContext,
    strategy: &mut dyn Strategy,
    fixture: &Fixture,
    reference_routing: &Routing,
    ids_must_match: bool,
) -> Result<StrategyReport> {
    for _ in 0..args.warmup {
        strategy.step(context, &fixture.x, &mut Meter::default())?;
    }
    let iterations = args.iterations.max(1);
    let before = coreml_statistics(context);
    let mut samples = Vec::with_capacity(iterations);
    let mut meter = Meter::default();
    let mut y = Vec::new();
    for _ in 0..iterations {
        meter = Meter::default();
        let start = Instant::now();
        y = strategy.step(context, &fixture.x, &mut meter)?;
        samples.push(start.elapsed().as_secs_f64() * 1e6);
    }
    let after = coreml_statistics(context);
    let routing = strategy.routing(context)?;
    let counters: GraphCounters = strategy.counters();
    let verdict = verify(fixture, reference_routing, ids_must_match, &routing, &y);
    Ok(StrategyReport {
        name: strategy.name().to_string(),
        kind: "graph",
        correct: verdict.correct,
        ids_match_reference: verdict.ids_match_reference,
        selection_valid: verdict.selection_valid,
        max_abs_error: verdict.max_abs_error,
        weight_max_abs_error: verdict.weight_max_abs_error,
        error_scale: verdict.error_scale,
        experts_executed: counters.experts_evaluated,
        expert_rows_computed: counters.expert_rows_computed,
        expert_rows_needed: counters.expert_rows_needed,
        meter,
        counters: serde_json::to_value(&counters)?,
        timing: timing(samples),
        backend_statistics_per_step: statistics_delta(before, after, iterations as u64),
        failure: verdict.failure,
    })
}

fn failed(name: &str, kind: &'static str, error: &anyhow::Error) -> StrategyReport {
    StrategyReport {
        name: name.to_string(),
        kind,
        correct: false,
        ids_match_reference: false,
        selection_valid: false,
        max_abs_error: f32::NAN,
        weight_max_abs_error: f32::NAN,
        error_scale: f32::NAN,
        experts_executed: 0,
        expert_rows_computed: 0,
        expert_rows_needed: 0,
        meter: Meter::default(),
        counters: Value::Null,
        timing: timing(vec![f64::NAN]),
        backend_statistics_per_step: None,
        failure: Some(format!("{error:#}")),
    }
}

fn balanced_bucket(args: &Args, tokens: usize) -> usize {
    let balanced = (tokens * args.k) as f64 / args.experts as f64;
    ((balanced * args.bucket_slack).ceil() as usize).max(1)
}

fn run_scenario(
    args: &Args,
    context: &mut MLContext,
    scenario: &Scenario,
) -> Result<ScenarioReport> {
    let shape = FixtureShape {
        tokens: scenario.tokens,
        dim: args.dim,
        hidden: args.hidden,
        experts: args.experts,
        k: args.k,
    };
    let norm = RouterNorm::parse(&args.norm)?;
    let fixture = Fixture::new(scenario.kind, shape, norm, args.seed)?;
    let layer = &fixture.layer;
    let reference_routing = layer.route(&fixture.x);
    let margin = layer.selection_margin(&fixture.x);
    // Exact id comparison needs a margin no accumulation-order difference can cross.
    let ids_must_match = match scenario.kind {
        FixtureKind::Ties => false,
        FixtureKind::Random => margin.is_none_or(|m| m > 1e-3),
        FixtureKind::Unambiguous | FixtureKind::Skew => true,
    };
    let wanted = |name: &str| {
        args.strategies
            .as_ref()
            .is_none_or(|list| list.split(',').any(|s| s.trim() == name))
    };
    let bucket = balanced_bucket(args, scenario.tokens);
    let scratch_rows = if args.scratch_rows == 0 {
        bucket * args.experts
    } else {
        args.scratch_rows
    };

    let mut strategies = Vec::new();
    if wanted("kernel-decode-direct") {
        strategies.push(kernel_report(
            args,
            "kernel-decode-direct",
            &fixture,
            &reference_routing,
            ids_must_match,
            kernels::decode_direct,
        )?);
    }
    if wanted("kernel-prefill-grouped") {
        strategies.push(kernel_report(
            args,
            "kernel-prefill-grouped",
            &fixture,
            &reference_routing,
            ids_must_match,
            |layer, x, routing| kernels::prefill_grouped(layer, x, routing, scratch_rows),
        )?);
    }
    type Build<'a, 'c> = Box<dyn FnOnce(&mut MLContext<'c>) -> Result<Box<dyn Strategy + 'c>> + 'a>;
    let tokens = scenario.tokens;
    let builds: Vec<(&str, Build)> = vec![
        (
            "graph-dense-all",
            Box::new(|context| Ok(Box::new(DenseAll::new(context, layer, tokens)?))),
        ),
        (
            "graph-gather-matmul",
            Box::new(|context| Ok(Box::new(GatherMatmul::new(context, layer, tokens)?))),
        ),
        (
            "graph-split-grouped",
            Box::new(|context| Ok(Box::new(SplitGrouped::new(context, layer, tokens, bucket)?))),
        ),
    ];
    for (name, build) in builds {
        if !wanted(name) {
            continue;
        }
        // A backend that cannot build or run one strategy is itself a result worth keeping.
        let report = build(context).and_then(|mut strategy| {
            graph_report(
                args,
                context,
                strategy.as_mut(),
                &fixture,
                &reference_routing,
                ids_must_match,
            )
        });
        strategies.push(report.unwrap_or_else(|error| failed(name, "graph", &error)));
    }

    Ok(ScenarioReport {
        name: scenario.name.to_string(),
        fixture: scenario.kind.name(),
        tokens: scenario.tokens,
        dim: args.dim,
        hidden: args.hidden,
        experts: args.experts,
        k: args.k,
        router_norm: norm.name(),
        selection_margin: margin,
        ids_must_match,
        distinct_experts_routed: reference_routing.distinct_experts(args.experts),
        largest_expert_load: reference_routing
            .counts(args.experts)
            .into_iter()
            .max()
            .unwrap_or(0),
        expert_weight_bytes: layer.expert_weight_bytes(),
        strategies,
    })
}

fn parse_backend(name: &str) -> Result<Option<Backend>> {
    Ok(Some(match name {
        "auto" => return Ok(None),
        "burn-cpu" => Backend::BurnCpu,
        "onnx" => Backend::Onnx,
        "coreml" => Backend::Coreml,
        "litert" => Backend::Litert,
        "trtx" => Backend::Trtx,
        other => bail!("unknown backend {other}"),
    }))
}

fn run(args: &Args) -> Result<Value> {
    ensure!(args.k <= args.experts, "k must not exceed experts");
    let mut options = MLContextOptions::new(MLPowerPreference::Default, args.accelerated);
    if let Some(backend) = parse_backend(&args.backend)? {
        options = options.with_rustnn_backend_hint(backend);
    }
    let mut context = MLContext::create(&options).context("creating the MLContext")?;
    let scenarios = [
        Scenario {
            name: "decode",
            kind: FixtureKind::Unambiguous,
            tokens: 1,
        },
        Scenario {
            name: "prefill",
            kind: FixtureKind::Unambiguous,
            tokens: args.tokens,
        },
        Scenario {
            name: "prefill-skew",
            kind: FixtureKind::Skew,
            tokens: args.tokens,
        },
        Scenario {
            name: "prefill-random",
            kind: FixtureKind::Random,
            tokens: args.tokens,
        },
        Scenario {
            name: "ties",
            kind: FixtureKind::Ties,
            tokens: args.tokens.min(16),
        },
    ];
    let mut reports = Vec::new();
    for scenario in &scenarios {
        let selected = args
            .scenarios
            .as_ref()
            .is_none_or(|list| list.split(',').any(|s| s.trim() == scenario.name));
        if selected {
            reports.push(run_scenario(args, &mut context, scenario)?);
        }
    }
    Ok(json!({
        "schema": 1,
        "example": "moe_routed_layer",
        "backend": format!("{:?}", context.rustnn_backend()),
        "device": format!("{:?}", context.rustnn_device()),
        "device_type": format!("{:?}", context.rustnn_device_type()),
        "accelerated_hint": args.accelerated,
        "target": format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        "debug_build": cfg!(debug_assertions),
        "tolerance": TOLERANCE,
        "warmup": args.warmup,
        "scenarios": reports,
    }))
}

fn print_table(report: &Value) {
    println!(
        "backend {} ({}), target {}{}",
        report["backend"].as_str().unwrap_or("?"),
        report["device_type"].as_str().unwrap_or("?"),
        report["target"].as_str().unwrap_or("?"),
        if report["debug_build"] == json!(true) {
            " [debug build: times are not meaningful]"
        } else {
            ""
        }
    );
    for scenario in report["scenarios"].as_array().into_iter().flatten() {
        println!(
            "\n{} [{}]: tokens={} experts={} k={} dim={} hidden={} margin={} routed experts={} largest load={}",
            scenario["name"].as_str().unwrap_or("?"),
            scenario["fixture"].as_str().unwrap_or("?"),
            scenario["tokens"],
            scenario["experts"],
            scenario["k"],
            scenario["dim"],
            scenario["hidden"],
            scenario["selection_margin"],
            scenario["distinct_experts_routed"],
            scenario["largest_expert_load"],
        );
        println!(
            "  {:<24} {:>4} {:>4} {:>9} {:>7} {:>11} {:>6} {:>5} {:>10} {:>10} {:>11}",
            "strategy",
            "ok",
            "ids",
            "max err",
            "experts",
            "rows",
            "passes",
            "sync",
            "route rd",
            "route wr",
            "p50 us"
        );
        for s in scenario["strategies"].as_array().into_iter().flatten() {
            let passes = s["counters"]["passes"].as_u64().unwrap_or(0);
            println!(
                "  {:<24} {:>4} {:>4} {:>9.2e} {:>7} {:>11} {:>6} {:>5} {:>10} {:>10} {:>11.1}",
                s["name"].as_str().unwrap_or("?"),
                if s["correct"] == json!(true) {
                    "yes"
                } else {
                    "NO"
                },
                if s["ids_match_reference"] == json!(true) {
                    "="
                } else {
                    "!="
                },
                s["max_abs_error"].as_f64().unwrap_or(f64::NAN),
                s["experts_executed"].to_string(),
                format!("{}/{}", s["expert_rows_computed"], s["expert_rows_needed"]),
                passes,
                s["meter"]["sync_points"].to_string(),
                s["meter"]["routing_read_bytes"].to_string(),
                s["meter"]["routing_write_bytes"].to_string(),
                s["timing"]["p50_us"].as_f64().unwrap_or(f64::NAN),
            );
            if let Some(failure) = s["failure"].as_str() {
                println!("      {failure}");
            }
        }
    }
}

fn all_correct(report: &Value) -> bool {
    report["scenarios"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|scenario| scenario["strategies"].as_array().into_iter().flatten())
        .all(|strategy| strategy["correct"] == json!(true))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let report = run(&args)?;
    print_table(&report);
    if let Some(path) = &args.json {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("writing {}", path.display()))?;
        println!("\nreport written to {}", path.display());
    }
    ensure!(all_correct(&report), "at least one strategy is incorrect");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_args(norm: &str) -> Args {
        Args::parse_from([
            "moe_routed_layer",
            "--backend",
            "burn-cpu",
            "--tokens",
            "24",
            "--dim",
            "12",
            "--hidden",
            "10",
            "--experts",
            "6",
            "--k",
            "2",
            "--warmup",
            "0",
            "--iterations",
            "1",
            "--norm",
            norm,
        ])
    }

    fn strategy<'a>(report: &'a Value, scenario: &str, name: &str) -> &'a Value {
        report["scenarios"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == scenario)
            .unwrap_or_else(|| panic!("scenario {scenario}"))["strategies"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == name)
            .unwrap_or_else(|| panic!("strategy {name}"))
    }

    #[test]
    #[cfg(feature = "burn-cpu-runtime")]
    fn every_strategy_is_correct_for_every_router_normalization() {
        for norm in [
            "softmax-over-topk",
            "softmax-then-topk",
            "softmax-then-topk-renormalized",
        ] {
            let report = run(&small_args(norm)).unwrap();
            for scenario in report["scenarios"].as_array().unwrap() {
                assert_eq!(scenario["strategies"].as_array().unwrap().len(), 5);
                for s in scenario["strategies"].as_array().unwrap() {
                    assert_eq!(
                        s["correct"],
                        json!(true),
                        "{norm} {} {}: {}",
                        scenario["name"],
                        s["name"],
                        s["failure"]
                    );
                    // Unambiguous fixtures must reproduce the reference expert ids exactly.
                    if scenario["ids_must_match"] == json!(true) {
                        assert_eq!(s["ids_match_reference"], json!(true));
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(feature = "burn-cpu-runtime")]
    fn meters_separate_resident_routing_from_the_split_at_top_k() {
        let report = run(&small_args("softmax-over-topk")).unwrap();
        for name in ["graph-dense-all", "graph-gather-matmul"] {
            let s = strategy(&report, "prefill", name);
            assert_eq!(s["meter"]["sync_points"], 0, "{name}");
            assert_eq!(s["meter"]["routing_read_bytes"], 0, "{name}");
            assert_eq!(s["meter"]["routing_write_bytes"], 0, "{name}");
            assert_eq!(s["meter"]["dispatches"], 1, "{name}");
        }
        let split = strategy(&report, "prefill", "graph-split-grouped");
        assert_eq!(split["meter"]["sync_points"], 1);
        // ids (int32) and weights (float32) for 24 tokens * k 2.
        assert_eq!(split["meter"]["routing_read_bytes"], 24 * 2 * 8);
        assert_eq!(split["counters"]["passes"], 1);
        assert_eq!(split["meter"]["dispatches"], 2);

        let dense = strategy(&report, "prefill", "graph-dense-all");
        assert_eq!(dense["experts_executed"], 6);
        assert_eq!(dense["expert_rows_computed"], 6 * 24);
        let gather = strategy(&report, "prefill", "graph-gather-matmul");
        assert_eq!(gather["expert_rows_computed"], 24 * 2);
        assert_eq!(
            gather["counters"]["weight_bytes_materialized_if_copied"],
            24 * 2 * 3 * 12 * 10 * 4
        );
    }

    #[test]
    #[cfg(feature = "burn-cpu-runtime")]
    fn skew_overflows_static_buckets_into_passes_but_stays_correct() {
        let report = run(&small_args("softmax-over-topk")).unwrap();
        let split = strategy(&report, "prefill-skew", "graph-split-grouped");
        // bucket = ceil(24 * 2 / 6 * 1.5) = 12 slots; each routed expert has 24 tokens.
        assert_eq!(split["counters"]["passes"], 2);
        assert_eq!(split["meter"]["dispatches"], 3);
        assert_eq!(split["correct"], json!(true));
        // Two passes over all six buckets: 144 rows for 48 needed, the dense-all cost.
        assert_eq!(split["expert_rows_computed"], 2 * 6 * 12);
        let grouped = strategy(&report, "prefill-skew", "kernel-prefill-grouped");
        assert_eq!(grouped["experts_executed"], 2);
        assert_eq!(grouped["counters"]["passes"], 1);
        assert_eq!(grouped["correct"], json!(true));
        let decode = strategy(&report, "decode", "kernel-decode-direct");
        assert_eq!(decode["experts_executed"], 2);
        assert_eq!(decode["counters"]["rows_packed"], 0);
    }

    #[test]
    fn timing_percentiles_use_sorted_samples() {
        let t = timing(vec![5.0, 1.0, 3.0, 2.0, 4.0]);
        assert_eq!(
            (t.min_us, t.p50_us, t.p95_us, t.mean_us),
            (1.0, 3.0, 5.0, 3.0)
        );
    }
}
