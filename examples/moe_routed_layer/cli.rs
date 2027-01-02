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
//! cargo run --release --example moe_routed_layer --features coreml-runtime -- --backend coreml --device gpu
//! cargo test --example moe_routed_layer
//! ```
//!
//! topK is the draft operation of <https://github.com/webmachinelearning/webnn/pull/987>.
//! Step times on a CPU backend order the strategies; they are not device measurements.

use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, ensure};
use clap::Parser;
use rustnn::mlcontext::MLContext;
use rustnn::mlcontextoptions::BackendStatistics;
use serde::Serialize;
use serde_json::{Value, json};

mod device;
mod graphs;
mod kernels;
mod model;

use device::Usage;
use graphs::{GraphCounters, Meter, Precision, Strategy, Target};
use kernels::KernelCounters;
use model::{Fixture, FixtureKind, FixtureShape, MoeLayer, RouterNorm, Routing, max_abs_error};

/// How closely a strategy must follow the float32 reference: strategies sum in different
/// orders, backends use different matmul kernels, and float16 rounds every step.
#[derive(Clone, Copy, Debug, Serialize)]
struct Limits {
    /// Error relative to the largest reference magnitude.
    value: f32,
    /// Router-score rounding that may exchange two experts.
    score: f32,
    /// Smallest selection margin of a random fixture that still requires equal expert ids.
    margin: f32,
}

impl Limits {
    const F32: Self = Self {
        value: 2e-4,
        score: 0.0,
        margin: 1e-3,
    };
    const F16: Self = Self {
        value: 1e-2,
        score: 1e-2,
        margin: 2e-2,
    };

    fn of(precision: Precision) -> Self {
        match precision {
            Precision::F16 | Precision::W8 => Self::F16,
            Precision::F32 => Self::F32,
        }
    }
}

#[derive(Parser, Debug, Clone)]
#[command(about = "Routed MoE layer strategies on WebNN topK")]
struct Args {
    #[command(flatten)]
    target: Target,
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
    /// Run a layer of a published model instead: a file of `scripts/moe_layer_from_checkpoint.py`,
    /// inside the app on a device. It sets the sizes, `k` and the normalization, and its input
    /// replaces the fixtures: `decode` takes its first token and `prefill` the first `--tokens`.
    #[arg(long)]
    layer: Option<PathBuf>,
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
    /// Comma separated subset of strategies by name. `graph-dense-conv` and `graph-ideal` run
    /// only when named.
    #[arg(long)]
    strategies: Option<String>,
    /// Also report where Core ML plans to run each graph. Core ML prepares the graphs again for
    /// it, after the measurement.
    #[arg(long)]
    plan: bool,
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
    /// `kernel` (host stand-in for a device kernel), `graph` (WebNN through MLContext) or
    /// `bound` (a graph with fixed routing, whose output is not checked).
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
    /// Memory of the process before the graphs of this strategy were built, after, and after
    /// the last step, with the processor time and energy of one step.
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    plan: Option<Value>,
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
    /// Agreement with the results in a layer file, relative to their largest magnitude.
    #[serde(skip_serializing_if = "Option::is_none")]
    layer_file: Option<LayerFile>,
    strategies: Vec<StrategyReport>,
}

#[derive(Serialize, Debug, Clone)]
struct LayerFile {
    ids_match: bool,
    weight_error: f32,
    /// Of the scalar reference, which the strategies are held to.
    reference_error: f32,
    /// What rounding the expert weights to 8 bits changes.
    rounding_error: f32,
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

/// Exact id comparison needs a margin no accumulation-order difference can cross.
fn ids_must_match(fixture: &Fixture, limits: Limits) -> bool {
    match fixture.kind {
        FixtureKind::Ties => false,
        FixtureKind::Random | FixtureKind::Model => fixture
            .layer
            .selection_margin(&fixture.x)
            .is_none_or(|margin| margin > limits.margin),
        FixtureKind::Unambiguous | FixtureKind::Skew => true,
    }
}

fn verify(
    fixture: &Fixture,
    reference_routing: &Routing,
    limits: Limits,
    routing: &Routing,
    y: &[f32],
) -> Verdict {
    let layer = &fixture.layer;
    let selection = layer.validate_selection(&fixture.x, &routing.ids, limits.score);
    let ids_must_match = ids_must_match(fixture, limits);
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
        // Outputs of a model can be far below 1, where an absolute limit would hide an error.
        let least = if fixture.kind == FixtureKind::Model {
            f32::MIN_POSITIVE
        } else {
            1.0
        };
        if exceeds(weight_error, limits.value) {
            failure = Some(format!("routing weights differ by {weight_error}"));
        } else if exceeds(max_abs, limits.value * scale.max(least)) {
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
    kernel: impl Fn(&MoeLayer, &[f32], &Routing) -> (Vec<f32>, KernelCounters),
) -> Result<StrategyReport> {
    let layer = &fixture.layer;
    // The router runs on the host here: the kernel under test starts from the k ids.
    let ((routing, y, counters), timing) = measure(args, || {
        let routing = layer.route(&fixture.x);
        let (y, counters) = kernel(layer, &fixture.x, &routing);
        Ok((routing, y, counters))
    })?;
    let verdict = verify(fixture, reference_routing, Limits::F32, &routing, &y);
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
        usage: None,
        plan: None,
        failure: verdict.failure,
    })
}

fn graph_report(
    args: &Args,
    context: &mut MLContext,
    strategy: &mut dyn Strategy,
    fixture: &Fixture,
    reference_routing: &Routing,
    precision: Precision,
    before_build: Usage,
) -> Result<StrategyReport> {
    let built = Usage::now();
    for _ in 0..args.warmup {
        strategy.step(context, &fixture.x, &mut Meter::default())?;
    }
    let warm = Usage::now();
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
    let done = Usage::now();
    let after = coreml_statistics(context);
    let routing = strategy.routing(context)?;
    let counters: GraphCounters = strategy.counters();
    let limits = Limits::of(precision);
    let mut verdict = verify(fixture, reference_routing, limits, &routing, &y);
    let bound = strategy.name() == graphs::IDEAL;
    if bound {
        // Only its routing is that of the layer.
        verdict.correct = verdict.selection_valid;
        verdict.failure = None;
    }
    Ok(StrategyReport {
        name: strategy.name().to_string(),
        kind: if bound { "bound" } else { "graph" },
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
        usage: Some(json!({
            "before_build": before_build,
            "after_build": built,
            "after_run": done,
            "per_step": done.per_step(&warm, iterations),
        })),
        plan: args
            .plan
            .then(|| graphs::plan(&strategy.graphs()))
            .flatten(),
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
        usage: None,
        plan: None,
        failure: Some(format!("{error:#}")),
    }
}

/// Checks the scalar reference against the results in a layer file.
fn compare_with_file(fixture: &Fixture, routing: &Routing) -> Result<Option<LayerFile>> {
    let Some(expected) = &fixture.expected else {
        return Ok(None);
    };
    let relative = |actual: &[f32], expected: &[f32]| {
        let (error, scale) = max_abs_error(actual, expected);
        error / scale
    };
    let report = LayerFile {
        ids_match: routing.ids == expected.routing.ids,
        weight_error: max_abs_error(&routing.weights, &expected.routing.weights).0,
        reference_error: relative(&fixture.layer.reference(&fixture.x, routing), &expected.y),
        rounding_error: relative(&expected.y, &expected.y_unrounded),
    };
    ensure!(
        report.ids_match
            && !exceeds(report.weight_error, Limits::F32.value)
            && !exceeds(report.reference_error, Limits::F32.value),
        "the reference disagrees with the layer file: {report:?}"
    );
    Ok(Some(report))
}

fn run_scenario(
    args: &Args,
    context: &mut MLContext,
    precision: Precision,
    scenario: &Scenario,
    opened: Option<&Fixture>,
) -> Result<ScenarioReport> {
    let fixture = match opened {
        Some(opened) => opened.first(scenario.tokens)?,
        None => {
            let shape = FixtureShape {
                tokens: scenario.tokens,
                dim: args.dim,
                hidden: args.hidden,
                experts: args.experts,
                k: args.k,
            };
            let norm = RouterNorm::parse(&args.norm)?;
            let mut fixture = Fixture::new(scenario.kind, shape, norm, args.seed)?;
            if precision == Precision::W8 {
                // The rounding belongs to the weights: strategies are judged against the same ones.
                fixture.layer = graphs::rounded_to_int8(&fixture.layer);
            }
            fixture
        }
    };
    let layer = &fixture.layer;
    let (experts, k) = (layer.experts, layer.k);
    let reference_routing = layer.route(&fixture.x);
    let margin = layer.selection_margin(&fixture.x);
    let layer_file = compare_with_file(&fixture, &reference_routing)?;
    let wanted = |name: &str| {
        args.strategies
            .as_ref()
            .is_none_or(|list| list.split(',').any(|s| s.trim() == name))
    };
    let bucket = graphs::balanced_bucket(scenario.tokens, k, experts, args.bucket_slack);
    let scratch_rows = if args.scratch_rows == 0 {
        bucket * experts
    } else {
        args.scratch_rows
    };

    let mut strategies = Vec::new();
    // The host kernels read float32 weights, which a stored layer has only for float graphs.
    let has_floats = !layer.gate.is_empty();
    if has_floats && wanted("kernel-decode-direct") {
        strategies.push(kernel_report(
            args,
            "kernel-decode-direct",
            &fixture,
            &reference_routing,
            kernels::decode_direct,
        )?);
    }
    if has_floats && wanted("kernel-prefill-grouped") {
        strategies.push(kernel_report(
            args,
            "kernel-prefill-grouped",
            &fixture,
            &reference_routing,
            |layer, x, routing| kernels::prefill_grouped(layer, x, routing, scratch_rows),
        )?);
    }
    let tokens = scenario.tokens;
    let named = args
        .strategies
        .iter()
        .flat_map(|list| list.split(','))
        .map(str::trim)
        .filter(|name| {
            let base = name.split(':').next().unwrap_or(name);
            base != *name && name.starts_with("graph-") || graphs::NAMED_STRATEGIES.contains(&base)
        });
    let listed = graphs::GRAPH_STRATEGIES
        .into_iter()
        .filter(|name| wanted(name));
    for name in listed.chain(named) {
        // A backend that cannot build or run one strategy is itself a result worth keeping.
        let before = Usage::now();
        let report = graphs::build(name, context, precision, layer, tokens, bucket).and_then(
            |mut strategy| {
                graph_report(
                    args,
                    context,
                    strategy.as_mut(),
                    &fixture,
                    &reference_routing,
                    precision,
                    before,
                )
            },
        );
        let mut report = report.unwrap_or_else(|error| failed(name, "graph", &error));
        report.name = name.to_string();
        strategies.push(report);
    }

    Ok(ScenarioReport {
        name: scenario.name.to_string(),
        fixture: fixture.kind.name(),
        tokens: scenario.tokens,
        dim: layer.dim,
        hidden: layer.hidden,
        experts,
        k,
        router_norm: layer.norm.name(),
        selection_margin: margin,
        ids_must_match: ids_must_match(&fixture, Limits::of(precision)),
        distinct_experts_routed: reference_routing.distinct_experts(experts),
        largest_expert_load: reference_routing
            .counts(experts)
            .into_iter()
            .max()
            .unwrap_or(0),
        expert_weight_bytes: layer.expert_weight_bytes(),
        layer_file,
        strategies,
    })
}

fn run(args: &Args) -> Result<Value> {
    ensure!(args.k <= args.experts, "k must not exceed experts");
    let mut context = args.target.create_context()?;
    let precision = args.target.precision(&context)?;
    let mut opened = args
        .layer
        .as_ref()
        .map(|path| Fixture::open(&device::input_path(path)))
        .transpose()?;
    // Only the kernels need the whole layer as float32. It would count as memory of the graphs.
    let kernels = args
        .strategies
        .as_ref()
        .is_none_or(|list| list.split(',').any(|s| s.trim().starts_with("kernel")));
    if let Some(opened) = &mut opened
        && kernels
        && precision != Precision::W8
    {
        opened.layer.load_floats();
    }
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
        // A layer file brings one input; the other scenarios are routings designed for a fixture.
        let possible = opened.is_none() || matches!(scenario.name, "decode" | "prefill");
        if selected && possible {
            let report = run_scenario(args, &mut context, precision, scenario, opened.as_ref())?;
            reports.push(report);
        }
    }
    Ok(json!({
        "schema": 1,
        "example": "moe_routed_layer",
        "backend": format!("{:?}", context.rustnn_backend()),
        "device": format!("{:?}", context.rustnn_device()),
        "device_type": format!("{:?}", context.rustnn_device_type()),
        "device_hint": args.target.device,
        "route": args.target.route,
        "rewrite": args.target.rewrite,
        "target": format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        "debug_build": cfg!(debug_assertions),
        "precision": precision.name(),
        "limits": Limits::of(precision),
        "warmup": args.warmup,
        "scenarios": reports,
    }))
}

fn print_table(report: &Value) {
    println!(
        "backend {} ({}) in {}, target {}{}",
        report["backend"].as_str().unwrap_or("?"),
        report["device_type"].as_str().unwrap_or("?"),
        report["precision"].as_str().unwrap_or("?"),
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

/// Runs the command line `arguments` (program name first) and reports the result.
pub fn entry(arguments: impl IntoIterator<Item = OsString>) {
    let args = Args::parse_from(arguments);
    let result = run(&args).inspect(print_table);
    device::finish(result, args.json.as_deref(), |report| {
        ensure!(all_correct(report), "at least one strategy is incorrect");
        Ok(())
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use model::{Activation, Form, SharedExpert};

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
                assert_eq!(scenario["strategies"].as_array().unwrap().len(), 6);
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
        for name in [
            "graph-dense-all",
            "graph-gather-matmul",
            "graph-binned-matmul",
        ] {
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
        // The bins hold the same skew in one pass, without a host read.
        let binned = strategy(&report, "prefill-skew", "graph-binned-matmul");
        assert_eq!(binned["counters"]["passes"], 1);
        assert_eq!(binned["meter"]["sync_points"], 0);
        assert_eq!(binned["correct"], json!(true));
        let decode = strategy(&report, "decode", "kernel-decode-direct");
        assert_eq!(decode["experts_executed"], 2);
        assert_eq!(decode["counters"]["rows_packed"], 0);
    }

    #[test]
    #[cfg(feature = "burn-cpu-runtime")]
    fn float16_graphs_halve_the_boundary_traffic_and_stay_within_their_limits() {
        let mut args = small_args("softmax-over-topk");
        let wide = run(&args).unwrap();
        args.target.precision = "f16".to_string();
        let half = run(&args).unwrap();
        assert_eq!(
            (&wide["precision"], &half["precision"]),
            (&json!("f32"), &json!("f16"))
        );
        assert!(all_correct(&half), "{half:#}");
        for name in graphs::GRAPH_STRATEGIES {
            let bytes = |report: &Value, key: &str| {
                strategy(report, "prefill", name)["meter"][key]
                    .as_u64()
                    .unwrap()
            };
            for key in ["boundary_read_bytes", "boundary_write_bytes"] {
                assert_eq!(bytes(&half, key) * 2, bytes(&wide, key), "{name} {key}");
            }
        }
    }

    /// On Core ML, whose float16 matmul rounds while it accumulates; Burn's does not.
    #[test]
    #[cfg(all(feature = "coreml-runtime", target_vendor = "apple"))]
    fn float16_graphs_route_with_float32_scores() {
        let mut args = small_args("softmax-over-topk");
        args.target.backend = "coreml".to_string();
        args.target.precision = "f16".to_string();
        (args.dim, args.hidden, args.experts, args.k) = (1024, 8, 32, 8);
        args.scenarios = Some("prefill-random".to_string());
        args.strategies = Some("graph-dense-all".to_string());
        let report = run(&args).unwrap();
        let s = strategy(&report, "prefill-random", "graph-dense-all");
        // The rounding of the weights to float16, not of the 1024 products behind a score.
        let error = s["weight_max_abs_error"].as_f64().unwrap();
        assert!(error < 1e-3, "{error}");
    }

    #[test]
    #[cfg(feature = "burn-cpu-runtime")]
    fn named_strategies_run_only_on_request() {
        let mut args = small_args("softmax-over-topk");
        args.strategies = Some("graph-dense-conv,graph-ideal".to_string());
        let report = run(&args).unwrap();
        for scenario in report["scenarios"].as_array().unwrap() {
            let strategies = scenario["strategies"].as_array().unwrap();
            let kinds: Vec<_> = strategies.iter().map(|s| &s["kind"]).collect();
            assert_eq!(kinds, [&json!("graph"), &json!("bound")]);
            // The convolutions compute the layer; the bound only routes like it.
            assert_eq!(strategies[0]["correct"], json!(true), "{strategies:?}");
            assert_eq!(strategies[1]["selection_valid"], json!(true));
        }
    }

    /// A random layer whose weights are values of [`graphs::Precision::W8`].
    fn rounded_layer(shape: FixtureShape, norm: RouterNorm, seed: u64) -> (MoeLayer, Vec<f32>) {
        let random = Fixture::new(FixtureKind::Random, shape, norm, seed).unwrap();
        (graphs::rounded_to_int8(&random.layer), random.x)
    }

    /// Writes what `scripts/moe_layer_from_checkpoint.py` writes, for a random layer whose results
    /// come from the scalar reference. `whole` gives it every part that a layer can have.
    fn write_layer_file(path: &std::path::Path, whole: bool, spoil: bool) {
        use safetensors::{Dtype, tensor::TensorView};
        let (tokens, dim, hidden, experts, k) = (6, 12, 10, 6, 2);
        let shape = FixtureShape {
            tokens,
            dim,
            hidden,
            experts,
            k,
        };
        let norm = if whole {
            RouterNorm::SigmoidThenTopKRenormalized
        } else {
            RouterNorm::SoftmaxThenTopK
        };
        let (mut layer, x) = rounded_layer(shape, norm, 5);
        let plain = layer.route(&x);
        let mut metadata = vec![
            ("norm", norm.name().to_string()),
            ("experts", experts.to_string()),
            ("k", k.to_string()),
            ("dim", dim.to_string()),
            ("hidden", hidden.to_string()),
        ];
        let bytes =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut tensors = Vec::new();
        if whole {
            let activation = Activation::SituGlu { gate: 0.5, up: 0.7 };
            let one = FixtureShape {
                hidden: 8,
                experts: 1,
                k: 1,
                ..shape
            };
            let (mut expert, _) = rounded_layer(one, norm, 6);
            expert.form.activation = activation;
            let gate: Vec<f32> = (0..dim).map(|d| 0.3 - 0.1 * d as f32).collect();
            // Large enough to change which experts are selected.
            let selection_bias: Vec<f32> = (0..experts).map(|e| 0.2 * e as f32).collect();
            tensors.push((
                "shared.router".to_string(),
                Dtype::F32,
                vec![dim],
                bytes(&gate),
            ));
            let bias = bytes(&selection_bias);
            tensors.push((
                "selection_bias".to_string(),
                Dtype::F32,
                vec![experts],
                bias,
            ));
            metadata.extend([
                ("activation", "situ-glu".to_string()),
                ("situ_gate", "0.5".to_string()),
                ("situ_up", "0.7".to_string()),
                ("shared_hidden", "8".to_string()),
            ]);
            layer.form = Form {
                activation,
                selection_bias,
                shared: Some(SharedExpert {
                    expert: expert.into(),
                    gate,
                }),
            };
        }
        let routing = layer.route(&x);
        assert_eq!(routing.ids != plain.ids, whole);
        let mut y = layer.reference(&x, &routing);
        if spoil {
            y[3] += 0.01;
        }
        let ids = routing.ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensors.push(("ids".to_string(), Dtype::I32, vec![tokens, k], ids));
        for (name, shape, values) in [
            ("router", vec![dim, experts], &layer.router),
            ("x", vec![tokens, dim], &x),
            ("y", vec![tokens, dim], &y),
            ("y_unrounded", vec![tokens, dim], &y),
            ("weights", vec![tokens, k], &routing.weights),
        ] {
            tensors.push((name.to_string(), Dtype::F32, shape, bytes(values)));
        }
        let shared = layer.form.shared.as_ref().map(|shared| &*shared.expert);
        for (prefix, layer) in [("", Some(&layer)), ("shared.", shared)] {
            let Some(layer) = layer else { continue };
            for (name, part) in [
                ("gate", graphs::Part::Gate),
                ("up", graphs::Part::Up),
                ("down", graphs::Part::Down),
            ] {
                let [inputs, outputs] = part.shape(layer);
                let mut rows = Vec::new();
                for block in layer
                    .floats(part, 0, layer.experts)
                    .chunks_exact(inputs * outputs)
                {
                    for output in 0..outputs {
                        rows.extend(block[output..].iter().step_by(outputs));
                    }
                }
                let count = layer.experts * outputs;
                let (stored, scale) = graphs::quantize(&[count, inputs], &[count, 1], &rows);
                let stored = stored.into_iter().map(|v| v as u8).collect();
                let shape = vec![layer.experts, outputs, inputs];
                let name = format!("{prefix}{name}");
                let scales = vec![layer.experts, outputs];
                tensors.push((
                    format!("{name}.row_scale"),
                    Dtype::F32,
                    scales,
                    bytes(&scale),
                ));
                tensors.push((name, Dtype::I8, shape, stored));
            }
        }
        let views = tensors.iter().map(|(name, dtype, shape, data)| {
            let view = TensorView::new(*dtype, shape.clone(), data).unwrap();
            (name.as_str(), view)
        });
        let metadata = metadata
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect();
        safetensors::serialize_to_file(views, Some(metadata), path).unwrap();
    }

    #[test]
    #[cfg(feature = "burn-cpu-runtime")]
    fn a_layer_file_runs_from_its_8_bit_rows_and_as_floats() {
        let directory = tempfile::tempdir().unwrap();
        for whole in [false, true] {
            let path = directory.path().join(format!("{whole}.safetensors"));
            write_layer_file(&path, whole, false);
            let mut args = small_args("softmax-over-topk");
            args.layer = Some(path);
            args.tokens = 6;
            let graphs = "graph-dense-all,graph-gather-matmul,graph-binned-matmul,\
                          graph-split-grouped,graph-dense-conv,graph-dense-conv:13";
            let kernels = "kernel-decode-direct,kernel-prefill-grouped";
            args.strategies = Some(format!("{graphs},{kernels}"));
            // One slot per expert and pass, so that the split form needs several passes.
            args.bucket_slack = 0.1;
            for (precision, strategies) in [("w8", 6), ("f32", 8)] {
                args.target.precision = precision.to_string();
                let report = run(&args).unwrap();
                assert!(all_correct(&report), "{report:#}");
                let scenarios = report["scenarios"].as_array().unwrap();
                assert_eq!(scenarios.len(), 2);
                for scenario in scenarios {
                    // The file sets the sizes and the normalization, not the arguments.
                    let norm = scenario["router_norm"].as_str().unwrap();
                    assert_eq!(norm.starts_with("sigmoid"), whole);
                    assert_eq!(scenario["layer_file"]["ids_match"], json!(true));
                    let run = scenario["strategies"].as_array().unwrap().len();
                    assert!(run == strategies || run == strategies - 1, "{scenario:#}");
                }
                let split = strategy(&report, "prefill", "graph-split-grouped");
                assert!(split["counters"]["passes"].as_u64() > Some(1), "{split:#}");
            }
        }
    }

    /// The Neural Engine's own SiLU put this layer 1% off on an M4 Max.
    #[test]
    #[cfg(all(
        target_os = "macos",
        feature = "coreml-export",
        feature = "coreml-runtime"
    ))]
    fn experts_are_accurate_on_the_neural_engine() {
        let args = Args::parse_from(
            "moe_routed_layer --backend coreml --device npu --precision w8 --route export --plan \
             --dim 512 --hidden 256 --experts 16 --k 4 --scenarios decode --warmup 0 \
             --iterations 1 --strategies graph-dense-conv"
                .split_whitespace(),
        );
        let report = run(&args).unwrap();
        let result = strategy(&report, "decode", "graph-dense-conv");
        if result["plan"]["layer"]["operators"]["conv on ane"].is_null() {
            eprintln!("skipped: Core ML does not run the experts on a Neural Engine here");
            return;
        }
        let value = |name: &str| result[name].as_f64().unwrap();
        let error = value("max_abs_error") / value("error_scale");
        assert!(error < 3e-3, "relative error {error:.1e}");
    }

    #[test]
    #[cfg(feature = "burn-cpu-runtime")]
    fn a_layer_file_with_other_results_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("layer.safetensors");
        write_layer_file(&path, false, true);
        let mut args = small_args("softmax-over-topk");
        args.layer = Some(path);
        args.tokens = 6;
        let error = run(&args).unwrap_err().to_string();
        assert!(error.contains("disagrees with the layer file"), "{error}");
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
