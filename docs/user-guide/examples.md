# Examples

## Example programs

The `examples/` directory contains complete programs. Build them with the features they need;
the two largest are gated behind the `native-examples` feature so that `cargo build` stays
fast.

| Program | What it shows | Run |
|---|---|---|
| `fast_style_transfer_builder_api.rs` | Builds the fast style transfer network with the builder API (`conv2d`, `conv_transpose2d`, instance normalization with a fallback composed from reductions, `pad`), downloads the weights from the WebNN test-data repository, and pipelines inferences over pre-allocated tensors | `cargo run --release --features native-examples,onnx-runtime --example fast_style_transfer_builder_api -- --input photo.jpg --output styled.png` |
| `smollm_mlcontext.rs` | Text generation with SmolLM-135M from an onnx2webnn export: loads `.webnn` plus weights, uses dynamic tensor shapes for the KV cache (`rustnn_set_tensor_capacity`, `rustnn_resize_tensor`) and a tokenizer | `cargo run --release --features native-examples,onnx-runtime,dynamic-inputs --example smollm_mlcontext -- --model model.webnn --tokenizer tokenizer.json --max-new-tokens 32` |
| `smollm2_coreml.rs` | SmolLM2-135M-Instruct on Core ML from the Hugging Face checkpoint: authors the quantized float16 decode graph with the builder API, carries the key/value window as an `MLState`, and reports build time, decode rate, memory and a token hash; `smollm2_coreml_device.rs` is the same program as a static library for the iOS and watchOS app host. See [SmolLM2 on Apple devices](smollm2-on-apple-devices.md) | `cargo run --release --no-default-features --features native-examples,coreml-runtime,coreml-export,dynamic-inputs --example smollm2_coreml -- --checkpoint smollm2 --bundle smollm2-bundle` |
| `resnet50_webnn_rust.rs` | ResNet-50 classification and a latency benchmark from a `.webnn` export, with ImageNet preprocessing of a JPEG or PNG input | `cargo run --release --features onnx-runtime --example resnet50_webnn_rust -- --model resnet50_Opset16.webnn --input cat.jpg --labels examples/imagenet_classes.txt --bench` |
| `gpt2_webnn_rust.rs` | Older generation loops built on the legacy executor path (`ConverterRegistry` plus `run_onnx_with_inputs`) instead of `MLContext` |  |

Replace `onnx-runtime` with `trtx-runtime` to run the same programs on TensorRT-RTX. All of
them accept `--help`.

Where the models come from:

- Fast style transfer downloads its weights from the WebNN test-data repository on first run.
- `smollm_mlcontext` clones https://huggingface.co/tarekziade/SmolLM-135M-webnn (the `.webnn`
  export, its weights and `tokenizer.json`) when `--model` is omitted.
- ResNet-50 expects a `.webnn` export you produce yourself: take `resnet50_Opset16.onnx` from
  the ONNX model zoo and convert it with [onnx2webnn](https://github.com/rustnn/onnx2webnn),
  which writes the `.webnn` file next to its `manifest.json` and `model.weights`.

Other files in `examples/`:

- `sample_graph.webnn`, `sample_graph.json`, `toy_transformer.webnn`, `toy_transformer.json`:
  small graphs for `load_graph_from_path`.
- `imagenet_classes.txt`, `images/test.jpg`, `sample_text.txt`: inputs for the examples.
- `experimental/*.py`: Python scripts that run the exported ONNX models through ONNX Runtime
  for parity checks. They do not use rustnn.

## Recipes

The snippets assume the imports from [Getting Started](getting-started.md) and a `context`
created there.

### Linear layer

```rust
use rustnn::operator_enums::MLOperandDataType::Float32;

let weights = [0.5f32; 12];
let biases = [0.1f32; 3];
let mut builder = MLGraphBuilder::new(&mut context)?;
let x = builder.input("x", &MLOperandDescriptor::new(Float32, vec![1, 4]))?;
let weight = builder.constant_from_slice(&MLOperandDescriptor::new(Float32, vec![4, 3]), &weights)?;
let bias = builder.constant_from_slice(&MLOperandDescriptor::new(Float32, vec![3]), &biases)?;
let product = builder.matmul(x, weight)?;
let shifted = builder.add(product, bias)?;   // bias broadcasts over the batch dimension
let y = builder.relu(shifted)?;
println!("y: {:?}", builder.rustnn_operand_shape(y)?); // [1, 3]
```

Each call borrows the builder mutably, so keep intermediate operands in variables instead of
nesting calls.

### Options

`x`, `filter` and `bias` are operands recorded on `builder` as in the previous recipe.

```rust
use rustnn::operator_options::{MLConv2dOptions, MLReduceOptions};
use rustnn::operator_enums::{MLConv2dFilterOperandLayout, MLInputOperandLayout};

let conv = MLConv2dOptions {
    strides: vec![2, 2],
    padding: vec![1, 1, 1, 1],           // top, bottom, left, right
    input_layout: MLInputOperandLayout::Nchw,
    filter_layout: MLConv2dFilterOperandLayout::Oihw,
    bias: Some(bias.rustnn_index()),      // operand fields hold operand indices
    ..Default::default()
};
let y = builder.conv2d_with_options(x, filter, conv)?;

let reduce = MLReduceOptions {
    axes: Some(vec![1]),
    keep_dimensions: true,
    ..Default::default()
};
let mean = builder.reduce_mean_with_options(y, reduce)?;
```

Option structs mirror the specification dictionaries; unset fields keep the spec defaults, and
convolution layouts use variants from `rustnn::operator_enums`. The field lists are in the
[rustdoc of `operator_options`](https://rustnn.github.io/rustnn/api/rustnn/operator_options/).

Operand fields of option structs (`MLConv2dOptions::bias`, `MLGemmOptions::c`, the quantization
zero points) hold operand indices; `MLOperand::rustnn_index()` or `.into()` provides them.

### Several outputs

```rust
let mut outputs = MLNamedOperands::new();
outputs.insert("logits", logits);
outputs.insert("hidden", hidden);
let mut graph = builder.build(&outputs)?;
```

Bind one output tensor per name in `dispatch`. Each tensor may appear only once across the
input and output maps.

### Reuse a graph

Compile once, then loop over `write_tensor`, `dispatch` and `read_tensor`. Tensors are
allocated once as well; the backend keeps them on the device between dispatches. For pipelining
several inferences with separate tensor sets see `examples/fast_style_transfer_builder_api.rs`.

### Save and reload a graph

Use the shared [graph-file guide](../reference/graph-files.md) for saving, loading and
compiling graphs and for the external-weight contracts.

### Convert to ONNX without a backend

```rust
use rustnn::{ConverterRegistry, ONNX_EXTERNAL_WEIGHTS_FILENAME};

let mut builder = MLGraphBuilder::new_uncompiled();
// ... record the graph ...
let graph_info = builder.finish_graph_info(&outputs)?;
let converted = ConverterRegistry::with_defaults().convert("onnx", &graph_info)?;
// The file writes return std::io::Error, which rustnn::error::Error does not wrap.
std::fs::write("model.onnx", &converted.data).expect("write model.onnx");
if let Some(weights) = converted.weights_data {
    // Initializers live in a sidecar file that must stay next to the model.
    std::fs::write(ONNX_EXTERNAL_WEIGHTS_FILENAME, weights).expect("write weights");
}
```

`new_uncompiled` needs no runtime feature. The registry also knows `coreml` and, when their
features are enabled, `trtx`, `litert` and `cann`.

### Pick the backend

```rust
use rustnn::mlcontext::{Backend, BackendDevice};

let options = MLContextOptions::new(MLPowerPreference::Default, true)
    .with_rustnn_backend_hint(Backend::Onnx);
let context = MLContext::create(&options)?;
match context.rustnn_device() {
    BackendDevice::Onnx { device_type, .. } => println!("ONNX Runtime on {device_type:?}"),
    other => println!("{other:?}"),
}
```

The hint fixes the backend; the device is still whatever that backend reports for the hints,
so `accelerated = true` on an ONNX Runtime build without a GPU execution provider prints `Cpu`.

The selection order and the per-backend requirements are described in [Backends](https://rustnn.github.io/rustnn/api/rustnn/backend_selection/).

### Loop over a sequence

`examples/scan_benchmark.rs` stacks gated linear attention layers. Each updates a matrix state
per head once per token, a recurrence that `cumulativeSum`, `gru` and `lstm` cannot express, in
one `scan` (a prototype for [webnn#559](https://github.com/webmachinelearning/webnn/issues/559)).
It prints a JSON report with the time to record and build the graph, the run time and the peak
memory:

```bash
make onnxruntime-download   # then export ORT_DYLIB_PATH as printed
cargo run --release --features onnx-runtime --example scan_benchmark -- \
    --steps 1024 --chunk 256 --check
cargo run --release --features coreml-runtime --example scan_benchmark -- \
    --backend coreml --device gpu --float16 --steps 1024 --chunk 256 --check
```

`--chunk` is the length the graph is built for: longer prompts take several dispatches that hand
the states on, so one graph serves every multiple of it. The backend chooses between its loop and one
copy of the body per step; `--loop` and `--unroll` force either. `--plan` measures nothing and reports
where CoreML plans to run the operations. `--check` also runs the prompt token by token without a loop, compares the
results and reports both speeds. `--save-onnx FILE` and `--save-coreml FILE` write the converted
model instead.

On an iPhone, build `scan_benchmark_device` like `smollm2_coreml_device` in
[SmolLM2 on Apple devices](smollm2-on-apple-devices.md), package it without `--data`, and pass
the same arguments with `--receipt @RECEIPT@` after `--`.

Reference on Core ML, 2026-12-31: 1024 tokens through four layers of 8 heads of 64, float16, median of
five runs in each of two processes. "Loop" ran on the CPU under every request, also on the GPU and
Neural Engine ones, because Core ML plans any program with a `while_loop` for the CPU. "Unrolled" ran
on the requested unit. The first build of a chunk for the Neural Engine is the slow one; the system
keeps the compiled result.

| Device | Request | Form, chunk | Build, ms | 1024 tokens, ms | Peak, MB |
|---|---|---|---|---|---|
| MacBook Pro M4 Max, macOS 27.3.1 | CPU | loop, 64 | 100 / 99 | 180 / 179 | 88 / 89 |
| | | loop, 1024 | 393 / 391 | 185 / 186 | 329 / 329 |
| | | unrolled, 64 | 1151 / 1154 | 155 / 156 | 162 / 164 |
| | | token by token | 28 / 27 | 345 / 346 | 51 / 51 |
| | GPU | unrolled, 8 | 161 / 161 | 198 / 197 | 740 / 740 |
| | | token by token | 53 / 54 | 760 / 754 | 729 / 722 |
| | Neural Engine | unrolled, 16 | 529 / 498 | 38 / 38 | 99 / 98 |
| | | unrolled, 32 | 4272 / 1021 | 26 / 28 | 129 / 133 |
| | | unrolled, 64 | 2377 / 2376 | 29 / 29 | 191 / 185 |
| | | token by token | 132 / 117 | 376 / 376 | 91 / 89 |
| iPhone 12, iOS 26.5 | CPU | loop, 64 | 173 / 169 | 269 / 269 | 112 / 112 |
| | | loop, 256 | 313 / 302 | 275 / 275 | 170 / 170 |
| | | unrolled, 64 | 1785 / 1774 | 226 / 227 | 177 / 177 |
| | | token by token | 50 / 47 | 820 / 803 | 76 / 76 |
| | GPU | unrolled, 8 | 263 / 270 | 658 / 653 | 107 / 108 |
| | | token by token | 79 / 84 | 3564 / 3555 | 97 / 97 |
| | Neural Engine | unrolled, 16 | 790 / 784 | 85 / 88 | 119 / 120 |
| | | unrolled, 32 | 19086 / 1573 | 65 / 65 | 141 / 145 |
| | | unrolled, 64 | 51671 / 3542 | 50 / 50 | 190 / 195 |
| | | token by token | 170 / 166 | 1317 / 1291 | 113 / 113 |

With `--check`, every form stays within 8.4e-3 of the token-by-token run in float16; the unrolled forms
on the Neural Engine equal it. Unrolled chunks of 16 deadlock on the GPU of the M4 Max and complete on
the iPhone 12.

### Routed mixture-of-experts layer

`examples/moe_routed_layer.rs` runs one mixture-of-experts feed-forward block (router,
`topK`, the selected SwiGLU experts, weighted output) several ways and checks each against a
scalar reference. `topK` is the draft operation of
[webnn#987](https://github.com/webmachinelearning/webnn/pull/987).

| Strategy | What it is |
|---|---|
| `kernel-decode-direct` | Host stand-in for a device kernel that takes the k expert ids and indexes the selected weight blocks in place. No sort, packing or scratch |
| `kernel-prefill-grouped` | Host stand-in for a device kernel that counts assignments per expert, prefix-sums the counts, packs token rows, runs one grouped multiply per expert and combines by token and routing weight. Scratch is bounded (`--scratch-rows`); what does not fit is processed in further passes, never dropped or rerouted |
| `graph-dense-all` | One WebNN graph that evaluates every expert for every token and selects with `gatherElements` |
| `graph-gather-matmul` | One WebNN graph that selects the weight blocks with `gather` and applies them with `matmul`: the portable indexed matmul |
| `graph-split-grouped` | Two WebNN graphs split at `topK`: the host reads the ids, packs fixed per-expert buckets (`--bucket-slack`) and a second graph multiplies them; overflowing buckets take extra dispatches |

The scenarios are single-token decode, prefill, prefill where every token selects the same
experts, prefill with a dense random router, and a fixture whose k-th and (k+1)-th scores are
equal. Fixtures with a designed margin must reproduce the reference expert ids exactly on
every backend. Tie order is implementation-defined in the draft, so the tie fixture only
requires a valid selection and an output that matches the reference evaluated with the
backend's own ids.

For each strategy the table and the JSON report (`--json`) give: correctness, the experts and
token rows actually computed against the rows needed, passes, mid-layer synchronization
points, routing bytes read back and uploaded mid-layer, layer boundary bytes, and step time.
The counters are taken at the `MLContext` call sites; they cannot see copies inside a backend
or driver. On CoreML the report adds the per-step deltas of
`MLContext::rustnn_backend_statistics`. `weight_bytes_materialized_if_copied` is what a
`gather` lowering that copies would materialize, not a measurement. Kernel strategies run
scalar host code: their counters describe the access pattern, their times do not predict a
device kernel.

```bash
make benchmark-moe                                   # automatic backend
make benchmark-moe MOE_BACKEND=onnx MOE_ARGS="--experts 32 --k 8 --dim 1024 --hidden 512 --tokens 64"
make benchmark-moe MOE_BACKEND=coreml MOE_ARGS="--accelerated --json target/moe-coreml.json"
make test-moe-benchmark
```

Burn CPU is a reference interpreter: keep `--dim`, `--hidden` and `--tokens` small there.
`--norm` selects the routing weights (`softmax-over-topk`, `softmax-then-topk`,
`softmax-then-topk-renormalized`). The process exits with an error when a strategy is
incorrect; a strategy a backend cannot build is reported as failed with its error.

#### A published MoE checkpoint

`examples/moe_granite.rs` runs the same kernels and graph strategies on the weights of
`ibm-granite/granite-3.1-1b-a400m-instruct` (`GraniteMoeForCausalLM`: stacked expert
weights, `topk` on the raw router logits, softmax over the selected logits). The reference is
a float32 PyTorch trace written by `scripts/moe_granite_reference_trace.py`: prompt and greedy
token ids, next-token logits, and for every forward call and layer the MoE block input, output,
expert ids and routing weights.

```bash
pip install torch transformers safetensors
python scripts/moe_granite_reference_trace.py <model-dir> <trace-dir> 48 \
    "What is the capital of France?" "And what river runs through it?"
make benchmark-moe-granite MOE_BACKEND=onnx MOE_GRANITE_DIR=<model-dir> \
    MOE_GRANITE_TRACE=<trace-dir>/granite_trace.safetensors
make benchmark-moe-granite MOE_BACKEND=coreml MOE_GRANITE_DIR=<model-dir> \
    MOE_GRANITE_TRACE=<trace-dir>/granite_trace.safetensors \
    MOE_ARGS="--accelerated --generate graph-gather-matmul --json target/moe-granite-coreml.json"
```

`<model-dir>` holds `config.json`, `model.safetensors` and optionally `tokenizer.json` from
the model repository. Two phases run:

- **replay** (`--replay`, `--replay-layers`): each layer's traced MoE input goes through each
  strategy, once for the prompt and once for a decode step. Expert sets must equal the trace
  and block outputs must match it.
- **generate** (`--generate kernel|graph-...|none`): the whole decoder runs greedily from the
  traced prompt. Embedding, RMS norm, rotary grouped-query attention and the KV cache are
  plain Rust; every MoE block goes through the chosen strategy. The generated token ids must
  equal the trace.

Each prompt after the first is a further user turn of one conversation. The first turn is
traced block by block; later turns are checked on their token ids, and the decoder keeps the
keys and values of the token prefix it has already seen.

Router logits of a real model come close to ties at the selection edge, and the draft leaves
tie order to the implementation. A token whose expert set differs from the trace is counted
with its selection margin: below the near-tie margin it is reported, not failed. The summary
also gives the largest number of tokens one expert received in a block, the passes the static
buckets of the split strategy needed, and the key and value bytes appended per decode step.
Graph strategies are built per block and dropped, so `step_ms` excludes the build and the
whole-run wall times include it.

`--weights` selects how the weights are held:

- `f32` (default) widens every tensor to float32, which the graph strategies need for their
  constants. The process then holds the whole model as float32.
- `mapped` leaves the checkpoint as bfloat16 in a read-only file mapping and runs a routed
  kernel directly on it (`--replay kernel --generate kernel` only). Nothing is converted or
  copied at load; the process allocates activations and the key/value cache.

Memory is sampled after the load and at the first and last token of every turn: resident
bytes, private bytes (anonymous memory on Linux, the physical footprint on Apple platforms)
and the peak. On Linux the peak restarts at every sample, so each one covers its own phase;
on Apple platforms it is the lifetime peak. Touched pages of the mapping count as resident
but not as private.

`scripts/moe_granite_quantization_sweep.py <model-dir> <out.json> <new-tokens>` rounds the
expert, attention, embedding and router weights to float16 or to integers per row or per
block and reports, against the float32 model, next-token agreement, KL divergence, the overlap
of the selected expert sets and how long greedy decoding stays identical. It rounds to
nearest without calibration, so it bounds the cost of a storage format rather than tuning one.

### CoreML KV-cache benchmark

`examples/coreml_kv_benchmark.rs` compares the byte-buffer reference path (`baseline`),
persistent native arrays (`persistent`), optional output backings (`backings`) and the cache
carried inside the model as an `MLState` (`state`, `CoremlOptions::carried_state_pairs`). It
uses real `MLContext` dispatch; the first three modes bind distinct ping-pong cache tensors,
and `state` binds no cache tensor at all.

Run `make benchmark-coreml-kv` on macOS without downloading a model or applying
other patches. The default workload builds fixed-window FP32 attention using
slice/concat, two matmuls and softmax. Each mode checks all 256 steps against an
independent f64 attention oracle and exact cache contents, then measures a second
pass without oracle computation or cache inspection. Every mode binds the previous
KV outputs directly as the next inputs; the baseline reports its backend copies
without adding an application-level read/write round trip. The `state` mode cannot read
its cache back, so it is checked on the attention output alone; the workload's cache values
are exact in the float16 state storage. `state` is a mode of the self-contained workload
only. Regressions check that
the measured pass reads only the attention output and writes only the new tokens.
Its JSON includes per-mode timings and host/native copy counters. This is a storage
benchmark, not language-model
token throughput, model-quality qualification or an accelerator-placement measurement.
`make test-coreml-kv-benchmark` runs the numerical gates as regressions in macOS CI.

The optional external TinyStories fixture mode below requires currently unsupported
dynamic reshape/expand lowerings; those graphs are not the default runnable benchmark.

Supply the frozen fixture externally: `graphs/fp32_prefill.json`, `graphs/fp32_decode.json`,
`Resources/streams.json`, `Resources/boundary.json`, per-step little-endian float32 logits in
`Resources/references/fp32_cache/<stream>/<step:03>.f32`, and cache checkpoints in
`Resources/cache-references/<stream>/<step:03>/<past_tensor_name>.f32`. Stream manifests carry
`vocab`, `atol`, `rtol` and `streams` (`name` and `steps`, each with a full `tokens` prefix).
The example expects eight layers, 16 attention heads and head size four. Weights and oracle
files are not downloaded automatically or bundled in the repository.

```json
{
  "fixture_root": "/path/to/frozen-fixture",
  "output": "/path/to/results/baseline.json",
  "policy": "cpuOnly",
  "mode": "baseline",
  "streams": ["greedy_0", "boundary_grow"],
  "steps": 128,
  "warmups": 2,
  "repeats": 5,
  "min_measured_seconds": 30
}
```

```bash
make benchmark-coreml-kv COREML_KV_CONFIG=/path/to/config.json
```

Repeat with each mode and reverse the order in a second round. Use identical model and
reference hashes, compiler options, compute policy and lowering prerequisites in all modes.
The target disables release LTO; mobile host applications must also disable cross-language
LTO when their Rust/Xcode LLVM versions are incompatible. Keep other workloads idle.

Each configuration first checks all logits, available cache checkpoints, output independence
and tensor I/O counters. Timed replays must reproduce the verification fingerprint. Decode
timing includes input updates, shape changes, dispatch, logits readback and greedy selection;
it excludes compilation, prefill, oracle comparison and disk I/O. Reports include sustained
goodput, 32-token windows, latency percentiles and actual loaded compute policy. Compute
policy is not proof of placement, and logical copy counters are not total driver traffic.

Flexible outputs cannot use CoreML backings; zero accepted backings means any improvement is
from persistent input storage and reduced host copying. A `smollm_model` configuration probes
import/build/nonempty-cache dispatch readiness only. Its output explicitly records that no
numerical reference was validated, so it must not be reported as a SmolLM quality or throughput
benchmark.
