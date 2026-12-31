# Mixture of experts on devices

How to run the two mixture-of-experts examples on a Mac, an iPhone or iPad, an AMD GPU and an
NVIDIA RTX GPU, and what to compare. What the examples do and what their counters mean is in
[Examples](examples.md#routed-mixture-of-experts-layer).

Two questions are separate, and each has its own run:

- Is routing on this backend correct, and which graph form is cheapest? `moe_routed_layer`
  answers it on a synthetic layer, without a checkpoint.
- Does a published model produce the right tokens, in how much memory? `moe_granite` answers
  it with `ibm-granite/granite-3.1-1b-a400m-instruct`.

## 1. Prepare the data

Once, on the development machine (`python3` and about 6 GB of disk, PyTorch not included):

```bash
make moe-granite-data
```

`target/moe-granite` (`MOE_DATA`) then holds:

| Directory | Content |
|---|---|
| `checkpoint` | The published bfloat16 checkpoint |
| `trace` | The float32 PyTorch reference: token ids, and per layer the block input, output, expert ids and routing weights |
| `device` | What a phone needs: the checkpoint with 8-bit weights (one scale per output row, router and norms as published), `tokenizer.json`, the trace, and `expected.json` with the tokens the 8-bit weights produce on this machine |

Run it on the Mac for an iPhone. `expected.json` then comes from the same float16 Arm kernel
the phone uses.

## 2. Which type runs where

`--precision auto`, the default, builds the graphs in float16 on CoreML, MIGraphX and
TensorRT-RTX and on every GPU or NPU, and in float32 on the other CPU runtimes. Weights,
inputs, outputs and routing weights all have that type, so nothing is converted at the graph
boundary. Most x86 processors emulate float16; force it there with `--precision f16` only to
check the graph.

The host kernel (`--weights mapped`) computes on the weights as stored in the file. For 8-bit
weights on Arm processors with float16 arithmetic it multiplies in float16, eight products per
instruction. It uses two threads on iOS and all cores elsewhere (`--threads`).

The router is the exception: `moe_routed_layer` computes its scores, `topK` and the softmax in
float32 and narrows only the routing weights. In float16 they were off by up to 1e-2. On Core ML it
also decides where the experts run. `topk` runs on the CPU only, and with a float16 router Core ML
kept the whole graph there: on an M4 Max the dense prefill of 64 tokens and 32 experts took 17.4 ms
on a GPU request, and takes 1.4 ms with the float32 router.

A float16 router rounds its scores, so two experts whose scores are almost equal can change
places. The examples count such tokens with their margin and fail only above it.

## 3. Mac

```bash
make benchmark-moe MOE_BACKEND=coreml MOE_ARGS="--device gpu --dim 1024 --hidden 512 --experts 32 --k 8 --tokens 64 --json target/moe-mac-gpu.json"
make benchmark-moe MOE_BACKEND=coreml MOE_ARGS="--device npu --dim 1024 --hidden 512 --experts 32 --k 8 --tokens 64 --json target/moe-mac-npu.json"
make benchmark-moe-granite MOE_BACKEND=coreml MOE_ARGS="--device gpu --replay-layers 4 --generate none --json target/granite-mac-replay.json"
make benchmark-moe-granite MOE_BACKEND=coreml MOE_ARGS="--device gpu --replay none --generate graph-gather-matmul --keep-graphs --prefill-chunk 1 --json target/granite-mac-tokens.json"
make benchmark-moe-granite MOE_BACKEND=coreml MOE_GRANITE_DIR=target/moe-granite/device MOE_ARGS="--weights mapped --replay none --expect target/moe-granite/device/expected.json"
cargo test --features coreml-runtime --test test_top_k
```

Repeat a CoreML run with `--route export` when dispatches are slow: the compile route changes
which weights CoreML keeps decompressed ([Compile routes](../integration/coreml.md#compile-routes)).
`--device npu` asks for the neural engine; CoreML places each operation itself, so check the placement
before calling a time a neural engine result. `--plan` of `moe_routed_layer` adds Core ML's compute
plan to every strategy, also on a phone; it is a plan, not a trace.

### Reference: one routed layer on a MacBook Pro M4 Max

2026-12-31, macOS 27.3.1, float16, k = 8, p50 in ms of two processes, every strategy correct unless noted.
"Ideal" is `graph-ideal`, the time left if routing and weight selection were free. `split` needs one host
read per layer; the others need none.

| Experts, size | Request | Scenario | dense-all | dense-conv | gather | binned | split | Ideal |
|---|---|---|---|---|---|---|---|---|
| 32, 1024 x 512 | CPU | decode | 4.5 / 4.3 | 3.3 (inexact) | 3.9 / 3.9 | 3.9 / 3.9 | 4.3 / 4.3 | 1.0 / 1.0 |
| | | prefill 64 | 17.4 / 17.4 | 5.9 (inexact) | 70.5 / 70.5 | 17.1 / 17.0 | 10.5 / 10.5 | 7.9 / 7.9 |
| | GPU | decode | 0.98 / 0.89 | 1.1 / 1.2 | 0.59 / 0.66 | 1.1 / 0.71 | 0.82 / 0.94 | 0.38 / 0.38 |
| | | prefill 64 | 1.4 / 1.5 | 5.1 / 6.1 | 10.2 / 10.2 | 2.2 / 2.5 | 1.1 / 1.2 | 1.1 / 1.0 |
| | NPU | decode | 3.8 / 3.9 | 4.8 / 4.8 | 3.9 / 4.0 | 3.9 / 4.0 | 1.7 / 1.8 | 0.53 / 0.52 |
| | | prefill 64 | 14.1 / 14.1 | 4.9 / 4.9 | 70.6 / 71.2 | 16.9 / 17.1 | 3.1 / 3.0 | 2.4 / 2.4 |
| 256, 256 x 128 | CPU | decode | 2.6 / 2.4 | 2.5 / 2.4 | 1.5 / 1.5 | 1.6 / 1.5 | 2.6 / 2.4 | 0.09 / 0.10 |
| | | prefill 512 | 58.8 / 58.6 | 71.9 / 72.0 | 45.3 / 44.0 | 13.8 / 13.7 | 13.5 / 13.1 | 5.4 / 5.3 |
| | GPU | decode | 0.85 / 0.70 | 1.3 / 0.85 | 0.81 / 0.65 | 0.57 / 0.57 | 0.65 / 0.60 | 0.14 / 0.13 |
| | | prefill 512 | 2.8 / 2.9 | 18.4 / 18.8 | 5.8 / 5.9 | 5.0 / 5.1 | 1.7 / 1.9 | 1.2 / 1.2 |
| | NPU | decode | 2.2 / 2.3 | 0.51 / 0.63 | 1.5 / 1.5 | 1.5 / 1.5 | 0.96 / 1.1 | 0.10 / 0.10 |
| | | prefill 512 | 44.1 / 43.9 | 8.8 / 8.6 | 44.4 / 44.0 | 13.8 / 13.7 | 6.7 / 6.7 | 2.6 / 2.5 |

Skewed routing leaves these times as they are, except for `split`, whose buckets overflow into more
passes: 12 ms on the GPU and 67 ms on the NPU request with 256 experts.

## 4. iPhone or iPad

The two examples are one static library in the app host that
[SmolLM2 on Apple devices](smollm2-on-apple-devices.md#3-run-it-on-an-iphone) describes, with
the same requirements for Xcode, the certificate and the provisioning profile.

```bash
rustup target add aarch64-apple-ios
make moe-ios-library
python3 scripts/apple_device_app.py package --platform ios \
  --library target/aarch64-apple-ios/release/examples/libmoe_device.a \
  --data target/moe-granite/device --name MoE --bundle-id com.example.moe \
  --team TEAMID --identity "Apple Development: Your Name (XXXXXXXXXX)" \
  --profile your.mobileprovision --out build/moe
xcrun devicectl list devices
```

The first argument after `--` selects the example. Input paths start in the app bundle, where
the data directory is `model`; `--json` is written to the app's caches. `run` installs the
app each time, about 1.4 GB.

```bash
on_device() {  # on_device <receipt> <example arguments>
  receipt=$1; shift
  python3 scripts/apple_device_app.py run --device DEVICE-ID --app build/moe/MoE.app \
    --receipt "$receipt" -- "$@" --json @RECEIPT@
}

# A. Synthetic layer at the size of a Granite block, on the GPU and on the neural engine.
on_device iphone-layer-gpu.json layer --backend coreml --device gpu \
  --dim 1024 --hidden 512 --experts 32 --k 8 --tokens 64
on_device iphone-layer-npu.json layer --backend coreml --device npu \
  --dim 1024 --hidden 512 --experts 32 --k 8 --tokens 64

# B. Three chat turns of the whole model on the CPU, from the mapped 8-bit weights.
on_device iphone-tokens.json granite --model-dir model --trace model/granite_trace.safetensors \
  --weights mapped --replay none --expect model/expected.json

# C. Two real layers as float16 CoreML graphs, checked against the kernel.
on_device iphone-replay.json granite --model-dir model --trace model/granite_trace.safetensors \
  --backend coreml --device gpu --replay-layers 2 --generate none
```

Start with A and B. B is the memory result to look at: the weights are clean pages of the app
bundle, which do not count toward the footprint iOS limits, so `private_bytes` should stay near the
size of the activations and the key/value cache. What to watch is the time per token when the
system drops weight pages under pressure. C holds the layers it replays as float32 and as graph
constants; raise `--replay-layers` step by step on a phone with 4 GB. The whole model as
CoreML graphs is a Mac test.

## 5. AMD GPU (MIGraphX)

```bash
export MIGRAPHX_DYLIB_PATH=/path/to/libmigraphx_c.so    # when it is not on the loader path
cargo test --features migraphx-runtime --test test_top_k
make benchmark-moe MOE_BACKEND=migraphx MOE_ARGS="--device gpu --dim 1024 --hidden 512 --experts 32 --k 8 --tokens 64 --json target/moe-migraphx.json"
make benchmark-moe-granite MOE_BACKEND=migraphx MOE_ARGS="--device gpu --replay-layers 2 --generate none --json target/granite-migraphx-replay.json"
make benchmark-moe-granite MOE_BACKEND=migraphx MOE_ARGS="--device gpu --replay none --generate graph-gather-matmul --keep-graphs --prefill-chunk 1 --json target/granite-migraphx-tokens.json"
```

`test_top_k` runs MIGraphX only when `MIGRAPHX_DYLIB_PATH` is set. MIGraphX compiles every
graph for seconds to minutes. `--keep-graphs --prefill-chunk 1` builds one decode graph per
layer and uses it for the prompt too; without both, every block evaluation compiles again. The
examples turn on the [program cache](../integration/migraphx.md), so a second run loads the
programs. Results can differ in the last bits between runs; see the limitations there before
reporting a token difference.

## 6. NVIDIA RTX GPU (TensorRT-RTX)

```bash
make trtxruntime-download
make benchmark-moe MOE_BACKEND=trtx MOE_ARGS="--device gpu --dim 1024 --hidden 512 --experts 32 --k 8 --tokens 64 --json target/moe-trtx.json"
make benchmark-moe-granite MOE_BACKEND=trtx MOE_ARGS="--device gpu --replay-layers 2 --generate none --json target/granite-trtx-replay.json"
make benchmark-moe-granite MOE_BACKEND=trtx MOE_ARGS="--device gpu --replay none --generate graph-gather-matmul --keep-graphs --prefill-chunk 1 --json target/granite-trtx-tokens.json"
```

## 7. What to compare

Every report has `ok` and, on failure, `error`. A device report without them did not finish.

| Question | Fields |
|---|---|
| Is routing correct? | `ids_match_reference`, `selection_valid` (layer); `unexplained_mismatch_tokens`, `largest_mismatch_margin` (Granite) |
| Did the application avoid a readback? | `meter.sync_points`, `routing_read_bytes`, `routing_write_bytes` |
| Did the runtime share the allocation? | `backend_statistics_per_step` (CoreML only) |
| Did it get faster? | `timing.p50_us` of a strategy against `graph-dense-all` at the same size, on the same device and precision |
| Does it fit? | `private_bytes` and `peak_bytes` in `memory_first_token` and `memory_last_token` of each turn |
| Does prefill need a grouped matmul operator? | `timing.p50_us` of `graph-binned-matmul` against `graph-gather-matmul` and `graph-dense-all`, also with `--experts 256 --k 8 --tokens 512 --dim 256 --hidden 128`, where running every expert is 32 times the needed work |

The three middle questions have separate answers. A graph that keeps routing on the device has
no synchronization point even when its `gather` copies every selected weight block, and only
the time shows that.
