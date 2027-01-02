# Mixture of experts on devices

How to run the two mixture-of-experts examples on a Mac, an iPhone or iPad, an AMD GPU and an
NVIDIA RTX GPU, and what to compare. What the examples do and what their counters mean is in
[Examples](examples.md#routed-mixture-of-experts-layer).

Two questions are separate, and each has its own run:

- Is routing on this backend correct, and which graph form is cheapest? `moe_routed_layer`
  answers it on a synthetic layer, without a checkpoint, or on one layer of a published model.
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

The whole decoder on the Neural Engine, from the 8-bit weights:

```bash
make benchmark-moe-granite MOE_BACKEND=coreml MOE_GRANITE_DIR=target/moe-granite/device MOE_ARGS="--weights mapped --device npu --precision w8 --route native --surfaces --replay none --generate graph-decoder --json target/granite-mac-decoder.json"
```

### A layer of a published model

Synthetic weights hide errors that trained ones show, and a model that is too large for a device can
still be tested there one layer at a time. `scripts/moe_layer_from_checkpoint.py` (NumPy) writes a
layer with 8-bit weights, an input that the layers before it computed, and the results to expect:

```bash
python3 scripts/moe_layer_from_checkpoint.py --config OLMoE-1B-7B-0924/config.json \
  --tensors OLMoE-1B-7B-0924/model-00001-of-00003.safetensors --out target/moe-olmoe/layer.safetensors
make benchmark-moe MOE_BACKEND=coreml MOE_ARGS="--layer target/moe-olmoe/layer.safetensors --device npu --precision w8 --route export --tokens 16 --strategies graph-dense-conv,graph-dense-conv:1040"
```

Every strategy runs as it is written. With `--rewrite`, rustnn computes the layer in
[the form for the device](../integration/coreml.md#expert-layers) instead, whichever strategy is named.

The script knows the first expert layer of these models. Run on the same weights, their published PyTorch
code chooses the same experts for the 64 tokens and returns the same output within 5e-7 (all tokens of OLMoE,
the first 8 of the other two):

| Model | Experts | Router | Shared expert | 8-bit weights of the layer |
|---|---|---|---|---|
| `allenai/OLMoE-1B-7B-0924` | 64 of 2048 x 1024, k = 8 | softmax, then top-k | none | 402 MB |
| `KRAFTON/Raon-1-mini` | 128 of 2560 x 1088, k = 6, `tanh`-bounded SiLU | sigmoid, a bias for the selection only, renormalized | added | 1078 MB |
| `Cloudflare/clef-2` | 256 of 2048 x 512, k = 8 | softmax, then top-k, renormalized | times a sigmoid gate | 808 MB |

Another model needs its router, expert and decoder layer described in the script. `--tensors` takes several
files. Errors count relative to the largest output of the layer. On a phone, package the directory of the layer
file with `--data` and pass `--layer model/layer.safetensors`.

2027-01-01, M4 Max, macOS 27.3.1 in High Power Mode, p50 in ms of two processes, every result correct.
The Neural Engine runs `w8`, the GPU float16:

| Model | NPU, `graph-dense-conv` | | GPU, `graph-gather-matmul` | | GPU, `graph-dense-all` | |
|---|---|---|---|---|---|---|
| | 1 token | 16 tokens | 1 token | 16 tokens | 1 token | 16 tokens |
| OLMoE, `:1040` on the NPU | 3.6 / 3.5 | 4.1 / 4.1 | 1.1 / 1.1 | 10.6 / 10.5 | 2.1 / 2.0 | 2.6 / 2.6 |
| Raon-1-mini, `:1120` on the NPU | 9.3 / 9.3 | 11.4 / 11.4 | 1.2 / 1.2 | 11.4 / 11.4 | 4.7 / 4.7 | 6.1 / 6.2 |
| Clef-2 | 6.9 / 6.9 | 9.1 / 9.2 | 0.8 / 0.8 | 6.2 / 6.2 | 3.6 / 3.6 | 4.7 / 4.7 |
| Largest relative error | 8.5e-4 | 9.4e-4 | 5.1e-4 | 4.1e-4 | 5.1e-4 | 4.1e-4 |

- The time of the Neural Engine follows the size of the whole layer, about 115 GB of weights per second, not
  the number of chosen experts. On the GPU, reading only the chosen experts is faster for one token, and
  evaluating all of them for 16.
- The Neural Engine of the M4 Max reads a filter of 15.9 to 16 MiB four to eight times slower than one of 15.75
  or 16.25 MiB. The strategy makes such filters for OLMoE and Raon-1-mini: without the zeros that `:1040` and
  `:1120` add to the hidden vector, one token takes 18.0 and 41.6 ms. Clef-2 gains nothing from them: 7.1 ms with
  528 hidden values. The zeros do not change the result. `--rewrite` needs none, because it keeps each filter
  within 12 MiB.
- Reading the chosen experts costs more with every token, and evaluating all of them hardly does. The table below
  shows where they cross.
- The memory of a GPU run depends on the [compile route](../integration/coreml.md#compile-routes). For one token
  with `graph-gather-matmul` the process holds, for 0.8, 2.1 and 1.6 GB of float16 weights in the order of the
  table, 7.0, 18.2 and 13.7 GB with `--route auto`, and 3.0, 8.9 and 6.7 GB with `--route export`, which is not
  slower.
- `w8` on the GPU is for small layers: with `--route auto` Core ML widens the weights on one processor
  thread while it loads the graph. The whole run took 20 s for OLMoE and 52 s for Raon-1-mini, against 3 and 5 s
  in float16.

One token on the Neural Engine with `--rewrite`, `w8`, with Core ML's own functions and with the
[accurate ones of rustnn](../integration/coreml.md#float16-precision). Mean time and the energy of the Neural
Engine by the kernel's counters, without processor (0.3 mJ or less) and memory, 2027-01-02, Low Power Mode, two
processes in turn with a game beside them, so the times are not those of the table above:

| Model | Core ML's functions | Correct | rustnn's functions | Correct |
|---|---|---|---|---|
| OLMoE | 4.1 / 4.3 ms, 2.9 / 2.8 mJ | no, 1.5% off | 4.4 / 4.4 ms, 2.9 / 3.1 mJ | yes |
| Raon-1-mini | 11.1 / 11.1 ms, 8.4 / 7.9 mJ | yes | 11.2 / 11.2 ms, 8.6 / 8.3 mJ | yes |
| Clef-2 | 8.2 / 8.3 ms, 5.8 / 5.9 mJ | no, 1.4% off | 8.6 / 8.7 ms, 6.6 / 6.1 mJ | yes |

`graph-gather-matmul` against `graph-dense-all` by the share of the matrices that the tokens read (tokens times
k, divided by the experts), float16, 2027-01-02, p50 in ms of one process:

| Model | Tokens | Share | GPU, chosen / all | CPU, chosen / all |
|---|---|---|---|---|
| OLMoE | 1 | 13% | 1.1 / 2.1 | 28 / 37 |
| | 2 | 25% | 1.8 / 2.1 | 34 / 57 |
| | 4 | 50% | 3.4 / 2.2 | |
| | 8 | 100% | 6.9 / 2.3 | 60 / 59 |
| | 16 | 200% | 10.6 / 2.6 | 97 / 59 |
| Raon-1-mini | 1 | 5% | 1.2 / 4.7 | 71 / 146 |
| | 4 | 19% | 3.6 / 5.9 | |
| | 8 | 38% | 8.0 / 6.5 | |
| | 20 | 94% | | 205 / 198 |
| Clef-2 | 1 | 3% | 0.8 / 3.6 | 50 / 71 |
| | 4 | 13% | 2.0 / 4.3 | |
| | 8 | 25% | 3.9 / 4.9 | 66 / 116 |
| | 32 | 100% | | 120 / 164 |

The GPU breaks even at about 30%, the CPU at about 100%. rustnn's
[rewrite of expert layers](../integration/coreml.md#expert-layers) uses these limits.

### Reference: the Granite model on a MacBook Pro M4 Max

2026-12-31, macOS 27.3.1, two processes for the first two rows. "Reference" is the float32 PyTorch trace.

| Run | Tokens of the three turns | Per token | `private_bytes` |
|---|---|---|---|
| Core ML graphs, float16, GPU request, `graph-gather-matmul` | equal the reference | 27 to 33 ms | 18.2 GB |
| CPU kernel on mapped 8-bit weights | equal `expected.json` | 14 to 15 ms | 30 to 73 MB |
| Core ML graphs, float16, GPU request, `graph-dense-all` | equal the reference | 32 to 33 ms | 17.8 GB |
| Core ML graphs, float32, CPU request, `graph-gather-matmul` | equal the reference | 114 to 115 ms | 16.7 GB |
| Core ML graphs, float16, NPU request, `graph-gather-matmul` | turn 1 equal, turns 2 and 3 differ | 113 to 114 ms | 23.7 GB |

The decoder on the Neural Engine and the CPU kernel, both from 8-bit weights, two processes each:

| Run | Per token | Processor time per token | Processor energy per token |
|---|---|---|---|
| `graph-decoder`, NPU request, 6 layers per graph | 16.3 to 17.0 ms | 1.2 to 1.6 ms | 4 to 6 mJ |
| CPU kernel, `--threads 2` | 10.5 to 11.5 ms | 17 to 18.5 ms | 105 to 109 mJ |
| CPU kernel, 16 threads (the default here) | 13.3 to 14.4 ms | 43 to 50 ms | 175 to 191 mJ |

The decoder's tokens equal `expected.json` in turns 1 and 3. In turn 2 they leave it after 27 of 45 and
equal the float32 reference to the end. Those runs are from before rustnn
[computed `sigmoid` accurately](../integration/coreml.md#float16-precision) on the Neural Engine. With it, a
token takes 16.3 to 16.8 ms (High Power Mode). The tokens then equal `expected.json` in turns 1 and 3 and
the float32 reference in turn 2, all to the end.

The processor energy leaves out the Neural Engine, which uses most of it. Energy by the kernel's counters for
processor and Neural Engine, without the memory, on 2027-01-02 in Low Power Mode, `--sustain 15`, five
processes for each of the first two rows and two for the last. The first two ran in turn, and a game ran beside
all of them, so compare the rows with each other and not with the table above:

| Run | Per token | Neural Engine | Processor |
|---|---|---|---|
| `graph-decoder`, Core ML's own `sigmoid` | 25.8 to 26.3 ms | 752 to 768 mW, 19.4 to 20.0 mJ per token | 0.7 to 0.8 mJ per token |
| `graph-decoder`, rustnn's accurate `sigmoid` | 26.5 to 28.2 ms | 787 to 822 mW, 21.6 to 22.2 mJ per token | 0.7 to 0.8 mJ per token |
| CPU kernel, `--threads 2` | 56.5 to 59.0 ms | 0 | 13.3 to 14.2 mJ per token |

By the medians the accurate `sigmoid` makes a token 2% slower and takes 10% more energy. In this mode the
processor runs at low clocks: the kernel needed less energy per token than the Neural Engine, at half the speed.

Every layer of the last row of the first table is within its limits when it is replayed on the traced inputs (relative error
1.4e-3, no unexplained expert), so its tokens differ through float16 rounding that adds up over the
conversation, not through one wrong step. Core ML planned that run for the CPU.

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

The same layer with 32 experts and `--precision w8`, where the expert weights stay 8-bit constants:

| Request | Scenario | dense-all | dense-conv | split |
|---|---|---|---|---|
| CPU | decode | 0.70 / 0.72 | 1.2 / 1.1 | 0.74 / 0.75 |
| | prefill 64 | 4.4 / 4.4 | 2.5 (inexact) | 2.0 / 2.0 |
| GPU | decode | 0.90 / 0.86 | 1.2 / 0.88 | 0.95 / 0.99 |
| | prefill 64 | 1.3 / 1.4 | 7.0 / 6.0 | 1.0 / 1.0 |
| NPU | decode | 3.6 / 3.6 | 0.55 / 0.54 | 1.8 / 1.7 |
| | prefill 64 | 4.6 / 4.6 | 1.1 / 1.2 | 2.2 / 2.1 |

On the CPU and the Neural Engine these weights load from a compiled bundle and stay compressed, which
makes `dense-conv` on the Neural Engine nine times faster in decode and four times in prefill. On the GPU
they are decompressed when the graph loads, so the times are those of float16
([why](../integration/coreml.md#quantized-constant-weights)).

Skewed routing leaves the float16 times as they are, except for `split`, whose buckets overflow into more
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
strategies=graph-dense-all,graph-binned-matmul,graph-split-grouped,graph-dense-conv,graph-ideal
on_device iphone-layer-gpu.json layer --backend coreml --device gpu --strategies $strategies \
  --dim 1024 --hidden 512 --experts 32 --k 8 --tokens 64
on_device iphone-layer-npu.json layer --backend coreml --device npu --strategies $strategies \
  --dim 1024 --hidden 512 --experts 32 --k 8 --tokens 64

# B. Three chat turns of the whole model on the CPU, from the mapped 8-bit weights.
on_device iphone-tokens.json granite --model-dir model --trace model/granite_trace.safetensors \
  --weights mapped --replay none --expect model/expected.json

# C. Two real layers as float16 CoreML graphs, checked against the kernel.
on_device iphone-replay.json granite --model-dir model --trace model/granite_trace.safetensors \
  --backend coreml --device gpu --replay-layers 2 --generate none \
  --replay kernel,graph-dense-all,graph-binned-matmul,graph-split-grouped

# D. The same three turns on the neural engine, whole layers in graphs.
on_device iphone-decoder.json granite --model-dir model --trace model/granite_trace.safetensors \
  --weights mapped --backend coreml --device npu --precision w8 --route export --cache bundles \
  --surfaces --replay none --generate graph-decoder --chunk-layers 3
```

D compiles the graphs on its first launch and then needs free storage for the app, the compiled
graphs (1.3 GB) and Core ML's copy of them for the Neural Engine. Launch it again with
`run --installed` for the times of a prepared app. Look at `neural_bytes` in
`usage_after_build`: if it is 0, Core ML
[put the graphs on the CPU](../integration/coreml.md#compiled-bundle-cache).

A and C leave out `graph-gather-matmul`. Its prefill copies one weight block per token and expert, 1.6 GB
for 64 tokens at this size. On an iPhone 12 with 4 GB it neither finished in five minutes nor was
killed, and a report is only written at the end. Its decode runs: add `--scenarios decode`.

Start with A and B. B is the memory result to look at: the weights are clean pages of the app
bundle, which do not count toward the footprint iOS limits, so `private_bytes` should stay near the
size of the activations and the key/value cache. What to watch is the time per token when the
system drops weight pages under pressure. C holds the layers it replays as float32 and as graph
constants; raise `--replay-layers` step by step on a phone with 4 GB. The whole model as
CoreML graphs is a Mac test.

### Reference: iPhone 12

2026-12-31, iOS 26.5, two launches each with a minute of rest between them. The whole model (B), 8-bit
weights mapped from the app bundle, three chat turns, tokens as in `expected.json`:

| Turn | First token | Per token | `private_bytes`, first / last token | `peak_bytes` | Key/value cache |
|---|---|---|---|---|---|
| 1, 48 tokens | 4790 / 3970 ms | 24.3 / 24.0 ms | 23 / 26 MB, 19 / 26 MB | 44 / 42 MB | 11 MB |
| 2, 45 tokens | 241 / 247 ms | 22.7 / 23.3 ms | 27 / 26 MB, 26 / 26 MB | 44 / 42 MB | 17 MB |
| 3, 40 tokens | 598 / 639 ms | 24.0 / 24.9 ms | 27 / 29 MB, 27 / 29 MB | 44 / 42 MB | 23 MB |

The decoder on the Neural Engine (D) against the CPU kernel (B), two launches each, ranges over the
three turns. The tokens of B equal `expected.json`. Those of D equal it in turns 1 and 3; in turn 2 they
leave it after 27 of 45 and equal the float32 reference to the end, as on the Mac. D computes in float16 and
rounds the output matrices of the experts to 8 bits once more, to merge them into one. On 768 tokens of text that second rounding raised the perplexity from 11.95
to 11.97 (float32 weights: 11.89). Peak is the largest footprint of the process, which is reached while the
graphs are built:

| Run | Per token | Processor time per token | Processor energy per token | Peak | Footprint while generating | Held by the Neural Engine |
|---|---|---|---|---|---|---|
| D, 6 layers per graph | 52 to 53 ms | 4.3 to 5.1 ms | 6.2 to 6.5 mJ | 712 / 706 MB | 79 MB | 1340 MB |
| D, 3 layers per graph | 57 to 58 ms | 4.8 to 6.1 ms | 5.9 to 6.6 mJ | 394 / 381 MB | 80 MB | 1341 MB |
| D, 2 layers per graph | 58 to 59 ms | 6.4 to 7.2 ms | 7.3 to 8.1 mJ | 282 / 278 MB | 82 MB | 1342 MB |
| B, 2 threads | 21 to 23 ms | 32 to 34 ms | 77 to 94 mJ | 39 MB | 28 MB | 0 |

The times of D here and below are from before rustnn
[computed `sigmoid` accurately](../integration/coreml.md#float16-precision) on the Neural Engine. With the same
formula written out in the graph, 6 layers per graph take 52.3 to 53.6 ms per token, 4.3 to 4.7 ms of it on
the processor.

The first token after 18 new prompt tokens takes 149 to 170 ms with D, and after 40 new ones 245 to 286 ms:
a pass takes as long for 8 tokens as for one. The graphs are ready 70 to 78 s after the first launch of a new
install, also of an update, and 7 to 8 s after the next.

D needs a fraction of B's processor time and is two to three times slower. It is not the run that
moves the least memory: it evaluates all 32 experts, so every pass reads all 1.3 GB of weights, where
B reads the 8 selected ones, about 0.43 GB. The processor energy above leaves out what the Neural Engine and
the memory use, and the next runs show that this is not small.

Two hundred seconds of generation on 2027-01-01, each from a phone in the nominal thermal state except where
noted, alone and beside a Metal scene at 60 frames per second: three full-screen passes at 1170 x 2532,
about 15 ms of GPU time per frame. The phone was on USB power with the screen at its lowest brightness. First
and last 40 s of two launches each, D with 6 layers per graph, B with 2 threads, `--sustain 200`:

| Run | Per token, first / last 40 s | Frames per second, first / last 40 s | Processor time per second, on performance cores | Thermal state at the end |
|---|---|---|---|---|
| Scene alone | | 59.9 / 59.9, 59.9 / 59.9 | 0.1 s, 0 | nominal, nominal |
| D alone | 52.1 / 53.2 ms, 52.1 / 53.3 ms | | 0.1 s, 0.1 s | nominal, serious |
| B alone | 26.1 / 37.5 ms, 27.1 / 40.0 ms | | 1.7 s, 1.6 to 1.7 s | fair, serious |
| D and the scene | 71.8 / 68.9 ms, 70.8 / 68.4 ms | 59.7 / 43.6, 59.8 / 40.4 | 0.4 to 0.5 s, 0 | serious, serious |
| B and the scene | 36.0 / 50.2 ms (started warm), 33.2 / 49.9 ms | 59.9 / 48.3, 59.9 / 49.0 | 1.7 s, 0.9 to 1.6 s | serious, serious |
| D and the scene, `--pace 150` | 150 ms | 59.9 / 59.9, 59.9 / 59.9 | 0.3 s, 0 | fair, nominal |
| B and the scene, `--pace 150` | 150 ms | 59.9 / 59.9, 59.9 / 59.9 | 0.6 s, 0.3 to 0.4 s | nominal, nominal |

Generating as fast as the phone can costs the scene its frame rate once the phone is warm: after 75 to 85 s
with B and about two minutes with D, which then costs more frames than B. At one token every 150 ms, roughly
reading speed, neither disturbs it. Beside the scene iOS runs the processor's part of D on efficiency cores at
a low clock, which is why a token takes 70 ms there and not 52.

So pace generation that runs beside other work. At the same pace D takes half of B's processor time, the
scene's 0.1 s included, and none of it on performance cores. D is also the run for long prompts. B is the
one for the shortest time to an answer and the smallest footprint, in bursts: alone it loses about a third of
its speed within three minutes.

One routed layer (A), float16, k = 8, p50 in ms, correct unless noted:

| Experts, size | Request | Scenario | dense-all | dense-conv | gather | binned | split | Ideal |
|---|---|---|---|---|---|---|---|---|
| 32, 1024 x 512 | CPU | decode | 21.1 / 20.8 | 10.3 (inexact) | 18.0 / 18.7 | 17.7 / 17.6 | 20.0 / 20.0 | 4.4 / 4.4 |
| | | prefill 64 | 43.3 / 43.2 | 14.2 (inexact) | not run | 59.3 / 59.1 | 30.6 / 30.6 | 24.3 / 24.4 |
| | GPU | decode | 5.4 / 5.1 | 7.3 / 6.7 | 6.2 / 8.6 | 8.3 / 8.2 | 4.9 / 5.0 | 1.8 / 1.7 |
| | | prefill 64 | 22.7 / 21.7 | 68.9 / 69.2 | no result | 34.5 / 39.9 | 15.2 / 21.2 | 19.1 / 18.4 |
| | NPU | decode | 14.5 / 14.7 | 3.4 / 3.3 | 18.9 / 18.1 | 17.6 / 17.6 | 3.7 / 3.5 | 1.1 / 1.2 |
| | | prefill 64 | 32.5 / 32.7 | 7.0 / 7.0 | not run | 59.1 / 59.2 | 7.7 / 7.7 | 4.3 / 4.5 |
| 256, 256 x 128 | CPU | decode | 11.6 / 11.6 | 4.6 / 4.6 | not run | 6.8 / 7.0 | 9.9 / 10.0 | 0.14 / 0.14 |
| | | prefill 512 | 128 / 128 | 115 / 120 | not run | 35.3 / 35.3 | 33.2 / 33.5 | 14.9 / 14.8 |
| | GPU | decode | 3.7 / 4.1 | 7.5 / 8.8 | not run | 1.3 / 1.3 | 2.9 / 2.9 | 0.21 / 0.22 |
| | | prefill 512 | 54.7 / 54.9 | 256 / 257 | not run | 50.9 / 46.1 | 42.4 / 42.7 | 18.1 / 18.3 |
| | NPU | decode | 7.5 / 8.7 | 1.9 / 1.9 | not run | 6.8 / 6.9 | 2.1 / 2.0 | 0.17 / 0.15 |
| | | prefill 512 | 104 / 103 | 18.3 / 18.3 | not run | 35.2 / 35.2 | 11.8 / 12.0 | 4.5 / 4.5 |

On this phone the Neural Engine is the fastest unit for both sizes, and `graph-dense-conv` the fastest graph
there that needs no host read. Core ML plans 27 of its 34 operations for the Neural Engine, and none of
those of `gather` and `binned`.

[A layer of a published model](#a-layer-of-a-published-model), the first of OLMoE with 402 MB of 8-bit
weights, 2027-01-01, `w8`, two launches each:

| Request | Strategy | 1 token | 16 tokens | Peak | Largest relative error |
|---|---|---|---|---|---|
| NPU | `graph-dense-conv` | 12.5 / 12.4 ms | 15.9 / 15.7 ms | 825 MB | 7.2e-4 |
| CPU | `graph-gather-matmul` | 22.0 / 20.0 ms | not run | 824 MB | 3.3e-3 |
| | `graph-dense-all` | 39.4 / 39.8 ms | 46.6 / 46.6 ms | 1361 MB, 1898 MB with 16 tokens | 3.3e-3 |
| NPU | `graph-gather-matmul --rewrite` | 12.9 / 12.5 ms | 16.1 / 16.0 ms | 827 MB | 7.2e-4 |
| CPU | `graph-gather-matmul --rewrite` | 20.0 / 20.0 ms | 46.5 / 46.8 ms | 823 MB, 1898 MB with 16 tokens | 3.3e-3 |
| GPU | both | killed | killed | over 2098 MB | |

The rows with `--rewrite` are from 2027-01-02. There the graph gathers the chosen matrices, and rustnn computes
convolutions on the Neural Engine and, for 16 tokens on the CPU, every expert.

After the build the process holds 13 MB, and the Neural Engine 403 MB. This chip reads 1024 hidden
values at full speed: with 1040 the layer takes the same 12.5 ms. On the GPU, Core ML widens the 8-bit weights
to float16 while it loads the graph, and iOS ends the process at its limit of 2098 MB.

## 5. AMD GPU (MIGraphX)

```bash
export MIGRAPHX_DYLIB_PATH=/path/to/libmigraphx_c.so    # when it is not on the loader path
cargo test --features migraphx-runtime --test test_top_k
make benchmark-moe MOE_BACKEND=migraphx MOE_ARGS="--device gpu --dim 1024 --hidden 512 --experts 32 --k 8 --tokens 64 --json target/moe-migraphx.json"
make benchmark-moe-granite MOE_BACKEND=migraphx MOE_ARGS="--device gpu --replay-layers 2 --generate none --json target/granite-migraphx-replay.json"
make benchmark-moe-granite MOE_BACKEND=migraphx MOE_ARGS="--device gpu --replay none --generate graph-gather-matmul --keep-graphs --prefill-chunk 1 --json target/granite-migraphx-tokens.json"
make benchmark-moe-granite MOE_BACKEND=migraphx MOE_GRANITE_DIR=target/moe-granite/device MOE_ARGS="--weights mapped --device gpu --replay none --generate graph-decoder --json target/granite-migraphx-decoder.json"
```

`test_top_k` runs MIGraphX only when `MIGRAPHX_DYLIB_PATH` is set. MIGraphX compiles every
graph for seconds to minutes. `--keep-graphs --prefill-chunk 1` builds one decode graph per
layer and uses it for the prompt too; without both, every block evaluation compiles again. The
examples turn on the [program cache](../integration/migraphx.md), so a second run loads the
programs. Results can differ in the last bits between runs; see the limitations there before
reporting a token difference.

### Reference: Radeon 8060S

2026-12-31, Ryzen AI Max+ 395 with its integrated GPU (gfx1151), Ubuntu 26.04, ROCm 10.2.0, MIGraphX 2.19
(tag `rocm-10.2`). One routed layer, float16, k = 8, p50 in ms of two processes, every strategy correct:

| Experts, size | Scenario | dense-all | dense-conv | gather | binned | split | Ideal |
|---|---|---|---|---|---|---|---|
| 32, 1024 x 512 | decode | 0.50 / 0.50 | 0.78 / 0.78 | 0.38 / 0.37 | 0.44 / 0.44 | 0.56 / 0.56 | 0.10 / 0.09 |
| | prefill 64 | 0.56 / 0.56 | 0.83 / 0.88 | 26.6 / 26.7 | 3.0 / 3.0 | 0.61 / 0.60 | 0.53 / 0.52 |
| 256, 256 x 128 | decode | 0.24 / 0.24 | 0.29 / 0.28 | 0.07 / 0.07 | 0.10 / 0.10 | 0.28 / 0.29 | 0.06 / 0.06 |
| | prefill 512 | 2.0 / 1.9 | 2.9 / 2.9 | 12.1 / 12.1 | 1.7 / 1.7 | 0.71 / 0.73 | 0.34 / 0.35 |

MIGraphX `develop` (2.21, commit 5747f4e) is within 0.1 ms of these times, except for `dense-conv` with 32
experts, whose decode takes 0.60 ms there.

For one token `gather` is the fastest form. In a prefill it is the slowest, because it copies a weight block
per token and expert. `binned` avoids the copy and beats `dense-all` with 256 experts, but not with 32.

The Granite model over the three chat turns, at least two processes each, programs from the cache.
"Reference" is the float32 PyTorch trace:

| Run | Tokens of the three turns | Per token | `private_bytes` |
|---|---|---|---|
| `graph-decoder`, 6 layers per graph | turns 1 and 2 equal the reference, turn 3 in some runs | 20 to 23 ms | 3.4 GB |
| `graph-decoder`, 6 layers per graph, `MIGRAPHX_DISABLE_MLIR=1` | equal the reference | 66 to 67 ms | 3.6 GB |
| `graph-dense-all`, float16 | equal the reference | 50 to 52 ms | 8.0 GB |
| `graph-gather-matmul`, float16 | turns 1 and 3 equal, turn 2 for the first 16 of 45 | 49 to 51 ms | 8.0 GB |
| `graph-gather-matmul`, float32 | equal the reference | 59 to 63 ms | 10.4 to 11.1 GB |
| CPU kernel on mapped 8-bit weights, `--threads 8` | turns 1 and 2 equal the reference | 19 to 21 ms | 74 MB |
| CPU kernel, 32 threads (the default here) | turns 1 and 2 equal the reference | 38 to 40 ms | 74 MB |

Whole layers in one graph make the GPU more than twice as fast as one graph per expert block, whose attention
runs on the host. After 18 new prompt tokens its first token takes 60 to 68 ms, the CPU kernel's 102 to
181 ms. Fifteen runs of the decoder gave four different third turns: MIGraphX's MLIR kernels do not repeat bit
for bit ([ROCm/AMDMIGraphX#5734](https://github.com/ROCm/AMDMIGraphX/issues/5734)), and that turn starts at a
near-tie. Without MLIR five runs gave the same tokens. MIGraphX widens the 8-bit weights to float16 when it
compiles, so the programs hold 2.7 GB for 1.3 GB of weights.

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
