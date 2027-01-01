#!/usr/bin/env python3
"""Write one expert layer of a published model as a file for `moe_routed_layer --layer`.

    moe_layer_from_checkpoint.py --config config.json \
        --tensors model-00001-of-00003.safetensors --out layer.safetensors

`--tensors` takes the checkpoint files that hold the embedding and the decoder layers up to the
expert layer. The input is 64 fixed pseudo-random token ids, not text. A smaller file can hold
only those rows of the embedding, in that order, as `<name>.rows`. The script computes the input
of the expert layer with NumPy, rounds the expert weights to 8 bits and stores what the layer
returns for that input, before and after the rounding. The example holds its own reference to
these results.

Each model has its router, its expert and its decoder layer below, after its code in the
`transformers` library. Needs NumPy.
"""
import argparse
import json
import random
import struct
from pathlib import Path

import numpy as np


TOKENS = 64


def e4m3():
    """The value of every 8-bit float with 4 exponent and 3 mantissa bits, without infinities."""
    code = np.arange(256)
    exponent, mantissa = code >> 3 & 15, code & 7
    normal = (1 + mantissa / 8) * 2.0 ** (exponent - 7)
    values = np.where(exponent == 0, mantissa / 8 * 2.0**-6, normal)
    values[code & 127 == 127] = np.nan
    return np.where(code < 128, values, -values).astype(np.float32)


E4M3 = e4m3()
PARTS = ("gate", "up", "down")


class Tensors:
    """Tensors of safetensors files as float32 arrays."""

    def __init__(self, paths):
        self.stored = {}
        for path in paths:
            data = np.memmap(path, mode="r")
            size = struct.unpack("<Q", data[:8].tobytes())[0]
            header = json.loads(data[8 : 8 + size].tobytes())
            header.pop("__metadata__", None)
            for name, entry in header.items():
                first, last = entry["data_offsets"]
                types = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "F8_E4M3": "u1", "U8": "u1"}
                values = data[8 + size + first : 8 + size + last]
                if entry["dtype"] in types:
                    values = values.view(types[entry["dtype"]]).reshape(entry["shape"])
                    self.stored[name] = values, entry["dtype"]

    def __getitem__(self, name, rows=...):
        values, dtype = self.stored[name]
        values = np.array(values[rows])
        if dtype == "BF16":
            return (values.astype(np.uint32) << 16).view(np.float32).reshape(values.shape)
        if dtype == "F8_E4M3":
            return E4M3[values]
        return values.astype(np.float32)

    def embedded(self, name):
        """The embedding of every input token."""
        if f"{name}.rows" in self.stored:
            return self[f"{name}.rows"]
        ids = random.Random(7)
        return self.__getitem__(name, [ids.randrange(200, 50000) for _ in range(TOKENS)])


def softmax(values):
    values = np.exp(values - values.max(-1, keepdims=True))
    return values / values.sum(-1, keepdims=True)


def sigmoid(values):
    return 1 / (1 + np.exp(-values))


def silu(values):
    return values * sigmoid(values)


def rms_norm(values, weight, epsilon):
    return values / np.sqrt((values**2).mean(-1, keepdims=True) + epsilon) * weight


def rotate(values, theta):
    """Rotary position embedding of `[heads, tokens, size]` with positions from 0."""
    _, tokens, size = values.shape
    angles = np.arange(tokens)[:, None] / theta ** (np.arange(0, size, 2) / size)
    angles = np.concatenate([angles, angles], -1)
    first, second = np.split(values, 2, -1)
    return values * np.cos(angles) + np.concatenate([-second, first], -1) * np.sin(angles)


def attention(x, config, tensors, prefix):
    """Causal attention with normalized queries and keys."""
    tokens, heads = len(x), config["num_attention_heads"]
    groups = config.get("num_key_value_heads") or heads
    epsilon = config.get("rms_norm_eps", 1e-5)
    assert config.get("clip_qkv") is None and not config.get("attention_bias")

    def project(name, count, norm=None):
        values = x @ tensors[f"{prefix}.{name}_proj.weight"].T.astype(x.dtype)
        if norm:
            values = rms_norm(values, tensors[f"{prefix}.{norm}.weight"], epsilon)
        return values.reshape(tokens, count, -1).transpose(1, 0, 2)

    theta = config.get("rope_theta", 10000.0)
    q = rotate(project("q", heads, "q_norm"), theta)
    k = np.repeat(rotate(project("k", groups, "k_norm"), theta), heads // groups, 0)
    v = np.repeat(project("v", groups), heads // groups, 0)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1])
    scores[:, np.triu(np.ones((tokens, tokens), bool), 1)] = -np.inf
    mixed = (softmax(scores) @ v).transpose(1, 0, 2).reshape(tokens, -1)
    return mixed @ tensors[f"{prefix}.o_proj.weight"].T.astype(x.dtype)


def olmoe(config, tensors):
    """`OlmoeForCausalLM`: softmax over all experts, then top-k, as it is or renormalized."""
    layer, epsilon = "model.layers.0", config.get("rms_norm_eps", 1e-5)
    x = tensors.embedded("model.embed_tokens.weight").astype(np.float64)
    x = x + attention(
        rms_norm(x, tensors[f"{layer}.input_layernorm.weight"], epsilon),
        config,
        tensors,
        f"{layer}.self_attn",
    )
    x = rms_norm(x, tensors[f"{layer}.post_attention_layernorm.weight"], epsilon)

    def expert(number):
        name = f"{layer}.mlp.experts.{number}"
        return [tensors[f"{name}.{part}_proj.weight"] for part in PARTS]

    renormalized = config.get("norm_topk_prob", False)
    return {
        "x": x,
        "k": config["num_experts_per_tok"],
        "norm": "softmax-then-topk" + ("-renormalized" if renormalized else ""),
        "router": tensors[f"{layer}.mlp.gate.weight"],
        "experts": config["num_experts"],
        "expert": expert,
    }


def causal_convolution(values, weight):
    """Depthwise convolution over the tokens, `weight` being `[channels, width]`."""
    tokens, width = len(values), weight.shape[1]
    padded = np.concatenate([np.zeros((width - 1, values.shape[1])), values])
    return sum(padded[i : i + tokens] * weight[:, i] for i in range(width))


def situ_glu(config):
    a, b = config["activation_situ_beta"], config["activation_situ_linear_beta"]
    return lambda g, u: a * np.tanh(g / a) * sigmoid(g) * b * np.tanh(u / b)


def raon_streams(streams, tensors, prefix, branch):
    """Mixes the parallel residual streams `[tokens, streams, dim]` around `branch`; without
    one, returns the input it would get."""
    tokens, count, _ = streams.shape
    flat = streams.reshape(tokens, -1)
    inverse = 1 / np.sqrt((flat**2).mean(-1, keepdims=True) + 1e-5)

    def select(phi, alpha, offset):
        scores = flat @ tensors[f"{prefix}.{phi}"].T.astype(np.float64) * inverse
        return tensors[f"{prefix}.{alpha}"] * scores + tensors[f"{prefix}.{offset}"]

    taken = np.einsum("tn,tnc->tc", sigmoid(select("phi_pre", "alpha_pre", "b_pre")), streams)
    if branch is None:
        return taken
    # An orthonormal basis of the directions that leave the mean of the streams alone.
    basis = np.zeros((count, count - 1))
    for k in range(1, count):
        basis[:k, k - 1], basis[k, k - 1] = 1, -k
        basis[:, k - 1] /= np.sqrt(k * (k + 1))
    change = select("res.phi_z", "res.alpha_z", "res.b_z").reshape(tokens, count - 1, count - 1)
    change = basis @ change @ basis.T
    center = (np.eye(count) + 1 / count) / 2
    excess = np.maximum((-change / center).max((1, 2), keepdims=True), 0)
    share = sigmoid(tensors[f"{prefix}.res.eta"].astype(np.float64))
    mixing = (1 - share) * np.eye(count) + share * (center + change / (1 + excess))
    written = 2 * sigmoid(select("phi_post", "alpha_post", "b_post"))
    return mixing @ streams + written[..., None] * branch(taken)[:, None]


def raon_attention(x, config, tensors, prefix):
    """Raon Delta Attention: a recurrent state per head, decayed and corrected at every token."""
    tokens, rda = len(x), config["rda_config"]
    heads, size = rda["num_heads"], rda["head_dim"]

    def project(name, values=x):
        return values @ tensors[f"{prefix}.{name}.weight"].T.astype(np.float64)

    def convolved(name):
        weight = tensors[f"{prefix}.{name}_conv1d.weight"]
        mixed = silu(causal_convolution(project(f"{name}_proj"), weight))
        return mixed.reshape(tokens, heads, size)

    def unit(values):
        return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-6)

    q, k, v = unit(convolved("q")) / np.sqrt(size), unit(convolved("k")), convolved("v")
    decay = project("f_b_proj", project("f_a_proj")) + tensors[f"{prefix}.dt_bias"]
    decay = np.exp(tensors[f"{prefix}.A_log"])[:, None] * decay.reshape(tokens, heads, size)
    keep = np.exp(rda["gate_lower_bound"] * sigmoid(decay))
    write = project("b_proj")
    beta = sigmoid(write)
    v = v * (sigmoid(write + project("rda_w_proj")) / beta)[..., None]
    state, out = np.zeros((heads, size, size)), np.zeros((tokens, heads, size))
    for t in range(tokens):
        state = state * keep[t][:, None]
        error = v[t] - np.einsum("hvk,hk->hv", state, k[t])
        state = state + beta[t][:, None, None] * error[..., None] * k[t][:, None]
        out[t] = np.einsum("hvk,hk->hv", state, q[t])
    out = rms_norm(out, tensors[f"{prefix}.o_norm.weight"], config["rms_norm_eps"])
    return project("o_proj", out.reshape(tokens, -1) * sigmoid(project("g_proj")))


def raon(config, tensors):
    """`Raon1MiniForCausalLM`: sigmoid scores with a bias for the selection, a shared expert."""
    epsilon, activation = config["rms_norm_eps"], situ_glu(config)
    x = tensors.embedded("model.embed_tokens.weight").astype(np.float64)
    streams = np.repeat(x[:, None], config["raon_mhc_streams"], 1)
    dense = [tensors[f"model.layers.0.mlp.{part}_proj.weight"] for part in PARTS]
    for layer in ("model.layers.0", "model.layers.1"):

        def attend(x):
            x = rms_norm(x, tensors[f"{layer}.input_layernorm.weight"], epsilon)
            return raon_attention(x, config, tensors, f"{layer}.self_attn")

        def normalized(x):
            return rms_norm(x, tensors[f"{layer}.post_attention_layernorm.weight"], epsilon)

        streams = raon_streams(streams, tensors, f"{layer}.self_attn_raon_mhc", attend)
        if layer.endswith("0"):
            feed = lambda x: feed_forward(normalized(x), dense, activation)
            streams = raon_streams(streams, tensors, f"{layer}.mlp_raon_mhc", feed)
    x = normalized(raon_streams(streams, tensors, f"{layer}.mlp_raon_mhc", None))

    def expert(number):
        parts = []
        for part in PARTS:
            name = f"{layer}.moe.experts.{number}.{part}_proj.weight"
            # One power of two for every 32 values of a row.
            scale = 2.0 ** (tensors[f"{name}_scale_inv"] - 127)
            parts.append(tensors[name] * np.repeat(scale, 32, 1).astype(np.float32))
        return parts

    return {
        "x": x,
        "k": config["num_experts_per_token"],
        "norm": "sigmoid-then-topk-renormalized",
        "router": tensors[f"{layer}.moe.gate.weight"],
        "selection_bias": tensors[f"{layer}.moe.gate.e_score_correction_bias"],
        "experts": config["num_experts"],
        "expert": expert,
        "shared": [tensors[f"{layer}.moe.shared_experts.{part}_proj.weight"] for part in PARTS],
        "activation": activation,
        "metadata": {
            "activation": "situ-glu",
            "situ_gate": config["activation_situ_beta"],
            "situ_up": config["activation_situ_linear_beta"],
        },
    }


def gated_delta_net(x, config, tensors, prefix):
    """Linear attention with the gated delta rule: a recurrent state per value head."""
    tokens, heads = len(x), config["linear_num_value_heads"]
    key_heads, size = config["linear_num_key_heads"], config["linear_key_head_dim"]

    def project(name):
        return x @ tensors[f"{prefix}.{name}.weight"].T.astype(np.float64)

    def unit(values):
        return values / np.sqrt((values**2).sum(-1, keepdims=True) + 1e-6)

    mixed = causal_convolution(project("in_proj_qkv"), tensors[f"{prefix}.conv1d.weight"][:, 0])
    q, k, v = np.split(silu(mixed), [key_heads * size, 2 * key_heads * size], -1)
    q, k = (
        np.repeat(unit(part.reshape(tokens, key_heads, size)), heads // key_heads, 1)
        for part in (q, k)
    )
    v = v.reshape(tokens, heads, -1)
    step = np.logaddexp(0, project("in_proj_a") + tensors[f"{prefix}.dt_bias"])
    keep = np.exp(-np.exp(tensors[f"{prefix}.A_log"].astype(np.float64)) * step)
    beta = sigmoid(project("in_proj_b"))
    state, out = np.zeros((heads, size, v.shape[-1])), np.zeros(v.shape)
    for t in range(tokens):
        state = state * keep[t][:, None, None]
        error = (v[t] - np.einsum("hkv,hk->hv", state, k[t])) * beta[t][:, None]
        state = state + k[t][..., None] * error[:, None]
        out[t] = np.einsum("hkv,hk->hv", state, q[t] / np.sqrt(size))
    out = rms_norm(out, tensors[f"{prefix}.norm.weight"], config["rms_norm_eps"])
    gate = {"sigmoid": sigmoid, "silu": silu}[config.get("output_gate_type") or "silu"]
    out = out.reshape(tokens, -1) * gate(project("in_proj_z"))
    return out @ tensors[f"{prefix}.out_proj.weight"].T.astype(np.float64)


def hyper_connection(streams, tensors, prefix, epsilon):
    """The mix of the residual streams `[tokens, streams, dim]` that a block reads, and how much
    of its result goes back to each stream."""
    tokens, count, dim = streams.shape
    normed = rms_norm(streams, 1.0, epsilon).reshape(tokens, -1)
    normed = normed * (1 + tensors[f"{prefix}.hc_norm.weight"].astype(np.float64))

    def project(name, values):
        return values @ tensors[f"{prefix}.{name}.weight"].T.astype(np.float64)

    share = silu(project("input_mix_weight_down", normed) / count)
    share = sigmoid(project("input_mix_weight_up", share))
    back = 2 * sigmoid(project("block_inject_weight", normed) / count)
    return (share * normed).reshape(tokens, count, dim).mean(1), back


def qwen4_moe(config, tensors):
    """`Qwen4MoeForCausalLM`: softmax, top-k, renormalized, and a shared expert with a gate."""
    config = config.get("text_config", config)
    layer, epsilon = "model.language_model.layers.0", config["rms_norm_eps"]
    assert config["layer_types"][0] == "linear_attention" and 1 not in config["ple_layer_ids"]
    x = tensors.embedded("model.language_model.embed_tokens.weight").astype(np.float64)
    streams = np.repeat(x[:, None], config["hc_count"], 1)
    x, back = hyper_connection(streams, tensors, f"{layer}.attn_hyper_connection", epsilon)
    change = gated_delta_net(x, config, tensors, f"{layer}.linear_attn")
    streams = streams + change[:, None] * back[..., None]
    x, _ = hyper_connection(streams, tensors, f"{layer}.mlp_hyper_connection", epsilon)

    def expert(number):
        gate_up = tensors.__getitem__(f"{layer}.mlp.experts.gate_up_proj", number)
        return [
            *np.split(gate_up, 2),
            tensors.__getitem__(f"{layer}.mlp.experts.down_proj", number),
        ]

    renormalized = config.get("norm_topk_prob", True)
    return {
        "x": x,
        "k": config["num_experts_per_tok"],
        "norm": "softmax-then-topk" + ("-renormalized" if renormalized else ""),
        "router": tensors[f"{layer}.mlp.gate.weight"],
        "experts": config["num_experts"],
        "expert": expert,
        "shared": [tensors[f"{layer}.mlp.shared_expert.{part}_proj.weight"] for part in PARTS],
        "shared_router": tensors[f"{layer}.mlp.shared_expert_gate.weight"][0],
    }


MODELS = {"olmoe": olmoe, "raon1_mini": raon, "qwen4_moe": qwen4_moe}


def route(x, layer):
    """Expert ids, largest score first, mixing weights, and the smallest margin of a choice."""
    logits = x.astype(np.float64) @ layer["router"].T
    k, norm = layer["k"], layer["norm"]
    scores = shares = sigmoid(logits) if norm.startswith("sigmoid") else softmax(logits)
    if "selection_bias" in layer:
        scores = shares + layer["selection_bias"]
    elif norm.startswith("softmax"):
        scores = logits
    ids = np.argsort(-scores, -1, kind="stable")[:, : k + 1]
    ranked = np.take_along_axis(scores, ids, -1)
    ids = ids[:, :k]
    weights = np.take_along_axis(shares, ids, -1)
    if norm.endswith("-renormalized"):
        weights = weights / weights.sum(-1, keepdims=True)
    return ids, weights, (ranked[:, k - 1] - ranked[:, k]).min()


def feed_forward(x, parts, activation):
    gate, up, down = (part.T.astype(np.float64) for part in parts)
    return activation(x @ gate, x @ up) @ down


def rounded(rows):
    """`[outputs, inputs]` as int8 and one scale per output, a float16 value."""
    largest = np.maximum(np.abs(rows).max(-1), 1e-4)
    scale = (largest / np.float32(127)).astype(np.float16).astype(np.float32)
    stored = np.clip(np.round(rows / scale[..., None]), -127, 127).astype(np.int8)
    return stored, scale


def write(path, tensors, metadata):
    names = {"float32": "F32", "int32": "I32", "int8": "I8"}
    header, position = {"__metadata__": {k: str(v) for k, v in metadata.items()}}, 0
    for name, values in tensors.items():
        header[name] = {
            "dtype": names[values.dtype.name],
            "shape": values.shape,
            "data_offsets": [position, position + values.nbytes],
        }
        position += values.nbytes
    header = json.dumps(header).encode()
    header += b" " * (-len(header) % 8)
    with open(path, "xb") as file:
        file.write(struct.pack("<Q", len(header)) + header)
        for values in tensors.values():
            file.write(np.ascontiguousarray(values).data)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, type=Path, help="config.json of the model")
    parser.add_argument("--tensors", required=True, type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path, help="must not exist")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["model_type"] not in MODELS:
        parser.error(f"no layer description for {config['model_type']}: {', '.join(MODELS)}")
    layer = MODELS[config["model_type"]](config, Tensors(args.tensors))
    activation = layer.get("activation", lambda g, u: silu(g) * u)
    x = layer["x"].astype(np.float32)
    ids, weights, margin = route(x, layer)
    exact, y = np.zeros(x.shape), np.zeros(x.shape)
    tensors = {
        "router": np.ascontiguousarray(layer["router"].T),
        "x": x,
        "ids": ids.astype(np.int32),
        "weights": weights.astype(np.float32),
    }
    sizes = {"experts": layer["experts"], "k": layer["k"], "dim": x.shape[1]}
    if "selection_bias" in layer:
        tensors["selection_bias"] = layer["selection_bias"]

    def add(parts, tokens, shares):
        """Rounds the matrices of an expert and adds its output for `tokens`."""
        stored = [rounded(part) for part in parts]
        widened = [values * scale[:, None] for values, scale in stored]
        for total, parts in ((exact, parts), (y, widened)):
            total[tokens] += shares[:, None] * feed_forward(x[tokens], parts, activation)
        return stored

    experts = []
    for number in range(layer["experts"]):
        tokens, slots = np.nonzero(ids == number)
        experts.append(add(layer["expert"](number), tokens, weights[tokens, slots]))
    groups = [("", experts)]
    if "shared" in layer:
        shares = np.ones(len(x))
        if "shared_router" in layer:
            tensors["shared.router"] = layer["shared_router"]
            shares = sigmoid(x.astype(np.float64) @ layer["shared_router"])
        groups.append(("shared.", [add(layer["shared"], np.arange(len(x)), shares)]))
        sizes["shared_hidden"] = len(layer["shared"][0])
    tensors |= {"y": y.astype(np.float32), "y_unrounded": exact.astype(np.float32)}
    for prefix, group in groups:
        for index, part in enumerate(PARTS):
            tensors[f"{prefix}{part}"] = np.stack([expert[index][0] for expert in group])
            scales = np.stack([expert[index][1] for expert in group])
            tensors[f"{prefix}{part}.row_scale"] = scales
    hidden = sizes["hidden"] = tensors["gate"].shape[1]
    metadata = {"model": config["model_type"], "norm": layer["norm"], **layer.get("metadata", {})}
    write(args.out, tensors, {**metadata, **sizes})
    change = np.abs(y - exact).max() / np.abs(exact).max()
    print(
        f"{args.out}: {len(experts)} experts, k {layer['k']}, {x.shape[1]} x {hidden}, {len(x)}"
        f" tokens that use {len(np.unique(ids))} experts\ninput up to {np.abs(x).max():.3g}, output"
        f" up to {np.abs(exact).max():.3g}, rounding changes it by {change:.1e}; shares of a token"
        f" sum to {weights.sum(-1).min():.2f} to {weights.sum(-1).max():.2f}; smallest selection"
        f" margin {margin:.1e}"
    )


if __name__ == "__main__":
    main()
