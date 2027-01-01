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
                types = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}
                values = data[8 + size + first : 8 + size + last]
                if entry["dtype"] in types:
                    values = values.view(types[entry["dtype"]]).reshape(entry["shape"])
                    self.stored[name] = values, entry["dtype"]

    def __getitem__(self, name, rows=slice(None)):
        values, dtype = self.stored[name]
        values = np.array(values[rows])
        if dtype == "BF16":
            return (values.astype(np.uint32) << 16).view(np.float32)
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


def silu(values):
    return values / (1 + np.exp(-values))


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
    experts = range(config["num_experts"])

    def part(name):
        return np.stack([tensors[f"{layer}.mlp.experts.{e}.{name}_proj.weight"] for e in experts])

    renormalized = config.get("norm_topk_prob", False)
    return {
        "x": x,
        "k": config["num_experts_per_tok"],
        "norm": "softmax-then-topk" + ("-renormalized" if renormalized else ""),
        "router": tensors[f"{layer}.mlp.gate.weight"],
        "gate": part("gate"),
        "up": part("up"),
        "down": part("down"),
    }


MODELS = {"olmoe": olmoe}


def route(x, router, k, norm):
    """Expert ids, largest score first, and mixing weights."""
    scores = x.astype(np.float64) @ router.T
    probabilities = softmax(scores)
    ids = np.argsort(-scores, -1, kind="stable")[:, :k]
    weights = np.take_along_axis(probabilities, ids, -1)
    if norm.endswith("-renormalized"):
        weights = weights / weights.sum(-1, keepdims=True)
    return ids, weights


def mix(x, ids, weights, gate, up, down):
    y = np.zeros_like(x, dtype=np.float64)
    for token, (experts, shares) in enumerate(zip(ids, weights)):
        for expert, share in zip(experts, shares):
            v = x[token].astype(np.float64)
            y[token] += share * (down[expert] @ (silu(gate[expert] @ v) * (up[expert] @ v)))
    return y


def rounded(rows):
    """`[experts, outputs, inputs]` as int8 and one scale per output, a float16 value."""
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
    x = layer["x"].astype(np.float32)
    ids, weights = route(x, layer["router"], layer["k"], layer["norm"])
    parts = {name: layer[name] for name in ("gate", "up", "down")}
    exact = mix(x, ids, weights, **parts)
    stored = {name: rounded(rows) for name, rows in parts.items()}
    widened = {name: values * scale[..., None] for name, (values, scale) in stored.items()}
    y = mix(x, ids, weights, **widened)
    experts, hidden, dim = layer["gate"].shape
    tensors = {
        "router": np.ascontiguousarray(layer["router"].T),
        "x": x,
        "ids": ids.astype(np.int32),
        "weights": weights.astype(np.float32),
        "y": y.astype(np.float32),
        "y_unrounded": exact.astype(np.float32),
    }
    for name, (values, scale) in stored.items():
        tensors[name] = values
        tensors[f"{name}.row_scale"] = scale
    sizes = {"experts": experts, "k": layer["k"], "dim": dim, "hidden": hidden}
    write(args.out, tensors, {"model": config["model_type"], "norm": layer["norm"], **sizes})
    change = np.abs(y - exact).max() / np.abs(exact).max()
    scores = np.sort(x.astype(np.float64) @ layer["router"].T, -1)
    print(
        f"{args.out}: {experts} experts, k {layer['k']}, {dim} x {hidden}, {len(x)} tokens that use"
        f" {len(np.unique(ids))} experts\ninput up to {np.abs(x).max():.3g}, output up to"
        f" {np.abs(exact).max():.3g}, rounding changes it by {change:.1e}; shares of a token sum to"
        f" {weights.sum(-1).min():.2f} to {weights.sum(-1).max():.2f}; smallest selection margin"
        f" {(scores[:, -layer['k']] - scores[:, -layer['k'] - 1]).min():.1e}"
    )


if __name__ == "__main__":
    main()
