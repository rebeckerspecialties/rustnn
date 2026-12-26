"""Reference trace for examples/moe_granite.rs.

Runs a GraniteMoe checkpoint in float32 with transformers and records the prompt ids, the
greedy token ids, the next-token logits and, for every forward call and layer, the MoE block
input, output, expert ids and routing weights.

Usage: moe_granite_reference_trace.py <model-dir> <out-dir> <new-tokens> <prompt> [<prompt> ...]
Each further prompt is another user turn of the same conversation, traced on token ids only.
Writes <out-dir>/granite_trace.safetensors and <out-dir>/granite_trace.json.
"""
import json, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors.torch import save_file

model_dir, out_dir, new_tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
prompts = sys.argv[4:]
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()


def template(messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text, tok(text, return_tensors="pt").input_ids


messages = [{"role": "user", "content": prompts[0]}]
text, ids = template(messages)
calls = []  # one entry per forward call of the first turn: a dict per layer
cur = {}
recording = True


def router_hook(layer):
    def hook(mod, inp, out):
        if not recording:
            return
        logits, weights, index = out
        srt = logits.sort(dim=-1, descending=True).values
        k = index.shape[-1]
        cur.setdefault(layer, {}).update(
            ids=index.int().clone(),
            weights=weights.float().clone(),
            margin=(srt[:, k - 1] - srt[:, k]).min().item(),
        )

    return hook


def moe_hook(layer):
    def hook(mod, inp, out):
        if not recording:
            return
        cur.setdefault(layer, {}).update(
            x=inp[0].reshape(-1, inp[0].shape[-1]).clone(),
            y=out.reshape(-1, out.shape[-1]).clone(),
        )

    return hook


for i, layer in enumerate(model.model.layers):
    layer.block_sparse_moe.router.register_forward_hook(router_hook(i))
    layer.block_sparse_moe.register_forward_hook(moe_hook(i))

# First turn: one forward call per token with the cache, every MoE block recorded.
# Generation stops after the end-of-sequence token or `new_tokens` tokens.
generated, logits_trace = [], []
with torch.no_grad():
    out = model(ids, use_cache=True)
    calls.append(cur)
    cur = {}
    while True:
        last = out.logits[0, -1]
        logits_trace.append(last.clone())
        nxt = int(last.argmax())
        generated.append(nxt)
        if nxt == tok.eos_token_id or len(generated) == new_tokens:
            break
        out = model(torch.tensor([[nxt]]), past_key_values=out.past_key_values, use_cache=True)
        calls.append(cur)
        cur = {}
recording = False

tensors = {
    "prompt_ids": ids[0].int(),
    "generated_ids": torch.tensor(generated, dtype=torch.int32),
    "step_logits": torch.stack(logits_trace),
}
margins = []
for c, call in enumerate(calls):
    for l, d in call.items():
        tensors[f"call{c}.layer{l}.ids"] = d["ids"]
        tensors[f"call{c}.layer{l}.weights"] = d["weights"]
        tensors[f"call{c}.layer{l}.x"] = d["x"]
        tensors[f"call{c}.layer{l}.y"] = d["y"]
        margins.append(d["margin"])

# Every turn, the first included: prompt ids of the whole conversation and greedy ids.
turns = [(text, ids[0].tolist(), generated)]
for prompt in prompts[1:]:
    reply = tok.decode([t for t in turns[-1][2] if t != tok.eos_token_id], skip_special_tokens=True)
    messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": prompt}]
    text, ids = template(messages)
    with torch.no_grad():
        full = model.generate(ids, max_new_tokens=new_tokens, do_sample=False)
    turns.append((text, ids[0].tolist(), full[0, ids.shape[1] :].tolist()))
for t, (_, prompt_ids, generated_ids) in enumerate(turns):
    tensors[f"turn{t}.prompt_ids"] = torch.tensor(prompt_ids, dtype=torch.int32)
    tensors[f"turn{t}.generated_ids"] = torch.tensor(generated_ids, dtype=torch.int32)

save_file({k: v.contiguous() for k, v in tensors.items()}, f"{out_dir}/granite_trace.safetensors")
top2 = torch.stack(logits_trace).sort(dim=-1, descending=True).values
meta = {
    "prompts": prompts,
    "turns": [
        {"templated": text, "prompt_ids": p, "generated_ids": g, "generated_text": tok.decode(g)}
        for text, p, g in turns
    ],
    "first_turn_calls": len(calls),
    "min_router_margin": min(margins),
    "first_turn_token_margins": (top2[:, 0] - top2[:, 1]).tolist(),
    "torch": torch.__version__,
}
json.dump(meta, open(f"{out_dir}/granite_trace.json", "w"), indent=1)
print(json.dumps({k: v for k, v in meta.items() if k != "turns"}, indent=1))
for turn in meta["turns"]:
    print(len(turn["prompt_ids"]), "prompt tokens ->", repr(turn["generated_text"]))
