"""Reference trace for examples/moe_granite.rs.

Runs a GraniteMoe checkpoint in float32 with transformers and records the prompt ids, the
greedy token ids, the next-token logits and, for every forward call and layer, the MoE block
input, output, expert ids and routing weights.

Usage: moe_granite_reference_trace.py <model-dir> <out-dir> <new-tokens> <prompt>
Writes <out-dir>/granite_trace.safetensors and <out-dir>/granite_trace.json.
"""
import json, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors.torch import save_file

model_dir, out_dir, new_tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
prompt = sys.argv[4]
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt").input_ids
calls = []  # one entry per forward call: per layer dict
cur = {}
def router_hook(layer):
    def hook(mod, inp, out):
        logits, weights, index = out
        srt = logits.sort(dim=-1, descending=True).values
        k = index.shape[-1]
        cur.setdefault(layer, {}).update(ids=index.int().clone(), weights=weights.float().clone(),
                                         margin=(srt[:, k - 1] - srt[:, k]).min().item())
    return hook
def moe_hook(layer):
    def hook(mod, inp, out):
        cur.setdefault(layer, {}).update(x=inp[0].reshape(-1, inp[0].shape[-1]).clone(),
                                         y=out.reshape(-1, out.shape[-1]).clone())
    return hook
for i, layer in enumerate(model.model.layers):
    layer.block_sparse_moe.router.register_forward_hook(router_hook(i))
    layer.block_sparse_moe.register_forward_hook(moe_hook(i))

generated, logits_trace = [], []
with torch.no_grad():
    out = model(ids, use_cache=True)
    calls.append(cur); cur = {}
    past = out.past_key_values if hasattr(out, "past_key_values") else out.cache
    for step in range(new_tokens):
        last = out.logits[0, -1]
        logits_trace.append(last.clone())
        nxt = int(last.argmax())
        generated.append(nxt)
        if step + 1 == new_tokens:
            break
        out = model(torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        past = out.past_key_values if hasattr(out, "past_key_values") else out.cache
        calls.append(cur); cur = {}

tensors = {"prompt_ids": ids[0].int(), "generated_ids": torch.tensor(generated, dtype=torch.int32),
           "step_logits": torch.stack(logits_trace)}
margins = []
for c, call in enumerate(calls):
    for l, d in call.items():
        tensors[f"call{c}.layer{l}.ids"] = d["ids"]
        tensors[f"call{c}.layer{l}.weights"] = d["weights"]
        tensors[f"call{c}.layer{l}.x"] = d["x"]
        tensors[f"call{c}.layer{l}.y"] = d["y"]
        margins.append(d["margin"])
save_file({k: v.contiguous() for k, v in tensors.items()}, f"{out_dir}/granite_trace.safetensors")
top2 = torch.stack(logits_trace).sort(dim=-1, descending=True).values
meta = {"prompt": prompt, "templated": text, "prompt_ids": ids[0].tolist(), "generated_ids": generated,
        "generated_text": tok.decode(generated), "calls": len(calls),
        "min_router_margin": min(margins), "token_margins": (top2[:, 0] - top2[:, 1]).tolist(),
        "torch": torch.__version__}
json.dump(meta, open(f"{out_dir}/granite_trace.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
