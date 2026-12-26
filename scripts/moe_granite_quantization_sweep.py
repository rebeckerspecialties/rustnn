"""Weight-precision sweep for the checkpoint of examples/moe_granite.rs.

Rounds groups of weights (experts, attention, embedding, router) to float16 or to symmetric
integers with one scale per output row or per block of inputs, and compares each setting
with the float32 model on a few prompts: next-token agreement and KL divergence under
teacher forcing, overlap of the selected expert sets, and how far greedy decoding stays
identical. Rounding is to nearest, without calibration; it bounds what a storage format
costs, it is not a tuned quantizer.

Usage: moe_granite_quantization_sweep.py <model-dir> <out.json> <new-tokens>
"""
import json, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_dir, out_path, new_tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
PROMPTS = [
    "What is the capital of France?",
    "Explain in two sentences why the sky is blue.",
    "Write a haiku about autumn rain.",
    "List three safety tips for riding a bicycle at night.",
    "Translate to Spanish: The library opens at nine tomorrow morning.",
    "A train leaves at 3:15 pm and arrives at 5:40 pm. How long is the trip?",
    "Summarize: The city council voted on Tuesday to extend the bike lane network by twelve miles over the next two years, citing a rise in cycling commuters.",
    "Write a Python function that returns the n-th Fibonacci number.",
]

def groups(name):
    if "router" in name: return "router"
    if "experts" in name or "input_linear" in name or "output_linear" in name: return "experts"
    if "embed_tokens" in name or "lm_head" in name: return "embed"
    if "_proj" in name: return "attention"
    return None

params = {n: p for n, p in model.named_parameters() if groups(n)}
original = {n: p.detach().to(torch.bfloat16).clone() for n, p in params.items()}
counts = {}
for n, p in params.items():
    counts[groups(n)] = counts.get(groups(n), 0) + p.numel()
print("parameter counts", counts, flush=True)

def quantize(w, bits, block):
    """Symmetric linear quantization with one scale per output row or per block of inputs."""
    if bits == 16:
        return w.half().float()
    shape = w.shape
    rows = w.reshape(-1, shape[-1])
    if block:
        rows = rows.reshape(-1, block)
    qmax = 2 ** (bits - 1) - 1
    scale = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return ((rows / scale).round().clamp(-qmax, qmax) * scale).reshape(shape)

def apply(config):
    for n, p in params.items():
        w = original[n].float()
        spec = config.get(groups(n))
        p.data.copy_(quantize(w, *spec) if spec else w)

def size_bytes(config):
    total = 0
    for g, c in counts.items():
        spec = config.get(g)
        if not spec: total += c * 2; continue
        bits, block = spec
        total += c * bits / 8
        if bits < 16: total += c / (block or 1024) * 2  # float16 scales
    return int(total)

routes = []
def hook(mod, inp, out):
    routes.append(out[2].sort(dim=-1).values)
for layer in model.model.layers:
    layer.block_sparse_moe.router.register_forward_hook(hook)

def template(prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return tok(text, return_tensors="pt").input_ids

def forced(ids):
    routes.clear()
    with torch.no_grad():
        logits = model(ids).logits[0]
    return logits, torch.stack(routes)  # [layers, tokens, k]

# Baseline: greedy continuations and teacher-forced logits and routes.
apply({})
baseline = []
for prompt in PROMPTS:
    ids = template(prompt)
    with torch.no_grad():
        full = model.generate(ids, max_new_tokens=new_tokens, do_sample=False)
    logits, route = forced(full)
    baseline.append((ids.shape[1], full, logits, route))
    print(repr(tok.decode(full[0, ids.shape[1]:], skip_special_tokens=True)), flush=True)

CONFIGS = {
    "float16 everywhere": dict(experts=(16, 0), attention=(16, 0), embed=(16, 0), router=(16, 0)),
    "int8 per row, everything": dict(experts=(8, 0), attention=(8, 0), embed=(8, 0), router=(8, 0)),
    "int8 per row, router float16": dict(experts=(8, 0), attention=(8, 0), embed=(8, 0), router=(16, 0)),
    "int6 block 32 experts, rest int8": dict(experts=(6, 32), attention=(8, 0), embed=(8, 0), router=(16, 0)),
    "int4 per row experts, rest int8": dict(experts=(4, 0), attention=(8, 0), embed=(8, 0), router=(16, 0)),
    "int4 block 32 experts, rest int8": dict(experts=(4, 32), attention=(8, 0), embed=(8, 0), router=(16, 0)),
    "int4 block 16 experts, rest int8": dict(experts=(4, 16), attention=(8, 0), embed=(8, 0), router=(16, 0)),
    "int4 block 32 everything": dict(experts=(4, 32), attention=(4, 32), embed=(4, 32), router=(4, 32)),
    "int4 block 32 experts+attention, embed int8": dict(experts=(4, 32), attention=(4, 32), embed=(8, 0), router=(16, 0)),
}
results = []
for name, config in CONFIGS.items():
    apply(config)
    agree = total = 0
    kl = 0.0
    overlap = 0.0; route_n = 0
    exact_prefix = []; greedy_same = 0
    for prompt_len, full, logits, route in baseline:
        q_logits, q_route = forced(full)
        sl = slice(prompt_len - 1, full.shape[1] - 1)  # positions predicting generated tokens
        agree += (q_logits[sl].argmax(-1) == logits[sl].argmax(-1)).sum().item()
        total += logits[sl].shape[0]
        p = torch.log_softmax(logits[sl].double(), -1); q = torch.log_softmax(q_logits[sl].double(), -1)
        kl += (p.exp() * (p - q)).sum().item()
        same = (q_route.unsqueeze(-1) == route.unsqueeze(-2)).any(-1).float().mean().item()
        overlap += same; route_n += 1
        with torch.no_grad():
            gen = model.generate(full[:, :prompt_len], max_new_tokens=new_tokens, do_sample=False)
        n = min(gen.shape[1], full.shape[1])
        diff = (gen[0, :n] != full[0, :n]).nonzero()
        first = (diff[0].item() if len(diff) else n) - prompt_len
        exact_prefix.append(first)
        greedy_same += int(len(diff) == 0 and gen.shape[1] == full.shape[1])
    row = dict(config=name, megabytes=round(size_bytes(config) / 1e6),
               forced_top1_agreement=agree / total, mean_kl_nats=kl / total,
               expert_set_overlap=overlap / route_n,
               greedy_identical_prompts=greedy_same, prompts=len(PROMPTS),
               greedy_tokens_before_divergence=exact_prefix)
    results.append(row)
    print(json.dumps(row), flush=True)
json.dump(dict(new_tokens=new_tokens, baseline_megabytes=round(size_bytes({}) / 1e6), counts=counts, results=results), open(out_path, "w"), indent=1)
