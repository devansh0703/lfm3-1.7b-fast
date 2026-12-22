"""Evaluate asymmetric / group-32 quantization variants against bf16 gold."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors import safe_open

from paths import model_snapshot
SNAP = model_snapshot()
PROMPTS = [
    "The capital of France is",
    "Explain in one sentence why the sky is blue.",
    "Write a Python function that returns the sum of two numbers.",
    "Once upon a time,",
    "Question: What is 17 * 24?\nAnswer:",
]

@torch.no_grad()
def sym_quant_(w, bits, group, clip=1.0):
    N, K = w.shape
    wf = w.float().view(N, K // group, group)
    qmax = (1 << (bits - 1)) - 1
    amax = wf.abs().amax(dim=-1, keepdim=True) * clip
    scale = amax.clamp_min(1e-8) / qmax
    q = torch.round(wf / scale).clamp_(-qmax - 1, qmax)
    w.copy_((q * scale).view(N, K).to(w.dtype))

@torch.no_grad()
def asym_quant_(w, bits, group, clip=1.0):
    N, K = w.shape
    wf = w.float().view(N, K // group, group)
    qmax = (1 << bits) - 1
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    mid = (mx + mn) / 2
    rng = (mx - mn).clamp_min(1e-8) * clip
    scale = rng / qmax
    lo = mid - rng / 2
    q = torch.round((wf - lo) / scale).clamp_(0, qmax)
    w.copy_((q * scale + lo).view(N, K).to(w.dtype))

@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(SNAP)
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    linears = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name != "lm_head":
            linears.append((mod, name + ".weight", name + ".weight"))
    linears.append((model.model.embed_tokens, "model.embed_tokens.weight", "model.embed_tokens.weight"))
    sf = safe_open(SNAP + "/model.safetensors", framework="pt", device="cpu")
    inputs = [tok(p, return_tensors="pt")["input_ids"].to("cuda") for p in PROMPTS]
    with torch.no_grad():
        gold = [model(x, use_cache=False).logits[0, -1].float() for x in inputs]

    configs = [
        ("sym4_g32", lambda w: sym_quant_(w, 4, 32)),
        ("asym4_g128", lambda w: asym_quant_(w, 4, 128)),
        ("asym4_g64", lambda w: asym_quant_(w, 4, 64)),
        ("asym4_g32", lambda w: asym_quant_(w, 4, 32)),
        ("asym4_g32_keepembed", "keepembed"),
        ("asym4_g64_keepembed", "keepembed64"),
        ("sym4_g128_clip0.8", lambda w: sym_quant_(w, 4, 128, 0.8)),
    ]
    for cname, fn in configs:
        for mod, key, mname in linears:
            if fn in ("keepembed", "keepembed64") and "embed_tokens" in mname:
                continue
            if fn == "keepembed":
                asym_quant_(mod.weight.data, 4, 32)
            elif fn == "keepembed64":
                asym_quant_(mod.weight.data, 4, 64)
            else:
                fn(mod.weight.data)
        with torch.no_grad():
            outs = [model(x, use_cache=False).logits[0, -1].float() for x in inputs]
        top1 = 0; kl = 0.0; mad = 0.0; total = 0
        for g, o in zip(gold, outs):
            top1 += int(g.argmax() == o.argmax())
            p = F.softmax(g, -1); lp = F.log_softmax(o, -1); lq = F.log_softmax(g, -1)
            kl += float((p * (lq - lp)).sum())
            mad += float((g - o).abs().mean())
            total += 1
        with torch.no_grad():
            x = inputs[0]; gen = []
            for _ in range(24):
                out = model(x, use_cache=False)
                nt = int(out.logits[0, -1].argmax())
                gen.append(nt)
                x = torch.cat([x, torch.tensor([[nt]], device="cuda")], dim=1)
        print(f"{cname:22s} top1 {top1}/{total}  mabsdiff {mad/total:.4f}  KL {kl/total:.5f}  gen0={tok.decode(gen)[:90]!r}", flush=True)
        for mod, key, mname in linears:
            mod.weight.data.copy_(sf.get_tensor(key).to(mod.weight.device))
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
