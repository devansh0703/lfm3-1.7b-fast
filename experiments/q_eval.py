"""Evaluate fake-quantization quality (int4 vs int3, group sizes) against bf16 gold outputs."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os, torch, torch.nn.functional as F, time
from transformers import AutoTokenizer, AutoModelForCausalLM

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
def fake_quant_(w, bits, group):
    N, K = w.shape
    wf = w.float().view(N, K // group, group)
    qmax = (1 << (bits - 1)) - 1
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / qmax
    q = torch.round(wf / scale).clamp_(-qmax - 1, qmax)
    wf = (q * scale).view(N, K)
    w.copy_(wf.to(w.dtype))

@torch.no_grad()
def main():
    from safetensors import safe_open
    tok = AutoTokenizer.from_pretrained(SNAP)
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    # collect (module, safetensors key) pairs; skip tied lm_head
    linears = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name != "lm_head":
            linears.append((mod, name + ".weight"))
    linears.append((model.model.embed_tokens, "model.embed_tokens.weight"))
    print("quantized tensors:", len(linears))
    sf = safe_open(SNAP + "/model.safetensors", framework="pt", device="cpu")
    inputs = [tok(p, return_tensors="pt")["input_ids"].to("cuda") for p in PROMPTS]
    with torch.no_grad():
        gold = [model(x, use_cache=False).logits[0, -1].float() for x in inputs]

    configs = [(4, 128), (4, 64), (3, 128), (3, 64), (3, 32)]
    for bits, group in configs:
        for mod, key in linears:
            fake_quant_(mod.weight.data, bits, group)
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
        print(f"bits={bits} G={group}: top1 {top1}/{total}  mabsdiff {mad/total:.4f}  KL {kl/total:.5f}  gen0={tok.decode(gen)!r}", flush=True)
        for mod, key in linears:
            mod.weight.data.copy_(sf.get_tensor(key).to(mod.weight.device))
        torch.cuda.empty_cache()

    # gold gen
    with torch.no_grad():
        x = inputs[0]; gen = []
        for _ in range(24):
            nt = int(model(x, use_cache=False).logits[0, -1].argmax())
            gen.append(nt); x = torch.cat([x, torch.tensor([[nt]], device="cuda")], dim=1)
    print("bf16 gold gen0:", repr(tok.decode(gen)))

if __name__ == "__main__":
    main()
