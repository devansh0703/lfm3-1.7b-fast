"""Held-out perplexity: zero-point int4 and fp8-scale variants."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors import safe_open
from awq_eval import sym_quant_, asym_quant_
from ppl_eval import VAL_TEXT
from paths import model_snapshot
SNAP = model_snapshot()

@torch.no_grad()
def zp_quant_(w, bits, group):
    N, K = w.shape
    wf = w.float().view(N, K // group, group)
    qmax = (1 << bits) - 1
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    scale = ((mx - mn).clamp_min(1e-8) / qmax)
    zp = torch.round(-mn / scale).clamp_(0, qmax)
    q = torch.round(wf / scale + zp).clamp_(0, qmax)
    w.copy_(((q - zp) * scale).view(N, K).to(w.dtype))

@torch.no_grad()
def asym_fp8_quant_(w, bits, group):
    N, K = w.shape
    wf = w.float().view(N, K // group, group)
    qmax = (1 << bits) - 1
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    mid = (mx + mn) / 2
    rng = (mx - mn).clamp_min(1e-8)
    scale = rng / qmax
    lo = mid - rng / 2
    # quantize scale/lo to fp8 e4m3 then dequant
    s8 = scale.to(torch.float8_e4m3fn).float()
    l8 = lo.to(torch.float8_e4m3fn).float()
    q = torch.round((wf - l8) / s8.clamp_min(1e-8)).clamp_(0, qmax)
    w.copy_((q * s8 + l8).view(N, K).to(w.dtype))

@torch.no_grad()
def zp_fp8scale_quant_(w, bits, group):
    N, K = w.shape
    wf = w.float().view(N, K // group, group)
    qmax = (1 << bits) - 1
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    scale = (mx - mn).clamp_min(1e-8) / qmax
    s8 = scale.to(torch.float8_e4m3fn).float().clamp_min(1e-8)
    zp = torch.round(-mn / s8).clamp_(0, qmax)
    q = torch.round(wf / s8 + zp).clamp_(0, qmax)
    w.copy_(((q - zp) * s8).view(N, K).to(w.dtype))

@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(SNAP)
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    sf = safe_open(SNAP + "/model.safetensors", framework="pt", device="cpu")
    layer_types = model.config.layer_types
    ids = tok(VAL_TEXT, return_tensors="pt")["input_ids"][0][:1024].view(1, -1).to("cuda")

    def restore():
        for i, layer in enumerate(model.model.layers):
            p = f"model.layers.{i}"
            for nm in ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"]:
                getattr(layer, nm).weight.data.copy_(sf.get_tensor(f"{p}.{nm}.weight").to("cuda"))
            for nm in ["w1", "w2", "w3"]:
                getattr(layer.feed_forward, nm).weight.data.copy_(sf.get_tensor(f"{p}.feed_forward.{nm}.weight").to("cuda"))
            if layer_types[i] == "conv":
                layer.conv.in_proj.weight.data.copy_(sf.get_tensor(f"{p}.conv.in_proj.weight").to("cuda"))
                layer.conv.out_proj.weight.data.copy_(sf.get_tensor(f"{p}.conv.out_proj.weight").to("cuda"))
            else:
                for nm in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]:
                    getattr(layer.self_attn, nm).weight.data.copy_(sf.get_tensor(f"{p}.self_attn.{nm}.weight").to("cuda"))
                for nm in ["q_norm", "k_norm"]:
                    getattr(layer.self_attn, nm).weight.data.copy_(sf.get_tensor(f"{p}.self_attn.{nm}.weight").to("cuda"))
        model.model.embed_tokens.weight.data.copy_(sf.get_tensor("model.embed_tokens.weight").to("cuda"))
        model.model.embedding_norm.weight.data.copy_(sf.get_tensor("model.embedding_norm.weight").to("cuda"))

    def chunk_q(w, fn, bits, group):
        step = 8192
        for s in range(0, w.shape[0], step):
            fn(w.data[s:s + step], bits, group)

    @torch.no_grad()
    def ppl():
        out = model(ids, use_cache=False).logits.float()
        logp = F.log_softmax(out[0, :-1], dim=-1)
        nll = -logp[torch.arange(ids.shape[1] - 1), ids[0, 1:]].mean()
        return float(nll.exp())

    def quant(fn, bits, group):
        for i, layer in enumerate(model.model.layers):
            mats = [layer.feed_forward.w1.weight, layer.feed_forward.w2.weight, layer.feed_forward.w3.weight]
            if layer_types[i] == "conv":
                mats += [layer.conv.in_proj.weight, layer.conv.out_proj.weight]
            else:
                mats += [layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight,
                         layer.self_attn.o_proj.weight, layer.self_attn.gate_proj.weight]
            for m in mats:
                chunk_q(m, fn, bits, group)
        chunk_q(model.model.embed_tokens.weight, fn, bits, group)

    configs = [
        ("zp4_g128", zp_quant_, 4, 128),
        ("zp4_g64", zp_quant_, 4, 64),
        ("zp4_g32", zp_quant_, 4, 32),
        ("asym4_g32_fp8", asym_fp8_quant_, 4, 32),
        ("zp4_g32_fp8scale", zp_fp8scale_quant_, 4, 32),
        ("zp4_g64_fp8scale", zp_fp8scale_quant_, 4, 64),
    ]
    for name, fn, bits, group in configs:
        restore()
        torch.cuda.empty_cache()
        quant(fn, bits, group)
        torch.cuda.empty_cache()
        print(f"{name:20s}: ppl {ppl():.4f}", flush=True)

if __name__ == "__main__":
    main()
