"""PPL with per-group MSE-optimal clipping for zero-point int4."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors import safe_open
from ppl_eval import VAL_TEXT
from paths import model_snapshot
SNAP = model_snapshot()

@torch.no_grad()
def zp_clip_quant_(w, bits, group, alphas=(1.0, 0.92, 0.84, 0.76, 0.68)):
    N, K = w.shape
    wf = w.float().view(N, K // group, group)
    qmax = (1 << bits) - 1
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    mid = (mx + mn) / 2
    rng0 = (mx - mn).clamp_min(1e-8)
    best_err = torch.full((N, K // group, 1), float("inf"), device=w.device)
    best_deq = torch.empty_like(wf)
    for a in alphas:
        rng = rng0 * a
        scale = rng / qmax
        lo = mid - rng / 2
        q = torch.round((wf - lo) / scale).clamp_(0, qmax)
        deq = q * scale + lo
        err = ((wf - deq) ** 2).mean(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_deq = torch.where(better, deq, best_deq)
    w.copy_(best_deq.view(N, K).to(w.dtype))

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

    def chunk_q(w, bits, group, alphas):
        step = 4096
        for s in range(0, w.shape[0], step):
            zp_clip_quant_(w.data[s:s + step], bits, group, alphas)

    @torch.no_grad()
    def ppl():
        out = model(ids, use_cache=False).logits.float()
        logp = F.log_softmax(out[0, :-1], dim=-1)
        nll = -logp[torch.arange(ids.shape[1] - 1), ids[0, 1:]].mean()
        return float(nll.exp())

    def quant(bits, group, alphas):
        for i, layer in enumerate(model.model.layers):
            mats = [layer.feed_forward.w1.weight, layer.feed_forward.w2.weight, layer.feed_forward.w3.weight]
            if layer_types[i] == "conv":
                mats += [layer.conv.in_proj.weight, layer.conv.out_proj.weight]
            else:
                mats += [layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight,
                         layer.self_attn.o_proj.weight, layer.self_attn.gate_proj.weight]
            for m in mats:
                chunk_q(m, bits, group, alphas)
        chunk_q(model.model.embed_tokens.weight, bits, group, alphas)

    configs = [
        ("zp_clip4_g64_a5", 4, 64, (1.0, 0.92, 0.84, 0.76, 0.68)),
        ("zp_clip4_g64_a8", 4, 64, tuple(1.0 - 0.04 * i for i in range(9))),
        ("zp_clip4_g32_a5", 4, 32, (1.0, 0.92, 0.84, 0.76, 0.68)),
        ("zp_clip4_g128_a5", 4, 128, (1.0, 0.92, 0.84, 0.76, 0.68)),
    ]
    for name, bits, group, alphas in configs:
        restore()
        torch.cuda.empty_cache()
        quant(bits, group, alphas)
        torch.cuda.empty_cache()
        print(f"{name:22s}: ppl {ppl():.4f}", flush=True)

if __name__ == "__main__":
    main()
