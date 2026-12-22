"""Test mixed group-size (G=32 on selected tensors, G=64 on rest) PPL."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors import safe_open
from ppl_eval import VAL_TEXT
from paths import model_snapshot
SNAP = model_snapshot()

ALPHAS = (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68)

@torch.no_grad()
def deq_clip(w, G, alphas=ALPHAS):
    """Return dequantized weight (same shape/dtype) for zp4 with group G."""
    N, K = w.shape
    ng = K // G
    wf = w.float().view(N, ng, G)
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    mid = (mx + mn) / 2
    rng0 = (mx - mn).clamp_min(1e-8)
    best_err = torch.full((N, ng, 1), float("inf"), device=w.device)
    best_deq = torch.empty_like(wf)
    for a in alphas:
        rng = rng0 * a
        scale = rng / 15.0
        lo = mid - rng / 2
        zp = torch.round(-lo / scale).clamp_(0, 15)
        q = torch.round(wf / scale + zp).clamp_(0, 15)
        deq = (q - zp) * scale
        err = ((wf - deq) ** 2).mean(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_deq = torch.where(better, deq, best_deq)
    return best_deq.view(N, K).to(w.dtype)

@torch.no_grad()
def apply_hybrid(model, restore_fn, g32_names):
    restore_fn()
    for i, layer in enumerate(model.model.layers):
        mats = [("ffn_w1", layer.feed_forward.w1.weight), ("ffn_w2", layer.feed_forward.w2.weight),
                ("ffn_w3", layer.feed_forward.w3.weight)]
        if model.config.layer_types[i] == "conv":
            mats += [("conv_in", layer.conv.in_proj.weight), ("conv_out", layer.conv.out_proj.weight)]
        else:
            for nm in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]:
                mats.append((f"attn_{nm}", getattr(layer.self_attn, nm).weight))
        for kind, m in mats:
            G = 32 if kind in g32_names else 64
            orig = m.data.clone()
            step = 4096
            for s in range(0, orig.shape[0], step):
                m.data[s:s+step].copy_(deq_clip(orig[s:s+step], G))
    emb = model.model.embed_tokens.weight
    G = 32 if "embed" in g32_names else 64
    orig = emb.data.clone()
    for s in range(0, orig.shape[0], 4096):
        emb.data[s:s+4096].copy_(deq_clip(orig[s:s+4096], G))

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

    def ppl(prompt):
        out = model(ids, use_cache=False).logits.float()
        logp = F.log_softmax(out[0, :-1], dim=-1)
        nll = -logp[torch.arange(ids.shape[1] - 1), ids[0, 1:]].mean()
        x = tok(prompt, return_tensors="pt")["input_ids"].to("cuda")
        lg = model(x, use_cache=False).logits[0, -1].float()
        return float(nll.exp()), int(lg.argmax())

    configs = [
        ("all64", set()),
        ("embed32", {"embed"}),
        ("embed32+w232", {"embed", "ffn_w2"}),
        ("embed32+w232+attn", {"embed", "ffn_w2", "attn_q_proj", "attn_k_proj", "attn_v_proj", "attn_o_proj", "attn_gate_proj"}),
        ("all32", {"embed", "ffn_w2", "attn_q_proj", "attn_k_proj", "attn_v_proj", "attn_o_proj", "attn_gate_proj", "ffn_w1", "ffn_w3", "conv_in", "conv_out"}),
    ]
    for name, s in configs:
        apply_hybrid(model, restore, s)
        p, top1 = ppl("The capital of France is")
        print(f"{name:22s}: ppl {p:.4f}  top1={top1} ({tok.decode([top1])!r})", flush=True)

if __name__ == "__main__":
    main()
