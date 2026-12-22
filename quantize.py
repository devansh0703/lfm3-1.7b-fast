"""Quantize LFM3-1.7B to zero-point INT4 (group G, symmetric-ish asymmetric) with per-group
MSE-optimal clipping, into a compact file.

Format (safetensors):
  Q_<name>  uint8 [N, K/2]   nibbles q in [0,15] (low nibble = even k)
  S_<name>  float16 [N, K/G] scale
  Z_<name>  uint8 [N, ceil((K/G)/2)] zero-point, 4 bits each (low nibble = even group)
  dequant: w = (q - zp) * scale
"""
import os, json, time, sys, torch
from safetensors import safe_open
from safetensors.torch import save_file

from paths import model_snapshot

SNAP = model_snapshot()
ROOT = os.path.dirname(os.path.abspath(__file__))
ALPHAS = (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68)

@torch.no_grad()
def quantize_matrix(w, G):
    """w: [N, K] fp16 on GPU -> packed uint8 [N,K/2], scales fp16 [N,K/G], zp uint8 [N,ceil((K/G)/2)]"""
    N, K = w.shape
    assert K % G == 0
    ng = K // G
    wf = w.float().view(N, ng, G)
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    mid = (mx + mn) / 2
    rng0 = (mx - mn).clamp_min(1e-8)
    best_err = torch.full((N, ng, 1), float("inf"), device=w.device)
    best_q = torch.zeros_like(wf, dtype=torch.int8)
    best_scale = torch.zeros((N, ng, 1), dtype=torch.float32, device=w.device)
    best_zp = torch.zeros((N, ng, 1), dtype=torch.int32, device=w.device)
    for a in ALPHAS:
        rng = rng0 * a
        scale = rng / 15.0
        lo = mid - rng / 2
        zp = torch.round(-lo / scale).clamp_(0, 15)
        q = torch.round(wf / scale + zp).clamp_(0, 15)
        deq = (q - zp) * scale
        err = ((wf - deq) ** 2).mean(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better, q.to(torch.int8), best_q)
        best_scale = torch.where(better, scale, best_scale)
        best_zp = torch.where(better, zp.to(torch.int32), best_zp)
    qflat = best_q.view(N, K).to(torch.uint8)
    lo_n = qflat[:, 0::2]
    hi_n = qflat[:, 1::2]
    packed = (lo_n | (hi_n << 4)).contiguous()
    scales = best_scale.view(N, ng).to(torch.float16).contiguous()
    zpv = best_zp.view(N, ng, 1).to(torch.uint8)
    if ng % 2 == 1:
        zpv = torch.cat([zpv, torch.zeros_like(zpv)], dim=1)
    zpv = zpv.view(N, -1, 2)
    zpack = (zpv[:, :, 0] | (zpv[:, :, 1] << 4)).contiguous()
    return packed, scales, zpack

def main():
    G = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    out_path = os.path.join(ROOT, f"lfm3_zp4g{G}.safetensors")
    t0 = time.time()
    out = {}
    lin_names = []
    with safe_open(SNAP + "/model.safetensors", framework="pt", device="cpu") as f:
        layer_types = json.load(open(SNAP + "/config.json"))["layer_types"]

        def get(name):
            return f.get_tensor(name).to("cuda:0")

        def add_q(key, t, chunk_rows=4096):
            t = t.to(torch.float16)
            if t.shape[0] > chunk_rows:
                qs, ss, zs = [], [], []
                for s in range(0, t.shape[0], chunk_rows):
                    q, sc, z = quantize_matrix(t[s:s + chunk_rows].to("cuda:0"), G)
                    qs.append(q.cpu()); ss.append(sc.cpu()); zs.append(z.cpu())
                out["Q_" + key] = torch.cat(qs, dim=0)
                out["S_" + key] = torch.cat(ss, dim=0)
                out["Z_" + key] = torch.cat(zs, dim=0)
            else:
                q, sc, z = quantize_matrix(t.to("cuda:0"), G)
                out["Q_" + key] = q.cpu()
                out["S_" + key] = sc.cpu()
                out["Z_" + key] = z.cpu()
            lin_names.append((key, list(t.shape)))

        for i, lt in enumerate(layer_types):
            p = f"model.layers.{i}"
            for nm in ["operator_norm.weight", "post_operator_norm.weight", "ffn_norm.weight", "post_ffn_norm.weight"]:
                out[f"{p}.{nm}"] = get(f"{p}.{nm}").to(torch.float16).cpu()
            w1 = get(f"{p}.feed_forward.w1.weight")
            w3 = get(f"{p}.feed_forward.w3.weight")
            add_q(f"{p}.ffn_w13", torch.cat([w1, w3], dim=0))
            add_q(f"{p}.ffn_w2", get(f"{p}.feed_forward.w2.weight"))
            del w1, w3
            if lt == "conv":
                cw = get(f"{p}.conv.conv.weight").squeeze(1)
                out[f"{p}.conv_weight"] = cw.to(torch.float16).cpu()
                add_q(f"{p}.conv_in_proj", get(f"{p}.conv.in_proj.weight"))
                add_q(f"{p}.conv_out_proj", get(f"{p}.conv.out_proj.weight"))
            else:
                q = get(f"{p}.self_attn.q_proj.weight")
                k = get(f"{p}.self_attn.k_proj.weight")
                v = get(f"{p}.self_attn.v_proj.weight")
                g = get(f"{p}.self_attn.gate_proj.weight")
                add_q(f"{p}.attn_qkvg", torch.cat([q, k, v, g], dim=0))
                del q, k, v, g
                add_q(f"{p}.attn_o_proj", get(f"{p}.self_attn.o_proj.weight"))
                out[f"{p}.q_norm.weight"] = get(f"{p}.self_attn.q_norm.weight").to(torch.float16).cpu()
                out[f"{p}.k_norm.weight"] = get(f"{p}.self_attn.k_norm.weight").to(torch.float16).cpu()
            if i % 6 == 0:
                print(f"layer {i} done ({time.time()-t0:.1f}s)", flush=True)

        add_q("embed", get("model.embed_tokens.weight"))
        out["model.embedding_norm.weight"] = get("model.embedding_norm.weight").to(torch.float16).cpu()
        meta = {"layer_types": layer_types, "group": G, "quant": "zp4_clip",
                "config": json.load(open(SNAP + "/config.json")), "linears": lin_names}
        out["__meta__"] = torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)

    total = sum(v.numel() * v.element_size() for k, v in out.items() if k != "__meta__")
    print(f"quantized weights: {total/1e9:.3f} GB")
    save_file(out, out_path)
    print("saved", out_path, f"{os.path.getsize(out_path)/1e9:.3f} GB in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
