"""Build FP8 (e4m3) tensorwise-scaled weights for fast tensor-core prefill.

File lfm3_fp8.safetensors:
  W8_<model.layers.i.key>  uint8 [N, K]  (raw float8_e4m3fn bits)
  SW_<...>                 float32 []    (single scale per matrix)
Keys match the quantized file: ffn_w13, ffn_w2, conv_in_proj, conv_out_proj,
attn_qkvg, attn_o_proj. Quantized directly from the original bf16 checkpoint.
"""
import os, json, time, torch
from safetensors import safe_open
from safetensors.torch import save_file

from paths import model_snapshot

SNAP = model_snapshot()
ROOT = os.path.dirname(os.path.abspath(__file__))
FP8_MAX = 448.0

@torch.no_grad()
def q_fp8(w):
    """w: [N,K] bf16/fp16 CUDA -> (uint8 [N,K] on CPU, float32 scalar scale on CPU)"""
    wf = w.float()
    sw = (wf.abs().amax() / FP8_MAX).clamp_min(1e-8)
    w8 = (wf / sw).to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
    return w8.cpu(), sw.reshape(()).cpu()

@torch.no_grad()
def main():
    t0 = time.time()
    out = {}
    layer_types = json.load(open(SNAP + "/config.json"))["layer_types"]
    with safe_open(SNAP + "/model.safetensors", framework="pt", device="cpu") as f:
        def get(name):
            return f.get_tensor(name).to("cuda:0")
        def add(key, t):
            # t [N,K] fp16/bf16 on GPU; chunk rows to limit temp memory
            N = t.shape[0]
            step = 8192
            parts = []
            if N <= step:
                w8, sw = q_fp8(t)
                out["W8_" + key] = w8
                out["SW_" + key] = sw
            else:
                # single scale per matrix: first pass absmax, second pass quantize
                amax = 0.0
                for s in range(0, N, step):
                    amax = max(amax, t[s:s + step].float().abs().amax().item())
                sw = torch.tensor(max(amax / FP8_MAX, 1e-8), dtype=torch.float32)
                for s in range(0, N, step):
                    w8 = (t[s:s + step].float() / sw).to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
                    parts.append(w8.cpu())
                out["W8_" + key] = torch.cat(parts, dim=0)
                out["SW_" + key] = sw
        for i, lt in enumerate(layer_types):
            p = f"model.layers.{i}"
            w1 = get(f"{p}.feed_forward.w1.weight")
            w3 = get(f"{p}.feed_forward.w3.weight")
            add(f"{p}.ffn_w13", torch.cat([w1, w3], dim=0))
            del w1, w3
            add(f"{p}.ffn_w2", get(f"{p}.feed_forward.w2.weight"))
            if lt == "conv":
                add(f"{p}.conv_in_proj", get(f"{p}.conv.in_proj.weight"))
                add(f"{p}.conv_out_proj", get(f"{p}.conv.out_proj.weight"))
            else:
                q = get(f"{p}.self_attn.q_proj.weight")
                k = get(f"{p}.self_attn.k_proj.weight")
                v = get(f"{p}.self_attn.v_proj.weight")
                g = get(f"{p}.self_attn.gate_proj.weight")
                add(f"{p}.attn_qkvg", torch.cat([q, k, v, g], dim=0))
                del q, k, v, g
                add(f"{p}.attn_o_proj", get(f"{p}.self_attn.o_proj.weight"))
            if i % 6 == 0:
                print(f"layer {i} done ({time.time()-t0:.1f}s)", flush=True)
    total = sum(v.numel() * v.element_size() for v in out.values())
    print(f"fp8 weights: {total/1e9:.3f} GB")
    out_path = os.path.join(ROOT, "lfm3_fp8.safetensors")
    save_file(out, out_path)
    print("saved", out_path, f"{os.path.getsize(out_path)/1e9:.3f} GB in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
