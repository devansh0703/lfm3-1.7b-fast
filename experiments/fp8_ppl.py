"""Simulate FP8 (e4m3) prefill on HF model: PPL + generation + reference quality."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import types, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from ppl_eval import VAL_TEXT
from paths import model_snapshot
SNAP = model_snapshot()

@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(SNAP)
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True).eval()
    ids = tok(VAL_TEXT, return_tensors="pt")["input_ids"][0][:1024].view(1, -1).cuda()

    def ppl():
        out = model(ids, use_cache=False).logits.float()
        logp = F.log_softmax(out[0, :-1], dim=-1)
        return float((-logp[torch.arange(ids.shape[1] - 1), ids[0, 1:]].mean()).exp())

    # collect linears except lm_head
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and "lm_head" not in n]
    print("linears:", len(linears), [n for n, _ in linears[:8]])

    def enable_fp8(act_rowwise, w_rowwise):
        for n, m in linears:
            w = m.weight.data.float()
            if w_rowwise:
                sw = (w.abs().amax(1) / 448).clamp_min(1e-8)
                w8 = (w / sw[:, None]).to(torch.float8_e4m3fn).contiguous()
            else:
                sw = (w.abs().amax() / 448).clamp_min(1e-8).reshape(())
                w8 = (w / sw).to(torch.float8_e4m3fn).contiguous()
            m._w8, m._sw, m._row, m._N = w8, sw, act_rowwise, w.shape[0]

            def fwd(self, x):
                shape = x.shape
                xf = x.reshape(-1, shape[-1]).float()
                M = xf.shape[0]
                if self._row:
                    sa = (xf.abs().amax(1, keepdim=True) / 448).clamp_min(1e-6)
                else:
                    sa = (xf.abs().amax() / 448).clamp_min(1e-6).reshape(())
                x8 = (xf / sa).to(torch.float8_e4m3fn)
                if self._row:
                    sa_arg = sa.reshape(M, 1).contiguous()
                else:
                    sa_arg = sa
                if self._row:
                    sb_arg = self._sw.reshape(1, -1).expand(1, self._N).contiguous()
                else:
                    sb_arg = self._sw
                y = torch._scaled_mm(x8, self._w8.t(), scale_a=sa_arg, scale_b=sb_arg, out_dtype=torch.float16)
                return y.to(x.dtype).reshape(*shape[:-1], -1)

            m.forward = types.MethodType(fwd, m)
        torch.cuda.empty_cache()

    def restore():
        # original linear forward
        for n, m in linears:
            if hasattr(m, "_w8"):
                del m._w8
            m.forward = types.MethodType(nn.Linear.forward, m)
        torch.cuda.empty_cache()

    print(f"gold bf16 ppl: {ppl():.4f}", flush=True)
    for name, ar, wr in [("fp8 tensorwise both", False, False),
                         ("fp8 w-tensor a-row", True, False),
                         ("fp8 rowwise both", True, True)]:
        restore()
        enable_fp8(ar, wr)
        p = ppl()
        x = tok("The capital of France is", return_tensors="pt")["input_ids"].cuda()
        with torch.no_grad():
            lg = model(x, use_cache=False).logits[0, -1].float()
            top = torch.topk(lg, 3)
            print(f"{name:22s}: ppl {p:.4f}  top3 {top.indices.tolist()} {[round(v,2) for v in top.values.tolist()]}", flush=True)

if __name__ == "__main__":
    main()
