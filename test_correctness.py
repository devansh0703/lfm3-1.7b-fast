"""Correctness checks: engine (int4) vs pure-torch fp16 model using same weights."""
import os, torch, torch.nn.functional as F
from engine import Lfm3Engine, H, INTER, NH, NKV, HD, EPS, VOCAB, make_inv_freq
from transformers import AutoTokenizer

from paths import model_snapshot

SNAP = model_snapshot()


@torch.no_grad()
def torch_reference(eng, ids):
    dev = eng.dev
    ids_t = torch.tensor(ids, dtype=torch.long, device=dev).view(1, -1)
    T = len(ids)
    h = F.embedding(ids_t, eng.fp16_w_embed_full).view(T, H)
    pos = torch.arange(T, device=dev, dtype=torch.float32)
    rope = {}
    for ltype, theta, partial in [("full_attention", 1e6, 0.5), ("sliding_attention", 1e4, 1.0)]:
        inv = make_inv_freq(theta, partial).to(dev)
        freqs = pos[:, None] * inv[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        rope[ltype] = (emb.cos(), emb.sin())
    for i, L in enumerate(eng.kind):
        lt = L["kind"]
        n = F.rms_norm(h, (H,), eng.norm[(i, "operator_norm")], EPS)
        if lt == "conv":
            inp = F.linear(n, eng.fp16_w[(i, "in_proj")])
            B, C, x = inp[:, :H], inp[:, H:2 * H], inp[:, 2 * H:]
            g = B * x
            gt = g.t().unsqueeze(0)
            out = F.conv1d(F.pad(gt, (6, 0)), eng.conv_w[i].unsqueeze(1), groups=H)[0]
            y = out.t() * C
            o = F.linear(y, eng.fp16_w[(i, "out_proj")])
        else:
            qkvg = F.linear(n, eng.fp16_w[(i, "qkvg")])
            q = qkvg[:, :2048].view(T, NH, HD)
            k = qkvg[:, 2048:2560].view(T, NKV, HD)
            v = qkvg[:, 2560:3072].view(T, NKV, HD)
            gate = qkvg[:, 3072:3088]
            q = F.rms_norm(q, (HD,), eng.norm[(i, "q_norm")], EPS)
            k = F.rms_norm(k, (HD,), eng.norm[(i, "k_norm")], EPS)
            if lt == "full_attention":
                cos, sin = rope[lt]
                qf, kf = q.float(), k.float()
                q = (qf * cos[:, None, :] + torch.cat([-qf[..., 64:], qf[..., :64]], -1) * sin[:, None, :]).half()
                k = (kf * cos[:, None, :] + torch.cat([-kf[..., 64:], kf[..., :64]], -1) * sin[:, None, :]).half()
            else:
                cos, sin = rope[lt]
                qf, kf = q.float(), k.float()
                q = (qf * cos[:, None, :] + torch.cat([-qf[..., 64:], qf[..., :64]], -1) * sin[:, None, :]).half()
                k = (kf * cos[:, None, :] + torch.cat([-kf[..., 64:], kf[..., :64]], -1) * sin[:, None, :]).half()
            qs = q.transpose(0, 1).unsqueeze(0)
            ks = k.transpose(0, 1).unsqueeze(0).repeat_interleave(4, dim=1)
            vs = v.transpose(0, 1).unsqueeze(0).repeat_interleave(4, dim=1)
            if lt == "sliding_attention":
                # causal with sliding window 256
                idx = torch.arange(T, device=dev)
                mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= idx[:, None] - 255)
                attn = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask[None, None], enable_gqa=True)
            else:
                attn = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, enable_gqa=True)
            attn = attn[0].transpose(0, 1)
            attn = (attn * torch.sigmoid(gate).unsqueeze(-1)).reshape(T, H)
            o = F.linear(attn, eng.fp16_w[(i, "o_proj")])
        h = h + F.rms_norm(o, (H,), eng.norm[(i, "post_operator_norm")], EPS)
        n2 = F.rms_norm(h, (H,), eng.norm[(i, "ffn_norm")], EPS)
        g13 = F.linear(n2, eng.fp16_w[(i, "ffn_w13")])
        f = F.linear(F.silu(g13[:, :INTER]) * g13[:, INTER:], eng.fp16_w[(i, "ffn_w2")])
        h = h + F.rms_norm(f, (H,), eng.norm[(i, "post_ffn_norm")], EPS)
    hn = F.rms_norm(h[-1:], (H,), eng.norm["embedding_norm"], EPS)
    W = eng.fp16_w_embed_full
    out = torch.empty(VOCAB, dtype=torch.float32, device=dev)
    for s in range(0, VOCAB, 16384):
        e = min(VOCAB, s + 16384)
        out[s:e] = (hn @ W[s:e].t())[0].float()
    return out, h


def main():
    tok = AutoTokenizer.from_pretrained(SNAP)
    eng = Lfm3Engine(max_seq=8192, prefill="fp16", verbose=True)
    W = torch.empty(VOCAB, H, dtype=torch.float16, device=eng.dev)
    eng.ext.dequant_w4(eng.qw["embed"], eng.sc["embed"], eng.zp["embed"], W, eng.gshift)
    eng.fp16_w_embed_full = W
    prompt = "The capital of France is"
    ids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
    ref_logits, _ = torch_reference(eng, ids)
    our_logits = eng.prefill(ids, return_logits=True).float()
    diff = (our_logits - ref_logits).abs()
    print(f"prefill logits: maxdiff {diff.max().item():.4f}, meandiff {diff.mean().item():.5f}")
    print("  ref top5:", torch.topk(ref_logits, 5).indices.tolist(), [round(v, 2) for v in torch.topk(ref_logits, 5).values.tolist()])
    print("  our top5:", torch.topk(our_logits, 5).indices.tolist(), [round(v, 2) for v in torch.topk(our_logits, 5).values.tolist()])
    eng.pos_buf[0] = len(ids)
    gen = []
    cur = ids[:]
    next_tok = int(our_logits.argmax())
    for step in range(5):
        eng.tok_buf[0] = next_tok
        eng._decode_step()
        torch.cuda.synchronize()
        our_step_logits = eng.logits.float().clone()
        cur2 = cur + [next_tok]
        ref_step_logits, _ = torch_reference(eng, cur2)
        d = (our_step_logits - ref_step_logits).abs()
        ref_next = int(ref_step_logits.argmax())
        our_next = int(our_step_logits.argmax())
        print(f"decode step {step}: in {next_tok} maxdiff {d.max().item():.4f} mean {d.mean().item():.5f} "
              f"argmax ours={our_next} ref={ref_next} match={our_next==ref_next} pos={eng.pos_buf.item()}")
        gen.append(next_tok)
        cur = cur2
        next_tok = int(eng.tok_buf.item())
    print("greedy tokens:", gen, repr(tok.decode(gen)))


if __name__ == "__main__":
    main()
