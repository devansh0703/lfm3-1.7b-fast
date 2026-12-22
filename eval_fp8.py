"""Evaluate FP8 prefill engine: PPL, quality, prefill/decode speed, VRAM."""
import torch, torch.nn.functional as F, time
from engine import Lfm3Engine, H, VOCAB, EPS
from transformers import AutoTokenizer
from eval_data import VAL_TEXT
from paths import model_snapshot

SNAP = model_snapshot()

def main():
    tok = AutoTokenizer.from_pretrained(SNAP)
    eng = Lfm3Engine(max_seq=8192, prefill="fp8", verbose=True)
    print("prefill mode:", eng.prefill_mode, "VRAM:", round(torch.cuda.memory_allocated()/1e9, 2), "GB")
    W = torch.empty(VOCAB, H, dtype=torch.float16, device=eng.dev)
    eng.ext.dequant_w4(eng.qw["embed"], eng.sc["embed"], eng.zp["embed"], W, eng.gshift)

    ids = tok(VAL_TEXT, return_tensors="pt")["input_ids"][0].tolist()
    T = len(ids)
    chunk = 512
    nll_sum, ntok = 0.0, 0
    with torch.no_grad():
        for i in eng.conv_state:
            eng.conv_state[i].zero_()
        for pos0 in range(0, T, chunk):
            tc = min(chunk, T - pos0)
            idc = torch.tensor(ids[pos0:pos0 + tc], dtype=torch.int32, device=eng.dev)
            h = torch.empty((tc, H), dtype=torch.float16, device=eng.dev)
            eng.ext.embed_lookup_w4(idc, eng.qw["embed"], eng.sc["embed"], eng.zp["embed"], h, eng.gshift)
            for i in range(len(eng.kind)):
                h = eng._prefill_layer(i, h, pos0, tc)
            hn = F.rms_norm(h, (H,), eng.norm["embedding_norm"], EPS)
            logits = torch.empty((tc, VOCAB), dtype=torch.float16, device=eng.dev)
            for s in range(0, tc, 128):
                logits[s:s + 128] = hn[s:s + 128] @ W.t()
            logp = F.log_softmax(logits.float(), dim=-1)
            n = tc - 1 if pos0 + tc >= T else tc
            tgt = torch.tensor(ids[pos0 + 1:pos0 + tc + 1], device=eng.dev)[:n]
            nll_sum += float(-logp[:n].gather(1, tgt[:, None]).sum())
            ntok += n
    ppl = torch.tensor(nll_sum / ntok).exp().item()
    print(f"\nFP8-prefill + int4-weights PPL: {ppl:.4f}  (bf16 gold 6.4057, GGUF Q4_K_M 6.5179)")
    del W, logits, hn, h
    torch.cuda.empty_cache()

    prompt = "The capital of France is"
    pids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
    lg = eng.prefill(pids, return_logits=True).float()
    top = torch.topk(lg, 5)
    print("prompt top5:", top.indices.tolist(), [round(v, 2) for v in top.values.tolist()])
    gen, stats, _ = eng.generate(pids, max_new_tokens=32, use_graph=True)
    print(f"prefill {stats['prefill_s']*1000:.0f} ms, decode {stats['decode_tok_s']:.1f} tok/s")
    print("gen:", repr(tok.decode(gen)))

    long_ids = tok(("The quick brown fox jumps over the lazy dog. " * 160), return_tensors="pt")["input_ids"][0].tolist()
    print("long prompt tokens:", len(long_ids))
    for plen in (128, 512, 1024):
        chunk_ids = long_ids[:plen]
        eng.prefill(chunk_ids)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            eng.prefill(chunk_ids)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 5
        print(f"prefill {plen}: {plen/dt:.0f} tok/s ({dt*1000:.1f} ms)")

    # decode graph speed at short and long context
    eng.capture_graph()
    for ctx_len in (6, 1024):
        eng.prefill(long_ids[:ctx_len] if ctx_len > 6 else pids)
        eng.tok_buf.fill_(4741)
        eng.step_buf.zero_()
        torch.cuda.synchronize()
        for _ in range(10):
            eng.graph.replay()
        torch.cuda.synchronize()
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        N = 200
        s.record()
        for _ in range(N):
            eng.graph.replay()
        e.record(); torch.cuda.synchronize()
        us = s.elapsed_time(e) / N * 1000
        print(f"decode graph ctx={ctx_len}: {us:.0f} us/token = {1e6/us:.1f} tok/s")
    print("peak VRAM:", round(torch.cuda.max_memory_allocated()/1e9, 2), "GB")

if __name__ == "__main__":
    main()
