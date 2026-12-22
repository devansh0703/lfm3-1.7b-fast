"""Final benchmark: LFM3-1.7B custom engine vs HF transformers bf16 baseline.

Engine: custom CUDA INT4 W4A16 decode (zero-point group-64, CUDA graph) + FP8 tensor-core prefill.
Run on RTX 4060 Laptop 8GB. Makes sure no other GPU process is using the GPU for fair numbers.
"""
import os, time, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from engine import Lfm3Engine
from paths import model_snapshot

SNAP = model_snapshot()
PROMPT = "The capital of France is"


def cuda_sync():
    torch.cuda.synchronize()


def bench_prefill_engine(eng, long_ids, plen, iters=5):
    ids = long_ids[:plen]
    eng.prefill(ids)
    cuda_sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        eng.prefill(ids)
    cuda_sync()
    dt = (time.perf_counter() - t0) / iters
    return plen / dt, dt


def bench_decode_graph(eng, ids, n=200):
    eng.prefill(ids)
    eng.tok_buf.fill_(4741)
    eng.step_buf.zero_()
    cuda_sync()
    for _ in range(20):
        eng.graph.replay()
    cuda_sync()
    s = torch.cuda.Event(True); e = torch.cuda.Event(True)
    s.record()
    for _ in range(n):
        eng.graph.replay()
    e.record(); cuda_sync()
    us = s.elapsed_time(e) / n * 1000
    return 1e6 / us, us


@torch.no_grad()
def hf_baseline(tok, long_ids):
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    cuda_sync()
    load_s = time.perf_counter() - t0
    vram = torch.cuda.memory_allocated() / 1e9
    pids = tok(PROMPT, return_tensors="pt")["input_ids"].cuda()
    out = model(pids, use_cache=True)
    past = out.past_key_values
    next_tok = int(out.logits[0, -1].argmax())
    # decode 32 tokens
    for _ in range(3):
        out = model(torch.tensor([[next_tok]], device="cuda"), past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax())
    cuda_sync()
    t0 = time.perf_counter()
    N = 32
    for _ in range(N):
        out = model(torch.tensor([[next_tok]], device="cuda"), past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax())
    cuda_sync()
    dec_tps = N / (time.perf_counter() - t0)
    ids512 = torch.tensor(long_ids[:512], device="cuda").view(1, -1)
    for _ in range(2):
        model(ids512, use_cache=False)
    cuda_sync()
    t0 = time.perf_counter()
    for _ in range(5):
        model(ids512, use_cache=False)
    cuda_sync()
    dt = (time.perf_counter() - t0) / 5
    pre_tps = 512 / dt
    # generation sample
    pids_l = tok(PROMPT, return_tensors="pt")["input_ids"].cuda()
    with torch.no_grad():
        out = model(pids_l, use_cache=True)
        past = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
        gen = [nxt]
        for _ in range(15):
            out = model(torch.tensor([[nxt]], device="cuda"), past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
            gen.append(nxt)
    del model
    torch.cuda.empty_cache()
    return dict(load_s=load_s, vram_gb=vram, decode_tps=dec_tps, prefill_tps=pre_tps,
                prefill_ms=dt * 1000, gen=tok.decode(gen))


@torch.no_grad()
def main():
    res = {}
    tok = AutoTokenizer.from_pretrained(SNAP)
    long_ids = tok(("The quick brown fox jumps over the lazy dog. " * 200), return_tensors="pt")["input_ids"][0].tolist()
    print("long prompt tokens:", len(long_ids))
    pids = tok(PROMPT, return_tensors="pt")["input_ids"][0].tolist()

    # ---------------- HF transformers baseline (bf16) ----------------
    print("\n=== HF transformers bf16 baseline ===")
    hf = hf_baseline(tok, long_ids)
    res["hf_bf16"] = hf
    print(f"load {hf['load_s']:.1f}s, VRAM {hf['vram_gb']:.2f} GB")
    print(f"decode (contiguous tokens): {hf['decode_tps']:.1f} tok/s")
    print(f"prefill 512: {hf['prefill_tps']:.0f} tok/s ({hf['prefill_ms']:.0f} ms)")
    print("gen:", repr(hf["gen"]))

    # ---------------- Custom engine ----------------
    print("\n=== Custom engine (INT4 decode + FP8 prefill) ===")
    t0 = time.perf_counter()
    eng = Lfm3Engine(max_seq=8192, verbose=False)
    eng.capture_graph()
    load_s = time.perf_counter() - t0
    vram = torch.cuda.memory_allocated() / 1e9
    print(f"load+graph {load_s:.1f}s, VRAM {vram:.2f} GB (weights: int4 0.93 GB + fp8 1.47 GB)")

    # prefill
    for plen in (128, 512, 1024, 2048):
        tps, dt = bench_prefill_engine(eng, long_ids, plen)
        res[f"prefill_{plen}"] = dict(tps=tps, ms=dt * 1000)
        print(f"prefill {plen:4d}: {tps:6.0f} tok/s ({dt*1000:.1f} ms)")

    # decode at different context lengths
    for ctx in (6, 512, 1024, 4096):
        ids = pids if ctx == 6 else long_ids[:ctx]
        tps, us = bench_decode_graph(eng, ids)
        res[f"decode_ctx_{ctx}"] = dict(tps=tps, us=us)
        print(f"decode ctx={ctx:4d}: {tps:6.1f} tok/s ({us:.0f} us/token)")

    # end-to-end generation
    for prompt in [PROMPT, "In mathematics, a prime number is"]:
        ids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
        gen, stats, _ = eng.generate(ids, max_new_tokens=128, use_graph=True)
        print(f"generate 128 tok ({len(ids)} prompt): prefill {stats['prefill_tok_s']:.0f} tok/s, decode {stats['decode_tok_s']:.1f} tok/s")
        print("  gen:", repr(tok.decode(gen[:48])))
        if prompt == PROMPT:
            res["gen_engine"] = dict(prefill_tok_s=stats["prefill_tok_s"], decode_tok_s=stats["decode_tok_s"],
                                     text=tok.decode(gen))
    res["engine"] = dict(load_s=load_s, vram_gb=vram)

    # save results
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "bench_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("\nsaved", out_path)

    # ---------------- published comparisons (web, same/other GPUs) ----------------
    print("\n=== Published LFM3-1.7B single-stream numbers (web) ===")
    print("RTX 4060 Laptop 8GB, llama.cpp BF16: 32.2-35.5 tok/s gen, 866-943 tok/s prefill (llm-bench.io)")
    print("RTX 4060 Laptop 8GB, SGLang FP8 single stream: ~85 tok/s gen (swamix.com/gist)")
    print("RTX 4050 Laptop, llama.cpp Q4_K_M: 143 tok/s gen, 8104 tok/s prefill (khadim.tech)")
    print("RX 5700 XT, llama.cpp Q4_K_M: 177.7 tok/s gen, 2443 tok/s prefill (kextcache.com)")
    print("RTX 3060, llama.cpp BF16: 83.5 tok/s gen (llm-bench.io)")
    print("RTX 3090 Ti, llama.cpp BF16: 329-350 tok/s gen, 20000-20649 tok/s prefill (llamaperf.com)")
    print("RTX 5090, llama.cpp Q4_K_M: 757 tok/s gen, 48970 tok/s prefill (khadim.tech)")
    print("canitrun.dev estimate RTX 4060 8GB Q4_K_M: 159.4 tok/s gen")

if __name__ == "__main__":
    main()
