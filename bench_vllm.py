"""Benchmark an official vLLM server (vLLM >= 0.34.0, native LFM3 support) against the custom engine.

Start the server first (from Liquid AI docs, adjusted for 8 GB VRAM):
  VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve LiquidAI/LFM3-1.7B --trust-remote-code \
    --max-model-len 4096 --gpu-memory-utilization 0.8 --enforce-eager --max-num-seqs 1 --port 8001

Then: python3 bench_vllm.py
Writes results/bench_vllm_results.json.
"""
import json, os, time
import requests
from transformers import AutoTokenizer
from paths import ROOT, model_snapshot

SNAP = model_snapshot()
BASE = os.environ.get("VLLM_URL", "http://127.0.0.1:8001")
MODEL = os.environ.get("VLLM_MODEL", "LiquidAI/LFM3-1.7B")


def timed_stream(prompt_ids, max_tokens):
    """Return (completion_tokens, time_to_first_token, total_time)."""
    payload = {"model": MODEL, "prompt": prompt_ids, "max_tokens": max_tokens,
               "temperature": 0, "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first = None
    n = 0
    usage_n = None
    with requests.post(BASE + "/v1/completions", json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage")
            if usage:
                usage_n = usage.get("completion_tokens")
            choices = chunk.get("choices") or []
            if choices and choices[0].get("text"):
                if first is None:
                    first = time.perf_counter()
                n += 1
    end = time.perf_counter()
    if usage_n:
        n = usage_n
    return n, (first - t0 if first else None), end - t0


def main():
    tok = AutoTokenizer.from_pretrained(SNAP, trust_remote_code=True)
    long_ids = tok(("The quick brown fox jumps over the lazy dog. " * 200), return_tensors="pt")["input_ids"][0].tolist()
    pids = tok("The capital of France is", return_tensors="pt")["input_ids"][0].tolist()
    res = {"engine": "vllm", "model": MODEL}

    # warmup
    r = requests.post(BASE + "/v1/completions", json={"model": MODEL, "prompt": pids, "max_tokens": 8,
                                                     "temperature": 0}, timeout=120)
    r.raise_for_status()
    print("warmup ok:", repr(r.json()["choices"][0]["text"][:60]))

    # decode at short context
    decs = []
    for _ in range(3):
        n, ttft, total = timed_stream(pids, 128)
        if n > 1:
            decs.append((n - 1) / (total - ttft))
    res["decode_short"] = sum(decs) / len(decs) if decs else None
    print(f"decode short: {[round(x,1) for x in decs]} -> {res['decode_short']:.1f} tok/s")

    # cold prefill: unique prefix each rep, max_tokens=1, time to first token
    base_text = "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions. " * 80
    base2 = "In mathematics, a prime number is a natural number greater than 1 that has no positive divisors except 1 and itself. " * 120
    for plen in (512, 1024, 2048):
        tps = []
        for rep in range(3):
            src = base2 if plen == 2048 else base_text
            ids = tok(f"{'abc'[rep]}{rep}: " + src, return_tensors="pt")["input_ids"][0][:plen].tolist()
            n, ttft, _ = timed_stream(ids, 1)
            tps.append(len(ids) / ttft)
        res[f"prefill_{plen}"] = sum(tps) / len(tps)
        print(f"cold prefill {plen}: {[round(x) for x in tps]} -> {res[f'prefill_{plen}']:.0f} tok/s")

    # decode at 1k context
    ids = tok("z: " + base_text, return_tensors="pt")["input_ids"][0][:1024].tolist()
    n, ttft, total = timed_stream(ids, 64)
    res["decode_ctx_1024"] = (n - 1) / (total - ttft) if n > 1 else None
    print(f"decode ctx=1024: {res['decode_ctx_1024']:.1f} tok/s ({n} tok)")

    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "bench_vllm_results.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
