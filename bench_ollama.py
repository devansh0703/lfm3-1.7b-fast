"""Benchmark official Ollama (built-in llama.cpp backend) on official LFM3-1.7B Q4_K_M GGUF.

Import the official GGUF into Ollama first:
  printf 'FROM /path/to/LFM3-1.7B-Q4_K_M.gguf\n' > Modelfile
  ollama create lfm3-q4km -f Modelfile
Ollama 0.40.14, 100% GPU (size_vram == model size in /api/ps).
Writes results/bench_ollama_results.json.
"""
import json, os, urllib.request
from transformers import AutoTokenizer
from paths import ROOT, model_snapshot

SNAP = model_snapshot()
MODEL = os.environ.get("OLLAMA_MODEL", "lfm3-q4km")
API = os.environ.get("OLLAMA_API", "http://127.0.0.1:11434/api")

def post(payload, timeout=600):
    req = urllib.request.Request(API + "/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def run(prompt, num_predict, num_ctx=4096):
    return post({"model": MODEL, "prompt": prompt, "stream": False,
                 "options": {"num_predict": num_predict, "temperature": 0, "seed": 42, "num_ctx": num_ctx}})

def main():
    tok = AutoTokenizer.from_pretrained(SNAP, trust_remote_code=True)
    res = {}
    run("warmup", 1)
    ps = json.loads(urllib.request.urlopen(API + "/ps", timeout=10).read().decode())
    m = ps["models"][0]
    res["vram_bytes"] = m.get("size_vram")
    print(f"ollama {MODEL}: size_vram={m.get('size_vram')/1e9:.2f} GB, total={m.get('size')/1e9:.2f} GB")

    # decode (short ctx): 128 new tokens, 3 runs
    decs = []
    for i in range(3):
        r = run("The capital of France is", 128)
        decs.append(r["eval_count"] / (r["eval_duration"] / 1e9))
        if i == 0:
            res["gen_text"] = r["response"]
            print("gen:", repr(r["response"][:160]))
    res["decode_short"] = sum(decs) / len(decs)
    print(f"decode short: {[round(x,1) for x in decs]} -> {res['decode_short']:.1f} tok/s")

    # cold prefill (distinct leading tokens each rep -> no prefix-cache hits)
    base = "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions. " * 80
    base2 = "In mathematics, a prime number is a natural number greater than 1 that has no positive divisors besides 1 and itself. " * 120
    bases = {512: base, 1024: base, 2048: base2}
    for plen in (512, 1024, 2048):
        tps, cached_last = [], None
        for rep in range(3):
            prefix = f"{'abcde'[plen // 512]}{rep}: "
            ids = tok(prefix + bases[plen], return_tensors="pt")["input_ids"][0][:plen]
            r = run(tok.decode(ids), 1)
            tps.append(r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9))
            cached_last = r.get("prompt_eval_cached_count")
        res[f"prefill_{plen}"] = sum(tps) / len(tps)
        print(f"cold prefill {plen}: {[round(x) for x in tps]} -> {res[f'prefill_{plen}']:.0f} tok/s (cached={cached_last})")

    # decode at 1k context
    ids = tok("z0: " + base, return_tensors="pt")["input_ids"][0][:1024]
    r = run(tok.decode(ids), 64)
    res["decode_ctx_1024"] = r["eval_count"] / (r["eval_duration"] / 1e9)
    print(f"decode ctx=1024: {res['decode_ctx_1024']:.1f} tok/s (prompt {r['prompt_eval_count']} tok)")

    results_dir = os.path.join(ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    out = os.path.join(results_dir, "bench_ollama_results.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print("saved", out)

if __name__ == "__main__":
    main()
