"""MMLU zero-shot multiple-choice accuracy. Runs in project folder. Does not change model/weights."""
import argparse, json, time, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from paths import model_snapshot

SNAP = model_snapshot()
tok = AutoTokenizer.from_pretrained(SNAP, trust_remote_code=True)
ANSWER_TOKENS = [tok.encode(" " + c, add_special_tokens=False)[0] for c in "ABCD"]

def build_prompt(q, choices):
    lines = ["Question: " + q]
    for i, c in enumerate(choices):
        lines.append(f"{chr(65+i)}. {c}")
    lines.append("Answer:")
    return "\n".join(lines)

def run_engine(out_path):
    from engine import Lfm3Engine
    ds = load_dataset("cais/mmlu", "all", split="test")
    eng = Lfm3Engine(max_seq=4096, prefill="fp8", verbose=False)
    n = 0; correct = 0; t0 = time.time()
    for i, ex in enumerate(ds):
        prompt = build_prompt(ex["question"], ex["choices"])
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        if not isinstance(ids, list):
            ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        logits = eng.prefill(ids, return_logits=True)
        lg = logits.float() if isinstance(logits, torch.Tensor) else torch.tensor(logits).float()
        pred = int(torch.argmax(lg[ANSWER_TOKENS]).item())
        if pred == ex["answer"]:
            correct += 1
        n += 1
        if (i+1) % 200 == 0:
            print(f"ENG {i+1}/{len(ds)} acc={correct/n:.4f} t={time.time()-t0:.0f}s", flush=True)
    acc = correct / n
    print(f"ENGINE DONE {correct}/{n} = {acc:.4f}")
    with open(out_path, "w") as f:
        json.dump({"n": n, "correct": correct, "acc": acc, "elapsed": time.time()-t0}, f, indent=2)

def run_baseline(out_path):
    ds = load_dataset("cais/mmlu", "all", split="test")
    model = AutoModelForCausalLM.from_pretrained(SNAP, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()
    n = 0; correct = 0; t0 = time.time()
    with torch.no_grad():
        for i, ex in enumerate(ds):
            prompt = build_prompt(ex["question"], ex["choices"])
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
            out = model(ids)
            lg = out.logits[0, -1].float()
            pred = int(torch.argmax(lg[ANSWER_TOKENS]).item())
            if pred == ex["answer"]:
                correct += 1
            n += 1
            if (i+1) % 200 == 0:
                print(f"BASE {i+1}/{len(ds)} acc={correct/n:.4f} t={time.time()-t0:.0f}s", flush=True)
    acc = correct / n
    print(f"BASELINE DONE {correct}/{n} = {acc:.4f}")
    with open(out_path, "w") as f:
        json.dump({"n": n, "correct": correct, "acc": acc, "elapsed": time.time()-t0}, f, indent=2)
    del model
    torch.cuda.empty_cache()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["engine", "baseline", "both"], default="both")
    args = ap.parse_args()
    if args.mode in ("engine", "both"):
        run_engine("results/mmlu_engine.json")
    if args.mode in ("baseline", "both"):
        run_baseline("results/mmlu_baseline.json")
