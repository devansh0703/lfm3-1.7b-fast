"""Reference baseline: HF transformers LFM3-1.7B, timing + reference outputs."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os, sys, time, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from paths import model_snapshot
SNAP = model_snapshot()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_outputs.json")

def main():
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(SNAP)
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    print("loaded", sum(p.numel() for p in model.parameters())/1e9, "B params")
    print("attn impl:", model.config._attn_implementation)

    msgs = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    ids = ids.to("cuda") if torch.is_tensor(ids) else torch.tensor(ids, device="cuda")
    print("prompt ids:", ids.shape)

    with torch.no_grad():
        out = model(ids, use_cache=True)
        logits = out.logits[0, -1].float()
        top = torch.topk(logits, 5)
        print("last logits top5:", top.indices.tolist(), [round(x, 3) for x in top.values.tolist()])
        argmax = int(logits.argmax())
        print("argmax token:", argmax, repr(tok.decode([argmax])))

        # greedy generation (manual loop to be explicit) 32 tokens
        gen = []
        cur = ids
        past = None
        t0 = time.perf_counter()
        next_tok = argmax
        for i in range(32):
            cur = torch.tensor([[next_tok]], device="cuda")
            out = model(cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax())
            gen.append(next_tok)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"greedy decode: {32/dt:.1f} tok/s")
        print("gen text:", repr(tok.decode(gen)))

        # forward on 512 tokens for prefill timing
        long_ids = ids.repeat(1, 20)[:, :512]
        for _ in range(2):
            model(long_ids, use_cache=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            model(long_ids, use_cache=False)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 5
        print(f"prefill 512: {512/dt:.0f} tok/s ({dt*1000:.0f} ms)")

    # dump hidden-state / logit fingerprints for correctness comparison later
    with torch.no_grad():
        out = model(ids, use_cache=True)
        h = model.model.embed_tokens(ids)
        ref = {"prompt_ids": ids[0].tolist(), "argmax": argmax,
               "logits_tail": out.logits[0, -1, :64].float().tolist(),
               "gen": gen, "gen_text": tok.decode(gen)}
    with open(OUT, "w") as f:
        json.dump(ref, f)
    print("saved", OUT)

if __name__ == "__main__":
    main()
