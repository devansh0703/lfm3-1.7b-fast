"""Evaluate official LFM3-1.7B Q4_K_M GGUF quality (ppl + prompt) via HF model skeleton."""
import os, torch, torch.nn.functional as F, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from gguf import GGUFReader, quants
from eval_data import VAL_TEXT
from paths import model_snapshot

SNAP = model_snapshot()
GGUF_PATH = os.environ.get("LFM3_GGUF", "gguf/LFM3-1.7B-Q4_K_M.gguf")

def main():
    tok = AutoTokenizer.from_pretrained(SNAP)
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    r = GGUFReader(GGUF_PATH)
    tmap = {t.name: t for t in r.tensors}
    sd = dict(model.named_parameters())

    def copy(name, gname, transpose=False):
        t = tmap[gname]
        arr = quants.dequantize(t.data, t.tensor_type)
        arr = np.array(arr, dtype=np.float32)
        if transpose:
            arr = arr.T
        target = sd[name]
        if tuple(arr.shape) != tuple(target.shape):
            arr = arr.reshape(target.shape)
        target.data.copy_(torch.from_numpy(np.ascontiguousarray(arr)).to(target.device, dtype=target.dtype))

    with torch.no_grad():
        copy("model.embed_tokens.weight", "token_embd.weight")
        copy("model.embedding_norm.weight", "output_norm.weight")
        for i in range(24):
            p = f"model.layers.{i}"
            g = f"blk.{i}"
            copy(f"{p}.operator_norm.weight", f"{g}.attn_norm.weight")
            copy(f"{p}.post_operator_norm.weight", f"{g}.post_attention_norm.weight")
            copy(f"{p}.ffn_norm.weight", f"{g}.ffn_norm.weight")
            copy(f"{p}.post_ffn_norm.weight", f"{g}.post_ffw_norm.weight")
            copy(f"{p}.feed_forward.w1.weight", f"{g}.ffn_gate.weight")
            copy(f"{p}.feed_forward.w3.weight", f"{g}.ffn_up.weight")
            copy(f"{p}.feed_forward.w2.weight", f"{g}.ffn_down.weight")
            if f"{g}.shortconv.in_proj.weight" in tmap:
                copy(f"{p}.conv.in_proj.weight", f"{g}.shortconv.in_proj.weight")
                copy(f"{p}.conv.out_proj.weight", f"{g}.shortconv.out_proj.weight")
                copy(f"{p}.conv.conv.weight", f"{g}.shortconv.conv.weight")
            else:
                copy(f"{p}.self_attn.q_proj.weight", f"{g}.attn_q.weight")
                copy(f"{p}.self_attn.k_proj.weight", f"{g}.attn_k.weight")
                copy(f"{p}.self_attn.v_proj.weight", f"{g}.attn_v.weight")
                copy(f"{p}.self_attn.o_proj.weight", f"{g}.attn_output.weight")
                copy(f"{p}.self_attn.gate_proj.weight", f"{g}.attn_gate.weight")
                copy(f"{p}.self_attn.q_norm.weight", f"{g}.attn_q_norm.weight")
                copy(f"{p}.self_attn.k_norm.weight", f"{g}.attn_k_norm.weight")
    print("loaded GGUF weights")
    ids = tok(VAL_TEXT, return_tensors="pt")["input_ids"][0][:1024].view(1, -1).to("cuda")
    with torch.no_grad():
        out = model(ids, use_cache=False).logits.float()
        logp = F.log_softmax(out[0, :-1], dim=-1)
        nll = -logp[torch.arange(ids.shape[1] - 1), ids[0, 1:]].mean()
        print(f"GGUF Q4_K_M: ppl {float(nll.exp()):.4f}")
        x = tok("The capital of France is", return_tensors="pt")["input_ids"].to("cuda")
        lg = model(x, use_cache=False).logits[0, -1].float()
        top = torch.topk(lg, 5)
        print("top5:", top.indices.tolist(), [round(v, 2) for v in top.values.tolist()])
        gen = []
        for _ in range(24):
            nt = int(lg.argmax())
            gen.append(nt)
            x = torch.cat([x, torch.tensor([[nt]], device="cuda")], dim=1)
            lg = model(x, use_cache=False).logits[0, -1].float()
        print("gen:", repr(tok.decode(gen)))

if __name__ == "__main__":
    main()
