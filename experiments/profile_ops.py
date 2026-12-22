"""Profile per-kernel times and decode speed (v3)."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, time
from engine import Lfm3Engine, H, INTER, EPS

eng = Lfm3Engine(max_seq=8192, verbose=True)
e = eng.ext
gs = eng.gshift
torch.cuda.synchronize()

def bench(fn, iters=200, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return s.elapsed_time(en) / iters * 1000.0

print("== GEMV kernels ==")
def g(k):
    return eng.qw[k], eng.sc[k], eng.zp[k]
tests = [
    ("out_proj 2048x2048", lambda: e.gemv_w4(eng.op_out, *g((0,"out_proj")), eng.op_y, gs), (0,"out_proj")),
    ("ffn_w2 2048x7680", lambda: e.gemv_w4(eng.act, *g((0,"ffn_w2")), eng.ffn_y, gs), (0,"ffn_w2")),
    ("qkvg 3088x2048", lambda: e.gemv_w4(eng.n1, *g((2,"qkvg")), eng.qkv, gs), (2,"qkvg")),
    ("lm_head 128000x2048", lambda: e.gemv_w4(eng.n1, *g("embed"), eng.logits, gs), "embed"),
    ("w13_swiglu 15360x2048", lambda: e.gemv_w4_swiglu(eng.n1, *g((0,"ffn_w13")), eng.act, gs), (0,"ffn_w13")),
    ("in_proj_conv 6144x2048", lambda: e.gemv_w4_conv(eng.n1, *g((0,"in_proj")), eng.op_out, eng.conv_w[0], eng.conv_state[0], gs), (0,"in_proj")),
]
for name, fn, key in tests:
    us = bench(fn)
    qw, sc, zp = g(key)
    nbytes = qw.numel() + sc.numel() * 2 + zp.numel()
    print(f"{name:24s} {us:7.1f} us  {nbytes/us/1e3:6.1f} GB/s")
print("== other ==")
print(f"rmsnorm:  {bench(lambda: e.rmsnorm(eng.h, eng.norm[(0,'operator_norm')], eng.n1, EPS)):.1f} us")
print(f"post_norm_add_next: {bench(lambda: e.post_norm_add_next(eng.op_y, eng.norm[(0,'post_operator_norm')], eng.h, eng.norm[(0,'ffn_norm')], eng.n1, EPS)):.1f} us")
print(f"argmax:   {bench(lambda: e.argmax_f16(eng.logits, eng.tok_buf, None, None, None)):.1f} us")
eng.pos_buf[0] = 100
kc, vc = eng.kv_cache[2]
print(f"attn_layer(full,t=100): {bench(lambda: e.attn_layer_decode(eng.qkv, eng.norm[(2,'q_norm')], eng.norm[(2,'k_norm')], eng.inv_freq['full_attention'], kc, vc, eng.pos_buf, -1, 8192, 0, eng.scale, eng.o_buf, EPS)):.1f} us")
eng.pos_buf[0] = 1000
print(f"attn_layer(full,t=1000): {bench(lambda: e.attn_layer_decode(eng.qkv, eng.norm[(2,'q_norm')], eng.norm[(2,'k_norm')], eng.inv_freq['full_attention'], kc, vc, eng.pos_buf, -1, 8192, 0, eng.scale, eng.o_buf, EPS)):.1f} us")
eng.pos_buf[0] = 2000
kc2, vc2 = eng.kv_cache[4]
print(f"attn_layer(slide,t=2000): {bench(lambda: e.attn_layer_decode(eng.qkv, eng.norm[(4,'q_norm')], eng.norm[(4,'k_norm')], eng.inv_freq['sliding_attention'], kc2, vc2, eng.pos_buf, 511, 512, 256, eng.scale, eng.o_buf, EPS)):.1f} us")

# graph decode timing at various positions (prefill real prompt to fill caches)
from transformers import AutoTokenizer
from paths import model_snapshot
SNAP = model_snapshot()
tok=AutoTokenizer.from_pretrained(SNAP)
eng.capture_graph()
prompt_ids = tok("The capital of France is", return_tensors="pt")["input_ids"][0].tolist()
eng.prefill(prompt_ids)
eng.tok_buf.fill_(4741)
# extend context to ~1000 tokens using a long prompt prefill once
long_ids = tok(("The quick brown fox jumps over the lazy dog. "*40), return_tensors="pt")["input_ids"][0][:1024].tolist()
for name, ids in [("short(6)", prompt_ids), ("~1k", long_ids)]:
    eng.prefill(ids)
    eng.tok_buf.fill_(4741)
    eng.step_buf.zero_()
    torch.cuda.synchronize()
    s = torch.cuda.Event(True); en = torch.cuda.Event(True)
    N = 200
    s.record()
    for _ in range(N): eng.graph.replay()
    en.record(); torch.cuda.synchronize()
    us = s.elapsed_time(en) / N * 1000
    print(f"graph decode ctx={name}: {us:.1f} us/token = {1e6/us:.1f} tok/s")
# prefill speed
ids512 = long_ids[:512]
for _ in range(2): eng.prefill(ids512)
torch.cuda.synchronize()
t0=time.perf_counter()
for _ in range(5): eng.prefill(ids512)
torch.cuda.synchronize()
dt=(time.perf_counter()-t0)/5
print(f"prefill 512: {512/dt:.0f} tok/s ({dt*1000:.0f} ms)")
