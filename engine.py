"""LFM3-1.7B fast inference engine.

Decode: zero-point INT4 W4A16 with custom CUDA kernels + CUDA graph.
Prefill: FP8 e4m3 tensor-core GEMMs (fp16 fallback when FP8 weights are missing).

Weights are looked up in $LFM3_WEIGHTS_DIR, then this repo folder, then downloaded
from https://huggingface.co/devansh0703/lfm3-1.7b-fast.
"""
import os, json, math, time
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.cpp_extension import load
from paths import ROOT, weight_path

FP8_WEIGHTS = weight_path("lfm3_fp8.safetensors", required=False)
BUILD = os.path.join(ROOT, "build")
os.makedirs(BUILD, exist_ok=True)

_ext = None
def get_ext():
    global _ext
    if _ext is None:
        _ext = load(
            name="lfm3_kernels",
            sources=[os.path.join(ROOT, "csrc", "lfm3_kernels.cu")],
            extra_cuda_cflags=["-O3"],
            extra_cflags=["-O3"],
            extra_ldflags=(["-L/usr/local/cuda/targets/x86_64-linux/lib"]
                           if os.path.isdir("/usr/local/cuda/targets/x86_64-linux/lib") else []),
            build_directory=BUILD,
            verbose=False,
        )
    return _ext

H = 2048
INTER = 7680
NH = 16
NKV = 4
HD = 128
EPS = 1e-5
VOCAB = 128000
SLIDING_WINDOW = 256
SLIDING_RING = 512


def make_inv_freq(theta, partial):
    dim = HD
    rope_angles = int(partial * dim) // 2
    inv = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / dim))
    out = torch.zeros(dim // 2, dtype=torch.float32)
    out[: len(inv)] = inv
    return out


class Lfm3Engine:
    def __init__(self, max_seq=8192, quant="lfm3_zp4g64.safetensors", prefill="fp8", build_fp16=None, verbose=True):
        t0 = time.perf_counter()
        self.ext = get_ext()
        self.max_seq = max_seq
        path = quant if os.path.isabs(quant) else weight_path(quant)
        self.dev = torch.device("cuda:0")
        self.qw = {}
        self.sc = {}
        self.zp = {}
        self.fp16_w = {}
        self.fp8_w = None
        self.fp8_s = None
        if build_fp16 is None:
            build_fp16 = (prefill == "fp16")
        fp8_path = FP8_WEIGHTS
        if prefill == "fp8" and fp8_path is None:
            try:
                fp8_path = weight_path("lfm3_fp8.safetensors")
            except Exception:
                fp8_path = None
        if prefill == "fp8" and fp8_path is None:
            prefill = "fp16"
            build_fp16 = True
        self.prefill_mode = prefill
        self.fp8_sa = torch.tensor(0.125, dtype=torch.float32, device=self.dev)
        self.norm = {}
        self.conv_w = {}
        self.kind = []
        self.state_index = {}
        self.kv_cache = {}
        self.conv_state = {}

        with safe_open(path, framework="pt", device="cuda:0") as f:
            meta = json.loads(bytes(f.get_tensor("__meta__").cpu().tolist()).decode())
            self.layer_types = meta["layer_types"]
            self.meta = meta
            self.group = meta["group"]
            self.gshift = {32: 0, 64: 1, 128: 2}[self.group]

            def qload(key):
                return f.get_tensor("Q_" + key), f.get_tensor("S_" + key), f.get_tensor("Z_" + key)

            self.qw["embed"], self.sc["embed"], self.zp["embed"] = qload("embed")
            self.norm["embedding_norm"] = f.get_tensor("model.embedding_norm.weight")

            n_full = 0
            n_slid = 0
            conv_i = 0
            for i, lt in enumerate(self.layer_types):
                p = f"model.layers.{i}"
                L = {"kind": lt, "index": i}
                for nm in ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"]:
                    self.norm[(i, nm)] = f.get_tensor(f"{p}.{nm}.weight")
                for key, src in [("ffn_w13", "ffn_w13"), ("ffn_w2", "ffn_w2")]:
                    self.qw[(i, key)], self.sc[(i, key)], self.zp[(i, key)] = qload(f"{p}.{src}")
                if lt == "conv":
                    self.qw[(i, "in_proj")], self.sc[(i, "in_proj")], self.zp[(i, "in_proj")] = qload(f"{p}.conv_in_proj")
                    self.qw[(i, "out_proj")], self.sc[(i, "out_proj")], self.zp[(i, "out_proj")] = qload(f"{p}.conv_out_proj")
                    self.conv_w[i] = f.get_tensor(f"{p}.conv_weight").contiguous()
                    self.conv_state[i] = torch.zeros(2048 * 6, dtype=torch.float16, device=self.dev)
                    self.state_index[i] = conv_i
                    conv_i += 1
                else:
                    self.qw[(i, "qkvg")], self.sc[(i, "qkvg")], self.zp[(i, "qkvg")] = qload(f"{p}.attn_qkvg")
                    self.qw[(i, "o_proj")], self.sc[(i, "o_proj")], self.zp[(i, "o_proj")] = qload(f"{p}.attn_o_proj")
                    self.norm[(i, "q_norm")] = f.get_tensor(f"{p}.q_norm.weight")
                    self.norm[(i, "k_norm")] = f.get_tensor(f"{p}.k_norm.weight")
                    if lt == "full_attention":
                        kc = torch.empty((NKV, max_seq, HD), dtype=torch.float16, device=self.dev)
                        vc = torch.empty((NKV, max_seq, HD), dtype=torch.float16, device=self.dev)
                        n_full += 1
                    else:
                        kc = torch.empty((NKV, SLIDING_RING, HD), dtype=torch.float16, device=self.dev)
                        vc = torch.empty((NKV, SLIDING_RING, HD), dtype=torch.float16, device=self.dev)
                        n_slid += 1
                    self.kv_cache[i] = (kc, vc)
                self.kind.append(L)
        self.n_full = n_full
        self.n_sliding = n_slid

        self.inv_freq = {
            "full_attention": make_inv_freq(1e6, 0.5).to(self.dev),
            "sliding_attention": make_inv_freq(1e4, 1.0).to(self.dev),
        }

        def f8key(k):
            if k == "embed":
                return "embed"
            i, nm = k
            return f"model.layers.{i}." + {"ffn_w13": "ffn_w13", "ffn_w2": "ffn_w2", "in_proj": "conv_in_proj",
                                            "out_proj": "conv_out_proj", "qkvg": "attn_qkvg", "o_proj": "attn_o_proj"}[nm]

        # fp8 weights for tensor-core prefill (built from original bf16 checkpoint)
        if prefill == "fp8":
            self.fp8_w = {}
            self.fp8_s = {}
            with safe_open(fp8_path, framework="pt", device="cuda:0") as g:
                for k in list(self.qw.keys()):
                    if k == "embed":
                        continue
                    fk = f8key(k)
                    self.fp8_w[k] = g.get_tensor("W8_" + fk).view(torch.float8_e4m3fn)
                    self.fp8_s[k] = g.get_tensor("SW_" + fk)

        # fp16 copies of all linear weights (reference path / tests)
        if build_fp16:
            for k in list(self.qw.keys()):
                if k == "embed":
                    continue
                q = self.qw[k]
                w = torch.empty((q.size(0), q.size(1) * 2), dtype=torch.float16, device=self.dev)
                self.ext.dequant_w4(q, self.sc[k], self.zp[k], w, self.gshift)
                self.fp16_w[k] = w

        # decode workspace (preallocated for graph capture)
        h16 = lambda *n: torch.empty(n, dtype=torch.float16, device=self.dev)
        self.h = h16(H)
        self.n1 = h16(H)
        self.op_in = h16(6144)
        self.op_out = h16(H)
        self.op_y = h16(H)
        self.g13 = h16(2 * INTER)
        self.act = h16(INTER)
        self.ffn_y = h16(H)
        self.qkv = h16(2048 + 512 + 512 + 16)
        self.q_buf = h16(H)
        self.o_buf = h16(H)
        self.logits = h16(VOCAB)
        self.tok_buf = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.pos_buf = torch.randint(0, 4, (1,), dtype=torch.int32, device=self.dev)
        self.seq_cap = 4096
        self.out_seq = torch.zeros(self.seq_cap, dtype=torch.int32, device=self.dev)
        self.step_buf = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.graph = None
        self.scale = HD ** -0.5
        if verbose:
            mem = torch.cuda.memory_allocated() / 1e9
            print(f"[engine] loaded in {time.perf_counter()-t0:.2f}s, VRAM {mem:.2f} GB, max_seq={max_seq}")

    # ---------------------------------------------------------------- decode
    def _decode_step(self):
        e = self.ext
        qw, sc, zp, nm, cw = self.qw, self.sc, self.zp, self.norm, self.conv_w
        gs = self.gshift
        nlayers = len(self.kind)
        e.embed_lookup_w4(self.tok_buf, qw["embed"], sc["embed"], zp["embed"], self.h, gs)
        h = self.h
        e.rmsnorm(h, nm[(0, "operator_norm")], self.n1, EPS)
        for i, L in enumerate(self.kind):
            lt = L["kind"]
            if lt == "conv":
                e.gemv_w4_conv(self.n1, qw[(i, "in_proj")], sc[(i, "in_proj")], zp[(i, "in_proj")],
                               self.op_out, cw[i], self.conv_state[i], gs)
                e.gemv_w4(self.op_out, qw[(i, "out_proj")], sc[(i, "out_proj")], zp[(i, "out_proj")],
                          self.op_y, gs)
            else:
                e.gemv_w4(self.n1, qw[(i, "qkvg")], sc[(i, "qkvg")], zp[(i, "qkvg")], self.qkv, gs)
                kc, vc = self.kv_cache[i]
                if lt == "sliding_attention":
                    ring_mask, cache_len, window = SLIDING_RING - 1, SLIDING_RING, SLIDING_WINDOW
                else:
                    ring_mask, cache_len, window = -1, self.max_seq, 0
                e.attn_layer_decode(self.qkv, nm[(i, "q_norm")], nm[(i, "k_norm")],
                                    self.inv_freq[lt], kc, vc, self.pos_buf,
                                    ring_mask, cache_len, window, self.scale, self.o_buf, EPS)
                e.gemv_w4(self.o_buf, qw[(i, "o_proj")], sc[(i, "o_proj")], zp[(i, "o_proj")],
                          self.op_y, gs)
            e.post_norm_add_next(self.op_y, nm[(i, "post_operator_norm")], h,
                                 nm[(i, "ffn_norm")], self.n1, EPS)
            e.gemv_w4_swiglu(self.n1, qw[(i, "ffn_w13")], sc[(i, "ffn_w13")], zp[(i, "ffn_w13")], self.act, gs)
            e.gemv_w4(self.act, qw[(i, "ffn_w2")], sc[(i, "ffn_w2")], zp[(i, "ffn_w2")], self.ffn_y, gs)
            next_norm = nm[(i + 1, "operator_norm")] if i + 1 < nlayers else nm["embedding_norm"]
            e.post_norm_add_next(self.ffn_y, nm[(i, "post_ffn_norm")], h, next_norm, self.n1, EPS)
        e.gemv_w4(self.n1, qw["embed"], sc["embed"], zp["embed"], self.logits, gs)
        e.argmax_f16(self.logits, self.tok_buf, self.pos_buf, self.out_seq, self.step_buf)

    def capture_graph(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._decode_step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._decode_step()
        self.graph = g
        torch.cuda.synchronize()
        return g

    # ---------------------------------------------------------------- prefill
    def _rope_tables(self, ltype, pos0, Tc):
        inv = self.inv_freq[ltype]
        pos = torch.arange(pos0, pos0 + Tc, device=self.dev, dtype=torch.float32)
        freqs = pos[:, None] * inv[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    @staticmethod
    def _apply_rope(x, cos, sin):
        xf = x.float()
        x1 = xf[..., :64]
        x2 = xf[..., 64:]
        rot = torch.cat([-x2, x1], dim=-1)
        out = xf * cos[:, None, :] + rot * sin[:, None, :]
        return out.to(torch.float16)

    def _lin(self, x, key):
        if self.fp8_w is not None:
            w8 = self.fp8_w[key]
            sw = self.fp8_s[key]
            xc = x.contiguous()
            x8 = torch.empty(xc.shape, dtype=torch.float8_e4m3fn, device=xc.device)
            self.ext.fp8_cast8(xc, x8)
            return torch._scaled_mm(x8, w8.t(), scale_a=self.fp8_sa, scale_b=sw, out_dtype=torch.float16)
        return F.linear(x, self.fp16_w[key])

    def _prefill_layer(self, i, h, pos0, Tc):
        L = self.kind[i]
        lt = L["kind"]
        nm = self.norm
        n = F.rms_norm(h, (H,), nm[(i, "operator_norm")], EPS)
        if lt == "conv":
            inp = self._lin(n, (i, "in_proj"))
            B = inp[:, :H]
            C = inp[:, H:2 * H]
            x = inp[:, 2 * H:]
            g = B * x
            stv = self.conv_state[i].view(2048, 6)
            seq = torch.cat([stv, g.t()], dim=1).contiguous()
            out = F.conv1d(seq.unsqueeze(0), self.conv_w[i].unsqueeze(1), groups=2048)[0]
            stv.copy_(seq[:, -6:])
            y = out.t() * C
            o = self._lin(y, (i, "out_proj"))
        else:
            qkvg = self._lin(n, (i, "qkvg"))
            q = qkvg[:, :2048].view(Tc, NH, HD)
            k = qkvg[:, 2048:2560].view(Tc, NKV, HD)
            v = qkvg[:, 2560:3072].view(Tc, NKV, HD)
            gate = qkvg[:, 3072:3088]
            q = F.rms_norm(q, (HD,), nm[(i, "q_norm")], EPS)
            k = F.rms_norm(k, (HD,), nm[(i, "k_norm")], EPS)
            cos, sin = self._rope_tables(lt, pos0, Tc)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)
            kc, vc = self.kv_cache[i]
            qs = q.transpose(0, 1).unsqueeze(0)
            if lt == "full_attention":
                kc[:, pos0:pos0 + Tc, :] = k.transpose(0, 1)
                vc[:, pos0:pos0 + Tc, :] = v.transpose(0, 1)
                S = pos0 + Tc
                k_all = kc[:, :S, :].unsqueeze(0)
                v_all = vc[:, :S, :].unsqueeze(0)
                if pos0 == 0:
                    attn = F.scaled_dot_product_attention(qs, k_all, v_all, is_causal=True, enable_gqa=True)
                else:
                    idx = torch.arange(S, device=self.dev)
                    cur = pos0 + torch.arange(Tc, device=self.dev)
                    mask = (idx[None, :] <= cur[:, None])[None, None, :, :]
                    attn = F.scaled_dot_product_attention(qs, k_all, v_all, attn_mask=mask, enable_gqa=True)
            else:
                hlen = min(256, pos0)
                parts_k = []
                parts_v = []
                if hlen > 0:
                    hist = torch.arange(pos0 - hlen, pos0, device=self.dev)
                    slots = hist % SLIDING_RING
                    parts_k.append(kc[:, slots, :])
                    parts_v.append(vc[:, slots, :])
                parts_k.append(k.transpose(0, 1))
                parts_v.append(v.transpose(0, 1))
                k_win = torch.cat(parts_k, dim=1)
                v_win = torch.cat(parts_v, dim=1)
                pos_hist = torch.arange(pos0 - hlen, pos0 + Tc, device=self.dev)
                cur = (pos0 + torch.arange(Tc, device=self.dev))[:, None]
                mask = ((pos_hist[None, :] <= cur) & (pos_hist[None, :] >= cur - (SLIDING_WINDOW - 1)))[None, None, :, :]
                attn = F.scaled_dot_product_attention(qs, k_win.unsqueeze(0), v_win.unsqueeze(0),
                                                      attn_mask=mask, enable_gqa=True)
                slots_cur = (pos0 + torch.arange(Tc, device=self.dev)) % SLIDING_RING
                kc[:, slots_cur, :] = k.transpose(0, 1)
                vc[:, slots_cur, :] = v.transpose(0, 1)
            attn = attn[0].transpose(0, 1)  # [Tc, 16, 128]
            attn = (attn * torch.sigmoid(gate).unsqueeze(-1)).reshape(Tc, H)
            o = self._lin(attn, (i, "o_proj"))
        o = F.rms_norm(o, (H,), nm[(i, "post_operator_norm")], EPS)
        h = h + o
        n2 = F.rms_norm(h, (H,), nm[(i, "ffn_norm")], EPS)
        g13 = self._lin(n2, (i, "ffn_w13"))
        a = F.silu(g13[:, :INTER]) * g13[:, INTER:]
        f = self._lin(a, (i, "ffn_w2"))
        f = F.rms_norm(f, (H,), nm[(i, "post_ffn_norm")], EPS)
        return h + f

    @torch.no_grad()
    def prefill(self, ids, chunk=512, return_logits=False):
        """ids: list/1D tensor of token ids. Fills caches/states, sets pos=T, returns next-token logits or argmax."""
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.int32)
        ids = ids.to(dtype=torch.int32, device=self.dev).contiguous().view(-1)
        T = ids.numel()
        assert T > 0 and T <= self.max_seq, f"prompt length {T} > max_seq {self.max_seq}"
        for i in self.conv_state:
            self.conv_state[i].zero_()
        pos0 = 0
        h = None
        while pos0 < T:
            Tc = min(chunk, T - pos0)
            ids_c = ids[pos0:pos0 + Tc].contiguous()
            h = torch.empty((Tc, H), dtype=torch.float16, device=self.dev)
            self.ext.embed_lookup_w4(ids_c, self.qw["embed"], self.sc["embed"], self.zp["embed"], h, self.gshift)
            for i in range(len(self.kind)):
                h = self._prefill_layer(i, h, pos0, Tc)
            pos0 += Tc
        last = F.rms_norm(h[-1:], (H,), self.norm["embedding_norm"], EPS)
        logits = torch.empty(VOCAB, dtype=torch.float16, device=self.dev)
        self.ext.gemv_w4(last.view(-1), self.qw["embed"], self.sc["embed"], self.zp["embed"], logits, self.gshift)
        self.pos_buf[0] = T
        if return_logits:
            return logits
        return int(logits.float().argmax().item())

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=128, use_graph=True, return_logits=False):
        """Greedy generation. Returns (new_token_ids, stats_dict)."""
        if use_graph and self.graph is None:
            self.capture_graph()
        T = len(ids) if not torch.is_tensor(ids) else ids.numel()
        n_steps = max_new_tokens
        assert n_steps <= self.seq_cap
        t_pre0 = time.perf_counter()
        next_tok = self.prefill(ids)
        torch.cuda.synchronize()
        t_pre = time.perf_counter() - t_pre0
        self.tok_buf.fill_(next_tok)
        self.step_buf.zero_()
        torch.cuda.synchronize()
        if use_graph:
            t0 = time.perf_counter()
            for _ in range(n_steps):
                self.graph.replay()
            torch.cuda.synchronize()
            t_dec = time.perf_counter() - t0
            out = self.out_seq[:n_steps].cpu().tolist()
        else:
            out = []
            t0 = time.perf_counter()
            for _ in range(n_steps):
                self._decode_step()
                torch.cuda.synchronize()
                out.append(int(self.tok_buf.item()))
            t_dec = time.perf_counter() - t0
        stats = {"prefill_s": t_pre, "prefill_tok_s": T / t_pre,
                 "decode_s": t_dec, "decode_tok_s": n_steps / t_dec, "prompt_len": T}
        return out, stats, (self.logits.clone() if return_logits else None)
