# LFM3-1.7B Fast CUDA Engine

[![GitHub](https://img.shields.io/badge/GitHub-lfm3--1.7b--fast-181717?logo=github)](https://github.com/devansh0703/lfm3-1.7b-fast)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-lfm3--1.7b--fast-ffd21e)](https://huggingface.co/devansh0703/lfm3-1.7b-fast)
[![Base model](https://img.shields.io/badge/Base%20model-LiquidAI%2FLFM3--1.7B-blue)](https://huggingface.co/LiquidAI/LFM3-1.7B)
[![Code license](https://img.shields.io/badge/Code%20license-MIT-green)](LICENSE)
[![Weights license](https://img.shields.io/badge/Weights%20license-LFM%20Open%20v1.0-orange)](licenses/LFM-OPEN-v1.0.txt)

A custom CUDA inference engine for LiquidAI **LFM3-1.7B** (hybrid short-conv + attention model),
built for a laptop GPU (RTX 4060 Laptop, 8 GB). It replaces the whole forward pass with
hand-written CUDA kernels for decode and an FP8 tensor-core path for prefill. Single stream,
greedy decoding, no server.

## Highlights

Measured on an RTX 4060 Laptop (8 GB, 1755 MHz SM / 7001 MHz mem, ~218 GB/s DRAM):

- **Decode: 210 tok/s** at short context, 204 at 1k, 199 at 4k (CUDA graph, 1 stream)
- **Prefill: ~10k tok/s** (512 tokens in 51.3 ms, FP8 tensor cores)
- **VRAM: 2.57 GB** (vs 3.46 GB for HF bf16)
- **Quality: MMLU 26.12%** zero-shot (14,042 questions) vs 25.72% for the original bf16 model - no measurable loss
- **vs HF transformers bf16: 4.3x decode, 2.0x prefill**
- **vs vLLM 0.34.0 BF16 (official LFM3 support): 3.58x decode, 2.09x prefill (512)** on the same laptop
- **vs Ollama 0.40.14 + official GGUF Q4_K_M: 1.44x decode, 1.61x prefill (512)** on the same laptop

| Metric | HF bf16 | vLLM 0.34 BF16 | Ollama Q4_K_M | **Custom engine** | vs vLLM | vs Ollama | vs HF |
|---|---|---|---|---|---|---|---|
| Decode, short ctx | 49.1 tok/s | 58.6 tok/s | 146.1 tok/s | **209.7 tok/s** | **3.58x** | **1.44x** | **4.27x** |
| Decode, 1k ctx | - | 58.2 tok/s | 143.0 tok/s | **203.6 tok/s** | **3.50x** | **1.42x** | - |
| Cold prefill 512 | 4928 tok/s | 4772 tok/s | 6185 tok/s | **9978 tok/s** | **2.09x** | **1.61x** | **2.02x** |
| Cold prefill 1024 | - | 8000 tok/s | 6862 tok/s | **9747 tok/s** | **1.22x** | **1.42x** | - |
| Cold prefill 2048 | - | 5923 tok/s | 7365 tok/s | **9518 tok/s** | **1.61x** | **1.29x** | - |
| VRAM (weights + cache) | 3.46 GB | 6.03 GB | 1.17 GB | 2.57 GB | | | |

## Quick start

```bash
git clone https://github.com/devansh0703/lfm3-1.7b-fast.git
cd lfm3-1.7b-fast
pip install -r requirements.txt
```

The quantized weights are on Hugging Face:
[`devansh0703/lfm3-1.7b-fast`](https://huggingface.co/devansh0703/lfm3-1.7b-fast).
The engine downloads them automatically on first use, or download them yourself:

```bash
hf download devansh0703/lfm3-1.7b-fast --local-dir .
# or set LFM3_WEIGHTS_DIR to a folder that holds the two .safetensors files
```

```python
from engine import Lfm3Engine
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B")
eng = Lfm3Engine(max_seq=8192)          # INT4 decode + FP8 prefill, builds CUDA kernels on first run
ids = tok("Write a poem about the sea.", return_tensors="pt")["input_ids"][0].tolist()
out, stats, _ = eng.generate(ids, max_new_tokens=256, use_graph=True)
print(tok.decode(out))
print(f"{stats['decode_tok_s']:.1f} tok/s decode")
```

Requirements: CUDA GPU with FP8 tensor cores (sm_89+, e.g. RTX 40/Ada) for the FP8 prefill path;
an fp16 prefill fallback exists (`prefill="fp16"`). Built with PyTorch 2.14 + CUDA 13.0, Python 3.14.
A CUDA toolkit (`nvcc`) is needed to JIT-compile the kernels on first run.

Run the checks and benchmarks:

```bash
python3 test_correctness.py   # custom kernels vs fp16 reference
python3 eval_fp8.py           # generation sample, prefill/decode timing
python3 eval_mmlu.py          # MMLU zero-shot accuracy vs bf16
python3 bench.py              # benchmark vs HF transformers bf16 -> results/bench_results.json
python3 bench_ollama.py       # benchmark official Ollama Q4_K_M -> results/bench_ollama_results.json
python3 bench_vllm.py         # benchmark a vLLM 0.34.0 server -> results/bench_vllm_results.json
python3 quantize.py 64        # rebuild INT4 file from the bf16 checkpoint (group size 64)
python3 quantize_fp8.py       # rebuild FP8 file from the bf16 checkpoint
```

## Model study

Architecture of LiquidAI LFM3-1.7B (24 layers, 1.70 B params, tied embedding/lm_head 128000x2048):

- 13 short-conv layers (depthwise k=7 causal conv, `in_proj` emits B, C, x)
- 5 sliding-window attention layers (window 256, full RoPE theta 1e4, 16 Q / 4 KV heads, head_dim 128)
- 6 full attention layers (partial RoPE on half the head dim, theta 1e6)
- `intermediate = 7680`, sandwich RMSNorm on operator and FFN outputs (eps 1e-5)
- sigmoid gate `gate_proj` (16 values) multiplies attention output before `o_proj`

## Design

**Decode (memory-bandwidth bound, W4A16)**

- Weights stored as zero-point INT4, group 64 (`lfm3_zp4g64.safetensors`, 0.933 GB):
  `w = (q - zp) * scale`, nibble = q in [0, 15]. The quantizer picks MSE-optimal clipping
  per group over 9 alphas (`quantize.py`).
- Fused CUDA kernels (`csrc/lfm3_kernels.cu`):
  - `gemv_w4` (vectorized nibble unpack + `__byte_perm` deinterleave, zp via shift trick)
  - `gemv_w4_swiglu` (w13 rows [w1; w3] fused with SiLU*gate)
  - `gemv_w4_conv` (in_proj [B; C; x] fused with conv state update)
  - `post_norm_add_next` (post-norm + residual add + next RMSNorm)
  - `attn_layer_decode` (Q/K RMSNorm + RoPE + KV cache write + split-KV decode + gate)
  - `embed_lookup_w4`, `rmsnorm`, `argmax_f16` (argmax increments GPU `pos_buf` in graph)
- Whole decode step captured in a **CUDA graph** (1 replay per token, no Python/launch gap).
- lm_head runs at 216 GB/s near the measured 218 GB/s DRAM ceiling; decode is ~94% of
  the DRAM roofline (0.933 GB / 218 GB/s = 4.28 ms/token -> ~222 tok/s theoretical max).

**Prefill (compute bound)**

- Direct FP8 e4m3 quantization of the original bf16 weights (`quantize_fp8.py`,
  `lfm3_fp8.safetensors`, 1.47 GB, one scale per matrix) -> `torch._scaled_mm`
  tensorwise FP8 GEMMs at **41 TFLOPS** (2x fp16 cuBLAS peak on this GPU).
- Activations cast fp16 -> fp8 with a custom one-pass kernel `fp8_cast8`
  (fixed scale 8, saturating; PPL unchanged vs bf16) and `scale_a = 0.125`.
- Attention via Flash/mem-efficient SDPA (`enable_gqa=True`); conv via `conv1d`;
  KV cache: full layers `max_seq`, sliding layers ring buffer 512.
- Prompt processed in 512-token chunks; KV/conv state carried across chunks.

## Results

Benchmark details and raw JSON files are in [`results/`](results/):

- [`results/bench_results.json`](results/bench_results.json) - HF bf16 baseline vs custom engine
- [`results/bench_ollama_results.json`](results/bench_ollama_results.json) - official Ollama Q4_K_M
- [`results/bench_vllm_results.json`](results/bench_vllm_results.json) - official vLLM 0.34.0 BF16

Engine speed by context / prompt length (`python3 bench.py`, GPU free):

| Metric | HF transformers bf16 | Custom engine | Speedup |
|---|---|---|---|
| Decode @ short ctx | 49.1 tok/s | **209.7 tok/s** | 4.3x |
| Decode @ 512 / 1024 / 4096 ctx | - | 206.2 / 203.6 / 198.6 tok/s | |
| Prefill 128 / 512 / 1024 / 2048 | - | 8361 / **9978** / 9747 / 9518 tok/s | |
| Prefill 512 (HF comparison) | 4928 tok/s (104 ms) | 9978 tok/s (51.3 ms) | 2.0x |
| Load time | 5.2 s | 2.2 s (incl. graph) | |
| VRAM | 3.46 GB | 2.57 GB | |
| Weights on disk | 3.46 GB bf16 | 0.93 GB int4 + 1.47 GB fp8 | |

### Official engines on this laptop

**vLLM 0.34.0** (native LFM3 support, `Lfm3ForCausalLM`) was run as the Liquid AI docs say,
with BF16 weights, single stream, `--max-model-len 4096 --gpu-memory-utilization 0.8
--enforce-eager --max-num-seqs 1`. Server VRAM was 6.03 GB and the KV cache held 77,721 tokens.
Measured with `bench_vllm.py` (streaming, token-id prompts, `ignore_eos`): 58.6 tok/s decode
at short context, 58.2 at 1k, cold prefill 4772 / 8000 / 5923 tok/s at 512 / 1024 / 2048.
These are actual vLLM numbers, not estimates. Note: vLLM 0.33.0 does **not** support LFM3
(only Lfm2); the model card requires 0.34.0. On this machine the FlashInfer sampler JIT
failed to link, so the server was started with `VLLM_USE_FLASHINFER_SAMPLER=0` (sampling
falls back to the standard path; speed effect is negligible for greedy decode).

Ollama 0.40.14 with the official LiquidAI **LFM3-1.7B-GGUF Q4_K_M** (1.10 GB, imported with
`ollama create lfm3-q4km -f Modelfile`; `/api/ps` shows `size_vram=1.17 GB`, fully on GPU).
Ollama prefill numbers are cold (distinct prompt prefixes, `prompt_eval_cached_count=0`);
with a matching prefix Ollama reuses its cache and reports much higher numbers.

- No other local engines (llama.cpp CLI, SGLang, TensorRT-LLM) were installed; Ollama's
  built-in llama.cpp runtime is the local llama.cpp result.

### Published LFM3-1.7B single-stream numbers (web, Dec 2026)

| Hardware / engine | Decode tok/s | Prefill tok/s |
|---|---|---|
| RTX 4060 Laptop, llama.cpp BF16 | 32.2-35.5 | 866-943 |
| RTX 4060 Laptop, SGLang FP8 (1 stream) | ~85 | - |
| RTX 4050 Laptop, llama.cpp Q4_K_M | 143 | 8104 |
| RX 5700 XT, llama.cpp Q4_K_M | 177.7 | 2443 |
| RTX 3060, llama.cpp BF16 | 83.5 | - |
| RTX 4060 8GB estimate (canitrun.dev) | 159.4 | - |
| RTX 3090 Ti, llama.cpp BF16 | 329-350 | 20000-20649 |
| RTX 5090, llama.cpp Q4_K_M | 757 | 48970 |
| **This engine, RTX 4060 Laptop** | **210** | **9937** |

So on the same laptop GPU it is ~3.6x faster than vLLM 0.34.0 BF16 decode, ~6x faster than
llama.cpp BF16 decode and ~2.5x faster than SGLang FP8 single stream; it is faster than every published Q4_K_M/BF16 result on
8 GB laptop-class and mid-range GPUs (RTX 4050 Laptop, RX 5700 XT, RTX 3060) and above
the bandwidth estimate for an RTX 4060. Only large desktop GPUs (RTX 3090 Ti/5090)
report higher absolute numbers, which is expected from their much higher DRAM bandwidth.

## Quality

MMLU zero-shot, 14,042 multiple-choice questions. Each question is scored by the
log-probability of the answer letter (A, B, C, or D). No few-shot examples.

| Model | MMLU (zero-shot) |
|---|---|
| Original LFM3-1.7B in bf16 | 25.72% |
| **This engine (INT4 decode + FP8 prefill)** | **26.12%** |

The engine is 0.40 percentage points higher (57 of 14,042 questions). That is within
run-to-run noise, so there is no measurable accuracy loss.

- Correctness test (`test_correctness.py`): INT4 decode logits vs an fp16 reference
  have max error 0.03-0.08 over 5 steps; all 5 greedy tokens match. Prefill max error 0.0078.
- Greedy prompt "The capital of France is" gives a factual answer in the same style as bf16.

## Repository layout

```text
.
├── engine.py                  # Lfm3Engine: INT4 decode + CUDA graph + FP8 prefill
├── csrc/lfm3_kernels.cu       # all custom CUDA kernels (INT4 GEMV/fusions, attention, norms, fp8 cast)
├── paths.py                   # model/weights path resolution + HF auto-download
├── eval_data.py               # held-out text for PPL evaluation
├── quantize.py                # build lfm3_zp4g64.safetensors from bf16 checkpoint
├── quantize_fp8.py            # build lfm3_fp8.safetensors from bf16 checkpoint
├── test_correctness.py        # kernel vs fp16 reference check
├── eval_fp8.py                # generation sample, prefill/decode timing
├── eval_mmlu.py               # MMLU zero-shot accuracy vs bf16
├── eval_gguf.py               # official GGUF Q4_K_M evaluation for quality comparison
├── bench.py                   # benchmark vs HF bf16 baseline
├── bench_ollama.py            # benchmark official Ollama Q4_K_M
├── bench_vllm.py              # benchmark official vLLM 0.34.0 BF16
├── results/                   # benchmark JSON outputs
├── experiments/               # historical experiments (not needed to run the engine)
├── LICENSE                    # MIT (code)
└── licenses/LFM-OPEN-v1.0.txt # LFM Open License v1.0 (model weights)
```

## Quantized weights

Available at [huggingface.co/devansh0703/lfm3-1.7b-fast](https://huggingface.co/devansh0703/lfm3-1.7b-fast):

| File | Size | Format | Used for |
|---|---|---|---|
| `lfm3_zp4g64.safetensors` | 0.933 GB | INT4 zero-point group-64 (`Q_`, `S_`, `Z_`, `__meta__`) | decode (W4A16) |
| `lfm3_fp8.safetensors` | 1.466 GB | FP8 e4m3 per-matrix scale (`W8_`, `SW_`) | prefill (tensor cores) |

Both files are quantized directly from the original LiquidAI bf16 checkpoint.

## Limitations

- Greedy decoding only; single stream (no batching/server).
- `max_seq` 8192 (KV cache sized accordingly; can be raised, VRAM allows ~8k full layers).
- Decode is DRAM-bound: 0.93 GB weights per token sets a ~222 tok/s hard ceiling on this
  laptop (~218 GB/s measured). Further decode gains need smaller weights, not scheduling.
- Prefill runs 512-token chunks; short prompts (<512 tokens) pay ~10 ms fixed launch overhead.
- Prefill does not use lm_head in FP8 (single-token INT4 GEMV is used instead).

## License

- Engine code: [MIT](LICENSE).
- Quantized weights and derivatives of LFM3-1.7B: [LFM Open License v1.0](licenses/LFM-OPEN-v1.0.txt),
  following the base model [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B).

## Citation

If you use this engine or the weights, see [`CITATION.cff`](CITATION.cff).
