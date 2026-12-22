// Custom CUDA kernels for LFM3-1.7B zero-point INT4 (W4A16) inference, v3.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be CUDA")

__device__ __forceinline__ __half2 h2_from_bits(uint32_t b) {
    __half2 h;
    memcpy(&h, &b, 4);
    return h;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_all(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------- dequant W4
// qw: uint8 [N, K/2] nibbles q, scales fp16 [N, K/G], zp packed uint8 [N, ceil((K/G)/2)]
// group G = 32 << gshift.  out: fp16 [N, K]
__global__ void dequant_w4_kernel(const uint8_t* __restrict__ qw,
                                  const half* __restrict__ scales,
                                  const uint8_t* __restrict__ zp,
                                  half* __restrict__ out, int N, int K, int gshift) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int k8s = K >> 3;
    int64_t n8 = (int64_t)N * k8s;
    if (idx >= n8) return;
    int64_t row = idx / k8s;
    int k8 = (int)(idx % k8s);
    int ngroups = k8s >> (gshift + 2);  // K / G
    int gidx = k8 >> (gshift + 2);
    float sc = __half2float(__ldg(scales + row * ngroups + gidx));
    int zpstride = (ngroups + 1) >> 1;
    uint8_t zbyte = __ldg(zp + row * zpstride + (gidx >> 1));
    int zpv = (gidx & 1) ? (int)(zbyte >> 4) : (int)(zbyte & 0xF);
    uint32_t w = reinterpret_cast<const uint32_t*>(qw + row * (K >> 1))[k8];
    half2* dst = reinterpret_cast<half2*>(out + row * K + (k8 << 3));
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t byte = (w >> (8 * p)) & 0xFF;
        int lo = (int)(byte & 0xF) - zpv;
        int hi = (int)(byte >> 4) - zpv;
        dst[p] = __floats2half2_rn(lo * sc, hi * sc);
    }
}

void dequant_w4(torch::Tensor qw, torch::Tensor scales, torch::Tensor zp, torch::Tensor out, int64_t gshift) {
    CHECK_CUDA(qw); CHECK_CUDA(scales); CHECK_CUDA(out);
    int N = qw.size(0), K = qw.size(1) * 2;
    int64_t n8 = (int64_t)N * (K >> 3);
    int threads = 256;
    int blocks = (int)((n8 + threads - 1) / threads);
    dequant_w4_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        qw.data_ptr<uint8_t>(), reinterpret_cast<const half*>(scales.data_ptr<at::Half>()),
        zp.data_ptr<uint8_t>(), reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        N, K, (int)gshift);
}

// ------------------------------------------------------------- embed lookup
__global__ void embed_lookup_w4_kernel(const int* __restrict__ ids,
                                       const uint8_t* __restrict__ qw,
                                       const half* __restrict__ scales,
                                       const uint8_t* __restrict__ zp,
                                       half* __restrict__ out, int T, int K, int gshift) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tok = ids[t];
    int ngroups = K >> (5 + gshift);
    const uint32_t* qrow = reinterpret_cast<const uint32_t*>(qw + (int64_t)tok * (K >> 1));
    const half* srow = scales + (int64_t)tok * ngroups;
    const uint8_t* zrow = zp + (int64_t)tok * ((ngroups + 1) >> 1);
    half* orow = out + (int64_t)t * K;
    int n8 = K >> 3;
    for (int k8 = threadIdx.x; k8 < n8; k8 += blockDim.x) {
        int gidx = k8 >> (gshift + 2);
        float sc = __half2float(__ldg(srow + gidx));
        uint8_t zbyte = __ldg(zrow + (gidx >> 1));
        int zpv = (gidx & 1) ? (int)(zbyte >> 4) : (int)(zbyte & 0xF);
        uint32_t w = qrow[k8];
        half2* dst = reinterpret_cast<half2*>(orow + (k8 << 3));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t byte = (w >> (8 * p)) & 0xFF;
            int lo = (int)(byte & 0xF) - zpv;
            int hi = (int)(byte >> 4) - zpv;
            dst[p] = __floats2half2_rn(lo * sc, hi * sc);
        }
    }
}

void embed_lookup_w4(torch::Tensor ids, torch::Tensor qw, torch::Tensor scales, torch::Tensor zp,
                     torch::Tensor out, int64_t gshift) {
    CHECK_CUDA(ids); CHECK_CUDA(qw); CHECK_CUDA(scales); CHECK_CUDA(out);
    int T = ids.size(0), K = qw.size(1) * 2;
    TORCH_CHECK(ids.scalar_type() == at::kInt, "ids must be int32");
    int threads = 256;
    embed_lookup_w4_kernel<<<T, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int>(), qw.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(scales.data_ptr<at::Half>()),
        zp.data_ptr<uint8_t>(), reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        T, K, (int)gshift);
}

// ------------------------------------------------------------- rmsnorm
__global__ void rmsnorm_kernel(const half* __restrict__ x, const half* __restrict__ w,
                               half* __restrict__ out, int K, float eps) {
    int row = blockIdx.x;
    const half* xr = x + (int64_t)row * K;
    half* orow = out + (int64_t)row * K;
    float sum = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = __half2float(__ldg(xr + i));
        sum = fmaf(v, v, sum);
    }
    sum = warp_reduce_sum(sum);
    __shared__ float smem[32];
    int w_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[w_id] = sum;
    __syncthreads();
    if (w_id == 0) {
        float t = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.f;
        t = warp_reduce_sum(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    float inv = rsqrtf(smem[0] / K + eps);
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = __half2float(xr[i]) * inv * __half2float(__ldg(w + i));
        orow[i] = __float2half_rn(v);
    }
}

void rmsnorm(torch::Tensor x, torch::Tensor w, torch::Tensor out, double eps) {
    CHECK_CUDA(x); CHECK_CUDA(w); CHECK_CUDA(out);
    int rows = x.numel() / x.size(-1), K = x.size(-1);
    int threads = K >= 512 ? 256 : 128;
    rmsnorm_kernel<<<rows, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(w.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()), K, (float)eps);
}

// Fused, vectorized: h = h + rmsnorm(y, post_w); n_out = rmsnorm(h, next_w)   (K=2048, 256 threads)
__global__ void __launch_bounds__(256) post_norm_add_next_kernel(
    const half* __restrict__ y, const half* __restrict__ post_w, half* __restrict__ h,
    const half* __restrict__ next_w, half* __restrict__ n_out, int K, float eps) {
    __shared__ float red1[8], red2[8];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint4* yp = reinterpret_cast<const uint4*>(y) + tid;
    const uint4* pw = reinterpret_cast<const uint4*>(post_w) + tid;
    uint4* hp = reinterpret_cast<uint4*>(h) + tid;
    const uint4* nw = reinterpret_cast<const uint4*>(next_w) + tid;
    uint4* np = reinterpret_cast<uint4*>(n_out) + tid;
    uint4 y4 = __ldg(yp), pw4 = __ldg(pw), h4 = *hp, nw4 = __ldg(nw);
    half2 yh[4], pwh[4], hh[4], nwh[4];
    memcpy(yh, &y4, 16); memcpy(pwh, &pw4, 16); memcpy(hh, &h4, 16); memcpy(nwh, &nw4, 16);
    float yf[8];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(yh[i]);
        yf[2 * i] = f.x; yf[2 * i + 1] = f.y;
        sum = fmaf(f.x, f.x, sum);
        sum = fmaf(f.y, f.y, sum);
    }
    sum = warp_reduce_sum_all(sum);
    if (lane == 0) red1[warp] = sum;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red1[w];
    float inv = rsqrtf(tot / K + eps);
    float hf[8];
    float sum2 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 pf = __half22float2(pwh[i]);
        float2 hv = __half22float2(hh[i]);
        float v0 = hv.x + yf[2 * i] * inv * pf.x;
        float v1 = hv.y + yf[2 * i + 1] * inv * pf.y;
        hf[2 * i] = v0; hf[2 * i + 1] = v1;
        sum2 = fmaf(v0, v0, sum2);
        sum2 = fmaf(v1, v1, sum2);
    }
    sum2 = warp_reduce_sum_all(sum2);
    if (lane == 0) red2[warp] = sum2;
    __syncthreads();
    float tot2 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += red2[w];
    float inv2 = rsqrtf(tot2 / K + eps);
    half2 oh[4], on[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 nf = __half22float2(nwh[i]);
        oh[i] = __floats2half2_rn(hf[2 * i], hf[2 * i + 1]);
        on[i] = __floats2half2_rn(hf[2 * i] * inv2 * nf.x, hf[2 * i + 1] * inv2 * nf.y);
    }
    uint4 oh4, on4;
    memcpy(&oh4, oh, 16);
    memcpy(&on4, on, 16);
    *hp = oh4;
    *np = on4;
}

void post_norm_add_next(torch::Tensor y, torch::Tensor post_w, torch::Tensor h,
                        torch::Tensor next_w, torch::Tensor n_out, double eps) {
    int K = y.numel();
    TORCH_CHECK(K == 2048, "post_norm_add_next expects K=2048");
    post_norm_add_next_kernel<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(y.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(post_w.data_ptr<at::Half>()),
        reinterpret_cast<half*>(h.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(next_w.data_ptr<at::Half>()),
        reinterpret_cast<half*>(n_out.data_ptr<at::Half>()), K, (float)eps);
}

// ------------------------------------------------------------- GEMV W4A16 v3
// EPI: 0 = plain (R rows -> y), 1 = swiglu (gate/up pairs -> y[c]), 2 = conv gate (B,C,x -> conv, y[d])
template <int R, int EPI>
__global__ void __launch_bounds__(256) gemv_w4_v3_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ qw,
    const half* __restrict__ scales, const uint8_t* __restrict__ zp,
    half* __restrict__ y, int N, int K, int split_dim, int gshift,
    const half* __restrict__ conv_w, half* __restrict__ state) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gwarp = blockIdx.x * (blockDim.x >> 5) + warp;
    int rowidx[R];
    if (EPI == 0) {
        int r0 = gwarp * R;
        if (r0 >= N) return;
#pragma unroll
        for (int r = 0; r < R; ++r) rowidx[r] = r0 + r;
    } else if (EPI == 1) {
        int c0 = gwarp * (R / 2);
        if (c0 >= N) return;
#pragma unroll
        for (int p = 0; p < R / 2; ++p) {
            rowidx[2 * p] = c0 + p;
            rowidx[2 * p + 1] = split_dim + c0 + p;
        }
    } else {
        int d = gwarp;
        if (d >= N) return;
        rowidx[0] = d;
        rowidx[1] = split_dim + d;
        rowidx[2] = 2 * split_dim + d;
    }
    const int nchunks = K >> 5;
    const int ngroups = nchunks >> gshift;
    const int zpstride = (ngroups + 1) >> 1;
    const uint4* wrow[R];
    const half* srow[R];
    const uint8_t* zrow[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        wrow[r] = reinterpret_cast<const uint4*>(qw + (int64_t)rowidx[r] * (K >> 1));
        srow[r] = scales + (int64_t)rowidx[r] * ngroups;
        zrow[r] = zp + (int64_t)rowidx[r] * zpstride;
    }
    float tot[R];
#pragma unroll
    for (int r = 0; r < R; ++r) tot[r] = 0.f;
    const __half2 h1032 = __float2half2_rn(1032.0f);
    const uint32_t C64 = 0x64646464u;
    for (int base = 0; base < nchunks; base += 32) {
        int c = base + lane;
        if (c < nchunks) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (int64_t)c * 32);
            uint4 xa = __ldg(xp + 0), xb = __ldg(xp + 1), xc = __ldg(xp + 2), xd = __ldg(xp + 3);
            uint32_t xw[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w,
                               xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
            __half2 xe[8], xo[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u0 = xw[2 * j], u1 = xw[2 * j + 1];
                xe[j] = h2_from_bits(__byte_perm(u0, u1, 0x5410));
                xo[j] = h2_from_bits(__byte_perm(u0, u1, 0x7632));
            }
            __half2 xs2 = __hadd2(
                __hadd2(__hadd2(xe[0], xe[1]), __hadd2(xe[2], xe[3])),
                __hadd2(__hadd2(xe[4], xe[5]), __hadd2(xe[6], xe[7])));
            __half2 xt2 = __hadd2(
                __hadd2(__hadd2(xo[0], xo[1]), __hadd2(xo[2], xo[3])),
                __hadd2(__hadd2(xo[4], xo[5]), __hadd2(xo[6], xo[7])));
            float2 xsf = __half22float2(__hadd2(xs2, xt2));
            float xsum = xsf.x + xsf.y;
            uint4 wv4[R];
#pragma unroll
            for (int r = 0; r < R; ++r) wv4[r] = __ldg(wrow[r] + c);
            __half2 acc2[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc2[r][q] = __float2half2_rn(0.f);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                __half2 x0 = xe[2 * q], x1 = xe[2 * q + 1];
                __half2 x2 = xo[2 * q], x3 = xo[2 * q + 1];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    uint32_t word = (q == 0) ? wv4[r].x : (q == 1) ? wv4[r].y : (q == 2) ? wv4[r].z : wv4[r].w;
                    uint32_t u = word & 0x0F0F0F0Fu;
                    uint32_t v = (word >> 4) & 0x0F0F0F0Fu;
                    __half2 a = __hsub2(h2_from_bits(__byte_perm(u, C64, 0x5150)), h1032);
                    __half2 b = __hsub2(h2_from_bits(__byte_perm(u, C64, 0x5352)), h1032);
                    __half2 cc = __hsub2(h2_from_bits(__byte_perm(v, C64, 0x5150)), h1032);
                    __half2 d = __hsub2(h2_from_bits(__byte_perm(v, C64, 0x5352)), h1032);
                    __half2 aq = acc2[r][q];
                    aq = __hfma2(a, x0, aq);
                    aq = __hfma2(b, x1, aq);
                    aq = __hfma2(cc, x2, aq);
                    aq = __hfma2(d, x3, aq);
                    acc2[r][q] = aq;
                }
            }
            int gidx = c >> gshift;
            int zb_off = gidx >> 1;
            int zshift = (gidx & 1) << 2;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                __half2 s0 = __hadd2(__hadd2(acc2[r][0], acc2[r][1]), __hadd2(acc2[r][2], acc2[r][3]));
                float fsum = __half2float(s0.x) + __half2float(s0.y);
                float sc = __half2float(__ldg(srow[r] + gidx));
                uint8_t zbyte = __ldg(zrow[r] + zb_off);
                int zpv = (int)((zbyte >> zshift) & 0xF);
                float val = fsum + (float)(8 - zpv) * xsum;
                tot[r] = fmaf(val, sc, tot[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = tot[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        tot[r] = v;
    }
    if (lane == 0) {
        if (EPI == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) y[rowidx[r]] = __float2half_rn(tot[r]);
        } else if (EPI == 1) {
#pragma unroll
            for (int p = 0; p < R / 2; ++p) {
                float g = tot[2 * p];
                float u = tot[2 * p + 1];
                float s = g / (1.f + __expf(-g));
                y[gwarp * (R / 2) + p] = __float2half_rn(s * u);
            }
        } else {
            int d = gwarp;
            half B16 = __float2half_rn(tot[0]);
            half C16 = __float2half_rn(tot[1]);
            half x16 = __float2half_rn(tot[2]);
            half g = __hmul(B16, x16);
            half* st = state + (int64_t)d * 6;
            const half* w = conv_w + (int64_t)d * 7;
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 6; ++k) acc = fmaf(__half2float(st[k]), __half2float(__ldg(w + k)), acc);
            acc = fmaf(__half2float(g), __half2float(__ldg(w + 6)), acc);
            st[0] = st[1]; st[1] = st[2]; st[2] = st[3]; st[3] = st[4]; st[4] = st[5]; st[5] = g;
            y[d] = __float2half_rn(acc * __half2float(C16));
        }
    }
}

void gemv_w4(torch::Tensor x, torch::Tensor qw, torch::Tensor scales, torch::Tensor zp,
             torch::Tensor y, int64_t gshift) {
    int N = qw.size(0), K = qw.size(1) * 2;
    TORCH_CHECK(x.numel() == K && K % 128 == 0 && N % 4 == 0, "bad gemv dims");
    constexpr int R = 4, WARPS = 8;
    int warps = N / R;
    int blocks = (warps + WARPS - 1) / WARPS;
    gemv_w4_v3_kernel<R, 0><<<blocks, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()), qw.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(scales.data_ptr<at::Half>()), zp.data_ptr<uint8_t>(),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), N, K, 0, (int)gshift, nullptr, nullptr);
}

void gemv_w4_swiglu(torch::Tensor x, torch::Tensor qw, torch::Tensor scales, torch::Tensor zp,
                    torch::Tensor y, int64_t gshift) {
    int N = qw.size(0), K = qw.size(1) * 2;
    int M = N / 2;
    TORCH_CHECK(x.numel() == K && K % 128 == 0 && M % 2 == 0, "bad swiglu dims");
    constexpr int R = 4, WARPS = 8;
    int warps = M / (R / 2);
    int blocks = (warps + WARPS - 1) / WARPS;
    gemv_w4_v3_kernel<R, 1><<<blocks, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()), qw.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(scales.data_ptr<at::Half>()), zp.data_ptr<uint8_t>(),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), M, K, M, (int)gshift, nullptr, nullptr);
}

void gemv_w4_conv(torch::Tensor x, torch::Tensor qw, torch::Tensor scales, torch::Tensor zp,
                  torch::Tensor y, torch::Tensor conv_w, torch::Tensor state, int64_t gshift) {
    int N = qw.size(0), K = qw.size(1) * 2;
    int D = N / 3;
    TORCH_CHECK(x.numel() == K && K % 128 == 0 && D == 2048, "bad conv dims");
    constexpr int R = 3, WARPS = 8;
    int warps = D;
    int blocks = (warps + WARPS - 1) / WARPS;
    gemv_w4_v3_kernel<R, 2><<<blocks, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()), qw.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(scales.data_ptr<at::Half>()), zp.data_ptr<uint8_t>(),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), D, K, D, (int)gshift,
        reinterpret_cast<const half*>(conv_w.data_ptr<at::Half>()),
        reinterpret_cast<half*>(state.data_ptr<at::Half>()));
}

// ------------------------------------------------------------- attention (fused prep + decode v2)
// grid 16 blocks (q heads), 256 threads = 8 warps split KV
__global__ void __launch_bounds__(256) attn_layer_decode_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ q_norm_w,
    const half* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    const int* __restrict__ pos_ptr,
    int ring_mask, int cache_len, int window, float scale, float eps,
    half* __restrict__ o_out) {
    const int qh = blockIdx.x;
    const int kvh = qh >> 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int pos = pos_ptr[0];
    const int slot = (ring_mask >= 0) ? (pos & ring_mask) : pos;
    __shared__ float qn[128], qsh[128];
    __shared__ float kn[128], ksh[128], vsh[128];
    __shared__ float red[8];
    __shared__ float sm[8], sl[8];
    __shared__ float sacc[8][128];
    __shared__ float wgt[8];
    __shared__ float invden_s;
    const int d = tid & 127;
    const bool is_q = (tid < 128);
    float val = is_q ? __half2float(__ldg(qkv + qh * 128 + d))
                     : __half2float(__ldg(qkv + 2048 + kvh * 128 + d));
    float sq = warp_reduce_sum(val * val);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float total = is_q ? (red[0] + red[1] + red[2] + red[3]) : (red[4] + red[5] + red[6] + red[7]);
    float inv = rsqrtf(total / 128.f + eps);
    const half* nw = is_q ? q_norm_w : k_norm_w;
    float normed = __half2float(__float2half_rn(val * inv * __half2float(__ldg(nw + d))));
    if (is_q) qn[d] = normed; else kn[d] = normed;
    __syncthreads();
    int idx = d & 63;
    float angle = (float)pos * inv_freq[idx];
    float cs = cosf(angle), sn = sinf(angle);
    if (is_q) {
        float partner = (d < 64) ? -qn[d + 64] : qn[d - 64];
        qsh[d] = normed * cs + partner * sn;
    } else {
        float partner = (d < 64) ? -kn[d + 64] : kn[d - 64];
        float kout = normed * cs + partner * sn;
        ksh[d] = kout;
        half vh = __ldg(qkv + 2560 + kvh * 128 + d);
        vsh[d] = __half2float(vh);
        if ((qh & 3) == 0) {
            int64_t base = ((int64_t)kvh * cache_len + slot) * 128;
            k_cache[base + d] = __float2half_rn(kout);
            v_cache[base + d] = vh;
        }
    }
    __syncthreads();
    const int split = warp;
    const int dimoff = lane * 4;
    float q0 = qsh[dimoff + 0], q1 = qsh[dimoff + 1], q2 = qsh[dimoff + 2], q3 = qsh[dimoff + 3];
    int start = (window > 0) ? max(0, pos - window + 1) : 0;
    int len_past = pos - start;
    int chunk = (len_past + 7) >> 3;
    int begin = start + split * chunk;
    int end = min(pos - 1, begin + chunk - 1);
    int64_t head_off = (int64_t)kvh * cache_len * 128;
    const half* kb = k_cache + head_off;
    const half* vb = v_cache + head_off;
    float m = -1e30f, l = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int p = begin;
#define LOADKV(P, KK0, KK1, VV0, VV1)                                              \
    {                                                                             \
        int sl_ = (ring_mask >= 0) ? ((P) & ring_mask) : (P);                      \
        uint2 kk_ = *reinterpret_cast<const uint2*>(kb + (int64_t)sl_ * 128 + dimoff); \
        uint2 vv_ = *reinterpret_cast<const uint2*>(vb + (int64_t)sl_ * 128 + dimoff); \
        KK0 = __half22float2(h2_from_bits(kk_.x));                                \
        KK1 = __half22float2(h2_from_bits(kk_.y));                                \
        VV0 = __half22float2(h2_from_bits(vv_.x));                                \
        VV1 = __half22float2(h2_from_bits(vv_.y));                                \
    }
    for (; p + 3 <= end; p += 4) {
        float2 k00, k01, k10, k11, k20, k21, k30, k31;
        float2 v00, v01, v10, v11, v20, v21, v30, v31;
        LOADKV(p, k00, k01, v00, v01);
        LOADKV(p + 1, k10, k11, v10, v11);
        LOADKV(p + 2, k20, k21, v20, v21);
        LOADKV(p + 3, k30, k31, v30, v31);
        float d0 = q0 * k00.x + q1 * k00.y + q2 * k01.x + q3 * k01.y;
        float d1 = q0 * k10.x + q1 * k10.y + q2 * k11.x + q3 * k11.y;
        float d2 = q0 * k20.x + q1 * k20.y + q2 * k21.x + q3 * k21.y;
        float d3 = q0 * k30.x + q1 * k30.y + q2 * k31.x + q3 * k31.y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
            d3 += __shfl_xor_sync(0xffffffffu, d3, o);
        }
        float s0 = d0 * scale, s1 = d1 * scale, s2 = d2 * scale, s3 = d3 * scale;
        float mn = fmaxf(fmaxf(m, fmaxf(s0, s1)), fmaxf(s2, s3));
        float alpha = __expf(m - mn);
        float p0 = __expf(s0 - mn), p1 = __expf(s1 - mn), p2 = __expf(s2 - mn), p3 = __expf(s3 - mn);
        l = l * alpha + (p0 + p1) + (p2 + p3);
        a0 = a0 * alpha + p0 * v00.x + p1 * v10.x + p2 * v20.x + p3 * v30.x;
        a1 = a1 * alpha + p0 * v00.y + p1 * v10.y + p2 * v20.y + p3 * v30.y;
        a2 = a2 * alpha + p0 * v01.x + p1 * v11.x + p2 * v21.x + p3 * v31.x;
        a3 = a3 * alpha + p0 * v01.y + p1 * v11.y + p2 * v21.y + p3 * v31.y;
        m = mn;
    }
    for (; p <= end; ++p) {
        float2 k0, k1, v0, v1;
        LOADKV(p, k0, k1, v0, v1);
        float dd = q0 * k0.x + q1 * k0.y + q2 * k1.x + q3 * k1.y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dd += __shfl_xor_sync(0xffffffffu, dd, o);
        float s = dd * scale;
        float mn = fmaxf(m, s);
        float alpha = __expf(m - mn);
        float pw = __expf(s - mn);
        l = l * alpha + pw;
        a0 = a0 * alpha + pw * v0.x;
        a1 = a1 * alpha + pw * v0.y;
        a2 = a2 * alpha + pw * v1.x;
        a3 = a3 * alpha + pw * v1.y;
        m = mn;
    }
#undef LOADKV
    if (split == 0) {
        float k0 = ksh[dimoff + 0], k1 = ksh[dimoff + 1], k2 = ksh[dimoff + 2], k3 = ksh[dimoff + 3];
        float dd = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dd += __shfl_xor_sync(0xffffffffu, dd, o);
        float s = dd * scale;
        float v0 = vsh[dimoff + 0], v1 = vsh[dimoff + 1], v2 = vsh[dimoff + 2], v3 = vsh[dimoff + 3];
        float mn = fmaxf(m, s);
        float alpha = __expf(m - mn), pw = __expf(s - mn);
        l = l * alpha + pw;
        a0 = a0 * alpha + pw * v0;
        a1 = a1 * alpha + pw * v1;
        a2 = a2 * alpha + pw * v2;
        a3 = a3 * alpha + pw * v3;
        m = mn;
    }
    sm[split] = m;
    sl[split] = l;
    sacc[split][dimoff + 0] = a0;
    sacc[split][dimoff + 1] = a1;
    sacc[split][dimoff + 2] = a2;
    sacc[split][dimoff + 3] = a3;
    __syncthreads();
    if (tid == 0) {
        float M = sm[0];
#pragma unroll
        for (int s = 1; s < 8; ++s) M = fmaxf(M, sm[s]);
        float denom = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float wv = __expf(sm[s] - M);
            wgt[s] = wv;
            denom += wv * sl[s];
        }
        invden_s = (denom > 0.f) ? (1.f / denom) : 0.f;
    }
    __syncthreads();
    if (tid < 128) {
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) acc += wgt[s] * sacc[s][tid];
        float gate = 1.f / (1.f + __expf(-__half2float(__ldg(qkv + 3072 + qh))));
        o_out[qh * 128 + tid] = __float2half_rn(acc * invden_s * gate);
    }
}

void attn_layer_decode(torch::Tensor qkv, torch::Tensor q_norm_w, torch::Tensor k_norm_w,
                       torch::Tensor inv_freq, torch::Tensor k_cache, torch::Tensor v_cache,
                       torch::Tensor pos, int64_t ring_mask, int64_t cache_len, int64_t window,
                       double scale, torch::Tensor o_out, double eps) {
    attn_layer_decode_kernel<<<16, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(q_norm_w.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(k_norm_w.data_ptr<at::Half>()),
        inv_freq.data_ptr<float>(),
        reinterpret_cast<half*>(k_cache.data_ptr<at::Half>()),
        reinterpret_cast<half*>(v_cache.data_ptr<at::Half>()),
        pos.data_ptr<int>(), (int)ring_mask, (int)cache_len, (int)window,
        (float)scale, (float)eps,
        reinterpret_cast<half*>(o_out.data_ptr<at::Half>()));
}

// ------------------------------------------------------------- swiglu (debug helper)
__global__ void swiglu_kernel(const half* __restrict__ g, half* __restrict__ out, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    float x = __half2float(__ldg(g + i));
    float s = x / (1.f + __expf(-x));
    out[i] = __float2half_rn(s * __half2float(__ldg(g + M + i)));
}

void swiglu(torch::Tensor g, torch::Tensor out) {
    int M = out.numel();
    swiglu_kernel<<<(M + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(g.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()), M);
}

// ------------------------------------------------------------- argmax
__global__ void __launch_bounds__(1024) argmax_kernel(
    const half* __restrict__ logits, int N,
    int* __restrict__ tok_out, int* __restrict__ pos_ptr,
    int* __restrict__ out_seq, int* __restrict__ step_ptr) {
    __shared__ float sv[32];
    __shared__ int si[32];
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;
    float best = -1e30f;
    int bidx = 0;
    for (int i = tid; i < N; i += 1024) {
        float v = __half2float(__ldg(logits + i));
        if (v > best) { best = v; bidx = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, o);
        int oi = __shfl_down_sync(0xffffffffu, bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0) { sv[wid] = best; si[wid] = bidx; }
    __syncthreads();
    if (wid == 0) {
        best = sv[lane];
        bidx = si[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best, o);
            int oi = __shfl_down_sync(0xffffffffu, bidx, o);
            if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
        }
        if (lane == 0) {
            tok_out[0] = bidx;
            if (pos_ptr != nullptr) pos_ptr[0] += 1;
            if (out_seq != nullptr) {
                int s = step_ptr[0];
                out_seq[s] = bidx;
                step_ptr[0] = s + 1;
            }
        }
    }
}

void argmax_f16(torch::Tensor logits, torch::Tensor tok_out, c10::optional<torch::Tensor> pos,
                c10::optional<torch::Tensor> out_seq, c10::optional<torch::Tensor> step) {
    int N = logits.numel();
    int* pos_ptr = nullptr;
    int* seq_ptr = nullptr;
    int* step_ptr = nullptr;
    if (pos.has_value()) pos_ptr = pos.value().data_ptr<int>();
    if (out_seq.has_value()) seq_ptr = out_seq.value().data_ptr<int>();
    if (step.has_value()) step_ptr = step.value().data_ptr<int>();
    argmax_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(logits.data_ptr<at::Half>()), N,
        tok_out.data_ptr<int>(), pos_ptr, seq_ptr, step_ptr);
}

// Quantize fp16 activations to fp8 e4m3 with fixed scale 8 (saturating).
// Kernel pairs with _scaled_mm(scale_a=0.125): 1 pass over the data.
__global__ void fp8_cast8_kernel(const __half* __restrict__ x, uint8_t* __restrict__ out, int64_t n2) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    half2 h = reinterpret_cast<const half2*>(x)[i];
    float2 f = __half22float2(h);
    f.x *= 8.0f;
    f.y *= 8.0f;
    __nv_fp8x2_storage_t p = __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
    static_assert(sizeof(__nv_fp8x2_storage_t) == 2, "fp8x2 size");
    uint16_t u = *reinterpret_cast<uint16_t*>(&p);
    reinterpret_cast<uint16_t*>(out)[i] = u;
}

void fp8_cast8(torch::Tensor x, torch::Tensor out) {
    int64_t n = x.numel();
    TORCH_CHECK(n % 2 == 0, "fp8_cast8 needs even numel");
    int64_t n2 = n / 2;
    auto stream = at::cuda::getCurrentCUDAStream();
    int threads = 256;
    int64_t blocks = (n2 + threads - 1) / threads;
    fp8_cast8_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr()), reinterpret_cast<uint8_t*>(out.data_ptr()), n2);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dequant_w4", &dequant_w4);
    m.def("embed_lookup_w4", &embed_lookup_w4);
    m.def("rmsnorm", &rmsnorm);
    m.def("post_norm_add_next", &post_norm_add_next);
    m.def("gemv_w4", &gemv_w4);
    m.def("gemv_w4_swiglu", &gemv_w4_swiglu);
    m.def("gemv_w4_conv", &gemv_w4_conv);
    m.def("attn_layer_decode", &attn_layer_decode);
    m.def("swiglu", &swiglu);
    m.def("argmax_f16", &argmax_f16);
    m.def("fp8_cast8", &fp8_cast8);
}
