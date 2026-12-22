#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

template<int U>
__global__ void read_bw_kernel(const uint4* __restrict__ x, int64_t n4, float* out) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    uint32_t acc[U];
#pragma unroll
    for (int u = 0; u < U; ++u) acc[u] = 0;
    int64_t i = tid;
    int64_t step = stride * U;
    for (; i + (U - 1) * stride < n4; i += step) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = __ldg(x + i + u * stride);
#pragma unroll
        for (int u = 0; u < U; ++u) acc[u] ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    uint32_t s = 0;
#pragma unroll
    for (int u = 0; u < U; ++u) s ^= acc[u];
    if (s == 0xdeadbeefu) out[0] = 1.0f;
}

__global__ void read_bw_kernel1(const uint4* __restrict__ x, int64_t n4, float* out) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int64_t i = tid; i < n4; i += stride) {
        uint4 v = __ldg(x + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) out[0] = 1.0f;
}

void read_bw(torch::Tensor x, torch::Tensor out, int64_t blocks, int64_t unroll) {
    int64_t n4 = (x.numel() * x.element_size()) / 16;
    auto stream = at::cuda::getCurrentCUDAStream();
    const uint4* p = reinterpret_cast<const uint4*>(x.data_ptr());
    if (unroll == 8) read_bw_kernel<8><<<(int)blocks, 256, 0, stream>>>(p, n4, out.data_ptr<float>());
    else if (unroll == 4) read_bw_kernel<4><<<(int)blocks, 256, 0, stream>>>(p, n4, out.data_ptr<float>());
    else if (unroll == 2) read_bw_kernel<2><<<(int)blocks, 256, 0, stream>>>(p, n4, out.data_ptr<float>());
    else read_bw_kernel1<<<(int)blocks, 256, 0, stream>>>(p, n4, out.data_ptr<float>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("read_bw", &read_bw); }
