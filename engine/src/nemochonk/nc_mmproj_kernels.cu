// engine/src/nemochonk/nc_mmproj_kernels.cu - GPU kernels of the Pixtral vision encoder (nc_mmproj.hpp).
// The encoder keeps every activation on the card: F32 for the residual stream, F16 for what the GEMMs read
// (the mmproj file's own type). F16 tensors are passed as uint16_t so the header stays plain C++.
#include "nc_mmproj_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::nemochonk {
namespace {

constexpr int kThreads = 256;   // 8 warps of 32 (wave32 on RDNA through hip_compat)

__device__ inline float block_sum(float v, float* sh) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float r = (threadIdx.x < (blockDim.x >> 5)) ? sh[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) r += __shfl_xor_sync(0xFFFFFFFFu, r, off);
        if (lane == 0) sh[0] = r;
    }
    __syncthreads();
    const float out = sh[0];
    __syncthreads();
    return out;
}

__device__ inline float block_max(float v, float* sh) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float r = (threadIdx.x < (blockDim.x >> 5)) ? sh[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) r = fmaxf(r, __shfl_xor_sync(0xFFFFFFFFu, r, off));
        if (lane == 0) sh[0] = r;
    }
    __syncthreads();
    const float out = sh[0];
    __syncthreads();
    return out;
}

// One row per block: x += add (when given), then out = x / rms(x) * w into out16 (F16) or out32 (F32, may be x).
__global__ void k_add_rmsnorm(float* __restrict__ x, const float* __restrict__ add, const float* __restrict__ w,
                              __half* __restrict__ out16, float* out32, int H, float eps) {
    __shared__ float sh[32];
    float* xr = x + (size_t)blockIdx.x * H;
    const float* ar = add ? add + (size_t)blockIdx.x * H : nullptr;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float v = xr[c];
        if (ar) { v += ar[c]; xr[c] = v; }
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float)H + eps);
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const float v = xr[c] * inv * w[c];
        if (out16) out16[(size_t)blockIdx.x * H + c] = __float2half(v);
        else out32[(size_t)blockIdx.x * H + c] = v;
    }
}

// Pixtral 2D RoPE on [N, H] (heads of hd, adjacent pairs), F32 in, F16 out. cos/sin: [N, hd].
__global__ void k_rope_f16(const float* __restrict__ in, const float* __restrict__ rcos, const float* __restrict__ rsin,
                           __half* __restrict__ out, int N, int H, int hd) {
    const size_t pairs = (size_t)N * (H / 2);
    const size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    const int half_h = H / 2, half_d = hd / 2;
    const int tok = (int)(p / half_h);
    const int r = (int)(p % half_h);
    const int h = r / half_d, i = r % half_d;
    const size_t base = (size_t)tok * H + (size_t)h * hd + 2 * i;
    const float x0 = in[base], x1 = in[base + 1];
    const float c = rcos[(size_t)tok * hd + 2 * i], s = rsin[(size_t)tok * hd + 2 * i];
    out[base]     = __float2half(x0 * c - x1 * s);
    out[base + 1] = __float2half(x0 * s + x1 * c);
}

// One row per block: P = softmax(scores * scale) as F16 (scores is overwritten with the exponentials).
__global__ void k_softmax_f16(float* __restrict__ scores, __half* __restrict__ P, int N, float scale) {
    __shared__ float sh[32];
    float* r = scores + (size_t)blockIdx.x * N;
    __half* pr = P + (size_t)blockIdx.x * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        const float v = r[j] * scale;
        r[j] = v;
        mx = fmaxf(mx, v);
    }
    mx = block_max(mx, sh);
    float se = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        const float e = __expf(r[j] - mx);
        r[j] = e;
        se += e;
    }
    const float inv = 1.0f / fmaxf(block_sum(se, sh), 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) pr[j] = __float2half(r[j] * inv);
}

__global__ void k_f32_to_f16(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void k_silu_mul_f16(const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        out[i] = __float2half((gv / (1.0f + __expf(-gv))) * u[i]);
    }
}

__global__ void k_gelu_f16(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = in[i];
        out[i] = __float2half(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    }
}

// The patch merger's input: each sm x sm block of the nh x nw grid as one row of sm*sm*H, channel-major
// (c * sm*sm + dy * sm + dx), as llama.cpp's pixtral patch_merger unfolds it.
__global__ void k_merge_gather(const float* __restrict__ xn, __half* __restrict__ out, int nw, int mw, int M, int sm, int H) {
    const int ss = sm * sm;
    const size_t total = (size_t)M * H * ss;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int m = (int)(idx / ((size_t)H * ss));
    const int rem = (int)(idx % ((size_t)H * ss));
    const int c = rem / ss, q = rem % ss;
    const int dy = q / sm, dx = q % sm;
    const int my = m / mw, mx = m % mw;
    const size_t src = ((size_t)(my * sm + dy) * nw + (size_t)(mx * sm + dx)) * H + c;
    out[idx] = __float2half(xn[src]);
}

inline unsigned blocks_for(size_t n) { return (unsigned)((n + kThreads - 1) / kThreads); }

}  // namespace

void nc_mm_add_rmsnorm(float* x, const float* add, const float* w, uint16_t* out16, float* out32, int rows, int H, float eps) {
    k_add_rmsnorm<<<rows, kThreads>>>(x, add, w, reinterpret_cast<__half*>(out16), out32, H, eps);
}
void nc_mm_rope_f16(const float* in, const float* rcos, const float* rsin, uint16_t* out, int N, int H, int hd) {
    k_rope_f16<<<blocks_for((size_t)N * (H / 2)), kThreads>>>(in, rcos, rsin, reinterpret_cast<__half*>(out), N, H, hd);
}
void nc_mm_softmax_f16(float* scores, uint16_t* P, int N, float scale) {
    k_softmax_f16<<<N, kThreads>>>(scores, reinterpret_cast<__half*>(P), N, scale);
}
void nc_mm_f32_to_f16(const float* in, uint16_t* out, size_t n) {
    k_f32_to_f16<<<blocks_for(n), kThreads>>>(in, reinterpret_cast<__half*>(out), n);
}
void nc_mm_silu_mul_f16(const float* g, const float* u, uint16_t* out, size_t n) {
    k_silu_mul_f16<<<blocks_for(n), kThreads>>>(g, u, reinterpret_cast<__half*>(out), n);
}
void nc_mm_gelu_f16(const float* in, uint16_t* out, size_t n) {
    k_gelu_f16<<<blocks_for(n), kThreads>>>(in, reinterpret_cast<__half*>(out), n);
}
void nc_mm_merge_gather(const float* xn, uint16_t* out, int nw, int mw, int M, int sm, int H) {
    k_merge_gather<<<blocks_for((size_t)M * H * sm * sm), kThreads>>>(xn, reinterpret_cast<__half*>(out), nw, mw, M, sm, H);
}

}  // namespace strata::nemochonk
