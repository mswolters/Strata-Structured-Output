// engine/src/nemochonk/nc_mmproj_kernels.hpp - host launchers of the vision encoder's GPU kernels
// (nc_mmproj_kernels.cu). F16 tensors are uint16_t here; every call runs on the default stream.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::nemochonk {

// x += add (add may be null), then x / rms(x) * w into out16 (F16) or, when out16 is null, out32 (may be x).
void nc_mm_add_rmsnorm(float* x, const float* add, const float* w, uint16_t* out16, float* out32, int rows, int H, float eps);
// Pixtral 2D RoPE of [N, H] (heads of hd), F32 in, F16 out; cos/sin are [N, hd].
void nc_mm_rope_f16(const float* in, const float* rcos, const float* rsin, uint16_t* out, int N, int H, int hd);
// P = softmax(scores * scale) per row of [N, N], as F16 (scores is overwritten).
void nc_mm_softmax_f16(float* scores, uint16_t* P, int N, float scale);
void nc_mm_f32_to_f16(const float* in, uint16_t* out, size_t n);
void nc_mm_silu_mul_f16(const float* g, const float* u, uint16_t* out, size_t n);   // silu(g) * u
void nc_mm_gelu_f16(const float* in, uint16_t* out, size_t n);                      // erf GELU
// Patch merger input: each sm x sm block of the nh x nw grid of xn [N, H] as one F16 row of sm*sm*H (channel-major).
void nc_mm_merge_gather(const float* xn, uint16_t* out, int nw, int mw, int M, int sm, int H);

}  // namespace strata::nemochonk
