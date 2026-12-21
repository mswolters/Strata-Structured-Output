// engine/src/nemochonk/nc_mmproj.hpp - Native Zero-GGML Pixtral GGUF vision encoder (mmproj) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"
#include "nc_mmproj_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {


struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.image_size", 1540);
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err) {
        unload();
        cuda_dev_ = cuda_dev;
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload the small F32 vectors (norms, img_break); the weights are read on the first image (cached_weight_f16)
        if (!gguf_.read_tensor_f32("v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            std::string p = "v.blk." + std::to_string(i);
            if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) return false;
            if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) return false;
        }
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        gguf_.close();
        pre_ln_.clear();
        mm_input_norm_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
        std::lock_guard<std::mutex> lk(w_mu_);
        w_f16_.clear();
    }

    // `borrow` (optional): called once with the bytes of GPU working memory this image needs; it returns device memory
    // the encoder may use until it returns (NcEngine lends the coldest expert cache bands), or nullptr, and then the
    // encoder allocates its own.
    using Borrow = std::function<uint8_t*(size_t)>;

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err, const Borrow& borrow = {}) const {
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err, borrow);
        stbi_image_free(rgb);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err, const Borrow& borrow = {}) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err, borrow);
            stbi_image_free(rgb);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err,
                    const Borrow& borrow = {}) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        const int max_dim = cfg_.image_size;
        double scale = 1.0;
        if (std::max(src_w, src_h) > max_dim) {
            scale = (double)max_dim / (double)std::max(src_w, src_h);
        }
        int dst_w = std::max(unit, ((int)std::round(src_w * scale) / unit) * unit);
        int dst_h = std::max(unit, ((int)std::round(src_h * scale) / unit) * unit);
        dst_w = std::min(dst_w, max_dim);
        dst_h = std::min(dst_h, max_dim);

        // Resize (bilinear) + normalize into CHW F32
        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            float sy = (dst_h > 1) ? (float)y * (src_h - 1) / (dst_h - 1) : 0.0f;
            int y0 = (int)sy, y1 = std::min(y0 + 1, src_h - 1);
            float wy = sy - y0;
            for (int x = 0; x < dst_w; ++x) {
                float sx = (dst_w > 1) ? (float)x * (src_w - 1) / (dst_w - 1) : 0.0f;
                int x0 = (int)sx, x1 = std::min(x0 + 1, src_w - 1);
                float wx = sx - x0;
                for (int c = 0; c < 3; ++c) {
                    float v00 = rgb[(y0 * src_w + x0) * 3 + c];
                    float v01 = rgb[(y0 * src_w + x1) * 3 + c];
                    float v10 = rgb[(y1 * src_w + x0) * 3 + c];
                    float v11 = rgb[(y1 * src_w + x1) * 3 + c];
                    float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                    img[(size_t)c * dst_h * dst_w + y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }

        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        const int sm = cfg_.spatial_merge_size;
        const int mh = nh / sm;
        const int mw = nw / sm;
        const int M = mh * mw;
        const int P = cfg_.projection_dim;
        const int patch_elems = 3 * ps * ps;
        const int merge_in = sm * sm * H;

        // Patch embedding as a GEMM: the image's patches as rows of 3*ps*ps (c, ky, kx: the conv weight's order), F16
        std::vector<uint16_t> cols((size_t)N * patch_elems);
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                uint16_t* dst = cols.data() + (size_t)(py * nw + px) * patch_elems;
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < ps; ++ky) {
                        const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                        for (int kx = 0; kx < ps; ++kx) *dst++ = f32_to_f16_rn(im_row[kx]);
                    }
            }
        }
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        cudaSetDevice(cuda_dev_);
        cublasHandle_t cublas = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            err = "mmproj cublasCreate failed";
            return false;
        }

        // GPU working memory, all of it for this image: F32 residual x, F32 GEMM outputs (t0, t1; the attention scores
        // reuse them), F16 GEMM inputs (q/k/v, later the FFN input), F16 softmax, RoPE tables and the norm weights.
        auto al = [](size_t v) { return (v + 255u) & ~size_t(255); };
        size_t max_w = (size_t)H * patch_elems;
        for (size_t e : {(size_t)H * H, (size_t)H * F, (size_t)H * merge_in, (size_t)P * H, (size_t)P * P})
            max_w = std::max(max_w, e);
        const size_t sz_w   = al(max_w * 2);
        const size_t sz_x   = al((size_t)N * H * 4);
        const size_t sz_t   = al((size_t)N * F * 4);
        const size_t sz_a   = std::max(2 * sz_t, al((size_t)N * N * 4));
        const size_t sz_h16 = al((size_t)N * H * 2);
        const size_t sz_b   = std::max(3 * sz_h16, al((size_t)N * F * 2));
        const size_t sz_p16 = al((size_t)N * N * 2);
        const size_t sz_rope = al((size_t)N * hd * 4);
        const int n_norms = 2 * cfg_.block_count + 2;
        const size_t sz_norm = al((size_t)n_norms * H * 4);
        const size_t ws_bytes = sz_w + sz_x + sz_a + sz_b + 2 * sz_h16 + sz_p16 + 2 * sz_rope + sz_norm;
        uint8_t* ws = borrow ? borrow(ws_bytes) : nullptr;   // lent by the engine (nullptr: allocated here)
        const bool owned = (ws == nullptr);
        if (owned && cudaMalloc((void**)&ws, ws_bytes) != cudaSuccess) {
            cudaGetLastError();
            cublasDestroy(cublas);
            err = "mmproj temporary CUDA alloc failed (" + std::to_string(ws_bytes >> 20) + " MiB)";
            return false;
        }
        size_t off = 0;
        auto take = [&](size_t bytes) { uint8_t* p = ws + off; off += bytes; return p; };
        uint16_t* d_w    = (uint16_t*)take(sz_w);
        float*    d_x    = (float*)take(sz_x);
        uint8_t*  d_a    = take(sz_a);
        float*    d_t0   = (float*)d_a;
        float*    d_t1   = (float*)(d_a + sz_t);
        float*    d_sc   = (float*)d_a;                    // (scores: only while t0/t1 are free)
        uint8_t*  d_b    = take(sz_b);
        uint16_t* d_q16  = (uint16_t*)d_b;
        uint16_t* d_k16  = (uint16_t*)(d_b + sz_h16);
        uint16_t* d_v16  = (uint16_t*)(d_b + 2 * sz_h16);
        uint16_t* d_ff16 = (uint16_t*)d_b;                 // (the FFN input: after q/k/v are done)
        uint16_t* d_hn16 = (uint16_t*)take(sz_h16);        // (also the patches, the merger input, GELU output)
        uint16_t* d_ao16 = (uint16_t*)take(sz_h16);        // (also the merged rows as F16)
        uint16_t* d_p16  = (uint16_t*)take(sz_p16);
        float*    d_cos  = (float*)take(sz_rope);
        float*    d_sin  = (float*)take(sz_rope);
        float*    d_norm = (float*)take(sz_norm);
        float* d_pre_ln = d_norm;
        float* d_mm_in  = d_norm + H;
        auto d_ln1 = [&](int b) { return d_norm + (size_t)(2 + 2 * b) * H; };
        auto d_ln2 = [&](int b) { return d_norm + (size_t)(3 + 2 * b) * H; };

        bool ok = true;
        auto fail = [&](const std::string& what) { if (ok) err = what; ok = false; };
        auto up = [&](void* dst, const void* src, size_t bytes) {
            if (ok && cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) fail("mmproj upload failed");
        };
        up(d_cos, rope_cos.data(), (size_t)N * hd * 4);
        up(d_sin, rope_sin.data(), (size_t)N * hd * 4);
        up(d_pre_ln, pre_ln_.data(), (size_t)H * 4);
        up(d_mm_in, mm_input_norm_.data(), (size_t)H * 4);
        for (int b = 0; b < cfg_.block_count; ++b) {
            up(d_ln1(b), ln1_[(size_t)b].data(), (size_t)H * 4);
            up(d_ln2(b), ln2_[(size_t)b].data(), (size_t)H * 4);
        }

        const float one = 1.0f, zero = 0.0f;
        // C[m x n] (column-major, ldc) = op(A) * B with F16 A and B, F32 accumulation, F32 or F16 C
        auto gemm = [&](bool trans_a, int m, int n, int k, const void* A, int lda, const void* B, int ldb,
                        void* C, int ldc, bool c_f32) {
            if (!ok) return;
            if (cublasGemmEx(cublas, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one,
                             A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb, &zero,
                             C, c_f32 ? CUDA_R_32F : CUDA_R_16F, ldc,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                fail("mmproj cublasGemmEx(F16) failed");
        };
        // out[rows x out_d] = in[rows x in_d] * W^T, W the GGUF tensor [out_d x in_d] (F16, cached in RAM)
        auto linear = [&](const char* tname, const uint16_t* in, int rows, int in_d, int out_d, void* out, bool c_f32) {
            if (!ok) return;
            const std::vector<uint16_t>* w = cached_weight_f16(tname, (size_t)out_d * in_d, err);
            if (w == nullptr) { ok = false; return; }
            up(d_w, w->data(), w->size() * 2);
            gemm(true, out_d, rows, in_d, d_w, in_d, in, in_d, out, out_d, c_f32);
        };
        auto bname = [](int b, const char* t) { return "v.blk." + std::to_string(b) + "." + t; };

        // patches -> x [N, H] F32, then the pre-norm in place
        up(d_hn16, cols.data(), cols.size() * 2);
        linear("v.patch_embd.weight", d_hn16, N, patch_elems, H, d_x, true);
        if (ok) nc_mm_add_rmsnorm(d_x, nullptr, d_pre_ln, nullptr, d_x, N, H, cfg_.norm_eps);
        if (ok) nc_mm_add_rmsnorm(d_x, nullptr, d_ln1(0), d_hn16, nullptr, N, H, cfg_.norm_eps);

        const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            // attention: q, k (RoPE'd) and v as F16 [N, H]; per head scores = q k^T, P = softmax, o = P v
            linear(bname(bi, "attn_q.weight").c_str(), d_hn16, N, H, H, d_t0, true);
            linear(bname(bi, "attn_k.weight").c_str(), d_hn16, N, H, H, d_t1, true);
            linear(bname(bi, "attn_v.weight").c_str(), d_hn16, N, H, H, d_v16, false);
            if (!ok) break;
            nc_mm_rope_f16(d_t0, d_cos, d_sin, d_q16, N, H, hd);
            nc_mm_rope_f16(d_t1, d_cos, d_sin, d_k16, N, H, hd);
            for (int h = 0; h < n_heads && ok; ++h) {
                const size_t ho = (size_t)h * hd;
                gemm(true, N, N, hd, d_k16 + ho, H, d_q16 + ho, H, d_sc, N, true);
                if (ok) nc_mm_softmax_f16(d_sc, d_p16, N, inv_sqrt_d);
                gemm(false, hd, N, N, d_v16 + ho, H, d_p16, N, d_ao16 + ho, H, false);
            }
            linear(bname(bi, "attn_out.weight").c_str(), d_ao16, N, H, H, d_t0, true);
            if (ok) nc_mm_add_rmsnorm(d_x, d_t0, d_ln2(bi), d_hn16, nullptr, N, H, cfg_.norm_eps);   // x += o; norm
            // FFN: silu(gate) * up, down; then x += down and the next norm (the next block's ln1, or the merger's)
            linear(bname(bi, "ffn_gate.weight").c_str(), d_hn16, N, H, F, d_t0, true);
            linear(bname(bi, "ffn_up.weight").c_str(), d_hn16, N, H, F, d_t1, true);
            if (ok) nc_mm_silu_mul_f16(d_t0, d_t1, d_ff16, (size_t)N * F);
            linear(bname(bi, "ffn_down.weight").c_str(), d_ff16, N, F, H, d_t0, true);
            if (!ok) break;
            if (bi + 1 < cfg_.block_count) nc_mm_add_rmsnorm(d_x, d_t0, d_ln1(bi + 1), d_hn16, nullptr, N, H, cfg_.norm_eps);
            else nc_mm_add_rmsnorm(d_x, d_t0, d_mm_in, nullptr, d_t1, N, H, cfg_.norm_eps);       // xn [N, H] in t1
        }

        // patch merger (sm x sm -> 1), then the projector: mm.2(gelu(mm.1(.)))
        if (ok) nc_mm_merge_gather(d_t1, d_hn16, nw, mw, M, sm, H);
        linear("mm.patch_merger.weight", d_hn16, M, merge_in, H, d_t0, true);
        if (ok) nc_mm_f32_to_f16(d_t0, d_ao16, (size_t)M * H);
        linear("mm.1.weight", d_ao16, M, H, P, d_t1, true);
        if (ok) nc_mm_gelu_f16(d_t1, d_hn16, (size_t)M * P);
        linear("mm.2.weight", d_hn16, M, P, P, d_t0, true);

        std::vector<float> p2;
        if (ok) {
            const cudaError_t ke = cudaDeviceSynchronize();
            if (ke != cudaSuccess) fail(std::string("mmproj GPU error: ") + cudaGetErrorString(ke));
        }
        if (ok) {
            p2.resize((size_t)M * P);
            if (cudaMemcpy(p2.data(), d_t0, p2.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) fail("mmproj download failed");
        }
        if (ok) {
            const bool has_brk = !img_break_.empty() && (int)img_break_.size() == P;
            out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
            out_bf16.resize((size_t)out_tokens * P);
            size_t wpos = 0;
            for (int my = 0; my < mh; ++my) {
                for (int mx = 0; mx < mw; ++mx) {
                    const float* src = p2.data() + (size_t)(my * mw + mx) * P;
                    for (int d = 0; d < P; ++d) out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                }
                if (has_brk && my + 1 < mh) {
                    for (int d = 0; d < P; ++d) out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                }
            }
            double sum2 = 0.0; int nans = 0;
            for (float v_i : p2) {
                if (!std::isfinite(v_i)) nans++;
                else sum2 += (double)v_i * v_i;
            }
            std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d)\n",
                         dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
        }

        cudaDeviceSynchronize();   // (lent memory goes back to the expert cache when this returns)
        if (owned) cudaFree(ws);
        cublasDestroy(cublas);
        return ok;
    }

private:
    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        // Matches llama.cpp pixtral.cpp: build_rope_2d(ctx0, cur, pos_h, pos_w, rope_theta, interleave_freq=true)
        // Normal (non-NeoX) adjacent pairs (2*i, 2*i+1) in each half:
        //   first half  [0, hd/2):    pos_h (py), inv_freq_even = base^(-4*i / hd)
        //   second half [hd/2, hd):   pos_w (px), inv_freq_odd  = base^(-(4*i + 2) / hd)
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * hd;
                float* s = out_sin + (size_t)(py * nw + px) * hd;
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * inv_h[(size_t)i];
                    const float tw = px * inv_w[(size_t)i];
                    const float ch = std::cos(th), sh = std::sin(th);
                    const float cw = std::cos(tw), sw = std::sin(tw);
                    c[2 * i]            = ch; c[2 * i + 1]        = ch;
                    s[2 * i]            = sh; s[2 * i + 1]        = sh;
                    c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                    s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
                }
            }
        }
    }

    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const int8_t T[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
        };
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    // Host F32 -> F16, round to nearest even (an F16 GGUF tensor is read as it is; this is for other types).
    static uint16_t f32_to_f16_rn(float f) {
        uint32_t x; std::memcpy(&x, &f, 4);
        const uint32_t sign = (x >> 16) & 0x8000u;
        uint32_t ax = x & 0x7FFFFFFFu;
        if (ax >= 0x7F800000u) return (uint16_t)(sign | 0x7C00u | (ax > 0x7F800000u ? 0x200u : 0u));   // inf / nan
        if (ax >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);                                          // overflow
        if (ax < 0x38800000u) {                                                                          // subnormal / zero
            if (ax < 0x33000000u) return (uint16_t)sign;
            const uint32_t m = (ax & 0x7FFFFFu) | 0x800000u;
            const int shift = 126 - (int)(ax >> 23);                                                     // 14..24
            uint32_t r = m >> shift;
            const uint32_t rem = m & ((1u << shift) - 1u), halfway = 1u << (shift - 1);
            if (rem > halfway || (rem == halfway && (r & 1u))) ++r;
            return (uint16_t)(sign | r);
        }
        uint32_t r = ((ax - 0x38000000u) >> 13);
        const uint32_t rem = ax & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
        return (uint16_t)(sign | r);
    }

    // A linear weight as F16, read from the GGUF on the first image and kept in RAM for every later one. An F16 tensor
    // (the mmproj-F16 file) is its own bytes; any other type is dequantized and rounded to F16 once.
    const std::vector<uint16_t>* cached_weight_f16(const std::string& tname, size_t elems, std::string& err) const {
        std::lock_guard<std::mutex> lk(w_mu_);
        auto it = w_f16_.find(tname);
        if (it == w_f16_.end()) {
            std::vector<uint16_t> wh(elems);
            const GgufTensorInfo* ti = gguf_.find(tname);
            if (ti == nullptr) { err = "missing GGUF tensor: " + tname; return nullptr; }
            if (ti->qtype == NcQuantType::F16 && ti->nbytes == elems * 2) {
                if (!gguf_.read_tensor(tname, wh.data(), elems * 2, err)) return nullptr;
            } else {
                std::vector<float> wf;
                if (!gguf_.read_tensor_f32(tname, wf, err)) return nullptr;
                if (wf.size() != elems) { err = "mmproj linear dim mismatch for " + tname; return nullptr; }
                for (size_t i = 0; i < elems; ++i) wh[i] = f32_to_f16_rn(wf[i]);
            }
            it = w_f16_.emplace(tname, std::move(wh)).first;
        }
        if (it->second.size() != elems) { err = "mmproj linear dim mismatch for " + tname; return nullptr; }
        return &it->second;
    }

    bool loaded_ = false;
    int cuda_dev_ = 0;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    mutable std::mutex w_mu_;
    mutable std::unordered_map<std::string, std::vector<uint16_t>> w_f16_;   // (node-based: pointers stay valid)
    std::vector<float> pre_ln_, mm_input_norm_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
};

} // namespace strata::nemochonk
