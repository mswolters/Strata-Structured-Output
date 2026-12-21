// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"
#include "nc_sampling.hpp"
#include "strata/core/conversation_memory.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

bool parse_i32_safe(const std::string& s, int& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
    out = (int)v;
    return true;
}

bool parse_u64_safe(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return false;
    out = (uint64_t)v;
    return true;
}

bool parse_f32_safe(const std::string& s, float& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int v = 0;
        if (!item.empty() && parse_i32_safe(item, v)) out.push_back(v);
    }
    return out;
}

bool parse_csv_ints_strict(const std::string& s, std::vector<int>& out) {
    out.clear();
    if (s.empty()) return false;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int v = 0;
        if (!parse_i32_safe(item, v)) return false;
        out.push_back(v);
    }
    return !out.empty();
}

// An `image=` value of a GEN line: a path ends at the next space, so serve sends a space as %20 and a percent sign as
// %25 (serve/hy4_kind.encode_path); any %XX is decoded.
std::string pct_decode(const std::string& s) {
    auto hex = [](char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; };
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && hex(s[i + 1]) && hex(s[i + 2])) {
            o += static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else {
            o += s[i];
        }
    }
    return o;
}

// Shared with MTP speculative sampling (nc_sampling.hpp), so both draw from exactly the same distribution.
int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return nc_sample_logits(logits.data(), (int)logits.size(), NcSamplingParams{temp, top_p, min_p, top_k}, rng);
}

void print_usage() {
    std::fprintf(stderr,
        "strata-nemochonk %s - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n"
        "  strata-nemochonk --model DIR --port 8080 [--host 127.0.0.1] [options]\n\n"
        "Options:\n"
        "  --model PATH           HF safetensors directory OR GGUF file/directory (auto-detected, native Strata)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --gpus N               Number of GPUs (1 or 2, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (requires --gpus 1)\n"
        "  --peer-direct 0|1      Direct hardware PCIe flag signaling for --peer-device (or STRATA_PEER_DIRECT_SIGNAL=1)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --ctx N                Max KV context length (default: 8192)\n"
        "  --chunk N              Prefill chunk size (default: 0 = auto: 8192 with --prefill-stream 1 and\n"
        "                         --prefill-lend 1 on one GPU, smaller when the expert cache is small; else 256..4096)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 0.375)\n"
        "  --elastic 0|1          Enable CUDA VMM elastic KV <-> experts VRAM borrowing (default: 0)\n"
        "  --kv-init N            Initial mapped KV tokens when --elastic 1 (default: 4096)\n"
        "  --kv bf16|q8_0|q4_0    DSA K/V cache quantization format (default: bf16)\n"
        "  --kv-resident N        Stream DSA K/V from pinned RAM; keep the N newest tokens per DSA layer in VRAM\n"
        "                         (default: 0 = off, the whole --ctx in VRAM). Not with --elastic.\n"
        "  --prefill-stream 0|1   Prompt chunks upload the experts not in VRAM over PCIe and compute them on the GPU\n"
        "                         (1, default) or compute them on the CPU (0, the old path)\n"
        "  --prefill-stream-min N Smallest chunk in tokens that uploads (default: 0 = auto 256)\n"
        "  --prefill-stream-slots N  VRAM staging slots, one expert each (default: 0 = auto 48)\n"
        "  --prefill-cpu-share 0|1   The CPU computes the experts with the fewest tokens of an uploading chunk\n"
        "                         beside the GPU (default: auto = 1)\n"
        "  --prefill-lend 0|1     A prompt's chunk buffers borrow the coldest expert cache slots while it is read\n"
        "                         and give them back for decode (1, default; one GPU, not --elastic) or stay\n"
        "                         allocated for the whole chunk (0, the old path)\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)\n"
        "  --expert-profile P     Hot-expert preload profile: auto | off | PATH (default: auto)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --mtp-dir PATH         External Safetensors dir or GGUF file supplying MTP head\n"
        "  --mtp-gguf PATH        Alias for --mtp-dir when supplying an MTP GGUF file\n"
        "  --mtp-depth K          MTP draft depth 1..5 (default: 3)\n"
        "  --mtp-adaptive 0|1     Dynamically adapt MTP depth to acceptance EMA (default: 1)\n"
        "  --mtp-sample 0|1       Use MTP drafts for --temp > 0 too, via exact speculative sampling (default: 1)\n"
        "  --mtp-check N          Debug: N greedy tokens one at a time, then the same tokens 3 at a time, then with\n"
        "                         step_mtp_greedy; prints where they differ and the reference top1-top2 logit gap\n"
        "  --mmproj PATH          Pixtral GGUF vision projector (mmproj-q8_0.gguf)\n"
        "  --image PATH           Image file to attach to --chat (requires --mmproj)\n"
        "  --lookup N             N-gram / suffix lookup min match (0 = off, 3 = recommended)\n"
        "  --lookup-max-t N       Max suffix lookup draft tokens 1..5 (default: 5)\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --port N               Run OpenAI-compatible HTTP+SSE server on port N (Strata Web UI & bench)\n"
        "  --host ADDR            Bind address for --port server (default: 127.0.0.1)\n"
        "  --served-model-name S  Model ID advertised by /v1/models (default: basename of --model)\n"
        "  --conversation-cache-mib N  RAM for parked conversations with --serve/--port, so alternating\n"
        "                         conversations reuse their prompts (default: 40%% of the RAM left above the floor\n"
        "                         after the model loads, at most 8192, in steps of 256, off under 1024; 0 = off)\n"
        "  --conversation-cache-slots N  Most parked conversations (default: 4; 0 = off)\n"
        "  --conversation-cache-min-free-mib N  RAM floor: a park is skipped when less than the snapshot plus\n"
        "                         N MiB is available (default: 2560)\n"
        "  --conversation-cache-min-tokens N  A conversation shorter than N tokens is not parked (default: 0 = park all)\n"
        "  --version              Print version\n",
        NEMOCHONK_VERSION);
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    size_t n_shards = 0, n_tensors = 0;
    const bool is_gguf = NcGgufDir::is_gguf_path(model_dir);
    if (is_gguf) {
        NcGgufDir gguf;
        if (!gguf.open(model_dir, err) || !parse_nc_config_from_gguf(gguf, cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = gguf.shard_paths().size();
        n_tensors = gguf.tensors().size();
    } else {
        if (!parse_nc_config(model_dir + "/params.json", cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        SafetensorsDir st;
        if (!st.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = st.shard_paths.size();
        n_tensors = st.tensors.size();
    }
    std::printf("architecture:       MistralLarge5 / NemoChonk\n");
    std::printf("format:             %s (%zu shard(s), %zu tensors)\n",
                is_gguf ? "Native GGUF (native Strata)" : "Safetensors", n_shards, n_tensors);
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    return 0;
}

int run_serve(NcEngine& eng, const NcEngineOpts& opts) {
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
    // Structured output (GEN ... grammar=1, Strata's server sends one `MASK <hex>` line before every token): HIP builds
    // only, as the main engine.  n_vocab sizes the MASK lines.
#if defined(STRATA_USE_HIP)
    const char* token_mask_info = " token_mask=1";
#else
    const char* token_mask_info = "";
#endif
    // images=1: --mmproj is loaded, so GEN takes `image=<path>` keys (one per [IMG] placeholder of the ids)
    const char* images_info = eng.has_mmproj() ? " images=1" : "";
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=%d blocks=%d vocab=%d chunk=%d vram_experts=%d/%d mtp=%d%s%s n_vocab=%d "
                "conversation_cache_mib=%lld conversation_cache_slots=%d\n",
                pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, eng.max_chunk(),
                pl.total_vram_experts, pl.total_moe_experts, (int)pl.mtp_loaded, token_mask_info, images_info, cfg.vocab_size,
                (long long)eng.conversation_cache_mib(), eng.conversation_cache_slots());
    std::printf("READY %d stop\n", opts.max_ctx);
    std::fflush(stdout);

    struct ServeCmd {
        uint64_t seq = 0;
        std::string line;
    };
    struct ServeStdinQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<ServeCmd> cmds;
        // grammar=1: `MASK <hex>` lines never join `cmds`; each is tagged with the seq of the last GEN read before it,
        // so it belongs to that request (a mask left after its request ended is stale and dropped by the next one)
        std::deque<ServeCmd> masks;
        bool eof = false;
        std::atomic<uint64_t> gen_seq{0};
        std::atomic<uint64_t> stop_seq{0};
        std::atomic<bool> stop_requested{false};
        std::atomic<bool> quit_requested{false};
    } sq;

    std::thread stdin_thread([&sq]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> lk(sq.mu);   // (wakes a grammar request waiting for its MASK)
                sq.cv.notify_all();
                continue;
            }
            if (ln.compare(0, 4, "MASK") == 0 && (ln.size() == 4 || ln[4] == ' ')) {
                {
                    std::lock_guard<std::mutex> lk(sq.mu);
                    sq.masks.push_back({sq.gen_seq.load(std::memory_order_acquire), std::move(ln)});
                }
                sq.cv.notify_all();
                continue;
            }
            if (ln == "QUIT" || ln == "EXIT") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                sq.quit_requested.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(sq.mu);
                    sq.cmds.push_back({0, std::move(ln)});
                }
                sq.cv.notify_one();
                break;
            }
            uint64_t seq = 0;
            if (ln.rfind("GEN ", 0) == 0) {
                seq = sq.gen_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
            }
            {
                std::lock_guard<std::mutex> lk(sq.mu);
                sq.cmds.push_back({seq, std::move(ln)});
            }
            sq.cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(sq.mu);
            sq.eof = true;
        }
        sq.cv.notify_all();
    });

    // grammar=1: the next `MASK` line of request `seq` (older ones are stale and dropped).  1: `out` holds it; 0: STOP,
    // QUIT or the end of stdin; -1: none within `timeout_s` (STRATA_GRAMMAR_MASK_TIMEOUT_S, default 60).
    auto wait_mask = [&sq](uint64_t seq, std::string& out) -> int {
        static const int timeout_s = [] {
            const char* e = std::getenv("STRATA_GRAMMAR_MASK_TIMEOUT_S");
            return e != nullptr && std::atoi(e) > 0 ? std::atoi(e) : 60;
        }();
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
        std::unique_lock<std::mutex> lk(sq.mu);
        for (;;) {
            while (!sq.masks.empty() && sq.masks.front().seq < seq) sq.masks.pop_front();
            if (!sq.masks.empty() && sq.masks.front().seq == seq) {
                out = std::move(sq.masks.front().line);
                sq.masks.pop_front();
                return 1;
            }
            if (sq.quit_requested.load(std::memory_order_acquire) || sq.stop_seq.load(std::memory_order_acquire) >= seq ||
                sq.stop_requested.load(std::memory_order_acquire) || sq.eof) return 0;
            if (std::chrono::steady_clock::now() >= until) return -1;
            sq.cv.wait_for(lk, std::chrono::milliseconds(500));
        }
    };

    for (;;) {
        ServeCmd cmd;
        {
            std::unique_lock<std::mutex> lk(sq.mu);
            sq.cv.wait(lk, [&]() { return !sq.cmds.empty() || sq.eof; });
            if (sq.cmds.empty()) break;
            cmd = std::move(sq.cmds.front());
            sq.cmds.pop_front();
        }

        const std::string& line = cmd.line;
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;

        if (line.rfind("GEN ", 0) == 0) {
            const uint64_t my_seq = cmd.seq;
            sq.stop_requested.store(sq.stop_seq.load(std::memory_order_acquire) >= my_seq,
                                    std::memory_order_release);
            auto is_stopped = [&]() -> bool {
                return sq.quit_requested.load(std::memory_order_acquire) ||
                       sq.stop_seq.load(std::memory_order_acquire) >= my_seq ||
                       sq.stop_requested.load(std::memory_order_acquire);
            };

            std::istringstream iss(line.substr(4));
            std::string max_new_str;
            int max_new = 128;
            if (!(iss >> max_new_str) || !parse_i32_safe(max_new_str, max_new)) {
                std::printf("ERR invalid_max_new\n");
                std::fflush(stdout);
                continue;
            }
            if (max_new < 0) max_new = 0;

            float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
            int top_k = 0;
            uint64_t seed = 42;
            bool prefill_only = false;
            int grammar = 0;   // grammar=1: a MASK line before every token (structured output, Strata's server)
            std::string tok_csv;
            std::vector<std::string> image_paths;   // image=<path> keys, in prompt order (one per [IMG] of the ids)
            std::string tok;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    const std::string k = tok.substr(0, eq);
                    const std::string v = tok.substr(eq + 1);
                    if (k == "temperature" || k == "temp") {
                        float fv = temp;
                        if (parse_f32_safe(v, fv)) temp = fv;
                    } else if (k == "top_p") {
                        float fv = top_p;
                        if (parse_f32_safe(v, fv)) top_p = fv;
                    } else if (k == "min_p") {
                        float fv = min_p;
                        if (parse_f32_safe(v, fv)) min_p = fv;
                    } else if (k == "top_k") {
                        int iv = top_k;
                        if (parse_i32_safe(v, iv)) top_k = iv;
                    } else if (k == "seed") {
                        uint64_t uv = seed;
                        if (parse_u64_safe(v, uv)) seed = uv;
                    } else if (k == "prefill") {
                        int iv = 0;
                        if (parse_i32_safe(v, iv) && iv != 0) prefill_only = true;
                    } else if (k == "grammar") {
                        int iv = 0;
                        if (parse_i32_safe(v, iv)) grammar = iv;
                    } else if (k == "image") {
                        image_paths.push_back(pct_decode(v));
                    }
                    // Ignore unknown key=val gracefully
                } else {
                    tok_csv = tok;
                }
            }
            if (grammar != 0) {   // refused where the per-step mask is not honoured (INFO has no token_mask=1)
#if defined(STRATA_USE_HIP)
                const char* why = grammar != 1 ? "is not supported: only grammar=1 (one token a step, no drafts)"
                                : prefill_only ? "cannot be combined with prefill=1 (no token is made)" : nullptr;
#else
                const char* why = "needs a HIP build of strata-nemochonk";
#endif
                if (why != nullptr) {
                    std::printf("ERR grammar=%d %s\n", grammar, why);
                    std::fflush(stdout);
                    continue;
                }
            }
            if (prefill_only) max_new = 0;
            // the request's mask is cleared however it ends (DONE, STOP, an error)
            struct TokenMaskClear {
                NcEngine* e = nullptr;
                ~TokenMaskClear() {
                    std::string ignored;
                    if (e != nullptr) e->set_token_mask(nullptr, 0, ignored);
                }
            } token_mask_clear{grammar == 1 ? &eng : nullptr};
            std::string grammar_err;   // set: the request ends with `ERR grammar: ...` in place of its DONE
            std::vector<uint32_t> grammar_mask;
            // grammar=1: this token's allowed set, before the forward that makes its logits.  false: the request ends
            // (STOP / end of stdin: stopped; a bad or missing mask: grammar_err)
            auto take_mask = [&]() -> bool {
                std::string mline;
                const int got = wait_mask(my_seq, mline);
                if (got <= 0) {
                    if (got < 0) grammar_err = "no MASK line in time (STRATA_GRAMMAR_MASK_TIMEOUT_S)";
                    return false;
                }
                std::string merr;
                if (!nc_parse_token_mask_hex(mline, eng.config().vocab_size, grammar_mask, merr) ||
                    !eng.set_token_mask(grammar_mask.data(), (int)grammar_mask.size(), merr)) {
                    grammar_err = merr;
                    return false;
                }
                return true;
            };

            std::vector<int> ids;
            if (!parse_csv_ints_strict(tok_csv, ids)) {
                std::printf("ERR empty_prompt\n");
                std::fflush(stdout);
                continue;
            }
            // Pictures (image=<path> keys, INFO images=1): each [IMG] of the ids is one picture's place.  It is read as the
            // picture's rows ([IMG_BREAK] rows included, the encoder's output) and then [IMG_END].  A request without
            // image keys reads its ids as they are, [IMG] included.
            std::string err;
            std::vector<int> img_at;                       // index in ids of each [IMG] placeholder
            std::vector<std::vector<uint16_t>> img_rows;   // each picture's rows, bf16 [n x dim]
            std::vector<int> img_n;
            if (!image_paths.empty()) {
                if (!eng.has_mmproj()) {
                    std::printf("ERR image: this engine was started without --mmproj\n");
                    std::fflush(stdout);
                    continue;
                }
                for (int i = 0; i < (int)ids.size(); ++i)
                    if (ids[(size_t)i] == TekkenTokenizer::ID_IMG) img_at.push_back(i);
                if (img_at.size() != image_paths.size()) {
                    std::printf("ERR image: %zu image keys for %zu [IMG] placeholders\n", image_paths.size(), img_at.size());
                    std::fflush(stdout);
                    continue;
                }
                bool img_ok = true;
                for (const auto& p : image_paths) {
                    std::vector<uint16_t> rows;
                    int n = 0;
                    if (!eng.encode_image_file(p, rows, n, err) || n <= 0) {
                        if (err.empty()) err = "the encoder gave no rows for " + p;
                        img_ok = false;
                        break;
                    }
                    img_rows.push_back(std::move(rows));
                    img_n.push_back(n);
                }
                if (!img_ok) {
                    std::printf("ERR image: %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
            }
            // the prompt as the engine reads it: text runs of ids, and per picture its rows then [IMG_END]
            struct Piece {
                const int* toks = nullptr;
                const uint16_t* emb = nullptr;
                int len = 0;
            };
            static const int kImgEnd = TekkenTokenizer::ID_IMG_END;
            const int dim = eng.config().dim;
            int n_prompt = (int)ids.size();
            for (size_t k = 0; k < img_at.size(); ++k) n_prompt += img_n[k];   // [IMG] -> rows + [IMG_END]: n more each
            if (n_prompt > opts.max_ctx) {
                std::printf("ERR prompt_exceeds_ctx\n");
                std::fflush(stdout);
                continue;
            }

            if (is_stopped()) {
                std::printf("DONE 0 %d 0.00 0.00 stopped 0 0 0\n", n_prompt);
                std::fflush(stdout);
                continue;
            }

            // a cached prefix ends before the first picture (the engine keeps a picture's cells as no token)
            const int reuse_len = img_at.empty() ? (int)ids.size() : img_at[0] + 1;
            const int reused = eng.reuse_prefix(ids.data(), reuse_len, err);
            if (reused < 0) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }

            std::vector<Piece> pieces;
            {
                int at = reused;
                for (size_t k = 0; k < img_at.size(); ++k) {
                    if (img_at[k] > at) pieces.push_back({ids.data() + at, nullptr, img_at[k] - at});
                    pieces.push_back({nullptr, img_rows[k].data(), img_n[k]});
                    pieces.push_back({&kImgEnd, nullptr, 1});
                    at = img_at[k] + 1;
                }
                if ((int)ids.size() > at) pieces.push_back({ids.data() + at, nullptr, (int)ids.size() - at});
            }

            std::mt19937_64 rng(seed);
            std::vector<float> logits;
            int next_id = 0;
            int delta = 0;
            for (const Piece& pc : pieces) delta += pc.len;
            // the engine's resolved chunk: the caller's opts.max_chunk stays 0 for auto, which read prompts one token a step
            const int step_chunk = std::max(1, eng.max_chunk());
            bool prefill_err = false;
            bool stopped_prefill = false;

            eng.reset_stats();
            auto t0 = std::chrono::steady_clock::now();
            int off = 0;
            for (const Piece& pc : pieces) {
                int poff = 0;
                while (poff < pc.len) {
                    if (is_stopped()) {
                        stopped_prefill = true;
                        break;
                    }
                    const int chunk = std::min(pc.len - poff, step_chunk);
                    const bool is_last = (off + chunk == delta);
                    if (is_last && max_new > 0 && grammar == 1 && !take_mask()) {
                        stopped_prefill = true;
                        break;
                    }
                    const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                    int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                    const bool ok = pc.emb != nullptr
                        ? eng.forward_embeddings_bf16(pc.emb + (size_t)poff * (size_t)dim, chunk, want_logits,
                                                      want_logits ? &logits : nullptr, greedy_ptr, err)
                        : eng.forward_tokens(pc.toks + poff, chunk, want_logits,
                                             want_logits ? &logits : nullptr, greedy_ptr, err);
                    if (!ok) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        prefill_err = true;
                        break;
                    }
                    poff += chunk;
                    off += chunk;
                    const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)off * 1000.0 / cur_pp_ms) : 0.0;
                    std::printf("PP %d %d %.2f %.2f\n", reused + off, n_prompt, cur_pp_ms, pp_tps);
                    std::fflush(stdout);
                }
                if (stopped_prefill || prefill_err) break;
            }
            if (prefill_err) continue;

            const double pp_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();

            if (!stopped_prefill && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            if (stopped_prefill && !grammar_err.empty()) {
                std::printf("ERR grammar: %s\n", grammar_err.c_str());
                std::fflush(stdout);
                continue;
            }
            if (stopped_prefill) {
                std::printf("DONE 0 %d %.2f 0.00 stopped 0 0 %d\n", n_prompt, pp_ms, reused);
                std::fflush(stdout);
                continue;
            }
            if (max_new == 0) {
                std::printf("DONE 0 %d %.2f 0.00 length 0 0 %d\n", n_prompt, pp_ms, reused);
                std::fflush(stdout);
                continue;
            }
            if (temp > 0.0f) {
                next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
            }
            const NcSamplingParams sp{temp, top_p, min_p, top_k};

            eng.reset_stats();
            int gen_cnt = 0;
            const char* finish = "length";
            bool decode_err = false;
            auto tg0 = std::chrono::steady_clock::now();
            while (gen_cnt < max_new) {
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                std::printf("T %d\n", next_id);
                std::fflush(stdout);
                gen_cnt++;
                if (next_id == TekkenTokenizer::ID_EOS) {
                    finish = "stop";
                    break;
                }
                if (gen_cnt >= max_new || eng.cur_pos() >= opts.max_ctx) {
                    finish = "length";
                    break;
                }
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                if (grammar == 1 && !take_mask()) {   // one masked token a step: no MTP or lookup drafts
                    finish = "stopped";
                    break;
                }
                if (grammar != 1 && (pl.mtp_loaded || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
                    std::vector<int> step_toks;
                    const bool step_ok = temp <= 0.0f
                        ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                        : eng.step_mtp_sample(next_id, opts.mtp_depth, sp, rng, step_toks, err);
                    if (!step_ok) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                    if (is_stopped()) {
                        finish = "stopped";
                        break;
                    }
                    bool stop_loop = false;
                    for (size_t si = 0; si < step_toks.size(); ++si) {
                        int tid = step_toks[si];
                        if (si + 1 < step_toks.size()) {
                            if (is_stopped()) {
                                finish = "stopped";
                                stop_loop = true;
                                break;
                            }
                            std::printf("T %d\n", tid);
                            std::fflush(stdout);
                            gen_cnt++;
                            if (tid == TekkenTokenizer::ID_EOS) {
                                finish = "stop";
                                stop_loop = true;
                                break;
                            }
                            if (gen_cnt >= max_new) {
                                finish = "length";
                                stop_loop = true;
                                break;
                            }
                        } else {
                            next_id = tid;
                        }
                    }
                    if (stop_loop) break;
                } else {
                    if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                }
            }
            if (decode_err) continue;
            if (!grammar_err.empty()) {
                std::printf("ERR grammar: %s\n", grammar_err.c_str());
                std::fflush(stdout);
                continue;
            }

            const double tg_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tg0).count();
            if (gen_cnt > 0 && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            const auto& st = eng.stats();
            std::printf("DONE %d %d %.2f %.2f %s %llu %llu %d\n",
                        gen_cnt, n_prompt, pp_ms, tg_ms, finish,
                        (unsigned long long)st.mtp_accepted,
                        (unsigned long long)st.mtp_drafted,
                        reused);
            std::fflush(stdout);
        }
    }

    if (stdin_thread.joinable()) stdin_thread.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, ids_csv, image_path;
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    int gen_n = 128;
    int bench_tg = 128;
    int mtp_check_n = 0;
    int bench_repeats = 1;
    bool explicit_gpu_ids = false;
    int num_gpus_flag = -1;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool do_info = false, do_bench = false, do_serve = false;
    NcHttpServerConfig http_cfg;
    int http_port = 0;
    int64_t conv_cache_mib = -1;          // -1: not given, a server sizes it from the free RAM; 0: off
    int conv_cache_slots = 4;
    int64_t conv_cache_min_free_mib = 2560;
    int64_t conv_cache_min_tokens = 0;    // 0: park every conversation

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf("strata-nemochonk %s\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--port") http_port = std::atoi(nx().c_str());
        else if (a == "--host") http_cfg.host = nx();
        else if (a == "--served-model-name") http_cfg.served_model_name = nx();
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--gen") gen_n = std::atoi(nx().c_str());
        else if (a == "--gpus") num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") { opts.gpu_ids = parse_csv_ints(nx()); explicit_gpu_ids = true; }
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") opts.max_chunk = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--elastic") {
            const std::string v = nx();
            opts.elastic = (v == "1" || v == "on" || v == "true");
        }
        else if (a == "--prefill-stream") opts.prefill_stream = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--prefill-stream-min") opts.prefill_stream_min = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--prefill-stream-slots") opts.prefill_stream_slots = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--prefill-cpu-share") opts.prefill_cpu_share = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--prefill-lend") opts.prefill_lend = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--kv-resident") opts.kv_resident = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--kv-init") opts.kv_init_tokens = std::max(256, std::atoi(nx().c_str()));
        else if (a == "--kv") {
            std::string v = nx();
            for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
            if (v == "bf16" || v == "f16" || v == "fp16") opts.kv_type = strata::nemochonk::NcKvType::BF16;
            else if (v == "q8_0" || v == "q8") opts.kv_type = strata::nemochonk::NcKvType::Q8_0;
            else if (v == "q4_0" || v == "q4") opts.kv_type = strata::nemochonk::NcKvType::Q4_0;
            else {
                std::fprintf(stderr, "Unknown --kv format '%s' (expected bf16, q8_0, or q4_0)\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") { uint64_t uv = seed; if (parse_u64_safe(nx(), uv)) seed = uv; }
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-dir" || a == "--mtp-gguf") { opts.mtp_dir = nx(); opts.load_mtp = true; }
        else if (a == "--mtp-depth") opts.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--mtp-adaptive") opts.mtp_adaptive = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-sample") opts.mtp_sample = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mmproj") opts.mmproj_path = nx();
        else if (a == "--image") image_path = nx();
        else if (a == "--lookup") opts.lookup_min_match = std::atoi(nx().c_str());
        else if (a == "--lookup-max-t") opts.lookup_max_t = std::atoi(nx().c_str());
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--mtp-check") mtp_check_n = std::atoi(nx().c_str());
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else if (a == "--conversation-cache-mib" || a == "--conversation-cache-slots" ||
                 a == "--conversation-cache-min-free-mib" || a == "--conversation-cache-min-tokens") {
            const std::string value = nx();
            int64_t number = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
            const int64_t limit = (a == "--conversation-cache-slots" || a == "--conversation-cache-min-tokens") ? INT32_MAX : INT64_MAX / (1024 * 1024);
            if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || number < 0 || number > limit) {
                std::fprintf(stderr, "%s needs a nonnegative integer within range\n", a.c_str());
                return 2;
            }
            if (a == "--conversation-cache-mib") conv_cache_mib = number;
            else if (a == "--conversation-cache-min-free-mib") conv_cache_min_free_mib = number;
            else if (a == "--conversation-cache-min-tokens") conv_cache_min_tokens = number;
            else conv_cache_slots = (int)number;
        }
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (do_info) return run_info(opts.model_dir);

    if (num_gpus_flag > 0 && !explicit_gpu_ids) {
        opts.gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (!do_serve && (http_port > 0 || do_bench || !chat_msg.empty() || !prompt_txt.empty() || gen_n > 0)) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load_auto(opts.model_dir, err)) {
            std::fprintf(stderr, "ERROR loading tokenizer: %s\n", err.c_str());
            return 1;
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        return 1;
    }

    if (do_serve || http_port > 0) {
        // Conversation parking, as the main engine's server: without --conversation-cache-mib the budget comes from
        // the RAM that is free now that the model is loaded.
        if (conv_cache_mib < 0) {
            if (conv_cache_slots > 0) {
                conv_cache_mib = strata::core::auto_conversation_cache_mib(strata::core::available_host_bytes(),
                                                                           conv_cache_min_free_mib);
                if (conv_cache_mib > 0)
                    std::fprintf(stderr, "[nc] conversation cache sized from the free RAM: %lld MiB for up to %d parked "
                                         "conversations (--conversation-cache-mib N sets it, 0 turns it off)\n",
                                 (long long)conv_cache_mib, conv_cache_slots);
                else
                    std::fprintf(stderr, "[nc] conversation cache off: not enough free RAM to park conversations "
                                         "(--conversation-cache-mib N asks for one anyway)\n");
            } else {
                conv_cache_mib = 0;
            }
        }
        eng.set_conversation_cache(conv_cache_mib, conv_cache_slots, conv_cache_min_free_mib, conv_cache_min_tokens);
    }
    if (do_serve) return run_serve(eng, opts);
    if (http_port > 0) {
        http_cfg.port = http_port;
        http_cfg.default_reasoning_effort = reasoning_effort;
        http_cfg.default_temp = temp;
        http_cfg.default_top_p = top_p;
        http_cfg.default_min_p = min_p;
        http_cfg.default_top_k = top_k;
        http_cfg.default_seed = seed;
        http_cfg.default_max_tokens = (gen_n > 128) ? gen_n : 2048;
        return run_openai_http_server(eng, tok, opts, http_cfg, sample_logits);
    }

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic English+code token sequence so MoE routing & MTP acceptance match real workloads
                std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
            "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
            "def fibonacci(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n";
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(
            "Summarize the architecture and write a concise Python implementation of binary search.");
        auto make_prompt = [&](int pp_n) {
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                pr.insert(pr.end(), unit.begin(), unit.end());
            }
            pr.resize((size_t)std::max(2, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            auto cur_prompt = make_prompt(pp_n);
            for (int rep = 0; rep < bench_repeats; ++rep) {
                eng.reset_state();
                eng.reset_stats();
                int next_id = 0;
                auto t0 = std::chrono::steady_clock::now();
                if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                    std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                    return 1;
                }
                auto t1 = std::chrono::steady_clock::now();
                double pp_s = std::chrono::duration<double>(t1 - t0).count();
                double pp_tps = (double)pp_n / pp_s;
                strata::nemochonk::nc_print_pf_stream_line(eng.stats(), "[bench pp]");
                strata::nemochonk::nc_print_pf_lend_line(eng.stats(), "[bench pp]");

                eng.reset_stats();
                auto tg0 = std::chrono::steady_clock::now();
                int generated = 0;
                while (generated < bench_tg) {
                    if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                    if (opts.load_mtp || opts.lookup_min_match > 0) {
                        std::vector<int> step_toks;
                        if (!eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)) {
                            std::fprintf(stderr, "BENCH ERROR (mtp): %s\n", err.c_str());
                            return 1;
                        }
                        generated += (int)step_toks.size();
                        next_id = step_toks.back();
                    } else {
                        if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                            return 1;
                        }
                        generated++;
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                double tg_tps = (double)generated / tg_s;

                eng.sync_kv_stream_stats();
                const auto& st = eng.stats();
                double hit_pct = st.total_expert_lookups > 0
                    ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
                const char* mode_lbl = (opts.load_mtp && opts.lookup_min_match > 0) ? "MTP+Lookup"
                                     : (opts.load_mtp ? "MTP" : (opts.lookup_min_match > 0 ? "Lookup" : "Base"));
                std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                            mode_lbl,
                            eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                            (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
    strata::nemochonk::nc_print_kv_stream_line(st, "[nc]");
    strata::nemochonk::nc_print_pf_stream_line(st, "[nc]");
    strata::nemochonk::nc_print_pf_lend_line(st, "[nc]");
                std::fflush(stdout);
            }
        }
        return 0;
    }

    // Build prompt token IDs
    std::vector<int> prompt_ids;
    if (!ids_csv.empty()) {
        prompt_ids = parse_csv_ints(ids_csv);
    } else if (!chat_msg.empty()) {
        prompt_ids = tok.encode_chat_v15(chat_msg, system_msg, reasoning_effort);
    } else if (!prompt_txt.empty()) {
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(prompt_txt);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else {
        std::fprintf(stderr, "ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n");
        return 2;
    }

    std::fprintf(stderr, "[nc] Prompt tokens (%zu):", prompt_ids.size());
    for (size_t i = 0; i < std::min<size_t>(24, prompt_ids.size()); ++i) std::fprintf(stderr, " %d", prompt_ids[i]);
    if (prompt_ids.size() > 24) std::fprintf(stderr, " ...");
    std::fprintf(stderr, "\n");

    if (mtp_check_n > 0) {
        // Debug: greedy decode with T=1 (reference), then the same tokens fed in chunks of 3 (teacher forcing),
        // then step_mtp_greedy. Greedy MTP must reproduce the reference except at near-ties.
        const int N = mtp_check_n;
        auto argmax_margin = [](const std::vector<float>& l, int& best, float& margin) {
            best = 0; float b1 = -1e30f, b2 = -1e30f;
            for (int i = 0; i < (int)l.size(); ++i) {
                if (l[(size_t)i] > b1) { b2 = b1; b1 = l[(size_t)i]; best = i; } else if (l[(size_t)i] > b2) b2 = l[(size_t)i];
            }
            margin = b1 - b2;
        };
        auto cosv = [](const std::vector<float>& a, const std::vector<float>& b) {
            double ab = 0, aa = 0, bb = 0;
            for (size_t i = 0; i < a.size(); ++i) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
            return ab / std::sqrt(std::max(1e-30, aa * bb));
        };
        std::vector<float> lg;
        std::vector<int> S;                 // S[0] = argmax after prompt, S[i] = argmax after feeding S[i-1]
        std::vector<float> margins;
        std::vector<std::vector<float>> ref_logits;
        eng.reset_state();
        if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), true, &lg, nullptr, err)) { std::fprintf(stderr, "ERR %s\n", err.c_str()); return 1; }
        { int b; float m; argmax_margin(lg, b, m); S.push_back(b); margins.push_back(m); ref_logits.push_back(lg); }
        for (int i = 1; i < N; ++i) {
            if (!eng.forward_tokens(&S.back(), 1, true, &lg, nullptr, err)) { std::fprintf(stderr, "ERR %s\n", err.c_str()); return 1; }
            int b; float m; argmax_margin(lg, b, m); S.push_back(b); margins.push_back(m); ref_logits.push_back(lg);
        }
        std::string txt; for (int t : S) txt += tok.decode_token(t, false);
        std::fprintf(stderr, "[mtp-check] reference (T=1 greedy, %d tok):\n%s\n", N, txt.c_str());
        // Phase B: teacher forcing in chunks of 3
        eng.reset_state();
        if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), true, &lg, nullptr, err)) { std::fprintf(stderr, "ERR %s\n", err.c_str()); return 1; }
        int b_mis = 0, b_tot = 0; double b_cos_min = 1.0;
        for (int i = 0; i + 3 < N; i += 3) {
            if (!eng.forward_tokens(S.data() + i, 3, true, &lg, nullptr, err)) { std::fprintf(stderr, "ERR %s\n", err.c_str()); return 1; }
            int b; float m; argmax_margin(lg, b, m);
            const double c = cosv(lg, ref_logits[(size_t)i + 3]);
            b_cos_min = std::min(b_cos_min, c); b_tot++;
            if (b != S[(size_t)i + 3]) { b_mis++; std::fprintf(stderr, "[mtp-check] T=3 mismatch at %d: got %d ref %d (ref margin %.3f, cos %.5f)\n", i + 3, b, S[(size_t)i + 3], margins[(size_t)i + 3], c); }
        }
        std::fprintf(stderr, "[mtp-check] T=3 teacher forcing: %d/%d argmax mismatches, min logits cos %.6f\n", b_mis, b_tot, b_cos_min);
        // Phase C: step_mtp_greedy
        if (opts.load_mtp) {
            eng.reset_state();
            eng.reset_stats();
            if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), false, nullptr, nullptr, err)) { std::fprintf(stderr, "ERR %s\n", err.c_str()); return 1; }
            std::vector<int> G{S[0]};
            while ((int)G.size() < N) {
                std::vector<int> st;
                if (!eng.step_mtp_greedy(G.back(), opts.mtp_depth, st, err)) { std::fprintf(stderr, "ERR %s\n", err.c_str()); return 1; }
                for (int t : st) G.push_back(t);
            }
            int div = -1;
            for (int i = 0; i < N; ++i) if (G[(size_t)i] != S[(size_t)i]) { div = i; break; }
            std::string gt; for (int i = 0; i < N; ++i) gt += tok.decode_token(G[(size_t)i], false);
            std::fprintf(stderr, "[mtp-check] MTP greedy output:\n%s\n", gt.c_str());
            if (div < 0) std::fprintf(stderr, "[mtp-check] MTP greedy == reference for all %d tokens\n", N);
            else std::fprintf(stderr, "[mtp-check] MTP greedy diverges at %d (got %d, ref %d, ref top1-top2 margin %.4f)\n", div, G[(size_t)div], S[(size_t)div], margins[(size_t)div]);
            const auto& stt = eng.stats();
            std::fprintf(stderr, "[mtp-check] MTP accepted=%llu/%llu\n", (unsigned long long)stt.mtp_accepted, (unsigned long long)stt.mtp_drafted);
        }
        return 0;
    }

    std::mt19937_64 rng(seed);
    std::vector<float> logits;
    int next_id = 0;
    bool need_logits = (temp > 0.0f) || !opts.dump_taps_dir.empty();

    auto t_pp0 = std::chrono::steady_clock::now();
    if (!image_path.empty()) {
        if (!eng.has_mmproj()) {
            std::fprintf(stderr, "ERROR: --image requires --mmproj PATH\n");
            return 2;
        }
        std::vector<uint16_t> img_bf16;
        int img_toks = 0;
        if (!eng.encode_image_file(image_path, img_bf16, img_toks, err)) {
            std::fprintf(stderr, "ERROR encoding image: %s\n", err.c_str());
            return 1;
        }
        // Inject image embeddings right after [INST] (or BOS if --prompt)
        int split_idx = 1;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == TekkenTokenizer::ID_INST) { split_idx = (int)i + 1; break; }
        }
        if (!eng.forward_tokens(prompt_ids.data(), split_idx, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in prefill prefix: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_embeddings_bf16(img_bf16.data(), img_toks, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image prefill: %s\n", err.c_str());
            return 1;
        }
        const int img_end_id = 13; // [IMG_END]
        if (!eng.forward_tokens(&img_end_id, 1, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image_end prefill: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_tokens(prompt_ids.data() + split_idx, (int)prompt_ids.size() - split_idx,
                                need_logits, need_logits ? &logits : nullptr, &next_id, err)) {
            std::fprintf(stderr, "ERROR in prefill suffix: %s\n", err.c_str());
            return 1;
        }
    } else if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_logits,
                            need_logits ? &logits : nullptr, &next_id, err)) {
        std::fprintf(stderr, "ERROR in prefill: %s\n", err.c_str());
        return 1;
    }
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

    if (!opts.dump_taps_dir.empty() && !logits.empty()) {
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[(size_t)i], i});
        std::partial_sort(top.begin(), top.begin() + 32, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::ofstream ofs(opts.dump_taps_dir + "/logits_top32.txt");
        for (int i = 0; i < 32; ++i) {
            ofs << i << "\t" << top[(size_t)i].second << "\t" << top[(size_t)i].first
                << "\t" << tok.decode_token(top[(size_t)i].second, true) << "\n";
        }
        std::ofstream lbin(opts.dump_taps_dir + "/last_logits.bin", std::ios::binary);
        lbin.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[nc] Dumped parity taps + top-32 logits to %s\n", opts.dump_taps_dir.c_str());
    }

    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);

    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    std::vector<int> gen_ids;
    while (gen_cnt < gen_n) {
        gen_ids.push_back(next_id);
        std::string piece = tok.decode_token(next_id, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        gen_cnt++;
        if (next_id == TekkenTokenizer::ID_EOS) break;
        if (gen_cnt >= gen_n) break;

        if ((opts.load_mtp || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
            std::vector<int> step_toks;
            const bool step_ok = temp <= 0.0f
                ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                : eng.step_mtp_sample(next_id, opts.mtp_depth, NcSamplingParams{temp, top_p, min_p, top_k}, rng,
                                      step_toks, err);
            if (!step_ok) {
                std::fprintf(stderr, "\nERROR in MTP decode: %s\n", err.c_str());
                return 1;
            }
            for (size_t si = 0; si + 1 < step_toks.size() && gen_cnt < gen_n; ++si) {
                int tid = step_toks[si];
                gen_ids.push_back(tid);
                std::string sp = tok.decode_token(tid, false);
                std::fwrite(sp.data(), 1, sp.size(), stdout);
                std::fflush(stdout);
                gen_cnt++;
                if (tid == TekkenTokenizer::ID_EOS) { next_id = tid; break; }
            }
            if (next_id == TekkenTokenizer::ID_EOS || gen_cnt >= gen_n) break;
            next_id = step_toks.back();
        } else {
            if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                return 1;
            }
        }
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    eng.sync_kv_stream_stats();
    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
    strata::nemochonk::nc_print_kv_stream_line(st, "[nc]");
    strata::nemochonk::nc_print_pf_stream_line(st, "[nc]");
    strata::nemochonk::nc_print_pf_lend_line(st, "[nc]");
    return 0;
}
