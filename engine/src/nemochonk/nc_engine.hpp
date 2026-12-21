// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <functional>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0)
    int kv_resident = 0;                // --kv-resident N: >0 streams DSA K/V from pinned RAM, N newest tokens per
                                        // DSA layer stay in VRAM (0 = off: the whole context in VRAM)
    int prefill_stream = 1;             // --prefill-stream 0|1: prompt chunks upload the experts that are not in VRAM over
                                        // PCIe and compute them on the GPU (1), or compute them on the CPU (0, as before)
    int prefill_stream_min = 0;         // --prefill-stream-min N: smallest chunk (tokens) that streams (0 = auto)
    int prefill_stream_slots = 0;       // --prefill-stream-slots N: VRAM staging slots, one expert each (0 = auto)
    int prefill_cpu_share = -1;         // --prefill-cpu-share 0|1: the CPU computes the experts with the fewest tokens
                                        // of a streamed chunk beside the GPU (-1 = auto)
    int prefill_lend = 1;               // --prefill-lend 0|1: a prompt chunk's working buffers borrow the tail slots of
                                        // the expert cache while the prompt is read and give them back for decode (1),
                                        // or are allocated for the whole chunk at load (0, as before)
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    bool quiet = false;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;
    uint64_t kv_stream_vram_rows = 0;   // --kv-resident: K+V rows the attention read from the VRAM window
    uint64_t kv_stream_host_rows = 0;   // ... and from the copy in RAM (over PCIe)
    uint64_t kv_stream_host_bytes = 0;  // bytes read from RAM (K and V)
    uint64_t pf_stream_uploads = 0;     // --prefill-stream: experts uploaded to the staging slots
    uint64_t pf_stream_bytes = 0;       // ... their bytes
    uint64_t pf_stream_tasks = 0;       // token-expert pairs computed on the GPU from the staging slots
    uint64_t pf_cpu_tasks = 0;          // token-expert pairs of streamed chunks left to the CPU (the CPU share)
    uint64_t pf_loans = 0;              // --prefill-lend: prompts that borrowed expert cache slots
    uint64_t pf_loan_slots = 0;         // ... slots per MoE layer they borrowed (summed)
    uint64_t pf_restored = 0;           // ... experts copied back into the slots afterwards
    uint64_t pf_restored_bytes = 0;     // ... their bytes

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = lru_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
        kv_stream_vram_rows = kv_stream_host_rows = kv_stream_host_bytes = 0;
        pf_stream_uploads = pf_stream_bytes = pf_stream_tasks = pf_cpu_tasks = 0;
        pf_loans = pf_loan_slots = pf_restored = pf_restored_bytes = 0;
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool eprof_loaded = false;
};


// Tracks exact token IDs physically resident in trunk DSA KV caches and MTP KV cache so
// prefix checkpoints are provably invalidated whenever physical KV slots are overwritten.
struct NcPrefixKvTracker {
    std::vector<int> kv_tokens;
    std::vector<int> mtp_kv_tokens;

    void clear() {
        kv_tokens.clear();
        mtp_kv_tokens.clear();
    }

    template <typename CheckpointVec>
    void on_trunk_write(int write_pos, const int* token_ids, int T, CheckpointVec& checkpoints) {
        if (T <= 0 || write_pos < 0) return;
        const size_t w0 = (size_t)write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = kv_tokens.size();

        bool diverged = false;
        if (w0 > old_sz) {
            kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int new_tok = token_ids ? token_ids[i - w0] : -1;
            if (new_tok < 0 || kv_tokens[i] != new_tok) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.pos <= write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int new_tok = token_ids ? token_ids[i - w0] : -1;
                    if (new_tok < 0 || i >= c.tokens.size() || c.tokens[i] != new_tok) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || kv_tokens.size() < w1) {
            kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            kv_tokens[w0 + (size_t)j] = token_ids ? token_ids[j] : -1;
        }
    }

    template <typename CheckpointVec>
    void on_mtp_write(int mtp_write_pos, const int* tok_ids, int T, bool is_speculative_draft,
                      CheckpointVec& checkpoints) {
        if (T <= 0 || mtp_write_pos < 0) return;
        const size_t w0 = (size_t)mtp_write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = mtp_kv_tokens.size();

        auto encode_tag = [&](int raw_tok) -> int {
            if (raw_tok < 0) return -1;
            return is_speculative_draft ? -(raw_tok + 2) : raw_tok;
        };

        bool diverged = false;
        if (w0 > old_sz) {
            mtp_kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, mtp_kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
            if (tag == -1 || mtp_kv_tokens[i] != tag) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.mtp_pos <= mtp_write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.mtp_pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
                    if (tag == -1 || i >= c.mtp_tokens.size() || c.mtp_tokens[i] != tag) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || mtp_kv_tokens.size() < w1) {
            mtp_kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            mtp_kv_tokens[w0 + (size_t)j] = encode_tag(tok_ids ? tok_ids[j] : -1);
        }
    }

    template <typename Checkpoint>
    bool checkpoint_valid(const Checkpoint& cp, bool mtp_loaded) const {
        if (cp.pos <= 0 || (int)cp.tokens.size() != cp.pos) return false;
        if ((int)kv_tokens.size() < cp.pos) return false;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] < 0 || kv_tokens[(size_t)i] != cp.tokens[(size_t)i]) return false;
        }
        if (mtp_loaded) {
            if (cp.mtp_pos < 0 || (int)cp.mtp_tokens.size() != cp.mtp_pos) return false;
            if ((int)mtp_kv_tokens.size() < cp.mtp_pos) return false;
            if (!std::equal(cp.mtp_tokens.begin(), cp.mtp_tokens.end(), mtp_kv_tokens.begin())) return false;
        }
        return true;
    }

    template <typename CheckpointVec>
    int find_best_checkpoint_idx(const int* token_ids, int max_match, bool mtp_loaded,
                                 const CheckpointVec& checkpoints) const {
        int best_idx = -1;
        int best_pos = 0;
        for (size_t idx = 0; idx < checkpoints.size(); ++idx) {
            const auto& cp = checkpoints[idx];
            if (cp.pos <= best_pos || cp.pos > max_match) continue;
            if (!checkpoint_valid(cp, mtp_loaded)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
            }
            if (match) {
                best_idx = (int)idx;
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

// ---- Conversation parking (--conversation-cache-mib / -slots / -min-free-mib) ----
// A parked conversation keeps its K/V rows in RAM and a list of `states` (KV+GDP snapshots, each with `pos` and
// `tokens`), sorted by pos, the live end last. The helpers below hold the cache's rules; the entries are kept oldest
// first (least recently used at the front).
struct NcConvMatch {
    int entry = -1;
    int state = -1;
    int pos = 0;
};

// The parked state with the longest token prefix of `ids` (at most `max_match` tokens). Ties prefer the most
// recently used entry.
template <typename Entry>
NcConvMatch nc_conv_best(const std::vector<Entry>& entries, const int* ids, int max_match) {
    NcConvMatch best;
    for (size_t i = entries.size(); i-- > 0;) {
        const auto& states = entries[i].states;
        for (size_t s = 0; s < states.size(); ++s) {
            const auto& st = states[s];
            if (st.pos <= best.pos || st.pos > max_match || (int)st.tokens.size() != st.pos) continue;
            if (!std::equal(st.tokens.begin(), st.tokens.end(), ids)) continue;
            best.entry = (int)i;
            best.state = (int)s;
            best.pos = st.pos;
        }
    }
    return best;
}

// `resume` of an entry is where its last request resumed (the prefix it reused). A match on a state that request saved
// (past `resume`: the live end, the turn boundary, the end of the prompt) is that conversation going on, its client
// having re-rendered the last reply: the entry is taken out of the cache. A match on an older state is another
// conversation that shares its start (a sibling sub-agent with the same history): the state is copied and the entry
// stays parked.
template <typename Entry>
bool nc_conv_borrows(const Entry& e, int state) {
    return state >= 0 && state < (int)e.states.size() && e.states[(size_t)state].pos < e.resume;
}

// Drops the entries whose live tokens the outgoing conversation `live` starts with: it only appended to them, so its
// snapshot serves every resume they could. Returns how many were dropped.
template <typename Entry>
int nc_conv_drop_superseded(std::vector<Entry>& entries, const std::vector<int>& live, size_t& used) {
    int dropped = 0;
    for (size_t i = 0; i < entries.size();) {
        const auto& t = entries[i].states.back().tokens;
        if (!t.empty() && t.size() <= live.size() && std::equal(t.begin(), t.end(), live.begin())) {
            used -= entries[i].bytes;
            entries.erase(entries.begin() + (std::ptrdiff_t)i);
            ++dropped;
            continue;
        }
        ++i;
    }
    return dropped;
}

// Makes room for an image of `incoming` bytes: the oldest entries leave while the slots are full or the budget would
// be exceeded. False (nothing evicted) when the image is larger than the budget or there are no slots.
template <typename Entry>
bool nc_conv_make_room(std::vector<Entry>& entries, size_t& used, size_t budget, size_t slots, size_t incoming,
                       int* evicted = nullptr) {
    if (slots == 0 || incoming > budget) return false;
    while (!entries.empty() && (entries.size() >= slots || used > budget - incoming)) {
        used -= entries.front().bytes;
        entries.erase(entries.begin());
        if (evicted) ++*evicted;
    }
    return true;
}

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // Snapshot current KV+GDP state at cur_pos() into the prefix checkpoint ring (up to 4).
    bool save_prefix_checkpoint();

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err);

    // Conversation parking: up to `slots` conversations in `mib` MiB of RAM; a park is skipped when less than the
    // snapshot plus `min_free_mib` MiB of RAM is available. mib or slots 0 = off (the default). Prints one line.
    // With the cache on, reuse_prefix() restores the parked conversation that shares the longest prefix with the
    // prompt (when it shares more than the live one) and parks the live conversation before overwriting it.
    void set_conversation_cache(int64_t mib, int slots, int64_t min_free_mib, int64_t min_tokens = 0);
    bool conversation_cache_on() const;
    int64_t conversation_cache_mib() const;     // the budget in MiB, 0 when off (INFO conversation_cache_mib=)
    int conversation_cache_slots() const;       // 0 when off (INFO conversation_cache_slots=)

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);

    // Structured output (--serve grammar=1): from the next forward on, the last row's logits keep only the tokens whose
    // bit is set in `words` (nc_token_mask_words(vocab) little-endian uint32 words; nc_sampling.hpp), every refused one
    // -inf, before any argmax or sampling.  nullptr / 0 words: off (the default).  MTP steps do not honour it: the caller
    // decodes one token a step while it is set.
    bool set_token_mask(const uint32_t* words, int n_words, std::string& err);
    bool token_mask_on() const { return token_mask_on_; }

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err);

    bool has_mmproj() const;
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const;
    // (one encode with its working memory lent from the expert cache, see nc_engine.cu)
    bool encode_with_loan(const std::function<bool(const std::function<uint8_t*(size_t)>&)>& run, std::string& err) const;

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats();
    // --kv-resident: copy the GPU's KV streaming counters into stats() (waits for the GPU). No-op when off.
    void sync_kv_stream_stats();
    bool kv_streaming() const { return opts_.kv_resident > 0; }
    int cur_pos() const { return cur_pos_; }
    // The prompt chunk the engine settled on at load (--chunk 0 = auto resolves here, for example to 8192).
    int max_chunk() const { return opts_.max_chunk; }
    int max_ctx() const { return opts_.max_ctx; }

private:
    int live_prefix_match(const int* token_ids, int max_match) const;
    bool park_live(std::string& err);
    int restore_parked(const NcConvMatch& m, std::string& err);
    bool step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err);
    bool forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    bool token_mask_on_ = false;
    uint32_t* d_token_mask_ = nullptr;   // on the last GPU (where the logits are), allocated on first use
    std::vector<int> active_tokens_;
    int last_resume_ = 0;       // the prefix the previous reuse_prefix() reused (conversation parking)
};


// One line, like the main engine's: how many K/V row reads hit the VRAM window (--kv-resident).
inline void nc_print_kv_stream_line(const NcStats& st, const char* prefix) {
    const uint64_t n = st.kv_stream_vram_rows + st.kv_stream_host_rows;
    if (n == 0) return;
    std::fprintf(stderr, "%s KV streaming: %.2f%% of %llu row reads hit VRAM, %.1f MiB read from RAM\n",
                 prefix, 100.0 * (double)st.kv_stream_vram_rows / (double)n, (unsigned long long)n,
                 (double)st.kv_stream_host_bytes / (1024.0 * 1024.0));
}

// One line: what the prompt path uploaded (--prefill-stream).
inline void nc_print_pf_stream_line(const NcStats& st, const char* prefix) {
    if (st.pf_stream_uploads == 0) return;
    std::fprintf(stderr, "%s prompt experts: %llu uploads (%.1f MiB over PCIe), %llu token-expert pairs on the GPU, %llu on the CPU\n",
                 prefix, (unsigned long long)st.pf_stream_uploads, (double)st.pf_stream_bytes / (1024.0 * 1024.0),
                 (unsigned long long)st.pf_stream_tasks, (unsigned long long)st.pf_cpu_tasks);
}

// One line: what the prompts borrowed from the expert cache (--prefill-lend).
inline void nc_print_pf_lend_line(const NcStats& st, const char* prefix) {
    if (st.pf_loans == 0) return;
    std::fprintf(stderr, "%s prompt buffers: %llu loans (%llu slots per MoE layer), %llu experts copied back (%.1f MiB)\n",
                 prefix, (unsigned long long)st.pf_loans, (unsigned long long)st.pf_loan_slots,
                 (unsigned long long)st.pf_restored, (double)st.pf_restored_bytes / (1024.0 * 1024.0));
}

// --prefill-cpu-share: of the experts a streamed chunk uploads (`counts`: tokens per expert), pick those the CPU
// computes instead. The CPU's time grows with tokens, the upload's with experts: take the experts with the fewest
// tokens while the CPU's estimated time stays below the GPU's for the rest. `cpu_us_per_task` is the CPU's cost of
// one token-expert pair, `gpu_us_per_expert` the upload (and compute) of one expert. Returns a mask over `counts`.
inline std::vector<bool> nc_pick_cpu_share(const std::vector<int>& counts, double cpu_us_per_task,
                                           double gpu_us_per_expert) {
    const size_t n = counts.size();
    std::vector<bool> to_cpu(n, false);
    if (n == 0 || cpu_us_per_task <= 0.0 || gpu_us_per_expert <= 0.0) return to_cpu;
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return counts[a] < counts[b]; });
    double cpu_us = 0.0;
    size_t gpu_left = n;
    for (size_t idx : order) {
        const double next_cpu = cpu_us + cpu_us_per_task * (double)counts[idx];
        const double next_gpu = gpu_us_per_expert * (double)(gpu_left - 1);
        if (next_cpu > next_gpu) break;
        cpu_us = next_cpu;
        to_cpu[idx] = true;
        --gpu_left;
    }
    return to_cpu;
}

// --prefill-stream: VRAM staging slots for the experts a prompt chunk uploads. NBUF buffers of buf_slots slots;
// consecutive batches take the buffers in turn. A batch's upload (copy stream) waits until the kernels that read
// its buffer last are done (done_ev); its kernels (compute stream) wait for the upload (up_ev). Everything is
// queued without a host wait: order the calls upload(b), compute(b) ... and upload(b + NBUF) after compute(b).
struct NcPfBatch {
    int grp_start = 0, n_groups = 0;   // groups [grp_start, +n_groups) of the chunk's group table
    int task_start = 0, n_tasks = 0;   // their tokens; each group's tok_offset is relative to task_start
    int exp_start = 0, n_exp = 0;      // experts [exp_start, +n_exp) of the upload list, slot i = expert i
    int buf = 0;
};

struct NcPrefillStager {
    static constexpr int NBUF = 3;
    uint8_t*    d_ring = nullptr;
    size_t      slot_bytes = 0;
    int         buf_slots = 0;
    int         cur = 0;
    cudaEvent_t up_ev[NBUF] = {};
    cudaEvent_t done_ev[NBUF] = {};

    bool ready() const { return d_ring != nullptr && buf_slots > 0; }
    uint8_t* slot(int buf, int i) const { return d_ring + ((size_t)buf * (size_t)buf_slots + (size_t)i) * slot_bytes; }

    // `d_ring` holds NBUF * buf_slots * slot_bytes bytes (the caller owns it).
    bool init(uint8_t* ring, size_t slot_b, int slots_per_buf) {
        d_ring = ring; slot_bytes = slot_b; buf_slots = slots_per_buf; cur = 0;
        for (int i = 0; i < NBUF; ++i) {
            if (cudaEventCreateWithFlags(&up_ev[i], cudaEventDisableTiming) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&done_ev[i], cudaEventDisableTiming) != cudaSuccess) return false;
            cudaEventRecord(up_ev[i], 0);     // recorded once, so a first wait never depends on an unrecorded event
            cudaEventRecord(done_ev[i], 0);
        }
        return true;
    }
    void destroy() {
        for (int i = 0; i < NBUF; ++i) {
            if (up_ev[i])   { cudaEventDestroy(up_ev[i]); up_ev[i] = nullptr; }
            if (done_ev[i]) { cudaEventDestroy(done_ev[i]); done_ev[i] = nullptr; }
        }
        d_ring = nullptr; slot_bytes = 0; buf_slots = 0; cur = 0;
    }

    // Add expert `e` to the open batch (or open one) and return its slot. `grp_cnt` / `tok_off` are the
    // group table's and task list's current ends (where this expert's groups will go).
    uint8_t* add_expert(std::vector<NcPfBatch>& batches, std::vector<int>& up, int e, int grp_cnt, int tok_off,
                        bool force_new = false) {
        if (batches.empty() || batches.back().n_exp >= buf_slots || force_new) {
            NcPfBatch nb;
            nb.grp_start = grp_cnt; nb.task_start = tok_off;
            nb.exp_start = (int)up.size(); nb.buf = cur;
            cur = (cur + 1) % NBUF;
            batches.push_back(nb);
        }
        NcPfBatch& b = batches.back();
        up.push_back(e);
        return slot(b.buf, b.n_exp++);
    }

    // Queue batch `b`'s upload on `copy`: `src(e)` is expert e's host bytes (`nbytes`, laid out as a slot).
    template <typename SrcFn>
    void upload(cudaStream_t copy, const NcPfBatch& b, const std::vector<int>& up, size_t nbytes, SrcFn src) {
        cudaStreamWaitEvent(copy, done_ev[b.buf], 0);
        for (int i = 0; i < b.n_exp; ++i) {
            cudaMemcpyAsync(slot(b.buf, i), src(up[(size_t)(b.exp_start + i)]), nbytes, cudaMemcpyHostToDevice, copy);
        }
        cudaEventRecord(up_ev[b.buf], copy);
    }
    void wait_upload(cudaStream_t s, const NcPfBatch& b) const { cudaStreamWaitEvent(s, up_ev[b.buf], 0); }
    void mark_done(cudaStream_t s, const NcPfBatch& b) const { cudaEventRecord(done_ev[b.buf], s); }
};

// Split the resident groups [0, n_groups) (tasks [0, n_tasks), absolute tok_offset) into contiguous pieces of about
// equal tasks: at least `min_pieces` pieces (one per uploaded batch, to run between them) and none above `cap` tasks.
// Rewrites each group's tok_offset relative to its piece's task_start. One piece covering everything leaves the
// groups as they were. A group never holds more than `cap` tasks.
template <typename Group>
inline void nc_split_group_pieces(Group* groups, int n_groups, int n_tasks, int min_pieces, int cap,
                                  std::vector<NcPfBatch>& pieces) {
    pieces.clear();
    if (n_groups <= 0 || n_tasks <= 0) return;
    int want = std::max(1, min_pieces);
    if (cap > 0) want = std::max(want, (n_tasks + cap - 1) / cap);
    want = std::min(want, n_groups);
    const int target = (n_tasks + want - 1) / want;
    NcPfBatch cur;
    for (int gi = 0; gi < n_groups; ++gi) {
        const int c = groups[gi].count;
        const bool over_cap = cap > 0 && cur.n_tasks + c > cap;
        const bool over_target = cur.n_tasks + c > target && (int)pieces.size() + 1 < want;
        if (cur.n_groups > 0 && (over_cap || over_target)) {
            pieces.push_back(cur);
            cur = NcPfBatch{};
            cur.grp_start = gi;
            cur.task_start = groups[gi].tok_offset;
        }
        if (cur.n_groups == 0) { cur.grp_start = gi; cur.task_start = groups[gi].tok_offset; }
        groups[gi].tok_offset -= cur.task_start;
        cur.n_groups++;
        cur.n_tasks += c;
    }
    pieces.push_back(cur);
}

// --prefill-lend: lays buffers out back to back from `base` (256-byte aligned). With base == nullptr it only counts
// the bytes, so the same code sizes a set of buffers and then carves it out of one allocation or out of lent slots.
struct NcBufCarver {
    uint8_t* base = nullptr;
    size_t   used = 0;
    template <typename T>
    T* take(size_t count) {
        if (count == 0) return nullptr;
        const size_t off = (used + 255u) & ~size_t(255);
        used = off + count * sizeof(T);
        return base ? reinterpret_cast<T*>(base + off) : nullptr;
    }
};

// --prefill-lend: the expert cache is one allocation laid out in bands: band s holds slot s of every MoE layer, so
// slot s of layer i sits at s * band_bytes + layer_off[i]. The last k bands are then one contiguous range of
// k * band_bytes bytes; lending it takes the k coldest slots of every layer (slots are filled hottest first).
// Returns how many bands `bytes` needs.
inline int nc_lend_bands(size_t bytes, size_t band_bytes) {
    if (bytes == 0 || band_bytes == 0) return 0;
    return (int)((bytes + band_bytes - 1) / band_bytes);
}

// Marks the experts in slots [first, n_slots) as not in VRAM and records (slot, expert) in `lent`, so they can be
// copied back after the prompt. Slots that are already empty are skipped.
inline void nc_lend_slots(std::vector<int>& slot_to_expert, std::vector<int>& expert_to_slot,
                          std::vector<uint64_t>& slot_last_use, int first, int n_slots,
                          std::vector<std::pair<int, int>>& lent) {
    if (first < 0) first = 0;
    for (int s = first; s < n_slots && s < (int)slot_to_expert.size(); ++s) {
        const int e = slot_to_expert[(size_t)s];
        if (e >= 0) {
            lent.emplace_back(s, e);
            if ((size_t)e < expert_to_slot.size() && expert_to_slot[(size_t)e] == s) expert_to_slot[(size_t)e] = -1;
            slot_to_expert[(size_t)s] = -1;
        }
        if ((size_t)s < slot_last_use.size()) slot_last_use[(size_t)s] = 0;
    }
}

// The other half: puts each lent expert back in its slot unless the slot was refilled meanwhile or the expert was
// promoted into another slot during the prompt. Returns the (slot, expert) pairs whose bytes the caller must copy
// back into the slot; clears `lent`.
inline std::vector<std::pair<int, int>> nc_return_slots(std::vector<int>& slot_to_expert, std::vector<int>& expert_to_slot,
                                                        std::vector<uint64_t>& slot_last_use,
                                                        std::vector<std::pair<int, int>>& lent) {
    std::vector<std::pair<int, int>> copies;
    copies.reserve(lent.size());
    for (const auto& se : lent) {
        const int s = se.first, e = se.second;
        if (s < 0 || (size_t)s >= slot_to_expert.size() || e < 0 || (size_t)e >= expert_to_slot.size()) continue;
        if (slot_to_expert[(size_t)s] >= 0 || expert_to_slot[(size_t)e] >= 0) continue;
        slot_to_expert[(size_t)s] = e;
        expert_to_slot[(size_t)e] = s;
        if ((size_t)s < slot_last_use.size()) slot_last_use[(size_t)s] = 1;
        copies.push_back(se);
    }
    lent.clear();
    return copies;
}

// Assign top VRAM + Peer VRAM expert slots from a priority-ordered expert list `ordered`.
// When `interleave_peer` is true (expert-profile hot-sorted order on 2-GPU Peer-Direct),
// alternate 1:1 between GPU 0 and Peer GPU 1 while both have free slots, then fill remaining
// slots on whichever GPU has more capacity. This balances parallel MoE prefill compute ~50/50
// across both GPUs while keeping hottest experts at low slot indices (coldest at tail for
// --elastic VMM shrinking).
inline void nc_assign_vram_peer_slots(const std::vector<int>& ordered,
                                      int vram_slots,
                                      int peer_vram_slots,
                                      bool interleave_peer,
                                      std::vector<int>& expert_to_slot,
                                      std::vector<int>& slot_to_expert,
                                      std::vector<uint64_t>& slot_last_use,
                                      std::vector<int>& peer_expert_to_slot,
                                      std::vector<int>& peer_slot_to_expert,
                                      std::vector<bool>& in_vram,
                                      std::vector<bool>& in_peer) {
    if (interleave_peer && vram_slots > 0 && peer_vram_slots > 0) {
        int gs = 0, ps = 0;
        const int tot = vram_slots + peer_vram_slots;
        for (int idx = 0; idx < tot; ++idx) {
            const int e = ordered[(size_t)idx];
            const bool to_gpu0 = (ps >= peer_vram_slots) || (gs < vram_slots && (idx & 1) == 0);
            if (to_gpu0) {
                in_vram[(size_t)e] = true;
                expert_to_slot[(size_t)e] = gs;
                slot_to_expert[(size_t)gs] = e;
                slot_last_use[(size_t)gs] = 1;
                gs++;
            } else {
                in_peer[(size_t)e] = true;
                peer_expert_to_slot[(size_t)e] = ps;
                peer_slot_to_expert[(size_t)ps] = e;
                ps++;
            }
        }
    } else {
        for (int s = 0; s < vram_slots; ++s) {
            const int e = ordered[(size_t)s];
            in_vram[(size_t)e] = true;
            expert_to_slot[(size_t)e] = s;
            slot_to_expert[(size_t)s] = e;
            slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < peer_vram_slots; ++s) {
            const int e = ordered[(size_t)(vram_slots + s)];
            in_peer[(size_t)e] = true;
            peer_expert_to_slot[(size_t)e] = s;
            peer_slot_to_expert[(size_t)s] = e;
        }
    }
}

}  // namespace strata::nemochonk
