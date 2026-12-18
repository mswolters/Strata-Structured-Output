// engine/src/nemochonk/nc_sampling.hpp - Token sampler shared by plain decoding and MTP speculative sampling.
//
// nc_sampling_dist() builds the exact distribution the sampler draws from: min_p pre-filter in log space, sort,
// top_k, softmax at the temperature, top_p prefix. nc_sample_dist() draws one token from it.
//
// Speculative sampling (temperature > 0 with MTP): the MTP head drafts deterministically (its argmax), so the draft
// distribution q is one-hot at the draft d. Standard speculative sampling accepts d with probability
// min(1, p(d) / q(d)) = p(d) and on rejection samples from normalize(max(0, p - q)), which is p with d removed. Then
// P(out = d) = p(d) and, for x != d, P(out = x) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x): every emitted token is
// distributed exactly as plain sampling from p would be, and the chain of drafts stops at the first rejection.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcSamplingParams {
    float temp = 0.0f;     // <= 0: greedy (argmax)
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;         // 0 = off
};

// The tokens the sampler can return, sorted by logit (descending), and their unnormalized weights.
struct NcSamplingDist {
    std::vector<int> ids;
    std::vector<double> w;
    double total = 0.0;    // sum of w
    bool greedy = false;   // deterministic ids[0]: temperature <= 0, or no candidate survived the min_p cut
};

// Structured output (--serve, GEN ... grammar=1): a per-step token mask from Strata's server.  Bit v of word v / 32 set =
// token v allowed; ceil(V / 32) words.  The engine sets every refused token's logit to -inf before it samples, so the
// greedy, Gumbel, candidate-filter and CPU paths all draw from the allowed tokens only.
inline int nc_token_mask_words(int V) { return (V + 31) / 32; }

// The hex of a `MASK <hex>` line -> `words` uint32 words.  The hex is the mask's bytes in memory order (words
// little-endian), 8 digits a word, either case; spaces around it are allowed, nothing else.  `V`: the vocabulary;
// bits past it must be clear and at least one token must be allowed.
inline bool nc_parse_token_mask_hex(const std::string& line, int V, std::vector<uint32_t>& out, std::string& err) {
    const int words = nc_token_mask_words(V);
    size_t a = line.compare(0, 4, "MASK") == 0 ? 4 : 0, b = line.size();
    while (a < b && line[a] == ' ') ++a;
    while (b > a && line[b - 1] == ' ') --b;
    if (b - a != (size_t)words * 8) {
        err = "MASK: expected " + std::to_string((long long)words * 8) + " hex digits (" + std::to_string(words) +
              " little-endian uint32 words), got " + std::to_string((long long)(b - a));
        return false;
    }
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    out.assign((size_t)words, 0u);
    bool any = false;
    for (int w = 0; w < words; ++w) {
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {   // byte k of word w: bits 8k .. 8k + 7
            const char* c = line.data() + a + (size_t)w * 8 + (size_t)k * 2;
            const int hi = nib(c[0]), lo = nib(c[1]);
            if (hi < 0 || lo < 0) { err = "MASK: a character that is not a hex digit"; return false; }
            v |= (uint32_t)(hi * 16 + lo) << (8 * k);
        }
        out[(size_t)w] = v;
        any = any || v != 0;
    }
    if ((V & 31) != 0 && (out.back() >> (V & 31)) != 0) { err = "MASK: bits set past the vocabulary"; return false; }
    if (!any) { err = "MASK: no token allowed"; return false; }
    return true;
}

inline bool nc_token_allowed(const uint32_t* mask, int v) { return ((mask[v >> 5] >> (v & 31)) & 1u) != 0; }

// The host form of the device kernel (nc_apply_token_mask_f32): refused tokens' logits -> -inf.
inline void nc_apply_token_mask_host(float* logits, int V, const uint32_t* mask) {
    for (int v = 0; v < V; ++v) if (!nc_token_allowed(mask, v)) logits[v] = -INFINITY;
}

inline int nc_argmax_logits(const float* logits, int V) {
    int best = 0;
    for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
    return best;
}

inline void nc_sampling_dist(const float* logits, int V, const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    auto set_greedy = [&]() {
        d.ids.assign(1, nc_argmax_logits(logits, V));
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
    };
    if (sp.temp <= 0.0f) { set_greedy(); return; }

    float max_l = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
    const float inv_t = 1.0f / sp.temp;

    // Pre-filter candidates using min_p in log-space for fast O(V) sampling over the 262k vocab
    float min_logit_cut = -1e30f;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) min_logit_cut = max_l + sp.temp * std::log(sp.min_p);
    std::vector<std::pair<float, int>> cands;
    cands.reserve(4096);
    for (int i = 0; i < V; ++i) {
        if (logits[i] >= min_logit_cut) cands.push_back({logits[i], i});
    }
    if (cands.empty()) { set_greedy(); return; }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (sp.top_k > 0 && (int)cands.size() > sp.top_k) cands.resize((size_t)sp.top_k);

    double sum = 0.0;
    std::vector<double> probs(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((double)((cands[i].first - max_l) * inv_t));
        sum += probs[i];
    }
    const double inv_sum = 1.0 / sum;
    for (auto& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= (double)sp.top_p) { keep = i + 1; break; }
        }
    }
    d.ids.resize(keep);
    d.w.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        d.ids[i] = cands[i].second;
        d.w[i] = probs[i];
        d.total += probs[i];
    }
}

inline int nc_sample_dist(const NcSamplingDist& d, std::mt19937_64& rng) {
    if (d.greedy) return d.ids[0];
    std::uniform_real_distribution<double> dist(0.0, d.total);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.w[i];
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

inline int nc_sample_logits(const float* logits, int V, const NcSamplingParams& sp, std::mt19937_64& rng) {
    NcSamplingDist d;
    nc_sampling_dist(logits, V, sp, d);
    return nc_sample_dist(d, rng);
}

// One speculative-sampling decision for a deterministic draft: returns `draft` (accepted = true) or an exact sample
// from d with `draft` removed (accepted = false). A greedy d accepts iff draft is its argmax and does not use rng.
inline int nc_spec_accept_or_resample(const NcSamplingDist& d, int draft, std::mt19937_64& rng, bool& accepted) {
    accepted = false;
    if (d.greedy) {
        accepted = (draft == d.ids[0]);
        return d.ids[0];
    }
    double w_draft = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) { w_draft = d.w[i]; break; }
    }
    if (w_draft > 0.0) {
        std::uniform_real_distribution<double> u(0.0, d.total);
        if (u(rng) < w_draft) { accepted = true; return draft; }
    }
    const double rest = d.total - w_draft;
    if (!(rest > 0.0)) { accepted = true; return draft; }   // p(draft) == 1 up to rounding
    std::uniform_real_distribution<double> dist(0.0, rest);
    const double r = dist(rng);
    double acc = 0.0;
    int last = draft;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) continue;
        acc += d.w[i];
        last = d.ids[i];
        if (r <= acc) return d.ids[i];
    }
    return last;
}

// Verifies a chain of deterministic drafts by speculative sampling. target_logits(i) returns the target model's
// logits (V floats) for the position that follows drafts[0..i), for i = 0..drafts.size(), or nullptr on failure.
// Appends the accepted drafts to out_tokens, then the replacement for the first rejected draft or, when every draft
// was accepted, a bonus token sampled from the last position. Returns the number of accepted drafts, -1 on failure.
template <class TargetLogitsFn>
inline int nc_spec_verify_drafts(const std::vector<int>& drafts, int V, const NcSamplingParams& sp,
                                 TargetLogitsFn&& target_logits, std::mt19937_64& rng, std::vector<int>& out_tokens) {
    NcSamplingDist d;
    int accepted = 0;
    for (size_t i = 0; i < drafts.size(); ++i) {
        const float* lg = target_logits((int)i);
        if (!lg) return -1;
        nc_sampling_dist(lg, V, sp, d);
        bool ok = false;
        out_tokens.push_back(nc_spec_accept_or_resample(d, drafts[i], rng, ok));
        if (!ok) return accepted;
        ++accepted;
    }
    const float* lg = target_logits((int)drafts.size());
    if (!lg) return -1;
    nc_sampling_dist(lg, V, sp, d);
    out_tokens.push_back(nc_sample_dist(d, rng));
    return accepted;
}

}  // namespace strata::nemochonk
