#pragma once

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace htr {

struct SamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;                   // 0 = disabled (full vocab)
  float min_p = 0.0f;              // >0: keep tokens with p >= min_p * max_p
  float repetition_penalty = 1.0f; // != 1.0: Ctrl-style multiplicative penalty on seen tokens
  float frequency_penalty = 0.0f;  // != 0.0: subtract frequency_penalty * count
  float presence_penalty = 0.0f;   // != 0.0: subtract presence_penalty * (count > 0)
  uint64_t seed = 0;               // 0 = auto random seed unless has_seed == true
  bool has_seed = false;           // explicit seed provided (allows deterministic seed == 0)
  bool disable_tool_calls = false; // tool_choice="none": mask kTokDsml (128825) to -inf
  std::vector<std::pair<int32_t, float>> logit_bias; // additive biases (<= -1e9f => hard ban)
  float conf_trunc_thresh = 0.0f;  // >0: truncate draft tail when q_i(x_i) < thresh (i >= 1)
};

struct TokenLogprobEntry {
  int32_t id = 0;
  float logprob = 0.0f;
};

struct TokenLogprobResult {
  int32_t chosen_id = 0;
  float chosen_logprob = 0.0f;
  std::vector<TokenLogprobEntry> top_logprobs; // sorted descending by logprob
};

// Deterministic fast xorshift64* PRNG for exact reproducible T>0 sampling.
struct SamplerRng {
  uint64_t state;
  explicit SamplerRng(uint64_t seed = 0);
  uint64_t next_u64();
  // Uniform float in [0, 1).
  float next_f32();
};

// Reusable scratch workspace for zero-allocation filtered probability computation.
struct SamplerScratch {
  struct Cand {
    float z;
    int32_t id;
  };
  std::vector<Cand> cands;
  std::vector<float> exps;
};

struct SparseProbEntry {
  int32_t id;
  float prob;
};

// Exact representation of a filtered probability distribution:
// - Filtered paths (greedy, top_k, top_p): sparse entries strictly sorted by ascending id.
// - Unfiltered full-softmax path (top_k <= 0 && top_p >= 1.0): dense [V] buffer.
struct SparseProbs {
  bool is_dense = false;
  int vocab_size = 0;
  std::vector<SparseProbEntry> entries;
  std::vector<float> dense;

  float prob_of(int32_t tok) const noexcept;
};

// Legacy dense API (retained for compatibility and parity reference).
float compute_filtered_probs(const float* logits, int V, const SamplingParams& params,
                             std::vector<float>& probs_out);
int32_t sample_from_probs(const float* probs, int V, SamplerRng& rng);
int32_t sample_residual_probs(const float* p_target, const float* p_draft, int V, SamplerRng& rng);

// E2 sparse/reusable-scratch API — bit-for-bit identical draws to the dense API above.
struct SparseLogitCand {
  int32_t id;
  float logit;
};

inline bool can_gpu_sparse_filter(const SamplingParams& params, int V) noexcept {
  if (params.temperature <= 0.0f || params.top_p <= 0.0f || V <= 0) return false;
  if (params.min_p > 0.0f || params.disable_tool_calls || !params.logit_bias.empty()) return false;
  const bool need_topk = (params.top_k > 0 && params.top_k < V);
  const bool need_topp = (params.top_p < 0.9999f);
  return need_topk || need_topp;
}

inline bool can_direct_gumbel_logits(const SamplingParams& params, int V) noexcept {
  if (params.temperature <= 1e-6f || params.top_p <= 0.0f || V <= 0) return false;
  if (params.min_p > 0.0f || params.disable_tool_calls || !params.logit_bias.empty()) return false;
  if (params.repetition_penalty != 1.0f || params.frequency_penalty != 0.0f ||
      params.presence_penalty != 0.0f) return false;
  const bool need_topk = (params.top_k > 0 && params.top_k < V);
  const bool need_topp = (params.top_p < 0.9999f);
  return !need_topk && !need_topp;
}

// Apply penalties, logit_bias, and tool_choice=none mask (128825) in-place onto logits[0..V).
// token_counts holds (token_id, count) pairs for seen tokens (nullptr skips penalties).
// Returns true if any logit was modified.
bool apply_logit_modifiers(float* logits, int V, const SamplingParams& params,
                           const std::vector<std::pair<int32_t, int32_t>>* token_counts = nullptr);

// Extract chosen token logprob + optional top-K logprobs from filtered probabilities.
void compute_token_logprobs(const SparseProbs& probs, int32_t chosen_tok,
                            int top_logprobs, TokenLogprobResult& out);

float compute_filtered_probs_sparse(const float* logits, int V, const SamplingParams& params,
                                    SparseProbs& probs_out, SamplerScratch& scratch);

// S4.1: Exact same filtered SparseProbs from GPU-pre-filtered (id, logit) candidates.
float compute_filtered_probs_from_cands(const SparseLogitCand* cands_in, int count, float max_logit,
                                        int V, const SamplingParams& params,
                                        SparseProbs& probs_out, SamplerScratch& scratch);
int32_t sample_from_sparse_probs(const SparseProbs& probs, SamplerRng& rng);
// Exact TVD=0 stateless Philox Gumbel-Max sampler (Theorem 4 v2 early-exit for dense).
// Keyed strictly on (seed_lo, seed_hi, pos, branch_id, vocab_id) for DICE spec coupling.
int32_t sample_gumbel_max_sparse(const SparseProbs& probs,
                                 uint32_t seed_lo, uint32_t seed_hi,
                                 uint32_t pos, uint32_t branch_id = 0);
// Fast direct-on-logits Theorem 4 v2 Gumbel-Max sampler for top_k==0 && top_p>=0.9999.
// Eliminates the 517 KiB dense softmax allocation/exp/reduction entirely; identical Philox stream.
// inv_t <= 0.0f falls back to deterministic argmax (tie-break: lowest index).
int32_t sample_gumbel_max_logits_f32(const float* logits, int V, float inv_t,
                                     uint32_t seed_lo, uint32_t seed_hi,
                                     uint32_t pos, uint32_t branch_id = 0);
int32_t sample_residual_sparse_probs(const SparseProbs& p_target, const SparseProbs& p_draft,
                                     SamplerRng& rng);
// Exact deterministic-proposal rejection sampling: sample from p_target with exclude_tok zeroed & renormalized.
int32_t sample_excluding_sparse_probs(SparseProbs& p_target, int32_t exclude_tok, SamplerRng& rng);
// Exact 0-TV multi-candidate tree helpers:
bool build_excluded_sparse_probs(const SparseProbs& q, int32_t exclude_tok, SparseProbs& out);
bool build_residual_sparse_probs(const SparseProbs& p_target, const SparseProbs& p_draft, SparseProbs& out);

// Compute full-vocab FP32 draft logits = multimax(base_bf16 + markov_w2_q4(markov_w1_t[prev_tok]))
// matching dspark_markov_q4_multimax_argmax_s1 bit-for-bit on CPU (used only for T > 0 probabilistic mode).
void compute_dspark_markov_logits_cpu(int32_t prev_tok,
                                      const uint16_t* markov_w1_t,
                                      const uint32_t* markov_w2_q4,
                                      const uint16_t* markov_w2_sc,
                                      const uint16_t* base_logits_bf16,
                                      const float* mm_ranges,
                                      const float* mm_ts,
                                      int V,
                                      std::vector<float>& out_logits_f32);

}  // namespace htr
