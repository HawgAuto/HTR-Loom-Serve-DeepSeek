#pragma once

#include "dsv41_engine.hpp"
#include "dsv41_tokenizer.hpp"
#include "dsml_fsm.hpp"
#include "dual_sam.hpp"
#include "prefix_cache.hpp"
#include "window_pool.hpp"
#include "sampler.hpp"
#include "serve_metrics.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <deque>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dsv41 {

struct GenerationRequest {
  std::vector<int32_t> prompt_ids;
  int max_tokens = 4096;
  // DeepSeek-V4.1 recommended defaults: temperature=1.0, top_p=1.0
  float temperature = 1.0f;
  float top_p = 1.0f;
  int top_k = 0;
  uint64_t seed = 0;
  bool has_seed = false;
  bool stream = false;
  bool enable_thinking = true;
  // <0 disables, 0 unlimited (no silent auto-cap), >0 sets explicit cap.
  int think_budget = 0;
  std::vector<int32_t> stop_token_ids;
  std::vector<std::string> stop_strings;

  // HTTP + sampling + cancellation + tool-calling ABI fields (aligned with #21/#22)
  std::atomic<bool>* cancelled = nullptr;
  std::string request_id;
  // 0=none, 1=client_disconnect, 2=explicit_cancel, 3=timeout
  std::atomic<int>* cancel_reason = nullptr;
  float min_p = 0.0f;
  float repetition_penalty = 1.0f;
  float frequency_penalty = 0.0f;
  float presence_penalty = 0.0f;
  std::vector<std::pair<int32_t, float>> logit_bias;
  bool logprobs = false;
  int top_logprobs = 0;
  bool ignore_eos = false;
  int min_tokens = 0;
  int tool_choice = 0;  // 0=Auto, 1=None, 2=Required, 3=Named
  std::string forced_tool_name;
  bool parallel_tool_calls = true;
  // Image inputs, in the order of the image placeholders in prompt_ids. The HTTP thread turns
  // image_sources into image_patches before the request is queued.
  std::vector<VisionImageSource> image_sources;
  std::vector<PreparedVisionPatches> image_patches;
};

// Honor explicit positive think budgets up to max_tokens - 1.
// Default cfg_budget == 0 leaves thinking uncapped (fixes silent 50% truncation).
inline int compute_think_budget_limit(bool start_in_think, int cfg_budget, int max_tokens) {
  if (!start_in_think || cfg_budget <= 0 || max_tokens <= 1) return 0;
  return std::min(cfg_budget, max_tokens - 1);
}

// Return false from callback to abort generation (client disconnect).
using TokenEmitFn = std::function<bool(int32_t token_id)>;

struct GenerationStats {
  int prompt_tokens = 0;
  int completion_tokens = 0;
  int cached_tokens = 0;
  int reasoning_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  uint64_t draft_proposed = 0;
  uint64_t draft_accepted = 0;
  std::string finish_reason = "stop";
};

using GenerateFn = std::function<GenerationStats(const GenerationRequest&, const TokenEmitFn&)>;

struct HealthSnapshot {
  int64_t active = 0;
  int64_t queued = 0;
  int max_seqs = 1;
  int max_seq_len = 0;
  int dspark_k = 0;
  bool dspark_ready = false;
  bool graph_enabled = false;
  bool engram_ready = false;
  bool vision_ready = false;
  bool vision_resident = false;
  size_t prefix_cache_mib = 0;
  size_t prefix_cache_used_bytes = 0;
  size_t prefix_cache_pages = 0;
  std::string kv_cache_dir;
  size_t kv_cache_max_bytes = 0;
  size_t kv_cache_used_bytes = 0;
  size_t kv_cache_entries = 0;
  uint64_t kv_cache_disk_hits = 0;
  uint64_t kv_cache_disk_saves = 0;
  uint64_t engram_lru_hits = 0;
  uint64_t engram_lru_misses = 0;
  uint64_t engram_draft_prefetches = 0;
  bool moe_streaming = false;
  uint64_t expert_cache_hits = 0;
  uint64_t expert_cache_misses = 0;
  double expert_cache_blocked_ms = 0.0;
  uint64_t crystal_draft_calls = 0;
  double crystal_draft_mean_us = 0.0;
  uint64_t crystal_mode_b1_extensions = 0;
  uint64_t crystal_mode_b2_grafts = 0;
  uint64_t crystal_mode_b2_nodes_added = 0;
  bool crystal_draft_ready = false;
};

// Continuous-batching scheduler (B = 1..48) targeting dsv41::Dsv41Engine Phase 2+ API:
//   - YOCO-split chunked prefill + decode piggybacking (step_mixed_yoco, default chunk_t=512,
//     DuetServe micro-chunk knob DSV41_PREFILL_CHUNK_T=64..512)
//   - Batched DSpark verification (verify_batch T = sum(1 + K_b), B=4 K=3 -> T=16 sweet spot)
//   - AdaptiveSpecController + 50-bin PAV isotonic tail pruning
//   - Tier-1 DsmlTagDispatchFSM (0.00 ms) + Tier-2 Deep-SAM + Tier-3 DSpark (0-TV DICE w/ branch_id)
//   - thinking guard fix, reasoning_tokens, context_length_exceeded,
//     has_seed, penalties/logit_bias/min_p/ignore_eos/min_tokens, tool_choice, cancellation.
class Dsv41Scheduler {
 public:
  Dsv41Scheduler(Dsv41Engine& engine, const Dsv41Tokenizer& tok, int max_seqs = 8);
  ~Dsv41Scheduler();

  Dsv41Scheduler(const Dsv41Scheduler&) = delete;
  Dsv41Scheduler& operator=(const Dsv41Scheduler&) = delete;

  void start();
  void note_request() { eng_.npu_touch(); }  // a request is coming in: start waking the NPU
  void stop();

  void set_deep_sam_enabled(bool enabled) { deep_sam_enabled_.store(enabled, std::memory_order_relaxed); }
  void set_dspark_k_override(int k) { dspark_k_override_.store(k, std::memory_order_relaxed); }
  void set_think_budget(int budget) { default_think_budget_.store(budget, std::memory_order_relaxed); }
  void set_prefill_chunk_t(int chunk_t) { prefill_chunk_t_.store(chunk_t, std::memory_order_relaxed); }
  void configure_prefix_cache(size_t max_mib);
  bool configure_kv_disk_cache(const std::string& dir, size_t max_gb);

  int max_seqs() const { return max_seqs_; }
  int prefill_chunk_t() const { return prefill_chunk_t_.load(std::memory_order_relaxed); }
  int effective_k_for_batch(int B) const;
  HealthSnapshot health() const;
  struct LiveRequestInfo {
    std::string id;
    std::string state; // queued | prefill | decode
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int64_t elapsed_ms = 0;
  };
  std::vector<LiveRequestInfo> list_requests() const;
  bool cancel_request(const std::string& id);

  // Thread-safe GenerationFn entry point (blocks caller until request finishes).
  GenerationStats generate(const GenerationRequest& req, const TokenEmitFn& emit);

 private:
  enum class JobPhase { PREFILL, DECODE };

  struct Job {
    GenerationRequest req;
    TokenEmitFn emit;
    GenerationStats stats;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;

    JobPhase phase = JobPhase::PREFILL;
    int pf_pos = 0;                // chunked YOCO prefill progress in [0, prompt_ids.size())
    int pf_tail_stash_len = 0;     // trailing L19 rows held in per-slot CED stash

    int slot = -1;
    int cur_pos = 0;
    int32_t next_tok = 0;
    bool has_next_tok = false;
    std::array<int32_t, 8> recent_toks{};
    int recent_len = 0;
    void push_recent(int32_t tok) {
      if (recent_len < 8) {
        recent_toks[static_cast<size_t>(recent_len++)] = tok;
      } else {
        for (int i = 0; i < 7; ++i) recent_toks[static_cast<size_t>(i)] = recent_toks[static_cast<size_t>(i + 1)];
        recent_toks[7] = tok;
      }
    }

    htr::SamplingParams sp;
    htr::SamplerRng rng{0};
    uint32_t dice_lo = 0;
    uint32_t dice_hi = 0;
    uint32_t branch_id = 0;        // immutable stream ID for compaction-invariant DiceTokKey
    bool is_prob() const { return sp.temperature > 1e-6f && sp.top_p > 1e-6f; }

    std::chrono::steady_clock::time_point t_enqueue = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point t_decode_start{};
    std::chrono::steady_clock::time_point t_last_emit{};

    // Think-budget tracking
    bool in_think = false;
    int think_limit = 0;
    int think_used = 0;
    std::vector<int32_t> forced_close_ids;

    // Tool-choice prefix forcing state (used once after think exits)
    bool need_tool_prefix_force = false;
    std::vector<int32_t> forced_tool_prefix_ids;
    int dsml_invoke_count = 0;
    std::unique_ptr<DsmlTagDispatchFSM> dsml_fsm;

    // Token history counts for repetition/frequency/presence penalties
    std::vector<std::pair<int32_t, int32_t>> penalty_counts;
    bool has_penalties = false;

    // Stop-string suffix tracking (suppresses leaked stop-string suffix before emit)
    std::string tail_text;
    std::string holdback_text;
    std::vector<int32_t> holdback_toks;
    size_t max_stop_len = 0;

    // Deep-SAM state (used when B == 1)
    std::unique_ptr<htr::SuffixDraftMatcher> sam;
    int sam_streak = 0;
    int sam_cooldown = 0;

    // Prefix-cache token tracking & last Block-128 decode SWA snapshot.
    // For multimodal prompts, cache_prompt_ids replaces raw IMAGE_TOKEN_ID spans with
    // content-hashed negative synthetic IDs so distinct images never collide in prefix_cache_.
    std::vector<int32_t> cache_prompt_ids;
    std::vector<int32_t> all_tokens;
    uint64_t turn = 0;  // names the windows saved for this prompt and its reply
    int last_dec_win_pos = 0;
    WinKvSnapshot last_dec_win40;
  };

  int lookup_and_restore_prefix(const std::shared_ptr<Job>& job, bool& out_has_full_win40);
  void commit_prefix_pages(const std::shared_ptr<Job>& job,
                           const WinKvSnapshot* enc_win20, int enc_pos,
                           const WinKvSnapshot* end_win, int end_pos);
  void maybe_snapshot_decode_win(const std::shared_ptr<Job>& job);

  void worker_loop();
  void finish_job(const std::shared_ptr<Job>& job, const char* reason);
  bool is_cancelled(const std::shared_ptr<Job>& job) const;
  bool is_stop_id(const std::shared_ptr<Job>& job, int32_t tok) const;
  bool emit_token(const std::shared_ptr<Job>& job, int32_t tok, const char** deferred_finish_reason = nullptr);
  void flush_holdback(const std::shared_ptr<Job>& job);
  void note_penalty_token(const std::shared_ptr<Job>& job, int32_t tok);
  void apply_job_logit_modifiers(const std::shared_ptr<Job>& job, float* logits, int V) const;
  int32_t sample_one(const std::shared_ptr<Job>& job, float* logits, int V,
                     htr::SparseProbs& probs, htr::SamplerScratch& scratch,
                     uint32_t dice_pos) const;
  bool maybe_force_close_think(const std::shared_ptr<Job>& job,
                               std::vector<float>& logits_buf,
                               htr::SparseProbs& probs,
                               htr::SamplerScratch& scratch);
  bool maybe_force_tool_prefix(const std::shared_ptr<Job>& job,
                               std::vector<float>& logits_buf,
                               htr::SparseProbs& probs,
                               htr::SamplerScratch& scratch);
  bool run_spec_verify(const std::shared_ptr<Job>& job,
                       const std::vector<int32_t>& drafts,
                       const std::vector<float>& dconf,
                       bool used_sam,
                       bool used_dsml,
                       std::vector<float>& logits_k1,
                       htr::SparseProbs& probs,
                       htr::SamplerScratch& scratch);
  bool run_tree_verify(const std::shared_ptr<Job>& job,
                       int max_depth,
                       int budget,
                       std::vector<float>& logits_t,
                       htr::SparseProbs& probs,
                       htr::SamplerScratch& scratch);

  Dsv41Engine& eng_;
  const Dsv41Tokenizer& tok_;
  int max_seqs_ = 1;

  std::atomic<bool> running_{false};
  std::thread worker_;
  std::mutex q_mu_;
  std::condition_variable q_cv_;
  std::deque<std::shared_ptr<Job>> pending_;
  mutable std::mutex live_mu_;
  std::unordered_map<std::string, std::shared_ptr<Job>> live_jobs_;
  void prune_cancelled_pending_locked();
  void register_live_job(const std::shared_ptr<Job>& job);
  void unregister_live_job(const std::shared_ptr<Job>& job);

  std::atomic<bool> deep_sam_enabled_{true};
  std::atomic<int> dspark_k_override_{-1};
  std::atomic<int> default_think_budget_{0};
  std::atomic<int> prefill_chunk_t_{512};
  std::atomic<uint32_t> next_branch_id_{1u};

  // Optional Block-128 KV prefix cache + sliding-window states of recent chats + NVMe Tier-2
  size_t prefix_cache_mib_ = 0;
  std::string kv_cache_dir_;
  std::unique_ptr<Dsv41PrefixCache> prefix_cache_;
  WindowPool<WinKvSnapshot> windows_;
  uint64_t next_turn_ = 1;
};

// Measured time (ms) to check `rows` tokens in one step, all chats together. Not smooth: some kernels work in blocks of 8 or 16.
inline float tree_verify_latency_ms(int rows, int chats = 1) {
  static constexpr float kLatMs[17] = {37.5f, 37.5f, 48.0f, 54.8f, 61.0f, 66.7f, 71.8f, 76.0f, 80.5f,
                                       94.0f, 99.0f, 107.0f, 112.0f, 116.0f, 120.0f, 126.5f, 128.4f};
  const float ms = rows <= 16 ? kLatMs[std::max(rows, 1)] : kLatMs[16] + 6.0f * static_cast<float>(rows - 16);
  return ms + 4.5f * static_cast<float>(chats - 1);
}

// Measured time (ms) to draft three tokens for each chat, all chats together.
inline float draft_latency_ms(int chats = 1) { return 6.8f + 2.0f * static_cast<float>(chats - 1); }

// True when checking one more drafted token would lower the expected tokens per second.
// rows: tokens in the step so far; expected_tokens: how many of them should be kept; cand_p_hat: chance the next one is.
inline bool tree_shrink_dp_should_stop(int rows, int min_t, float expected_tokens, float cand_p_hat) {
  if (rows < min_t) return false;
  const float cur_rate = expected_tokens / (draft_latency_ms() + tree_verify_latency_ms(rows));
  const float next_rate = (expected_tokens + cand_p_hat) / (draft_latency_ms() + tree_verify_latency_ms(rows + 1));
  return next_rate <= cur_rate;
}

// Measured all-hit GPU+host latency (ms) for 3.125 bpw SSD-streamed verify (`rows` tokens)
// plus marginal NVMe miss stall driven by live EMA misses/tok (`ema_mpt`).
inline float streaming_verify_latency_ms(int rows, float ema_mpt, float ms_per_miss = 0.85f) {
  static constexpr float kStreamLatMs[17] = {
      41.1f, 41.1f, 54.0f, 65.1f, 71.6f, 78.0f, 84.3f, 92.6f, 101.0f,
      109.5f, 117.5f, 125.0f, 132.5f, 140.0f, 147.5f, 155.0f, 162.5f};
  // Empirical expert-dedup growth factor u(T) from real routing traces (6.0 -> 9.8 -> 13.2 -> 16.1 -> 18.7 -> 21.4):
  static constexpr float kDedupScale[17] = {
      1.00f, 1.00f, 1.63f, 2.20f, 2.69f, 3.12f, 3.56f, 3.95f, 4.30f,
      4.63f, 4.94f, 5.24f, 5.53f, 5.81f, 6.08f, 6.34f, 6.60f};
  const int r = std::max(rows, 1);
  const float gpu_ms = (r <= 16) ? kStreamLatMs[r] : kStreamLatMs[16] + 7.5f * static_cast<float>(r - 16);
  const float u = (r <= 16) ? kDedupScale[r] : kDedupScale[16] + 0.25f * static_cast<float>(r - 16);
  const float m1 = std::max(0.0f, ema_mpt) * 1.50f;
  const float nvme_ms = std::max(0.0f, u * m1 * ms_per_miss - 1.5f);
  return gpu_ms + nvme_ms;
}

inline float streaming_tree_shrink_scale(float ema_mpt, float hi_sc = 0.62f, float lo_sc = 0.32f) {
  const float t = std::clamp((ema_mpt - 4.0f) / 14.0f, 0.0f, 1.0f);
  return hi_sc + t * (lo_sc - hi_sc);
}

inline bool streaming_tree_shrink_dp_should_stop(int rows, int min_t, float expected_tokens,
                                                 float cand_p_hat, float ema_mpt,
                                                 float ms_per_miss = 0.85f) {
  if (rows < min_t) return false;
  constexpr float kDraftMs = 6.1f;
  const float cur_rate = expected_tokens / (kDraftMs + streaming_verify_latency_ms(rows, ema_mpt, ms_per_miss));
  const float next_rate = (expected_tokens + cand_p_hat) /
                          (kDraftMs + streaming_verify_latency_ms(rows + 1, ema_mpt, ms_per_miss));
  return next_rate <= cur_rate;
}

// Shortens each chat's drafts to the ones worth checking. Adds the likeliest next draft of any chat, one at a time, and
// keeps the number that gives the most expected tokens per second. conf[b][i] is the chance that draft i is right when
// those before it are. lens[b] counts the chat's own next token too. Returns the new total.
inline int keep_worthwhile_drafts(const float* const* conf, int* lens, int chats) {
  const size_t n = static_cast<size_t>(chats);
  std::vector<int> cur(n, 1), best(n, 1);
  std::vector<float> p(n, 0.0f);  // chance the chat's next draft is kept
  for (size_t b = 0; b < n; ++b) if (lens[b] > 1) p[b] = conf[b][0];
  int rows = chats, best_rows = chats;
  float expected = static_cast<float>(chats), best_rate = 0.0f;
  while (true) {
    const float rate = expected / (draft_latency_ms(chats) + tree_verify_latency_ms(rows, chats));
    if (rate > best_rate) { best_rate = rate; best_rows = rows; best = cur; }
    const size_t b = static_cast<size_t>(std::max_element(p.begin(), p.end()) - p.begin());
    if (!(p[b] > 0.0f)) break;
    expected += p[b];
    ++rows;
    p[b] = (++cur[b] < lens[b]) ? p[b] * conf[b][cur[b] - 1] : 0.0f;
  }
  std::copy(best.begin(), best.end(), lens);
  return best_rows;
}

}  // namespace dsv41
