#include "dsv41_scheduler.hpp"
#include "dsv41_dspark.hpp"
#include "dsv41_mode_b1_ext.hpp"
#include "philox_gumbel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <type_traits>
#include <unordered_map>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace dsv41 {

namespace {

// C++20 optional capability detectors so scheduler compiles cleanly both before and after
// coordinator merges engine/dspark/sampler patches.
template <typename E>
concept HasVerifyBatch = requires(E& e, const int* slots, const int32_t* const* toks,
                                  const int* lens, int B, float* out_logits) {
  e.verify_batch(slots, toks, lens, B, out_logits);
};

template <typename E>
concept HasStepMixedYoco = requires(E& e, const int* pf_slots, const int32_t* const* pf_toks,
                                    const int* pf_pos, const int* pf_lens, const int* pf_is_last,
                                    int n_pf, float* out_pf_logits,
                                    const int* dec_slots, const int32_t* dec_toks, int n_dec,
                                    float* out_dec_logits) {
  e.step_mixed_yoco(pf_slots, pf_toks, pf_pos, pf_lens, pf_is_last, n_pf, out_pf_logits,
                    dec_slots, dec_toks, n_dec, out_dec_logits);
};

template <typename E>
concept HasDsparkNoteTok = requires(E& e, int slot, int32_t tok) {
  e.dspark_note_emitted_token(slot, tok);
};

template <typename E>
concept HasDsparkDiceBranch = requires(E& e, int slot, int32_t last_tok, int K,
                                       const htr::SamplingParams& sp,
                                       uint32_t seed_lo, uint32_t seed_hi, uint32_t draft_pos0,
                                       htr::SparseProbs& probs, htr::SamplerScratch& scratch,
                                       int32_t* draft_toks, float* draft_conf, uint32_t branch_id) {
  e.dspark_draft_slot_dice(slot, last_tok, K, sp, seed_lo, seed_hi, draft_pos0,
                           probs, scratch, draft_toks, draft_conf, branch_id);
};

template <typename E>
concept HasPostVerifySeed = requires(E& e, int slot, int accepted_plus_1) {
  e.dspark_seed_after_verify(slot, accepted_plus_1);
};

template <typename F>
concept HasDsmlProposeZeroAlloc = requires(const F& f, int max_draft, std::vector<int32_t>& out) {
  { f.propose(max_draft, out) } -> std::convertible_to<int>;
};

template <typename S>
concept HasSamplerPenalties = requires(S& s) {
  s.min_p;
  s.repetition_penalty;
  s.frequency_penalty;
  s.presence_penalty;
  s.disable_tool_calls;
  s.logit_bias;
};

template <typename E>
inline void call_step_mixed_yoco(E& eng, const int* pf_slots, const int32_t* const* pf_toks,
                                 const int* pf_pos, const int* pf_lens, const int* pf_is_last,
                                 int n_pf, float* out_pf_logits,
                                 const int* dec_slots, const int32_t* dec_toks, int n_dec,
                                 float* out_dec_logits, uint64_t* out_pf_ns = nullptr) {
  if constexpr (HasStepMixedYoco<E>) {
    if constexpr (requires {
                    eng.step_mixed_yoco(pf_slots, pf_toks, pf_pos, pf_lens, pf_is_last, n_pf,
                                        out_pf_logits, dec_slots, dec_toks, n_dec,
                                        out_dec_logits, out_pf_ns);
                  }) {
      eng.step_mixed_yoco(pf_slots, pf_toks, pf_pos, pf_lens, pf_is_last, n_pf, out_pf_logits,
                          dec_slots, dec_toks, n_dec, out_dec_logits, out_pf_ns);
    } else {
      eng.step_mixed_yoco(pf_slots, pf_toks, pf_pos, pf_lens, pf_is_last, n_pf, out_pf_logits,
                          dec_slots, dec_toks, n_dec, out_dec_logits);
    }
  }
}

template <typename E>
inline void call_verify_batch(E& eng, const int* slots, const int32_t* const* toks,
                              const int* lens, int B, float* out_logits,
                              bool defer_dspark_seed = false) {
  if constexpr (HasVerifyBatch<E>) {
    eng.verify_batch(slots, toks, lens, B, out_logits, defer_dspark_seed);
  }
}

template <typename E>
inline void maybe_note_dspark_tok(E& eng, int slot, int32_t tok) {
  if constexpr (HasDsparkNoteTok<E>) {
    eng.dspark_note_emitted_token(slot, tok);
  }
}

template <typename E>
inline void maybe_seed_after_verify(E& eng, int slot, int accepted_plus_1) {
  if constexpr (HasPostVerifySeed<E>) {
    eng.dspark_seed_after_verify(slot, accepted_plus_1);
  }
}

template <typename E>
inline int call_dspark_dice(E& eng, int slot, int32_t last_tok, int k_req,
                            const htr::SamplingParams& sp,
                            uint32_t seed_lo, uint32_t seed_hi, uint32_t pos0,
                            htr::SparseProbs& probs, htr::SamplerScratch& scratch,
                            int32_t* dtoks, float* dconf, uint32_t branch_id) {
  if constexpr (HasDsparkDiceBranch<E>) {
    return eng.dspark_draft_slot_dice(slot, last_tok, k_req, sp, seed_lo, seed_hi, pos0,
                                      probs, scratch, dtoks, dconf, branch_id);
  } else {
    (void)branch_id;
    return eng.dspark_draft_slot_dice(slot, last_tok, k_req, sp, seed_lo, seed_hi, pos0,
                                      probs, scratch, dtoks, dconf);
  }
}

int32_t argmax_f32(const float* logits, int V) {
  if (V <= 0) return 0;
  int i = 1;
  int32_t best_id = 0;
  float best_val = std::isfinite(logits[0]) ? logits[0] : -std::numeric_limits<float>::infinity();
#if defined(__AVX512F__)
  if (V >= 32) {
    const __m512i vstep = _mm512_set1_epi32(16);
    const __m512i vstep2 = _mm512_set1_epi32(32);
    const __m512i vbase = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512 vneginf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    __m512 vmax0 = _mm512_loadu_ps(logits);
    vmax0 = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(vmax0, vmax0, _CMP_UNORD_Q), vmax0, vneginf);
    __m512i vidx0 = vbase;
    __m512 vmax1 = _mm512_loadu_ps(logits + 16);
    vmax1 = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(vmax1, vmax1, _CMP_UNORD_Q), vmax1, vneginf);
    __m512i vidx1 = _mm512_add_epi32(vbase, vstep);
    __m512i cur0 = _mm512_add_epi32(vidx1, vstep);
    i = 32;
    for (; i + 32 <= V; i += 32) {
      const __m512 v0 = _mm512_loadu_ps(logits + i);
      const __m512 v1 = _mm512_loadu_ps(logits + i + 16);
      const __mmask16 m0 = _mm512_cmp_ps_mask(v0, vmax0, _CMP_GT_OQ);
      const __mmask16 m1 = _mm512_cmp_ps_mask(v1, vmax1, _CMP_GT_OQ);
      vmax0 = _mm512_mask_blend_ps(m0, vmax0, v0);
      vidx0 = _mm512_mask_blend_epi32(m0, vidx0, cur0);
      const __m512i cur1 = _mm512_add_epi32(cur0, vstep);
      vmax1 = _mm512_mask_blend_ps(m1, vmax1, v1);
      vidx1 = _mm512_mask_blend_epi32(m1, vidx1, cur1);
      cur0 = _mm512_add_epi32(cur0, vstep2);
    }
    const __mmask16 mg = _mm512_cmp_ps_mask(vmax1, vmax0, _CMP_GT_OQ);
    const __mmask16 me = _mm512_cmp_ps_mask(vmax1, vmax0, _CMP_EQ_OQ);
    const __mmask16 mlt = _mm512_cmp_epi32_mask(vidx1, vidx0, _MM_CMPINT_LT);
    const __mmask16 take1 = mg | (me & mlt);
    vmax0 = _mm512_mask_blend_ps(take1, vmax0, vmax1);
    vidx0 = _mm512_mask_blend_epi32(take1, vidx0, vidx1);
    alignas(64) float vals[16];
    alignas(64) int32_t idxs[16];
    _mm512_store_ps(vals, vmax0);
    _mm512_store_si512(idxs, vidx0);
    best_val = vals[0];
    best_id = idxs[0];
    for (int k = 1; k < 16; ++k) {
      if (vals[k] > best_val || (vals[k] == best_val && idxs[k] < best_id)) {
        best_val = vals[k];
        best_id = idxs[k];
      }
    }
  }
#endif
  for (; i < V; ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best_id = i;
    }
  }
  return best_id;
}

// 50-bin Pool-Adjacent-Violators (PAV) isotonic calibrator + AdaptiveSpecController.
// Replaces static conf pruning (which hurt greedy Fibonacci 30.54 -> 26.98 tok/s).
class AdaptiveSpecController {
 public:
  static constexpr int kBins = 50;
  static constexpr float kDecay = 0.995f;

  AdaptiveSpecController() {
    hits_.fill(0.0f);
    totals_.fill(0.0f);
    p_hat_.fill(0.5f);
  }

  void record(const float* confs, int k_prop, int n_acc) {
    if (!confs || k_prop <= 0) return;
    for (int b = 0; b < kBins; ++b) {
      hits_[static_cast<size_t>(b)] *= kDecay;
      totals_[static_cast<size_t>(b)] *= kDecay;
    }
    for (int i = 0; i < k_prop; ++i) {
      if (!std::isfinite(confs[i])) continue;
      const int bin = std::clamp(static_cast<int>(confs[i] * kBins), 0, kBins - 1);
      totals_[static_cast<size_t>(bin)] += 1.0f;
      if (i < n_acc) hits_[static_cast<size_t>(bin)] += 1.0f;
    }
    total_obs_ += static_cast<uint64_t>(k_prop);
    refit_pav();
  }

  int prune(int got, const float* dconf, float static_thresh, bool pav_enabled, float min_prob) const {
    if (got <= 0 || !dconf) return got;
    if (static_thresh > -1e8f) {
      for (int i = 0; i < got; ++i) {
        if (!std::isfinite(dconf[i]) || dconf[i] < static_thresh) return i;
      }
      return got;
    }
    if (!pav_enabled || total_obs_ < 64) return got;
    float cum = 1.0f;
    for (int i = 0; i < got; ++i) {
      if (!std::isfinite(dconf[i])) return i;
      const int bin = std::clamp(static_cast<int>(dconf[i] * kBins), 0, kBins - 1);
      cum *= p_hat_[static_cast<size_t>(bin)];
      if (i >= 1 && cum < min_prob) return i;
    }
    return got;
  }

  uint64_t observations() const { return total_obs_; }

 private:
  void refit_pav() {
    struct Block {
      float sum_h = 0.0f;
      float sum_t = 0.0f;
      int lo = 0;
      int hi = 0;
    };
    Block st[kBins];
    int sp = 0;
    for (int b = 0; b < kBins; ++b) {
      const float t = totals_[static_cast<size_t>(b)];
      if (t <= 1e-6f) continue;
      st[sp++] = Block{hits_[static_cast<size_t>(b)], t, b, b};
      while (sp >= 2) {
        const float p0 = st[sp - 2].sum_h / st[sp - 2].sum_t;
        const float p1 = st[sp - 1].sum_h / st[sp - 1].sum_t;
        if (p0 <= p1) break;
        st[sp - 2].sum_h += st[sp - 1].sum_h;
        st[sp - 2].sum_t += st[sp - 1].sum_t;
        st[sp - 2].hi = st[sp - 1].hi;
        --sp;
      }
    }
    if (sp == 0) {
      p_hat_.fill(0.5f);
      return;
    }
    int cur = 0;
    for (int b = 0; b < kBins; ++b) {
      while (cur + 1 < sp && b > st[cur].hi) ++cur;
      p_hat_[static_cast<size_t>(b)] =
          std::clamp(st[cur].sum_h / std::max(1e-6f, st[cur].sum_t), 0.01f, 0.99f);
    }
  }

  std::array<float, kBins> hits_{};
  std::array<float, kBins> totals_{};
  std::array<float, kBins> p_hat_{};
  uint64_t total_obs_ = 0;
};

// Deep-SAM dynamic escalation (lossless 0-TV / bit-exact):
int propose_deep_sam_b1(htr::SuffixDraftMatcher* sam, int k_base, int room,
                        int streak, std::vector<int32_t>& out_draft) {
  if (!sam || room < 2) return 0;
  const int max_k = std::min(47, room);
  int mlen = 0;
  const int min_match = (streak >= 1) ? 4 : 6;
  const int n_sam = sam->propose(max_k, min_match, out_draft, &mlen);
  if (n_sam < 2) return 0;

  if (n_sam <= k_base) {
    out_draft.resize(static_cast<size_t>(n_sam));
    return n_sam;
  }

  int k_want = std::max(k_base, 2);
  if (streak >= 2 && n_sam >= 47)                      k_want = 47;
  else if ((streak >= 1 || mlen >= 10) && n_sam >= 31) k_want = 31;
  else if ((streak >= 1 || mlen >= 8) && n_sam >= 23)  k_want = 23;
  else if ((streak >= 1 || mlen >= 7) && n_sam >= 15)  k_want = 15;
  else if (mlen >= 6 && n_sam >= 11)                   k_want = 11;

  const int cap = std::min({k_want, n_sam, max_k});
  int k_snap = std::min(n_sam, std::max(k_base, 2));
  for (int rung : {47, 31, 23, 15, 11}) {
    if (rung <= cap && rung > k_snap) {
      k_snap = rung;
      break;
    }
  }
  k_snap = std::min(k_snap, max_k);
  out_draft.resize(static_cast<size_t>(k_snap));
  return k_snap;
}

inline void update_deep_sam_state(bool used_sam, int k_eff, int n_acc, int& streak, int& cooldown) {
  if (used_sam) {
    if (n_acc >= 5 || (n_acc == k_eff && k_eff >= 4)) {
      streak = std::min(streak + 1, 4);
    } else if (n_acc >= 2) {
      streak = 0;
    } else {
      streak = 0;
      cooldown = (k_eff >= 11) ? 3 : 2;
    }
  } else {
    streak = 0;
    if (cooldown > 0) --cooldown;
  }
}

std::atomic<float> g_dspark_conf_thresh{-1e9f};  // disabled by default; PAV handles pruning
std::atomic<bool> g_pav_enabled{true};
std::atomic<float> g_pav_min_prob{0.22f};
std::atomic<int> g_dspark_max_batch{4};           // B=4, K=3 -> T=16 sweet spot
CrystalDraftDsv41Runtime& global_crystal_drafter() {
  static CrystalDraftDsv41Runtime rt;
  static bool initialized = false;
  if (!initialized) {
    initialized = true;
    if (const char* p = std::getenv("DSV41_CRYSTAL_DRAFT_BIN"); p && *p) {
      if (rt.load(p)) {
        std::fprintf(stderr, "[Dsv41Scheduler] Loaded Crystal-Draft-DSV41 binary: %s (v_short=%d, n_mask=%d)\n",
                     p, rt.v_short(), rt.n_mask());
      } else {
        std::fprintf(stderr, "[Dsv41Scheduler] WARNING: Failed to load Crystal-Draft-DSV41: %s\n", p);
      }
    }
  }
  return rt;
}

bool engram_draft_prefetch_enabled() {
  // Opt-in: speculative Engram draft prefetch reads unverified draft n-grams
  // (up to 6x32 random 4K O_DIRECT reads/step), which amplifies NVMe read load
  // and stalls high-entropy prompts on DRAM-less drives when enabled by default.
  const char* e = std::getenv("DSV41_ENGRAM_DRAFT_PREFETCH");
  return e && std::atoi(e) != 0;
}

bool crystal_mode_b1_b2_enabled() {
  const char* e = std::getenv("DSV41_MODE_B1_EXT");
  return e && std::atoi(e) != 0 && global_crystal_drafter().ready();
}

bool crystal_engram_prefetch_only_enabled() {
  const char* e = std::getenv("DSV41_ENGRAM_CRYSTAL_PREFETCH");
  return e && std::atoi(e) != 0 && global_crystal_drafter().ready();
}

float crystal_min_radius_cfg() {
  const char* e = std::getenv("DSV41_CRYSTAL_MIN_RADIUS");
  return (e && *e) ? static_cast<float>(std::atof(e)) : 0.0f;
}

std::atomic<int> g_admit_coalesce_ms{5};
std::atomic<int> g_admit_coalesce_max_ms{30};

int read_env_int(const char* name, int def_val, int lo, int hi) {
  if (const char* ev = std::getenv(name); ev && *ev) {
    char* end = nullptr;
    const long v = std::strtol(ev, &end, 10);
    if (end != ev) {
      return static_cast<int>(std::clamp<long>(v, lo, hi));
    }
  }
  return def_val;
}

float read_env_float(const char* name, float def_val) {
  if (const char* ev = std::getenv(name); ev && *ev) {
    char* end = nullptr;
    const float v = std::strtof(ev, &end);
    if (end != ev && std::isfinite(v)) return v;
  }
  return def_val;
}

inline bool dice_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("DSV41_NO_DICE");
    return !(e && *e && std::atoi(e) != 0);
  }();
  return on;
}

inline uint64_t fresh_random_seed() {
  static std::atomic<uint64_t> seq{0};
  const uint64_t s = seq.fetch_add(1, std::memory_order_relaxed);
  const uint64_t t = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  std::random_device rd;
  const uint64_t r = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
  uint64_t x = r ^ t ^ (s * 0x9E3779B97F4A7C15ULL);
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31;
  return x;
}

}  // namespace

Dsv41Scheduler::Dsv41Scheduler(Dsv41Engine& engine, const Dsv41Tokenizer& tok, int max_seqs)
    : eng_(engine),
      tok_(tok),
      max_seqs_(std::clamp(max_seqs, 1, std::min(48, std::max(1, engine.max_seqs())))) {
  if (const char* ev = std::getenv("DSV41_DEEP_SAM")) {
    deep_sam_enabled_.store(std::atoi(ev) != 0, std::memory_order_relaxed);
  }
  g_dspark_conf_thresh.store(read_env_float("DSV41_DSPARK_CONF_THRESH", -1e9f),
                             std::memory_order_relaxed);
  g_pav_enabled.store(read_env_int("DSV41_PAV_PRUNE", 1, 0, 1) != 0, std::memory_order_relaxed);
  g_pav_min_prob.store(read_env_float("DSV41_PAV_MIN_PROB", 0.22f), std::memory_order_relaxed);
  g_dspark_max_batch.store(read_env_int("DSV41_DSPARK_MAX_BATCH", 4, 0, 48),
                           std::memory_order_relaxed);
  const int coalesce_ms = read_env_int("DSV41_ADMIT_COALESCE_MS", 5, 0, 1000);
  g_admit_coalesce_ms.store(coalesce_ms, std::memory_order_relaxed);
  g_admit_coalesce_max_ms.store(
      read_env_int("DSV41_ADMIT_COALESCE_MAX_MS", std::max(30, coalesce_ms), 0, 1000),
      std::memory_order_relaxed);
  prefill_chunk_t_.store(read_env_int("DSV41_PREFILL_CHUNK_T", 512, 64, 4096),
                         std::memory_order_relaxed);
}

Dsv41Scheduler::~Dsv41Scheduler() { stop(); }

void log_tree_spec_config();

void Dsv41Scheduler::start() {
  if (running_.exchange(true)) return;
  log_tree_spec_config();
  worker_ = std::thread(&Dsv41Scheduler::worker_loop, this);
}

void Dsv41Scheduler::stop() {
  if (!running_.exchange(false)) return;
  q_cv_.notify_all();
  if (worker_.joinable()) worker_.join();
  if (const int n = windows_.write_all()) std::printf("[PREFIX_CACHE] Saved the windows of open chats (%d)\n", n);
}

int Dsv41Scheduler::effective_k_for_batch(int B) const {
  const int ov = dspark_k_override_.load(std::memory_order_relaxed);
  const int cfg_k = (ov >= 0) ? ov : eng_.options().dspark_k;
  const int max_batch = g_dspark_max_batch.load(std::memory_order_relaxed);
  if (cfg_k <= 0 || !eng_.dspark_ready() || B > max_batch) return 0;
  int k = 1;
  if (B <= 2) k = std::min(cfg_k, 5);
  else if (B <= 4) k = std::min(cfg_k, 3);  // B=4, K=3 -> T=16 exact t16_soa tile boundary
  else if (B <= 8) k = std::min(cfg_k, 2);
  else k = std::min(cfg_k, 1);
  return eng_.recommended_dspark_k(k);
}

HealthSnapshot Dsv41Scheduler::health() const {
  auto& sm = htr::ServeMetrics::get();
  HealthSnapshot h;
  h.active = sm.active.load(std::memory_order_relaxed);
  h.queued = sm.queued.load(std::memory_order_relaxed);
  h.max_seqs = max_seqs_;
  h.max_seq_len = eng_.max_seq_len();
  h.dspark_k = effective_k_for_batch(1);
  h.dspark_ready = eng_.dspark_ready();
  h.graph_enabled = eng_.graph_enabled();
  h.engram_ready = eng_.engram_ready();
  h.engram_lru_hits = eng_.engram_lru_hits();
  h.engram_lru_misses = eng_.engram_lru_misses();
  h.moe_streaming = eng_.moe_streaming();
  if (const auto* ec = eng_.expert_cache()) {
    const auto st = ec->stats();
    h.expert_cache_hits = st.demand_hits;
    h.expert_cache_misses = st.demand_misses;
    h.expert_cache_blocked_ms = st.blocked_ms;
  }
  {
    auto& tel = CrystalDraftTelemetry::get();
    h.engram_draft_prefetches = tel.engram_draft_prefetches.load(std::memory_order_relaxed);
    h.crystal_draft_calls = tel.crystal_draft_calls.load(std::memory_order_relaxed);
    const uint64_t us_tot = tel.crystal_draft_us_total.load(std::memory_order_relaxed);
    h.crystal_draft_mean_us = h.crystal_draft_calls ? (static_cast<double>(us_tot) / static_cast<double>(h.crystal_draft_calls)) : 0.0;
    h.crystal_mode_b1_extensions = tel.mode_b1_extensions.load(std::memory_order_relaxed);
    h.crystal_mode_b2_grafts = tel.mode_b2_grafts.load(std::memory_order_relaxed);
    h.crystal_mode_b2_nodes_added = tel.mode_b2_nodes_added.load(std::memory_order_relaxed);
    h.crystal_draft_ready = global_crystal_drafter().ready();
  }
  h.vision_ready = eng_.vision_ready();
  h.vision_resident = eng_.vision_resident();
  h.prefix_cache_mib = prefix_cache_mib_;
  if (prefix_cache_ && prefix_cache_->enabled()) {
    size_t win_bytes = 0;
    win_bytes = windows_.used_bytes();
    h.prefix_cache_used_bytes = prefix_cache_->used_bytes() + win_bytes;
    h.prefix_cache_pages = prefix_cache_->unique_sealed_pages();
    if (!kv_cache_dir_.empty() && prefix_cache_->disk_max_bytes() > 0) {
      const PrefixCacheStats ps = prefix_cache_->stats();
      h.kv_cache_dir = kv_cache_dir_;
      h.kv_cache_max_bytes = prefix_cache_->disk_max_bytes();
      h.kv_cache_used_bytes = ps.disk_used_bytes;
      h.kv_cache_entries = ps.disk_entries;
      h.kv_cache_disk_hits = ps.disk_restore_hits;
      h.kv_cache_disk_saves = ps.disk_saves;
    }
  }
  return h;
}

namespace {

struct alignas(8) DiskWinBoundaryHeader {
  uint32_t magic = 0x31575344u;  // "DSW1"
  int32_t  num_layers = 0;
  uint64_t data_bytes = 0;
};
static_assert(sizeof(DiskWinBoundaryHeader) == 16, "DiskWinBoundaryHeader must be 16 B");

struct alignas(8) DiskWinBoundaryHeaderV2 {
  uint32_t magic = 0x32575344u;  // "DSW2" (includes DSpark 3-layer SWA KV ring <= 384 KiB)
  int32_t  num_layers = 0;
  uint64_t data_bytes = 0;
  int32_t  dspark_layers = 0;
  uint32_t reserved = 0;
  uint64_t dspark_bytes = 0;
};
static_assert(sizeof(DiskWinBoundaryHeaderV2) == 32, "DiskWinBoundaryHeaderV2 must be 32 B");

void serialize_win_boundary(const WinKvSnapshot& ws, std::vector<uint8_t>& out) {
  if (ws.dspark_layers > 0 && !ws.dspark_data.empty()) {
    DiskWinBoundaryHeaderV2 hdr;
    hdr.num_layers = ws.num_layers;
    hdr.data_bytes = static_cast<uint64_t>(ws.data.size());
    hdr.dspark_layers = ws.dspark_layers;
    hdr.dspark_bytes = static_cast<uint64_t>(ws.dspark_data.size());
    out.resize(sizeof(DiskWinBoundaryHeaderV2) + ws.data.size() + ws.dspark_data.size());
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    if (!ws.data.empty()) {
      std::memcpy(out.data() + sizeof(hdr), ws.data.data(), ws.data.size());
    }
    std::memcpy(out.data() + sizeof(hdr) + ws.data.size(), ws.dspark_data.data(), ws.dspark_data.size());
    return;
  }
  DiskWinBoundaryHeader hdr;
  hdr.num_layers = ws.num_layers;
  hdr.data_bytes = static_cast<uint64_t>(ws.data.size());
  out.resize(sizeof(DiskWinBoundaryHeader) + ws.data.size());
  std::memcpy(out.data(), &hdr, sizeof(hdr));
  if (!ws.data.empty()) {
    std::memcpy(out.data() + sizeof(hdr), ws.data.data(), ws.data.size());
  }
}

bool deserialize_win_boundary(const std::vector<uint8_t>& buf, WinKvSnapshot& out) {
  if (buf.size() < sizeof(DiskWinBoundaryHeader)) return false;
  uint32_t magic = 0;
  std::memcpy(&magic, buf.data(), sizeof(magic));
  if (magic == 0x32575344u) {
    if (buf.size() < sizeof(DiskWinBoundaryHeaderV2)) return false;
    DiskWinBoundaryHeaderV2 hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    if (hdr.num_layers <= 0 || hdr.num_layers > Config::NUM_LAYERS ||
        hdr.dspark_layers < 0 || hdr.dspark_layers > Config::NUM_DRAFT_LAYERS) {
      return false;
    }
    if (buf.size() != sizeof(DiskWinBoundaryHeaderV2) + static_cast<size_t>(hdr.data_bytes) +
                          static_cast<size_t>(hdr.dspark_bytes)) {
      return false;
    }
    out.num_layers = hdr.num_layers;
    out.data.resize(static_cast<size_t>(hdr.data_bytes));
    if (hdr.data_bytes > 0) {
      std::memcpy(out.data.data(), buf.data() + sizeof(hdr), static_cast<size_t>(hdr.data_bytes));
    }
    out.dspark_layers = hdr.dspark_layers;
    out.dspark_data.resize(static_cast<size_t>(hdr.dspark_bytes));
    if (hdr.dspark_bytes > 0) {
      std::memcpy(out.dspark_data.data(),
                  buf.data() + sizeof(hdr) + static_cast<size_t>(hdr.data_bytes),
                  static_cast<size_t>(hdr.dspark_bytes));
    }
    return true;
  }
  DiskWinBoundaryHeader hdr{};
  std::memcpy(&hdr, buf.data(), sizeof(hdr));
  if (hdr.magic != 0x31575344u || hdr.num_layers <= 0 || hdr.num_layers > Config::NUM_LAYERS) {
    return false;
  }
  if (buf.size() != sizeof(DiskWinBoundaryHeader) + static_cast<size_t>(hdr.data_bytes)) {
    return false;
  }
  out.num_layers = hdr.num_layers;
  out.data.resize(static_cast<size_t>(hdr.data_bytes));
  if (hdr.data_bytes > 0) {
    std::memcpy(out.data.data(), buf.data() + sizeof(hdr), static_cast<size_t>(hdr.data_bytes));
  }
  out.dspark_layers = 0;
  out.dspark_data.clear();
  return true;
}

// Extra tokens worth processing to use a saved window instead of rebuilding one.
constexpr int kReplayMargin = 256;
// RAM for the sliding windows of recent chats: 2.5 to 5.4 MiB each, up to two per chat.
constexpr size_t kWindowPoolBytes = 128ULL * 1024ULL * 1024ULL;

uint64_t compute_kv_disk_model_fingerprint(const Dsv41Engine& eng) {
  uint64_t h = 0x4453563431573131ULL;
  auto mix_u64 = [&](uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
  };
  std::string mdir = eng.options().model_dir;
  while (mdir.size() > 1 && mdir.back() == '/') mdir.pop_back();
  const std::string base = std::filesystem::path(mdir).filename().string();
  uint64_t fnv = 14695981039346656037ULL;
  for (unsigned char c : base) {
    fnv ^= c;
    fnv *= 1099511628211ULL;
  }
  mix_u64(fnv);
  mix_u64(static_cast<uint64_t>(eng.weights().loaded_layers()));
  mix_u64(static_cast<uint64_t>(Config::HIDDEN_SIZE));
  mix_u64(static_cast<uint64_t>(Config::VOCAB_SIZE));
  mix_u64(static_cast<uint64_t>(Config::SLIDING_WINDOW));
  return h;
}

}  // namespace

void Dsv41Scheduler::configure_prefix_cache(size_t max_mib) {
  prefix_cache_mib_ = max_mib;
  kv_cache_dir_.clear();
  windows_.configure(0, {});
  if (max_mib == 0) {
    prefix_cache_.reset();
    return;
  }
  const size_t total_bytes = max_mib * 1024ULL * 1024ULL;
  const size_t win_bytes = std::min<size_t>((total_bytes * 15ULL) / 100ULL, kWindowPoolBytes);
  const size_t page_bytes = (total_bytes > win_bytes) ? (total_bytes - win_bytes) : total_bytes;
  int idle_s = 300;
  if (const char* e = std::getenv("DSV41_KV_WINDOW_IDLE_S"); e && *e) idle_s = std::max(0, std::atoi(e));
  windows_.configure(win_bytes, std::chrono::seconds(idle_s));
  windows_.set_writer([this](const WindowKey& key, const WinKvSnapshot& snap) {
    if (prefix_cache_->disk_max_bytes() == 0) return false;
    std::vector<uint8_t> raw;
    serialize_win_boundary(snap, raw);
    return prefix_cache_->save_window_to_disk(key.prefix_len, key.digest, raw.data(), raw.size());
  });
  prefix_cache_ = std::make_unique<Dsv41PrefixCache>(page_bytes, compute_kv_disk_model_fingerprint(eng_));
  std::printf("[PREFIX_CACHE] Enabled: total=%zu MiB (kv_pages=%.1f MiB / %zu pages = %.2fM tok, windows=%.1f MiB)\n",
              max_mib,
              static_cast<double>(page_bytes) / (1024.0 * 1024.0),
              prefix_cache_->max_pages(),
              static_cast<double>(prefix_cache_->max_pages() * kPrefixBlockSize) / 1e6,
              static_cast<double>(win_bytes) / (1024.0 * 1024.0));
}

bool Dsv41Scheduler::configure_kv_disk_cache(const std::string& dir, size_t max_gb) {
  if (!prefix_cache_ || !prefix_cache_->enabled()) {
    std::fprintf(stderr, "[PREFIX_CACHE] Cannot enable NVMe Tier-2 without RAM prefix cache (--prefix-cache-mib > 0).\n");
    return false;
  }
  if (dir.empty() || max_gb == 0) {
    kv_cache_dir_.clear();
    return prefix_cache_->configure_disk_tier("", 0, 0);
  }
  const size_t max_bytes = max_gb * 1024ULL * 1024ULL * 1024ULL;
  const uint64_t fp = compute_kv_disk_model_fingerprint(eng_);
  if (!prefix_cache_->configure_disk_tier(dir, max_bytes, fp)) {
    kv_cache_dir_.clear();
    return false;
  }
  kv_cache_dir_ = dir;
  std::printf("[PREFIX_CACHE] NVMe Tier-2 enabled: dir=%s cap=%zu GiB entries=%zu used=%.2f MiB fp=0x%016llx\n",
              dir.c_str(), max_gb, prefix_cache_->disk_num_entries(),
              static_cast<double>(prefix_cache_->disk_used_bytes()) / (1024.0 * 1024.0),
              static_cast<unsigned long long>(fp));
  return true;
}

inline uint64_t splitmix64_step(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

// Fast 128-bit content digest over PreparedVisionPatches (dimensions + token_types + BF16 pixels).
inline std::pair<uint64_t, uint64_t> hash_vision_patches_128(const PreparedVisionPatches& p) noexcept {
  uint64_t h0 = 0x243F6A8885A308D3ULL;
  uint64_t h1 = 0x13198A2E03707344ULL;
  auto mix_u64 = [&](uint64_t v) noexcept {
    h0 = splitmix64_step(h0 ^ v);
    h1 = splitmix64_step(h1 ^ (v * 0x9E3779B97F4A7C15ULL + h0));
  };
  mix_u64((static_cast<uint64_t>(static_cast<uint32_t>(p.n_vit_h)) << 32) |
          static_cast<uint32_t>(p.n_vit_w));
  mix_u64((static_cast<uint64_t>(static_cast<uint32_t>(p.n_llm_h)) << 32) |
          static_cast<uint32_t>(p.n_llm_w));
  mix_u64(static_cast<uint64_t>(p.token_types.size()));
  mix_u64(static_cast<uint64_t>(p.patches_pad.size()));

  const uint8_t* tb = reinterpret_cast<const uint8_t*>(p.token_types.data());
  const size_t tn = p.token_types.size();
  for (size_t i = 0; i + 8 <= tn; i += 8) {
    uint64_t w = 0;
    std::memcpy(&w, tb + i, 8);
    mix_u64(w);
  }
  if (tn & 7u) {
    uint64_t w = 0;
    std::memcpy(&w, tb + (tn & ~size_t(7u)), tn & 7u);
    mix_u64(w ^ 0xA5A5A5A5A5A5A5A5ULL);
  }

  const uint8_t* pb = reinterpret_cast<const uint8_t*>(p.patches_pad.data());
  const size_t pn = p.patches_pad.size() * sizeof(uint16_t);
  for (size_t i = 0; i + 8 <= pn; i += 8) {
    uint64_t w = 0;
    std::memcpy(&w, pb + i, 8);
    mix_u64(w);
  }
  if (pn & 7u) {
    uint64_t w = 0;
    std::memcpy(&w, pb + (pn & ~size_t(7u)), pn & 7u);
    mix_u64(w ^ 0x5A5A5A5A5A5A5A5AULL);
  }
  return {h0, h1};
}

// Strictly negative synthetic cache token ID (bit 31 = 1) so it never collides with vocab [0..129279].
inline int32_t vision_cache_token_id(uint64_t h0, uint64_t h1, size_t offset_in_img) noexcept {
  const uint64_t m = splitmix64_step(h0 ^ (static_cast<uint64_t>(offset_in_img) * 0x9E3779B97F4A7C15ULL)) ^
                     splitmix64_step(h1 + static_cast<uint64_t>(offset_in_img));
  return static_cast<int32_t>(0x80000000u | static_cast<uint32_t>(m & 0x7FFFFFFFu));
}

// Loads as much of the prompt as possible from the cache and returns the position prefill continues from. Pages come from
// RAM, then disk. The sliding window comes from a saved state, or is rebuilt by replaying the last cached tokens.
int Dsv41Scheduler::lookup_and_restore_prefix(const std::shared_ptr<Job>& job, bool& out_has_full_win40) {
  constexpr int kBlock = static_cast<int>(kPrefixBlockSize);
  out_has_full_win40 = false;
  if (!prefix_cache_ || !prefix_cache_->enabled()) return 0;
  const auto& ids = job->cache_prompt_ids.empty() ? job->req.prompt_ids : job->cache_prompt_ids;
  if (ids.size() != job->req.prompt_ids.size()) return 0;
  const int T = static_cast<int>(ids.size());
  if (T < kBlock + 1) return 0;
  const auto t0 = std::chrono::steady_clock::now();
  const int tail = eng_.prefill_tail_len();
  // Tokens that must follow a saved window: all layers saved -> any number, only L00..L19 -> a full decoder tail.
  auto usable = [&](const WinKvSnapshot& ws, int len) {
    if (ws.num_layers < 20) return false;
    if (ws.num_layers < Config::NUM_LAYERS) return T - len >= tail;
    const bool has_draft_kv = !eng_.dspark_ready() || (ws.dspark_layers == eng_.dspark_active_layers() && !ws.dspark_data.empty());
    return T - len >= (has_draft_kv ? 1 : Config::SLIDING_WINDOW);
  };

  std::vector<KvPageHandle> pages;
  prefix_cache_->lookup_longest_handles(ids, T - 1, &pages, /*check_disk=*/false);
  const int ram_blocks = static_cast<int>(pages.size());
  const std::vector<BlockHash> hashes = prefix_cache_->block_hashes(ids, (T - 1) / kBlock);
  const bool disk = prefix_cache_->disk_max_bytes() > 0;
  // A damaged file is dropped when it is read, so look again with what is left.
  for (int attempt = 0; attempt < 4; ++attempt) {
    const int cached = std::max(ram_blocks * kBlock, disk ? prefix_cache_->lookup_disk_pages(ids, T - 1) : 0);
    const int replay_at = std::min(cached - Dsv41Engine::kReplayTokens, T - tail) / kBlock * kBlock;
    WinKvSnapshot window;
    int window_at = 0;
    bool window_from_disk = false;
    // The pages may be on disk only while the window is still in RAM.
    for (int b = cached / kBlock; b > 0 && window_at == 0; --b) {
      const WinKvSnapshot* ws = windows_.get(WindowKey{b * kBlock, hashes[static_cast<size_t>(b - 1)]});
      if (ws && usable(*ws, b * kBlock)) {
        window = *ws;
        window_at = b * kBlock;
      }
    }
    if (disk) {
      for (const int len : prefix_cache_->lookup_disk_candidates(ids, T - 1)) {
        if (len <= window_at || len + kReplayMargin < replay_at) break;
        std::vector<uint8_t> raw;
        WinKvSnapshot ws;
        if (prefix_cache_->restore_pages_from_disk(ids, len, {}, &raw, len / kBlock) && deserialize_win_boundary(raw, ws) && usable(ws, len)) {
          window = std::move(ws);
          window_at = len;
          window_from_disk = true;
        }
      }
    }
    // A saved window gives the exact result, so prefer it unless replaying skips clearly more work.
    const bool use_window = window_at > 0 && window_at + kReplayMargin >= replay_at;
    const int resume_at = use_window ? window_at : replay_at;
    if (resume_at < kBlock) return 0;
    const int blocks = (use_window ? window_at : cached) / kBlock;

    std::vector<KvPageHandle> use(pages.begin(), pages.begin() + std::min(blocks, ram_blocks));
    const int from_ram = static_cast<int>(use.size());
    std::vector<std::unique_ptr<KvPage128>> spare;  // when RAM has no free page left
    std::vector<const KvPage128*> src;
    for (const auto& p : use) src.push_back(p.page());
    std::vector<KvPage128*> dst;
    for (int b = from_ram; b < blocks; ++b) {
      KvPageHandle p = spare.empty() ? prefix_cache_->allocate_page() : KvPageHandle();
      if (p.valid()) {
        dst.push_back(p.mutable_page());
        use.push_back(std::move(p));
      } else {
        spare.push_back(std::make_unique<KvPage128>());
        dst.push_back(spare.back().get());
      }
      src.push_back(dst.back());
    }
    if (!dst.empty() && !prefix_cache_->restore_pages_from_disk(ids, blocks * kBlock, dst, nullptr, from_ram)) continue;

    eng_.import_kv_pages(job->slot, src, job->req.prompt_ids.data(), blocks * kBlock, use_window ? &window : nullptr, resume_at);
    out_has_full_win40 = use_window && window.num_layers >= Config::NUM_LAYERS;
    if (!dst.empty()) prefix_cache_->insert_pages(ids, static_cast<int>(use.size()) * kBlock, use);
    if (use_window && window_from_disk) windows_.put_saved(WindowKey{window_at, hashes[static_cast<size_t>(window_at / kBlock - 1)]}, std::move(window));
    static const bool log_pc_all = []() { const char* e = std::getenv("DSV41_SPEC_STATS"); return e && *e && std::atoi(e) != 0; }();
    if (!dst.empty() || !use_window || log_pc_all) {
      std::fprintf(stderr, "[PREFIX_CACHE] Resume at %d of %d tokens (%d cached, %d pages from disk, %s) in %.1f ms\n", resume_at, T,
                   cached, static_cast<int>(dst.size()), use_window ? "saved window" : "window rebuilt",
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return resume_at;
  }
  return 0;
}

void Dsv41Scheduler::commit_prefix_pages(const std::shared_ptr<Job>& job,
                                         const WinKvSnapshot* enc_win20, int enc_pos,
                                         const WinKvSnapshot* end_win, int end_pos) {
  if (!prefix_cache_ || !prefix_cache_->enabled() || !job || job->slot < 0) return;
  const int kv_len = std::min<int>(eng_.slot_pos(job->slot), static_cast<int>(job->all_tokens.size()));
  const int total_blks = kv_len / static_cast<int>(kPrefixBlockSize);
  if (total_blks <= 0) return;

  // Match existing RAM chain first (O(1) per block, zero re-export for already-cached pages).
  std::vector<KvPageHandle> handles;
  if (job->all_tokens.size() > kPrefixBlockSize) {
    prefix_cache_->lookup_longest_handles(
        job->all_tokens, total_blks * static_cast<int>(kPrefixBlockSize), &handles, false);
  }
  const int matched_blks = std::min<int>(static_cast<int>(handles.size()), total_blks);
  handles.resize(static_cast<size_t>(matched_blks));

  uint32_t parent = (matched_blks > 0) ? handles.back().id() : static_cast<uint32_t>(kNilPageId);
  handles.reserve(static_cast<size_t>(total_blks));

  for (int b = matched_blks; b < total_blks; ++b) {
    KvPageHandle h = prefix_cache_->allocate_page();
    if (!h.valid()) break;
    eng_.export_kv_page(job->slot, b, h.mutable_page());
    h = prefix_cache_->seal_and_insert_page(
        std::move(h),
        job->all_tokens.data() + static_cast<size_t>(b) * kPrefixBlockSize,
        b, parent);
    if (!h.valid()) break;
    parent = h.id();
    handles.push_back(std::move(h));
  }

  // New pages go to disk now, the sliding windows later (window_pool.hpp).
  if (handles.empty()) return;
  if (prefix_cache_->disk_max_bytes() > 0) {
    std::vector<const KvPage128*> pages;
    for (const auto& h : handles) pages.push_back(h.page());
    prefix_cache_->save_pages_to_disk(job->all_tokens, static_cast<int>(pages.size() * kPrefixBlockSize), pages);
  }
  if (job->turn == 0) job->turn = next_turn_++;
  std::vector<BlockHash> hashes;
  auto keep_window = [&](const WinKvSnapshot* ws, int pos) {
    if (!ws || ws->num_layers <= 0 || pos <= 0 || pos % static_cast<int>(kPrefixBlockSize) != 0) return;
    const size_t blocks = static_cast<size_t>(pos) / kPrefixBlockSize;
    if (blocks > handles.size()) return;
    if (hashes.empty()) hashes = prefix_cache_->block_hashes(job->all_tokens, static_cast<int>(handles.size()));
    windows_.put_new(WindowKey{pos, hashes[blocks - 1]}, WinKvSnapshot(*ws), job->turn, hashes);
  };
  keep_window(enc_win20, enc_pos);
  keep_window(end_win, end_pos);
  windows_.write_idle();
}

void Dsv41Scheduler::maybe_snapshot_decode_win(const std::shared_ptr<Job>& job) {
  if (!prefix_cache_ || !prefix_cache_->enabled() || !job || job->slot < 0) return;
  const int sp = eng_.slot_pos(job->slot);
  if (sp >= static_cast<int>(kPrefixBlockSize) &&
      (sp % static_cast<int>(kPrefixBlockSize)) == 0 &&
      sp > job->last_dec_win_pos &&
      sp <= static_cast<int>(job->all_tokens.size())) {
    eng_.capture_win_kv(job->slot, Config::NUM_LAYERS, job->last_dec_win40);
    job->last_dec_win_pos = sp;
  }
}

GenerationStats Dsv41Scheduler::generate(const GenerationRequest& req, const TokenEmitFn& emit) {
  struct AsyncEmitState {
    std::vector<int32_t> pending;
    std::atomic<bool> aborted{false};
  };

  note_request();
  auto job = std::make_shared<Job>();
  auto emit_state = std::make_shared<AsyncEmitState>();
  emit_state->pending.reserve(64);
  job->req = req;
  job->emit = [job_raw = job.get(), emit_state](int32_t tok) -> bool {
    if (emit_state->aborted.load(std::memory_order_acquire)) return false;
    if (job_raw->req.cancelled && job_raw->req.cancelled->load(std::memory_order_acquire)) {
      emit_state->aborted.store(true, std::memory_order_release);
      return false;
    }
    {
      std::lock_guard<std::mutex> lk(job_raw->mu);
      emit_state->pending.push_back(tok);
    }
    job_raw->cv.notify_one();
    return true;
  };
  job->stats.prompt_tokens = static_cast<int>(req.prompt_ids.size());
  {
    const size_t pn = req.prompt_ids.size();
    const size_t st = (pn > 8) ? (pn - 8) : 0;
    for (size_t i = st; i < pn; ++i) job->push_recent(req.prompt_ids[i]);
  }
  job->sp.temperature = req.temperature;
  job->sp.top_p = req.top_p;
  job->sp.top_k = req.top_k;
  job->sp.seed = req.seed;

  // Fix seed==0 collision via explicit has_seed bool
  const uint64_t eff_seed = req.has_seed ? req.seed : fresh_random_seed();
  job->rng = htr::SamplerRng(eff_seed);
  job->dice_lo = static_cast<uint32_t>(eff_seed & 0xFFFFFFFFULL);
  job->dice_hi = static_cast<uint32_t>(eff_seed >> 32);
  job->branch_id = next_branch_id_.fetch_add(1u, std::memory_order_relaxed);

  // Copy extended sampling fields when present in SamplerParams.
  if constexpr (HasSamplerPenalties<htr::SamplingParams>) {
    job->sp.min_p = req.min_p;
    job->sp.repetition_penalty = req.repetition_penalty;
    job->sp.frequency_penalty = req.frequency_penalty;
    job->sp.presence_penalty = req.presence_penalty;
    job->sp.disable_tool_calls = (req.tool_choice == 1);  // None => mask <|DSML|> (128825)
    job->sp.logit_bias = req.logit_bias;
  }
  job->has_penalties = (std::fabs(req.repetition_penalty - 1.0f) > 1e-6f) ||
                       (std::fabs(req.frequency_penalty) > 1e-6f) ||
                       (std::fabs(req.presence_penalty) > 1e-6f) ||
                       !req.logit_bias.empty() || (req.tool_choice == 1) ||
                       (req.min_tokens > 0) || req.ignore_eos;

  // Tool choice prefix forcing (2=Required, 3=Named)
  if (req.tool_choice == 2) {
    job->forced_tool_prefix_ids = {
        DsmlTagDispatchFSM::kTokLt,
        DsmlTagDispatchFSM::kTokDsml,
        DsmlTagDispatchFSM::kTokCalls,
        DsmlTagDispatchFSM::kTokGtNl,
        DsmlTagDispatchFSM::kTokLt,
        DsmlTagDispatchFSM::kTokDsml,
        DsmlTagDispatchFSM::kTokInvoke,
        DsmlTagDispatchFSM::kTokName,
        DsmlTagDispatchFSM::kTokEqQuote,
    };
    job->need_tool_prefix_force = true;
  } else if (req.tool_choice == 3 && !req.forced_tool_name.empty()) {
    job->forced_tool_prefix_ids = {
        DsmlTagDispatchFSM::kTokLt,
        DsmlTagDispatchFSM::kTokDsml,
        DsmlTagDispatchFSM::kTokCalls,
        DsmlTagDispatchFSM::kTokGtNl,
        DsmlTagDispatchFSM::kTokLt,
        DsmlTagDispatchFSM::kTokDsml,
        DsmlTagDispatchFSM::kTokInvoke,
        DsmlTagDispatchFSM::kTokName,
        DsmlTagDispatchFSM::kTokEqQuote,
    };
    auto name_ids = tok_.encode(req.forced_tool_name, false);
    job->forced_tool_prefix_ids.insert(job->forced_tool_prefix_ids.end(),
                                       name_ids.begin(), name_ids.end());
    job->forced_tool_prefix_ids.push_back(DsmlTagDispatchFSM::kTokQuoteGtNl);
    job->need_tool_prefix_force = true;
  }
  if (req.tool_choice != 1) {
    job->dsml_fsm = std::make_unique<DsmlTagDispatchFSM>();
  }

  for (const auto& s : req.stop_strings) {
    if (s.size() > job->max_stop_len) job->max_stop_len = s.size();
  }

  {
    auto& sm = htr::ServeMetrics::get();
    sm.requests_total.fetch_add(1, std::memory_order_relaxed);
    sm.queued.fetch_add(1, std::memory_order_relaxed);
    register_live_job(job);
    std::lock_guard<std::mutex> lk(q_mu_);
    pending_.push_back(job);
  }
  q_cv_.notify_one();

  std::vector<int32_t> local_toks;
  local_toks.reserve(64);
  while (true) {
    bool done_now = false;
    {
      std::unique_lock<std::mutex> lk(job->mu);
      job->cv.wait(lk, [&]() { return !emit_state->pending.empty() || job->done; });
      local_toks.clear();
      local_toks.swap(emit_state->pending);
      done_now = job->done;
    }
    if (!emit_state->aborted.load(std::memory_order_relaxed)) {
      for (int32_t tok : local_toks) {
        if (!emit(tok)) {
          emit_state->aborted.store(true, std::memory_order_release);
          break;
        }
      }
    }
    if (done_now) break;
  }
  note_request();  // the next message of this chat usually follows soon
  return job->stats;
}

bool Dsv41Scheduler::is_cancelled(const std::shared_ptr<Job>& job) const {
  return job->req.cancelled && job->req.cancelled->load(std::memory_order_acquire);
}

void Dsv41Scheduler::finish_job(const std::shared_ptr<Job>& job, const char* reason) {
  if (prefix_cache_ && prefix_cache_->enabled() && job && job->slot >= 0 &&
      eng_.slot_pos(job->slot) >= static_cast<int>(kPrefixBlockSize) &&
      job->all_tokens.size() >= kPrefixBlockSize) {
    maybe_snapshot_decode_win(job);
    commit_prefix_pages(job, nullptr, -1,
                        (job->last_dec_win_pos > 0 ? &job->last_dec_win40 : nullptr),
                        job->last_dec_win_pos);
  }
  if (std::string(reason) != "stop" && std::string(reason) != "abort") {
    flush_holdback(job);
  }
  auto t_end = std::chrono::steady_clock::now();
  if (job->t_decode_start.time_since_epoch().count() != 0) {
    job->stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - job->t_decode_start).count();
  }
  job->stats.reasoning_tokens = job->think_used;
  job->stats.finish_reason = reason;
  {
    auto& sm = htr::ServeMetrics::get();
    sm.active.fetch_sub(1, std::memory_order_relaxed);
    const std::string r(reason);
    if (r == "stop") {
      sm.requests_finished_stop.fetch_add(1, std::memory_order_relaxed);
    } else if (r == "length") {
      sm.requests_finished_length.fetch_add(1, std::memory_order_relaxed);
    } else {
      sm.requests_finished_abort.fetch_add(1, std::memory_order_relaxed);
      const int cr = job->req.cancel_reason ? job->req.cancel_reason->load(std::memory_order_acquire) : 0;
      if (cr == 2) sm.requests_cancelled_explicit.fetch_add(1, std::memory_order_relaxed);
      else if (cr == 3) sm.requests_cancelled_timeout.fetch_add(1, std::memory_order_relaxed);
      else if (cr == 1 || is_cancelled(job)) sm.requests_cancelled_disconnect.fetch_add(1, std::memory_order_relaxed);
    }
  }
  unregister_live_job(job);
  {
    std::lock_guard<std::mutex> lk(job->mu);
    job->done = true;
  }
  job->cv.notify_one();
}

bool Dsv41Scheduler::is_stop_id(const std::shared_ptr<Job>& job, int32_t tok) const {
  if (job->req.ignore_eos) return false;
  if (job->stats.completion_tokens < job->req.min_tokens) return false;
  if (tok == Config::EOS_TOKEN_ID || tok_.is_stop_token(tok)) return true;
  for (int32_t s : job->req.stop_token_ids) {
    if (tok == s) return true;
  }
  return false;
}

void Dsv41Scheduler::flush_holdback(const std::shared_ptr<Job>& job) {
  if (job->holdback_toks.empty()) return;
  for (int32_t ht : job->holdback_toks) {
    if (!job->emit(ht)) break;
    ++job->stats.completion_tokens;
  }
  job->holdback_toks.clear();
  job->holdback_text.clear();
}

void Dsv41Scheduler::note_penalty_token(const std::shared_ptr<Job>& job, int32_t tok) {
  if (!job->has_penalties) return;
  for (auto& kv : job->penalty_counts) {
    if (kv.first == tok) {
      ++kv.second;
      return;
    }
  }
  job->penalty_counts.emplace_back(tok, 1);
}

void Dsv41Scheduler::apply_job_logit_modifiers(const std::shared_ptr<Job>& job, float* logits, int V) const {
  if (!logits || V <= 0) return;
  // Tool choice = None: hard mask <|DSML|> token 128825
  if (job->req.tool_choice == 1 && DsmlTagDispatchFSM::kTokDsml < V) {
    logits[DsmlTagDispatchFSM::kTokDsml] = -std::numeric_limits<float>::infinity();
  }
  // Suppress parallel tool calls once 1 invoke has already closed
  if (!job->req.parallel_tool_calls && job->dsml_invoke_count >= 1 &&
      DsmlTagDispatchFSM::kTokInvoke < V) {
    logits[DsmlTagDispatchFSM::kTokInvoke] = -std::numeric_limits<float>::infinity();
  }
  // Honor min_tokens / ignore_eos by masking EOS/stop tokens
  if (job->req.ignore_eos || job->stats.completion_tokens < job->req.min_tokens) {
    if (Config::EOS_TOKEN_ID < V) {
      logits[Config::EOS_TOKEN_ID] = -std::numeric_limits<float>::infinity();
    }
    for (int32_t s : job->req.stop_token_ids) {
      if (s >= 0 && s < V) logits[s] = -std::numeric_limits<float>::infinity();
    }
  }
  // Logit bias
  for (const auto& lb : job->req.logit_bias) {
    if (lb.first >= 0 && lb.first < V) logits[lb.first] += lb.second;
  }
  // Repetition / frequency / presence penalties
  const float rep = job->req.repetition_penalty;
  const float freq = job->req.frequency_penalty;
  const float pres = job->req.presence_penalty;
  const bool do_rep = std::fabs(rep - 1.0f) > 1e-6f;
  const bool do_freq = std::fabs(freq) > 1e-6f;
  const bool do_pres = std::fabs(pres) > 1e-6f;
  if (do_rep || do_freq || do_pres) {
    for (const auto& kv : job->penalty_counts) {
      if (kv.first < 0 || kv.first >= V) continue;
      float& z = logits[kv.first];
      if (do_rep) z = (z > 0.0f) ? (z / rep) : (z * rep);
      if (do_freq) z -= freq * static_cast<float>(kv.second);
      if (do_pres) z -= pres;
    }
  }
}

bool Dsv41Scheduler::emit_token(const std::shared_ptr<Job>& job, int32_t tok,
                                const char** deferred_finish_reason) {
  auto end_job = [&](const char* reason) -> bool {
    if (deferred_finish_reason) {
      *deferred_finish_reason = reason;
    } else {
      finish_job(job, reason);
    }
    return false;
  };
  job->push_recent(tok);
  if (is_cancelled(job)) {
    return end_job("abort");
  }
  if (is_stop_id(job, tok)) {
    flush_holdback(job);
    return end_job("stop");
  }

  // Suppress stop_strings BEFORE emitting so matched stop suffix never leaks
  if (job->max_stop_len > 0) {
    const std::string piece = tok_.decode_token_bytes(tok, false);
    const std::string combined = job->holdback_text + piece;
    for (const auto& s : job->req.stop_strings) {
      if (!s.empty() && (job->tail_text + combined).find(s) != std::string::npos) {
        job->holdback_toks.clear();
        job->holdback_text.clear();
        return end_job("stop");
      }
    }
    job->holdback_text = combined;
    job->holdback_toks.push_back(tok);
    // Emit only tokens that cannot be part of a future stop_string prefix match.
    if (job->holdback_text.size() >= job->max_stop_len) {
      for (int32_t ht : job->holdback_toks) {
        if (!job->emit(ht)) {
          return end_job("abort");
        }
        ++job->stats.completion_tokens;
        note_penalty_token(job, ht);
        maybe_note_dspark_tok(eng_, job->slot, ht);
      }
      job->tail_text += job->holdback_text;
      const size_t keep = job->max_stop_len * 2 + 16;
      if (job->tail_text.size() > keep) {
        job->tail_text.erase(0, job->tail_text.size() - keep);
      }
      job->holdback_text.clear();
      job->holdback_toks.clear();
    }
  } else {
    if (!job->emit(tok)) {
      return end_job("abort");
    }
    ++job->stats.completion_tokens;
    note_penalty_token(job, tok);
    maybe_note_dspark_tok(eng_, job->slot, tok);
  }

  if (job->in_think) {
    if (tok == tok_.think_end_id()) {
      job->in_think = false;
    } else {
      ++job->think_used;
      job->stats.reasoning_tokens = job->think_used;
    }
  }
  if (tok == DsmlTagDispatchFSM::kTokInvoke) {
    ++job->dsml_invoke_count;
  }
  if (job->dsml_fsm) {
    job->dsml_fsm->observe(tok);
  }
  if (prefix_cache_ && prefix_cache_->enabled()) {
    job->all_tokens.push_back(tok);
    if (!deferred_finish_reason) {
      maybe_snapshot_decode_win(job);
    }
  }

  {
    auto& sm = htr::ServeMetrics::get();
    const auto now = std::chrono::steady_clock::now();
    sm.output_tokens.fetch_add(1, std::memory_order_relaxed);
    if (job->t_last_emit.time_since_epoch().count() != 0) {
      sm.decode_ns.fetch_add(
          static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(now - job->t_last_emit).count()),
          std::memory_order_relaxed);
    }
    job->t_last_emit = now;
  }

  if (job->stats.completion_tokens >= job->req.max_tokens) {
    return end_job("length");
  }
  return true;
}

int32_t Dsv41Scheduler::sample_one(const std::shared_ptr<Job>& job, float* logits, int V,
                                   htr::SparseProbs& probs, htr::SamplerScratch& scratch,
                                   uint32_t dice_pos) const {
  if (job->has_penalties || !job->req.parallel_tool_calls) {
    apply_job_logit_modifiers(job, logits, V);
  }
  if (!job->is_prob()) return argmax_f32(logits, V);
  (void)htr::compute_filtered_probs_sparse(logits, V, job->sp, probs, scratch);
  if (dice_enabled()) {
    return htr::sample_gumbel_max_sparse(probs, job->dice_lo, job->dice_hi, dice_pos, job->branch_id);
  }
  return htr::sample_from_sparse_probs(probs, job->rng);
}

bool Dsv41Scheduler::maybe_force_close_think(const std::shared_ptr<Job>& job,
                                             std::vector<float>& logits_buf,
                                             htr::SparseProbs& probs,
                                             htr::SamplerScratch& scratch) {
  if (!job->in_think || job->think_limit <= 0 || job->think_used < job->think_limit ||
      job->forced_close_ids.empty()) {
    return true;
  }
  const int f_len = static_cast<int>(job->forced_close_ids.size());
  const int rem_tok = job->req.max_tokens - job->stats.completion_tokens;
  const int rem_ctx = eng_.max_seq_len() - job->cur_pos;
  // Check capacity BEFORE clearing job->in_think = false
  if (rem_tok <= f_len || rem_ctx <= f_len + 1) return true;
  job->in_think = false;

  constexpr int V = Config::VOCAB_SIZE;
  std::vector<int32_t> forced_seq;
  forced_seq.reserve(static_cast<size_t>(f_len + 1));
  forced_seq.push_back(job->next_tok);
  forced_seq.insert(forced_seq.end(), job->forced_close_ids.begin(), job->forced_close_ids.end());

  const int k1 = static_cast<int>(forced_seq.size());
  logits_buf.resize(static_cast<size_t>(k1) * V);
  eng_.verify_slot(job->slot, forced_seq.data(), k1, logits_buf.data());

  int32_t post_tok = sample_one(job, logits_buf.data() + static_cast<size_t>(k1 - 1) * V,
                                V, probs, scratch, static_cast<uint32_t>(job->cur_pos + k1));

  for (int32_t ft : job->forced_close_ids) {
    if (!emit_token(job, ft)) return false;
  }
  if (!emit_token(job, post_tok)) return false;

  job->cur_pos += k1;
  job->next_tok = post_tok;
  if (job->sam) {
    for (int32_t ft : job->forced_close_ids) job->sam->push(ft);
    job->sam->push(post_tok);
  }
  return true;
}

bool Dsv41Scheduler::maybe_force_tool_prefix(const std::shared_ptr<Job>& job,
                                             std::vector<float>& logits_buf,
                                             htr::SparseProbs& probs,
                                             htr::SamplerScratch& scratch) {
  if (!job->need_tool_prefix_force || job->in_think || job->forced_tool_prefix_ids.empty()) {
    return true;
  }
  const int f_len = static_cast<int>(job->forced_tool_prefix_ids.size());
  const int rem_tok = job->req.max_tokens - job->stats.completion_tokens;
  const int rem_ctx = eng_.max_seq_len() - job->cur_pos;
  if (rem_tok <= f_len || rem_ctx <= f_len + 1 || f_len + 1 > 48) {
    job->need_tool_prefix_force = false;
    return true;
  }
  job->need_tool_prefix_force = false;

  constexpr int V = Config::VOCAB_SIZE;
  std::vector<int32_t> forced_seq;
  forced_seq.reserve(static_cast<size_t>(f_len + 1));
  forced_seq.push_back(job->next_tok);
  forced_seq.insert(forced_seq.end(),
                    job->forced_tool_prefix_ids.begin(),
                    job->forced_tool_prefix_ids.end());

  const int k1 = static_cast<int>(forced_seq.size());
  logits_buf.resize(static_cast<size_t>(k1) * V);
  eng_.verify_slot(job->slot, forced_seq.data(), k1, logits_buf.data());

  int32_t post_tok = sample_one(job, logits_buf.data() + static_cast<size_t>(k1 - 1) * V,
                                V, probs, scratch, static_cast<uint32_t>(job->cur_pos + k1));
  for (int32_t ft : job->forced_tool_prefix_ids) {
    if (!emit_token(job, ft)) return false;
  }
  if (!emit_token(job, post_tok)) return false;
  job->cur_pos += k1;
  job->next_tok = post_tok;
  if (job->sam) {
    for (int32_t ft : job->forced_tool_prefix_ids) job->sam->push(ft);
    job->sam->push(post_tok);
  }
  return true;
}

bool Dsv41Scheduler::run_spec_verify(const std::shared_ptr<Job>& job,
                                     const std::vector<int32_t>& drafts,
                                     const std::vector<float>& dconf,
                                     bool used_sam,
                                     bool used_dsml,
                                     std::vector<float>& logits_k1,
                                     htr::SparseProbs& probs,
                                     htr::SamplerScratch& scratch) {
  constexpr int V = Config::VOCAB_SIZE;
  int K_eff = static_cast<int>(drafts.size());
  int K_plus_1 = K_eff + 1;
  if (prefix_cache_ && prefix_cache_->enabled()) {
    const int sp0 = eng_.slot_pos(job->slot);
    constexpr int kBlock = static_cast<int>(kPrefixBlockSize);
    const int next_b = ((sp0 / kBlock) + 1) * kBlock;
    if (sp0 < next_b && sp0 + K_plus_1 > next_b) {
      K_eff = std::max(0, next_b - sp0 - 1);
      K_plus_1 = K_eff + 1;
    }
  }

  int32_t stack_vin[48];
  std::vector<int32_t> heap_vin;
  int32_t* vin = stack_vin;
  if (K_plus_1 > 48) {
    heap_vin.resize(static_cast<size_t>(K_plus_1));
    vin = heap_vin.data();
  }
  vin[0] = job->next_tok;
  for (int i = 0; i < K_eff; ++i) vin[i + 1] = drafts[static_cast<size_t>(i)];

  logits_k1.resize(static_cast<size_t>(K_plus_1) * V);
  eng_.verify_slot(job->slot, vin, K_plus_1, logits_k1.data(), /*defer_dspark_seed=*/true);

  int n_acc = 0;
  bool mismatched = false;

  for (int i = 0; i < K_eff; ++i) {
    float* row = logits_k1.data() + static_cast<size_t>(i) * V;
    if (job->has_penalties || !job->req.parallel_tool_calls) {
      apply_job_logit_modifiers(job, row, V);
    }
    const int32_t d_tok = drafts[static_cast<size_t>(i)];

    int32_t pred = 0;
    bool accept = false;
    if (!job->is_prob()) {
      pred = argmax_f32(row, V);
      accept = (pred == d_tok);
    } else if (dice_enabled()) {
      (void)htr::compute_filtered_probs_sparse(row, V, job->sp, probs, scratch);
      pred = htr::sample_gumbel_max_sparse(
          probs, job->dice_lo, job->dice_hi,
          static_cast<uint32_t>(job->cur_pos + 1 + i), job->branch_id);
      accept = (pred == d_tok);
    } else {
      (void)htr::compute_filtered_probs_sparse(row, V, job->sp, probs, scratch);
      const float p_accept = probs.prob_of(d_tok);
      if (job->rng.next_f32() < p_accept) {
        accept = true;
      } else {
        pred = htr::sample_excluding_sparse_probs(probs, d_tok, job->rng);
      }
    }

    if (accept) {
      ++n_acc;
      const char* def_reason = nullptr;
      if (!emit_token(job, d_tok, &def_reason)) {
        if (def_reason && std::strcmp(def_reason, "abort") != 0) {
          eng_.rollback_slot(job->slot, K_plus_1 - 1 - i);
          maybe_seed_after_verify(eng_, job->slot, i + 1);
          maybe_snapshot_decode_win(job);
          job->cur_pos += (i + 1);
        }
        finish_job(job, def_reason ? def_reason : "abort");
        job->stats.draft_proposed += static_cast<uint64_t>(K_eff);
        job->stats.draft_accepted += static_cast<uint64_t>(n_acc);
        htr::ServeMetrics::get().note_draft(K_eff, n_acc);
        return false;
      }
      if (job->sam) job->sam->push(d_tok);
      if (job->in_think && job->think_limit > 0 && job->think_used >= job->think_limit) {
        eng_.rollback_slot(job->slot, K_plus_1 - 1 - i);
        maybe_seed_after_verify(eng_, job->slot, i + 1);
        maybe_snapshot_decode_win(job);
        job->cur_pos += (i + 1);
        job->next_tok = d_tok;
        mismatched = true;
        break;
      }
    } else {
      eng_.rollback_slot(job->slot, K_plus_1 - 1 - i);
      maybe_seed_after_verify(eng_, job->slot, i + 1);
      maybe_snapshot_decode_win(job);
      mismatched = true;
      if (!emit_token(job, pred)) {
        job->stats.draft_proposed += static_cast<uint64_t>(K_eff);
        job->stats.draft_accepted += static_cast<uint64_t>(n_acc);
        htr::ServeMetrics::get().note_draft(K_eff, n_acc);
        return false;
      }
      if (job->sam) job->sam->push(pred);
      job->cur_pos += (i + 1);
      job->next_tok = pred;
      break;
    }
  }

  if (!mismatched) {
    float* bonus_row = logits_k1.data() + static_cast<size_t>(K_eff) * V;
    const int32_t bonus = sample_one(job, bonus_row, V, probs, scratch,
                                     static_cast<uint32_t>(job->cur_pos + 1 + K_eff));
    maybe_seed_after_verify(eng_, job->slot, K_plus_1);
    maybe_snapshot_decode_win(job);
    if (!emit_token(job, bonus)) {
      job->stats.draft_proposed += static_cast<uint64_t>(K_eff);
      job->stats.draft_accepted += static_cast<uint64_t>(n_acc);
      htr::ServeMetrics::get().note_draft(K_eff, n_acc);
      return false;
    }
    if (job->sam) job->sam->push(bonus);
    job->cur_pos += K_plus_1;
    job->next_tok = bonus;
  }

  (void)dconf;
  (void)used_dsml;
  job->stats.draft_proposed += static_cast<uint64_t>(K_eff);
  job->stats.draft_accepted += static_cast<uint64_t>(n_acc);
  htr::ServeMetrics::get().note_draft(K_eff, n_acc);
  update_deep_sam_state(used_sam, K_eff, n_acc, job->sam_streak, job->sam_cooldown);
  return true;
}

namespace {

int configured_tree_budget() {
  static const int v = []() {
    const char* e = std::getenv("DSV41_TREE_BUDGET");
    if (!e || !*e) return 6;  // Proven WMMA Post-Markov Tree T=6 default (42.93 tok/s Greedy, 38+ tok/s T=1.0)
    int x = std::atoi(e);
    if (x <= 0) return 0;
    return std::clamp(x, 2, 16);
  }();
  return v;
}

float configured_tree_tau() {
  static const float v = []() {
    const char* e = std::getenv("DSV41_DSPARK_TAU");
    if (!e || !*e) return 0.75f;
    float x = std::strtof(e, nullptr);
    return (x > 0.05f && x <= 4.0f) ? x : 0.75f;
  }();
  return v;
}

// Dynamic Tree-Shrink DP (default ON): prunes low-confidence Post-Markov tree branches
// early whenever adding the next candidate node lowers expected tokens / verify_latency_ms
// on Strix Halo's 384-expert MoE latency curve (T in [min_t .. budget], default 2..6).
// Set DSV41_TREE_SHRINK=0 to revert to legacy T=6/T=8 adaptive-expand behavior.
bool tree_shrink_enabled() {
  static const bool v = []() {
    const char* e = std::getenv("DSV41_TREE_SHRINK");
    if (!e || !*e) return true;
    return (std::strcmp(e, "0") != 0 && std::strcmp(e, "false") != 0);
  }();
  return v;
}

int tree_shrink_min_t() {
  static const int v = []() {
    const char* e = std::getenv("DSV41_TREE_MIN_T");
    if (!e || !*e) return 2;
    return std::clamp(std::atoi(e), 2, 16);
  }();
  return v;
}

float tree_shrink_scale() {
  static const float v = []() {
    const char* e = std::getenv("DSV41_TREE_SHRINK_SCALE");
    if (!e || !*e) return 0.65f;
    float x = std::strtof(e, nullptr);
    return (x >= 0.10f && x <= 1.20f) ? x : 0.65f;
  }();
  return v;
}

bool stream_adaptive_tree_enabled() {
  static const bool v = []() {
    const char* e = std::getenv("DSV41_NO_ADAPTIVE_STREAM_TREE");
    return !(e && *e && std::atoi(e) != 0);
  }();
  return v;
}

float stream_miss_ms_cfg() {
  static const float v = []() {
    const char* e = std::getenv("DSV41_STREAM_MISS_MS");
    if (!e || !*e) return 0.85f;
    float x = std::strtof(e, nullptr);
    return (x >= 0.0f && x <= 10.0f) ? x : 0.85f;
  }();
  return v;
}

float stream_shrink_hi_cfg() {
  static const float v = []() {
    const char* e = std::getenv("DSV41_STREAM_SHRINK_HI");
    if (!e || !*e) return 0.62f;
    float x = std::strtof(e, nullptr);
    return (x >= 0.10f && x <= 1.20f) ? x : 0.62f;
  }();
  return v;
}

float stream_shrink_lo_cfg() {
  static const float v = []() {
    const char* e = std::getenv("DSV41_STREAM_SHRINK_LO");
    if (!e || !*e) return 0.32f;
    float x = std::strtof(e, nullptr);
    return (x >= 0.10f && x <= 1.20f) ? x : 0.32f;
  }();
  return v;
}

// Adaptive tree budget (legacy fallback when DSV41_TREE_SHRINK=0): expands T=8 on low-confidence
// depth-0 forks (p0 < DSV41_ADAPTIVE_LOW_P, default 0.55).
// Set DSV41_ADAPTIVE_TREE=0 to disable.
bool adaptive_tree_enabled() {
  static const bool v = []() {
    const char* e = std::getenv("DSV41_ADAPTIVE_TREE");
    if (!e || !*e) return true;
    return (std::strcmp(e, "0") != 0 && std::strcmp(e, "false") != 0);
  }();
  return v;
}

float adaptive_tree_low_p() {
  static const float v = []() {
    const char* e = std::getenv("DSV41_ADAPTIVE_LOW_P");
    if (!e || !*e) return 0.55f;
    float x = std::strtof(e, nullptr);
    return (x > 0.05f && x < 0.99f) ? x : 0.55f;
  }();
  return v;
}

}  // namespace

void log_tree_spec_config() {
  const int bud = configured_tree_budget();
  const bool shrink = tree_shrink_enabled();
  std::fprintf(stderr,
               "[Dsv41Scheduler] spec tree: budget=%d shrink_dp=%s(min_t=%d,scale=%.2f) adaptive_expand=%s\n",
               bud, shrink ? "ON" : "OFF", tree_shrink_min_t(), tree_shrink_scale(),
               (!shrink && adaptive_tree_enabled()) ? "ON" : "OFF");
}

bool Dsv41Scheduler::run_tree_verify(const std::shared_ptr<Job>& job,
                                     int max_depth,
                                     int budget,
                                     std::vector<float>& logits_t,
                                     htr::SparseProbs& probs,
                                     htr::SamplerScratch& scratch) {
  constexpr int V = Config::VOCAB_SIZE;
  auto* ds = eng_.dspark_raw();
  if (!ds) return false;
  const int K = std::min(max_depth, 5);
  int eff_budget = std::clamp(budget, 2, 16);

  CrystalDraftResult crys_res{};
  const bool use_crys_tree = crystal_mode_b1_b2_enabled();
  const bool use_crys_pf = use_crys_tree || crystal_engram_prefetch_only_enabled();
  if (use_crys_pf) {
    crys_res = global_crystal_drafter().draft(job->recent_toks.data(), job->recent_len);
  }
  bool engram_prefetched = false;
  if (engram_draft_prefetch_enabled() && eng_.engram_ready()) {
    if (crys_res.n_mask > 0) {
      eng_.prefetch_engram_drafts(job->slot, job->next_tok, crys_res.tokens.data(), crys_res.n_mask);
      CrystalDraftTelemetry::get().engram_draft_prefetches.fetch_add(1, std::memory_order_relaxed);
      engram_prefetched = true;
    } else if (job->sam) {
      std::vector<int32_t> pf_toks;
      int mlen = 0;
      const int n_pf = job->sam->propose(6, 2, pf_toks, &mlen);
      if (n_pf > 0) {
        eng_.prefetch_engram_drafts(job->slot, job->next_tok, pf_toks.data(), n_pf);
        CrystalDraftTelemetry::get().engram_draft_prefetches.fetch_add(1, std::memory_order_relaxed);
        engram_prefetched = true;
      }
    }
  }

  const bool is_prob = job->is_prob();
  htr::SamplingParams sp_draft = job->sp;
  if (is_prob) {
    sp_draft.temperature = std::max(1e-4f, job->sp.temperature * configured_tree_tau());
  }
  const DraftSampling how{is_prob ? &sp_draft : nullptr, job->dice_lo, job->dice_hi,
                          static_cast<uint32_t>(job->cur_pos + 1), job->branch_id};

  // chain[d] holds the candidates for depth d + 1 when every token before it is the draft model's first choice.
  std::array<DraftTop8, 5> chain;
  if (!ds->draft_tree_chain(eng_.context(), eng_.ops(), eng_.htr_kernels(), eng_.weights(),
                            job->slot, job->next_tok, eng_.slot_pos(job->slot) - 1, K,
                            eng_.rope_freq(0), how, chain.data())) {
    return false;
  }
  if (!engram_prefetched && engram_draft_prefetch_enabled() && eng_.engram_ready()) {
    int32_t chain_toks[5]{};
    int n_ct = 0;
    for (int d = 0; d < K; ++d) {
      chain_toks[n_ct++] = chain[static_cast<size_t>(d)].id[0];
    }
    if (n_ct > 0) {
      eng_.prefetch_engram_drafts(job->slot, job->next_tok, chain_toks, n_ct);
      CrystalDraftTelemetry::get().engram_draft_prefetches.fetch_add(1, std::memory_order_relaxed);
    }
  }

  struct Frontier {
    int node_id;
    int child_depth;
    int32_t token;
    double parent_cum;
    int ptr;
    bool known;  // false: top is not there yet, and parent_cum is the most its candidates can score
    DraftTop8 top;
  };
  std::vector<Frontier> frontier;
  frontier.reserve(16);

  int32_t t_tokens[16]{};
  int32_t t_parents[16]{};
  int32_t t_depths[16]{};
  std::array<bool, 16> on_chain{};
  int T = 1;
  t_tokens[0] = job->next_tok;
  t_parents[0] = -1;
  t_depths[0] = 0;
  on_chain[0] = true;
  frontier.push_back({0, 0, job->next_tok, 0.0, 0, true, chain[0]});

  const bool shrink_on = tree_shrink_enabled();
  const int shrink_min = std::min(eff_budget, tree_shrink_min_t());
  const bool use_stream_adapt = eng_.moe_streaming() && stream_adaptive_tree_enabled();
  const float ema_mpt = use_stream_adapt ? eng_.ema_moe_misses_per_tok() : 0.0f;
  const float stream_miss_ms = use_stream_adapt ? stream_miss_ms_cfg() : 0.0f;
  const float shrink_sc =
      (eng_.moe_streaming() && !std::getenv("DSV41_TREE_SHRINK_SCALE"))
          ? (use_stream_adapt
                 ? streaming_tree_shrink_scale(ema_mpt, stream_shrink_hi_cfg(), stream_shrink_lo_cfg())
                 : 0.28f)
          : tree_shrink_scale();

  if (!shrink_on && adaptive_tree_enabled()) {
    const float p0 = std::exp(chain[0].lp[0]);
    if (p0 >= 0.25f && p0 < adaptive_tree_low_p() && K >= 3) {
      eff_budget = std::min(16, std::max(eff_budget, 8));
    }
  }

  float expected_tokens = 1.0f;  // Guaranteed root bonus token at T=1

  while (T < eff_budget) {
    int best_f = -1;
    double best_sc = -1e30;
    for (int fi = 0; fi < static_cast<int>(frontier.size()); ++fi) {
      const auto& f = frontier[static_cast<size_t>(fi)];
      if (f.ptr >= 8) continue;
      const double sc = f.parent_cum + (f.known ? static_cast<double>(f.top.lp[static_cast<size_t>(f.ptr)]) : 0.0);
      if (sc > best_sc) {
        best_sc = sc;
        best_f = fi;
      }
    }
    if (best_f < 0) break;

    const float cand_raw_p = static_cast<float>(std::exp(std::clamp(best_sc, -30.0, 0.0)));
    const float cand_p_hat = std::clamp(cand_raw_p * shrink_sc, 0.01f, 0.99f);
    if (shrink_on &&
        (use_stream_adapt
             ? streaming_tree_shrink_dp_should_stop(T, shrink_min, expected_tokens, cand_p_hat,
                                                    ema_mpt, stream_miss_ms)
             : tree_shrink_dp_should_stop(T, shrink_min, expected_tokens, cand_p_hat))) {
      break;
    }

    auto& wf = frontier[static_cast<size_t>(best_f)];
    if (!wf.known) {  // a side branch costs its own GPU round trip, so only look when it could be the best
      wf.top = ds->draft_tree_branch(eng_.context(), eng_.weights(), wf.child_depth, wf.token, how);
      wf.known = true;
      continue;
    }
    const int32_t ctok = wf.top.id[static_cast<size_t>(wf.ptr)];
    const int cdep = wf.child_depth;
    const int par_id = wf.node_id;
    const bool first_choice = wf.ptr == 0;
    wf.ptr += 1;

    const int nid = T++;
    t_tokens[nid] = ctok;
    t_parents[nid] = par_id;
    t_depths[nid] = cdep + 1;
    on_chain[static_cast<size_t>(nid)] = on_chain[static_cast<size_t>(par_id)] && first_choice;
    expected_tokens += cand_p_hat;

    if (cdep + 1 < K && T < eff_budget) {
      const bool known = on_chain[static_cast<size_t>(nid)];
      frontier.push_back({nid, cdep + 1, ctok, best_sc, 0, known, known ? chain[static_cast<size_t>(cdep + 1)] : DraftTop8{}});
    }
  }

  if (use_crys_tree && crys_res.n_mask > 0 && T < 16) {
    const int tree_room_d = std::min(10, std::max(K, std::min(10, max_depth + 3)));
    (void)ModeB1B2Graft::graft_into_tree(
        t_tokens, t_parents, t_depths, T, crys_res,
        /*max_T=*/16, /*max_depth=*/tree_room_d, /*min_radius=*/crystal_min_radius_cfg());
  }
  int max_tree_depth = K;
  for (int u = 1; u < T; ++u) {
    if (t_depths[u] > max_tree_depth) max_tree_depth = t_depths[u];
  }

  logits_t.resize(static_cast<size_t>(T) * V);
  eng_.verify_tree_slot(job->slot, t_tokens, t_parents, t_depths, T, logits_t.data());

  int32_t path_nodes[16]{};
  int L = 0;
  int cur = 0;
  int n_acc = 0;
  int32_t final_tok = 0;
  bool alive = true;
  const char* deferred_reason = nullptr;

  for (int step = 0; step <= max_tree_depth; ++step) {
    path_nodes[L++] = cur;
    float* row = logits_t.data() + static_cast<size_t>(cur) * V;
    if (job->has_penalties || !job->req.parallel_tool_calls) {
      apply_job_logit_modifiers(job, row, V);
    }
    int32_t pred = 0;
    if (!is_prob) {
      pred = argmax_f32(row, V);
    } else {
      (void)htr::compute_filtered_probs_sparse(row, V, job->sp, probs, scratch);
      pred = htr::sample_gumbel_max_sparse(
          probs, job->dice_lo, job->dice_hi,
          static_cast<uint32_t>(job->cur_pos + 1 + step), job->branch_id);
    }

    int next_child = -1;
    for (int u = 1; u < T; ++u) {
      if (t_parents[u] == cur && t_tokens[u] == pred) {
        next_child = u;
        break;
      }
    }

    if (next_child >= 0) {
      ++n_acc;
      if (!emit_token(job, pred, &deferred_reason)) {
        alive = false;
        break;
      }
      if (job->sam) job->sam->push(pred);
      if (job->in_think && job->think_limit > 0 && job->think_used >= job->think_limit) {
        final_tok = pred;
        break;
      }
      cur = next_child;
    } else {
      if (!emit_token(job, pred, &deferred_reason)) {
        alive = false;
        break;
      }
      if (job->sam) job->sam->push(pred);
      final_tok = pred;
      break;
    }
  }

  job->stats.draft_proposed += static_cast<uint64_t>(T - 1);
  job->stats.draft_accepted += static_cast<uint64_t>(n_acc);
  htr::ServeMetrics::get().note_draft(T - 1, n_acc);
  update_deep_sam_state(false, T - 1, n_acc, job->sam_streak, job->sam_cooldown);
  static const bool log_spec = []() { const char* e = std::getenv("DSV41_SPEC_STATS"); return e && *e && std::atoi(e) != 0; }();
  if (log_spec) {
    static thread_local uint64_t s_steps = 0, s_T = 0, s_acc = 0;
    s_steps++; s_T += static_cast<uint64_t>(T); s_acc += static_cast<uint64_t>(n_acc + 1);
    if ((s_steps & 31u) == 0u) {
      const auto* ec = eng_.expert_cache();
      const auto ecs = ec ? ec->stats() : HtrExpertCacheStats{};
      std::fprintf(stderr, "[SPEC_STATS] tree_steps=%llu avg_T=%.2f avg_toks=%.2f ema_mpt=%.2f shrink_sc=%.3f poolA_m=%llu poolB_m=%llu\n",
                   (unsigned long long)s_steps, double(s_T)/double(s_steps), double(s_acc)/double(s_steps),
                   eng_.ema_moe_misses_per_tok(), shrink_sc,
                   (unsigned long long)ecs.pool_a_misses, (unsigned long long)ecs.pool_b_misses);
    }
  }

  const bool should_commit =
      alive || (deferred_reason && std::strcmp(deferred_reason, "abort") != 0);
  if (should_commit) {
    const bool want_win = (prefix_cache_ && prefix_cache_->enabled());
    int win_pos = 0;
    WinKvSnapshot win_snap;
    eng_.commit_tree_path(job->slot, t_tokens, path_nodes, L,
                          want_win ? &win_pos : nullptr,
                          want_win ? &win_snap : nullptr);
    if (want_win && win_pos > job->last_dec_win_pos &&
        win_pos <= static_cast<int>(job->all_tokens.size())) {
      job->last_dec_win40 = std::move(win_snap);
      job->last_dec_win_pos = win_pos;
    }
    job->cur_pos += L;
  }
  if (!alive) {
    finish_job(job, deferred_reason ? deferred_reason : "abort");
    return false;
  }

  job->next_tok = final_tok;
  return true;
}

void Dsv41Scheduler::worker_loop() {
  constexpr int V = Config::VOCAB_SIZE;
  std::vector<int> free_slots;
  free_slots.reserve(static_cast<size_t>(max_seqs_));
  for (int i = max_seqs_ - 1; i >= 0; --i) free_slots.push_back(i);

  std::vector<std::shared_ptr<Job>> active;
  std::vector<std::shared_ptr<Job>> pf_jobs;
  std::vector<std::shared_ptr<Job>> dec_jobs;
  std::vector<std::shared_ptr<Job>> w_batch;
  std::vector<std::shared_ptr<Job>> w_still_active;
  active.reserve(static_cast<size_t>(max_seqs_));
  pf_jobs.reserve(static_cast<size_t>(max_seqs_));
  dec_jobs.reserve(static_cast<size_t>(max_seqs_));
  w_batch.reserve(static_cast<size_t>(max_seqs_));
  w_still_active.reserve(static_cast<size_t>(max_seqs_));

  std::vector<float> w_logits;
  std::vector<float> w_logits_batch;
  std::vector<int> w_slots;
  std::vector<int32_t> w_toks;
  std::vector<int32_t> w_argmax_ids;
  std::vector<std::shared_ptr<Job>> w_admit;
  std::vector<int> w_admit_slots;
  std::vector<const int32_t*> w_admit_toks;
  std::vector<int> w_admit_lens;
  w_slots.reserve(static_cast<size_t>(max_seqs_));
  w_toks.reserve(static_cast<size_t>(max_seqs_));
  w_argmax_ids.reserve(static_cast<size_t>(max_seqs_));
  const char* no_gpu_argmax_env = std::getenv("DSV41_NO_GPU_BATCH_ARGMAX");
  const bool gpu_batch_argmax_enabled = !(no_gpu_argmax_env && std::atoi(no_gpu_argmax_env) != 0);
  w_admit.reserve(static_cast<size_t>(max_seqs_));
  w_admit_slots.reserve(static_cast<size_t>(max_seqs_));
  w_admit_toks.reserve(static_cast<size_t>(max_seqs_));
  w_admit_lens.reserve(static_cast<size_t>(max_seqs_));

  std::vector<int32_t> w_drafts;
  std::vector<float> w_dconf;
  w_drafts.reserve(48);
  w_dconf.reserve(48);
  htr::SparseProbs w_probs;
  htr::SamplerScratch w_scratch;
  AdaptiveSpecController spec_ctrl;

  std::unordered_map<const Job*, std::vector<int32_t>> deferred_sam_gen;
  deferred_sam_gen.reserve(static_cast<size_t>(max_seqs_));

  auto ensure_sam = [&](const std::shared_ptr<Job>& job) {
    if (job->sam || !deep_sam_enabled_.load(std::memory_order_relaxed)) return;
    job->sam = std::make_unique<htr::SuffixDraftMatcher>();
    job->sam->push_many(job->req.prompt_ids.data(), job->req.prompt_ids.size());
    if (auto it = deferred_sam_gen.find(job.get()); it != deferred_sam_gen.end()) {
      job->sam->push_many(it->second.data(), it->second.size());
      deferred_sam_gen.erase(it);
    }
  };
  auto record_sam_tok = [&](const std::shared_ptr<Job>& job, int32_t tok) {
    if (job->sam) {
      job->sam->push(tok);
    } else if (deep_sam_enabled_.load(std::memory_order_relaxed)) {
      deferred_sam_gen[job.get()].push_back(tok);
    }
  };
  auto drop_deferred_sam = [&](const std::shared_ptr<Job>& job) {
    deferred_sam_gen.erase(job.get());
  };

  auto finalize_admitted = [&](std::shared_ptr<Job>& job, int prompt_n,
                               std::chrono::steady_clock::time_point t_pf1,
                               float* logits_row, bool defer_sam) {
    const bool start_in_think = job->req.enable_thinking &&
                                !job->req.prompt_ids.empty() &&
                                job->req.prompt_ids.back() == tok_.think_start_id();
    const int cfg_budget = (job->req.think_budget != 0)
                               ? job->req.think_budget
                               : default_think_budget_.load(std::memory_order_relaxed);
    job->in_think = start_in_think;
    job->think_limit = compute_think_budget_limit(start_in_think, cfg_budget, job->req.max_tokens);
    job->think_used = 0;
    if (job->think_limit > 0 && tok_.think_end_id() >= 0) {
      job->forced_close_ids = {tok_.think_end_id()};
    }

    job->phase = JobPhase::DECODE;
    job->t_decode_start = t_pf1;
    job->t_last_emit = t_pf1;
    job->cur_pos = prompt_n;

    const int32_t first_tok = sample_one(job, logits_row, V, w_probs, w_scratch,
                                         static_cast<uint32_t>(job->cur_pos));
    if (!emit_token(job, first_tok)) {
      eng_.reset_slot(job->slot);
      free_slots.push_back(job->slot);
      return;
    }
    job->next_tok = first_tok;
    job->has_next_tok = true;
    if (!defer_sam && deep_sam_enabled_.load(std::memory_order_relaxed)) {
      ensure_sam(job);
    }
    record_sam_tok(job, first_tok);
    active.push_back(std::move(job));
  };

  while (true) {
    // 1) Admit pending requests into free slots.
    w_admit.clear();
    {
      std::unique_lock<std::mutex> lk(q_mu_);
      if (active.empty()) {
        const auto ready = [&]() { return !pending_.empty() || !running_.load(); };
        while (!ready()) {
          const auto due = windows_.next_due();
          if (!due) {
            q_cv_.wait(lk, ready);
          } else if (!q_cv_.wait_until(lk, *due, ready)) {
            lk.unlock();
            windows_.write_idle();
            lk.lock();
          }
        }
      }
      if (!running_.load() && active.empty() && pending_.empty()) break;

      prune_cancelled_pending_locked();
      while (!pending_.empty() && !free_slots.empty()) {
        auto job = pending_.front();
        pending_.pop_front();
        if (is_cancelled(job)) {
          auto& sm = htr::ServeMetrics::get();
          sm.queued.fetch_sub(1, std::memory_order_relaxed);
          sm.requests_cancelled_queued.fetch_add(1, std::memory_order_relaxed);
          job->stats.finish_reason = "abort";
          finish_job(job, "abort");
          continue;
        }
        auto min_it = std::min_element(free_slots.begin(), free_slots.end());
        job->slot = *min_it;
        free_slots.erase(min_it);
        w_admit.push_back(std::move(job));
      }
      const int coalesce_ms = g_admit_coalesce_ms.load(std::memory_order_relaxed);
      const int coalesce_max_ms = g_admit_coalesce_max_ms.load(std::memory_order_relaxed);
      if (active.empty() && coalesce_ms > 0 && coalesce_max_ms > 0 && !w_admit.empty() &&
          !free_slots.empty() && running_.load()) {
        const auto t_start = std::chrono::steady_clock::now();
        const auto max_deadline = t_start + std::chrono::milliseconds(coalesce_max_ms);
        auto deadline = std::min(t_start + std::chrono::milliseconds(coalesce_ms), max_deadline);
        while (!free_slots.empty() && running_.load()) {
          const size_t q_before = pending_.size();
          q_cv_.wait_until(lk, deadline, [&]() {
            return pending_.size() > q_before || !running_.load();
          });
          if (!running_.load()) break;
          bool admitted_any = false;
          prune_cancelled_pending_locked();
          while (!pending_.empty() && !free_slots.empty()) {
            auto job = pending_.front();
            pending_.pop_front();
            if (is_cancelled(job)) {
              auto& sm = htr::ServeMetrics::get();
              sm.queued.fetch_sub(1, std::memory_order_relaxed);
              sm.requests_cancelled_queued.fetch_add(1, std::memory_order_relaxed);
              job->stats.finish_reason = "abort";
              finish_job(job, "abort");
              continue;
            }
            auto min_it = std::min_element(free_slots.begin(), free_slots.end());
            job->slot = *min_it;
            free_slots.erase(min_it);
            w_admit.push_back(std::move(job));
            admitted_any = true;
          }
          const auto now = std::chrono::steady_clock::now();
          if (admitted_any && now < max_deadline) {
            deadline = std::min(now + std::chrono::milliseconds(coalesce_ms), max_deadline);
          } else if (now >= deadline) {
            break;
          }
        }
      }
    }

    if (!w_admit.empty()) {
      auto& sm = htr::ServeMetrics::get();
      const int max_seq = eng_.max_seq_len();
      const int chunk_t = prefill_chunk_t_.load(std::memory_order_relaxed);
      w_admit_slots.clear();
      w_admit_toks.clear();
      w_admit_lens.clear();

      bool has_active_decode = false;
      for (const auto& j : active) {
        if (j->phase == JobPhase::DECODE) { has_active_decode = true; break; }
      }

      size_t keep_n = 0;
      for (size_t i = 0; i < w_admit.size(); ++i) {
        auto& job = w_admit[i];
        sm.queued.fetch_sub(1, std::memory_order_relaxed);
        sm.active.fetch_add(1, std::memory_order_relaxed);

        if (is_cancelled(job)) {
          eng_.reset_slot(job->slot);
          finish_job(job, "abort");
          free_slots.push_back(job->slot);
          continue;
        }
        const int prompt_n = static_cast<int>(job->req.prompt_ids.size());
        if (prompt_n <= 0 || prompt_n >= max_seq || job->req.max_tokens <= 0) {
          eng_.reset_slot(job->slot);
          finish_job(job, (prompt_n >= max_seq) ? "context_length_exceeded" : "length");
          free_slots.push_back(job->slot);
          continue;
        }

        // YOCO-Split chunked prefill: enqueue as PREFILL instead of blocking active decode
        if constexpr (HasStepMixedYoco<Dsv41Engine>) {
          if (has_active_decode && prompt_n > chunk_t && job->req.image_patches.empty()) {
            const int est_cached = (prefix_cache_ && prefix_cache_->enabled())
                                       ? prefix_cache_->lookup_longest(job->req.prompt_ids, prompt_n - 1)
                                       : 0;
            if ((prompt_n - est_cached) > chunk_t) {
              bool has_full40 = false;
              int cached_n = 0;
              if (prefix_cache_ && prefix_cache_->enabled()) {
                cached_n = lookup_and_restore_prefix(job, has_full40);
              }
              if (cached_n == 0) {
                eng_.reset_slot(job->slot);
              } else {
                job->stats.cached_tokens = cached_n;
                sm.prefix_cached.fetch_add(static_cast<uint64_t>(cached_n), std::memory_order_relaxed);
              }
              job->phase = JobPhase::PREFILL;
              job->pf_pos = cached_n;
              job->t_decode_start = std::chrono::steady_clock::now();
              active.push_back(std::move(job));
              continue;
            }
          }
        }

        w_admit_slots.push_back(job->slot);
        w_admit_toks.push_back(job->req.prompt_ids.data());
        w_admit_lens.push_back(prompt_n);
        if (keep_n != i) {
          w_admit[keep_n] = std::move(job);
        }
        ++keep_n;
      }
      w_admit.resize(keep_n);

      const bool use_pc = (prefix_cache_ && prefix_cache_->enabled());
      auto run_single_prefill = [&](std::shared_ptr<Job>& job, int prompt_n, bool defer_sam) {
        const auto t_pf0 = std::chrono::steady_clock::now();
        bool has_full_win40 = false;
        int cached_n = 0;

        // Content-hashed multimodal prefix cache + cached-image ViT skip:
        // Replace each image span with deterministic negative hash IDs derived from its
        // PreparedVisionPatches so distinct images never collide, while follow-up turns in
        // image-bearing chats hit the full KV prefix cache and skip GPU ViT on cached images.
        if (!job->req.image_patches.empty()) {
          constexpr int32_t kImgId = Config::IMAGE_TOKEN_ID;
          struct ImageSpan {
            size_t patch_idx = 0;
            int start_pos = 0;
            int end_pos = 0;
          };
          std::vector<int32_t> exp_ids;
          std::vector<int8_t> exp_types;
          std::vector<int32_t> cache_ids;
          std::vector<ImageSpan> spans;
          size_t est_extra = 0;
          for (const auto& p : job->req.image_patches) est_extra += p.token_types.size();
          exp_ids.reserve(job->req.prompt_ids.size() + est_extra);
          exp_types.reserve(exp_ids.capacity());
          cache_ids.reserve(exp_ids.capacity());
          spans.reserve(job->req.image_patches.size());

          size_t ii = 0;
          for (int32_t tid : job->req.prompt_ids) {
            if (tid == kImgId && ii < job->req.image_patches.size()) {
              const auto& patch = job->req.image_patches[ii];
              const auto& tt = patch.token_types;
              const int sp0 = static_cast<int>(exp_ids.size());
              exp_ids.insert(exp_ids.end(), tt.size(), kImgId);
              exp_types.insert(exp_types.end(), tt.begin(), tt.end());
              const auto [h0, h1] = hash_vision_patches_128(patch);
              for (size_t k = 0; k < tt.size(); ++k) {
                cache_ids.push_back(vision_cache_token_id(h0, h1, k));
              }
              spans.push_back(ImageSpan{ii, sp0, static_cast<int>(exp_ids.size())});
              ++ii;
            } else {
              exp_ids.push_back(tid);
              exp_types.push_back(static_cast<int8_t>(VlTokenType::Text));
              cache_ids.push_back(tid);
            }
          }
          const int vl_n = static_cast<int>(exp_ids.size());
          if (vl_n <= 0 || vl_n >= eng_.max_seq_len()) {
            eng_.reset_slot(job->slot);
            finish_job(job, "context_length_exceeded");
            free_slots.push_back(job->slot);
            return;
          }
          job->req.prompt_ids = std::move(exp_ids);
          job->cache_prompt_ids = std::move(cache_ids);

          if (use_pc) {
            cached_n = lookup_and_restore_prefix(job, has_full_win40);
          }
          if (cached_n == 0) {
            eng_.reset_slot(job->slot);
          }

          // Only run GPU ViT (and on-demand vision.safetensors load) for images extending past cached_n.
          std::vector<size_t> uncached_spans;
          std::vector<PreparedVisionPatches> to_encode;
          uncached_spans.reserve(spans.size());
          to_encode.reserve(spans.size());
          for (size_t si = 0; si < spans.size(); ++si) {
            if (spans[si].end_pos > cached_n) {
              uncached_spans.push_back(si);
              to_encode.push_back(std::move(job->req.image_patches[spans[si].patch_idx]));
            }
          }
          job->req.image_patches.clear();

          std::vector<EncodedVisionImage> enc_subset;
          if (!to_encode.empty()) {
            try {
              enc_subset = eng_.encode_vision_patches(to_encode, job->req.cancelled);
            } catch (const std::exception& ex) {
              std::fprintf(stderr, "[Vision] image encode error: %s\n", ex.what());
              eng_.reset_slot(job->slot);
              finish_job(job, "error");
              free_slots.push_back(job->slot);
              return;
            }
            if (is_cancelled(job) || enc_subset.size() != to_encode.size()) {
              eng_.reset_slot(job->slot);
              finish_job(job, "abort");
              free_slots.push_back(job->slot);
              return;
            }
          }
          std::vector<const EncodedVisionImage*> img_ptrs(spans.size(), nullptr);
          for (size_t k = 0; k < uncached_spans.size(); ++k) {
            img_ptrs[uncached_spans[k]] = &enc_subset[k];
          }

          w_logits.resize(V);
          WinKvSnapshot enc_win20;
          WinKvSnapshot end_win;
          int enc_ckpt = -1;
          if (use_pc) {
            const int eff_ced_tail = eng_.dspark_ready()
                                         ? std::max(eng_.ced_tail(), Config::SLIDING_WINDOW)
                                         : eng_.ced_tail();
            if (vl_n >= eff_ced_tail + static_cast<int>(kPrefixBlockSize)) {
              const int cand = ((vl_n - eff_ced_tail) / static_cast<int>(kPrefixBlockSize)) *
                               static_cast<int>(kPrefixBlockSize);
              if (cand > cached_n) enc_ckpt = cand;
            }
          }
          const bool want_end_win = use_pc && ((vl_n % static_cast<int>(kPrefixBlockSize)) == 0);
          eng_.prefill_slot_vl_from_prefix(
              job->slot, job->req.prompt_ids.data(), exp_types.data(),
              img_ptrs, vl_n, cached_n, has_full_win40,
              w_logits.data(), job->req.cancelled,
              enc_ckpt, (enc_ckpt > 0 ? &enc_win20 : nullptr),
              (want_end_win ? &end_win : nullptr));
          const auto t_pf1 = std::chrono::steady_clock::now();
          job->stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
          job->stats.cached_tokens = cached_n;
          job->stats.prompt_tokens = vl_n;
          sm.input_tokens.fetch_add(static_cast<uint64_t>(vl_n), std::memory_order_relaxed);
          sm.prefill_computed.fetch_add(static_cast<uint64_t>(vl_n - cached_n), std::memory_order_relaxed);
          if (cached_n > 0) {
            sm.prefix_cached.fetch_add(static_cast<uint64_t>(cached_n), std::memory_order_relaxed);
          }
          sm.prefill_ns.fetch_add(
              static_cast<uint64_t>(
                  std::chrono::duration_cast<std::chrono::nanoseconds>(t_pf1 - t_pf0).count()),
              std::memory_order_relaxed);

          if (use_pc && !is_cancelled(job)) {
            job->all_tokens = job->cache_prompt_ids;
            job->last_dec_win_pos = 0;
            commit_prefix_pages(job,
                                (enc_ckpt > 0 && enc_win20.num_layers > 0) ? &enc_win20 : nullptr, enc_ckpt,
                                (want_end_win && end_win.num_layers > 0) ? &end_win : nullptr, vl_n);
          }
          finalize_admitted(job, vl_n, t_pf1, w_logits.data(), defer_sam);
          return;
        }

        if (use_pc) {
          cached_n = lookup_and_restore_prefix(job, has_full_win40);
        }
        if (cached_n == 0) {
          eng_.reset_slot(job->slot);
        }
        w_logits.resize(V);
        WinKvSnapshot enc_win20;
        WinKvSnapshot end_win;
        int enc_ckpt = -1;
        if (use_pc) {
          const int eff_ced_tail = eng_.dspark_ready()
                                       ? std::max(eng_.ced_tail(), Config::SLIDING_WINDOW)
                                       : eng_.ced_tail();
          if (prompt_n >= eff_ced_tail + static_cast<int>(kPrefixBlockSize)) {
            const int cand = ((prompt_n - eff_ced_tail) / static_cast<int>(kPrefixBlockSize)) *
                             static_cast<int>(kPrefixBlockSize);
            if (cand > cached_n) enc_ckpt = cand;
          }
        }
        const bool want_end_win = use_pc && ((prompt_n % static_cast<int>(kPrefixBlockSize)) == 0);
        eng_.prefill_slot_from_prefix(
            job->slot, job->req.prompt_ids.data(), prompt_n, cached_n, has_full_win40,
            w_logits.data(), job->req.cancelled,
            enc_ckpt, (enc_ckpt > 0 ? &enc_win20 : nullptr),
            (want_end_win ? &end_win : nullptr));
        const auto t_pf1 = std::chrono::steady_clock::now();

        job->stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        job->stats.cached_tokens = cached_n;
        sm.input_tokens.fetch_add(static_cast<uint64_t>(prompt_n), std::memory_order_relaxed);
        sm.prefill_computed.fetch_add(static_cast<uint64_t>(prompt_n - cached_n), std::memory_order_relaxed);
        if (cached_n > 0) {
          sm.prefix_cached.fetch_add(static_cast<uint64_t>(cached_n), std::memory_order_relaxed);
        }
        sm.prefill_ns.fetch_add(
            static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t_pf1 - t_pf0).count()),
            std::memory_order_relaxed);

        if (use_pc && !is_cancelled(job)) {
          job->all_tokens = job->req.prompt_ids;
          job->last_dec_win_pos = 0;
          commit_prefix_pages(job,
                              (enc_ckpt > 0 && enc_win20.num_layers > 0) ? &enc_win20 : nullptr, enc_ckpt,
                              (want_end_win && end_win.num_layers > 0) ? &end_win : nullptr, prompt_n);
        }
        finalize_admitted(job, prompt_n, t_pf1, w_logits.data(), defer_sam);
      };

      // Prompts that arrive together share prefill steps. With the prefix cache on, that is only for new prompts too
      // short to need a snapshot part-way through; the rest run one at a time.
      std::vector<size_t> together;
      const int snapshot_len = eng_.prefill_tail_len() + static_cast<int>(kPrefixBlockSize);
      for (size_t i = 0; i < w_admit.size(); ++i) {
        const auto& req = w_admit[i]->req;
        if (!req.image_patches.empty()) continue;
        if (use_pc && (w_admit_lens[i] >= snapshot_len || prefix_cache_->lookup_longest(req.prompt_ids, w_admit_lens[i] - 1) > 0)) continue;
        together.push_back(i);
      }
      if (together.size() < 2) together.clear();
      if (!together.empty()) {
        std::vector<int> slots, lens;
        std::vector<const int32_t*> toks;
        uint64_t total_prompt_tokens = 0;
        for (const size_t i : together) {
          slots.push_back(w_admit_slots[i]);
          toks.push_back(w_admit_toks[i]);
          lens.push_back(w_admit_lens[i]);
          total_prompt_tokens += static_cast<uint64_t>(w_admit_lens[i]);
        }
        w_logits_batch.resize(together.size() * V);
        const auto t_pf0 = std::chrono::steady_clock::now();
        eng_.prefill_batch_slots(slots.data(), toks.data(), lens.data(), static_cast<int>(together.size()), w_logits_batch.data());
        const auto t_pf1 = std::chrono::steady_clock::now();

        const double batch_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        const uint64_t batch_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_pf1 - t_pf0).count());
        sm.input_tokens.fetch_add(total_prompt_tokens, std::memory_order_relaxed);
        sm.prefill_computed.fetch_add(total_prompt_tokens, std::memory_order_relaxed);
        sm.prefill_ns.fetch_add(batch_ns, std::memory_order_relaxed);

        for (size_t k = 0; k < together.size(); ++k) {
          auto& job = w_admit[together[k]];
          const int prompt_n = lens[k];
          job->stats.prefill_ms = batch_ms;
          if (use_pc && !is_cancelled(job)) {
            WinKvSnapshot end_win;
            const bool at_block = prompt_n % static_cast<int>(kPrefixBlockSize) == 0;
            if (at_block) eng_.capture_win_kv(job->slot, Config::NUM_LAYERS, end_win);
            job->all_tokens = job->req.prompt_ids;
            job->last_dec_win_pos = 0;
            commit_prefix_pages(job, nullptr, -1, at_block ? &end_win : nullptr, prompt_n);
          }
          finalize_admitted(job, prompt_n, t_pf1, w_logits_batch.data() + k * static_cast<size_t>(V), true);
        }
      }
      for (size_t i = 0, k = 0; i < w_admit.size(); ++i) {
        if (k < together.size() && together[k] == i) { ++k; continue; }
        run_single_prefill(w_admit[i], w_admit_lens[i], w_admit.size() > 1 || !active.empty());
      }
      w_admit.clear();
    }

    if (active.empty()) continue;

    // 1b) Partition active jobs into PREFILL (chunked YOCO) vs DECODE.
    pf_jobs.clear();
    dec_jobs.clear();
    for (auto& job : active) {
      if (is_cancelled(job)) {
        drop_deferred_sam(job);
        eng_.reset_slot(job->slot);
        free_slots.push_back(job->slot);
        finish_job(job, "abort");
        continue;
      }
      if (job->phase == JobPhase::PREFILL) pf_jobs.push_back(std::move(job));
      else dec_jobs.push_back(std::move(job));
    }
    active.clear();

    // Sarathi YOCO-Split piggyback step: L00..L19 runs [chunk_t | B_dec], L20..L39 runs B_dec (+ final ced_tail)
    if constexpr (HasStepMixedYoco<Dsv41Engine>) {
      if (!pf_jobs.empty()) {
        const int chunk_t = prefill_chunk_t_.load(std::memory_order_relaxed);
        // Process 1 active chunked prefill job at a time (keeps CED stash at 5.0 MiB exact).
        auto& pf = pf_jobs[0];
        const int prompt_n = static_cast<int>(pf->req.prompt_ids.size());
        const int take_t = eng_.prefill_chunk(pf->pf_pos, prompt_n - pf->pf_pos, chunk_t);
        const int is_last = (pf->pf_pos + take_t >= prompt_n) ? 1 : 0;

        const int n_dec = static_cast<int>(dec_jobs.size());
        int pf_slot = pf->slot;
        const int32_t* pf_tok_ptr = pf->req.prompt_ids.data() + pf->pf_pos;
        int pf_pos0 = pf->pf_pos;
        int pf_len = take_t;
        w_slots.resize(static_cast<size_t>(n_dec));
        w_toks.resize(static_cast<size_t>(n_dec));
        for (int i = 0; i < n_dec; ++i) {
          w_slots[static_cast<size_t>(i)] = dec_jobs[static_cast<size_t>(i)]->slot;
          w_toks[static_cast<size_t>(i)] = dec_jobs[static_cast<size_t>(i)]->next_tok;
        }
        w_logits.resize(is_last ? static_cast<size_t>(V) : 0u);
        w_logits_batch.resize(static_cast<size_t>(n_dec) * V);

        const auto t0 = std::chrono::steady_clock::now();
        uint64_t pf_ns = 0;
        call_step_mixed_yoco(eng_, &pf_slot, &pf_tok_ptr, &pf_pos0, &pf_len, &is_last, 1,
                             is_last ? w_logits.data() : nullptr,
                             w_slots.data(), w_toks.data(), n_dec,
                             (n_dec > 0) ? w_logits_batch.data() : nullptr, &pf_ns);
        const auto t1 = std::chrono::steady_clock::now();
        if (pf_ns == 0) {
          pf_ns = static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        }
        pf->stats.prefill_ms += static_cast<double>(pf_ns) * 1e-6;
        pf->pf_pos += take_t;

        auto& sm = htr::ServeMetrics::get();
        sm.input_tokens.fetch_add(static_cast<uint64_t>(take_t), std::memory_order_relaxed);
        sm.prefill_computed.fetch_add(static_cast<uint64_t>(take_t), std::memory_order_relaxed);
        sm.prefill_ns.fetch_add(pf_ns, std::memory_order_relaxed);

        // Emit all piggybacked decode tokens immediately
        for (int i = 0; i < n_dec; ++i) {
          auto& dj = dec_jobs[static_cast<size_t>(i)];
          dj->cur_pos += 1;
          const int32_t nt = sample_one(dj, w_logits_batch.data() + static_cast<size_t>(i) * V,
                                        V, w_probs, w_scratch, static_cast<uint32_t>(dj->cur_pos));
          if (emit_token(dj, nt)) {
            dj->next_tok = nt;
            record_sam_tok(dj, nt);
            active.push_back(std::move(dj));
          } else {
            drop_deferred_sam(dj);
            eng_.reset_slot(dj->slot);
            free_slots.push_back(dj->slot);
          }
        }
        if (is_last) {
          if (prefix_cache_ && prefix_cache_->enabled() && !is_cancelled(pf)) {
            pf->all_tokens = pf->req.prompt_ids;
            pf->last_dec_win_pos = 0;
            WinKvSnapshot end_win;
            const bool want_end_win = ((prompt_n % static_cast<int>(kPrefixBlockSize)) == 0);
            if (want_end_win) eng_.capture_win_kv(pf->slot, Config::NUM_LAYERS, end_win);
            commit_prefix_pages(pf, nullptr, -1,
                                (want_end_win && end_win.num_layers > 0) ? &end_win : nullptr, prompt_n);
          }
          finalize_admitted(pf, prompt_n, t1, w_logits.data(), !active.empty());
        } else {
          active.push_back(std::move(pf));
        }
        for (size_t i = 1; i < pf_jobs.size(); ++i) {
          active.push_back(std::move(pf_jobs[i]));
        }
        continue;
      }
    }

    active.swap(dec_jobs);
    if (active.empty()) continue;

    const int B = static_cast<int>(active.size());
    const int k_tier = effective_k_for_batch(B);

    // 2) Single-stream fast path (B == 1):
    //    Tier-1 DsmlTagDispatchFSM (0.00 ms) -> Tier-2 Deep-SAM (T<=48) -> Tier-3 DSpark (K<=5).
    if (B == 1) {
      auto& job = active[0];
      const int max_seq = eng_.max_seq_len();
      if (job->cur_pos >= max_seq - 1) {
        drop_deferred_sam(job);
        eng_.reset_slot(job->slot);
        free_slots.push_back(job->slot);
        finish_job(job, "length");
        active.clear();
        continue;
      }

      if (deep_sam_enabled_.load(std::memory_order_relaxed)) ensure_sam(job);

      if (!maybe_force_close_think(job, w_logits, w_probs, w_scratch) ||
          !maybe_force_tool_prefix(job, w_logits, w_probs, w_scratch)) {
        drop_deferred_sam(job);
        eng_.reset_slot(job->slot);
        free_slots.push_back(job->slot);
        active.clear();
        continue;
      }

      const int rem_tok = job->req.max_tokens - job->stats.completion_tokens;
      const int rem_ctx = max_seq - job->cur_pos - 1;
      const int room = std::min({47, rem_tok - 1, rem_ctx});

      bool did_spec = false;
      bool used_sam = false;
      bool used_dsml = false;
      w_drafts.clear();
      w_dconf.clear();

      // Tier-1: zero-cost |DSML| FSM structural drafter (TVD = 0.000000)
      if (room >= 1 && job->dsml_fsm && !job->in_think) {
        if constexpr (HasDsmlProposeZeroAlloc<DsmlTagDispatchFSM>) {
          const int n_fsm = job->dsml_fsm->propose(std::min(room, 8), w_drafts);
          if (n_fsm >= 1) {
            used_dsml = true;
            did_spec = true;
          }
        }
      }
      // Tier-2: Deep-SAM verbatim suffix matcher
      if (!did_spec && room >= 2 && deep_sam_enabled_.load(std::memory_order_relaxed) &&
          job->sam && job->sam_cooldown == 0) {
        const int n_sam = propose_deep_sam_b1(job->sam.get(), k_tier, room, job->sam_streak, w_drafts);
        if (n_sam >= 2) {
          used_sam = true;
          did_spec = true;
        }
      }
      // Tier-3: DSpark-5 (WMMA Post-Markov Adaptive Tree T=6/T=8 default when B=1; linear fallback if budget=0)
      const int tree_bud = [&]() {
        const int b = configured_tree_budget();
        if (eng_.moe_streaming() && !std::getenv("DSV41_TREE_BUDGET") && !std::getenv("DSV41_SPEC_TREE_BUDGET")) {
          return 8; // ABBA-optimal for SSD-streamed 3.125 bpw (dedup8 T=8 sweet spot + scale=0.28)
        }
        return b;
      }();
      const bool allow_stream_tree = []() {
        const char* v = std::getenv("DSV41_STREAMING_TREE");
        return !(v && *v && std::atoi(v) == 0);
      }();
      if (!did_spec && (!eng_.moe_streaming() || allow_stream_tree) && k_tier >= 2 && room >= 2 && eng_.dspark_ready() &&
          tree_bud >= 2 &&
          (!job->is_prob() || dice_enabled())) {
        const int k_req = std::min(k_tier, room);
        const bool alive = run_tree_verify(job, k_req, tree_bud,
                                           w_logits, w_probs, w_scratch);
        if (!alive) {
          drop_deferred_sam(job);
          eng_.reset_slot(job->slot);
          free_slots.push_back(job->slot);
          active.clear();
        }
        continue;
      }
      if (!did_spec && k_tier > 0 && room >= 1 && eng_.dspark_ready()) {
        const int k_req = std::min(k_tier, room);
        w_drafts.resize(static_cast<size_t>(k_req));
        w_dconf.resize(static_cast<size_t>(k_req));
        const float conf_thresh = g_dspark_conf_thresh.load(std::memory_order_relaxed);
        int got = (job->is_prob() && dice_enabled())
            ? call_dspark_dice(eng_, job->slot, job->next_tok, k_req, job->sp,
                               job->dice_lo, job->dice_hi,
                               static_cast<uint32_t>(job->cur_pos + 1),
                               w_probs, w_scratch, w_drafts.data(), w_dconf.data(), job->branch_id)
            : eng_.dspark_draft_slot(job->slot, job->next_tok, k_req,
                                     w_drafts.data(), w_dconf.data());
        got = spec_ctrl.prune(got, w_dconf.data(), conf_thresh,
                              g_pav_enabled.load(std::memory_order_relaxed),
                              g_pav_min_prob.load(std::memory_order_relaxed));
        if (got > 0) {
          w_drafts.resize(static_cast<size_t>(got));
          w_dconf.resize(static_cast<size_t>(got));
          if (crystal_mode_b1_b2_enabled()) {
            const auto crys_lin = global_crystal_drafter().draft(job->recent_toks.data(), job->recent_len);
            (void)ModeB1B2Graft::extend_linear(
                w_drafts, w_dconf, crys_lin, room, /*min_prefix_agree=*/1, crystal_min_radius_cfg());
          }
          if (engram_draft_prefetch_enabled() && eng_.engram_ready()) {
            eng_.prefetch_engram_drafts(job->slot, job->next_tok, w_drafts.data(), static_cast<int>(w_drafts.size()));
            CrystalDraftTelemetry::get().engram_draft_prefetches.fetch_add(1, std::memory_order_relaxed);
          }
          did_spec = true;
        }
      }

      if (did_spec) {
        const uint64_t acc_before = job->stats.draft_accepted;
        const bool alive = run_spec_verify(job, w_drafts, w_dconf, used_sam, used_dsml,
                                           w_logits, w_probs, w_scratch);
        if (!used_sam && !used_dsml && !w_dconf.empty()) {
          const int n_acc = static_cast<int>(job->stats.draft_accepted - acc_before);
          spec_ctrl.record(w_dconf.data(), static_cast<int>(w_dconf.size()), n_acc);
        }
        if (!alive) {
          drop_deferred_sam(job);
          eng_.reset_slot(job->slot);
          free_slots.push_back(job->slot);
          active.clear();
        }
      } else {
        int slot_arr[1] = {job->slot};
        int32_t tok_arr[1] = {job->next_tok};
        w_logits.resize(V);
        eng_.decode_batch(slot_arr, tok_arr, 1, w_logits.data());
        job->cur_pos += 1;
        const int32_t nt = sample_one(job, w_logits.data(), V, w_probs, w_scratch,
                                      static_cast<uint32_t>(job->cur_pos));
        if (!emit_token(job, nt)) {
          drop_deferred_sam(job);
          eng_.reset_slot(job->slot);
          free_slots.push_back(job->slot);
          active.clear();
        } else {
          job->next_tok = nt;
          record_sam_tok(job, nt);
          update_deep_sam_state(false, 0, 0, job->sam_streak, job->sam_cooldown);
        }
      }
      continue;
    }

    // 3) Multi-slot continuous batching (B >= 2):
    //    When verify_batch is available and B <= max_batch (e.g. B=4, K=3 -> T=16 sweet spot),
    //    draft for all slots together, then verify ALL B*(1+K) tokens in ONE batched forward pass
    if constexpr (HasVerifyBatch<Dsv41Engine>) {
      if (k_tier > 0 && eng_.dspark_ready()) {
        std::vector<DSparkDraftJob> d_jobs;
        std::vector<std::vector<float>> b_dconf(static_cast<size_t>(B));
        std::vector<std::vector<int32_t>> b_vin(static_cast<size_t>(B));
        std::vector<int> v_slots;
        std::vector<const int32_t*> v_ptrs;
        std::vector<int> v_lens;
        v_slots.reserve(static_cast<size_t>(B));
        v_ptrs.reserve(static_cast<size_t>(B));
        v_lens.reserve(static_cast<size_t>(B));
        std::vector<const float*> v_conf;  // confidence of each chat's drafts
        v_conf.reserve(static_cast<size_t>(B));

        const float conf_thresh = g_dspark_conf_thresh.load(std::memory_order_relaxed);
        const int max_seq = eng_.max_seq_len();
        int total_v = 0;

        auto& still_active = w_still_active;
        still_active.clear();
        std::vector<std::shared_ptr<Job>> v_jobs;
        v_jobs.reserve(static_cast<size_t>(B));

        for (int bi = 0; bi < B; ++bi) {
          auto& job = active[static_cast<size_t>(bi)];
          if (job->cur_pos >= max_seq - 1) {
            drop_deferred_sam(job);
            eng_.reset_slot(job->slot);
            free_slots.push_back(job->slot);
            finish_job(job, "length");
            continue;
          }
          if (!maybe_force_close_think(job, w_logits, w_probs, w_scratch) ||
              !maybe_force_tool_prefix(job, w_logits, w_probs, w_scratch)) {
            drop_deferred_sam(job);
            eng_.reset_slot(job->slot);
            free_slots.push_back(job->slot);
            continue;
          }
          const int rem_tok = job->req.max_tokens - job->stats.completion_tokens;
          const int rem_ctx = max_seq - job->cur_pos - 1;
          const int k_req = std::min({k_tier, rem_tok - 1, rem_ctx});
          auto& vin = b_vin[static_cast<size_t>(bi)];  // the chat's next token, then its drafts
          auto& conf = b_dconf[static_cast<size_t>(bi)];
          const int k = std::max(k_req, 0);
          vin.assign(static_cast<size_t>(k + 1), job->next_tok);
          conf.assign(static_cast<size_t>(k), 0.0f);
          if (k > 0) {
            DSparkDraftJob dj;
            dj.slot = job->slot;
            dj.last_tok = job->next_tok;
            dj.K = k;
            dj.pos0 = static_cast<uint32_t>(job->cur_pos + 1);
            if (job->is_prob() && dice_enabled()) {
              dj.sp = &job->sp;
              dj.seed_lo = job->dice_lo;
              dj.seed_hi = job->dice_hi;
              dj.branch_id = job->branch_id;
            }
            dj.toks = vin.data() + 1;
            dj.conf = conf.data();
            d_jobs.push_back(dj);
          }
          v_slots.push_back(job->slot);
          v_ptrs.push_back(vin.data());
          v_lens.push_back(k + 1);
          v_conf.push_back(conf.data());
          v_jobs.push_back(std::move(job));
        }
        eng_.dspark_draft_batch(d_jobs.data(), static_cast<int>(d_jobs.size()), w_probs, w_scratch);
        for (size_t vi = 0; vi < v_jobs.size(); ++vi) {
          if (conf_thresh > -1e8f) v_lens[vi] = 1 + spec_ctrl.prune(v_lens[vi] - 1, v_conf[vi], conf_thresh, false, 0.0f);
          total_v += v_lens[vi];
        }
        if (tree_shrink_enabled() && conf_thresh <= -1e8f) {
          total_v = keep_worthwhile_drafts(v_conf.data(), v_lens.data(), static_cast<int>(v_jobs.size()));
        }

        if (!v_jobs.empty()) {
          w_logits_batch.resize(static_cast<size_t>(total_v) * V);
          call_verify_batch(eng_, v_slots.data(), v_ptrs.data(), v_lens.data(),
                            static_cast<int>(v_jobs.size()), w_logits_batch.data(),
                            /*defer_dspark_seed=*/true);

          int row_off = 0;
          for (size_t vi = 0; vi < v_jobs.size(); ++vi) {
            auto& job = v_jobs[vi];
            const int K_plus_1 = v_lens[vi];
            const int K_eff = K_plus_1 - 1;
            const int32_t* drafts = v_ptrs[vi] + 1;
            bool alive = true;
            int n_acc = 0;
            bool mismatched = false;

            for (int i = 0; i < K_eff; ++i) {
              float* row = w_logits_batch.data() + static_cast<size_t>(row_off + i) * V;
              if (job->has_penalties || !job->req.parallel_tool_calls) {
                apply_job_logit_modifiers(job, row, V);
              }
              const int32_t d_tok = drafts[i];
              int32_t pred = 0;
              bool accept = false;
              if (!job->is_prob()) {
                pred = argmax_f32(row, V);
                accept = (pred == d_tok);
              } else if (dice_enabled()) {
                (void)htr::compute_filtered_probs_sparse(row, V, job->sp, w_probs, w_scratch);
                pred = htr::sample_gumbel_max_sparse(
                    w_probs, job->dice_lo, job->dice_hi,
                    static_cast<uint32_t>(job->cur_pos + 1 + i), job->branch_id);
                accept = (pred == d_tok);
              } else {
                (void)htr::compute_filtered_probs_sparse(row, V, job->sp, w_probs, w_scratch);
                if (job->rng.next_f32() < w_probs.prob_of(d_tok)) accept = true;
                else pred = htr::sample_excluding_sparse_probs(w_probs, d_tok, job->rng);
              }
              if (accept) {
                ++n_acc;
                alive = emit_token(job, d_tok);
                if (!alive) break;
                record_sam_tok(job, d_tok);
                if (job->in_think && job->think_limit > 0 && job->think_used >= job->think_limit) {
                  eng_.rollback_slot(job->slot, K_plus_1 - 1 - i);
                  maybe_seed_after_verify(eng_, job->slot, i + 1);
                  job->cur_pos += (i + 1);
                  job->next_tok = d_tok;
                  mismatched = true;
                  break;
                }
              } else {
                eng_.rollback_slot(job->slot, K_plus_1 - 1 - i);
                maybe_seed_after_verify(eng_, job->slot, i + 1);
                mismatched = true;
                alive = emit_token(job, pred);
                if (alive) {
                  record_sam_tok(job, pred);
                  job->cur_pos += (i + 1);
                  job->next_tok = pred;
                }
                break;
              }
            }
            if (alive && !mismatched) {
              float* bonus_row = w_logits_batch.data() + static_cast<size_t>(row_off + K_eff) * V;
              const int32_t bonus = sample_one(job, bonus_row, V, w_probs, w_scratch,
                                               static_cast<uint32_t>(job->cur_pos + K_plus_1));
              maybe_seed_after_verify(eng_, job->slot, K_plus_1);
              alive = emit_token(job, bonus);
              if (alive) {
                record_sam_tok(job, bonus);
                job->cur_pos += K_plus_1;
                job->next_tok = bonus;
              }
            }
            job->stats.draft_proposed += static_cast<uint64_t>(K_eff);
            job->stats.draft_accepted += static_cast<uint64_t>(n_acc);
            htr::ServeMetrics::get().note_draft(K_eff, n_acc);
            row_off += K_plus_1;

            if (alive) still_active.push_back(std::move(job));
            else {
              drop_deferred_sam(job);
              eng_.reset_slot(job->slot);
              free_slots.push_back(job->slot);
            }
          }
        }
        active.swap(still_active);
        still_active.clear();
        continue;
      }
    }

    // Fallback: sequential per-slot draft+verify (when verify_batch not yet linked in engine)
    // or pure batched decode_batch / decode_batch_argmax.
    if (k_tier > 0 && eng_.dspark_ready()) {
      auto& still_active = w_still_active;
      still_active.clear();
      for (auto& job : active) {
        const int max_seq = eng_.max_seq_len();
        if (job->cur_pos >= max_seq - 1) {
          drop_deferred_sam(job);
          eng_.reset_slot(job->slot);
          free_slots.push_back(job->slot);
          finish_job(job, "length");
          continue;
        }
        if (deep_sam_enabled_.load(std::memory_order_relaxed)) ensure_sam(job);
        if (!maybe_force_close_think(job, w_logits, w_probs, w_scratch) ||
            !maybe_force_tool_prefix(job, w_logits, w_probs, w_scratch)) {
          drop_deferred_sam(job);
          eng_.reset_slot(job->slot);
          free_slots.push_back(job->slot);
          continue;
        }
        const int rem_tok = job->req.max_tokens - job->stats.completion_tokens;
        const int rem_ctx = max_seq - job->cur_pos - 1;
        const int k_req = std::min({k_tier, rem_tok - 1, rem_ctx});
        bool alive = true;
        if (k_req >= 1) {
          w_drafts.resize(static_cast<size_t>(k_req));
          w_dconf.resize(static_cast<size_t>(k_req));
          const float conf_thresh = g_dspark_conf_thresh.load(std::memory_order_relaxed);
          int got = (job->is_prob() && dice_enabled())
              ? call_dspark_dice(eng_, job->slot, job->next_tok, k_req, job->sp,
                                 job->dice_lo, job->dice_hi,
                                 static_cast<uint32_t>(job->cur_pos + 1),
                                 w_probs, w_scratch, w_drafts.data(), w_dconf.data(), job->branch_id)
              : eng_.dspark_draft_slot(job->slot, job->next_tok, k_req,
                                       w_drafts.data(), w_dconf.data());
          got = spec_ctrl.prune(got, w_dconf.data(), conf_thresh,
                                g_pav_enabled.load(std::memory_order_relaxed),
                                g_pav_min_prob.load(std::memory_order_relaxed));
          if (got > 0) {
            w_drafts.resize(static_cast<size_t>(got));
            w_dconf.resize(static_cast<size_t>(got));
            const uint64_t acc_before = job->stats.draft_accepted;
            alive = run_spec_verify(job, w_drafts, w_dconf, false, false,
                                    w_logits, w_probs, w_scratch);
            spec_ctrl.record(w_dconf.data(), got,
                             static_cast<int>(job->stats.draft_accepted - acc_before));
          } else {
            int s1 = job->slot;
            int32_t t1 = job->next_tok;
            w_logits.resize(V);
            eng_.decode_batch(&s1, &t1, 1, w_logits.data());
            job->cur_pos += 1;
            const int32_t nt = sample_one(job, w_logits.data(), V, w_probs, w_scratch,
                                          static_cast<uint32_t>(job->cur_pos));
            alive = emit_token(job, nt);
            if (alive) {
              job->next_tok = nt;
              if (job->sam) job->sam->push(nt);
            }
          }
        } else {
          int s1 = job->slot;
          int32_t t1 = job->next_tok;
          w_logits.resize(V);
          eng_.decode_batch(&s1, &t1, 1, w_logits.data());
          job->cur_pos += 1;
          const int32_t nt = sample_one(job, w_logits.data(), V, w_probs, w_scratch,
                                        static_cast<uint32_t>(job->cur_pos));
          alive = emit_token(job, nt);
          if (alive) {
            job->next_tok = nt;
            if (job->sam) job->sam->push(nt);
          }
        }
        if (alive) still_active.push_back(std::move(job));
        else {
          drop_deferred_sam(job);
          eng_.reset_slot(job->slot);
          free_slots.push_back(job->slot);
        }
      }
      active.swap(still_active);
      still_active.clear();
    } else {
      auto& batch = w_batch;
      batch.clear();
      for (auto& job : active) {
        if (job->cur_pos >= eng_.max_seq_len() - 1) {
          drop_deferred_sam(job);
          eng_.reset_slot(job->slot);
          free_slots.push_back(job->slot);
          finish_job(job, "length");
          continue;
        }
        if (job->in_think && job->think_limit > 0 && job->think_used >= job->think_limit &&
            !job->forced_close_ids.empty() && deep_sam_enabled_.load(std::memory_order_relaxed)) {
          ensure_sam(job);
        }
        if (!maybe_force_close_think(job, w_logits, w_probs, w_scratch) ||
            !maybe_force_tool_prefix(job, w_logits, w_probs, w_scratch)) {
          drop_deferred_sam(job);
          eng_.reset_slot(job->slot);
          free_slots.push_back(job->slot);
          continue;
        }
        batch.push_back(std::move(job));
      }
      if (batch.empty()) {
        active.clear();
        continue;
      }

      const int cur_b = static_cast<int>(batch.size());
      w_slots.resize(static_cast<size_t>(cur_b));
      w_toks.resize(static_cast<size_t>(cur_b));
      bool all_greedy = true;
      for (int i = 0; i < cur_b; ++i) {
        const auto& job = batch[static_cast<size_t>(i)];
        w_slots[static_cast<size_t>(i)] = job->slot;
        w_toks[static_cast<size_t>(i)] = job->next_tok;
        if (job->is_prob() || job->has_penalties || !job->req.parallel_tool_calls) {
          all_greedy = false;
        }
      }
      bool all_gpu_gumbel = eng_.has_batch_gumbel() && dice_enabled() && !all_greedy;
      if (all_gpu_gumbel) {
        for (int i = 0; i < cur_b; ++i) {
          const auto& job = batch[static_cast<size_t>(i)];
          if (job->has_penalties || !job->req.parallel_tool_calls ||
              (job->is_prob() && !htr::can_direct_gumbel_logits(job->sp, V))) {
            all_gpu_gumbel = false;
            break;
          }
        }
      }
      const bool use_gpu_argmax = all_greedy && gpu_batch_argmax_enabled;
      const bool use_gpu_gumbel = !use_gpu_argmax && all_gpu_gumbel && gpu_batch_argmax_enabled;
      if (use_gpu_argmax) {
        w_argmax_ids.resize(static_cast<size_t>(cur_b));
        eng_.decode_batch_argmax(w_slots.data(), w_toks.data(), cur_b, w_argmax_ids.data());
      } else if (use_gpu_gumbel) {
        std::vector<HtrW11Kernels::GumbelArgmaxParams> gparams(static_cast<size_t>(cur_b));
        for (int i = 0; i < cur_b; ++i) {
          const auto& job = batch[static_cast<size_t>(i)];
          gparams[static_cast<size_t>(i)] = {
              job->is_prob() ? (1.0f / job->sp.temperature) : 0.0f,
              job->dice_lo, job->dice_hi,
              static_cast<uint32_t>(job->cur_pos + 1), job->branch_id, 0u, 0u, 0u};
        }
        w_argmax_ids.resize(static_cast<size_t>(cur_b));
        eng_.decode_batch_gumbel(w_slots.data(), w_toks.data(), gparams.data(), cur_b, w_argmax_ids.data());
      } else {
        w_logits_batch.resize(static_cast<size_t>(cur_b) * V);
        eng_.decode_batch(w_slots.data(), w_toks.data(), cur_b, w_logits_batch.data());
      }

      auto& still_active = w_still_active;
      still_active.clear();
      for (int i = 0; i < cur_b; ++i) {
        auto& job = batch[static_cast<size_t>(i)];
        job->cur_pos += 1;
        const int32_t nt = (use_gpu_argmax || use_gpu_gumbel)
            ? w_argmax_ids[static_cast<size_t>(i)]
            : sample_one(job, w_logits_batch.data() + static_cast<size_t>(i) * V,
                         V, w_probs, w_scratch, static_cast<uint32_t>(job->cur_pos));
        if (emit_token(job, nt)) {
          job->next_tok = nt;
          record_sam_tok(job, nt);
          still_active.push_back(std::move(job));
        } else {
          drop_deferred_sam(job);
          eng_.reset_slot(job->slot);
          free_slots.push_back(job->slot);
        }
      }
      active.swap(still_active);
      still_active.clear();
    }
  }
}


void Dsv41Scheduler::register_live_job(const std::shared_ptr<Job>& job) {
  if (!job || job->req.request_id.empty()) return;
  std::lock_guard<std::mutex> lk(live_mu_);
  live_jobs_[job->req.request_id] = job;
}

void Dsv41Scheduler::unregister_live_job(const std::shared_ptr<Job>& job) {
  if (!job || job->req.request_id.empty()) return;
  std::lock_guard<std::mutex> lk(live_mu_);
  live_jobs_.erase(job->req.request_id);
}

void Dsv41Scheduler::prune_cancelled_pending_locked() {
  if (pending_.empty()) return;
  auto& sm = htr::ServeMetrics::get();
  for (auto it = pending_.begin(); it != pending_.end(); ) {
    auto& job = *it;
    if (is_cancelled(job)) {
      sm.queued.fetch_sub(1, std::memory_order_relaxed);
      sm.requests_cancelled_queued.fetch_add(1, std::memory_order_relaxed);
      auto dead = std::move(job);
      it = pending_.erase(it);
      dead->stats.finish_reason = "abort";
      finish_job(dead, "abort");
    } else {
      ++it;
    }
  }
}

std::vector<Dsv41Scheduler::LiveRequestInfo> Dsv41Scheduler::list_requests() const {
  std::vector<LiveRequestInfo> out;
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lk(live_mu_);
  out.reserve(live_jobs_.size());
  for (const auto& kv : live_jobs_) {
    const auto& j = kv.second;
    if (!j) continue;
    LiveRequestInfo info;
    info.id = kv.first;
    info.prompt_tokens = static_cast<int>(j->req.prompt_ids.size());
    info.completion_tokens = j->stats.completion_tokens;
    info.state = (j->slot < 0) ? "queued" : (j->phase == JobPhase::DECODE ? "decode" : "prefill");
    info.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - j->t_enqueue).count();
    out.push_back(std::move(info));
  }
  return out;
}

bool Dsv41Scheduler::cancel_request(const std::string& id) {
  std::shared_ptr<Job> target;
  {
    std::lock_guard<std::mutex> lk(live_mu_);
    auto it = live_jobs_.find(id);
    if (it != live_jobs_.end()) target = it->second;
  }
  if (!target) return false;
  if (target->req.cancel_reason) {
    int expected = 0;
    target->req.cancel_reason->compare_exchange_strong(expected, 2, std::memory_order_acq_rel);
  }
  if (target->req.cancelled) {
    target->req.cancelled->store(true, std::memory_order_release);
  }
  {
    std::lock_guard<std::mutex> lk(q_mu_);
    prune_cancelled_pending_locked();
  }
  q_cv_.notify_one();
  return true;
}

}  // namespace dsv41
