#pragma once

#include "dsv41_config.hpp"
#include "paths.hpp"
#include "sampler.hpp"
#include "dsv41_ops_hrx.hpp"
#include "dsv41_vision.hpp"
#include "dsv41_weights.hpp"
#include "engram.hpp"
#include "hrx_ctx.hpp"
#include "crystal_moe_prefetch.hpp"
#include "htr_expert_cache.hpp"
#include "htr_w11_kernels.hpp"
#include "nvme_io_arbiter.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace dsv41 {

struct Dsv41EngineOptions {
  std::string model_dir = default_model_dir();
  std::string engram_dir; // if non-empty, load Engram tables from here instead of model_dir
  std::string kernel_dir = default_kernel_dir();
  std::string engram_meta_bin = "build/engram_meta.bin";
  int max_seqs = 8;
  int max_seq_len = 32768;
  int max_prefill_t = 512;
  int load_threads = 8;
  int load_layers = Config::NUM_LAYERS;
  bool load_head = true;
  bool enable_engram = true;
  size_t engram_lru_mib = 512;
  bool use_graph = true;
  int dspark_k = 0; // 0 = disabled (saves ~3.55 GiB); 1..5 = load draft/mtp_00..02
  int ced_tail = -1; // -1 = read DSV41_CED_TAIL env (default 256); 0 = full-40L exact
  bool vision_resident = false; // false = load the vision tower per request; true = keep its 926 MiB loaded

  // Phase 3A: SSD-streamed K3Plus (3.125 bpw) expert cache + Layer-First prefill options
  std::string moe_streaming_mode = "auto"; // "auto" | "on" | "off"
  double expert_cache_gb = 0.0;            // 0 = auto (MemAvailable - headroom_gb)
  double headroom_gb = 6.0;                // host OS + scratch safety headroom (GiB)
  float pool_a_frac = 0.57f;               // Pool A (K3/K3, 25 layers) fraction of expert cache bytes
  std::vector<std::string> packed_dirs;    // --packed-dirs (1..8 stripe dirs containing k3p_index.bin)
  int io_qd = 64;                          // io_uring queue depth for HtrExpertCache
  std::string load_hot_experts;            // optional preload hot-expert list on boot
  std::string save_hot_experts;            // optional save hot-expert list on shutdown
  bool spec_shed = true;                   // dynamic DSpark shedding on cold MoE miss bursts
  int spec_miss_budget = 24;               // avg misses/tok threshold for DSpark shedding
  int super_chunk_t = 32768;               // Layer-First super-block size (tokens)
  int vision_max_tokens = 1024;            // runtime --vision-max-tokens (default 1024)
  std::string crystal_moe_prefetch_bin;    // optional CMP2 Crystal C_moe_prefetch binary
};

// Optional per-stage FP64 verification dump callback.
using RoutingTraceCb = std::function<void(int layer, int T, const int32_t* topk_idx)>;
using StageDumpHook = std::function<void(
    int layer, const char* stage, const void* host_ptr, int T, int dim, bool is_f32)>;

class Dsv41DSpark;
struct DSparkDraftJob;
class Dsv41NpuSharedExpert;
struct KvPage128;

struct WinKvSnapshot {
  int num_layers = 0; // 20 (encoder L00..L19) or 40 (full L00..L39)
  std::vector<uint8_t> data; // num_layers * win_kv_slot_bytes()
  int dspark_layers = 0; // 0 or active DSpark draft layers (<= 3)
  std::vector<uint8_t> dspark_data; // dspark_layers * SLIDING_WINDOW * HEAD_DIM * 2 B (<= 384 KiB)
};

// DeepSeek-V4.1-Flash HTR-W1.1 engine over HRX/Loom.
// Phase 1: single-stream prefill/decode with exact Engram, Compressor, Indexer, mHC, MoE.
// Phase 2: multi-slot continuous batching (max_seqs=1..48), 3-segment HrxGraph, DSpark-5.
class Dsv41Engine {
 public:
  Dsv41Engine();
  ~Dsv41Engine();
  Dsv41Engine(const Dsv41Engine&) = delete;
  Dsv41Engine& operator=(const Dsv41Engine&) = delete;

  void init(const htr::HrxContext& ctx, const Dsv41EngineOptions& opts);
  void reset_kv();

  // ---- Phase 1 single-stream API (operates on slot 0) ----
  void forward(const int32_t* tokens, int T, int start_pos,
               bool compute_logits, float* out_logits,
               const StageDumpHook& hook = {});
  void prefill(const std::vector<int32_t>& prompt_tokens, float* out_logits = nullptr,
               const StageDumpHook& hook = {});
  int32_t decode_step(int32_t token, float* out_logits = nullptr,
                      const StageDumpHook& hook = {});
  int32_t argmax_logits() const;

  // ---- Phase 2 multi-slot continuous batching + HrxGraph + DSpark-5 API ----
  void reset_slot(int slot);
  void rollback_slot(int slot, int n_tokens);
  int slot_pos(int slot) const;

  // Prefill prompt into `slot`, writing final-token logits into out_logits[VOCAB_SIZE] if non-null.
  void prefill_slot(int slot, const int32_t* tokens, int T, float* out_logits = nullptr,
                    std::atomic<bool>* cancelled = nullptr);

  // Prefix-cached KV page export/import & resume-prefill API (Block-128 KvPage128).
  void export_kv_page(int slot, int block_idx, KvPage128* dst) const;
  // Load cached pages into a slot. Without `win_snap`, prefill has to continue from `resume_at` (a block start, at least
  // kReplayTokens before prefix_len): replaying those tokens rebuilds the sliding window, and the cached KV stays as is.
  static constexpr int kReplayTokens = 128;
  void import_kv_pages(int slot, const std::vector<const KvPage128*>& pages,
                       const int32_t* prefix_tokens, int prefix_len,
                       const WinKvSnapshot* win_snap, int resume_at = -1);
  void capture_win_kv(int slot, int num_layers, WinKvSnapshot& dst) const;
  void prefill_slot_from_prefix(int slot, const int32_t* tokens, int T,
                                int prefix_len, bool has_full_win40,
                                float* out_logits = nullptr,
                                std::atomic<bool>* cancelled = nullptr,
                                int enc_checkpoint_pos = -1,
                                WinKvSnapshot* out_enc_win20 = nullptr,
                                WinKvSnapshot* out_end_win = nullptr);

  // Batched multi-prompt prefill: concatenates B independent prompts into shared dense+MoE
  // forward pass(es) (chunked at max_t_), running per-slot attention/KV/compressor per prompt.
  // Resets each slot[b] first, sets slot_pos(slots[b]) = lens[b], writes final-token logits
  // to out_logits_batch[b * VOCAB_SIZE] (if non-null).
  // One prefill step over several prompts, each at its own position. Total tokens must fit max_prefill_t.
  struct PrefillItem {
    int slot = 0;
    const int32_t* tokens = nullptr;  // first token of this step
    int pos0 = 0;
    int len = 0;
    int lookahead = 0;                // tokens after len that the next step will need
    bool last = false;                // this step ends the prompt
    bool all_layers = false;          // short remainder after a full-window cache hit
    float* out_logits = nullptr;      // written when last
  };
  void prefill_step(const PrefillItem* items, int n);
  int prefill_tail_len() const;
  static constexpr int kMinPrefillSlice = 128;
  static constexpr int kMinSharedRows = 64;  // a lone prompt this long already uses the kernels of a shared step
  int min_shared_prompt() const;
  // Tokens to take now from a prompt with rem tokens left at pos0, given room in this step (0 = wait).
  int prefill_slice(int pos0, int rem, int room) const;
  // Same, for callers that cannot wait: always takes at least one token.
  int prefill_chunk(int pos0, int rem, int room) const;
  int max_prefill_t() const { return max_t_; }

  void prefill_batch_slots(const int* slots,
                           const int32_t* const* tokens,
                           const int* lens,
                           int B,
                           float* out_logits_batch,
                           std::atomic<bool>* const* cancelled_batch = nullptr);

  // Batched 1-token decode across `B` active slots (`slots[0..B-1]`, `toks[0..B-1]`).
  // Writes out_logits_batch[b * VOCAB_SIZE .. (b+1) * VOCAB_SIZE) if non-null.
  void decode_batch(const int* slots, const int32_t* tokens, int B,
                    float* out_logits_batch = nullptr);

  // Zero-copy GPU batched argmax variant (writes out_ids[0..B-1], skips 8 MiB logits D2H).
  void decode_batch_argmax(const int* slots, const int32_t* tokens, int B,
                           int32_t* out_ids);

  // Zero-copy GPU batched Philox Gumbel-argmax variant (T>0, top_k==0, top_p>=0.9999).
  // Copies 32 B/row params H2D and 4 B/row out_ids D2H; skips 7.89 MiB @ B=16 logits D2H.
  bool has_batch_gumbel() const { return htr_.has_gumbel_argmax(); }
  void decode_batch_gumbel(const int* slots, const int32_t* tokens,
                           const HtrW11Kernels::GumbelArgmaxParams* params,
                           int B, int32_t* out_ids);

  // Single-pass speculative/Deep-SAM verify of `K_plus_1` tokens on `slot` (1 <= K_plus_1 <= 48).
  // Writes out_logits_k1[i * VOCAB_SIZE .. (i+1) * VOCAB_SIZE) for all i in [0..K_plus_1).
  // Set defer_dspark_seed=true when caller invokes dspark_seed_after_verify() after rollback.
  void verify_slot(int slot, const int32_t* tokens, int K_plus_1, float* out_logits_k1,
                   bool defer_dspark_seed = false);

  // Exact WMMA tree verification for T in [1..16] nodes (node 0 = root at depth 0, parents[0] = -1).
  // Does not mutate KV/engram/cur_pos until commit_tree_path() is called with winning path [0..L-1].
  void verify_tree_slot(int slot, const int32_t* tokens, const int32_t* parents,
                        const int32_t* depths, int T, float* out_logits_t);
  void commit_tree_path(int slot, const int32_t* tokens, const int32_t* path_nodes, int L,
                        int* out_win_pos = nullptr, WinKvSnapshot* out_win40 = nullptr);

  // Propose up to `K` (1..5) draft tokens + confidences using DSpark-5 (returns actual count proposed).
  int dspark_draft_slot(int slot, int32_t last_tok, int K,
                        int32_t* draft_toks, float* draft_conf);
  int dspark_draft_slot_dice(int slot, int32_t last_tok, int K,
                             const htr::SamplingParams& sp,
                             uint32_t seed_lo, uint32_t seed_hi, uint32_t draft_pos0,
                             htr::SparseProbs& probs, htr::SamplerScratch& scratch,
                             int32_t* draft_toks, float* draft_conf,
                             uint32_t branch_id = 0u);

  // Draft for several chats at once. Fills each job's toks and conf; main_pos is set here.
  void dspark_draft_batch(DSparkDraftJob* jobs, int n, htr::SparseProbs& probs, htr::SamplerScratch& scratch);

  // post-verify DSpark KV seed (accepted+1 only) + FrSpec OOV tracker.
  void dspark_seed_after_verify(int slot, int accepted_plus_1);
  void dspark_note_emitted_token(int slot, int32_t tok);

  // Single-pass fused ragged batched speculative verify (T = sum(lens),
  // e.g. B=2..4, K=3 -> T=8..16 t16_soa WMMA sweet spot).
  void verify_batch(const int* slots, const int32_t* const* toks, const int* lens,
                    int B, float* out_logits, bool defer_dspark_seed = false);

  // Sarathi YOCO-split chunked prefill + decode piggybacking.
  // L00..L19 (+ L20 comp) runs [chunk_t | n_dec]; L20..L39 runs only n_dec (+ final chunk ced_tail).
  void step_mixed_yoco(const int* pf_slots, const int32_t* const* pf_toks,
                       const int* pf_pos, const int* pf_lens, const int* pf_is_last,
                       int n_pf, float* out_pf_logits,
                       const int* dec_slots, const int32_t* dec_toks, int n_dec,
                       float* out_dec_logits,
                       uint64_t* out_pf_ns = nullptr);

  static constexpr int kMaxCedTail = 256;
  void set_ced_tail(int n);
  void set_super_chunk_t(int n) { opts_.super_chunk_t = n; }
  void set_routing_trace_cb(RoutingTraceCb cb) { routing_trace_cb_ = std::move(cb); }
  int ced_tail() const { return ced_tail_; }

  int current_pos() const { return slot_pos(0); }
  int max_seqs() const { return max_seqs_; }
  int max_seq_len() const { return opts_.max_seq_len; }
  bool engram_ready() const { return engram_.ready(); }
  uint64_t engram_lru_hits() const { return engram_.lru_hits(); }
  uint64_t engram_lru_misses() const { return engram_.lru_misses(); }
  void prefetch_engram_drafts(int slot, int32_t cur_tok, const int32_t* drafts, int n_drafts);
  bool vision_ready() const { return vision_ && vision_->ready(); }
  bool vision_resident() const { return vision_ && vision_->is_resident(); }
  bool dspark_ready() const;
  int dspark_active_layers() const;
  Dsv41DSpark* dspark_raw() { return dspark_.get(); }
  bool npu_shared_ready() const;
  void npu_touch() const;  // a request arrived: start waking the NPU (any thread)
  bool graph_enabled() const { return opts_.use_graph || (moe_streaming_ && !std::getenv("DSV41_NO_STREAMING_GRAPH")); }
  bool moe_streaming() const { return moe_streaming_; }
  HtrExpertCache* expert_cache() { return moe_streaming_ ? &expert_cache_ : nullptr; }
  const HtrExpertCache* expert_cache() const { return moe_streaming_ ? &expert_cache_ : nullptr; }
  int recommended_dspark_k(int base_k) const;
  float ema_moe_misses_per_tok() const { return ema_moe_misses_per_tok_; }
  void save_hot_experts_now() const;

  // Image input. Patches come from Dsv41Vision::preprocess_source().
  std::vector<EncodedVisionImage> encode_vision_patches(
      const std::vector<PreparedVisionPatches>& patches,
      std::atomic<bool>* cancelled = nullptr);
  void prefill_slot_vl(int slot,
                       const int32_t* tokens,
                       const int8_t* token_types,
                       const std::vector<EncodedVisionImage>& images,
                       int total_len,
                       float* out_logits,
                       std::atomic<bool>* cancelled = nullptr);
  // Prefix-resumable VL prefill: `images[i]` may be nullptr for images lying wholly in [0, prefix_len).
  void prefill_slot_vl_from_prefix(int slot,
                                   const int32_t* tokens,
                                   const int8_t* token_types,
                                   const std::vector<const EncodedVisionImage*>& images,
                                   int total_len,
                                   int prefix_len,
                                   bool has_full_win40,
                                   float* out_logits,
                                   std::atomic<bool>* cancelled = nullptr,
                                   int enc_checkpoint_pos = -1,
                                   WinKvSnapshot* out_enc_win20 = nullptr,
                                   WinKvSnapshot* out_end_win = nullptr);
  const Dsv41Weights& weights() const { return weights_; }
  const Dsv41EngineOptions& options() const { return opts_; }
  const htr::HrxContext& context() const { return *ctx_; }
  Dsv41OpsHrx& ops() { return ops_; }
  HtrW11Kernels& htr_kernels() { return htr_; }
  const htr::HrxBuffer& rope_freq(int idx) const { return b_cos_[idx]; }

 private:
  struct SlotState {
    int cur_pos = 0;
    // After a resume without a saved window: first position the window holds, for L00..L19 and for L20..L39.
    int win_first[2] = {0, 0};
    int cached_kv = 0;  // compressed KV up to here came from the cache; replaying those tokens must not replace it
    std::vector<int64_t> engram_hist; // compressed token IDs for Engram N-gram hashing
  };

  // Earlier window rows a step at `pos` can attend to.
  int window_rows(int slot, int layer, int pos) const {
    const int first = slots_[static_cast<size_t>(slot)].win_first[layer < 20 ? 0 : 1];
    return std::max(0, std::min(pos - first, Config::SLIDING_WINDOW - 1));
  }
  // How many of the `count` compressed entries from `first` on are already in place from the cache.
  int cached_entries(int slot, int first, int count, int cr) const {
    return std::max(0, std::min(slots_[static_cast<size_t>(slot)].cached_kv / cr - first, count));
  }

  int comp_kv_cap(int kv_src) const {
    return (kv_src < 3) ? (max_comp_cap_ / 2 + 4) : max_comp_cap_;
  }
  size_t comp_kv_slot_bytes(int kv_src) const {
    return static_cast<size_t>(comp_kv_cap(kv_src)) * Config::COMP_KV_SLOT_BYTES;
  }
  size_t idx_k_slot_bytes(int kv_src) const {
    return static_cast<size_t>(comp_kv_cap(kv_src)) * Config::IDX_K_SLOT_BYTES;
  }
  static constexpr size_t comp_carry_slot_bytes() {
    // [2, HEAD_DIM] F32 per slot so k_comp_cr2_step_batched indexes slot*2*D + (pos&1)*D.
    return static_cast<size_t>(2 * Config::HEAD_DIM) * sizeof(float);
  }
  static constexpr size_t win_kv_slot_bytes() {
    return static_cast<size_t>(Config::SLIDING_WINDOW) * Config::HEAD_DIM * sizeof(uint16_t);
  }

  void init_rope_freqs();
  void alloc_runtime_buffers();
  void alloc_slot_kv(SlotState& s);
  void ensure_graphs_slot0();
  void decode_batch_impl(const int* slots, const int32_t* tokens, int B,
                         float* out_logits_batch, int32_t* out_argmax_ids,
                         const HtrW11Kernels::GumbelArgmaxParams* gumbel_params = nullptr);
  void forward_chunk_slot(int slot, const int32_t* tokens, int T, int start_pos,
                          bool compute_logits, bool all_logits, float* out_logits,
                          const StageDumpHook& hook);
  void forward_layer_slot(int slot, int l, int T, int start_pos,
                          bool use_engram_stage, const StageDumpHook& hook,
                          bool skip_l20_comp_write = false,
                          bool stop_before_moe = false);
  void prefetch_streaming_moe_after_router(int l, int T, bool is_prefill_chunk, hrx_event_t route_ev = nullptr);
  void dispatch_streaming_moe(int l, int T, bool skip_rht_x,
                              bool is_prefill_chunk, bool overwrite_y,
                              bool use_prefill_groups,
                              bool skip_combine = false);
  void finish_streaming_step(bool is_decode_step, int n_toks);
  bool prefill_slot_streaming_layer_first(
      int slot, const int32_t* tokens, int T, int prefix_len,
      int eff_ced_tail, const std::vector<int64_t>& comp_ids, int comp_base,
      std::atomic<bool>* cancelled,
      int enc_checkpoint_pos, WinKvSnapshot* out_enc_win20);
  struct SharedSeq { int slot, t_off, len, pos0; };
  void compress_l20(int slot, int pos0, int T, int t_off);
  void shared_attention(int l, const SharedSeq& q, bool tail);
  void forward_shared(const std::vector<SharedSeq>& seqs, int total_T, int l0, int l1, bool tail);
  void forward_layer_range_slot(int slot, int l0, int l1, int T, int start_pos,
                                bool use_engram_l0, const StageDumpHook& hook,
                                bool skip_l20_comp_write = false);
  void push_slot_engram_hist(int slot, const int32_t* tokens, int T);

  const htr::HrxContext* ctx_ = nullptr;
  Dsv41EngineOptions opts_;
  Dsv41OpsHrx ops_;
  HtrW11Kernels htr_;
  Dsv41Weights weights_;
  EngramReader engram_;
  std::unique_ptr<Dsv41Vision> vision_;
  std::unique_ptr<Dsv41DSpark> dspark_;
  std::unique_ptr<Dsv41NpuSharedExpert> npu_sh_;

  int max_seqs_ = 1;
  int max_t_ = 512;
  int max_comp_cap_ = 4100;
  int idx_strip_ = 512;
  int idx_q_cap_ = 512;
  std::vector<SlotState> slots_;
  // Contiguous multi-slot KV pools (0 extra VRAM vs per-slot allocations).
  std::vector<htr::HrxBuffer> win_kv_pool_;    // [NUM_LAYERS] of [max_seqs_, WIN, HD] BF16
  std::array<htr::HrxBuffer, 4> comp_kv_pool_;      // [4] of [max_seqs_, comp_kv_cap(k), 288] U8
  std::array<htr::HrxBuffer, 4> idx_k_pool_;        // [4] of [max_seqs_, comp_kv_cap(k), 68] U8
  std::array<htr::HrxBuffer, 3> comp_carry_kv_pool_; // [3] of [max_seqs_, 2, HEAD_DIM] F32
  std::array<htr::HrxBuffer, 3> comp_carry_sc_pool_; // [3] of [max_seqs_, 2, HEAD_DIM] F32
  htr::HrxBuffer comp_idxs_pool_;                   // [max_seqs_, INDEX_TOPK] I32 (host-mapped)

  // 3-segment HrxGraph for slot 0 B=1 decode (L00 | L01..L13 | L14..L39+head)
  bool graphs_ready_ = false;
  int graph_pos_ = -1;
  htr::HrxGraph graph_seg0_;
  htr::HrxGraph graph_seg1_;
  htr::HrxGraph graph_seg2_;

  // Table-free FP64 Cody-Waite RoPE frequencies (32 doubles = 256 B each)
  htr::HrxBuffer b_cos_[2];

  // Shared activation & scratch buffers (sized for max(max_prefill_t, max_seqs, 48))
  htr::HrxBuffer b_h_;
  htr::HrxBuffer b_x_;
  htr::HrxBuffer b_sub_;
  htr::HrxBuffer b_mhc_pmix_;
  htr::HrxBuffer b_mhc_pss_;
  htr::HrxBuffer b_mhc_pre_;
  htr::HrxBuffer b_mhc_pre_next_;
  htr::HrxBuffer b_mhc_id_pre_;
  htr::HrxBuffer b_mhc_post_;
  htr::HrxBuffer b_mhc_comb_;
  htr::HrxBuffer b_qr_;
  htr::HrxBuffer b_q_;
  htr::HrxBuffer b_kv_;
  htr::HrxBuffer b_attn_o_;
  htr::HrxBuffer b_oa_;
  htr::HrxBuffer b_eng_in_;
  htr::HrxBuffer b_eng_kv_;
  htr::HrxBuffer b_comp_kv_f32_;
  htr::HrxBuffer b_comp_sc_f32_;
  htr::HrxBuffer b_comp_lat_;
  htr::HrxBuffer b_idx_k_tmp_;
  htr::HrxBuffer b_idx_q_;
  htr::HrxBuffer b_idx_w_;
  htr::HrxBuffer b_idx_scores_;
  htr::HrxBuffer b_cand_mask_;
  htr::HrxBuffer b_comp_idxs_;
  htr::HrxBuffer b_rlogits_;
  htr::HrxBuffer b_topk_idx_;
  htr::HrxBuffer b_topk_w_;
  htr::HrxBuffer b_sh_gate_;
  htr::HrxBuffer b_sh_up_;
  htr::HrxBuffer b_sh_mid_;
  htr::HrxBuffer b_ffn_acc_;
  htr::HrxBuffer b_final_x_;
  htr::HrxBuffer b_logits_;
  htr::HrxBuffer b_argmax_;
  htr::HrxBuffer b_last_main_h_; // [max_t_, HIDDEN_SIZE] BF16 saved for DSpark-5 conditioning

  // HTR-W1.1 kernel scratch
  htr::HrxBuffer b_arena_;  // Single lifetime-colored static scratch arena
  htr::HrxBuffer b_htr_sx_;
  htr::HrxBuffer b_moe_xrot_;
  htr::HrxBuffer b_moe_mid_;
  htr::HrxBuffer b_moe_h_;
  htr::HrxBuffer b_moe_out_;

  // CED L20..L39 decoder-tail stash ([kMaxCedTail, HC_DIM] BF16 = 10 MiB)
  int ced_tail_ = 128;
  RoutingTraceCb routing_trace_cb_;
  bool l39_shortcut_ = true;  // without a draft model, a lone prompt computes only its last token in L39
  int ced_stash_len_ = 0;
  htr::HrxBuffer b_ced_stash_h_;
  htr::HrxBuffer b_ced_stash_pre_;

  // Phase 3A: SSD-streamed K3Plus runtime state (untouched when moe_streaming_ == false)
  bool moe_streaming_ = false;
  NvmeIoArbiter io_arbiter_;
  HtrExpertCache expert_cache_;
  CrystalMoePrefetcher crystal_prefetch_;
  std::vector<HtrExpertReq> streaming_pinned_prev_;
  std::vector<HtrExpertReq> streaming_pinned_cur_;
  int streaming_prefetched_layer_ = -1;
  bool streaming_prefetched_all_hit_ = false;
  int step_moe_misses_ = 0;
  float ema_moe_misses_per_tok_ = 0.0f;
  // Reusable host-mapped K3P prefill group-plan + scatter-add buffers
  htr::HrxBuffer b_k3p_grp_e_;
  htr::HrxBuffer b_k3p_grp_off_;
  htr::HrxBuffer b_k3p_grp_cnt_;
  htr::HrxBuffer b_k3p_ssl_;
  htr::HrxBuffer b_k3p_stk_;
  htr::HrxBuffer b_k3p_ngrp_;
  htr::HrxBuffer b_k3p_d8_lsl_;
  htr::HrxBuffer b_k3p_d8_topk_;
  // 16 KiB host-mapped Hit/Miss split decode plan buffer (Wave 5B HBM overlap)
  htr::HrxBuffer b_dec_hbm_plan_;
  // 1.77 MiB device-only scratch_mid for Wave 5B HBM Pass B (avoids b_moe_mid_[22..23] vs b_moe_out_[24..25] arena alias!)
  htr::HrxBuffer b_dec_hbm_mid_;
  htr::HrxBuffer b_k3p_sc_tok_ids_;
  htr::HrxBuffer b_k3p_sc_tok_off_;
  htr::HrxBuffer b_k3p_sc_tok_cnt_;
  htr::HrxBuffer b_k3p_sc_pair_idx_;
  htr::HrxBuffer b_k3p_sc_pair_w_;
};

}  // namespace dsv41
