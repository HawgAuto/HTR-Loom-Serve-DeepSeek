#pragma once

#include "dsv41_config.hpp"
#include "dsv41_ops_hrx.hpp"
#include "dsv41_weights.hpp"
#include "hrx_ctx.hpp"
#include "htr_w11_kernels.hpp"
#include "sampler.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

// Host-mapped device metadata packet for zero-sync / 1-graph DSpark drafting.
struct alignas(8) DSparkDraftMeta {
  int32_t main_pos = 0;
  int32_t rope_pos = 0;
  int32_t last_tok = 0;
  uint32_t seed_lo = 0;
  uint32_t seed_hi = 0;
  uint32_t branch_id = 0;
  float inv_t = 0.0f;       // offset 24 (u32[6]): 1 / draft temperature, 0 = greedy
  float tree_inv_t = 0.0f;  // offset 28 (u32[7]): 1 / tree sampling temperature, 0 = greedy
  float tree_top_p = 1.0f;  // offset 32 (u32[8])
  float tree_min_p = 0.0f;  // offset 36 (u32[9])
  int32_t tree_top_k = 0;   // offset 40 (u32[10])
  uint32_t tree_pos0 = 0;   // offset 44 (u32[11])
};
static_assert(offsetof(DSparkDraftMeta, inv_t) == 24, "the kernels read DSparkDraftMeta by offset");
static_assert(offsetof(DSparkDraftMeta, tree_inv_t) == 28 && sizeof(DSparkDraftMeta) <= 64, "DSparkDraftMeta tree offsets");

// One chat's request in a draft batch.
struct DSparkDraftJob {
  int slot = 0;
  int32_t last_tok = 0;
  int main_pos = 0;
  int K = 0;                                  // drafts wanted, 1..DSPARK_BLOCK_SIZE
  const htr::SamplingParams* sp = nullptr;    // null = greedy
  uint32_t seed_lo = 0, seed_hi = 0, pos0 = 0, branch_id = 0;
  int32_t* toks = nullptr;                    // out: K drafts
  float* conf = nullptr;                      // out: chance each draft is right when those before it are
};

// How a chat picks its drafts. sp must already hold the draft temperature; null = greedy.
struct DraftSampling {
  const htr::SamplingParams* sp = nullptr;
  uint32_t seed_lo = 0, seed_hi = 0, pos0 = 0, branch_id = 0;
};

// The eight best tokens for one place in a draft tree, best first, with their log probabilities.
struct DraftTop8 {
  std::array<int32_t, 8> id{};
  std::array<float, 8> lp{};
};

// DSpark-5 HTR-W1.1 speculative drafter (1..3 MTP layers, 128E MoE top-3, FrSpec-16K+512dyn Q4
// GL2-resident Markov head, zero-copy FrSpec-16K lm_head slice, async GPU rollback, GPU DICE).
// Encapsulates all DSpark runtime buffers (zero overhead when opts_.dspark_k == 0).
class Dsv41DSpark {
 public:
  static constexpr int kFrSpecBase = 16384;  // exact 256 x 64-row Wave32-SoA blocks
  static constexpr int kFrSpecDyn = 512;
  static constexpr int kFrSpecMaxHot = kFrSpecBase + kFrSpecDyn;  // 16,896 (2.32 MiB Q4 g32)
  static constexpr int kMaxDraftChats = 4;  // chats drafted in one pass
  static constexpr int kMarkovGroups = Config::DSPARK_MARKOV_RANK / 32;  // 8 groups of 32

  Dsv41DSpark() = default;

  void init(const htr::HrxContext& ctx,
            const std::string& ops_hsaco_path,
            const Dsv41Weights& weights,
            int max_seqs);

  bool ready() const { return ready_; }
  bool fast_kernels_ready() const { return mod_fast_loaded_; }
  bool frspec_ready() const { return frspec_ready_; }
  int active_layers() const { return active_layers_; }
  int max_seqs() const { return max_seqs_; }
  uint64_t runtime_bytes() const { return runtime_bytes_; }
  void set_frspec_disabled(bool v) { frspec_disabled_ = v; }
  bool frspec_disabled() const { return frspec_disabled_; }
  void set_prediction_carry(const uint16_t* carry_bf16_4xD, float alpha) {
    carry_bf16_ = carry_bf16_4xD;
    carry_alpha_ = alpha;
  }
  const float* last_mtp_logits() const {
    return static_cast<const float*>(b_mtp_logits_.host_ptr());
  }
  const uint16_t* last_sub_bf16() const {
    return static_cast<const uint16_t*>(b_sub_.host_ptr());
  }
  const uint16_t* last_x_bf16() const {
    return static_cast<const uint16_t*>(b_x_.host_ptr());
  }
  htr::HrxBuffer& main_hiddens_buf_mut() { return b_main_hiddens_; }
  // Draft tree: runs the draft model once and fills out[0..K-1], where out[i] follows the best token of out[i - 1].
  // The GPU does all of it in one go.
  bool draft_tree_chain(const htr::HrxContext& ctx,
                        const Dsv41OpsHrx& ops,
                        const HtrW11Kernels& htr,
                        const Dsv41Weights& weights,
                        int slot, int32_t last_tok, int main_pos, int K,
                        const htr::HrxBuffer& cos0,
                        const DraftSampling& how, DraftTop8* out);
  // The same for another token at place `step` of the tree that draft_tree_chain started.
  DraftTop8 draft_tree_branch(const htr::HrxContext& ctx, const Dsv41Weights& weights,
                              int step, int32_t prev_tok, const DraftSampling& how);

  // Async/invariant reset & rollback (no host std::memset stall on win_kv_ by default).
  void reset_slot(int slot);
  void rollback_slot(int slot, int n_tokens);
  void reset_slot_async(const htr::HrxContext& ctx, int slot);
  void rollback_slot_async(const htr::HrxContext& ctx, int slot, int n_tokens);
  int slot_pos(int slot) const {
    return (slot >= 0 && slot < max_seqs_) ? slot_pos_[static_cast<size_t>(slot)] : 0;
  }
  void capture_win_kv(int slot, int& out_layers, std::vector<uint8_t>& dst) const;
  bool restore_win_kv(int slot, int prefix_len, int num_layers, const std::vector<uint8_t>& src);
  void reset_all();

  // Track emitted target tokens for automatic FrSpec-16K high-ID OOV fallback (>=10/32 OOV).
  void note_emitted_token(int slot, int32_t tok);
  bool frspec_oov_fallback(int slot) const;

  // Capture hc_mean(h_bf16) at entry of DSPARK_TARGET_LAYERS ({37, 38, 39}).
  // Saves only the trailing min(T, max_mh_rows_) rows (128-slot ring bound).
  // A shared step passes each sequence's first row and its own place in `dst`.
  void capture_main_h(const htr::HrxContext& ctx,
                      const htr::HrxBuffer& h_bf16,
                      int T, int ti_slot, int row0 = 0,
                      const htr::HrxBuffer* dst = nullptr, size_t dst_off = 0);

  // Project captured main_hiddens through main_proj + main_norm + active_layers_ x wkv/kv_norm/rope
  // and write into slot's 128-slot sliding ring win_kv[slot][0..active_layers_-1].
  void seed_slot_kv(const htr::HrxContext& ctx,
                    const Dsv41OpsHrx& ops,
                    const HtrW11Kernels& htr,
                    const Dsv41DSparkWeights& ds,
                    int slot, int count, int start_pos,
                    const htr::HrxBuffer& cos0,
                    int src_row_off = 0);

  // Draft for several chats at once: the layers and the head read their weights once for all of them.
  // probs and scratch are only needed when a chat samples with top_k or top_p.
  void draft_batch(const htr::HrxContext& ctx,
                   const Dsv41OpsHrx& ops,
                   const HtrW11Kernels& htr,
                   const Dsv41Weights& weights,
                   const DSparkDraftJob* jobs, int n,
                   const htr::HrxBuffer& cos0,
                   htr::SparseProbs* probs, htr::SamplerScratch* scratch);

  // Propose up to K (1..5) greedy draft tokens + confidence scores for `slot`.
  int draft_slot(const htr::HrxContext& ctx,
                 const Dsv41OpsHrx& ops,
                 const HtrW11Kernels& htr,
                 const Dsv41Weights& weights,
                 int slot, int32_t last_tok, int main_pos, int K,
                 const htr::HrxBuffer& cos0,
                 int32_t* draft_toks, float* draft_conf);

  // Exact TVD=0 DICE (Philox Gumbel-Max coupled) drafter for T > 0 probabilistic mode.
  // branch_id defaults to 0 for backward compatibility with existing callers; pass immutable
  // per-stream branch_id for compaction-invariant DiceTokKey coupling.
  int draft_slot_dice(const htr::HrxContext& ctx,
                      const Dsv41OpsHrx& ops,
                      const HtrW11Kernels& htr,
                      const Dsv41Weights& weights,
                      int slot, int32_t last_tok, int main_pos, int K,
                      const htr::HrxBuffer& cos0,
                      const htr::SamplingParams& sp,
                      uint32_t seed_lo, uint32_t seed_hi, uint32_t draft_pos0,
                      htr::SparseProbs& probs, htr::SamplerScratch& scratch,
                      int32_t* draft_toks, float* draft_conf,
                      uint32_t branch_id = 0u);

 private:
  void init_frspec_markov_q4(const htr::HrxContext& ctx, const Dsv41Weights& weights);
  void init_markov_q8(const Dsv41DSparkWeights& ds);
  void init_markov_q4(const Dsv41DSparkWeights& ds);
  void dispatch_top8(const htr::HrxContext& ctx, int step, const DraftSampling& how, const htr::HrxBuffer* logits_buf = nullptr);
  DraftTop8 read_top8(int step, bool greedy) const;
  void dispatch_zero_win_kv(const htr::HrxContext& ctx, int slot, int start_row, int clear_cnt);

  bool ready_ = false;
  bool mod_fast_loaded_ = false;
  bool frspec_ready_ = false;
  bool frspec_contiguous_ = false;
  bool host_memset_fallback_ = false;
  bool frspec_disabled_ = true;  // Default FullVocab BF16 (avoids FrSpec-16K 23% OOV penalty)
  float draft_tau_ = 0.80f;      // Draft logit sharpening for T>0 DICE/tree (DSV41_DSPARK_TAU)
  const uint16_t* carry_bf16_ = nullptr;
  float carry_alpha_ = 0.0f;
  int active_layers_ = Config::NUM_DRAFT_LAYERS;
  int max_seqs_ = 1;
  int max_mh_rows_ = Config::SLIDING_WINDOW;
  uint64_t runtime_bytes_ = 0;
  uint32_t meta_ring_idx_ = 0;
  const htr::HrxContext* ctx_ = nullptr;

  htr::HrxModule mod_ops_;
  htr::HrxModule mod_fast_;
  std::vector<uint16_t> noise_emb_;  // [HIDDEN_SIZE] BF16 cached DSPARK_NOISE_TOKEN_ID embedding

  // Per-slot sliding window KV rings (BF16 [128, 512] x active_layers_ <= 384 KiB/slot)
  std::vector<std::array<htr::HrxBuffer, Config::NUM_DRAFT_LAYERS>> win_kv_;
  std::vector<int> slot_pos_;
  std::vector<uint32_t> oov_hist_;   // sliding 32-token bitmask of non-FrSpec emitted tokens
  std::vector<uint8_t> oov_mode_;    // hysteresis state per slot (0=FrSpec, 1=full vocab)
  std::vector<uint8_t> is_hot_lut_;  // [VOCAB_SIZE] membership table for O(1) OOV tracking
  int frspec_dyn_cursor_ = 0;

  // Double-buffered host-mapped draft metadata + last token embedding (0 extra sync before draft).
  std::array<htr::HrxBuffer, 2> b_draft_meta_;  // DSparkDraftMeta per chat
  std::array<htr::HrxBuffer, 2> b_last_emb_;    // BF16 [chats, HIDDEN_SIZE] each
  htr::HrxBuffer b_noise_emb_;                  // BF16 [HIDDEN_SIZE]

  // FrSpec-16K+512dyn Q4 (g32 F16 scales) GL2-resident markov_head (2.32 MiB total).
  htr::HrxBuffer b_mkv_q_u4_;     // U32 [16896, 32] (2.06 MiB)
  htr::HrxBuffer b_mkv_q_sc_;     // F16 [16896, 8]  (0.26 MiB)
  htr::HrxBuffer b_mkv_hot_ids_;  // I32 [16896]     (66 KiB)
  int frspec_n_hot_ = 0;

  // Shared staging & draft scratch buffers. B = 5 rows for each chat drafted together.
  htr::HrxBuffer b_zero_bail_;     // 64 B all-zero bail flag for k_hc_mean_strided
  htr::HrxBuffer b_main_hiddens_;  // BF16 [max_mh_rows_, 3 * HIDDEN_SIZE]
  htr::HrxBuffer b_main_x_;        // BF16 [8, HIDDEN_SIZE]
  htr::HrxBuffer b_kv_seed_;       // BF16 [8, HEAD_DIM]

  htr::HrxBuffer b_mtp_h_;         // BF16 [B, HC_DIM]
  htr::HrxBuffer b_x_;             // BF16 [B, HIDDEN_SIZE]
  htr::HrxBuffer b_sub_;           // BF16 [B, HIDDEN_SIZE]
  htr::HrxBuffer b_mhc_pmix_;      // F32  [B, HC_MIX * 40]
  htr::HrxBuffer b_mhc_pss_;       // F32  [B, 40]
  htr::HrxBuffer b_mhc_pre_;       // F32  [B, HC_MULT]
  htr::HrxBuffer b_mhc_pre_next_;  // F32  [B, HC_MULT]
  htr::HrxBuffer b_mhc_id_pre_;    // F32  [B, HC_MULT] constant [1,0,0,0]
  htr::HrxBuffer b_mhc_post_;      // F32  [B, HC_MULT]
  htr::HrxBuffer b_mhc_comb_;      // F32  [B, HC_MULT * HC_MULT]

  htr::HrxBuffer b_qr_;            // BF16 [B, Q_LORA_RANK]
  htr::HrxBuffer b_q_;             // BF16 [B, NUM_HEADS * HEAD_DIM]
  htr::HrxBuffer b_kv_;            // BF16 [B, HEAD_DIM]
  htr::HrxBuffer b_attn_o_;        // BF16 [B, NUM_HEADS * HEAD_DIM]
  htr::HrxBuffer b_oa_;            // BF16 [B, O_GROUPS * O_LORA_RANK]

  htr::HrxBuffer b_rlogits_;       // F32  [B, DSPARK_N_EXPERTS]
  htr::HrxBuffer b_topk_idx_;      // I32  [B, DSPARK_TOP_K]
  htr::HrxBuffer b_topk_w_;        // F32  [B, DSPARK_TOP_K]
  htr::HrxBuffer b_sh_gate_;       // F32  [B, MOE_INTER_SIZE]
  htr::HrxBuffer b_sh_up_;         // F32  [B, MOE_INTER_SIZE]
  htr::HrxBuffer b_sh_mid_;        // BF16 [B, MOE_INTER_SIZE]
  htr::HrxBuffer b_ffn_acc_;       // F32  [B, HIDDEN_SIZE]

  htr::HrxBuffer b_mtp_logits_;    // F32  [B, VOCAB_SIZE]
  htr::HrxBuffer b_mtp_toks_;      // I32  [B + 1]
  htr::HrxBuffer b_mtp_margins_;   // F32  [B]
  htr::HrxBuffer b_mtp_confs_;     // F32  [B]
  htr::HrxBuffer b_tree_base_;     // F32  [5, VOCAB_SIZE] draft logits before the Markov head
  htr::HrxBuffer b_mkv_q8_;        // I8   [VOCAB_SIZE, 256] Markov head
  htr::HrxBuffer b_mkv_scale_;     // F32  [VOCAB_SIZE]
  htr::HrxBuffer b_mkv_full_q4_;   // U32  [VOCAB_SIZE, 32] Full-vocab MALL-resident Q4 Markov head (16.55 MiB)
  htr::HrxBuffer b_mkv_full_q4s_;  // F16  [VOCAB_SIZE, 8]  g32 scales (2.07 MiB)
  bool use_markov_q4_ = false;
  bool use_markov_q4_v2_ = false;
  bool has_single_graph_ops_ = false;
  bool has_tree_graph_ops_ = false;
  bool has_par_pick_conf_ = false;
  htr::HrxBuffer b_pick_v1_;
  htr::HrxBuffer b_pick_v2_;
  htr::HrxBuffer b_pick_i1_;
  htr::HrxBuffer b_row_max_;       // F32  [5] highest logit after the Markov head, chat 0
  htr::HrxBuffer b_cand_;          // I32  [VOCAB_SIZE] tokens worth a look
  htr::HrxBuffer b_cand_count_;    // I32  [5]
  htr::HrxBuffer b_top_ids_;       // I32  [5, 16]
  htr::HrxBuffer b_top_scores_;    // F32  [5, 16]

  htr::HrxBuffer b_htr_sx_;        // BF16/F16 scratch for HTR RHT-128
  htr::HrxBuffer b_htr_sy_;        // F32 scratch for HTR
  htr::HrxBuffer b_moe_xrot_;      // BF16 [B, HIDDEN_SIZE]
  htr::HrxBuffer b_moe_mid_;       // F32  [B * DSPARK_TOP_K, 2 * MOE_INTER_SIZE]
  htr::HrxBuffer b_moe_h_;         // BF16 [B * DSPARK_TOP_K, MOE_INTER_SIZE]
  htr::HrxBuffer b_moe_out_;       // F32  [B * DSPARK_TOP_K, HIDDEN_SIZE]

  // Position-independent HrxGraph DAGs (1..3 active draft layers, bridged by eager RoPE/attn/inv-RoPE),
  // one set per number of chats.
  struct DraftGraphs {
    bool ready = false;
    bool fused_mhc = false;
    bool frspec_mode = false;
    int active_layers = 0;
    htr::HrxGraph pre0, mid01, mid12;
    std::array<htr::HrxGraph, Config::DSPARK_BLOCK_SIZE + 1> post_head;
    std::array<bool, Config::DSPARK_BLOCK_SIZE + 1> post_ready{};
  };
  std::array<DraftGraphs, kMaxDraftChats> graphs_;

  // Wave 20B: Single-graph capture for n==1 (seed + all 3 layers + fused RoPE/Attn + lm_head in 1 launch).
  struct SingleDraftGraph {
    bool ready = false;
    bool fused_mhc = false;
    bool frspec_mode = false;
    int active_layers = 0;
    hrx_buffer_t cos0_handle = nullptr;
    htr::HrxGraph g;
  };
  std::vector<std::array<std::array<SingleDraftGraph, Config::DSPARK_BLOCK_SIZE + 1>, 2>> single_graphs_;
  struct TreeTailGraph {
    bool ready = false;
    htr::HrxGraph g;
  };
  std::array<std::array<TreeTailGraph, Config::DSPARK_BLOCK_SIZE + 1>, 2> tree_tail_graphs_;

  bool run_backbone_and_head(const htr::HrxContext& ctx,
                             const Dsv41OpsHrx& ops,
                             const HtrW11Kernels& htr,
                             const Dsv41Weights& weights,
                             const DSparkDraftJob* jobs, int n, int take,
                             const htr::HrxBuffer& cos0,
                             int& out_meta_slot);
  void dispatch_markov_add(const htr::HrxContext& ctx, const Dsv41DSparkWeights& ds, int step, int mask, int rows);
  bool can_draft(const Dsv41Weights& weights, int slot, int K) const;
  void draft_group(const htr::HrxContext& ctx,
                   const Dsv41OpsHrx& ops,
                   const HtrW11Kernels& htr,
                   const Dsv41Weights& weights,
                   const DSparkDraftJob* jobs, int n,
                   const htr::HrxBuffer& cos0,
                   htr::SparseProbs* probs, htr::SamplerScratch* scratch);
};

}  // namespace dsv41
