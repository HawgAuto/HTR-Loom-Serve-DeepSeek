#pragma once

#include "hrx_ctx.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace dsv41 {

// Thin, ABI-verified HRX dispatcher over build/dsv41_ops.hsaco (189 exported gfx1151 kernels).
// Every packed constants struct matches exact llvm-readelf -n by_value byte sums (libhrx packs
// by_value args densely and scatters to native kernarg offsets automatically).
class Dsv41OpsHrx {
 public:
  Dsv41OpsHrx() = default;

  // Loads build/dsv41_ops.hsaco (or explicit hsaco_path) and validates all bound symbols exist.
  void init(const htr::HrxContext& ctx, const std::string& hsaco_path = "build/dsv41_ops.hsaco");
  bool ready() const { return ready_; }
  bool has_mqa_wmma() const { return has_mqa_wmma_; }
  bool has_attn_opt() const { return has_loom_mqa_v4_dual_ || has_attn_opt_; }
  bool has_loom_mqa_v4_dual() const { return has_loom_mqa_v4_dual_; }
  bool has_attn_opt_bk16() const { return has_attn_opt_bk16_; }
  bool has_snapshot_carry_ring() const { return has_snapshot_carry_ring_; }
  bool has_mhc_post_f32() const { return has_mhc_post_f32_; }
  bool has_mhc_post_mixes_nt() const { return has_mhc_post_mixes_nt_; }
  bool has_idx_wmma() const { return has_idx_wmma_; }
  bool has_idx_bmw() const { return has_idx_bmw_; }
  const htr::HrxModule& module() const { return mod_; }

  // BF16 dense projections (gate_w, comp_wkv/wgate, idx_wk, idx_wq_b, idx_weights_proj).
  // Auto-selects k_bf16_gemv_mt_1 (T=1), k_bf16_wmma_gemm (T>=16, N%32==0, K%64==0), else k_bf16_linear.
  void bf16_linear(const htr::HrxContext& ctx,
                   const htr::HrxBuffer& y, size_t y_off,
                   const htr::HrxBuffer& x_bf16, size_t x_off,
                   const htr::HrxBuffer& w_bf16, size_t w_off,
                   int T, int N, int K, bool out_bf16) const;
  void set_force_bf16_wmma64(bool v) { force_bf16_wmma64_ = v; }
  bool force_bf16_wmma64() const { return force_bf16_wmma64_; }

  // mHC (HC_MULT=4, Sinkhorn-20). F32 hc_fn [24, 4*D]; partial_mix [T, 24, 8] F32; partial_ss [T, 8] F32.
  void mhc_mixes_part(const htr::HrxContext& ctx,
                      const htr::HrxBuffer& partial_mix,
                      const htr::HrxBuffer& partial_ss,
                      const htr::HrxBuffer& x_bf16,
                      const htr::HrxBuffer& hc_fn_f32,
                      int T, int D) const;

  void mhc_post_f32(const htr::HrxContext& ctx,
                    const htr::HrxBuffer& out_bf16,
                    const htr::HrxBuffer& sub_f32,
                    const htr::HrxBuffer& res_bf16,
                    const htr::HrxBuffer& post,
                    const htr::HrxBuffer& comb,
                    int T, int D) const;

  // Fused mHC post + next-layer mixes projection (BF16 hc_fn) + Sinkhorn finish.
  // Safe in-place for out_h == res, post_out == cur_post, comb_out == cur_comb.
  // Caller must size part_mix >= max(T*24*8, 16*24*40) F32 and part_ss >= max(T*8, 16*40) F32.
  bool mhc_post_mixes_nt(const htr::HrxContext& ctx,
                         const htr::HrxBuffer& out_h,
                         const htr::HrxBuffer& pre_out,
                         const htr::HrxBuffer& post_out,
                         const htr::HrxBuffer& comb_out,
                         const htr::HrxBuffer& part_mix,
                         const htr::HrxBuffer& part_ss,
                         const htr::HrxBuffer& sub,
                         const htr::HrxBuffer& res,
                         const htr::HrxBuffer& cur_post,
                         const htr::HrxBuffer& cur_comb,
                         const htr::HrxBuffer& hc_fn,
                         const htr::HrxBuffer& hc_scale,
                         const htr::HrxBuffer& hc_base,
                         int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters,
                         bool sub_is_f32 = false,
                         const htr::HrxBuffer* fused_pre_in = nullptr,
                         const htr::HrxBuffer* fused_out_x = nullptr,
                         const htr::HrxBuffer* fused_norm_w = nullptr) const;

  void mhc_sinkhorn_finish(const htr::HrxContext& ctx,
                           const htr::HrxBuffer& pre_out,
                           const htr::HrxBuffer& post_out,
                           const htr::HrxBuffer& comb_out,
                           const htr::HrxBuffer& partial_mix,
                           const htr::HrxBuffer& partial_ss,
                           const htr::HrxBuffer& hc_scale_f32,
                           const htr::HrxBuffer& hc_base_f32,
                           int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters) const;

  // Step 6B: MALL-chunked fused post + mixes_t64_loom + sinkhorn + pre_rmsnorm.
  // Keeps each T_chunk slice of b_h_ (256 tok = 10 MiB, 512 tok = 20 MiB) hot in 32 MiB MALL.
  // Allow can_mhc_post_mixes_pre_chunked under 64 rows, where decode uses other kernels.
  void set_prefill_kernels(bool v) { prefill_kernels_ = v; }
  bool can_mhc_post_mixes_pre_chunked(int T, int D, const htr::HrxBuffer& hc_fn) const;

  void mhc_post_mixes_pre_rmsnorm_chunked(const htr::HrxContext& ctx,
                                          const htr::HrxBuffer& out_h,
                                          const htr::HrxBuffer& pre_out,
                                          const htr::HrxBuffer& post_out,
                                          const htr::HrxBuffer& comb_out,
                                          const htr::HrxBuffer& part_mix,
                                          const htr::HrxBuffer& part_ss,
                                          const htr::HrxBuffer& sub,
                                          const htr::HrxBuffer& res,
                                          const htr::HrxBuffer& cur_post,
                                          const htr::HrxBuffer& cur_comb,
                                          const htr::HrxBuffer& hc_fn,
                                          const htr::HrxBuffer& hc_scale,
                                          const htr::HrxBuffer& hc_base,
                                          const htr::HrxBuffer& pre_out_x,
                                          const htr::HrxBuffer& norm_w_bf16,
                                          int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters,
                                          bool sub_is_f32,
                                          const htr::HrxBuffer* moe_slot_out = nullptr,
                                          const htr::HrxBuffer* moe_topk_wts = nullptr,
                                          float moe_route_scale = 1.5f,
                                          const htr::HrxBuffer* pre_in_override = nullptr) const;
  bool has_mhc_post_comb6() const { return has_loom_mhc_comb6_; }
  bool has_mhc_post_comb6_bf16() const { return has_loom_mhc_comb6_bf16_; }
  void invalidate_comp_kv_cache() const { ++comp_kv_epoch_; comp_kv_cache_buf_ = nullptr; }

  void mhc_pre_rmsnorm(const htr::HrxContext& ctx,
                       const htr::HrxBuffer& out_bf16,
                       const htr::HrxBuffer& x_bf16,
                       const htr::HrxBuffer& pre_mix,
                       const htr::HrxBuffer& norm_w_bf16,
                       int T, int D, float rms_eps) const;

  // out[t,i,d] = post[t,i]*sub[t,d] + sum_j comb[t,j,i]*res[t,j,d]. Safe in-place (out==res).
  void mhc_post(const htr::HrxContext& ctx,
                const htr::HrxBuffer& out_bf16,
                const htr::HrxBuffer& sub_bf16,
                const htr::HrxBuffer& res_bf16,
                const htr::HrxBuffer& post,
                const htr::HrxBuffer& comb,
                int T, int D) const;

  void hc_mean(const htr::HrxContext& ctx,
               const htr::HrxBuffer& out_bf16,
               const htr::HrxBuffer& h_bf16,
               int T, int D) const;

  // RMSNorm & table-free FP64 Cody-Waite RoPE (freq_buf holds 32 doubles = 256 B).
  void rmsnorm(const htr::HrxContext& ctx,
               const htr::HrxBuffer& out_bf16, size_t out_off,
               const htr::HrxBuffer& x_bf16, size_t x_off,
               const htr::HrxBuffer& w_bf16,
               int T, int D, float eps) const;

  void rope_inplace(const htr::HrxContext& ctx,
                    const htr::HrxBuffer& x_bf16, size_t x_off,
                    const htr::HrxBuffer& freq_buf,
                    int T, int H, int head_dim, int rope_dim,
                    int start_pos, int pos_stride, bool inverse) const;

  // Engram fused gate (xk_w = pre-fused FP32 q_w * k_w [4, D]).
  // x_bf16 [T, 4, D] updated in-place; kv_bf16 [T, 5*D] (first 4*D keys, last D value).
  void engram_gate_fused(const htr::HrxContext& ctx,
                         const htr::HrxBuffer& x_bf16,
                         const htr::HrxBuffer& kv_bf16,
                         const htr::HrxBuffer& xk_w_f32,
                         int T, int D, float eps) const;

  // Compressor & KV/Indexer packing.
  void compressor_pool2_batch(const htr::HrxContext& ctx,
                              const htr::HrxBuffer& out_bf16, size_t out_off,
                              const htr::HrxBuffer& kv_f32,
                              const htr::HrxBuffer& sc_f32,
                              const htr::HrxBuffer& carry_kv_f32,
                              const htr::HrxBuffer& carry_sc_f32,
                              const htr::HrxBuffer& norm_w_bf16,
                              int n_groups, int has_carry, int D, float eps,
                              size_t carry_off = 0) const;

  void comp_cr2_step_batched(const htr::HrxContext& ctx,
                             const htr::HrxBuffer& comp_lat,
                             const htr::HrxBuffer& kv_state_pool,
                             const htr::HrxBuffer& sc_state_pool,
                             const htr::HrxBuffer& cur_kv,
                             const htr::HrxBuffer& cur_sc,
                             const htr::HrxBuffer& norm_w,
                             const htr::HrxBuffer& tok_meta,
                             int B, int D, float eps) const;

  void comp_write_kv_idx_batched(const htr::HrxContext& ctx,
                                 const htr::HrxBuffer& suf_comp_kv,
                                 const htr::HrxBuffer& suf_idx_k,
                                 const htr::HrxBuffer& comp_lat,
                                 const htr::HrxBuffer& idx_k_tmp,
                                 const htr::HrxBuffer& idx_k_norm,
                                 const htr::HrxBuffer& cos_tab,
                                 const htr::HrxBuffer& tok_meta,
                                 int B, int cr, int pref_slots, int suf_stride,
                                 int HD, int ID, int rope_dim, float eps) const;

  void pack_nvfp4_kv(const htr::HrxContext& ctx,
                     const htr::HrxBuffer& dst_kv_u8, size_t dst_off,
                     const htr::HrxBuffer& src_bf16, size_t src_off,
                     const htr::HrxBuffer& freq_buf,
                     int lat_count, int D, int start_pos, int pos_stride) const;

  void idx_k_norm_rope_pack_fp4(const htr::HrxContext& ctx,
                                const htr::HrxBuffer& dst_idx_k_u8, size_t dst_off,
                                const htr::HrxBuffer& src_bf16, size_t src_off,
                                const htr::HrxBuffer& norm_w_bf16,
                                const htr::HrxBuffer& freq_buf,
                                int count, int start_pos, int pos_stride, float eps) const;

  void write_window_kv(const htr::HrxContext& ctx,
                       const htr::HrxBuffer& win_ring_bf16,
                       const htr::HrxBuffer& kv_bf16,
                       int T, int D, int start_pos, int win_size,
                       size_t win_kv_off = 0) const;

  void copy_window_hist(const htr::HrxContext& ctx,
                        const htr::HrxBuffer& dst_whist_bf16,
                        const htr::HrxBuffer& win_ring_bf16, size_t win_ring_off,
                        const htr::HrxBuffer& cur_kv_bf16, size_t cur_kv_off,
                        int hist_len, int M, int D, int win_base_pos, int win_size) const;

  // Indexer & candidate block selection. Pass cand_mask_u8==nullptr to disable candidate mask.
  void indexer_scores(const htr::HrxContext& ctx,
                      const htr::HrxBuffer& scores_f32,
                      const htr::HrxBuffer& q_idx_bf16,
                      const htr::HrxBuffer& k_cache_fp4,
                      const htr::HrxBuffer& weights_f32,
                      const htr::HrxBuffer* cand_mask_u8,
                      int T, int comp_len, int start_pos, int compress_ratio,
                      size_t k_cache_off = 0, bool unpack_k = true) const;

  void select_candidate_blocks(const htr::HrxContext& ctx,
                               const htr::HrxBuffer& cand_bits_u8,
                               const htr::HrxBuffer& scores_f32,
                               int T, int comp_len, int start_pos, int compress_ratio,
                               int topk_blocks, int block_size) const;

  void indexer_topk_causal(const htr::HrxContext& ctx,
                           const htr::HrxBuffer& out_idxs_i32,
                           const htr::HrxBuffer& scores_f32,
                           int T, int comp_len, int K, int start_pos, int cr,
                           size_t out_off = 0) const;

  // Exact-BMW-CSA2 interval-arithmetic block-64 upper-bound pruning (build/dsv41_ops.hsaco).
  void build_idx_bmw(const htr::HrxContext& ctx,
                     const htr::HrxBuffer& dst_bmw, size_t bmw_off,
                     const htr::HrxBuffer& idx_k, size_t idx_k_off,
                     int blk0, int n_touched_blks, int total_slots) const;
  void indexer_bmw_ub_wmma(const htr::HrxContext& ctx,
                           const htr::HrxBuffer& ub_out,
                           const htr::HrxBuffer& q_idx,
                           const htr::HrxBuffer& bmw, size_t bmw_off,
                           const htr::HrxBuffer& weights,
                           int T, int comp_len, int n_blks, int start_pos, int cr) const;
  void bmw_make_seed_mask(const htr::HrxContext& ctx,
                          const htr::HrxBuffer& seed_mask,
                          const htr::HrxBuffer& ub,
                          int T, int n_blks, int cb_stride,
                          int start_pos, int cr, int n_seed_top, int n_seed_rec) const;
  void bmw_make_surv_mask(const htr::HrxContext& ctx,
                          const htr::HrxBuffer& surv_mask,
                          const htr::HrxBuffer& seed_mask,
                          const htr::HrxBuffer& scores,
                          const htr::HrxBuffer& ub,
                          int T, int comp_len, int n_blks, int cb_stride,
                          int start_pos, int cr, int target_k, int is_blk8) const;

  // Pure-BF16 Sparse Attention (no FP8 AQ; caller applies Q-RoPE before & inv O-RoPE after).
  bool sparse_attn_off(const htr::HrxContext& ctx,
                       const htr::HrxBuffer& out_bf16, size_t out_off,
                       const htr::HrxBuffer& q_bf16, size_t q_off,
                       const htr::HrxBuffer& win_kv_bf16, int win_size, bool win_is_ring, int win_base_pos,
                       const htr::HrxBuffer* comp_kv_nvfp4, const htr::HrxBuffer* comp_idxs_i32, int n_comp_sel,
                       const htr::HrxBuffer& attn_sink_f32,
                       int T, int H, int D, int start_pos, float scale,
                       size_t win_kv_off = 0,
                       size_t comp_kv_off = 0,
                       size_t cidx_off = 0,
                       const htr::HrxBuffer* rope_cos_f32 = nullptr,
                       const htr::HrxBuffer* rope_sin_f32 = nullptr) const;

  void sparse_attn(const htr::HrxContext& ctx,
                   const htr::HrxBuffer& out_bf16,
                   const htr::HrxBuffer& q_bf16,
                   const htr::HrxBuffer& win_kv_bf16, int win_size, bool win_is_ring, int win_base_pos,
                   const htr::HrxBuffer* comp_kv_nvfp4, const htr::HrxBuffer* comp_idxs_i32, int n_comp_sel,
                   const htr::HrxBuffer& attn_sink_f32,
                   int T, int H, int D, int start_pos, float scale) const;

  // Wave-36 64-head MQA WMMA Sparse Attention (44.9 KiB LDS, BKV=16, 1.00x bank-conflict-free).
  // When rope_dim < 0: fuses Q-RoPE AND output inverse-RoPE (needs FP32 cos_tab/sin_tab [max_pos, 32]).
  // When rope_dim == 0: no fused RoPE (caller applies Q-RoPE before & inv O-RoPE after).
  bool has_loom_sparse_attn() const { return has_loom_sparse_attn_; }
  bool has_loom_mqa_v5_bk16() const { return has_loom_mqa_v5_bk16_; }
  bool has_loom_mqa_v6_bk32() const { return has_loom_mqa_v6_bk32_; }
  bool has_loom_qkv_fused() const { return has_loom_qkv_fused_; }
  bool has_loom_qkv_rope_win() const { return has_loom_qkv_rope_win_; }
  bool has_loom_decode_attn_invrope() const { return has_loom_decode_attn_invrope_; }
  bool has_loom_mhc_sk5_pre_par() const { return has_loom_mhc_sk5_pre_par_; }

  // Loom Wave32 WMMA BF16 sparse attention (H%32==0, D==512, rope_dim==0).
  // Enforces DeepInfer §3.2.2 SWA clamp: w_begin = max(pos - win_size + 1, win_base_pos, 0).
  void sparse_attn_prefill_loom(const htr::HrxContext& ctx,
                                const htr::HrxBuffer& out_bf16, size_t out_off,
                                const htr::HrxBuffer& q_bf16, size_t q_off,
                                const htr::HrxBuffer& win_kv_bf16, int win_size,
                                bool win_is_ring, int win_base_pos,
                                const htr::HrxBuffer* comp_kv_nvfp4,
                                const htr::HrxBuffer* comp_idxs_i32,
                                size_t cidx_off, int n_comp_sel,
                                const htr::HrxBuffer& attn_sink_f32,
                                int T, int H, int D, int start_pos, float scale,
                                int out_stride = 0, int q_stride = 0,
                                size_t win_kv_off = 0, size_t comp_kv_off = 0) const;



  void kv_norm_rope_win_loom(const htr::HrxContext& ctx,
                             const htr::HrxBuffer& kv_bf16_inout,
                             const htr::HrxBuffer& kv_norm_bf16,
                             const htr::HrxBuffer& rope_cos_f32,
                             const htr::HrxBuffer& rope_sin_f32,
                             const htr::HrxBuffer& win_kv_ring, size_t win_kv_off,
                             int T, int start_pos, int win_size,
                             bool write_ring, float eps) const;

  void q_rope_inplace_loom(const htr::HrxContext& ctx,
                           const htr::HrxBuffer& q_bf16_inout,
                           const htr::HrxBuffer& rope_cos_f32,
                           const htr::HrxBuffer& rope_sin_f32,
                           int T, int H, int HD, int start_pos, bool inverse = false, size_t q_off = 0) const;

  void qkv_rope_win_loom(const htr::HrxContext& ctx,
                         const htr::HrxBuffer& q_bf16_inout,
                         const htr::HrxBuffer& kv_bf16_inout,
                         const htr::HrxBuffer& rope_cos_f32,
                         const htr::HrxBuffer& rope_sin_f32,
                         const htr::HrxBuffer& win_kv_ring, size_t win_kv_off,
                         int T, int H, int HD, int start_pos, int win_size,
                         bool write_ring) const;

  void sparse_attn_mqa_wmma(const htr::HrxContext& ctx,
                            const htr::HrxBuffer& out_bf16, size_t out_off,
                            const htr::HrxBuffer& q_bf16, size_t q_off,
                            const htr::HrxBuffer& win_kv_bf16, int win_size, bool win_is_ring, int win_base_pos,
                            const htr::HrxBuffer* comp_kv_nvfp4, const htr::HrxBuffer* comp_idxs_i32,
                            size_t cidx_off, int n_comp_sel,
                            const htr::HrxBuffer& attn_sink_f32,
                            const htr::HrxBuffer* cos_tab, const htr::HrxBuffer* sin_tab,
                            int T, int H, int D, int rope_dim, int start_pos, float scale,
                            int out_stride = 0, int q_stride = 0,
                            size_t win_kv_off = 0, size_t comp_kv_off = 0) const;

  // Router (sqrt(softplus(logits)) + bias top-K). Caller passes route_scale=1.0f if MoE applies 1.5f.
  bool has_k3p_ssl_swiglu() const { return has_k3p_ssl_swiglu_; }
  void k3p_swiglu_rht128_ssl_f16(const htr::HrxContext& ctx,
                                 const htr::HrxBuffer& mid_f32,
                                 const htr::HrxBuffer& topk_ids_i32,
                                 const htr::HrxBuffer& sorted_sl_i32,
                                 const htr::HrxBuffer& w2_su,
                                 const htr::HrxBuffer& h_f16,
                                 int n_slots, int N2, float swiglu_limit) const;
  void router_topk(const htr::HrxContext& ctx,
                   const htr::HrxBuffer& topk_idx_i32,
                   const htr::HrxBuffer& topk_w_f32,
                   const htr::HrxBuffer* rank_idx_i32,
                   const htr::HrxBuffer& logits_f32,
                   const htr::HrxBuffer& bias_f32,
                   int T, int E, int K, int n_rank = 0, float route_scale = 1.5f) const;

  void router_topk_off(const htr::HrxContext& ctx,
                       const htr::HrxBuffer& topk_idx_i32, size_t idx_off,
                       const htr::HrxBuffer& topk_w_f32, size_t w_off,
                       const htr::HrxBuffer* rank_idx_i32,
                       const htr::HrxBuffer& logits_f32, size_t logits_off,
                       const htr::HrxBuffer& bias_f32,
                       int T, int E, int K, int n_rank = 0, float route_scale = 1.5f) const;

  void swiglu_bf16(const htr::HrxContext& ctx,
                   const htr::HrxBuffer& mid_bf16,
                   const htr::HrxBuffer& gate_f32,
                   const htr::HrxBuffer& up_f32,
                   const htr::HrxBuffer* route_w_f32,
                   int T, int N, float lim) const;

  void add_f32_to_bf16(const htr::HrxContext& ctx,
                       const htr::HrxBuffer& dst_bf16,
                       const htr::HrxBuffer& src_f32,
                       size_t n) const;

  void k3p_scatter_add_bf16_to_f32(const htr::HrxContext& ctx,
                                   const htr::HrxBuffer& dst_f32, size_t dst_off,
                                   const htr::HrxBuffer& src_bf16,
                                   const htr::HrxBuffer& tok_ids,
                                   const htr::HrxBuffer& tok_off,
                                   const htr::HrxBuffer& tok_cnt,
                                   const htr::HrxBuffer& pair_idx,
                                   const htr::HrxBuffer& pair_w,
                                   int n_toks, int D, float scale) const;

  void f32_to_bf16(const htr::HrxContext& ctx,
                   const htr::HrxBuffer& dst_bf16,
                   const htr::HrxBuffer& src_f32,
                   size_t n) const;

  void add_f32_inplace(const htr::HrxContext& ctx,
                       const htr::HrxBuffer& dst_f32,
                       const htr::HrxBuffer& src_f32,
                       int n) const;

  void sparse_attn_mqa_wmma_v2(const htr::HrxContext& ctx,
                               const htr::HrxBuffer& out_bf16, size_t out_off,
                               const htr::HrxBuffer& q_bf16, size_t q_off,
                               const htr::HrxBuffer& win_kv_bf16, int win_size, bool win_is_ring, int win_base_pos,
                               const htr::HrxBuffer* comp_kv_nvfp4, const htr::HrxBuffer* comp_idxs_i32,
                               size_t cidx_off, int n_comp_sel,
                               const htr::HrxBuffer& attn_sink_f32,
                               const htr::HrxBuffer* cos_tab, const htr::HrxBuffer* sin_tab,
                               int T, int H, int D, int rope_dim, int start_pos, float scale,
                               int out_stride = 0, int q_stride = 0,
                               size_t win_kv_off = 0, size_t comp_kv_off = 0,
                               bool use_bk16 = false, int n_comp_slots = 0) const;

  void snapshot_carry_ring(const htr::HrxContext& ctx,
                           const htr::HrxBuffer& ring_kv,
                           const htr::HrxBuffer& ring_sc,
                           const htr::HrxBuffer& src_kv,
                           const htr::HrxBuffer& src_sc,
                           int t_begin, int T, int start_pos, int HD, int ring_slots_mask) const;

  void argmax_f32(const htr::HrxContext& ctx,
                  const htr::HrxBuffer& out_id_i32,
                  const htr::HrxBuffer& logits_f32,
                  int N) const;

  // Wired Attention B1 (RoPE-CW, fused mHC, BMW-CSA2 v2) & B2 (Ragged BatchSeqMeta[G]).
  bool has_attn_b1() const { return has_attn_b1_; }
  bool has_mhc_t1_sink_pre() const { return has_mhc_t1_sink_pre_; }
  bool has_mhc_sink_pre_b() const { return has_mhc_sink_pre_b_; }
  bool has_rope_cw() const { return has_rope_cw_; }
  bool has_bmw_v2() const { return has_bmw_v2_; }
  bool has_attn_b2_ragged() const { return has_attn_b2_ragged_; }

  void mhc_t1_sink_pre_rmsnorm(const htr::HrxContext& ctx,
                               const htr::HrxBuffer& pre_out, const htr::HrxBuffer& post_out,
                               const htr::HrxBuffer& comb_out, const htr::HrxBuffer& part_mix,
                               const htr::HrxBuffer& part_ss, const htr::HrxBuffer& hc_scale,
                               const htr::HrxBuffer& hc_base, const htr::HrxBuffer& out_h,
                               const htr::HrxBuffer& out_x, const htr::HrxBuffer& norm_w,
                               int D, float rms_eps, float hc_eps, int sinkhorn_iters) const;
  void mhc_sink_pre_rmsnorm_b(const htr::HrxContext& ctx,
                              const htr::HrxBuffer& pre_out, const htr::HrxBuffer& post_out,
                              const htr::HrxBuffer& comb_out, const htr::HrxBuffer& part_mix,
                              const htr::HrxBuffer& part_ss, const htr::HrxBuffer& hc_scale,
                              const htr::HrxBuffer& hc_base, const htr::HrxBuffer& out_h,
                              const htr::HrxBuffer& out_x, const htr::HrxBuffer& norm_w,
                              int B, int D, float rms_eps, float hc_eps, int sinkhorn_iters, int n_sk) const;
  void kv_norm_rope_win_cw(const htr::HrxContext& ctx,
                           const htr::HrxBuffer& kv_bf16, const htr::HrxBuffer& kv_norm,
                           const htr::HrxBuffer& inv_freq_div2pi_f64, const htr::HrxBuffer& win_kv,
                           int T, int start_pos, int win_size, bool write_ring, float eps) const;
  void q_rope_inplace_cw(const htr::HrxContext& ctx,
                         const htr::HrxBuffer& q_bf16, const htr::HrxBuffer& inv_freq_div2pi_f64,
                         int T, int H, int HD, int start_pos, bool inverse, size_t q_off = 0) const;
  void kv_norm_rope_win_ragged(const htr::HrxContext& ctx,
                               const htr::HrxBuffer& kv_bf16, const htr::HrxBuffer& kv_norm,
                               const htr::HrxBuffer& inv_freq_div2pi_f64, const htr::HrxBuffer& win_kv,
                               const htr::HrxBuffer& meta_buf, int total_T, int G, int win_size,
                               bool write_ring, float eps) const;
  void q_rope_inplace_ragged(const htr::HrxContext& ctx,
                             const htr::HrxBuffer& q_bf16, const htr::HrxBuffer& inv_freq_div2pi_f64,
                             const htr::HrxBuffer& meta_buf, int total_T, int G, int H, int HD,
                             int q_stride, bool inverse, bool use_tail = false) const;
  void woa8_inv_rope_ragged(const htr::HrxContext& ctx,
                            const htr::HrxBuffer& x_bf16, const htr::HrxBuffer& su_u8,
                            const htr::HrxBuffer& out_i8, const htr::HrxBuffer& ascale,
                            const htr::HrxBuffer& abias, const htr::HrxBuffer& inv_freq_div2pi_f64,
                            const htr::HrxBuffer& meta_buf, int total_T, int G, int N_g,
                            int x_stride, int out_stride, int out_g_stride,
                            int su_g_stride, int meta_g_stride, bool use_tail = false) const;
  // One sequence of a ragged attention step. Offsets are bytes into the shared buffers.
  struct alignas(16) RaggedSeq {
    int32_t slot, t_off, len, start_pos, comp_len, n_comp_sel, tail_start, tail_off;
    uint64_t win_off, comp_off, idx_k_off, cidx_off;
  };
  // Attention for the rows of G sequences in one launch. Queries are already rotated and the caller undoes it.
  // Without a ring, a row at position p is read at win_off + p * 1024.
  void sparse_attn_ragged(const htr::HrxContext& ctx, const htr::HrxBuffer& out_bf16, const htr::HrxBuffer& q_bf16,
                          const htr::HrxBuffer& win_kv, const htr::HrxBuffer& comp_kv, const htr::HrxBuffer& comp_idxs,
                          const htr::HrxBuffer& attn_sink, const htr::HrxBuffer& seqs, size_t seqs_off,
                          int total_T, int G, int win_size, bool win_is_ring, int H, int D, float scale) const;

 private:
  bool ready_ = false;
  bool has_mqa_wmma_ = false;
  bool has_attn_opt_ = false;
  bool has_attn_opt_bk16_ = false;
  bool has_snapshot_carry_ring_ = false;
  bool has_mhc_post_f32_ = false;
  bool has_mhc_prefill_ = false;
  bool has_mhc_post_mixes_nt_ = false;
  bool has_loom_mhc_pf_ = false;
  bool has_loom_mhc_t64_ = false;
  bool prefill_kernels_ = false;
  bool has_loom_mhc_comb6_ = false;
  bool has_loom_mhc_comb6_bf16_ = false;
  bool has_loom_mhc_sk1_ = false;
  bool has_loom_mhc_t1_ = false;
  bool has_loom_mhc_mt_ = false;
  bool has_loom_sparse_attn_ = false;
  bool has_loom_decode_attn_ = false;
  bool has_loom_decode_attn_2h_ = false;
  bool has_loom_mqa_v4_dual_ = false;
  bool has_loom_mqa_v5_bk16_ = false;
  bool has_loom_mqa_v6_bk32_ = false;
  bool has_loom_mqa_v6_bf16_ = false;
  bool has_loom_comp_unpack_ = false;
  mutable htr::HrxBuffer comp_kv_bf16_buf_;
  mutable uint64_t comp_kv_epoch_ = 1;
  mutable hrx_buffer_t comp_kv_cache_buf_ = nullptr;
  mutable size_t comp_kv_cache_off_ = 0;
  mutable int comp_kv_cache_slots_ = 0;
  mutable uint64_t comp_kv_cache_epoch_ = 0;
  bool has_par_argmax_ = false;
  mutable htr::HrxBuffer argmax_part_val_;
  mutable htr::HrxBuffer argmax_part_idx_;
  bool has_loom_snapshot_carry_ring_ = false;
  bool has_loom_qkv_fused_ = false;
  bool has_loom_qkv_rope_win_ = false;
  bool has_loom_decode_attn_invrope_ = false;
  bool has_loom_mhc_sk5_pre_par_ = false;
  bool has_idx_wmma_ = false;
  htr::HrxModule mod_idx_loom_;
  bool has_loom_idx_scores_v2_ = false;
  mutable htr::HrxBuffer idx_k_bf16_buf_;
  bool has_idx_bmw_ = false;
  bool has_bf16_wmma128_ = false;
  bool has_bf16_mt_ = false;
  bool has_bf16_mt_ks2_ = false;
  bool has_k3p_ssl_swiglu_ = false;
  bool force_bf16_wmma64_ = false;
  htr::HrxModule mod_;
  htr::HrxModule mod_prefill_;
  htr::HrxModule mod_attn_b1_;
  htr::HrxModule mod_attn_b2_;
  bool has_attn_b1_ = false;
  bool has_mhc_t1_sink_pre_ = false;
  bool has_mhc_sink_pre_b_ = false;
  bool has_mhc_sink_pre_msu2_ = false;
  bool has_mhc_sink_pre_msu3_ = false;
  bool has_rope_cw_ = false;
  bool has_bmw_v2_ = false;
  bool has_attn_b2_ragged_ = false;
  htr::HrxModule mod_mqa_short_;
  bool has_mqa_short_t1k_ = false;
  htr::HrxModule mod_attn_opt_;
  htr::HrxBuffer dummy_buf_;
  htr::HrxBuffer decode_attn_part_buf_;
  htr::HrxBuffer b_bail_zero_;
  htr::HrxBuffer ones_f32_;
  static constexpr int kMaxOnes = 4096;
};

}  // namespace dsv41
