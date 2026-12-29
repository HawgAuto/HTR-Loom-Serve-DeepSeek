#pragma once

#include "hrx_ctx.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

// Wire format constants for HTR-W1.1 (generator = "rdna24").
// Periodic 4-step shift schedule k_sched[t & 3] for k4 = round(4 * K_avg)
//   k4 in {4, 5, 6, 7, 8, 10, 12, 14, 16, 20}
//   16x16 tile -> 2*k4 uint32 words (8-byte aligned; pairs are 16-byte aligned).
inline constexpr uint32_t HTR_W11_FLAG_SHARED_LAYER_SU = 1u;
inline constexpr uint32_t HTR_W11_K4_SOA_W13_MASK =
    (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8) | (1u << 10);  // 0x0005F0
inline constexpr uint32_t HTR_W11_K4_SOA_W2_MASK =
    HTR_W11_K4_SOA_W13_MASK | (1u << 12);                                    // 0x0015F0
inline constexpr uint32_t HTR_W11_K4_SOA_W13_K3P_MASK = (1u << 12);          // 0x001000
inline constexpr uint32_t HTR_W11_K4_SOA_W2_K3P_MASK =
    (1u << 12) | (1u << 16);                                                 // 0x011000

struct HtrW11Linear {
  htr::HrxBuffer qweight;  // I32 [mt, nt, 2*k4]
  htr::HrxBuffer scales;   // F16 [M_out]
  htr::HrxBuffer su;       // U8  [N_in / 8]
  htr::HrxBuffer sv;       // U8  [M_out / 8]
  int M = 0;               // output features (multiple of 128)
  int N = 0;               // input features  (multiple of 128)
  int k4 = 0;              // 4 * K_avg (16=K4, 20=K5, etc.)
  bool is_soa = false;     // Wave32-SoA b128 (GM=4, GN=8, Pk in {1,2})
  bool valid() const { return static_cast<bool>(qweight) && M > 0 && N > 0 && k4 > 0; }
};

struct HtrW11Woa8Packed {
  htr::HrxBuffer qweight;   // contiguous 8 * group_qw_bytes
  htr::HrxBuffer scales;    // contiguous 8 * group_sc_bytes
  htr::HrxBuffer su;        // contiguous 8 * group_su_bytes
  htr::HrxBuffer sv;        // contiguous 8 * group_sv_bytes
  size_t group_qw_bytes = 0;
  size_t group_sc_bytes = 0;
  size_t group_su_bytes = 0;
  size_t group_sv_bytes = 0;
  int M_g = 0;              // 1024
  int N_g = 0;              // 4096
  int k4 = 0;               // uniform across all 8 groups (16 main, 12 DSpark)
  bool is_soa = false;      // true when all 8 group matrices are Wave32-SoA repacked
  bool valid() const {
    return static_cast<bool>(qweight) && group_qw_bytes > 0 && M_g > 0 && N_g > 0 && k4 > 0;
  }
};

struct HtrW11MoePool {
  htr::HrxBuffer qweight_pool;  // I32 [total_u32_words], 16B-aligned per expert
  htr::HrxBuffer meta;          // U64 [E, 2]: [e,0]=u64 word_offset; [e,1]=k4 | (codec<<8) | (flags<<16)
  htr::HrxBuffer scales;        // F16 [E, M_out]
  htr::HrxBuffer su;            // U8  [N_in/8] if shared_layer_su else [E, N_in/8]
  htr::HrxBuffer sv;            // U8  [E, M_out/8]
  int E = 0;                    // 384 routed experts
  int M = 0;                    // w13: 4608 (=2*2304), w2: 5120
  int N = 0;                    // w13: 5120,           w2: 2304
  bool shared_layer_su = false; // true for w13 (flags & 1)
  bool is_soa = false;          // true when qweight_pool experts are Wave32-SoA repacked
  uint32_t k4_mask = 0;         // bit k4 set iff >=1 expert in this pool has that k4
  std::array<uint16_t, 32> k4_hist{}; // exact per-k4 expert count from .meta
  bool streaming = false;             // true when qweight_pool aliases HtrExpertCache arena
  std::vector<uint64_t> orig_meta_info; // saved meta[e,1] (k4|codec|flags) for streaming land/evict
  bool valid() const { return (static_cast<bool>(qweight_pool) || streaming) && E > 0 && M > 0 && N > 0; }
  bool is_k3p_w13() const { return is_soa && k4_mask != 0 && (k4_mask & ~HTR_W11_K4_SOA_W13_K3P_MASK) == 0; }
  bool is_k3p_w2() const { return is_soa && k4_mask != 0 && (k4_mask & ~HTR_W11_K4_SOA_W2_K3P_MASK) == 0; }
};

struct HtrW11MoeLayer {
  HtrW11MoePool w13;
  HtrW11MoePool w2;
  bool valid() const { return w13.valid() && w2.valid(); }
};

// Native Loom Low-IR HTR-W1.1 kernel dispatcher (compiled via local modified loom-compile).
// Modules loaded from <kernel_dir>/:
//   - htr_w11_rht128.hsaco
//   - htr_w11_dense.hsaco
//   - htr_w11_moe.hsaco
class HtrW11Kernels {
 public:
  HtrW11Kernels() = default;

  // numeric-parity override: force F16 activation paths in dense_linear/woa8.
  void set_force_f16_dense(bool v) { force_f16_dense_ = v; }
  bool prefill_uses_int8() const;
  // Use the dense prefill kernels at any row count, instead of the decode ones for a few rows.
  void set_prefill_kernels(bool v) { prefill_kernels_ = v; }
  bool force_f16_dense() const { return force_f16_dense_; }
  void set_force_f16_woa8(bool v) { force_f16_woa8_ = v; }
  void set_t16_min_t(int v) { t16_min_t_default_ = std::max(1, v); }
  bool force_f16_woa8() const { return force_f16_woa8_; }

  // Loads all three HTR-W1.1 Loom modules (+ optional dsv41_ops.hsaco for WMMA prefill).
  void init(const htr::HrxContext& ctx, const std::string& kernel_dir);
  void enable_wmma_prefill(const htr::HrxContext& ctx, const std::string& ops_hsaco_path);
  bool ready() const { return ready_; }
  bool wmma_ready() const { return wmma_ready_; }
  bool has_moe_dedup() const { return moe_dedup_ready_; }
  bool has_fused_wmma() const { return fused_wmma_ready_; }
  bool has_woa8_packed() const { return woa8_ready_; }
  bool has_woa8_inv_rope() const { return has_woa8_inv_rope_; }
  bool has_moe_gemv_sk() const { return moe_sk_ready_; }
  bool has_iu8_wmma() const { return iu8_ready_; }
  bool has_gumbel_argmax() const { return has_gumbel_argmax_; }
  bool has_moe_k3p() const { return has_moe_k3p_; }
  bool has_moe_k3p_d8_bf16() const { return has_moe_k3p_d8_bf16_; }
  bool can_dense_f16_prequant(const HtrW11Linear& w, int T) const;
  bool has_moe_k3p_f16() const { return has_moe_k3p_f16_; }
  bool is_k3p_layer(const HtrW11MoeLayer& layer) const {
    return has_moe_k3p_ && layer.w13.is_k3p_w13() && layer.w2.is_k3p_w2();
  }

  struct alignas(16) GumbelArgmaxParams {
    float inv_t;        // 1/T; <= 0.0f => plain argmax (T <= 1e-6)
    uint32_t seed_lo;   // Philox k0
    uint32_t seed_hi;   // Philox k1
    uint32_t pos;       // Philox c2
    uint32_t branch_id; // Philox c1
    uint32_t flags;     // reserved (0)
    uint32_t pad0;
    uint32_t pad1;
  };
  static_assert(sizeof(GumbelArgmaxParams) == 32);

  void gumbel_argmax_batch_f32(const htr::HrxContext& ctx,
                               const htr::HrxBuffer& logits_f32,
                               const htr::HrxBuffer& params_buf,
                               const htr::HrxBuffer& out_ids_i32,
                               int B, int V, int stride_elems) const;
  bool use_iu8_dense() const;
  // True when woa_8group_packed_inv_rope can take T tokens (FP16 or INT8).
  bool can_fuse_inv_rope(const HtrW11Woa8Packed& wp, int T) const;
  // Rows of one sequence inside a shared batch: first row, row count, position of the first row.
  struct RopeSpan { int t0, len, pos0; };
  // FP16 only: the same step for a batch of sequences, bit-identical to running each one alone. False if it does not apply.
  bool woa_8group_packed_inv_rope_batch(const htr::HrxContext& ctx, const htr::HrxBuffer& y_bf16, const htr::HrxBuffer& x_bf16,
                                        const HtrW11Woa8Packed& wp, const htr::HrxBuffer& scratch_x,
                                        const htr::HrxBuffer& rope_cos_f32, const htr::HrxBuffer& rope_sin_f32, int T,
                                        const std::vector<RopeSpan>& spans) const;

  // Apply RHT-128 sign-flip + Walsh-Hadamard transform (block size 128, FP32 internal):
  //   out[t, :] = H_128(sign(su) * x[t, :]) / sqrt(128)   (exact placement verified vs wire.py)
  // x: [T, N] BF16, out: [T, N] F16 or BF16 (out_f16=true for F16 dot2 path, false for BF16).
  // su: U8 [N/8] packed sign bits (at su_byte_off bytes into buffer).
  void rht128_bf16(const htr::HrxContext& ctx,
                   const htr::HrxBuffer& out, size_t out_off,
                   const htr::HrxBuffer& x_bf16, size_t x_off,
                   const htr::HrxBuffer& su, size_t su_byte_off,
                   int T, int N, bool out_f16 = true) const;

  // Dense HTR-W1.1 linear: y[T, M] = x_bf16[T, N] @ W^T
  //   Handles k4 in {16, 20} (K4, K5), plus any other supported k4 if passed.
  //   Internally applies RHT-128(su) on x and RHT-128(sv) + scales on output.
  //   scratch_x: [T, N] F16/BF16 (>= T * N * 2 bytes)
  //   scratch_y: [T, M] F32      (>= T * M * 4 bytes)
  //   out_bf16=true  -> y is BF16 [T, M]
  //   out_bf16=false -> y is F32  [T, M] (e.g. for head logits)
  void dense_linear(const htr::HrxContext& ctx,
                    const htr::HrxBuffer& y, size_t y_off,
                    const htr::HrxBuffer& x_bf16, size_t x_off,
                    const HtrW11Linear& w,
                    const htr::HrxBuffer& scratch_x,
                    const htr::HrxBuffer& scratch_y,
                    int T, bool out_bf16 = true, int x_stride_override = 0) const;






  bool has_multi_su_f16() const { return has_multi_su_f16_; }
  bool has_dual_soa_k16_t16() const { return has_dual_soa_k16_t16_ || has_dual_soa_k16_t16_ks4_; }
  bool has_dual_soa_k20_t16_ks4() const { return has_dual_soa_k20_t16_ks4_; }
  void dual_dense_linear_prequant_f16(const htr::HrxContext& ctx,
                                      const htr::HrxBuffer& yA, size_t yA_off,
                                      const htr::HrxBuffer& xA_f16, size_t xA_off,
                                      const HtrW11Linear& wA,
                                      const htr::HrxBuffer& yB, size_t yB_off,
                                      const htr::HrxBuffer& xB_f16, size_t xB_off,
                                      const HtrW11Linear& wB,
                                      int T, bool out_bf16) const;
  bool has_swiglu_rht128_f16() const { return has_swiglu_rht128_f16_; }
  void rht128_multi_su_2_f16(const htr::HrxContext& ctx,
                             const htr::HrxBuffer& x_bf16, size_t x_off,
                             const htr::HrxBuffer& su0, const htr::HrxBuffer& out0, size_t out0_off,
                             const htr::HrxBuffer& su1, const htr::HrxBuffer& out1, size_t out1_off,
                             int T, int N) const;
  void swiglu_rht128_f16(const htr::HrxContext& ctx,
                         const htr::HrxBuffer& out_f16,
                         const htr::HrxBuffer& gate_f32,
                         const htr::HrxBuffer& up_f32,
                         const htr::HrxBuffer& su,
                         int T, int N, float limit) const;

  void rht128_multi_su_3_f16(const htr::HrxContext& ctx,
                             const htr::HrxBuffer& x_bf16, size_t x_off,
                             const htr::HrxBuffer& su0, const htr::HrxBuffer& out0, size_t out0_off,
                             const htr::HrxBuffer& su1, const htr::HrxBuffer& out1, size_t out1_off,
                             const htr::HrxBuffer& su2, const htr::HrxBuffer& out2, size_t out2_off,
                             int T, int N) const;
  // Switches dense layers of up to 16 tokens to a second scratch buffer, and back when called again.
  void swap_partial() const { std::swap(sk_partial_f32_, partial_spare_); }
  void dense_linear_prequant_f16(const htr::HrxContext& ctx,
                                 const htr::HrxBuffer& y, size_t y_off,
                                 const htr::HrxBuffer& x_f16, size_t x_off,
                                 const HtrW11Linear& w,
                                 int T, bool out_bf16) const;

  // Grouped attention wo_a: 8 independent groups [1024, 4096] -> [T, 8192]
  //   x_bf16: [T, 8, 4096] (64 heads * 512 dim = 8 groups * 4096)
  //   y_bf16: [T, 8, 1024] (8 groups * 1024 = 8192)
  //   scratch_x: >= T * 4096 * 2 bytes, scratch_y: >= T * 1024 * 4 bytes
  void woa_8group(const htr::HrxContext& ctx,
                  const htr::HrxBuffer& y_bf16,
                  const htr::HrxBuffer& x_bf16,
                  const HtrW11Linear w8[8],
                  const htr::HrxBuffer& scratch_x,
                  const htr::HrxBuffer& scratch_y,
                  int T) const;

  // Batched grid_z=8 packed wo_a: 3 kernel launches total (rht128 + gemv_sk_mT + finalize, or qraw_wmma).
  // scratch_x: >= T * 8 * N_g * 2 bytes (F16).
  void woa_8group_packed(const htr::HrxContext& ctx,
                         const htr::HrxBuffer& y_bf16,
                         const htr::HrxBuffer& x_bf16,
                         const HtrW11Woa8Packed& wp,
                         const htr::HrxBuffer& scratch_x,
                         const htr::HrxBuffer& scratch_y,
                         int T) const;


  void woa_8group_packed_inv_rope(const htr::HrxContext& ctx,
                                  const htr::HrxBuffer& y_bf16,
                                  const htr::HrxBuffer& x_bf16,
                                  const HtrW11Woa8Packed& wp,
                                  const htr::HrxBuffer& scratch_x,
                                  const htr::HrxBuffer& scratch_y,
                                  const htr::HrxBuffer& rope_cos_f32,
                                  const htr::HrxBuffer& rope_sin_f32,
                                  int T, int start_pos,
                                  int x_in_stride_override = 0,
                                  int y_row_stride_override = 0) const;

  // Optional raw tile dequantization to BF16 [M, N] (used for unit verification / large-T WMMA fallback).
  //   dst_bf16: [M, N] BF16
  void dequant_linear_bf16(const htr::HrxContext& ctx,
                           const htr::HrxBuffer& dst_bf16,
                           const htr::HrxBuffer& qweight, size_t qw_byte_off,
                           const htr::HrxBuffer& scales, size_t sc_byte_off,
                           const htr::HrxBuffer& su, size_t su_byte_off,
                           const htr::HrxBuffer& sv, size_t sv_byte_off,
                           int M, int N, int k4) const;

  // Routed MoE decode (T=1..8, top_k=6):
  //   1. Computes x_rot = RHT-128(w13.su, x_bf16) ONCE per layer (when w13.shared_layer_su=true).
  //   2. For each (t, slot in 0..top_k-1):
  //        - Reads w13.meta[eid] (word_offset, k4) -> dispatches compile-time k4 kernel
  //        - Computes gate/up [4608] -> sv13 RHT-128 -> SwiGLU(limit=10.0) -> mid [2304]
  //          (Note: verify exact sv13 placement: W = Sv * Ho * Q * Hi * Su, so Sv*Ho applies to output rows)
  //        - Applies w2.su[eid] RHT-128 -> w2 -> sv2 RHT-128 * scale * (topk_wt * route_scale)
  //        - Accumulates into y_acc_f32[t, 5120]
  //   topk_ids: I32 [T * top_k], topk_wts: F32 [T * top_k] (already normalized, multiplied by route_scale inside OR caller passes scaled - see contract below)
  //   CONTRACT: Caller passes raw normalized topk_wts; kernel multiplies by route_scale (1.5f).
  //   scratch_x_rot: >= T * N_in * 2 bytes (F16/BF16)
  //   scratch_mid:   >= T * top_k * 4608 * 4 bytes (F32)
  //   scratch_h:     >= T * top_k * 2304 * 2 bytes (F16/BF16)
  //   scratch_out:   >= T * top_k * 5120 * 4 bytes (F32)
  void moe_routed_decode(const htr::HrxContext& ctx,
                         const htr::HrxBuffer& y_acc_f32,
                         const htr::HrxBuffer& x_bf16,
                         const HtrW11MoeLayer& layer,
                         const htr::HrxBuffer& topk_ids_i32,
                         const htr::HrxBuffer& topk_wts_f32,
                         const htr::HrxBuffer& scratch_x_rot,
                         const htr::HrxBuffer& scratch_mid,
                         const htr::HrxBuffer& scratch_h,
                         const htr::HrxBuffer& scratch_out,
                         int T, int top_k,
                         float swiglu_limit = 10.0f,
                         float route_scale = 1.5f,
                         bool skip_rht_x = false) const;

  // Split two-stage K3P decode/verify for wait_gu_ready() -> w13 -> wait_all_ready() -> w2 overlap.
  // Stage 1: RHT128(x) + plan_gpu (if T>=2) + w13 + SwiGLU+RHT128(w2.su) -> scratch_h.
  // Stage 2: w2 + combine_acc_f32 -> y_acc_f32.
  void moe_routed_decode_k3p_w13(const htr::HrxContext& ctx,
                                 const htr::HrxBuffer& x_bf16,
                                 const HtrW11MoeLayer& layer,
                                 const htr::HrxBuffer& topk_ids_i32,
                                 const htr::HrxBuffer& scratch_x_rot,
                                 const htr::HrxBuffer& scratch_mid,
                                 const htr::HrxBuffer& scratch_h,
                                 int T, int top_k,
                                 float swiglu_limit = 10.0f,
                                 bool skip_rht_x = false) const;
  void moe_routed_decode_k3p_w2(const htr::HrxContext& ctx,
                                const htr::HrxBuffer& y_acc_f32,
                                const HtrW11MoeLayer& layer,
                                const htr::HrxBuffer& topk_ids_i32,
                                const htr::HrxBuffer& topk_wts_f32,
                                const htr::HrxBuffer& scratch_h,
                                const htr::HrxBuffer& scratch_out,
                                int T, int top_k,
                                float route_scale = 1.5f,
                                bool skip_combine = false) const;

  // Plan-driven subset K3P decode/verify primitives for Hits-Before-Misses GPU/NVMe overlap:
  // Run cached hit experts (Pass A) on GPU in parallel with 2x NVMe DMA for missed experts (Pass B),
  // then execute one identical k=0..top_k-1 combine (bit-exact with single-pass).
  void moe_routed_decode_k3p_rht_x(const htr::HrxContext& ctx,
                                   const htr::HrxBuffer& x_bf16,
                                   const HtrW11MoeLayer& layer,
                                   const htr::HrxBuffer& topk_ids_i32,
                                   const htr::HrxBuffer& scratch_x_rot,
                                   int T, int top_k,
                                   bool skip_rht_x = false) const;
  void moe_routed_decode_k3p_plan_w13(const htr::HrxContext& ctx,
                                      const HtrW11MoeLayer& layer,
                                      const htr::HrxBuffer& topk_ids_i32,
                                      const htr::HrxBuffer& scratch_x_rot,
                                      const htr::HrxBuffer& scratch_mid,
                                      const htr::HrxBuffer& scratch_h,
                                      const htr::HrxBuffer& plan_grp_e,
                                      const htr::HrxBuffer& plan_grp_off,
                                      const htr::HrxBuffer& plan_grp_cnt,
                                      const htr::HrxBuffer& plan_sorted_sl,
                                      const htr::HrxBuffer& plan_sorted_tk,
                                      const htr::HrxBuffer& plan_num_grp,
                                      uint32_t ng_host, int max_cnt,
                                      int T, int top_k,
                                      float swiglu_limit = 10.0f, bool run_swiglu = true) const;
  void moe_routed_decode_k3p_plan_w2(const htr::HrxContext& ctx,
                                     const HtrW11MoeLayer& layer,
                                     const htr::HrxBuffer& scratch_h,
                                     const htr::HrxBuffer& scratch_out,
                                     const htr::HrxBuffer& plan_grp_e,
                                     const htr::HrxBuffer& plan_grp_off,
                                     const htr::HrxBuffer& plan_grp_cnt,
                                     const htr::HrxBuffer& plan_sorted_sl,
                                     const htr::HrxBuffer& plan_num_grp,
                                     uint32_t ng_host, int max_cnt) const;
  void moe_routed_decode_k3p_plan_w2_bf16(const htr::HrxContext& ctx,
                                          const HtrW11MoeLayer& layer,
                                          const htr::HrxBuffer& scratch_h,
                                          const htr::HrxBuffer& scratch_out_bf16,
                                          const htr::HrxBuffer& plan_grp_e,
                                          const htr::HrxBuffer& plan_grp_off,
                                          const htr::HrxBuffer& plan_grp_cnt,
                                          const htr::HrxBuffer& plan_sorted_sl,
                                          const htr::HrxBuffer& plan_sorted_tk,
                                          const htr::HrxBuffer& plan_num_grp,
                                          uint32_t ng_host) const;
  void moe_routed_decode_k3p_combine(const htr::HrxContext& ctx,
                                     const htr::HrxBuffer& y_acc_f32,
                                     const HtrW11MoeLayer& layer,
                                     const htr::HrxBuffer& topk_wts_f32,
                                     const htr::HrxBuffer& scratch_out,
                                     int T, int top_k,
                                     float route_scale = 1.5f) const;

  // Streaming Layer-First K3P prefill on a caller-provided subset of expert groups (e.g. hits or a miss batch).
  // Caller runs rht128_bf16 once into scratch_x_rot, then invokes this for hits + each miss batch,
  // and finally calls moe_combine_bf16_to_f32() once for the whole chunk!
  void moe_k3p_prefill_groups(const htr::HrxContext& ctx,
                              const HtrW11MoeLayer& layer,
                              const htr::HrxBuffer& scratch_x_rot,
                              const htr::HrxBuffer& scratch_h,
                              const htr::HrxBuffer& scratch_out,
                              const htr::HrxBuffer& grp_e,
                              const htr::HrxBuffer& grp_off,
                              const htr::HrxBuffer& grp_cnt,
                              const htr::HrxBuffer& sorted_sl,
                              const htr::HrxBuffer& sorted_tk,
                              const htr::HrxBuffer& num_grp,
                              uint32_t max_groups,
                              int max_cnt_in_batch,
                              float swiglu_limit = 10.0f,
                              int min_cnt_in_batch = 1) const;
  void moe_combine_bf16_to_f32(const htr::HrxContext& ctx,
                               const htr::HrxBuffer& scratch_out_bf16,
                               const htr::HrxBuffer& topk_wts_f32,
                               size_t wts_off,
                               const htr::HrxBuffer& y_acc_f32,
                               size_t y_off,
                               int M2, int T, int top_k,
                               float route_scale,
                               bool overwrite_y) const;

  // Routed MoE prefill (any T >= 1; Phase 1 uses tile-dequant/WMMA or batched decode fallback).
  bool moe_routed_prefill(const htr::HrxContext& ctx,
                          const htr::HrxBuffer& y_acc_f32,
                          const htr::HrxBuffer& x_bf16,
                          const HtrW11MoeLayer& layer,
                          const htr::HrxBuffer& topk_ids_i32,
                          const htr::HrxBuffer& topk_wts_f32,
                          const htr::HrxBuffer& scratch_x_rot,
                          const htr::HrxBuffer& scratch_mid,
                          const htr::HrxBuffer& scratch_h,
                          const htr::HrxBuffer& scratch_out,
                          int T, int top_k,
                          float swiglu_limit = 10.0f,
                          float route_scale = 1.5f,
                          bool overwrite_y = false,
                          bool skip_combine = false) const;

  // True when MoE prefill runs a whole chunk in one pass on the packed weights: FP16 by default, INT8 with DSV41_IU8_MOE=1.
  bool moe_one_pass(const HtrW11MoeLayer& layer) const;
  bool use_packed_f16_moe(const HtrW11MoeLayer& layer) const;
  // True when moe_routed_prefill(skip_combine=true) will leave the combine step to the caller.
  // Only then may the shared-expert output be BF16: every other MoE path adds FP32 into that buffer.
  bool moe_prefill_can_skip_combine(const HtrW11MoeLayer& layer, const htr::HrxBuffer& scratch_x_rot,
                                    const htr::HrxBuffer& scratch_mid, const htr::HrxBuffer& scratch_h,
                                    const htr::HrxBuffer& scratch_out, int T, int top_k) const;
  bool has_b1_fusions() const { return has_b1_fusions_; }
  void b1_wqa_wkv_fused(const htr::HrxContext& ctx,
                        const htr::HrxBuffer& q_out, const htr::HrxBuffer& k_out,
                        const htr::HrxBuffer& x_q_f16, const htr::HrxBuffer& x_k_f16,
                        const HtrW11Linear& wq_a, const HtrW11Linear& wkv) const;
  void b1_sh_w1w3_swiglu_rht128_f16(const htr::HrxContext& ctx,
                                    const htr::HrxBuffer& out_f16,
                                    const htr::HrxBuffer& x_w1_f16, const htr::HrxBuffer& x_w3_f16,
                                    const HtrW11Linear& sh_w1, const HtrW11Linear& sh_w3,
                                    const htr::HrxBuffer& sh_w2_su, float swiglu_lim) const;

 private:
  bool ready_ = false;
  bool wmma_ready_ = false;
  bool moe_dedup_ready_ = false;
  bool fused_wmma_ready_ = false;
  bool has_soa_k20_ = false;
  bool has_soa_k20_m16_ = false;
  bool has_soa_k20_pf_ = false;
  bool has_soa_k20_t16_ = false;
  bool has_soa_k12_t16_ = false;
  bool has_soa_k16_t16_ = false;
  bool has_soa_k12_t16_ks4_ = false;
  bool has_soa_k16_t16_ks2_ = false;
  bool has_soa_k16_t16_ks4_ = false;
  bool has_soa_k20_t16_ks4_ = false;
  bool has_dual_soa_k16_t16_ = false;
  bool has_dual_soa_k16_t16_ks4_ = false;
  bool has_dual_soa_k20_t16_ks4_ = false;
  bool has_woa8_soa_k12_t16_ = false;
  bool has_woa8_soa_t16_ = false;
  bool has_woa8_soa_pf_ = false;
  bool has_soa_k16_ = false;
  bool has_soa_k16_m16_ = false;
  bool has_soa_k16_pf_ = false;
  bool woa8_ready_ = false;
  bool has_woa8_inv_rope_ = false;
  bool has_multi_su_f16_ = false;
  bool has_swiglu_rht128_f16_ = false;
  bool moe_sk_ready_ = false;
  bool has_soa_moe_ = false;
  bool has_soa_moe_dedup_ = false;
  bool has_soa_moe_pf_ = false;
  bool iu8_ready_ = false;
  bool force_f16_dense_ = false;
  bool prefill_kernels_ = false;
  bool force_f16_woa8_ = false;
  int t16_min_t_default_ = 2;
  bool has_gumbel_argmax_ = false;
  bool has_b1_w1_epi_ = false;
  bool has_t64_soa_ = false;
  bool has_t64_soa_k16_ = false;
  bool has_t64_soa_k16_sk_ = false;
  bool has_t64_soa_k20_sk_ = false;
  bool has_plan_split_4tier_ = false;
  bool has_moe_m3_32x128_ = false;
  bool has_b1_fusions_ = false;
  bool has_moe_k3p_ = false;
  bool has_moe_k3p_f16_ = false;
  htr::HrxModule mod_plan_split4_;
  htr::HrxModule mod_b1_fusions_;
  htr::HrxBuffer t4_grp_e_;
  htr::HrxBuffer t4_grp_off_;
  htr::HrxBuffer t4_grp_cnt_;
  htr::HrxBuffer t4_num_grp_;
  htr::HrxModule mod_rht_;
  htr::HrxModule mod_gumbel_;
  htr::HrxModule mod_b1_ring4_;
  htr::HrxModule mod_t64_soa_;
  htr::HrxModule mod_moe_f16_;
  htr::HrxModule mod_moe_k3p_;
  htr::HrxModule mod_moe_k3p_f16_;
  htr::HrxModule mod_moe_k3p_d8_;
  bool has_moe_k3p_d8_ = false;
  bool has_moe_k3p_d8_bf16_ = false;
  htr::HrxModule mod_moe_few_;
  htr::HrxModule mod_dense_f16_;
  // FP16 prefill multiply, 32 to 256 tokens per workgroup. Return false when the matrix or T needs another path.
  bool dense_f16_blocks(const htr::HrxContext& ctx, const htr::HrxBuffer& y, size_t y_off,
                      const htr::HrxBuffer& x_bf16, size_t x_off, const HtrW11Linear& w,
                      const htr::HrxBuffer& scratch_x, int T, bool out_bf16, int x_stride) const;
  bool dense_f16_blocks_prequant(const htr::HrxContext& ctx, const htr::HrxBuffer& y, size_t y_off,
                                 const htr::HrxBuffer& x_f16, size_t x_off, const HtrW11Linear& w,
                                 int T, bool out_bf16) const;
  bool woa8_f16_blocks(const htr::HrxContext& ctx, const htr::HrxBuffer& y_bf16, const htr::HrxBuffer& x_bf16,
                       const HtrW11Woa8Packed& wp, const htr::HrxBuffer& scratch_x, int T, int x_stride, int y_stride,
                       const htr::HrxBuffer* rope_cos = nullptr, const htr::HrxBuffer* rope_sin = nullptr,
                       const std::vector<RopeSpan>& spans = {}) const;
  htr::HrxModule mod_dense_;
  htr::HrxModule mod_moe_;
  htr::HrxModule mod_ops_;
  htr::HrxBuffer wmma_slab_bf16_;   // reusable <= 64 MiB BF16 weight dequant slab
  htr::HrxBuffer wmma_xgath_bf16_;  // reusable gathered X buffer for MoE prefill
  htr::HrxBuffer wmma_gate_f32_;    // reusable gate/up F32 buffer for MoE prefill
  htr::HrxBuffer wmma_mid_bf16_;    // reusable SwiGLU BF16 buffer for MoE prefill
  htr::HrxBuffer wmma_y_f32_;       // reusable expert Y F32 buffer for MoE prefill
  mutable htr::HrxBuffer partial_spare_;  // for a second dense layer running at the same time
  mutable htr::HrxBuffer sk_partial_f32_;   // reusable Split-K partial accumulator buffer
  // Reusable GPU MoE planner buffers (HrxGraph-safe, zero host syncs, up to T=512 * top_k=6 = 3072 slots)
  htr::HrxBuffer plan_grp_e_;       // I32 [4096]
  htr::HrxBuffer plan_grp_off_;     // I32 [4096]
  htr::HrxBuffer plan_grp_cnt_;     // I32 [4096]
  htr::HrxBuffer plan_sorted_sl_;   // I32 [4096]
  htr::HrxBuffer plan_sorted_tk_;   // I32 [4096]
  htr::HrxBuffer plan_num_grp_;     // I32 [16]
  htr::HrxBuffer b1_plan_off_;      // I32 [16] = {0,1,...,15} (static B=1 dedup_soa plan)
  htr::HrxBuffer b1_plan_cnt_;      // I32 [16] = {1,1,...,1}
  htr::HrxBuffer b1_plan_tk0_;      // I32 [16] = {0,0,...,0}
  htr::HrxBuffer b1_plan_ng6_;      // I32 [4]  = {6,0,0,0}
  htr::HrxBuffer moe_sk_partial_;   // F32 reusable Split-K partial buffer for T=1/small-T MoE
  htr::HrxBuffer iu8_ascale_;       // F32 [16384] per-token/slot INT8 WMMA activation scales (64 KiB)
  htr::HrxBuffer iu8_abias_;        // F32 [16384] per-token/slot INT8 WMMA zero-point biases (64 KiB)
};

}  // namespace dsv41
