#include "dsv41_ops_hrx.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace dsv41 {

namespace {

inline constexpr const char* kSymMhcMixesPart =
    "_ZN5dsv4112_GLOBAL__N_116k_mhc_mixes_partEPfS1_iPKtPKfi";
inline constexpr const char* kSymMhcSinkhornFinish =
    "_ZN5dsv4112_GLOBAL__N_121k_mhc_sinkhorn_finishEPfS1_S1_PKfS3_iS3_S3_iffi";
inline constexpr const char* kSymMhcPreRmsnorm =
    "_ZN5dsv4112_GLOBAL__N_117k_mhc_pre_rmsnormEPtPKtPKfS3_if";
inline constexpr const char* kSymMhcPost =
    "_ZN5dsv4112_GLOBAL__N_110k_mhc_postEPtPKtS3_PKfS5_ii";
inline constexpr const char* kSymHcMean =
    "_ZN5dsv4112_GLOBAL__N_19k_hc_meanEPtPKtii";
inline constexpr const char* kSymRmsnorm =
    "_ZN5dsv4112_GLOBAL__N_19k_rmsnormEPtPKtS3_if";
inline constexpr const char* kSymRopeInplace =
    "_ZN5dsv4112_GLOBAL__N_114k_rope_inplaceEPtPKfS3_iiiiiib";
inline constexpr const char* kSymSwigluBf16 =
    "_ZN5dsv4112_GLOBAL__N_113k_swiglu_bf16EPtPKfS3_S3_iif";
inline constexpr const char* kSymAddF32ToBf16 =
    "_ZN5dsv4112_GLOBAL__N_117k_add_f32_to_bf16EPtPKfm";
inline constexpr const char* kSymF32ToBf16 =
    "_ZN5dsv4112_GLOBAL__N_113k_f32_to_bf16EPtPKfm";
inline constexpr const char* kSymAddF32Inplace =
    "_ZN5dsv4112_GLOBAL__N_117k_add_f32_inplaceEPfPKfi";
inline constexpr const char* kSymRouterTopk =
    "_ZN5dsv4112_GLOBAL__N_113k_router_topkEPiPfS1_PKfS4_iiif";
inline constexpr const char* kSymPackNvfp4Kv =
    "k_pack_nvfp4_kv";
inline constexpr const char* kSymIdxKNormRopePackFp4 =
    "k_idx_k_norm_rope_pack_fp4";
inline constexpr const char* kSymSparseAttn =
    "_ZN5dsv4112_GLOBAL__N_113k_sparse_attnEPtPKtS3_ibiS3_PKiiPKfiiif";
inline constexpr const char* kSymCompressorPool2Batch =
    "k_compressor_pool2_batch";
inline constexpr const char* kSymCompCr2StepBatched =
    "k_comp_cr2_step_batched";
inline constexpr const char* kSymCompWriteKvIdxBatched =
    "k_comp_write_kv_idx_batched";
inline constexpr const char* kSymWriteWindowKv =
    "_ZN5dsv4112_GLOBAL__N_117k_write_window_kvEPtPKtiiii";
inline constexpr const char* kSymCopyWindowHist =
    "k_copy_window_hist";
inline constexpr const char* kSymIndexerScores =
    "k_indexer_scores";
inline constexpr const char* kSymIndexerTopkCausal =
    "k_indexer_topk_causal";
inline constexpr const char* kSymSelectCandidateBlocks =
    "_ZN5dsv4112_GLOBAL__N_125k_select_candidate_blocksEPhPKfiiiii";
inline constexpr const char* kSymEngramGateFused =
    "k_engram_gate_fused";
inline constexpr const char* kSymArgmaxF32 =
    "_ZN5dsv4112_GLOBAL__N_112k_argmax_f32EPiPKfi";
inline constexpr const char* kSymArgmaxF32Part = "k_argmax_f32_part";
inline constexpr const char* kSymArgmaxF32Finish = "k_argmax_f32_finish";
inline constexpr const char* kSymBf16LinearBf16 =
    "_ZN5dsv4112_GLOBAL__N_113k_bf16_linearILb1EEEvPvPKtS4_iii";
inline constexpr const char* kSymBf16LinearF32 =
    "_ZN5dsv4112_GLOBAL__N_113k_bf16_linearILb0EEEvPvPKtS4_iii";
inline constexpr const char* kSymBf16WmmaBf16 = "k_bf16_wmma_gemm_bf16";
inline constexpr const char* kSymBf16WmmaF32  = "k_bf16_wmma_gemm_f32";
inline constexpr const char* kSymBf16GemvT1Bf16 = "k_bf16_gemv_mt_1_bf16";
inline constexpr const char* kSymBf16GemvT1F32  = "k_bf16_gemv_mt_1_f32";
inline constexpr const char* kSymBf16Wmma128Bf16 = "k_bf16_wmma_gemm_128_bf16";
inline constexpr const char* kSymBf16Wmma128F32  = "k_bf16_wmma_gemm_128_f32";
inline constexpr const char* kSymBf16GemvMtBf16[8] = {
    "k_bf16_gemv_mt_1_bf16", "k_bf16_gemv_mt_2_bf16",
    "k_bf16_gemv_mt_3_bf16", "k_bf16_gemv_mt_4_bf16",
    "k_bf16_gemv_mt_5_bf16", "k_bf16_gemv_mt_6_bf16",
    "k_bf16_gemv_mt_7_bf16", "k_bf16_gemv_mt_8_bf16",
};
inline constexpr const char* kSymBf16GemvMtF32[8] = {
    "k_bf16_gemv_mt_1_f32", "k_bf16_gemv_mt_2_f32",
    "k_bf16_gemv_mt_3_f32", "k_bf16_gemv_mt_4_f32",
    "k_bf16_gemv_mt_5_f32", "k_bf16_gemv_mt_6_f32",
    "k_bf16_gemv_mt_7_f32", "k_bf16_gemv_mt_8_f32",
};
inline constexpr const char* kSymBf16GemvMtKs2F32[8] = {
    "k_bf16_gemv_mt_1_ks2_f32", "k_bf16_gemv_mt_2_ks2_f32",
    "k_bf16_gemv_mt_3_ks2_f32", "k_bf16_gemv_mt_4_ks2_f32",
    "k_bf16_gemv_mt_5_ks2_f32", "k_bf16_gemv_mt_6_ks2_f32",
    "k_bf16_gemv_mt_7_ks2_f32", "k_bf16_gemv_mt_8_ks2_f32",
};
inline constexpr const char* kSymMhcMixesPartBf16          = "k_mhc_mixes_part_bf16";
inline constexpr const char* kSymMhcMixesPrefillF32        = "k_mhc_mixes_prefill_f32";
inline constexpr const char* kSymMhcPostF32                = "k_mhc_post_f32";
inline constexpr const char* kSymMhcPostProjNt             = "k_mhc_post_proj_nt";
inline constexpr const char* kSymMhcPostProjNtF32          = "k_mhc_post_proj_nt_f32";
inline constexpr const char* kSymMhcPostProjNtMt[5] = {
    "k_mhc_post_proj_nt_mt_2", "k_mhc_post_proj_nt_mt_3",
    "k_mhc_post_proj_nt_mt_4", "k_mhc_post_proj_nt_mt_5",
    "k_mhc_post_proj_nt_mt_6",
};
inline constexpr const char* kSymMhcPostProjNtF32Mt[5] = {
    "k_mhc_post_proj_nt_f32_mt_2", "k_mhc_post_proj_nt_f32_mt_3",
    "k_mhc_post_proj_nt_f32_mt_4", "k_mhc_post_proj_nt_f32_mt_5",
    "k_mhc_post_proj_nt_f32_mt_6",
};
inline constexpr const char* kSymMhcPostMixesPrefillNtBf16 = "k_mhc_post_mixes_prefill_nt_bf16";
inline constexpr const char* kSymMhcPostMixesPrefillNtF32  = "k_mhc_post_mixes_prefill_nt_f32";
inline constexpr const char* kSymLoomMhcPfBf16 = "dsv41_mhc_post_mixes_prefill_loom_bf16";
inline constexpr const char* kSymLoomMhcPfF32  = "dsv41_mhc_post_mixes_prefill_loom_f32";
inline constexpr const char* kSymLoomMhcT64Bf16 = "dsv41_mhc_post_mixes_t64_loom_bf16";
inline constexpr const char* kSymLoomMhcT64F32  = "dsv41_mhc_post_mixes_t64_loom_f32";
inline constexpr const char* kSymLoomMhcComb6F32 = "dsv41_mhc_post_comb6_mixes_t64_loom_f32";
inline constexpr const char* kSymLoomMhcComb6Bf16 = "dsv41_mhc_post_comb6_mixes_t64_loom_bf16";
inline constexpr const char* kSymLoomMhcT32Bf16 = "dsv41_mhc_post_mixes_t32_loom_bf16";
inline constexpr const char* kSymLoomMhcT32F32  = "dsv41_mhc_post_mixes_t32_loom_f32";
inline constexpr const char* kSymLoomMhcComb6T32Bf16 = "dsv41_mhc_post_comb6_mixes_t32_loom_bf16";
inline constexpr const char* kSymLoomMhcT16Bf16 = "dsv41_mhc_post_mixes_t16_loom_bf16";
inline constexpr const char* kSymLoomMhcT16F32  = "dsv41_mhc_post_mixes_t16_loom_f32";
inline constexpr const char* kSymLoomMhcComb6T16Bf16 = "dsv41_mhc_post_comb6_mixes_t16_loom_bf16";
inline constexpr const char* kSymLoomMhcSk1Bf16 = "dsv41_mhc_post_mixes_sk1_loom_bf16";
inline constexpr const char* kSymLoomMhcSk1F32  = "dsv41_mhc_post_mixes_sk1_loom_f32";
inline constexpr const char* kSymLoomMhcPostT1Bf16 = "dsv41_mhc_post_t1_loom_bf16";
inline constexpr const char* kSymLoomMhcPostT1F32  = "dsv41_mhc_post_t1_loom_f32";
inline constexpr const char* kSymLoomHcFn120       = "dsv41_hc_fn_120_loom";
inline constexpr const char* kSymLoomMhcSk5        = "dsv41_mhc_sinkhorn_finish_5_loom";
inline constexpr const char* kSymLoomMhcPostMtBf16 = "dsv41_mhc_post_mt_loom_bf16";
inline constexpr const char* kSymLoomMhcPostMtF32  = "dsv41_mhc_post_mt_loom_f32";
inline constexpr const char* kSymLoomHcFn120Mt     = "dsv41_hc_fn_120_mt_loom";
inline constexpr const char* kSymLoomMhcSk5Mt      = "dsv41_mhc_sinkhorn_finish_5_mt_loom";
inline constexpr const char* kSymLoomSparseAttn = "dsv41_sparse_attn_prefill_loom";
inline constexpr const char* kSymLoomDecodeAttn = "dsv41_sparse_attn_decode_loom";
inline constexpr const char* kSymLoomDecodeAttn2H = "dsv41_sparse_attn_decode_2h_loom";
inline constexpr const char* kSymLoomDecodeAttnReduce = "dsv41_sparse_attn_splitk_reduce_loom";
inline constexpr const char* kSymLoomMqaV4Dual = "dsv41_mqa_v4_dual_loom";
inline constexpr const char* kSymLoomMqaV5Bk16 = "dsv41_mqa_v5_bk16_loom";
inline constexpr const char* kSymLoomMqaV6Bk32 = "dsv41_mqa_v6_bk32_pipe_loom";
inline constexpr const char* kSymLoomMqaV6Bf16 = "dsv41_mqa_v6_bk32_bf16_loom";
inline constexpr const char* kSymLoomCompUnpackBf16 = "dsv41_comp_kv_unpack_bf16_loom";
inline constexpr const char* kSymLoomSnapshotCarryRing = "dsv41_snapshot_carry_ring_loom";
inline constexpr const char* kSymLoomKvNormRopeWin = "dsv41_kv_norm_rope_win_loom";
inline constexpr const char* kSymLoomQRopeInplace = "dsv41_q_rope_inplace_loom";
inline constexpr const char* kSymLoomQkvRopeWin = "dsv41_qkv_rope_win_loom";
inline constexpr const char* kSymLoomDecodeAttnReduceInvRope = "dsv41_sparse_attn_splitk_reduce_invrope_loom";
inline constexpr const char* kSymLoomMhcSk5PreT1 = "dsv41_mhc_sk5_pre_rmsnorm_t1_loom";
inline constexpr const char* kSymLoomMhcSk5PreMt = "dsv41_mhc_sk5_pre_rmsnorm_mt_loom";
inline constexpr const char* kSymIndexerScoresWmma         = "k_indexer_scores_wmma";
inline constexpr const char* kSymBuildIdxBmw               = "k_build_idx_bmw";
inline constexpr const char* kSymIndexerBmwUbWmma          = "k_indexer_bmw_ub_wmma";
inline constexpr const char* kSymBmwMakeSeedMask           = "k_bmw_make_seed_mask";
inline constexpr const char* kSymBmwMakeSurvMask           = "k_bmw_make_surv_mask";
inline constexpr const char* kSymSparseAttnMqaWmma         = "k_sparse_attn_mqa_wmma";
inline constexpr const char* kSymSparseAttnMqaWmmaV2       = "k_sparse_attn_mqa_wmma_v2";
inline constexpr const char* kSymSparseAttnMqaWmmaV2Bk16   = "k_sparse_attn_mqa_wmma_v2_bk16";
inline constexpr const char* kSymSnapshotCarryRing         = "k_snapshot_carry_ring";

bool env_flag_enabled(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

bool has_export(const htr::HrxModule& mod, const char* sym) {
  try {
    (void)mod.get_export(sym);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

}  // namespace

void Dsv41OpsHrx::init(const htr::HrxContext& ctx, const std::string& hsaco_path) {
  mod_ = ctx.load_hsaco(hsaco_path);

  static const char* const kRequired[] = {
      kSymMhcMixesPart, kSymMhcSinkhornFinish, kSymMhcPreRmsnorm, kSymMhcPost, kSymHcMean,
      kSymRmsnorm, kSymRopeInplace, kSymSwigluBf16, kSymAddF32ToBf16, kSymF32ToBf16,
      kSymAddF32Inplace, kSymRouterTopk, kSymPackNvfp4Kv, kSymIdxKNormRopePackFp4,
      kSymSparseAttn, kSymCompressorPool2Batch, kSymCompCr2StepBatched,
      kSymCompWriteKvIdxBatched, kSymWriteWindowKv, kSymCopyWindowHist, kSymIndexerScores,
      kSymIndexerTopkCausal, kSymSelectCandidateBlocks, kSymEngramGateFused, kSymArgmaxF32,
      kSymBf16LinearBf16, kSymBf16LinearF32, kSymBf16WmmaBf16, kSymBf16WmmaF32,
      kSymBf16GemvT1Bf16, kSymBf16GemvT1F32,
  };
  for (const char* sym : kRequired) {
    (void)mod_.get_export(sym);
  }

  has_mqa_wmma_ = has_export(mod_, kSymSparseAttnMqaWmma);
  has_par_argmax_ = has_export(mod_, kSymArgmaxF32Part) && has_export(mod_, kSymArgmaxF32Finish);
  if (has_par_argmax_ && !argmax_part_val_) {
    argmax_part_val_ = const_cast<htr::HrxContext&>(ctx).alloc_buffer(128u * sizeof(float), false, false);
    argmax_part_idx_ = const_cast<htr::HrxContext&>(ctx).alloc_buffer(128u * sizeof(int32_t), false, false);
  }
  has_mhc_post_f32_ = has_export(mod_, kSymMhcPostF32);
  has_mhc_prefill_ = has_export(mod_, kSymMhcMixesPrefillF32) &&
                     has_export(mod_, kSymMhcMixesPartBf16);
  has_mhc_post_mixes_nt_ =
      has_export(mod_, kSymMhcPostProjNt) &&
      has_export(mod_, kSymMhcPostProjNtF32) &&
      has_export(mod_, kSymMhcPostMixesPrefillNtBf16) &&
      has_export(mod_, kSymMhcPostMixesPrefillNtF32);
  for (int i = 0; i < 5 && has_mhc_post_mixes_nt_; ++i) {
    if (!has_export(mod_, kSymMhcPostProjNtMt[i]) ||
        !has_export(mod_, kSymMhcPostProjNtF32Mt[i])) {
      has_mhc_post_mixes_nt_ = false;
    }
  }
  has_loom_mhc_pf_ = false;
  has_loom_mhc_t64_ = false;
  has_loom_mhc_comb6_ = false;
  has_loom_mhc_comb6_bf16_ = false;
  has_loom_mhc_sk1_ = false;
  has_loom_sparse_attn_ = false;
  has_loom_decode_attn_ = false;
  has_loom_decode_attn_2h_ = false;
  has_loom_qkv_fused_ = false;
  has_loom_qkv_rope_win_ = false;
  has_loom_decode_attn_invrope_ = false;
  has_loom_mhc_sk5_pre_par_ = false;
  if (!env_flag_enabled("DSV41_NO_LOOM_PREFILL")) {
    const auto pf_path = std::filesystem::path(hsaco_path).parent_path() / "dsv41_prefill.hsaco";
    if (std::filesystem::exists(pf_path)) {
      mod_prefill_ = ctx.load_hsaco(pf_path.string());
      has_loom_mhc_pf_ = has_export(mod_prefill_, kSymLoomMhcPfBf16) &&
                         has_export(mod_prefill_, kSymLoomMhcPfF32);
      has_loom_mhc_t64_ = has_export(mod_prefill_, kSymLoomMhcT64Bf16) &&
                          has_export(mod_prefill_, kSymLoomMhcT64F32);
      has_loom_mhc_comb6_ = has_export(mod_prefill_, kSymLoomMhcComb6F32);
      has_loom_mhc_comb6_bf16_ = has_export(mod_prefill_, kSymLoomMhcComb6Bf16);
      has_loom_mhc_sk1_ = has_export(mod_prefill_, kSymLoomMhcSk1Bf16) &&
                          has_export(mod_prefill_, kSymLoomMhcSk1F32);
      has_loom_mhc_t1_ = has_export(mod_prefill_, kSymLoomMhcPostT1Bf16) &&
                         has_export(mod_prefill_, kSymLoomMhcPostT1F32) &&
                         has_export(mod_prefill_, kSymLoomHcFn120) &&
                         has_export(mod_prefill_, kSymLoomMhcSk5);
      has_loom_mhc_mt_ = has_export(mod_prefill_, kSymLoomMhcPostMtBf16) &&
                         has_export(mod_prefill_, kSymLoomMhcPostMtF32) &&
                         has_export(mod_prefill_, kSymLoomHcFn120Mt) &&
                         has_export(mod_prefill_, kSymLoomMhcSk5Mt);
      has_loom_sparse_attn_ = has_export(mod_prefill_, kSymLoomSparseAttn);
      has_loom_decode_attn_ = has_export(mod_prefill_, kSymLoomDecodeAttn) &&
                              has_export(mod_prefill_, kSymLoomDecodeAttnReduce);
      has_loom_decode_attn_2h_ = has_export(mod_prefill_, kSymLoomDecodeAttn2H) &&
                                 has_export(mod_prefill_, kSymLoomDecodeAttnReduce);
      if (has_loom_decode_attn_ && !decode_attn_part_buf_) {
        // Max T*SK = 16 -> 2.03 MiB (100% GL2-resident across ALL T=1..16)
        decode_attn_part_buf_ = ctx.alloc_buffer(16u * 64u * 2080u, false, false);
      }
      has_loom_mqa_v4_dual_ = has_export(mod_prefill_, kSymLoomMqaV4Dual);
      has_loom_mqa_v5_bk16_ = has_export(mod_prefill_, kSymLoomMqaV5Bk16);
      has_loom_mqa_v6_bk32_ = has_export(mod_prefill_, kSymLoomMqaV6Bk32);
      has_loom_mqa_v6_bf16_ = has_export(mod_prefill_, kSymLoomMqaV6Bf16);
      has_loom_comp_unpack_ = has_export(mod_prefill_, kSymLoomCompUnpackBf16);
      has_loom_snapshot_carry_ring_ = has_export(mod_prefill_, kSymLoomSnapshotCarryRing);
      has_loom_qkv_fused_ = has_export(mod_prefill_, kSymLoomKvNormRopeWin) &&
                            has_export(mod_prefill_, kSymLoomQRopeInplace);
      has_loom_qkv_rope_win_ = has_export(mod_prefill_, kSymLoomQkvRopeWin);
      has_loom_decode_attn_invrope_ = has_loom_decode_attn_ &&
                                      has_export(mod_prefill_, kSymLoomDecodeAttnReduceInvRope);
      has_loom_mhc_sk5_pre_par_ = has_loom_mhc_t1_ && has_loom_mhc_mt_ &&
                                  has_export(mod_prefill_, kSymLoomMhcSk5PreT1) &&
                                  has_export(mod_prefill_, kSymLoomMhcSk5PreMt);
    }
  }
  has_mqa_short_t1k_ = false;
  {
    const auto ms_path = std::filesystem::path(hsaco_path).parent_path() / "dsv41_mqa_short_t1k.hsaco";
    if (std::filesystem::exists(ms_path)) {
      try {
        mod_mqa_short_ = ctx.load_hsaco(ms_path.string());
        (void)mod_mqa_short_.get_export("dsv41_mqa_short_t1k_loom");
        has_mqa_short_t1k_ = true;
      } catch (...) {
        has_mqa_short_t1k_ = false;
      }
    }
  }
  has_attn_opt_ = false;
  has_attn_opt_bk16_ = false;
  has_snapshot_carry_ring_ = has_loom_snapshot_carry_ring_;
  if (env_flag_enabled("DSV41_USE_HIP_ATTN_OPT")) {
    const auto ao_path = std::filesystem::path(hsaco_path).parent_path() / "dsv41_attn_opt.hsaco";
    if (std::filesystem::exists(ao_path)) {
      mod_attn_opt_ = ctx.load_hsaco(ao_path.string());
      has_attn_opt_ = has_export(mod_attn_opt_, kSymSparseAttnMqaWmmaV2);
      has_attn_opt_bk16_ = has_export(mod_attn_opt_, kSymSparseAttnMqaWmmaV2Bk16);
      if (!has_snapshot_carry_ring_) {
        has_snapshot_carry_ring_ = has_export(mod_attn_opt_, kSymSnapshotCarryRing);
      }
    }
  }
  // Optional Attn B1 (RoPE-CW, fused mHC, BMW-CSA2 v2) & B2 (Ragged BatchSeqMeta[G]).
  {
    const auto dir = std::filesystem::path(hsaco_path).parent_path();
    const auto b1_path = dir / "dsv41_attn_b1.hsaco";
    if (std::filesystem::exists(b1_path)) {
      mod_attn_b1_ = ctx.load_hsaco(b1_path.string());
      has_mhc_t1_sink_pre_ = has_export(mod_attn_b1_, "dsv41_mhc_t1_sink_pre_rmsnorm_loom");
      has_mhc_sink_pre_b_ = has_export(mod_attn_b1_, "dsv41_mhc_sink_pre_rmsnorm_b_loom");
      has_mhc_sink_pre_msu2_ = has_export(mod_attn_b1_, "dsv41_mhc_sink_pre_rmsnorm_msu2_i8_loom");
      has_mhc_sink_pre_msu3_ = has_export(mod_attn_b1_, "dsv41_mhc_sink_pre_rmsnorm_msu3_i8_loom");
      has_rope_cw_ = has_export(mod_attn_b1_, "dsv41_kv_norm_rope_win_cw_loom") &&
                     has_export(mod_attn_b1_, "dsv41_q_rope_inplace_cw_loom");
      has_bmw_v2_ = has_export(mod_attn_b1_, "dsv41_build_idx_bmw_v2_loom") &&
                    has_export(mod_attn_b1_, "dsv41_indexer_bmw_ub_v2_loom");
      has_attn_b1_ = has_mhc_t1_sink_pre_ || has_mhc_sink_pre_b_ || has_rope_cw_ || has_bmw_v2_;
    }
    const auto b2_path = dir / "dsv41_attn_b2_ragged.hsaco";
    if (std::filesystem::exists(b2_path)) {
      mod_attn_b2_ = ctx.load_hsaco(b2_path.string());
      has_attn_b2_ragged_ =
          has_export(mod_attn_b2_, "dsv41_kv_norm_rope_win_ragged_loom") &&
          has_export(mod_attn_b2_, "dsv41_q_rope_inplace_ragged_loom") &&
          has_export(mod_attn_b2_, "dsv41_woa_8group_packed_inv_rope_ragged_loom") &&
          has_export(mod_attn_b2_, "dsv41_sparse_attn_mqa_wmma_v2_ragged_loom");
    }
  }
  has_idx_wmma_ = has_export(mod_, kSymIndexerScoresWmma);
  has_loom_idx_scores_v2_ = false;
  {
    const size_t sl = hsaco_path.rfind('/');
    const std::string idx_dir = (sl == std::string::npos) ? "." : hsaco_path.substr(0, sl);
    const std::string idx_path = idx_dir + "/dsv41_idx_loom.hsaco";
    try {
      mod_idx_loom_ = ctx.load_hsaco(idx_path);
      has_loom_idx_scores_v2_ = has_export(mod_idx_loom_, "dsv41_idx_k_unpack_bf16_loom") &&
                                has_export(mod_idx_loom_, "dsv41_indexer_scores_bf16_wmma_v2_loom");
      std::fprintf(stderr, "[IDX_LOOM] scores_v2=%d from %s\n", has_loom_idx_scores_v2_, idx_path.c_str());
    } catch (...) {}
  }
  has_idx_bmw_ = has_export(mod_, kSymBuildIdxBmw) &&
                 has_export(mod_, kSymIndexerBmwUbWmma) &&
                 has_export(mod_, kSymBmwMakeSeedMask) &&
                 has_export(mod_, kSymBmwMakeSurvMask);
  has_bf16_wmma128_ = has_export(mod_, kSymBf16Wmma128Bf16) &&
                      has_export(mod_, kSymBf16Wmma128F32);
  has_bf16_mt_ = true;
  for (int i = 0; i < 8; ++i) {
    if (!has_export(mod_, kSymBf16GemvMtBf16[i]) ||
        !has_export(mod_, kSymBf16GemvMtF32[i])) {
      has_bf16_mt_ = false;
      break;
    }
  }
  has_bf16_mt_ks2_ = true;
  for (int i = 0; i < 8; ++i) {
    if (!has_export(mod_, kSymBf16GemvMtKs2F32[i])) {
      has_bf16_mt_ks2_ = false;
      break;
    }
  }

  dummy_buf_ = ctx.alloc_buffer(4096, true, true);
  std::memset(dummy_buf_.host_ptr(), 0, 4096);

  b_bail_zero_ = ctx.alloc_buffer(4, true, true);
  std::memset(b_bail_zero_.host_ptr(), 0, 4);

  ones_f32_ = ctx.alloc_buffer(static_cast<size_t>(kMaxOnes) * sizeof(float), true, true);
  auto* op = static_cast<float*>(ones_f32_.host_ptr());
  for (int i = 0; i < kMaxOnes; ++i) op[i] = 1.0f;

  ready_ = true;
}

void Dsv41OpsHrx::bf16_linear(const htr::HrxContext& ctx,
                              const htr::HrxBuffer& y, size_t y_off,
                              const htr::HrxBuffer& x_bf16, size_t x_off,
                              const htr::HrxBuffer& w_bf16, size_t w_off,
                              int T, int N, int K, bool out_bf16) const {
  if (T <= 0 || N <= 0 || K <= 0) return;
  static const bool no_bf16_opt = (std::getenv("DSV41_NO_BF16_OPT") != nullptr);
  hrx_buffer_ref_t refs[3] = {y.ref(y_off), x_bf16.ref(x_off), w_bf16.ref(w_off)};
  if (!no_bf16_opt && T >= 1 && T <= 8 && (K & 7) == 0 && (has_bf16_mt_ || T == 1)) {
    struct __attribute__((packed)) C { int32_t N, K; } c{N, K};
    static const bool no_bf16_ks2 = (std::getenv("DSV41_NO_BF16_KS2") != nullptr);
    if (!out_bf16 && has_bf16_mt_ks2_ && !no_bf16_ks2 && N <= 128 && K >= 2048) {
      ctx.dispatch(mod_, kSymBf16GemvMtKs2F32[T - 1],
                   static_cast<uint32_t>(N), 1, 1,
                   refs, 3, &c, sizeof(c), 64u, 1, 1);
      return;
    }
    const int wpg = (N <= 512) ? 2 : 8;
    const char* sym = has_bf16_mt_
        ? (out_bf16 ? kSymBf16GemvMtBf16[T - 1] : kSymBf16GemvMtF32[T - 1])
        : (out_bf16 ? kSymBf16GemvT1Bf16 : kSymBf16GemvT1F32);
    ctx.dispatch(mod_, sym,
                 static_cast<uint32_t>((N + wpg - 1) / wpg), 1, 1,
                 refs, 3, &c, sizeof(c), static_cast<uint32_t>(wpg * 32), 1, 1);
    return;
  }
  if (!no_bf16_opt && T >= 9 && (K & 63) == 0) {  // unused rows of the 64-row tile are masked
    struct __attribute__((packed)) C { int32_t M, N, K; } c{T, N, K};
    // Default OFF: k_bf16_wmma_gemm_128 rotates K-start by (bx*5 + by*11)&15, causing
    // batch-position-dependent router tie flips between serial and batched prefills.
    // Opt in via DSV41_USE_BF16_WMMA128=1.
    static const bool use_bf16_wmma128 = env_flag_enabled("DSV41_USE_BF16_WMMA128");
    if (has_bf16_wmma128_ && use_bf16_wmma128 && !force_bf16_wmma64_ && T >= 128 && N >= 128) {
      ctx.dispatch(mod_, out_bf16 ? kSymBf16Wmma128Bf16 : kSymBf16Wmma128F32,
                   static_cast<uint32_t>((N + 127) / 128),
                   static_cast<uint32_t>((T + 127) / 128), 1,
                   refs, 3, &c, sizeof(c), 256, 1, 1);
      return;
    }
    ctx.dispatch(mod_, out_bf16 ? kSymBf16WmmaBf16 : kSymBf16WmmaF32,
                 static_cast<uint32_t>((N + 31) / 32),
                 static_cast<uint32_t>((T + 63) / 64), 1,
                 refs, 3, &c, sizeof(c), 256, 1, 1);
    return;
  }
  struct __attribute__((packed)) C { int32_t T, N, K; } c{T, N, K};
  ctx.dispatch(mod_, out_bf16 ? kSymBf16LinearBf16 : kSymBf16LinearF32,
               static_cast<uint32_t>((N + 7) / 8),
               static_cast<uint32_t>(T), 1,
               refs, 3, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::mhc_mixes_part(const htr::HrxContext& ctx,
                                 const htr::HrxBuffer& partial_mix,
                                 const htr::HrxBuffer& partial_ss,
                                 const htr::HrxBuffer& x_bf16,
                                 const htr::HrxBuffer& hc_fn_f32,
                                 int T, int D) const {
  if (T <= 0) return;
  static const bool no_mhc_pf = (std::getenv("DSV41_NO_MHC_PF") != nullptr);
  // k_mhc_mixes_prefill_f32 and k_mhc_mixes_part_bf16 in dsv41_ops.hsaco use v_dot2_f32_bf16
  // and require BF16 hc_fn [24, 4*D] (2 bytes/elem). Fall back safely to FP32 k_mhc_mixes_part
  // when caller passes F32 hc_fn [24, 4*D] (4 bytes/elem, current dsv41_weights.cpp layout).
  const size_t bf16_bytes = static_cast<size_t>(24) * 4u * static_cast<size_t>(D) * sizeof(uint16_t);
  const bool hc_is_bf16 = (hc_fn_f32.size() >= bf16_bytes && hc_fn_f32.size() < 2u * bf16_bytes);
  if (hc_is_bf16 && has_mhc_prefill_) {
    if (!no_mhc_pf && T >= 16 && ((4 * D) & 511) == 0) {
      hrx_buffer_ref_t refs[4] = {partial_mix.ref(), partial_ss.ref(), x_bf16.ref(), hc_fn_f32.ref()};
      struct __attribute__((packed)) C { int32_t T, D; } c{T, D};
      ctx.dispatch(mod_, kSymMhcMixesPrefillF32,
                   static_cast<uint32_t>((T + 15) / 16), 8u, 1,
                   refs, 4, &c, sizeof(c), 256, 1, 1);
      return;
    }
    // k_mhc_mixes_part_bf16 has a 6th global_buffer bail-flag arg (off=40) that s_endpgms if != 0.
    hrx_buffer_ref_t refs[5] = {
        partial_mix.ref(), partial_ss.ref(), x_bf16.ref(), hc_fn_f32.ref(), dummy_buf_.ref()};
    struct __attribute__((packed)) C { int32_t slot, D; } c{0, D};
    ctx.dispatch(mod_, kSymMhcMixesPartBf16,
                 24u * 8u, static_cast<uint32_t>(T), 1,
                 refs, 5, &c, sizeof(c), 256, 1, 1);
    return;
  }
  hrx_buffer_ref_t refs[4] = {partial_mix.ref(), partial_ss.ref(), x_bf16.ref(), hc_fn_f32.ref()};
  struct __attribute__((packed)) C { int32_t slot, D; } c{0, D};
  ctx.dispatch(mod_, kSymMhcMixesPart,
               24u * 8u, static_cast<uint32_t>(T), 1,
               refs, 4, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::mhc_post_f32(const htr::HrxContext& ctx,
                               const htr::HrxBuffer& out_bf16,
                               const htr::HrxBuffer& sub_f32,
                               const htr::HrxBuffer& res_bf16,
                               const htr::HrxBuffer& post,
                               const htr::HrxBuffer& comb,
                               int T, int D) const {
  if (T <= 0) return;
  if (!has_mhc_post_f32_) {
    throw std::runtime_error("Dsv41OpsHrx::mhc_post_f32: k_mhc_post_f32 not available in HSACO");
  }
  // k_mhc_post_f32 in dsv41_ops.hsaco has 6 global_buffer args (off=0,8,16,24,32,40) where
  // arg[5] is a uint32_t bail flag (s_endpgm if != 0); dummy_buf_ is zero-initialized.
  hrx_buffer_ref_t refs[6] = {
      out_bf16.ref(), sub_f32.ref(), res_bf16.ref(), post.ref(), comb.ref(), dummy_buf_.ref()};
  struct __attribute__((packed)) C { int32_t T, D; } c{T, D};
  const uint32_t d4 = static_cast<uint32_t>((D + 3) / 4);
  ctx.dispatch(mod_, kSymMhcPostF32,
               (d4 + 255u) / 256u, static_cast<uint32_t>(T), 1,
               refs, 6, &c, sizeof(c), 256, 1, 1);
}

bool Dsv41OpsHrx::mhc_post_mixes_nt(const htr::HrxContext& ctx,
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
                                    bool sub_is_f32,
                                    const htr::HrxBuffer* fused_pre_in,
                                    const htr::HrxBuffer* fused_out_x,
                                    const htr::HrxBuffer* fused_norm_w) const {
  if (T <= 0) return false;
  const size_t bf16_bytes = static_cast<size_t>(24) * 4u * static_cast<size_t>(D) * sizeof(uint16_t);
  const bool hc_is_bf16 = (hc_fn.size() >= bf16_bytes && hc_fn.size() < 2u * bf16_bytes);
  static const bool no_fused_sk5_pre = env_flag_enabled("DSV41_NO_FUSED_SK5_PRE");
  const bool can_fuse_pre =
      !no_fused_sk5_pre && has_loom_mhc_sk5_pre_par_ &&
      fused_pre_in && fused_out_x && fused_norm_w &&
      (fused_pre_in->handle() != pre_out.handle() || fused_pre_in->ref().offset != pre_out.ref().offset);
  // Fast Pure-Loom T=1 path (0.263 ms/40L = 289.4 GB/s, 7.30x faster than legacy 1.92 ms).
  static const bool no_mhc_t1 = env_flag_enabled("DSV41_NO_MHC_T1");
  if (!no_mhc_t1 && has_loom_mhc_t1_ && T == 1 && D == 5120 && hc_is_bf16) {
    {
      hrx_buffer_ref_t refs[6] = {
          out_h.ref(), part_ss.ref(), sub.ref(), res.ref(), cur_post.ref(), cur_comb.ref()};
      int32_t d_arg = D;
      ctx.dispatch(mod_prefill_, sub_is_f32 ? kSymLoomMhcPostT1F32 : kSymLoomMhcPostT1Bf16,
                   40u, 1u, 1u, refs, 6, &d_arg, sizeof(d_arg), 128u, 1u, 1u);
    }
    {
      hrx_buffer_ref_t refs[3] = {part_mix.ref(), out_h.ref(), hc_fn.ref()};
      int32_t d_arg = D;
      ctx.dispatch(mod_prefill_, kSymLoomHcFn120,
                   5u, 24u, 1u, refs, 3, &d_arg, sizeof(d_arg), 128u, 1u, 1u);
    }
    if (can_fuse_pre) {
      hrx_buffer_ref_t srefs[11] = {
          pre_out.ref(), post_out.ref(), comb_out.ref(),
          part_mix.ref(), part_ss.ref(), hc_scale.ref(), hc_base.ref(),
          out_h.ref(), fused_pre_in->ref(), fused_out_x->ref(), fused_norm_w->ref()};
      struct __attribute__((packed)) SC5 {
        int32_t D;
        float rms_eps, hc_eps;
        int32_t sinkhorn_iters;
      } sc5{D, rms_eps, hc_eps, sinkhorn_iters};
      ctx.dispatch(mod_prefill_, kSymLoomMhcSk5PreT1,
                   1u, 1u, 1u, srefs, 11, &sc5, sizeof(sc5), 288u, 1u, 1u);
      return true;
    }
    {
      hrx_buffer_ref_t srefs[7] = {
          pre_out.ref(), post_out.ref(), comb_out.ref(),
          part_mix.ref(), part_ss.ref(), hc_scale.ref(), hc_base.ref()};
      struct __attribute__((packed)) SC5 {
        int32_t D;
        float rms_eps, hc_eps;
        int32_t sinkhorn_iters;
      } sc5{D, rms_eps, hc_eps, sinkhorn_iters};
      ctx.dispatch(mod_prefill_, kSymLoomMhcSk5,
                   1u, 1u, 1u, srefs, 7, &sc5, sizeof(sc5), 32u, 1u, 1u);
    }
    return false;
  }
  // Fast Pure-Loom T=2..15 path: reads hc_fn ONCE from DRAM for all T tokens (8x less traffic at T=8!).
  static const bool no_mhc_mt = env_flag_enabled("DSV41_NO_MHC_MT_LOOM");
  if (!no_mhc_mt && has_loom_mhc_mt_ && T >= 2 && T <= 15 && D == 5120 && hc_is_bf16 &&
      part_mix.size() >= static_cast<size_t>(T) * 120u * sizeof(float) &&
      part_ss.size() >= static_cast<size_t>(T) * 40u * sizeof(float)) {
    {
      hrx_buffer_ref_t refs[6] = {
          out_h.ref(), part_ss.ref(), sub.ref(), res.ref(), cur_post.ref(), cur_comb.ref()};
      int32_t d_arg = D;
      ctx.dispatch(mod_prefill_, sub_is_f32 ? kSymLoomMhcPostMtF32 : kSymLoomMhcPostMtBf16,
                   40u, static_cast<uint32_t>(T), 1u, refs, 6, &d_arg, sizeof(d_arg), 128u, 1u, 1u);
    }
    {
      hrx_buffer_ref_t refs[3] = {part_mix.ref(), out_h.ref(), hc_fn.ref()};
      struct __attribute__((packed)) HMC { int32_t D, T; } hmc{D, T};
      ctx.dispatch(mod_prefill_, kSymLoomHcFn120Mt,
                   5u, 24u, 1u, refs, 3, &hmc, sizeof(hmc), 128u, 1u, 1u);
    }
    if (can_fuse_pre) {
      hrx_buffer_ref_t srefs[11] = {
          pre_out.ref(), post_out.ref(), comb_out.ref(),
          part_mix.ref(), part_ss.ref(), hc_scale.ref(), hc_base.ref(),
          out_h.ref(), fused_pre_in->ref(), fused_out_x->ref(), fused_norm_w->ref()};
      struct __attribute__((packed)) SC5 {
        int32_t D;
        float rms_eps, hc_eps;
        int32_t sinkhorn_iters;
      } sc5{D, rms_eps, hc_eps, sinkhorn_iters};
      ctx.dispatch(mod_prefill_, kSymLoomMhcSk5PreMt,
                   static_cast<uint32_t>(T), 1u, 1u, srefs, 11, &sc5, sizeof(sc5), 288u, 1u, 1u);
      return true;
    }
    {
      hrx_buffer_ref_t srefs[7] = {
          pre_out.ref(), post_out.ref(), comb_out.ref(),
          part_mix.ref(), part_ss.ref(), hc_scale.ref(), hc_base.ref()};
      struct __attribute__((packed)) SC5 {
        int32_t D;
        float rms_eps, hc_eps;
        int32_t sinkhorn_iters;
      } sc5{D, rms_eps, hc_eps, sinkhorn_iters};
      ctx.dispatch(mod_prefill_, kSymLoomMhcSk5Mt,
                   static_cast<uint32_t>(T), 1u, 1u, srefs, 7, &sc5, sizeof(sc5), 32u, 1u, 1u);
    }
    return false;
  }
  // Empirical crossover (tests/test_dsv41_prefill_ops):
  //   T=256:  t64_loom=0.082 ms vs base_nt=0.104 ms vs unfused=0.196 ms
  //   T=1024: t64_loom=0.752 ms vs base_nt=1.446 ms vs unfused=0.880 ms
  //   T=4096: t64_loom=4.487 ms vs base_nt=9.443 ms vs unfused=3.615 ms (8-way b_h_ write conflict > MALL)
  static const bool loom_mhc_pf = env_flag_enabled("DSV41_LOOM_MHC_PF");
  static const bool loom_mhc_sk1 = env_flag_enabled("DSV41_LOOM_MHC_SK1");
  static const bool allow_base_pf = env_flag_enabled("DSV41_FUSED_MHC_PF");
  const bool use_loom_sk1 = loom_mhc_sk1 && has_loom_mhc_sk1_ && (D & 511) == 0 && T > 1024;
  const bool use_loom_t64 = !use_loom_sk1 && has_loom_mhc_t64_ && (D & 511) == 0 &&
                            ((T >= 16 && T <= 1024) || loom_mhc_pf);
  const bool use_loom_pf = !use_loom_sk1 && !use_loom_t64 && loom_mhc_pf && has_loom_mhc_pf_ &&
                           (T >= 16 && (D & 511) == 0);
  const bool use_base_pf = !use_loom_sk1 && !use_loom_t64 && !use_loom_pf && has_mhc_post_mixes_nt_ &&
                           (D & 511) == 0 && ((T >= 16 && T <= 256) || allow_base_pf);
  const bool use_pf = use_loom_sk1 || use_loom_t64 || use_loom_pf || use_base_pf;
  const bool nt_shape_ok = use_pf || (D % 40 == 0 && (D / 40) == 128);
  const bool can_fused = use_loom_sk1 || use_loom_t64 || use_loom_pf || has_mhc_post_mixes_nt_;
  if (!can_fused || !hc_is_bf16 || !nt_shape_ok || (T >= 16 && !use_pf)) {
    if (sub_is_f32) {
      if (has_mhc_post_f32_) {
        mhc_post_f32(ctx, out_h, sub, res, cur_post, cur_comb, T, D);
      } else {
        throw std::runtime_error(
            "Dsv41OpsHrx::mhc_post_mixes_nt: fallback needs k_mhc_post_f32 for sub_is_f32=true");
      }
    } else {
      mhc_post(ctx, out_h, sub, res, cur_post, cur_comb, T, D);
    }
    mhc_mixes_part(ctx, part_mix, part_ss, out_h, hc_fn, T, D);
    mhc_sinkhorn_finish(ctx, pre_out, post_out, comb_out, part_mix, part_ss,
                        hc_scale, hc_base, T, D, rms_eps, hc_eps, sinkhorn_iters);
    return false;
  }

  // Exact ABI match to build/dsv41_ops.hsaco & DeepStrix dsv41_kernels_iree.cpp:1075-1122:
  //   prefill (T>=16, D%512==0): 8 refs, {T,D}, grid=((T+15)/16, 8, 1), block=256 -> slot=0 (8 splits)
  //   mt (2<=T<=6):              8 refs, {D},   grid=(40, 1, 1),       block=256 -> slot=40 (40 splits)
  //   general (T==1 || 7<=T<=15):9 refs (+bail_zero), {D}, grid=(40,T,1), block=256 -> slot=40 (40 splits)
  // All three variants read res_t[0..3*D + idx] before writing out_t[0..3*D + idx] in the same
  // thread (zero cross-thread RAW), so in-place out_h == res is safe.
  if (use_pf) {
    hrx_buffer_ref_t refs[8] = {
        out_h.ref(), part_mix.ref(), part_ss.ref(),
        sub.ref(), res.ref(), cur_post.ref(), cur_comb.ref(), hc_fn.ref()};
    struct __attribute__((packed)) C { int32_t T, D; } c{T, D};
    if (use_loom_sk1) {
      ctx.dispatch(mod_prefill_, sub_is_f32 ? kSymLoomMhcSk1F32 : kSymLoomMhcSk1Bf16,
                   static_cast<uint32_t>((T + 15) / 16), 1u, 1u,
                   refs, 8, &c, sizeof(c), 256u, 1u, 1u);
    } else if (use_loom_t64) {
      ctx.dispatch(mod_prefill_, sub_is_f32 ? kSymLoomMhcT64F32 : kSymLoomMhcT64Bf16,
                   static_cast<uint32_t>((T + 63) / 64), 8u, 1u,
                   refs, 8, &c, sizeof(c), 256u, 1u, 1u);
    } else if (use_loom_pf) {
      ctx.dispatch(mod_prefill_, sub_is_f32 ? kSymLoomMhcPfF32 : kSymLoomMhcPfBf16,
                   static_cast<uint32_t>((T + 15) / 16), 8u, 1u,
                   refs, 8, &c, sizeof(c), 256u, 1u, 1u);
    } else {
      ctx.dispatch(mod_, sub_is_f32 ? kSymMhcPostMixesPrefillNtF32 : kSymMhcPostMixesPrefillNtBf16,
                   static_cast<uint32_t>((T + 15) / 16), 8u, 1u,
                   refs, 8, &c, sizeof(c), 256u, 1u, 1u);
    }
  } else if (T >= 2 && T <= 6) {
    hrx_buffer_ref_t refs[8] = {
        out_h.ref(), part_mix.ref(), part_ss.ref(),
        sub.ref(), res.ref(), cur_post.ref(), cur_comb.ref(), hc_fn.ref()};
    int32_t c = D;
    ctx.dispatch(mod_, sub_is_f32 ? kSymMhcPostProjNtF32Mt[T - 2] : kSymMhcPostProjNtMt[T - 2],
                 40u, 1u, 1u,
                 refs, 8, &c, sizeof(c), 256u, 1u, 1u);
  } else {
    hrx_buffer_ref_t brefs[9] = {
        out_h.ref(), part_mix.ref(), part_ss.ref(),
        sub.ref(), res.ref(), cur_post.ref(), cur_comb.ref(), hc_fn.ref(), b_bail_zero_.ref()};
    int32_t c = D;
    ctx.dispatch(mod_, sub_is_f32 ? kSymMhcPostProjNtF32 : kSymMhcPostProjNt,
                 40u, static_cast<uint32_t>(T), 1u,
                 brefs, 9, &c, sizeof(c), 256u, 1u, 1u);
  }

  hrx_buffer_ref_t srefs[7] = {
      pre_out.ref(), post_out.ref(), comb_out.ref(),
      part_mix.ref(), part_ss.ref(), hc_scale.ref(), hc_base.ref()};
  struct __attribute__((packed)) SC {
    int32_t slot, D;
    float rms_eps, hc_eps;
    int32_t sinkhorn_iters;
  } sc{use_pf ? 0 : 40, D, rms_eps, hc_eps, sinkhorn_iters};
  ctx.dispatch(mod_, kSymMhcSinkhornFinish,
               static_cast<uint32_t>(T), 1u, 1u,
               srefs, 7, &sc, sizeof(sc), 32u, 1u, 1u);
  return false;
}

void Dsv41OpsHrx::mhc_sinkhorn_finish(const htr::HrxContext& ctx,
                                      const htr::HrxBuffer& pre_out,
                                      const htr::HrxBuffer& post_out,
                                      const htr::HrxBuffer& comb_out,
                                      const htr::HrxBuffer& partial_mix,
                                      const htr::HrxBuffer& partial_ss,
                                      const htr::HrxBuffer& hc_scale_f32,
                                      const htr::HrxBuffer& hc_base_f32,
                                      int T, int D, float rms_eps, float hc_eps, int sinkhorn_iters) const {
  if (T <= 0) return;
  hrx_buffer_ref_t refs[7] = {
      pre_out.ref(), post_out.ref(), comb_out.ref(),
      partial_mix.ref(), partial_ss.ref(), hc_scale_f32.ref(), hc_base_f32.ref()};
  struct __attribute__((packed)) C {
    int32_t slot, D;
    float rms_eps, hc_eps;
    int32_t sinkhorn_iters;
  } c{0, D, rms_eps, hc_eps, sinkhorn_iters};
  ctx.dispatch(mod_, kSymMhcSinkhornFinish,
               static_cast<uint32_t>(T), 1, 1,
               refs, 7, &c, sizeof(c), 32, 1, 1);
}

static int mhc_chunk_size() {
  static const int v = []() {
    const char* e = std::getenv("DSV41_MHC_CHUNK");
    int c = (e && *e) ? std::atoi(e) : 512;
    if (c < 64) c = 64;
    if (c > 1024) c = 1024;
    c = (c + 63) & ~63;
    return c;
  }();
  return v;
  return false;
}

bool Dsv41OpsHrx::can_mhc_post_mixes_pre_chunked(int T, int D, const htr::HrxBuffer& hc_fn) const {
  static const bool disabled = env_flag_enabled("DSV41_NO_MHC_CHUNK");
  if (disabled || !has_loom_mhc_t64_ || (!prefill_kernels_ && T < 64) || (D & 511) != 0) return false;
  const size_t bf16_bytes = static_cast<size_t>(24) * 4u * static_cast<size_t>(D) * sizeof(uint16_t);
  return hc_fn.size() >= bf16_bytes && hc_fn.size() < 2u * bf16_bytes;
}

void Dsv41OpsHrx::mhc_post_mixes_pre_rmsnorm_chunked(const htr::HrxContext& ctx,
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
                                                     const htr::HrxBuffer* moe_slot_out,
                                                     const htr::HrxBuffer* moe_topk_wts,
                                                     float moe_route_scale,
                                                     const htr::HrxBuffer* pre_in_override) const {
  if (T <= 0) return;
  const htr::HrxBuffer& pre_for_rms = pre_in_override ? *pre_in_override : pre_out;
  if (!can_mhc_post_mixes_pre_chunked(T, D, hc_fn)) {
    mhc_post_mixes_nt(ctx, out_h, pre_out, post_out, comb_out, part_mix, part_ss,
                      sub, res, cur_post, cur_comb, hc_fn, hc_scale, hc_base,
                      T, D, rms_eps, hc_eps, sinkhorn_iters, sub_is_f32);
    mhc_pre_rmsnorm(ctx, pre_out_x, out_h, pre_for_rms, norm_w_bf16, T, D, rms_eps);
    return;
  }
  static const bool no_mhc_t32 = env_flag_enabled("DSV41_NO_MHC_T32");
  static const bool has_t32_f32 = has_export(mod_prefill_, kSymLoomMhcT32F32);
  static const bool has_t32_bf16 = has_export(mod_prefill_, kSymLoomMhcT32Bf16);
  static const bool has_c6_t32 = has_export(mod_prefill_, kSymLoomMhcComb6T32Bf16);
  static const bool has_t16_f32 = has_export(mod_prefill_, kSymLoomMhcT16F32);
  static const bool has_t16_bf16 = has_export(mod_prefill_, kSymLoomMhcT16Bf16);
  static const bool has_c6_t16 = has_export(mod_prefill_, kSymLoomMhcComb6T16Bf16);
  const bool use_t16 = !no_mhc_t32 && (T <= 128) && (sub_is_f32 ? has_t16_f32 : has_t16_bf16);
  const bool use_t32 = !use_t16 && !no_mhc_t32 && (sub_is_f32 ? has_t32_f32 : has_t32_bf16);
  const bool use_c6_chunk = (moe_slot_out != nullptr && moe_topk_wts != nullptr &&
                             (sub_is_f32 ? has_loom_mhc_comb6_ : has_loom_mhc_comb6_bf16_));
  const bool use_c6_t16 = !no_mhc_t32 && (T <= 128) && use_c6_chunk && !sub_is_f32 && has_c6_t16;
  const bool use_c6_t32 = !use_c6_t16 && !no_mhc_t32 && use_c6_chunk && !sub_is_f32 && has_c6_t32;
  static const bool has_env_mc = (std::getenv("DSV41_MHC_CHUNK") != nullptr);
  const int chunk_t = has_env_mc ? mhc_chunk_size() : ((use_c6_chunk && !use_c6_t32 && !use_c6_t16) ? 128 : 512);
  const char* sym_t64 = use_t16
      ? (sub_is_f32 ? kSymLoomMhcT16F32 : kSymLoomMhcT16Bf16)
      : (use_t32 ? (sub_is_f32 ? kSymLoomMhcT32F32 : kSymLoomMhcT32Bf16)
                 : (sub_is_f32 ? kSymLoomMhcT64F32 : kSymLoomMhcT64Bf16));
  const int base_tile = use_t16 ? 16 : (use_t32 ? 32 : 64);
  const size_t sub_elem = sub_is_f32 ? 4u : 2u;
  struct __attribute__((packed)) SinkC {
    int32_t slot, D;
    float rms_eps, hc_eps;
    int32_t sinkhorn_iters;
  } sc{0, D, rms_eps, hc_eps, sinkhorn_iters};
  struct __attribute__((packed)) PreC {
    int32_t D;
    float rms_eps;
  } pc{D, rms_eps};

  for (int t0 = 0; t0 < T; t0 += chunk_t) {
    const int tc = std::min(T - t0, chunk_t);
    const size_t h_off   = static_cast<size_t>(t0) * 4u * static_cast<size_t>(D) * 2u;
    const size_t sub_off = static_cast<size_t>(t0) * static_cast<size_t>(D) * sub_elem;
    const size_t x_off   = static_cast<size_t>(t0) * static_cast<size_t>(D) * 2u;
    const size_t p4_off  = static_cast<size_t>(t0) * 4u * 4u;
    const size_t c16_off = static_cast<size_t>(t0) * 16u * 4u;

    const bool c6_ok = moe_slot_out != nullptr && moe_topk_wts != nullptr &&
                       (sub_is_f32 ? has_loom_mhc_comb6_ : has_loom_mhc_comb6_bf16_);
    if (c6_ok) {
      const size_t sl_off = static_cast<size_t>(t0) * 6u * static_cast<size_t>(D) * 2u;
      const size_t wt_off = static_cast<size_t>(t0) * 6u * 4u;
      uint32_t rs_bits = 0;
      std::memcpy(&rs_bits, &moe_route_scale, 4);
      hrx_buffer_ref_t mrefs[10] = {
          out_h.ref(h_off), part_mix.ref(0), part_ss.ref(0),
          sub.ref(sub_off), res.ref(h_off), cur_post.ref(p4_off), cur_comb.ref(c16_off), hc_fn.ref(0),
          moe_slot_out->ref(sl_off), moe_topk_wts->ref(wt_off)};
      struct __attribute__((packed)) MC6 { int32_t T, D; uint32_t rs_bits; } mc{tc, D, rs_bits};
      const char* c6_sym = sub_is_f32 ? kSymLoomMhcComb6F32 : (use_c6_t16 ? kSymLoomMhcComb6T16Bf16 : (use_c6_t32 ? kSymLoomMhcComb6T32Bf16 : kSymLoomMhcComb6Bf16));
      const int c6_tile = use_c6_t16 ? 16 : (use_c6_t32 ? 32 : 64);
      ctx.dispatch(mod_prefill_, c6_sym,
                   static_cast<uint32_t>((tc + c6_tile - 1) / c6_tile), 8u, 1u,
                   mrefs, 10, &mc, sizeof(mc), 256u, 1u, 1u);
    } else {
      hrx_buffer_ref_t mrefs[8] = {
          out_h.ref(h_off), part_mix.ref(0), part_ss.ref(0),
          sub.ref(sub_off), res.ref(h_off), cur_post.ref(p4_off), cur_comb.ref(c16_off), hc_fn.ref(0)};
      struct __attribute__((packed)) MC { int32_t T, D; } mc{tc, D};
      ctx.dispatch(mod_prefill_, sym_t64,
                   static_cast<uint32_t>((tc + base_tile - 1) / base_tile), 8u, 1u,
                   mrefs, 8, &mc, sizeof(mc), 256u, 1u, 1u);
    }

    hrx_buffer_ref_t srefs[7] = {
        pre_out.ref(p4_off), post_out.ref(p4_off), comb_out.ref(c16_off),
        part_mix.ref(0), part_ss.ref(0), hc_scale.ref(0), hc_base.ref(0)};
    ctx.dispatch(mod_, kSymMhcSinkhornFinish,
                 static_cast<uint32_t>(tc), 1u, 1u,
                 srefs, 7, &sc, sizeof(sc), 32u, 1u, 1u);

    hrx_buffer_ref_t rrefs[4] = {
        pre_out_x.ref(x_off), out_h.ref(h_off), pre_for_rms.ref(p4_off), norm_w_bf16.ref(0)};
    ctx.dispatch(mod_, kSymMhcPreRmsnorm,
                 static_cast<uint32_t>(tc), 1u, 1u,
                 rrefs, 4, &pc, sizeof(pc), 256u, 1u, 1u);
  }
}

void Dsv41OpsHrx::mhc_pre_rmsnorm(const htr::HrxContext& ctx,
                                  const htr::HrxBuffer& out_bf16,
                                  const htr::HrxBuffer& x_bf16,
                                  const htr::HrxBuffer& pre_mix,
                                  const htr::HrxBuffer& norm_w_bf16,
                                  int T, int D, float rms_eps) const {
  if (T <= 0) return;
  hrx_buffer_ref_t refs[4] = {out_bf16.ref(), x_bf16.ref(), pre_mix.ref(), norm_w_bf16.ref()};
  struct __attribute__((packed)) C { int32_t D; float rms_eps; } c{D, rms_eps};
  ctx.dispatch(mod_, kSymMhcPreRmsnorm,
               static_cast<uint32_t>(T), 1, 1,
               refs, 4, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::mhc_post(const htr::HrxContext& ctx,
                           const htr::HrxBuffer& out_bf16,
                           const htr::HrxBuffer& sub_bf16,
                           const htr::HrxBuffer& res_bf16,
                           const htr::HrxBuffer& post,
                           const htr::HrxBuffer& comb,
                           int T, int D) const {
  if (T <= 0) return;
  hrx_buffer_ref_t refs[5] = {out_bf16.ref(), sub_bf16.ref(), res_bf16.ref(), post.ref(), comb.ref()};
  struct __attribute__((packed)) C { int32_t T, D; } c{T, D};
  const uint32_t d4 = static_cast<uint32_t>((D + 3) / 4);
  ctx.dispatch(mod_, kSymMhcPost,
               (d4 + 255u) / 256u, static_cast<uint32_t>(T), 1,
               refs, 5, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::hc_mean(const htr::HrxContext& ctx,
                          const htr::HrxBuffer& out_bf16,
                          const htr::HrxBuffer& h_bf16,
                          int T, int D) const {
  if (T <= 0) return;
  hrx_buffer_ref_t refs[2] = {out_bf16.ref(), h_bf16.ref()};
  struct __attribute__((packed)) C { int32_t T, D; } c{T, D};
  ctx.dispatch(mod_, kSymHcMean,
               static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(T), 1,
               refs, 2, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::rmsnorm(const htr::HrxContext& ctx,
                          const htr::HrxBuffer& out_bf16, size_t out_off,
                          const htr::HrxBuffer& x_bf16, size_t x_off,
                          const htr::HrxBuffer& w_bf16,
                          int T, int D, float eps) const {
  if (T <= 0) return;
  hrx_buffer_ref_t refs[3] = {out_bf16.ref(out_off), x_bf16.ref(x_off), w_bf16.ref()};
  struct __attribute__((packed)) C { int32_t D; float eps; } c{D, eps};
  ctx.dispatch(mod_, kSymRmsnorm,
               static_cast<uint32_t>(T), 1, 1,
               refs, 3, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::rope_inplace(const htr::HrxContext& ctx,
                               const htr::HrxBuffer& x_bf16, size_t x_off,
                               const htr::HrxBuffer& freq_buf,
                               int T, int H, int head_dim, int rope_dim,
                               int start_pos, int pos_stride, bool inverse) const {
  if (T <= 0 || H <= 0 || rope_dim <= 0) return;
  hrx_buffer_ref_t refs[3] = {x_bf16.ref(x_off), freq_buf.ref(), freq_buf.ref()};
  struct __attribute__((packed)) C {
    int32_t T, H, head_dim, rope_dim, start_pos, pos_stride;
    uint8_t inverse;
  } c{T, H, head_dim, rope_dim, start_pos, pos_stride, static_cast<uint8_t>(inverse ? 1 : 0)};
  const uint64_t total = static_cast<uint64_t>(T) * H * (rope_dim / 2);
  ctx.dispatch(mod_, kSymRopeInplace,
               static_cast<uint32_t>((total + 255u) / 256u), 1, 1,
               refs, 3, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::engram_gate_fused(const htr::HrxContext& ctx,
                                    const htr::HrxBuffer& x_bf16,
                                    const htr::HrxBuffer& kv_bf16,
                                    const htr::HrxBuffer& xk_w_f32,
                                    int T, int D, float eps) const {
  if (T <= 0) return;
  hrx_buffer_ref_t refs[3] = {x_bf16.ref(), kv_bf16.ref(), xk_w_f32.ref()};
  struct __attribute__((packed)) C { int32_t D; float eps; } c{D, eps};
  ctx.dispatch(mod_, kSymEngramGateFused,
               4u, static_cast<uint32_t>(T), 1,
               refs, 3, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::compressor_pool2_batch(const htr::HrxContext& ctx,
                                         const htr::HrxBuffer& out_bf16, size_t out_off,
                                         const htr::HrxBuffer& kv_f32,
                                         const htr::HrxBuffer& sc_f32,
                                         const htr::HrxBuffer& carry_kv_f32,
                                         const htr::HrxBuffer& carry_sc_f32,
                                         const htr::HrxBuffer& norm_w_bf16,
                                         int n_groups, int has_carry, int D, float eps,
                                         size_t carry_off) const {
  if (n_groups <= 0) return;
  hrx_buffer_ref_t refs[6] = {
      out_bf16.ref(out_off), kv_f32.ref(), sc_f32.ref(),
      carry_kv_f32.ref(carry_off), carry_sc_f32.ref(carry_off), norm_w_bf16.ref()};
  struct __attribute__((packed)) C { int32_t has_carry, D; float eps; } c{has_carry, D, eps};
  ctx.dispatch(mod_, kSymCompressorPool2Batch,
               static_cast<uint32_t>(n_groups), 1, 1,
               refs, 6, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::comp_cr2_step_batched(const htr::HrxContext& ctx,
                                        const htr::HrxBuffer& comp_lat,
                                        const htr::HrxBuffer& kv_state_pool,
                                        const htr::HrxBuffer& sc_state_pool,
                                        const htr::HrxBuffer& cur_kv,
                                        const htr::HrxBuffer& cur_sc,
                                        const htr::HrxBuffer& norm_w,
                                        const htr::HrxBuffer& tok_meta,
                                        int B, int D, float eps) const {
  if (B <= 0) return;
  hrx_buffer_ref_t refs[7] = {
      comp_lat.ref(), kv_state_pool.ref(), sc_state_pool.ref(),
      cur_kv.ref(), cur_sc.ref(), norm_w.ref(), tok_meta.ref()};
  struct __attribute__((packed)) C { int32_t D; float eps; } c{D, eps};
  static_assert(sizeof(C) == 8);
  ctx.dispatch(mod_, kSymCompCr2StepBatched,
               static_cast<uint32_t>(B), 1, 1,
               refs, 7, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::comp_write_kv_idx_batched(const htr::HrxContext& ctx,
                                            const htr::HrxBuffer& suf_comp_kv,
                                            const htr::HrxBuffer& suf_idx_k,
                                            const htr::HrxBuffer& comp_lat,
                                            const htr::HrxBuffer& idx_k_tmp,
                                            const htr::HrxBuffer& idx_k_norm,
                                            const htr::HrxBuffer& cos_tab,
                                            const htr::HrxBuffer& tok_meta,
                                            int B, int cr, int pref_slots, int suf_stride,
                                            int HD, int ID, int rope_dim, float eps) const {
  if (B <= 0) return;
  hrx_buffer_ref_t refs[7] = {
      suf_comp_kv.ref(), suf_idx_k.ref(), comp_lat.ref(), idx_k_tmp.ref(),
      idx_k_norm.ref(), cos_tab.ref(), tok_meta.ref()};
  struct __attribute__((packed)) C {
    int32_t cr, pref_slots, suf_stride, HD, ID, rope_dim;
    float eps;
  } c{cr, pref_slots, suf_stride, HD, ID, rope_dim, eps};
  static_assert(sizeof(C) == 28);
  ctx.dispatch(mod_, kSymCompWriteKvIdxBatched,
               2, static_cast<uint32_t>(B), 1,
               refs, 7, &c, sizeof(c), 256, 1, 1);
  ++comp_kv_epoch_;
}

void Dsv41OpsHrx::pack_nvfp4_kv(const htr::HrxContext& ctx,
                                const htr::HrxBuffer& dst_kv_u8, size_t dst_off,
                                const htr::HrxBuffer& src_bf16, size_t src_off,
                                const htr::HrxBuffer& freq_buf,
                                int lat_count, int D, int start_pos, int pos_stride) const {
  if (lat_count <= 0) return;
  hrx_buffer_ref_t refs[3] = {dst_kv_u8.ref(dst_off), src_bf16.ref(src_off), freq_buf.ref()};
  struct __attribute__((packed)) C {
    int32_t lat_count, D, start_pos, pos_stride;
  } c{lat_count, D, start_pos, pos_stride};
  ctx.dispatch(mod_, kSymPackNvfp4Kv,
               static_cast<uint32_t>(lat_count), 1, 1,
               refs, 3, &c, sizeof(c), 32, 1, 1);
  ++comp_kv_epoch_;
}

void Dsv41OpsHrx::idx_k_norm_rope_pack_fp4(const htr::HrxContext& ctx,
                                           const htr::HrxBuffer& dst_idx_k_u8, size_t dst_off,
                                           const htr::HrxBuffer& src_bf16, size_t src_off,
                                           const htr::HrxBuffer& norm_w_bf16,
                                           const htr::HrxBuffer& freq_buf,
                                           int count, int start_pos, int pos_stride, float eps) const {
  if (count <= 0) return;
  hrx_buffer_ref_t refs[4] = {
      dst_idx_k_u8.ref(dst_off), src_bf16.ref(src_off), norm_w_bf16.ref(), freq_buf.ref()};
  struct __attribute__((packed)) C {
    int32_t count, start_pos, pos_stride;
    float eps;
  } c{count, start_pos, pos_stride, eps};
  ctx.dispatch(mod_, kSymIdxKNormRopePackFp4,
               static_cast<uint32_t>(count), 1, 1,
               refs, 4, &c, sizeof(c), 128, 1, 1);
}

void Dsv41OpsHrx::write_window_kv(const htr::HrxContext& ctx,
                                  const htr::HrxBuffer& win_ring_bf16,
                                  const htr::HrxBuffer& kv_bf16,
                                  int T, int D, int start_pos, int win_size,
                                  size_t win_kv_off) const {
  if (T <= 0) return;
  hrx_buffer_ref_t refs[2] = {win_ring_bf16.ref(win_kv_off), kv_bf16.ref()};
  struct __attribute__((packed)) C { int32_t T, D, start_pos, win_size; } c{T, D, start_pos, win_size};
  ctx.dispatch(mod_, kSymWriteWindowKv,
               static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(T), 1,
               refs, 2, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::copy_window_hist(const htr::HrxContext& ctx,
                                   const htr::HrxBuffer& dst_whist_bf16,
                                   const htr::HrxBuffer& win_ring_bf16, size_t win_ring_off,
                                   const htr::HrxBuffer& cur_kv_bf16, size_t cur_kv_off,
                                   int hist_len, int M, int D, int win_base_pos, int win_size) const {
  const int total = hist_len + M;
  if (total <= 0) return;
  hrx_buffer_ref_t refs[3] = {
      dst_whist_bf16.ref(),
      win_ring_bf16.ref(win_ring_off),
      cur_kv_bf16.ref(cur_kv_off),
  };
  struct __attribute__((packed)) C {
    int32_t hist_len, M, D, win_base_pos, win_size;
  } c{hist_len, M, D, win_base_pos, win_size};
  ctx.dispatch(mod_, kSymCopyWindowHist,
               static_cast<uint32_t>((D + 255) / 256),
               static_cast<uint32_t>(std::min(total, 512)), 1u,
               refs, 3, &c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41OpsHrx::indexer_scores(const htr::HrxContext& ctx,
                                 const htr::HrxBuffer& scores_f32,
                                 const htr::HrxBuffer& q_idx_bf16,
                                 const htr::HrxBuffer& k_cache_fp4,
                                 const htr::HrxBuffer& weights_f32,
                                 const htr::HrxBuffer* cand_mask_u8,
                                 int T, int comp_len, int start_pos, int compress_ratio,
                                 size_t k_cache_off, bool unpack_k) const {
  if (T <= 0 || comp_len <= 0) return;
  static const bool no_idx_wmma = env_flag_enabled("DSV41_NO_IDX_WMMA");
  static const bool no_loom_idx = env_flag_enabled("DSV41_NO_LOOM_IDX");
  static const size_t max_idx_bf16_bytes = []() -> size_t {
    const char* e = std::getenv("DSV41_MAX_IDX_BF16_MIB");
    const size_t mib = (e && *e) ? static_cast<size_t>(std::max(0, std::atoi(e))) : 32u;
    return mib * 1024u * 1024u;
  }();
  const size_t idx_need_bytes = static_cast<size_t>(comp_len) * 256u;
  if (!no_loom_idx && !cand_mask_u8 && has_loom_idx_scores_v2_ && comp_len >= 64 && T >= 32 &&
      idx_need_bytes <= max_idx_bf16_bytes) {
    const size_t need_bytes = idx_need_bytes;
    if (idx_k_bf16_buf_.size() < need_bytes) {
      idx_k_bf16_buf_ = ctx.alloc_buffer(std::max<size_t>(need_bytes, 4u * 1024u * 1024u), false, false);
    }
    if (unpack_k) {
      hrx_buffer_ref_t urefs[2] = {k_cache_fp4.ref(k_cache_off), idx_k_bf16_buf_.ref(0)};
      int32_t ns = comp_len;
      ctx.dispatch(mod_idx_loom_, "dsv41_idx_k_unpack_bf16_loom",
                   static_cast<uint32_t>((comp_len + 15) / 16), 1u, 1u,
                   urefs, 2, &ns, sizeof(ns), 256u, 1u, 1u);
    }
    hrx_buffer_ref_t nrefs[4] = {scores_f32.ref(), q_idx_bf16.ref(), idx_k_bf16_buf_.ref(0), weights_f32.ref()};
    struct __attribute__((packed)) CN { int32_t T, comp_len, start_pos, cr; } cn{T, comp_len, start_pos, compress_ratio};
    ctx.dispatch(mod_idx_loom_, "dsv41_indexer_scores_bf16_wmma_v2_loom",
                 static_cast<uint32_t>((comp_len + 63) / 64),
                 static_cast<uint32_t>((T + 63) / 64), 1u,
                 nrefs, 4, &cn, sizeof(cn), 128u, 1u, 1u);
    return;
  }
  const int cr_arg = cand_mask_u8 ? compress_ratio : -compress_ratio;
  hrx_buffer_ref_t refs[5] = {
      scores_f32.ref(), q_idx_bf16.ref(), k_cache_fp4.ref(k_cache_off), weights_f32.ref(),
      cand_mask_u8 ? cand_mask_u8->ref() : dummy_buf_.ref()};
  if (!no_idx_wmma && has_idx_wmma_ && comp_len >= 64 && (T >= 4 || comp_len >= 512)) {
    const int nt_step = (T >= 32) ? 32 : ((T >= 8) ? 8 : 4);
    struct __attribute__((packed)) CW {
      int32_t T, comp_len, start_pos, compress_ratio, nt_step;
    } cw{T, comp_len, start_pos, cr_arg, nt_step};
    ctx.dispatch(mod_, kSymIndexerScoresWmma,
                 static_cast<uint32_t>((comp_len + 63) / 64),
                 static_cast<uint32_t>((T + nt_step - 1) / nt_step), 1u,
                 refs, 5, &cw, sizeof(cw), 256u, 1u, 1u);
    return;
  }
  struct __attribute__((packed)) C {
    int32_t T, comp_len, start_pos, compress_ratio;
  } c{T, comp_len, start_pos, cr_arg};
  ctx.dispatch(mod_, kSymIndexerScores,
               static_cast<uint32_t>((comp_len + 255) / 256),
               static_cast<uint32_t>((T + 2) / 3), 1,
               refs, 5, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::select_candidate_blocks(const htr::HrxContext& ctx,
                                          const htr::HrxBuffer& cand_bits_u8,
                                          const htr::HrxBuffer& scores_f32,
                                          int T, int comp_len, int start_pos, int compress_ratio,
                                          int topk_blocks, int block_size) const {
  if (T <= 0 || comp_len <= 0) return;
  hrx_buffer_ref_t refs[2] = {cand_bits_u8.ref(), scores_f32.ref()};
  struct __attribute__((packed)) C {
    int32_t comp_len, start_pos, compress_ratio, topk_blocks, block_size;
  } c{comp_len, start_pos, compress_ratio, topk_blocks, block_size};
  ctx.dispatch(mod_, kSymSelectCandidateBlocks,
               static_cast<uint32_t>(T), 1, 1,
               refs, 2, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::indexer_topk_causal(const htr::HrxContext& ctx,
                                      const htr::HrxBuffer& out_idxs_i32,
                                      const htr::HrxBuffer& scores_f32,
                                      int T, int comp_len, int K, int start_pos, int cr,
                                      size_t out_off) const {
  if (T <= 0 || comp_len <= 0 || K <= 0) return;
  hrx_buffer_ref_t refs[2] = {out_idxs_i32.ref(out_off), scores_f32.ref()};
  struct __attribute__((packed)) C { int32_t comp_len, K, start_pos, cr; } c{comp_len, K, start_pos, cr};
  ctx.dispatch(mod_, kSymIndexerTopkCausal,
               static_cast<uint32_t>(T), 1, 1,
               refs, 2, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::build_idx_bmw(const htr::HrxContext& ctx,
                                const htr::HrxBuffer& dst_bmw, size_t bmw_off,
                                const htr::HrxBuffer& idx_k, size_t idx_k_off,
                                int blk0, int n_touched_blks, int total_slots) const {
  if (n_touched_blks <= 0 || total_slots <= 0) return;
  hrx_buffer_ref_t refs[2] = {dst_bmw.ref(bmw_off), idx_k.ref(idx_k_off)};
  int32_t c[2] = {blk0, total_slots};
  ctx.dispatch(mod_, kSymBuildIdxBmw,
               static_cast<uint32_t>(n_touched_blks), 1u, 1u,
               refs, 2, c, sizeof(c), 128u, 1u, 1u);
}

void Dsv41OpsHrx::indexer_bmw_ub_wmma(const htr::HrxContext& ctx,
                                      const htr::HrxBuffer& ub_out,
                                      const htr::HrxBuffer& q_idx,
                                      const htr::HrxBuffer& bmw, size_t bmw_off,
                                      const htr::HrxBuffer& weights,
                                      int T, int comp_len, int n_blks, int start_pos, int cr) const {
  if (n_blks <= 0 || T <= 0) return;
  const int nt_step = (T >= 32) ? 32 : ((T >= 8) ? 8 : 4);
  hrx_buffer_ref_t refs[4] = {ub_out.ref(), q_idx.ref(), bmw.ref(bmw_off), weights.ref()};
  int32_t c[6] = {T, comp_len, n_blks, start_pos, cr, nt_step};
  ctx.dispatch(mod_, kSymIndexerBmwUbWmma,
               static_cast<uint32_t>((n_blks + 31) / 32),
               static_cast<uint32_t>((T + nt_step - 1) / nt_step), 1u,
               refs, 4, c, sizeof(c), 128u, 1u, 1u);
}

void Dsv41OpsHrx::bmw_make_seed_mask(const htr::HrxContext& ctx,
                                     const htr::HrxBuffer& seed_mask,
                                     const htr::HrxBuffer& ub,
                                     int T, int n_blks, int cb_stride,
                                     int start_pos, int cr, int n_seed_top, int n_seed_rec) const {
  if (T <= 0 || n_blks <= 0) return;
  hrx_buffer_ref_t refs[2] = {seed_mask.ref(), ub.ref()};
  int32_t c[6] = {n_blks, cb_stride, start_pos, cr, n_seed_top, n_seed_rec};
  ctx.dispatch(mod_, kSymBmwMakeSeedMask,
               static_cast<uint32_t>(T), 1u, 1u,
               refs, 2, c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41OpsHrx::bmw_make_surv_mask(const htr::HrxContext& ctx,
                                     const htr::HrxBuffer& surv_mask,
                                     const htr::HrxBuffer& seed_mask,
                                     const htr::HrxBuffer& scores,
                                     const htr::HrxBuffer& ub,
                                     int T, int comp_len, int n_blks, int cb_stride,
                                     int start_pos, int cr, int target_k, int is_blk8) const {
  if (T <= 0 || n_blks <= 0) return;
  hrx_buffer_ref_t refs[4] = {surv_mask.ref(), seed_mask.ref(), scores.ref(), ub.ref()};
  int32_t c[7] = {comp_len, n_blks, cb_stride, start_pos, cr, target_k, is_blk8};
  ctx.dispatch(mod_, kSymBmwMakeSurvMask,
               static_cast<uint32_t>(T), 1u, 1u,
               refs, 4, c, sizeof(c), 256u, 1u, 1u);
}

bool Dsv41OpsHrx::sparse_attn_off(const htr::HrxContext& ctx,
                                  const htr::HrxBuffer& out_bf16, size_t out_off,
                                  const htr::HrxBuffer& q_bf16, size_t q_off,
                                  const htr::HrxBuffer& win_kv_bf16, int win_size, bool win_is_ring, int win_base_pos,
                                  const htr::HrxBuffer* comp_kv_nvfp4, const htr::HrxBuffer* comp_idxs_i32, int n_comp_sel,
                                  const htr::HrxBuffer& attn_sink_f32,
                                  int T, int H, int D, int start_pos, float scale,
                                  size_t win_kv_off,
                                  size_t comp_kv_off,
                                  size_t cidx_off,
                                  const htr::HrxBuffer* rope_cos_f32,
                                  const htr::HrxBuffer* rope_sin_f32) const {
  if (T <= 0) return false;
  static const bool no_loom_dec = env_flag_enabled("DSV41_NO_LOOM_DEC_ATTN");
  const bool win_ok = !win_is_ring || ((win_size > 0) && ((win_size & (win_size - 1)) == 0) && win_base_pos == 0);
  if (!no_loom_dec && has_loom_decode_attn_ && decode_attn_part_buf_ &&
      D == 512 && (H % 16 == 0) && H <= 64 && T >= 1 && T <= 16 && start_pos >= 0 && win_ok) {
    // Guarantees T * SK <= 16 -> part_buf <= 2.03 MiB (100% GL2-resident across ALL T=1..16)
    int sk_shift = 0;
    if (T == 1)      sk_shift = (n_comp_sel > 0) ? 4 : 3;
    else if (T <= 2) sk_shift = 3;
    else if (T <= 4) sk_shift = 2;
    else if (T <= 8) sk_shift = 1;
    else             sk_shift = 0;  // T=9..16: SK=1, zero part_buf & zero reduce launch
    const int SK = 1 << sk_shift;
    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
    hrx_buffer_ref_t drefs[7] = {
        out_bf16.ref(out_off), q_bf16.ref(q_off), win_kv_bf16.ref(win_kv_off),
        (comp_kv_nvfp4 && n_comp_sel > 0) ? comp_kv_nvfp4->ref(comp_kv_off) : dummy_buf_.ref(),
        (comp_idxs_i32 && n_comp_sel > 0) ? comp_idxs_i32->ref(cidx_off) : dummy_buf_.ref(),
        attn_sink_f32.ref(), decode_attn_part_buf_.ref()};
    struct __attribute__((packed)) DC {
      int32_t win_size, win_is_ring, win_base_pos, n_comp_sel, H, start_pos;
      uint32_t scale_bits;
      int32_t sk_shift, q_stride, out_stride;
    } dc{win_size, win_is_ring ? 1 : 0, win_base_pos, n_comp_sel, H, start_pos,
         scale_bits, sk_shift, H * D, H * D};
    static const bool force_4h = env_flag_enabled("DSV41_DECODE_ATTN_4H");
    const bool use_2h = !force_4h && has_loom_decode_attn_2h_ && (H % 8 == 0) && (T <= 4);
    ctx.dispatch(mod_prefill_, use_2h ? kSymLoomDecodeAttn2H : kSymLoomDecodeAttn,
                 static_cast<uint32_t>(use_2h ? (H / 8) : (H / 16)),
                 static_cast<uint32_t>(T), static_cast<uint32_t>(SK),
                 drefs, 7, &dc, sizeof(dc), 128u, 1u, 1u);
    if (SK > 1) {
      static const bool no_splitk_invrope = env_flag_enabled("DSV41_NO_SPLITK_INVROPE");
      if (!no_splitk_invrope && has_loom_decode_attn_invrope_ && rope_cos_f32 && rope_sin_f32) {
        hrx_buffer_ref_t rrefs[5] = {
            out_bf16.ref(out_off), decode_attn_part_buf_.ref(), attn_sink_f32.ref(),
            rope_cos_f32->ref(), rope_sin_f32->ref()};
        struct __attribute__((packed)) RC { int32_t H, SK, out_stride, start_pos; } rc{H, SK, H * D, start_pos};
        ctx.dispatch(mod_prefill_, kSymLoomDecodeAttnReduceInvRope,
                     static_cast<uint32_t>(H), static_cast<uint32_t>(T), 1u,
                     rrefs, 5, &rc, sizeof(rc), 32u, 1u, 1u);
        return true;
      }
      hrx_buffer_ref_t rrefs[3] = {
          out_bf16.ref(out_off), decode_attn_part_buf_.ref(), attn_sink_f32.ref()};
      struct __attribute__((packed)) RC { int32_t H, SK, out_stride; } rc{H, SK, H * D};
      ctx.dispatch(mod_prefill_, kSymLoomDecodeAttnReduce,
                   static_cast<uint32_t>(H), static_cast<uint32_t>(T), 1u,
                   rrefs, 3, &rc, sizeof(rc), 32u, 1u, 1u);
    }
    return false;
  }
  hrx_buffer_ref_t refs[6] = {
      out_bf16.ref(out_off), q_bf16.ref(q_off), win_kv_bf16.ref(win_kv_off),
      (comp_kv_nvfp4 && n_comp_sel > 0) ? comp_kv_nvfp4->ref(comp_kv_off) : dummy_buf_.ref(),
      (comp_idxs_i32 && n_comp_sel > 0) ? comp_idxs_i32->ref(cidx_off) : dummy_buf_.ref(),
      attn_sink_f32.ref()};
  struct __attribute__((packed)) C {
    int32_t win_size;
    uint8_t win_is_ring;
    int32_t win_base_pos, n_comp_sel, H, D, start_pos;
    float scale;
  } c{win_size, static_cast<uint8_t>(win_is_ring ? 1 : 0), win_base_pos,
      n_comp_sel, H, D, start_pos, scale};
  ctx.dispatch(mod_, kSymSparseAttn,
               static_cast<uint32_t>(H), static_cast<uint32_t>(T), 1,
               refs, 6, &c, sizeof(c), 128, 1, 1);
  return false;
}

void Dsv41OpsHrx::sparse_attn(const htr::HrxContext& ctx,
                              const htr::HrxBuffer& out_bf16,
                              const htr::HrxBuffer& q_bf16,
                              const htr::HrxBuffer& win_kv_bf16, int win_size, bool win_is_ring, int win_base_pos,
                              const htr::HrxBuffer* comp_kv_nvfp4, const htr::HrxBuffer* comp_idxs_i32, int n_comp_sel,
                              const htr::HrxBuffer& attn_sink_f32,
                              int T, int H, int D, int start_pos, float scale) const {
  sparse_attn_off(ctx, out_bf16, 0, q_bf16, 0,
                  win_kv_bf16, win_size, win_is_ring, win_base_pos,
                  comp_kv_nvfp4, comp_idxs_i32, n_comp_sel,
                  attn_sink_f32, T, H, D, start_pos, scale);
}

void Dsv41OpsHrx::sparse_attn_prefill_loom(const htr::HrxContext& ctx,
                                           const htr::HrxBuffer& out_bf16, size_t out_off,
                                           const htr::HrxBuffer& q_bf16, size_t q_off,
                                           const htr::HrxBuffer& win_kv_bf16, int win_size,
                                           bool win_is_ring, int win_base_pos,
                                           const htr::HrxBuffer* comp_kv_nvfp4,
                                           const htr::HrxBuffer* comp_idxs_i32,
                                           size_t cidx_off, int n_comp_sel,
                                           const htr::HrxBuffer& attn_sink_f32,
                                           int T, int H, int D, int start_pos, float scale,
                                           int out_stride, int q_stride,
                                           size_t win_kv_off, size_t comp_kv_off) const {
  if (T <= 0 || H <= 0) return;
  if (!has_loom_sparse_attn_) {
    throw std::runtime_error("Dsv41OpsHrx::sparse_attn_prefill_loom: symbol not loaded");
  }
  if ((H & 31) != 0 || D != 512) {
    throw std::runtime_error("Dsv41OpsHrx::sparse_attn_prefill_loom: requires H%32==0 and D==512");
  }
  const bool has_comp = (comp_kv_nvfp4 && *comp_kv_nvfp4 &&
                         comp_idxs_i32 && *comp_idxs_i32 && n_comp_sel > 0);
  const int eff_comp_sel = has_comp ? n_comp_sel : 0;
  hrx_buffer_ref_t refs[6] = {
      out_bf16.ref(out_off),
      q_bf16.ref(q_off),
      win_kv_bf16.ref(win_kv_off),
      has_comp ? comp_kv_nvfp4->ref(comp_kv_off) : dummy_buf_.ref(),
      has_comp ? comp_idxs_i32->ref(cidx_off) : dummy_buf_.ref(),
      attn_sink_f32.ref(),
  };
  struct __attribute__((packed)) C {
    int32_t win_size, win_is_ring, win_base_pos, n_comp_sel, H, start_pos;
    float   scale;
    int32_t out_stride, q_stride;
  } c{win_size,
      win_is_ring ? 1 : 0,
      win_base_pos,
      eff_comp_sel,
      H,
      start_pos,
      scale,
      out_stride ? out_stride : (H * D),
      q_stride ? q_stride : (H * D)};
  ctx.dispatch(mod_prefill_, kSymLoomSparseAttn,
               static_cast<uint32_t>(H / 32), static_cast<uint32_t>(T), 1u,
               refs, 6, &c, sizeof(c), 512u, 1u, 1u);
}

void Dsv41OpsHrx::kv_norm_rope_win_loom(const htr::HrxContext& ctx,
                                        const htr::HrxBuffer& kv_bf16_inout,
                                        const htr::HrxBuffer& kv_norm_bf16,
                                        const htr::HrxBuffer& rope_cos_f32,
                                        const htr::HrxBuffer& rope_sin_f32,
                                        const htr::HrxBuffer& win_kv_ring, size_t win_kv_off,
                                        int T, int start_pos, int win_size,
                                        bool write_ring, float eps) const {
  if (T <= 0) return;
  if (!has_loom_qkv_fused_) {
    throw std::runtime_error("Dsv41OpsHrx::kv_norm_rope_win_loom: symbol not loaded");
  }
  hrx_buffer_ref_t refs[5] = {
      kv_bf16_inout.ref(), kv_norm_bf16.ref(),
      rope_cos_f32.ref(), rope_sin_f32.ref(),
      write_ring ? win_kv_ring.ref(win_kv_off) : dummy_buf_.ref(),
  };
  struct __attribute__((packed)) C {
    int32_t start_pos, win_size, write_ring;
    float eps;
  } c{start_pos, win_size, write_ring ? std::max(0, T - win_size) : T, eps};
  ctx.dispatch(mod_prefill_, kSymLoomKvNormRopeWin,
               static_cast<uint32_t>(T), 1u, 1u,
               refs, 5, &c, sizeof(c), 32u, 1u, 1u);
}

void Dsv41OpsHrx::q_rope_inplace_loom(const htr::HrxContext& ctx,
                                      const htr::HrxBuffer& q_bf16_inout,
                                      const htr::HrxBuffer& rope_cos_f32,
                                      const htr::HrxBuffer& rope_sin_f32,
                                      int T, int H, int HD, int start_pos, bool inverse, size_t q_off) const {
  if (T <= 0 || H <= 0) return;
  if (!has_loom_qkv_fused_) {
    throw std::runtime_error("Dsv41OpsHrx::q_rope_inplace_loom: symbol not loaded");
  }
  if ((H & 1) != 0 || HD < 64) {
    throw std::runtime_error("Dsv41OpsHrx::q_rope_inplace_loom: requires even H and HD>=64");
  }
  hrx_buffer_ref_t refs[3] = {
      q_bf16_inout.ref(q_off), rope_cos_f32.ref(), rope_sin_f32.ref(),
  };
  struct __attribute__((packed)) C { int32_t H, HD, start_pos, inverse; } c{H, HD, start_pos, inverse ? 1 : 0};
  ctx.dispatch(mod_prefill_, kSymLoomQRopeInplace,
               static_cast<uint32_t>((H + 31) / 32), static_cast<uint32_t>(T), 1u,
               refs, 3, &c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41OpsHrx::qkv_rope_win_loom(const htr::HrxContext& ctx,
                                    const htr::HrxBuffer& q_bf16_inout,
                                    const htr::HrxBuffer& kv_bf16_inout,
                                    const htr::HrxBuffer& rope_cos_f32,
                                    const htr::HrxBuffer& rope_sin_f32,
                                    const htr::HrxBuffer& win_kv_ring, size_t win_kv_off,
                                    int T, int H, int HD, int start_pos, int win_size,
                                    bool write_ring) const {
  if (T <= 0 || H <= 0) return;
  hrx_buffer_ref_t refs[5] = {
      q_bf16_inout.ref(), kv_bf16_inout.ref(),
      rope_cos_f32.ref(), rope_sin_f32.ref(),
      win_kv_ring.ref(win_kv_off)};
  struct __attribute__((packed)) C {
    int32_t H, HD, start_pos, win_size, write_ring;
  } c{H, HD, start_pos, win_size, write_ring ? 1 : 0};
  const uint32_t gx = static_cast<uint32_t>((H + 31) / 32 + 1);
  ctx.dispatch(mod_prefill_, kSymLoomQkvRopeWin,
               gx, static_cast<uint32_t>(T), 1u,
               refs, 5, &c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41OpsHrx::sparse_attn_mqa_wmma(const htr::HrxContext& ctx,
                                       const htr::HrxBuffer& out_bf16, size_t out_off,
                                       const htr::HrxBuffer& q_bf16, size_t q_off,
                                       const htr::HrxBuffer& win_kv_bf16, int win_size,
                                       bool win_is_ring, int win_base_pos,
                                       const htr::HrxBuffer* comp_kv_nvfp4,
                                       const htr::HrxBuffer* comp_idxs_i32,
                                       size_t cidx_off, int n_comp_sel,
                                       const htr::HrxBuffer& attn_sink_f32,
                                       const htr::HrxBuffer* cos_tab,
                                       const htr::HrxBuffer* sin_tab,
                                       int T, int H, int D, int rope_dim, int start_pos,
                                       float scale, int out_stride, int q_stride,
                                       size_t win_kv_off, size_t comp_kv_off) const {
  if (T <= 0 || H <= 0) return;
  if (!has_mqa_wmma_) {
    throw std::runtime_error("Dsv41OpsHrx::sparse_attn_mqa_wmma: k_sparse_attn_mqa_wmma not available in HSACO");
  }
  if ((H & 63) != 0) {
    throw std::runtime_error("Dsv41OpsHrx::sparse_attn_mqa_wmma: H must be a multiple of 64");
  }
  if (D != 512) {
    throw std::runtime_error("Dsv41OpsHrx::sparse_attn_mqa_wmma: D must be 512");
  }
  if (win_is_ring && (win_size <= 0 || (win_size & (win_size - 1)) != 0)) {
    throw std::runtime_error("Dsv41OpsHrx::sparse_attn_mqa_wmma: win_size must be a power of 2 when win_is_ring=true");
  }
  const bool has_comp = (comp_kv_nvfp4 && *comp_kv_nvfp4 &&
                         comp_idxs_i32 && *comp_idxs_i32 && n_comp_sel > 0);
  const int eff_comp_sel = has_comp ? n_comp_sel : 0;
  // ABI verified via llvm-readelf -n build/dsv41_ops.hsaco:
  //   8 global_buffer args (off=0,8,16,40,48,64,72,80) + 11 by_value 4B args (44 B packed).
  hrx_buffer_ref_t refs[8] = {
      out_bf16.ref(out_off),
      q_bf16.ref(q_off),
      win_kv_bf16.ref(win_kv_off),
      has_comp ? comp_kv_nvfp4->ref(comp_kv_off) : dummy_buf_.ref(),
      has_comp ? comp_idxs_i32->ref(cidx_off) : dummy_buf_.ref(),
      attn_sink_f32.ref(),
      (cos_tab && *cos_tab) ? cos_tab->ref() : dummy_buf_.ref(),
      (sin_tab && *sin_tab) ? sin_tab->ref() : dummy_buf_.ref(),
  };
  struct __attribute__((packed)) C {
    int32_t ws, ring, wbp, ncs, H, D, rd, sp;
    float sc;
    int32_t ostr, qstr;
  } c{win_size,
      win_is_ring ? 1 : 0,
      win_base_pos,
      eff_comp_sel,
      H,
      D,
      rope_dim,
      start_pos,
      scale,
      out_stride ? out_stride : (H * D),
      q_stride ? q_stride : (H * D)};
  ctx.dispatch(mod_, kSymSparseAttnMqaWmma,
               static_cast<uint32_t>(H / 64), static_cast<uint32_t>(T), 1,
               refs, 8, &c, sizeof(c), 512, 1, 1);
}

void Dsv41OpsHrx::sparse_attn_mqa_wmma_v2(const htr::HrxContext& ctx,
                                          const htr::HrxBuffer& out_bf16, size_t out_off,
                                          const htr::HrxBuffer& q_bf16, size_t q_off,
                                          const htr::HrxBuffer& win_kv_bf16, int win_size,
                                          bool win_is_ring, int win_base_pos,
                                          const htr::HrxBuffer* comp_kv_nvfp4,
                                          const htr::HrxBuffer* comp_idxs_i32,
                                          size_t cidx_off, int n_comp_sel,
                                          const htr::HrxBuffer& attn_sink_f32,
                                          const htr::HrxBuffer* cos_tab,
                                          const htr::HrxBuffer* sin_tab,
                                          int T, int H, int D, int rope_dim, int start_pos,
                                          float scale, int out_stride, int q_stride,
                                          size_t win_kv_off, size_t comp_kv_off,
                                          bool use_bk16, int n_comp_slots) const {
  if (T <= 0 || H <= 0) return;
  static const bool use_hip_attn = env_flag_enabled("DSV41_USE_HIP_ATTN_OPT");
  static const bool no_mqa_v5 = env_flag_enabled("DSV41_NO_MQA_V5");
  static const bool no_mqa_v6 = env_flag_enabled("DSV41_NO_MQA_V6");
  static const bool no_comp_bf16 = env_flag_enabled("DSV41_NO_COMP_BF16");
  const bool use_loom_mqa = (has_loom_mqa_v6_bk32_ || has_loom_mqa_v5_bk16_ || has_loom_mqa_v4_dual_) && !use_hip_attn && !use_bk16 && (D == 512) && ((H % 64) == 0);
  const bool has_comp = (comp_kv_nvfp4 && *comp_kv_nvfp4 &&
                         comp_idxs_i32 && *comp_idxs_i32 && n_comp_sel > 0);
  static const size_t max_comp_bf16_bytes = []() -> size_t {
    const char* e = std::getenv("DSV41_MAX_COMP_BF16_MIB");
    const size_t mib = (e && *e) ? static_cast<size_t>(std::max(0, std::atoi(e))) : 64u;
    return mib * 1024u * 1024u;
  }();
  const size_t comp_bf16_need = static_cast<size_t>(std::max(0, n_comp_slots)) * 1024u;
  const bool use_comp_bf16 = use_loom_mqa && !no_mqa_v6 && !no_comp_bf16 &&
                             (comp_bf16_need <= max_comp_bf16_bytes) &&
                             has_comp && has_loom_mqa_v6_bf16_ && has_loom_comp_unpack_ &&
                             n_comp_slots > 0 && n_comp_slots <= 32768;
  const char* loom_mqa_sym = use_comp_bf16 ? kSymLoomMqaV6Bf16 :
      ((!no_mqa_v6 && has_loom_mqa_v6_bk32_) ? kSymLoomMqaV6Bk32 :
       ((!no_mqa_v5 && has_loom_mqa_v5_bk16_) ? kSymLoomMqaV5Bk16 : kSymLoomMqaV4Dual));
  const char* sym = use_loom_mqa ? loom_mqa_sym : (use_bk16 ? kSymSparseAttnMqaWmmaV2Bk16 : kSymSparseAttnMqaWmmaV2);
  if (!use_loom_mqa && (use_bk16 ? !has_attn_opt_bk16_ : !has_attn_opt_)) {
    throw std::runtime_error(std::string("Dsv41OpsHrx::sparse_attn_mqa_wmma_v2: missing ") + sym);
  }
  if (use_comp_bf16) {
    // Wave 23D: Reuse unpacked BF16 buffer across layers sharing the same kv_source_idx (L2..7, L8..13, L14..19, L20..39 = 34/38 calls skipped!).
    static const bool no_comp_cache = env_flag_enabled("DSV41_NO_COMP_BF16_CACHE");
    const size_t need = size_t(n_comp_slots) * 1024u;
    const bool cache_hit = !no_comp_cache && !ctx.capturing_graph() &&
                           comp_kv_bf16_buf_ && comp_kv_bf16_buf_.size() >= need &&
                           comp_kv_cache_buf_ == comp_kv_nvfp4->handle() &&
                           comp_kv_cache_off_ == comp_kv_off &&
                           comp_kv_cache_slots_ == n_comp_slots &&
                           comp_kv_cache_epoch_ == comp_kv_epoch_;
    if (!cache_hit) {
      if (!comp_kv_bf16_buf_ || comp_kv_bf16_buf_.size() < need)
        comp_kv_bf16_buf_ = const_cast<htr::HrxContext&>(ctx).alloc_buffer(need, false, false);
      hrx_buffer_ref_t urefs[2] = {comp_kv_nvfp4->ref(comp_kv_off), comp_kv_bf16_buf_.ref(0)};
      int32_t ns_arg = n_comp_slots;
      ctx.dispatch(mod_prefill_, kSymLoomCompUnpackBf16,
                   static_cast<uint32_t>((n_comp_slots + 7) / 8), 1u, 1u,
                   urefs, 2, &ns_arg, sizeof(ns_arg), 256u, 1u, 1u);
      if (!ctx.capturing_graph()) {
        comp_kv_cache_buf_ = comp_kv_nvfp4->handle();
        comp_kv_cache_off_ = comp_kv_off;
        comp_kv_cache_slots_ = n_comp_slots;
        comp_kv_cache_epoch_ = comp_kv_epoch_;
      } else {
        comp_kv_cache_buf_ = nullptr;
      }
    }
  }
  const int eff_comp_sel = has_comp ? n_comp_sel : 0;
  hrx_buffer_ref_t refs[8] = {
      out_bf16.ref(out_off),
      q_bf16.ref(q_off),
      win_kv_bf16.ref(win_kv_off),
      has_comp ? (use_comp_bf16 ? comp_kv_bf16_buf_.ref(0) : comp_kv_nvfp4->ref(comp_kv_off)) : dummy_buf_.ref(),
      has_comp ? comp_idxs_i32->ref(cidx_off) : dummy_buf_.ref(),
      attn_sink_f32.ref(),
      (cos_tab && *cos_tab) ? cos_tab->ref() : dummy_buf_.ref(),
      (sin_tab && *sin_tab) ? sin_tab->ref() : dummy_buf_.ref(),
  };
  struct __attribute__((packed)) C {
    int32_t ws, ring, wbp, ncs, H, D, rd, sp;
    float sc;
    int32_t ostr, qstr;
  } c{win_size,
      win_is_ring ? 1 : 0,
      win_base_pos,
      eff_comp_sel,
      H,
      D,
      rope_dim,
      start_pos,
      scale,
      out_stride ? out_stride : (H * D),
      q_stride ? q_stride : (H * D)};
  static const bool no_mqa_short = env_flag_enabled("DSV41_NO_MQA_SHORT");
  const int short_cr = (n_comp_slots == (start_pos + T)) ? 1 :
                       ((n_comp_slots == (start_pos + T) / 2) ? 2 : 0);
  const bool use_mqa_short = use_comp_bf16 && has_mqa_short_t1k_ && !no_mqa_short &&
                             (T <= 128) && (n_comp_slots > 0) && (n_comp_slots <= 1024) &&
                             (eff_comp_sel == n_comp_slots) && (short_cr > 0) && (rope_dim == 0);
  if (use_mqa_short) {
    struct __attribute__((packed)) CS {
      int32_t ws, ring, wbp, ncs, H, D, rd, sp;
      float sc;
      int32_t ostr, qstr, T_arg, cr;
    } cs{win_size, win_is_ring ? 1 : 0, win_base_pos, eff_comp_sel, H, D, rope_dim, start_pos,
         scale, out_stride ? out_stride : (H * D), q_stride ? q_stride : (H * D), T, short_cr};
    ctx.dispatch(mod_mqa_short_, "dsv41_mqa_short_t1k_loom",
                 static_cast<uint32_t>(H / 64), static_cast<uint32_t>(T), 1,
                 refs, 8, &cs, sizeof(cs), 512, 1, 1);
  } else {
    ctx.dispatch(use_loom_mqa ? mod_prefill_ : mod_attn_opt_, sym,
                 static_cast<uint32_t>(H / 64), static_cast<uint32_t>(T), 1,
                 refs, 8, &c, sizeof(c), 512, 1, 1);
  }
}

void Dsv41OpsHrx::snapshot_carry_ring(const htr::HrxContext& ctx,
                                      const htr::HrxBuffer& ring_kv,
                                      const htr::HrxBuffer& ring_sc,
                                      const htr::HrxBuffer& src_kv,
                                      const htr::HrxBuffer& src_sc,
                                      int t_begin, int T, int start_pos, int HD, int ring_slots_mask) const {
  if (t_begin >= T || !has_snapshot_carry_ring_) return;
  hrx_buffer_ref_t refs[4] = {
      ring_kv.ref(), ring_sc.ref(), src_kv.ref(), src_sc.ref(),
  };
  struct __attribute__((packed)) C {
    int32_t t_begin, T, start_pos, HD, ring_slots_mask;
  } c{t_begin, T, start_pos, HD, ring_slots_mask};
  ctx.dispatch(has_loom_snapshot_carry_ring_ ? mod_prefill_ : mod_attn_opt_,
               has_loom_snapshot_carry_ring_ ? kSymLoomSnapshotCarryRing : kSymSnapshotCarryRing,
               1u, 1u, 1u, refs, 4, &c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41OpsHrx::router_topk(const htr::HrxContext& ctx,
                              const htr::HrxBuffer& topk_idx_i32,
                              const htr::HrxBuffer& topk_w_f32,
                              const htr::HrxBuffer* rank_idx_i32,
                              const htr::HrxBuffer& logits_f32,
                              const htr::HrxBuffer& bias_f32,
                              int T, int E, int K, int n_rank, float route_scale) const {
  router_topk_off(ctx, topk_idx_i32, 0, topk_w_f32, 0, rank_idx_i32,
                  logits_f32, 0, bias_f32, T, E, K, n_rank, route_scale);
}

void Dsv41OpsHrx::router_topk_off(const htr::HrxContext& ctx,
                                  const htr::HrxBuffer& topk_idx_i32, size_t idx_off,
                                  const htr::HrxBuffer& topk_w_f32, size_t w_off,
                                  const htr::HrxBuffer* rank_idx_i32,
                                  const htr::HrxBuffer& logits_f32, size_t logits_off,
                                  const htr::HrxBuffer& bias_f32,
                                  int T, int E, int K, int n_rank, float route_scale) const {
  if (T <= 0) return;
  hrx_buffer_ref_t refs[5] = {
      topk_idx_i32.ref(idx_off), topk_w_f32.ref(w_off),
      (rank_idx_i32 && n_rank > 0) ? rank_idx_i32->ref() : dummy_buf_.ref(),
      logits_f32.ref(logits_off), bias_f32.ref()};
  struct __attribute__((packed)) C {
    int32_t E, K, n_rank;
    float route_scale;
  } c{E, K, rank_idx_i32 ? n_rank : 0, route_scale};
  ctx.dispatch(mod_, kSymRouterTopk,
               static_cast<uint32_t>(T), 1, 1,
               refs, 5, &c, sizeof(c), 32, 1, 1);
}

void Dsv41OpsHrx::swiglu_bf16(const htr::HrxContext& ctx,
                              const htr::HrxBuffer& mid_bf16,
                              const htr::HrxBuffer& gate_f32,
                              const htr::HrxBuffer& up_f32,
                              const htr::HrxBuffer* route_w_f32,
                              int T, int N, float lim) const {
  if (T <= 0 || N <= 0) return;
  if (!route_w_f32 && T > kMaxOnes) {
    // ones_f32_ holds kMaxOnes rows; every element is independent, so longer inputs go in pieces.
    for (int t0 = 0; t0 < T; t0 += kMaxOnes) {
      const int tc = std::min(kMaxOnes, T - t0);
      const size_t off = static_cast<size_t>(t0) * static_cast<size_t>(N), n = static_cast<size_t>(tc) * static_cast<size_t>(N);
      swiglu_bf16(ctx, mid_bf16.alias_slice(off * 2u, n * 2u), gate_f32.alias_slice(off * 4u, n * 4u),
                  up_f32.alias_slice(off * 4u, n * 4u), nullptr, tc, N, lim);
    }
    return;
  }
  hrx_buffer_ref_t refs[4] = {
      mid_bf16.ref(), gate_f32.ref(), up_f32.ref(),
      route_w_f32 ? route_w_f32->ref() : ones_f32_.ref()};
  struct __attribute__((packed)) C { int32_t T, N; float lim; } c{T, N, lim};
  const uint64_t tot = static_cast<uint64_t>(T) * N;
  ctx.dispatch(mod_, kSymSwigluBf16,
               static_cast<uint32_t>((tot + 255u) / 256u), 1, 1,
               refs, 4, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::add_f32_to_bf16(const htr::HrxContext& ctx,
                                  const htr::HrxBuffer& dst_bf16,
                                  const htr::HrxBuffer& src_f32,
                                  size_t n) const {
  if (n == 0) return;
  hrx_buffer_ref_t refs[2] = {dst_bf16.ref(), src_f32.ref()};
  struct __attribute__((packed)) C { uint64_t n; } c{static_cast<uint64_t>(n)};
  ctx.dispatch(mod_, kSymAddF32ToBf16,
               static_cast<uint32_t>((n + 255u) / 256u), 1, 1,
               refs, 2, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::k3p_scatter_add_bf16_to_f32(const htr::HrxContext& ctx,
                                              const htr::HrxBuffer& dst_f32, size_t dst_off,
                                              const htr::HrxBuffer& src_bf16,
                                              const htr::HrxBuffer& tok_ids,
                                              const htr::HrxBuffer& tok_off,
                                              const htr::HrxBuffer& tok_cnt,
                                              const htr::HrxBuffer& pair_idx,
                                              const htr::HrxBuffer& pair_w,
                                              int n_toks, int D, float scale) const {
  if (n_toks <= 0 || D <= 0) return;
  hrx_buffer_ref_t refs[7] = {
      dst_f32.ref(dst_off), src_bf16.ref(), tok_ids.ref(),
      tok_off.ref(), tok_cnt.ref(), pair_idx.ref(), pair_w.ref()};
  struct __attribute__((packed)) C { int32_t n_toks, D; float scale; } c{n_toks, D, scale};
  ctx.dispatch(mod_, "dsv41_k3p_scatter_add_bf16_to_f32",
               static_cast<uint32_t>(n_toks), 1u, 1u,
               refs, 7, &c, sizeof(c), 128u, 1u, 1u);
}

void Dsv41OpsHrx::f32_to_bf16(const htr::HrxContext& ctx,
                              const htr::HrxBuffer& dst_bf16,
                              const htr::HrxBuffer& src_f32,
                              size_t n) const {
  if (n == 0) return;
  hrx_buffer_ref_t refs[2] = {dst_bf16.ref(), src_f32.ref()};
  struct __attribute__((packed)) C { uint64_t n; } c{static_cast<uint64_t>(n)};
  ctx.dispatch(mod_, kSymF32ToBf16,
               static_cast<uint32_t>((n + 255u) / 256u), 1, 1,
               refs, 2, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::add_f32_inplace(const htr::HrxContext& ctx,
                                  const htr::HrxBuffer& dst_f32,
                                  const htr::HrxBuffer& src_f32,
                                  int n) const {
  if (n <= 0) return;
  hrx_buffer_ref_t refs[2] = {dst_f32.ref(), src_f32.ref()};
  struct __attribute__((packed)) C { int32_t n; } c{n};
  ctx.dispatch(mod_, kSymAddF32Inplace,
               static_cast<uint32_t>((n + 255) / 256), 1, 1,
               refs, 2, &c, sizeof(c), 256, 1, 1);
}

void Dsv41OpsHrx::argmax_f32(const htr::HrxContext& ctx,
                             const htr::HrxBuffer& out_id_i32,
                             const htr::HrxBuffer& logits_f32,
                             int N) const {
  if (N <= 0) return;
  static const bool no_par_am = env_flag_enabled("DSV41_NO_PAR_ARGMAX");
  if (!no_par_am && has_par_argmax_ && N >= 8192 && argmax_part_val_ && argmax_part_idx_) {
    constexpr int kP = 128;
    hrx_buffer_ref_t prefs[3] = {argmax_part_val_.ref(), argmax_part_idx_.ref(), logits_f32.ref()};
    struct __attribute__((packed)) C1 { int32_t N; } c1{N};
    ctx.dispatch(mod_, kSymArgmaxF32Part, kP, 1, 1, prefs, 3, &c1, sizeof(c1), 256, 1, 1);
    hrx_buffer_ref_t frefs[3] = {out_id_i32.ref(), argmax_part_val_.ref(), argmax_part_idx_.ref()};
    struct __attribute__((packed)) C2 { int32_t P; } c2{kP};
    ctx.dispatch(mod_, kSymArgmaxF32Finish, 1, 1, 1, frefs, 3, &c2, sizeof(c2), 128, 1, 1);
    return;
  }
  hrx_buffer_ref_t refs[2] = {out_id_i32.ref(), logits_f32.ref()};
  struct __attribute__((packed)) C { int32_t N; } c{N};
  ctx.dispatch(mod_, kSymArgmaxF32,
               1, 1, 1,
               refs, 2, &c, sizeof(c), 256, 1, 1);
}


void Dsv41OpsHrx::mhc_t1_sink_pre_rmsnorm(const htr::HrxContext& ctx,
                                          const htr::HrxBuffer& pre_out, const htr::HrxBuffer& post_out,
                                          const htr::HrxBuffer& comb_out, const htr::HrxBuffer& part_mix,
                                          const htr::HrxBuffer& part_ss, const htr::HrxBuffer& hc_scale,
                                          const htr::HrxBuffer& hc_base, const htr::HrxBuffer& out_h,
                                          const htr::HrxBuffer& out_x, const htr::HrxBuffer& norm_w,
                                          int D, float rms_eps, float hc_eps, int sinkhorn_iters) const {
  hrx_buffer_ref_t refs[10] = {pre_out.ref(), post_out.ref(), comb_out.ref(), part_mix.ref(), part_ss.ref(),
                               hc_scale.ref(), hc_base.ref(), out_h.ref(), out_x.ref(), norm_w.ref()};
  struct __attribute__((packed)) C { int32_t D; float re, he; int32_t ni; } c{D, rms_eps, hc_eps, sinkhorn_iters};
  ctx.dispatch(mod_attn_b1_, "dsv41_mhc_t1_sink_pre_rmsnorm_loom", 1u, 1u, 1u, refs, 10, &c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41OpsHrx::mhc_sink_pre_rmsnorm_b(const htr::HrxContext& ctx,
                                         const htr::HrxBuffer& pre_out, const htr::HrxBuffer& post_out,
                                         const htr::HrxBuffer& comb_out, const htr::HrxBuffer& part_mix,
                                         const htr::HrxBuffer& part_ss, const htr::HrxBuffer& hc_scale,
                                         const htr::HrxBuffer& hc_base, const htr::HrxBuffer& out_h,
                                         const htr::HrxBuffer& out_x, const htr::HrxBuffer& norm_w,
                                         int B, int D, float rms_eps, float hc_eps, int sinkhorn_iters, int n_sk) const {
  if (B <= 0) return;
  hrx_buffer_ref_t refs[10] = {pre_out.ref(), post_out.ref(), comb_out.ref(), part_mix.ref(), part_ss.ref(),
                               hc_scale.ref(), hc_base.ref(), out_h.ref(), out_x.ref(), norm_w.ref()};
  struct __attribute__((packed)) C { int32_t D; float re, he; int32_t ni, nsk; } c{D, rms_eps, hc_eps, sinkhorn_iters, n_sk};
  ctx.dispatch(mod_attn_b1_, "dsv41_mhc_sink_pre_rmsnorm_b_loom", static_cast<uint32_t>(B), 1u, 1u, refs, 10, &c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41OpsHrx::kv_norm_rope_win_cw(const htr::HrxContext& ctx,
                                      const htr::HrxBuffer& kv_bf16, const htr::HrxBuffer& kv_norm,
                                      const htr::HrxBuffer& inv_freq_div2pi_f64, const htr::HrxBuffer& win_kv,
                                      int T, int start_pos, int win_size, bool write_ring, float eps) const {
  if (T <= 0) return;
  uint32_t eb = 0; std::memcpy(&eb, &eps, 4);
  hrx_buffer_ref_t refs[4] = {kv_bf16.ref(), kv_norm.ref(), inv_freq_div2pi_f64.ref(), win_kv.ref()};
  struct __attribute__((packed)) C { int32_t sp, ws, wr; uint32_t eb; } c{start_pos, win_size, write_ring ? 1 : 0, eb};
  ctx.dispatch(mod_attn_b1_, "dsv41_kv_norm_rope_win_cw_loom", static_cast<uint32_t>(T), 1u, 1u, refs, 4, &c, sizeof(c), 32u, 1u, 1u);
}

void Dsv41OpsHrx::q_rope_inplace_cw(const htr::HrxContext& ctx,
                                    const htr::HrxBuffer& q_bf16, const htr::HrxBuffer& inv_freq_div2pi_f64,
                                    int T, int H, int HD, int start_pos, bool inverse, size_t q_off) const {
  if (T <= 0 || H <= 0) return;
  hrx_buffer_ref_t refs[2] = {q_bf16.ref(q_off), inv_freq_div2pi_f64.ref()};
  struct __attribute__((packed)) C { int32_t H, HD, sp, inv; } c{H, HD, start_pos, inverse ? 1 : 0};
  ctx.dispatch(mod_attn_b1_, "dsv41_q_rope_inplace_cw_loom", static_cast<uint32_t>((H + 31) / 32), static_cast<uint32_t>(T), 1u, refs, 2, &c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41OpsHrx::kv_norm_rope_win_ragged(const htr::HrxContext& ctx,
                                          const htr::HrxBuffer& kv_bf16, const htr::HrxBuffer& kv_norm,
                                          const htr::HrxBuffer& inv_freq_div2pi_f64, const htr::HrxBuffer& win_kv,
                                          const htr::HrxBuffer& meta_buf, int total_T, int G, int win_size,
                                          bool write_ring, float eps) const {
  if (total_T <= 0 || G <= 0) return;
  uint32_t eb = 0; std::memcpy(&eb, &eps, 4);
  hrx_buffer_ref_t refs[5] = {kv_bf16.ref(), kv_norm.ref(), inv_freq_div2pi_f64.ref(), win_kv.ref(), meta_buf.ref()};
  struct __attribute__((packed)) C { int32_t G, ws, wr; uint32_t eb; } c{G, win_size, write_ring ? 1 : 0, eb};
  ctx.dispatch(mod_attn_b2_, "dsv41_kv_norm_rope_win_ragged_loom", static_cast<uint32_t>(total_T), 1u, 1u, refs, 5, &c, sizeof(c), 32u, 1u, 1u);
}

void Dsv41OpsHrx::q_rope_inplace_ragged(const htr::HrxContext& ctx,
                                        const htr::HrxBuffer& q_bf16, const htr::HrxBuffer& inv_freq_div2pi_f64,
                                        const htr::HrxBuffer& meta_buf, int total_T, int G, int H, int HD,
                                        int q_stride, bool inverse, bool use_tail) const {
  if (total_T <= 0 || G <= 0 || H <= 0) return;
  hrx_buffer_ref_t refs[3] = {q_bf16.ref(), inv_freq_div2pi_f64.ref(), meta_buf.ref()};
  struct __attribute__((packed)) C { int32_t G, H, HD, qs, inv, ut; } c{G, H, HD, q_stride, inverse ? 1 : 0, use_tail ? 1 : 0};
  ctx.dispatch(mod_attn_b2_, "dsv41_q_rope_inplace_ragged_loom", static_cast<uint32_t>((H + 31) / 32), static_cast<uint32_t>(total_T), 1u, refs, 3, &c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41OpsHrx::woa8_inv_rope_ragged(const htr::HrxContext& ctx,
                                       const htr::HrxBuffer& x_bf16, const htr::HrxBuffer& su_u8,
                                       const htr::HrxBuffer& out_i8, const htr::HrxBuffer& ascale,
                                       const htr::HrxBuffer& abias, const htr::HrxBuffer& inv_freq_div2pi_f64,
                                       const htr::HrxBuffer& meta_buf, int total_T, int G, int N_g,
                                       int x_stride, int out_stride, int out_g_stride,
                                       int su_g_stride, int meta_g_stride, bool use_tail) const {
  if (total_T <= 0 || G <= 0) return;
  hrx_buffer_ref_t refs[7] = {x_bf16.ref(), su_u8.ref(), out_i8.ref(), ascale.ref(), abias.ref(), inv_freq_div2pi_f64.ref(), meta_buf.ref()};
  struct __attribute__((packed)) C { int32_t G, Ng, xs, os, ogs, sgs, mgs, ut; } c{G, N_g, x_stride, out_stride, out_g_stride, su_g_stride, meta_g_stride, use_tail ? 1 : 0};
  ctx.dispatch(mod_attn_b2_, "dsv41_woa_8group_packed_inv_rope_ragged_loom", 1u, static_cast<uint32_t>(total_T), 8u, refs, 7, &c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41OpsHrx::sparse_attn_ragged(const htr::HrxContext& ctx, const htr::HrxBuffer& out_bf16, const htr::HrxBuffer& q_bf16,
                                     const htr::HrxBuffer& win_kv, const htr::HrxBuffer& comp_kv, const htr::HrxBuffer& comp_idxs,
                                     const htr::HrxBuffer& attn_sink, const htr::HrxBuffer& seqs, size_t seqs_off,
                                     int total_T, int G, int win_size, bool win_is_ring, int H, int D, float scale) const {
  static_assert(sizeof(RaggedSeq) == 64);
  if (total_T <= 0 || G <= 0) return;
  hrx_buffer_ref_t refs[8] = {out_bf16.ref(), q_bf16.ref(), win_kv.ref(), comp_kv.ref(), comp_idxs.ref(), attn_sink.ref(),
                              dummy_buf_.ref(), seqs.ref(seqs_off)};
  struct __attribute__((packed)) C {
    int32_t G, win_size, win_is_ring, use_tail, ced_clamp, H, D, rope_dim;
    float scale;
    int32_t out_stride, q_stride;
  } c{G, win_size, win_is_ring ? 1 : 0, 0, 0, H, D, 0, scale, H * D, H * D};
  ctx.dispatch(mod_attn_b2_, "dsv41_sparse_attn_mqa_wmma_v2_ragged_loom", static_cast<uint32_t>(H / 64),
               static_cast<uint32_t>(total_T), 1u, refs, 8, &c, sizeof(c), 512u, 1u, 1u);
}

void Dsv41OpsHrx::k3p_swiglu_rht128_ssl_f16(const htr::HrxContext& ctx,
                                            const htr::HrxBuffer& mid_f32,
                                            const htr::HrxBuffer& topk_ids_i32,
                                            const htr::HrxBuffer& sorted_sl_i32,
                                            const htr::HrxBuffer& w2_su,
                                            const htr::HrxBuffer& h_f16,
                                            int n_slots, int N2, float swiglu_limit) const {
  if (n_slots <= 0 || N2 <= 0) return;
  hrx_buffer_ref_t refs[5] = {mid_f32.ref(), topk_ids_i32.ref(), sorted_sl_i32.ref(), w2_su.ref(), h_f16.ref()};
  struct __attribute__((packed)) C { int32_t N2; uint32_t limit_bits; } c{N2, std::bit_cast<uint32_t>(swiglu_limit)};
  ctx.dispatch(mod_, "k_k3p_swiglu_rht128_ssl_f16",
               static_cast<uint32_t>(((N2 / 128) + 5) / 6),
               static_cast<uint32_t>(n_slots), 1u,
               refs, 5, &c, sizeof(c), 192u, 1u, 1u);
}

}  // namespace dsv41
