#include "htr_w11_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace dsv41 {

namespace {

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline bool is_supported_k4(int k4) {
  switch (k4) {
    case 4:
    case 5:
    case 6:
    case 7:
    case 8:
    case 10:
    case 12:
    case 14:
    case 16:
    case 20:
      return true;
    default:
      return false;
  }
}

inline void check_k4(int k4, const char* who) {
  if (!is_supported_k4(k4)) {
    throw std::runtime_error(std::string(who) + ": unsupported HTR-W1.1 k4=" +
                             std::to_string(k4));
  }
}

inline std::string gemv_name(int k4) {
  return "htr_w11_gemv_k" + std::to_string(k4);
}

inline std::string gemv_sk_name(int k4) {
  return "htr_w11_gemv_sk_k" + std::to_string(k4);
}

inline std::string gemv_sk_mT_name(int k4) {
  return "htr_w11_gemv_sk_mT_k" + std::to_string(k4);
}

inline std::string dequant_name(int k4) {
  return "htr_w11_dequant_bf16_k" + std::to_string(k4);
}

inline std::string qraw_wmma_name(int k4) {
  return "htr_w11_qraw_wmma_k" + std::to_string(k4);
}

inline std::string qraw_wmma_t16_name(int k4) {
  return "htr_w11_qraw_wmma_t16_k" + std::to_string(k4);
}

inline std::string qraw_wmma_t128_name(int k4) {
  return "htr_w11_qraw_wmma_t128_k" + std::to_string(k4);
}

inline std::string woa8_gemv_sk_mT_name(int k4) {
  return "htr_w11_woa8_gemv_sk_mT_k" + std::to_string(k4);
}

inline std::string woa8_qraw_wmma_name(int k4) {
  return "htr_w11_woa8_qraw_wmma_k" + std::to_string(k4);
}

inline std::string woa8_qraw_wmma_t128_name(int k4) {
  return "htr_w11_woa8_qraw_wmma_t128_k" + std::to_string(k4);
}

inline std::string qraw_wmma_t128_iu8_name(int k4) {
  return "htr_w11_qraw_wmma_t128_iu8_k" + std::to_string(k4);
}

inline std::string qraw_wmma_t256_iu8_name(int k4) {
  return "htr_w11_qraw_wmma_t256_iu8_k" + std::to_string(k4);
}

inline bool t256_dense_enabled() {
  static const bool v = []() {
    const char* e = std::getenv("DSV41_T256_DENSE");
    return (!e || !*e) ? true : (std::atoi(e) != 0);
  }();
  return v;
}

inline bool t64_dense_small_enabled() {
  static const bool v = []() {
    const char* e = std::getenv("DSV41_T64_DENSE");
    return (!e || !*e) ? true : (std::atoi(e) != 0);
  }();
  return v;
}

inline bool is_woa8_k4(int k4) {
  return k4 == 12 || k4 == 16 || k4 == 20;
}

struct __attribute__((packed)) Rht128Consts {
  int32_t x_stride;
  int32_t out_stride;
};

struct __attribute__((packed)) Woa8Rht128Consts {
  int32_t N_g;
  int32_t x_stride;
  int32_t out_stride;
  int32_t out_g_stride;
  int32_t su_g_stride;
};

struct __attribute__((packed)) Woa8Rht128Iu8Consts {
  int32_t N_g;
  int32_t x_stride;
  int32_t out_stride;
  int32_t out_g_stride;
  int32_t su_g_stride;
  int32_t meta_g_stride;
};

struct __attribute__((packed)) Woa8Rht128InvRopeConsts {
  int32_t N_g;
  int32_t x_stride;
  int32_t out_stride;
  int32_t out_g_stride;
  int32_t su_g_stride;
  int32_t meta_g_stride;
  int32_t start_pos;
};

struct __attribute__((packed)) Woa8GemvSkMtConsts {
  int32_t N;
  int32_t M;
  int32_t SK;
  int32_t p_per_split;
  int32_t cnt_t;
  int32_t qw_g_stride;
  int32_t x_row_stride;
};

struct __attribute__((packed)) Woa8SkFinalizeConsts {
  int32_t M;
  int32_t SK;
  int32_t cnt_t;
  int32_t out_stride;
  int32_t sc_g_stride;
  int32_t sv_g_stride;
};

struct __attribute__((packed)) Woa8QrawWmmaConsts {
  int32_t T;
  int32_t M;
  int32_t N;
  int32_t x_row_stride;
  int32_t out_stride;
  int32_t qw_g_stride;
  int32_t sc_g_stride;
  int32_t sv_g_stride;
};

struct __attribute__((packed)) MoeGemvSkConsts {
  int32_t M;
  int32_t N;
  int32_t top_k;
  int32_t SK;
  int32_t p_per_split;
  int32_t x_per_slot;
};

struct __attribute__((packed)) MoeSkFinalizeConsts {
  int32_t M;
  int32_t SK;
};

struct __attribute__((packed)) Copy2dConsts {
  int32_t src_stride;
  int32_t dst_stride;
};

struct __attribute__((packed)) GatherRowsConsts {
  int32_t width;
};

struct __attribute__((packed)) SwigluSplitConsts {
  int32_t N2;
  uint32_t limit_bits;
};

struct __attribute__((packed)) ScatterAddConsts {
  int32_t M;
  uint32_t route_scale_bits;
};

struct __attribute__((packed)) GemvConsts {
  int32_t N;
  int32_t out_stride;
  int32_t out_bf16;
};

struct __attribute__((packed)) GemvSkConsts {
  int32_t N;
  int32_t M;
  int32_t SK;
  int32_t p_per_split;
};

struct __attribute__((packed)) GemvSkMtConsts {
  int32_t N;
  int32_t M;
  int32_t SK;
  int32_t p_per_split;
  int32_t cnt_t;
};

struct __attribute__((packed)) SkFinalizeConsts {
  int32_t M;
  int32_t SK;
  int32_t out_stride;
  int32_t out_bf16;
};

struct __attribute__((packed)) DequantConsts {
  int32_t N;
};

struct __attribute__((packed)) QrawWmmaConsts {
  int32_t T;
  int32_t M;
  int32_t N;
  int32_t out_stride;
  int32_t out_bf16;
};

struct __attribute__((packed)) MoePlanConsts {
  int32_t T_dim;
  int32_t topk;
  int32_t E_dim;
  int32_t chunk_shift;
};

struct __attribute__((packed)) MoeDedupConsts {
  int32_t M;
  int32_t N;
  int32_t x_per_slot;
};

constexpr size_t kPlanBufElems = 131072u;
constexpr size_t kPlanNumGrpElems = 16u + 131072u;
constexpr int kPlanMaxE = 512;
constexpr size_t kPlanMaxSlots = 98304u;  // 16384 * top_k=6 single-pass MoE
constexpr size_t kIu8MetaElems = 131072u;  // 512 KiB per buffer (covers 8*16384 woa8 and 98304 MoE slots)

struct __attribute__((packed)) WmmaConsts {
  int32_t M;
  int32_t N;
  int32_t K;
};

struct __attribute__((packed)) MoeGemvConsts {
  int32_t M;
  int32_t N;
  int32_t top_k;
  int32_t x_per_slot;
};

struct __attribute__((packed)) MoeDedupSkConsts {
  int32_t M;
  int32_t N;
  int32_t SK;
  int32_t p_per_split;
  int32_t x_per_slot;
};

struct __attribute__((packed)) MoeGemvPairsConsts {
  int32_t M;
  int32_t N;
  int32_t x_per_slot;
};

struct __attribute__((packed)) MoeSwigluConsts {
  int32_t N2;
  int32_t top_k;
  uint32_t limit_bits;
};

struct __attribute__((packed)) MoeSwigluPairsConsts {
  int32_t N2;
  uint32_t limit_bits;
};

struct __attribute__((packed)) MoeRhtPerExpConsts {
  int32_t N;
  int32_t top_k;
};

struct __attribute__((packed)) MoeCombineConsts {
  int32_t M;
  int32_t top_k;
  uint32_t route_scale_bits;
};

constexpr int kAllK4[10] = {4, 5, 6, 7, 8, 10, 12, 14, 16, 20};

constexpr const char* kSymWmmaBf16 = "k_bf16_wmma_gemm_bf16";
constexpr const char* kSymWmmaF32 = "k_bf16_wmma_gemm_f32";
constexpr const char* kSymWmma128Bf16 = "k_bf16_wmma_gemm_128_bf16";
constexpr const char* kSymWmma128F32 = "k_bf16_wmma_gemm_128_f32";

// Reusable UMA buffer budgets (total extra UMA = 107 MiB = 0.104 GiB).
constexpr size_t kSlabBytes = 64u * 1024u * 1024u;
constexpr size_t kMallTargetSlabBytes = 24u * 1024u * 1024u;
constexpr size_t kXgathBytes = 8u * 1024u * 1024u;
constexpr size_t kGateBytes = 10u * 1024u * 1024u;
constexpr size_t kMidBytes = 4u * 1024u * 1024u;
constexpr size_t kYWorkBytes = 16u * 1024u * 1024u;
constexpr size_t kMetaBytes = 1u * 1024u * 1024u;
constexpr size_t kYTotalBytes = kYWorkBytes + kMetaBytes;
constexpr size_t kSkPartialBytes = 24u * 1024u * 1024u;
constexpr size_t kMoeSkPartialBytes = 8u * 1024u * 1024u;

constexpr int kMoeWmmaThresh = 8;
constexpr int kMoeMaxChunkM = 512;

inline int choose_split_k(int M, int N, int T, size_t partial_bytes) {
  if (T <= 0 || T > 8 || M <= 0 || N <= 0) return 1;
  const int m_blocks = M / 128;
  const int base_wgs = m_blocks * T;
  const int total_pairs = N / 32;
  if (base_wgs >= 128 || total_pairs <= 1) return 1;

  int sk = 1;
  if (base_wgs <= 4) {
    sk = 16;
  } else if (base_wgs <= 20) {
    sk = 8;
  } else {
    sk = 4;
  }
  while (sk > 1) {
    const size_t need = size_t(sk) * size_t(T) * size_t(M) * 4u;
    if (sk <= total_pairs && need <= partial_bytes) return sk;
    sk /= 2;
  }
  return 1;
}

inline int choose_split_k_mT(int M, int N, int tc, size_t partial_bytes) {
  if (tc <= 0 || tc > 8 || M <= 0 || N <= 0) return 0;
  const int m_blocks = M / 128;
  const int total_pairs = N / 32;
  if (m_blocks <= 0 || total_pairs <= 0) return 0;
  const size_t base_need = size_t(tc) * size_t(M) * 4u;
  if (base_need > partial_bytes) return 0;

  int sk = 1;
  if (tc == 1) {
    if (m_blocks <= 6) {
      sk = 16;  // wkv M=512 (64 WGs -> 0.57 ms/40L)
    } else if (m_blocks <= 12) {
      sk = 8;   // wq_a M=1280 (80 WGs -> 0.98 ms/40L)
    } else if (m_blocks <= 20) {
      sk = 4;   // sh_w1/w3 M=2304 (72 WGs -> 1.60 ms/40L)
    } else {
      sk = 1;   // wo_b/sh_w2/wq_b/lm_head (M>=5120 -> direct sk=1, 200-218 GB/s, zero finalize)
    }
  } else if (m_blocks <= 12) {
    sk = 16;  // wq_a M=1280 (m_blocks=10 -> 160 WGs)
  } else if (m_blocks <= 20) {
    sk = 8;   // sh_w1/w3 M=2304 (m_blocks=18 -> 144 WGs)
  } else if (m_blocks <= 48) {
    sk = 4;   // wo_b/sh_w2 M=5120 (m_blocks=40 -> 160 WGs)
  } else if (m_blocks <= 96) {
    sk = 2;
  } else {
    sk = 1;   // wq_b M=32768 (m_blocks=256 -> 256 WGs)
  }
  while (sk > 1) {
    const size_t need = size_t(sk) * base_need;
    if (sk <= total_pairs && need <= partial_bytes) return sk;
    sk /= 2;
  }
  return 1;
}

inline int choose_split_k_woa8(int M_g, int N_g, int tc, size_t partial_bytes) {
  if (tc <= 0 || tc > 8 || M_g <= 0 || N_g <= 0) return 0;
  const int m_blocks = M_g / 128;
  const int total_pairs = N_g / 32;
  if (m_blocks <= 0 || total_pairs <= 0) return 0;
  const size_t base_need = size_t(8) * size_t(tc) * size_t(M_g) * 4u;
  if (base_need > partial_bytes) return 0;
  const int base_wgs = m_blocks * 8;
  int sk = (base_wgs <= 64) ? 4 : (base_wgs <= 128) ? 2 : 1;
  while (sk > 1) {
    const size_t need = size_t(sk) * base_need;
    if (sk <= total_pairs && need <= partial_bytes) return sk;
    sk /= 2;
  }
  return 1;
}

inline int choose_moe_split_k(int M, int N, int top_k, size_t partial_bytes) {
  static int env_sk = []() {
    const char* e1 = std::getenv("DSV41_MOE_T1_SK");
    if (e1 && *e1) return std::atoi(e1);
    const char* e = std::getenv("DSV41_MOE_SK");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  if (M <= 0 || N <= 0 || top_k <= 0) return 0;
  const int total_pairs = N / 32;
  if (total_pairs <= 0) return 0;
  const size_t base_need = size_t(top_k) * size_t(M) * 4u;
  if (base_need > partial_bytes) return 0;
  int sk = (env_sk == 1 || env_sk == 2 || env_sk == 4) ? env_sk : 2;
  while (sk > 1) {
    const size_t need = size_t(sk) * base_need;
    if (sk <= total_pairs && need <= partial_bytes) return sk;
    sk /= 2;
  }
  return 1;
}

inline void dispatch_bf16_wmma(const htr::HrxContext& ctx,
                               const htr::HrxModule& mod_ops,
                               const htr::HrxBuffer& out, size_t out_off,
                               const htr::HrxBuffer& a_bf16, size_t a_off,
                               const htr::HrxBuffer& b_bf16, size_t b_off,
                               int M, int N, int K, bool out_bf16) {
  hrx_buffer_ref_t refs[3] = {
      out.ref(out_off),
      a_bf16.ref(a_off),
      b_bf16.ref(b_off),
  };
  WmmaConsts c{M, N, K};
  if (M >= 128 && (N % 128) == 0 && (K % 64) == 0) {
    ctx.dispatch(mod_ops, out_bf16 ? kSymWmma128Bf16 : kSymWmma128F32,
                 static_cast<uint32_t>(N / 128),
                 static_cast<uint32_t>((M + 127) / 128),
                 1u, refs, 3, &c, sizeof(c), 256u, 1u, 1u);
  } else if ((N % 32) == 0 && (K % 64) == 0) {
    ctx.dispatch(mod_ops, out_bf16 ? kSymWmmaBf16 : kSymWmmaF32,
                 static_cast<uint32_t>(N / 32),
                 static_cast<uint32_t>((M + 63) / 64),
                 1u, refs, 3, &c, sizeof(c), 256u, 1u, 1u);
  } else {
    throw std::runtime_error("dispatch_bf16_wmma: unsupported shape M=" + std::to_string(M) +
                             " N=" + std::to_string(N) + " K=" + std::to_string(K));
  }
}

}  // namespace

void HtrW11Kernels::init(const htr::HrxContext& ctx,
                         const std::string& kernel_dir) {
  std::string base = kernel_dir;
  if (!base.empty() && base.back() != '/') base.push_back('/');

  mod_rht_ = ctx.load_hsaco(base + "htr_w11_rht128.hsaco");
  mod_dense_ = ctx.load_hsaco(base + "htr_w11_dense.hsaco");
  mod_moe_ = ctx.load_hsaco(base + "htr_w11_moe.hsaco");
  has_b1_w1_epi_ = false;
  try {
    mod_b1_ring4_ = ctx.load_hsaco(kernel_dir + "/b1_ring4_stream.hsaco");
    (void)mod_b1_ring4_.get_export("htr_w11_soa_gemv_k16_w1_epi_s");
    (void)mod_b1_ring4_.get_export("htr_w11_soa_gemv_k20_w1_epi_s");
    has_b1_w1_epi_ = true;
  } catch (...) {
    has_b1_w1_epi_ = false;
  }
  has_plan_split_4tier_ = false;
  try {
    mod_plan_split4_ = ctx.load_hsaco(kernel_dir + "/plan_split_4tier.hsaco");
    (void)mod_plan_split4_.get_export("htr_w11_moe_plan_split_4tier");
    has_plan_split_4tier_ = true;
  } catch (...) { has_plan_split_4tier_ = false; }
  has_moe_m3_32x128_ = false;
  try {
    (void)mod_moe_.get_export("htr_w11_moe_m3_32x128_soa_iu8");
    has_moe_m3_32x128_ = true;
  } catch (...) { has_moe_m3_32x128_ = false; }
  has_b1_fusions_ = false;
  try {
    mod_b1_fusions_ = ctx.load_hsaco(kernel_dir + "/b1_fusions_w6.hsaco");
    (void)mod_b1_fusions_.get_export("htr_w11_b1_wqa_wkv_soa_k20");
    (void)mod_b1_fusions_.get_export("htr_w11_b1_sh_w1w3_swiglu_rht128_k20");
    has_b1_fusions_ = true;
  } catch (...) { has_b1_fusions_ = false; }
  if (has_plan_split_4tier_ && !t4_grp_e_) {
    t4_grp_e_   = ctx.alloc_buffer(4u * kPlanBufElems * 4u, false, false);
    t4_grp_off_ = ctx.alloc_buffer(4u * kPlanBufElems * 4u, false, false);
    t4_grp_cnt_ = ctx.alloc_buffer(4u * kPlanBufElems * 4u, false, false);
    t4_num_grp_ = ctx.alloc_buffer(16u * 4u, false, false);
  }
  mod_moe_f16_ = ctx.load_hsaco(kernel_dir + "/htr_w11_moe_f16.hsaco");
  mod_moe_few_ = ctx.load_hsaco(kernel_dir + "/htr_w11_moe_few.hsaco");
  has_moe_k3p_ = false;
  has_moe_k3p_f16_ = false;
  try {
    mod_moe_k3p_ = ctx.load_hsaco(base + "htr_w11_moe_k3p.hsaco");
    (void)mod_moe_k3p_.get_export("k3p_soa_moe_gemv_k12");
    (void)mod_moe_k3p_.get_export("k3p_soa_moe_gemv_k16");
    (void)mod_moe_k3p_.get_export("k3p_soa_moe_dedup_k12");
    (void)mod_moe_k3p_.get_export("k3p_soa_moe_dedup_k16");
    has_moe_k3p_ = true;
  } catch (...) {
    has_moe_k3p_ = false;
  }
  has_moe_k3p_d8_ = false;
  try {
    mod_moe_k3p_d8_ = ctx.load_hsaco(base + "htr_w11_moe_k3p_d8.hsaco");
    (void)mod_moe_k3p_d8_.get_export("k3p_soa_moe_dedup8_k12");
    (void)mod_moe_k3p_d8_.get_export("k3p_soa_moe_dedup8_k16");
    has_moe_k3p_d8_ = true;
    try {
      (void)mod_moe_k3p_d8_.get_export("k3p_soa_moe_dedup8_bf16_k12");
      (void)mod_moe_k3p_d8_.get_export("k3p_soa_moe_dedup8_bf16_k16");
      has_moe_k3p_d8_bf16_ = true;
    } catch (...) {
      has_moe_k3p_d8_bf16_ = false;
    }
  } catch (...) {
    has_moe_k3p_d8_ = false;
  }
  try {
    mod_moe_k3p_f16_ = ctx.load_hsaco(base + "htr_w11_moe_k3p_f16.hsaco");
    (void)mod_moe_k3p_f16_.get_export("k3p_moe_f16_fused64_k12");
    (void)mod_moe_k3p_f16_.get_export("k3p_moe_f16_fused256_k12");
    (void)mod_moe_k3p_f16_.get_export("k3p_moe_f16_s64_k12");
    (void)mod_moe_k3p_f16_.get_export("k3p_moe_f16_g256_k12");
    (void)mod_moe_k3p_f16_.get_export("k3p_moe_f16_s64_k16");
    (void)mod_moe_k3p_f16_.get_export("k3p_moe_f16_g256_k16");
    has_moe_k3p_f16_ = true;
  } catch (...) {
    has_moe_k3p_f16_ = false;
  }
  mod_dense_f16_ = ctx.load_hsaco(kernel_dir + "/htr_w11_dense_f16.hsaco");
  for (const char* s : {"fused64", "fused256", "s64", "g256"})
    (void)mod_moe_f16_.get_export(std::string("htr_w11_moe_f16_") + s + "_soa_kswitch");
  has_t64_soa_ = false;
  has_t64_soa_k16_ = false;
  has_t64_soa_k16_sk_ = false;
  has_t64_soa_k20_sk_ = false;
  try {
    mod_t64_soa_ = ctx.load_hsaco(kernel_dir + "/t64_soa.hsaco");
    try { (void)mod_t64_soa_.get_export("htr_w11_qraw_wmma_t64_iu8_soa_k20"); has_t64_soa_ = true; } catch (...) {}
    try { (void)mod_t64_soa_.get_export("htr_w11_qraw_wmma_t64_iu8_soa_k16"); has_t64_soa_k16_ = true; } catch (...) {}
    try { (void)mod_t64_soa_.get_export("htr_w11_qraw_wmma_t64_iu8_soa_k16_sk"); has_t64_soa_k16_sk_ = true; } catch (...) {}
    try { (void)mod_t64_soa_.get_export("htr_w11_qraw_wmma_t64_iu8_soa_k20_sk"); has_t64_soa_k20_sk_ = true; } catch (...) {}
  } catch (...) {
    mod_t64_soa_.reset();
  }
  has_gumbel_argmax_ = false;
  try {
    mod_gumbel_ = ctx.load_hsaco(base + "htr_w11_gumbel_argmax.hsaco");
    (void)mod_gumbel_.get_export("htr_w11_gumbel_argmax_batch_f32");
    has_gumbel_argmax_ = true;
  } catch (...) {
    mod_gumbel_.reset();
    has_gumbel_argmax_ = false;
  }

  (void)mod_rht_.get_export("htr_w11_rht128_bf16_to_f16");
  (void)mod_rht_.get_export("htr_w11_rht128_bf16_to_bf16");
  (void)mod_rht_.get_export("htr_w11_sv_scale_out");
  (void)mod_rht_.get_export("htr_w11_copy_2d_bf16");
  (void)mod_rht_.get_export("htr_w11_copy_2d_f32");
  (void)mod_rht_.get_export("htr_w11_gather_rows_bf16");
  (void)mod_rht_.get_export("htr_w11_swiglu_split_bf16");
  (void)mod_rht_.get_export("htr_w11_scatter_add_f32");

  for (int k4 : kAllK4) {
    (void)mod_dense_.get_export(gemv_name(k4));
    (void)mod_dense_.get_export(gemv_sk_name(k4));
    (void)mod_dense_.get_export(gemv_sk_mT_name(k4));
    (void)mod_dense_.get_export(dequant_name(k4));
  }
  (void)mod_dense_.get_export("htr_w11_sk_finalize");
  try {
    (void)mod_dense_.get_export("htr_w11_soa_gemv_k20_w4_nt");
    (void)mod_dense_.get_export("htr_w11_soa_gemv_k20_w4_m4");
    has_soa_k20_ = true;
  } catch (...) {
    has_soa_k20_ = false;
  }
  try {
    (void)mod_dense_.get_export("htr_w11_soa_gemv_k20_m16");
    has_soa_k20_m16_ = true;
  } catch (...) {
    has_soa_k20_m16_ = false;
  }
  try {
    (void)mod_dense_.get_export("htr_w11_qraw_wmma_t128_iu8_soa_k20");
    (void)mod_dense_.get_export("htr_w11_qraw_wmma_t256_iu8_soa_k20");
    has_soa_k20_pf_ = true;
  } catch (...) {
    has_soa_k20_pf_ = false;
  }
  try { (void)mod_dense_.get_export("htr_w11_qraw_wmma_t16_soa_k20"); has_soa_k20_t16_ = true; } catch (...) { has_soa_k20_t16_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_soa_gemv_k16_w4_nt"); (void)mod_dense_.get_export("htr_w11_soa_gemv_k16_w4_m4"); has_soa_k16_ = true; } catch (...) { has_soa_k16_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_soa_gemv_k16_m16"); has_soa_k16_m16_ = true; } catch (...) { has_soa_k16_m16_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_qraw_wmma_t128_iu8_soa_k16"); (void)mod_dense_.get_export("htr_w11_qraw_wmma_t256_iu8_soa_k16"); has_soa_k16_pf_ = true; } catch (...) { has_soa_k16_pf_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_qraw_wmma_t16_soa_k12"); has_soa_k12_t16_ = true; } catch (...) { has_soa_k12_t16_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_qraw_wmma_t16_soa_k16"); has_soa_k16_t16_ = true; } catch (...) { has_soa_k16_t16_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_qraw_wmma_t16_soa_k12_ks4"); has_soa_k12_t16_ks4_ = true; } catch (...) { has_soa_k12_t16_ks4_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_qraw_wmma_t16_soa_k16_ks2"); has_soa_k16_t16_ks2_ = true; } catch (...) { has_soa_k16_t16_ks2_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_qraw_wmma_t16_soa_k16_ks4"); has_soa_k16_t16_ks4_ = true; } catch (...) { has_soa_k16_t16_ks4_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_qraw_wmma_t16_soa_k20_ks4"); has_soa_k20_t16_ks4_ = true; } catch (...) { has_soa_k20_t16_ks4_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_dual_qraw_wmma_t16_soa_k16"); has_dual_soa_k16_t16_ = true; } catch (...) { has_dual_soa_k16_t16_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_dual_qraw_wmma_t16_soa_k16_ks4"); has_dual_soa_k16_t16_ks4_ = true; } catch (...) { has_dual_soa_k16_t16_ks4_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_dual_qraw_wmma_t16_soa_k20_ks4"); has_dual_soa_k20_t16_ks4_ = true; } catch (...) { has_dual_soa_k20_t16_ks4_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_woa8_qraw_wmma_t16_soa_k12"); has_woa8_soa_k12_t16_ = true; } catch (...) { has_woa8_soa_k12_t16_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_woa8_qraw_wmma_t16_soa_k16"); has_woa8_soa_t16_ = true; } catch (...) { has_woa8_soa_t16_ = false; }
  try { (void)mod_dense_.get_export("htr_w11_woa8_qraw_wmma_t128_iu8_soa_k16"); (void)mod_dense_.get_export("htr_w11_woa8_qraw_wmma_t256_iu8_soa_k16"); has_woa8_soa_pf_ = true; } catch (...) { has_woa8_soa_pf_ = false; }

  (void)mod_moe_.get_export("htr_w11_moe_gemv");
  (void)mod_moe_.get_export("htr_w11_moe_swiglu_rht128_f16");
  (void)mod_moe_.get_export("htr_w11_moe_rht128_per_expert_f16");
  (void)mod_moe_.get_export("htr_w11_moe_combine_acc_f32");
  (void)mod_moe_.get_export("htr_w11_moe_gemv_pairs");
  (void)mod_moe_.get_export("htr_w11_moe_swiglu_rht128_pairs_f16");
  (void)mod_moe_.get_export("htr_w11_moe_combine_sparse_acc_f32");

  if (!sk_partial_f32_) {
    sk_partial_f32_ = ctx.alloc_buffer(kSkPartialBytes, false, false);
  }

  for (int k4 : kAllK4) {
    (void)mod_dense_.get_export(qraw_wmma_name(k4));
  }
  for (int k4 : {16, 20}) {
    (void)mod_dense_.get_export(qraw_wmma_t16_name(k4));
    (void)mod_dense_.get_export(qraw_wmma_t128_name(k4));
  }
  fused_wmma_ready_ = true;

  (void)mod_moe_.get_export("htr_w11_moe_plan_gpu");
  (void)mod_moe_.get_export("htr_w11_moe_dedup_kswitch");
  (void)mod_moe_.get_export("htr_w11_moe_dedup_sk_kswitch");
  (void)mod_moe_.get_export("htr_w11_moe_qraw_wmma_kswitch");
  (void)mod_moe_.get_export("htr_w11_moe_qraw_wmma_c64_kswitch");
  if (!plan_grp_e_)     plan_grp_e_     = ctx.alloc_buffer(kPlanBufElems * 4u, false, false);
  if (!plan_grp_off_)   plan_grp_off_   = ctx.alloc_buffer(kPlanBufElems * 4u, false, false);
  if (!plan_grp_cnt_)   plan_grp_cnt_   = ctx.alloc_buffer(kPlanBufElems * 4u, false, false);
  if (!plan_sorted_sl_) plan_sorted_sl_ = ctx.alloc_buffer(kPlanBufElems * 4u, false, false);
  if (!plan_sorted_tk_) plan_sorted_tk_ = ctx.alloc_buffer(kPlanBufElems * 4u, false, false);
  if (!plan_num_grp_)   plan_num_grp_   = ctx.alloc_buffer(kPlanNumGrpElems * 4u, false, false);
  if (!b1_plan_off_) {
    b1_plan_off_ = ctx.alloc_buffer(64u, true, false);
    b1_plan_cnt_ = ctx.alloc_buffer(64u, true, false);
    b1_plan_tk0_ = ctx.alloc_buffer(64u, true, false);
    b1_plan_ng6_ = ctx.alloc_buffer(16u, true, false);
    auto* po = static_cast<int32_t*>(b1_plan_off_.host_ptr());
    auto* pc = static_cast<int32_t*>(b1_plan_cnt_.host_ptr());
    auto* pt = static_cast<int32_t*>(b1_plan_tk0_.host_ptr());
    for (int i = 0; i < 16; ++i) { po[i] = i; pc[i] = 1; pt[i] = 0; }
    static_cast<int32_t*>(b1_plan_ng6_.host_ptr())[0] = 6;
  }
  moe_dedup_ready_ = true;

  (void)mod_rht_.get_export("htr_w11_woa8_rht128_bf16_to_f16");
  (void)mod_dense_.get_export("htr_w11_woa8_gemv_k16");
  (void)mod_dense_.get_export("htr_w11_woa8_gemv_sk_k16");
  for (int k4 : {12, 16, 20}) {
    (void)mod_dense_.get_export(woa8_gemv_sk_mT_name(k4));
    (void)mod_dense_.get_export(woa8_qraw_wmma_name(k4));
    (void)mod_dense_.get_export(woa8_qraw_wmma_t128_name(k4));
  }
  (void)mod_dense_.get_export("htr_w11_woa8_sk_finalize");
  woa8_ready_ = true;

  (void)mod_moe_.get_export("htr_w11_moe_gemv_sk");
  (void)mod_moe_.get_export("htr_w11_moe_sk_finalize");
  if (!moe_sk_partial_) {
    moe_sk_partial_ = ctx.alloc_buffer(kMoeSkPartialBytes, false, false);
  }
  moe_sk_ready_ = true;
  try {
    (void)mod_moe_.get_export("htr_w11_soa_moe_gemv_kswitch");
    has_soa_moe_ = true;
  } catch (...) {
    has_soa_moe_ = false;
  }
  try {
    (void)mod_moe_.get_export("htr_w11_soa_moe_dedup_kswitch");
    has_soa_moe_dedup_ = true;
  } catch (...) {
    has_soa_moe_dedup_ = false;
  }
  try {
    (void)mod_moe_.get_export("htr_w11_moe_qraw_wmma_iu8_soa_kswitch");
    (void)mod_moe_.get_export("htr_w11_moe_qraw_wmma_iu8_c128_soa_kswitch");
    (void)mod_moe_.get_export("htr_w11_moe_qraw_wmma_iu8_c256_soa_kswitch");
    has_soa_moe_pf_ = true;
  } catch (...) {
    has_soa_moe_pf_ = false;
  }

  (void)mod_rht_.get_export("htr_w11_rht128_bf16_to_i8");
  (void)mod_rht_.get_export("htr_w11_woa8_rht128_bf16_to_i8");
  (void)mod_rht_.get_export("htr_w11_woa8_inv_rope_rht128_bf16_to_i8"); has_woa8_inv_rope_ = true;
  try {
    (void)mod_rht_.get_export("htr_w11_rht128_multi_su_2_bf16_to_f16");
    (void)mod_rht_.get_export("htr_w11_rht128_multi_su_3_bf16_to_f16");
    has_multi_su_f16_ = true;
    try {
      (void)mod_rht_.get_export("htr_w11_swiglu_rht128_f16");
      has_swiglu_rht128_f16_ = true;
    } catch (...) {
      has_swiglu_rht128_f16_ = false;
    }
  } catch (...) { has_multi_su_f16_ = false; }
  (void)mod_dense_.get_export("htr_w11_qraw_wmma_t128_iu8_k16");
  (void)mod_dense_.get_export("htr_w11_qraw_wmma_t128_iu8_k20");
  (void)mod_dense_.get_export("htr_w11_qraw_wmma_t256_iu8_k16");
  (void)mod_dense_.get_export("htr_w11_qraw_wmma_t256_iu8_k20");
  (void)mod_dense_.get_export("htr_w11_woa8_qraw_wmma_t128_iu8_k16");
  (void)mod_dense_.get_export("htr_w11_woa8_qraw_wmma_t256_iu8_k16");
  (void)mod_moe_.get_export("htr_w11_moe_swiglu_rht128_i8");
  (void)mod_moe_.get_export("htr_w11_moe_qraw_wmma_iu8_kswitch");
  (void)mod_moe_.get_export("htr_w11_moe_qraw_wmma_iu8_c128_kswitch");
  (void)mod_moe_.get_export("htr_w11_moe_qraw_wmma_iu8_c256_kswitch");
  (void)mod_moe_.get_export("htr_w11_moe_combine_acc_bf16_to_f32");
  (void)mod_moe_.get_export("htr_w11_moe_combine_set_bf16_to_f32");
  if (!iu8_ascale_) iu8_ascale_ = ctx.alloc_buffer(kIu8MetaElems * 4u, false, false);
  if (!iu8_abias_)  iu8_abias_  = ctx.alloc_buffer(kIu8MetaElems * 4u, false, false);
  iu8_ready_ = true;

  ready_ = true;
}

void HtrW11Kernels::enable_wmma_prefill(const htr::HrxContext& ctx,
                                        const std::string& ops_hsaco_path) {
  if (!ready_) {
    throw std::runtime_error("HtrW11Kernels::enable_wmma_prefill: call init() first");
  }
  mod_ops_ = ctx.load_hsaco(ops_hsaco_path);
  (void)mod_ops_.get_export(kSymWmmaBf16);
  (void)mod_ops_.get_export(kSymWmmaF32);
  (void)mod_ops_.get_export(kSymWmma128Bf16);
  (void)mod_ops_.get_export(kSymWmma128F32);

  // Skip 103 MiB of legacy BF16 WMMA fallback slabs when IU8 path is active (unless DSV41_ENABLE_LEGACY_WMMA=1).
  static const bool want_legacy_wmma = []() {
    const char* e = std::getenv("DSV41_ENABLE_LEGACY_WMMA");
    return e && *e && std::atoi(e) != 0;
  }();
  if (!iu8_ready_ || want_legacy_wmma) {
    if (!wmma_slab_bf16_) wmma_slab_bf16_ = ctx.alloc_buffer(kSlabBytes, false, false);
    if (!wmma_xgath_bf16_) wmma_xgath_bf16_ = ctx.alloc_buffer(kXgathBytes, false, false);
    if (!wmma_gate_f32_) wmma_gate_f32_ = ctx.alloc_buffer(kGateBytes, false, false);
    if (!wmma_mid_bf16_) wmma_mid_bf16_ = ctx.alloc_buffer(kMidBytes, false, false);
    if (!wmma_y_f32_) wmma_y_f32_ = ctx.alloc_buffer(kYTotalBytes, true, false);
  }
  if (!sk_partial_f32_) sk_partial_f32_ = ctx.alloc_buffer(kSkPartialBytes, false, false);
  partial_spare_ = ctx.alloc_buffer(size_t(4) << 20, false, false);
  wmma_ready_ = true;
}

void HtrW11Kernels::rht128_bf16(const htr::HrxContext& ctx,
                                const htr::HrxBuffer& out, size_t out_off,
                                const htr::HrxBuffer& x_bf16, size_t x_off,
                                const htr::HrxBuffer& su, size_t su_byte_off,
                                int T, int N, bool out_f16) const {
  if (!ready_) throw std::runtime_error("HtrW11Kernels::rht128_bf16: not initialized");
  if (T <= 0) return;
  if (N <= 0 || (N % 128) != 0) {
    throw std::runtime_error("HtrW11Kernels::rht128_bf16: N must be a positive multiple of 128");
  }
  const std::string kname = out_f16 ? "htr_w11_rht128_bf16_to_f16"
                                    : "htr_w11_rht128_bf16_to_bf16";
  hrx_buffer_ref_t refs[3] = {
      x_bf16.ref(x_off),
      su.ref(su_byte_off),
      out.ref(out_off),
  };
  Rht128Consts c{N, N};
  ctx.dispatch(mod_rht_, kname,
               static_cast<uint32_t>(((N / 128) + 7) / 8),
               static_cast<uint32_t>(T),
               1u, refs, 3, &c, sizeof(c), 256u, 1u, 1u);
}

static int qraw_min_t_override() {
  static int v = []() {
    const char* e = std::getenv("DSV41_QRAW_MIN_T");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  return v;
}

static int moe_wmma_min_t_override() {
  static int v = []() {
    const char* e = std::getenv("DSV41_MOE_WMMA_MIN_T");
    return (e && *e) ? std::atoi(e) : 32;
  }();
  return v;
}

static int woa8_wmma_min_t_override() {
  static int v = []() {
    const char* e = std::getenv("DSV41_WOA8_WMMA_MIN_T");
    return (e && *e) ? std::atoi(e) : 9;
  }();
  return v;
}

static int moe_max_grp_override() {
  static int v = []() {
    const char* e = std::getenv("DSV41_MOE_MAX_GRP");
    if (!e || !*e) return 64;
    int val = std::atoi(e);
    return (val == 32 || val == 64) ? val : 64;
  }();
  return v;
}

static bool no_qraw_t16_override() {
  static bool v = []() {
    const char* e = std::getenv("DSV41_NO_QRAW_T16");
    return (e && *e && std::atoi(e) != 0);
  }();
  return v;
}

static bool no_qraw_t128_override() {
  static bool v = []() {
    const char* e = std::getenv("DSV41_NO_QRAW_T128");
    return (e && *e && std::atoi(e) != 0);
  }();
  return v;
}

static int moe_dedup_sk_override() {
  static int v = []() {
    const char* e = std::getenv("DSV41_MOE_DEDUP_SK");
    if (!e || !*e) return 1;
    int val = std::atoi(e);
    return (val == 1 || val == 2) ? val : 1;
  }();
  return v;
}

static bool no_qraw_t16_small_override() {
  static bool v = []() {
    const char* e = std::getenv("DSV41_NO_QRAW_T16_SMALL");
    return (e && *e && std::atoi(e) != 0);
  }();
  return v;
}

// Prefill runs in FP16. DSV41_IU8_WMMA=1 selects the INT8 kernels; DSV41_IU8_MOE and DSV41_IU8_DENSE set one part.
static bool iu8_enabled(const char* part) {
  const char* e = std::getenv(part);
  if (!e || !*e) e = std::getenv("DSV41_IU8_WMMA");
  return e && *e && std::atoi(e) != 0;
}
static bool iu8_dense_enabled() { return iu8_enabled("DSV41_IU8_DENSE"); }
static bool iu8_moe_enabled() { return iu8_enabled("DSV41_IU8_MOE"); }

static bool force_sk1_override() {
  static bool v = []() {
    const char* e = std::getenv("DSV41_FORCE_SK1");
    return (e && *e && std::atoi(e) != 0);
  }();
  return v;
}

// Fewest prompt tokens for the FP16 256-token kernels; shorter chunks use the 16-token ones.
// Up to 48 tokens belong to decoding and draft checks, which have their own kernels.
static int f16_dense_min_t() {
  static const int v = []() {
    const char* e = std::getenv("DSV41_F16_DENSE_MIN_T");
    return (e && *e) ? std::max(1, std::atoi(e)) : 49;
  }();
  return v;
}

// Tokens per workgroup. Dispatches run one after another, so a matrix must split into enough workgroups to fill the GPU:
// the largest block that does decodes the weights least often. The result is the same for every block size.
static int f16_dense_block(int row_blocks, int T, bool soa) {
  const int want = soa ? 40 : 15;
  for (int b = 256; b > 32; b /= 2)
    if (row_blocks * ((T + b - 1) / b) >= want) return b;
  return 32;
}

// Even chunks of whole 512-token steps that fit max_t tokens of scratch.
static int f16_dense_chunk(int T, int max_t) {
  if (T <= max_t) return T;
  max_t = std::max(1, max_t & ~511);
  const int n = (T + max_t - 1) / max_t;
  return std::min(max_t, ((T + n - 1) / n + 511) & ~511);
}

bool HtrW11Kernels::dense_f16_blocks(const htr::HrxContext& ctx, const htr::HrxBuffer& y, size_t y_off,
                                   const htr::HrxBuffer& x_bf16, size_t x_off, const HtrW11Linear& w,
                                   const htr::HrxBuffer& scratch_x, int T, bool out_bf16, int x_stride) const {
  const bool have = w.k4 == 20 || (w.k4 == 16 && w.is_soa);
  if (iu8_dense_enabled() || force_f16_dense_ || (!prefill_kernels_ && T < f16_dense_min_t()) || !have || (w.M % 256) != 0) return false;
  const size_t row_x = size_t(w.N) * 2u, row_y = size_t(w.M) * (out_bf16 ? 2u : 4u);
  const int max_t = static_cast<int>(std::min<size_t>(scratch_x.size() / row_x, 16384));
  if (max_t < std::min(T, 512)) return false;
  const int chunk = f16_dense_chunk(T, max_t);
  const int blk = f16_dense_block(w.M / 256, std::min(T, chunk), w.is_soa);
  const std::string name = "htr_w11_f16_dense_t" + std::to_string(blk) + "_" + (w.is_soa ? "soa_" : "") + "k" +
                           std::to_string(w.k4) + (out_bf16 ? "" : "_f32");
  if (x_stride <= 0) x_stride = w.N;
  for (int t0 = 0; t0 < T; t0 += chunk) {
    const int tc = std::min(T - t0, chunk);
    hrx_buffer_ref_t rr[3] = {x_bf16.ref(x_off + size_t(t0) * size_t(x_stride) * 2u), w.su.ref(), scratch_x.ref()};
    Rht128Consts rc{x_stride, w.N};
    ctx.dispatch(mod_rht_, "htr_w11_rht128_bf16_to_f16", static_cast<uint32_t>((w.N / 128 + 7) / 8),
                 static_cast<uint32_t>(tc), 1u, rr, 3, &rc, sizeof(rc), 256u, 1u, 1u);
    hrx_buffer_ref_t r[5] = {w.qweight.ref(), scratch_x.ref(), w.scales.ref(), w.sv.ref(), y.ref(y_off + size_t(t0) * row_y)};
    struct __attribute__((packed)) { int32_t T, M, N, x_stride, out_stride; } c{tc, w.M, w.N, w.N, w.M};
    ctx.dispatch(mod_dense_f16_, name, static_cast<uint32_t>(w.M / 256 * 2), static_cast<uint32_t>((tc + 2 * blk - 1) / (2 * blk)), 1u,
                 r, 5, &c, sizeof(c), 512u, 1u, 1u);
  }
  return true;
}

bool HtrW11Kernels::can_dense_f16_prequant(const HtrW11Linear& w, int T) const {
  const bool have = w.k4 == 20 || (w.k4 == 16 && w.is_soa);
  return !iu8_dense_enabled() && !force_f16_dense_ && (prefill_kernels_ || T >= f16_dense_min_t()) &&
         have && (w.M % 256) == 0 && (w.N % 128) == 0;
}

bool HtrW11Kernels::dense_f16_blocks_prequant(const htr::HrxContext& ctx, const htr::HrxBuffer& y, size_t y_off,
                                              const htr::HrxBuffer& x_f16, size_t x_off, const HtrW11Linear& w,
                                              int T, bool out_bf16) const {
  if (!can_dense_f16_prequant(w, T)) return false;
  const size_t row_x = size_t(w.N) * 2u, row_y = size_t(w.M) * (out_bf16 ? 2u : 4u);
  const int blk = f16_dense_block(w.M / 256, T, w.is_soa);
  const std::string name = "htr_w11_f16_dense_t" + std::to_string(blk) + "_" + (w.is_soa ? "soa_" : "") + "k" +
                           std::to_string(w.k4) + (out_bf16 ? "" : "_f32");
  for (int t0 = 0; t0 < T; t0 += 16384) {
    const int tc = std::min(T - t0, 16384);
    hrx_buffer_ref_t r[5] = {w.qweight.ref(), x_f16.ref(x_off + size_t(t0) * row_x),
                             w.scales.ref(), w.sv.ref(), y.ref(y_off + size_t(t0) * row_y)};
    struct __attribute__((packed)) { int32_t T, M, N, x_stride, out_stride; } c{tc, w.M, w.N, w.N, w.M};
    ctx.dispatch(mod_dense_f16_, name, static_cast<uint32_t>(w.M / 256 * 2),
                 static_cast<uint32_t>((tc + 2 * blk - 1) / (2 * blk)), 1u,
                 r, 5, &c, sizeof(c), 512u, 1u, 1u);
  }
  return true;
}

bool HtrW11Kernels::woa8_f16_blocks(const htr::HrxContext& ctx, const htr::HrxBuffer& y_bf16, const htr::HrxBuffer& x_bf16,
                                  const HtrW11Woa8Packed& wp, const htr::HrxBuffer& scratch_x, int T,
                                  int x_stride, int y_stride, const htr::HrxBuffer* rope_cos,
                                  const htr::HrxBuffer* rope_sin, const std::vector<RopeSpan>& spans) const {
  if (iu8_dense_enabled() || force_f16_woa8_ || (!prefill_kernels_ && T < f16_dense_min_t()) || wp.k4 != 16 || !wp.is_soa || (wp.M_g % 256) != 0)
    return false;
  const int rot_stride = wp.N_g + 128;
  const int max_t = static_cast<int>(std::min<size_t>(scratch_x.size() / (size_t(8) * size_t(rot_stride) * 2u), 16384));
  if (max_t < std::min(T, 512)) return false;
  const int chunk = f16_dense_chunk(T, max_t);
  for (int t0 = 0; t0 < T; t0 += chunk) {
    const int tc = std::min(T - t0, chunk);
    for (const RopeSpan& s : rope_cos ? spans : std::vector<RopeSpan>{{0, T, 0}}) {
      const int a = std::max(t0, s.t0), n = std::min(t0 + tc, s.t0 + s.len) - a;
      if (n <= 0) continue;
      hrx_buffer_ref_t rr[5] = {x_bf16.ref(size_t(a) * size_t(x_stride) * 2u), wp.su.ref(), scratch_x.ref(size_t(a - t0) * size_t(rot_stride) * 2u)};
      struct __attribute__((packed)) { Woa8Rht128Consts c; int32_t start_pos; } rc{
          {wp.N_g, x_stride, rot_stride, tc * rot_stride, static_cast<int32_t>(wp.group_su_bytes)}, s.pos0 + a - s.t0};
      if (rope_cos) { rr[3] = rope_cos->ref(); rr[4] = rope_sin->ref(); }
      ctx.dispatch(rope_cos ? mod_dense_f16_ : mod_rht_,
                   rope_cos ? "htr_w11_f16_woa8_inv_rope_rht128" : "htr_w11_woa8_rht128_bf16_to_f16",
                   static_cast<uint32_t>((wp.N_g / 128 + 7) / 8), static_cast<uint32_t>(n), 8u,
                   rr, rope_cos ? 5 : 3, &rc, rope_cos ? sizeof(rc) : sizeof(rc.c), 256u, 1u, 1u);
    }
    hrx_buffer_ref_t r[5] = {wp.qweight.ref(), scratch_x.ref(), wp.scales.ref(), wp.sv.ref(),
                             y_bf16.ref(size_t(t0) * size_t(y_stride) * 2u)};
    Woa8QrawWmmaConsts c{tc, wp.M_g, wp.N_g, rot_stride, y_stride, static_cast<int32_t>(wp.group_qw_bytes),
                         static_cast<int32_t>(wp.group_sc_bytes), static_cast<int32_t>(wp.group_sv_bytes)};
    const int blk = f16_dense_block(wp.M_g / 256 * 8, tc, true);
    ctx.dispatch(mod_dense_f16_, "htr_w11_f16_woa8_t" + std::to_string(blk) + "_soa_k16", static_cast<uint32_t>(wp.M_g / 256 * 2),
                 static_cast<uint32_t>((tc + 2 * blk - 1) / (2 * blk)), 8u, r, 5, &c, sizeof(c), 512u, 1u, 1u);
  }
  return true;
}

void HtrW11Kernels::dense_linear(const htr::HrxContext& ctx,
                                 const htr::HrxBuffer& y, size_t y_off,
                                 const htr::HrxBuffer& x_bf16, size_t x_off,
                                 const HtrW11Linear& w,
                                 const htr::HrxBuffer& scratch_x,
                                 const htr::HrxBuffer& scratch_y,
                                 int T, bool out_bf16, int x_stride_override) const {
  (void)scratch_y;
  if (!ready_) throw std::runtime_error("HtrW11Kernels::dense_linear: not initialized");
  if (T <= 0) return;
  if (!w.valid()) throw std::runtime_error("HtrW11Kernels::dense_linear: invalid weight");
  check_k4(w.k4, "HtrW11Kernels::dense_linear");
  if ((w.M % 128) != 0 || (w.N % 128) != 0) {
    throw std::runtime_error("HtrW11Kernels::dense_linear: M and N must be multiples of 128");
  }
  if (dense_f16_blocks(ctx, y, y_off, x_bf16, x_off, w, scratch_x, T, out_bf16, x_stride_override)) return;

  const bool soa_pf_ok = w.is_soa && ((w.k4 == 20 && has_soa_k20_pf_) || (w.k4 == 16 && has_soa_k16_pf_));
  const bool soa_gv_ok = w.is_soa && ((w.k4 == 20 && has_soa_k20_) || (w.k4 == 16 && has_soa_k16_));
  const bool soa_t16_ok = w.is_soa && ((w.k4 == 20 && has_soa_k20_t16_) || (w.k4 == 16 && has_soa_k16_t16_));
  const bool soa_t64_here = t64_dense_small_enabled() && w.is_soa && T >= 33 && T < 128 &&
                            ((w.k4 == 20 && has_t64_soa_) || (w.k4 == 16 && has_t64_soa_k16_)) &&
                            iu8_ready_ && iu8_dense_enabled() && !force_f16_dense_ &&
                            (w.M % 128) == 0 && (w.N % 128) == 0;
  const bool use_soa_pf_here = ((soa_pf_ok && T >= 128) || soa_t64_here) && iu8_ready_ && iu8_dense_enabled() && !force_f16_dense_ &&
                               fused_wmma_ready_ && (w.M % 128) == 0 && (w.N % 128) == 0;
  if (w.is_soa && w.k4 == 12 && has_soa_k12_t16_ && (w.M % 128) == 0 && (w.N % 128) == 0 && x_stride_override == 0) {
    const size_t elem_bytes = out_bf16 ? 2u : 4u;
    for (int t0 = 0; t0 < T; t0 += 16) {
      const int tc = std::min(16, T - t0);
      const size_t tx_off = x_off + size_t(t0) * size_t(w.N) * 2u;
      const size_t ty_off = y_off + size_t(t0) * size_t(w.M) * elem_bytes;
      rht128_bf16(ctx, scratch_x, 0, x_bf16, tx_off, w.su, 0, tc, w.N, /*out_f16=*/true);
      hrx_buffer_ref_t rf[5] = {w.qweight.ref(), scratch_x.ref(), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
      QrawWmmaConsts qc{tc, w.M, w.N, w.M, out_bf16 ? 1 : 0};
      static const bool no_ks4_k12 = []() {
        const char* e = std::getenv("DSV41_NO_T16_KS4");
        return e && *e && std::atoi(e) != 0;
      }();
      const bool use_ks4 = !no_ks4_k12 && has_soa_k12_t16_ks4_ && (w.N >= 256);
      ctx.dispatch(mod_dense_, use_ks4 ? "htr_w11_qraw_wmma_t16_soa_k12_ks4" : "htr_w11_qraw_wmma_t16_soa_k12",
                   1u, static_cast<uint32_t>(w.M / 128), 1u,
                   rf, 5, &qc, sizeof(qc), use_ks4 ? 1024u : 256u, 1u, 1u);
    }
    return;
  }
  if (!use_soa_pf_here && soa_gv_ok && sk_partial_f32_ && (w.M % 64) == 0 && (w.N % 128) == 0) {
    const size_t elem_bytes = out_bf16 ? 2u : 4u;
    const int mt = w.M / 16;
    const int ng = (w.N / 16) / 8;
    const int nps = (ng + 3) / 4;
    const size_t sk1_tok_b = size_t(w.M) * 4u;
    static const bool no_wob_t16 = []() {
      const char* e = std::getenv("DSV41_NO_WOB_T16");
      return e && *e && std::atoi(e) != 0;
    }();
    static const int t16_min_t_env = []() { const char* e = std::getenv("DSV41_T16_MIN_T"); return (e && *e) ? std::max(1, std::atoi(e)) : 0; }();
    const int t16_min_t = (t16_min_t_env > 0) ? t16_min_t_env : t16_min_t_default_;
    const bool wob_t16_ok = !no_wob_t16 && (w.k4 == 20 && w.M == 5120 && w.N >= 8192 && T >= t16_min_t && T < 128);
    const bool use_soa_t16 = soa_t16_ok && (w.M % 128) == 0 &&
                             (wob_t16_ok || (T >= t16_min_t && (T < 128 || force_f16_dense_) && ((w.k4 == 16) || (w.N < 8192) || (T >= 16))));
    if (use_soa_t16) {
      static const bool no_ks4 = []() {
        const char* e = std::getenv("DSV41_NO_T16_KS4");
        return e && *e && std::atoi(e) != 0;
      }();
      static const int k16_ks4_min_t = []() {
        const char* e = std::getenv("DSV41_K16_KS4_MIN_T");
        return (e && *e) ? std::max(1, std::atoi(e)) : 1;
      }();
      const bool use_ks4 = !no_ks4 && (w.N >= 256) &&
                           ((w.k4 == 20 && has_soa_k20_t16_ks4_) ||
                            (w.k4 == 16 && has_soa_k16_t16_ks4_ && T >= k16_ks4_min_t));
      const bool use_ks2 = !no_ks4 && !use_ks4 && (w.k4 == 16 && has_soa_k16_t16_ks2_ && w.N >= 128);
      const char* t16_k = (w.k4 == 16)
          ? (use_ks4 ? "htr_w11_qraw_wmma_t16_soa_k16_ks4"
                     : (use_ks2 ? "htr_w11_qraw_wmma_t16_soa_k16_ks2" : "htr_w11_qraw_wmma_t16_soa_k16"))
          : (use_ks4 ? "htr_w11_qraw_wmma_t16_soa_k20_ks4" : "htr_w11_qraw_wmma_t16_soa_k20");
      const uint32_t tpw = use_ks4 ? 1024u : (use_ks2 ? 512u : 256u);
      for (int t0 = 0; t0 < T; t0 += 16) {
        const int tc = std::min(16, T - t0);
        const size_t need_xc = size_t(tc) * size_t(w.N) * 2u;
        if (scratch_x.size() < need_xc) {
          throw std::runtime_error("HtrW11Kernels::dense_linear(soa_t16): scratch_x too small");
        }
        const size_t tx_off = x_off + size_t(t0) * size_t(w.N) * 2u;
        const size_t ty_off = y_off + size_t(t0) * size_t(w.M) * elem_bytes;
        rht128_bf16(ctx, scratch_x, 0, x_bf16, tx_off, w.su, 0, tc, w.N, /*out_f16=*/true);
        hrx_buffer_ref_t rf[5] = {w.qweight.ref(), scratch_x.ref(), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
        QrawWmmaConsts qc{tc, w.M, w.N, w.M, out_bf16 ? 1 : 0};
        ctx.dispatch(mod_dense_, t16_k, 1u, static_cast<uint32_t>(w.M / 128), 1u,
                     rf, 5, &qc, sizeof(qc), tpw, 1u, 1u);
      }
      return;
    }
    // b1_w1_epi regressed B=1 decode by ~3.9 ms/tok (42.2 -> 38.3 ms); default OFF (opt-in via DSV41_USE_B1_W1_EPI=1).
    static const bool use_b1_w1_epi = []() {
      const char* no = std::getenv("DSV41_NO_B1_W1_EPI");
      if (no && *no && std::atoi(no) != 0) return false;
      const char* e = std::getenv("DSV41_USE_B1_W1_EPI");
      return e && *e && std::atoi(e) != 0;
    }();
    if (T == 1 && has_b1_w1_epi_ && use_b1_w1_epi && w.M < 100000 && (w.M % 128) == 0 &&
        (w.k4 == 16 || w.k4 == 20)) {
      rht128_bf16(ctx, scratch_x, 0, x_bf16, x_off, w.su, 0, 1, w.N, /*out_f16=*/true);
      const char* kw = (w.k4 == 16) ? "htr_w11_soa_gemv_k16_w1_epi_s" : "htr_w11_soa_gemv_k20_w1_epi_s";
      hrx_buffer_ref_t wr[5] = {w.qweight.ref(), scratch_x.ref(), w.scales.ref(), w.sv.ref(), y.ref(y_off)};
      struct __attribute__((packed)) W1C { int32_t M, N, os, bf16; } wc{w.M, w.N, w.M, out_bf16 ? 1 : 0};
      ctx.dispatch(mod_b1_ring4_, kw, static_cast<uint32_t>(w.M / 128), 1u, 1u,
                   wr, 5, &wc, sizeof(wc), 64u, 1u, 1u);
      return;
    }
    const char* w4_nt_k = (w.k4 == 16) ? "htr_w11_soa_gemv_k16_w4_nt" : "htr_w11_soa_gemv_k20_w4_nt";
    const char* w4_m4_k = (w.k4 == 16) ? "htr_w11_soa_gemv_k16_w4_m4" : "htr_w11_soa_gemv_k20_w4_m4";
    const char* m16_k = (w.k4 == 16) ? "htr_w11_soa_gemv_k16_m16" : "htr_w11_soa_gemv_k20_m16";
    const bool has_m16_k = (w.k4 == 16) ? has_soa_k16_m16_ : has_soa_k20_m16_;
    const int m16_min_t = (w.M >= 5120 && w.N >= 8192) ? 4 : 5;
    if (T >= m16_min_t && has_m16_k && sk_partial_f32_.size() >= 16u * sk1_tok_b) {
      for (int t0 = 0; t0 < T; t0 += 16) {
        const int tc = std::min(16, T - t0);
        const size_t need_xc = size_t(tc) * size_t(w.N) * 2u;
        if (scratch_x.size() < need_xc) {
          throw std::runtime_error("HtrW11Kernels::dense_linear(soa_m16): scratch_x too small");
        }
        const size_t tx_off = x_off + size_t(t0) * size_t(w.N) * 2u;
        const size_t ty_off = y_off + size_t(t0) * size_t(w.M) * elem_bytes;
        rht128_bf16(ctx, scratch_x, 0, x_bf16, tx_off, w.su, 0, tc, w.N, /*out_f16=*/true);
        hrx_buffer_ref_t rf[3] = {w.qweight.ref(), scratch_x.ref(), sk_partial_f32_.ref()};
        struct __attribute__((packed)) SC16 { int32_t M, N, cnt_t; } sc{w.M, w.N, tc};
        ctx.dispatch(mod_dense_, m16_k,
                     static_cast<uint32_t>(mt / 4), 1u, 1u,
                     rf, 3, &sc, sizeof(sc), 128u, 1u, 1u);
        {
          hrx_buffer_ref_t fin_refs[4] = {
              sk_partial_f32_.ref(), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
          SkFinalizeConsts fc{w.M, 1, w.M, out_bf16 ? 1 : 0};
          ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                       static_cast<uint32_t>(w.M / 128), static_cast<uint32_t>(tc), 1u,
                       fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
        }
      }
      return;
    }
    const size_t one_tok_part_b = size_t(4) * size_t(w.M) * 4u;
    const int max_tc = (sk_partial_f32_.size() >= 4u * one_tok_part_b) ? 4 :
                       ((sk_partial_f32_.size() >= one_tok_part_b) ? 1 : 0);
    if (max_tc > 0) {
      for (int t0 = 0; t0 < T; t0 += max_tc) {
        const int tc = std::min(max_tc, T - t0);
        const size_t need_xc = size_t(tc) * size_t(w.N) * 2u;
        if (scratch_x.size() < need_xc) {
          throw std::runtime_error("HtrW11Kernels::dense_linear(soa): scratch_x too small");
        }
        const size_t tx_off = x_off + size_t(t0) * size_t(w.N) * 2u;
        const size_t ty_off = y_off + size_t(t0) * size_t(w.M) * elem_bytes;
        rht128_bf16(ctx, scratch_x, 0, x_bf16, tx_off, w.su, 0, tc, w.N, /*out_f16=*/true);
        hrx_buffer_ref_t rf[3] = {w.qweight.ref(), scratch_x.ref(), sk_partial_f32_.ref()};
        if (tc == 1) {
          static const bool no_dsk = []() {
            const char* e = std::getenv("DSV41_NO_DENSE_SK");
            return e && *e && std::atoi(e) != 0;
          }();
          int sk_wg = 1;
          if (!no_dsk && w.M <= 5120) {
            if (w.N >= 8192) sk_wg = 8;        // wo_b (5120x8192): +21.8%
            else if (w.M <= 1280) sk_wg = 4;   // wkv (512x5120), wq_a (1280x5120): +12..56%
            else sk_wg = 2;                    // sh_w1/sh_w3 (2304x5120), sh_w2 (5120x2304): +33..46%
            while (sk_wg > 1 && size_t(sk_wg * 4) * size_t(w.M) * 4u > sk_partial_f32_.size()) {
              sk_wg /= 2;
            }
          }
          const int nps_k = (ng + sk_wg * 4 - 1) / (sk_wg * 4);
          const int n_act = (ng + nps_k - 1) / nps_k;
          struct __attribute__((packed)) SC { int32_t M, N, nps; } sc{w.M, w.N, nps_k};
          ctx.dispatch(mod_dense_, w4_nt_k,
                       static_cast<uint32_t>(mt / 4), 1u, static_cast<uint32_t>(sk_wg),
                       rf, 3, &sc, sizeof(sc), 128u, 1u, 1u);
          hrx_buffer_ref_t fin_refs[4] = {sk_partial_f32_.ref(), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
          SkFinalizeConsts fc{w.M, n_act, w.M, out_bf16 ? 1 : 0};
          ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                       static_cast<uint32_t>(w.M / 128), 1u, 1u,
                       fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
        } else {
          struct __attribute__((packed)) SC4 { int32_t M, N, nps, cnt_t; } sc{w.M, w.N, nps, tc};
          ctx.dispatch(mod_dense_, w4_m4_k,
                       static_cast<uint32_t>(mt / 4), 1u, 1u,
                       rf, 3, &sc, sizeof(sc), 128u, 1u, 1u);
          {
            hrx_buffer_ref_t fin_refs[4] = {
                sk_partial_f32_.ref(), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
            SkFinalizeConsts fc{w.M, 4, w.M, out_bf16 ? 1 : 0};
            ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                         static_cast<uint32_t>(w.M / 128), static_cast<uint32_t>(tc), 1u,
                         fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
          }
        }
      }
      return;
    }
  }

  const int qmin = qraw_min_t_override();
  const bool t16_k4 = (w.k4 == 16 || w.k4 == 20) && !no_qraw_t16_override();
  const bool allow_t16_mid = (qmin <= 0) && t16_k4 && (T >= 9 && T <= 32);
  const bool allow_t16_small =
      (qmin <= 0) && t16_k4 && !no_qraw_t16_small_override() &&
      w.M >= 4096 && (T >= 4 && T < 9);
  const bool use_qraw = (qmin > 0) ? (T >= qmin) : (T >= 16 || allow_t16_mid || allow_t16_small);
  if (fused_wmma_ready_ && use_qraw) {
    const size_t row_bytes_x = size_t(w.N) * 2u;
    const htr::HrxBuffer* xrot_buf = nullptr;
    size_t cap_bytes = 0u;
    const size_t sx_sz = scratch_x.size();
    const size_t xg_sz = wmma_xgath_bf16_ ? wmma_xgath_bf16_.size() : 0u;
    if (sx_sz >= row_bytes_x && sx_sz >= xg_sz) {
      xrot_buf = &scratch_x;
      cap_bytes = sx_sz;
    } else if (xg_sz >= row_bytes_x) {
      xrot_buf = &wmma_xgath_bf16_;
      cap_bytes = xg_sz;
    }
    if (xrot_buf) {
      static int env_dense_tc_max = []() {
        const char* e = std::getenv("DSV41_DENSE_TC_MAX");
        return (e && *e) ? std::atoi(e) : 0;
      }();
      const bool use_iu8_d = iu8_ready_ && iu8_dense_enabled() && !force_f16_dense_ && (w.k4 == 16 || w.k4 == 20);
      int tc_max = static_cast<int>(cap_bytes / (use_iu8_d ? size_t(w.N) : row_bytes_x));
      if (use_iu8_d && tc_max > static_cast<int>(kIu8MetaElems)) tc_max = static_cast<int>(kIu8MetaElems);
      const bool t128_k4 = (w.k4 == 16 || w.k4 == 20) && !no_qraw_t128_override();
      if (t128_k4 && tc_max >= 128) tc_max &= ~127;
      else if (tc_max >= 64) tc_max &= ~63;
      const int align_mask = t128_k4 ? ~127 : ~63;
      const int min_cap = t128_k4 ? 128 : 64;
      const int def_cap_tc = use_iu8_d ? 16384 : 512;
      const int cap_tc = (env_dense_tc_max >= min_cap) ? (env_dense_tc_max & align_mask) : def_cap_tc;
      if (T > cap_tc && tc_max > cap_tc) tc_max = cap_tc;
      if (tc_max > 0) {
        const size_t elem_bytes = out_bf16 ? 2u : 4u;
        const std::string qk = qraw_wmma_name(w.k4);
        const std::string qk16 = t16_k4 ? qraw_wmma_t16_name(w.k4) : std::string();
        const std::string qk128 = t128_k4 ? qraw_wmma_t128_name(w.k4) : std::string();
        // Balance chunks when T > tc_max so a tail never drops below tc >= 128
        // into the non-SOA F16 fallback when w.is_soa is true.
        int chunk_tc = tc_max;
        if (T > tc_max && use_iu8_d) {
          const int n_chunks = (T + tc_max - 1) / tc_max;
          int balanced = (T + n_chunks - 1) / n_chunks;
          balanced = t128_k4 ? ((balanced + 127) & ~127) : ((balanced + 63) & ~63);
          if (balanced < 128) balanced = 128;
          if (balanced > 0 && balanced <= tc_max) chunk_tc = balanced;
        }
        for (int t0 = 0; t0 < T; t0 += chunk_tc) {
          const int tc = std::min(T - t0, chunk_tc);
          const size_t tx_off = x_off + size_t(t0) * ((x_stride_override > 0) ? size_t(x_stride_override) * 2u : row_bytes_x);
          const size_t ty_off = y_off + size_t(t0) * size_t(w.M) * elem_bytes;
          if (iu8_ready_ && iu8_dense_enabled() && !force_f16_dense_ && (w.k4 == 16 || w.k4 == 20) &&
              (tc >= 128 || (t64_dense_small_enabled() && tc >= 33 && w.is_soa && ((w.k4 == 20 && has_t64_soa_) || (w.k4 == 16 && has_t64_soa_k16_)))) &&
              size_t(tc) <= kIu8MetaElems &&
              cap_bytes >= size_t(tc) * size_t(w.N)) {
            hrx_buffer_ref_t rrefs[5] = {
                x_bf16.ref(tx_off), w.su.ref(), xrot_buf->ref(0),
                iu8_ascale_.ref(), iu8_abias_.ref(),
            };
            Rht128Consts rc{(x_stride_override > 0) ? x_stride_override : w.N, w.N};
            ctx.dispatch(mod_rht_, "htr_w11_rht128_bf16_to_i8",
                         1u, static_cast<uint32_t>(tc), 1u,
                         rrefs, 5, &rc, sizeof(rc), 256u, 1u, 1u);
            hrx_buffer_ref_t qrefs[7] = {
                w.qweight.ref(), xrot_buf->ref(0),
                iu8_ascale_.ref(), iu8_abias_.ref(),
                w.scales.ref(), w.sv.ref(), y.ref(ty_off),
            };
            QrawWmmaConsts qc{tc, w.M, w.N, w.M, out_bf16 ? 1 : 0};
            const bool use_t256 = t256_dense_enabled() && tc >= 512 &&
                                  ((w.M >= 5120 && w.N <= 8192) || (w.M == 1280 && w.N == 5120) || (w.M == 2304 && w.N == 5120)) &&
                                  ((tc + 255) / 256) * (w.M / 128) >= 144;
            const uint32_t nx_t = static_cast<uint32_t>((tc + 127) / 128);
            const uint32_t nx_t256 = static_cast<uint32_t>((tc + 255) / 256);
            const uint32_t gx = use_t256 ? static_cast<uint32_t>(w.M / 128) * 2u
                                         : (tc < 512 ? static_cast<uint32_t>(w.M / 128) : static_cast<uint32_t>(w.M / 128) * 4u);
            const uint32_t gy = use_t256 ? (nx_t256 + 1u) / 2u
                                         : (tc < 512 ? nx_t : (nx_t + 3u) / 4u);
            const bool use_soa_d = w.is_soa && ((w.k4 == 20 && has_soa_k20_pf_) || (w.k4 == 16 && has_soa_k16_pf_));
            static const bool no_t64_soa = []() {
              const char* e = std::getenv("DSV41_NO_T64_SOA");
              return e && *e && std::atoi(e) != 0;
            }();
            const bool t64_ok_d = !no_t64_soa && use_soa_d && ((w.k4 == 20 && has_t64_soa_) || (w.k4 == 16 && has_t64_soa_k16_));
            const bool t64_sk_ok_d = !no_t64_soa && use_soa_d && ((w.k4 == 20 && has_t64_soa_k20_sk_) || (w.k4 == 16 && has_t64_soa_k16_sk_));
            const int sk_t64_d = (tc == 128 && w.M == 512) ? 8 : 0;
            if (t64_sk_ok_d && sk_t64_d > 1 && (w.N % 64) == 0 && ((w.N / 64) % sk_t64_d) == 0 &&
                sk_partial_f32_.size() >= size_t(sk_t64_d) * size_t(tc) * size_t(w.M) * 4u) {
              const uint32_t gyt64 = static_cast<uint32_t>((tc + 63) / 64);
              const int32_t k64_ps = (w.N / 64) / sk_t64_d;
              struct __attribute__((packed)) T64SkC { int32_t T, M, N, sk_pack; } skc{tc, w.M, w.N, (k64_ps << 16) | sk_t64_d};
              hrx_buffer_ref_t srefs[7] = {w.qweight.ref(), xrot_buf->ref(0), iu8_ascale_.ref(), iu8_abias_.ref(), w.scales.ref(), w.sv.ref(), sk_partial_f32_.ref()};
              ctx.dispatch(mod_t64_soa_, w.k4 == 16 ? "htr_w11_qraw_wmma_t64_iu8_soa_k16_sk" : "htr_w11_qraw_wmma_t64_iu8_soa_k20_sk",
                           static_cast<uint32_t>(w.M / 128), gyt64, static_cast<uint32_t>(sk_t64_d),
                           srefs, 7, &skc, sizeof(skc), 256u, 1u, 1u);
              hrx_buffer_ref_t frefs[4] = {sk_partial_f32_.ref(), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
              SkFinalizeConsts fc{w.M, sk_t64_d, w.M, out_bf16 ? 1 : 0};
              ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                           static_cast<uint32_t>(w.M / 128), static_cast<uint32_t>(tc), 1u,
                           frefs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
              continue;
            }
            if (t64_ok_d && ((tc <= 128 && w.M == 512) || (t64_dense_small_enabled() && tc < 128))) {
              const uint32_t gyt64 = static_cast<uint32_t>((tc + 63) / 64);
              ctx.dispatch(mod_t64_soa_, w.k4 == 16 ? "htr_w11_qraw_wmma_t64_iu8_soa_k16" : "htr_w11_qraw_wmma_t64_iu8_soa_k20",
                           static_cast<uint32_t>(w.M / 128), gyt64, 1u,
                           qrefs, 7, &qc, sizeof(qc), 256u, 1u, 1u);
              continue;
            }
            const std::string k_d = use_soa_d
                ? (w.k4 == 16 ? (use_t256 ? "htr_w11_qraw_wmma_t256_iu8_soa_k16" : "htr_w11_qraw_wmma_t128_iu8_soa_k16")
                              : (use_t256 ? "htr_w11_qraw_wmma_t256_iu8_soa_k20" : "htr_w11_qraw_wmma_t128_iu8_soa_k20"))
                : (use_t256 ? qraw_wmma_t256_iu8_name(w.k4) : qraw_wmma_t128_iu8_name(w.k4));
            ctx.dispatch(mod_dense_, k_d,
                         gx, gy, 1u, qrefs, 7, &qc, sizeof(qc), 512u, 1u, 1u);
            continue;
          }
          rht128_bf16(ctx, *xrot_buf, 0, x_bf16, tx_off, w.su, 0, tc, w.N, /*out_f16=*/true);
          hrx_buffer_ref_t refs[5] = {
              w.qweight.ref(),
              xrot_buf->ref(0),
              w.scales.ref(),
              w.sv.ref(),
              y.ref(ty_off),
          };
          QrawWmmaConsts qc{tc, w.M, w.N, w.M, out_bf16 ? 1 : 0};
          if (t128_k4 && tc >= 128 && !force_f16_dense_) {
            ctx.dispatch(mod_dense_, qk128,
                         static_cast<uint32_t>((tc + 127) / 128),
                         static_cast<uint32_t>(w.M / 128),
                         1u, refs, 5, &qc, sizeof(qc), 512u, 1u, 1u);
          } else if (t16_k4 && tc <= 32 && (tc >= 16 || allow_t16_mid || (allow_t16_small && tc >= 4))) {
            ctx.dispatch(mod_dense_, qk16,
                         static_cast<uint32_t>((tc + 15) / 16),
                         static_cast<uint32_t>(w.M / 128),
                         1u, refs, 5, &qc, sizeof(qc), 256u, 1u, 1u);
          } else {
            ctx.dispatch(mod_dense_, qk,
                         static_cast<uint32_t>((tc + 63) / 64),
                         static_cast<uint32_t>(w.M / 128),
                         1u, refs, 5, &qc, sizeof(qc), 256u, 1u, 1u);
          }
        }
        return;
      }
    }
  }

  if (wmma_ready_ && T >= 16) {
    const size_t row_bytes_w = size_t(w.N) * 2u;
    size_t max_mc = (kMallTargetSlabBytes / row_bytes_w) & ~size_t(127u);
    if (max_mc == 0) {
      max_mc = wmma_slab_bf16_ ? ((wmma_slab_bf16_.size() / row_bytes_w) & ~size_t(127u)) : 0u;
    }
    if (max_mc > 0) {
      const int nt = w.N / 16;
      const size_t tile_bytes = size_t(2 * w.k4) * 4u;
      const size_t elem_bytes = out_bf16 ? 2u : 4u;

      for (int m0 = 0; m0 < w.M; m0 += static_cast<int>(max_mc)) {
        const int mc = std::min(w.M - m0, static_cast<int>(max_mc));
        const int mt0 = m0 / 16;
        const size_t qw_off = size_t(mt0) * size_t(nt) * tile_bytes;
        const size_t sc_off = size_t(m0) * 2u;
        const size_t sv_off = size_t(m0 / 8);

        dequant_linear_bf16(ctx, wmma_slab_bf16_,
                            w.qweight, qw_off,
                            w.scales, sc_off,
                            w.su, 0,
                            w.sv, sv_off,
                            mc, w.N, w.k4);

        if (m0 == 0 && mc == w.M) {
          dispatch_bf16_wmma(ctx, mod_ops_, y, y_off, x_bf16, x_off,
                             wmma_slab_bf16_, 0, T, mc, w.N, out_bf16);
        } else {
          int tc_max = static_cast<int>(kYWorkBytes / (size_t(mc) * elem_bytes));
          if (tc_max >= 128) tc_max &= ~127;
          if (tc_max <= 0) {
            throw std::runtime_error("HtrW11Kernels::dense_linear: WMMA Y buffer too small");
          }
          for (int t0 = 0; t0 < T; t0 += tc_max) {
            const int tc = std::min(T - t0, tc_max);
            const size_t tx_off = x_off + size_t(t0) * size_t(w.N) * 2u;
            dispatch_bf16_wmma(ctx, mod_ops_, wmma_y_f32_, 0, x_bf16, tx_off,
                               wmma_slab_bf16_, 0, tc, mc, w.N, out_bf16);
            const size_t ty_off =
                y_off + (size_t(t0) * size_t(w.M) + size_t(m0)) * elem_bytes;
            hrx_buffer_ref_t crefs[2] = {wmma_y_f32_.ref(0), y.ref(ty_off)};
            Copy2dConsts cc{mc, w.M};
            if (out_bf16) {
              ctx.dispatch(mod_rht_, "htr_w11_copy_2d_bf16",
                           static_cast<uint32_t>(mc / 64),
                           static_cast<uint32_t>(tc),
                           1u, crefs, 2, &cc, sizeof(cc), 32u, 1u, 1u);
            } else {
              ctx.dispatch(mod_rht_, "htr_w11_copy_2d_f32",
                           static_cast<uint32_t>(mc / 32),
                           static_cast<uint32_t>(tc),
                           1u, crefs, 2, &cc, sizeof(cc), 32u, 1u, 1u);
            }
          }
        }
      }
      return;
    }
  }

  if (T >= 1 && sk_partial_f32_) {
    const size_t elem_bytes = out_bf16 ? 2u : 4u;
    const std::string sk_mt_k = gemv_sk_mT_name(w.k4);
    const std::string sk_1_k = gemv_sk_name(w.k4);
    const std::string gv_k = gemv_name(w.k4);
    for (int t0 = 0; t0 < T; t0 += 8) {
      const int tc = std::min(8, T - t0);
      const size_t need_xc = size_t(tc) * size_t(w.N) * 2u;
      if (scratch_x.size() < need_xc) {
        throw std::runtime_error("HtrW11Kernels::dense_linear: scratch_x too small");
      }
      const size_t tx_off = x_off + size_t(t0) * size_t(w.N) * 2u;
      const size_t ty_off = y_off + size_t(t0) * size_t(w.M) * elem_bytes;
      rht128_bf16(ctx, scratch_x, 0, x_bf16, tx_off, w.su, 0, tc, w.N, /*out_f16=*/true);
      const int sk_mt = choose_split_k_mT(w.M, w.N, tc, sk_partial_f32_.size());
      const bool use_direct_gemv1 =
          (tc == 1 && sk_mt == 1 && (w.k4 == 16 || w.k4 == 20) && !force_sk1_override());
      if (sk_mt >= 1 && !use_direct_gemv1) {
        const int total_pairs = w.N / 32;
        const int p_per_split = (total_pairs + sk_mt - 1) / sk_mt;
        hrx_buffer_ref_t sk_refs[3] = {
            w.qweight.ref(),
            scratch_x.ref(),
            sk_partial_f32_.ref(),
        };
        if (tc == 1) {
          // Compact 2x-unrolled pipelined kernel (vgpr=41, odd-wave reversed to break 64 KiB lockstep)
          GemvSkConsts skc{w.N, w.M, sk_mt, p_per_split};
          ctx.dispatch(mod_dense_, sk_1_k,
                       static_cast<uint32_t>(w.M / 128),
                       1u,
                       static_cast<uint32_t>(sk_mt),
                       sk_refs, 3, &skc, sizeof(skc), 256u, 1u, 1u);
        } else {
          GemvSkMtConsts skc{w.N, w.M, sk_mt, p_per_split, tc};
          ctx.dispatch(mod_dense_, sk_mt_k,
                       static_cast<uint32_t>(w.M / 128),
                       1u,
                       static_cast<uint32_t>(sk_mt),
                       sk_refs, 3, &skc, sizeof(skc), 256u, 1u, 1u);
        }

        hrx_buffer_ref_t fin_refs[4] = {
            sk_partial_f32_.ref(),
            w.scales.ref(),
            w.sv.ref(),
            y.ref(ty_off),
        };
        SkFinalizeConsts fc{w.M, sk_mt, w.M, out_bf16 ? 1 : 0};
        ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                     static_cast<uint32_t>(w.M / 128),
                     static_cast<uint32_t>(tc),
                     1u, fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
      } else {
        hrx_buffer_ref_t refs[5] = {
            w.qweight.ref(),
            scratch_x.ref(),
            w.scales.ref(),
            w.sv.ref(),
            y.ref(ty_off),
        };
        GemvConsts c{w.N, w.M, out_bf16 ? 1 : 0};
        ctx.dispatch(mod_dense_, gv_k,
                     static_cast<uint32_t>(w.M / 128),
                     static_cast<uint32_t>(tc),
                     1u, refs, 5, &c, sizeof(c), 256u, 1u, 1u);
      }
    }
    return;
  }

  const size_t need_x = size_t(T) * size_t(w.N) * 2u;
  if (scratch_x.size() < need_x) {
    throw std::runtime_error("HtrW11Kernels::dense_linear: scratch_x too small");
  }

  rht128_bf16(ctx, scratch_x, 0, x_bf16, x_off, w.su, 0, T, w.N, /*out_f16=*/true);

  const int sk = sk_partial_f32_ ? choose_split_k(w.M, w.N, T, sk_partial_f32_.size()) : 1;
  if (sk > 1) {
    const int total_pairs = w.N / 32;
    const int p_per_split = (total_pairs + sk - 1) / sk;
    hrx_buffer_ref_t sk_refs[3] = {
        w.qweight.ref(),
        scratch_x.ref(),
        sk_partial_f32_.ref(),
    };
    GemvSkConsts skc{w.N, w.M, sk, p_per_split};
    ctx.dispatch(mod_dense_, gemv_sk_name(w.k4),
                 static_cast<uint32_t>(w.M / 128),
                 static_cast<uint32_t>(T),
                 static_cast<uint32_t>(sk),
                 sk_refs, 3, &skc, sizeof(skc), 256u, 1u, 1u);

    hrx_buffer_ref_t fin_refs[4] = {
        sk_partial_f32_.ref(),
        w.scales.ref(),
        w.sv.ref(),
        y.ref(y_off),
    };
    SkFinalizeConsts fc{w.M, sk, w.M, out_bf16 ? 1 : 0};
    ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                 static_cast<uint32_t>(w.M / 128),
                 static_cast<uint32_t>(T),
                 1u, fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
    return;
  }

  hrx_buffer_ref_t refs[5] = {
      w.qweight.ref(),
      scratch_x.ref(),
      w.scales.ref(),
      w.sv.ref(),
      y.ref(y_off),
  };
  GemvConsts c{w.N, w.M, out_bf16 ? 1 : 0};
  ctx.dispatch(mod_dense_, gemv_name(w.k4),
               static_cast<uint32_t>(w.M / 128),
               static_cast<uint32_t>(T),
               1u, refs, 5, &c, sizeof(c), 256u, 1u, 1u);
}

void HtrW11Kernels::woa_8group(const htr::HrxContext& ctx,
                               const htr::HrxBuffer& y_bf16,
                               const htr::HrxBuffer& x_bf16,
                               const HtrW11Linear w8[8],
                               const htr::HrxBuffer& scratch_x,
                               const htr::HrxBuffer& scratch_y,
                               int T) const {
  (void)scratch_y;
  if (!ready_) throw std::runtime_error("HtrW11Kernels::woa_8group: not initialized");
  if (T <= 0) return;

  const int N_g = w8[0].N;
  const int M_g = w8[0].M;
  if (N_g <= 0 || M_g <= 0 || (N_g % 128) != 0 || (M_g % 128) != 0) {
    throw std::runtime_error("HtrW11Kernels::woa_8group: invalid group dimensions");
  }
  const int x_row_stride = 8 * N_g;
  const int y_row_stride = 8 * M_g;

  const int qmin_w = qraw_min_t_override();
  if (fused_wmma_ready_ && T >= (qmin_w > 0 ? qmin_w : 16)) {
    const size_t row_bytes_x = size_t(N_g) * 2u;
    const htr::HrxBuffer* xrot_buf = nullptr;
    size_t cap_bytes = 0u;
    if (scratch_x.size() >= row_bytes_x * size_t(T)) {
      xrot_buf = &scratch_x;
      cap_bytes = scratch_x.size();
    } else if (wmma_xgath_bf16_ && wmma_xgath_bf16_.size() >= row_bytes_x) {
      xrot_buf = &wmma_xgath_bf16_;
      cap_bytes = wmma_xgath_bf16_.size();
    } else if (scratch_x.size() >= row_bytes_x) {
      xrot_buf = &scratch_x;
      cap_bytes = scratch_x.size();
    }
    if (xrot_buf) {
      int tc_max = static_cast<int>(cap_bytes / row_bytes_x);
      if (tc_max >= 64) tc_max &= ~63;
      if (tc_max > 0) {
        for (int g = 0; g < 8; ++g) {
          const HtrW11Linear& w = w8[g];
          if (!w.valid() || w.N != N_g || w.M != M_g) {
            throw std::runtime_error("HtrW11Kernels::woa_8group: invalid/mismatched group weight");
          }
          check_k4(w.k4, "HtrW11Kernels::woa_8group");
          const std::string qk = qraw_wmma_name(w.k4);
          for (int t0 = 0; t0 < T; t0 += tc_max) {
            const int tc = std::min(T - t0, tc_max);
            const size_t tx_off =
                (size_t(t0) * size_t(x_row_stride) + size_t(g) * size_t(N_g)) * 2u;
            const size_t ty_off =
                (size_t(t0) * size_t(y_row_stride) + size_t(g) * size_t(M_g)) * 2u;
            hrx_buffer_ref_t rrefs[3] = {
                x_bf16.ref(tx_off),
                w.su.ref(),
                xrot_buf->ref(0),
            };
            Rht128Consts rc{x_row_stride, N_g};
            ctx.dispatch(mod_rht_, "htr_w11_rht128_bf16_to_f16",
                         static_cast<uint32_t>(((N_g / 128) + 7) / 8),
                         static_cast<uint32_t>(tc),
                         1u, rrefs, 3, &rc, sizeof(rc), 256u, 1u, 1u);
            hrx_buffer_ref_t refs[5] = {
                w.qweight.ref(),
                xrot_buf->ref(0),
                w.scales.ref(),
                w.sv.ref(),
                y_bf16.ref(ty_off),
            };
            QrawWmmaConsts qc{tc, M_g, N_g, y_row_stride, 1};
            ctx.dispatch(mod_dense_, qk,
                         static_cast<uint32_t>((tc + 63) / 64),
                         static_cast<uint32_t>(M_g / 128),
                         1u, refs, 5, &qc, sizeof(qc), 256u, 1u, 1u);
          }
        }
        return;
      }
    }
  }

  if (wmma_ready_ && wmma_slab_bf16_ && wmma_xgath_bf16_ && wmma_y_f32_ && T >= 16 && size_t(M_g) * size_t(N_g) * 2u <= wmma_slab_bf16_.size()) {
    int tc_max = static_cast<int>(std::min(
        wmma_xgath_bf16_.size() / (size_t(N_g) * 2u),
        kYWorkBytes / (size_t(M_g) * 2u)));
    if (tc_max >= 128) tc_max &= ~127;
    if (tc_max > 0) {
      for (int g = 0; g < 8; ++g) {
        const HtrW11Linear& w = w8[g];
        if (!w.valid() || w.N != N_g || w.M != M_g) {
          throw std::runtime_error("HtrW11Kernels::woa_8group: invalid/mismatched group weight");
        }
        check_k4(w.k4, "HtrW11Kernels::woa_8group");

        dequant_linear_bf16(ctx, wmma_slab_bf16_,
                            w.qweight, 0,
                            w.scales, 0,
                            w.su, 0,
                            w.sv, 0,
                            M_g, N_g, w.k4);

        for (int t0 = 0; t0 < T; t0 += tc_max) {
          const int tc = std::min(T - t0, tc_max);
          const size_t x_off =
              (size_t(t0) * size_t(x_row_stride) + size_t(g) * size_t(N_g)) * 2u;
          const size_t y_off =
              (size_t(t0) * size_t(y_row_stride) + size_t(g) * size_t(M_g)) * 2u;

          hrx_buffer_ref_t grefs[2] = {x_bf16.ref(x_off), wmma_xgath_bf16_.ref(0)};
          Copy2dConsts gc{x_row_stride, N_g};
          ctx.dispatch(mod_rht_, "htr_w11_copy_2d_bf16",
                       static_cast<uint32_t>(N_g / 64),
                       static_cast<uint32_t>(tc),
                       1u, grefs, 2, &gc, sizeof(gc), 32u, 1u, 1u);

          dispatch_bf16_wmma(ctx, mod_ops_, wmma_y_f32_, 0,
                             wmma_xgath_bf16_, 0,
                             wmma_slab_bf16_, 0,
                             tc, M_g, N_g, /*out_bf16=*/true);

          hrx_buffer_ref_t srefs[2] = {wmma_y_f32_.ref(0), y_bf16.ref(y_off)};
          Copy2dConsts sc{M_g, y_row_stride};
          ctx.dispatch(mod_rht_, "htr_w11_copy_2d_bf16",
                       static_cast<uint32_t>(M_g / 64),
                       static_cast<uint32_t>(tc),
                       1u, srefs, 2, &sc, sizeof(sc), 32u, 1u, 1u);
        }
      }
      return;
    }
  }

  if (T >= 2 && sk_partial_f32_) {
    for (int g = 0; g < 8; ++g) {
      const HtrW11Linear& w = w8[g];
      if (!w.valid() || w.N != N_g || w.M != M_g) {
        throw std::runtime_error("HtrW11Kernels::woa_8group: invalid/mismatched group weight");
      }
      check_k4(w.k4, "HtrW11Kernels::woa_8group");
      const std::string sk_mt_k = gemv_sk_mT_name(w.k4);
      const std::string gv_k = gemv_name(w.k4);
      for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = std::min(8, T - t0);
        const size_t need_xc = size_t(tc) * size_t(N_g) * 2u;
        if (scratch_x.size() < need_xc) {
          throw std::runtime_error("HtrW11Kernels::woa_8group: scratch_x too small");
        }
        const size_t tx_off =
            (size_t(t0) * size_t(x_row_stride) + size_t(g) * size_t(N_g)) * 2u;
        const size_t ty_off =
            (size_t(t0) * size_t(y_row_stride) + size_t(g) * size_t(M_g)) * 2u;

        hrx_buffer_ref_t rrefs[3] = {
            x_bf16.ref(tx_off),
            w.su.ref(),
            scratch_x.ref(),
        };
        Rht128Consts rc{x_row_stride, N_g};
        ctx.dispatch(mod_rht_, "htr_w11_rht128_bf16_to_f16",
                     static_cast<uint32_t>(((N_g / 128) + 7) / 8),
                     static_cast<uint32_t>(tc),
                     1u, rrefs, 3, &rc, sizeof(rc), 256u, 1u, 1u);

        const int sk_mt = choose_split_k_mT(M_g, N_g, tc, sk_partial_f32_.size());
        if (sk_mt >= 1) {
          const int total_pairs = N_g / 32;
          const int p_per_split = (total_pairs + sk_mt - 1) / sk_mt;
          hrx_buffer_ref_t sk_refs[3] = {
              w.qweight.ref(),
              scratch_x.ref(),
              sk_partial_f32_.ref(),
          };
          GemvSkMtConsts skc{N_g, M_g, sk_mt, p_per_split, tc};
          ctx.dispatch(mod_dense_, sk_mt_k,
                       static_cast<uint32_t>(M_g / 128),
                       1u,
                       static_cast<uint32_t>(sk_mt),
                       sk_refs, 3, &skc, sizeof(skc), 256u, 1u, 1u);

          hrx_buffer_ref_t fin_refs[4] = {
              sk_partial_f32_.ref(),
              w.scales.ref(),
              w.sv.ref(),
              y_bf16.ref(ty_off),
          };
          SkFinalizeConsts fc{M_g, sk_mt, y_row_stride, 1};
          ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                       static_cast<uint32_t>(M_g / 128),
                       static_cast<uint32_t>(tc),
                       1u, fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
        } else {
          hrx_buffer_ref_t grefs[5] = {
              w.qweight.ref(),
              scratch_x.ref(),
              w.scales.ref(),
              w.sv.ref(),
              y_bf16.ref(ty_off),
          };
          GemvConsts gc{N_g, y_row_stride, 1};
          ctx.dispatch(mod_dense_, gv_k,
                       static_cast<uint32_t>(M_g / 128),
                       static_cast<uint32_t>(tc),
                       1u, grefs, 5, &gc, sizeof(gc), 256u, 1u, 1u);
        }
      }
    }
    return;
  }

  const size_t need_x = size_t(T) * size_t(N_g) * 2u;
  if (scratch_x.size() < need_x) {
    throw std::runtime_error("HtrW11Kernels::woa_8group: scratch_x too small");
  }
  const int sk = sk_partial_f32_ ? choose_split_k(M_g, N_g, T, sk_partial_f32_.size()) : 1;

  for (int g = 0; g < 8; ++g) {
    const HtrW11Linear& w = w8[g];
    if (!w.valid() || w.N != N_g || w.M != M_g) {
      throw std::runtime_error("HtrW11Kernels::woa_8group: invalid/mismatched group weight");
    }
    check_k4(w.k4, "HtrW11Kernels::woa_8group");

    const size_t x_off = size_t(g) * size_t(N_g) * 2u;
    const size_t y_off = size_t(g) * size_t(M_g) * 2u;

    hrx_buffer_ref_t rrefs[3] = {
        x_bf16.ref(x_off),
        w.su.ref(),
        scratch_x.ref(),
    };
    Rht128Consts rc{x_row_stride, N_g};
    ctx.dispatch(mod_rht_, "htr_w11_rht128_bf16_to_f16",
                 static_cast<uint32_t>(((N_g / 128) + 7) / 8),
                 static_cast<uint32_t>(T),
                 1u, rrefs, 3, &rc, sizeof(rc), 256u, 1u, 1u);

    if (sk > 1) {
      const int total_pairs = N_g / 32;
      const int p_per_split = (total_pairs + sk - 1) / sk;
      hrx_buffer_ref_t sk_refs[3] = {
          w.qweight.ref(),
          scratch_x.ref(),
          sk_partial_f32_.ref(),
      };
      GemvSkConsts skc{N_g, M_g, sk, p_per_split};
      ctx.dispatch(mod_dense_, gemv_sk_name(w.k4),
                   static_cast<uint32_t>(M_g / 128),
                   static_cast<uint32_t>(T),
                   static_cast<uint32_t>(sk),
                   sk_refs, 3, &skc, sizeof(skc), 256u, 1u, 1u);

      hrx_buffer_ref_t fin_refs[4] = {
          sk_partial_f32_.ref(),
          w.scales.ref(),
          w.sv.ref(),
          y_bf16.ref(y_off),
      };
      SkFinalizeConsts fc{M_g, sk, y_row_stride, 1};
      ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                   static_cast<uint32_t>(M_g / 128),
                   static_cast<uint32_t>(T),
                   1u, fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
    } else {
      hrx_buffer_ref_t grefs[5] = {
          w.qweight.ref(),
          scratch_x.ref(),
          w.scales.ref(),
          w.sv.ref(),
          y_bf16.ref(y_off),
      };
      GemvConsts gc{N_g, y_row_stride, 1};
      ctx.dispatch(mod_dense_, gemv_name(w.k4),
                   static_cast<uint32_t>(M_g / 128),
                   static_cast<uint32_t>(T),
                   1u, grefs, 5, &gc, sizeof(gc), 256u, 1u, 1u);
    }
  }
}

void HtrW11Kernels::woa_8group_packed(const htr::HrxContext& ctx,
                                      const htr::HrxBuffer& y_bf16,
                                      const htr::HrxBuffer& x_bf16,
                                      const HtrW11Woa8Packed& wp,
                                      const htr::HrxBuffer& scratch_x,
                                      const htr::HrxBuffer& scratch_y,
                                      int T) const {
  (void)scratch_y;
  if (!ready_) throw std::runtime_error("HtrW11Kernels::woa_8group_packed: not initialized");
  if (!woa8_ready_) throw std::runtime_error("HtrW11Kernels::woa_8group_packed: kernels not loaded");
  if (T <= 0) return;
  if (!wp.valid() || (wp.M_g % 128) != 0 || (wp.N_g % 128) != 0) {
    throw std::runtime_error("HtrW11Kernels::woa_8group_packed: invalid packed weight");
  }
  if (!is_woa8_k4(wp.k4)) {
    throw std::runtime_error("HtrW11Kernels::woa_8group_packed: unsupported k4=" +
                             std::to_string(wp.k4));
  }
  const int M_g = wp.M_g;
  const int N_g = wp.N_g;
  const int x_in_stride = 8 * N_g;
  // Group-major padded [8, tc, N_g + 128]: breaks 65,536 B (2^16) cache-set/DRAM-channel
  // conflicts in woa8_qraw_wmma (8,448 B = 33 * 256 B, 256-B aligned, gcd(33, 2^k) = 1).
  const int x_rot_stride = N_g + 128;
  const int y_row_stride = 8 * M_g;
  const size_t row_bytes_x = size_t(x_in_stride) * 2u;
  const size_t row_bytes_xrot = size_t(8) * size_t(x_rot_stride) * 2u;
  const size_t row_bytes_y = size_t(y_row_stride) * 2u;

  if (woa8_f16_blocks(ctx, y_bf16, x_bf16, wp, scratch_x, T, x_in_stride, y_row_stride)) return;
  const htr::HrxBuffer* xrot_buf = nullptr;
  size_t cap_bytes = 0u;
  const size_t sx_sz = scratch_x.size();
  const size_t xg_sz = wmma_xgath_bf16_ ? wmma_xgath_bf16_.size() : 0u;
  if (sx_sz >= row_bytes_xrot && sx_sz >= xg_sz) {
    xrot_buf = &scratch_x;
    cap_bytes = sx_sz;
  } else if (xg_sz >= row_bytes_xrot) {
    xrot_buf = &wmma_xgath_bf16_;
    cap_bytes = xg_sz;
  } else {
    throw std::runtime_error("HtrW11Kernels::woa_8group_packed: scratch_x too small");
  }

  const int32_t qw_g_str = static_cast<int32_t>(wp.group_qw_bytes);
  const int32_t sc_g_str = static_cast<int32_t>(wp.group_sc_bytes);
  const int32_t su_g_str = static_cast<int32_t>(wp.group_su_bytes);
  const int32_t sv_g_str = static_cast<int32_t>(wp.group_sv_bytes);

  const bool woa8_soa_k_ok = (wp.k4 == 16 && has_woa8_soa_t16_) || (wp.k4 == 12 && has_woa8_soa_k12_t16_);
  if (wp.is_soa && woa8_soa_k_ok && (T < 128 || force_f16_woa8_ || wp.k4 == 12)) {
    const int chunk_max = std::min(16, std::max(1, static_cast<int>(cap_bytes / row_bytes_xrot)));
    for (int t0 = 0; t0 < T; t0 += chunk_max) {
      const int tc = std::min(chunk_max, T - t0);
      const size_t tx_off = size_t(t0) * row_bytes_x;
      const size_t ty_off = size_t(t0) * row_bytes_y;
      const int32_t out_g_str = tc * x_rot_stride;
      {
        hrx_buffer_ref_t rrefs[3] = {x_bf16.ref(tx_off), wp.su.ref(), xrot_buf->ref(0)};
        Woa8Rht128Consts rc{N_g, x_in_stride, x_rot_stride, out_g_str, su_g_str};
        ctx.dispatch(mod_rht_, "htr_w11_woa8_rht128_bf16_to_f16",
                     static_cast<uint32_t>(((N_g / 128) + 7) / 8),
                     static_cast<uint32_t>(tc),
                     8u, rrefs, 3, &rc, sizeof(rc), 256u, 1u, 1u);
      }
      {
        hrx_buffer_ref_t qrefs[5] = {
            wp.qweight.ref(), xrot_buf->ref(0), wp.scales.ref(), wp.sv.ref(), y_bf16.ref(ty_off),
        };
        Woa8QrawWmmaConsts qc{tc, M_g, N_g, x_rot_stride, y_row_stride, qw_g_str, sc_g_str, sv_g_str};
        const char* woa8_k = (wp.k4 == 12) ? "htr_w11_woa8_qraw_wmma_t16_soa_k12" : "htr_w11_woa8_qraw_wmma_t16_soa_k16";
        ctx.dispatch(mod_dense_, woa8_k,
                     1u, static_cast<uint32_t>(M_g / 128), 8u, qrefs, 5, &qc, sizeof(qc), 256u, 1u, 1u);
      }
    }
    return;
  }
  const int qmin_w = qraw_min_t_override();
  const int woa8_min_t = (qmin_w > 0) ? qmin_w : woa8_wmma_min_t_override();
  if (T >= woa8_min_t) {
    static int env_tc_max = []() {
      const char* e = std::getenv("DSV41_WOA8_TC_MAX");
      return (e && *e) ? std::atoi(e) : 0;
    }();
    const bool use_t128 = !no_qraw_t128_override();
    int tc_max = static_cast<int>(cap_bytes / row_bytes_xrot);
    if (use_t128 && tc_max >= 128) tc_max &= ~127;
    else if (tc_max >= 64) tc_max &= ~63;
    const int default_cap_tc = ((iu8_ready_ && iu8_dense_enabled() && !force_f16_woa8_ && wp.k4 == 16) || force_f16_woa8_) ? 8192 : 512;
    const int cap_tc = (env_tc_max >= 64) ? (env_tc_max & ~63) : default_cap_tc;
    if (T > cap_tc && tc_max > cap_tc) tc_max = cap_tc;
    if (tc_max <= 0) {
      throw std::runtime_error("HtrW11Kernels::woa_8group_packed: scratch_x capacity too small");
    }
    const std::string qk = woa8_qraw_wmma_name(wp.k4);
    const std::string qk128 = use_t128 ? woa8_qraw_wmma_t128_name(wp.k4) : std::string();
    // Balance chunks so a tail chunk never drops below the iu8 path threshold
    // (e.g. T=1040 with tc_max=1024 split 1024+16, sending 16 rows to the f16 path).
    int chunk_tc = tc_max;
    if (T > tc_max) {
      const int n_chunks = (T + tc_max - 1) / tc_max;
      int balanced = (T + n_chunks - 1) / n_chunks;
      if (use_t128) balanced = (balanced + 127) & ~127;
      else balanced = (balanced + 63) & ~63;
      if (balanced < 128) balanced = (balanced + 127) & ~127;
      if (balanced > 0 && balanced <= tc_max) chunk_tc = balanced;
    }
    for (int t0 = 0; t0 < T; t0 += chunk_tc) {
      const int tc = std::min(T - t0, chunk_tc);
      const size_t tx_off = size_t(t0) * row_bytes_x;
      const size_t ty_off = size_t(t0) * row_bytes_y;
      const int32_t i8_stride = N_g + 256;  // 4352 B = 17 * 256 B (conflict-free)
      if (iu8_ready_ && iu8_dense_enabled() && !force_f16_woa8_ && wp.k4 == 16 && tc >= 128 &&
          size_t(8) * size_t(tc) <= kIu8MetaElems &&
          cap_bytes >= size_t(8) * size_t(tc) * size_t(i8_stride)) {
        const int32_t out_g_str_i8 = tc * i8_stride;
        {
          hrx_buffer_ref_t rrefs[5] = {
              x_bf16.ref(tx_off), wp.su.ref(), xrot_buf->ref(0),
              iu8_ascale_.ref(), iu8_abias_.ref(),
          };
          Woa8Rht128Iu8Consts rc{N_g, x_in_stride, i8_stride, out_g_str_i8, su_g_str, tc};
          ctx.dispatch(mod_rht_, "htr_w11_woa8_rht128_bf16_to_i8",
                       1u, static_cast<uint32_t>(tc), 8u,
                       rrefs, 5, &rc, sizeof(rc), 256u, 1u, 1u);
        }
        {
          hrx_buffer_ref_t qrefs[7] = {
              wp.qweight.ref(), xrot_buf->ref(0),
              iu8_ascale_.ref(), iu8_abias_.ref(),
              wp.scales.ref(), wp.sv.ref(), y_bf16.ref(ty_off),
          };
          Woa8QrawWmmaConsts qc{tc, M_g, N_g, i8_stride, y_row_stride, qw_g_str, sc_g_str, sv_g_str};
          const bool use_t256 = t256_dense_enabled() && tc >= 512 &&
                                ((tc + 255) / 256) * (M_g / 128) * 8 >= 160;
          const uint32_t nx_t = static_cast<uint32_t>((tc + 127) / 128);
          const uint32_t nx_t256 = static_cast<uint32_t>((tc + 255) / 256);
          const uint32_t gx = use_t256 ? static_cast<uint32_t>(M_g / 128) * 2u
                                       : (tc < 512 ? static_cast<uint32_t>(M_g / 128) : static_cast<uint32_t>(M_g / 128) * 4u);
          const uint32_t gy = use_t256 ? (nx_t256 + 1u) / 2u
                                       : (tc < 512 ? nx_t : (nx_t + 3u) / 4u);
          ctx.dispatch(mod_dense_, (wp.is_soa && has_woa8_soa_pf_) ? (use_t256 ? "htr_w11_woa8_qraw_wmma_t256_iu8_soa_k16" : "htr_w11_woa8_qraw_wmma_t128_iu8_soa_k16") : (use_t256 ? "htr_w11_woa8_qraw_wmma_t256_iu8_k16" : "htr_w11_woa8_qraw_wmma_t128_iu8_k16"),
                       gx, gy, 8u, qrefs, 7, &qc, sizeof(qc), 512u, 1u, 1u);
        }
        continue;
      }
      const int32_t out_g_str = tc * x_rot_stride;
      {
        hrx_buffer_ref_t rrefs[3] = {x_bf16.ref(tx_off), wp.su.ref(), xrot_buf->ref(0)};
        Woa8Rht128Consts rc{N_g, x_in_stride, x_rot_stride, out_g_str, su_g_str};
        ctx.dispatch(mod_rht_, "htr_w11_woa8_rht128_bf16_to_f16",
                     static_cast<uint32_t>(((N_g / 128) + 7) / 8),
                     static_cast<uint32_t>(tc),
                     8u, rrefs, 3, &rc, sizeof(rc), 256u, 1u, 1u);
      }
      {
        hrx_buffer_ref_t qrefs[5] = {
            wp.qweight.ref(), xrot_buf->ref(0), wp.scales.ref(), wp.sv.ref(), y_bf16.ref(ty_off),
        };
        Woa8QrawWmmaConsts qc{tc, M_g, N_g, x_rot_stride, y_row_stride, qw_g_str, sc_g_str, sv_g_str};
        if (use_t128 && tc >= 128 && !force_f16_woa8_) {
          ctx.dispatch(mod_dense_, qk128,
                       static_cast<uint32_t>((tc + 127) / 128),
                       static_cast<uint32_t>(M_g / 128),
                       8u, qrefs, 5, &qc, sizeof(qc), 512u, 1u, 1u);
        } else {
          ctx.dispatch(mod_dense_, qk,
                       static_cast<uint32_t>((tc + 63) / 64),
                       static_cast<uint32_t>(M_g / 128),
                       8u, qrefs, 5, &qc, sizeof(qc), 256u, 1u, 1u);
        }
      }
    }
    return;
  }

  // Decode / small-T path (3 launches per <=8 token chunk for ALL 8 groups)
  const std::string gk = woa8_gemv_sk_mT_name(wp.k4);
  const int total_pairs = N_g / 32;
  const int chunk_max = std::min(8, std::max(1, static_cast<int>(cap_bytes / row_bytes_xrot)));
  for (int t0 = 0; t0 < T; t0 += chunk_max) {
    const int tc = std::min(chunk_max, T - t0);
    const size_t tx_off = size_t(t0) * row_bytes_x;
    const size_t ty_off = size_t(t0) * row_bytes_y;
    const int32_t out_g_str = tc * x_rot_stride;
    const int sk = choose_split_k_woa8(M_g, N_g, tc, sk_partial_f32_.size());
    if (sk <= 0) {
      throw std::runtime_error("HtrW11Kernels::woa_8group_packed: sk_partial_f32_ too small");
    }
    const int p_per_split = (total_pairs + sk - 1) / sk;
    {
      hrx_buffer_ref_t rrefs[3] = {x_bf16.ref(tx_off), wp.su.ref(), xrot_buf->ref(0)};
      Woa8Rht128Consts rc{N_g, x_in_stride, x_rot_stride, out_g_str, su_g_str};
      ctx.dispatch(mod_rht_, "htr_w11_woa8_rht128_bf16_to_f16",
                   static_cast<uint32_t>(((N_g / 128) + 7) / 8),
                   static_cast<uint32_t>(tc),
                   8u, rrefs, 3, &rc, sizeof(rc), 256u, 1u, 1u);
    }
    if (tc == 1 && wp.k4 == 16) {
      struct __attribute__((packed)) Woa8GemvDirConsts {
        int32_t N_g, M_g, qw_g_str, x_rot_stride, sc_g_str, sv_g_str, out_stride;
      } dc{N_g, M_g, qw_g_str, x_rot_stride, sc_g_str, sv_g_str, y_row_stride};
      hrx_buffer_ref_t drefs[5] = {
          wp.qweight.ref(), xrot_buf->ref(0), wp.scales.ref(), wp.sv.ref(), y_bf16.ref(ty_off),
      };
      ctx.dispatch(mod_dense_, "htr_w11_woa8_gemv_k16",
                   static_cast<uint32_t>(M_g / 128),
                   1u,
                   8u, drefs, 5, &dc, sizeof(dc), 256u, 1u, 1u);
    } else {
      {
        hrx_buffer_ref_t sk_refs[3] = {wp.qweight.ref(), xrot_buf->ref(0), sk_partial_f32_.ref()};
        Woa8GemvSkMtConsts skc{N_g, M_g, sk, p_per_split, tc, qw_g_str, x_rot_stride};
        ctx.dispatch(mod_dense_, gk,
                     static_cast<uint32_t>(M_g / 128),
                     static_cast<uint32_t>(sk),
                     8u, sk_refs, 3, &skc, sizeof(skc), 256u, 1u, 1u);
      }
      {
        hrx_buffer_ref_t frefs[4] = {
            sk_partial_f32_.ref(), wp.scales.ref(), wp.sv.ref(), y_bf16.ref(ty_off),
        };
        Woa8SkFinalizeConsts fc{M_g, sk, tc, y_row_stride, sc_g_str, sv_g_str};
        ctx.dispatch(mod_dense_, "htr_w11_woa8_sk_finalize",
                     static_cast<uint32_t>(M_g / 128),
                     static_cast<uint32_t>(tc),
                     8u, frefs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
      }
    }
  }
}

void HtrW11Kernels::dequant_linear_bf16(const htr::HrxContext& ctx,
                                        const htr::HrxBuffer& dst_bf16,
                                        const htr::HrxBuffer& qweight, size_t qw_byte_off,
                                        const htr::HrxBuffer& scales, size_t sc_byte_off,
                                        const htr::HrxBuffer& su, size_t su_byte_off,
                                        const htr::HrxBuffer& sv, size_t sv_byte_off,
                                        int M, int N, int k4) const {
  if (!ready_) throw std::runtime_error("HtrW11Kernels::dequant_linear_bf16: not initialized");
  check_k4(k4, "HtrW11Kernels::dequant_linear_bf16");
  if (M <= 0 || N <= 0 || (M % 128) != 0 || (N % 128) != 0) {
    throw std::runtime_error("HtrW11Kernels::dequant_linear_bf16: M and N must be multiples of 128");
  }
  hrx_buffer_ref_t refs[5] = {
      qweight.ref(qw_byte_off),
      scales.ref(sc_byte_off),
      su.ref(su_byte_off),
      sv.ref(sv_byte_off),
      dst_bf16.ref(),
  };
  DequantConsts c{N};
  ctx.dispatch(mod_dense_, dequant_name(k4),
               static_cast<uint32_t>(M / 128),
               static_cast<uint32_t>(N / 128),
               1u, refs, 5, &c, sizeof(c), 256u, 1u, 1u);
}

void HtrW11Kernels::moe_routed_decode(const htr::HrxContext& ctx,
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
                                      float swiglu_limit,
                                      float route_scale,
                                      bool skip_rht_x) const {
  if (!ready_) throw std::runtime_error("HtrW11Kernels::moe_routed_decode: not initialized");
  if (T <= 0 || top_k <= 0) return;
  if (!layer.valid()) {
    throw std::runtime_error("HtrW11Kernels::moe_routed_decode: invalid MoE layer");
  }
  const HtrW11MoePool& w13 = layer.w13;
  const HtrW11MoePool& w2 = layer.w2;
  if ((w13.M % 256) != 0 || (w13.N % 128) != 0 || (w2.M % 256) != 0 ||
      (w2.N % 128) != 0 || w13.M != 2 * w2.N) {
    throw std::runtime_error("HtrW11Kernels::moe_routed_decode: invalid MoE dimensions");
  }
  const size_t need_mid = size_t(T) * size_t(top_k) * size_t(w13.M) * 4u;
  const size_t need_h = size_t(T) * size_t(top_k) * size_t(w2.N) * 2u;
  const size_t need_out = size_t(T) * size_t(top_k) * size_t(w2.M) * 4u;
  if (scratch_mid.size() < need_mid || scratch_h.size() < need_h ||
      scratch_out.size() < need_out) {
    throw std::runtime_error("HtrW11Kernels::moe_routed_decode: scratch buffer too small");
  }

  int32_t w13_x_per_slot = 0;
  if (w13.shared_layer_su) {
    if (scratch_x_rot.size() < size_t(T) * size_t(w13.N) * 2u) {
      throw std::runtime_error("HtrW11Kernels::moe_routed_decode: scratch_x_rot too small");
    }
    if (!skip_rht_x) {
      rht128_bf16(ctx, scratch_x_rot, 0, x_bf16, 0, w13.su, 0, T, w13.N, /*out_f16=*/true);
    }
    w13_x_per_slot = 0;
  } else {
    if (scratch_x_rot.size() < size_t(T) * size_t(top_k) * size_t(w13.N) * 2u) {
      throw std::runtime_error(
          "HtrW11Kernels::moe_routed_decode: scratch_x_rot too small for per-expert su");
    }
    hrx_buffer_ref_t rrefs[4] = {
        x_bf16.ref(), topk_ids_i32.ref(), w13.su.ref(), scratch_x_rot.ref(),
    };
    MoeRhtPerExpConsts rc{w13.N, top_k};
    ctx.dispatch(mod_moe_, "htr_w11_moe_rht128_per_expert_f16",
                 static_cast<uint32_t>(w13.N / 128),
                 static_cast<uint32_t>(top_k),
                 static_cast<uint32_t>(T),
                 rrefs, 4, &rc, sizeof(rc), 32u, 1u, 1u);
    w13_x_per_slot = 1;
  }

  if (is_k3p_layer(layer)) {
    moe_routed_decode_k3p_w13(ctx, x_bf16, layer, topk_ids_i32,
                              scratch_x_rot, scratch_mid, scratch_h,
                              T, top_k, swiglu_limit, /*skip_rht_x=*/true);
    moe_routed_decode_k3p_w2(ctx, y_acc_f32, layer, topk_ids_i32, topk_wts_f32,
                             scratch_h, scratch_out, T, top_k, route_scale);
    return;
  }
  const size_t nslots = size_t(T) * size_t(top_k);
  if (moe_sk_ready_ && T == 1 && moe_sk_partial_) {
    const int sk13 = choose_moe_split_k(w13.M, w13.N, top_k, moe_sk_partial_.size());
    const int sk2 = choose_moe_split_k(w2.M, w2.N, top_k, moe_sk_partial_.size());
    if (sk13 > 1 && sk2 > 1) {
      const int p13 = ((w13.N / 32) + sk13 - 1) / sk13;
      const int p2 = ((w2.N / 32) + sk2 - 1) / sk2;
      static const int soa_moe_sk_wg_env = []() {
        const char* e = std::getenv("DSV41_SOA_MOE_SK");
        int v = (e && *e) ? std::atoi(e) : 0;
        return (v == 1 || v == 2 || v == 4) ? v : 0;
      }();
      const int soa_moe_sk_w13 = soa_moe_sk_wg_env ? soa_moe_sk_wg_env : 2;
      const int soa_moe_sk_w2  = soa_moe_sk_wg_env ? soa_moe_sk_wg_env : 1;
      const int soa_moe_sk_wg = soa_moe_sk_w13;
      static const bool no_b1_dedup = []() {
        const char* e = std::getenv("DSV41_NO_B1_DEDUP");
        return e && *e && std::atoi(e) != 0;
      }();
      const bool use_b1_dedup = !no_b1_dedup && has_soa_moe_dedup_ && top_k == 6 &&
                                b1_plan_off_ && w13.is_soa && w2.is_soa &&
                                (w13.M % 128) == 0 && (w13.N % 256) == 0 &&
                                (w2.M  % 128) == 0 && (w2.N  % 256) == 0;
      if (use_b1_dedup) {
        hrx_buffer_ref_t r13[12] = {
            w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
            topk_ids_i32.ref(), b1_plan_off_.ref(), b1_plan_cnt_.ref(),
            b1_plan_off_.ref(), b1_plan_tk0_.ref(), b1_plan_ng6_.ref(),
            w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
        };
        MoeDedupConsts dc13{w13.M, w13.N, w13_x_per_slot};
        ctx.dispatch(mod_moe_, "htr_w11_soa_moe_dedup_kswitch",
                     static_cast<uint32_t>(w13.M / 128), static_cast<uint32_t>(top_k), 1u,
                     r13, 12, &dc13, sizeof(dc13), 256u, 1u, 1u);
        hrx_buffer_ref_t srefs[4] = {
            scratch_mid.ref(), topk_ids_i32.ref(), w2.su.ref(), scratch_h.ref(),
        };
        MoeSwigluConsts sc{w2.N, top_k, std::bit_cast<uint32_t>(swiglu_limit)};
        ctx.dispatch(mod_moe_, "htr_w11_moe_swiglu_rht128_f16",
                     static_cast<uint32_t>(((w2.N / 128) + 7) / 8),
                     static_cast<uint32_t>(top_k), 1u, srefs, 4, &sc, sizeof(sc), 256u, 1u, 1u);
        hrx_buffer_ref_t r2[12] = {
            w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
            topk_ids_i32.ref(), b1_plan_off_.ref(), b1_plan_cnt_.ref(),
            b1_plan_off_.ref(), b1_plan_off_.ref(), b1_plan_ng6_.ref(),
            w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
        };
        MoeDedupConsts dc2{w2.M, w2.N, 1};
        ctx.dispatch(mod_moe_, "htr_w11_soa_moe_dedup_kswitch",
                     static_cast<uint32_t>(w2.M / 128), static_cast<uint32_t>(top_k), 1u,
                     r2, 12, &dc2, sizeof(dc2), 256u, 1u, 1u);
        hrx_buffer_ref_t crefs[3] = {
            scratch_out.ref(), topk_wts_f32.ref(), y_acc_f32.ref(),
        };
        MoeCombineConsts cc{w2.M, top_k, std::bit_cast<uint32_t>(route_scale)};
        ctx.graph_lanes_end();  // adds to what the shared expert wrote
        ctx.dispatch(mod_moe_, "htr_w11_moe_combine_acc_f32",
                     static_cast<uint32_t>(w2.M / 256), 1u, 1u, crefs, 3, &cc, sizeof(cc), 256u, 1u, 1u);
        return;
      }
      const bool use_soa_w13 = has_soa_moe_ && w13.is_soa && (w13.M % 64) == 0 && (w13.N % 256) == 0 &&
                               (size_t(top_k) * size_t(soa_moe_sk_wg * 4) * size_t(w13.M) * 4u <= moe_sk_partial_.size());
      const int sk13_fin = use_soa_w13 ? (soa_moe_sk_wg * 4) : sk13;
      if (use_soa_w13) {
        const int32_t sk_sh = (soa_moe_sk_wg == 4) ? 4 : ((soa_moe_sk_wg == 2) ? 3 : 2);
        struct { int32_t M, N, sk_shift, x_per_slot; } sc{w13.M, w13.N, sk_sh, w13_x_per_slot};
        hrx_buffer_ref_t refs[5] = {
            w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
            topk_ids_i32.ref(), moe_sk_partial_.ref(),
        };
        ctx.dispatch(mod_moe_, "htr_w11_soa_moe_gemv_kswitch",
                     static_cast<uint32_t>(w13.M / 64),
                     static_cast<uint32_t>(top_k),
                     static_cast<uint32_t>(soa_moe_sk_wg),
                     refs, 5, &sc, sizeof(sc), 128u, 1u, 1u);
      } else {
        hrx_buffer_ref_t refs[5] = {
            w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
            topk_ids_i32.ref(), moe_sk_partial_.ref(),
        };
        MoeGemvSkConsts c{w13.M, w13.N, top_k, sk13, p13, w13_x_per_slot};
        ctx.dispatch(mod_moe_, "htr_w11_moe_gemv_sk",
                     static_cast<uint32_t>(w13.M / 128),
                     static_cast<uint32_t>(top_k),
                     static_cast<uint32_t>(sk13),
                     refs, 5, &c, sizeof(c), 256u, 1u, 1u);
      }
      {
        hrx_buffer_ref_t refs[5] = {
            moe_sk_partial_.ref(), topk_ids_i32.ref(),
            w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
        };
        MoeSkFinalizeConsts c{w13.M, sk13_fin};
        ctx.dispatch(mod_moe_, "htr_w11_moe_sk_finalize",
                     static_cast<uint32_t>(w13.M / 128),
                     static_cast<uint32_t>(top_k),
                     1u, refs, 5, &c, sizeof(c), 32u, 1u, 1u);
      }
      {
        hrx_buffer_ref_t refs[4] = {
            scratch_mid.ref(), topk_ids_i32.ref(), w2.su.ref(), scratch_h.ref(),
        };
        MoeSwigluConsts c{w2.N, top_k, std::bit_cast<uint32_t>(swiglu_limit)};
        ctx.dispatch(mod_moe_, "htr_w11_moe_swiglu_rht128_f16",
                     static_cast<uint32_t>(((w2.N / 128) + 7) / 8),
                     static_cast<uint32_t>(top_k),
                     1u, refs, 4, &c, sizeof(c), 256u, 1u, 1u);
      }
      const bool use_soa_w2 = has_soa_moe_ && w2.is_soa && (w2.M % 64) == 0 && (w2.N % 256) == 0 &&
                              (size_t(top_k) * size_t(soa_moe_sk_w2 * 4) * size_t(w2.M) * 4u <= moe_sk_partial_.size());
      const int sk2_fin = use_soa_w2 ? (soa_moe_sk_w2 * 4) : sk2;
      if (use_soa_w2) {
        const int32_t sk_sh = (soa_moe_sk_w2 == 4) ? 4 : ((soa_moe_sk_w2 == 2) ? 3 : 2);
        struct { int32_t M, N, sk_shift, x_per_slot; } sc{w2.M, w2.N, sk_sh, 1};
        hrx_buffer_ref_t refs[5] = {
            w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
            topk_ids_i32.ref(), moe_sk_partial_.ref(),
        };
        ctx.dispatch(mod_moe_, "htr_w11_soa_moe_gemv_kswitch",
                     static_cast<uint32_t>(w2.M / 64),
                     static_cast<uint32_t>(top_k),
                     static_cast<uint32_t>(soa_moe_sk_w2),
                     refs, 5, &sc, sizeof(sc), 128u, 1u, 1u);
      } else {
        hrx_buffer_ref_t refs[5] = {
            w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
            topk_ids_i32.ref(), moe_sk_partial_.ref(),
        };
        MoeGemvSkConsts c{w2.M, w2.N, top_k, sk2, p2, 1};
        ctx.dispatch(mod_moe_, "htr_w11_moe_gemv_sk",
                     static_cast<uint32_t>(w2.M / 128),
                     static_cast<uint32_t>(top_k),
                     static_cast<uint32_t>(sk2),
                     refs, 5, &c, sizeof(c), 256u, 1u, 1u);
      }
      {
        hrx_buffer_ref_t refs[5] = {
            moe_sk_partial_.ref(), topk_ids_i32.ref(),
            w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
        };
        MoeSkFinalizeConsts c{w2.M, sk2_fin};
        ctx.dispatch(mod_moe_, "htr_w11_moe_sk_finalize",
                     static_cast<uint32_t>(w2.M / 128),
                     static_cast<uint32_t>(top_k),
                     1u, refs, 5, &c, sizeof(c), 32u, 1u, 1u);
      }
      {
        hrx_buffer_ref_t refs[3] = {
            scratch_out.ref(), topk_wts_f32.ref(), y_acc_f32.ref(),
        };
        MoeCombineConsts c{w2.M, top_k, std::bit_cast<uint32_t>(route_scale)};
        ctx.graph_lanes_end();  // adds to what the shared expert wrote
        ctx.dispatch(mod_moe_, "htr_w11_moe_combine_acc_f32",
                     static_cast<uint32_t>(w2.M / 256),
                     1u, 1u, refs, 3, &c, sizeof(c), 256u, 1u, 1u);
      }
      return;
    }
  }
  if (moe_dedup_ready_ && T >= 2 && w13.E <= kPlanMaxE && nslots <= kPlanMaxSlots) {
    const uint32_t limit_bits = std::bit_cast<uint32_t>(swiglu_limit);
    const uint32_t route_scale_bits = std::bit_cast<uint32_t>(route_scale);
    {
      hrx_buffer_ref_t prefs[7] = {
          topk_ids_i32.ref(),
          plan_grp_e_.ref(),
          plan_grp_off_.ref(),
          plan_grp_cnt_.ref(),
          plan_sorted_sl_.ref(),
          plan_sorted_tk_.ref(),
          plan_num_grp_.ref(),
      };
      MoePlanConsts pc{T, top_k, w13.E, 3};
      ctx.dispatch(mod_moe_, "htr_w11_moe_plan_gpu",
                   1u, 1u, 1u, prefs, 7, &pc, sizeof(pc), 512u, 1u, 1u);
    }

    const uint32_t max_g = std::min(
        static_cast<uint32_t>(nslots),
        static_cast<uint32_t>((size_t(7) * size_t(w13.E) + nslots + 7u) / 8u));
    const int sk_dedup = moe_dedup_sk_override();
    const size_t need_sk_bytes = nslots * size_t(sk_dedup) * size_t(std::max(w13.M, w2.M)) * 4u;
    const bool use_soa_dedup_w13 = has_soa_moe_dedup_ && w13.is_soa && (w13.M % 128) == 0 && (w13.N % 256) == 0;
    const bool use_soa_dedup_w2  = has_soa_moe_dedup_ && w2.is_soa  && (w2.M  % 128) == 0 && (w2.N  % 256) == 0;
    const bool use_dedup_sk = (!use_soa_dedup_w13 && !use_soa_dedup_w2 &&
                               sk_dedup == 2 && moe_sk_ready_ && T >= 2 && T <= 12 &&
                               moe_sk_partial_ && need_sk_bytes <= moe_sk_partial_.size());

    if (use_dedup_sk) {
      const int p13 = ((w13.N / 32) + sk_dedup - 1) / sk_dedup;
      hrx_buffer_ref_t refs[10] = {
          w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
          plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
          plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
          moe_sk_partial_.ref(),
      };
      MoeDedupSkConsts dc{w13.M, w13.N, sk_dedup, p13, w13_x_per_slot};
      ctx.dispatch(mod_moe_, "htr_w11_moe_dedup_sk_kswitch",
                   static_cast<uint32_t>(w13.M / 128), max_g, static_cast<uint32_t>(sk_dedup),
                   refs, 10, &dc, sizeof(dc), 256u, 1u, 1u);
      hrx_buffer_ref_t frefs[5] = {
          moe_sk_partial_.ref(), topk_ids_i32.ref(),
          w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
      };
      MoeSkFinalizeConsts fc{w13.M, sk_dedup};
      ctx.dispatch(mod_moe_, "htr_w11_moe_sk_finalize",
                   static_cast<uint32_t>(w13.M / 128), static_cast<uint32_t>(nslots), 1u,
                   frefs, 5, &fc, sizeof(fc), 32u, 1u, 1u);
    } else {
      hrx_buffer_ref_t refs[12] = {
          w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
          plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
          plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
          w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
      };
      MoeDedupConsts dc{w13.M, w13.N, w13_x_per_slot};
      ctx.dispatch(mod_moe_, use_soa_dedup_w13 ? "htr_w11_soa_moe_dedup_kswitch" : "htr_w11_moe_dedup_kswitch",
                   static_cast<uint32_t>(w13.M / 128), max_g, 1u,
                   refs, 12, &dc, sizeof(dc), use_soa_dedup_w13 ? 256u : 256u, 1u, 1u);
    }
    {
      hrx_buffer_ref_t refs[4] = {
          scratch_mid.ref(), topk_ids_i32.ref(), w2.su.ref(), scratch_h.ref(),
      };
      MoeSwigluConsts sc{w2.N, top_k, limit_bits};
      ctx.dispatch(mod_moe_, "htr_w11_moe_swiglu_rht128_f16",
                   static_cast<uint32_t>(((w2.N / 128) + 7) / 8),
                   static_cast<uint32_t>(top_k),
                   static_cast<uint32_t>(T),
                   refs, 4, &sc, sizeof(sc), 256u, 1u, 1u);
    }
    if (use_dedup_sk) {
      const int p2 = ((w2.N / 32) + sk_dedup - 1) / sk_dedup;
      hrx_buffer_ref_t refs[10] = {
          w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
          plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
          plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
          moe_sk_partial_.ref(),
      };
      MoeDedupSkConsts dc{w2.M, w2.N, sk_dedup, p2, 1};
      ctx.dispatch(mod_moe_, "htr_w11_moe_dedup_sk_kswitch",
                   static_cast<uint32_t>(w2.M / 128), max_g, static_cast<uint32_t>(sk_dedup),
                   refs, 10, &dc, sizeof(dc), 256u, 1u, 1u);
      hrx_buffer_ref_t frefs[5] = {
          moe_sk_partial_.ref(), topk_ids_i32.ref(),
          w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
      };
      MoeSkFinalizeConsts fc{w2.M, sk_dedup};
      ctx.dispatch(mod_moe_, "htr_w11_moe_sk_finalize",
                   static_cast<uint32_t>(w2.M / 128), static_cast<uint32_t>(nslots), 1u,
                   frefs, 5, &fc, sizeof(fc), 32u, 1u, 1u);
    } else {
      hrx_buffer_ref_t refs[12] = {
          w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
          plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
          plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
          w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
      };
      MoeDedupConsts dc{w2.M, w2.N, 1};
      ctx.dispatch(mod_moe_, use_soa_dedup_w2 ? "htr_w11_soa_moe_dedup_kswitch" : "htr_w11_moe_dedup_kswitch",
                   static_cast<uint32_t>(w2.M / 128), max_g, 1u,
                   refs, 12, &dc, sizeof(dc), use_soa_dedup_w2 ? 256u : 256u, 1u, 1u);
    }
    {
      hrx_buffer_ref_t refs[3] = {
          scratch_out.ref(), topk_wts_f32.ref(), y_acc_f32.ref(),
      };
      MoeCombineConsts cc{w2.M, top_k, route_scale_bits};
      ctx.graph_lanes_end();  // adds to what the shared expert wrote
      ctx.dispatch(mod_moe_, "htr_w11_moe_combine_acc_f32",
                   static_cast<uint32_t>(w2.M / 256),
                   static_cast<uint32_t>(T),
                   1u, refs, 3, &cc, sizeof(cc), 256u, 1u, 1u);
    }
    return;
  }

  {
    hrx_buffer_ref_t refs[7] = {
        w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
        topk_ids_i32.ref(), w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
    };
    MoeGemvConsts c{w13.M, w13.N, top_k, w13_x_per_slot};
    ctx.dispatch(mod_moe_, "htr_w11_moe_gemv",
                 static_cast<uint32_t>(w13.M / 128),
                 static_cast<uint32_t>(top_k),
                 static_cast<uint32_t>(T),
                 refs, 7, &c, sizeof(c), 256u, 1u, 1u);
  }
  {
    hrx_buffer_ref_t refs[4] = {
        scratch_mid.ref(), topk_ids_i32.ref(), w2.su.ref(), scratch_h.ref(),
    };
    MoeSwigluConsts c{w2.N, top_k, std::bit_cast<uint32_t>(swiglu_limit)};
    ctx.dispatch(mod_moe_, "htr_w11_moe_swiglu_rht128_f16",
                 static_cast<uint32_t>(((w2.N / 128) + 7) / 8),
                 static_cast<uint32_t>(top_k),
                 static_cast<uint32_t>(T),
                 refs, 4, &c, sizeof(c), 256u, 1u, 1u);
  }
  {
    hrx_buffer_ref_t refs[7] = {
        w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
        topk_ids_i32.ref(), w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
    };
    MoeGemvConsts c{w2.M, w2.N, top_k, 1};
    ctx.dispatch(mod_moe_, "htr_w11_moe_gemv",
                 static_cast<uint32_t>(w2.M / 128),
                 static_cast<uint32_t>(top_k),
                 static_cast<uint32_t>(T),
                 refs, 7, &c, sizeof(c), 256u, 1u, 1u);
  }
  {
    hrx_buffer_ref_t refs[3] = {
        scratch_out.ref(), topk_wts_f32.ref(), y_acc_f32.ref(),
    };
    MoeCombineConsts c{w2.M, top_k, std::bit_cast<uint32_t>(route_scale)};
    ctx.graph_lanes_end();  // adds to what the shared expert wrote
    ctx.dispatch(mod_moe_, "htr_w11_moe_combine_acc_f32",
                 static_cast<uint32_t>(w2.M / 256),
                 static_cast<uint32_t>(T),
                 1u, refs, 3, &c, sizeof(c), 256u, 1u, 1u);
  }
}

bool HtrW11Kernels::can_fuse_inv_rope(const HtrW11Woa8Packed& wp, int T) const {
  if (wp.k4 != 16 || (wp.N_g & 511) != 0 || force_f16_woa8_) return false;
  return iu8_dense_enabled() ? has_woa8_inv_rope_ && use_iu8_dense() && T >= 128
                             : wp.is_soa && (wp.M_g % 256) == 0 && (prefill_kernels_ || T >= f16_dense_min_t());
}

bool HtrW11Kernels::woa_8group_packed_inv_rope_batch(const htr::HrxContext& ctx, const htr::HrxBuffer& y_bf16,
                                                    const htr::HrxBuffer& x_bf16, const HtrW11Woa8Packed& wp,
                                                    const htr::HrxBuffer& scratch_x, const htr::HrxBuffer& rope_cos_f32,
                                                    const htr::HrxBuffer& rope_sin_f32, int T,
                                                    const std::vector<RopeSpan>& spans) const {
  return !iu8_dense_enabled() && can_fuse_inv_rope(wp, T) &&
         woa8_f16_blocks(ctx, y_bf16, x_bf16, wp, scratch_x, T, 8 * wp.N_g, 8 * wp.M_g, &rope_cos_f32, &rope_sin_f32, spans);
}

bool HtrW11Kernels::prefill_uses_int8() const { return iu8_dense_enabled() || iu8_moe_enabled(); }

bool HtrW11Kernels::use_iu8_dense() const {
  return iu8_ready_ && iu8_dense_enabled() && !force_f16_dense_ && !force_f16_woa8_;
}

void HtrW11Kernels::swiglu_rht128_f16(const htr::HrxContext& ctx,
                                      const htr::HrxBuffer& out_f16,
                                      const htr::HrxBuffer& gate_f32,
                                      const htr::HrxBuffer& up_f32,
                                      const htr::HrxBuffer& su,
                                      int T, int N, float limit) const {
  if (!ready_ || !has_swiglu_rht128_f16_ || T <= 0 || (N % 128) != 0) {
    throw std::runtime_error("HtrW11Kernels::swiglu_rht128_f16: unsupported state/shape");
  }
  uint32_t lim_bits = 0;
  std::memcpy(&lim_bits, &limit, sizeof(lim_bits));
  struct __attribute__((packed)) C { int32_t N; uint32_t limit_bits; } c{N, lim_bits};
  hrx_buffer_ref_t refs[4] = {gate_f32.ref(), up_f32.ref(), su.ref(), out_f16.ref()};
  ctx.dispatch(mod_rht_, "htr_w11_swiglu_rht128_f16",
               static_cast<uint32_t>(((N / 128) + 7) / 8), static_cast<uint32_t>(T), 1u,
               refs, 4, &c, sizeof(c), 256u, 1u, 1u);
}

void HtrW11Kernels::rht128_multi_su_2_f16(const htr::HrxContext& ctx,
                                          const htr::HrxBuffer& x_bf16, size_t x_off,
                                          const htr::HrxBuffer& su0, const htr::HrxBuffer& out0, size_t out0_off,
                                          const htr::HrxBuffer& su1, const htr::HrxBuffer& out1, size_t out1_off,
                                          int T, int N) const {
  if (!ready_ || !has_multi_su_f16_ || N != 5120 || T <= 0) {
    throw std::runtime_error("HtrW11Kernels::rht128_multi_su_2_f16: unsupported state/shape");
  }
  const int32_t N_i32 = N;
  hrx_buffer_ref_t refs[5] = {
      x_bf16.ref(x_off), su0.ref(), out0.ref(out0_off), su1.ref(), out1.ref(out1_off),
  };
  ctx.dispatch(mod_rht_, "htr_w11_rht128_multi_su_2_bf16_to_f16",
               static_cast<uint32_t>(((N / 128) + 7) / 8), static_cast<uint32_t>(T), 1u, refs, 5, &N_i32, sizeof(N_i32), 256u, 1u, 1u);
}

void HtrW11Kernels::rht128_multi_su_3_f16(const htr::HrxContext& ctx,
                                          const htr::HrxBuffer& x_bf16, size_t x_off,
                                          const htr::HrxBuffer& su0, const htr::HrxBuffer& out0, size_t out0_off,
                                          const htr::HrxBuffer& su1, const htr::HrxBuffer& out1, size_t out1_off,
                                          const htr::HrxBuffer& su2, const htr::HrxBuffer& out2, size_t out2_off,
                                          int T, int N) const {
  if (!ready_ || !has_multi_su_f16_ || N != 5120 || T <= 0) {
    throw std::runtime_error("HtrW11Kernels::rht128_multi_su_3_f16: unsupported state/shape");
  }
  const int32_t N_i32 = N;
  hrx_buffer_ref_t refs[7] = {
      x_bf16.ref(x_off),
      su0.ref(), out0.ref(out0_off),
      su1.ref(), out1.ref(out1_off),
      su2.ref(), out2.ref(out2_off),
  };
  ctx.dispatch(mod_rht_, "htr_w11_rht128_multi_su_3_bf16_to_f16",
               static_cast<uint32_t>(((N / 128) + 7) / 8), static_cast<uint32_t>(T), 1u, refs, 7, &N_i32, sizeof(N_i32), 256u, 1u, 1u);
}

void HtrW11Kernels::dual_dense_linear_prequant_f16(const htr::HrxContext& ctx,
                                                   const htr::HrxBuffer& yA, size_t yA_off,
                                                   const htr::HrxBuffer& xA_f16, size_t xA_off,
                                                   const HtrW11Linear& wA,
                                                   const htr::HrxBuffer& yB, size_t yB_off,
                                                   const htr::HrxBuffer& xB_f16, size_t xB_off,
                                                   const HtrW11Linear& wB,
                                                   int T, bool out_bf16) const {
  const size_t elem_bytes = out_bf16 ? 2u : 4u;
  struct __attribute__((packed)) DualT16C { int32_t T, M_A, M_B, N, out_bf16, m_blks_A; };
  for (int t0 = 0; t0 < T; t0 += 16) {
    const int tc = std::min(16, T - t0);
    const size_t txA = xA_off + size_t(t0) * size_t(wA.N) * 2u;
    const size_t txB = xB_off + size_t(t0) * size_t(wB.N) * 2u;
    const size_t tyA = yA_off + size_t(t0) * size_t(wA.M) * elem_bytes;
    const size_t tyB = yB_off + size_t(t0) * size_t(wB.M) * elem_bytes;
    hrx_buffer_ref_t rf[10] = {
        wA.qweight.ref(), xA_f16.ref(txA), wA.scales.ref(), wA.sv.ref(), yA.ref(tyA),
        wB.qweight.ref(), xB_f16.ref(txB), wB.scales.ref(), wB.sv.ref(), yB.ref(tyB),
    };
    static const bool no_dual_ks4 = []() {
      const char* e = std::getenv("DSV41_NO_DUAL_KS4");
      return e && *e && std::atoi(e) != 0;
    }();
    const char* sym = "htr_w11_dual_qraw_wmma_t16_soa_k16";
    uint32_t wg_sz = 256u;
    if (wA.k4 == 20 && wB.k4 == 20 && has_dual_soa_k20_t16_ks4_) {
      sym = "htr_w11_dual_qraw_wmma_t16_soa_k20_ks4";
      wg_sz = 1024u;
    } else if (!no_dual_ks4 && wA.k4 == 16 && wB.k4 == 16 && has_dual_soa_k16_t16_ks4_) {
      sym = "htr_w11_dual_qraw_wmma_t16_soa_k16_ks4";
      wg_sz = 1024u;
    }
    DualT16C dc{tc, wA.M, wB.M, wA.N, out_bf16 ? 1 : 0, wA.M / 128};
    ctx.dispatch(mod_dense_, sym,
                 1u, static_cast<uint32_t>((wA.M + wB.M) / 128), 1u,
                 rf, 10, &dc, sizeof(dc), wg_sz, 1u, 1u);
  }
}

void HtrW11Kernels::dense_linear_prequant_f16(const htr::HrxContext& ctx,
                                              const htr::HrxBuffer& y, size_t y_off,
                                              const htr::HrxBuffer& x_f16, size_t x_off,
                                              const HtrW11Linear& w,
                                              int T, bool out_bf16) const {
  if (!ready_ || T <= 0 || !sk_partial_f32_) {
    throw std::runtime_error("HtrW11Kernels::dense_linear_prequant_f16: unsupported state");
  }
  if (dense_f16_blocks_prequant(ctx, y, y_off, x_f16, x_off, w, T, out_bf16)) return;
  const size_t elem_bytes = out_bf16 ? 2u : 4u;
  const bool pq_gv_ok = w.is_soa && ((w.k4 == 20 && has_soa_k20_) || (w.k4 == 16 && has_soa_k16_));
  const bool pq_t16_ok = w.is_soa && ((w.k4 == 20 && has_soa_k20_t16_) || (w.k4 == 16 && has_soa_k16_t16_));
  if (pq_gv_ok && (w.M % 64) == 0 && (w.N % 128) == 0) {
    const int mt = w.M / 16;
    const int ng = (w.N / 16) / 8;
    const int nps = (ng + 3) / 4;
    const size_t sk1_tok_b = size_t(w.M) * 4u;
    static const bool no_wob_t16_pq = []() {
      const char* e = std::getenv("DSV41_NO_WOB_T16");
      return e && *e && std::atoi(e) != 0;
    }();
    static const int t16_min_t_pq_env = []() { const char* e = std::getenv("DSV41_T16_MIN_T"); return (e && *e) ? std::max(1, std::atoi(e)) : 0; }();
    const int t16_min_t_pq = (t16_min_t_pq_env > 0) ? t16_min_t_pq_env : t16_min_t_default_;
    const bool wob_t16_pq = !no_wob_t16_pq && (w.k4 == 20 && w.M == 5120 && w.N >= 8192 && T >= t16_min_t_pq && T < 128);
    const bool use_pq_t16 = pq_t16_ok && (w.M % 128) == 0 &&
                            (wob_t16_pq || (T >= t16_min_t_pq && T < 128 && ((w.k4 == 16) || (w.N < 8192) || (T >= 16))));
    if (use_pq_t16) {
      static const bool no_ks4_pq = []() {
        const char* e = std::getenv("DSV41_NO_T16_KS4");
        return e && *e && std::atoi(e) != 0;
      }();
      const bool use_ks4 = !no_ks4_pq && (w.N >= 256) &&
                           ((w.k4 == 20 && has_soa_k20_t16_ks4_) ||
                            (w.k4 == 16 && has_soa_k16_t16_ks4_ && T >= 4));
      const bool use_ks2 = !no_ks4_pq && !use_ks4 && (w.k4 == 16 && has_soa_k16_t16_ks2_ && w.N >= 128);
      const char* t16_k = (w.k4 == 16)
          ? (use_ks4 ? "htr_w11_qraw_wmma_t16_soa_k16_ks4"
                     : (use_ks2 ? "htr_w11_qraw_wmma_t16_soa_k16_ks2" : "htr_w11_qraw_wmma_t16_soa_k16"))
          : (use_ks4 ? "htr_w11_qraw_wmma_t16_soa_k20_ks4" : "htr_w11_qraw_wmma_t16_soa_k20");
      const uint32_t tpw = use_ks4 ? 1024u : (use_ks2 ? 512u : 256u);
      for (int t0 = 0; t0 < T; t0 += 16) {
        const int tc = std::min(16, T - t0);
        const size_t tx_off = x_off + size_t(t0) * size_t(w.N) * 2u;
        const size_t ty_off = y_off + size_t(t0) * size_t(w.M) * elem_bytes;
        hrx_buffer_ref_t rf[5] = {w.qweight.ref(), x_f16.ref(tx_off), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
        QrawWmmaConsts qc{tc, w.M, w.N, w.M, out_bf16 ? 1 : 0};
        ctx.dispatch(mod_dense_, t16_k, 1u, static_cast<uint32_t>(w.M / 128), 1u,
                     rf, 5, &qc, sizeof(qc), tpw, 1u, 1u);
      }
      return;
    }
    static const bool use_b1_w1_epi_pq = []() {
      const char* no = std::getenv("DSV41_NO_B1_W1_EPI");
      if (no && *no && std::atoi(no) != 0) return false;
      const char* e = std::getenv("DSV41_USE_B1_W1_EPI");
      return e && *e && std::atoi(e) != 0;
    }();
    if (T == 1 && has_b1_w1_epi_ && use_b1_w1_epi_pq && w.M < 100000 && (w.M % 128) == 0 &&
        (w.k4 == 16 || w.k4 == 20)) {
      const char* kw = (w.k4 == 16) ? "htr_w11_soa_gemv_k16_w1_epi_s" : "htr_w11_soa_gemv_k20_w1_epi_s";
      hrx_buffer_ref_t wr[5] = {w.qweight.ref(), x_f16.ref(x_off), w.scales.ref(), w.sv.ref(), y.ref(y_off)};
      struct __attribute__((packed)) W1C { int32_t M, N, os, bf16; } wc{w.M, w.N, w.M, out_bf16 ? 1 : 0};
      ctx.dispatch(mod_b1_ring4_, kw, static_cast<uint32_t>(w.M / 128), 1u, 1u,
                   wr, 5, &wc, sizeof(wc), 64u, 1u, 1u);
      return;
    }
    const char* w4_nt_k = (w.k4 == 16) ? "htr_w11_soa_gemv_k16_w4_nt" : "htr_w11_soa_gemv_k20_w4_nt";
    const char* w4_m4_k = (w.k4 == 16) ? "htr_w11_soa_gemv_k16_w4_m4" : "htr_w11_soa_gemv_k20_w4_m4";
    const char* m16_k = (w.k4 == 16) ? "htr_w11_soa_gemv_k16_m16" : "htr_w11_soa_gemv_k20_m16";
    const bool has_m16_k = (w.k4 == 16) ? has_soa_k16_m16_ : has_soa_k20_m16_;
    const int m16_min_t = (w.M >= 5120 && w.N >= 8192) ? 4 : 5;
    if (T >= m16_min_t && has_m16_k && sk_partial_f32_.size() >= 16u * sk1_tok_b) {
      for (int t0 = 0; t0 < T; t0 += 16) {
        const int tc = std::min(16, T - t0);
        const size_t tx_off = x_off + size_t(t0) * size_t(w.N) * 2u;
        const size_t ty_off = y_off + size_t(t0) * size_t(w.M) * elem_bytes;
        hrx_buffer_ref_t rf[3] = {w.qweight.ref(), x_f16.ref(tx_off), sk_partial_f32_.ref()};
        struct __attribute__((packed)) SC16 { int32_t M, N, cnt_t; } sc{w.M, w.N, tc};
        ctx.dispatch(mod_dense_, m16_k,
                     static_cast<uint32_t>(mt / 4), 1u, 1u,
                     rf, 3, &sc, sizeof(sc), 128u, 1u, 1u);
        {
          hrx_buffer_ref_t fin_refs[4] = {
              sk_partial_f32_.ref(), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
          SkFinalizeConsts fc{w.M, 1, w.M, out_bf16 ? 1 : 0};
          ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                       static_cast<uint32_t>(w.M / 128), static_cast<uint32_t>(tc), 1u,
                       fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
        }
      }
      return;
    }
    const size_t one_tok_part_b = size_t(4) * size_t(w.M) * 4u;
    const int max_tc = (sk_partial_f32_.size() >= 4u * one_tok_part_b) ? 4 :
                       ((sk_partial_f32_.size() >= one_tok_part_b) ? 1 : 0);
    if (max_tc > 0) {
      for (int t0 = 0; t0 < T; t0 += max_tc) {
        const int tc = std::min(max_tc, T - t0);
        const size_t tx_off = x_off + size_t(t0) * size_t(w.N) * 2u;
        const size_t ty_off = y_off + size_t(t0) * size_t(w.M) * elem_bytes;
        hrx_buffer_ref_t rf[3] = {w.qweight.ref(), x_f16.ref(tx_off), sk_partial_f32_.ref()};
        if (tc == 1) {
          static const bool no_dsk = []() {
            const char* e = std::getenv("DSV41_NO_DENSE_SK");
            return e && *e && std::atoi(e) != 0;
          }();
          int sk_wg = 1;
          if (!no_dsk && w.M <= 5120) {
            if (w.N >= 8192) sk_wg = 8;
            else if (w.M <= 1280) sk_wg = 4;
            else sk_wg = 2;
            while (sk_wg > 1 && size_t(sk_wg * 4) * size_t(w.M) * 4u > sk_partial_f32_.size()) {
              sk_wg /= 2;
            }
          }
          const int nps_k = (ng + sk_wg * 4 - 1) / (sk_wg * 4);
          const int n_act = (ng + nps_k - 1) / nps_k;
          struct __attribute__((packed)) SC { int32_t M, N, nps; } sc{w.M, w.N, nps_k};
          ctx.dispatch(mod_dense_, w4_nt_k,
                       static_cast<uint32_t>(mt / 4), 1u, static_cast<uint32_t>(sk_wg),
                       rf, 3, &sc, sizeof(sc), 128u, 1u, 1u);
          hrx_buffer_ref_t fin_refs[4] = {sk_partial_f32_.ref(), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
          SkFinalizeConsts fc{w.M, n_act, w.M, out_bf16 ? 1 : 0};
          ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                       static_cast<uint32_t>(w.M / 128), 1u, 1u,
                       fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
        } else {
          struct __attribute__((packed)) SC4 { int32_t M, N, nps, cnt_t; } sc{w.M, w.N, nps, tc};
          ctx.dispatch(mod_dense_, w4_m4_k,
                       static_cast<uint32_t>(mt / 4), 1u, 1u,
                       rf, 3, &sc, sizeof(sc), 128u, 1u, 1u);
          {
            hrx_buffer_ref_t fin_refs[4] = {
                sk_partial_f32_.ref(), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
            SkFinalizeConsts fc{w.M, 4, w.M, out_bf16 ? 1 : 0};
            ctx.dispatch(mod_dense_, "htr_w11_sk_finalize",
                         static_cast<uint32_t>(w.M / 128), static_cast<uint32_t>(tc), 1u,
                         fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
          }
        }
      }
      return;
    }
  }
  if (fused_wmma_ready_ && T >= 9 && T <= 32 && (w.k4 == 16 || w.k4 == 20) && !no_qraw_t16_override()) {
    hrx_buffer_ref_t refs[5] = {w.qweight.ref(), x_f16.ref(x_off), w.scales.ref(), w.sv.ref(), y.ref(y_off)};
    QrawWmmaConsts qc{T, w.M, w.N, w.M, out_bf16 ? 1 : 0};
    ctx.dispatch(mod_dense_, qraw_wmma_t16_name(w.k4), static_cast<uint32_t>((T + 15) / 16),
                 static_cast<uint32_t>(w.M / 128), 1u, refs, 5, &qc, sizeof(qc), 256u, 1u, 1u);
    return;
  }
  const std::string sk_mt_k = gemv_sk_mT_name(w.k4);
  const std::string sk_1_k = gemv_sk_name(w.k4);
  const std::string gv_k = gemv_name(w.k4);
  for (int t0 = 0; t0 < T; t0 += 8) {
    const int tc = std::min(8, T - t0);
    const size_t tx_off = x_off + size_t(t0) * size_t(w.N) * 2u;
    const size_t ty_off = y_off + size_t(t0) * size_t(w.M) * elem_bytes;
    const int sk_mt = choose_split_k_mT(w.M, w.N, tc, sk_partial_f32_.size());
    const bool use_direct_gemv1 =
        (tc == 1 && sk_mt == 1 && (w.k4 == 16 || w.k4 == 20) && !force_sk1_override());
    if (sk_mt >= 1 && !use_direct_gemv1) {
      const int total_pairs = w.N / 32;
      const int p_per_split = (total_pairs + sk_mt - 1) / sk_mt;
      hrx_buffer_ref_t sk_refs[3] = {w.qweight.ref(), x_f16.ref(tx_off), sk_partial_f32_.ref()};
      if (tc == 1) {
        GemvSkConsts skc{w.N, w.M, sk_mt, p_per_split};
        ctx.dispatch(mod_dense_, sk_1_k, static_cast<uint32_t>(w.M / 128), 1u,
                     static_cast<uint32_t>(sk_mt), sk_refs, 3, &skc, sizeof(skc), 256u, 1u, 1u);
      } else {
        GemvSkMtConsts skc{w.N, w.M, sk_mt, p_per_split, tc};
        ctx.dispatch(mod_dense_, sk_mt_k, static_cast<uint32_t>(w.M / 128), 1u,
                     static_cast<uint32_t>(sk_mt), sk_refs, 3, &skc, sizeof(skc), 256u, 1u, 1u);
      }
      hrx_buffer_ref_t fin_refs[4] = {sk_partial_f32_.ref(), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
      SkFinalizeConsts fc{w.M, sk_mt, w.M, out_bf16 ? 1 : 0};
      ctx.dispatch(mod_dense_, "htr_w11_sk_finalize", static_cast<uint32_t>(w.M / 128),
                   static_cast<uint32_t>(tc), 1u, fin_refs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
    } else {
      hrx_buffer_ref_t refs[5] = {w.qweight.ref(), x_f16.ref(tx_off), w.scales.ref(), w.sv.ref(), y.ref(ty_off)};
      GemvConsts c{w.N, w.M, out_bf16 ? 1 : 0};
      ctx.dispatch(mod_dense_, gv_k, static_cast<uint32_t>(w.M / 128),
                   static_cast<uint32_t>(tc), 1u, refs, 5, &c, sizeof(c), 256u, 1u, 1u);
    }
  }
}

void HtrW11Kernels::woa_8group_packed_inv_rope(const htr::HrxContext& ctx,
                                              const htr::HrxBuffer& y_bf16,
                                              const htr::HrxBuffer& x_bf16,
                                              const HtrW11Woa8Packed& wp,
                                              const htr::HrxBuffer& scratch_x,
                                              const htr::HrxBuffer& scratch_y,
                                              const htr::HrxBuffer& rope_cos_f32,
                                              const htr::HrxBuffer& rope_sin_f32,
                                              int T, int start_pos,
                                              int x_in_stride_override,
                                              int y_row_stride_override) const {
  if (T <= 0) return;
  if (woa8_f16_blocks(ctx, y_bf16, x_bf16, wp, scratch_x, T, x_in_stride_override > 0 ? x_in_stride_override : 8 * wp.N_g,
                      y_row_stride_override > 0 ? y_row_stride_override : 8 * wp.M_g, &rope_cos_f32, &rope_sin_f32, {{0, T, start_pos}})) return;
  if (!ready_ || !woa8_ready_ || !iu8_ready_ || !has_woa8_inv_rope_ ||
      !iu8_dense_enabled() || !wp.valid() || wp.k4 != 16 || (wp.N_g & 511) != 0) {
    throw std::runtime_error("HtrW11Kernels::woa_8group_packed_inv_rope: unsupported config");
  }
  const int32_t M_g = wp.M_g;
  const int32_t N_g = wp.N_g;
  const int32_t x_in_stride = (x_in_stride_override > 0) ? x_in_stride_override : (8 * N_g);
  const int32_t y_row_stride = (y_row_stride_override > 0) ? y_row_stride_override : (8 * M_g);
  const int32_t i8_stride = N_g + 256;
  const size_t row_bytes_x = size_t(x_in_stride) * 2u;
  const size_t row_bytes_y = size_t(y_row_stride) * 2u;
  const size_t cap_bytes = scratch_x.size();
  const int32_t qw_g_str = static_cast<int32_t>(wp.group_qw_bytes);
  const int32_t sc_g_str = static_cast<int32_t>(wp.group_sc_bytes);
  const int32_t sv_g_str = static_cast<int32_t>(wp.group_sv_bytes);
  const int32_t su_g_str = static_cast<int32_t>(wp.group_su_bytes);

  int tc_max = static_cast<int>(cap_bytes / (size_t(8) * size_t(i8_stride)));
  if (tc_max >= 128) tc_max &= ~127;
  if (tc_max > 16384) tc_max = 16384;
  if (static_cast<size_t>(8) * static_cast<size_t>(tc_max) > kIu8MetaElems) {
    tc_max = static_cast<int>(kIu8MetaElems / 8u) & ~127;
  }
  if (tc_max < 128) {
    throw std::runtime_error("HtrW11Kernels::woa_8group_packed_inv_rope: scratch_x too small");
  }
  (void)scratch_y;

  for (int t0 = 0; t0 < T; t0 += tc_max) {
    const int tc = std::min(T - t0, tc_max);
    const size_t tx_off = size_t(t0) * row_bytes_x;
    const size_t ty_off = size_t(t0) * row_bytes_y;
    const int32_t out_g_str_i8 = tc * i8_stride;
    {
      hrx_buffer_ref_t rrefs[7] = {
          x_bf16.ref(tx_off), wp.su.ref(), scratch_x.ref(0),
          iu8_ascale_.ref(), iu8_abias_.ref(),
          rope_cos_f32.ref(), rope_sin_f32.ref(),
      };
      Woa8Rht128InvRopeConsts rc{N_g, x_in_stride, i8_stride, out_g_str_i8, su_g_str, tc, start_pos + t0};
      ctx.dispatch(mod_rht_, "htr_w11_woa8_inv_rope_rht128_bf16_to_i8",
                   1u, static_cast<uint32_t>(tc), 8u,
                   rrefs, 7, &rc, sizeof(rc), 256u, 1u, 1u);
    }
    {
      hrx_buffer_ref_t qrefs[7] = {
          wp.qweight.ref(), scratch_x.ref(0),
          iu8_ascale_.ref(), iu8_abias_.ref(),
          wp.scales.ref(), wp.sv.ref(), y_bf16.ref(ty_off),
      };
      Woa8QrawWmmaConsts qc{tc, M_g, N_g, i8_stride, y_row_stride, qw_g_str, sc_g_str, sv_g_str};
      const bool use_t256 = t256_dense_enabled() && tc >= 512 &&
                            ((tc + 255) / 256) * (M_g / 128) * 8 >= 160;
      const uint32_t nx_t = static_cast<uint32_t>((tc + 127) / 128);
      const uint32_t nx_t256 = static_cast<uint32_t>((tc + 255) / 256);
      const uint32_t gx = use_t256 ? static_cast<uint32_t>(M_g / 128) * 2u
                                   : (tc < 512 ? static_cast<uint32_t>(M_g / 128) : static_cast<uint32_t>(M_g / 128) * 4u);
      const uint32_t gy = use_t256 ? (nx_t256 + 1u) / 2u
                                   : (tc < 512 ? nx_t : (nx_t + 3u) / 4u);
      ctx.dispatch(mod_dense_, (wp.is_soa && has_woa8_soa_pf_) ? (use_t256 ? "htr_w11_woa8_qraw_wmma_t256_iu8_soa_k16" : "htr_w11_woa8_qraw_wmma_t128_iu8_soa_k16") : (use_t256 ? "htr_w11_woa8_qraw_wmma_t256_iu8_k16" : "htr_w11_woa8_qraw_wmma_t128_iu8_k16"),
                   gx, gy, 8u, qrefs, 7, &qc, sizeof(qc), 512u, 1u, 1u);
    }
  }
}

bool HtrW11Kernels::use_packed_f16_moe(const HtrW11MoeLayer& layer) const {
  if (is_k3p_layer(layer) && has_moe_k3p_f16_) return layer.w13.shared_layer_su;
  return ready_ && !iu8_moe_enabled() && layer.w13.is_soa && layer.w2.is_soa && layer.w13.shared_layer_su;
}

bool HtrW11Kernels::moe_one_pass(const HtrW11MoeLayer& layer) const {
  return (iu8_ready_ && iu8_moe_enabled()) || use_packed_f16_moe(layer);
}

bool HtrW11Kernels::moe_prefill_can_skip_combine(const HtrW11MoeLayer& layer, const htr::HrxBuffer& scratch_x_rot,
                                                 const htr::HrxBuffer& scratch_mid, const htr::HrxBuffer& scratch_h,
                                                 const htr::HrxBuffer& scratch_out, int T, int top_k) const {
  // Mirrors the single-chunk branches of moe_routed_prefill.
  if (!ready_ || !moe_dedup_ready_ || !iu8_ready_ || !moe_one_pass(layer) || T <= 0 || top_k != 6) return false;
  const size_t x_b = use_packed_f16_moe(layer) ? 2u : 1u;  // bytes per activation
  const HtrW11MoePool& w13 = layer.w13;
  const HtrW11MoePool& w2 = layer.w2;
  if (!layer.valid() || !w13.shared_layer_su || w13.E > kPlanMaxE) return false;
  const int min_t = (has_soa_moe_pf_ && w13.is_soa && w2.is_soa) ? moe_wmma_min_t_override() : 128;
  if (T < min_t || T < moe_wmma_min_t_override()) return false;
  const size_t pairs = size_t(T) * size_t(top_k);
  return pairs <= kPlanMaxSlots && pairs <= kIu8MetaElems &&
         scratch_x_rot.size() >= size_t(T) * size_t(w13.N) * x_b &&
         scratch_mid.size() >= pairs * size_t(w13.M) * 2u &&
         scratch_h.size() >= pairs * size_t(w2.N) * x_b &&
         scratch_out.size() >= pairs * size_t(w2.M) * 2u;
}

bool HtrW11Kernels::moe_routed_prefill(const htr::HrxContext& ctx,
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
                                       float swiglu_limit,
                                       float route_scale,
                                       bool overwrite_y,
                                       bool skip_combine) const {
  if (!ready_) throw std::runtime_error("HtrW11Kernels::moe_routed_prefill: not initialized");
  if (T <= 0 || top_k <= 0) return false;

  const HtrW11MoePool& w13 = layer.w13;
  const HtrW11MoePool& w2 = layer.w2;
  const int E = w13.E;
  const int N_in = w13.N;
  const int N2 = w2.N;
  const int M2 = w2.M;
  const size_t total_pairs = size_t(T) * size_t(top_k);

  const size_t w1_slab_need = size_t(N2) * size_t(N_in) * 2u;
  const size_t w2_slab_need = size_t(M2) * size_t(N2) * 2u;
  const size_t meta_off_tok_ids = 0u;
  const size_t meta_off_tok_wts = align256(meta_off_tok_ids + total_pairs * 4u);
  const size_t meta_off_sm_t = align256(meta_off_tok_wts + total_pairs * 4u);
  const size_t meta_off_sm_ts = align256(meta_off_sm_t + total_pairs * 4u);
  const size_t meta_off_tk_cnt = align256(meta_off_sm_ts + total_pairs * 4u);
  const size_t meta_off_tk_pidx = align256(meta_off_tk_cnt + size_t(T) * 4u);
  const size_t meta_off_tk_ts = align256(meta_off_tk_pidx + total_pairs * 4u);
  const size_t meta_total_need = align256(meta_off_tk_ts + total_pairs * 4u);

  const size_t need_mid_p = total_pairs * size_t(w13.M) * 4u;
  const size_t need_h_p = total_pairs * size_t(N2) * 2u;
  const size_t need_out_p = total_pairs * size_t(M2) * 4u;
  const int iu8_moe_min_t = (has_soa_moe_pf_ && w13.is_soa && w2.is_soa) ? moe_wmma_min_t_override() : 128;
  const bool want_f16_moe = use_packed_f16_moe(layer) && T >= iu8_moe_min_t;
  const bool want_iu8_moe = iu8_ready_ && iu8_moe_enabled() && w13.shared_layer_su && T >= iu8_moe_min_t;
  const bool one_pass = want_iu8_moe || want_f16_moe;
  const size_t x_b = want_f16_moe ? 2u : 1u;  // bytes per activation in one-pass mode
  const int raw_tc_lim = std::max(1, static_cast<int>(kPlanMaxSlots / size_t(top_k)));
  const int tc_lim = one_pass ? raw_tc_lim : std::min(2048, raw_tc_lim);
  const size_t max_chunk_pairs = size_t(std::min(T, tc_lim)) * size_t(top_k);
  const size_t need_mid_c = max_chunk_pairs * size_t(w13.M) * (one_pass ? 2u : 4u);
  const size_t need_h_c = max_chunk_pairs * size_t(N2) * (one_pass ? x_b : 2u);
  const size_t need_out_c = max_chunk_pairs * size_t(M2) * (one_pass ? 2u : 4u);
  if (moe_dedup_ready_ && T >= moe_wmma_min_t_override() && layer.valid() && E <= kPlanMaxE &&
      max_chunk_pairs <= kPlanMaxSlots &&
      (!one_pass || scratch_x_rot.size() >= size_t(std::min(T, tc_lim)) * size_t(N_in) * x_b) &&
      scratch_mid.size() >= need_mid_c && scratch_h.size() >= need_h_c &&
      scratch_out.size() >= need_out_c) {
    const uint32_t limit_bits = std::bit_cast<uint32_t>(swiglu_limit);
    const uint32_t route_scale_bits = std::bit_cast<uint32_t>(route_scale);
    for (int t0 = 0; t0 < T; t0 += tc_lim) {
      const int tc = std::min(T - t0, tc_lim);
      const size_t chunk_pairs = size_t(tc) * size_t(top_k);
      const size_t x_off = size_t(t0) * size_t(N_in) * 2u;
      const size_t ids_off = size_t(t0) * size_t(top_k) * 4u;
      const size_t wts_off = size_t(t0) * size_t(top_k) * 4u;
      const size_t y_off = size_t(t0) * size_t(M2) * 4u;

      if (want_f16_moe) {
        rht128_bf16(ctx, scratch_x_rot, 0, x_bf16, x_off, w13.su, 0, tc, N_in, /*out_f16=*/true);
        constexpr uint32_t kGrp = 256;  // most tokens of one expert per workgroup
        hrx_buffer_ref_t prefs[7] = {topk_ids_i32.ref(ids_off), plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
                                     plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref()};
        MoePlanConsts pc{tc, top_k, E, std::countr_zero(kGrp)};
        ctx.dispatch(mod_moe_, "htr_w11_moe_plan_gpu", 1u, 1u, 1u, prefs, 7, &pc, sizeof(pc), 512u, 1u, 1u);
        const uint32_t max_g = static_cast<uint32_t>(
            std::min(chunk_pairs, (size_t(kGrp - 1) * size_t(E) + chunk_pairs + kGrp - 1) / kGrp));
        // Each step has one kernel per group size (up to 6, 64 and 256 tokens); each skips the others' groups.
        // All three add in the same order, so a token's result does not depend on the group it lands in.
        // An expert gets each token at most once, so steps of up to 64 tokens skip the largest kernels.
        auto refs = [&](const HtrW11MoePool& w, const htr::HrxBuffer& in, const htr::HrxBuffer& out) {
          return std::array<hrx_buffer_ref_t, 13>{
              w.qweight_pool.ref(), w.meta.ref(), in.ref(), plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
              plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(), w.scales.ref(), w.sv.ref(), out.ref(),
              w2.su.ref()};
        };
        struct __attribute__((packed)) FusedConsts { int32_t M, N, per_slot; uint32_t limit; } fc{w13.M, N_in, 0, limit_bits};
        const auto r1 = refs(w13, scratch_x_rot, scratch_h);  // w1/w3, SwiGLU and the rotation for w2
        const auto r2 = refs(w2, scratch_h, scratch_out);
        MoeDedupConsts dc{M2, N2, 1};
        if (is_k3p_layer(layer) && has_moe_k3p_f16_) {
          ctx.dispatch(mod_moe_k3p_f16_, "k3p_moe_f16_fused64_k12", static_cast<uint32_t>(w13.M / 256), max_g, 1u,
                       r1.data(), 13, &fc, sizeof(fc), 512u, 1u, 1u);
          if (tc > 64) {
            ctx.dispatch(mod_moe_k3p_f16_, "k3p_moe_f16_fused256_k12", static_cast<uint32_t>(w13.M / 256), max_g, 1u,
                         r1.data(), 13, &fc, sizeof(fc), 512u, 1u, 1u);
          }
          if ((w2.k4_mask >> 12) & 1u) {
            ctx.dispatch(mod_moe_k3p_f16_, "k3p_moe_f16_s64_k12", static_cast<uint32_t>(M2 / 128), max_g, 1u,
                         r2.data(), 12, &dc, sizeof(dc), 256u, 1u, 1u);
            if (tc > 64) {
              ctx.dispatch(mod_moe_k3p_f16_, "k3p_moe_f16_g256_k12", static_cast<uint32_t>(M2 / 256), max_g, 1u,
                           r2.data(), 12, &dc, sizeof(dc), 512u, 1u, 1u);
            }
          }
          if ((w2.k4_mask >> 16) & 1u) {
            ctx.dispatch(mod_moe_k3p_f16_, "k3p_moe_f16_s64_k16", static_cast<uint32_t>(M2 / 128), max_g, 1u,
                         r2.data(), 12, &dc, sizeof(dc), 256u, 1u, 1u);
            if (tc > 64) {
              ctx.dispatch(mod_moe_k3p_f16_, "k3p_moe_f16_g256_k16", static_cast<uint32_t>(M2 / 256), max_g, 1u,
                           r2.data(), 12, &dc, sizeof(dc), 512u, 1u, 1u);
            }
          }
        } else {
          ctx.dispatch(mod_moe_few_, "htr_w11_moe_f16_fused_few_soa_kswitch", static_cast<uint32_t>(w13.M / 256), max_g, 1u,
                       r1.data(), 13, &fc, sizeof(fc), 32u, 1u, 1u);
          ctx.dispatch(mod_moe_f16_, "htr_w11_moe_f16_fused64_soa_kswitch", static_cast<uint32_t>(w13.M / 256), max_g, 1u,
                       r1.data(), 13, &fc, sizeof(fc), 512u, 1u, 1u);
          if (tc > 64) ctx.dispatch(mod_moe_f16_, "htr_w11_moe_f16_fused256_soa_kswitch", static_cast<uint32_t>(w13.M / 256), max_g, 1u,
                                    r1.data(), 13, &fc, sizeof(fc), 512u, 1u, 1u);
          ctx.dispatch(mod_moe_few_, "htr_w11_moe_f16_few_soa_kswitch", static_cast<uint32_t>(M2 / 256), max_g, 1u,
                       r2.data(), 12, &dc, sizeof(dc), 32u, 1u, 1u);
          ctx.dispatch(mod_moe_f16_, "htr_w11_moe_f16_s64_soa_kswitch", static_cast<uint32_t>(M2 / 128), max_g, 1u,
                       r2.data(), 12, &dc, sizeof(dc), 256u, 1u, 1u);
          if (tc > 64) ctx.dispatch(mod_moe_f16_, "htr_w11_moe_f16_g256_soa_kswitch", static_cast<uint32_t>(M2 / 256), max_g, 1u,
                       r2.data(), 12, &dc, sizeof(dc), 512u, 1u, 1u);
        }
        if (skip_combine && !overwrite_y && top_k == 6 && t0 == 0 && tc == T) return true;
        hrx_buffer_ref_t crefs[3] = {scratch_out.ref(), topk_wts_f32.ref(wts_off), y_acc_f32.ref(y_off)};
        MoeCombineConsts cc{M2, top_k, route_scale_bits};
        ctx.dispatch(mod_moe_, overwrite_y ? "htr_w11_moe_combine_set_bf16_to_f32" : "htr_w11_moe_combine_acc_bf16_to_f32",
                     static_cast<uint32_t>(M2 / 1024), static_cast<uint32_t>(tc), 1u, crefs, 3, &cc, sizeof(cc), 256u, 1u, 1u);
        continue;
      }
      if (iu8_ready_ && iu8_moe_enabled() && w13.shared_layer_su && tc >= iu8_moe_min_t &&
          chunk_pairs <= kIu8MetaElems &&
          scratch_x_rot.size() >= size_t(tc) * size_t(N_in) &&
          scratch_h.size() >= chunk_pairs * size_t(N2)) {
        static const bool moe_subprof = []() {
          const char* e = std::getenv("DSV41_MOE_SUBPROF");
          return (e && *e && std::atoi(e) != 0);
        }();
        static struct MoeSubProf {
          double rht_x = 0, plan = 0, w13 = 0, mid_i8 = 0, w2 = 0, comb = 0;
          int calls = 0, last_tc = 0;
        } msp;
        std::chrono::steady_clock::time_point mt0;
        auto mlap = [&](double& acc) {
          ctx.sync();
          auto now = std::chrono::steady_clock::now();
          acc += std::chrono::duration<double, std::milli>(now - mt0).count();
          mt0 = now;
        };
        if (moe_subprof) {
          if (msp.calls > 0 && msp.last_tc != tc) {
            double tot = msp.rht_x + msp.plan + msp.w13 + msp.mid_i8 + msp.w2 + msp.comb;
            std::printf("[MOE_SUBPROF L=%d tc=%d] rht_x=%.2f plan=%.2f w13=%.2f mid_i8=%.2f w2=%.2f comb=%.2f tot=%.2f\n",
                        msp.calls, msp.last_tc, msp.rht_x, msp.plan, msp.w13, msp.mid_i8, msp.w2, msp.comb, tot);
            msp = MoeSubProf{};
          }
          msp.last_tc = tc;
          ctx.sync();
          mt0 = std::chrono::steady_clock::now();
        }
        {
          hrx_buffer_ref_t rrefs[5] = {
              x_bf16.ref(x_off), w13.su.ref(), scratch_x_rot.ref(0),
              iu8_ascale_.ref(), iu8_abias_.ref(),
          };
          Rht128Consts rc{N_in, N_in};
          ctx.dispatch(mod_rht_, "htr_w11_rht128_bf16_to_i8",
                       1u, static_cast<uint32_t>(tc), 1u,
                       rrefs, 5, &rc, sizeof(rc), 256u, 1u, 1u);
        }
        if (moe_subprof) mlap(msp.rht_x);
        // At tc <= 1024 (avg 8..16 tok/expert across 384 experts), c128/c256 launch
        // 4 extra near-empty kernels per layer (~32 ms waste at T=512). Enable c128/c256 at tc >= 2048.
        const char* mg_env = std::getenv("DSV41_MOE_MAX_GRP");
        const int req_mg = (mg_env && *mg_env) ? std::atoi(mg_env) : ((tc >= 2048) ? 256 : 64);
        const bool use_c256 = (req_mg >= 256) && (tc >= 512);
        const bool use_c128 = (req_mg >= 128) && (tc >= 512);
        const int max_grp_i = use_c256 ? 256 : (use_c128 ? 128 : 64);
        const int chunk_shift_i = use_c256 ? 8 : (use_c128 ? 7 : 6);
        {
          hrx_buffer_ref_t prefs[7] = {
              topk_ids_i32.ref(ids_off),
              plan_grp_e_.ref(),
              plan_grp_off_.ref(),
              plan_grp_cnt_.ref(),
              plan_sorted_sl_.ref(),
              plan_sorted_tk_.ref(),
              plan_num_grp_.ref(),
          };
          MoePlanConsts pc{tc, top_k, E, chunk_shift_i};
          ctx.dispatch(mod_moe_, "htr_w11_moe_plan_gpu",
                       1u, 1u, 1u, prefs, 7, &pc, sizeof(pc), 512u, 1u, 1u);
        }
        static const bool use_moe_4tier = []() {
          const char* e = std::getenv("DSV41_MOE_4TIER");
          return e && *e && std::atoi(e) != 0;
        }();
        const bool active_4tier = use_moe_4tier && has_plan_split_4tier_ && has_moe_m3_32x128_ &&
                                  has_soa_moe_pf_ && w2.is_soa && t4_grp_e_;
        if (active_4tier) {
          struct __attribute__((packed)) Split4Consts { int32_t cap, thr0, thr1, thr2; }
              sc{static_cast<int32_t>(kPlanBufElems), 8, 16, 48};
          hrx_buffer_ref_t s4r[8] = {
              plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(), plan_num_grp_.ref(),
              t4_grp_e_.ref(), t4_grp_off_.ref(), t4_grp_cnt_.ref(), t4_num_grp_.ref()};
          ctx.dispatch(mod_plan_split4_, "htr_w11_moe_plan_split_4tier",
                       1u, 1u, 1u, s4r, 8, &sc, sizeof(sc), 512u, 1u, 1u);
        }
        if (moe_subprof) mlap(msp.plan);
        const uint32_t max_g_i = std::min(
            static_cast<uint32_t>(chunk_pairs),
            static_cast<uint32_t>((size_t(max_grp_i - 1) * size_t(E) + chunk_pairs + size_t(max_grp_i - 1)) / size_t(max_grp_i)));
        // Groups in plan_grp_* are indexed by expert_id (NOT sorted by cnt), so c128 must launch max_g_i
        const uint32_t max_g_c128 = max_g_i;
        hrx_buffer_ref_t refs[14] = {
            w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
            iu8_ascale_.ref(), iu8_abias_.ref(),
            plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
            plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
            w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
        };
        MoeDedupConsts dc{w13.M, N_in, 0};
        ctx.dispatch(mod_moe_, (has_soa_moe_pf_ && w13.is_soa) ? "htr_w11_moe_qraw_wmma_iu8_soa_kswitch" : "htr_w11_moe_qraw_wmma_iu8_kswitch",
                     static_cast<uint32_t>(w13.M / 128), max_g_i, 1u,
                     refs, 14, &dc, sizeof(dc), 256u, 1u, 1u);
        if (use_c128) {
          ctx.dispatch(mod_moe_, (has_soa_moe_pf_ && w13.is_soa) ? "htr_w11_moe_qraw_wmma_iu8_c128_soa_kswitch" : "htr_w11_moe_qraw_wmma_iu8_c128_kswitch",
                       static_cast<uint32_t>(w13.M / 128), max_g_c128, 1u,
                       refs, 14, &dc, sizeof(dc), 256u, 1u, 1u);
        }
        if (use_c256) {
          ctx.dispatch(mod_moe_, (has_soa_moe_pf_ && w13.is_soa) ? "htr_w11_moe_qraw_wmma_iu8_c256_soa_kswitch" : "htr_w11_moe_qraw_wmma_iu8_c256_kswitch",
                       static_cast<uint32_t>(w13.M / 128), max_g_c128, 1u,
                       refs, 14, &dc, sizeof(dc), 512u, 1u, 1u);
        }
        if (moe_subprof) mlap(msp.w13);
        hrx_buffer_ref_t srefs[6] = {
            scratch_mid.ref(), topk_ids_i32.ref(ids_off), w2.su.ref(), scratch_h.ref(),
            iu8_ascale_.ref(), iu8_abias_.ref(),
        };
        MoeSwigluConsts sc{N2, top_k, limit_bits};
        ctx.dispatch(mod_moe_, "htr_w11_moe_swiglu_rht128_i8",
                     1u, static_cast<uint32_t>(top_k), static_cast<uint32_t>(tc),
                     srefs, 6, &sc, sizeof(sc), 256u, 1u, 1u);
        if (moe_subprof) mlap(msp.mid_i8);
        {
          hrx_buffer_ref_t refs[14] = {
              w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
              iu8_ascale_.ref(), iu8_abias_.ref(),
              plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
              plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
              w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
          };
          MoeDedupConsts dc{M2, N2, 1};
          if (active_4tier) {
            const size_t t_stride = static_cast<size_t>(kPlanBufElems) * 4u;
            const uint32_t g_m3 = std::min<uint32_t>(max_g_i, static_cast<uint32_t>((chunk_pairs + 8u) / 9u));
            hrx_buffer_ref_t r0[14] = {
                w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
                iu8_ascale_.ref(), iu8_abias_.ref(),
                t4_grp_e_.ref(0), t4_grp_off_.ref(0), t4_grp_cnt_.ref(0),
                plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), t4_num_grp_.ref(0),
                w2.scales.ref(), w2.sv.ref(), scratch_out.ref()};
            ctx.dispatch(mod_moe_, "htr_w11_moe_qraw_wmma_iu8_soa_kswitch",
                         static_cast<uint32_t>(M2 / 128), max_g_i, 1u,
                         r0, 14, &dc, sizeof(dc), 256u, 1u, 1u);
            for (int ti = 1; ti <= 2; ++ti) {
              hrx_buffer_ref_t rt[14] = {
                  w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
                  iu8_ascale_.ref(), iu8_abias_.ref(),
                  t4_grp_e_.ref(ti * t_stride), t4_grp_off_.ref(ti * t_stride), t4_grp_cnt_.ref(ti * t_stride),
                  plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), t4_num_grp_.ref(ti * 4u),
                  w2.scales.ref(), w2.sv.ref(), scratch_out.ref()};
              ctx.dispatch(mod_moe_, "htr_w11_moe_m3_32x128_soa_iu8",
                           static_cast<uint32_t>(M2 / 128), g_m3, 1u,
                           rt, 14, &dc, sizeof(dc), 256u, 1u, 1u);
            }
            if (!use_c128 && !use_c256) {
              const uint32_t g_t3 = std::min<uint32_t>(max_g_i, static_cast<uint32_t>((chunk_pairs + 48u) / 49u));
              hrx_buffer_ref_t r3[14] = {
                  w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
                  iu8_ascale_.ref(), iu8_abias_.ref(),
                  t4_grp_e_.ref(3 * t_stride), t4_grp_off_.ref(3 * t_stride), t4_grp_cnt_.ref(3 * t_stride),
                  plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), t4_num_grp_.ref(3 * 4u),
                  w2.scales.ref(), w2.sv.ref(), scratch_out.ref()};
              ctx.dispatch(mod_moe_, "htr_w11_moe_qraw_wmma_iu8_soa_kswitch",
                           static_cast<uint32_t>(M2 / 128), g_t3, 1u,
                           r3, 14, &dc, sizeof(dc), 256u, 1u, 1u);
            }
          } else {
            ctx.dispatch(mod_moe_, (has_soa_moe_pf_ && w2.is_soa) ? "htr_w11_moe_qraw_wmma_iu8_soa_kswitch" : "htr_w11_moe_qraw_wmma_iu8_kswitch",
                         static_cast<uint32_t>(M2 / 128), max_g_i, 1u,
                         refs, 14, &dc, sizeof(dc), 256u, 1u, 1u);
          }
          if (use_c128) {
            ctx.dispatch(mod_moe_, (has_soa_moe_pf_ && w2.is_soa) ? "htr_w11_moe_qraw_wmma_iu8_c128_soa_kswitch" : "htr_w11_moe_qraw_wmma_iu8_c128_kswitch",
                         static_cast<uint32_t>(M2 / 128), max_g_c128, 1u,
                         refs, 14, &dc, sizeof(dc), 256u, 1u, 1u);
          }
          if (use_c256) {
            ctx.dispatch(mod_moe_, (has_soa_moe_pf_ && w2.is_soa) ? "htr_w11_moe_qraw_wmma_iu8_c256_soa_kswitch" : "htr_w11_moe_qraw_wmma_iu8_c256_kswitch",
                         static_cast<uint32_t>(M2 / 128), max_g_c128, 1u,
                         refs, 14, &dc, sizeof(dc), 512u, 1u, 1u);
          }
          if (moe_subprof) mlap(msp.w2);
        }
        const bool did_skip_comb = skip_combine && !overwrite_y && top_k == 6 && t0 == 0 && tc == T;
        if (!did_skip_comb) {
          hrx_buffer_ref_t refs[3] = {
              scratch_out.ref(), topk_wts_f32.ref(wts_off), y_acc_f32.ref(y_off),
          };
          MoeCombineConsts cc{M2, top_k, route_scale_bits};
          ctx.dispatch(mod_moe_, overwrite_y ? "htr_w11_moe_combine_set_bf16_to_f32" : "htr_w11_moe_combine_acc_bf16_to_f32",
                       static_cast<uint32_t>(M2 / 1024), static_cast<uint32_t>(tc), 1u,
                       refs, 3, &cc, sizeof(cc), 256u, 1u, 1u);
          if (moe_subprof) mlap(msp.comb);
        }
        if (did_skip_comb) {
          if (moe_subprof && ++msp.calls >= 20) {
            double tot = msp.rht_x + msp.plan + msp.w13 + msp.mid_i8 + msp.w2 + msp.comb;
            std::printf("[MOE_SUBPROF L=%d tc=%d] rht_x=%.2f plan=%.2f w13=%.2f mid_i8=%.2f w2=%.2f comb=%.2f tot=%.2f\n",
                        msp.calls, msp.last_tc, msp.rht_x, msp.plan, msp.w13, msp.mid_i8, msp.w2, msp.comb, tot);
            msp = MoeSubProf{};
          }
          return true;
        }
        if (moe_subprof && ++msp.calls >= 20) {
          double tot = msp.rht_x + msp.plan + msp.w13 + msp.mid_i8 + msp.w2 + msp.comb;
          std::printf("[MOE_SUBPROF L=%d tc=%d] rht_x=%.2f plan=%.2f w13=%.2f mid_i8=%.2f w2=%.2f comb=%.2f tot=%.2f\n",
                      msp.calls, msp.last_tc, msp.rht_x, msp.plan, msp.w13, msp.mid_i8, msp.w2, msp.comb, tot);
          msp = MoeSubProf{};
        }
        continue;
      }

      int w13_x_per_slot = 0;
      if (w13.shared_layer_su) {
        if (scratch_x_rot.size() < size_t(tc) * size_t(N_in) * 2u) {
          throw std::runtime_error("HtrW11Kernels::moe_routed_prefill: scratch_x_rot too small");
        }
        rht128_bf16(ctx, scratch_x_rot, 0, x_bf16, x_off, w13.su, 0, tc, N_in, /*out_f16=*/true);
        w13_x_per_slot = 0;
      } else {
        if (scratch_x_rot.size() < chunk_pairs * size_t(N_in) * 2u) {
          throw std::runtime_error(
              "HtrW11Kernels::moe_routed_prefill: scratch_x_rot too small for per-expert su");
        }
        hrx_buffer_ref_t rrefs[4] = {
            x_bf16.ref(x_off), topk_ids_i32.ref(ids_off), w13.su.ref(), scratch_x_rot.ref(),
        };
        MoeRhtPerExpConsts rc{N_in, top_k};
        ctx.dispatch(mod_moe_, "htr_w11_moe_rht128_per_expert_f16",
                     static_cast<uint32_t>(N_in / 128),
                     static_cast<uint32_t>(top_k),
                     static_cast<uint32_t>(tc),
                     rrefs, 4, &rc, sizeof(rc), 32u, 1u, 1u);
        w13_x_per_slot = 1;
      }

      const int max_grp = moe_max_grp_override();
      const int chunk_shift = (max_grp == 64) ? 6 : 5;
      const char* moe_wmma_k =
          (max_grp == 64) ? "htr_w11_moe_qraw_wmma_c64_kswitch" : "htr_w11_moe_qraw_wmma_kswitch";
      {
        hrx_buffer_ref_t prefs[7] = {
            topk_ids_i32.ref(ids_off),
            plan_grp_e_.ref(),
            plan_grp_off_.ref(),
            plan_grp_cnt_.ref(),
            plan_sorted_sl_.ref(),
            plan_sorted_tk_.ref(),
            plan_num_grp_.ref(),
        };
        MoePlanConsts pc{tc, top_k, E, chunk_shift};
        ctx.dispatch(mod_moe_, "htr_w11_moe_plan_gpu",
                     1u, 1u, 1u, prefs, 7, &pc, sizeof(pc), 512u, 1u, 1u);
      }

      const uint32_t max_g = std::min(
          static_cast<uint32_t>(chunk_pairs),
          static_cast<uint32_t>((size_t(max_grp - 1) * size_t(E) + chunk_pairs + size_t(max_grp - 1)) / size_t(max_grp)));

      {
        hrx_buffer_ref_t refs[12] = {
            w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
            plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
            plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
            w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
        };
        MoeDedupConsts dc{w13.M, N_in, w13_x_per_slot};
        ctx.dispatch(mod_moe_, moe_wmma_k,
                     static_cast<uint32_t>(w13.M / 128), max_g, 1u,
                     refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
      }
      {
        hrx_buffer_ref_t refs[4] = {
            scratch_mid.ref(), topk_ids_i32.ref(ids_off), w2.su.ref(), scratch_h.ref(),
        };
        MoeSwigluConsts sc{N2, top_k, limit_bits};
        ctx.dispatch(mod_moe_, "htr_w11_moe_swiglu_rht128_f16",
                     static_cast<uint32_t>(((N2 / 128) + 7) / 8),
                     static_cast<uint32_t>(top_k),
                     static_cast<uint32_t>(tc),
                     refs, 4, &sc, sizeof(sc), 256u, 1u, 1u);
      }
      {
        hrx_buffer_ref_t refs[12] = {
            w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
            plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
            plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
            w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
        };
        MoeDedupConsts dc{M2, N2, 1};
        ctx.dispatch(mod_moe_, moe_wmma_k,
                     static_cast<uint32_t>(M2 / 128), max_g, 1u,
                     refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
      }
      {
        hrx_buffer_ref_t refs[3] = {
            scratch_out.ref(), topk_wts_f32.ref(wts_off), y_acc_f32.ref(y_off),
        };
        MoeCombineConsts cc{M2, top_k, route_scale_bits};
        ctx.dispatch(mod_moe_, "htr_w11_moe_combine_acc_f32",
                     static_cast<uint32_t>(M2 / 256),
                     static_cast<uint32_t>(tc),
                     1u, refs, 3, &cc, sizeof(cc), 256u, 1u, 1u);
      }
    }
    return false;
  }
  if (moe_dedup_ready_ && T >= 2 && layer.valid() && E <= kPlanMaxE &&
      total_pairs <= kPlanMaxSlots &&
      scratch_mid.size() >= need_mid_p && scratch_h.size() >= need_h_p &&
      scratch_out.size() >= need_out_p) {
    moe_routed_decode(ctx, y_acc_f32, x_bf16, layer, topk_ids_i32, topk_wts_f32,
                      scratch_x_rot, scratch_mid, scratch_h, scratch_out,
                      T, top_k, swiglu_limit, route_scale);
    return false;
  }

  const bool can_wmma = wmma_ready_ && T >= 16 && layer.valid() && w13.shared_layer_su &&
                        E > 0 && w13.M == 2 * N2 &&
                        (N_in % 128) == 0 && (N2 % 128) == 0 && (M2 % 256) == 0 &&
                        w1_slab_need <= wmma_slab_bf16_.size() &&
                        w2_slab_need <= wmma_slab_bf16_.size() &&
                        size_t(kMoeMaxChunkM) * size_t(N_in) * 2u <= wmma_xgath_bf16_.size() &&
                        align256(size_t(kMoeMaxChunkM) * size_t(N2) * 4u) * 2u <= wmma_gate_f32_.size() &&
                        size_t(kMoeMaxChunkM) * size_t(N2) * 2u <= wmma_mid_bf16_.size() &&
                        size_t(kMoeMaxChunkM) * size_t(M2) * 4u <= kYWorkBytes &&
                        meta_total_need <= kMetaBytes;

  if (!can_wmma) {
    moe_routed_decode(ctx, y_acc_f32, x_bf16, layer, topk_ids_i32, topk_wts_f32,
                      scratch_x_rot, scratch_mid, scratch_h, scratch_out,
                      T, top_k, swiglu_limit, route_scale);
    return false;
  }

  // SINGLE ctx.sync() to read routing decisions (zero additional syncs in expert loop).
  ctx.sync();
  const int32_t* h_ids = reinterpret_cast<const int32_t*>(topk_ids_i32.host_ptr());
  const float* h_wts = reinterpret_cast<const float*>(topk_wts_f32.host_ptr());
  const uint64_t* meta13 = reinterpret_cast<const uint64_t*>(w13.meta.host_ptr());
  const uint64_t* meta2 = reinterpret_cast<const uint64_t*>(w2.meta.host_ptr());

  std::vector<int32_t> counts(static_cast<size_t>(E), 0);
  for (size_t i = 0; i < total_pairs; ++i) {
    const int32_t eid = h_ids[i];
    if (eid >= 0 && eid < E) counts[static_cast<size_t>(eid)]++;
  }
  std::vector<int32_t> offsets(static_cast<size_t>(E) + 1u, 0);
  for (int e = 0; e < E; ++e) {
    offsets[static_cast<size_t>(e) + 1u] =
        offsets[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
  }

  uint8_t* meta_base = reinterpret_cast<uint8_t*>(wmma_y_f32_.host_ptr()) + kYWorkBytes;
  int32_t* m_tok_ids = reinterpret_cast<int32_t*>(meta_base + meta_off_tok_ids);
  float* m_tok_wts = reinterpret_cast<float*>(meta_base + meta_off_tok_wts);
  int32_t* m_sm_t = reinterpret_cast<int32_t*>(meta_base + meta_off_sm_t);
  int32_t* m_sm_ts = reinterpret_cast<int32_t*>(meta_base + meta_off_sm_ts);
  int32_t* m_tk_cnt = reinterpret_cast<int32_t*>(meta_base + meta_off_tk_cnt);
  int32_t* m_tk_pidx = reinterpret_cast<int32_t*>(meta_base + meta_off_tk_pidx);
  int32_t* m_tk_ts = reinterpret_cast<int32_t*>(meta_base + meta_off_tk_ts);
  std::memset(m_tk_cnt, 0, static_cast<size_t>(T) * sizeof(int32_t));

  std::vector<int32_t> cursor = offsets;
  std::vector<int32_t> bucket_t(total_pairs);
  std::vector<int32_t> bucket_ts(total_pairs);
  for (int t = 0; t < T; ++t) {
    for (int s = 0; s < top_k; ++s) {
      const int32_t ts = t * top_k + s;
      const int32_t eid = h_ids[ts];
      if (eid < 0 || eid >= E) continue;
      const int32_t pos = cursor[static_cast<size_t>(eid)]++;
      bucket_t[static_cast<size_t>(pos)] = t;
      bucket_ts[static_cast<size_t>(pos)] = ts;
    }
  }

  struct LargeBucket {
    int eid;
    int count;
    int off_elem;
  };
  std::vector<LargeBucket> large_buckets;
  large_buckets.reserve(static_cast<size_t>(E));
  int large_cursor = 0;
  int small_cursor = 0;

  for (int e = 0; e < E; ++e) {
    const int cnt = counts[static_cast<size_t>(e)];
    if (cnt == 0) continue;
    const int base_pos = offsets[static_cast<size_t>(e)];
    if (cnt >= kMoeWmmaThresh) {
      large_buckets.push_back({e, cnt, large_cursor});
      for (int i = 0; i < cnt; ++i) {
        const int32_t t = bucket_t[static_cast<size_t>(base_pos + i)];
        const int32_t ts = bucket_ts[static_cast<size_t>(base_pos + i)];
        m_tok_ids[large_cursor + i] = t;
        m_tok_wts[large_cursor + i] = h_wts[ts];
      }
      large_cursor += cnt;
    } else {
      for (int i = 0; i < cnt; ++i) {
        const int32_t t = bucket_t[static_cast<size_t>(base_pos + i)];
        const int32_t ts = bucket_ts[static_cast<size_t>(base_pos + i)];
        const int32_t pidx = small_cursor++;
        m_sm_t[pidx] = t;
        m_sm_ts[pidx] = ts;
        const int32_t j = m_tk_cnt[t]++;
        m_tk_pidx[t * top_k + j] = pidx;
        m_tk_ts[t * top_k + j] = ts;
      }
    }
  }

  const uint32_t limit_bits = std::bit_cast<uint32_t>(swiglu_limit);
  const uint32_t route_scale_bits = std::bit_cast<uint32_t>(route_scale);

  // A) Large experts (M_e >= 8): MALL-hot split W1/W3/W2 (22.5 MiB each) BF16 WMMA.
  const int nt13 = N_in / 16;
  for (const LargeBucket& b : large_buckets) {
    const int e = b.eid;
    const uint64_t woff13 = meta13[size_t(e) * 2u + 0u];
    const int k4_13 = static_cast<int>(meta13[size_t(e) * 2u + 1u] & 0xFFu);
    const uint64_t woff2 = meta2[size_t(e) * 2u + 0u];
    const int k4_2 = static_cast<int>(meta2[size_t(e) * 2u + 1u] & 0xFFu);

    const size_t qw13_off = size_t(woff13) * 4u;
    const size_t qw3_off = qw13_off + size_t(N2 / 16) * size_t(nt13) * size_t(2 * k4_13 * 4);
    const size_t sc13_off = size_t(e) * size_t(w13.M) * 2u;
    const size_t sc3_off = sc13_off + size_t(N2) * 2u;
    const size_t sv13_off = size_t(e) * size_t(w13.M / 8);
    const size_t sv3_off = sv13_off + size_t(N2 / 8);

    const size_t qw2_off = size_t(woff2) * 4u;
    const size_t sc2_off = size_t(e) * size_t(M2) * 2u;
    const size_t su2_off = w2.shared_layer_su ? 0u : size_t(e) * size_t(N2 / 8);
    const size_t sv2_off = size_t(e) * size_t(M2 / 8);

    for (int c0 = 0; c0 < b.count; c0 += kMoeMaxChunkM) {
      const int mc = std::min(b.count - c0, kMoeMaxChunkM);
      const size_t ids_off = kYWorkBytes + meta_off_tok_ids + size_t(b.off_elem + c0) * 4u;
      const size_t wts_off = kYWorkBytes + meta_off_tok_wts + size_t(b.off_elem + c0) * 4u;
      const size_t up_off = align256(size_t(mc) * size_t(N2) * 4u);

      {
        hrx_buffer_ref_t refs[3] = {
            x_bf16.ref(0), wmma_y_f32_.ref(ids_off), wmma_xgath_bf16_.ref(0),
        };
        GatherRowsConsts gc{N_in};
        ctx.dispatch(mod_rht_, "htr_w11_gather_rows_bf16",
                     static_cast<uint32_t>(N_in / 64),
                     static_cast<uint32_t>(mc),
                     1u, refs, 3, &gc, sizeof(gc), 32u, 1u, 1u);
      }

      dequant_linear_bf16(ctx, wmma_slab_bf16_, w13.qweight_pool, qw13_off,
                          w13.scales, sc13_off, w13.su, 0, w13.sv, sv13_off,
                          N2, N_in, k4_13);
      dispatch_bf16_wmma(ctx, mod_ops_, wmma_gate_f32_, 0,
                         wmma_xgath_bf16_, 0, wmma_slab_bf16_, 0,
                         mc, N2, N_in, /*out_bf16=*/false);

      dequant_linear_bf16(ctx, wmma_slab_bf16_, w13.qweight_pool, qw3_off,
                          w13.scales, sc3_off, w13.su, 0, w13.sv, sv3_off,
                          N2, N_in, k4_13);
      dispatch_bf16_wmma(ctx, mod_ops_, wmma_gate_f32_, up_off,
                         wmma_xgath_bf16_, 0, wmma_slab_bf16_, 0,
                         mc, N2, N_in, /*out_bf16=*/false);

      {
        hrx_buffer_ref_t refs[3] = {
            wmma_gate_f32_.ref(0), wmma_gate_f32_.ref(up_off), wmma_mid_bf16_.ref(0),
        };
        SwigluSplitConsts sc{N2, limit_bits};
        ctx.dispatch(mod_rht_, "htr_w11_swiglu_split_bf16",
                     static_cast<uint32_t>(N2 / 64),
                     static_cast<uint32_t>(mc),
                     1u, refs, 3, &sc, sizeof(sc), 32u, 1u, 1u);
      }

      dequant_linear_bf16(ctx, wmma_slab_bf16_, w2.qweight_pool, qw2_off,
                          w2.scales, sc2_off, w2.su, su2_off, w2.sv, sv2_off,
                          M2, N2, k4_2);
      dispatch_bf16_wmma(ctx, mod_ops_, wmma_y_f32_, 0,
                         wmma_mid_bf16_, 0, wmma_slab_bf16_, 0,
                         mc, M2, N2, /*out_bf16=*/false);

      {
        hrx_buffer_ref_t refs[4] = {
            wmma_y_f32_.ref(0), wmma_y_f32_.ref(ids_off), wmma_y_f32_.ref(wts_off),
            y_acc_f32.ref(0),
        };
        ScatterAddConsts sc{M2, route_scale_bits};
        ctx.dispatch(mod_rht_, "htr_w11_scatter_add_f32",
                     static_cast<uint32_t>(M2 / 64),
                     static_cast<uint32_t>(mc),
                     1u, refs, 4, &sc, sizeof(sc), 32u, 1u, 1u);
      }
    }
  }

  // B) Small experts (M_e < 8): 4 single-launch eid-sorted GEMV kernels.
  if (small_cursor > 0) {
    const size_t need_mid = size_t(small_cursor) * size_t(w13.M) * 4u;
    const size_t need_h = size_t(small_cursor) * size_t(N2) * 2u;
    const size_t need_out = size_t(small_cursor) * size_t(M2) * 4u;
    if (scratch_x_rot.size() < size_t(T) * size_t(N_in) * 2u ||
        scratch_mid.size() < need_mid || scratch_h.size() < need_h ||
        scratch_out.size() < need_out) {
      throw std::runtime_error("HtrW11Kernels::moe_routed_prefill: scratch buffer too small");
    }

    rht128_bf16(ctx, scratch_x_rot, 0, x_bf16, 0, w13.su, 0, T, N_in, /*out_f16=*/true);

    const size_t off_sm_t = kYWorkBytes + meta_off_sm_t;
    const size_t off_sm_ts = kYWorkBytes + meta_off_sm_ts;
    const size_t off_tk_cnt = kYWorkBytes + meta_off_tk_cnt;
    const size_t off_tk_pidx = kYWorkBytes + meta_off_tk_pidx;
    const size_t off_tk_ts = kYWorkBytes + meta_off_tk_ts;

    {
      hrx_buffer_ref_t refs[9] = {
          w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
          topk_ids_i32.ref(), wmma_y_f32_.ref(off_sm_t), wmma_y_f32_.ref(off_sm_ts),
          w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
      };
      MoeGemvPairsConsts c{w13.M, N_in, 0};
      ctx.dispatch(mod_moe_, "htr_w11_moe_gemv_pairs",
                   static_cast<uint32_t>(w13.M / 128),
                   static_cast<uint32_t>(small_cursor),
                   1u, refs, 9, &c, sizeof(c), 256u, 1u, 1u);
    }
    {
      hrx_buffer_ref_t refs[5] = {
          scratch_mid.ref(), topk_ids_i32.ref(), wmma_y_f32_.ref(off_sm_ts),
          w2.su.ref(), scratch_h.ref(),
      };
      MoeSwigluPairsConsts c{N2, limit_bits};
      ctx.dispatch(mod_moe_, "htr_w11_moe_swiglu_rht128_pairs_f16",
                   static_cast<uint32_t>(N2 / 128),
                   static_cast<uint32_t>(small_cursor),
                   1u, refs, 5, &c, sizeof(c), 32u, 1u, 1u);
    }
    {
      hrx_buffer_ref_t refs[9] = {
          w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
          topk_ids_i32.ref(), wmma_y_f32_.ref(off_sm_t), wmma_y_f32_.ref(off_sm_ts),
          w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
      };
      MoeGemvPairsConsts c{M2, N2, 1};
      ctx.dispatch(mod_moe_, "htr_w11_moe_gemv_pairs",
                   static_cast<uint32_t>(M2 / 128),
                   static_cast<uint32_t>(small_cursor),
                   1u, refs, 9, &c, sizeof(c), 256u, 1u, 1u);
    }
    {
      hrx_buffer_ref_t refs[6] = {
          scratch_out.ref(), topk_wts_f32.ref(),
          wmma_y_f32_.ref(off_tk_cnt), wmma_y_f32_.ref(off_tk_pidx),
          wmma_y_f32_.ref(off_tk_ts), y_acc_f32.ref(),
      };
      MoeCombineConsts c{M2, top_k, route_scale_bits};
      ctx.dispatch(mod_moe_, "htr_w11_moe_combine_sparse_acc_f32",
                   static_cast<uint32_t>(M2 / 256),
                   static_cast<uint32_t>(T),
                   1u, refs, 6, &c, sizeof(c), 256u, 1u, 1u);
    }
  }
  return false;
}

void HtrW11Kernels::gumbel_argmax_batch_f32(const htr::HrxContext& ctx,
                                            const htr::HrxBuffer& logits_f32,
                                            const htr::HrxBuffer& params_buf,
                                            const htr::HrxBuffer& out_ids_i32,
                                            int B, int V, int stride_elems) const {
  if (!has_gumbel_argmax_ || B <= 0 || V <= 0) return;
  hrx_buffer_ref_t refs[3] = {logits_f32.ref(0), params_buf.ref(0), out_ids_i32.ref(0)};
  struct PushConsts { int32_t V; int32_t stride_elems; } pc{V, stride_elems};
  ctx.dispatch(mod_gumbel_, "htr_w11_gumbel_argmax_batch_f32",
               static_cast<uint32_t>(B), 1u, 1u,
               refs, 3, &pc, sizeof(pc), 256u, 1u, 1u);
}

void HtrW11Kernels::b1_wqa_wkv_fused(const htr::HrxContext& ctx,
                                     const htr::HrxBuffer& q_out, const htr::HrxBuffer& k_out,
                                     const htr::HrxBuffer& x_q_f16, const htr::HrxBuffer& x_k_f16,
                                     const HtrW11Linear& wq_a, const HtrW11Linear& wkv) const {
  struct __attribute__((packed)) F2B1C { int32_t M_q, N; } c{wq_a.M, wq_a.N};
  hrx_buffer_ref_t rf[10] = {
      wq_a.qweight.ref(), x_q_f16.ref(), wq_a.scales.ref(), wq_a.sv.ref(), q_out.ref(),
      wkv.qweight.ref(),  x_k_f16.ref(), wkv.scales.ref(),  wkv.sv.ref(),  k_out.ref()};
  ctx.dispatch(mod_b1_fusions_, "htr_w11_b1_wqa_wkv_soa_k20",
               static_cast<uint32_t>((wq_a.M + wkv.M) / 128), 1u, 1u,
               rf, 10, &c, sizeof(c), 64u, 1u, 1u);
}

void HtrW11Kernels::b1_sh_w1w3_swiglu_rht128_f16(const htr::HrxContext& ctx,
                                                 const htr::HrxBuffer& out_f16,
                                                 const htr::HrxBuffer& x_w1_f16, const htr::HrxBuffer& x_w3_f16,
                                                 const HtrW11Linear& sh_w1, const HtrW11Linear& sh_w3,
                                                 const htr::HrxBuffer& sh_w2_su, float swiglu_lim) const {
  uint32_t lim_bits = 0; std::memcpy(&lim_bits, &swiglu_lim, 4);
  struct __attribute__((packed)) F1B1C { int32_t M, N; uint32_t lim_bits; } c{sh_w1.M, sh_w1.N, lim_bits};
  hrx_buffer_ref_t rf[10] = {
      sh_w1.qweight.ref(), x_w1_f16.ref(), sh_w1.scales.ref(), sh_w1.sv.ref(),
      sh_w3.qweight.ref(), x_w3_f16.ref(), sh_w3.scales.ref(), sh_w3.sv.ref(),
      sh_w2_su.ref(), out_f16.ref()};
  ctx.dispatch(mod_b1_fusions_, "htr_w11_b1_sh_w1w3_swiglu_rht128_k20",
               static_cast<uint32_t>(sh_w1.M / 128), 1u, 1u,
               rf, 10, &c, sizeof(c), 128u, 1u, 1u);
}


void HtrW11Kernels::moe_routed_decode_k3p_w13(const htr::HrxContext& ctx,
                                              const htr::HrxBuffer& x_bf16,
                                              const HtrW11MoeLayer& layer,
                                              const htr::HrxBuffer& topk_ids_i32,
                                              const htr::HrxBuffer& scratch_x_rot,
                                              const htr::HrxBuffer& scratch_mid,
                                              const htr::HrxBuffer& scratch_h,
                                              int T, int top_k,
                                              float swiglu_limit,
                                              bool skip_rht_x) const {
  if (!has_moe_k3p_) throw std::runtime_error("moe_routed_decode_k3p_w13: k3p module not loaded");
  if (T <= 0 || top_k <= 0) return;
  const HtrW11MoePool& w13 = layer.w13;
  const HtrW11MoePool& w2 = layer.w2;
  int32_t w13_x_per_slot = 0;
  if (w13.shared_layer_su) {
    if (!skip_rht_x) {
      rht128_bf16(ctx, scratch_x_rot, 0, x_bf16, 0, w13.su, 0, T, w13.N, /*out_f16=*/true);
    }
    w13_x_per_slot = 0;
  } else {
    hrx_buffer_ref_t rrefs[4] = {
        x_bf16.ref(), topk_ids_i32.ref(), w13.su.ref(), scratch_x_rot.ref(),
    };
    MoeRhtPerExpConsts rc{w13.N, top_k};
    ctx.dispatch(mod_moe_, "htr_w11_moe_rht128_per_expert_f16",
                 static_cast<uint32_t>(w13.N / 128), static_cast<uint32_t>(top_k), static_cast<uint32_t>(T),
                 rrefs, 4, &rc, sizeof(rc), 32u, 1u, 1u);
    w13_x_per_slot = 1;
  }

  const size_t nslots = size_t(T) * size_t(top_k);
  const uint32_t limit_bits = std::bit_cast<uint32_t>(swiglu_limit);
  if (T == 1 && top_k == 6 && b1_plan_off_) {
    hrx_buffer_ref_t r13[12] = {
        w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
        topk_ids_i32.ref(), b1_plan_off_.ref(), b1_plan_cnt_.ref(),
        b1_plan_off_.ref(), b1_plan_tk0_.ref(), b1_plan_ng6_.ref(),
        w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
    };
    MoeDedupConsts dc13{w13.M, w13.N, w13_x_per_slot};
    static const bool no_d8_all = []() {
      const char* e = std::getenv("DSV41_NO_K3P_D8_ALL");
      const char* e2 = std::getenv("DSV41_NO_K3P_DEDUP8");
      return (e && *e && std::atoi(e) != 0) || (e2 && *e2 && std::atoi(e2) != 0);
    }();
    if (!no_d8_all && has_moe_k3p_d8_) {
      ctx.dispatch(mod_moe_k3p_d8_, "k3p_soa_moe_dedup8_k12",
                   static_cast<uint32_t>(w13.M / 128), static_cast<uint32_t>(top_k), 1u,
                   r13, 12, &dc13, sizeof(dc13), 256u, 1u, 1u);
    } else {
      ctx.dispatch(mod_moe_k3p_, "k3p_soa_moe_dedup_k12",
                   static_cast<uint32_t>(w13.M / 128), static_cast<uint32_t>(top_k), 1u,
                   r13, 12, &dc13, sizeof(dc13), 256u, 1u, 1u);
    }
  } else if (T == 1) {
    const int soa_moe_sk_wg = 2;
    struct { int32_t M, N, sk_shift, x_per_slot; } sc{w13.M, w13.N, 3, w13_x_per_slot};
    hrx_buffer_ref_t refs[5] = {
        w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
        topk_ids_i32.ref(), moe_sk_partial_.ref(),
    };
    ctx.dispatch(mod_moe_k3p_, "k3p_soa_moe_gemv_k12",
                 static_cast<uint32_t>(w13.M / 64), static_cast<uint32_t>(top_k),
                 static_cast<uint32_t>(soa_moe_sk_wg), refs, 5, &sc, sizeof(sc), 128u, 1u, 1u);
    hrx_buffer_ref_t frefs[5] = {
        moe_sk_partial_.ref(), topk_ids_i32.ref(), w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
    };
    MoeSkFinalizeConsts fc{w13.M, soa_moe_sk_wg * 4};
    ctx.dispatch(mod_moe_, "htr_w11_moe_sk_finalize",
                 static_cast<uint32_t>(w13.M / 128), static_cast<uint32_t>(top_k), 1u,
                 frefs, 5, &fc, sizeof(fc), 32u, 1u, 1u);
  } else {
    hrx_buffer_ref_t prefs[7] = {
        topk_ids_i32.ref(), plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
        plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
    };
    MoePlanConsts pc{T, top_k, w13.E, 3};
    ctx.dispatch(mod_moe_, "htr_w11_moe_plan_gpu",
                 1u, 1u, 1u, prefs, 7, &pc, sizeof(pc), 512u, 1u, 1u);
    const uint32_t max_g = std::min(
        static_cast<uint32_t>(nslots),
        static_cast<uint32_t>((size_t(7) * size_t(w13.E) + nslots + 7u) / 8u));
    hrx_buffer_ref_t refs[12] = {
        w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
        plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
        plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
        w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
    };
    MoeDedupConsts dc{w13.M, w13.N, w13_x_per_slot};
    static const bool no_d8 = []() {
      const char* e = std::getenv("DSV41_NO_K3P_DEDUP8");
      return e && *e && std::atoi(e) != 0;
    }();
    static const bool no_d8_all_w13 = []() {
      const char* e = std::getenv("DSV41_NO_K3P_D8_ALL");
      return e && *e && std::atoi(e) != 0;
    }();
    if (!no_d8 && has_moe_k3p_d8_ && (!no_d8_all_w13 || T >= 3)) {
      ctx.dispatch(mod_moe_k3p_d8_, "k3p_soa_moe_dedup8_k12",
                   static_cast<uint32_t>(w13.M / 128), max_g, 1u,
                   refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
    } else {
      ctx.dispatch(mod_moe_k3p_, "k3p_soa_moe_dedup_k12",
                   static_cast<uint32_t>(w13.M / 128), max_g, 1u,
                   refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
    }
  }
  hrx_buffer_ref_t srefs[4] = {
      scratch_mid.ref(), topk_ids_i32.ref(), w2.su.ref(), scratch_h.ref(),
  };
  MoeSwigluConsts sc{w2.N, top_k, limit_bits};
  ctx.dispatch(mod_moe_, "htr_w11_moe_swiglu_rht128_f16",
               static_cast<uint32_t>(((w2.N / 128) + 7) / 8),
               static_cast<uint32_t>(top_k), static_cast<uint32_t>(T),
               srefs, 4, &sc, sizeof(sc), 256u, 1u, 1u);
}

void HtrW11Kernels::moe_routed_decode_k3p_w2(const htr::HrxContext& ctx,
                                             const htr::HrxBuffer& y_acc_f32,
                                             const HtrW11MoeLayer& layer,
                                             const htr::HrxBuffer& topk_ids_i32,
                                             const htr::HrxBuffer& topk_wts_f32,
                                             const htr::HrxBuffer& scratch_h,
                                             const htr::HrxBuffer& scratch_out,
                                             int T, int top_k,
                                             float route_scale,
                                             bool skip_combine) const {
  if (!has_moe_k3p_) throw std::runtime_error("moe_routed_decode_k3p_w2: k3p module not loaded");
  if (T <= 0 || top_k <= 0) return;
  const HtrW11MoePool& w2 = layer.w2;
  const bool is_k16 = ((w2.k4_mask >> 16) & 1u) != 0u;
  const char* dedup_name = is_k16 ? "k3p_soa_moe_dedup_k16" : "k3p_soa_moe_dedup_k12";
  const char* gemv_name  = is_k16 ? "k3p_soa_moe_gemv_k16"  : "k3p_soa_moe_gemv_k12";
  const size_t nslots = size_t(T) * size_t(top_k);
  if (T == 1 && top_k == 6 && b1_plan_off_) {
    hrx_buffer_ref_t r2[12] = {
        w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
        topk_ids_i32.ref(), b1_plan_off_.ref(), b1_plan_cnt_.ref(),
        b1_plan_off_.ref(), b1_plan_off_.ref(), b1_plan_ng6_.ref(),
        w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
    };
    MoeDedupConsts dc2{w2.M, w2.N, 1};
    static const bool no_d8_all_w2 = []() {
      const char* e = std::getenv("DSV41_NO_K3P_D8_ALL");
      const char* e2 = std::getenv("DSV41_NO_K3P_DEDUP8");
      return (e && *e && std::atoi(e) != 0) || (e2 && *e2 && std::atoi(e2) != 0);
    }();
    if (!no_d8_all_w2 && has_moe_k3p_d8_) {
      ctx.dispatch(mod_moe_k3p_d8_, is_k16 ? "k3p_soa_moe_dedup8_k16" : "k3p_soa_moe_dedup8_k12",
                   static_cast<uint32_t>(w2.M / 128), static_cast<uint32_t>(top_k), 1u,
                   r2, 12, &dc2, sizeof(dc2), 256u, 1u, 1u);
    } else {
      ctx.dispatch(mod_moe_k3p_, dedup_name,
                   static_cast<uint32_t>(w2.M / 128), static_cast<uint32_t>(top_k), 1u,
                   r2, 12, &dc2, sizeof(dc2), 256u, 1u, 1u);
    }
  } else if (T == 1) {
    const int soa_moe_sk_wg = 1;
    struct { int32_t M, N, sk_shift, x_per_slot; } sc{w2.M, w2.N, 2, 1};
    hrx_buffer_ref_t refs[5] = {
        w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
        topk_ids_i32.ref(), moe_sk_partial_.ref(),
    };
    ctx.dispatch(mod_moe_k3p_, gemv_name,
                 static_cast<uint32_t>(w2.M / 64), static_cast<uint32_t>(top_k),
                 static_cast<uint32_t>(soa_moe_sk_wg), refs, 5, &sc, sizeof(sc), 128u, 1u, 1u);
    hrx_buffer_ref_t frefs[5] = {
        moe_sk_partial_.ref(), topk_ids_i32.ref(), w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
    };
    MoeSkFinalizeConsts fc{w2.M, soa_moe_sk_wg * 4};
    ctx.dispatch(mod_moe_, "htr_w11_moe_sk_finalize",
                 static_cast<uint32_t>(w2.M / 128), static_cast<uint32_t>(top_k), 1u,
                 frefs, 5, &fc, sizeof(fc), 32u, 1u, 1u);
  } else {
    const uint32_t max_g = std::min(
        static_cast<uint32_t>(nslots),
        static_cast<uint32_t>((size_t(7) * size_t(w2.E) + nslots + 7u) / 8u));
    hrx_buffer_ref_t refs[12] = {
        w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
        plan_grp_e_.ref(), plan_grp_off_.ref(), plan_grp_cnt_.ref(),
        plan_sorted_sl_.ref(), plan_sorted_tk_.ref(), plan_num_grp_.ref(),
        w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
    };
    MoeDedupConsts dc{w2.M, w2.N, 1};
    static const bool no_d8 = []() {
      const char* e = std::getenv("DSV41_NO_K3P_DEDUP8");
      return e && *e && std::atoi(e) != 0;
    }();
    static const bool no_d8_all_w2m = []() {
      const char* e = std::getenv("DSV41_NO_K3P_D8_ALL");
      return e && *e && std::atoi(e) != 0;
    }();
    if (!no_d8 && has_moe_k3p_d8_ && (!no_d8_all_w2m || T >= 3)) {
      ctx.dispatch(mod_moe_k3p_d8_, is_k16 ? "k3p_soa_moe_dedup8_k16" : "k3p_soa_moe_dedup8_k12",
                   static_cast<uint32_t>(w2.M / 128), max_g, 1u,
                   refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
    } else {
      ctx.dispatch(mod_moe_k3p_, dedup_name,
                   static_cast<uint32_t>(w2.M / 128), max_g, 1u,
                   refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
    }
  }
  if (skip_combine) return;
  hrx_buffer_ref_t crefs[3] = {
      scratch_out.ref(), topk_wts_f32.ref(), y_acc_f32.ref(),
  };
  MoeCombineConsts cc{w2.M, top_k, std::bit_cast<uint32_t>(route_scale)};
  ctx.graph_lanes_end();
  ctx.dispatch(mod_moe_, "htr_w11_moe_combine_acc_f32",
               static_cast<uint32_t>(w2.M / 256), static_cast<uint32_t>(T), 1u,
               crefs, 3, &cc, sizeof(cc), 256u, 1u, 1u);
}

void HtrW11Kernels::moe_routed_decode_k3p_rht_x(const htr::HrxContext& ctx,
                                                const htr::HrxBuffer& x_bf16,
                                                const HtrW11MoeLayer& layer,
                                                const htr::HrxBuffer& topk_ids_i32,
                                                const htr::HrxBuffer& scratch_x_rot,
                                                int T, int top_k,
                                                bool skip_rht_x) const {
  if (!has_moe_k3p_) throw std::runtime_error("moe_routed_decode_k3p_rht_x: k3p module not loaded");
  if (T <= 0 || top_k <= 0) return;
  const HtrW11MoePool& w13 = layer.w13;
  if (w13.shared_layer_su) {
    if (!skip_rht_x) {
      rht128_bf16(ctx, scratch_x_rot, 0, x_bf16, 0, w13.su, 0, T, w13.N, /*out_f16=*/true);
    }
  } else {
    hrx_buffer_ref_t rrefs[4] = {
        x_bf16.ref(), topk_ids_i32.ref(), w13.su.ref(), scratch_x_rot.ref(),
    };
    MoeRhtPerExpConsts rc{w13.N, top_k};
    ctx.dispatch(mod_moe_, "htr_w11_moe_rht128_per_expert_f16",
                 static_cast<uint32_t>(w13.N / 128), static_cast<uint32_t>(top_k), static_cast<uint32_t>(T),
                 rrefs, 4, &rc, sizeof(rc), 32u, 1u, 1u);
  }
}

void HtrW11Kernels::moe_routed_decode_k3p_plan_w13(const htr::HrxContext& ctx,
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
                                                   float swiglu_limit,
                                                   bool run_swiglu) const {
  if (!has_moe_k3p_) throw std::runtime_error("moe_routed_decode_k3p_plan_w13: k3p module not loaded");
  if (ng_host == 0 || T <= 0 || top_k <= 0) return;
  const HtrW11MoePool& w13 = layer.w13;
  const HtrW11MoePool& w2 = layer.w2;
  const int32_t w13_x_per_slot = w13.shared_layer_su ? 0 : 1;
  hrx_buffer_ref_t refs[12] = {
      w13.qweight_pool.ref(), w13.meta.ref(), scratch_x_rot.ref(),
      plan_grp_e.ref(), plan_grp_off.ref(), plan_grp_cnt.ref(),
      plan_sorted_sl.ref(),
      w13_x_per_slot ? plan_sorted_sl.ref() : plan_sorted_tk.ref(),
      plan_num_grp.ref(),
      w13.scales.ref(), w13.sv.ref(), scratch_mid.ref(),
  };
  MoeDedupConsts dc{w13.M, w13.N, w13_x_per_slot};
  static const bool no_d8 = []() {
    const char* e = std::getenv("DSV41_NO_K3P_DEDUP8");
    return e && *e && std::atoi(e) != 0;
  }();
  static const bool no_d8_all_pw13 = []() {
    const char* e = std::getenv("DSV41_NO_K3P_D8_ALL");
    return e && *e && std::atoi(e) != 0;
  }();
  if (!no_d8 && has_moe_k3p_d8_ && (!no_d8_all_pw13 || max_cnt >= 3)) {
    ctx.dispatch(mod_moe_k3p_d8_, "k3p_soa_moe_dedup8_k12",
                 static_cast<uint32_t>(w13.M / 128), ng_host, 1u,
                 refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
  } else {
    ctx.dispatch(mod_moe_k3p_, "k3p_soa_moe_dedup_k12",
                 static_cast<uint32_t>(w13.M / 128), ng_host, 1u,
                 refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
  }
  if (!run_swiglu) return;
  const uint32_t limit_bits = std::bit_cast<uint32_t>(swiglu_limit);
  hrx_buffer_ref_t srefs[4] = {
      scratch_mid.ref(), topk_ids_i32.ref(), w2.su.ref(), scratch_h.ref(),
  };
  MoeSwigluConsts sc{w2.N, top_k, limit_bits};
  ctx.dispatch(mod_moe_, "htr_w11_moe_swiglu_rht128_f16",
               static_cast<uint32_t>(((w2.N / 128) + 7) / 8),
               static_cast<uint32_t>(top_k), static_cast<uint32_t>(T),
               srefs, 4, &sc, sizeof(sc), 256u, 1u, 1u);
}

void HtrW11Kernels::moe_routed_decode_k3p_plan_w2(const htr::HrxContext& ctx,
                                                  const HtrW11MoeLayer& layer,
                                                  const htr::HrxBuffer& scratch_h,
                                                  const htr::HrxBuffer& scratch_out,
                                                  const htr::HrxBuffer& plan_grp_e,
                                                  const htr::HrxBuffer& plan_grp_off,
                                                  const htr::HrxBuffer& plan_grp_cnt,
                                                  const htr::HrxBuffer& plan_sorted_sl,
                                                  const htr::HrxBuffer& plan_num_grp,
                                                  uint32_t ng_host, int max_cnt) const {
  if (!has_moe_k3p_) throw std::runtime_error("moe_routed_decode_k3p_plan_w2: k3p module not loaded");
  if (ng_host == 0) return;
  const HtrW11MoePool& w2 = layer.w2;
  const bool is_k16 = ((w2.k4_mask >> 16) & 1u) != 0u;
  hrx_buffer_ref_t refs[12] = {
      w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
      plan_grp_e.ref(), plan_grp_off.ref(), plan_grp_cnt.ref(),
      plan_sorted_sl.ref(), plan_sorted_sl.ref(), plan_num_grp.ref(),
      w2.scales.ref(), w2.sv.ref(), scratch_out.ref(),
  };
  MoeDedupConsts dc{w2.M, w2.N, 1};
  static const bool no_d8 = []() {
    const char* e = std::getenv("DSV41_NO_K3P_DEDUP8");
    return e && *e && std::atoi(e) != 0;
  }();
  static const bool no_d8_all_pw2 = []() {
    const char* e = std::getenv("DSV41_NO_K3P_D8_ALL");
    return e && *e && std::atoi(e) != 0;
  }();
  if (!no_d8 && has_moe_k3p_d8_ && (!no_d8_all_pw2 || max_cnt >= 3)) {
    ctx.dispatch(mod_moe_k3p_d8_, is_k16 ? "k3p_soa_moe_dedup8_k16" : "k3p_soa_moe_dedup8_k12",
                 static_cast<uint32_t>(w2.M / 128), ng_host, 1u,
                 refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
  } else {
    ctx.dispatch(mod_moe_k3p_, is_k16 ? "k3p_soa_moe_dedup_k16" : "k3p_soa_moe_dedup_k12",
                 static_cast<uint32_t>(w2.M / 128), ng_host, 1u,
                 refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
  }
}

void HtrW11Kernels::moe_routed_decode_k3p_plan_w2_bf16(const htr::HrxContext& ctx,
                                                       const HtrW11MoeLayer& layer,
                                                       const htr::HrxBuffer& scratch_h,
                                                       const htr::HrxBuffer& scratch_out_bf16,
                                                       const htr::HrxBuffer& plan_grp_e,
                                                       const htr::HrxBuffer& plan_grp_off,
                                                       const htr::HrxBuffer& plan_grp_cnt,
                                                       const htr::HrxBuffer& plan_sorted_sl,
                                                       const htr::HrxBuffer& plan_sorted_tk,
                                                       const htr::HrxBuffer& plan_num_grp,
                                                       uint32_t ng_host) const {
  if (!has_moe_k3p_d8_bf16_) throw std::runtime_error("moe_routed_decode_k3p_plan_w2_bf16: module not loaded");
  if (ng_host == 0) return;
  const HtrW11MoePool& w2 = layer.w2;
  const bool is_k16 = ((w2.k4_mask >> 16) & 1u) != 0u;
  hrx_buffer_ref_t refs[12] = {
      w2.qweight_pool.ref(), w2.meta.ref(), scratch_h.ref(),
      plan_grp_e.ref(), plan_grp_off.ref(), plan_grp_cnt.ref(),
      plan_sorted_sl.ref(), plan_sorted_tk.ref(), plan_num_grp.ref(),
      w2.scales.ref(), w2.sv.ref(), scratch_out_bf16.ref(),
  };
  // x_per_slot = 0: read scratch_h via plan_sorted_tk (local 0..nsl-1), write scratch_out_bf16 via plan_sorted_sl (global slot)!
  MoeDedupConsts dc{w2.M, w2.N, 0};
  ctx.dispatch(mod_moe_k3p_d8_, is_k16 ? "k3p_soa_moe_dedup8_bf16_k16" : "k3p_soa_moe_dedup8_bf16_k12",
               static_cast<uint32_t>(w2.M / 128), ng_host, 1u,
               refs, 12, &dc, sizeof(dc), 256u, 1u, 1u);
}

void HtrW11Kernels::moe_routed_decode_k3p_combine(const htr::HrxContext& ctx,
                                                  const htr::HrxBuffer& y_acc_f32,
                                                  const HtrW11MoeLayer& layer,
                                                  const htr::HrxBuffer& topk_wts_f32,
                                                  const htr::HrxBuffer& scratch_out,
                                                  int T, int top_k,
                                                  float route_scale) const {
  if (T <= 0 || top_k <= 0) return;
  const HtrW11MoePool& w2 = layer.w2;
  hrx_buffer_ref_t crefs[3] = {
      scratch_out.ref(), topk_wts_f32.ref(), y_acc_f32.ref(),
  };
  MoeCombineConsts cc{w2.M, top_k, std::bit_cast<uint32_t>(route_scale)};
  ctx.graph_lanes_end();
  ctx.dispatch(mod_moe_, "htr_w11_moe_combine_acc_f32",
               static_cast<uint32_t>(w2.M / 256), static_cast<uint32_t>(T), 1u,
               crefs, 3, &cc, sizeof(cc), 256u, 1u, 1u);
}

void HtrW11Kernels::moe_k3p_prefill_groups(const htr::HrxContext& ctx,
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
                                           float swiglu_limit,
                                           int min_cnt_in_batch) const {
  if (!has_moe_k3p_f16_) throw std::runtime_error("moe_k3p_prefill_groups: k3p_f16 module not loaded");
  if (max_groups == 0 || max_cnt_in_batch <= 0) return;
  const HtrW11MoePool& w13 = layer.w13;
  const HtrW11MoePool& w2 = layer.w2;
  const uint32_t limit_bits = std::bit_cast<uint32_t>(swiglu_limit);
  auto refs = [&](const HtrW11MoePool& w, const htr::HrxBuffer& in, const htr::HrxBuffer& out) {
    return std::array<hrx_buffer_ref_t, 13>{
        w.qweight_pool.ref(), w.meta.ref(), in.ref(),
        grp_e.ref(), grp_off.ref(), grp_cnt.ref(),
        sorted_sl.ref(), sorted_tk.ref(), num_grp.ref(),
        w.scales.ref(), w.sv.ref(), out.ref(), w2.su.ref()};
  };
  struct __attribute__((packed)) FusedConsts { int32_t M, N, per_slot; uint32_t limit; } fc{w13.M, w13.N, 0, limit_bits};
  const auto r1 = refs(w13, scratch_x_rot, scratch_h);
  if (min_cnt_in_batch <= 64) {
    ctx.dispatch(mod_moe_k3p_f16_, "k3p_moe_f16_fused64_k12",
                 static_cast<uint32_t>(w13.M / 256), max_groups, 1u,
                 r1.data(), 13, &fc, sizeof(fc), 512u, 1u, 1u);
  }
  if (max_cnt_in_batch > 64) {
    ctx.dispatch(mod_moe_k3p_f16_, "k3p_moe_f16_fused256_k12",
                 static_cast<uint32_t>(w13.M / 256), max_groups, 1u,
                 r1.data(), 13, &fc, sizeof(fc), 512u, 1u, 1u);
  }
  const auto r2 = refs(w2, scratch_h, scratch_out);
  MoeDedupConsts dc{w2.M, w2.N, 1};
  const bool is_k16 = ((w2.k4_mask >> 16) & 1u) != 0u;
  if (min_cnt_in_batch <= 64) {
    ctx.dispatch(mod_moe_k3p_f16_, is_k16 ? "k3p_moe_f16_s64_k16" : "k3p_moe_f16_s64_k12",
                 static_cast<uint32_t>(w2.M / 128), max_groups, 1u,
                 r2.data(), 12, &dc, sizeof(dc), 256u, 1u, 1u);
  }
  if (max_cnt_in_batch > 64) {
    ctx.dispatch(mod_moe_k3p_f16_, is_k16 ? "k3p_moe_f16_g256_k16" : "k3p_moe_f16_g256_k12",
                 static_cast<uint32_t>(w2.M / 256), max_groups, 1u,
                 r2.data(), 12, &dc, sizeof(dc), 512u, 1u, 1u);
  }
}

void HtrW11Kernels::moe_combine_bf16_to_f32(const htr::HrxContext& ctx,
                                            const htr::HrxBuffer& scratch_out_bf16,
                                            const htr::HrxBuffer& topk_wts_f32,
                                            size_t wts_off,
                                            const htr::HrxBuffer& y_acc_f32,
                                            size_t y_off,
                                            int M2, int T, int top_k,
                                            float route_scale,
                                            bool overwrite_y) const {
  hrx_buffer_ref_t crefs[3] = {scratch_out_bf16.ref(), topk_wts_f32.ref(wts_off), y_acc_f32.ref(y_off)};
  MoeCombineConsts cc{M2, top_k, std::bit_cast<uint32_t>(route_scale)};
  ctx.dispatch(mod_moe_, overwrite_y ? "htr_w11_moe_combine_set_bf16_to_f32" : "htr_w11_moe_combine_acc_bf16_to_f32",
               static_cast<uint32_t>(M2 / 1024), static_cast<uint32_t>(T), 1u,
               crefs, 3, &cc, sizeof(cc), 256u, 1u, 1u);
}

}  // namespace dsv41
