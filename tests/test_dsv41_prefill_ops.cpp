/*
 * Standalone correctness (FP64-referenced) & perf A/B harness for build/dsv41_prefill.hsaco
 *
 * === KERNEL ABI (for Campaign 15 wiring into src/dsv41_ops_hrx.cpp) ===
 *
 * 1. dsv41_mhc_post_mixes_prefill_loom_bf16 / dsv41_mhc_post_mixes_prefill_loom_f32
 *    EXACT drop-in ABI for k_mhc_post_mixes_prefill_nt_{bf16,f32}:
 *      Grid:  ((T + 15) / 16, 8, 1)
 *      Block: (256, 1, 1)   [Wave32, vgpr=96, sgpr=30/31, lds=11520 B, priv=0, spills=0]
 *      Refs (8):   [out_h, part_mix, part_ss, sub, res, cur_post, cur_comb, hc_fn]
 *      Consts (2): struct __attribute__((packed)) { int32_t T; int32_t D; };  (D % 512 == 0)
 *      Safe for in-place out_h == res and arbitrary T (including T % 16 != 0).
 *      Feeds directly into k_mhc_sinkhorn_finish(slot=0, n_sk=8).
 *
 * 2. dsv41_sparse_attn_prefill_loom
 *    Pure BF16 Wave32 WMMA prefill sparse attention (H=64 or H%32==0, HD=512, rope_dim=0, no AQ).
 *    Early -1 tile skip BEFORE any LDS write or s_barrier!
 *      Grid:  (H / 32, T, 1)
 *      Block: (512, 1, 1)   [Wave32, vgpr=96, sgpr=40, lds=23488 B, priv=0, spills=0]
 *      Refs (6):
 *        0: out_bf16        [T, H, 512] BF16 (NT-stored with slc=1, dlc=1)
 *        1: q_bf16          [T, H, 512] BF16
 *        2: win_kv_bf16     [win_size, 512] BF16
 *        3: comp_kv_u8      [comp_cap, 288] U8 (bytes 0..255 E2M1 nibbles, 256..287 E4M3 scales/16)
 *        4: comp_idxs_i32   [T, n_comp_sel] I32 (<0 masked/skipped)
 *        5: attn_sink_f32   [H] F32 (online softmax init: m = sink[h]*log2e, l = 1.0f)
 *      Consts (9, 36 B packed):
 *        struct __attribute__((packed)) {
 *          int32_t win_size;      // power of 2 when win_is_ring!=0; 0 disables window
 *          int32_t win_is_ring;   // 1: pos & (win_size-1), 0: pos - win_base_pos
 *          int32_t win_base_pos;
 *          int32_t n_comp_sel;    // 0 disables compressed KV
 *          int32_t H;             // multiple of 32 (64 for DeepSeek-V4.1)
 *          int32_t start_pos;
 *          float   scale;         // bit-cast as scale_bits (typically 1/sqrt(512))
 *          int32_t out_stride;    // elements between tokens in out_bf16 (H*512)
 *          int32_t q_stride;      // elements between tokens in q_bf16   (H*512)
 *        };
 */

#include "hrx_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

static float e4m3_u8_to_f32_host(uint8_t b) {
  uint32_t body = b & 0x7fu;
  if ((body & 0x78u) != 0u) {
    uint32_t u = (body << 20) + 0x3c000000u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
  }
  return static_cast<float>(body & 7u) * (1.0f / 512.0f);
}

static double e2m1_nib_to_f64(uint32_t nib) {
  static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  double v = kMag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

struct ErrStats {
  double cos = 0.0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

static ErrStats cmp_bf16_f64(const uint16_t* got, const double* ref, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0, e2 = 0.0, mx = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double g = static_cast<double>(bf16_to_f32(got[i]));
    double r = ref[i];
    dot += g * r;
    na += g * g;
    nb += r * r;
    double d = g - r;
    e2 += d * d;
    if (std::fabs(d) > mx) mx = std::fabs(d);
  }
  return ErrStats{dot / (std::sqrt(na * nb) + 1e-30), std::sqrt(e2 / (nb + 1e-30)), mx};
}

static ErrStats cmp_f32_f64(const float* got, const double* ref, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0, e2 = 0.0, mx = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double g = static_cast<double>(got[i]);
    double r = ref[i];
    dot += g * r;
    na += g * g;
    nb += r * r;
    double d = g - r;
    e2 += d * d;
    if (std::fabs(d) > mx) mx = std::fabs(d);
  }
  return ErrStats{dot / (std::sqrt(na * nb) + 1e-30), std::sqrt(e2 / (nb + 1e-30)), mx};
}

static inline uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

static inline float rand_f32(uint32_t& s, float lo, float hi) {
  float u = static_cast<float>(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
  return lo + (hi - lo) * u;
}

static float bench_ms(const htr::HrxContext& ctx, int warmup, int iters, auto&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  ctx.sync();
  auto e0 = ctx.create_event(true);
  auto e1 = ctx.create_event(true);
  ctx.record_event(e0);
  for (int i = 0; i < iters; ++i) fn();
  ctx.record_event(e1);
  ctx.sync();
  float ms = ctx.elapsed_ms(e0, e1) / static_cast<float>(iters);
  hrx_event_release(e0);
  hrx_event_release(e1);
  return ms;
}

// Baseline symbols in build/dsv41_ops.hsaco
static constexpr const char* kSymBaseMhcPost =
    "_ZN5dsv4112_GLOBAL__N_110k_mhc_postEPtPKtS3_PKfS5_ii";
static constexpr const char* kSymBaseMhcMixesBf16 = "k_mhc_mixes_part_bf16";
static constexpr const char* kSymBaseMhcPrefillNtBf16 = "k_mhc_post_mixes_prefill_nt_bf16";
static constexpr const char* kSymBaseMhcPrefillNtF32 = "k_mhc_post_mixes_prefill_nt_f32";
static constexpr const char* kSymBaseMhcSinkhornFinish =
    "_ZN5dsv4112_GLOBAL__N_121k_mhc_sinkhorn_finishEPfS1_S1_PKfS3_iS3_S3_iffi";
static constexpr const char* kSymBaseSparseAttnWmma = "k_sparse_attn_mqa_wmma";

// New Loom symbols in build/dsv41_prefill.hsaco
static constexpr const char* kSymLoomMhcBf16 = "dsv41_mhc_post_mixes_prefill_loom_bf16";
static constexpr const char* kSymLoomMhcF32  = "dsv41_mhc_post_mixes_prefill_loom_f32";
static constexpr const char* kSymLoomSparseAttn = "dsv41_sparse_attn_prefill_loom";

struct __attribute__((packed)) MhcConsts {
  int32_t T;
  int32_t D;
};

struct __attribute__((packed)) LoomSparseConsts {
  int32_t win_size;
  int32_t win_is_ring;
  int32_t win_base_pos;
  int32_t n_comp_sel;
  int32_t H;
  int32_t start_pos;
  float   scale;
  int32_t out_stride;
  int32_t q_stride;
};

struct __attribute__((packed)) BaseSparseConsts {
  int32_t ws, ring, wbp, ncs, H, D, rd, sp;
  float   sc;
  int32_t ostr, qstr;
};

struct __attribute__((packed)) SinkhornConsts {
  int32_t slot, D;
  float   rms_eps, hc_eps;
  int32_t sinkhorn_iters;
};

struct __attribute__((packed)) MhcPostConsts {
  int32_t T, D;
};

static bool has_export(const htr::HrxModule& mod, const char* sym) {
  auto all = mod.list_exports();
  for (const auto& s : all) {
    if (s == sym) return true;
  }
  return false;
}

static int test_mhc_correctness(const htr::HrxContext& ctx,
                                const htr::HrxModule& loom_mod,
                                const htr::HrxModule& base_mod) {
  int fails = 0;
  constexpr int D = 5120;
  constexpr int K = 4 * D;
  constexpr int MIX = 24;
  constexpr int SK = 8;
  uint32_t rng = 0x12345678u;

  auto b_hc_fn = ctx.alloc_buffer(size_t(MIX) * K * 2, true, true);
  auto* hc_p = static_cast<uint16_t*>(b_hc_fn.host_ptr());
  for (size_t i = 0; i < size_t(MIX) * K; ++i) {
    hc_p[i] = f32_to_bf16_rne(rand_f32(rng, -0.04f, 0.04f));
  }

  auto b_scale = ctx.alloc_buffer(3 * sizeof(float), true, true);
  auto b_base = ctx.alloc_buffer(MIX * sizeof(float), true, true);
  for (int i = 0; i < 3; ++i) static_cast<float*>(b_scale.host_ptr())[i] = 0.1f + 0.05f * i;
  for (int i = 0; i < MIX; ++i) static_cast<float*>(b_base.host_ptr())[i] = rand_f32(rng, -0.1f, 0.1f);

  const int ts[] = {16, 65};
  for (int T : ts) {
    for (int sub_f32 = 0; sub_f32 <= 1; ++sub_f32) {
      for (int inplace = 0; inplace <= 1; ++inplace) {
        auto b_res = ctx.alloc_buffer(size_t(T) * K * 2, true, true);
        auto b_out = ctx.alloc_buffer(size_t(T) * K * 2, true, true);
        auto b_sub = ctx.alloc_buffer(size_t(T) * D * (sub_f32 ? 4 : 2), true, true);
        auto b_post = ctx.alloc_buffer(size_t(T) * 4 * sizeof(float), true, true);
        auto b_comb = ctx.alloc_buffer(size_t(T) * 16 * sizeof(float), true, true);
        auto b_pmix = ctx.alloc_buffer(size_t(T) * MIX * SK * sizeof(float), true, true);
        auto b_pss  = ctx.alloc_buffer(size_t(T) * SK * sizeof(float), true, true);

        std::vector<uint16_t> res_init(size_t(T) * K);
        for (size_t i = 0; i < res_init.size(); ++i) {
          res_init[i] = f32_to_bf16_rne(rand_f32(rng, -0.8f, 0.8f));
        }
        std::memcpy(b_res.host_ptr(), res_init.data(), res_init.size() * 2);
        std::memset(b_out.host_ptr(), 0xAA, b_out.size());
        std::memset(b_pmix.host_ptr(), 0xFF, b_pmix.size());
        std::memset(b_pss.host_ptr(), 0xFF, b_pss.size());

        std::vector<double> sub_ref(size_t(T) * D);
        for (size_t i = 0; i < sub_ref.size(); ++i) {
          float v = rand_f32(rng, -0.8f, 0.8f);
          if (sub_f32) {
            static_cast<float*>(b_sub.host_ptr())[i] = v;
            sub_ref[i] = static_cast<double>(v);
          } else {
            uint16_t bv = f32_to_bf16_rne(v);
            static_cast<uint16_t*>(b_sub.host_ptr())[i] = bv;
            sub_ref[i] = static_cast<double>(bf16_to_f32(bv));
          }
        }
        for (int t = 0; t < T; ++t) {
          for (int s = 0; s < 4; ++s) {
            static_cast<float*>(b_post.host_ptr())[t * 4 + s] = rand_f32(rng, 0.0f, 1.5f);
          }
          for (int i = 0; i < 4; ++i) {
            double row_sum = 0.0;
            for (int j = 0; j < 4; ++j) {
              float c = rand_f32(rng, 0.05f, 0.5f);
              static_cast<float*>(b_comb.host_ptr())[t * 16 + i * 4 + j] = c;
              row_sum += c;
            }
            for (int j = 0; j < 4; ++j) {
              static_cast<float*>(b_comb.host_ptr())[t * 16 + i * 4 + j] /= static_cast<float>(row_sum);
            }
          }
        }

        // FP64 reference
        std::vector<double> h_ref(size_t(T) * K, 0.0);
        std::vector<double> pmix_ref(size_t(T) * MIX * SK, 0.0);
        std::vector<double> pss_ref(size_t(T) * SK, 0.0);
        const int d_chunk = D / SK;
        for (int t = 0; t < T; ++t) {
          const float* pp = static_cast<const float*>(b_post.host_ptr()) + t * 4;
          const float* cp = static_cast<const float*>(b_comb.host_ptr()) + t * 16;
          for (int sk = 0; sk < SK; ++sk) {
            int d0 = sk * d_chunk;
            int d1 = d0 + d_chunk;
            double ss = 0.0;
            for (int d = d0; d < d1; ++d) {
              double r[4];
              for (int i = 0; i < 4; ++i) r[i] = bf16_to_f32(res_init[size_t(t) * K + i * D + d]);
              double sv = sub_ref[size_t(t) * D + d];
              for (int s = 0; s < 4; ++s) {
                double hv = pp[s] * sv;
                for (int i = 0; i < 4; ++i) hv += cp[i * 4 + s] * r[i];
                uint16_t hbf = f32_to_bf16_rne(static_cast<float>(hv));
                double hq = bf16_to_f32(hbf);
                h_ref[size_t(t) * K + s * D + d] = hq;
                ss += hq * hq;
              }
            }
            pss_ref[size_t(t) * SK + sk] = ss;
            for (int r = 0; r < MIX; ++r) {
              double acc = 0.0;
              for (int s = 0; s < 4; ++s) {
                for (int d = d0; d < d1; ++d) {
                  double hv = h_ref[size_t(t) * K + s * D + d];
                  double wv = bf16_to_f32(hc_p[size_t(r) * K + s * D + d]);
                  acc += hv * wv;
                }
              }
              pmix_ref[(size_t(t) * MIX + r) * SK + sk] = acc;
            }
          }
        }

        const htr::HrxBuffer& dst_h = inplace ? b_res : b_out;
        hrx_buffer_ref_t refs[8] = {
            dst_h.ref(), b_pmix.ref(), b_pss.ref(),
            b_sub.ref(), b_res.ref(), b_post.ref(), b_comb.ref(), b_hc_fn.ref()};
        MhcConsts c{T, D};
        ctx.dispatch(loom_mod, sub_f32 ? kSymLoomMhcF32 : kSymLoomMhcBf16,
                     static_cast<uint32_t>((T + 15) / 16), 8u, 1u,
                     refs, 8, &c, sizeof(c), 256u, 1u, 1u);
        ctx.sync();

        auto eh = cmp_bf16_f64(static_cast<const uint16_t*>(dst_h.host_ptr()), h_ref.data(), h_ref.size());
        auto em = cmp_f32_f64(static_cast<const float*>(b_pmix.host_ptr()), pmix_ref.data(), pmix_ref.size());
        auto es = cmp_f32_f64(static_cast<const float*>(b_pss.host_ptr()), pss_ref.data(), pss_ref.size());
        bool ok = (eh.cos > 0.9999 && eh.rel_l2 < 5e-3 &&
                   em.cos > 0.9999 && em.rel_l2 < 5e-3 &&
                   es.cos > 0.9999 && es.rel_l2 < 5e-3);
        std::printf("[MHC] T=%3d %s %-7s: h(cos=%.7f rl2=%.2e) mix(cos=%.7f rl2=%.2e) ss(cos=%.7f rl2=%.2e) -> %s\n",
                    T, sub_f32 ? "f32 " : "bf16", inplace ? "inplace" : "oop",
                    eh.cos, eh.rel_l2, em.cos, em.rel_l2, es.cos, es.rel_l2, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;

        // Smoke-check handoff into k_mhc_sinkhorn_finish(slot=0, n_sk=8)
        if (has_export(base_mod, kSymBaseMhcSinkhornFinish) && T == 65 && !inplace && !sub_f32) {
          auto b_pre_o = ctx.alloc_buffer(size_t(T) * 4 * sizeof(float), true, true);
          auto b_post_o = ctx.alloc_buffer(size_t(T) * 4 * sizeof(float), true, true);
          auto b_comb_o = ctx.alloc_buffer(size_t(T) * 16 * sizeof(float), true, true);
          hrx_buffer_ref_t srefs[7] = {
              b_pre_o.ref(), b_post_o.ref(), b_comb_o.ref(),
              b_pmix.ref(), b_pss.ref(), b_scale.ref(), b_base.ref()};
          SinkhornConsts sc{0, D, 1e-6f, 1e-6f, 20};
          ctx.dispatch(base_mod, kSymBaseMhcSinkhornFinish,
                       static_cast<uint32_t>(T), 1u, 1u, srefs, 7, &sc, sizeof(sc), 32u, 1u, 1u);
          ctx.sync();
          bool finite = true;
          for (int i = 0; i < T * 16; ++i) {
            if (!std::isfinite(static_cast<const float*>(b_comb_o.host_ptr())[i])) finite = false;
          }
          std::printf("[MHC] sinkhorn_finish handoff T=65 finite=%s -> %s\n",
                      finite ? "yes" : "no", finite ? "PASS" : "FAIL");
          if (!finite) ++fails;
        }
      }
    }
  }
  // Deterministic tail-wave race stress test (T=35 and T=65, 20 iters in-place)
  for (int T : {35, 65}) {
    auto b_res = ctx.alloc_buffer(size_t(T) * K * 2, true, true);
    std::vector<uint16_t> b_res_orig(size_t(T) * K);
    for (auto& v : b_res_orig) v = f32_to_bf16_rne(rand_f32(rng, -0.5f, 0.5f));
    auto b_sub = ctx.alloc_buffer(size_t(T) * D * 2, true, true);
    std::vector<uint16_t> sub_h(size_t(T) * D);
    for (auto& v : sub_h) v = f32_to_bf16_rne(rand_f32(rng, -0.3f, 0.3f));
    std::memcpy(b_sub.host_ptr(), sub_h.data(), sub_h.size() * 2);
    auto b_post = ctx.alloc_buffer(size_t(T) * 4 * sizeof(float), true, true);
    auto b_comb = ctx.alloc_buffer(size_t(T) * 16 * sizeof(float), true, true);
    std::vector<float> post_h(size_t(T) * 4), comb_h(size_t(T) * 16);
    for (auto& v : post_h) v = rand_f32(rng, 0.1f, 0.9f);
    for (auto& v : comb_h) v = rand_f32(rng, 0.0f, 0.5f);
    std::memcpy(b_post.host_ptr(), post_h.data(), post_h.size() * 4);
    std::memcpy(b_comb.host_ptr(), comb_h.data(), comb_h.size() * 4);
    auto b_pmix = ctx.alloc_buffer(size_t(T) * MIX * SK * sizeof(float), true, true);
    auto b_pss  = ctx.alloc_buffer(size_t(T) * SK * sizeof(float), true, true);
    std::vector<double> h_ref(size_t(T) * K, 0.0);
    for (int t0 = 0; t0 < T; ++t0) {
      for (int s = 0; s < 4; ++s) {
        double psv = post_h[t0 * 4 + s];
        for (int d = 0; d < D; ++d) {
          double acc = psv * double(bf16_to_f32(sub_h[size_t(t0) * D + d]));
          for (int src = 0; src < 4; ++src) {
            acc += double(comb_h[t0 * 16 + src * 4 + s]) *
                   double(bf16_to_f32(b_res_orig[size_t(t0) * K + src * D + d]));
          }
          h_ref[size_t(t0) * K + s * D + d] = acc;
        }
      }
    }
    MhcConsts c{T, D};
    double worst_rl2 = 0.0;
    double min_cos = 1.0;
    for (int it = 0; it < 20; ++it) {
      std::memcpy(b_res.host_ptr(), b_res_orig.data(), b_res_orig.size() * 2);
      hrx_buffer_ref_t refs[8] = {
          b_res.ref(), b_pmix.ref(), b_pss.ref(),
          b_sub.ref(), b_res.ref(), b_post.ref(), b_comb.ref(), b_hc_fn.ref()};
      ctx.dispatch(loom_mod, kSymLoomMhcBf16, static_cast<uint32_t>((T + 15) / 16), 8u, 1u,
                   refs, 8, &c, sizeof(c), 256u, 1u, 1u);
      ctx.sync();
      auto eh = cmp_bf16_f64(static_cast<const uint16_t*>(b_res.host_ptr()), h_ref.data(), h_ref.size());
      worst_rl2 = std::max(worst_rl2, eh.rel_l2);
      min_cos = std::min(min_cos, eh.cos);
    }
    bool ok = (min_cos > 0.9999 && worst_rl2 < 5e-3);
    std::printf("[MHC] stress T=%2d bf16 inplace x20: min_cos=%.7f max_rl2=%.2e -> %s\n",
                T, min_cos, worst_rl2, ok ? "PASS" : "FAIL");
    if (!ok) ++fails;
  }
  return fails;
}

static void bench_mhc(const htr::HrxContext& ctx,
                      const htr::HrxModule& loom_mod,
                      const htr::HrxModule& base_mod) {
  constexpr int D = 5120;
  constexpr int K = 4 * D;
  constexpr int MIX = 24;
  constexpr int SK = 8;
  const bool has_base_pf = has_export(base_mod, kSymBaseMhcPrefillNtBf16) &&
                           has_export(base_mod, kSymBaseMhcPrefillNtF32);
  const bool has_base_2k = has_export(base_mod, kSymBaseMhcPost) &&
                           has_export(base_mod, kSymBaseMhcMixesBf16);
  auto b_hc_fn = ctx.alloc_buffer(size_t(MIX) * K * 2, true, false);
  auto b_zero = ctx.alloc_buffer(64, true, true); std::memset(b_zero.host_ptr(), 0, 64);
  std::printf("\n=== mHC Prefill Perf A/B (D=5120, bf16 & f32) ===\n");
  const int ts[] = {65, 512, 1024, 2048};
  for (int T : ts) {
    auto b_res = ctx.alloc_buffer(size_t(T) * K * 2, true, false);
    auto b_sub_b = ctx.alloc_buffer(size_t(T) * D * 2, true, false);
    auto b_sub_f = ctx.alloc_buffer(size_t(T) * D * 4, true, false);
    auto b_post = ctx.alloc_buffer(size_t(T) * 4 * sizeof(float), true, false);
    auto b_comb = ctx.alloc_buffer(size_t(T) * 16 * sizeof(float), true, false);
    auto b_pmix = ctx.alloc_buffer(size_t(T) * MIX * SK * sizeof(float), true, false);
    auto b_pss  = ctx.alloc_buffer(size_t(T) * SK * sizeof(float), true, false);
    auto b_pmix40 = ctx.alloc_buffer(size_t(T) * MIX * 40 * sizeof(float), true, false);
    auto b_pss40  = ctx.alloc_buffer(size_t(T) * 40 * sizeof(float), true, false);
    MhcConsts c{T, D};
    uint32_t gx = static_cast<uint32_t>((T + 15) / 16);
    int iters = (T <= 512) ? 20 : 10;

    hrx_buffer_ref_t rb[8] = {
        b_res.ref(), b_pmix.ref(), b_pss.ref(),
        b_sub_b.ref(), b_res.ref(), b_post.ref(), b_comb.ref(), b_hc_fn.ref()};
    hrx_buffer_ref_t rf[8] = {
        b_res.ref(), b_pmix.ref(), b_pss.ref(),
        b_sub_f.ref(), b_res.ref(), b_post.ref(), b_comb.ref(), b_hc_fn.ref()};

    float loom_b = bench_ms(ctx, 3, iters, [&] {
      ctx.dispatch(loom_mod, kSymLoomMhcBf16, gx, 8u, 1u, rb, 8, &c, sizeof(c), 256u, 1u, 1u);
    });
    float loom_f = bench_ms(ctx, 3, iters, [&] {
      ctx.dispatch(loom_mod, kSymLoomMhcF32, gx, 8u, 1u, rf, 8, &c, sizeof(c), 256u, 1u, 1u);
    });
    float base_pf_b = has_base_pf ? bench_ms(ctx, 3, iters, [&] {
      ctx.dispatch(base_mod, kSymBaseMhcPrefillNtBf16, gx, 8u, 1u, rb, 8, &c, sizeof(c), 256u, 1u, 1u);
    }) : -1.0f;
    float base_pf_f = has_base_pf ? bench_ms(ctx, 3, iters, [&] {
      ctx.dispatch(base_mod, kSymBaseMhcPrefillNtF32, gx, 8u, 1u, rf, 8, &c, sizeof(c), 256u, 1u, 1u);
    }) : -1.0f;
    float base_2k = has_base_2k ? bench_ms(ctx, 3, iters, [&] {
      hrx_buffer_ref_t pr[5] = {b_res.ref(), b_sub_b.ref(), b_res.ref(), b_post.ref(), b_comb.ref()};
      MhcPostConsts pc{T, D};
      ctx.dispatch(base_mod, kSymBaseMhcPost, static_cast<uint32_t>((size_t(T) * D + 255) / 256), 1u, 1u,
                   pr, 5, &pc, sizeof(pc), 256u, 1u, 1u);
      hrx_buffer_ref_t mr[5] = {b_pmix40.ref(), b_pss40.ref(), b_res.ref(), b_hc_fn.ref(), b_zero.ref()};
      struct __attribute__((packed)) MixC { int32_t slot, D; } mc{0, D};
      ctx.dispatch(base_mod, kSymBaseMhcMixesBf16, 24u * 8u, static_cast<uint32_t>(T), 1u,
                   mr, 5, &mc, sizeof(mc), 256u, 1u, 1u);
    }) : -1.0f;
    std::printf("  T=%4d: bf16 loom=%6.3f ms vs nt=%6.3f ms (%.2fx) vs 2k=%6.3f ms (%.2fx) | f32 loom=%6.3f ms vs nt=%6.3f ms (%.2fx)\n",
                T, loom_b, base_pf_b, base_pf_b / loom_b, base_2k, base_2k / loom_b,
                loom_f, base_pf_f, base_pf_f / loom_f);
  }
}

static int test_sparse_attn_correctness(const htr::HrxContext& ctx,
                                        const htr::HrxModule& loom_mod) {
  int fails = 0;
  constexpr int H = 64;
  constexpr int D = 512;
  constexpr int WIN = 128;
  constexpr int N_COMP_SLOTS = 256;
  constexpr size_t SLOT_BYTES = 288;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  uint32_t rng = 0xCAFEBABEu;

  auto b_win = ctx.alloc_buffer(size_t(WIN) * D * 2, true, true);
  auto* wp = static_cast<uint16_t*>(b_win.host_ptr());
  for (size_t i = 0; i < size_t(WIN) * D; ++i) {
    wp[i] = f32_to_bf16_rne(rand_f32(rng, -0.5f, 0.5f));
  }

  auto b_comp = ctx.alloc_buffer(size_t(N_COMP_SLOTS) * SLOT_BYTES, true, true);
  auto* cp = static_cast<uint8_t*>(b_comp.host_ptr());
  std::vector<double> comp_f64(size_t(N_COMP_SLOTS) * D, 0.0);
  for (int s = 0; s < N_COMP_SLOTS; ++s) {
    uint8_t* sp = cp + size_t(s) * SLOT_BYTES;
    for (int b = 0; b < D / 2; ++b) {
      uint8_t lo = static_cast<uint8_t>(xorshift32(rng) & 0x0Fu);
      uint8_t hi = static_cast<uint8_t>(xorshift32(rng) & 0x0Fu);
      sp[b] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (int b = 0; b < D / 16; ++b) {
      uint8_t sc = static_cast<uint8_t>(0x20 + (xorshift32(rng) & 0x0Fu));
      sp[D / 2 + b] = sc;
      double sf = static_cast<double>(e4m3_u8_to_f32_host(sc));
      for (int e = 0; e < 16; ++e) {
        int d = b * 16 + e;
        uint8_t byte = sp[d >> 1];
        uint32_t nib = (d & 1) ? (byte >> 4) : (byte & 0x0Fu);
        comp_f64[size_t(s) * D + d] = sf * e2m1_nib_to_f64(nib);
      }
    }
  }

  auto b_sink = ctx.alloc_buffer(size_t(H) * sizeof(float), true, true);
  auto* sinkp = static_cast<float*>(b_sink.host_ptr());
  for (int h = 0; h < H; ++h) sinkp[h] = -0.6f + 0.025f * h;

  struct Case { const char* name; int T; int ncs; int start_pos; int win_base_pos; int neg_mode; };
  // neg_mode: 0=no -1, 1=48% full -1 tiles, 2=single -1 in tail
  const Case cases[] = {
      {"cr0_win_only_t16",   16,   0,   0,   0, 0},
      {"cr0_ring_wrap_t17",  17,   0, 200,   0, 0},
      {"tail_ncs24_t8",       8,  24,  10,   0, 2},
      {"cr2_48pct_skip_t16", 16, 256,  64,   0, 1},
      {"cr1_full512_t8",      8, 512, 128,   0, 0},
      {"ced_clamp_t128_sp512", 128, 256, 512, 512, 1},
  };

  for (const auto& tc : cases) {
    auto b_q = ctx.alloc_buffer(size_t(tc.T) * H * D * 2, true, true);
    auto b_out = ctx.alloc_buffer(size_t(tc.T) * H * D * 2, true, true);
    auto b_cidx = ctx.alloc_buffer(size_t(std::max(1, tc.T * tc.ncs)) * sizeof(int32_t), true, true);
    auto* qp = static_cast<uint16_t*>(b_q.host_ptr());
    for (size_t i = 0; i < size_t(tc.T) * H * D; ++i) {
      qp[i] = f32_to_bf16_rne(rand_f32(rng, -0.6f, 0.6f));
    }
    auto* cidxp = static_cast<int32_t*>(b_cidx.host_ptr());
    for (int t = 0; t < tc.T; ++t) {
      for (int j = 0; j < tc.ncs; ++j) {
        int tile = j >> 4;
        int32_t val = static_cast<int32_t>((t * 17 + j * 13) % N_COMP_SLOTS);
        if (tc.neg_mode == 1 && (tile & 1) == 1) val = -1;  // ~50% full -1 tiles!
        if (tc.neg_mode == 2 && j == 19) val = -1;
        cidxp[size_t(t) * tc.ncs + j] = val;
      }
    }
    std::memset(b_out.host_ptr(), 0x55, b_out.size());

    hrx_buffer_ref_t refs[6] = {
        b_out.ref(), b_q.ref(), b_win.ref(), b_comp.ref(), b_cidx.ref(), b_sink.ref()};
    LoomSparseConsts c{WIN, 1, tc.win_base_pos, tc.ncs, H, tc.start_pos, scale, H * D, H * D};
    ctx.dispatch(loom_mod, kSymLoomSparseAttn,
                 static_cast<uint32_t>(H / 32), static_cast<uint32_t>(tc.T), 1u,
                 refs, 6, &c, sizeof(c), 512u, 1u, 1u);
    ctx.sync();

    // FP64 reference
    std::vector<double> ref_out(size_t(tc.T) * H * D, 0.0);
    for (int t = 0; t < tc.T; ++t) {
      int pos = tc.start_pos + t;
      int w0 = std::max(std::max(0, tc.win_base_pos), pos - WIN + 1);
      for (int h = 0; h < H; ++h) {
        double qf[D];
        for (int d = 0; d < D; ++d) qf[d] = bf16_to_f32(qp[(size_t(t) * H + h) * D + d]);
        std::vector<double> scores;
        std::vector<int> kv_src;  // >=0 win slot, <0 comp -(cid+1)
        for (int p = w0; p <= pos; ++p) {
          int sl = p & (WIN - 1);
          double dot = 0.0;
          for (int d = 0; d < D; ++d) dot += qf[d] * bf16_to_f32(wp[size_t(sl) * D + d]);
          scores.push_back(dot * static_cast<double>(scale));
          kv_src.push_back(sl);
        }
        for (int j = 0; j < tc.ncs; ++j) {
          int cid = cidxp[size_t(t) * tc.ncs + j];
          if (cid < 0) continue;
          double dot = 0.0;
          const double* kv = &comp_f64[size_t(cid) * D];
          for (int d = 0; d < D; ++d) dot += qf[d] * kv[d];
          scores.push_back(dot * static_cast<double>(scale));
          kv_src.push_back(-(cid + 1));
        }
        double mx = static_cast<double>(sinkp[h]);
        for (double s : scores) mx = std::max(mx, s);
        double denom = std::exp(static_cast<double>(sinkp[h]) - mx);
        double acc[D] = {};
        for (size_t k = 0; k < scores.size(); ++k) {
          double w = std::exp(scores[k] - mx);
          denom += w;
          if (kv_src[k] >= 0) {
            const uint16_t* row = &wp[size_t(kv_src[k]) * D];
            for (int d = 0; d < D; ++d) acc[d] += w * bf16_to_f32(row[d]);
          } else {
            const double* kv = &comp_f64[size_t(-kv_src[k] - 1) * D];
            for (int d = 0; d < D; ++d) acc[d] += w * kv[d];
          }
        }
        double inv = 1.0 / denom;
        for (int d = 0; d < D; ++d) ref_out[(size_t(t) * H + h) * D + d] = acc[d] * inv;
      }
    }

    auto st = cmp_bf16_f64(static_cast<const uint16_t*>(b_out.host_ptr()), ref_out.data(), ref_out.size());
    bool ok = (st.cos > 0.9999 && st.rel_l2 < 5e-3);
    std::printf("[ATTN] %-20s T=%2d ncs=%3d sp=%3d: cos=%.7f rel_l2=%.3e max_abs=%.3e -> %s\n",
                tc.name, tc.T, tc.ncs, tc.start_pos, st.cos, st.rel_l2, st.max_abs, ok ? "PASS" : "FAIL");
    if (!ok) ++fails;
  }
  return fails;
}

static void bench_sparse_attn(const htr::HrxContext& ctx,
                              const htr::HrxModule& loom_mod,
                              const htr::HrxModule& base_mod) {
  constexpr int H = 64;
  constexpr int D = 512;
  constexpr int WIN = 128;
  constexpr int N_COMP_SLOTS = 512;
  constexpr size_t SLOT_BYTES = 288;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const bool has_base = has_export(base_mod, kSymBaseSparseAttnWmma);

  auto b_win = ctx.alloc_buffer(size_t(WIN) * D * 2, true, false);
  auto b_comp = ctx.alloc_buffer(size_t(N_COMP_SLOTS) * SLOT_BYTES, true, false);
  auto b_sink = ctx.alloc_buffer(size_t(H) * sizeof(float), true, false);
  std::memset(b_win.host_ptr(), 0, b_win.size());
  std::memset(b_comp.host_ptr(), 0, b_comp.size());
  std::memset(b_sink.host_ptr(), 0, b_sink.size());

  std::printf("\n=== Sparse Attention Prefill Perf A/B (H=64, D=512, WIN=128) ===\n");
  struct CrCfg { const char* tag; int ncs; int neg_pct; };
  const CrCfg cfgs[] = {
      {"cr0_win",      0,  0},
      {"cr2_48pct",  512, 48},
      {"cr1_full",   512,  0},
  };
  const int ts[] = {512, 1024, 2048};
  for (int T : ts) {
    auto b_q = ctx.alloc_buffer(size_t(T) * H * D * 2, true, false);
    auto b_out = ctx.alloc_buffer(size_t(T) * H * D * 2, true, false);
    std::memset(b_q.host_ptr(), 0, b_q.size());
    std::memset(b_out.host_ptr(), 0, b_out.size());
    for (const auto& cfg : cfgs) {
      auto b_cidx = ctx.alloc_buffer(size_t(std::max(1, T * cfg.ncs)) * sizeof(int32_t), true, false);
      auto* cidxp = static_cast<int32_t*>(b_cidx.host_ptr());
      int n_tiles = (cfg.ncs + 15) / 16;
      for (int t = 0; t < T; ++t) {
        for (int j = 0; j < cfg.ncs; ++j) {
          int tile = j >> 4;
          bool skip = (cfg.neg_pct > 0) && ((tile * 100 / std::max(1, n_tiles)) < cfg.neg_pct);
          cidxp[size_t(t) * cfg.ncs + j] = skip ? -1 : ((t * 7 + j * 3) % N_COMP_SLOTS);
        }
      }
      hrx_buffer_ref_t lrefs[6] = {
          b_out.ref(), b_q.ref(), b_win.ref(), b_comp.ref(), b_cidx.ref(), b_sink.ref()};
      LoomSparseConsts lc{WIN, 1, 0, cfg.ncs, H, 128, scale, H * D, H * D};
      hrx_buffer_ref_t brefs[8] = {
          b_out.ref(), b_q.ref(), b_win.ref(), b_comp.ref(), b_cidx.ref(), b_sink.ref(),
          b_sink.ref(), b_sink.ref()};
      BaseSparseConsts bc{WIN, 1, 0, cfg.ncs, H, D, 0, 128, scale, H * D, H * D};

      int iters = (T <= 512) ? 10 : 5;
      float loom_ms = bench_ms(ctx, 2, iters, [&] {
        ctx.dispatch(loom_mod, kSymLoomSparseAttn,
                     static_cast<uint32_t>(H / 32), static_cast<uint32_t>(T), 1u,
                     lrefs, 6, &lc, sizeof(lc), 512u, 1u, 1u);
      });
      float base_ms = has_base ? bench_ms(ctx, 2, iters, [&] {
        ctx.dispatch(base_mod, kSymBaseSparseAttnWmma,
                     static_cast<uint32_t>(H / 64), static_cast<uint32_t>(T), 1u,
                     brefs, 8, &bc, sizeof(bc), 512u, 1u, 1u);
      }) : -1.0f;
      std::printf("  T=%4d %-10s: loom=%7.3f ms vs mqa_wmma=%7.3f ms (%.2fx)\n",
                  T, cfg.tag, loom_ms, base_ms, base_ms / loom_ms);
    }
  }
}

static int test_sparse_attn_woa8_correctness(const htr::HrxContext& ctx,
                                             const htr::HrxModule& loom_mod,
                                             const htr::HrxModule& base_mod) {
  std::printf("\n=== Fused sparse_attn_woa8_i8_prefill_loom parity test ===\n");
  auto rht_mod = ctx.load_hsaco("build/htr_w11_rht128.hsaco");
  const char* kSymRope = "_ZN5dsv4112_GLOBAL__N_114k_rope_inplaceEPtPKfS3_iiiiiib";
  const char* kSymWoa8I8 = "htr_w11_woa8_rht128_bf16_to_i8";
  const char* kSymFused = "dsv41_sparse_attn_woa8_i8_prefill_loom";

  constexpr int H = 64, D = 512, WIN = 128, ROPE_DIM = 64, HALF = 32;
  constexpr int N_G = 4096, I8_STRIDE = 4352, SU_G_BYTES = N_G / 8;
  constexpr int N_COMP_SLOTS = 64, MAX_POS = 512;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  struct Case { const char* name; int T; int start_pos; int win_is_ring; int win_base_pos; int ncs; };
  const Case cases[] = {
      {"T128_ring",      128, 128, 1,   0, 32},
      {"T128_ced_clamp", 128, 128, 0, 128, 32},
      {"T256_lin0",      256,   0, 0,   0, 16},
  };

  auto b_freq = ctx.alloc_buffer(HALF * sizeof(double), true, true);
  auto b_cos  = ctx.alloc_buffer(MAX_POS * HALF * sizeof(float), true, true);
  auto b_sin  = ctx.alloc_buffer(MAX_POS * HALF * sizeof(float), true, true);
  auto* fp = static_cast<double*>(b_freq.host_ptr());
  auto* cp = static_cast<float*>(b_cos.host_ptr());
  auto* sp = static_cast<float*>(b_sin.host_ptr());
  for (int i = 0; i < HALF; ++i) {
    double f = std::pow(10000.0, -2.0 * i / double(ROPE_DIM));
    fp[i] = f;
    for (int pos = 0; pos < MAX_POS; ++pos) {
      double ang = double(pos) * f;
      cp[pos * HALF + i] = static_cast<float>(std::cos(ang));
      sp[pos * HALF + i] = static_cast<float>(std::sin(ang));
    }
  }

  auto b_su = ctx.alloc_buffer(8 * SU_G_BYTES, true, true);
  auto* sup = static_cast<uint8_t*>(b_su.host_ptr());
  uint64_t rng = 0x123456789ABCDEF0ULL;
  auto next_u32 = [&]() -> uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(rng >> 32);
  };
  auto next_f = [&]() -> float {
    return (float(int32_t(next_u32() & 0xFFFF) - 32768) / 32768.0f) * 0.5f;
  };
  for (int i = 0; i < 8 * SU_G_BYTES; ++i) sup[i] = static_cast<uint8_t>(next_u32() & 0xFF);

  auto b_win  = ctx.alloc_buffer(256 * D * 2, true, true);
  auto* wp = static_cast<uint16_t*>(b_win.host_ptr());
  for (int i = 0; i < 256 * D; ++i) wp[i] = f32_to_bf16_rne(next_f());

  auto b_comp = ctx.alloc_buffer(N_COMP_SLOTS * 288, true, true);
  auto* cmp = static_cast<uint8_t*>(b_comp.host_ptr());
  for (int s = 0; s < N_COMP_SLOTS; ++s) {
    for (int i = 0; i < 256; ++i) cmp[s * 288 + i] = static_cast<uint8_t>(next_u32() & 0xFF);
    for (int i = 256; i < 288; ++i) cmp[s * 288 + i] = 0x38;  // small positive E4M3 scale
  }

  auto b_sink = ctx.alloc_buffer(H * sizeof(float), true, true);
  auto* skp = static_cast<float*>(b_sink.host_ptr());
  for (int i = 0; i < H; ++i) skp[i] = -0.5f + 0.01f * i;

  int fails = 0;
  for (const auto& tc : cases) {
    const int T = tc.T;
    auto b_q      = ctx.alloc_buffer(size_t(T) * H * D * 2, true, true);
    auto b_o_ref  = ctx.alloc_buffer(size_t(T) * H * D * 2, true, true);
    auto b_i8_ref = ctx.alloc_buffer(size_t(8) * T * I8_STRIDE, true, true);
    auto b_i8_fus = ctx.alloc_buffer(size_t(8) * T * I8_STRIDE, true, true);
    auto b_as_ref = ctx.alloc_buffer(size_t(8) * T * 4, true, true);
    auto b_ab_ref = ctx.alloc_buffer(size_t(8) * T * 4, true, true);
    auto b_as_fus = ctx.alloc_buffer(size_t(8) * T * 4, true, true);
    auto b_ab_fus = ctx.alloc_buffer(size_t(8) * T * 4, true, true);
    auto b_cidx   = ctx.alloc_buffer(size_t(T) * tc.ncs * 4, true, true);

    auto* qp = static_cast<uint16_t*>(b_q.host_ptr());
    for (size_t i = 0; i < size_t(T) * H * D; ++i) qp[i] = f32_to_bf16_rne(next_f());
    auto* cidxp = static_cast<int32_t*>(b_cidx.host_ptr());
    for (int t = 0; t < T; ++t)
      for (int j = 0; j < tc.ncs; ++j)
        cidxp[t * tc.ncs + j] = (j >= 16 && j < 32 && (t & 1)) ? -1 : ((t * 5 + j * 3) % N_COMP_SLOTS);
    std::memset(b_i8_ref.host_ptr(), 0, b_i8_ref.size());
    std::memset(b_i8_fus.host_ptr(), 0, b_i8_fus.size());
    std::memset(b_as_ref.host_ptr(), 0, b_as_ref.size());
    std::memset(b_ab_ref.host_ptr(), 0, b_ab_ref.size());
    std::memset(b_as_fus.host_ptr(), 0, b_as_fus.size());
    std::memset(b_ab_fus.host_ptr(), 0, b_ab_fus.size());

    // Reference: sparse_attn_prefill_loom -> rope_inplace(inv=1) -> htr_w11_woa8_rht128_bf16_to_i8
    hrx_buffer_ref_t lrefs[6] = {
        b_o_ref.ref(), b_q.ref(), b_win.ref(), b_comp.ref(), b_cidx.ref(), b_sink.ref()};
    LoomSparseConsts lc{WIN, tc.win_is_ring, tc.win_base_pos, tc.ncs, H, tc.start_pos, scale, H * D, H * D};
    ctx.dispatch(loom_mod, kSymLoomSparseAttn,
                 static_cast<uint32_t>(H / 32), static_cast<uint32_t>(T), 1u,
                 lrefs, 6, &lc, sizeof(lc), 512u, 1u, 1u);

    hrx_buffer_ref_t rprefs[3] = {b_o_ref.ref(), b_freq.ref(), b_freq.ref()};
    struct __attribute__((packed)) RopeC {
      int32_t T, H, head_dim, rope_dim, start_pos, pos_stride;
      uint8_t inverse;
    } rpc{T, H, D, ROPE_DIM, tc.start_pos, 1, 1};
    uint64_t total_rp = uint64_t(T) * H * HALF;
    ctx.dispatch(base_mod, kSymRope,
                 static_cast<uint32_t>((total_rp + 255u) / 256u), 1u, 1u,
                 rprefs, 3, &rpc, sizeof(rpc), 256u, 1u, 1u);

    hrx_buffer_ref_t wrefs[5] = {
        b_o_ref.ref(), b_su.ref(), b_i8_ref.ref(), b_as_ref.ref(), b_ab_ref.ref()};
    struct __attribute__((packed)) WoaRhtC {
      int32_t N_g, x_stride, out_stride, out_g_stride, su_g_stride, meta_g_stride;
    } wc{N_G, 8 * N_G, I8_STRIDE, T * I8_STRIDE, SU_G_BYTES, T};
    ctx.dispatch(rht_mod, kSymWoa8I8,
                 1u, static_cast<uint32_t>(T), 8u,
                 wrefs, 5, &wc, sizeof(wc), 256u, 1u, 1u);

    // Fused: dsv41_sparse_attn_woa8_i8_prefill_loom
    hrx_buffer_ref_t frefs[11] = {
        b_i8_fus.ref(), b_su.ref(), b_cos.ref(), b_sin.ref(),
        b_as_fus.ref(), b_ab_fus.ref(), b_q.ref(), b_win.ref(),
        b_comp.ref(), b_cidx.ref(), b_sink.ref()};
    struct __attribute__((packed)) FusedC {
      int32_t win_size, win_is_ring, win_base_pos, n_comp_sel, H, start_pos;
      float scale;
      int32_t out_stride, q_stride, su_g_stride, out_g_stride, T_tok;
    } fc{WIN, tc.win_is_ring, tc.win_base_pos, tc.ncs, H, tc.start_pos, scale,
         I8_STRIDE, H * D, SU_G_BYTES, T * I8_STRIDE, T};
    ctx.dispatch(loom_mod, kSymFused,
                 static_cast<uint32_t>(H / 32), static_cast<uint32_t>(T), 1u,
                 frefs, 11, &fc, sizeof(fc), 512u, 1u, 1u);
    ctx.sync();

    const auto* ir = static_cast<const int8_t*>(b_i8_ref.host_ptr());
    const auto* ifu = static_cast<const int8_t*>(b_i8_fus.host_ptr());
    const auto* asr = static_cast<const float*>(b_as_ref.host_ptr());
    const auto* asf = static_cast<const float*>(b_as_fus.host_ptr());
    const auto* abr = static_cast<const float*>(b_ab_ref.host_ptr());
    const auto* abf = static_cast<const float*>(b_ab_fus.host_ptr());

    double dot = 0.0, nr = 0.0, nf = 0.0, as_err = 0.0, ab_err = 0.0;
    int max_di8 = 0;
    for (int g = 0; g < 8; ++g) {
      for (int t = 0; t < T; ++t) {
        size_t m = size_t(g) * T + t;
        float sr = asr[m], sf = asf[m];
        as_err = std::max(as_err, double(std::fabs(sr - sf)) / std::max(1e-6, double(std::fabs(sr))));
        ab_err = std::max(ab_err, double(std::fabs(abr[m] - abf[m])) / std::max(1.0, double(std::fabs(abr[m]))));
        size_t base = size_t(g) * T * I8_STRIDE + size_t(t) * I8_STRIDE;
        for (int n = 0; n < N_G; ++n) {
          int vr = int(ir[base + n]), vf = int(ifu[base + n]);
          max_di8 = std::max(max_di8, std::abs(vr - vf));
          double dr = double(vr) * sr, df = double(vf) * sf;
          dot += dr * df; nr += dr * dr; nf += df * df;
        }
      }
    }
    double cos_v = (nr > 0 && nf > 0) ? (dot / (std::sqrt(nr) * std::sqrt(nf))) : 0.0;
    bool ok = (cos_v >= 0.9999);
    if (!ok) {
      ++fails;
      int printed = 0;
      for (int g = 0; g < 8 && printed < 8; ++g) {
        size_t m = size_t(g) * T;
        size_t base = size_t(g) * T * I8_STRIDE;
        double gd = 0, gnr = 0, gnf = 0;
        for (int n = 0; n < N_G; ++n) {
          double dr = double(ir[base + n]) * asr[m], df = double(ifu[base + n]) * asf[m];
          gd += dr * df; gnr += dr * dr; gnf += df * df;
        }
        std::printf("    g=%d t=0: as=(ref=%.6f fus=%.6f) ab=(ref=%.3f fus=%.3f) cos=%.6f\n",
                    g, asr[m], asf[m], abr[m], abf[m], gd / std::max(1e-12, std::sqrt(gnr * gnf)));
        ++printed;
      }
      for (int b = 0; b < 32; b += 4) {
        double bd = 0, bnr = 0, bnf = 0;
        for (int k = 0; k < 128; ++k) {
          int n = b * 128 + k;
          double dr = double(ir[n]) * asr[0], df = double(ifu[n]) * asf[0];
          bd += dr * df; bnr += dr * dr; bnf += df * df;
        }
        std::printf("    g=0 t=0 blk=%2d (h=%d d=%d): cos=%.5f ir0=%d if0=%d\n",
                    b, b / 4, b % 4, bd / std::max(1e-12, std::sqrt(bnr * bnf)), int(ir[b*128]), int(ifu[b*128]));
        if (b + 3 < 32) {
          int b3 = b + 3;
          double d3 = 0, n3r = 0, n3f = 0;
          for (int k = 0; k < 128; ++k) {
            int n = b3 * 128 + k;
            double dr = double(ir[n]) * asr[0], df = double(ifu[n]) * asf[0];
            d3 += dr * df; n3r += dr * dr; n3f += df * df;
          }
          std::printf("    g=0 t=0 blk=%2d (h=%d d=%d): cos=%.5f ir0=%d if0=%d\n",
                      b3, b3 / 4, b3 % 4, d3 / std::max(1e-12, std::sqrt(n3r * n3f)), int(ir[b3*128]), int(ifu[b3*128]));
        }
      }
    }
    std::printf("  %-15s: cos=%.7f max_di8=%d as_rel=%.3e ab_rel=%.3e [%s]\n",
                tc.name, cos_v, max_di8, as_err, ab_err, ok ? "PASS" : "FAIL");
  }
  return fails;
}

static int test_qkv_step4_correctness(const htr::HrxContext& ctx,
                                      const htr::HrxModule& loom_mod,
                                      const htr::HrxModule& base_mod) {
  std::printf("\n=== Step 4 v41f_qkv_lora parity tests ===\n");
  auto rht_mod = ctx.load_hsaco("build/htr_w11_rht128.hsaco");
  const char* kSymRms  = "_ZN5dsv4112_GLOBAL__N_19k_rmsnormEPtPKtS3_if";
  const char* kSymRope = "_ZN5dsv4112_GLOBAL__N_114k_rope_inplaceEPtPKfS3_iiiiiib";
  const char* kSymRhtI8 = "htr_w11_rht128_bf16_to_i8";
  const char* kSymFusedQr = "dsv41_rmsnorm_rht128_bf16_to_i8";
  const char* kSymFusedKv = "dsv41_kv_norm_rope_win_loom";
  const char* kSymFusedQ  = "dsv41_q_rope_inplace_loom";
  constexpr float kEps = 1e-20f;
  constexpr int HALF = 32, ROPE_DIM = 64, MAX_POS = 512, WIN = 128;

  uint64_t rng = 0xCAFEBABE12345678ULL;
  auto next_u32 = [&]() -> uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(rng >> 32);
  };
  auto next_f = [&]() -> float {
    return (float(int32_t(next_u32() & 0xFFFF) - 32768) / 32768.0f) * 0.75f;
  };

  auto b_freq = ctx.alloc_buffer(HALF * sizeof(double), true, true);
  auto b_cos  = ctx.alloc_buffer(MAX_POS * HALF * sizeof(float), true, true);
  auto b_sin  = ctx.alloc_buffer(MAX_POS * HALF * sizeof(float), true, true);
  auto* fp = static_cast<double*>(b_freq.host_ptr());
  auto* cp = static_cast<float*>(b_cos.host_ptr());
  auto* sp = static_cast<float*>(b_sin.host_ptr());
  for (int i = 0; i < HALF; ++i) {
    double f = std::pow(10000.0, -2.0 * i / double(ROPE_DIM));
    fp[i] = f;
    for (int pos = 0; pos < MAX_POS; ++pos) {
      double ang = double(pos) * f;
      cp[pos * HALF + i] = static_cast<float>(std::cos(ang));
      sp[pos * HALF + i] = static_cast<float>(std::sin(ang));
    }
  }

  int fails = 0;

  // 1. dsv41_rmsnorm_rht128_bf16_to_i8 (T=128, N=1280)
  {
    constexpr int T = 128, N = 1280;
    auto bx_ref = ctx.alloc_buffer(size_t(T) * N * 2, true, true);
    auto bx_fus = ctx.alloc_buffer(size_t(T) * N * 2, true, true);
    auto bw     = ctx.alloc_buffer(size_t(N) * 2, true, true);
    auto bsu    = ctx.alloc_buffer(size_t(N / 8), true, true);
    auto bi_ref = ctx.alloc_buffer(size_t(T) * N, true, true);
    auto bi_fus = ctx.alloc_buffer(size_t(T) * N, true, true);
    auto bas_r  = ctx.alloc_buffer(size_t(T) * 4, true, true);
    auto bab_r  = ctx.alloc_buffer(size_t(T) * 4, true, true);
    auto bas_f  = ctx.alloc_buffer(size_t(T) * 4, true, true);
    auto bab_f  = ctx.alloc_buffer(size_t(T) * 4, true, true);

    auto* xr = static_cast<uint16_t*>(bx_ref.host_ptr());
    auto* xf = static_cast<uint16_t*>(bx_fus.host_ptr());
    for (int i = 0; i < T * N; ++i) { auto v = f32_to_bf16_rne(next_f()); xr[i] = v; xf[i] = v; }
    auto* wp = static_cast<uint16_t*>(bw.host_ptr());
    for (int i = 0; i < N; ++i) wp[i] = f32_to_bf16_rne(0.5f + std::fabs(next_f()));
    auto* sup = static_cast<uint8_t*>(bsu.host_ptr());
    for (int i = 0; i < N / 8; ++i) sup[i] = static_cast<uint8_t>(next_u32() & 0xFF);

    // Ref: k_rmsnorm -> htr_w11_rht128_bf16_to_i8
    hrx_buffer_ref_t nr[3] = {bx_ref.ref(), bx_ref.ref(), bw.ref()};
    struct __attribute__((packed)) RmsC { int32_t D; float eps; } rc{N, kEps};
    ctx.dispatch(base_mod, kSymRms, uint32_t(T), 1u, 1u, nr, 3, &rc, sizeof(rc), 256u, 1u, 1u);
    hrx_buffer_ref_t rr[5] = {bx_ref.ref(), bsu.ref(), bi_ref.ref(), bas_r.ref(), bab_r.ref()};
    struct __attribute__((packed)) RhtC { int32_t x_stride, out_stride; } rhc{N, N};
    ctx.dispatch(rht_mod, kSymRhtI8, 1u, uint32_t(T), 1u, rr, 5, &rhc, sizeof(rhc), 256u, 1u, 1u);

    // Fused
    hrx_buffer_ref_t fr[6] = {bx_fus.ref(), bw.ref(), bsu.ref(), bi_fus.ref(), bas_f.ref(), bab_f.ref()};
    struct __attribute__((packed)) FQrC { int32_t N; float eps; } fqc{N, kEps};
    ctx.dispatch(loom_mod, kSymFusedQr, 1u, uint32_t(T), 1u, fr, 6, &fqc, sizeof(fqc), 256u, 1u, 1u);
    ctx.sync();

    double dot_n = 0, nnr = 0, nnf = 0, dot_i = 0, nir = 0, nif = 0;
    int max_di8 = 0;
    const auto* ir = static_cast<const int8_t*>(bi_ref.host_ptr());
    const auto* ifu = static_cast<const int8_t*>(bi_fus.host_ptr());
    const auto* asr = static_cast<const float*>(bas_r.host_ptr());
    const auto* asf = static_cast<const float*>(bas_f.host_ptr());
    for (int t = 0; t < T; ++t) {
      for (int n = 0; n < N; ++n) {
        size_t idx = size_t(t) * N + n;
        double ar = bf16_to_f32(xr[idx]), af = bf16_to_f32(xf[idx]);
        dot_n += ar * af; nnr += ar * ar; nnf += af * af;
        int vr = int(ir[idx]), vf = int(ifu[idx]);
        max_di8 = std::max(max_di8, std::abs(vr - vf));
        double dr = double(vr) * asr[t], df = double(vf) * asf[t];
        dot_i += dr * df; nir += dr * dr; nif += df * df;
      }
    }
    double cos_n = dot_n / std::sqrt(nnr * nnf);
    double cos_i = dot_i / std::sqrt(nir * nif);
    bool ok = (cos_n >= 0.99999 && cos_i >= 0.9999);
    if (!ok) ++fails;
    std::printf("  rmsnorm_rht128_i8 : norm_cos=%.7f i8_cos=%.7f max_di8=%d [%s]\n",
                cos_n, cos_i, max_di8, ok ? "PASS" : "FAIL");
  }

  // 2. dsv41_kv_norm_rope_win_loom (Case B write_ring=1 & Case C write_ring=0)
  for (int write_ring = 0; write_ring <= 1; ++write_ring) {
    constexpr int T = 160, HD = 512;
    const int sp = write_ring ? 0 : 128;
    auto bkv_r = ctx.alloc_buffer(size_t(T) * HD * 2, true, true);
    auto bkv_f = ctx.alloc_buffer(size_t(T) * HD * 2, true, true);
    auto bw    = ctx.alloc_buffer(HD * 2, true, true);
    auto bwin  = ctx.alloc_buffer(WIN * HD * 2, true, true);
    auto* kr = static_cast<uint16_t*>(bkv_r.host_ptr());
    auto* kf = static_cast<uint16_t*>(bkv_f.host_ptr());
    for (int i = 0; i < T * HD; ++i) { auto v = f32_to_bf16_rne(next_f()); kr[i] = v; kf[i] = v; }
    auto* wp = static_cast<uint16_t*>(bw.host_ptr());
    for (int i = 0; i < HD; ++i) wp[i] = f32_to_bf16_rne(0.5f + std::fabs(next_f()));
    std::memset(bwin.host_ptr(), 0x5A, bwin.size());

    hrx_buffer_ref_t nr[3] = {bkv_r.ref(), bkv_r.ref(), bw.ref()};
    struct __attribute__((packed)) RmsC { int32_t D; float eps; } rc{HD, kEps};
    ctx.dispatch(base_mod, kSymRms, uint32_t(T), 1u, 1u, nr, 3, &rc, sizeof(rc), 256u, 1u, 1u);
    hrx_buffer_ref_t rr[3] = {bkv_r.ref(), b_freq.ref(), b_freq.ref()};
    struct __attribute__((packed)) RopeC { int32_t T, H, head_dim, rope_dim, start_pos, pos_stride; uint8_t inv; } rpc{T, 1, HD, ROPE_DIM, sp, 1, 0};
    ctx.dispatch(base_mod, kSymRope, uint32_t((T * HALF + 255) / 256), 1u, 1u, rr, 3, &rpc, sizeof(rpc), 256u, 1u, 1u);

    hrx_buffer_ref_t fr[5] = {bkv_f.ref(), bw.ref(), b_cos.ref(), b_sin.ref(), bwin.ref()};
    struct __attribute__((packed)) FKvC { int32_t start_pos, win_size, ring_min_t; float eps; } fkc{sp, WIN, write_ring ? std::max(0, T - WIN) : T, kEps};
    ctx.dispatch(loom_mod, kSymFusedKv, uint32_t(T), 1u, 1u, fr, 5, &fkc, sizeof(fkc), 32u, 1u, 1u);
    ctx.sync();

    double dot = 0, nr2 = 0, nf2 = 0;
    for (int i = 0; i < T * HD; ++i) {
      double vr = bf16_to_f32(kr[i]), vf = bf16_to_f32(kf[i]);
      dot += vr * vf; nr2 += vr * vr; nf2 += vf * vf;
    }
    double cos_v = dot / std::sqrt(nr2 * nf2);
    const auto* ringp = static_cast<const uint16_t*>(bwin.host_ptr());
    bool ring_ok = true;
    if (write_ring == 0) {
      for (int i = 0; i < WIN * HD; ++i) if (ringp[i] != 0x5A5A) { ring_ok = false; break; }
    } else {
      for (int slot = 0; slot < WIN; ++slot) {
        int src_t = (T - WIN) + slot;
        int rslot = (sp + src_t) & (WIN - 1);
        for (int d = 0; d < HD; ++d) {
          if (ringp[rslot * HD + d] != kf[src_t * HD + d]) { ring_ok = false; break; }
        }
      }
    }
    bool ok = (cos_v >= 0.99999 && ring_ok);
    if (!ok) ++fails;
    std::printf("  kv_norm_rope_wr%d  : cos=%.7f ring_ok=%d [%s]\n",
                write_ring, cos_v, ring_ok ? 1 : 0, ok ? "PASS" : "FAIL");
  }

  // 3. dsv41_q_rope_inplace_loom (fwd & inv: T=128, H=64, HD=512, sp=137)
  for (int inv = 0; inv <= 1; ++inv) {
    constexpr int T = 128, H = 64, HD = 512, sp = 137;
    auto bq_r = ctx.alloc_buffer(size_t(T) * H * HD * 2, true, true);
    auto bq_f = ctx.alloc_buffer(size_t(T) * H * HD * 2, true, true);
    auto* qr = static_cast<uint16_t*>(bq_r.host_ptr());
    auto* qf = static_cast<uint16_t*>(bq_f.host_ptr());
    for (size_t i = 0; i < size_t(T) * H * HD; ++i) { auto v = f32_to_bf16_rne(next_f()); qr[i] = v; qf[i] = v; }

    hrx_buffer_ref_t rr[3] = {bq_r.ref(), b_freq.ref(), b_freq.ref()};
    struct __attribute__((packed)) RopeC { int32_t T, H, head_dim, rope_dim, start_pos, pos_stride; uint8_t inv; } rpc{T, H, HD, ROPE_DIM, sp, 1, static_cast<uint8_t>(inv)};
    ctx.dispatch(base_mod, kSymRope, uint32_t((uint64_t(T) * H * HALF + 255) / 256), 1u, 1u, rr, 3, &rpc, sizeof(rpc), 256u, 1u, 1u);

    hrx_buffer_ref_t fr[3] = {bq_f.ref(), b_cos.ref(), b_sin.ref()};
    struct __attribute__((packed)) FQC { int32_t H, HD, start_pos, inverse; } fqc{H, HD, sp, inv};
    ctx.dispatch(loom_mod, kSymFusedQ, uint32_t((H + 31) / 32), uint32_t(T), 1u, fr, 3, &fqc, sizeof(fqc), 256u, 1u, 1u);
    ctx.sync();

    double dot = 0, nr2 = 0, nf2 = 0;
    for (size_t i = 0; i < size_t(T) * H * HD; ++i) {
      double vr = bf16_to_f32(qr[i]), vf = bf16_to_f32(qf[i]);
      dot += vr * vf; nr2 += vr * vr; nf2 += vf * vf;
    }
    double cos_v = dot / std::sqrt(nr2 * nf2);
    bool ok = (cos_v >= 0.99999);
    if (!ok) ++fails;
    std::printf("  q_rope_inv%d       : cos=%.7f [%s]\n", inv, cos_v, ok ? "PASS" : "FAIL");
  }
  return fails;
}


static int test_and_bench_mhc_t64(const htr::HrxContext& ctx,
                                  const htr::HrxModule& loom_mod,
                                  const htr::HrxModule& base_mod) {
  std::printf("\n=== Step 5 mHC t64_loom parity & benchmark ===\n");
  const char* kSymT64Bf16 = "dsv41_mhc_post_mixes_t64_loom_bf16";
  const char* kSymT64F32  = "dsv41_mhc_post_mixes_t64_loom_f32";
  const char* kSymRefBf16 = "k_mhc_post_mixes_prefill_nt_bf16";
  const char* kSymRefF32  = "k_mhc_post_mixes_prefill_nt_f32";
  const char* kSymPost    = "_ZN5dsv4112_GLOBAL__N_110k_mhc_postEPtPKtS3_PKfS5_ii";
  const char* kSymMixPart = "k_mhc_mixes_part_bf16";
  const char* kSymMixPf   = "k_mhc_mixes_prefill_f32";
  (void)kSymMixPart;
  constexpr int D = 5120;
  int fails = 0;

  uint64_t rng = 0xDEADBEEF99887766ULL;
  auto next_u32 = [&]() -> uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(rng >> 32);
  };
  auto next_f = [&]() -> float {
    return (float(int32_t(next_u32() & 0xFFFF) - 32768) / 32768.0f) * 0.5f;
  };

  auto b_hc = ctx.alloc_buffer(size_t(24) * 4 * D * 2, true, true);
  auto* hcp = static_cast<uint16_t*>(b_hc.host_ptr());
  for (size_t i = 0; i < size_t(24) * 4 * D; ++i) hcp[i] = f32_to_bf16_rne(next_f());

  auto run_case = [&](int T, bool is_f32, bool inplace) {
    auto b_sub   = ctx.alloc_buffer(size_t(T) * D * (is_f32 ? 4 : 2), true, true);
    auto b_res_r = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);
    auto b_res_f = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);
    htr::HrxBuffer b_out_r_own, b_out_f_own;
    if (!inplace) {
      b_out_r_own = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);
      b_out_f_own = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);
    }
    const auto& b_out_r = inplace ? b_res_r : b_out_r_own;
    const auto& b_out_f = inplace ? b_res_f : b_out_f_own;
    auto b_post  = ctx.alloc_buffer(size_t(T) * 4 * 4, true, true);
    auto b_comb  = ctx.alloc_buffer(size_t(T) * 16 * 4, true, true);
    auto b_pm_r  = ctx.alloc_buffer(size_t(T) * 8 * 24 * 4, true, true);
    auto b_pm_f  = ctx.alloc_buffer(size_t(T) * 8 * 24 * 4, true, true);
    auto b_ps_r  = ctx.alloc_buffer(size_t(T) * 8 * 4, true, true);
    auto b_ps_f  = ctx.alloc_buffer(size_t(T) * 8 * 4, true, true);

    if (is_f32) {
      auto* sp = static_cast<float*>(b_sub.host_ptr());
      for (size_t i = 0; i < size_t(T) * D; ++i) sp[i] = next_f();
    } else {
      auto* sp = static_cast<uint16_t*>(b_sub.host_ptr());
      for (size_t i = 0; i < size_t(T) * D; ++i) sp[i] = f32_to_bf16_rne(next_f());
    }
    auto* rr = static_cast<uint16_t*>(b_res_r.host_ptr());
    auto* rf = static_cast<uint16_t*>(b_res_f.host_ptr());
    for (size_t i = 0; i < size_t(T) * 4 * D; ++i) { auto v = f32_to_bf16_rne(next_f()); rr[i] = v; rf[i] = v; }
    auto* pp = static_cast<float*>(b_post.host_ptr());
    for (size_t i = 0; i < size_t(T) * 4; ++i) pp[i] = 0.5f + 0.25f * next_f();
    auto* cp = static_cast<float*>(b_comb.host_ptr());
    for (size_t i = 0; i < size_t(T) * 16; ++i) cp[i] = 0.25f + 0.1f * next_f();

    struct __attribute__((packed)) C { int32_t T, D; } c{T, D};
    hrx_buffer_ref_t rrefs[8] = {
        b_out_r.ref(), b_pm_r.ref(), b_ps_r.ref(),
        b_sub.ref(), b_res_r.ref(), b_post.ref(), b_comb.ref(), b_hc.ref()};
    ctx.dispatch(base_mod, is_f32 ? kSymRefF32 : kSymRefBf16,
                 uint32_t((T + 15) / 16), 8u, 1u, rrefs, 8, &c, sizeof(c), 256u, 1u, 1u);

    hrx_buffer_ref_t frefs[8] = {
        b_out_f.ref(), b_pm_f.ref(), b_ps_f.ref(),
        b_sub.ref(), b_res_f.ref(), b_post.ref(), b_comb.ref(), b_hc.ref()};
    ctx.dispatch(loom_mod, is_f32 ? kSymT64F32 : kSymT64Bf16,
                 uint32_t((T + 63) / 64), 8u, 1u, frefs, 8, &c, sizeof(c), 256u, 1u, 1u);
    ctx.sync();

    auto cos_bf16 = [&](const htr::HrxBuffer& a, const htr::HrxBuffer& b, size_t n) {
      const auto* pa = static_cast<const uint16_t*>(a.host_ptr());
      const auto* pb = static_cast<const uint16_t*>(b.host_ptr());
      double d = 0, na = 0, nb = 0;
      for (size_t i = 0; i < n; ++i) {
        double va = bf16_to_f32(pa[i]), vb = bf16_to_f32(pb[i]);
        d += va * vb; na += va * va; nb += vb * vb;
      }
      return d / std::sqrt(na * nb);
    };
    auto cos_f32 = [&](const htr::HrxBuffer& a, const htr::HrxBuffer& b, size_t n) {
      const auto* pa = static_cast<const float*>(a.host_ptr());
      const auto* pb = static_cast<const float*>(b.host_ptr());
      double d = 0, na = 0, nb = 0;
      for (size_t i = 0; i < n; ++i) {
        double va = pa[i], vb = pb[i];
        d += va * vb; na += va * va; nb += vb * vb;
      }
      return d / std::sqrt(na * nb);
    };
    double ch = cos_bf16(b_out_r, b_out_f, size_t(T) * 4 * D);
    double cm = cos_f32(b_pm_r, b_pm_f, size_t(T) * 8 * 24);
    double cs = cos_f32(b_ps_r, b_ps_f, size_t(T) * 8);
    bool ok = (ch >= 0.99999 && cm >= 0.99999 && cs >= 0.99999);
    if (!ok) ++fails;
    std::printf("  [T64] T=%3d %-4s %-7s: h=%.7f mix=%.7f ss=%.7f [%s]\n",
                T, is_f32 ? "f32" : "bf16", inplace ? "inplace" : "oop",
                ch, cm, cs, ok ? "PASS" : "FAIL");
  };

  run_case(64, false, false);
  run_case(64, false, true);
  run_case(131, false, true);
  run_case(131, true, true);
  run_case(65, true, false);

  if (std::getenv("SKIP_BENCH") == nullptr) {
    std::printf("  --- mHC micro-bench (x40 calls ~= 20L x 2 sub-layers) ---\n");
    for (int T : {256, 1024, 4096}) {
      auto b_sub  = ctx.alloc_buffer(size_t(T) * D * 2, true, false);
      auto b_h    = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, false);
      auto b_post = ctx.alloc_buffer(size_t(T) * 4 * 4, true, false);
      auto b_comb = ctx.alloc_buffer(size_t(T) * 16 * 4, true, false);
      auto b_pm   = ctx.alloc_buffer(size_t(T) * 8 * 24 * 4, true, false);
      auto b_ps   = ctx.alloc_buffer(size_t(T) * 8 * 4, true, false);
      std::memset(b_sub.host_ptr(), 0, b_sub.size());
      std::memset(b_h.host_ptr(), 0, b_h.size());
      std::memset(b_post.host_ptr(), 0, b_post.size());
      std::memset(b_comb.host_ptr(), 0, b_comb.size());
      struct __attribute__((packed)) C { int32_t T, D; } c{T, D};
      hrx_buffer_ref_t refs[8] = {
          b_h.ref(), b_pm.ref(), b_ps.ref(),
          b_sub.ref(), b_h.ref(), b_post.ref(), b_comb.ref(), b_hc.ref()};
      int iters = (T <= 1024) ? 10 : 5;
      float t64_ms = bench_ms(ctx, 2, iters, [&] {
        ctx.dispatch(loom_mod, kSymT64Bf16, uint32_t((T + 63) / 64), 8u, 1u,
                     refs, 8, &c, sizeof(c), 256u, 1u, 1u);
      });
      float ref_ms = bench_ms(ctx, 2, iters, [&] {
        ctx.dispatch(base_mod, kSymRefBf16, uint32_t((T + 15) / 16), 8u, 1u,
                     refs, 8, &c, sizeof(c), 256u, 1u, 1u);
      });
      float t16l_ms = bench_ms(ctx, 2, iters, [&] {
        ctx.dispatch(loom_mod, "dsv41_mhc_post_mixes_prefill_loom_bf16", uint32_t((T + 15) / 16), 8u, 1u,
                     refs, 8, &c, sizeof(c), 256u, 1u, 1u);
      });
      hrx_buffer_ref_t prefs[5] = {b_h.ref(), b_sub.ref(), b_h.ref(), b_post.ref(), b_comb.ref()};
      hrx_buffer_ref_t mrefs[4] = {b_pm.ref(), b_ps.ref(), b_h.ref(), b_hc.ref()};
      const uint32_t d4 = uint32_t((D + 3) / 4);
      float unf_ms = bench_ms(ctx, 2, iters, [&] {
        ctx.dispatch(base_mod, kSymPost, (d4 + 255u) / 256u, uint32_t(T), 1u,
                     prefs, 5, &c, sizeof(c), 256u, 1u, 1u);
        ctx.dispatch(base_mod, kSymMixPf, uint32_t((T + 15) / 16), 8u, 1u,
                     mrefs, 4, &c, sizeof(c), 256u, 1u, 1u);
      });
      std::printf("  T=%4d: t64_loom=%.3f ms (x40=%.1f) | t16_loom=%.3f (x40=%.1f) | base_nt=%.3f (x40=%.1f) | unfused=%.3f (x40=%.1f)\n",
                  T, t64_ms, t64_ms * 40.f, t16l_ms, t16l_ms * 40.f, ref_ms, ref_ms * 40.f, unf_ms, unf_ms * 40.f);
    }
  }
  return fails;
}

static int test_and_bench_mhc_sk1(const htr::HrxContext& ctx,
                                  const htr::HrxModule& loom_mod,
                                  const htr::HrxModule& base_mod) {
  std::printf("\n=== Step 3B mHC sk1_loom parity (incl sinkhorn_finish) & benchmark ===\n");
  const char* kSymSk1Bf16 = "dsv41_mhc_post_mixes_sk1_loom_bf16";
  const char* kSymSk1F32  = "dsv41_mhc_post_mixes_sk1_loom_f32";
  const char* kSymT64Bf16 = "dsv41_mhc_post_mixes_t64_loom_bf16";
  const char* kSymRefBf16 = "k_mhc_post_mixes_prefill_nt_bf16";
  const char* kSymRefF32  = "k_mhc_post_mixes_prefill_nt_f32";
  const char* kSymPost    = "_ZN5dsv4112_GLOBAL__N_110k_mhc_postEPtPKtS3_PKfS5_ii";
  const char* kSymMixPf   = "k_mhc_mixes_prefill_f32";
  const char* kSymSink    = "_ZN5dsv4112_GLOBAL__N_121k_mhc_sinkhorn_finishEPfS1_S1_PKfS3_iS3_S3_iffi";
  constexpr int D = 5120;
  int fails = 0;

  uint64_t rng = 0xCAFEBABE11223344ULL;
  auto next_u32 = [&]() -> uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(rng >> 32);
  };
  auto next_f = [&]() -> float {
    return (float(int32_t(next_u32() & 0xFFFF) - 32768) / 32768.0f) * 0.5f;
  };

  auto b_hc = ctx.alloc_buffer(size_t(24) * 4 * D * 2, true, true);
  auto* hcp = static_cast<uint16_t*>(b_hc.host_ptr());
  for (size_t i = 0; i < size_t(24) * 4 * D; ++i) hcp[i] = f32_to_bf16_rne(next_f());
  auto b_hc_scale = ctx.alloc_buffer(3 * 4, true, true);
  auto b_hc_base  = ctx.alloc_buffer(24 * 4, true, true);
  auto* hsp = static_cast<float*>(b_hc_scale.host_ptr());
  hsp[0] = 0.01f; hsp[1] = 0.02f; hsp[2] = 0.015f;
  auto* hbp = static_cast<float*>(b_hc_base.host_ptr());
  for (int i = 0; i < 24; ++i) hbp[i] = 0.05f * next_f();

  auto cos_f32 = [](const float* a, const float* b, size_t n) {
    double d = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
      double va = a[i], vb = b[i];
      d += va * vb; na += va * va; nb += vb * vb;
    }
    return (na > 0 && nb > 0) ? d / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
  };

  auto run_case = [&](int T, bool is_f32, bool inplace) {
    auto b_sub   = ctx.alloc_buffer(size_t(T) * D * (is_f32 ? 4 : 2), true, true);
    auto b_res_r = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);
    auto b_res_f = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);
    htr::HrxBuffer b_out_r_own, b_out_f_own;
    if (!inplace) {
      b_out_r_own = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);
      b_out_f_own = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);
    }
    const auto& b_out_r = inplace ? b_res_r : b_out_r_own;
    const auto& b_out_f = inplace ? b_res_f : b_out_f_own;
    auto b_post  = ctx.alloc_buffer(size_t(T) * 4 * 4, true, true);
    auto b_comb  = ctx.alloc_buffer(size_t(T) * 16 * 4, true, true);
    auto b_pm_r  = ctx.alloc_buffer(size_t(T) * 8 * 24 * 4, true, true);
    auto b_pm_f  = ctx.alloc_buffer(size_t(T) * 8 * 24 * 4, true, true);
    auto b_ps_r  = ctx.alloc_buffer(size_t(T) * 8 * 4, true, true);
    auto b_ps_f  = ctx.alloc_buffer(size_t(T) * 8 * 4, true, true);
    // Pre-poison part_mix / part_ss to verify sk1 zeroes slots 1..7!
    std::memset(b_pm_f.host_ptr(), 0x7F, b_pm_f.size());
    std::memset(b_ps_f.host_ptr(), 0x7F, b_ps_f.size());
    auto b_pre_r = ctx.alloc_buffer(size_t(T) * 4 * 4, true, true);
    auto b_pre_f = ctx.alloc_buffer(size_t(T) * 4 * 4, true, true);
    auto b_po_r  = ctx.alloc_buffer(size_t(T) * 4 * 4, true, true);
    auto b_po_f  = ctx.alloc_buffer(size_t(T) * 4 * 4, true, true);
    auto b_co_r  = ctx.alloc_buffer(size_t(T) * 16 * 4, true, true);
    auto b_co_f  = ctx.alloc_buffer(size_t(T) * 16 * 4, true, true);

    if (is_f32) {
      auto* sp = static_cast<float*>(b_sub.host_ptr());
      for (size_t i = 0; i < size_t(T) * D; ++i) sp[i] = next_f();
    } else {
      auto* sp = static_cast<uint16_t*>(b_sub.host_ptr());
      for (size_t i = 0; i < size_t(T) * D; ++i) sp[i] = f32_to_bf16_rne(next_f());
    }
    auto* rr = static_cast<uint16_t*>(b_res_r.host_ptr());
    auto* rf = static_cast<uint16_t*>(b_res_f.host_ptr());
    for (size_t i = 0; i < size_t(T) * 4 * D; ++i) { auto v = f32_to_bf16_rne(next_f()); rr[i] = v; rf[i] = v; }
    auto* pp = static_cast<float*>(b_post.host_ptr());
    for (size_t i = 0; i < size_t(T) * 4; ++i) pp[i] = 0.5f + 0.25f * next_f();
    auto* cp = static_cast<float*>(b_comb.host_ptr());
    for (size_t i = 0; i < size_t(T) * 16; ++i) cp[i] = 0.25f + 0.1f * next_f();

    struct __attribute__((packed)) C { int32_t T, D; } c{T, D};
    struct __attribute__((packed)) SC { int32_t slot, D; float rms_eps, hc_eps; int32_t iters; } sc{0, D, 1e-6f, 1e-6f, 20};
    hrx_buffer_ref_t rrefs[8] = {b_out_r.ref(), b_pm_r.ref(), b_ps_r.ref(), b_sub.ref(), b_res_r.ref(), b_post.ref(), b_comb.ref(), b_hc.ref()};
    ctx.dispatch(base_mod, is_f32 ? kSymRefF32 : kSymRefBf16, uint32_t((T + 15) / 16), 8u, 1u, rrefs, 8, &c, sizeof(c), 256u, 1u, 1u);
    hrx_buffer_ref_t srefs_r[7] = {b_pre_r.ref(), b_po_r.ref(), b_co_r.ref(), b_pm_r.ref(), b_ps_r.ref(), b_hc_scale.ref(), b_hc_base.ref()};
    ctx.dispatch(base_mod, kSymSink, uint32_t(T), 1u, 1u, srefs_r, 7, &sc, sizeof(sc), 32u, 1u, 1u);

    hrx_buffer_ref_t frefs[8] = {b_out_f.ref(), b_pm_f.ref(), b_ps_f.ref(), b_sub.ref(), b_res_f.ref(), b_post.ref(), b_comb.ref(), b_hc.ref()};
    ctx.dispatch(loom_mod, is_f32 ? kSymSk1F32 : kSymSk1Bf16, uint32_t((T + 15) / 16), 1u, 1u, frefs, 8, &c, sizeof(c), 256u, 1u, 1u);
    hrx_buffer_ref_t srefs_f[7] = {b_pre_f.ref(), b_po_f.ref(), b_co_f.ref(), b_pm_f.ref(), b_ps_f.ref(), b_hc_scale.ref(), b_hc_base.ref()};
    ctx.dispatch(base_mod, kSymSink, uint32_t(T), 1u, 1u, srefs_f, 7, &sc, sizeof(sc), 32u, 1u, 1u);
    ctx.sync();

    const auto* pa = static_cast<const uint16_t*>(b_out_r.host_ptr());
    const auto* pb = static_cast<const uint16_t*>(b_out_f.host_ptr());
    double d = 0, na = 0, nb = 0;
    for (size_t i = 0; i < size_t(T) * 4 * D; ++i) {
      double va = bf16_to_f32(pa[i]), vb = bf16_to_f32(pb[i]);
      d += va * vb; na += va * va; nb += vb * vb;
    }
    double ch = (na > 0 && nb > 0) ? d / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
    double cpre  = cos_f32(static_cast<const float*>(b_pre_r.host_ptr()),  static_cast<const float*>(b_pre_f.host_ptr()),  size_t(T) * 4);
    double cpost = cos_f32(static_cast<const float*>(b_po_r.host_ptr()),   static_cast<const float*>(b_po_f.host_ptr()),   size_t(T) * 4);
    double ccomb = cos_f32(static_cast<const float*>(b_co_r.host_ptr()),   static_cast<const float*>(b_co_f.host_ptr()),   size_t(T) * 16);
    bool ok = (ch >= 0.99999 && cpre >= 0.99999 && cpost >= 0.99999 && ccomb >= 0.99999);
    if (!ok) ++fails;
    std::printf("  T=%3d %-4s %-7s: h=%.7f pre=%.7f post=%.7f comb=%.7f [%s]\n",
                T, is_f32 ? "f32" : "bf16", inplace ? "inplace" : "oop",
                ch, cpre, cpost, ccomb, ok ? "PASS" : "FAIL");
  };

  run_case(64, false, false);
  run_case(64, false, true);
  run_case(131, false, true);
  run_case(131, true, true);

  if (std::getenv("SKIP_BENCH") == nullptr) {
    std::printf("  --- mHC sk1 micro-bench (x40 calls ~= 20L x 2 sub-layers) ---\n");
    for (int T : {256, 1024, 4096}) {
      auto b_sub  = ctx.alloc_buffer(size_t(T) * D * 2, true, false);
      auto b_h    = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, false);
      auto b_post = ctx.alloc_buffer(size_t(T) * 4 * 4, true, false);
      auto b_comb = ctx.alloc_buffer(size_t(T) * 16 * 4, true, false);
      auto b_pm   = ctx.alloc_buffer(size_t(T) * 8 * 24 * 4, true, false);
      auto b_ps   = ctx.alloc_buffer(size_t(T) * 8 * 4, true, false);
      std::memset(b_sub.host_ptr(), 0, b_sub.size());
      std::memset(b_h.host_ptr(), 0, b_h.size());
      std::memset(b_post.host_ptr(), 0, b_post.size());
      std::memset(b_comb.host_ptr(), 0, b_comb.size());
      struct __attribute__((packed)) C { int32_t T, D; } c{T, D};
      hrx_buffer_ref_t refs[8] = {b_h.ref(), b_pm.ref(), b_ps.ref(), b_sub.ref(), b_h.ref(), b_post.ref(), b_comb.ref(), b_hc.ref()};
      int iters = (T <= 1024) ? 10 : 5;
      float sk1_ms = bench_ms(ctx, 2, iters, [&] {
        ctx.dispatch(loom_mod, kSymSk1Bf16, uint32_t((T + 15) / 16), 1u, 1u, refs, 8, &c, sizeof(c), 256u, 1u, 1u);
      });
      float t64_ms = bench_ms(ctx, 2, iters, [&] {
        ctx.dispatch(loom_mod, kSymT64Bf16, uint32_t((T + 63) / 64), 8u, 1u, refs, 8, &c, sizeof(c), 256u, 1u, 1u);
      });
      hrx_buffer_ref_t prefs[5] = {b_h.ref(), b_sub.ref(), b_h.ref(), b_post.ref(), b_comb.ref()};
      hrx_buffer_ref_t mrefs[4] = {b_pm.ref(), b_ps.ref(), b_h.ref(), b_hc.ref()};
      const uint32_t d4 = uint32_t((D + 3) / 4);
      float unf_ms = bench_ms(ctx, 2, iters, [&] {
        ctx.dispatch(base_mod, kSymPost, (d4 + 255u) / 256u, uint32_t(T), 1u, prefs, 5, &c, sizeof(c), 256u, 1u, 1u);
        ctx.dispatch(base_mod, kSymMixPf, uint32_t((T + 15) / 16), 8u, 1u, mrefs, 4, &c, sizeof(c), 256u, 1u, 1u);
      });
      std::printf("  T=%4d: sk1_loom=%.3f ms (x40=%.1f) | t64_loom=%.3f (x40=%.1f) | unfused=%.3f (x40=%.1f)\n",
                  T, sk1_ms, sk1_ms * 40.f, t64_ms, t64_ms * 40.f, unf_ms, unf_ms * 40.f);
      if (T == 4096) {
        auto b_pre = ctx.alloc_buffer(size_t(T) * 4 * 4, true, false);
        auto b_po  = ctx.alloc_buffer(size_t(T) * 4 * 4, true, false);
        auto b_co  = ctx.alloc_buffer(size_t(T) * 16 * 4, true, false);
        auto b_x   = ctx.alloc_buffer(size_t(T) * D * 2, true, false);
        auto b_nw  = ctx.alloc_buffer(size_t(D) * 2, true, false);
        const char* kSymPre = "_ZN5dsv4112_GLOBAL__N_117k_mhc_pre_rmsnormEPtPKtPKfS3_if";
        struct __attribute__((packed)) SC { int32_t slot, D; float rms_eps, hc_eps; int32_t iters; } sc{0, D, 1e-6f, 1e-6f, 20};
        struct __attribute__((packed)) PC { int32_t D; float rms_eps; } pc{D, 1e-6f};
        hrx_buffer_ref_t srefs[7] = {b_pre.ref(), b_po.ref(), b_co.ref(), b_pm.ref(), b_ps.ref(), b_hc_scale.ref(), b_hc_base.ref()};
        hrx_buffer_ref_t rrefs[4] = {b_x.ref(), b_h.ref(), b_pre.ref(), b_nw.ref()};
        float ms_post = bench_ms(ctx, 2, 5, [&] {
          ctx.dispatch(base_mod, kSymPost, (d4 + 255u) / 256u, uint32_t(T), 1u, prefs, 5, &c, sizeof(c), 256u, 1u, 1u);
        });
        float ms_mix  = bench_ms(ctx, 2, 5, [&] {
          ctx.dispatch(base_mod, kSymMixPf, uint32_t((T + 15) / 16), 8u, 1u, mrefs, 4, &c, sizeof(c), 256u, 1u, 1u);
        });
        float ms_sink = bench_ms(ctx, 2, 5, [&] {
          ctx.dispatch(base_mod, kSymSink, uint32_t(T), 1u, 1u, srefs, 7, &sc, sizeof(sc), 32u, 1u, 1u);
        });
        float ms_pre  = bench_ms(ctx, 2, 5, [&] {
          ctx.dispatch(base_mod, kSymPre, uint32_t(T), 1u, 1u, rrefs, 4, &pc, sizeof(pc), 256u, 1u, 1u);
        });
        std::printf("  [mHC sub-op breakdown T=4096 x40] post=%.2f mix=%.2f sink=%.2f pre_norm=%.2f sum=%.2f ms\n",
                    ms_post * 40.f, ms_mix * 40.f, ms_sink * 40.f, ms_pre * 40.f,
                    (ms_post + ms_mix + ms_sink + ms_pre) * 40.f);

        // Step 6B: MALL-chunked fused post+mix_t64+sinkhorn+pre_rmsnorm parity & timing
        auto b_h_ref  = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, false);
        auto b_x_ref  = ctx.alloc_buffer(size_t(T) * D * 2, true, false);
        auto b_h_src  = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, false);
        auto b_h_chk  = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, false);
        auto b_x_chk  = ctx.alloc_buffer(size_t(T) * D * 2, true, false);
        std::memcpy(b_h_src.host_ptr(), b_h.host_ptr(), b_h.size());
        {
          auto* nw = static_cast<uint16_t*>(b_nw.host_ptr());
          for (int i = 0; i < D; ++i) nw[i] = f32_to_bf16_rne(0.8f + 0.4f * (float(i % 17) / 16.0f));
        }
        // Unfused reference
        std::memcpy(b_h_ref.host_ptr(), b_h_src.host_ptr(), b_h.size());
        {
          hrx_buffer_ref_t rp[5] = {b_h_ref.ref(), b_sub.ref(), b_h_ref.ref(), b_post.ref(), b_comb.ref()};
          hrx_buffer_ref_t rm[4] = {b_pm.ref(), b_ps.ref(), b_h_ref.ref(), b_hc.ref()};
          hrx_buffer_ref_t rr[4] = {b_x_ref.ref(), b_h_ref.ref(), b_pre.ref(), b_nw.ref()};
          ctx.dispatch(base_mod, kSymPost, (d4 + 255u) / 256u, uint32_t(T), 1u, rp, 5, &c, sizeof(c), 256u, 1u, 1u);
          ctx.dispatch(base_mod, kSymMixPf, uint32_t((T + 15) / 16), 8u, 1u, rm, 4, &c, sizeof(c), 256u, 1u, 1u);
          ctx.dispatch(base_mod, kSymSink, uint32_t(T), 1u, 1u, srefs, 7, &sc, sizeof(sc), 32u, 1u, 1u);
          ctx.dispatch(base_mod, kSymPre, uint32_t(T), 1u, 1u, rr, 4, &pc, sizeof(pc), 256u, 1u, 1u);
          ctx.sync();
        }
        for (int chunk_t : {256, 512, 1024}) {
          std::memcpy(b_h_chk.host_ptr(), b_h_src.host_ptr(), b_h.size());
          auto run_chunked = [&]() {
            for (int t0 = 0; t0 < T; t0 += chunk_t) {
              const int tc = std::min(T - t0, chunk_t);
              const size_t h_off   = size_t(t0) * 4u * size_t(D) * 2u;
              const size_t sub_off = size_t(t0) * size_t(D) * 2u;
              const size_t x_off   = size_t(t0) * size_t(D) * 2u;
              const size_t p4_off  = size_t(t0) * 4u * 4u;
              const size_t c16_off = size_t(t0) * 16u * 4u;
              hrx_buffer_ref_t cm[8] = {
                  b_h_chk.ref(h_off), b_pm.ref(0), b_ps.ref(0),
                  b_sub.ref(sub_off), b_h_chk.ref(h_off), b_post.ref(p4_off), b_comb.ref(c16_off), b_hc.ref(0)};
              struct __attribute__((packed)) MC { int32_t T, D; } mc{tc, D};
              ctx.dispatch(loom_mod, kSymT64Bf16, uint32_t((tc + 63) / 64), 8u, 1u, cm, 8, &mc, sizeof(mc), 256u, 1u, 1u);
              hrx_buffer_ref_t cs[7] = {
                  b_pre.ref(p4_off), b_po.ref(p4_off), b_co.ref(c16_off),
                  b_pm.ref(0), b_ps.ref(0), b_hc_scale.ref(0), b_hc_base.ref(0)};
              ctx.dispatch(base_mod, kSymSink, uint32_t(tc), 1u, 1u, cs, 7, &sc, sizeof(sc), 32u, 1u, 1u);
              hrx_buffer_ref_t cr[4] = {
                  b_x_chk.ref(x_off), b_h_chk.ref(h_off), b_pre.ref(p4_off), b_nw.ref(0)};
              ctx.dispatch(base_mod, kSymPre, uint32_t(tc), 1u, 1u, cr, 4, &pc, sizeof(pc), 256u, 1u, 1u);
            }
          };
          run_chunked();
          ctx.sync();
          // Compare b_h & b_x
          auto cmp_bf16 = [](const uint16_t* a, const uint16_t* b, size_t n) {
            double dot = 0, na = 0, nb = 0, max_abs = 0;
            for (size_t i = 0; i < n; ++i) {
              double va = bf16_to_f32(a[i]), vb = bf16_to_f32(b[i]);
              dot += va * vb; na += va * va; nb += vb * vb;
              double d = std::fabs(va - vb);
              if (d > max_abs) max_abs = d;
            }
            double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 1.0;
            return std::pair<double, double>{cos, max_abs};
          };
          auto ch = cmp_bf16(static_cast<const uint16_t*>(b_h_chk.host_ptr()),
                             static_cast<const uint16_t*>(b_h_ref.host_ptr()), size_t(T) * 4 * D);
          auto cx = cmp_bf16(static_cast<const uint16_t*>(b_x_chk.host_ptr()),
                             static_cast<const uint16_t*>(b_x_ref.host_ptr()), size_t(T) * D);
          bool ok = (ch.first >= 0.99999 && cx.first >= 0.99999 && ch.second <= 5e-3 && cx.second <= 5e-3);
          if (!ok) ++fails;
          float ms_c = bench_ms(ctx, 2, 5, run_chunked);
          std::printf("  [mHC MALL-chunk=%4d T=4096] %.3f ms (x40=%.1f ms) | h cos=%.6f max=%.2e | x cos=%.6f max=%.2e | %s\n",
                      chunk_t, ms_c, ms_c * 40.f, ch.first, ch.second, cx.first, cx.second, ok ? "PASS" : "FAIL");
        }
      }
    }
  }
  return fails;
}


static int test_and_bench_attn_opt(const htr::HrxContext& ctx,
                                   const htr::HrxModule& loom_mod,
                                   const htr::HrxModule& base_mod) {
  std::printf("\n=== Step 10B mqa_wmma_v2 (B_K=32 & B_K=16, fused Q-RoPE, NT Q-load) parity & bench ===\n");
  auto ao_mod = ctx.load_hsaco("build/dsv41_attn_opt.hsaco");
  int fails = 0;
  constexpr int H = 64, D = 512, WIN = 128, RD = 64, HALF = RD / 2;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  std::mt19937 rng(202610);
  std::uniform_real_distribution<float> uq(-0.35f, 0.35f);
  std::uniform_real_distribution<float> us(-0.2f, 0.2f);

  // Build cos/sin tables [4096, 32]
  constexpr int kMaxP = 4096;
  std::vector<float> h_cos(size_t(kMaxP) * HALF), h_sin(size_t(kMaxP) * HALF);
  for (int p = 0; p < kMaxP; ++p) {
    for (int i = 0; i < HALF; ++i) {
      double ang = double(p) * std::pow(10000.0, -double(2 * i) / double(RD));
      h_cos[size_t(p) * HALF + i] = float(std::cos(ang));
      h_sin[size_t(p) * HALF + i] = float(std::sin(ang));
    }
  }
  auto b_cos = ctx.alloc_buffer(h_cos.size() * 4, true, true);
  auto b_sin = ctx.alloc_buffer(h_sin.size() * 4, true, true);
  std::memcpy(b_cos.host_ptr(), h_cos.data(), h_cos.size() * 4);
  std::memcpy(b_sin.host_ptr(), h_sin.data(), h_sin.size() * 4);

  auto run_case = [&](int T, int ncs, int start_pos, bool do_bench) {
    const int comp_cap = std::max(64, ncs + 128);
    std::vector<uint16_t> h_q(size_t(T) * H * D), h_win(size_t(T + WIN) * D);
    std::vector<uint8_t> h_comp(size_t(comp_cap) * 288);
    std::vector<int32_t> h_cids(size_t(T) * std::max(1, ncs), -1);
    std::vector<float> h_sink(H);
    for (auto& v : h_q) v = f32_to_bf16_rne(uq(rng));
    for (auto& v : h_win) v = f32_to_bf16_rne(uq(rng));
    for (int i = 0; i < comp_cap; ++i) {
      for (int b = 0; b < 256; ++b) h_comp[size_t(i) * 288 + b] = uint8_t(rng() & 0xffu);
      for (int b = 0; b < 32; ++b)  h_comp[size_t(i) * 288 + 256 + b] = 0x30u; // ~0.5
    }
    for (int t = 0; t < T; ++t) {
      for (int j = 0; j < ncs; ++j) {
        // Leave tail 12% as -1 to test early -1 skip!
        h_cids[size_t(t) * ncs + j] = (j < (ncs * 7 / 8)) ? ((t * 7 + j * 3) % comp_cap) : -1;
      }
    }
    for (auto& v : h_sink) v = us(rng);

    auto b_q    = ctx.alloc_buffer(h_q.size() * 2, true, true);
    auto b_qr   = ctx.alloc_buffer(h_q.size() * 2, true, false);
    auto b_win  = ctx.alloc_buffer(h_win.size() * 2, true, true);
    auto b_comp = ctx.alloc_buffer(h_comp.size(), true, true);
    auto b_cids = ctx.alloc_buffer(h_cids.size() * 4, true, true);
    auto b_sink = ctx.alloc_buffer(h_sink.size() * 4, true, true);
    auto b_ref  = ctx.alloc_buffer(h_q.size() * 2, true, true);
    auto b_v32  = ctx.alloc_buffer(h_q.size() * 2, true, true);
    auto b_v16  = ctx.alloc_buffer(h_q.size() * 2, true, true);
    std::memcpy(b_q.host_ptr(), h_q.data(), h_q.size() * 2);
    std::memcpy(b_win.host_ptr(), h_win.data(), h_win.size() * 2);
    std::memcpy(b_comp.host_ptr(), h_comp.data(), h_comp.size());
    std::memcpy(b_cids.host_ptr(), h_cids.data(), h_cids.size() * 4);
    std::memcpy(b_sink.host_ptr(), h_sink.data(), h_sink.size() * 4);

    struct __attribute__((packed)) RC { int32_t H, HD, start_pos, inverse; } rc{H, D, start_pos, 0};
    struct __attribute__((packed)) AC {
      int32_t ws, ring, wbp, ncs, H, D, rd, sp;
      float sc;
      int32_t ostr, qstr;
    } ac_ref{WIN, 0, start_pos, ncs, H, D, 0, start_pos, scale, H * D, H * D},
      ac_v2 {WIN, 0, start_pos, ncs, H, D, -RD, start_pos, scale, H * D, H * D};

    hrx_buffer_ref_t rrefs[3] = {b_qr.ref(), b_cos.ref(), b_sin.ref()};
    hrx_buffer_ref_t arefs_ref[8] = {b_ref.ref(), b_qr.ref(), b_win.ref(), b_comp.ref(), b_cids.ref(), b_sink.ref(), b_cos.ref(), b_sin.ref()};
    hrx_buffer_ref_t arefs_v32[8] = {b_v32.ref(), b_q.ref(),  b_win.ref(), b_comp.ref(), b_cids.ref(), b_sink.ref(), b_cos.ref(), b_sin.ref()};
    hrx_buffer_ref_t arefs_v16[8] = {b_v16.ref(), b_q.ref(),  b_win.ref(), b_comp.ref(), b_cids.ref(), b_sink.ref(), b_cos.ref(), b_sin.ref()};

    ctx.copy_d2d(b_q, 0, b_qr, 0, h_q.size() * 2);
    ctx.dispatch(loom_mod, "dsv41_q_rope_inplace_loom", 2u, uint32_t(T), 1u, rrefs, 3, &rc, sizeof(rc), 256u, 1u, 1u);
    ctx.dispatch(base_mod, "k_sparse_attn_mqa_wmma", 1u, uint32_t(T), 1u, arefs_ref, 8, &ac_ref, sizeof(ac_ref), 512u, 1u, 1u);
    ctx.dispatch(ao_mod, "k_sparse_attn_mqa_wmma_v2",      1u, uint32_t(T), 1u, arefs_v32, 8, &ac_v2, sizeof(ac_v2), 512u, 1u, 1u);
    ctx.dispatch(ao_mod, "k_sparse_attn_mqa_wmma_v2_bk16", 1u, uint32_t(T), 1u, arefs_v16, 8, &ac_v2, sizeof(ac_v2), 512u, 1u, 1u);
    ctx.sync();

    auto cmp = [&](const htr::HrxBuffer& b_got) {
      const auto* pr = static_cast<const uint16_t*>(b_ref.host_ptr());
      const auto* pg = static_cast<const uint16_t*>(b_got.host_ptr());
      double dot = 0, nr = 0, ng = 0, mx = 0;
      for (size_t i = 0; i < h_q.size(); ++i) {
        double vr = bf16_to_f32(pr[i]), vg = bf16_to_f32(pg[i]);
        dot += vr * vg; nr += vr * vr; ng += vg * vg;
        double d = std::fabs(vr - vg);
        if (d > mx) mx = d;
      }
      return std::pair<double, double>{(nr > 0 && ng > 0) ? dot / std::sqrt(nr * ng) : 1.0, mx};
    };
    auto c32 = cmp(b_v32);
    auto c16 = cmp(b_v16);
    bool ok32 = (c32.first >= 0.99999 && c32.second <= 5e-3);
    bool ok16 = (c16.first >= 0.99999 && c16.second <= 5e-3);
    if (!ok32 || !ok16) ++fails;
    std::printf("  [T=%4d ncs=%3d sp=%3d] v2_bk32 cos=%.7f max=%.2e %s | v2_bk16 cos=%.7f max=%.2e %s\n",
                T, ncs, start_pos, c32.first, c32.second, ok32 ? "PASS" : "FAIL",
                c16.first, c16.second, ok16 ? "PASS" : "FAIL");
    if (do_bench) {
      float ms_ref = bench_ms(ctx, 2, 5, [&]() {
        ctx.dispatch(loom_mod, "dsv41_q_rope_inplace_loom", 2u, uint32_t(T), 1u, rrefs, 3, &rc, sizeof(rc), 256u, 1u, 1u);
        ctx.dispatch(base_mod, "k_sparse_attn_mqa_wmma", 1u, uint32_t(T), 1u, arefs_ref, 8, &ac_ref, sizeof(ac_ref), 512u, 1u, 1u);
      });
      float ms_v32 = bench_ms(ctx, 2, 5, [&]() {
        ctx.dispatch(ao_mod, "k_sparse_attn_mqa_wmma_v2", 1u, uint32_t(T), 1u, arefs_v32, 8, &ac_v2, sizeof(ac_v2), 512u, 1u, 1u);
      });
      float ms_v16 = bench_ms(ctx, 2, 5, [&]() {
        ctx.dispatch(ao_mod, "k_sparse_attn_mqa_wmma_v2_bk16", 1u, uint32_t(T), 1u, arefs_v16, 8, &ac_v2, sizeof(ac_v2), 512u, 1u, 1u);
      });
      std::printf("  [BENCH T=%d ncs=%d x20L] qrope+mqa=%.2f ms | v2_bk32=%.2f ms (%.2fx) | v2_bk16=%.2f ms (%.2fx)\n",
                  T, ncs, ms_ref * 20.f, ms_v32 * 20.f, ms_ref / ms_v32, ms_v16 * 20.f, ms_ref / ms_v16);
    }
  };
  run_case(64, 64, 0, false);
  run_case(512, 512, 0, false);
  run_case(4096, 512, 0, true);
  return fails;
}

int main() {
  auto ctx = htr::HrxContext::create();
  auto loom_mod = ctx.load_hsaco("build/dsv41_prefill.hsaco");
  auto base_mod = ctx.load_hsaco("build/dsv41_ops.hsaco");

  int fails = 0;
  fails += test_mhc_correctness(ctx, loom_mod, base_mod);
  fails += test_sparse_attn_correctness(ctx, loom_mod);
  fails += test_sparse_attn_woa8_correctness(ctx, loom_mod, base_mod);
  fails += test_qkv_step4_correctness(ctx, loom_mod, base_mod);
  fails += test_and_bench_mhc_t64(ctx, loom_mod, base_mod);
  fails += test_and_bench_mhc_sk1(ctx, loom_mod, base_mod);
  fails += test_and_bench_attn_opt(ctx, loom_mod, base_mod);

  if (std::getenv("SKIP_BENCH") == nullptr) {
    bench_mhc(ctx, loom_mod, base_mod);
    bench_sparse_attn(ctx, loom_mod, base_mod);
  }
  std::printf("\nSUMMARY: failures=%d\n", fails);
  return fails ? 1 : 0;
}
