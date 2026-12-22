#include "dsv41_ops_hrx.hpp"
#include "hrx_ctx.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint16_t f32_to_bf16(float f) {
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

struct ErrStats {
  double cos = 0.0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

static ErrStats compare_bf16(const uint16_t* got, const uint16_t* ref, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double g = bf16_to_f32(got[i]);
    double r = bf16_to_f32(ref[i]);
    dot += g * r;
    na += g * g;
    nb += r * r;
    double e = g - r;
    err2 += e * e;
    if (std::fabs(e) > max_abs) max_abs = std::fabs(e);
  }
  return ErrStats{dot / (std::sqrt(na * nb) + 1e-30), std::sqrt(err2 / (nb + 1e-30)), max_abs};
}

static ErrStats compare_bf16_f64(const uint16_t* got, const double* ref, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double g = bf16_to_f32(got[i]);
    double r = ref[i];
    dot += g * r;
    na += g * g;
    nb += r * r;
    double e = g - r;
    err2 += e * e;
    if (std::fabs(e) > max_abs) max_abs = std::fabs(e);
  }
  return ErrStats{dot / (std::sqrt(na * nb) + 1e-30), std::sqrt(err2 / (nb + 1e-30)), max_abs};
}

static ErrStats compare_f32(const float* got, const float* ref, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double g = got[i];
    double r = ref[i];
    dot += g * r;
    na += g * g;
    nb += r * r;
    double e = g - r;
    err2 += e * e;
    if (std::fabs(e) > max_abs) max_abs = std::fabs(e);
  }
  return ErrStats{dot / (std::sqrt(na * nb) + 1e-30), std::sqrt(err2 / (nb + 1e-30)), max_abs};
}

static ErrStats compare_f32_f64(const float* got, const double* ref, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double g = got[i];
    double r = ref[i];
    dot += g * r;
    na += g * g;
    nb += r * r;
    double e = g - r;
    err2 += e * e;
    if (std::fabs(e) > max_abs) max_abs = std::fabs(e);
  }
  return ErrStats{dot / (std::sqrt(na * nb) + 1e-30), std::sqrt(err2 / (nb + 1e-30)), max_abs};
}

int main() {
  htr::HrxOptions opts;
  opts.enable_npu = false;
  auto ctx = htr::HrxContext::create(opts);
  std::printf("[ABI] GPU=%s arch=%s cu=%u mem=%.1f GiB\n",
              ctx.gpu_name().c_str(), ctx.gpu_arch().c_str(),
              ctx.compute_units(), ctx.total_memory_bytes() / (1024.0 * 1024.0 * 1024.0));

  dsv41::Dsv41OpsHrx ops;
  ops.init(ctx, "build/dsv41_ops.hsaco");
  std::printf("[ABI] Dsv41OpsHrx ready=%d has_mqa_wmma=%d has_mhc_post_f32=%d\n",
              ops.ready() ? 1 : 0, ops.has_mqa_wmma() ? 1 : 0, ops.has_mhc_post_f32() ? 1 : 0);

  int failures = 0;

  // -------------------------------------------------------------------------
  // 1. k_rmsnorm ABI reflection test
  // -------------------------------------------------------------------------
  {
    constexpr int T = 4;
    constexpr int D = 5120;
    constexpr float EPS = 1e-20f;
    auto b_out = ctx.alloc_buffer(size_t(T) * D * 2, true, true);
    auto b_x   = ctx.alloc_buffer(size_t(T) * D * 2, true, true);
    auto b_w   = ctx.alloc_buffer(size_t(D) * 2, true, true);
    auto* xp = static_cast<uint16_t*>(b_x.host_ptr());
    auto* wp = static_cast<uint16_t*>(b_w.host_ptr());
    for (int t = 0; t < T; ++t)
      for (int d = 0; d < D; ++d)
        xp[t * D + d] = f32_to_bf16(std::sin(0.013f * (t * 7 + d)) * 2.0f);
    for (int d = 0; d < D; ++d)
      wp[d] = f32_to_bf16(0.75f + 0.5f * std::cos(0.007f * d));

    ops.rmsnorm(ctx, b_out, 0, b_x, 0, b_w, T, D, EPS);
    ctx.sync();

    std::vector<double> ref(size_t(T) * D);
    for (int t = 0; t < T; ++t) {
      double ss = 0.0;
      for (int d = 0; d < D; ++d) {
        double v = bf16_to_f32(xp[t * D + d]);
        ss += v * v;
      }
      double inv = 1.0 / std::sqrt(ss / D + double(EPS));
      for (int d = 0; d < D; ++d)
        ref[size_t(t) * D + d] = bf16_to_f32(xp[t * D + d]) * inv * bf16_to_f32(wp[d]);
    }
    auto st = compare_bf16_f64(static_cast<const uint16_t*>(b_out.host_ptr()), ref.data(), ref.size());
    bool ok = (st.cos > 0.99999 && st.rel_l2 < 1e-2);
    std::printf("[ABI] k_rmsnorm vs FP64: cos=%.8f rel_l2=%.3e max_abs=%.3e -> %s\n",
                st.cos, st.rel_l2, st.max_abs, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
  }

  // -------------------------------------------------------------------------
  // 2. sparse_attn_mqa_wmma (rope_dim=0, H=64, D=512, win=128) vs sparse_attn
  //    with and without NVFP4 comp_kv at T=1, 6, 32, 128
  // -------------------------------------------------------------------------
  {
    constexpr int H = 64;
    constexpr int D = 512;
    constexpr int WIN = 128;
    constexpr int N_COMP_SLOTS = 32;
    constexpr int N_COMP_SEL = 24;  // non-multiple of 16 to exercise tail masking
    constexpr size_t SLOT_BYTES = 288;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto b_win = ctx.alloc_buffer(size_t(WIN) * D * 2, true, true);
    auto* wp = static_cast<uint16_t*>(b_win.host_ptr());
    for (int i = 0; i < WIN; ++i)
      for (int d = 0; d < D; ++d)
        wp[size_t(i) * D + d] = f32_to_bf16(std::sin(0.031f * (i * 13 + d)) * 0.5f);

    auto b_comp = ctx.alloc_buffer(size_t(N_COMP_SLOTS) * SLOT_BYTES, true, true);
    auto* cp = static_cast<uint8_t*>(b_comp.host_ptr());
    for (int s = 0; s < N_COMP_SLOTS; ++s) {
      uint8_t* sp = cp + size_t(s) * SLOT_BYTES;
      for (int b = 0; b < D / 2; ++b) {
        uint8_t lo = static_cast<uint8_t>((s * 3 + b * 5) & 0x0f);
        uint8_t hi = static_cast<uint8_t>((s * 7 + b * 11 + 1) & 0x0f);
        sp[b] = static_cast<uint8_t>(lo | (hi << 4));
      }
      for (int b = 0; b < D / 16; ++b) {
        // Normal positive E4M3FN scales in small range so dot products stay well-conditioned
        uint8_t sc = static_cast<uint8_t>(0x20 + ((s + b) & 0x07));
        (void)e4m3_u8_to_f32_host(sc);
        sp[(D / 2) + b] = sc;
      }
    }

    auto b_sink = ctx.alloc_buffer(size_t(H) * sizeof(float), true, true);
    auto* sinkp = static_cast<float*>(b_sink.host_ptr());
    for (int h = 0; h < H; ++h) sinkp[h] = -0.5f + 0.02f * h;

    const int ts[] = {1, 6, 32, 128};
    for (int T : ts) {
      auto b_q    = ctx.alloc_buffer(size_t(T) * H * D * 2, true, true);
      auto b_ref  = ctx.alloc_buffer(size_t(T) * H * D * 2, true, true);
      auto b_out  = ctx.alloc_buffer(size_t(T) * H * D * 2, true, true);
      auto b_cidx = ctx.alloc_buffer(size_t(T) * N_COMP_SEL * sizeof(int32_t), true, true);

      auto* qp = static_cast<uint16_t*>(b_q.host_ptr());
      for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
          for (int d = 0; d < D; ++d)
            qp[(size_t(t) * H + h) * D + d] =
                f32_to_bf16(std::cos(0.017f * (t * 29 + h * 7 + d)) * 0.6f);

      auto* cidxp = static_cast<int32_t*>(b_cidx.host_ptr());
      for (int t = 0; t < T; ++t)
        for (int j = 0; j < N_COMP_SEL; ++j)
          cidxp[size_t(t) * N_COMP_SEL + j] = (j == 19) ? -1 : ((t * 3 + j * 5) % N_COMP_SLOTS);

      for (int use_comp = 0; use_comp <= 1; ++use_comp) {
        const int ncs = use_comp ? N_COMP_SEL : 0;
        const htr::HrxBuffer* ck = use_comp ? &b_comp : nullptr;
        const htr::HrxBuffer* ci = use_comp ? &b_cidx : nullptr;
        std::memset(b_ref.host_ptr(), 0, b_ref.size());
        std::memset(b_out.host_ptr(), 0, b_out.size());

        ops.sparse_attn(ctx, b_ref, b_q, b_win, WIN, true, 0, ck, ci, ncs, b_sink, T, H, D, 0, scale);
        ops.sparse_attn_mqa_wmma(ctx, b_out, 0, b_q, 0, b_win, WIN, true, 0,
                                 ck, ci, 0, ncs, b_sink, nullptr, nullptr,
                                 T, H, D, 0, 0, scale);
        ctx.sync();

        auto st = compare_bf16(static_cast<const uint16_t*>(b_out.host_ptr()),
                               static_cast<const uint16_t*>(b_ref.host_ptr()),
                               size_t(T) * H * D);
        bool ok = (st.cos > 0.9999);
        std::printf("[ABI] mqa_wmma vs sparse_attn T=%3d comp=%2d: cos=%.8f rel_l2=%.3e max_abs=%.3e -> %s\n",
                    T, ncs, st.cos, st.rel_l2, st.max_abs, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
      }
    }
  }

  // -------------------------------------------------------------------------
  // 3. mhc_mixes_part (T=32, D=5120):
  //    (a) BF16 hc_fn: prefill path vs forced k_mhc_mixes_part_bf16
  //    (b) F32 hc_fn: safe fallback k_mhc_mixes_part vs FP64 reference
  // -------------------------------------------------------------------------
  {
    constexpr int T = 32;
    constexpr int D = 5120;
    constexpr int K = 4 * D;
    constexpr int R = 24;
    auto b_x        = ctx.alloc_buffer(size_t(T) * K * 2, true, true);
    auto b_hc_bf16  = ctx.alloc_buffer(size_t(R) * K * 2, true, true);
    auto b_hc_f32   = ctx.alloc_buffer(size_t(R) * K * 4, true, true);
    auto b_pmix_pf  = ctx.alloc_buffer(size_t(T) * R * 8 * 4, true, true);
    auto b_pss_pf   = ctx.alloc_buffer(size_t(T) * 8 * 4, true, true);
    auto b_pmix_ref = ctx.alloc_buffer(size_t(T) * R * 8 * 4, true, true);
    auto b_pss_ref  = ctx.alloc_buffer(size_t(T) * 8 * 4, true, true);
    auto b_zero     = ctx.alloc_buffer(4096, true, true);
    std::memset(b_zero.host_ptr(), 0, 4096);

    auto* xp = static_cast<uint16_t*>(b_x.host_ptr());
    for (int t = 0; t < T; ++t)
      for (int k = 0; k < K; ++k)
        xp[size_t(t) * K + k] = f32_to_bf16(std::sin(0.005f * (t * 11 + k)) * 1.25f);

    auto* hbp = static_cast<uint16_t*>(b_hc_bf16.host_ptr());
    auto* hfp = static_cast<float*>(b_hc_f32.host_ptr());
    for (int r = 0; r < R; ++r) {
      for (int k = 0; k < K; ++k) {
        float v = std::cos(0.003f * (r * 37 + k)) * 0.1f;
        hbp[size_t(r) * K + k] = f32_to_bf16(v);
        hfp[size_t(r) * K + k] = v;
      }
    }

    // (a) BF16 prefill path vs forced k_mhc_mixes_part_bf16 (with arg[5]=zero bail flag)
    ops.mhc_mixes_part(ctx, b_pmix_pf, b_pss_pf, b_x, b_hc_bf16, T, D);
    {
      hrx_buffer_ref_t refs[5] = {
          b_pmix_ref.ref(), b_pss_ref.ref(), b_x.ref(), b_hc_bf16.ref(), b_zero.ref()};
      struct __attribute__((packed)) C { int32_t slot, D; } c{0, D};
      ctx.dispatch(ops.module(), "k_mhc_mixes_part_bf16",
                   24u * 8u, static_cast<uint32_t>(T), 1,
                   refs, 5, &c, sizeof(c), 256, 1, 1);
    }
    ctx.sync();
    auto st_mix = compare_f32(static_cast<const float*>(b_pmix_pf.host_ptr()),
                              static_cast<const float*>(b_pmix_ref.host_ptr()),
                              size_t(T) * R * 8);
    auto st_ss  = compare_f32(static_cast<const float*>(b_pss_pf.host_ptr()),
                              static_cast<const float*>(b_pss_ref.host_ptr()),
                              size_t(T) * 8);
    bool ok_a = (st_mix.cos > 0.99999 && st_ss.cos > 0.99999);
    std::printf("[ABI] mhc_mixes_prefill_f32 vs part_bf16 T=%d: mix_cos=%.8f ss_cos=%.8f -> %s\n",
                T, st_mix.cos, st_ss.cos, ok_a ? "PASS" : "FAIL");
    if (!ok_a) ++failures;

    // (b) F32 hc_fn fallback check against FP64 reference (spot-check all rows of t=0, T-1)
    std::memset(b_pmix_pf.host_ptr(), 0, b_pmix_pf.size());
    std::memset(b_pss_pf.host_ptr(), 0, b_pss_pf.size());
    ops.mhc_mixes_part(ctx, b_pmix_pf, b_pss_pf, b_x, b_hc_f32, T, D);
    ctx.sync();
    const int slice = K / 8;
    const auto* got_m = static_cast<const float*>(b_pmix_pf.host_ptr());
    const auto* got_s = static_cast<const float*>(b_pss_pf.host_ptr());
    std::vector<float> gm_sub, gs_sub;
    std::vector<double> rm_sub, rs_sub;
    for (int t : {0, T - 1}) {
      for (int sk = 0; sk < 8; ++sk) {
        double ss = 0.0;
        for (int i = sk * slice; i < (sk + 1) * slice; ++i) {
          double xv = bf16_to_f32(xp[size_t(t) * K + i]);
          ss += xv * xv;
        }
        gs_sub.push_back(got_s[size_t(t) * 8 + sk]);
        rs_sub.push_back(ss);
        for (int r = 0; r < R; ++r) {
          double acc = 0.0;
          for (int i = sk * slice; i < (sk + 1) * slice; ++i) {
            double xv = bf16_to_f32(xp[size_t(t) * K + i]);
            acc += xv * double(hfp[size_t(r) * K + i]);
          }
          gm_sub.push_back(got_m[(size_t(t) * R + r) * 8 + sk]);
          rm_sub.push_back(acc);
        }
      }
    }
    auto st_fm = compare_f32_f64(gm_sub.data(), rm_sub.data(), rm_sub.size());
    auto st_fs = compare_f32_f64(gs_sub.data(), rs_sub.data(), rs_sub.size());
    bool ok_b = (st_fm.cos > 0.99999 && st_fs.cos > 0.99999);
    std::printf("[ABI] mhc_mixes_part (F32 fallback) vs FP64: mix_cos=%.8f ss_cos=%.8f -> %s\n",
                st_fm.cos, st_fs.cos, ok_b ? "PASS" : "FAIL");
    if (!ok_b) ++failures;
  }

  // -------------------------------------------------------------------------
  // 4. mhc_post_f32 vs f32_to_bf16 + mhc_post (T=1, 32)
  // -------------------------------------------------------------------------
  {
    constexpr int D = 5120;
    for (int T : {1, 32}) {
      auto b_sub_f32  = ctx.alloc_buffer(size_t(T) * D * 4, true, true);
      auto b_sub_bf16 = ctx.alloc_buffer(size_t(T) * D * 2, true, true);
      auto b_res      = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);
      auto b_post     = ctx.alloc_buffer(size_t(T) * 4 * 4, true, true);
      auto b_comb     = ctx.alloc_buffer(size_t(T) * 16 * 4, true, true);
      auto b_out_f32  = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);
      auto b_out_ref  = ctx.alloc_buffer(size_t(T) * 4 * D * 2, true, true);

      auto* sp = static_cast<float*>(b_sub_f32.host_ptr());
      auto* rp = static_cast<uint16_t*>(b_res.host_ptr());
      auto* pp = static_cast<float*>(b_post.host_ptr());
      auto* cp = static_cast<float*>(b_comb.host_ptr());
      for (int i = 0; i < T * D; ++i) sp[i] = std::sin(0.011f * i) * 2.0f;
      for (int i = 0; i < T * 4 * D; ++i) rp[i] = f32_to_bf16(std::cos(0.007f * i) * 1.5f);
      for (int i = 0; i < T * 4; ++i) pp[i] = 0.25f + 0.1f * std::sin(0.3f * i);
      for (int i = 0; i < T * 16; ++i) cp[i] = 0.1f + 0.05f * std::cos(0.2f * i);

      std::memset(b_out_f32.host_ptr(), 0, b_out_f32.size());
      std::memset(b_out_ref.host_ptr(), 0, b_out_ref.size());

      ops.f32_to_bf16(ctx, b_sub_bf16, b_sub_f32, size_t(T) * D);
      ops.mhc_post(ctx, b_out_ref, b_sub_bf16, b_res, b_post, b_comb, T, D);
      ops.mhc_post_f32(ctx, b_out_f32, b_sub_f32, b_res, b_post, b_comb, T, D);
      ctx.sync();

      auto st = compare_bf16(static_cast<const uint16_t*>(b_out_f32.host_ptr()),
                             static_cast<const uint16_t*>(b_out_ref.host_ptr()),
                             size_t(T) * 4 * D);
      bool ok = (st.cos > 0.9999);
      std::printf("[ABI] mhc_post_f32 vs f32_to_bf16+mhc_post T=%2d: cos=%.8f rel_l2=%.3e max_abs=%.3e -> %s\n",
                  T, st.cos, st.rel_l2, st.max_abs, ok ? "PASS" : "FAIL");
      if (!ok) ++failures;
    }
  }

  // -------------------------------------------------------------------------
  // 5. bf16_linear (T=1, 4, 32, 128; N=128, 256; K=5120; out_bf16=false/true)
  //    vs FP64 CPU reference
  // -------------------------------------------------------------------------
  {
    constexpr int K = 5120;
    const int ts[] = {1, 4, 32, 128};
    const int ns[] = {128, 256};
    for (int N : ns) {
      auto b_w = ctx.alloc_buffer(size_t(N) * K * 2, true, true);
      auto* wp = static_cast<uint16_t*>(b_w.host_ptr());
      for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
          wp[size_t(n) * K + k] = f32_to_bf16(std::cos(0.0029f * (n * 19 + k)) * 0.25f);

      for (int T : ts) {
        auto b_x = ctx.alloc_buffer(size_t(T) * K * 2, true, true);
        auto* xp = static_cast<uint16_t*>(b_x.host_ptr());
        for (int t = 0; t < T; ++t)
          for (int k = 0; k < K; ++k)
            xp[size_t(t) * K + k] = f32_to_bf16(std::sin(0.0037f * (t * 23 + k)) * 0.5f);

        // Compute FP64 reference for all (t, n) when T<=32 or sampled rows for T=128
        std::vector<int> check_t;
        if (T <= 32) {
          for (int t = 0; t < T; ++t) check_t.push_back(t);
        } else {
          check_t = {0, 1, 63, 64, 127};
        }
        std::vector<double> ref(check_t.size() * size_t(N), 0.0);
        for (size_t ti = 0; ti < check_t.size(); ++ti) {
          int t = check_t[ti];
          for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
              acc += double(bf16_to_f32(xp[size_t(t) * K + k])) *
                     double(bf16_to_f32(wp[size_t(n) * K + k]));
            }
            ref[ti * size_t(N) + n] = acc;
          }
        }

        for (int out_bf16_i = 0; out_bf16_i <= 1; ++out_bf16_i) {
          bool out_bf16 = (out_bf16_i != 0);
          auto b_y = ctx.alloc_buffer(size_t(T) * N * (out_bf16 ? 2 : 4), true, true);
          std::memset(b_y.host_ptr(), 0, b_y.size());
          ops.bf16_linear(ctx, b_y, 0, b_x, 0, b_w, 0, T, N, K, out_bf16);
          ctx.sync();

          ErrStats st;
          if (out_bf16) {
            std::vector<uint16_t> got(check_t.size() * size_t(N));
            const auto* yp = static_cast<const uint16_t*>(b_y.host_ptr());
            for (size_t ti = 0; ti < check_t.size(); ++ti)
              std::memcpy(&got[ti * size_t(N)], yp + size_t(check_t[ti]) * N, size_t(N) * 2);
            st = compare_bf16_f64(got.data(), ref.data(), ref.size());
          } else {
            std::vector<float> got(check_t.size() * size_t(N));
            const auto* yp = static_cast<const float*>(b_y.host_ptr());
            for (size_t ti = 0; ti < check_t.size(); ++ti)
              std::memcpy(&got[ti * size_t(N)], yp + size_t(check_t[ti]) * N, size_t(N) * 4);
            st = compare_f32_f64(got.data(), ref.data(), ref.size());
          }
          bool ok = (st.cos > 0.9999);
          std::printf("[ABI] bf16_linear T=%3d N=%3d K=%d %s: cos=%.8f rel_l2=%.3e max_abs=%.3e -> %s\n",
                      T, N, K, out_bf16 ? "bf16" : " f32", st.cos, st.rel_l2, st.max_abs, ok ? "PASS" : "FAIL");
          if (!ok) ++failures;
        }
      }
    }
  }

  std::printf("[ABI] Summary: %d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
