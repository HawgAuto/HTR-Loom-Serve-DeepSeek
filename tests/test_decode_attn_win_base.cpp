#include "dsv41_ops_hrx.hpp"
#include "hrx_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

static uint32_t xorshift(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

static float randf(uint32_t& s) {
  return (static_cast<float>(xorshift(s) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
}

static void cpu_sparse_attn_ref(
    std::vector<double>& out,
    const std::vector<uint16_t>& q_bf16,
    const std::vector<uint16_t>& win_kv_bf16,
    int win_size, bool win_is_ring, int win_base_pos,
    const std::vector<float>& sink,
    int T, int H, int D, int start_pos, float scale) {
  out.assign(static_cast<size_t>(T) * H * D, 0.0);
  const int win_mask = win_size - 1;
  for (int t = 0; t < T; ++t) {
    const int pos = start_pos + t;
    const int w_begin = win_is_ring
        ? std::max(0, pos - win_size + 1)
        : std::max(std::max(0, pos - win_size + 1), std::max(0, win_base_pos));
    for (int h = 0; h < H; ++h) {
      const uint16_t* qp = q_bf16.data() + (static_cast<size_t>(t) * H + h) * D;
      double m_max = -1e30;
      std::vector<double> scores;
      scores.reserve(static_cast<size_t>(pos - w_begin + 1));
      for (int p = w_begin; p <= pos; ++p) {
        const int slot = win_is_ring ? (p & win_mask) : (p - win_base_pos);
        const uint16_t* kp = win_kv_bf16.data() + static_cast<size_t>(slot) * D;
        double dot = 0.0;
        for (int d = 0; d < D; ++d) {
          dot += static_cast<double>(bf16_to_f32(qp[d])) * static_cast<double>(bf16_to_f32(kp[d]));
        }
        double sc = dot * static_cast<double>(scale);
        scores.push_back(sc);
        if (sc > m_max) m_max = sc;
      }
      double s_sc = static_cast<double>(sink[static_cast<size_t>(h)]);
      if (s_sc > m_max) m_max = s_sc;
      double l_sum = std::exp(s_sc - m_max);
      double* op = out.data() + (static_cast<size_t>(t) * H + h) * D;
      for (int p = w_begin; p <= pos; ++p) {
        const int slot = win_is_ring ? (p & win_mask) : (p - win_base_pos);
        const uint16_t* kp = win_kv_bf16.data() + static_cast<size_t>(slot) * D;
        double w = std::exp(scores[static_cast<size_t>(p - w_begin)] - m_max);
        l_sum += w;
        for (int d = 0; d < D; ++d) {
          op[d] += w * static_cast<double>(bf16_to_f32(kp[d]));
        }
      }
      const double inv = 1.0 / (l_sum + 1e-30);
      for (int d = 0; d < D; ++d) op[d] *= inv;
    }
  }
}

int main() {
  constexpr int H = 64;
  constexpr int D = 512;
  constexpr int WIN = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  htr::HrxOptions opts;
  opts.enable_npu = false;
  auto ctx = htr::HrxContext::create(opts);
  dsv41::Dsv41OpsHrx ops;
  ops.init(ctx, "build/dsv41_ops.hsaco");
  std::printf("Dsv41OpsHrx ready=%d\n", ops.ready() ? 1 : 0);

  struct Case {
    const char* name;
    int T;
    int start_pos;
    bool is_ring;
    int win_base_pos;
  };
  const Case cases[] = {
      {"ring_t1_pos200",          1, 200, true,  0},
      {"lin_t2_pos128_2h",        2, 128, false, 1},
      {"lin_t4_pos200_2h",        4, 200, false, 73},
      {"lin_t6_pos128_4h_dspark", 6, 128, false, 1},
      {"lin_t6_pos200_4h_dspark", 6, 200, false, 73},
      {"lin_t8_pos300_4h",        8, 300, false, 173},
      {"lin_t16_pos256_4h",      16, 256, false, 129},
  };

  uint32_t rng = 0x12345678u;
  int fails = 0;
  for (const auto& tc : cases) {
    const int win_rows = tc.is_ring ? WIN : (WIN + tc.T);
    std::vector<uint16_t> h_q(static_cast<size_t>(tc.T) * H * D);
    std::vector<uint16_t> h_win(static_cast<size_t>(win_rows) * D);
    std::vector<float> h_sink(H);
    for (auto& v : h_q) v = f32_to_bf16(randf(rng));
    for (auto& v : h_win) v = f32_to_bf16(randf(rng));
    // Give the newest tokens distinct larger energy so missing self-attention stands out dramatically.
    if (!tc.is_ring) {
      for (int r = WIN - 1; r < win_rows; ++r) {
        for (int d = 0; d < D; ++d) {
          h_win[static_cast<size_t>(r) * D + d] = f32_to_bf16(randf(rng) * 3.0f);
        }
      }
    }
    for (int h = 0; h < H; ++h) h_sink[static_cast<size_t>(h)] = -2.0f + 0.05f * h;

    auto b_q = ctx.alloc_buffer(h_q.size() * 2, true, true);
    auto b_win = ctx.alloc_buffer(h_win.size() * 2, true, true);
    auto b_sink = ctx.alloc_buffer(h_sink.size() * 4, true, true);
    auto b_out = ctx.alloc_buffer(h_q.size() * 2, true, true);
    std::memcpy(b_q.host_ptr(), h_q.data(), h_q.size() * 2);
    std::memcpy(b_win.host_ptr(), h_win.data(), h_win.size() * 2);
    std::memcpy(b_sink.host_ptr(), h_sink.data(), h_sink.size() * 4);

    ops.sparse_attn_off(ctx, b_out, 0, b_q, 0, b_win, WIN, tc.is_ring, tc.win_base_pos,
                        nullptr, nullptr, 0, b_sink, tc.T, H, D, tc.start_pos, scale);
    ctx.sync();

    std::vector<uint16_t> h_out(h_q.size());
    std::memcpy(h_out.data(), b_out.host_ptr(), h_out.size() * 2);

    std::vector<double> ref;
    cpu_sparse_attn_ref(ref, h_q, h_win, WIN, tc.is_ring, tc.win_base_pos,
                        h_sink, tc.T, H, D, tc.start_pos, scale);

    double worst_cos = 1.0, worst_max = 0.0;
    int worst_t = -1;
    for (int t = 0; t < tc.T; ++t) {
      double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
      const size_t base = static_cast<size_t>(t) * H * D;
      for (size_t i = 0; i < static_cast<size_t>(H * D); ++i) {
        double g = bf16_to_f32(h_out[base + i]);
        double r = ref[base + i];
        dot += g * r;
        na += g * g;
        nb += r * r;
        double e = std::fabs(g - r);
        if (e > max_abs) max_abs = e;
      }
      double cos = dot / (std::sqrt(na * nb) + 1e-30);
      if (cos < worst_cos) { worst_cos = cos; worst_t = t; }
      if (max_abs > worst_max) worst_max = max_abs;
    }
    const bool ok = (worst_cos > 0.9999 && worst_max < 0.03);
    if (!ok) ++fails;
    std::printf("[%s] %-24s T=%2d sp=%3d ring=%d wbp=%3d | worst_t=%d cos=%.7f max_abs=%.4f\n",
                ok ? "PASS" : "FAIL", tc.name, tc.T, tc.start_pos, tc.is_ring ? 1 : 0,
                tc.win_base_pos, worst_t, worst_cos, worst_max);
  }
  return fails == 0 ? 0 : 1;
}
