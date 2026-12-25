// Checks the indexer against the CPU: every score a token can see must be written, for any comp_len, and
// top-k must pick the same entries in the same order every time.
#include "dsv41_config.hpp"
#include "dsv41_ops_hrx.hpp"
#include "hrx_ctx.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using dsv41::Config;

namespace {
constexpr int NH = Config::INDEX_N_HEADS, HD = Config::INDEX_HEAD_DIM, K = Config::INDEX_TOPK;
constexpr size_t kSlot = Config::IDX_K_SLOT_BYTES;

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
int causal_len(int comp_len, int pos, int cr) { return std::min(comp_len, (pos + 1) / cr); }
}  // namespace

int main() try {
  htr::HrxOptions opts;
  opts.enable_npu = false;
  auto ctx = htr::HrxContext::create(opts);
  dsv41::Dsv41OpsHrx ops;
  ops.init(ctx, "build/dsv41_ops.hsaco");
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  int fails = 0;

  // Scores. The buffer starts as a huge value, so an entry the kernel skips cannot pass.
  struct SC { int T, comp_len, start, cr; };
  for (const SC c : {SC{190, 1372, 2554, 2}, SC{190, 1373, 2556, 2}, SC{190, 1374, 2558, 2}, SC{190, 1375, 2560, 2},
                     SC{64, 1025, 1986, 2}, SC{33, 1026, 2019, 2}, SC{256, 1501, 1245, 1}, SC{512, 4099, 3587, 1}}) {
    auto q = ctx.alloc_buffer(static_cast<size_t>(c.T) * NH * HD * 2, true, true);
    auto w = ctx.alloc_buffer(static_cast<size_t>(c.T) * NH * 4, true, true);
    auto k = ctx.alloc_buffer(static_cast<size_t>(c.comp_len + 16) * kSlot, true, true);
    auto s = ctx.alloc_buffer(static_cast<size_t>(c.T) * c.comp_len * 4, true, true);
    auto* qp = static_cast<uint16_t*>(q.host_ptr());
    auto* wp = static_cast<float*>(w.host_ptr());
    auto* kp = static_cast<uint8_t*>(k.host_ptr());
    auto* sp = static_cast<float*>(s.host_ptr());
    for (size_t i = 0; i < static_cast<size_t>(c.T) * NH * HD; ++i) qp[i] = to_bf16(nd(rng));
    for (size_t i = 0; i < static_cast<size_t>(c.T) * NH; ++i) wp[i] = nd(rng);
    std::vector<float> kf(static_cast<size_t>(c.comp_len) * HD);
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int r = 0; r < c.comp_len; ++r) {
      uint8_t* row = kp + static_cast<size_t>(r) * kSlot;
      for (int b = 0; b < 4; ++b) row[64 + b] = 125;  // block scale 2^-2
      for (int d = 0; d < HD; ++d) {
        const uint32_t nib = rng() & 15u;
        uint8_t& byte = row[d >> 1];
        byte = (d & 1) ? static_cast<uint8_t>((byte & 15u) | (nib << 4)) : static_cast<uint8_t>(nib);
        kf[static_cast<size_t>(r) * HD + d] = ((nib & 8u) ? -mag[nib & 7u] : mag[nib & 7u]) * 0.25f;
      }
    }
    for (size_t i = 0; i < static_cast<size_t>(c.T) * c.comp_len; ++i) sp[i] = 1e20f;
    ops.indexer_scores(ctx, s, q, k, w, nullptr, c.T, c.comp_len, c.start, c.cr);
    ctx.sync();
    int unwritten = 0, wrong = 0;
    double worst = 0.0;
    for (int t = 0; t < c.T; ++t) {
      const int lim = causal_len(c.comp_len, c.start + t, c.cr);
      for (int j = std::max(0, lim - 130); j < c.comp_len; ++j) {
        const float got = sp[static_cast<size_t>(t) * c.comp_len + j];
        if (j >= lim) { wrong += got > -1e29f && got != 1e20f; continue; }  // never read: masked or left alone
        if (got == 1e20f) { ++unwritten; continue; }
        double ref = 0.0, mass = 1e-3;
        for (int h = 0; h < NH; ++h) {
          double dot = 0.0;
          for (int d = 0; d < HD; ++d) dot += static_cast<double>(from_bf16(qp[(static_cast<size_t>(t) * NH + h) * HD + d])) * kf[static_cast<size_t>(j) * HD + d];
          const double term = std::max(dot, 0.0) * wp[static_cast<size_t>(t) * NH + h] / 64.0;
          ref += term;
          mass += std::fabs(term);
        }
        const double err = std::fabs(got - ref) / mass;
        worst = std::max(worst, err);
        wrong += err > 1e-3;
      }
    }
    const bool ok = unwritten == 0 && wrong == 0;
    fails += !ok;
    std::printf("[%s] scores T=%3d comp_len=%4d (mod 4 = %d) cr=%d: %d unwritten, %d wrong, worst error %.1e\n",
                ok ? "PASS" : "FAIL", c.T, c.comp_len, c.comp_len & 3, c.cr, unwritten, wrong, worst);
  }

  // Top-k, with and without tied scores.
  struct TK { int T, comp_len; bool ties; };
  for (const TK c : {TK{256, 1375, false}, TK{256, 8191, true}, TK{256, 9001, false}, TK{256, 9001, true}, TK{128, 32770, false}, TK{32, 131075, false}}) {
    auto s = ctx.alloc_buffer(static_cast<size_t>(c.T) * c.comp_len * 4, true, true);
    auto o = ctx.alloc_buffer(static_cast<size_t>(c.T) * K * 4, true, true);
    auto* sp = static_cast<float*>(s.host_ptr());
    auto* op = static_cast<int32_t*>(o.host_ptr());
    for (size_t i = 0; i < static_cast<size_t>(c.T) * c.comp_len; ++i) sp[i] = c.ties ? std::round(nd(rng) * 8.0f) / 8.0f : nd(rng);
    const int start = c.comp_len - c.T;
    std::vector<int32_t> first;
    int moved = 0, wrong = 0;
    double ms = 0.0;
    for (int rep = 0; rep < 12; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      ops.indexer_topk_causal(ctx, o, s, c.T, c.comp_len, K, start, 1);
      ctx.sync();
      if (rep >= 2) ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
      if (rep == 0) first.assign(op, op + static_cast<size_t>(c.T) * K);
      for (int t = 0; t < c.T; ++t) moved += std::memcmp(first.data() + static_cast<size_t>(t) * K, op + static_cast<size_t>(t) * K, K * 4) != 0;
    }
    for (int t = 0; t < c.T; ++t) {
      const float* row = sp + static_cast<size_t>(t) * c.comp_len;
      const int lim = causal_len(c.comp_len, start + t, 1);
      std::vector<float> want(row, row + lim), got;
      std::nth_element(want.begin(), want.begin() + K, want.end(), std::greater<float>());
      want.resize(K);
      std::vector<int32_t> ids(first.begin() + static_cast<size_t>(t) * K, first.begin() + static_cast<size_t>(t + 1) * K);
      std::sort(ids.begin(), ids.end());
      bool bad = ids.front() < 0 || ids.back() >= lim || std::adjacent_find(ids.begin(), ids.end()) != ids.end();
      if (!bad) for (int id : ids) got.push_back(row[id]);
      std::sort(want.begin(), want.end());
      std::sort(got.begin(), got.end());
      wrong += bad || want != got;
    }
    const bool ok = moved == 0 && wrong == 0;
    fails += !ok;
    std::printf("[%s] top-k T=%3d comp_len=%6d%s: %d of %d repeated rows changed, %d rows wrong, %.2f ms\n",
                ok ? "PASS" : "FAIL", c.T, c.comp_len, c.ties ? " ties" : "", moved, 11 * c.T, wrong, ms);
  }
  std::printf("%s\n", fails ? "FAILED" : "ALL PASSED");
  return fails ? 1 : 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "[invalid] %s\n", e.what());
  return 2;
}
