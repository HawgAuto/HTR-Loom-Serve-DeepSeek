// Batched FP16 inverse-RoPE/wo_a must match separate sequences, including uneven lengths and scratch-chunk boundaries.
#include "dsv41_engine.hpp"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

int main() try {
  dsv41::Dsv41EngineOptions o;
  if (const char* p = std::getenv("DSV41_MODEL_DIR")) o.model_dir = p;
  o.enable_engram = false; o.use_graph = false; o.load_layers = 4;
  o.max_seqs = 1; o.max_seq_len = 4096; o.max_prefill_t = 2048;
  setenv("DSV41_IU8_DENSE", "0", 1);
  auto ctx = htr::HrxContext::create(htr::HrxOptions{});
  dsv41::Dsv41Engine e; e.init(ctx, o);
  const auto& h = e.htr_kernels();
  const auto& w = e.weights().layer(0).wo_a_packed;
  const size_t xb = size_t(8) * w.N_g * 2, yb = size_t(8) * w.M_g * 2;
  auto x = ctx.alloc_buffer(1536 * xb, true, true);
  auto y = ctx.alloc_buffer(1536 * yb, true, true);
  auto ref = ctx.alloc_buffer(1536 * yb, true, true);
  auto cs = ctx.alloc_buffer(2048 * 32 * sizeof(float), true, true);
  auto sn = ctx.alloc_buffer(cs.size(), true, true);
  auto scratch_y = ctx.alloc_buffer(64, true, true);
  std::mt19937 rng(193); std::normal_distribution<float> nd(0.0f, 0.25f);
  auto* xp = static_cast<uint16_t*>(x.host_ptr());
  for (size_t i = 0; i < x.size() / 2; ++i) xp[i] = uint16_t(std::bit_cast<uint32_t>(nd(rng)) >> 16);
  for (int p = 0; p < 2048; ++p) for (int j = 0; j < 32; ++j) {
    const double angle = p * std::pow(10000.0, -double(2 * j) / 64);
    static_cast<float*>(cs.host_ptr())[p * 32 + j] = float(std::cos(angle));
    static_cast<float*>(sn.host_ptr())[p * 32 + j] = float(std::sin(angle));
  }
  size_t failures = 0;
  for (const auto& lens : {std::vector<int>{49, 100, 107}, std::vector<int>{333, 500, 703}}) {
    std::vector<dsv41::HtrW11Kernels::RopeSpan> spans;
    int T = 0; const int pos[] = {7, 31, 137};
    for (size_t i = 0; i < lens.size(); ++i) { spans.push_back({T, lens[i], pos[i]}); T += lens[i]; }
    for (int capacity : {512, 1536}) {
      auto sx = ctx.alloc_buffer(size_t(capacity) * 8 * (w.N_g + 128) * 2, false, false);
      for (const auto& s : spans) {
        auto xs = x.alias_slice(size_t(s.t0) * xb, size_t(s.len) * xb);
        auto ys = ref.alias_slice(size_t(s.t0) * yb, size_t(s.len) * yb);
        h.woa_8group_packed_inv_rope(ctx, ys, xs, w, sx, scratch_y, cs, sn, s.len, s.pos0);
      }
      ctx.sync(); std::memset(y.host_ptr(), 0xff, size_t(T) * yb);
      if (!h.woa_8group_packed_inv_rope_batch(ctx, y, x, w, sx, cs, sn, T, spans))
        throw std::runtime_error("FP16 batched path was not selected");
      ctx.sync(); size_t diff = 0;
      const auto* a = static_cast<const uint8_t*>(y.host_ptr());
      const auto* b = static_cast<const uint8_t*>(ref.host_ptr());
      for (size_t i = 0; i < size_t(T) * yb; ++i) diff += a[i] != b[i];
      failures += diff != 0;
      std::printf("[%s] uneven FP16 RoPE/wo_a batch T=%d scratch=%d: %zu differing bytes\n", diff ? "FAIL" : "PASS", T, capacity, diff);
      auto wrong = spans; ++wrong[1].pos0;
      if (!h.woa_8group_packed_inv_rope_batch(ctx, y, x, w, sx, cs, sn, T, wrong))
        throw std::runtime_error("mutated path was not selected");
      ctx.sync();
      const bool caught = std::memcmp(y.host_ptr(), ref.host_ptr(), size_t(T) * yb) != 0;
      failures += !caught;
      std::printf("[%s] wrong position in second sequence is detected\n", caught ? "PASS" : "FAIL");
    }
  }
  return failures ? 1 : 0;
} catch (const std::exception& x) { std::fprintf(stderr, "%s\n", x.what()); return 1; }
