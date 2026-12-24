#include "hrx_ctx.hpp"
#include "htr_w11_kernels.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t kGenA = 0xDF6ADF;
constexpr uint32_t kGenB = 0x34983;
inline std::string default_test_model_dir() {
  if (const char* e = std::getenv("DSV41_MODEL_DIR"); e && *e) return e;
  if (const char* e = std::getenv("HTR_MODEL_DIR"); e && *e) return e;
  return "models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW";
}
#define kModelDir (default_test_model_dir().c_str())

const int* k_sched_for(int k4) {
  static constexpr int s4[4]  = {1, 1, 1, 1};
  static constexpr int s5[4]  = {1, 1, 1, 2};
  static constexpr int s6[4]  = {1, 2, 1, 2};
  static constexpr int s7[4]  = {1, 2, 2, 2};
  static constexpr int s8[4]  = {2, 2, 2, 2};
  static constexpr int s10[4] = {2, 3, 2, 3};
  static constexpr int s12[4] = {3, 3, 3, 3};
  static constexpr int s14[4] = {3, 4, 3, 4};
  static constexpr int s16[4] = {4, 4, 4, 4};
  static constexpr int s20[4] = {5, 5, 5, 5};
  switch (k4) {
    case 4:  return s4;
    case 5:  return s5;
    case 6:  return s6;
    case 7:  return s7;
    case 8:  return s8;
    case 10: return s10;
    case 12: return s12;
    case 14: return s14;
    case 16: return s16;
    case 20: return s20;
    default: throw std::runtime_error("bad k4");
  }
}

double compute_cbscale_f64() {
  double s = 0.0;
  for (uint32_t st = 0; st < 65536; ++st) {
    uint32_t x = st * kGenA + kGenB;
    int v = int(x & 0xFFu) + int((x >> 8) & 0xFFu) + int((x >> 16) & 0xFFu) +
            int((x >> 24) & 0xFFu) - 510;
    s += double(v) * double(v);
  }
  return 1.0 / std::sqrt(s / 65536.0);
}

inline float bf16_to_f32(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = std::bit_cast<uint32_t>(f);
  uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}
inline float f16_to_f32(uint16_t h) {
  uint32_t s = uint32_t(h >> 15) << 31;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x3FFu;
  if (e == 0) {
    if (m == 0) return std::bit_cast<float>(s);
    while ((m & 0x400u) == 0) { m <<= 1; --e; }
    m &= 0x3FFu;
    uint32_t ef = uint32_t(int32_t(e) + 112 + 1);
    return std::bit_cast<float>(s | (ef << 23) | (m << 13));
  }
  if (e == 31) return std::bit_cast<float>(s | 0x7F800000u | (m << 13));
  return std::bit_cast<float>(s | ((e + 112u) << 23) | (m << 13));
}
inline uint16_t f32_to_f16(float f) {
  uint32_t x = std::bit_cast<uint32_t>(f);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    uint32_t sh = uint32_t(14 - exp);
    uint32_t half = (mant >> sh);
    if (((mant >> (sh - 1)) & 1u) && (((mant & ((1u << (sh - 1)) - 1u)) != 0) || (half & 1u))) {
      ++half;
    }
    return static_cast<uint16_t>(sign | half);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  uint32_t half = (uint32_t(exp) << 10) | (mant >> 13);
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
  return static_cast<uint16_t>(sign | half);
}
inline double sign_bit(const uint8_t* bits, int i) {
  return ((bits[i >> 3] >> (i & 7)) & 1u) ? -1.0 : 1.0;
}
void fwht128_f64(double* x) {
  for (int h = 1; h < 128; h <<= 1) {
    for (int i = 0; i < 128; i += 2 * h) {
      for (int j = i; j < i + h; ++j) {
        double a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
    }
  }
  const double inv = 1.0 / std::sqrt(128.0);
  for (int i = 0; i < 128; ++i) x[i] *= inv;
}
inline double decode_state_f64(uint32_t st) {
  uint32_t x = (st & 0xFFFFu) * kGenA + kGenB;
  return double(int(x & 0xFFu) + int((x >> 8) & 0xFFu) + int((x >> 16) & 0xFFu) +
                int((x >> 24) & 0xFFu) - 510);
}
void extract_tile_f64(const int32_t* tile_u32, int k4, double cbscale, double out[16][16]) {
  const int NB = 64 * k4;
  const int* sched = k_sched_for(k4);
  auto get_bit = [&](int pos) -> uint32_t {
    int p = pos % NB;
    if (p < 0) p += NB;
    uint32_t u = static_cast<uint32_t>(tile_u32[p >> 5]);
    return (u >> (31 - (p & 31))) & 1u;
  };
  int end = 0;
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < 16; ++c) {
      int t = r * 16 + c;
      end += sched[t & 3];
      uint16_t st = 0;
      for (int b = 0; b < 16; ++b) {
        st = static_cast<uint16_t>((st << 1) | get_bit(end - 16 + b));
      }
      out[r][c] = decode_state_f64(st) * cbscale;
    }
  }
}

std::vector<double> linear_ref_rows_f64(const int32_t* qw, const uint16_t* sc,
                                        const uint8_t* su, const uint8_t* sv,
                                        const uint16_t* x_bf16, int T, int M, int N,
                                        int k4, double cbscale) {
  int mt = M / 16, nt = N / 16, W = 2 * k4;
  std::vector<double> xr(size_t(T) * N);
  for (int t = 0; t < T; ++t) {
    for (int n = 0; n < N; ++n) xr[size_t(t) * N + n] = double(bf16_to_f32(x_bf16[size_t(t) * N + n])) * sign_bit(su, n);
    for (int n0 = 0; n0 < N; n0 += 128) fwht128_f64(&xr[size_t(t) * N + n0]);
  }
  std::vector<double> y(size_t(T) * M, 0.0);
  double tile[16][16];
  for (int ti = 0; ti < mt; ++ti) {
    for (int tj = 0; tj < nt; ++tj) {
      extract_tile_f64(qw + (size_t(ti) * nt + tj) * W, k4, cbscale, tile);
      for (int t = 0; t < T; ++t) {
        for (int r = 0; r < 16; ++r) {
          double acc = 0.0;
          for (int c = 0; c < 16; ++c) acc += tile[r][c] * xr[size_t(t) * N + tj * 16 + c];
          y[size_t(t) * M + ti * 16 + r] += acc;
        }
      }
    }
  }
  for (int t = 0; t < T; ++t) {
    double* yt = &y[size_t(t) * M];
    for (int m = 0; m < M; ++m) yt[m] *= double(f16_to_f32(sc[m]));
    for (int m0 = 0; m0 < M; m0 += 128) fwht128_f64(&yt[m0]);
    for (int m = 0; m < M; ++m) yt[m] *= sign_bit(sv, m);
  }
  return y;
}

struct Metrics { double cos = 0.0, rel_l2 = 0.0, max_abs = 0.0; };
Metrics compare_f64(const std::vector<double>& got, const std::vector<double>& ref) {
  double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0, mx = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double g = got[i], r = ref[i];
    dot += g * r; na += g * g; nb += r * r;
    double e = std::fabs(g - r);
    err2 += e * e;
    if (e > mx) mx = e;
  }
  return Metrics{dot / (std::sqrt(na * nb) + 1e-30), std::sqrt(err2 / (nb + 1e-30)), mx};
}
bool check_gate(const char* name, const Metrics& m, double min_cos, double max_rel_l2) {
  bool ok = std::isfinite(m.cos) && std::isfinite(m.rel_l2) &&
            m.cos > min_cos && m.rel_l2 < max_rel_l2;
  std::printf("[%s] %-38s cos=%.8f rel_l2=%.3e max_abs=%.3e\n",
              ok ? "PASS" : "FAIL", name, m.cos, m.rel_l2, m.max_abs);
  return ok;
}

void pread_slice(const std::string& path, uint64_t off, void* dst, size_t nbytes) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("open failed: " + path);
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(fd, p + done, nbytes - done, off + done);
    if (r <= 0) { ::close(fd); throw std::runtime_error("pread failed: " + path); }
    done += size_t(r);
  }
  ::close(fd);
}

void fill_rand_bf16(std::vector<uint16_t>& dst, uint64_t seed, float scale = 0.25f) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.0f, scale);
  for (auto& v : dst) v = f32_to_bf16(nd(rng));
}

void make_synth_htr(int M, int N, int k4, uint64_t seed,
                    std::vector<int32_t>& qw, std::vector<uint16_t>& sc,
                    std::vector<uint8_t>& su, std::vector<uint8_t>& sv) {
  std::mt19937_64 rng(seed);
  int mt = M / 16, nt = N / 16, W = 2 * k4;
  qw.resize(size_t(mt) * nt * W);
  for (auto& w : qw) w = static_cast<int32_t>(rng() & 0xFFFFFFFFu);
  sc.resize(M);
  std::uniform_real_distribution<float> dist_sc(0.01f, 0.04f);
  for (auto& s : sc) s = f32_to_f16(dist_sc(rng));
  su.resize(N / 8);
  for (auto& b : su) b = static_cast<uint8_t>(rng() & 0xFFu);
  sv.resize(M / 8);
  for (auto& b : sv) b = static_cast<uint8_t>(rng() & 0xFFu);
}

dsv41::HtrW11Linear upload_linear(const htr::HrxContext& ctx,
                                  const std::vector<int32_t>& qw,
                                  const std::vector<uint16_t>& sc,
                                  const std::vector<uint8_t>& su,
                                  const std::vector<uint8_t>& sv,
                                  int M, int N, int k4) {
  dsv41::HtrW11Linear w;
  w.M = M; w.N = N; w.k4 = k4;
  w.qweight = ctx.alloc_buffer(qw.size() * 4, true, true);
  w.scales = ctx.alloc_buffer(sc.size() * 2, true, true);
  w.su = ctx.alloc_buffer(su.size(), true, true);
  w.sv = ctx.alloc_buffer(sv.size(), true, true);
  std::memcpy(w.qweight.host_ptr(), qw.data(), qw.size() * 4);
  std::memcpy(w.scales.host_ptr(), sc.data(), sc.size() * 2);
  std::memcpy(w.su.host_ptr(), su.data(), su.size());
  std::memcpy(w.sv.host_ptr(), sv.data(), sv.size());
  return w;
}

void load_linear(const htr::ShardedSafetensors& st, const std::string& prefix,
                 int M, int N, int k4,
                 std::vector<int32_t>& qw, std::vector<uint16_t>& sc,
                 std::vector<uint8_t>& su, std::vector<uint8_t>& sv) {
  const auto* eq = st.find(prefix + ".htr_qweight");
  const auto* es = st.find(prefix + ".htr_scales");
  const auto* eu = st.find(prefix + ".htr_su");
  const auto* ev = st.find(prefix + ".htr_sv");
  if (!eq || !es || !eu || !ev) throw std::runtime_error("missing tensor: " + prefix);
  qw.resize(size_t(M / 16) * (N / 16) * (2 * k4));
  sc.resize(M);
  su.resize(N / 8);
  sv.resize(M / 8);
  const auto& sp = st.shard_paths()[eq->shard_idx];
  pread_slice(sp, eq->file_offset, qw.data(), qw.size() * 4);
  pread_slice(sp, es->file_offset, sc.data(), sc.size() * 2);
  pread_slice(sp, eu->file_offset, su.data(), su.size());
  pread_slice(sp, ev->file_offset, sv.data(), sv.size());
}

template <typename Fn>
float bench_ms(const htr::HrxContext& ctx, Fn&& fn, int warmup = 2, int reps = 5) {
  for (int i = 0; i < warmup; ++i) fn();
  ctx.sync();
  auto e0 = ctx.create_event(true);
  auto e1 = ctx.create_event(true);
  std::vector<float> times;
  times.reserve(reps);
  for (int i = 0; i < reps; ++i) {
    ctx.record_event(e0);
    fn();
    ctx.record_event(e1);
    ctx.sync();
    times.push_back(ctx.elapsed_ms(e0, e1));
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

}  // namespace

int main() {
  htr::HrxOptions opts;
  opts.enable_npu = false;
  auto ctx = htr::HrxContext::create(opts);
  dsv41::HtrW11Kernels k, k_nowmma;
  k.init(ctx, "build");
  k.enable_wmma_prefill(ctx, "build/dsv41_ops.hsaco");
  k_nowmma.init(ctx, "build");
  std::printf("=== HTR-W1.1 Phase 2 Perf & Accuracy Suite on %s (%s, %u CUs) ===\n",
              ctx.gpu_name().c_str(), ctx.gpu_arch().c_str(), ctx.compute_units());

  const double cbscale = compute_cbscale_f64();
  int fails = 0;

  const std::string dense0_path = std::string(kModelDir) + "/dense/layer_00.safetensors";
  const std::string moe0_path = std::string(kModelDir) + "/routed_moe/layer_00.safetensors";
  auto st_dense = htr::ShardedSafetensors::open(dense0_path);
  const bool iu8_only = (std::getenv("DSV41_TEST_IU8_ONLY") && std::atoi(std::getenv("DSV41_TEST_IU8_ONLY")) != 0);
  if (!iu8_only) {

  // 1) Dense Split-K decode (T=1, T=8) & WMMA prefill (T=512)
  struct DenseCase { const char* tag; const char* key; int M; int N; int k4; bool use_real; };
  const DenseCase cases[] = {
      {"wkv_512x5120_k20",    "layers.0.attn.wkv",     512,  5120, 20, true},
      {"wq_a_1280x5120_k20",  "layers.0.attn.wq_a",   1280,  5120, 20, true},
      {"sh_w1_2304x5120_k16", "synth.sh_w1",          2304,  5120, 16, false},
      {"wo_b_5120x8192_k16",  "synth.wo_b",           5120,  8192, 16, false},
      {"wo_b_5120x8192_k20",  "synth.wo_b20",         5120,  8192, 20, false},
      {"wq_b_32768x1280_k16", "layers.0.attn.wq_b",  32768,  1280, 16, true},
  };

  auto sx = ctx.alloc_buffer(size_t(512) * 8192 * 2, false, false);
  auto sy = ctx.alloc_buffer(size_t(512) * 32768 * 4, false, false);
  auto bx_all = ctx.alloc_buffer(size_t(512) * 8192 * 2, true, true);
  std::vector<uint16_t> x_all_h(size_t(512) * 8192);
  fill_rand_bf16(x_all_h, 4242, 0.25f);
  std::memcpy(bx_all.host_ptr(), x_all_h.data(), x_all_h.size() * 2);

  std::printf("\n--- Dense Linear (Split-K T=1/8, WMMA T=512) ---\n");
  for (const auto& c : cases) {
    std::vector<int32_t> qw; std::vector<uint16_t> sc;
    std::vector<uint8_t> su, sv;
    if (c.use_real) {
      load_linear(st_dense, c.key, c.M, c.N, c.k4, qw, sc, su, sv);
    } else {
      make_synth_htr(c.M, c.N, c.k4, uint64_t(c.M) * 31 + c.N, qw, sc, su, sv);
    }
    auto w = upload_linear(ctx, qw, sc, su, sv, c.M, c.N, c.k4);
    auto by = ctx.alloc_buffer(size_t(512) * c.M * 2, true, true);

    // FP64 check for T=1 (Split-K) and T=16 (WMMA) on compact cases
    if (c.M <= 5120) {
      k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 1, true);
      ctx.sync();
      auto ref1 = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                      x_all_h.data(), 1, c.M, c.N, c.k4, cbscale);
      std::vector<double> got1(c.M);
      const uint16_t* py = static_cast<const uint16_t*>(by.host_ptr());
      for (int i = 0; i < c.M; ++i) got1[i] = double(bf16_to_f32(py[i]));
      char label[64];
      std::snprintf(label, sizeof(label), "%s_T1_sk", c.tag);
      if (!check_gate(label, compare_f64(got1, ref1), 0.9999, 5e-3)) ++fails;
    }

    if (c.M <= 2304) {
      k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 16, true);
      ctx.sync();
      auto ref16 = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                       x_all_h.data(), 16, c.M, c.N, c.k4, cbscale);
      std::vector<double> got16(size_t(16) * c.M);
      const uint16_t* py = static_cast<const uint16_t*>(by.host_ptr());
      for (size_t i = 0; i < got16.size(); ++i) got16[i] = double(bf16_to_f32(py[i]));
      char label[64];
      std::snprintf(label, sizeof(label), "%s_T16_wmma", c.tag);
      if (!check_gate(label, compare_f64(got16, ref16), 0.9999, 5e-3)) ++fails;

      auto by_gemv = ctx.alloc_buffer(size_t(16) * c.M * 2, true, true);
      k_nowmma.dense_linear(ctx, by_gemv, 0, bx_all, 0, w, sx, sy, 16, true);
      ctx.sync();
      std::vector<double> gemv16(size_t(16) * c.M);
      const uint16_t* pg = static_cast<const uint16_t*>(by_gemv.host_ptr());
      for (size_t i = 0; i < gemv16.size(); ++i) gemv16[i] = double(bf16_to_f32(pg[i]));
      std::snprintf(label, sizeof(label), "%s_T16_wmma_vs_gemv", c.tag);
      if (!check_gate(label, compare_f64(got16, gemv16), 0.9999, 5e-3)) ++fails;
    }

    if (c.M <= 2304) {
      auto by_t1 = ctx.alloc_buffer(size_t(8) * c.M * 2, true, true);
      std::vector<double> t1_rows(size_t(8) * c.M);
      for (int t = 0; t < 8; ++t) {
        k.dense_linear(ctx, by_t1, size_t(t) * c.M * 2, bx_all, size_t(t) * c.N * 2, w, sx, sy, 1, true);
      }
      ctx.sync();
      const uint16_t* pt1 = static_cast<const uint16_t*>(by_t1.host_ptr());
      for (size_t i = 0; i < t1_rows.size(); ++i) t1_rows[i] = double(bf16_to_f32(pt1[i]));

      for (int tchk : {4, 6, 8}) {
        k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, tchk, true);
        ctx.sync();
        auto ref_t = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                         x_all_h.data(), tchk, c.M, c.N, c.k4, cbscale);
        std::vector<double> got_t(size_t(tchk) * c.M);
        std::vector<double> t1_sub(t1_rows.begin(), t1_rows.begin() + size_t(tchk) * c.M);
        const uint16_t* pyt = static_cast<const uint16_t*>(by.host_ptr());
        for (size_t i = 0; i < got_t.size(); ++i) got_t[i] = double(bf16_to_f32(pyt[i]));
        char label[64];
        std::snprintf(label, sizeof(label), "%s_T%d_sk_mT_fp64", c.tag, tchk);
        if (!check_gate(label, compare_f64(got_t, ref_t), 0.9999, 5e-3)) ++fails;
        std::snprintf(label, sizeof(label), "%s_T%d_sk_mT_vs_T1", c.tag, tchk);
        if (!check_gate(label, compare_f64(got_t, t1_sub), 0.99999, 5e-3)) ++fails;
      }

      k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 64, true);
      ctx.sync();
      auto ref64 = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                       x_all_h.data(), 64, c.M, c.N, c.k4, cbscale);
      std::vector<double> got64(size_t(64) * c.M);
      const uint16_t* py64 = static_cast<const uint16_t*>(by.host_ptr());
      for (size_t i = 0; i < got64.size(); ++i) got64[i] = double(bf16_to_f32(py64[i]));
      char label[64];
      std::snprintf(label, sizeof(label), "%s_T64_qraw_wmma", c.tag);
      if (!check_gate(label, compare_f64(got64, ref64), 0.9999, 5e-3)) ++fails;
    }

    const float ms1 = bench_ms(ctx, [&] { k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 1, true); }, 4, 9);
    const float ms4 = bench_ms(ctx, [&] { k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 4, true); }, 4, 9);
    const float ms6 = bench_ms(ctx, [&] { k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 6, true); }, 4, 9);
    const float ms8 = bench_ms(ctx, [&] { k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 8, true); }, 4, 9);
    const float ms16 = bench_ms(ctx, [&] { k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 16, true); });
    if (c.k4 == 16 || c.k4 == 20) {
      // Verify qraw_wmma_t16 vs qraw_wmma (t64) at T=16 and T=24, plus A/B timing at T=16
      {
        auto mod_dn_t = ctx.load_hsaco("build/htr_w11_dense.hsaco");
        struct __attribute__((packed)) QrawC { int32_t T, M, N, out_stride, out_bf16; };
        const std::string qk64 = "htr_w11_qraw_wmma_k" + std::to_string(c.k4);
        const std::string qk16 = "htr_w11_qraw_wmma_t16_k" + std::to_string(c.k4);
        auto by_t16_ref = ctx.alloc_buffer(size_t(24) * c.M * 2, true, true);
        for (int tchk : {16, 24}) {
          k.rht128_bf16(ctx, sx, 0, bx_all, 0, w.su, 0, tchk, c.N, true);
          hrx_buffer_ref_t refs16[5] = {w.qweight.ref(), sx.ref(0), w.scales.ref(), w.sv.ref(), by.ref(0)};
          hrx_buffer_ref_t refs64[5] = {w.qweight.ref(), sx.ref(0), w.scales.ref(), w.sv.ref(), by_t16_ref.ref(0)};
          QrawC qc{tchk, c.M, c.N, c.M, 1};
          ctx.dispatch(mod_dn_t, qk16, uint32_t((tchk + 15) / 16), uint32_t(c.M / 128), 1u, refs16, 5, &qc, sizeof(qc), 256u, 1u, 1u);
          ctx.dispatch(mod_dn_t, qk64, uint32_t((tchk + 63) / 64), uint32_t(c.M / 128), 1u, refs64, 5, &qc, sizeof(qc), 256u, 1u, 1u);
          ctx.sync();
          const size_t n_el = size_t(tchk) * c.M;
          std::vector<double> got_16(n_el), ref_64(n_el);
          const uint16_t* pg = static_cast<const uint16_t*>(by.host_ptr());
          const uint16_t* pr = static_cast<const uint16_t*>(by_t16_ref.host_ptr());
          for (size_t i = 0; i < n_el; ++i) {
            got_16[i] = double(bf16_to_f32(pg[i]));
            ref_64[i] = double(bf16_to_f32(pr[i]));
          }
          char label[96];
          std::snprintf(label, sizeof(label), "%s_T%d_t16_vs_t64", c.tag, tchk);
          if (!check_gate(label, compare_f64(got_16, ref_64), 0.99999, 5e-3)) ++fails;
        }
        auto run_t16_ab = [&](bool use_t16) {
          k.rht128_bf16(ctx, sx, 0, bx_all, 0, w.su, 0, 16, c.N, true);
          hrx_buffer_ref_t refs[5] = {w.qweight.ref(), sx.ref(0), w.scales.ref(), w.sv.ref(), by.ref(0)};
          QrawC qc{16, c.M, c.N, c.M, 1};
          ctx.dispatch(mod_dn_t, use_t16 ? qk16 : qk64, 1u, uint32_t(c.M / 128), 1u, refs, 5, &qc, sizeof(qc), 256u, 1u, 1u);
        };
        const float ab16_64 = bench_ms(ctx, [&] { run_t16_ab(false); }, 4, 9);
        const float ab16_16 = bench_ms(ctx, [&] { run_t16_ab(true); }, 4, 9);
        std::printf("[AB]   dense_T16 (k%d) %-10s: t64 %.3f vs t16 %.3f ms\n", c.k4, c.tag, ab16_64, ab16_16);

        const std::string tag_s(c.tag);
        if (tag_s == "wo_b_5120x8192_k20" || tag_s == "sh_w1_2304x5120_k16") {
          auto run_t32_ab = [&](bool use_t16) {
            k.rht128_bf16(ctx, sx, 0, bx_all, 0, w.su, 0, 32, c.N, true);
            hrx_buffer_ref_t refs[5] = {w.qweight.ref(), sx.ref(0), w.scales.ref(), w.sv.ref(), by.ref(0)};
            QrawC qc{32, c.M, c.N, c.M, 1};
            ctx.dispatch(mod_dn_t, use_t16 ? qk16 : qk64, use_t16 ? 2u : 1u, uint32_t(c.M / 128), 1u, refs, 5, &qc, sizeof(qc), 256u, 1u, 1u);
          };
          const float ab32_64 = bench_ms(ctx, [&] { run_t32_ab(false); }, 4, 9);
          const float ab32_16 = bench_ms(ctx, [&] { run_t32_ab(true); }, 4, 9);
          std::printf("[AB]   dense_T32 (k%d) %-10s: t64 %.3f vs t16 %.3f ms\n", c.k4, c.tag, ab32_64, ab32_16);
          // T=32 FP64 gate on t16 (spot-check tokens 0, 15, 16, 31 across both t16 tiles)
          run_t32_ab(true);
          ctx.sync();
          const uint16_t* pg32 = static_cast<const uint16_t*>(by.host_ptr());
          const int chk32[4] = {0, 15, 16, 31};
          std::vector<double> gf32(size_t(4) * c.M), rf32(size_t(4) * c.M);
          for (int ti = 0; ti < 4; ++ti) {
            const int tk = chk32[ti];
            auto r1 = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                          x_all_h.data() + size_t(tk) * c.N, 1, c.M, c.N, c.k4, cbscale);
            for (int m = 0; m < c.M; ++m) {
              gf32[size_t(ti) * c.M + m] = double(bf16_to_f32(pg32[size_t(tk) * c.M + m]));
              rf32[size_t(ti) * c.M + m] = r1[m];
            }
          }
          char lbl32[96];
          std::snprintf(lbl32, sizeof(lbl32), "%s_T32_t16_fp64", c.tag);
          if (!check_gate(lbl32, compare_f64(gf32, rf32), 0.9999, 5e-3)) ++fails;

          // T=9 A/B: 2-chunk sk_mT (8+1) vs single-tile t16
          struct __attribute__((packed)) GemvSkMtC9 { int32_t N, M, SK, pps, cnt_t; };
          struct __attribute__((packed)) SkFinC9 { int32_t M, SK, out_stride, out_bf16; };
          const std::string sk_mt_k9 = "htr_w11_gemv_sk_mT_k" + std::to_string(c.k4);
          const int sk_m9 = (c.M / 128 <= 48) ? 4 : 1;
          const int pps9 = (c.N / 32 + sk_m9 - 1) / sk_m9;
          auto b_skp9 = ctx.alloc_buffer(size_t(8) * size_t(sk_m9) * size_t(c.M) * 4u, false, false);
          auto run_t9_sk = [&]() {
            for (int t0 = 0; t0 < 9; t0 += 8) {
              const int tc = std::min(8, 9 - t0);
              k.rht128_bf16(ctx, sx, 0, bx_all, size_t(t0) * c.N * 2u, w.su, 0, tc, c.N, true);
              hrx_buffer_ref_t sr[3] = {w.qweight.ref(), sx.ref(0), b_skp9.ref()};
              GemvSkMtC9 skc{c.N, c.M, sk_m9, pps9, tc};
              ctx.dispatch(mod_dn_t, sk_mt_k9, uint32_t(c.M / 128), 1u, uint32_t(sk_m9), sr, 3, &skc, sizeof(skc), 256u, 1u, 1u);
              hrx_buffer_ref_t fr[4] = {b_skp9.ref(), w.scales.ref(), w.sv.ref(), by.ref(size_t(t0) * c.M * 2u)};
              SkFinC9 fc{c.M, sk_m9, c.M, 1};
              ctx.dispatch(mod_dn_t, "htr_w11_sk_finalize", uint32_t(c.M / 128), uint32_t(tc), 1u, fr, 4, &fc, sizeof(fc), 32u, 1u, 1u);
            }
          };
          auto run_t9_16 = [&]() {
            k.rht128_bf16(ctx, sx, 0, bx_all, 0, w.su, 0, 9, c.N, true);
            hrx_buffer_ref_t refs[5] = {w.qweight.ref(), sx.ref(0), w.scales.ref(), w.sv.ref(), by.ref(0)};
            QrawC qc{9, c.M, c.N, c.M, 1};
            ctx.dispatch(mod_dn_t, qk16, 1u, uint32_t(c.M / 128), 1u, refs, 5, &qc, sizeof(qc), 256u, 1u, 1u);
          };
          const float ab9_sk = bench_ms(ctx, run_t9_sk, 4, 9);
          const float ab9_16 = bench_ms(ctx, run_t9_16, 4, 9);
          std::printf("[AB]   dense_T9  (k%d) %-10s: sk_mT %.3f vs t16 %.3f ms\n", c.k4, c.tag, ab9_sk, ab9_16);
        }
        if (tag_s == "wo_b_5120x8192_k16" || tag_s == "wo_b_5120x8192_k20" || tag_s == "wq_b_32768x1280_k16") {
          struct __attribute__((packed)) GemvSkMtC { int32_t N, M, SK, pps, cnt_t; };
          struct __attribute__((packed)) SkFinC { int32_t M, SK, out_stride, out_bf16; };
          const std::string sk_mt_k = "htr_w11_gemv_sk_mT_k" + std::to_string(c.k4);
          const int sk_m = (c.M / 128 <= 48) ? 4 : 1;
          const int tot_pairs = c.N / 32;
          const int pps = (tot_pairs + sk_m - 1) / sk_m;
          auto b_skp = ctx.alloc_buffer(size_t(8) * size_t(sk_m) * size_t(c.M) * 4u, false, false);
          auto ref8_f64 = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                              x_all_h.data(), 8, c.M, c.N, c.k4, cbscale);
          for (int tc : {4, 6, 8}) {
            auto run_sm = [&](bool use_t16) {
              k.rht128_bf16(ctx, sx, 0, bx_all, 0, w.su, 0, tc, c.N, true);
              if (use_t16) {
                hrx_buffer_ref_t refs[5] = {w.qweight.ref(), sx.ref(0), w.scales.ref(), w.sv.ref(), by.ref(0)};
                QrawC qc{tc, c.M, c.N, c.M, 1};
                ctx.dispatch(mod_dn_t, qk16, 1u, uint32_t(c.M / 128), 1u, refs, 5, &qc, sizeof(qc), 256u, 1u, 1u);
              } else {
                hrx_buffer_ref_t sk_refs[3] = {w.qweight.ref(), sx.ref(0), b_skp.ref()};
                GemvSkMtC skc{c.N, c.M, sk_m, pps, tc};
                ctx.dispatch(mod_dn_t, sk_mt_k, uint32_t(c.M / 128), 1u, uint32_t(sk_m),
                             sk_refs, 3, &skc, sizeof(skc), 256u, 1u, 1u);
                hrx_buffer_ref_t frefs[4] = {b_skp.ref(), w.scales.ref(), w.sv.ref(), by.ref(0)};
                SkFinC fc{c.M, sk_m, c.M, 1};
                ctx.dispatch(mod_dn_t, "htr_w11_sk_finalize", uint32_t(c.M / 128), uint32_t(tc), 1u,
                             frefs, 4, &fc, sizeof(fc), 32u, 1u, 1u);
              }
            };
            run_sm(true);
            ctx.sync();
            const size_t n_el = size_t(tc) * size_t(c.M);
            std::vector<double> got_sm(n_el);
            std::vector<double> ref_sm(ref8_f64.begin(), ref8_f64.begin() + n_el);
            const uint16_t* pg = static_cast<const uint16_t*>(by.host_ptr());
            for (size_t i = 0; i < n_el; ++i) got_sm[i] = double(bf16_to_f32(pg[i]));
            char label[96];
            std::snprintf(label, sizeof(label), "%s_T%d_t16_fp64", c.tag, tc);
            if (!check_gate(label, compare_f64(got_sm, ref_sm), 0.9999, 5e-3)) ++fails;

            const float ms_sk = bench_ms(ctx, [&] { run_sm(false); }, 4, 9);
            const float ms_t16 = bench_ms(ctx, [&] { run_sm(true); }, 4, 9);
            std::printf("[AB]   dense_T%d (k%d) %-20s: gemv_sk_mT %.3f vs t16 %.3f ms\n",
                        tc, c.k4, c.tag, ms_sk, ms_t16);
          }
        }
      }
      // Verify qraw_wmma_t128 at T=128 and T=512 against exact T=64 slices (and FP64 for sh_w1/wq_a/wkv)
      auto by_ref = ctx.alloc_buffer(size_t(512) * c.M * 2, true, true);
      for (int tchk : {128, 512}) {
        k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, tchk, true);
        ctx.sync();
        for (int t0 = 0; t0 < tchk; t0 += 64) {
          k.dense_linear(ctx, by_ref, size_t(t0) * c.M * 2,
                         bx_all, size_t(t0) * c.N * 2, w, sx, sy, 64, true);
        }
        ctx.sync();
        const size_t n_el = size_t(tchk) * c.M;
        std::vector<double> got_t(n_el), ref_t(n_el);
        const uint16_t* pg = static_cast<const uint16_t*>(by.host_ptr());
        const uint16_t* pr = static_cast<const uint16_t*>(by_ref.host_ptr());
        for (size_t i = 0; i < n_el; ++i) {
          got_t[i] = double(bf16_to_f32(pg[i]));
          ref_t[i] = double(bf16_to_f32(pr[i]));
        }
        char label[96];
        std::snprintf(label, sizeof(label), "%s_T%d_t128_vs_t64", c.tag, tchk);
        if (!check_gate(label, compare_f64(got_t, ref_t), 0.99999, 5e-3)) ++fails;
        if (tchk == 128 && ((c.M <= 2304 && c.N <= 5120) || std::string(c.tag) == "wo_b_5120x8192_k20")) {
          // Spot-check first token of each wg_t (tok 0 and tok 64) + ends (tok 63, 127) vs FP64
          const int chk_toks[4] = {0, 63, 64, 127};
          std::vector<double> gf(size_t(4) * c.M), rf(size_t(4) * c.M);
          for (int ti = 0; ti < 4; ++ti) {
            const int tk = chk_toks[ti];
            auto r1 = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                          x_all_h.data() + size_t(tk) * c.N,
                                          1, c.M, c.N, c.k4, cbscale);
            for (int m = 0; m < c.M; ++m) {
              gf[size_t(ti) * c.M + m] = got_t[size_t(tk) * c.M + m];
              rf[size_t(ti) * c.M + m] = r1[m];
            }
          }
          std::snprintf(label, sizeof(label), "%s_T128_t128_fp64", c.tag);
          if (!check_gate(label, compare_f64(gf, rf), 0.9999, 5e-3)) ++fails;
        }
        if (tchk == 512 && std::string(c.tag) == "wo_b_5120x8192_k20") {
          const int chk_toks[3] = {0, 255, 511};
          std::vector<double> gf(size_t(3) * c.M), rf(size_t(3) * c.M);
          for (int ti = 0; ti < 3; ++ti) {
            const int tk = chk_toks[ti];
            auto r1 = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                          x_all_h.data() + size_t(tk) * c.N,
                                          1, c.M, c.N, c.k4, cbscale);
            for (int m = 0; m < c.M; ++m) {
              gf[size_t(ti) * c.M + m] = got_t[size_t(tk) * c.M + m];
              rf[size_t(ti) * c.M + m] = r1[m];
            }
          }
          std::snprintf(label, sizeof(label), "%s_T512_t128_fp64", c.tag);
          if (!check_gate(label, compare_f64(gf, rf), 0.9999, 5e-3)) ++fails;
        }
      }
      if (std::string(c.tag) == "wo_b_5120x8192_k20") {
        k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 16, true);
        ctx.sync();
        const uint16_t* pg16 = static_cast<const uint16_t*>(by.host_ptr());
        const int chk16[2] = {0, 15};
        std::vector<double> gf16(size_t(2) * c.M), rf16(size_t(2) * c.M);
        for (int ti = 0; ti < 2; ++ti) {
          const int tk = chk16[ti];
          auto r1 = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                        x_all_h.data() + size_t(tk) * c.N,
                                        1, c.M, c.N, c.k4, cbscale);
          for (int m = 0; m < c.M; ++m) {
            gf16[size_t(ti) * c.M + m] = double(bf16_to_f32(pg16[size_t(tk) * c.M + m]));
            rf16[size_t(ti) * c.M + m] = r1[m];
          }
        }
        char label16[96];
        std::snprintf(label16, sizeof(label16), "%s_T16_fp64", c.tag);
        if (!check_gate(label16, compare_f64(gf16, rf16), 0.9999, 5e-3)) ++fails;
      }
    }

    const float ms64 = bench_ms(ctx, [&] { k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 64, true); });
    const float ms128 = bench_ms(ctx, [&] { k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 128, true); }, 2, 5);
    const float ms512 = bench_ms(ctx, [&] { k.dense_linear(ctx, by, 0, bx_all, 0, w, sx, sy, 512, true); }, 1, 3);
    const double w_mb = double(qw.size() * 4) / (1024.0 * 1024.0);
    std::printf("[PERF] %-22s (%.1f MiB): T=1 %.3f (%.1f GB/s) | T=4 %.3f | T=6 %.3f | T=8 %.3f | T=16 %.3f | T=64 %.3f | T=128 %.3f | T=512 %.3f ms\n",
                c.tag, w_mb, ms1, w_mb / (ms1 * 1e-3) / 1024.0, ms4, ms6, ms8, ms16, ms64, ms128, ms512);
  }

  // 1b) Dense Linear T=1024 MALL-cap correctness (FP64 ref across chunk boundary) & timing
  std::printf("\n--- Dense Linear T=1024 (wo_b 5120x4096, sh_w13 8192x5120) ---\n");
  {
    struct Dense1024Case { const char* tag; int M; int N; int k4; };
    const Dense1024Case c1024[] = {
        {"wo_b_5120x4096_k16",   5120, 4096, 16},
        {"wo_b_5120x8192_k20",   5120, 8192, 20},
        {"sh_w13_8192x5120_k16", 8192, 5120, 16},
    };
    auto sx1k = ctx.alloc_buffer(size_t(1024) * 8192 * 2, false, false);
    auto sy1k = ctx.alloc_buffer(size_t(1024) * 8192 * 2, false, false);
    auto bx1k = ctx.alloc_buffer(size_t(1024) * 8192 * 2, true, true);
    std::vector<uint16_t> x1k_h(size_t(1024) * 8192);
    fill_rand_bf16(x1k_h, 9091, 0.25f);
    std::memcpy(bx1k.host_ptr(), x1k_h.data(), x1k_h.size() * 2);

    for (const auto& c : c1024) {
      std::vector<int32_t> qw; std::vector<uint16_t> sc;
      std::vector<uint8_t> su, sv;
      make_synth_htr(c.M, c.N, c.k4, uint64_t(c.M) * 41 + c.N + 1024, qw, sc, su, sv);
      auto w = upload_linear(ctx, qw, sc, su, sv, c.M, c.N, c.k4);
      auto by1k = ctx.alloc_buffer(size_t(1024) * c.M * 2, true, true);

      k.dense_linear(ctx, by1k, 0, bx1k, 0, w, sx1k, sy1k, 1024, true);
      ctx.sync();

      // Spot-check tokens spanning both T=512 chunks against FP64 reference
      const int chk_toks[6] = {0, 255, 511, 512, 767, 1023};
      std::vector<double> got_s(size_t(6) * c.M), ref_s(size_t(6) * c.M);
      const uint16_t* py1k = static_cast<const uint16_t*>(by1k.host_ptr());
      for (int ti = 0; ti < 6; ++ti) {
        const int tk = chk_toks[ti];
        auto r1 = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                      x1k_h.data() + size_t(tk) * c.N,
                                      1, c.M, c.N, c.k4, cbscale);
        for (int m = 0; m < c.M; ++m) {
          got_s[size_t(ti) * c.M + m] = double(bf16_to_f32(py1k[size_t(tk) * c.M + m]));
          ref_s[size_t(ti) * c.M + m] = r1[m];
        }
      }
      char label[96];
      std::snprintf(label, sizeof(label), "%s_T1024_fp64", c.tag);
      if (!check_gate(label, compare_f64(got_s, ref_s), 0.9999, 5e-3)) ++fails;

      const float ms1024 = bench_ms(ctx, [&] { k.dense_linear(ctx, by1k, 0, bx1k, 0, w, sx1k, sy1k, 1024, true); }, 1, 3);
      const double w_mb = double(qw.size() * 4) / (1024.0 * 1024.0);
      std::printf("[PERF] %-22s (%.1f MiB): T=1024 %.3f ms\n", c.tag, w_mb, ms1024);
    }
  }

  // 2) woa_8group (T=1 Split-K, T=512 WMMA)
  std::printf("\n--- woa_8group (8 x [1024, 4096]) ---\n");
  {
    constexpr int M_g = 1024, N_g = 4096, k4 = 16;
    dsv41::HtrW11Linear w8[8];
    std::vector<int32_t> qw[8]; std::vector<uint16_t> sc[8];
    std::vector<uint8_t> su[8], sv[8];
    for (int g = 0; g < 8; ++g) {
      load_linear(st_dense, "layers.0.attn.wo_a.g" + std::to_string(g),
                  M_g, N_g, k4, qw[g], sc[g], su[g], sv[g]);
      w8[g] = upload_linear(ctx, qw[g], sc[g], su[g], sv[g], M_g, N_g, k4);
    }
    auto bx_oa = ctx.alloc_buffer(size_t(512) * 8 * N_g * 2, true, true);
    auto by_oa = ctx.alloc_buffer(size_t(512) * 8 * M_g * 2, true, true);
    std::vector<uint16_t> x_oa(size_t(512) * 8 * N_g);
    fill_rand_bf16(x_oa, 5555, 0.25f);
    std::memcpy(bx_oa.host_ptr(), x_oa.data(), x_oa.size() * 2);

    k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, 1);
    ctx.sync();
    std::vector<double> got1(8 * M_g), ref1(8 * M_g);
    const uint16_t* py = static_cast<const uint16_t*>(by_oa.host_ptr());
    for (int g = 0; g < 8; ++g) {
      auto rg = linear_ref_rows_f64(qw[g].data(), sc[g].data(), su[g].data(), sv[g].data(),
                                    x_oa.data() + g * N_g, 1, M_g, N_g, k4, cbscale);
      for (int m = 0; m < M_g; ++m) {
        ref1[g * M_g + m] = rg[m];
        got1[g * M_g + m] = double(bf16_to_f32(py[g * M_g + m]));
      }
    }
    if (!check_gate("woa_8group_T1_sk", compare_f64(got1, ref1), 0.9999, 5e-3)) ++fails;

    k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, 16);
    ctx.sync();
    std::vector<double> got16(size_t(16) * 8 * M_g), ref16(size_t(16) * 8 * M_g);
    for (int g = 0; g < 8; ++g) {
      std::vector<uint16_t> xg(size_t(16) * N_g);
      for (int t = 0; t < 16; ++t)
        std::memcpy(xg.data() + size_t(t) * N_g, x_oa.data() + size_t(t) * 8 * N_g + g * N_g, N_g * 2);
      auto rg = linear_ref_rows_f64(qw[g].data(), sc[g].data(), su[g].data(), sv[g].data(),
                                    xg.data(), 16, M_g, N_g, k4, cbscale);
      for (int t = 0; t < 16; ++t) {
        for (int m = 0; m < M_g; ++m) {
          ref16[size_t(t) * 8 * M_g + g * M_g + m] = rg[size_t(t) * M_g + m];
          got16[size_t(t) * 8 * M_g + g * M_g + m] = double(bf16_to_f32(py[size_t(t) * 8 * M_g + g * M_g + m]));
        }
      }
    }
    if (!check_gate("woa_8group_T16_wmma", compare_f64(got16, ref16), 0.9999, 5e-3)) ++fails;
    auto by_oa_gemv = ctx.alloc_buffer(size_t(16) * 8 * M_g * 2, true, true);
    k_nowmma.woa_8group(ctx, by_oa_gemv, bx_oa, w8, sx, sy, 16);
    ctx.sync();
    std::vector<double> gemv16(size_t(16) * 8 * M_g);
    const uint16_t* pg = static_cast<const uint16_t*>(by_oa_gemv.host_ptr());
    for (size_t i = 0; i < gemv16.size(); ++i) gemv16[i] = double(bf16_to_f32(pg[i]));
    if (!check_gate("woa_8group_T16_wmma_vs_gemv", compare_f64(got16, gemv16), 0.9999, 5e-3)) ++fails;

    k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, 64);
    ctx.sync();
    std::vector<double> got64(size_t(64) * 8 * M_g), ref64(size_t(64) * 8 * M_g);
    for (int g = 0; g < 8; ++g) {
      std::vector<uint16_t> xg(size_t(64) * N_g);
      for (int t = 0; t < 64; ++t)
        std::memcpy(xg.data() + size_t(t) * N_g, x_oa.data() + size_t(t) * 8 * N_g + g * N_g, N_g * 2);
      auto rg = linear_ref_rows_f64(qw[g].data(), sc[g].data(), su[g].data(), sv[g].data(),
                                    xg.data(), 64, M_g, N_g, k4, cbscale);
      for (int t = 0; t < 64; ++t)
        for (int m = 0; m < M_g; ++m) {
          ref64[size_t(t) * 8 * M_g + g * M_g + m] = rg[size_t(t) * M_g + m];
          got64[size_t(t) * 8 * M_g + g * M_g + m] = double(bf16_to_f32(py[size_t(t) * 8 * M_g + g * M_g + m]));
        }
    }
    if (!check_gate("woa_8group_T64_qraw_wmma", compare_f64(got64, ref64), 0.9999, 5e-3)) ++fails;

    {
      auto bx_row = ctx.alloc_buffer(size_t(8) * N_g * 2, true, true);
      auto by_row = ctx.alloc_buffer(size_t(8) * M_g * 2, true, true);
      std::vector<double> oa_t1(size_t(8) * 8 * M_g);
      for (int t = 0; t < 8; ++t) {
        std::memcpy(bx_row.host_ptr(), x_oa.data() + size_t(t) * 8 * N_g, size_t(8) * N_g * 2);
        k.woa_8group(ctx, by_row, bx_row, w8, sx, sy, 1);
        ctx.sync();
        const uint16_t* pr = static_cast<const uint16_t*>(by_row.host_ptr());
        for (int i = 0; i < 8 * M_g; ++i) oa_t1[size_t(t) * 8 * M_g + i] = double(bf16_to_f32(pr[i]));
      }
      for (int tchk : {4, 6, 8}) {
        k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, tchk);
        ctx.sync();
        std::vector<double> got_t(size_t(tchk) * 8 * M_g);
        std::vector<double> ref_t(size_t(tchk) * 8 * M_g);
        std::vector<double> t1_sub(oa_t1.begin(), oa_t1.begin() + size_t(tchk) * 8 * M_g);
        for (size_t i = 0; i < got_t.size(); ++i) got_t[i] = double(bf16_to_f32(py[i]));
        for (int g = 0; g < 8; ++g) {
          std::vector<uint16_t> xg(size_t(tchk) * N_g);
          for (int t = 0; t < tchk; ++t)
            std::memcpy(xg.data() + size_t(t) * N_g, x_oa.data() + size_t(t) * 8 * N_g + g * N_g, N_g * 2);
          auto rg = linear_ref_rows_f64(qw[g].data(), sc[g].data(), su[g].data(), sv[g].data(),
                                        xg.data(), tchk, M_g, N_g, k4, cbscale);
          for (int t = 0; t < tchk; ++t)
            for (int m = 0; m < M_g; ++m)
              ref_t[size_t(t) * 8 * M_g + g * M_g + m] = rg[size_t(t) * M_g + m];
        }
        char label[64];
        std::snprintf(label, sizeof(label), "woa_8group_T%d_sk_mT_fp64", tchk);
        if (!check_gate(label, compare_f64(got_t, ref_t), 0.9999, 5e-3)) ++fails;
        std::snprintf(label, sizeof(label), "woa_8group_T%d_sk_mT_vs_T1", tchk);
        if (!check_gate(label, compare_f64(got_t, t1_sub), 0.99999, 5e-3)) ++fails;
      }
    }

    const float ms1 = bench_ms(ctx, [&] { k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, 1); });
    const float ms4 = bench_ms(ctx, [&] { k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, 4); });
    const float ms6 = bench_ms(ctx, [&] { k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, 6); });
    const float ms8 = bench_ms(ctx, [&] { k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, 8); });
    const float ms16 = bench_ms(ctx, [&] { k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, 16); });
    const float ms64 = bench_ms(ctx, [&] { k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, 64); });
    const float ms512 = bench_ms(ctx, [&] { k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, 512); }, 1, 3);
    std::printf("[PERF] woa_8group             : T=1 %.3f | T=4 %.3f | T=6 %.3f | T=8 %.3f | T=16 %.3f | T=64 %.3f | T=512 %.3f ms\n",
                ms1, ms4, ms6, ms8, ms16, ms64, ms512);

    // 2b) Batched grid_z=8 woa_8group_packed vs legacy woa_8group & FP64
    std::printf("[INFO] has_woa8_packed=%d\n", k.has_woa8_packed() ? 1 : 0);
    if (k.has_woa8_packed()) {
      dsv41::HtrW11Woa8Packed wp;
      wp.M_g = M_g; wp.N_g = N_g; wp.k4 = k4;
      wp.group_qw_bytes = qw[0].size() * 4u;
      wp.group_sc_bytes = sc[0].size() * 2u;
      wp.group_su_bytes = su[0].size();
      wp.group_sv_bytes = sv[0].size();
      wp.qweight = ctx.alloc_buffer(wp.group_qw_bytes * 8u, true, true);
      wp.scales  = ctx.alloc_buffer(wp.group_sc_bytes * 8u, true, true);
      wp.su      = ctx.alloc_buffer(wp.group_su_bytes * 8u, true, true);
      wp.sv      = ctx.alloc_buffer(wp.group_sv_bytes * 8u, true, true);
      for (int g = 0; g < 8; ++g) {
        std::memcpy(static_cast<uint8_t*>(wp.qweight.host_ptr()) + g * wp.group_qw_bytes, qw[g].data(), wp.group_qw_bytes);
        std::memcpy(static_cast<uint8_t*>(wp.scales.host_ptr())  + g * wp.group_sc_bytes, sc[g].data(), wp.group_sc_bytes);
        std::memcpy(static_cast<uint8_t*>(wp.su.host_ptr())      + g * wp.group_su_bytes, su[g].data(), wp.group_su_bytes);
        std::memcpy(static_cast<uint8_t*>(wp.sv.host_ptr())      + g * wp.group_sv_bytes, sv[g].data(), wp.group_sv_bytes);
      }
      auto sx8 = ctx.alloc_buffer(size_t(512) * 8 * N_g * 2, false, false);
      auto by_pk = ctx.alloc_buffer(size_t(512) * 8 * M_g * 2, true, true);
      const uint16_t* ppk = static_cast<const uint16_t*>(by_pk.host_ptr());
      for (int tchk : {1, 4, 6, 8, 64, 128, 512}) {
        k.woa_8group(ctx, by_oa, bx_oa, w8, sx, sy, tchk);
        k.woa_8group_packed(ctx, by_pk, bx_oa, wp, sx8, sy, tchk);
        ctx.sync();
        std::vector<double> got_pk(size_t(tchk) * 8 * M_g);
        std::vector<double> ref_lg(size_t(tchk) * 8 * M_g);
        for (size_t i = 0; i < got_pk.size(); ++i) {
          got_pk[i] = double(bf16_to_f32(ppk[i]));
          ref_lg[i] = double(bf16_to_f32(py[i]));
        }
        char label[64];
        std::snprintf(label, sizeof(label), "woa8_packed_vs_legacy_T%d", tchk);
        if (!check_gate(label, compare_f64(got_pk, ref_lg), 0.99999, 5e-3)) ++fails;
        if (tchk == 1) {
          if (!check_gate("woa8_packed_T1_fp64", compare_f64(got_pk, ref1), 0.9999, 5e-3)) ++fails;
        } else if (tchk == 64) {
          if (!check_gate("woa8_packed_T64_fp64", compare_f64(got_pk, ref64), 0.9999, 5e-3)) ++fails;
        }
      }
      const float p1 = bench_ms(ctx, [&] { k.woa_8group_packed(ctx, by_pk, bx_oa, wp, sx8, sy, 1); });
      const float p4 = bench_ms(ctx, [&] { k.woa_8group_packed(ctx, by_pk, bx_oa, wp, sx8, sy, 4); });
      const float p6 = bench_ms(ctx, [&] { k.woa_8group_packed(ctx, by_pk, bx_oa, wp, sx8, sy, 6); });
      const float p8 = bench_ms(ctx, [&] { k.woa_8group_packed(ctx, by_pk, bx_oa, wp, sx8, sy, 8); });
      const float p16 = bench_ms(ctx, [&] { k.woa_8group_packed(ctx, by_pk, bx_oa, wp, sx8, sy, 16); });
      const float p64 = bench_ms(ctx, [&] { k.woa_8group_packed(ctx, by_pk, bx_oa, wp, sx8, sy, 64); });
      const float p128 = bench_ms(ctx, [&] { k.woa_8group_packed(ctx, by_pk, bx_oa, wp, sx8, sy, 128); }, 2, 5);
      const float p512 = bench_ms(ctx, [&] { k.woa_8group_packed(ctx, by_pk, bx_oa, wp, sx8, sy, 512); }, 1, 3);
      std::printf("[PERF] woa_8group_packed      : T=1 %.3f | T=4 %.3f | T=6 %.3f | T=8 %.3f | T=16 %.3f | T=64 %.3f | T=128 %.3f | T=512 %.3f ms\n",
                  p1, p4, p6, p8, p16, p64, p128, p512);
      // T=1024 MALL-cap (default cap_tc=384 -> chunks 384+384+256) correctness vs FP64 & timing
      {
        auto bx_oa1k = ctx.alloc_buffer(size_t(1024) * 8 * N_g * 2, true, true);
        auto by_pk1k = ctx.alloc_buffer(size_t(1024) * 8 * M_g * 2, true, true);
        auto sx8_1k  = ctx.alloc_buffer(size_t(1024) * 8 * (N_g + 128) * 2, false, false);
        std::vector<uint16_t> x_oa1k(size_t(1024) * 8 * N_g);
        fill_rand_bf16(x_oa1k, 7777, 0.25f);
        std::memcpy(bx_oa1k.host_ptr(), x_oa1k.data(), x_oa1k.size() * 2);

        k.woa_8group_packed(ctx, by_pk1k, bx_oa1k, wp, sx8_1k, sy, 1024);
        ctx.sync();
        const int chk_toks[6] = {0, 383, 384, 767, 768, 1023};
        std::vector<double> got1k(size_t(6) * 8 * M_g), ref1k(size_t(6) * 8 * M_g);
        const uint16_t* ppk1k = static_cast<const uint16_t*>(by_pk1k.host_ptr());
        for (int ti = 0; ti < 6; ++ti) {
          const int tk = chk_toks[ti];
          for (int g = 0; g < 8; ++g) {
            auto rg = linear_ref_rows_f64(qw[g].data(), sc[g].data(), su[g].data(), sv[g].data(),
                                          x_oa1k.data() + size_t(tk) * 8 * N_g + g * N_g,
                                          1, M_g, N_g, k4, cbscale);
            for (int m = 0; m < M_g; ++m) {
              got1k[(size_t(ti) * 8 + g) * M_g + m] = double(bf16_to_f32(ppk1k[(size_t(tk) * 8 + g) * M_g + m]));
              ref1k[(size_t(ti) * 8 + g) * M_g + m] = rg[m];
            }
          }
        }
        if (!check_gate("woa8_packed_T1024_fp64", compare_f64(got1k, ref1k), 0.9999, 5e-3)) ++fails;
        const float p1024 = bench_ms(ctx, [&] { k.woa_8group_packed(ctx, by_pk1k, bx_oa1k, wp, sx8_1k, sy, 1024); }, 1, 3);
        std::printf("[PERF] woa_8group_packed      : T=1024 %.3f ms\n", p1024);
      }
      // Direct A/B: woa8_qraw_wmma_k16 (256t) vs woa8_qraw_wmma_t128_k16 (512t) at T=128 & T=512
      {
        auto mod_rht_w = ctx.load_hsaco("build/htr_w11_rht128.hsaco");
        auto mod_dn_w = ctx.load_hsaco("build/htr_w11_dense.hsaco");
        struct __attribute__((packed)) Woa8RhtC { int32_t N_g, x_str, out_str, out_g_str, su_g_str; };
        struct __attribute__((packed)) Woa8QrawC { int32_t T, M, N, x_row_str, out_str, qw_g_str, sc_g_str, sv_g_str; };
        const int x_rstr = N_g + 128;
        auto run_woa8_ab = [&](int T_tot, bool use_t128) {
          const int tc_max = 256;
          for (int t0 = 0; t0 < T_tot; t0 += tc_max) {
            const int tc = std::min(T_tot - t0, tc_max);
            hrx_buffer_ref_t rr[3] = {bx_oa.ref(size_t(t0) * 8 * N_g * 2), wp.su.ref(), sx8.ref(0)};
            Woa8RhtC rc{N_g, 8 * N_g, x_rstr, tc * x_rstr, int32_t(wp.group_su_bytes)};
            ctx.dispatch(mod_rht_w, "htr_w11_woa8_rht128_bf16_to_f16", uint32_t(((N_g / 128) + 7) / 8), uint32_t(tc), 8u, rr, 3, &rc, sizeof(rc), 256u, 1u, 1u);
            hrx_buffer_ref_t qr[5] = {wp.qweight.ref(), sx8.ref(0), wp.scales.ref(), wp.sv.ref(), by_pk.ref(size_t(t0) * 8 * M_g * 2)};
            Woa8QrawC qc{tc, M_g, N_g, x_rstr, 8 * M_g, int32_t(wp.group_qw_bytes), int32_t(wp.group_sc_bytes), int32_t(wp.group_sv_bytes)};
            if (use_t128) {
              ctx.dispatch(mod_dn_w, "htr_w11_woa8_qraw_wmma_t128_k16", uint32_t((tc + 127) / 128), uint32_t(M_g / 128), 8u, qr, 5, &qc, sizeof(qc), 512u, 1u, 1u);
            } else {
              ctx.dispatch(mod_dn_w, "htr_w11_woa8_qraw_wmma_k16", uint32_t((tc + 63) / 64), uint32_t(M_g / 128), 8u, qr, 5, &qc, sizeof(qc), 256u, 1u, 1u);
            }
          }
        };
        const float ab128_64 = bench_ms(ctx, [&] { run_woa8_ab(128, false); }, 2, 5);
        const float ab128_128 = bench_ms(ctx, [&] { run_woa8_ab(128, true); }, 2, 5);
        const float ab512_64 = bench_ms(ctx, [&] { run_woa8_ab(512, false); }, 1, 3);
        const float ab512_128 = bench_ms(ctx, [&] { run_woa8_ab(512, true); }, 1, 3);
        std::printf("[AB]   woa8_t128 (k16)        : T=128 t64 %.3f vs t128 %.3f ms | T=512 t64 %.3f vs t128 %.3f ms\n",
                    ab128_64, ab128_128, ab512_64, ab512_128);
        auto run_woa8_rht = [&](int T_tot) {
          const int tc_max = 256;
          for (int t0 = 0; t0 < T_tot; t0 += tc_max) {
            const int tc = std::min(T_tot - t0, tc_max);
            hrx_buffer_ref_t rr[3] = {bx_oa.ref(size_t(t0) * 8 * N_g * 2), wp.su.ref(), sx8.ref(0)};
            Woa8RhtC rc{N_g, 8 * N_g, x_rstr, tc * x_rstr, int32_t(wp.group_su_bytes)};
            ctx.dispatch(mod_rht_w, "htr_w11_woa8_rht128_bf16_to_f16", uint32_t(((N_g / 128) + 7) / 8), uint32_t(tc), 8u, rr, 3, &rc, sizeof(rc), 256u, 1u, 1u);
          }
        };
        const float rht128 = bench_ms(ctx, [&] { run_woa8_rht(128); }, 2, 5);
        const float rht512 = bench_ms(ctx, [&] { run_woa8_rht(512); }, 1, 3);
        std::printf("[PERF] woa8_rht128 (8w)       : T=128 %.3f ms | T=512 %.3f ms\n", rht128, rht512);
      }
    }
  }

  // 3) Routed MoE (real layer_00 10-rate pool with mixed M_e>=8 WMMA + M_e<8 pairs)
  std::printf("\n--- Routed MoE (T=1 decode, T=512 bucketed WMMA+pairs prefill) ---\n");
  {
    auto st_moe = htr::ShardedSafetensors::open(moe0_path);
    const auto* q13_e = st_moe.find("layers.0.ffn.experts.w13.qweight_pool");
    const auto* m13_e = st_moe.find("layers.0.ffn.experts.w13.meta");
    const auto* sc13_e = st_moe.find("layers.0.ffn.experts.w13.scales");
    const auto* su13_e = st_moe.find("layers.0.ffn.experts.w13.su");
    const auto* sv13_e = st_moe.find("layers.0.ffn.experts.w13.sv");
    const auto* q2_e = st_moe.find("layers.0.ffn.experts.w2.qweight_pool");
    const auto* m2_e = st_moe.find("layers.0.ffn.experts.w2.meta");
    const auto* sc2_e = st_moe.find("layers.0.ffn.experts.w2.scales");
    const auto* su2_e = st_moe.find("layers.0.ffn.experts.w2.su");
    const auto* sv2_e = st_moe.find("layers.0.ffn.experts.w2.sv");

    constexpr int E = 32, M13 = 4608, N13 = 5120, M2 = 5120, N2 = 2304, top_k = 6;
    std::vector<uint64_t> meta13_src(384 * 2), meta2_src(384 * 2);
    pread_slice(moe0_path, m13_e->file_offset, meta13_src.data(), meta13_src.size() * 8);
    pread_slice(moe0_path, m2_e->file_offset, meta2_src.data(), meta2_src.size() * 8);
    std::vector<uint8_t> su13_h(N13 / 8);
    pread_slice(moe0_path, su13_e->file_offset, su13_h.data(), su13_h.size());

    std::vector<int32_t> pool13, pool2;
    std::vector<uint64_t> meta13(E * 2), meta2(E * 2);
    std::vector<uint16_t> sc13_all(size_t(E) * M13), sc2_all(size_t(E) * M2);
    std::vector<uint8_t> su2_all(size_t(E) * (N2 / 8));
    std::vector<uint8_t> sv13_all(size_t(E) * (M13 / 8)), sv2_all(size_t(E) * (M2 / 8));

    for (int e = 0; e < E; ++e) {
      int k4_13 = int(meta13_src[e * 2 + 1] & 0xFFu);
      int k4_2 = int(meta2_src[e * 2 + 1] & 0xFFu);
      size_t nw13 = size_t(M13 / 16) * (N13 / 16) * (2 * k4_13);
      size_t nw2 = size_t(M2 / 16) * (N2 / 16) * (2 * k4_2);
      uint64_t off13 = pool13.size(), off2 = pool2.size();
      pool13.resize(off13 + nw13);
      pool2.resize(off2 + nw2);
      meta13[e * 2 + 0] = off13; meta13[e * 2 + 1] = uint64_t(k4_13) | (1ull << 16);
      meta2[e * 2 + 0] = off2; meta2[e * 2 + 1] = uint64_t(k4_2);
      uint64_t ro13 = meta13_src[e * 2 + 0], ro2 = meta2_src[e * 2 + 0];
      pread_slice(moe0_path, q13_e->file_offset + ro13 * 4, pool13.data() + off13, nw13 * 4);
      pread_slice(moe0_path, sc13_e->file_offset + size_t(e) * M13 * 2, sc13_all.data() + size_t(e) * M13, M13 * 2);
      pread_slice(moe0_path, sv13_e->file_offset + size_t(e) * (M13 / 8), sv13_all.data() + size_t(e) * (M13 / 8), M13 / 8);
      pread_slice(moe0_path, q2_e->file_offset + ro2 * 4, pool2.data() + off2, nw2 * 4);
      pread_slice(moe0_path, sc2_e->file_offset + size_t(e) * M2 * 2, sc2_all.data() + size_t(e) * M2, M2 * 2);
      pread_slice(moe0_path, su2_e->file_offset + size_t(e) * (N2 / 8), su2_all.data() + size_t(e) * (N2 / 8), N2 / 8);
      pread_slice(moe0_path, sv2_e->file_offset + size_t(e) * (M2 / 8), sv2_all.data() + size_t(e) * (M2 / 8), M2 / 8);
    }

    dsv41::HtrW11MoeLayer layer;
    layer.w13.E = E; layer.w13.M = M13; layer.w13.N = N13; layer.w13.shared_layer_su = true;
    layer.w13.qweight_pool = ctx.alloc_buffer(pool13.size() * 4, true, true);
    layer.w13.meta = ctx.alloc_buffer(meta13.size() * 8, true, true);
    layer.w13.scales = ctx.alloc_buffer(sc13_all.size() * 2, true, true);
    layer.w13.su = ctx.alloc_buffer(su13_h.size(), true, true);
    layer.w13.sv = ctx.alloc_buffer(sv13_all.size(), true, true);
    std::memcpy(layer.w13.qweight_pool.host_ptr(), pool13.data(), pool13.size() * 4);
    std::memcpy(layer.w13.meta.host_ptr(), meta13.data(), meta13.size() * 8);
    std::memcpy(layer.w13.scales.host_ptr(), sc13_all.data(), sc13_all.size() * 2);
    std::memcpy(layer.w13.su.host_ptr(), su13_h.data(), su13_h.size());
    std::memcpy(layer.w13.sv.host_ptr(), sv13_all.data(), sv13_all.size());

    layer.w2.E = E; layer.w2.M = M2; layer.w2.N = N2; layer.w2.shared_layer_su = false;
    layer.w2.qweight_pool = ctx.alloc_buffer(pool2.size() * 4, true, true);
    layer.w2.meta = ctx.alloc_buffer(meta2.size() * 8, true, true);
    layer.w2.scales = ctx.alloc_buffer(sc2_all.size() * 2, true, true);
    layer.w2.su = ctx.alloc_buffer(su2_all.size(), true, true);
    layer.w2.sv = ctx.alloc_buffer(sv2_all.size(), true, true);
    std::memcpy(layer.w2.qweight_pool.host_ptr(), pool2.data(), pool2.size() * 4);
    std::memcpy(layer.w2.meta.host_ptr(), meta2.data(), meta2.size() * 8);
    std::memcpy(layer.w2.scales.host_ptr(), sc2_all.data(), sc2_all.size() * 2);
    std::memcpy(layer.w2.su.host_ptr(), su2_all.data(), su2_all.size());
    std::memcpy(layer.w2.sv.host_ptr(), sv2_all.data(), sv2_all.size());

    constexpr int Tmax = 1040;
    auto bx_1024 = ctx.alloc_buffer(size_t(Tmax) * N13 * 2, true, true);
    {
      std::vector<uint16_t> x_tail(size_t(Tmax - 512) * N13);
      fill_rand_bf16(x_tail, 4243, 0.25f);
      uint16_t* px1024 = static_cast<uint16_t*>(bx_1024.host_ptr());
      std::memcpy(px1024, x_all_h.data(), size_t(512) * N13 * 2);
      std::memcpy(px1024 + size_t(512) * N13, x_tail.data(), x_tail.size() * 2);
    }
    auto by_acc = ctx.alloc_buffer(size_t(Tmax) * M2 * 4, true, true);
    auto by_ref = ctx.alloc_buffer(size_t(512) * M2 * 4, true, true);
    auto bids = ctx.alloc_buffer(size_t(Tmax) * top_k * 4, true, true);
    auto bwts = ctx.alloc_buffer(size_t(Tmax) * top_k * 4, true, true);
    auto mxrot = ctx.alloc_buffer(size_t(Tmax) * N13 * 2, false, false);
    auto mmid = ctx.alloc_buffer(size_t(Tmax) * top_k * M13 * 4, false, false);
    auto mh = ctx.alloc_buffer(size_t(Tmax) * top_k * N2 * 2, false, false);
    auto mout = ctx.alloc_buffer(size_t(Tmax) * top_k * M2 * 4, false, false);

    // Skewed routing so some experts hit WMMA (M_e>=8) and some hit pairs (M_e<8)
    int32_t* p_ids = static_cast<int32_t*>(bids.host_ptr());
    float* p_wts = static_cast<float*>(bwts.host_ptr());
    for (int t = 0; t < Tmax; ++t) {
      float sum = 0.0f;
      for (int s = 0; s < top_k; ++s) {
        int eid = (s < 3) ? ((t + s) % 6) : (6 + ((t * 5 + s) % (E - 6)));
        p_ids[t * top_k + s] = eid;
        p_wts[t * top_k + s] = 0.1f + 0.05f * float((t + s) % 4);
        sum += p_wts[t * top_k + s];
      }
      for (int s = 0; s < top_k; ++s) p_wts[t * top_k + s] /= sum;
    }

    std::printf("[INFO] has_moe_dedup=%d has_fused_wmma=%d has_moe_gemv_sk=%d\n",
                k.has_moe_dedup() ? 1 : 0, k.has_fused_wmma() ? 1 : 0, k.has_moe_gemv_sk() ? 1 : 0);

    // Independent FP64 gate for T=1 moe_routed_decode (moe_gemv_sk + moe_sk_finalize)
    {
      auto bx1 = ctx.alloc_buffer(size_t(N13) * 2, true, true);
      auto bids1 = ctx.alloc_buffer(size_t(top_k) * 4, true, true);
      auto bwts1 = ctx.alloc_buffer(size_t(top_k) * 4, true, true);
      auto by1 = ctx.alloc_buffer(size_t(M2) * 4, true, true);
      std::memcpy(bx1.host_ptr(), x_all_h.data(), size_t(N13) * 2);
      std::memcpy(bids1.host_ptr(), p_ids, size_t(top_k) * 4);
      std::memcpy(bwts1.host_ptr(), p_wts, size_t(top_k) * 4);
      std::memset(by1.host_ptr(), 0, size_t(M2) * 4);
      k.moe_routed_decode(ctx, by1, bx1, layer, bids1, bwts1, mxrot, mmid, mh, mout, 1, top_k, 10.0f, 1.5f);
      ctx.sync();
      std::vector<double> got_m1(M2), ref_m1(M2, 0.0);
      const float* p1 = static_cast<const float*>(by1.host_ptr());
      for (int m = 0; m < M2; ++m) got_m1[m] = double(p1[m]);
      for (int s = 0; s < top_k; ++s) {
        const int e = p_ids[s];
        const double w = double(p_wts[s]) * 1.5;
        const int k4_13 = int(meta13[e * 2 + 1] & 0xFFu);
        const int k4_2  = int(meta2[e * 2 + 1] & 0xFFu);
        const uint64_t o13 = meta13[e * 2 + 0];
        const uint64_t o2  = meta2[e * 2 + 0];
        auto y13 = linear_ref_rows_f64(pool13.data() + o13, sc13_all.data() + size_t(e) * M13,
                                       su13_h.data(), sv13_all.data() + size_t(e) * (M13 / 8),
                                       x_all_h.data(), 1, M13, N13, k4_13, cbscale);
        std::vector<uint16_t> h_bf16(N2);
        for (int j = 0; j < N2; ++j) {
          double g = std::min(y13[j], 10.0);
          double u = std::clamp(y13[N2 + j], -10.0, 10.0);
          double sig = 1.0 / (1.0 + std::exp(-g));
          h_bf16[j] = f32_to_bf16(float((g * sig) * u));
        }
        auto y2 = linear_ref_rows_f64(pool2.data() + o2, sc2_all.data() + size_t(e) * M2,
                                      su2_all.data() + size_t(e) * (N2 / 8), sv2_all.data() + size_t(e) * (M2 / 8),
                                      h_bf16.data(), 1, M2, N2, k4_2, cbscale);
        for (int m = 0; m < M2; ++m) ref_m1[m] += w * y2[m];
      }
      if (!check_gate("moe_gemv_sk_T1_fp64", compare_f64(got_m1, ref_m1), 0.99999, 5e-3)) ++fails;
    }

    // Reference: exact T=1 decode per token for t in 0..63 (used to gate T=6, 16, 64, 512)
    std::vector<double> ref_t1_64(size_t(64) * M2, 0.0);
    {
      auto bx1 = ctx.alloc_buffer(size_t(N13) * 2, true, true);
      auto bids1 = ctx.alloc_buffer(size_t(top_k) * 4, true, true);
      auto bwts1 = ctx.alloc_buffer(size_t(top_k) * 4, true, true);
      auto by1 = ctx.alloc_buffer(size_t(M2) * 4, true, true);
      for (int t = 0; t < 64; ++t) {
        std::memcpy(bx1.host_ptr(), x_all_h.data() + size_t(t) * N13, size_t(N13) * 2);
        std::memcpy(bids1.host_ptr(), p_ids + size_t(t) * top_k, size_t(top_k) * 4);
        std::memcpy(bwts1.host_ptr(), p_wts + size_t(t) * top_k, size_t(top_k) * 4);
        std::memset(by1.host_ptr(), 0, size_t(M2) * 4);
        k.moe_routed_decode(ctx, by1, bx1, layer, bids1, bwts1, mxrot, mmid, mh, mout, 1, top_k);
        ctx.sync();
        const float* p1 = static_cast<const float*>(by1.host_ptr());
        for (int m = 0; m < M2; ++m) ref_t1_64[size_t(t) * M2 + m] = double(p1[m]);
      }
    }

    for (int tchk : {6, 16, 24, 32, 64, 512, 1024, 1040}) {
      std::memset(by_acc.host_ptr(), 0, size_t(tchk) * M2 * 4);
      const bool use_prefill_wmma = (tchk >= 32);
      if (!use_prefill_wmma) {
        k.moe_routed_decode(ctx, by_acc, bx_1024, layer, bids, bwts, mxrot, mmid, mh, mout, tchk, top_k);
      } else {
        k.moe_routed_prefill(ctx, by_acc, bx_1024, layer, bids, bwts, mxrot, mmid, mh, mout, tchk, top_k);
      }
      ctx.sync();
      const int ncmp = std::min(tchk, 64);
      std::vector<double> got(size_t(ncmp) * M2);
      std::vector<double> ref(ref_t1_64.begin(), ref_t1_64.begin() + size_t(ncmp) * M2);
      const float* pa = static_cast<const float*>(by_acc.host_ptr());
      for (size_t i = 0; i < got.size(); ++i) got[i] = double(pa[i]);
      char lbl[64];
      std::snprintf(lbl, sizeof(lbl), "%s_vs_T1_T%d",
                    use_prefill_wmma ? "moe_qraw_wmma" : "moe_dedup", tchk);
      if (!check_gate(lbl, compare_f64(got, ref), 0.99999, use_prefill_wmma ? 5e-3 : 1e-3)) ++fails;
      if (tchk == 24) {
        std::memset(by_acc.host_ptr(), 0, size_t(tchk) * M2 * 4);
        k.moe_routed_prefill(ctx, by_acc, bx_1024, layer, bids, bwts, mxrot, mmid, mh, mout, tchk, top_k);
        ctx.sync();
        std::vector<double> got_w(size_t(tchk) * M2);
        const float* pw = static_cast<const float*>(by_acc.host_ptr());
        for (size_t i = 0; i < got_w.size(); ++i) got_w[i] = double(pw[i]);
        if (!check_gate("moe_qraw_wmma_vs_T1_T24", compare_f64(got_w, ref), 0.99999, 5e-3)) ++fails;
      }
      if (tchk == 1040) {
        auto bx1 = ctx.alloc_buffer(size_t(N13) * 2, true, true);
        auto bids1 = ctx.alloc_buffer(size_t(top_k) * 4, true, true);
        auto bwts1 = ctx.alloc_buffer(size_t(top_k) * 4, true, true);
        auto by1 = ctx.alloc_buffer(size_t(M2) * 4, true, true);
        const uint16_t* px1040 = static_cast<const uint16_t*>(bx_1024.host_ptr());
        std::vector<double> got_tail(size_t(16) * M2), ref_tail(size_t(16) * M2);
        for (int ti = 0; ti < 16; ++ti) {
          const int t = 1024 + ti;
          std::memcpy(bx1.host_ptr(), px1040 + size_t(t) * N13, size_t(N13) * 2);
          std::memcpy(bids1.host_ptr(), p_ids + size_t(t) * top_k, size_t(top_k) * 4);
          std::memcpy(bwts1.host_ptr(), p_wts + size_t(t) * top_k, size_t(top_k) * 4);
          std::memset(by1.host_ptr(), 0, size_t(M2) * 4);
          k.moe_routed_decode(ctx, by1, bx1, layer, bids1, bwts1, mxrot, mmid, mh, mout, 1, top_k);
          ctx.sync();
          const float* p1 = static_cast<const float*>(by1.host_ptr());
          for (int m = 0; m < M2; ++m) {
            got_tail[size_t(ti) * M2 + m] = double(pa[size_t(t) * M2 + m]);
            ref_tail[size_t(ti) * M2 + m] = double(p1[m]);
          }
        }
        if (!check_gate("moe_qraw_wmma_vs_T1_T1040_tail", compare_f64(got_tail, ref_tail), 0.99999, 5e-3)) ++fails;
      }
    }

    const float ms1 = bench_ms(ctx, [&] {
      k.moe_routed_decode(ctx, by_acc, bx_all, layer, bids, bwts, mxrot, mmid, mh, mout, 1, top_k);
    });
    const float ms6 = bench_ms(ctx, [&] {
      k.moe_routed_decode(ctx, by_acc, bx_all, layer, bids, bwts, mxrot, mmid, mh, mout, 6, top_k);
    });
    const float ms16 = bench_ms(ctx, [&] {
      k.moe_routed_decode(ctx, by_acc, bx_all, layer, bids, bwts, mxrot, mmid, mh, mout, 16, top_k);
    });
    const float ms24_d = bench_ms(ctx, [&] {
      k.moe_routed_decode(ctx, by_acc, bx_all, layer, bids, bwts, mxrot, mmid, mh, mout, 24, top_k);
    });
    const float ms24_w = bench_ms(ctx, [&] {
      k.moe_routed_prefill(ctx, by_acc, bx_all, layer, bids, bwts, mxrot, mmid, mh, mout, 24, top_k);
    });
    const float ms64_d = bench_ms(ctx, [&] {
      k.moe_routed_decode(ctx, by_acc, bx_all, layer, bids, bwts, mxrot, mmid, mh, mout, 64, top_k);
    });
    const float ms32_d = bench_ms(ctx, [&] {
      k.moe_routed_decode(ctx, by_acc, bx_all, layer, bids, bwts, mxrot, mmid, mh, mout, 32, top_k);
    });
    const float ms32_w = bench_ms(ctx, [&] {
      k.moe_routed_prefill(ctx, by_acc, bx_all, layer, bids, bwts, mxrot, mmid, mh, mout, 32, top_k);
    });
    const float ms64_w = bench_ms(ctx, [&] {
      k.moe_routed_prefill(ctx, by_acc, bx_all, layer, bids, bwts, mxrot, mmid, mh, mout, 64, top_k);
    });
    const float ms512 = bench_ms(ctx, [&] {
      k.moe_routed_prefill(ctx, by_acc, bx_1024, layer, bids, bwts, mxrot, mmid, mh, mout, 512, top_k);
    }, 1, 3);
    const float ms1024 = bench_ms(ctx, [&] {
      k.moe_routed_prefill(ctx, by_acc, bx_1024, layer, bids, bwts, mxrot, mmid, mh, mout, 1024, top_k);
    }, 1, 2);
    const float ms1040 = bench_ms(ctx, [&] {
      k.moe_routed_prefill(ctx, by_acc, bx_1024, layer, bids, bwts, mxrot, mmid, mh, mout, 1040, top_k);
    }, 1, 2);
    std::printf("[PERF] moe_routed (32E pool)  : T=1 %.3f | T=6 %.3f | T=16 %.3f | T=24d %.3f | T=24w %.3f | T=32d %.3f | T=32w %.3f | T=64d %.3f | T=64w %.3f | T=512w %.3f | T=1024w %.3f | T=1040w %.3f ms\n",
                ms1, ms6, ms16, ms24_d, ms24_w, ms32_d, ms32_w, ms64_d, ms64_w, ms512, ms1024, ms1040);

    // Component breakdown for T=512 MoE (rht, plan, w13, swiglu, w2, combine) + T=6 SK=1 vs SK=2
    {
      auto mod_moe_d = ctx.load_hsaco("build/htr_w11_moe.hsaco");
      auto mod_rht_d = ctx.load_hsaco("build/htr_w11_rht128.hsaco");
      auto b_ge = ctx.alloc_buffer(131072u * 4u, false, false);
      auto b_go = ctx.alloc_buffer(131072u * 4u, false, false);
      auto b_gc = ctx.alloc_buffer(131072u * 4u, false, false);
      auto b_sl = ctx.alloc_buffer(131072u * 4u, false, false);
      auto b_tk = ctx.alloc_buffer(131072u * 4u, false, false);
      auto b_ng = ctx.alloc_buffer((16u + 131072u) * 4u, false, false);
      auto b_skp = ctx.alloc_buffer(8u * 1024u * 1024u, false, false);

      struct __attribute__((packed)) PConsts { int32_t T, top_k, E, csh; };
      struct __attribute__((packed)) DConsts { int32_t M, N, xps; };
      struct __attribute__((packed)) DSkConsts { int32_t M, N, SK, pps, xps; };
      struct __attribute__((packed)) SkFConsts { int32_t M, SK; };
      struct __attribute__((packed)) SwConsts { int32_t N2, top_k; uint32_t lim; };
      struct __attribute__((packed)) CbConsts { int32_t M, top_k; uint32_t rs; };
      struct __attribute__((packed)) RhtC { int32_t x_stride, out_stride; };

      const int T5 = 512;
      const uint32_t total_p5 = uint32_t(T5 * top_k);
      const uint32_t max_g5 = std::min(total_p5, uint32_t((size_t(31) * layer.w13.E + total_p5 + 31u) / 32u));
      const uint32_t lim_b = std::bit_cast<uint32_t>(10.0f);
      const uint32_t rs_b = std::bit_cast<uint32_t>(1.5f);

      hrx_buffer_ref_t prefs5[7] = {bids.ref(), b_ge.ref(), b_go.ref(), b_gc.ref(), b_sl.ref(), b_tk.ref(), b_ng.ref()};
      PConsts pc5{T5, top_k, layer.w13.E, 5};
      ctx.dispatch(mod_moe_d, "htr_w11_moe_plan_gpu", 1u, 1u, 1u, prefs5, 7, &pc5, sizeof(pc5), 512u, 1u, 1u);
      ctx.sync();

      const float ms_rht = bench_ms(ctx, [&] {
        hrx_buffer_ref_t r[3] = {bx_all.ref(), layer.w13.su.ref(), mxrot.ref()};
        RhtC rc{N13, N13};
        ctx.dispatch(mod_rht_d, "htr_w11_rht128_bf16_to_f16", uint32_t(((N13 / 128) + 7) / 8), uint32_t(T5), 1u, r, 3, &rc, sizeof(rc), 256u, 1u, 1u);
      }, 2, 5);
      const float ms_plan = bench_ms(ctx, [&] {
        ctx.dispatch(mod_moe_d, "htr_w11_moe_plan_gpu", 1u, 1u, 1u, prefs5, 7, &pc5, sizeof(pc5), 512u, 1u, 1u);
      }, 2, 5);
      const float ms_w13 = bench_ms(ctx, [&] {
        hrx_buffer_ref_t r[12] = {layer.w13.qweight_pool.ref(), layer.w13.meta.ref(), mxrot.ref(),
                                  b_ge.ref(), b_go.ref(), b_gc.ref(), b_sl.ref(), b_tk.ref(), b_ng.ref(),
                                  layer.w13.scales.ref(), layer.w13.sv.ref(), mmid.ref()};
        DConsts dc{M13, N13, 0};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_qraw_wmma_kswitch", uint32_t(M13 / 128), max_g5, 1u, r, 12, &dc, sizeof(dc), 256u, 1u, 1u);
      }, 1, 3);
      const float ms_sw = bench_ms(ctx, [&] {
        hrx_buffer_ref_t r[4] = {mmid.ref(), bids.ref(), layer.w2.su.ref(), mh.ref()};
        SwConsts sc{N2, top_k, lim_b};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_swiglu_rht128_f16", uint32_t(((N2 / 128) + 7) / 8), uint32_t(top_k), uint32_t(T5), r, 4, &sc, sizeof(sc), 256u, 1u, 1u);
      }, 2, 5);
      const float ms_w2 = bench_ms(ctx, [&] {
        hrx_buffer_ref_t r[12] = {layer.w2.qweight_pool.ref(), layer.w2.meta.ref(), mh.ref(),
                                  b_ge.ref(), b_go.ref(), b_gc.ref(), b_sl.ref(), b_tk.ref(), b_ng.ref(),
                                  layer.w2.scales.ref(), layer.w2.sv.ref(), mout.ref()};
        DConsts dc{M2, N2, 1};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_qraw_wmma_kswitch", uint32_t(M2 / 128), max_g5, 1u, r, 12, &dc, sizeof(dc), 256u, 1u, 1u);
      }, 1, 3);
      const float ms_cb = bench_ms(ctx, [&] {
        hrx_buffer_ref_t r[3] = {mout.ref(), bwts.ref(), by_acc.ref()};
        CbConsts cc{M2, top_k, rs_b};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_combine_acc_f32", uint32_t(M2 / 256), uint32_t(T5), 1u, r, 3, &cc, sizeof(cc), 256u, 1u, 1u);
      }, 2, 5);
      std::printf("[COMP] moe_T512 (32E pool)    : rht %.3f | plan %.3f | w13 %.3f | swiglu %.3f | w2 %.3f | combine %.3f | sum %.3f ms\n",
                  ms_rht, ms_plan, ms_w13, ms_sw, ms_w2, ms_cb,
                  ms_rht + ms_plan + ms_w13 + ms_sw + ms_w2 + ms_cb);
      const uint32_t max_g5_64 = std::min(total_p5, uint32_t((size_t(63) * layer.w13.E + total_p5 + 63u) / 64u));
      PConsts pc5_64{T5, top_k, layer.w13.E, 6};
      ctx.dispatch(mod_moe_d, "htr_w11_moe_plan_gpu", 1u, 1u, 1u, prefs5, 7, &pc5_64, sizeof(pc5_64), 512u, 1u, 1u);
      ctx.sync();
      const float ms_plan64 = bench_ms(ctx, [&] {
        ctx.dispatch(mod_moe_d, "htr_w11_moe_plan_gpu", 1u, 1u, 1u, prefs5, 7, &pc5_64, sizeof(pc5_64), 512u, 1u, 1u);
      }, 2, 5);
      const float ms_w13_64 = bench_ms(ctx, [&] {
        hrx_buffer_ref_t r[12] = {layer.w13.qweight_pool.ref(), layer.w13.meta.ref(), mxrot.ref(),
                                  b_ge.ref(), b_go.ref(), b_gc.ref(), b_sl.ref(), b_tk.ref(), b_ng.ref(),
                                  layer.w13.scales.ref(), layer.w13.sv.ref(), mmid.ref()};
        DConsts dc{M13, N13, 0};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_qraw_wmma_c64_kswitch", uint32_t(M13 / 128), max_g5_64, 1u, r, 12, &dc, sizeof(dc), 256u, 1u, 1u);
      }, 1, 3);
      const float ms_w2_64 = bench_ms(ctx, [&] {
        hrx_buffer_ref_t r[12] = {layer.w2.qweight_pool.ref(), layer.w2.meta.ref(), mh.ref(),
                                  b_ge.ref(), b_go.ref(), b_gc.ref(), b_sl.ref(), b_tk.ref(), b_ng.ref(),
                                  layer.w2.scales.ref(), layer.w2.sv.ref(), mout.ref()};
        DConsts dc{M2, N2, 1};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_qraw_wmma_c64_kswitch", uint32_t(M2 / 128), max_g5_64, 1u, r, 12, &dc, sizeof(dc), 256u, 1u, 1u);
      }, 1, 3);
      std::printf("[AB]   moe_T512 C32 vs C64    : C32(plan %.3f w13 %.3f w2 %.3f tot %.3f) vs C64(plan %.3f w13 %.3f w2 %.3f tot %.3f) ms\n",
                  ms_plan, ms_w13, ms_w2, ms_plan + ms_w13 + ms_w2,
                  ms_plan64, ms_w13_64, ms_w2_64, ms_plan64 + ms_w13_64 + ms_w2_64);

      // T=6 dedup SK=1 vs SK=2 A/B
      const int T6 = 6;
      const uint32_t ns6 = uint32_t(T6 * top_k);
      const uint32_t mg6 = std::min(ns6, uint32_t((size_t(7) * layer.w13.E + ns6 + 7u) / 8u));
      PConsts pc6{T6, top_k, layer.w13.E, 3};
      ctx.dispatch(mod_moe_d, "htr_w11_moe_plan_gpu", 1u, 1u, 1u, prefs5, 7, &pc6, sizeof(pc6), 512u, 1u, 1u);
      ctx.sync();
      const float ms6_sk1 = bench_ms(ctx, [&] {
        ctx.dispatch(mod_moe_d, "htr_w11_moe_plan_gpu", 1u, 1u, 1u, prefs5, 7, &pc6, sizeof(pc6), 512u, 1u, 1u);
        hrx_buffer_ref_t r13[12] = {layer.w13.qweight_pool.ref(), layer.w13.meta.ref(), mxrot.ref(),
                                    b_ge.ref(), b_go.ref(), b_gc.ref(), b_sl.ref(), b_tk.ref(), b_ng.ref(),
                                    layer.w13.scales.ref(), layer.w13.sv.ref(), mmid.ref()};
        DConsts dc13{M13, N13, 0};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_dedup_kswitch", uint32_t(M13 / 128), mg6, 1u, r13, 12, &dc13, sizeof(dc13), 256u, 1u, 1u);
        hrx_buffer_ref_t rs[4] = {mmid.ref(), bids.ref(), layer.w2.su.ref(), mh.ref()};
        SwConsts sc{N2, top_k, lim_b};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_swiglu_rht128_f16", uint32_t(((N2 / 128) + 7) / 8), uint32_t(top_k), uint32_t(T6), rs, 4, &sc, sizeof(sc), 256u, 1u, 1u);
        hrx_buffer_ref_t r2[12] = {layer.w2.qweight_pool.ref(), layer.w2.meta.ref(), mh.ref(),
                                   b_ge.ref(), b_go.ref(), b_gc.ref(), b_sl.ref(), b_tk.ref(), b_ng.ref(),
                                   layer.w2.scales.ref(), layer.w2.sv.ref(), mout.ref()};
        DConsts dc2{M2, N2, 1};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_dedup_kswitch", uint32_t(M2 / 128), mg6, 1u, r2, 12, &dc2, sizeof(dc2), 256u, 1u, 1u);
        hrx_buffer_ref_t rc[3] = {mout.ref(), bwts.ref(), by_acc.ref()};
        CbConsts cc{M2, top_k, rs_b};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_combine_acc_f32", uint32_t(M2 / 256), uint32_t(T6), 1u, rc, 3, &cc, sizeof(cc), 256u, 1u, 1u);
      }, 2, 5);
      const float ms6_sk2 = bench_ms(ctx, [&] {
        ctx.dispatch(mod_moe_d, "htr_w11_moe_plan_gpu", 1u, 1u, 1u, prefs5, 7, &pc6, sizeof(pc6), 512u, 1u, 1u);
        const int p13 = ((N13 / 32) + 1) / 2;
        const int p2 = ((N2 / 32) + 1) / 2;
        hrx_buffer_ref_t r13[10] = {layer.w13.qweight_pool.ref(), layer.w13.meta.ref(), mxrot.ref(),
                                    b_ge.ref(), b_go.ref(), b_gc.ref(), b_sl.ref(), b_tk.ref(), b_ng.ref(),
                                    b_skp.ref()};
        DSkConsts dc13{M13, N13, 2, p13, 0};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_dedup_sk_kswitch", uint32_t(M13 / 128), mg6, 2u, r13, 10, &dc13, sizeof(dc13), 256u, 1u, 1u);
        hrx_buffer_ref_t f13[5] = {b_skp.ref(), bids.ref(), layer.w13.scales.ref(), layer.w13.sv.ref(), mmid.ref()};
        SkFConsts fc13{M13, 2};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_sk_finalize", uint32_t(M13 / 128), ns6, 1u, f13, 5, &fc13, sizeof(fc13), 32u, 1u, 1u);
        hrx_buffer_ref_t rs[4] = {mmid.ref(), bids.ref(), layer.w2.su.ref(), mh.ref()};
        SwConsts sc{N2, top_k, lim_b};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_swiglu_rht128_f16", uint32_t(((N2 / 128) + 7) / 8), uint32_t(top_k), uint32_t(T6), rs, 4, &sc, sizeof(sc), 256u, 1u, 1u);
        hrx_buffer_ref_t r2[10] = {layer.w2.qweight_pool.ref(), layer.w2.meta.ref(), mh.ref(),
                                   b_ge.ref(), b_go.ref(), b_gc.ref(), b_sl.ref(), b_tk.ref(), b_ng.ref(),
                                   b_skp.ref()};
        DSkConsts dc2{M2, N2, 2, p2, 1};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_dedup_sk_kswitch", uint32_t(M2 / 128), mg6, 2u, r2, 10, &dc2, sizeof(dc2), 256u, 1u, 1u);
        hrx_buffer_ref_t f2[5] = {b_skp.ref(), bids.ref(), layer.w2.scales.ref(), layer.w2.sv.ref(), mout.ref()};
        SkFConsts fc2{M2, 2};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_sk_finalize", uint32_t(M2 / 128), ns6, 1u, f2, 5, &fc2, sizeof(fc2), 32u, 1u, 1u);
        hrx_buffer_ref_t rc[3] = {mout.ref(), bwts.ref(), by_acc.ref()};
        CbConsts cc{M2, top_k, rs_b};
        ctx.dispatch(mod_moe_d, "htr_w11_moe_combine_acc_f32", uint32_t(M2 / 256), uint32_t(T6), 1u, rc, 3, &cc, sizeof(cc), 256u, 1u, 1u);
      }, 2, 5);
      std::printf("[AB]   moe_dedup_T6 (32E pool): SK=1 %.3f | SK=2 %.3f ms\n", ms6_sk1, ms6_sk2);

      // T=1 MoE A/B: moe_gemv(nt=0) vs moe_gemv_sk(nt=1) SK=1|2|4
      {
        struct __attribute__((packed)) MgConsts { int32_t M, N, top_k, xps; };
        struct __attribute__((packed)) MskConsts { int32_t M, N, top_k, SK, pps, xps; };
        auto run_t1_gemv = [&] {
          hrx_buffer_ref_t rr[3] = {bx_all.ref(), layer.w13.su.ref(), mxrot.ref()};
          RhtC rc{N13, N13};
          ctx.dispatch(mod_rht_d, "htr_w11_rht128_bf16_to_f16", uint32_t(((N13 / 128) + 7) / 8), 1u, 1u, rr, 3, &rc, sizeof(rc), 256u, 1u, 1u);
          hrx_buffer_ref_t r13[7] = {layer.w13.qweight_pool.ref(), layer.w13.meta.ref(), mxrot.ref(),
                                     bids.ref(), layer.w13.scales.ref(), layer.w13.sv.ref(), mmid.ref()};
          MgConsts c13{M13, N13, top_k, 0};
          ctx.dispatch(mod_moe_d, "htr_w11_moe_gemv", uint32_t(M13 / 128), uint32_t(top_k), 1u, r13, 7, &c13, sizeof(c13), 256u, 1u, 1u);
          hrx_buffer_ref_t rs[4] = {mmid.ref(), bids.ref(), layer.w2.su.ref(), mh.ref()};
          SwConsts sc{N2, top_k, lim_b};
          ctx.dispatch(mod_moe_d, "htr_w11_moe_swiglu_rht128_f16", uint32_t(((N2 / 128) + 7) / 8), uint32_t(top_k), 1u, rs, 4, &sc, sizeof(sc), 256u, 1u, 1u);
          hrx_buffer_ref_t r2[7] = {layer.w2.qweight_pool.ref(), layer.w2.meta.ref(), mh.ref(),
                                    bids.ref(), layer.w2.scales.ref(), layer.w2.sv.ref(), mout.ref()};
          MgConsts c2{M2, N2, top_k, 1};
          ctx.dispatch(mod_moe_d, "htr_w11_moe_gemv", uint32_t(M2 / 128), uint32_t(top_k), 1u, r2, 7, &c2, sizeof(c2), 256u, 1u, 1u);
          hrx_buffer_ref_t rc2[3] = {mout.ref(), bwts.ref(), by_acc.ref()};
          CbConsts cc{M2, top_k, rs_b};
          ctx.dispatch(mod_moe_d, "htr_w11_moe_combine_acc_f32", uint32_t(M2 / 256), 1u, 1u, rc2, 3, &cc, sizeof(cc), 256u, 1u, 1u);
        };
        auto run_t1_sk = [&](int sk) {
          const int p13 = ((N13 / 32) + sk - 1) / sk;
          const int p2 = ((N2 / 32) + sk - 1) / sk;
          hrx_buffer_ref_t rr[3] = {bx_all.ref(), layer.w13.su.ref(), mxrot.ref()};
          RhtC rc{N13, N13};
          ctx.dispatch(mod_rht_d, "htr_w11_rht128_bf16_to_f16", uint32_t(((N13 / 128) + 7) / 8), 1u, 1u, rr, 3, &rc, sizeof(rc), 256u, 1u, 1u);
          hrx_buffer_ref_t r13[5] = {layer.w13.qweight_pool.ref(), layer.w13.meta.ref(), mxrot.ref(), bids.ref(), b_skp.ref()};
          MskConsts c13{M13, N13, top_k, sk, p13, 0};
          ctx.dispatch(mod_moe_d, "htr_w11_moe_gemv_sk", uint32_t(M13 / 128), uint32_t(top_k), uint32_t(sk), r13, 5, &c13, sizeof(c13), 256u, 1u, 1u);
          hrx_buffer_ref_t f13[5] = {b_skp.ref(), bids.ref(), layer.w13.scales.ref(), layer.w13.sv.ref(), mmid.ref()};
          SkFConsts fc13{M13, sk};
          ctx.dispatch(mod_moe_d, "htr_w11_moe_sk_finalize", uint32_t(M13 / 128), uint32_t(top_k), 1u, f13, 5, &fc13, sizeof(fc13), 32u, 1u, 1u);
          hrx_buffer_ref_t rs[4] = {mmid.ref(), bids.ref(), layer.w2.su.ref(), mh.ref()};
          SwConsts sc{N2, top_k, lim_b};
          ctx.dispatch(mod_moe_d, "htr_w11_moe_swiglu_rht128_f16", uint32_t(((N2 / 128) + 7) / 8), uint32_t(top_k), 1u, rs, 4, &sc, sizeof(sc), 256u, 1u, 1u);
          hrx_buffer_ref_t r2[5] = {layer.w2.qweight_pool.ref(), layer.w2.meta.ref(), mh.ref(), bids.ref(), b_skp.ref()};
          MskConsts c2{M2, N2, top_k, sk, p2, 1};
          ctx.dispatch(mod_moe_d, "htr_w11_moe_gemv_sk", uint32_t(M2 / 128), uint32_t(top_k), uint32_t(sk), r2, 5, &c2, sizeof(c2), 256u, 1u, 1u);
          hrx_buffer_ref_t f2[5] = {b_skp.ref(), bids.ref(), layer.w2.scales.ref(), layer.w2.sv.ref(), mout.ref()};
          SkFConsts fc2{M2, sk};
          ctx.dispatch(mod_moe_d, "htr_w11_moe_sk_finalize", uint32_t(M2 / 128), uint32_t(top_k), 1u, f2, 5, &fc2, sizeof(fc2), 32u, 1u, 1u);
          hrx_buffer_ref_t rc2[3] = {mout.ref(), bwts.ref(), by_acc.ref()};
          CbConsts cc{M2, top_k, rs_b};
          ctx.dispatch(mod_moe_d, "htr_w11_moe_combine_acc_f32", uint32_t(M2 / 256), 1u, 1u, rc2, 3, &cc, sizeof(cc), 256u, 1u, 1u);
        };
        // Explicit correctness gate for moe_gemv_sk SK=4 vs T=1 ref
        std::memset(by_acc.host_ptr(), 0, size_t(M2) * 4);
        run_t1_sk(4);
        ctx.sync();
        std::vector<double> got_sk4(M2), ref_t1_0(ref_t1_64.begin(), ref_t1_64.begin() + M2);
        const float* pa1 = static_cast<const float*>(by_acc.host_ptr());
        for (int m = 0; m < M2; ++m) got_sk4[m] = double(pa1[m]);
        if (!check_gate("moe_gemv_sk4_vs_gemv_T1", compare_f64(got_sk4, ref_t1_0), 0.99999, 1e-3)) ++fails;

        const float ms1_g = bench_ms(ctx, run_t1_gemv, 2, 5);
        const float ms1_sk1 = bench_ms(ctx, [&] { run_t1_sk(1); }, 2, 5);
        const float ms1_sk2 = bench_ms(ctx, [&] { run_t1_sk(2); }, 2, 5);
        const float ms1_sk4 = bench_ms(ctx, [&] { run_t1_sk(4); }, 2, 5);
        std::printf("[AB]   moe_T1 (32E pool)      : gemv(nt=0) %.3f | SK=1 %.3f | SK=2 %.3f | SK=4 %.3f ms\n",
                    ms1_g, ms1_sk1, ms1_sk2, ms1_sk4);
      }
    }
    auto b_deq = ctx.alloc_buffer(size_t(N2) * N13 * 2, false, false);
    const int k4_0 = int(meta13[1] & 0xFFu);
    const float ms_deq = bench_ms(ctx, [&] {
      k.dequant_linear_bf16(ctx, b_deq, layer.w13.qweight_pool, 0,
                            layer.w13.scales, 0, layer.w13.su, 0, layer.w13.sv, 0,
                            N2, N13, k4_0);
    }, 2, 5);
    std::printf("[PERF] dequant W1 (2304x5120 k4=%d): %.3f ms (%.1f GiB/s BF16 write)\n",
                k4_0, ms_deq, (double(N2) * N13 * 2 / (1024.0 * 1024.0 * 1024.0)) / (ms_deq * 1e-3));
  }

  // Correctness test: htr_w11_rope_batch_table_bf16 (forward & inverse vs FP64 ref)
  {
    std::printf("\n--- RoPE batch table BF16 ---\n");
    auto mod_rope = ctx.load_hsaco("build/htr_w11_rht128.hsaco");
    struct __attribute__((packed)) RopeConsts { int32_t B, H, head_dim, rope_dim, inverse; };
    auto run_rope_case = [&](const char* label, int B, int H, int head_dim, int rope_dim, int inverse) {
      const int max_seq = 128;
      const int half_r = rope_dim / 2;
      std::mt19937_64 rng(0xC0FFEEu + uint64_t(rope_dim) * 17u + uint64_t(inverse) * 99u);
      std::normal_distribution<double> nd(0.0, 0.5);
      std::uniform_int_distribution<int> pd(0, max_seq - 1);

      const size_t x_n = size_t(B) * H * head_dim;
      auto b_x = ctx.alloc_buffer(x_n * 2, true, false);
      auto b_cos = ctx.alloc_buffer(size_t(max_seq) * half_r * 4, true, false);
      auto b_sin = ctx.alloc_buffer(size_t(max_seq) * half_r * 4, true, false);
      auto b_pos = ctx.alloc_buffer(size_t(B) * 4, true, false);

      std::vector<uint16_t> x0_h(x_n);
      fill_rand_bf16(x0_h, 0x1234u + uint64_t(rope_dim) + uint64_t(inverse) * 7u, 0.5f);
      std::memcpy(b_x.host_ptr(), x0_h.data(), x_n * 2);

      std::vector<float> cos_h(size_t(max_seq) * half_r), sin_h(size_t(max_seq) * half_r);
      for (int p = 0; p < max_seq; ++p) {
        for (int d = 0; d < half_r; ++d) {
          const double inv_freq = std::pow(10000.0, -double(2 * d) / double(rope_dim));
          const double ang = double(p) * inv_freq;
          cos_h[size_t(p) * half_r + d] = float(std::cos(ang));
          sin_h[size_t(p) * half_r + d] = float(std::sin(ang));
        }
      }
      std::memcpy(b_cos.host_ptr(), cos_h.data(), cos_h.size() * 4);
      std::memcpy(b_sin.host_ptr(), sin_h.data(), sin_h.size() * 4);

      std::vector<int32_t> pos_h(B);
      for (int b = 0; b < B; ++b) pos_h[b] = pd(rng);
      std::memcpy(b_pos.host_ptr(), pos_h.data(), pos_h.size() * 4);

      std::vector<double> ref(x_n);
      for (int b = 0; b < B; ++b) {
        const int p = pos_h[b];
        for (int h = 0; h < H; ++h) {
          const size_t base = (size_t(b) * H + h) * head_dim;
          for (int d = 0; d < head_dim; ++d) ref[base + d] = double(bf16_to_f32(x0_h[base + d]));
          for (int d = 0; d < half_r; ++d) {
            const double x_even = double(bf16_to_f32(x0_h[base + (head_dim - rope_dim) + 2 * d]));
            const double x_odd  = double(bf16_to_f32(x0_h[base + (head_dim - rope_dim) + 2 * d + 1]));
            const double c = double(cos_h[size_t(p) * half_r + d]);
            const double s = (inverse != 0 ? -1.0 : 1.0) * double(sin_h[size_t(p) * half_r + d]);
            ref[base + (head_dim - rope_dim) + 2 * d]     = x_even * c - x_odd * s;
            ref[base + (head_dim - rope_dim) + 2 * d + 1] = x_even * s + x_odd * c;
          }
        }
      }

      hrx_buffer_ref_t refs[4] = {b_x.ref(), b_cos.ref(), b_sin.ref(), b_pos.ref()};
      RopeConsts rc{B, H, head_dim, rope_dim, inverse};
      ctx.dispatch(mod_rope, "htr_w11_rope_batch_table_bf16",
                   uint32_t((H + 7) / 8), uint32_t(B), 1u,
                   refs, 4, &rc, sizeof(rc), 256u, 1u, 1u);
      ctx.sync();

      std::vector<double> got(x_n);
      const uint16_t* px = static_cast<const uint16_t*>(b_x.host_ptr());
      for (size_t i = 0; i < x_n; ++i) got[i] = double(bf16_to_f32(px[i]));
      if (!check_gate(label, compare_f64(got, ref), 0.999998, 2e-3)) ++fails;
    };
    run_rope_case("rope_batch_table_bf16_fwd_r64", 16, 64, 512, 64, 0);
    run_rope_case("rope_batch_table_bf16_inv_r64", 16, 64, 512, 64, 1);
    run_rope_case("rope_batch_table_bf16_fwd_r48_tail", 5, 13, 128, 48, 0);
    run_rope_case("rope_batch_table_bf16_inv_r48_tail", 5, 13, 128, 48, 1);
  }

  // Correctness & perf test: htr_w11_argmax_batch_f32 (B=1, 4, 16; V=129280; ties + all-negative)
  {
    std::printf("\n--- Argmax batch FP32 (htr_w11_argmax_batch_f32) ---\n");
    auto mod_am = ctx.load_hsaco("build/htr_w11_rht128.hsaco");
    struct __attribute__((packed)) ArgmaxConsts { int32_t V; int32_t stride_elems; };
    auto run_argmax_case = [&](const char* label, int B, int V, int stride_elems, bool bench) {
      auto b_logits = ctx.alloc_buffer(size_t(B) * stride_elems * 4, true, false);
      auto b_out = ctx.alloc_buffer(size_t(B) * 4, true, false);
      float* lg = static_cast<float*>(b_logits.host_ptr());
      std::mt19937 rng(0xA1B2C3u + uint32_t(B) * 37u + uint32_t(V));
      std::uniform_real_distribution<float> ud(-10.0f, 10.0f);
      std::vector<int32_t> expected(B, 0);
      for (int b = 0; b < B; ++b) {
        float* row = lg + size_t(b) * stride_elems;
        if (b % 4 == 1) {
          // All-negative row
          for (int i = 0; i < V; ++i) row[i] = -1000.0f - std::fabs(ud(rng));
          const int peak = (b * 997 + 12345) % V;
          row[peak] = -0.001f;
        } else if (b % 4 == 2) {
          // Deterministic tie-breaking across multiple waves/chunks (lowest index must win)
          for (int i = 0; i < V; ++i) row[i] = -5.0f;
          const int i0 = 17;
          const int i1 = 256 + 17;
          const int i2 = std::min(V - 1, 1024 * 50 + 300);
          row[i2] = 42.5f;
          row[i1] = 42.5f;
          row[i0] = 42.5f;
        } else if (b % 4 == 3) {
          // All-negative tie case
          for (int i = 0; i < V; ++i) row[i] = -100.0f;
          const int i0 = std::min(V - 1, 777);
          const int i1 = std::min(V - 1, 77777);
          row[i1] = -2.25f;
          row[i0] = -2.25f;
        } else {
          for (int i = 0; i < V; ++i) row[i] = ud(rng);
          const int peak = (b * 4099 + V - 1) % V;
          row[peak] = 123.75f;
        }
        // CPU reference with exact tie-breaking rule
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = 0;
        for (int i = 0; i < V; ++i) {
          if (row[i] > bv || (row[i] == bv && i < bi)) {
            bv = row[i];
            bi = i;
          }
        }
        expected[b] = bi;
      }

      hrx_buffer_ref_t refs[2] = {b_logits.ref(), b_out.ref()};
      ArgmaxConsts ac{V, stride_elems};
      ctx.dispatch(mod_am, "htr_w11_argmax_batch_f32",
                   uint32_t(B), 1u, 1u, refs, 2, &ac, sizeof(ac), 256u, 1u, 1u);
      ctx.sync();

      const int32_t* got = static_cast<const int32_t*>(b_out.host_ptr());
      int mism = 0;
      for (int b = 0; b < B; ++b) {
        if (got[b] != expected[b]) {
          if (mism < 4) {
            std::printf("[FAIL] %s b=%d got=%d exp=%d\n", label, b, got[b], expected[b]);
          }
          ++mism;
        }
      }
      if (mism == 0) {
        std::printf("[PASS] %s (B=%d, V=%d, stride=%d)\n", label, B, V, stride_elems);
      } else {
        ++fails;
      }
      if (bench) {
        const float ms = bench_ms(ctx, [&] {
          ctx.dispatch(mod_am, "htr_w11_argmax_batch_f32",
                       uint32_t(B), 1u, 1u, refs, 2, &ac, sizeof(ac), 256u, 1u, 1u);
        }, 4, 11);
        const double mb = double(B) * double(V) * 4.0 / (1024.0 * 1024.0);
        std::printf("[PERF] argmax_batch_f32 B=%-2d (%.2f MiB): %.4f ms (%.1f GB/s)\n",
                    B, mb, ms, (mb / 1024.0) / (ms * 1e-3));
      }
    };
    run_argmax_case("argmax_B1_V129280", 1, 129280, 129280, true);
    run_argmax_case("argmax_B4_V129280", 4, 129280, 129280, true);
    run_argmax_case("argmax_B16_V129280", 16, 129280, 129280, true);
    run_argmax_case("argmax_B4_V129283_strided_tail", 4, 129283, 129536, false);
  }

  // Correctness & perf test: htr_w11_win_kv_scatter_batch_bf16 & htr_w11_sparse_attn_batch_bf16
  {
    std::printf("\n--- Batched BF16 Win-KV Scatter & Wave32 Sparse Attention ---\n");
    auto mod_attn = ctx.load_hsaco("build/htr_w11_rht128.hsaco");
    struct __attribute__((packed)) ScatterConsts { int32_t HD; int32_t win_size; };
    struct __attribute__((packed)) SparseAttnConsts {
      int32_t H;
      int32_t HD;
      int32_t win_size;
      int32_t comp_cap;
      int32_t cids_stride;
      float scale;
    };

    auto e4m3_to_f64_ref = [](uint8_t b) -> double {
      const uint32_t body = b & 0x7Fu;
      if ((body & 0x78u) != 0u) {
        return double(std::bit_cast<float>((body << 20) + 0x3C000000u));
      }
      return double(body & 7u) * (1.0 / 512.0);
    };
    auto e2m1_to_f64_ref = [](uint32_t nib) -> double {
      static constexpr double lut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
      double v = lut[nib & 7u];
      return (nib & 8u) ? -v : v;
    };

    constexpr int max_seqs = 48;
    constexpr int win_size = 128;
    constexpr int HD = 512;
    constexpr int comp_cap = 160;
    constexpr int cids_stride = 160;
    constexpr size_t comp_slot_bytes = size_t(HD / 2) + size_t(HD / 16);  // 288 B

    // 1) htr_w11_win_kv_scatter_batch_bf16 unit test (bit-exact + untouched sentinel)
    {
      constexpr int B = 8;
      auto b_src = ctx.alloc_buffer(size_t(B) * HD * 2, true, false);
      auto b_pool = ctx.alloc_buffer(size_t(max_seqs) * win_size * HD * 2, true, false);
      auto b_meta = ctx.alloc_buffer(size_t(B) * 4 * 4, true, false);

      constexpr uint16_t kSentinel = 0xA55Au;
      std::fill_n(static_cast<uint16_t*>(b_pool.host_ptr()),
                  size_t(max_seqs) * win_size * HD, kSentinel);

      const int slots[B] = {0, 5, 17, 31, 47, 12, 2, 46};
      const int poss[B]  = {0, 127, 128, 150, 259, 63, 150, 1023};
      int32_t* mp = static_cast<int32_t*>(b_meta.host_ptr());
      uint16_t* sp = static_cast<uint16_t*>(b_src.host_ptr());
      for (int b = 0; b < B; ++b) {
        mp[b * 4 + 0] = slots[b];
        mp[b * 4 + 1] = poss[b];
        mp[b * 4 + 2] = 0;
        mp[b * 4 + 3] = 0;
        for (int d = 0; d < HD; ++d) {
          sp[size_t(b) * HD + d] = static_cast<uint16_t>(0x3C00u ^ (b * 257 + d * 13));
        }
      }

      hrx_buffer_ref_t srefs[3] = {b_src.ref(), b_pool.ref(), b_meta.ref()};
      ScatterConsts sc{HD, win_size};
      ctx.dispatch(mod_attn, "htr_w11_win_kv_scatter_batch_bf16",
                   uint32_t(B), 1u, 1u, srefs, 3, &sc, sizeof(sc), 256u, 1u, 1u);
      ctx.sync();

      const uint16_t* pp = static_cast<const uint16_t*>(b_pool.host_ptr());
      int mism = 0;
      for (int b = 0; b < B; ++b) {
        const int rslot = poss[b] & (win_size - 1);
        const size_t base = (size_t(slots[b]) * win_size + size_t(rslot)) * HD;
        for (int d = 0; d < HD; ++d) {
          if (pp[base + d] != sp[size_t(b) * HD + d]) ++mism;
        }
        const int adj_slot = (rslot + 1) & (win_size - 1);
        const size_t adj_base = (size_t(slots[b]) * win_size + size_t(adj_slot)) * HD;
        for (int d = 0; d < HD; ++d) {
          if (pp[adj_base + d] != kSentinel) ++mism;
        }
      }
      if (mism == 0) {
        std::printf("[PASS] win_kv_scatter_batch_bf16 (B=%d, max_seqs=%d, bit-exact)\n", B, max_seqs);
      } else {
        std::printf("[FAIL] win_kv_scatter_batch_bf16 mism=%d\n", mism);
        ++fails;
      }

      // Bench B=16
      auto b_src16 = ctx.alloc_buffer(size_t(16) * HD * 2, true, false);
      auto b_meta16 = ctx.alloc_buffer(size_t(16) * 4 * 4, true, false);
      int32_t* mp16 = static_cast<int32_t*>(b_meta16.host_ptr());
      for (int b = 0; b < 16; ++b) {
        mp16[b * 4 + 0] = b * 3;
        mp16[b * 4 + 1] = 150 + b;
        mp16[b * 4 + 2] = 0;
        mp16[b * 4 + 3] = 0;
      }
      hrx_buffer_ref_t srefs16[3] = {b_src16.ref(), b_pool.ref(), b_meta16.ref()};
      const float ms_sc = bench_ms(ctx, [&] {
        ctx.dispatch(mod_attn, "htr_w11_win_kv_scatter_batch_bf16",
                     16u, 1u, 1u, srefs16, 3, &sc, sizeof(sc), 256u, 1u, 1u);
      }, 4, 21);
      std::printf("[PERF] win_kv_scatter_batch_bf16 B=16 HD=512: %.4f ms\n", ms_sc);
    }

    // 2) htr_w11_sparse_attn_batch_bf16 unit tests + FP64 ref + bench
    {
      constexpr int H = 16;
      const float scale = float(1.0 / std::sqrt(double(HD)));
      auto b_win = ctx.alloc_buffer(size_t(max_seqs) * win_size * HD * 2, true, false);
      auto b_comp = ctx.alloc_buffer(size_t(max_seqs) * comp_cap * comp_slot_bytes, true, false);
      auto b_cids = ctx.alloc_buffer(size_t(max_seqs) * cids_stride * 4, true, false);
      auto b_sink = ctx.alloc_buffer(size_t(H) * 4, true, false);

      // Populate deterministic window KV & NVFP4 compressed KV (incl. subnormals & sign-bit E4M3)
      std::vector<uint16_t> win_tmp(size_t(win_size) * HD);
      uint16_t* wp = static_cast<uint16_t*>(b_win.host_ptr());
      uint8_t* cp = static_cast<uint8_t*>(b_comp.host_ptr());
      int32_t* ip = static_cast<int32_t*>(b_cids.host_ptr());
      float* skp = static_cast<float*>(b_sink.host_ptr());

      std::mt19937_64 rng(0x51A5E42ULL);
      std::normal_distribution<float> nd(0.0f, 0.35f);
      std::uniform_int_distribution<int> byte_d(0, 255);
      std::uniform_int_distribution<int> cid_d(0, comp_cap - 1);
      std::uniform_real_distribution<float> sink_d(-1.5f, 1.5f);

      for (int h = 0; h < H; ++h) skp[h] = sink_d(rng);

      // Fill only slots we actually touch to keep setup fast while exercising slot_id up to 47
      const int used_slots[] = {0, 7, 19, 33, 46, 47};
      for (int sl : used_slots) {
        uint16_t* ws = wp + size_t(sl) * win_size * HD;
        for (size_t i = 0; i < size_t(win_size) * HD; ++i) ws[i] = f32_to_bf16(nd(rng));
        uint8_t* cs = cp + size_t(sl) * comp_cap * comp_slot_bytes;
        for (int c = 0; c < comp_cap; ++c) {
          uint8_t* row = cs + size_t(c) * comp_slot_bytes;
          // 256 packed nibble bytes: cycle all 16 E2M1 nibbles + randomness
          for (int k = 0; k < HD / 2; ++k) {
            if (c < 4) {
              uint8_t lo = uint8_t((k * 2 + c) & 0xFu);
              uint8_t hi = uint8_t((k * 2 + c + 1) & 0xFu);
              row[k] = uint8_t(lo | (hi << 4));
            } else {
              row[k] = uint8_t(byte_d(rng));
            }
          }
          // 32 E4M3FN block-16 scales: exercise 0x00, subnormals 0x01..0x07, sign-set 0x80..0x87, normals
          for (int g = 0; g < HD / 16; ++g) {
            if (c == 0) row[HD / 2 + g] = uint8_t(g & 0x07u);         // zero + subnormals
            else if (c == 1) row[HD / 2 + g] = uint8_t(0x80u | (g & 0x07u)); // sign bit set + subnormal
            else if (c == 2) row[HD / 2 + g] = uint8_t(0x28u + (g & 0x0Fu)); // small normals
            else if (c == 3) row[HD / 2 + g] = uint8_t(0x80u | (0x20u + (g & 0x1Fu))); // sign-set normals
            else row[HD / 2 + g] = uint8_t(0x08u + (byte_d(rng) & 0x3Fu)); // bounded normals (no inf/nan)
          }
        }
        // Populate indirect cids with negative -1 skips
        int32_t* ir = ip + size_t(sl) * cids_stride;
        for (int j = 0; j < cids_stride; ++j) {
          ir[j] = (j % 5 == 2) ? -1 : cid_d(rng);
        }
      }

      struct BatchSpec { int slot_id, pos, n_comp, use_cids; };
      auto run_attn_case = [&](const char* label, const std::vector<BatchSpec>& specs) {
        const int B = static_cast<int>(specs.size());
        auto b_q = ctx.alloc_buffer(size_t(B) * H * HD * 2, true, false);
        auto b_o = ctx.alloc_buffer(size_t(B) * H * HD * 2, true, false);
        auto b_m = ctx.alloc_buffer(size_t(B) * 4 * 4, true, false);
        uint16_t* qp = static_cast<uint16_t*>(b_q.host_ptr());
        int32_t* mp = static_cast<int32_t*>(b_m.host_ptr());
        for (size_t i = 0; i < size_t(B) * H * HD; ++i) qp[i] = f32_to_bf16(nd(rng));
        for (int b = 0; b < B; ++b) {
          mp[b * 4 + 0] = specs[b].slot_id;
          mp[b * 4 + 1] = specs[b].pos;
          mp[b * 4 + 2] = specs[b].n_comp;
          mp[b * 4 + 3] = specs[b].use_cids;
        }

        hrx_buffer_ref_t arefs[7] = {
            b_o.ref(), b_q.ref(), b_win.ref(), b_comp.ref(), b_cids.ref(), b_sink.ref(), b_m.ref()
        };
        SparseAttnConsts ac{H, HD, win_size, comp_cap, cids_stride, scale};
        ctx.dispatch(mod_attn, "htr_w11_sparse_attn_batch_bf16",
                     uint32_t(H), uint32_t(B), 1u, arefs, 7, &ac, sizeof(ac), 32u, 1u, 1u);
        ctx.sync();

        std::vector<double> got(size_t(B) * H * HD), ref(size_t(B) * H * HD);
        const uint16_t* op = static_cast<const uint16_t*>(b_o.host_ptr());
        for (size_t i = 0; i < got.size(); ++i) got[i] = double(bf16_to_f32(op[i]));

        for (int b = 0; b < B; ++b) {
          const int sl = specs[b].slot_id;
          const int pos = specs[b].pos;
          const int n_comp = specs[b].n_comp;
          const int use_cids = specs[b].use_cids;
          const int w_begin = std::max(0, pos - win_size + 1);
          const uint16_t* ws = wp + size_t(sl) * win_size * HD;
          const uint8_t* cs = cp + size_t(sl) * comp_cap * comp_slot_bytes;
          const int32_t* ir = ip + size_t(sl) * cids_stride;
          for (int h = 0; h < H; ++h) {
            const size_t qbase = (size_t(b) * H + size_t(h)) * HD;
            std::vector<double> qd(HD), od(HD, 0.0);
            for (int d = 0; d < HD; ++d) qd[d] = double(bf16_to_f32(qp[qbase + d]));
            double m_max = -1e30, l_sum = 0.0;
            auto attend = [&](const std::vector<double>& kd) {
              double dot = 0.0;
              for (int d = 0; d < HD; ++d) dot += qd[d] * kd[d];
              double sc_v = dot * double(scale);
              double nm = std::max(m_max, sc_v);
              double al = std::exp(m_max - nm);
              double pv = std::exp(sc_v - nm);
              l_sum = l_sum * al + pv;
              for (int d = 0; d < HD; ++d) od[d] = od[d] * al + pv * kd[d];
              m_max = nm;
            };
            std::vector<double> kd(HD);
            for (int p_idx = w_begin; p_idx <= pos; ++p_idx) {
              const int rslot = p_idx & (win_size - 1);
              const uint16_t* kp = ws + size_t(rslot) * HD;
              for (int d = 0; d < HD; ++d) kd[d] = double(bf16_to_f32(kp[d]));
              attend(kd);
            }
            for (int j = 0; j < n_comp; ++j) {
              const int cid = use_cids ? ir[j] : j;
              if (cid < 0) continue;
              const uint8_t* row = cs + size_t(cid) * comp_slot_bytes;
              for (int d = 0; d < HD; ++d) {
                uint8_t byte = row[d >> 1];
                uint32_t nib = (d & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
                double sf = e4m3_to_f64_ref(row[HD / 2 + (d >> 4)]);
                kd[d] = e2m1_to_f64_ref(nib) * sf;
              }
              attend(kd);
            }
            double sv = double(skp[h]);
            double fm = std::max(m_max, sv);
            double al = std::exp(m_max - fm);
            double denom = l_sum * al + std::exp(sv - fm);
            double inv_d = al / denom;
            for (int d = 0; d < HD; ++d) ref[qbase + d] = od[d] * inv_d;
          }
        }
        if (!check_gate(label, compare_f64(got, ref), 0.9999, 5e-3)) ++fails;
      };

      run_attn_case("sparse_attn_win_only", {{0, 0, 0, 0}, {7, 37, 0, 0}, {19, 127, 0, 0}});
      run_attn_case("sparse_attn_ring_wrap_pos150", {{33, 150, 0, 0}, {46, 150, 32, 0}});
      run_attn_case("sparse_attn_nvfp4_iota", {{0, 127, 32, 0}, {47, 150, 64, 0}});
      run_attn_case("sparse_attn_nvfp4_indirect_neg", {{7, 64, 32, 1}, {47, 150, 64, 1}});
      run_attn_case("sparse_attn_mixed_batch_B8", {
          {0, 0, 0, 0}, {7, 37, 0, 0}, {19, 127, 0, 0}, {33, 150, 0, 0},
          {46, 150, 32, 0}, {47, 150, 64, 0}, {7, 64, 32, 1}, {47, 150, 64, 1}
      });

      // Perf bench: B=16, H=64, HD=512, win=128, n_comp_sel=128
      constexpr int BH = 64, BB = 16;
      auto b_qb = ctx.alloc_buffer(size_t(BB) * BH * HD * 2, true, false);
      auto b_ob = ctx.alloc_buffer(size_t(BB) * BH * HD * 2, true, false);
      auto b_sb = ctx.alloc_buffer(size_t(BH) * 4, true, false);
      auto b_mb = ctx.alloc_buffer(size_t(BB) * 4 * 4, true, false);
      int32_t* mbp = static_cast<int32_t*>(b_mb.host_ptr());
      for (int b = 0; b < BB; ++b) {
        mbp[b * 4 + 0] = (b * 3) % max_seqs;
        mbp[b * 4 + 1] = 150 + b;
        mbp[b * 4 + 2] = 128;
        mbp[b * 4 + 3] = 1;
      }
      hrx_buffer_ref_t brefs[7] = {
          b_ob.ref(), b_qb.ref(), b_win.ref(), b_comp.ref(), b_cids.ref(), b_sb.ref(), b_mb.ref()
      };
      SparseAttnConsts bac{BH, HD, win_size, comp_cap, cids_stride, scale};
      const float ms_sa = bench_ms(ctx, [&] {
        ctx.dispatch(mod_attn, "htr_w11_sparse_attn_batch_bf16",
                     uint32_t(BH), uint32_t(BB), 1u, brefs, 7, &bac, sizeof(bac), 32u, 1u, 1u);
      }, 3, 11);
      std::printf("[PERF] sparse_attn_batch_bf16 B=16 H=64 win=128 comp=128: %.3f ms\n", ms_sa);
    }
  }


  }  // if (!iu8_only)
  std::printf("\n--- [IU8 vs FP16] Direct INT8 WMMA (118.8 TOPS) Accuracy (vs FP64) & Perf A/B ---\n");
  std::printf("[INFO] has_iu8_wmma=%d\n", k.has_iu8_wmma() ? 1 : 0);
  if (k.has_iu8_wmma()) {
    // 1) Dense: wo_b_k20 (5120x8192 k20) & sh_w1_k16 (2304x5120 k16) at T=512 / T=1024
    struct Iu8DenseCase { const char* tag; int M; int N; int k4; };
    const Iu8DenseCase icases[] = {
        {"wo_b_k20",  5120, 8192, 20},
        {"sh_w1_k16", 2304, 5120, 16},
    };
    for (const auto& c : icases) {
      std::vector<int32_t> qw; std::vector<uint16_t> sc; std::vector<uint8_t> su, sv;
      make_synth_htr(c.M, c.N, c.k4, uint64_t(c.M) * 97 + c.N + c.k4, qw, sc, su, sv);
      auto w = upload_linear(ctx, qw, sc, su, sv, c.M, c.N, c.k4);
      auto bx1k = ctx.alloc_buffer(size_t(1024) * c.N * 2, true, true);
      auto by1k = ctx.alloc_buffer(size_t(1024) * c.M * 2, true, true);
      auto sx1k = ctx.alloc_buffer(size_t(512) * c.N * 2, false, false);
      auto sy1k = ctx.alloc_buffer(size_t(512) * c.M * 4, false, false);
      std::vector<uint16_t> xh(size_t(1024) * c.N);
      fill_rand_bf16(xh, 7777 + c.k4, 0.25f);
      std::memcpy(bx1k.host_ptr(), xh.data(), xh.size() * 2);

      for (int T : {512, 1024}) {
        const int chk[4] = {0, 127, 511, T - 1};
        std::vector<double> ref_s(4 * size_t(c.M));
        for (int ti = 0; ti < 4; ++ti) {
          auto rt = linear_ref_rows_f64(qw.data(), sc.data(), su.data(), sv.data(),
                                        xh.data() + size_t(chk[ti]) * c.N, 1, c.M, c.N, c.k4, cbscale);
          std::copy(rt.begin(), rt.end(), ref_s.begin() + size_t(ti) * c.M);
        }
        auto eval_mode = [&](const char* val) -> std::pair<Metrics, float> {
          setenv("DSV41_IU8_WMMA", val, 1);
          k.dense_linear(ctx, by1k, 0, bx1k, 0, w, sx1k, sy1k, T, true);
          ctx.sync();
          const uint16_t* py = static_cast<const uint16_t*>(by1k.host_ptr());
          std::vector<double> got_s(4 * size_t(c.M));
          for (int ti = 0; ti < 4; ++ti) {
            for (int m = 0; m < c.M; ++m) {
              got_s[size_t(ti) * c.M + m] = double(bf16_to_f32(py[size_t(chk[ti]) * c.M + m]));
            }
          }
          Metrics met = compare_f64(got_s, ref_s);
          float ms = bench_ms(ctx, [&] { k.dense_linear(ctx, by1k, 0, bx1k, 0, w, sx1k, sy1k, T, true); }, 2, 5);
          return {met, ms};
        };
        auto [m_fp16, ms_fp16] = eval_mode("0");
        auto [m_iu8, ms_iu8] = eval_mode("1");
        const bool ok_f = std::isfinite(m_fp16.cos) && m_fp16.cos > 0.9999 && m_fp16.rel_l2 < 5e-3;
        const bool ok_i = std::isfinite(m_iu8.cos) && m_iu8.cos > 0.9998 && m_iu8.rel_l2 < 2e-2;
        if (!ok_f || !ok_i) ++fails;
        std::printf("[%s] [IU8 vs FP16] %-12s T=%-4d | FP16 cos=%.6f rel=%.3e %6.3f ms | IU8 cos=%.6f rel=%.3e %6.3f ms | %.2fx\n",
                    (ok_f && ok_i) ? "PASS" : "FAIL", c.tag, T,
                    m_fp16.cos, m_fp16.rel_l2, ms_fp16,
                    m_iu8.cos, m_iu8.rel_l2, ms_iu8,
                    ms_fp16 / std::max(ms_iu8, 1e-6f));
      }
    }

    // 2) woa8_packed (8 x [1024, 4096] k16) at T=512 / T=1024
    {
      constexpr int M_g = 1024, N_g = 4096, k4 = 16;
      std::vector<int32_t> qw[8]; std::vector<uint16_t> sc[8]; std::vector<uint8_t> su[8], sv[8];
      for (int g = 0; g < 8; ++g) {
        load_linear(st_dense, "layers.0.attn.wo_a.g" + std::to_string(g), M_g, N_g, k4, qw[g], sc[g], su[g], sv[g]);
      }
      dsv41::HtrW11Woa8Packed wp;
      wp.M_g = M_g; wp.N_g = N_g; wp.k4 = k4;
      wp.group_qw_bytes = qw[0].size() * 4;
      wp.group_sc_bytes = sc[0].size() * 2;
      wp.group_su_bytes = su[0].size();
      wp.group_sv_bytes = sv[0].size();
      wp.qweight = ctx.alloc_buffer(8 * wp.group_qw_bytes, true, true);
      wp.scales  = ctx.alloc_buffer(8 * wp.group_sc_bytes, true, true);
      wp.su      = ctx.alloc_buffer(8 * wp.group_su_bytes, true, true);
      wp.sv      = ctx.alloc_buffer(8 * wp.group_sv_bytes, true, true);
      for (int g = 0; g < 8; ++g) {
        std::memcpy(static_cast<uint8_t*>(wp.qweight.host_ptr()) + g * wp.group_qw_bytes, qw[g].data(), wp.group_qw_bytes);
        std::memcpy(static_cast<uint8_t*>(wp.scales.host_ptr())  + g * wp.group_sc_bytes, sc[g].data(), wp.group_sc_bytes);
        std::memcpy(static_cast<uint8_t*>(wp.su.host_ptr())      + g * wp.group_su_bytes, su[g].data(), wp.group_su_bytes);
        std::memcpy(static_cast<uint8_t*>(wp.sv.host_ptr())      + g * wp.group_sv_bytes, sv[g].data(), wp.group_sv_bytes);
      }
      auto bxw = ctx.alloc_buffer(size_t(1024) * 8 * N_g * 2, true, true);
      auto byw = ctx.alloc_buffer(size_t(1024) * 8 * M_g * 2, true, true);
      auto sxw = ctx.alloc_buffer(size_t(512) * 8 * (N_g + 128) * 2, false, false);
      auto syw = ctx.alloc_buffer(size_t(512) * 8 * M_g * 4, false, false);
      std::vector<uint16_t> xw(size_t(1024) * 8 * N_g);
      fill_rand_bf16(xw, 8888, 0.25f);
      std::memcpy(bxw.host_ptr(), xw.data(), xw.size() * 2);

      for (int T : {512, 1024}) {
        const int chk[2] = {0, T - 1};
        std::vector<double> ref_w(2 * 8 * size_t(M_g));
        for (int ti = 0; ti < 2; ++ti) {
          for (int g = 0; g < 8; ++g) {
            auto rg = linear_ref_rows_f64(qw[g].data(), sc[g].data(), su[g].data(), sv[g].data(),
                                          xw.data() + size_t(chk[ti]) * 8 * N_g + g * N_g, 1, M_g, N_g, k4, cbscale);
            std::copy(rg.begin(), rg.end(), ref_w.begin() + (size_t(ti) * 8 + g) * M_g);
          }
        }
        auto eval_w = [&](const char* val) -> std::pair<Metrics, float> {
          setenv("DSV41_IU8_WMMA", val, 1);
          k.woa_8group_packed(ctx, byw, bxw, wp, sxw, syw, T);
          ctx.sync();
          const uint16_t* py = static_cast<const uint16_t*>(byw.host_ptr());
          std::vector<double> got_w(2 * 8 * size_t(M_g));
          for (int ti = 0; ti < 2; ++ti) {
            for (int m = 0; m < 8 * M_g; ++m) {
              got_w[size_t(ti) * 8 * M_g + m] = double(bf16_to_f32(py[size_t(chk[ti]) * 8 * M_g + m]));
            }
          }
          Metrics met = compare_f64(got_w, ref_w);
          float ms = bench_ms(ctx, [&] { k.woa_8group_packed(ctx, byw, bxw, wp, sxw, syw, T); }, 2, 5);
          return {met, ms};
        };
        auto [m_fp16, ms_fp16] = eval_w("0");
        auto [m_iu8, ms_iu8] = eval_w("1");
        const bool ok_f = std::isfinite(m_fp16.cos) && m_fp16.cos > 0.9999 && m_fp16.rel_l2 < 5e-3;
        const bool ok_i = std::isfinite(m_iu8.cos) && m_iu8.cos > 0.9998 && m_iu8.rel_l2 < 2e-2;
        if (!ok_f || !ok_i) ++fails;
        std::printf("[%s] [IU8 vs FP16] %-12s T=%-4d | FP16 cos=%.6f rel=%.3e %6.3f ms | IU8 cos=%.6f rel=%.3e %6.3f ms | %.2fx\n",
                    (ok_f && ok_i) ? "PASS" : "FAIL", "woa8_packed", T,
                    m_fp16.cos, m_fp16.rel_l2, ms_fp16,
                    m_iu8.cos, m_iu8.rel_l2, ms_iu8,
                    ms_fp16 / std::max(ms_iu8, 1e-6f));
      }
    }

    // 3) moe_routed (32E pool from real layer_00) at T=512 / T=1024 / T=2048
    {
      auto st_moe0 = htr::ShardedSafetensors::open(moe0_path);
      const auto* q13_e = st_moe0.find("layers.0.ffn.experts.w13.qweight_pool");
      const auto* m13_e = st_moe0.find("layers.0.ffn.experts.w13.meta");
      const auto* sc13_e = st_moe0.find("layers.0.ffn.experts.w13.scales");
      const auto* su13_e = st_moe0.find("layers.0.ffn.experts.w13.su");
      const auto* sv13_e = st_moe0.find("layers.0.ffn.experts.w13.sv");
      const auto* q2_e = st_moe0.find("layers.0.ffn.experts.w2.qweight_pool");
      const auto* m2_e = st_moe0.find("layers.0.ffn.experts.w2.meta");
      const auto* sc2_e = st_moe0.find("layers.0.ffn.experts.w2.scales");
      const auto* su2_e = st_moe0.find("layers.0.ffn.experts.w2.su");
      const auto* sv2_e = st_moe0.find("layers.0.ffn.experts.w2.sv");
      if (!(q13_e && m13_e && sc13_e && su13_e && sv13_e && q2_e && m2_e && sc2_e && su2_e && sv2_e)) { std::printf("[FAIL] missing moe0 tensors for IU8 test\n"); ++fails; } else {
        constexpr int E = 32, M13 = 4608, N13 = 5120, M2 = 5120, N2 = 2304, top_k = 6, Tmax = 2048;
        std::vector<uint64_t> meta13_src(384 * 2), meta2_src(384 * 2);
        pread_slice(moe0_path, m13_e->file_offset, meta13_src.data(), meta13_src.size() * 8);
        pread_slice(moe0_path, m2_e->file_offset, meta2_src.data(), meta2_src.size() * 8);
        std::vector<uint8_t> su13_h(N13 / 8);
        pread_slice(moe0_path, su13_e->file_offset, su13_h.data(), su13_h.size());
        std::vector<int32_t> pool13, pool2;
        std::vector<uint64_t> meta13(E * 2), meta2(E * 2);
        std::vector<uint16_t> sc13_all(size_t(E) * M13), sc2_all(size_t(E) * M2);
        std::vector<uint8_t> su2_all(size_t(E) * (N2 / 8));
        std::vector<uint8_t> sv13_all(size_t(E) * (M13 / 8)), sv2_all(size_t(E) * (M2 / 8));
        for (int e = 0; e < E; ++e) {
          int k4_13 = int(meta13_src[e * 2 + 1] & 0xFFu);
          int k4_2 = int(meta2_src[e * 2 + 1] & 0xFFu);
          size_t nw13 = size_t(M13 / 16) * (N13 / 16) * (2 * k4_13);
          size_t nw2 = size_t(M2 / 16) * (N2 / 16) * (2 * k4_2);
          uint64_t off13 = pool13.size(), off2 = pool2.size();
          pool13.resize(off13 + nw13); pool2.resize(off2 + nw2);
          meta13[e * 2 + 0] = off13; meta13[e * 2 + 1] = uint64_t(k4_13) | (1ull << 16);
          meta2[e * 2 + 0] = off2; meta2[e * 2 + 1] = uint64_t(k4_2);
          uint64_t ro13 = meta13_src[e * 2 + 0], ro2 = meta2_src[e * 2 + 0];
          pread_slice(moe0_path, q13_e->file_offset + ro13 * 4, pool13.data() + off13, nw13 * 4);
          pread_slice(moe0_path, sc13_e->file_offset + size_t(e) * M13 * 2, sc13_all.data() + size_t(e) * M13, M13 * 2);
          pread_slice(moe0_path, sv13_e->file_offset + size_t(e) * (M13 / 8), sv13_all.data() + size_t(e) * (M13 / 8), M13 / 8);
          pread_slice(moe0_path, q2_e->file_offset + ro2 * 4, pool2.data() + off2, nw2 * 4);
          pread_slice(moe0_path, sc2_e->file_offset + size_t(e) * M2 * 2, sc2_all.data() + size_t(e) * M2, M2 * 2);
          pread_slice(moe0_path, su2_e->file_offset + size_t(e) * (N2 / 8), su2_all.data() + size_t(e) * (N2 / 8), N2 / 8);
          pread_slice(moe0_path, sv2_e->file_offset + size_t(e) * (M2 / 8), sv2_all.data() + size_t(e) * (M2 / 8), M2 / 8);
        }
        dsv41::HtrW11MoeLayer layer;
        layer.w13.E = E; layer.w13.M = M13; layer.w13.N = N13; layer.w13.shared_layer_su = true;
        layer.w13.qweight_pool = ctx.alloc_buffer(pool13.size() * 4, true, true);
        layer.w13.meta = ctx.alloc_buffer(meta13.size() * 8, true, true);
        layer.w13.scales = ctx.alloc_buffer(sc13_all.size() * 2, true, true);
        layer.w13.su = ctx.alloc_buffer(su13_h.size(), true, true);
        layer.w13.sv = ctx.alloc_buffer(sv13_all.size(), true, true);
        std::memcpy(layer.w13.qweight_pool.host_ptr(), pool13.data(), pool13.size() * 4);
        std::memcpy(layer.w13.meta.host_ptr(), meta13.data(), meta13.size() * 8);
        std::memcpy(layer.w13.scales.host_ptr(), sc13_all.data(), sc13_all.size() * 2);
        std::memcpy(layer.w13.su.host_ptr(), su13_h.data(), su13_h.size());
        std::memcpy(layer.w13.sv.host_ptr(), sv13_all.data(), sv13_all.size());
        layer.w2.E = E; layer.w2.M = M2; layer.w2.N = N2; layer.w2.shared_layer_su = false;
        layer.w2.qweight_pool = ctx.alloc_buffer(pool2.size() * 4, true, true);
        layer.w2.meta = ctx.alloc_buffer(meta2.size() * 8, true, true);
        layer.w2.scales = ctx.alloc_buffer(sc2_all.size() * 2, true, true);
        layer.w2.su = ctx.alloc_buffer(su2_all.size(), true, true);
        layer.w2.sv = ctx.alloc_buffer(sv2_all.size(), true, true);
        std::memcpy(layer.w2.qweight_pool.host_ptr(), pool2.data(), pool2.size() * 4);
        std::memcpy(layer.w2.meta.host_ptr(), meta2.data(), meta2.size() * 8);
        std::memcpy(layer.w2.scales.host_ptr(), sc2_all.data(), sc2_all.size() * 2);
        std::memcpy(layer.w2.su.host_ptr(), su2_all.data(), su2_all.size());
        std::memcpy(layer.w2.sv.host_ptr(), sv2_all.data(), sv2_all.size());

        auto bxm = ctx.alloc_buffer(size_t(Tmax) * N13 * 2, true, true);
        auto bym = ctx.alloc_buffer(size_t(Tmax) * M2 * 4, true, true);
        auto bidsm = ctx.alloc_buffer(size_t(Tmax) * top_k * 4, true, true);
        auto bwtsm = ctx.alloc_buffer(size_t(Tmax) * top_k * 4, true, true);
        auto mxr = ctx.alloc_buffer(size_t(Tmax) * N13 * 2, false, false);
        auto mmd = ctx.alloc_buffer(size_t(Tmax) * top_k * M13 * 4, false, false);
        auto mhh = ctx.alloc_buffer(size_t(Tmax) * top_k * N2 * 2, false, false);
        auto mou = ctx.alloc_buffer(size_t(Tmax) * top_k * M2 * 4, false, false);
        std::vector<uint16_t> xm_h(size_t(Tmax) * N13);
        fill_rand_bf16(xm_h, 9999, 0.25f);
        std::memcpy(bxm.host_ptr(), xm_h.data(), xm_h.size() * 2);
        int32_t* pid = static_cast<int32_t*>(bidsm.host_ptr());
        float* pwt = static_cast<float*>(bwtsm.host_ptr());
        std::mt19937_64 mrng(12345);
        for (int t = 0; t < Tmax; ++t) {
          float wsum = 0.0f;
          for (int s = 0; s < top_k; ++s) {
            pid[t * top_k + s] = int32_t((t * 7 + s * 5 + int(mrng() % 3)) % E);
            float wv = 0.2f + float(mrng() % 100) * 0.01f;
            pwt[t * top_k + s] = wv; wsum += wv;
          }
          for (int s = 0; s < top_k; ++s) pwt[t * top_k + s] /= wsum;
        }
        for (int T : {512, 1024, 2048}) {
          std::memset(bym.host_ptr(), 0, size_t(T) * M2 * 4);
          setenv("DSV41_IU8_WMMA", "0", 1);
          k.moe_routed_prefill(ctx, bym, bxm, layer, bidsm, bwtsm, mxr, mmd, mhh, mou, T, top_k);
          ctx.sync();
          std::vector<double> ref_fp16(size_t(T) * M2);
          const float* py = static_cast<const float*>(bym.host_ptr());
          for (size_t i = 0; i < ref_fp16.size(); ++i) ref_fp16[i] = double(py[i]);
          const float ms_fp16 = bench_ms(ctx, [&] {
            std::memset(bym.host_ptr(), 0, size_t(T) * M2 * 4);
            k.moe_routed_prefill(ctx, bym, bxm, layer, bidsm, bwtsm, mxr, mmd, mhh, mou, T, top_k);
          }, 1, 3);

          std::memset(bym.host_ptr(), 0, size_t(T) * M2 * 4);
          setenv("DSV41_IU8_WMMA", "1", 1);
          k.moe_routed_prefill(ctx, bym, bxm, layer, bidsm, bwtsm, mxr, mmd, mhh, mou, T, top_k);
          ctx.sync();
          std::vector<double> got_iu8(size_t(T) * M2);
          for (size_t i = 0; i < got_iu8.size(); ++i) got_iu8[i] = double(py[i]);
          const float ms_iu8 = bench_ms(ctx, [&] {
            std::memset(bym.host_ptr(), 0, size_t(T) * M2 * 4);
            k.moe_routed_prefill(ctx, bym, bxm, layer, bidsm, bwtsm, mxr, mmd, mhh, mou, T, top_k);
          }, 1, 3);

          Metrics m_ivf = compare_f64(got_iu8, ref_fp16);
          const bool ok = std::isfinite(m_ivf.cos) && m_ivf.cos > 0.9995 && m_ivf.rel_l2 < 3e-2;
          if (!ok) ++fails;
          std::printf("[%s] [IU8 vs FP16] %-12s T=%-4d | IU8_vs_FP16 cos=%.6f rel=%.3e | FP16 %6.3f ms vs IU8 %6.3f ms | %.2fx\n",
                      ok ? "PASS" : "FAIL", "moe_routed", T,
                      m_ivf.cos, m_ivf.rel_l2, ms_fp16, ms_iu8,
                      ms_fp16 / std::max(ms_iu8, 1e-6f));
        }
      }
    }
    unsetenv("DSV41_IU8_WMMA");
  }

  std::printf("\n=== SUMMARY: fails=%d ===\n", fails);
  return fails == 0 ? 0 : 1;
}
