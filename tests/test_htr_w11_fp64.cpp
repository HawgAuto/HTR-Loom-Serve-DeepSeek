#include "hrx_ctx.hpp"
#include "htr_w11_kernels.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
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
    case 4: return s4;
    case 5: return s5;
    case 6: return s6;
    case 7: return s7;
    case 8: return s8;
    case 10: return s10;
    case 12: return s12;
    case 14: return s14;
    case 16: return s16;
    case 20: return s20;
    default: throw std::runtime_error("bad k4");
  }
}

double rdna24_cbscale_f64() {
  static double cb = 0.0;
  if (cb == 0.0) {
    double s = 0.0;
    for (uint32_t st = 0; st < 65536u; ++st) {
      uint32_t x = st * kGenA + kGenB;
      double v = double((x & 0xFFu) + ((x >> 8) & 0xFFu) +
                        ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu)) - 510.0;
      s += v * v;
    }
    cb = 1.0 / std::sqrt(s / 65536.0);
  }
  return cb;
}

double rdna24_val_f64(uint16_t st) {
  uint32_t x = uint32_t(st) * kGenA + kGenB;
  return double((x & 0xFFu) + ((x >> 8) & 0xFFu) +
                ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu)) - 510.0;
}

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
  uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
  uint32_t mant = uint32_t(h) & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x3FFu;
      u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint16_t f32_to_f16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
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

void fwht128_f64(double* x) {
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += len << 1) {
      for (int j = 0; j < len; ++j) {
        double a = x[i + j];
        double b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
  double inv = 1.0 / std::sqrt(128.0);
  for (int i = 0; i < 128; ++i) x[i] *= inv;
}

double sign_bit(const uint8_t* s8, int idx) {
  return ((s8[idx >> 3] >> (idx & 7)) & 1) ? -1.0 : 1.0;
}

void unpack_tile_f64(const int32_t* words, int k4, double out256[256]) {
  const int W = 2 * k4;
  const int NB = 64 * k4;
  const int* sched = k_sched_for(k4);
  const double cb = rdna24_cbscale_f64();
  auto get_bit = [&](int pos) -> uint32_t {
    int p = pos % NB;
    if (p < 0) p += NB;
    uint32_t u = static_cast<uint32_t>(words[p >> 5]);
    return (u >> (31 - (p & 31))) & 1u;
  };
  int end = 0;
  for (int t = 0; t < 256; ++t) {
    end += sched[t & 3];
    uint16_t st = 0;
    for (int b = 0; b < 16; ++b) {
      st = static_cast<uint16_t>((st << 1) | get_bit(end - 16 + b));
    }
    out256[t] = rdna24_val_f64(st) * cb;
  }
  (void)W;
}

// Original-basis W[M, N] = sv * Ho * (Q * scales) * Hi * su in FP64.
std::vector<double> dequant_w_f64(const int32_t* qw, const uint16_t* sc_f16,
                                  const uint8_t* su, const uint8_t* sv,
                                  int M, int N, int k4) {
  const int mt = M / 16;
  const int nt = N / 16;
  const int W = 2 * k4;
  std::vector<double> mat(size_t(M) * N, 0.0);
  double tile[256];
  for (int r = 0; r < mt; ++r) {
    for (int c = 0; c < nt; ++c) {
      unpack_tile_f64(qw + (size_t(r) * nt + c) * W, k4, tile);
      for (int tr = 0; tr < 16; ++tr) {
        int m = r * 16 + tr;
        double sm = double(f16_to_f32(sc_f16[m]));
        for (int tc = 0; tc < 16; ++tc) {
          mat[size_t(m) * N + (c * 16 + tc)] = tile[tr * 16 + tc] * sm;
        }
      }
    }
  }
  // Row-wise Hi
  for (int m = 0; m < M; ++m) {
    for (int n0 = 0; n0 < N; n0 += 128) fwht128_f64(&mat[size_t(m) * N + n0]);
  }
  // Col-wise Ho
  double col[128];
  for (int n = 0; n < N; ++n) {
    for (int m0 = 0; m0 < M; m0 += 128) {
      for (int i = 0; i < 128; ++i) col[i] = mat[size_t(m0 + i) * N + n];
      fwht128_f64(col);
      for (int i = 0; i < 128; ++i) mat[size_t(m0 + i) * N + n] = col[i];
    }
  }
  for (int m = 0; m < M; ++m) {
    double svm = sign_bit(sv, m);
    for (int n = 0; n < N; ++n) {
      mat[size_t(m) * N + n] *= svm * sign_bit(su, n);
    }
  }
  return mat;
}

// Fast exact FP64 forward pass for y[T, M] = x[T, N] @ W^T in rotated domain.
std::vector<double> linear_f64_via_rht(const std::vector<double>& x_f64,
                                       const int32_t* qw, const uint16_t* sc_f16,
                                       const uint8_t* su, const uint8_t* sv,
                                       int T, int M, int N, int k4) {
  const int mt = M / 16;
  const int nt = N / 16;
  const int W = 2 * k4;
  std::vector<double> xrot(size_t(T) * N);
  for (int t = 0; t < T; ++t) {
    for (int n = 0; n < N; ++n) xrot[size_t(t) * N + n] = x_f64[size_t(t) * N + n] * sign_bit(su, n);
    for (int n0 = 0; n0 < N; n0 += 128) fwht128_f64(&xrot[size_t(t) * N + n0]);
  }
  std::vector<double> y(size_t(T) * M, 0.0);
  double tile[256];
  for (int r = 0; r < mt; ++r) {
    for (int c = 0; c < nt; ++c) {
      unpack_tile_f64(qw + (size_t(r) * nt + c) * W, k4, tile);
      for (int t = 0; t < T; ++t) {
        const double* xt = &xrot[size_t(t) * N + c * 16];
        double* yt = &y[size_t(t) * M + r * 16];
        for (int tr = 0; tr < 16; ++tr) {
          double acc = 0.0;
          for (int tc = 0; tc < 16; ++tc) acc += tile[tr * 16 + tc] * xt[tc];
          yt[tr] += acc;
        }
      }
    }
  }
  for (int t = 0; t < T; ++t) {
    double* yt = &y[size_t(t) * M];
    for (int m = 0; m < M; ++m) yt[m] *= double(f16_to_f32(sc_f16[m]));
    for (int m0 = 0; m0 < M; m0 += 128) fwht128_f64(&yt[m0]);
    for (int m = 0; m < M; ++m) yt[m] *= sign_bit(sv, m);
  }
  return y;
}

struct Metrics {
  double cos = 0.0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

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
  std::printf("[%s] %-36s cos=%.8f rel_l2=%.3e max_abs=%.3e\n",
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

void fill_rand_bf16(std::vector<uint16_t>& dst, uint64_t seed, float scale = 0.5f) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.0f, scale);
  for (auto& v : dst) v = f32_to_bf16(nd(rng));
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

void load_linear_rows(const htr::ShardedSafetensors& st, const std::string& prefix,
                      int M_sub, int N, int k4,
                      std::vector<int32_t>& qw, std::vector<uint16_t>& sc,
                      std::vector<uint8_t>& su, std::vector<uint8_t>& sv) {
  const auto* eq = st.find(prefix + ".htr_qweight");
  const auto* es = st.find(prefix + ".htr_scales");
  const auto* eu = st.find(prefix + ".htr_su");
  const auto* ev = st.find(prefix + ".htr_sv");
  if (!eq || !es || !eu || !ev) throw std::runtime_error("missing tensor: " + prefix);
  int mt = M_sub / 16, nt = N / 16, W = 2 * k4;
  qw.resize(size_t(mt) * nt * W);
  sc.resize(M_sub);
  su.resize(N / 8);
  sv.resize(M_sub / 8);
  const auto& sp = st.shard_paths()[eq->shard_idx];
  pread_slice(sp, eq->file_offset, qw.data(), qw.size() * 4);
  pread_slice(sp, es->file_offset, sc.data(), sc.size() * 2);
  pread_slice(sp, eu->file_offset, su.data(), su.size());
  pread_slice(sp, ev->file_offset, sv.data(), sv.size());
}

}  // namespace

static void repack_htr_w11_to_wave32_soa_inplace(uint32_t* data, uint32_t mt, uint32_t nt, int k4) {
  constexpr uint32_t GM = 4u, GN = 8u;
  const uint32_t W = static_cast<uint32_t>(2 * k4);
  const uint32_t Pk = ((W & 3u) == 0u) ? 1u : 2u;
  const uint32_t Wg = W * Pk;
  const uint32_t nb = Wg >> 2;
  const uint32_t mg_words = GM * nt * W;
  const uint32_t st_words = nb << 7;
  const uint32_t row_words = nt * W;
  std::vector<uint32_t> tmp(mg_words);
  for (uint32_t mg = 0; mg < mt / GM; ++mg) {
    uint32_t* base = data + static_cast<size_t>(mg) * mg_words;
    for (uint32_t ng = 0; ng < nt / (GN * Pk); ++ng) {
      uint32_t* dst = tmp.data() + static_cast<size_t>(ng) * st_words;
      const uint32_t n0 = ng * (GN * Pk);
      for (uint32_t ml = 0; ml < GM; ++ml) {
        const uint32_t* srow = base + static_cast<size_t>(ml) * row_words + static_cast<size_t>(n0) * W;
        for (uint32_t nl = 0; nl < GN; ++nl) {
          const uint32_t lane = (ml << 3) | nl;
          const uint32_t* slane = srow + static_cast<size_t>(nl) * Wg;
          for (uint32_t b = 0; b < nb; ++b) {
            std::memcpy(dst + (b << 7) + (lane << 2), slane + (b << 2), 16u);
          }
        }
      }
    }
    std::memcpy(base, tmp.data(), static_cast<size_t>(mg_words) * sizeof(uint32_t));
  }
}

int main() {
  htr::HrxOptions opts;
  opts.enable_npu = false;
  auto ctx = htr::HrxContext::create(opts);
  dsv41::HtrW11Kernels k;
  k.init(ctx, "build");
  std::printf("Loaded HTR-W1.1 Loom kernels on %s (%s)\n",
              ctx.gpu_name().c_str(), ctx.gpu_arch().c_str());

  int fails = 0;

  // 1) rht128_bf16 (F16 and BF16 output)
  {
    constexpr int T = 4, N = 5120;
    std::vector<uint16_t> x_h(T * N);
    std::vector<uint8_t> su_h(N / 8);
    fill_rand_bf16(x_h, 101);
    std::mt19937_64 rng(102);
    for (auto& b : su_h) b = static_cast<uint8_t>(rng() & 0xFFu);

    auto bx = ctx.alloc_buffer(size_t(T) * N * 2, true, true);
    auto bsu = ctx.alloc_buffer(N / 8, true, true);
    auto bo_f16 = ctx.alloc_buffer(size_t(T) * N * 2, true, true);
    auto bo_bf16 = ctx.alloc_buffer(size_t(T) * N * 2, true, true);
    std::memcpy(bx.host_ptr(), x_h.data(), size_t(T) * N * 2);
    std::memcpy(bsu.host_ptr(), su_h.data(), N / 8);

    k.rht128_bf16(ctx, bo_f16, 0, bx, 0, bsu, 0, T, N, true);
    k.rht128_bf16(ctx, bo_bf16, 0, bx, 0, bsu, 0, T, N, false);
    ctx.sync();

    std::vector<double> ref(T * N), got_f16(T * N), got_bf16(T * N);
    const auto* pf = static_cast<const uint16_t*>(bo_f16.host_ptr());
    const auto* pb = static_cast<const uint16_t*>(bo_bf16.host_ptr());
    for (int t = 0; t < T; ++t) {
      for (int n = 0; n < N; ++n) {
        ref[t * N + n] = double(bf16_to_f32(x_h[t * N + n])) * sign_bit(su_h.data(), n);
        got_f16[t * N + n] = double(f16_to_f32(pf[t * N + n]));
        got_bf16[t * N + n] = double(bf16_to_f32(pb[t * N + n]));
      }
      for (int n0 = 0; n0 < N; n0 += 128) fwht128_f64(&ref[t * N + n0]);
    }
    if (!check_gate("rht128_bf16 (out_f16)", compare_f64(got_f16, ref), 0.99999, 2e-3)) ++fails;
    if (!check_gate("rht128_bf16 (out_bf16)", compare_f64(got_bf16, ref), 0.9999, 5e-3)) ++fails;
  }

  // Open real layer_00 dense & head & routed_moe safetensors
  const std::string dense0_path = std::string(kModelDir) + "/dense/layer_00.safetensors";
  const std::string head_path = std::string(kModelDir) + "/dense/head.safetensors";
  const std::string moe0_path = std::string(kModelDir) + "/routed_moe/layer_00.safetensors";
  auto st_dense = htr::ShardedSafetensors::open(dense0_path);
  auto st_head = htr::ShardedSafetensors::open(head_path);
  auto st_moe = htr::ShardedSafetensors::open(moe0_path);

  // Read routed_moe w13/w2 metadata
  const auto* m13_e = st_moe.find("layers.0.ffn.experts.w13.meta");
  const auto* m2_e = st_moe.find("layers.0.ffn.experts.w2.meta");
  std::vector<uint64_t> meta13_h(384 * 2), meta2_h(384 * 2);
  st_moe.read_tensor(*m13_e, meta13_h.data(), meta13_h.size() * 8);
  st_moe.read_tensor(*m2_e, meta2_h.data(), meta2_h.size() * 8);

  // Find one real expert for each k4 in {4, 5, 6, 8, 10}
  std::vector<int> real_eids;
  for (int tk : {4, 5, 6, 8, 10}) {
    int found = -1;
    for (int e = 0; e < 384; ++e) {
      if (int(meta13_h[e * 2 + 1] & 0xFFu) == tk) { found = e; break; }
    }
    if (found < 0) throw std::runtime_error("missing expert k4=" + std::to_string(tk));
    real_eids.push_back(found);
  }

  // 2) dequant_linear_bf16 across ALL 10 k4 values
  const std::array<int, 10> all_k4 = {4, 5, 6, 7, 8, 10, 12, 14, 16, 20};
  const auto* q13_e = st_moe.find("layers.0.ffn.experts.w13.qweight_pool");
  const auto* sc13_e = st_moe.find("layers.0.ffn.experts.w13.scales");
  const auto* su13_e = st_moe.find("layers.0.ffn.experts.w13.su");
  const auto* sv13_e = st_moe.find("layers.0.ffn.experts.w13.sv");
  std::vector<uint8_t> su13_h(640);
  st_moe.read_tensor(*su13_e, su13_h.data(), su13_h.size());

  for (int k4 : all_k4) {
    int M = 128, N = 256;
    std::vector<int32_t> qw;
    std::vector<uint16_t> sc;
    std::vector<uint8_t> su, sv;
    std::string label;
    if (k4 == 16) {
      N = 1280;
      load_linear_rows(st_dense, "layers.0.attn.wq_b", M, N, k4, qw, sc, su, sv);
      label = "dequant k4=16 (real wq_b)";
    } else if (k4 == 20) {
      N = 5120;
      load_linear_rows(st_dense, "layers.0.attn.wq_a", M, N, k4, qw, sc, su, sv);
      label = "dequant k4=20 (real wq_a)";
    } else if (k4 == 4 || k4 == 5 || k4 == 6 || k4 == 8 || k4 == 10) {
      N = 5120;
      int e = -1;
      for (int cand : real_eids) {
        if (int(meta13_h[cand * 2 + 1] & 0xFFu) == k4) { e = cand; break; }
      }
      uint64_t woff = meta13_h[e * 2 + 0];
      int mt = M / 16, nt = N / 16, W = 2 * k4;
      qw.resize(size_t(mt) * nt * W);
      sc.resize(M);
      su = su13_h;
      sv.resize(M / 8);
      pread_slice(moe0_path, q13_e->file_offset + woff * 4, qw.data(), qw.size() * 4);
      pread_slice(moe0_path, sc13_e->file_offset + size_t(e) * 4608 * 2, sc.data(), sc.size() * 2);
      pread_slice(moe0_path, sv13_e->file_offset + size_t(e) * 576, sv.data(), sv.size());
      label = "dequant k4=" + std::to_string(k4) + " (real moe e=" + std::to_string(e) + ")";
    } else {
      make_synth_htr(M, N, k4, 500 + k4, qw, sc, su, sv);
      label = "dequant k4=" + std::to_string(k4) + " (synth)";
    }
    auto lin = upload_linear(ctx, qw, sc, su, sv, M, N, k4);
    auto bdst = ctx.alloc_buffer(size_t(M) * N * 2, true, true);
    k.dequant_linear_bf16(ctx, bdst, lin.qweight, 0, lin.scales, 0, lin.su, 0, lin.sv, 0, M, N, k4);
    ctx.sync();
    auto ref = dequant_w_f64(qw.data(), sc.data(), su.data(), sv.data(), M, N, k4);
    std::vector<double> got(size_t(M) * N);
    const auto* dp = static_cast<const uint16_t*>(bdst.host_ptr());
    for (size_t i = 0; i < got.size(); ++i) got[i] = double(bf16_to_f32(dp[i]));
    if (!check_gate(label.c_str(), compare_f64(got, ref), 0.9999, 5e-3)) ++fails;
  }

  // 3) dense_linear (wq_a K5, wq_b K4 sub-rows, head K5 sub-rows) at T=1, 4, 16
  auto run_dense_test = [&](const char* name, const std::vector<int32_t>& qw,
                            const std::vector<uint16_t>& sc, const std::vector<uint8_t>& su,
                            const std::vector<uint8_t>& sv, int M, int N, int k4,
                            bool out_bf16, uint64_t seed) {
    auto lin = upload_linear(ctx, qw, sc, su, sv, M, N, k4);
    for (int T : {1, 4, 16}) {
      std::vector<uint16_t> x_h(size_t(T) * N);
      fill_rand_bf16(x_h, seed + T);
      std::vector<double> x_f64(size_t(T) * N);
      for (size_t i = 0; i < x_h.size(); ++i) x_f64[i] = double(bf16_to_f32(x_h[i]));
      auto bx = ctx.alloc_buffer(x_h.size() * 2, true, true);
      std::memcpy(bx.host_ptr(), x_h.data(), x_h.size() * 2);
      auto bsx = ctx.alloc_buffer(size_t(T) * N * 2, true, true);
      auto bsy = ctx.alloc_buffer(size_t(T) * M * 4, true, true);
      auto by = ctx.alloc_buffer(size_t(T) * M * (out_bf16 ? 2 : 4), true, true);
      k.dense_linear(ctx, by, 0, bx, 0, lin, bsx, bsy, T, out_bf16);
      ctx.sync();
      auto ref = linear_f64_via_rht(x_f64, qw.data(), sc.data(), su.data(), sv.data(), T, M, N, k4);
      std::vector<double> got(size_t(T) * M);
      if (out_bf16) {
        const auto* py = static_cast<const uint16_t*>(by.host_ptr());
        for (size_t i = 0; i < got.size(); ++i) got[i] = double(bf16_to_f32(py[i]));
      } else {
        const auto* py = static_cast<const float*>(by.host_ptr());
        for (size_t i = 0; i < got.size(); ++i) got[i] = double(py[i]);
      }
      std::string lbl = std::string(name) + " T=" + std::to_string(T);
      if (!check_gate(lbl.c_str(), compare_f64(got, ref), 0.9999, 5e-3)) ++fails;
    }
  };

  {
    std::vector<int32_t> qw; std::vector<uint16_t> sc; std::vector<uint8_t> su, sv;
    load_linear_rows(st_dense, "layers.0.attn.wq_a", 1280, 5120, 20, qw, sc, su, sv);
    run_dense_test("dense wq_a K5 [1280x5120]", qw, sc, su, sv, 1280, 5120, 20, true, 1000);
  }
  {
    std::vector<int32_t> qw; std::vector<uint16_t> sc; std::vector<uint8_t> su, sv;
    load_linear_rows(st_dense, "layers.0.attn.wq_b", 1024, 1280, 16, qw, sc, su, sv);
    run_dense_test("dense wq_b K4 [1024x1280]", qw, sc, su, sv, 1024, 1280, 16, true, 2000);
  }
  {
    std::vector<int32_t> qw; std::vector<uint16_t> sc; std::vector<uint8_t> su, sv;
    load_linear_rows(st_head, "head", 2048, 5120, 20, qw, sc, su, sv);
    run_dense_test("dense head K5 f32 [2048x5120]", qw, sc, su, sv, 2048, 5120, 20, false, 3000);
  }

  // 4) woa_8group (real layers.0.attn.wo_a.g0..7, K4 k4=16) at T=1, 4, 16
  {
    constexpr int M_g = 1024, N_g = 4096, k4 = 16;
    std::vector<int32_t> qw[8]; std::vector<uint16_t> sc[8];
    std::vector<uint8_t> su[8], sv[8];
    dsv41::HtrW11Linear w8[8];
    for (int g = 0; g < 8; ++g) {
      load_linear_rows(st_dense, "layers.0.attn.wo_a.g" + std::to_string(g),
                       M_g, N_g, k4, qw[g], sc[g], su[g], sv[g]);
      w8[g] = upload_linear(ctx, qw[g], sc[g], su[g], sv[g], M_g, N_g, k4);
    }
    for (int T : {1, 4, 16}) {
      std::vector<uint16_t> x_h(size_t(T) * 8 * N_g);
      fill_rand_bf16(x_h, 4000 + T);
      auto bx = ctx.alloc_buffer(x_h.size() * 2, true, true);
      std::memcpy(bx.host_ptr(), x_h.data(), x_h.size() * 2);
      auto by = ctx.alloc_buffer(size_t(T) * 8 * M_g * 2, true, true);
      auto bsx = ctx.alloc_buffer(size_t(T) * N_g * 2, true, true);
      auto bsy = ctx.alloc_buffer(size_t(T) * M_g * 4, true, true);
      k.woa_8group(ctx, by, bx, w8, bsx, bsy, T);
      ctx.sync();

      std::vector<double> ref(size_t(T) * 8 * M_g), got(size_t(T) * 8 * M_g);
      const auto* py = static_cast<const uint16_t*>(by.host_ptr());
      for (int g = 0; g < 8; ++g) {
        std::vector<double> xg(size_t(T) * N_g);
        for (int t = 0; t < T; ++t) {
          for (int n = 0; n < N_g; ++n) {
            xg[size_t(t) * N_g + n] = double(bf16_to_f32(x_h[(size_t(t) * 8 + g) * N_g + n]));
          }
        }
        auto yg = linear_f64_via_rht(xg, qw[g].data(), sc[g].data(), su[g].data(), sv[g].data(),
                                     T, M_g, N_g, k4);
        for (int t = 0; t < T; ++t) {
          for (int m = 0; m < M_g; ++m) {
            ref[(size_t(t) * 8 + g) * M_g + m] = yg[size_t(t) * M_g + m];
            got[(size_t(t) * 8 + g) * M_g + m] = double(bf16_to_f32(py[(size_t(t) * 8 + g) * M_g + m]));
          }
        }
      }
      std::string lbl = "woa_8group K4 T=" + std::to_string(T);
      if (!check_gate(lbl.c_str(), compare_f64(got, ref), 0.9999, 5e-3)) ++fails;
    }
  }

  // 5) moe_routed_decode (T=1, 4, top_k=6) & moe_routed_prefill (T=16, top_k=6)
  //    Packs 10 experts covering ALL 10 k4 rates: {4,5,6,8,10} REAL from layer_00 + {7,12,14,16,20} SYNTH
  {
    constexpr int E = 10, M13 = 4608, N13 = 5120, M2 = 5120, N2 = 2304;
    const int k4_list[E] = {4, 5, 6, 8, 10, 7, 12, 14, 16, 20};
    const auto* q2_e = st_moe.find("layers.0.ffn.experts.w2.qweight_pool");
    const auto* sc2_e = st_moe.find("layers.0.ffn.experts.w2.scales");
    const auto* su2_e = st_moe.find("layers.0.ffn.experts.w2.su");
    const auto* sv2_e = st_moe.find("layers.0.ffn.experts.w2.sv");

    std::vector<int32_t> pool13, pool2;
    std::vector<uint64_t> meta13(E * 2), meta2(E * 2);
    std::vector<uint16_t> sc13_all(size_t(E) * M13), sc2_all(size_t(E) * M2);
    std::vector<uint8_t> su2_all(size_t(E) * (N2 / 8));
    std::vector<uint8_t> sv13_all(size_t(E) * (M13 / 8)), sv2_all(size_t(E) * (M2 / 8));

    for (int e = 0; e < E; ++e) {
      int k4 = k4_list[e];
      size_t nw13 = size_t(M13 / 16) * (N13 / 16) * (2 * k4);
      size_t nw2 = size_t(M2 / 16) * (N2 / 16) * (2 * k4);
      uint64_t off13 = pool13.size();
      uint64_t off2 = pool2.size();
      pool13.resize(off13 + nw13);
      pool2.resize(off2 + nw2);
      meta13[e * 2 + 0] = off13;
      meta13[e * 2 + 1] = uint64_t(k4) | (1ull << 16);
      meta2[e * 2 + 0] = off2;
      meta2[e * 2 + 1] = uint64_t(k4);

      if (e < 5) {
        int re = real_eids[e];
        uint64_t ro13 = meta13_h[re * 2 + 0];
        uint64_t ro2 = meta2_h[re * 2 + 0];
        pread_slice(moe0_path, q13_e->file_offset + ro13 * 4, pool13.data() + off13, nw13 * 4);
        pread_slice(moe0_path, sc13_e->file_offset + size_t(re) * M13 * 2, sc13_all.data() + size_t(e) * M13, M13 * 2);
        pread_slice(moe0_path, sv13_e->file_offset + size_t(re) * (M13 / 8), sv13_all.data() + size_t(e) * (M13 / 8), M13 / 8);

        pread_slice(moe0_path, q2_e->file_offset + ro2 * 4, pool2.data() + off2, nw2 * 4);
        pread_slice(moe0_path, sc2_e->file_offset + size_t(re) * M2 * 2, sc2_all.data() + size_t(e) * M2, M2 * 2);
        pread_slice(moe0_path, su2_e->file_offset + size_t(re) * (N2 / 8), su2_all.data() + size_t(e) * (N2 / 8), N2 / 8);
        pread_slice(moe0_path, sv2_e->file_offset + size_t(re) * (M2 / 8), sv2_all.data() + size_t(e) * (M2 / 8), M2 / 8);
      } else {
        std::vector<int32_t> q13, q2; std::vector<uint16_t> s13, s2;
        std::vector<uint8_t> u13_tmp, v13, u2, v2;
        make_synth_htr(M13, N13, k4, 7000 + k4, q13, s13, u13_tmp, v13);
        make_synth_htr(M2, N2, k4, 8000 + k4, q2, s2, u2, v2);
        std::memcpy(pool13.data() + off13, q13.data(), nw13 * 4);
        std::memcpy(sc13_all.data() + size_t(e) * M13, s13.data(), M13 * 2);
        std::memcpy(sv13_all.data() + size_t(e) * (M13 / 8), v13.data(), M13 / 8);
        std::memcpy(pool2.data() + off2, q2.data(), nw2 * 4);
        std::memcpy(sc2_all.data() + size_t(e) * M2, s2.data(), M2 * 2);
        std::memcpy(su2_all.data() + size_t(e) * (N2 / 8), u2.data(), N2 / 8);
        std::memcpy(sv2_all.data() + size_t(e) * (M2 / 8), v2.data(), M2 / 8);
      }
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

    constexpr int top_k = 6;
    constexpr float swiglu_limit = 10.0f;
    constexpr float route_scale = 1.5f;
    for (int T : {1, 4, 16}) {
      std::vector<uint16_t> x_h(size_t(T) * N13);
      fill_rand_bf16(x_h, 9000 + T, 0.25f);
      std::vector<int32_t> ids(size_t(T) * top_k);
      std::vector<float> wts(size_t(T) * top_k);
      std::vector<float> y_init(size_t(T) * M2, 0.125f);
      for (int t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int s = 0; s < top_k; ++s) {
          ids[t * top_k + s] = (t * 3 + s) % E;
          wts[t * top_k + s] = 0.1f + 0.05f * float((t + s) % 5);
          sum += wts[t * top_k + s];
        }
        for (int s = 0; s < top_k; ++s) wts[t * top_k + s] /= sum;
      }

      auto bx = ctx.alloc_buffer(x_h.size() * 2, true, true);
      auto bids = ctx.alloc_buffer(ids.size() * 4, true, true);
      auto bwts = ctx.alloc_buffer(wts.size() * 4, true, true);
      auto by = ctx.alloc_buffer(y_init.size() * 4, true, true);
      auto bsxr = ctx.alloc_buffer(size_t(T) * N13 * 2, true, true);
      auto bmid = ctx.alloc_buffer(size_t(T) * top_k * M13 * 4, true, true);
      auto bh = ctx.alloc_buffer(size_t(T) * top_k * N2 * 2, true, true);
      auto bout = ctx.alloc_buffer(size_t(T) * top_k * M2 * 4, true, true);
      std::memcpy(bx.host_ptr(), x_h.data(), x_h.size() * 2);
      std::memcpy(bids.host_ptr(), ids.data(), ids.size() * 4);
      std::memcpy(bwts.host_ptr(), wts.data(), wts.size() * 4);
      std::memcpy(by.host_ptr(), y_init.data(), y_init.size() * 4);

      if (T <= 8) {
        k.moe_routed_decode(ctx, by, bx, layer, bids, bwts, bsxr, bmid, bh, bout,
                            T, top_k, swiglu_limit, route_scale);
      } else {
        k.moe_routed_prefill(ctx, by, bx, layer, bids, bwts, bsxr, bmid, bh, bout,
                             T, top_k, swiglu_limit, route_scale);
      }
      ctx.sync();

      // Exact FP64 reference (check all tokens for T<=4, or 4 sampled tokens spanning all 10 k4s for T=16)
      std::vector<double> got, ref;
      const auto* py = static_cast<const float*>(by.host_ptr());
      int t_step = (T == 16) ? 4 : 1;
      for (int t = 0; t < T; t += t_step) {
        std::vector<double> xt(N13);
        for (int n = 0; n < N13; ++n) xt[n] = double(bf16_to_f32(x_h[size_t(t) * N13 + n]));
        std::vector<double> acc(M2, double(y_init[size_t(t) * M2]));
        for (int s = 0; s < top_k; ++s) {
          int e = ids[t * top_k + s];
          double rw = double(wts[t * top_k + s]) * double(route_scale);
          int k4 = k4_list[e];
          auto mid = linear_f64_via_rht(xt,
                                        pool13.data() + meta13[e * 2 + 0],
                                        sc13_all.data() + size_t(e) * M13,
                                        su13_h.data(),
                                        sv13_all.data() + size_t(e) * (M13 / 8),
                                        1, M13, N13, k4);
          std::vector<double> h(N2);
          for (int i = 0; i < N2; ++i) {
            double g = std::min(mid[i], double(swiglu_limit));
            double u = std::clamp(mid[N2 + i], -double(swiglu_limit), double(swiglu_limit));
            h[i] = (g / (1.0 + std::exp(-g))) * u;
          }
          auto oe = linear_f64_via_rht(h,
                                       pool2.data() + meta2[e * 2 + 0],
                                       sc2_all.data() + size_t(e) * M2,
                                       su2_all.data() + size_t(e) * (N2 / 8),
                                       sv2_all.data() + size_t(e) * (M2 / 8),
                                       1, M2, N2, k4);
          for (int m = 0; m < M2; ++m) acc[m] += oe[m] * rw;
        }
        for (int m = 0; m < M2; ++m) {
          got.push_back(double(py[size_t(t) * M2 + m]));
          ref.push_back(acc[m]);
        }
      }
      std::string lbl = (T <= 8 ? "moe_routed_decode T=" : "moe_routed_prefill T=") + std::to_string(T);
      if (!check_gate(lbl.c_str(), compare_f64(got, ref), 0.9999, 5e-3)) ++fails;
    }

    // Step 9B: Direct T=512 c128_kswitch (blk=512) FP64 parity test across k4={4,5,6,8,10}.
    // Each of e=0..4 receives 198 pairs -> plan_gpu creates BOTH a cnt=128 chunk AND a cnt=70 chunk
    // x_per_slot=0 on w13, x_per_slot=1 on w2.
    {
      setenv("DSV41_IU8_MOE", "1", 1);
      constexpr int T = 1024, top_k = 2;
      const float swiglu_limit = 10.0f, route_scale = 1.5f;
      std::vector<uint16_t> x_h(size_t(T) * N13);
      fill_rand_bf16(x_h, 9128, 0.2f);
      std::vector<int32_t> ids(size_t(T) * top_k);
      std::vector<float> wts(size_t(T) * top_k);
      std::vector<float> y_init(size_t(T) * M2, 0.0f);
      // 198 pairs each for e=0..4 (990), 34 pairs for e=5 (total 1024); ensure distinct experts per token.
      std::vector<int> pool_pairs;
      pool_pairs.reserve(size_t(T) * top_k);
      for (int e = 0; e < 4; ++e)
        for (int c = 0; c < 454; ++c) pool_pairs.push_back(e);
      for (int c = 0; c < 198; ++c) pool_pairs.push_back(4);
      for (int c = 0; c < 34; ++c) pool_pairs.push_back(5);
      // Assign slot 0 from first half, slot 1 from second half with shift so ids[2t] != ids[2t+1].
      for (int t = 0; t < T; ++t) {
        int e0 = pool_pairs[t];
        int e1 = pool_pairs[T + ((t + 199) % T)];
        if (e1 == e0) e1 = (e0 + 1) % 6; // avoid rare collision in fallback check
        ids[t * top_k + 0] = e0;
        ids[t * top_k + 1] = e1;
      }
      // Guarantee exact 198 counts per e=0..4 with guaranteed e0!=e1 via cyclic stripe of length 512:
      {
        int rem[6] = {454, 454, 454, 454, 198, 34};
        int cur = 0;
        for (int t = 0; t < T; ++t) {
          for (int s = 0; s < 2; ++s) {
            int pick = -1;
            for (int ktry = 0; ktry < 6; ++ktry) {
              int cand = (cur + ktry) % 6;
              if (rem[cand] > 0 && (s == 0 || cand != ids[t * top_k + 0])) {
                pick = cand;
                break;
              }
            }
            if (pick < 0) {
              for (int cand = 0; cand < 6; ++cand) if (rem[cand] > 0) { pick = cand; break; }
            }
            ids[t * top_k + s] = pick;
            rem[pick]--;
            cur = (pick + 1) % 6;
          }
          wts[t * top_k + 0] = 0.6f;
          wts[t * top_k + 1] = 0.4f;
        }
      }
      // Confirm exact counts for e=0..4 are > 128 (so every k4 in {4,5,6,8,10} hits cnt=128 AND cnt>64 tail)
      int ecnt[6] = {0, 0, 0, 0, 0, 0};
      for (int32_t eid : ids) if (eid >= 0 && eid < 6) ecnt[eid]++;
      for (int e = 0; e < 5; ++e) {
        std::printf("  [c128_test] e=%d k4=%d cnt=%d (chunks: 128 + %d)\n", e, k4_list[e], ecnt[e], ecnt[e] - 128);
      }

      auto bx = ctx.alloc_buffer(x_h.size() * 2, true, true);
      auto bids = ctx.alloc_buffer(ids.size() * 4, true, true);
      auto bwts = ctx.alloc_buffer(wts.size() * 4, true, true);
      auto by = ctx.alloc_buffer(y_init.size() * 4, true, true);
      auto bsxr = ctx.alloc_buffer(size_t(T) * (N13 + 256), true, false);
      auto bmid = ctx.alloc_buffer(size_t(T) * top_k * M13 * 4, true, false);
      auto bh = ctx.alloc_buffer(size_t(T) * top_k * N2 * 2, true, false);
      auto bout = ctx.alloc_buffer(size_t(T) * top_k * M2 * 4, true, false);
      std::memcpy(bx.host_ptr(), x_h.data(), x_h.size() * 2);
      std::memcpy(bids.host_ptr(), ids.data(), ids.size() * 4);
      std::memcpy(bwts.host_ptr(), wts.data(), wts.size() * 4);

      // Build FP64 ref for 10 sampled tokens spanning cnt=128 and tail chunks
      std::vector<int> sample_t = {0, 1, 2, 10, 64, 128, 255, 384, 490, 511};
      std::vector<double> ref;
      for (int t : sample_t) {
        std::vector<double> xt(N13);
        for (int n = 0; n < N13; ++n) xt[n] = double(bf16_to_f32(x_h[size_t(t) * N13 + n]));
        std::vector<double> acc(M2, 0.0);
        for (int s = 0; s < top_k; ++s) {
          int e = ids[t * top_k + s];
          double rw = double(wts[t * top_k + s]) * double(route_scale);
          int k4 = k4_list[e];
          auto mid = linear_f64_via_rht(xt,
                                        pool13.data() + meta13[e * 2 + 0],
                                        sc13_all.data() + size_t(e) * M13,
                                        su13_h.data(),
                                        sv13_all.data() + size_t(e) * (M13 / 8),
                                        1, M13, N13, k4);
          std::vector<double> h(N2);
          for (int i = 0; i < N2; ++i) {
            double g = std::min(mid[i], double(swiglu_limit));
            double u = std::clamp(mid[N2 + i], -double(swiglu_limit), double(swiglu_limit));
            h[i] = (g / (1.0 + std::exp(-g))) * u;
          }
          auto oe = linear_f64_via_rht(h,
                                       pool2.data() + meta2[e * 2 + 0],
                                       sc2_all.data() + size_t(e) * M2,
                                       su2_all.data() + size_t(e) * (N2 / 8),
                                       sv2_all.data() + size_t(e) * (M2 / 8),
                                       1, M2, N2, k4);
          for (int m = 0; m < M2; ++m) acc[m] += oe[m] * rw;
        }
        for (int m = 0; m < M2; ++m) ref.push_back(acc[m]);
      }

      // w13 + w2: tests c128_kswitch blk=512 with BOTH x_per_slot=0 AND x_per_slot=1
      std::memset(by.host_ptr(), 0, y_init.size() * 4);
      k.moe_routed_prefill(ctx, by, bx, layer, bids, bwts, bsxr, bmid, bh, bout,
                           T, top_k, swiglu_limit, route_scale, /*overwrite_y=*/true);
      ctx.sync();
      {
        std::vector<double> got;
        const auto* py = static_cast<const float*>(by.host_ptr());
        for (int t : sample_t)
          for (int m = 0; m < M2; ++m) got.push_back(double(py[size_t(t) * M2 + m]));
        if (!check_gate("moe_c128_w512 (x_per_slot=0+1) T=1024", compare_f64(got, ref), 0.999, 5e-2)) ++fails;
      }
    }
    // Packed-layout MoE: real experts at k4 4/5/6/8/10, synthetic 7 and (w2 only) 12.
    {
      constexpr int EE = 7, T = 2048, top_k = 2; const float lim = 10.0f, rs = 1.5f;
      auto p13 = pool13; auto p2 = pool2; auto m13 = meta13; auto m2 = meta2;
      m13[6 * 2] = meta13[5 * 2]; m13[6 * 2 + 1] = meta13[5 * 2 + 1];  // w13 has no k4=12
      const int kk13[EE] = {4, 5, 6, 8, 10, 7, 7}, kk2[EE] = {4, 5, 6, 8, 10, 7, 12};
      for (int e = 0; e < EE; ++e) {
        if (e != 6) repack_htr_w11_to_wave32_soa_inplace(reinterpret_cast<uint32_t*>(p13.data() + m13[e * 2]), M13 / 16, N13 / 16, kk13[e]);
        repack_htr_w11_to_wave32_soa_inplace(reinterpret_cast<uint32_t*>(p2.data() + m2[e * 2]), M2 / 16, N2 / 16, kk2[e]);
      }
      std::memcpy(layer.w13.qweight_pool.host_ptr(), p13.data(), p13.size() * 4);
      std::memcpy(layer.w2.qweight_pool.host_ptr(), p2.data(), p2.size() * 4);
      std::memcpy(layer.w13.meta.host_ptr(), m13.data(), m13.size() * 8);
      layer.w13.is_soa = layer.w2.is_soa = true;
      auto bx = ctx.alloc_buffer(size_t(T) * N13 * 2, true, true);
      auto bids = ctx.alloc_buffer(size_t(T) * top_k * 4, true, true), bwts = ctx.alloc_buffer(size_t(T) * top_k * 4, true, true);
      auto by = ctx.alloc_buffer(size_t(T) * M2 * 4, true, true);
      auto bsxr = ctx.alloc_buffer(size_t(T) * (N13 + 256) * 2, true, false);
      auto bmid = ctx.alloc_buffer(size_t(T) * top_k * M13 * 4, true, false);
      auto bh = ctx.alloc_buffer(size_t(T) * top_k * N2 * 2, true, false);
      auto bout = ctx.alloc_buffer(size_t(T) * top_k * M2 * 4, true, false);
      const int cnts[EE] = {1000, 800, 700, 577, 576, 300, 143};
      std::vector<double> all_ref, all_got[2]; double worst[2] = {0, 0};
      const char* names[2] = {"INT8", "FP16"}; const char* mode[2] = {"1", "0"};
      std::vector<double> ke[2], kr[2]; for (int m = 0; m < 2; ++m) { ke[m].assign(EE, 0); kr[m].assign(EE, 0); }
      for (int rot = 0; rot < EE; ++rot) {
        std::vector<int32_t> pairs, ids(size_t(T) * top_k); std::vector<float> wts(size_t(T) * top_k);
        for (int e = 0; e < EE; ++e) for (int c = 0; c < cnts[(e + rot) % EE]; ++c) pairs.push_back(e);
        std::vector<int> perm(T); for (int t = 0; t < T; ++t) perm[t] = t;
        std::mt19937 rg(500 + rot); std::shuffle(perm.begin(), perm.end(), rg);
        for (int t = 0; t < T; ++t) { ids[perm[t] * 2] = pairs[t]; ids[perm[t] * 2 + 1] = pairs[T + t]; wts[t * 2] = 0.6f; wts[t * 2 + 1] = 0.4f; }
        std::vector<uint16_t> x_h(size_t(T) * N13); fill_rand_bf16(x_h, 9300 + rot, 0.2f);
        std::memcpy(bx.host_ptr(), x_h.data(), x_h.size() * 2);
        std::memcpy(bids.host_ptr(), ids.data(), ids.size() * 4); std::memcpy(bwts.host_ptr(), wts.data(), wts.size() * 4);
        std::vector<int> st;  // first and last token of each expert: full group and tail group
        for (int e = 0; e < EE; ++e) { int f = -1, l = -1; for (int t = 0; t < T; ++t) if (ids[t * 2] == e || ids[t * 2 + 1] == e) { if (f < 0) f = t; l = t; } st.push_back(f); st.push_back(l); }
        std::vector<double> ref(st.size() * M2, 0.0);
        for (int q = 0; q < int(st.size()); ++q) {
          const int t = st[q]; std::vector<double> xt(N13);
          for (int n = 0; n < N13; ++n) xt[n] = double(bf16_to_f32(x_h[size_t(t) * N13 + n]));
          for (int s = 0; s < top_k; ++s) {
            const int e = ids[t * 2 + s]; const double rw = double(wts[t * 2 + s]) * double(rs);
            auto mid = linear_f64_via_rht(xt, pool13.data() + m13[e * 2], sc13_all.data() + size_t(e) * M13, su13_h.data(), sv13_all.data() + size_t(e) * (M13 / 8), 1, M13, N13, kk13[e]);
            std::vector<double> h(N2);
            for (int i = 0; i < N2; ++i) { double g = std::min(mid[i], double(lim)), u = std::clamp(mid[N2 + i], -double(lim), double(lim)); h[i] = (g / (1.0 + std::exp(-g))) * u; }
            auto oe = linear_f64_via_rht(h, pool2.data() + meta2[e * 2], sc2_all.data() + size_t(e) * M2, su2_all.data() + size_t(e) * (N2 / 8), sv2_all.data() + size_t(e) * (M2 / 8), 1, M2, N2, kk2[e]);
            for (int m = 0; m < M2; ++m) ref[size_t(q) * M2 + m] += oe[m] * rw;
          }
        }
        all_ref.insert(all_ref.end(), ref.begin(), ref.end());
        for (int a = 0; a < 2; ++a) {
          setenv("DSV41_IU8_MOE", mode[a], 1); std::memset(by.host_ptr(), 0, size_t(T) * M2 * 4);
          k.moe_routed_prefill(ctx, by, bx, layer, bids, bwts, bsxr, bmid, bh, bout, T, top_k, lim, rs, true); ctx.sync();
          const float* py = static_cast<const float*>(by.host_ptr());
          for (int q = 0; q < int(st.size()); ++q) {
            double e2 = 0, r2 = 0;
            for (int m = 0; m < M2; ++m) { const double g = py[size_t(st[q]) * M2 + m], r = ref[size_t(q) * M2 + m]; all_got[a].push_back(g); e2 += (g - r) * (g - r); r2 += r * r; }
            const double rl = std::sqrt(e2 / r2); worst[a] = std::max(worst[a], std::isfinite(rl) ? rl : 1e9); ke[a][q / 2] += e2; kr[a][q / 2] += r2;
          }
        }
      }
      for (int a = 0; a < 2; ++a) {
        if (!check_gate((std::string("packed MoE ") + names[a]).c_str(), compare_f64(all_got[a], all_ref), 0.999, a ? 5e-3 : 5e-2)) ++fails;
        std::printf("  worst token %.3e | by w2 k4:", worst[a]); for (int e = 0; e < EE; ++e) std::printf(" k%d %.2e", kk2[e], std::sqrt(ke[a][e] / kr[a][e])); std::puts("");
      }

      // Groups of 1 to 6 tokens at every k4. 64 tokens alone, then 16 copies of them: groups 16 times larger use other
      // kernels, and every copy must match the first run bit for bit.
      setenv("DSV41_IU8_MOE", "0", 1);
      {
        constexpr int S = 64, R = 16; std::vector<double> got, want; size_t diff = 0;
        for (int rot = 0; rot < 2 * EE; ++rot) {
          const int small[2][EE] = {{1, 2, 3, 4, 5, 49, 64}, {2, 3, 4, 5, 6, 44, 64}};
          std::vector<int32_t> pairs, ids(size_t(S) * top_k); std::vector<float> wts(size_t(S) * top_k); std::vector<int> cnt(EE);
          for (int e = 0; e < EE; ++e) { cnt[e] = small[rot / EE][(e + rot) % EE]; pairs.insert(pairs.end(), size_t(cnt[e]), e); }
          for (int t = 0; t < S; ++t) { const int q = (t * 37) % S; ids[q * 2] = pairs[t]; ids[q * 2 + 1] = pairs[S + t]; wts[t * 2] = 0.6f; wts[t * 2 + 1] = 0.4f; }
          std::vector<uint16_t> x_h(size_t(S) * N13); fill_rand_bf16(x_h, 9500 + rot, 0.2f);
          std::vector<float> first;
          for (int copies : {1, R}) {
            for (int c = 0; c < copies; ++c) {
              std::memcpy(static_cast<uint16_t*>(bx.host_ptr()) + size_t(c) * S * N13, x_h.data(), x_h.size() * 2);
              std::memcpy(static_cast<int32_t*>(bids.host_ptr()) + size_t(c) * S * top_k, ids.data(), ids.size() * 4);
              std::memcpy(static_cast<float*>(bwts.host_ptr()) + size_t(c) * S * top_k, wts.data(), wts.size() * 4);
            }
            std::memset(by.host_ptr(), 0, size_t(copies) * S * M2 * 4);
            k.moe_routed_prefill(ctx, by, bx, layer, bids, bwts, bsxr, bmid, bh, bout, copies * S, top_k, lim, rs, true); ctx.sync();
            const float* py = static_cast<const float*>(by.host_ptr());
            if (copies == 1) first.assign(py, py + size_t(S) * M2);
            else for (int c = 0; c < copies; ++c) for (size_t i = 0; i < first.size(); ++i) diff += std::memcmp(&first[i], &py[size_t(c) * first.size() + i], 4) != 0;
          }
          for (int t = 0; t < S; ++t) {
            if (std::min(cnt[ids[t * 2]], cnt[ids[t * 2 + 1]]) > 6) continue;
            std::vector<double> xt(N13), acc(M2, 0.0); for (int n = 0; n < N13; ++n) xt[n] = double(bf16_to_f32(x_h[size_t(t) * N13 + n]));
            for (int s = 0; s < top_k; ++s) {
              const int e = ids[t * 2 + s]; const double rw = double(wts[t * 2 + s]) * double(rs);
              auto mid = linear_f64_via_rht(xt, pool13.data() + m13[e * 2], sc13_all.data() + size_t(e) * M13, su13_h.data(), sv13_all.data() + size_t(e) * (M13 / 8), 1, M13, N13, kk13[e]);
              std::vector<double> h(N2);
              for (int i = 0; i < N2; ++i) { double g = std::min(mid[i], double(lim)), u = std::clamp(mid[N2 + i], -double(lim), double(lim)); h[i] = (g / (1.0 + std::exp(-g))) * u; }
              auto oe = linear_f64_via_rht(h, pool2.data() + meta2[e * 2], sc2_all.data() + size_t(e) * M2, su2_all.data() + size_t(e) * (N2 / 8), sv2_all.data() + size_t(e) * (M2 / 8), 1, M2, N2, kk2[e]);
              for (int m = 0; m < M2; ++m) acc[m] += oe[m] * rw;
            }
            for (int m = 0; m < M2; ++m) { got.push_back(first[size_t(t) * M2 + m]); want.push_back(acc[m]); }
          }
        }
        if (!check_gate("packed MoE FP16, groups of 1-6 tokens", compare_f64(got, want), 0.999, 5e-3)) ++fails;
        std::printf("[%s] same token in small and large MoE groups: %zu values differ\n", diff ? "FAIL" : "PASS", diff); if (diff) ++fails;
      }
      unsetenv("DSV41_IU8_MOE");
    }
  }

  // Step 5C: Direct FP64 parity verification for ALL 3 t256_iu8 kernels (k16, k20, woa8_k16).
  // Each case runs INT8, then FP16 (packed weights for k16, as the engine loads them).
  for (const bool fp : {false, true}) {
  setenv("DSV41_IU8_DENSE", fp ? "0" : "1", 1);
  const std::string tag = fp ? "t256_f16" : "t256_iu8";
  const double tol = fp ? 5e-3 : 5e-2;
  // The first few tokens alone run with smaller token blocks. They must match the long run bit for bit.
  auto same_alone = [&](const char* what, const htr::HrxBuffer& y, size_t row_bytes, auto run) {
    if (!fp) return;
    const std::vector<uint8_t> want(static_cast<const uint8_t*>(y.host_ptr()), static_cast<const uint8_t*>(y.host_ptr()) + 300 * row_bytes);
    size_t diff = 0;
    for (int n : {49, 64, 100, 129, 200, 256, 300}) {
      std::memset(y.host_ptr(), 0, size_t(n) * row_bytes); run(n); ctx.sync();
      const auto* g = static_cast<const uint8_t*>(y.host_ptr()); for (size_t i = 0; i < size_t(n) * row_bytes; ++i) diff += g[i] != want[i];
    }
    std::printf("[%s] %s: 49 to 300 tokens alone vs in a long prompt, %zu bytes differ\n", diff ? "FAIL" : "PASS", what, diff); if (diff) ++fails;
  };
  {
    // 1) htr_w11_qraw_wmma_t256_iu8_k20: wq_a [1280 x 5120] at T=4096 (16*10 = 160 WGs >= 160)
    const int M = 1280, N = 5120, k4 = 20, T = 4096;
    std::vector<int32_t> qw; std::vector<uint16_t> sc; std::vector<uint8_t> su, sv;
    load_linear_rows(st_dense, "layers.0.attn.wq_a", M, N, k4, qw, sc, su, sv);
    dsv41::HtrW11Linear w; w.M = M; w.N = N; w.k4 = k4;
    w.qweight = ctx.alloc_buffer(qw.size() * 4, true, true);
    w.scales  = ctx.alloc_buffer(sc.size() * 2, true, true);
    w.su      = ctx.alloc_buffer(su.size(), true, true);
    w.sv      = ctx.alloc_buffer(sv.size(), true, true);
    std::memcpy(w.qweight.host_ptr(), qw.data(), qw.size() * 4);
    std::memcpy(w.scales.host_ptr(),  sc.data(), sc.size() * 2);
    std::memcpy(w.su.host_ptr(),      su.data(), su.size());
    std::memcpy(w.sv.host_ptr(),      sv.data(), sv.size());
    std::vector<uint16_t> x_h(size_t(T) * N);
    fill_rand_bf16(x_h, 5520, 0.25f);
    auto bx  = ctx.alloc_buffer(x_h.size() * 2, true, true);
    auto by  = ctx.alloc_buffer(size_t(T) * M * 2, true, true);
    auto bsx = ctx.alloc_buffer(size_t(T) * N * 2, true, false);
    auto bsy = ctx.alloc_buffer(64, true, false);
    std::memcpy(bx.host_ptr(), x_h.data(), x_h.size() * 2);
    k.dense_linear(ctx, by, 0, bx, 0, w, bsx, bsy, T, true);
    ctx.sync();
    std::vector<int> sample_t = {0, 127, 128, 255, 256, 3967, 4095};
    std::vector<double> xs(sample_t.size() * N);
    for (size_t i = 0; i < sample_t.size(); ++i)
      for (int n = 0; n < N; ++n) xs[i * N + n] = double(bf16_to_f32(x_h[size_t(sample_t[i]) * N + n]));
    auto ref = linear_f64_via_rht(xs, qw.data(), sc.data(), su.data(), sv.data(), int(sample_t.size()), M, N, k4);
    std::vector<double> got(sample_t.size() * M);
    const auto* py = static_cast<const uint16_t*>(by.host_ptr());
    for (size_t i = 0; i < sample_t.size(); ++i)
      for (int m = 0; m < M; ++m) got[i * M + m] = double(bf16_to_f32(py[size_t(sample_t[i]) * M + m]));
    if (!check_gate((tag + " k20 wq_a [1280x5120] T=4096").c_str(), compare_f64(got, ref), 0.9999, tol)) ++fails;
    same_alone("wq_a", by, size_t(M) * 2, [&](int n) { k.dense_linear(ctx, by, 0, bx, 0, w, bsx, bsy, n, true); });
  }
  {
    // 2) htr_w11_qraw_wmma_t256_iu8_k16: wq_b [5120 x 1280] at T=1024 (4*40 = 160 WGs >= 160)
    const int M = 5120, N = 1280, k4 = 16, T = 1024;
    std::vector<int32_t> qw; std::vector<uint16_t> sc; std::vector<uint8_t> su, sv;
    load_linear_rows(st_dense, "layers.0.attn.wq_b", M, N, k4, qw, sc, su, sv);
    dsv41::HtrW11Linear w; w.M = M; w.N = N; w.k4 = k4;
    w.qweight = ctx.alloc_buffer(qw.size() * 4, true, true);
    w.scales  = ctx.alloc_buffer(sc.size() * 2, true, true);
    w.su      = ctx.alloc_buffer(su.size(), true, true);
    w.sv      = ctx.alloc_buffer(sv.size(), true, true);
    std::memcpy(w.qweight.host_ptr(), qw.data(), qw.size() * 4);
    if (fp) { repack_htr_w11_to_wave32_soa_inplace(static_cast<uint32_t*>(w.qweight.host_ptr()), M / 16, N / 16, k4); w.is_soa = true; }
    std::memcpy(w.scales.host_ptr(),  sc.data(), sc.size() * 2);
    std::memcpy(w.su.host_ptr(),      su.data(), su.size());
    std::memcpy(w.sv.host_ptr(),      sv.data(), sv.size());
    std::vector<uint16_t> x_h(size_t(T) * N);
    fill_rand_bf16(x_h, 5516, 0.25f);
    auto bx  = ctx.alloc_buffer(x_h.size() * 2, true, true);
    auto by_b = ctx.alloc_buffer(size_t(T) * M * 2, true, true);
    auto by_f = ctx.alloc_buffer(size_t(T) * M * 4, true, true);
    auto bsx = ctx.alloc_buffer(size_t(T) * N * 2, true, false);
    auto bsy = ctx.alloc_buffer(64, true, false);
    std::memcpy(bx.host_ptr(), x_h.data(), x_h.size() * 2);
    k.dense_linear(ctx, by_b, 0, bx, 0, w, bsx, bsy, T, true);
    k.dense_linear(ctx, by_f, 0, bx, 0, w, bsx, bsy, T, false);
    ctx.sync();
    std::vector<int> sample_t = {0, 127, 128, 255, 511, 768, 1023};
    std::vector<double> xs(sample_t.size() * N);
    for (size_t i = 0; i < sample_t.size(); ++i)
      for (int n = 0; n < N; ++n) xs[i * N + n] = double(bf16_to_f32(x_h[size_t(sample_t[i]) * N + n]));
    auto ref = linear_f64_via_rht(xs, qw.data(), sc.data(), su.data(), sv.data(), int(sample_t.size()), M, N, k4);
    std::vector<double> got_b(sample_t.size() * M), got_f(sample_t.size() * M);
    const auto* pyb = static_cast<const uint16_t*>(by_b.host_ptr());
    const auto* pyf = static_cast<const float*>(by_f.host_ptr());
    for (size_t i = 0; i < sample_t.size(); ++i) {
      for (int m = 0; m < M; ++m) {
        got_b[i * M + m] = double(bf16_to_f32(pyb[size_t(sample_t[i]) * M + m]));
        got_f[i * M + m] = double(pyf[size_t(sample_t[i]) * M + m]);
      }
    }
    if (!check_gate((tag + " k16 bf16 [5120x1280] T=1024").c_str(), compare_f64(got_b, ref), 0.9999, tol)) ++fails;
    if (!check_gate((tag + " k16 f32  [5120x1280] T=1024").c_str(), compare_f64(got_f, ref), 0.9999, tol)) ++fails;
    same_alone("wq_b bf16", by_b, size_t(M) * 2, [&](int n) { k.dense_linear(ctx, by_b, 0, bx, 0, w, bsx, bsy, n, true); });
    same_alone("wq_b f32", by_f, size_t(M) * 4, [&](int n) { k.dense_linear(ctx, by_f, 0, bx, 0, w, bsx, bsy, n, false); });
  }
  {
    // 3) htr_w11_woa8_qraw_wmma_t256_iu8_k16: [8 x 1024 x 4096] at T=768 (3*8*8 = 192 WGs >= 160)
    constexpr int G = 8, Mg = 1024, Ng = 4096, k4 = 16, T = 768;
    const int Nt = Ng / 16, Mt = Mg / 16;
    const size_t qw_g_elems = size_t(Mt) * Nt * (2 * k4);
    const size_t sc_g_elems = Mg;
    const size_t su_g_elems = Ng / 8;
    const size_t sv_g_elems = Mg / 8;
    std::vector<int32_t> qwa(G * qw_g_elems);
    std::vector<uint16_t> sca(G * sc_g_elems);
    std::vector<uint8_t> sua(G * su_g_elems), sva(G * sv_g_elems);
    for (int g = 0; g < G; ++g) {
      std::vector<int32_t> qwg; std::vector<uint16_t> scg; std::vector<uint8_t> sug, svg;
      load_linear_rows(st_dense, "layers.0.attn.wo_a.g" + std::to_string(g), Mg, Ng, k4, qwg, scg, sug, svg);
      std::memcpy(qwa.data() + g * qw_g_elems, qwg.data(), qw_g_elems * 4);
      std::memcpy(sca.data() + g * sc_g_elems, scg.data(), sc_g_elems * 2);
      std::memcpy(sua.data() + g * su_g_elems, sug.data(), su_g_elems);
      std::memcpy(sva.data() + g * sv_g_elems, svg.data(), sv_g_elems);
    }
    dsv41::HtrW11Woa8Packed wp; wp.M_g = Mg; wp.N_g = Ng; wp.k4 = k4;
    wp.group_qw_bytes = qw_g_elems * 4;
    wp.group_sc_bytes = sc_g_elems * 2;
    wp.group_su_bytes = su_g_elems;
    wp.group_sv_bytes = sv_g_elems;
    wp.qweight = ctx.alloc_buffer(qwa.size() * 4, true, true);
    wp.scales  = ctx.alloc_buffer(sca.size() * 2, true, true);
    wp.su      = ctx.alloc_buffer(sua.size(), true, true);
    wp.sv      = ctx.alloc_buffer(sva.size(), true, true);
    std::memcpy(wp.qweight.host_ptr(), qwa.data(), qwa.size() * 4);
    if (fp) {
      for (int g = 0; g < G; ++g)
        repack_htr_w11_to_wave32_soa_inplace(static_cast<uint32_t*>(wp.qweight.host_ptr()) + g * qw_g_elems, Mt, Nt, k4);
      wp.is_soa = true;
    }
    std::memcpy(wp.scales.host_ptr(),  sca.data(), sca.size() * 2);
    std::memcpy(wp.su.host_ptr(),      sua.data(), sua.size());
    std::memcpy(wp.sv.host_ptr(),      sva.data(), sva.size());
    std::vector<uint16_t> x_h(size_t(T) * G * Ng);
    fill_rand_bf16(x_h, 5588, 0.25f);
    auto bx  = ctx.alloc_buffer(x_h.size() * 2, true, true);
    auto by  = ctx.alloc_buffer(size_t(T) * G * Mg * 2, true, true);
    auto bsx = ctx.alloc_buffer(size_t(T) * G * Ng * 2, true, false);
    auto bsy = ctx.alloc_buffer(64, true, false);
    std::memcpy(bx.host_ptr(), x_h.data(), x_h.size() * 2);
    k.woa_8group_packed(ctx, by, bx, wp, bsx, bsy, T);
    ctx.sync();
    std::vector<int> sample_t = {0, 127, 128, 255, 511, 767};
    std::vector<double> got, ref;
    const auto* py = static_cast<const uint16_t*>(by.host_ptr());
    for (int g : {0, 7}) {
      std::vector<double> xs(sample_t.size() * Ng);
      for (size_t i = 0; i < sample_t.size(); ++i)
        for (int n = 0; n < Ng; ++n)
          xs[i * Ng + n] = double(bf16_to_f32(x_h[size_t(sample_t[i]) * G * Ng + size_t(g) * Ng + n]));
      auto rg = linear_f64_via_rht(xs, qwa.data() + g * qw_g_elems, sca.data() + g * sc_g_elems,
                                   sua.data() + g * su_g_elems, sva.data() + g * sv_g_elems,
                                   int(sample_t.size()), Mg, Ng, k4);
      for (size_t i = 0; i < sample_t.size(); ++i) {
        for (int m = 0; m < Mg; ++m) {
          got.push_back(double(bf16_to_f32(py[size_t(sample_t[i]) * G * Mg + size_t(g) * Mg + m])));
          ref.push_back(rg[i * Mg + m]);
        }
      }
    }
    if (!check_gate((tag + " woa8 k16 [8x1024x4096] T=768").c_str(), compare_f64(got, ref), 0.9999, tol)) ++fails;
    same_alone("wo_a", by, size_t(G) * Mg * 2, [&](int n) { k.woa_8group_packed(ctx, by, bx, wp, bsx, bsy, n); });

    // Step 7A: Direct FP64 parity for woa_8group_packed_inv_rope (T=256, start_pos=137)
    {
      constexpr int Tr = 256, SP = 137, HD = 512, RD = 64, HPG = Ng / HD;
      std::vector<uint16_t> xr_h(size_t(Tr) * G * Ng);
      fill_rand_bf16(xr_h, 7799, 0.25f);
      std::vector<float> rcos(size_t(SP + Tr) * (RD / 2)), rsin(size_t(SP + Tr) * (RD / 2));
      for (int p = 0; p < SP + Tr; ++p) {
        for (int i = 0; i < RD / 2; ++i) {
          double ang = double(p) * std::pow(10000.0, -double(2 * i) / double(RD));
          rcos[size_t(p) * (RD / 2) + i] = float(std::cos(ang));
          rsin[size_t(p) * (RD / 2) + i] = float(std::sin(ang));
        }
      }
      auto bxr = ctx.alloc_buffer(xr_h.size() * 2, true, true);
      auto byr = ctx.alloc_buffer(size_t(Tr) * G * Mg * 2, true, true);
      auto bsxr = ctx.alloc_buffer(size_t(Tr) * G * (Ng + 256) * 2, true, false);
      auto bcos = ctx.alloc_buffer(rcos.size() * 4, true, true);
      auto bsin = ctx.alloc_buffer(rsin.size() * 4, true, true);
      std::memcpy(bxr.host_ptr(), xr_h.data(), xr_h.size() * 2);
      std::memcpy(bcos.host_ptr(), rcos.data(), rcos.size() * 4);
      std::memcpy(bsin.host_ptr(), rsin.data(), rsin.size() * 4);
      k.woa_8group_packed_inv_rope(ctx, byr, bxr, wp, bsxr, bsy, bcos, bsin, Tr, SP);
      ctx.sync();
      std::vector<int> st_r = {0, 63, 128, 255};
      std::vector<double> got_r, ref_r;
      const auto* pyr = static_cast<const uint16_t*>(byr.host_ptr());
      for (int g : {0, 7}) {
        std::vector<double> xs(st_r.size() * Ng);
        for (size_t i = 0; i < st_r.size(); ++i) {
          int t = st_r[i];
          int pos = SP + t;
          for (int h = 0; h < HPG; ++h) {
            for (int d = 0; d < HD - RD; ++d) {
              xs[i * Ng + h * HD + d] = double(bf16_to_f32(xr_h[size_t(t) * G * Ng + size_t(g) * Ng + h * HD + d]));
            }
            for (int q = 0; q < RD / 2; ++q) {
              int d0 = HD - RD + 2 * q;
              double x0 = double(bf16_to_f32(xr_h[size_t(t) * G * Ng + size_t(g) * Ng + h * HD + d0]));
              double x1 = double(bf16_to_f32(xr_h[size_t(t) * G * Ng + size_t(g) * Ng + h * HD + d0 + 1]));
              double cc = double(rcos[size_t(pos) * (RD / 2) + q]);
              double ss = -double(rsin[size_t(pos) * (RD / 2) + q]);
              xs[i * Ng + h * HD + d0]     = x0 * cc - x1 * ss;
              xs[i * Ng + h * HD + d0 + 1] = x0 * ss + x1 * cc;
            }
          }
        }
        auto rg = linear_f64_via_rht(xs, qwa.data() + g * qw_g_elems, sca.data() + g * sc_g_elems,
                                     sua.data() + g * su_g_elems, sva.data() + g * sv_g_elems,
                                     int(st_r.size()), Mg, Ng, k4);
        for (size_t i = 0; i < st_r.size(); ++i) {
          for (int m = 0; m < Mg; ++m) {
            got_r.push_back(double(bf16_to_f32(pyr[size_t(st_r[i]) * G * Mg + size_t(g) * Mg + m])));
            ref_r.push_back(rg[i * Mg + m]);
          }
        }
      }
      if (!check_gate((tag + " woa8 inv_rope [8x1024x4096] T=256").c_str(), compare_f64(got_r, ref_r), 0.9999, tol)) ++fails;
    }
  }
  }
  unsetenv("DSV41_IU8_DENSE");

  std::printf("TOTAL FAILURES: %d\n", fails);
  return fails == 0 ? 0 : 1;
}
