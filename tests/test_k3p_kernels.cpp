// Phase 1 Hard Gate: FP64 Exact Parity + Cold-DRAM (>32 MiB) Bandwidth Microbenchmark
// on real K3Plus (3.125 bpw) weights:
//   - Layer 0 (Pool B: w13 k4=12, w2 k4=16)
//   - Layer 2 (Pool A: w13 k4=12, w2 k4=12)
// Tests all 10 kernels in htr_w11_moe_k3p.hsaco + htr_w11_moe_k3p_f16.hsaco:
//   T=1 GEMV (k12/k16), T=6 dedup (k12/k16), T=32 s64/fused64 (k12/k16), T=128 g256/fused256 (k12/k16).
#include "dsv41_config.hpp"
#include "hrx_ctx.hpp"
#include "htr_soa_repack.hpp"
#include "htr_w11_kernels.hpp"
#include "k3p_packed_format.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

using namespace dsv41;

namespace {

constexpr uint32_t kGenA = 0xDF6ADF;
constexpr uint32_t kGenB = 0x34983;

const int* k_sched_for(int k4) {
  static constexpr int s12[4] = {3, 3, 3, 3};
  static constexpr int s16[4] = {4, 4, 4, 4};
  if (k4 == 12) return s12;
  if (k4 == 16) return s16;
  throw std::runtime_error("unexpected k4=" + std::to_string(k4));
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
    if (mant == 0) u = sign;
    else {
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
}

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

void pread_full(int fd, void* dst, size_t nbytes, uint64_t off) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
    if (r <= 0) throw std::runtime_error("pread failed");
    done += static_cast<size_t>(r);
  }
}

struct LoadedLayerSubset {
  int layer = 0;
  int n_experts = 0;
  int w13_k4 = 0, w2_k4 = 0;
  size_t w13_bytes = 0, w2_bytes = 0;
  bool w13_su_shared = false;
  std::vector<uint16_t> w13_scales, w2_scales;
  std::vector<uint8_t> w13_su, w13_sv, w2_su, w2_sv;
  int n_ref = 0;
  std::vector<std::vector<int32_t>> raw_w13_qw, raw_w2_qw;

  void* pool_base = nullptr;
  size_t pool_bytes = 0;
  htr::HrxBuffer b_pool;
  HtrW11MoeLayer gpu;
};

LoadedLayerSubset load_layer_subset(const htr::HrxContext& ctx, const std::string& st_path,
                                    int layer, int n_experts, int n_ref) {
  LoadedLayerSubset L;
  L.layer = layer;
  L.n_experts = n_experts;
  L.n_ref = n_ref;

  auto st = htr::ShardedSafetensors::open(st_path);
  const std::string pfx = "layers." + std::to_string(layer) + ".ffn.experts.";
  const auto* t_w13_meta = st.find(pfx + "w13.meta");
  const auto* t_w2_meta  = st.find(pfx + "w2.meta");
  const auto* t_w13_qw   = st.find(pfx + "w13.qweight_pool");
  const auto* t_w2_qw    = st.find(pfx + "w2.qweight_pool");
  const auto* t_w13_sc   = st.find(pfx + "w13.scales");
  const auto* t_w2_sc    = st.find(pfx + "w2.scales");
  const auto* t_w13_su   = st.find(pfx + "w13.su");
  const auto* t_w13_sv   = st.find(pfx + "w13.sv");
  const auto* t_w2_su    = st.find(pfx + "w2.su");
  const auto* t_w2_sv    = st.find(pfx + "w2.sv");
  if (!t_w13_meta || !t_w2_meta || !t_w13_qw || !t_w2_qw) {
    throw std::runtime_error("missing tensors in " + st_path);
  }

  std::vector<uint64_t> m13(t_w13_meta->nbytes / 8), m2(t_w2_meta->nbytes / 8);
  st.read_tensor(*t_w13_meta, m13.data(), t_w13_meta->nbytes);
  st.read_tensor(*t_w2_meta, m2.data(), t_w2_meta->nbytes);
  L.w13_k4 = static_cast<int>(m13[1] & 0xFFu);
  L.w2_k4  = static_cast<int>(m2[1] & 0xFFu);
  const int E = static_cast<int>(m13.size() / 2);

  L.w13_scales.resize(t_w13_sc->nbytes / 2);
  L.w2_scales.resize(t_w2_sc->nbytes / 2);
  L.w13_su.resize(t_w13_su->nbytes);
  L.w13_sv.resize(t_w13_sv->nbytes);
  L.w2_su.resize(t_w2_su->nbytes);
  L.w2_sv.resize(t_w2_sv->nbytes);
  st.read_tensor(*t_w13_sc, L.w13_scales.data(), t_w13_sc->nbytes);
  st.read_tensor(*t_w2_sc, L.w2_scales.data(), t_w2_sc->nbytes);
  st.read_tensor(*t_w13_su, L.w13_su.data(), t_w13_su->nbytes);
  st.read_tensor(*t_w13_sv, L.w13_sv.data(), t_w13_sv->nbytes);
  st.read_tensor(*t_w2_su, L.w2_su.data(), t_w2_su->nbytes);
  st.read_tensor(*t_w2_sv, L.w2_sv.data(), t_w2_sv->nbytes);
  L.w13_su_shared = (L.w13_su.size() == 5120u / 8u);

  L.w13_bytes = K3P_W13_K12_BYTES;
  L.w2_bytes  = (L.w2_k4 == 16) ? K3P_W2_K16_BYTES : K3P_W2_K12_BYTES;
  const size_t slot_bytes = (L.w2_k4 == 16) ? K3P_POOL_B_BYTES : K3P_POOL_A_BYTES;
  L.pool_bytes = align_up(size_t(n_experts) * slot_bytes, 2ULL << 20);
  L.pool_base = ::mmap(nullptr, L.pool_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (L.pool_base == MAP_FAILED) throw std::runtime_error("mmap failed");
  ::madvise(L.pool_base, L.pool_bytes, MADV_NOHUGEPAGE);
  L.b_pool = ctx.import_buffer(L.pool_base, L.pool_bytes, /*host_cached=*/false);

  int fd = ::open(st_path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("open failed: " + st_path);

  L.raw_w13_qw.resize(n_ref);
  L.raw_w2_qw.resize(n_ref);
  std::vector<uint64_t> gpu_m13(size_t(E) * 2), gpu_m2(size_t(E) * 2);
  for (int e = 0; e < E; ++e) {
    gpu_m13[e * 2 + 0] = K3P_EVICTED_WORD_OFF;
    gpu_m13[e * 2 + 1] = K3P_EVICTED_META_INFO;
    gpu_m2[e * 2 + 0]  = K3P_EVICTED_WORD_OFF;
    gpu_m2[e * 2 + 1]  = K3P_EVICTED_META_INFO;
  }

  for (int e = 0; e < n_experts; ++e) {
    uint8_t* dst = static_cast<uint8_t*>(L.pool_base) + size_t(e) * slot_bytes;
    uint64_t off13_bytes = t_w13_qw->file_offset + m13[e * 2 + 0] * 4ULL;
    uint64_t off2_bytes  = t_w2_qw->file_offset  + m2[e * 2 + 0]  * 4ULL;
    pread_full(fd, dst, L.w13_bytes, off13_bytes);
    pread_full(fd, dst + L.w13_bytes, L.w2_bytes, off2_bytes);
    if (e < n_ref) {
      L.raw_w13_qw[e].resize(L.w13_bytes / 4);
      L.raw_w2_qw[e].resize(L.w2_bytes / 4);
      std::memcpy(L.raw_w13_qw[e].data(), dst, L.w13_bytes);
      std::memcpy(L.raw_w2_qw[e].data(), dst + L.w13_bytes, L.w2_bytes);
    }
    repack_htr_w11_to_wave32_soa_inplace(reinterpret_cast<uint32_t*>(dst), 4608 / 16, 5120 / 16, L.w13_k4);
    repack_htr_w11_to_wave32_soa_inplace(reinterpret_cast<uint32_t*>(dst + L.w13_bytes), 5120 / 16, 2304 / 16, L.w2_k4);
    gpu_m13[e * 2 + 0] = (size_t(e) * slot_bytes) >> 2;
    gpu_m13[e * 2 + 1] = m13[e * 2 + 1];
    gpu_m2[e * 2 + 0]  = (size_t(e) * slot_bytes + L.w13_bytes) >> 2;
    gpu_m2[e * 2 + 1]  = m2[e * 2 + 1];
  }
  ::close(fd);

  auto make_pool = [&](HtrW11MoePool& p, int M, int N, int k4,
                       const std::vector<uint16_t>& sc,
                       const std::vector<uint8_t>& su,
                       const std::vector<uint8_t>& sv,
                       const std::vector<uint64_t>& gm) {
    p.E = E;
    p.M = M;
    p.N = N;
    p.k4_mask = (1u << k4);
    p.streaming = true;
    p.qweight_pool = L.b_pool.alias_slice(0, L.pool_bytes);
    p.scales = ctx.alloc_buffer(sc.size() * 2, true, false);
    std::memcpy(p.scales.host_ptr(), sc.data(), sc.size() * 2);
    p.su = ctx.alloc_buffer(su.size(), true, false);
    std::memcpy(p.su.host_ptr(), su.data(), su.size());
    p.sv = ctx.alloc_buffer(sv.size(), true, false);
    std::memcpy(p.sv.host_ptr(), sv.data(), sv.size());
    p.meta = ctx.alloc_buffer(gm.size() * 8, true, true);
    std::memcpy(p.meta.host_ptr(), gm.data(), gm.size() * 8);
  };
  make_pool(L.gpu.w13, 4608, 5120, L.w13_k4, L.w13_scales, L.w13_su, L.w13_sv, gpu_m13);
  make_pool(L.gpu.w2,  5120, 2304, L.w2_k4,  L.w2_scales,  L.w2_su,  L.w2_sv,  gpu_m2);
  L.gpu.w13.shared_layer_su = L.w13_su_shared;
  return L;
}

double cosine_sim(const std::vector<double>& ref, const float* got, size_t n, double& max_abs) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  max_abs = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double a = ref[i];
    double b = double(got[i]);
    if (!std::isfinite(b)) return -1.0;
    dot += a * b;
    na += a * a;
    nb += b * b;
    max_abs = std::max(max_abs, std::abs(a - b));
  }
  return dot / (std::sqrt(na * nb) + 1e-30);
}

std::vector<double> moe_ref_f64(const LoadedLayerSubset& L, const std::vector<uint16_t>& x_bf16,
                                const std::vector<int32_t>& ids, const std::vector<float>& wts,
                                int T, int K, float limit, float scale) {
  constexpr int D = 5120, I = 2304;
  std::vector<double> y(size_t(T) * D, 0.0);
  for (int e = 0; e < L.n_ref; ++e) {
    std::vector<std::pair<int, double>> pairs;
    for (int t = 0; t < T; ++t) {
      for (int k = 0; k < K; ++k) {
        if (ids[t * K + k] == e) pairs.push_back({t, double(wts[t * K + k])});
      }
    }
    if (pairs.empty()) continue;
    int nt = static_cast<int>(pairs.size());
    std::vector<double> xe(size_t(nt) * D);
    for (int i = 0; i < nt; ++i) {
      int t = pairs[i].first;
      for (int d = 0; d < D; ++d) xe[size_t(i) * D + d] = double(bf16_to_f32(x_bf16[size_t(t) * D + d]));
    }
    const uint8_t* w13_su_ptr = L.w13_su_shared ? L.w13_su.data() : (L.w13_su.data() + size_t(e) * (5120 / 8));
    auto mid = linear_f64_via_rht(xe, L.raw_w13_qw[e].data(),
                                  L.w13_scales.data() + size_t(e) * 4608,
                                  w13_su_ptr,
                                  L.w13_sv.data() + size_t(e) * (4608 / 8),
                                  nt, 4608, 5120, L.w13_k4);
    std::vector<double> h(size_t(nt) * I);
    for (int i = 0; i < nt; ++i) {
      for (int j = 0; j < I; ++j) {
        double g = mid[size_t(i) * 4608 + j];
        double u = mid[size_t(i) * 4608 + I + j];
        if (limit > 0.0f) {
          g = std::min(g, double(limit));
          u = std::max(-double(limit), std::min(double(limit), u));
        }
        double sig = 1.0 / (1.0 + std::exp(-g));
        h[size_t(i) * I + j] = (g * sig) * u;
      }
    }
    auto out = linear_f64_via_rht(h, L.raw_w2_qw[e].data(),
                                  L.w2_scales.data() + size_t(e) * 5120,
                                  L.w2_su.data() + size_t(e) * (2304 / 8),
                                  L.w2_sv.data() + size_t(e) * (5120 / 8),
                                  nt, 5120, 2304, L.w2_k4);
    for (int i = 0; i < nt; ++i) {
      int t = pairs[i].first;
      double wt = pairs[i].second * double(scale);
      for (int d = 0; d < D; ++d) y[size_t(t) * D + d] += wt * out[size_t(i) * D + d];
    }
  }
  return y;
}

} // namespace

int main() try {
  auto ctx = htr::HrxContext::create();
  HtrW11Kernels htr;
  htr.init(ctx, "build");
  if (!htr.has_moe_k3p() || !htr.has_moe_k3p_f16()) {
    throw std::runtime_error("k3p modules not loaded!");
  }

  const std::string model_dir = "/mnt/fast/models/DeepSeek-V4.1-Flash-1214-HTR-3.125BPW";
  std::printf("[test_k3p_kernels] Loading 48 real K3Plus experts from L0 (Pool B, k16) and L2 (Pool A, k12)...\n");
  auto L0 = load_layer_subset(ctx, model_dir + "/routed_moe/layer_00.safetensors", 0, 48, 6);
  auto L2 = load_layer_subset(ctx, model_dir + "/routed_moe/layer_02.safetensors", 2, 48, 6);
  std::printf("[test_k3p_kernels] Loaded L0 (w13 k4=%d, w2 k4=%d, su_sh=%d, %.1f MiB) & L2 (w13 k4=%d, w2 k4=%d, su_sh=%d, %.1f MiB).\n",
              L0.w13_k4, L0.w2_k4, int(L0.w13_su_shared), L0.pool_bytes / 1048576.0,
              L2.w13_k4, L2.w2_k4, int(L2.w13_su_shared), L2.pool_bytes / 1048576.0);

  constexpr int D = 5120, I = 2304, K = 6, maxT = 128;
  constexpr float kLimit = 7.0f, kScale = 1.5f;

  auto b_x    = ctx.alloc_buffer(size_t(maxT) * D * 2, true, true);
  auto b_y    = ctx.alloc_buffer(size_t(maxT) * D * 4, true, true);
  auto b_ids  = ctx.alloc_buffer(size_t(maxT) * K * 4, true, true);
  auto b_wts  = ctx.alloc_buffer(size_t(maxT) * K * 4, true, true);
  auto b_xrot = ctx.alloc_buffer(size_t(maxT) * D * 4, true, false);
  auto b_mid  = ctx.alloc_buffer(size_t(maxT) * K * 4608 * 4, true, false);
  auto b_h    = ctx.alloc_buffer(size_t(maxT) * K * I * 2, true, false);
  auto b_out  = ctx.alloc_buffer(size_t(maxT) * K * D * 4, true, false);

  auto b_grp_e   = ctx.alloc_buffer(64 * 4, true, true);
  auto b_grp_off = ctx.alloc_buffer(64 * 4, true, true);
  auto b_grp_cnt = ctx.alloc_buffer(64 * 4, true, true);
  auto b_ssl     = ctx.alloc_buffer(size_t(maxT) * K * 4, true, true);
  auto b_stk     = ctx.alloc_buffer(size_t(maxT) * K * 4, true, true);
  auto b_ngrp    = ctx.alloc_buffer(4, true, true);

  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.35f);
  std::vector<uint16_t> x_bf16(size_t(maxT) * D);
  for (auto& v : x_bf16) v = f32_to_bf16(nd(rng));
  std::memcpy(b_x.host_ptr(), x_bf16.data(), x_bf16.size() * 2);

  auto test_layer_parity = [&](const LoadedLayerSubset& L, const char* tag) {
    // 1. T=1 GEMV (split w13 -> w2)
    {
      int T = 1;
      std::vector<int32_t> ids = {0, 1, 2, 3, 4, 5};
      std::vector<float> wts = {0.25f, 0.20f, 0.18f, 0.15f, 0.12f, 0.10f};
      std::memcpy(b_ids.host_ptr(), ids.data(), ids.size() * 4);
      std::memcpy(b_wts.host_ptr(), wts.data(), wts.size() * 4);
      std::memset(b_y.host_ptr(), 0, size_t(T) * D * 4);

      htr.moe_routed_decode_k3p_w13(ctx, b_x, L.gpu, b_ids, b_xrot, b_mid, b_h, T, K, kLimit);
      htr.moe_routed_decode_k3p_w2(ctx, b_y, L.gpu, b_ids, b_wts, b_h, b_out, T, K, kScale);
      ctx.sync();

      auto ref = moe_ref_f64(L, x_bf16, ids, wts, T, K, kLimit, kScale);
      double max_abs = 0.0;
      double cos = cosine_sim(ref, static_cast<const float*>(b_y.host_ptr()), size_t(T) * D, max_abs);
      std::printf("[PARITY %s T=1  GEMV   ] cos=%.6f max_abs=%.5f %s\n", tag, cos, max_abs, cos >= 0.9995 ? "PASS" : "FAIL");
      if (cos < 0.9995) throw std::runtime_error("T=1 parity failed!");
    }

    // 2. T=6 DEDUP (verify path, split w13 -> w2)
    {
      int T = 6;
      std::vector<int32_t> ids(size_t(T) * K);
      std::vector<float> wts(size_t(T) * K);
      for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
          ids[t * K + k] = (t + k) % 6;
          wts[t * K + k] = 0.10f + 0.03f * k;
        }
      }
      std::memcpy(b_ids.host_ptr(), ids.data(), ids.size() * 4);
      std::memcpy(b_wts.host_ptr(), wts.data(), wts.size() * 4);
      std::memset(b_y.host_ptr(), 0, size_t(T) * D * 4);

      htr.moe_routed_decode_k3p_w13(ctx, b_x, L.gpu, b_ids, b_xrot, b_mid, b_h, T, K, kLimit);
      htr.moe_routed_decode_k3p_w2(ctx, b_y, L.gpu, b_ids, b_wts, b_h, b_out, T, K, kScale);
      ctx.sync();

      auto ref = moe_ref_f64(L, x_bf16, ids, wts, T, K, kLimit, kScale);
      double max_abs = 0.0;
      double cos = cosine_sim(ref, static_cast<const float*>(b_y.host_ptr()), size_t(T) * D, max_abs);
      std::printf("[PARITY %s T=6  DEDUP  ] cos=%.6f max_abs=%.5f %s\n", tag, cos, max_abs, cos >= 0.9995 ? "PASS" : "FAIL");
      if (cos < 0.9995) throw std::runtime_error("T=6 parity failed!");
    }

    // 3. T=32 (s64/fused64) & T=128 (g256/fused256) Prefill groups
    for (int T : {32, 128}) {
      std::vector<int32_t> ids(size_t(T) * K);
      std::vector<float> wts(size_t(T) * K);
      auto* ge   = static_cast<int32_t*>(b_grp_e.host_ptr());
      auto* goff = static_cast<int32_t*>(b_grp_off.host_ptr());
      auto* gcnt = static_cast<int32_t*>(b_grp_cnt.host_ptr());
      auto* ssl  = static_cast<int32_t*>(b_ssl.host_ptr());
      auto* stk  = static_cast<int32_t*>(b_stk.host_ptr());
      auto* ngrp = static_cast<int32_t*>(b_ngrp.host_ptr());
      *ngrp = 6;
      int cur = 0;
      for (int e = 0; e < 6; ++e) {
        ge[e] = e;
        goff[e] = cur;
        gcnt[e] = T;
        for (int t = 0; t < T; ++t) {
          int k = e;
          ids[t * K + k] = e;
          wts[t * K + k] = 0.12f + 0.02f * k;
          ssl[cur] = t * K + k;
          stk[cur] = t;
          cur++;
        }
      }
      std::memcpy(b_ids.host_ptr(), ids.data(), ids.size() * 4);
      std::memcpy(b_wts.host_ptr(), wts.data(), wts.size() * 4);
      std::memset(b_y.host_ptr(), 0, size_t(T) * D * 4);

      htr.rht128_bf16(ctx, b_xrot, 0, b_x, 0, L.gpu.w13.su, 0, T, D, /*out_f16=*/true);
      htr.moe_k3p_prefill_groups(ctx, L.gpu, b_xrot, b_h, b_out,
                                 b_grp_e, b_grp_off, b_grp_cnt, b_ssl, b_stk, b_ngrp,
                                 6u, T, kLimit);
      htr.moe_combine_bf16_to_f32(ctx, b_out, b_wts, 0, b_y, 0, D, T, K, kScale, /*overwrite_y=*/false);
      ctx.sync();

      auto ref = moe_ref_f64(L, x_bf16, ids, wts, T, K, kLimit, kScale);
      double max_abs = 0.0;
      double cos = cosine_sim(ref, static_cast<const float*>(b_y.host_ptr()), size_t(T) * D, max_abs);
      std::printf("[PARITY %s T=%-3d PREFILL] cos=%.6f max_abs=%.5f %s\n", tag, T, cos, max_abs, cos >= 0.9990 ? "PASS" : "FAIL");
      if (cos < 0.9990) throw std::runtime_error("Prefill parity failed!");
    }
  };

  test_layer_parity(L2, "L2 PoolA (k12/k12)");
  test_layer_parity(L0, "L0 PoolB (k12/k16)");

  // Cold-DRAM (>32 MiB working set) Bandwidth Microbenchmark
  auto bench_cold = [&](const LoadedLayerSubset& L, const char* tag) {
    const double expert_bytes = double(L.w13_bytes + L.w2_bytes);
    // T=1 GEMV cold-DRAM (8 disjoint sets x 6 experts = 48 experts ~640 MiB >> 32 MiB MALL!)
    {
      constexpr int n_sets = 8;
      std::vector<htr::HrxBuffer> id_bufs;
      for (int s = 0; s < n_sets; ++s) {
        auto b = ctx.alloc_buffer(K * 4, true, true);
        int32_t* p = static_cast<int32_t*>(b.host_ptr());
        for (int k = 0; k < K; ++k) p[k] = s * K + k;
        id_bufs.push_back(std::move(b));
      }
      for (int s = 0; s < n_sets; ++s) {
        htr.moe_routed_decode_k3p_w13(ctx, b_x, L.gpu, id_bufs[s], b_xrot, b_mid, b_h, 1, K, kLimit);
        htr.moe_routed_decode_k3p_w2(ctx, b_y, L.gpu, id_bufs[s], b_wts, b_h, b_out, 1, K, kScale);
      }
      ctx.sync();
      constexpr int iters = 160;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) {
        const auto& ib = id_bufs[i % n_sets];
        htr.moe_routed_decode_k3p_w13(ctx, b_x, L.gpu, ib, b_xrot, b_mid, b_h, 1, K, kLimit);
        htr.moe_routed_decode_k3p_w2(ctx, b_y, L.gpu, ib, b_wts, b_h, b_out, 1, K, kScale);
      }
      ctx.sync();
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
      double gbps = (6.0 * expert_bytes / 1e9) / (ms / 1e3);
      std::printf("[COLD-DRAM %s T=1 GEMV ] %.3f ms/layer | %.1f GB/s (6 experts = %.1f MB)\n",
                  tag, ms, gbps, 6.0 * expert_bytes / 1e6);
    }
    // T=6 DEDUP cold-DRAM (24 unique experts per set across 2 disjoint sets = 48 experts > 600 MiB)
    {
      constexpr int T = 6;
      constexpr int n_sets = 2;
      std::vector<htr::HrxBuffer> id_bufs;
      for (int s = 0; s < n_sets; ++s) {
        auto b = ctx.alloc_buffer(T * K * 4, true, true);
        int32_t* p = static_cast<int32_t*>(b.host_ptr());
        for (int t = 0; t < T; ++t) {
          for (int k = 0; k < K; ++k) p[t * K + k] = s * 24 + ((t * 4 + k) % 24);
        }
        id_bufs.push_back(std::move(b));
      }
      for (int s = 0; s < n_sets; ++s) {
        htr.moe_routed_decode_k3p_w13(ctx, b_x, L.gpu, id_bufs[s], b_xrot, b_mid, b_h, T, K, kLimit);
        htr.moe_routed_decode_k3p_w2(ctx, b_y, L.gpu, id_bufs[s], b_wts, b_h, b_out, T, K, kScale);
      }
      ctx.sync();
      constexpr int iters = 40;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) {
        const auto& ib = id_bufs[i % n_sets];
        htr.moe_routed_decode_k3p_w13(ctx, b_x, L.gpu, ib, b_xrot, b_mid, b_h, T, K, kLimit);
        htr.moe_routed_decode_k3p_w2(ctx, b_y, L.gpu, ib, b_wts, b_h, b_out, T, K, kScale);
      }
      ctx.sync();
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
      double gbps = (24.0 * expert_bytes / 1e9) / (ms / 1e3);
      std::printf("[COLD-DRAM %s T=6 DEDUP] %.3f ms/layer | %.1f GB/s (24 uniq experts = %.1f MB)\n",
                  tag, ms, gbps, 24.0 * expert_bytes / 1e6);
    }
  };

  bench_cold(L2, "L2 PoolA (k12/k12)");
  bench_cold(L0, "L0 PoolB (k12/k16)");

  ::munmap(L0.pool_base, L0.pool_bytes);
  ::munmap(L2.pool_base, L2.pool_bytes);
  std::printf("[ALL PHASE 1 HARDWARE GATES PASSED]\n");
  return 0;
} catch (const std::exception& ex) {
  std::fprintf(stderr, "[test_k3p_kernels] FAILED: %s\n", ex.what());
  return 1;
}
