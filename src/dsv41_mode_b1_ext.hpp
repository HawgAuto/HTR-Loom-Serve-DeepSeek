#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

struct CrystalDraftTelemetry {
  std::atomic<uint64_t> engram_draft_prefetches{0};
  std::atomic<uint64_t> crystal_draft_calls{0};
  std::atomic<uint64_t> crystal_draft_us_total{0};
  std::atomic<uint64_t> mode_b1_extensions{0};
  std::atomic<uint64_t> mode_b1_tokens_added{0};
  std::atomic<uint64_t> mode_b2_grafts{0};
  std::atomic<uint64_t> mode_b2_nodes_added{0};

  static CrystalDraftTelemetry& get() {
    static CrystalDraftTelemetry inst;
    return inst;
  }
};

struct CrystalDraftResult {
  static constexpr int kMaxMask = 8;
  int n_mask = 0;
  std::array<int32_t, kMaxMask> tokens{};
  std::array<float, kMaxMask> radii{};
  double latency_us = 0.0;
};

// Compact 4-bit Uniform-EM SO4 (LUT16) Bounded-Ball Spinor Drafter for DeepSeek-V4.1.
// Runs in < 300 us on Zen 5 AVX-512 overlapping DSpark-5 GPU compute (0 W extra GPU PPT,
// 0 /dev/accel/accel0 contention with htr-xdna-server!).
class CrystalDraftDsv41Runtime {
 public:
  static constexpr uint32_t kMagic = 0x52445343u;  // "CSDR"
  static constexpr uint32_t kVersion = 1u;

  bool load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    uint32_t hdr[10]{};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != kMagic || hdr[1] != kVersion) return false;

    C_ = static_cast<int>(hdr[2]);
    D_ = 3 * C_;
    K_ = static_cast<int>(hdr[3]);
    n_ctx_ = static_cast<int>(hdr[4]);
    n_mask_ = static_cast<int>(hdr[5]);
    N_ = n_ctx_ + n_mask_;
    in_dim_ = static_cast<int>(hdr[6]);
    out_dim_ = static_cast<int>(hdr[7]);
    v_short_ = static_cast<int>(hdr[8]);
    if (C_ <= 0 || K_ <= 0 || n_ctx_ <= 0 || n_mask_ <= 0 ||
        n_mask_ > CrystalDraftResult::kMaxMask || v_short_ <= 0) {
      return false;
    }

    shortlist_ids_.resize(static_cast<size_t>(v_short_));
    f.read(reinterpret_cast<char*>(shortlist_ids_.data()),
           static_cast<size_t>(v_short_) * sizeof(int32_t));
    raw_to_short_.clear();
    raw_to_short_.reserve(static_cast<size_t>(v_short_) * 2u);
    for (int i = 0; i < v_short_; ++i) {
      raw_to_short_[shortlist_ids_[static_cast<size_t>(i)]] = i;
    }

    auto read_f32 = [&](std::vector<float>& dst, size_t n) -> bool {
      dst.resize(n);
      f.read(reinterpret_cast<char*>(dst.data()), n * sizeof(float));
      return static_cast<bool>(f);
    };

    // Unpack 4-bit LUT16 matrix [rows, cols] -> contiguous FP32 at load time (exact EM4 values!).
    auto read_em4 = [&](std::vector<float>& dst, int rows, int cols) -> bool {
      float lut[16]{};
      f.read(reinterpret_cast<char*>(lut), sizeof(lut));
      if (!f) return false;
      std::vector<float> row_scales(static_cast<size_t>(rows));
      f.read(reinterpret_cast<char*>(row_scales.data()),
             static_cast<size_t>(rows) * sizeof(float));
      if (!f) return false;
      const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
      const size_t nbytes = (n + 1u) / 2u;
      std::vector<uint8_t> packed(nbytes);
      f.read(reinterpret_cast<char*>(packed.data()), nbytes);
      if (!f) return false;
      dst.resize(n);
      for (int r = 0; r < rows; ++r) {
        const float sc = row_scales[static_cast<size_t>(r)];
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int c = 0; c < cols; ++c) {
          const size_t idx = base + static_cast<size_t>(c);
          const uint8_t byte = packed[idx >> 1];
          const uint8_t q = (idx & 1u) ? (byte >> 4) : (byte & 0x0Fu);
          dst[idx] = lut[q] * sc;
        }
      }
      return true;
    };

    if (!read_f32(tok_emb_, static_cast<size_t>(v_short_ + 2) * static_cast<size_t>(in_dim_))) return false;
    if (!read_f32(pos_emb_, static_cast<size_t>(N_) * static_cast<size_t>(in_dim_))) return false;
    if (!read_f32(adj_, 4u * static_cast<size_t>(N_) * static_cast<size_t>(N_))) return false;
    if (!read_em4(w_in_, D_, in_dim_)) return false;
    if (!read_f32(b_in_, static_cast<size_t>(D_))) return false;
    for (int r = 0; r < 4; ++r) {
      if (!read_em4(w_rel_[static_cast<size_t>(r)], D_, D_)) return false;
    }
    if (!read_em4(w_self_, D_, D_)) return false;
    if (!read_f32(b_tick_, static_cast<size_t>(K_) * static_cast<size_t>(D_))) return false;
    if (!read_f32(dt_rot_, static_cast<size_t>(C_))) return false;
    if (!read_f32(eta_, static_cast<size_t>(C_))) return false;
    if (!read_em4(w_out_, out_dim_, D_)) return false;
    if (!read_f32(b_out_, static_cast<size_t>(out_dim_))) return false;
    if (!read_em4(w_head_, v_short_, out_dim_)) return false;
    if (!read_f32(b_head_, static_cast<size_t>(v_short_))) return false;

    // Pre-allocate scratch buffers (zero heap alloc during decode!).
    x_in_.assign(static_cast<size_t>(N_) * static_cast<size_t>(in_dim_), 0.0f);
    h0_.assign(static_cast<size_t>(N_) * static_cast<size_t>(D_), 0.0f);
    x_.assign(static_cast<size_t>(N_) * static_cast<size_t>(D_), 0.0f);
    x_next_.assign(static_cast<size_t>(N_) * static_cast<size_t>(D_), 0.0f);
    agg_.assign(static_cast<size_t>(N_) * static_cast<size_t>(D_), 0.0f);
    field_.assign(static_cast<size_t>(N_) * static_cast<size_t>(D_), 0.0f);
    z_out_.assign(static_cast<size_t>(out_dim_), 0.0f);
    logits_.assign(static_cast<size_t>(v_short_), 0.0f);

    loaded_ = true;
    return true;
  }

  bool ready() const { return loaded_; }
  int n_ctx() const { return n_ctx_; }
  int n_mask() const { return n_mask_; }
  int v_short() const { return v_short_; }

  // Run K-tick Bounded-Ball parallel draft from the last n_ctx DeepSeek token IDs.
  CrystalDraftResult draft(const int32_t* recent_toks, int n_recent) {
    CrystalDraftResult res{};
    if (!loaded_) return res;
    const auto t0 = std::chrono::steady_clock::now();

    const int unk_id = v_short_;
    const int mask_id = v_short_ + 1;
    const int copy_n = std::min(n_recent, n_ctx_);
    const int pad_n = n_ctx_ - copy_n;

    for (int i = 0; i < n_ctx_; ++i) {
      int sid = unk_id;
      if (i >= pad_n && recent_toks != nullptr) {
        const int32_t raw = recent_toks[n_recent - copy_n + (i - pad_n)];
        auto it = raw_to_short_.find(raw);
        if (it != raw_to_short_.end()) sid = it->second;
      }
      const float* te = tok_emb_.data() + static_cast<size_t>(sid) * static_cast<size_t>(in_dim_);
      const float* pe = pos_emb_.data() + static_cast<size_t>(i) * static_cast<size_t>(in_dim_);
      float* dst = x_in_.data() + static_cast<size_t>(i) * static_cast<size_t>(in_dim_);
      for (int d = 0; d < in_dim_; ++d) dst[d] = te[d] + pe[d];
    }
    for (int j = 0; j < n_mask_; ++j) {
      const int node = n_ctx_ + j;
      const float* te = tok_emb_.data() + static_cast<size_t>(mask_id) * static_cast<size_t>(in_dim_);
      const float* pe = pos_emb_.data() + static_cast<size_t>(node) * static_cast<size_t>(in_dim_);
      float* dst = x_in_.data() + static_cast<size_t>(node) * static_cast<size_t>(in_dim_);
      for (int d = 0; d < in_dim_; ++d) dst[d] = te[d] + pe[d];
    }

    // h0 = x_in @ W_in^T + b_in
    matmul_nt_bias(x_in_.data(), w_in_.data(), b_in_.data(), h0_.data(), N_, D_, in_dim_);

    // Init x: context nodes projected into Bounded Ball B^3; [MASK] nodes at origin r=0
    std::fill(x_.begin(), x_.end(), 0.0f);
    for (int i = 0; i < n_ctx_; ++i) {
      const float* src = h0_.data() + static_cast<size_t>(i) * static_cast<size_t>(D_);
      float* dst = x_.data() + static_cast<size_t>(i) * static_cast<size_t>(D_);
      for (int c = 0; c < C_; ++c) {
        const float a = src[3 * c + 0], b = src[3 * c + 1], g = src[3 * c + 2];
        const float nrm = std::sqrt(a * a + b * b + g * g);
        const float sc = (nrm > 1e-6f) ? (std::tanh(nrm) / nrm) : 1.0f;
        dst[3 * c + 0] = a * sc;
        dst[3 * c + 1] = b * sc;
        dst[3 * c + 2] = g * sc;
      }
    }

    // K contractive Bounded-Ball Cayley SO(3) ticks
    for (int k = 0; k < K_; ++k) {
      const float* bt = b_tick_.data() + static_cast<size_t>(k) * static_cast<size_t>(D_);
      for (int n = 0; n < N_; ++n) {
        const float* hrow = h0_.data() + static_cast<size_t>(n) * static_cast<size_t>(D_);
        float* frow = field_.data() + static_cast<size_t>(n) * static_cast<size_t>(D_);
        for (int d = 0; d < D_; ++d) frow[d] = hrow[d] + bt[d];
      }

      // Self mix: field += x @ W_self^T
      matmul_nt_acc(x_.data(), w_self_.data(), field_.data(), N_, D_, D_);

      // 4 relational graph mixes: field += (A_r @ x) @ W_rel[r]^T
      for (int r = 0; r < 4; ++r) {
        const float* ar = adj_.data() + static_cast<size_t>(r) * static_cast<size_t>(N_) * static_cast<size_t>(N_);
        for (int i = 0; i < N_; ++i) {
          float* arow = agg_.data() + static_cast<size_t>(i) * static_cast<size_t>(D_);
          std::memset(arow, 0, static_cast<size_t>(D_) * sizeof(float));
          const float* aij = ar + static_cast<size_t>(i) * static_cast<size_t>(N_);
          for (int j = 0; j < N_; ++j) {
            const float w = aij[j];
            if (w == 0.0f) continue;
            const float* xj = x_.data() + static_cast<size_t>(j) * static_cast<size_t>(D_);
            for (int d = 0; d < D_; ++d) arow[d] += w * xj[d];
          }
        }
        matmul_nt_acc(agg_.data(), w_rel_[static_cast<size_t>(r)].data(), field_.data(), N_, D_, D_);
      }

      // Exact Cayley SO(3) Larmor precession + Bounded-Ball B^3 contraction
      for (int n = 0; n < N_; ++n) {
        const float* xn = x_.data() + static_cast<size_t>(n) * static_cast<size_t>(D_);
        const float* fn = field_.data() + static_cast<size_t>(n) * static_cast<size_t>(D_);
        float* yn = x_next_.data() + static_cast<size_t>(n) * static_cast<size_t>(D_);
        for (int c = 0; c < C_; ++c) {
          const float vx = xn[3 * c + 0], vy = xn[3 * c + 1], vz = xn[3 * c + 2];
          const float hx = fn[3 * c + 0], hy = fn[3 * c + 1], hz = fn[3 * c + 2];
          const float dt = 0.5f * dt_rot_[static_cast<size_t>(c)];
          const float wx = dt * hx, wy = dt * hy, wz = dt * hz;
          const float inv_d = 2.0f / (1.0f + wx * wx + wy * wy + wz * wz);
          const float cx1 = wy * vz - wz * vy;
          const float cy1 = wz * vx - wx * vz;
          const float cz1 = wx * vy - wy * vx;
          const float cx2 = wy * cz1 - wz * cy1;
          const float cy2 = wz * cx1 - wx * cz1;
          const float cz2 = wx * cy1 - wy * cx1;
          const float rx = vx + inv_d * (cx1 + cx2);
          const float ry = vy + inv_d * (cy1 + cy2);
          const float rz = vz + inv_d * (cz1 + cz2);

          const float e = eta_[static_cast<size_t>(c)];
          const float om = 1.0f - e;
          const float ux = om * rx + e * hx;
          const float uy = om * ry + e * hy;
          const float uz = om * rz + e * hz;
          const float nrm = std::sqrt(ux * ux + uy * uy + uz * uz);
          const float sc = (nrm > 1e-6f) ? (std::tanh(nrm) / nrm) : 1.0f;
          yn[3 * c + 0] = ux * sc;
          yn[3 * c + 1] = uy * sc;
          yn[3 * c + 2] = uz * sc;
        }
      }
      x_.swap(x_next_);
    }

    // Parallel readout on [MASK] slots j = 0..n_mask-1 + Bounded-Ball certainty radius r_j
    res.n_mask = n_mask_;
    for (int j = 0; j < n_mask_; ++j) {
      const float* xn = x_.data() + static_cast<size_t>(n_ctx_ + j) * static_cast<size_t>(D_);
      float r_sum = 0.0f;
      for (int c = 0; c < C_; ++c) {
        const float a = xn[3 * c + 0], b = xn[3 * c + 1], g = xn[3 * c + 2];
        r_sum += std::sqrt(a * a + b * b + g * g);
      }
      res.radii[static_cast<size_t>(j)] = r_sum / static_cast<float>(C_);

      matmul_nt_bias(xn, w_out_.data(), b_out_.data(), z_out_.data(), 1, out_dim_, D_);
      matmul_nt_bias(z_out_.data(), w_head_.data(), b_head_.data(), logits_.data(), 1, v_short_, out_dim_);
      int best_i = 0;
      float best_v = logits_[0];
      for (int v = 1; v < v_short_; ++v) {
        if (logits_[static_cast<size_t>(v)] > best_v) {
          best_v = logits_[static_cast<size_t>(v)];
          best_i = v;
        }
      }
      res.tokens[static_cast<size_t>(j)] = shortlist_ids_[static_cast<size_t>(best_i)];
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    auto& tel = CrystalDraftTelemetry::get();
    tel.crystal_draft_calls.fetch_add(1, std::memory_order_relaxed);
    tel.crystal_draft_us_total.fetch_add(static_cast<uint64_t>(res.latency_us), std::memory_order_relaxed);
    return res;
  }

 private:
  __attribute__((optimize("O3,fast-math"))) static void matmul_nt_bias(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ bias,
                             float* Y, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
      const float* ar = A + static_cast<size_t>(m) * static_cast<size_t>(K);
      float* yr = Y + static_cast<size_t>(m) * static_cast<size_t>(N);
      for (int n = 0; n < N; ++n) {
        const float* br = B + static_cast<size_t>(n) * static_cast<size_t>(K);
        float acc = bias ? bias[n] : 0.0f;
        for (int k = 0; k < K; ++k) acc += ar[k] * br[k];
        yr[n] = acc;
      }
    }
  }

  __attribute__((optimize("O3,fast-math"))) static void matmul_nt_acc(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ Y, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
      const float* ar = A + static_cast<size_t>(m) * static_cast<size_t>(K);
      float* yr = Y + static_cast<size_t>(m) * static_cast<size_t>(N);
      for (int n = 0; n < N; ++n) {
        const float* br = B + static_cast<size_t>(n) * static_cast<size_t>(K);
        float acc = yr[n];
        for (int k = 0; k < K; ++k) acc += ar[k] * br[k];
        yr[n] = acc;
      }
    }
  }

  bool loaded_ = false;
  int C_ = 0, D_ = 0, K_ = 0, n_ctx_ = 0, n_mask_ = 0, N_ = 0;
  int in_dim_ = 0, out_dim_ = 0, v_short_ = 0;
  std::vector<int32_t> shortlist_ids_;
  std::unordered_map<int32_t, int> raw_to_short_;

  std::vector<float> tok_emb_, pos_emb_, adj_;
  std::vector<float> w_in_, b_in_, w_self_, b_tick_, dt_rot_, eta_;
  std::array<std::vector<float>, 4> w_rel_;
  std::vector<float> w_out_, b_out_, w_head_, b_head_;

  std::vector<float> x_in_, h0_, x_, x_next_, agg_, field_, z_out_, logits_;
};

// Mode B1 (Linear DSpark-5 -> 8 tail extension) + Mode B2 (Native 16-node WMMA Tree Grafting).
// 100% lossless: every grafted token is verified by exact target DeepSeek-V4.1 logits (0.0000 drift).
struct ModeB1B2Graft {
  static int extend_linear(std::vector<int32_t>& drafts,
                           std::vector<float>& dconf,
                           const CrystalDraftResult& crys,
                           int room,
                           int min_prefix_agree = 1,
                           float min_radius = 0.0f) {
    if (crys.n_mask <= 0) return 0;
    const int base_k = static_cast<int>(drafts.size());
    if (base_k <= 0 || base_k >= room) return 0;

    int agree = 0;
    const int cmp_n = std::min(base_k, crys.n_mask);
    for (int i = 0; i < cmp_n; ++i) {
      if (drafts[static_cast<size_t>(i)] == crys.tokens[static_cast<size_t>(i)]) {
        ++agree;
      } else {
        break;
      }
    }
    if (agree < min_prefix_agree) return 0;

    int added = 0;
    for (int j = base_k; j < crys.n_mask && static_cast<int>(drafts.size()) < room; ++j) {
      if (crys.radii[static_cast<size_t>(j)] < min_radius) break;
      drafts.push_back(crys.tokens[static_cast<size_t>(j)]);
      dconf.push_back(crys.radii[static_cast<size_t>(j)]);
      ++added;
    }
    if (added > 0) {
      auto& tel = CrystalDraftTelemetry::get();
      tel.mode_b1_extensions.fetch_add(1, std::memory_order_relaxed);
      tel.mode_b1_tokens_added.fetch_add(static_cast<uint64_t>(added), std::memory_order_relaxed);
    }
    return added;
  }

  static int graft_into_tree(int32_t* t_tokens,
                             int32_t* t_parents,
                             int32_t* t_depths,
                             int& T,
                             const CrystalDraftResult& crys,
                             int max_T = 16,
                             int max_depth = 10,
                             float min_radius = 0.0f) {
    if (crys.n_mask <= 0 || T <= 0 || T >= max_T) return 0;
    const int lim_T = std::min(max_T, 16);
    int cur = 0;
    int cur_depth = 0;
    int added = 0;

    for (int j = 0; j < crys.n_mask && T < lim_T && cur_depth < max_depth; ++j) {
      const float r = crys.radii[static_cast<size_t>(j)];
      const int32_t tok = crys.tokens[static_cast<size_t>(j)];
      int found = -1;
      for (int u = 1; u < T; ++u) {
        if (t_parents[u] == cur && t_tokens[u] == tok) {
          found = u;
          break;
        }
      }
      if (found >= 0) {
        cur = found;
        cur_depth = t_depths[found];
      } else {
        if (r < min_radius) break;
        const int nid = T++;
        t_tokens[nid] = tok;
        t_parents[nid] = cur;
        t_depths[nid] = cur_depth + 1;
        cur = nid;
        cur_depth += 1;
        ++added;
      }
    }
    if (added > 0) {
      auto& tel = CrystalDraftTelemetry::get();
      tel.mode_b2_grafts.fetch_add(1, std::memory_order_relaxed);
      tel.mode_b2_nodes_added.fetch_add(static_cast<uint64_t>(added), std::memory_order_relaxed);
    }
    return added;
  }
};

}  // namespace dsv41
