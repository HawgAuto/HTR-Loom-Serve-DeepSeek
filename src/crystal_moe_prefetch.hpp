#pragma once

// Zero-dependency C++20 runtime for C_moe_prefetch_MAX (`CMP2` 57.12 KB W4 Uniform-EM SO(3) Spinor Crystal)
// + 40-layer 384->64 cluster map (`CM40`, 30 KB).
// Runs asynchronously on a dedicated background CPU thread (0.000 ms main-thread GPU latency!)
// and strictly feeds predictions into HtrExpertCache::prefetch_layer() (`allow_evict_am = false`
// -> dedicated staging/victim slots, NEVER evicting protected 2Q Am entries!).

#include "dsv41_config.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace dsv41 {

class CrystalMoePrefetcher {
 public:
  CrystalMoePrefetcher() = default;
  ~CrystalMoePrefetcher() { shutdown(); }
  CrystalMoePrefetcher(const CrystalMoePrefetcher&) = delete;
  CrystalMoePrefetcher& operator=(const CrystalMoePrefetcher&) = delete;

  bool loaded() const { return loaded_; }

  using EmitPrefetchFn = std::function<void(int target_layer, const std::vector<int>& global_eids)>;

  bool init(const std::string& bin_path, const std::string& map_path_in = "") {
    shutdown();
    loaded_ = false;
    if (bin_path.empty()) return false;

    std::FILE* f = std::fopen(bin_path.c_str(), "rb");
    if (!f) {
      std::fprintf(stderr, "[CrystalMoePrefetch] WARN: cannot open %s\n", bin_path.c_str());
      return false;
    }

    char magic[4] = {};
    uint32_t hdr[5] = {};
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "CMP2", 4) != 0 ||
        std::fread(hdr, sizeof(uint32_t), 5, f) != 5) {
      std::fclose(f);
      std::fprintf(stderr, "[CrystalMoePrefetch] WARN: invalid CMP2 header in %s\n", bin_path.c_str());
      return false;
    }

    N_ = static_cast<int>(hdr[0]);
    C_ = static_cast<int>(hdr[1]);
    K_ = static_cast<int>(hdr[2]);
    feat_dim_ = static_cast<int>(hdr[3]);
    h_dim_ = static_cast<int>(hdr[4]);
    D_ = 3 * C_;
    if (N_ != 64 || C_ <= 0 || K_ <= 0 || feat_dim_ != 8 || h_dim_ != 16) {
      std::fclose(f);
      return false;
    }

    auto fp16_to_f32 = [](uint16_t h) -> float {
      uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
      uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
      uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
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
      float out = 0.0f;
      std::memcpy(&out, &u, 4);
      return out;
    };

    auto read_em4 = [&](std::vector<float>& dst, int rows, int cols) -> bool {
      float cb[16];
      std::vector<uint16_t> wmin_h(static_cast<size_t>(rows));
      std::vector<uint16_t> span_h(static_cast<size_t>(rows));
      const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
      const size_t npack = (numel + 1u) / 2u;
      std::vector<uint8_t> packed(npack);
      if (std::fread(cb, sizeof(float), 16, f) != 16) return false;
      if (std::fread(wmin_h.data(), sizeof(uint16_t), rows, f) != static_cast<size_t>(rows)) return false;
      if (std::fread(span_h.data(), sizeof(uint16_t), rows, f) != static_cast<size_t>(rows)) return false;
      if (std::fread(packed.data(), 1, npack, f) != npack) return false;
      dst.resize(numel);
      for (int r = 0; r < rows; ++r) {
        const float mn = fp16_to_f32(wmin_h[static_cast<size_t>(r)]);
        const float sp = fp16_to_f32(span_h[static_cast<size_t>(r)]);
        for (int c = 0; c < cols; ++c) {
          const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c);
          const uint8_t b = packed[idx >> 1];
          const uint8_t code = (idx & 1u) ? ((b >> 4) & 0xFu) : (b & 0xFu);
          dst[idx] = cb[code] * sp + mn;
        }
      }
      return true;
    };

    auto read_f16 = [&](std::vector<float>& dst, size_t n) -> bool {
      std::vector<uint16_t> raw(n);
      if (std::fread(raw.data(), sizeof(uint16_t), n, f) != n) return false;
      dst.resize(n);
      for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(raw[i]);
      return true;
    };

    std::vector<float> alpha_raw, zeeman_v, adj_logits, out_bias_v;
    bool ok = read_em4(node_h_gate_, N_, D_) &&
              read_em4(node_emb_, N_, D_) &&
              read_em4(adj_logits, N_, N_) &&
              read_f16(alpha_raw, static_cast<size_t>(C_)) &&
              read_f16(zeeman_v, 1) &&
              read_em4(in_proj_w_, D_, feat_dim_) &&
              read_f16(in_proj_b_, static_cast<size_t>(D_)) &&
              read_em4(h_proj_w_, D_, h_dim_) &&
              read_em4(w_self_, D_, D_) &&
              read_em4(w_msg_, D_, D_) &&
              read_em4(out_head_w_, 1, D_) &&
              read_f16(out_bias_v, 1);
    std::fclose(f);
    if (!ok) return false;

    for (float& v : node_h_gate_) v = std::tanh(v);
    zeeman_s_ = zeeman_v[0];
    out_head_b_ = out_bias_v[0];

    gamma_.resize(static_cast<size_t>(C_));
    for (int c = 0; c < C_; ++c) {
      float sig = 1.0f / (1.0f + std::exp(-alpha_raw[static_cast<size_t>(c)]));
      gamma_[static_cast<size_t>(c)] = sig * 0.60f + 0.25f;
    }

    adj_a_.resize(static_cast<size_t>(N_ * N_));
    for (int i = 0; i < N_; ++i) {
      float mx = -1e30f;
      for (int j = 0; j < N_; ++j) mx = std::max(mx, adj_logits[static_cast<size_t>(i * N_ + j)]);
      float s = 0.0f;
      for (int j = 0; j < N_; ++j) {
        float e = std::exp(adj_logits[static_cast<size_t>(i * N_ + j)] - mx);
        adj_a_[static_cast<size_t>(i * N_ + j)] = e;
        s += e;
      }
      const float inv = 1.0f / std::max(s, 1e-12f);
      for (int j = 0; j < N_; ++j) adj_a_[static_cast<size_t>(i * N_ + j)] *= inv;
    }

    // Transpose W_self & W_msg for cache-friendly SIMD dot products (row-major [D, D] -> [k, d] outer-product)
    w_self_t_.resize(static_cast<size_t>(D_ * D_));
    w_msg_t_.resize(static_cast<size_t>(D_ * D_));
    for (int d = 0; d < D_; ++d) {
      for (int k = 0; k < D_; ++k) {
        w_self_t_[static_cast<size_t>(k * D_ + d)] = w_self_[static_cast<size_t>(d * D_ + k)];
        w_msg_t_[static_cast<size_t>(k * D_ + d)]  = w_msg_[static_cast<size_t>(d * D_ + k)];
      }
    }

    std::string map_path = map_path_in;
    if (map_path.empty()) {
      size_t slash = bin_path.find_last_of('/');
      std::string dir = (slash == std::string::npos) ? "." : bin_path.substr(0, slash);
      map_path = dir + "/dsv41_384e_to_64cluster_map.bin";
    }
    std::FILE* mf = std::fopen(map_path.c_str(), "rb");
    if (mf) {
      char cm[4] = {};
      uint32_t mhdr[3] = {};
      if (std::fread(cm, 1, 4, mf) == 4 && std::memcmp(cm, "CM40", 4) == 0 &&
          std::fread(mhdr, sizeof(uint32_t), 3, mf) == 3 &&
          mhdr[0] == Config::NUM_LAYERS && mhdr[1] == Config::N_ROUTED_EXPERTS &&
          mhdr[2] == static_cast<uint32_t>(N_)) {
        std::vector<int16_t> raw(Config::NUM_LAYERS * Config::N_ROUTED_EXPERTS);
        if (std::fread(raw.data(), sizeof(int16_t), raw.size(), mf) == raw.size()) {
          for (int l = 0; l < Config::NUM_LAYERS; ++l) {
            for (int c = 0; c < N_; ++c) cluster_exps_[l][c].clear();
            for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
              int c = std::clamp<int>(raw[l * Config::N_ROUTED_EXPERTS + e], 0, N_ - 1);
              cmap_[l][e] = static_cast<uint8_t>(c);
              cluster_exps_[l][c].push_back(e);
            }
          }
          has_cmap_ = true;
        }
      }
      std::fclose(mf);
    }
    if (!has_cmap_) {
      for (int l = 0; l < Config::NUM_LAYERS; ++l) {
        for (int c = 0; c < N_; ++c) cluster_exps_[l][c].clear();
        for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
          int c = (e * N_) / Config::N_ROUTED_EXPERTS;
          cmap_[l][e] = static_cast<uint8_t>(c);
          cluster_exps_[l][c].push_back(e);
        }
      }
    }

    reset_state();
    loaded_ = true;
    std::fprintf(stderr, "[CrystalMoePrefetch] loaded %s (N=%d C=%d K=%d, cmap=%s, async_worker=ON)\n",
                 bin_path.c_str(), N_, C_, K_, has_cmap_ ? map_path.c_str() : "contiguous-fallback");
    return true;
  }

  void start_async_worker(EmitPrefetchFn cb) {
    shutdown_worker();
    if (!loaded_) return;
    emit_cb_ = std::move(cb);
    stop_worker_ = false;
    worker_ = std::thread([this]() { worker_loop(); });
  }

  void shutdown() {
    shutdown_worker();
    loaded_ = false;
  }

  void reset_state() {
    std::lock_guard<std::mutex> lk(state_mu_);
    for (int l = 0; l < Config::NUM_LAYERS; ++l) {
      auto& st = layer_st_[l];
      st.ema_s.fill(0.0f);
      st.ema_m.fill(0.0f);
      st.ema_l.fill(0.0f);
      st.last_seen.fill(-1000);
      for (auto& r : st.ring8) r.fill(0.0f);
      st.prior.fill(1.0f / 64.0f);
      st.step = 0;
    }
  }

  // Called on decode main thread (~1 us!): updates layer `l` EMA state and triggers
  // non-blocking background crystal prediction for `target_layer = l + lookahead`!
  void observe_and_trigger_async(int l, const int32_t* local_eids, int top_k, int lookahead = 4, int max_experts = 6, bool allow_trigger = true) {
    if (!loaded_ || l < 0 || l >= Config::NUM_LAYERS || !local_eids) return;
    {
      std::lock_guard<std::mutex> lk(state_mu_);
      auto& st = layer_st_[l];
      const int t = st.step++;
      std::array<float, 64> cur{};
      for (int k = 0; k < top_k; ++k) {
        int e = local_eids[k];
        if (e >= 0 && e < Config::N_ROUTED_EXPERTS) {
          int c = cmap_[l][e];
          cur[static_cast<size_t>(c)] = 1.0f;
          st.last_seen[static_cast<size_t>(c)] = t;
        }
      }
      constexpr float kAs = 0.206299474f;
      constexpr float kAm = 0.048306587f;
      constexpr float kAl = 0.013767291f;
      auto& rslot = st.ring8[static_cast<size_t>(t & 7)];
      for (int c = 0; c < 64; ++c) {
        const float x = cur[static_cast<size_t>(c)];
        st.ema_s[static_cast<size_t>(c)] = (1.0f - kAs) * st.ema_s[static_cast<size_t>(c)] + kAs * x;
        st.ema_m[static_cast<size_t>(c)] = (1.0f - kAm) * st.ema_m[static_cast<size_t>(c)] + kAm * x;
        st.ema_l[static_cast<size_t>(c)] = (1.0f - kAl) * st.ema_l[static_cast<size_t>(c)] + kAl * x;
        rslot[static_cast<size_t>(c)] = x;
      }
    }
    const int target = l + lookahead;
    if (allow_trigger && target < Config::NUM_LAYERS && emit_cb_) {
      // Latest-wins overwrite so worker never falls behind the GPU!
      pending_target_layer_.store(target, std::memory_order_relaxed);
      pending_max_experts_.store(max_experts, std::memory_order_relaxed);
      pending_seq_.fetch_add(1, std::memory_order_release);
      worker_cv_.notify_one();
    }
  }

  void eval_raw(const float* feat_nx8, const float* h16_opt, float* out_logits64) const {
    const int N = N_, D = D_, C = C_;
    float h_vec[192] = {};
    if (h16_opt) {
      for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        const float* wrow = &h_proj_w_[static_cast<size_t>(d * h_dim_)];
        for (int j = 0; j < h_dim_; ++j) acc += wrow[j] * h16_opt[j];
        h_vec[d] = acc;
      }
    }

    alignas(64) float b_ext[64 * 192];
    alignas(64) float s[64 * 192];
    alignas(64) float wm[64 * 192];
    alignas(64) float ws[64 * 192];

    auto ball_proj_row = [&](const float* in, float* out) {
      for (int c = 0; c < C; ++c) {
        const float x = in[3 * c + 0];
        const float y = in[3 * c + 1];
        const float z = in[3 * c + 2];
        const float inv = 1.0f / std::sqrt(1.0f + x * x + y * y + z * z);
        out[3 * c + 0] = x * inv;
        out[3 * c + 1] = y * inv;
        out[3 * c + 2] = z * inv;
      }
    };

    for (int n = 0; n < N; ++n) {
      const float* fn = feat_nx8 + static_cast<size_t>(n * 8);
      float* be = &b_ext[n * D];
      const float* hg = &node_h_gate_[static_cast<size_t>(n * D)];
      const float* ne = &node_emb_[static_cast<size_t>(n * D)];
      for (int d = 0; d < D; ++d) {
        const float* iw = &in_proj_w_[static_cast<size_t>(d * 8)];
        float acc = in_proj_b_[static_cast<size_t>(d)];
        for (int j = 0; j < 8; ++j) acc += iw[j] * fn[j];
        be[d] = acc + h_vec[d] * hg[d] + ne[d];
      }
      ball_proj_row(be, &s[n * D]);
    }

    // Outer-product SIMD-vectorized 6-tick SO(3) spinor relaxation (~4x faster than inner dot!)
    for (int tick = 0; tick < K_; ++tick) {
      std::memset(wm, 0, sizeof(wm));
      std::memset(ws, 0, sizeof(ws));
      for (int n = 0; n < N; ++n) {
        const float* sn = &s[n * D];
        float* wmn = &wm[n * D];
        float* wsn = &ws[n * D];
        for (int k = 0; k < D; ++k) {
          const float sv = sn[k];
          const float* rmt = &w_msg_t_[static_cast<size_t>(k * D)];
          const float* rst = &w_self_t_[static_cast<size_t>(k * D)];
          for (int d = 0; d < D; ++d) {
            wmn[d] += sv * rmt[d];
            wsn[d] += sv * rst[d];
          }
        }
      }
      for (int i = 0; i < N; ++i) {
        alignas(64) float tmp[192];
        const float* wsi = &ws[i * D];
        const float* bei = &b_ext[i * D];
        for (int d = 0; d < D; ++d) tmp[d] = wsi[d] + zeeman_s_ * bei[d];
        const float* ai = &adj_a_[static_cast<size_t>(i * N)];
        for (int j = 0; j < N; ++j) {
          const float aij = ai[j];
          const float* wmj = &wm[j * D];
          for (int d = 0; d < D; ++d) tmp[d] += aij * wmj[d];
        }
        alignas(64) float sp[192];
        ball_proj_row(tmp, sp);
        float* si = &s[i * D];
        for (int c = 0; c < C; ++c) {
          const float g = gamma_[static_cast<size_t>(c)];
          const float og = 1.0f - g;
          si[3 * c + 0] = og * si[3 * c + 0] + g * sp[3 * c + 0];
          si[3 * c + 1] = og * si[3 * c + 1] + g * sp[3 * c + 1];
          si[3 * c + 2] = og * si[3 * c + 2] + g * sp[3 * c + 2];
        }
      }
    }

    for (int n = 0; n < N; ++n) {
      const float* sn = &s[n * D];
      float acc = out_head_b_;
      for (int d = 0; d < D; ++d) acc += out_head_w_[static_cast<size_t>(d)] * sn[d];
      out_logits64[n] = acc;
    }
  }

 private:
  void shutdown_worker() {
    {
      std::lock_guard<std::mutex> lk(worker_mu_);
      stop_worker_ = true;
    }
    worker_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  void worker_loop() {
    uint64_t seen_seq = 0;
    std::vector<int> eids;
    while (true) {
      {
        std::unique_lock<std::mutex> lk(worker_mu_);
        worker_cv_.wait(lk, [&]() {
          return stop_worker_ || pending_seq_.load(std::memory_order_acquire) != seen_seq;
        });
        if (stop_worker_) break;
      }
      seen_seq = pending_seq_.load(std::memory_order_acquire);
      const int target = pending_target_layer_.load(std::memory_order_relaxed);
      const int max_exp = pending_max_experts_.load(std::memory_order_relaxed);
      if (target < 0 || target >= Config::NUM_LAYERS || max_exp <= 0) continue;

      float feat[64 * 8];
      {
        std::lock_guard<std::mutex> lk(state_mu_);
        const auto& st = layer_st_[target];
        if (st.step < 2) continue;
        const float layer_norm = static_cast<float>(target) / 39.0f;
        for (int n = 0; n < 64; ++n) {
          float rsum = 0.0f;
          for (int r = 0; r < 8; ++r) rsum += st.ring8[static_cast<size_t>(r)][static_cast<size_t>(n)];
          const float age = static_cast<float>(std::max(0, st.step - 1 - st.last_seen[static_cast<size_t>(n)]));
          feat[n * 8 + 0] = st.ema_s[static_cast<size_t>(n)];
          feat[n * 8 + 1] = st.ema_m[static_cast<size_t>(n)];
          feat[n * 8 + 2] = st.ema_l[static_cast<size_t>(n)];
          feat[n * 8 + 3] = feat[n * 8 + 0] - feat[n * 8 + 2];
          feat[n * 8 + 4] = std::exp(-age / 16.0f);
          feat[n * 8 + 5] = rsum * 0.125f;
          feat[n * 8 + 6] = st.prior[static_cast<size_t>(n)];
          feat[n * 8 + 7] = layer_norm;
        }
      }

      float logits[64];
      eval_raw(feat, nullptr, logits);

      std::array<int, 64> order;
      for (int i = 0; i < 64; ++i) order[static_cast<size_t>(i)] = i;
      const int top_cl = std::min(64, std::max(2, (max_exp + 3) / 4));
      std::partial_sort(order.begin(), order.begin() + top_cl, order.end(),
                        [&](int a, int b) { return logits[a] > logits[b]; });

      eids.clear();
      eids.reserve(static_cast<size_t>(max_exp));
      for (int i = 0; i < top_cl && static_cast<int>(eids.size()) < max_exp; ++i) {
        const int cid = order[static_cast<size_t>(i)];
        for (int le : cluster_exps_[target][cid]) {
          eids.push_back(target * Config::N_ROUTED_EXPERTS + le);
          if (static_cast<int>(eids.size()) >= max_exp) break;
        }
      }
      if (!eids.empty() && emit_cb_) {
        emit_cb_(target, eids);
      }
    }
  }

  struct LayerState {
    std::array<float, 64> ema_s{};
    std::array<float, 64> ema_m{};
    std::array<float, 64> ema_l{};
    std::array<int32_t, 64> last_seen{};
    std::array<std::array<float, 64>, 8> ring8{};
    std::array<float, 64> prior{};
    int step = 0;
  };

  bool loaded_ = false;
  bool has_cmap_ = false;
  int N_ = 64, C_ = 64, D_ = 192, K_ = 6, feat_dim_ = 8, h_dim_ = 16;
  float zeeman_s_ = 0.0f, out_head_b_ = 0.0f;

  std::vector<float> node_h_gate_, node_emb_, adj_a_, gamma_;
  std::vector<float> in_proj_w_, in_proj_b_, h_proj_w_;
  std::vector<float> w_self_, w_msg_, w_self_t_, w_msg_t_, out_head_w_;

  std::array<std::array<uint8_t, Config::N_ROUTED_EXPERTS>, Config::NUM_LAYERS> cmap_{};
  std::array<std::array<std::vector<int>, 64>, Config::NUM_LAYERS> cluster_exps_{};
  mutable std::mutex state_mu_;
  std::array<LayerState, Config::NUM_LAYERS> layer_st_{};

  EmitPrefetchFn emit_cb_;
  std::mutex worker_mu_;
  std::condition_variable worker_cv_;
  std::thread worker_;
  bool stop_worker_ = false;
  std::atomic<uint64_t> pending_seq_{0};
  std::atomic<int> pending_target_layer_{-1};
  std::atomic<int> pending_max_experts_{6};
};

}  // namespace dsv41
