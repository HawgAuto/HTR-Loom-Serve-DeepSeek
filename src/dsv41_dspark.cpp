#include "dsv41_dspark.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace dsv41 {

namespace {

// k_dspark_pick_conf_step returns the confidence head's raw score; the Loom version already returns a probability.
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }


inline constexpr const char* kSymHcMeanStrided = "k_hc_mean_strided";
inline constexpr const char* kSymDsparkAttn =
    "_ZN5dsv4112_GLOBAL__N_113k_dspark_attnEPtPKtS3_iS3_iPKfiiif";
inline constexpr const char* kSymMhcPreOnly = "k_mhc_pre_only";
inline constexpr const char* kSymMarkovAddStep = "k_dspark_markov_add_step";
inline constexpr const char* kSymPickConfStep = "k_dspark_pick_conf_step";

// Pure-Loom fast DSpark kernels (dsv41_dspark_fast.hsaco)
inline constexpr const char* kSymSeedMtpH = "dspark_seed_mtp_h";
inline constexpr const char* kSymZeroWinKv = "dspark_zero_win_kv";
inline constexpr const char* kSymMarkovFrSpecQ4Add = "dspark_markov_frspec_q4_add";
inline constexpr const char* kSymMarkovFrSpecPickConf = "dspark_markov_frspec_pick_conf";

inline uint32_t cdiv(int n, int d) {
  return static_cast<uint32_t>((n + d - 1) / d);
}

inline float bf16_to_f32_fast(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_f16_fast(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  mant += 0x1000u;
  if (mant & 0x800000u) {
    mant = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

inline int read_dspark_layers_env(int max_layers) {
  if (const char* e = std::getenv("DSV41_DSPARK_LAYERS"); e && *e) {
    const int v = std::atoi(e);
    if (v >= 1) return std::min(v, max_layers);
  }
  return max_layers;
}

inline bool env_flag(const char* name) {
  const char* e = std::getenv(name);
  return (e && *e && std::atoi(e) != 0);
}

inline int popcount32(uint32_t x) {
  return __builtin_popcount(x);
}

constexpr int kSeedChunk = 8;
constexpr int kFrSpecOovHigh = 10;  // switch to full vocab when >=10/32 tokens OOV
constexpr int kFrSpecOovLow = 6;    // switch back to FrSpec when <6/32 tokens OOV

}  // namespace

void Dsv41DSpark::init_frspec_markov_q4(const htr::HrxContext& ctx,
                                        const Dsv41Weights& weights) {
  frspec_ready_ = false;
  frspec_contiguous_ = false;
  frspec_n_hot_ = 0;
  const auto& ds = weights.dspark();
  if (!ds.markov_head || frspec_disabled_) return;

  constexpr int V = Config::VOCAB_SIZE;
  constexpr int R = Config::DSPARK_MARKOV_RANK;
  static_assert(R == 256, "Q4 FrSpec markov_head expects rank=256");

  std::vector<int32_t> hot_ids;
  hot_ids.reserve(kFrSpecMaxHot);

  // Optional frequency-sorted hot table <model_dir>/draft/frspec_hot_ids.bin (raw int32[16384]).
  const std::string hot_path = weights.model_dir() + "/draft/frspec_hot_ids.bin";
  bool loaded_file = false;
  if (!weights.model_dir().empty() && std::filesystem::exists(hot_path)) {
    std::ifstream ifs(hot_path, std::ios::binary);
    if (ifs) {
      std::vector<int32_t> tmp(kFrSpecBase);
      if (ifs.read(reinterpret_cast<char*>(tmp.data()),
                   static_cast<std::streamsize>(tmp.size() * sizeof(int32_t)))) {
        bool ok = true;
        for (int32_t id : tmp) {
          if (id < 0 || id >= V) { ok = false; break; }
        }
        if (ok) {
          hot_ids = std::move(tmp);
          loaded_file = true;
        }
      }
    }
  }
  if (!loaded_file) {
    // DeepSeek-V4.1 BPE vocab IDs 0..16383 are already ordered by BPE merge frequency,
    // which maps 1:1 to the first 256 x 64-row Wave32-SoA blocks of weights.head() (0 extra VRAM).
    hot_ids.resize(kFrSpecBase);
    for (int i = 0; i < kFrSpecBase; ++i) hot_ids[static_cast<size_t>(i)] = i;
    frspec_contiguous_ = true;
  }

  // Pad with 512 dynamic slots (seeded initially to [kFrSpecBase .. kFrSpecBase+511]).
  for (int i = 0; i < kFrSpecDyn; ++i) {
    const int32_t id = std::min(V - 1, kFrSpecBase + i);
    hot_ids.push_back(id);
  }
  frspec_n_hot_ = static_cast<int>(hot_ids.size());

  is_hot_lut_.assign(static_cast<size_t>(V), 0u);
  for (int i = 0; i < kFrSpecBase; ++i) {
    is_hot_lut_[static_cast<size_t>(hot_ids[static_cast<size_t>(i)])] = 1u;
  }

  const size_t q_u4_bytes = static_cast<size_t>(frspec_n_hot_) * 32u * sizeof(uint32_t);  // 2.06 MiB
  const size_t q_sc_bytes = static_cast<size_t>(frspec_n_hot_) * kMarkovGroups * sizeof(uint16_t);  // 0.26 MiB
  const size_t ids_bytes  = static_cast<size_t>(frspec_n_hot_) * sizeof(int32_t);

  b_mkv_q_u4_ = ctx.alloc_buffer(q_u4_bytes, true, true);
  b_mkv_q_sc_ = ctx.alloc_buffer(q_sc_bytes, true, true);
  b_mkv_hot_ids_ = ctx.alloc_buffer(ids_bytes, true, true);
  runtime_bytes_ += q_u4_bytes + q_sc_bytes + ids_bytes;

  // Symmetric per-32-group Q4 quantization ([-8..+7] stored as uint4 + 8 zero-point offset).
  const auto* src_bf16 = static_cast<const uint16_t*>(ds.markov_head.host_ptr());
  auto* dst_u4 = static_cast<uint32_t*>(b_mkv_q_u4_.host_ptr());
  auto* dst_sc = static_cast<uint16_t*>(b_mkv_q_sc_.host_ptr());
  auto* dst_id = static_cast<int32_t*>(b_mkv_hot_ids_.host_ptr());

  for (int r = 0; r < frspec_n_hot_; ++r) {
    const int32_t vid = hot_ids[static_cast<size_t>(r)];
    dst_id[r] = vid;
    const uint16_t* srow = src_bf16 + static_cast<size_t>(vid) * R;
    uint32_t* qrow = dst_u4 + static_cast<size_t>(r) * 32u;
    uint16_t* scrow = dst_sc + static_cast<size_t>(r) * kMarkovGroups;
    for (int g = 0; g < kMarkovGroups; ++g) {
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) {
        const float v = bf16_to_f32_fast(srow[g * 32 + j]);
        amax = std::max(amax, std::fabs(v));
      }
      const float sc = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      scrow[g] = f32_to_f16_fast(sc);
      for (int w = 0; w < 4; ++w) {
        uint32_t packed = 0u;
        for (int k = 0; k < 8; ++k) {
          const float v = bf16_to_f32_fast(srow[g * 32 + w * 8 + k]);
          const int q = std::clamp(static_cast<int>(std::lrintf(v * inv)), -8, 7) + 8;
          packed |= (static_cast<uint32_t>(q & 0xF) << (4 * k));
        }
        qrow[g * 4 + w] = packed;
      }
    }
  }
  frspec_ready_ = true;
}

void Dsv41DSpark::init(const htr::HrxContext& ctx,
                       const std::string& ops_hsaco_path,
                       const Dsv41Weights& weights,
                       int max_seqs) {
  if (!weights.dspark().loaded) {
    throw std::runtime_error("Dsv41DSpark::init: DSpark weights not loaded");
  }
  ctx_ = &ctx;
  max_seqs_ = std::max(1, max_seqs);
  max_mh_rows_ = std::max(Config::SLIDING_WINDOW, max_seqs_);
  runtime_bytes_ = 0;
  meta_ring_idx_ = 0;
  host_memset_fallback_ = env_flag("DSV41_DSPARK_HOST_MEMSET");
  // Default FullVocab BF16 (avoids FrSpec-16K 23% OOV penalty, +5.2 tok/s). Set DSV41_FRSPEC=1 to opt back in.
  frspec_disabled_ = env_flag("DSV41_NO_FRSPEC") || !env_flag("DSV41_FRSPEC");
  draft_tau_ = 0.80f;
  if (const char* ev = std::getenv("DSV41_DSPARK_TAU"); ev && *ev) {
    float t = std::strtof(ev, nullptr);
    if (t > 0.05f && t <= 4.0f) draft_tau_ = t;
  }

  // Support --dspark-layers 1|2|3 (instant 1L k4=8 = 1.166 GiB zero-requant mode).
  int valid_layers = 0;
  for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
    if (weights.dspark().layers[static_cast<size_t>(dl)].wq_a.valid()) ++valid_layers;
    else break;
  }
  if (valid_layers <= 0) valid_layers = Config::NUM_DRAFT_LAYERS;
  active_layers_ = read_dspark_layers_env(valid_layers);

  mod_ops_ = ctx.load_hsaco(ops_hsaco_path);
  (void)mod_ops_.get_export(kSymHcMeanStrided);
  (void)mod_ops_.get_export(kSymDsparkAttn);
  (void)mod_ops_.get_export(kSymMhcPreOnly);
  (void)mod_ops_.get_export(kSymMarkovAddStep);
  (void)mod_ops_.get_export(kSymPickConfStep);

  // Load pure-Loom fast DSpark kernels if present alongside ops hsaco (or override env).
  mod_fast_loaded_ = false;
  if (!env_flag("DSV41_NO_DSPARK_FAST_LOOM")) {
    const std::filesystem::path ops_p(ops_hsaco_path);
    std::string fast_path;
    if (const char* ev = std::getenv("DSV41_DSPARK_FAST_HSACO"); ev && *ev) {
      fast_path = ev;
    } else if (std::filesystem::exists(ops_p.parent_path() / "dsv41_dspark_fast.hsaco")) {
      fast_path = (ops_p.parent_path() / "dsv41_dspark_fast.hsaco").string();
    }
    if (!fast_path.empty() && std::filesystem::exists(fast_path)) {
      try {
        mod_fast_ = ctx.load_hsaco(fast_path);
        (void)mod_fast_.get_export(kSymSeedMtpH);
        (void)mod_fast_.get_export(kSymZeroWinKv);
        (void)mod_fast_.get_export(kSymMarkovFrSpecQ4Add);
        (void)mod_fast_.get_export(kSymMarkovFrSpecPickConf);
        mod_fast_loaded_ = true;
      } catch (const std::exception& ex) {
        std::fprintf(stderr, "[DSpark] fast Loom hsaco load skipped (%s): %s\n",
                     fast_path.c_str(), ex.what());
        mod_fast_loaded_ = false;
      }
    }
  }

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int H = Config::NUM_HEADS;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int OG = Config::O_GROUPS;
  constexpr int OLR = Config::O_LORA_RANK;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int B = Config::DSPARK_BLOCK_SIZE;
  constexpr int E = Config::DSPARK_N_EXPERTS;
  constexpr int K = Config::DSPARK_TOP_K;

  // Cache DSPARK_NOISE_TOKEN_ID embedding once (10 KiB).
  noise_emb_.resize(static_cast<size_t>(D));
  int32_t nid = Config::DSPARK_NOISE_TOKEN_ID;
  weights.embed().gather_bf16(&nid, 1, noise_emb_.data());

  auto alloc = [&](size_t bytes) -> htr::HrxBuffer {
    size_t sz = std::max<size_t>(64, bytes);
    runtime_bytes_ += sz;
    return ctx.alloc_buffer(sz, true, true);
  };

  win_kv_.resize(static_cast<size_t>(max_seqs_));
  slot_pos_.assign(static_cast<size_t>(max_seqs_), 0);
  oov_hist_.assign(static_cast<size_t>(max_seqs_), 0u);
  oov_mode_.assign(static_cast<size_t>(max_seqs_), 0u);
  for (int s = 0; s < max_seqs_; ++s) {
    for (int dl = 0; dl < active_layers_; ++dl) {
      win_kv_[static_cast<size_t>(s)][static_cast<size_t>(dl)] =
          alloc(static_cast<size_t>(Config::SLIDING_WINDOW) * HD * sizeof(uint16_t));
    }
  }

  for (int i = 0; i < 2; ++i) {
    b_draft_meta_[static_cast<size_t>(i)] = alloc(64);
    std::memset(b_draft_meta_[static_cast<size_t>(i)].host_ptr(), 0, 64);
    b_last_emb_[static_cast<size_t>(i)] = alloc(static_cast<size_t>(D) * sizeof(uint16_t));
  }
  b_noise_emb_ = alloc(static_cast<size_t>(D) * sizeof(uint16_t));
  std::memcpy(b_noise_emb_.host_ptr(), noise_emb_.data(), static_cast<size_t>(D) * sizeof(uint16_t));

  b_zero_bail_ = alloc(64);
  std::memset(b_zero_bail_.host_ptr(), 0, b_zero_bail_.size());

  b_main_hiddens_ = alloc(static_cast<size_t>(max_mh_rows_) * 3 * D * sizeof(uint16_t));
  b_main_x_       = alloc(static_cast<size_t>(kSeedChunk) * D * sizeof(uint16_t));
  b_kv_seed_      = alloc(static_cast<size_t>(kSeedChunk) * HD * sizeof(uint16_t));

  b_mtp_h_        = alloc(static_cast<size_t>(B) * Config::HC_DIM * sizeof(uint16_t));
  b_x_            = alloc(static_cast<size_t>(B) * D * sizeof(uint16_t));
  b_sub_          = alloc(static_cast<size_t>(B) * D * sizeof(uint16_t));
  // mt (2<=T<=6) fused mhc_post_mixes_nt writes 40 splits/token
  b_mhc_pmix_     = alloc(static_cast<size_t>(B) * Config::HC_MIX * 40 * sizeof(float));
  b_mhc_pss_      = alloc(static_cast<size_t>(B) * 40 * sizeof(float));
  b_mhc_pre_      = alloc(static_cast<size_t>(B) * Config::HC_MULT * sizeof(float));
  b_mhc_pre_next_ = alloc(static_cast<size_t>(B) * Config::HC_MULT * sizeof(float));
  b_mhc_id_pre_   = alloc(static_cast<size_t>(B) * Config::HC_MULT * sizeof(float));
  {
    auto* p = static_cast<float*>(b_mhc_id_pre_.host_ptr());
    for (int t = 0; t < B; ++t) {
      p[t * Config::HC_MULT + 0] = 1.0f;
      for (int m = 1; m < Config::HC_MULT; ++m) p[t * Config::HC_MULT + m] = 0.0f;
    }
  }
  b_mhc_post_     = alloc(static_cast<size_t>(B) * Config::HC_MULT * sizeof(float));
  b_mhc_comb_     = alloc(static_cast<size_t>(B) * Config::HC_MULT * Config::HC_MULT * sizeof(float));

  b_qr_           = alloc(static_cast<size_t>(B) * QLR * sizeof(uint16_t));
  b_q_            = alloc(static_cast<size_t>(B) * H * HD * sizeof(uint16_t));
  b_kv_           = alloc(static_cast<size_t>(B) * HD * sizeof(uint16_t));
  b_attn_o_       = alloc(static_cast<size_t>(B) * H * HD * sizeof(uint16_t));
  b_oa_           = alloc(static_cast<size_t>(B) * OG * OLR * sizeof(uint16_t));

  b_rlogits_      = alloc(static_cast<size_t>(B) * E * sizeof(float));
  b_topk_idx_     = alloc(static_cast<size_t>(B) * K * sizeof(int32_t));
  b_topk_w_       = alloc(static_cast<size_t>(B) * K * sizeof(float));
  b_sh_gate_      = alloc(static_cast<size_t>(B) * INTER * sizeof(float));
  b_sh_up_        = alloc(static_cast<size_t>(B) * INTER * sizeof(float));
  b_sh_mid_       = alloc(static_cast<size_t>(B) * INTER * sizeof(uint16_t));
  b_ffn_acc_      = alloc(static_cast<size_t>(B) * D * sizeof(float));

  b_mtp_logits_   = alloc(static_cast<size_t>(B) * Config::VOCAB_SIZE * sizeof(float));
  b_mtp_toks_     = alloc(static_cast<size_t>(B + 1) * sizeof(int32_t));
  b_mtp_margins_  = alloc(static_cast<size_t>(B) * sizeof(float));
  b_mtp_confs_    = alloc(static_cast<size_t>(B) * sizeof(float));

  const size_t sx_elems = std::max(static_cast<size_t>(kSeedChunk) * 3 * D,
                                   static_cast<size_t>(B) * H * HD);
  b_htr_sx_       = alloc(sx_elems * sizeof(uint16_t));
  b_htr_sy_       = alloc(std::max(static_cast<size_t>(B) * H * HD,
                                   static_cast<size_t>(B) * Config::VOCAB_SIZE) * sizeof(float));
  b_moe_xrot_     = alloc(static_cast<size_t>(B) * D * sizeof(uint16_t));
  b_moe_mid_      = alloc(static_cast<size_t>(B) * K * (2 * INTER) * sizeof(float));
  b_moe_h_        = alloc(static_cast<size_t>(B) * K * INTER * sizeof(uint16_t));
  b_moe_out_      = alloc(static_cast<size_t>(B) * K * D * sizeof(float));

  init_frspec_markov_q4(ctx, weights);
  reset_all();
  ready_ = true;
}

void Dsv41DSpark::note_emitted_token(int slot, int32_t tok) {
  if (slot < 0 || slot >= max_seqs_ || !frspec_ready_ || is_hot_lut_.empty()) return;
  const bool in_hot = (tok >= 0 && static_cast<size_t>(tok) < is_hot_lut_.size() &&
                       is_hot_lut_[static_cast<size_t>(tok)] != 0u);
  uint32_t h = (oov_hist_[static_cast<size_t>(slot)] << 1) | (in_hot ? 0u : 1u);
  oov_hist_[static_cast<size_t>(slot)] = h;
  const int oov_cnt = popcount32(h);
  if (oov_cnt >= kFrSpecOovHigh) oov_mode_[static_cast<size_t>(slot)] = 1u;
  else if (oov_cnt < kFrSpecOovLow) oov_mode_[static_cast<size_t>(slot)] = 0u;
  (void)frspec_dyn_cursor_;
}

bool Dsv41DSpark::frspec_oov_fallback(int slot) const {
  if (!frspec_ready_ || slot < 0 || slot >= max_seqs_) return true;
  return oov_mode_[static_cast<size_t>(slot)] != 0u;
}

void Dsv41DSpark::dispatch_zero_win_kv(const htr::HrxContext& ctx,
                                       int slot, int start_row, int clear_cnt) {
  if (!mod_fast_loaded_ || clear_cnt <= 0 || slot < 0 || slot >= max_seqs_) return;
  const auto& wk = win_kv_[static_cast<size_t>(slot)];
  hrx_buffer_ref_t refs[3] = {
      wk[0].ref(),
      (active_layers_ > 1 ? wk[1] : wk[0]).ref(),
      (active_layers_ > 2 ? wk[2] : wk[0]).ref(),
  };
  struct __attribute__((packed)) C {
    int32_t start_row, clear_cnt, win_mask;
  } c{start_row, clear_cnt, Config::SLIDING_WINDOW - 1};
  ctx.dispatch(mod_fast_, kSymZeroWinKv,
               static_cast<uint32_t>(active_layers_), 1u, 1u,
               refs, 3, &c, sizeof(c), 256u, 1u, 1u);
}

void Dsv41DSpark::reset_slot(int slot) {
  if (slot < 0 || slot >= max_seqs_) return;
  slot_pos_[static_cast<size_t>(slot)] = 0;
  oov_hist_[static_cast<size_t>(slot)] = 0u;
  oov_mode_[static_cast<size_t>(slot)] = 0u;
  if (mod_fast_loaded_ && ctx_ && !host_memset_fallback_) {
    dispatch_zero_win_kv(*ctx_, slot, 0, Config::SLIDING_WINDOW);
    return;
  }
  if (host_memset_fallback_) {
    for (int dl = 0; dl < active_layers_; ++dl) {
      auto& buf = win_kv_[static_cast<size_t>(slot)][static_cast<size_t>(dl)];
      std::memset(buf.host_ptr(), 0, buf.size());
    }
  }
  // Otherwise rely on slot_pos_==0 / k_pos < main_pos mask invariant (zero host memset stall).
}

void Dsv41DSpark::reset_slot_async(const htr::HrxContext& ctx, int slot) {
  if (slot < 0 || slot >= max_seqs_) return;
  slot_pos_[static_cast<size_t>(slot)] = 0;
  oov_hist_[static_cast<size_t>(slot)] = 0u;
  oov_mode_[static_cast<size_t>(slot)] = 0u;
  if (mod_fast_loaded_) {
    dispatch_zero_win_kv(ctx, slot, 0, Config::SLIDING_WINDOW);
  }
}

void Dsv41DSpark::rollback_slot(int slot, int n_tokens) {
  if (slot < 0 || slot >= max_seqs_ || n_tokens <= 0) return;
  const int old_pos = slot_pos_[static_cast<size_t>(slot)];
  const int actual = std::min(n_tokens, old_pos);
  if (actual <= 0) return;
  const int new_pos = old_pos - actual;
  if (new_pos <= 0) {
    reset_slot(slot);
    return;
  }
  slot_pos_[static_cast<size_t>(slot)] = new_pos;
  const int clear_cnt = std::min(actual, Config::SLIDING_WINDOW);
  if (mod_fast_loaded_ && ctx_ && !host_memset_fallback_) {
    dispatch_zero_win_kv(*ctx_, slot, new_pos, clear_cnt);
    return;
  }
  if (host_memset_fallback_) {
    constexpr int HD = Config::HEAD_DIM;
    const size_t row_bytes = static_cast<size_t>(HD) * sizeof(uint16_t);
    for (int dl = 0; dl < active_layers_; ++dl) {
      auto* dst = static_cast<uint8_t*>(
          win_kv_[static_cast<size_t>(slot)][static_cast<size_t>(dl)].host_ptr());
      for (int i = 0; i < clear_cnt; ++i) {
        const int r = (new_pos + i) & (Config::SLIDING_WINDOW - 1);
        std::memset(dst + static_cast<size_t>(r) * row_bytes, 0, row_bytes);
      }
    }
  }
  // Otherwise slot_pos_ invariant already protects k_pos < main_pos with 0 host stall
}

void Dsv41DSpark::rollback_slot_async(const htr::HrxContext& ctx, int slot, int n_tokens) {
  if (slot < 0 || slot >= max_seqs_ || n_tokens <= 0) return;
  const int old_pos = slot_pos_[static_cast<size_t>(slot)];
  const int actual = std::min(n_tokens, old_pos);
  if (actual <= 0) return;
  const int new_pos = old_pos - actual;
  if (new_pos <= 0) {
    reset_slot_async(ctx, slot);
    return;
  }
  slot_pos_[static_cast<size_t>(slot)] = new_pos;
  if (mod_fast_loaded_) {
    dispatch_zero_win_kv(ctx, slot, new_pos, std::min(actual, Config::SLIDING_WINDOW));
  }
}

void Dsv41DSpark::capture_win_kv(int slot, int& out_layers, std::vector<uint8_t>& dst) const {
  out_layers = 0;
  dst.clear();
  if (!ready_ || slot < 0 || slot >= max_seqs_ || active_layers_ <= 0) return;
  const size_t layer_bytes = static_cast<size_t>(Config::SLIDING_WINDOW) * Config::HEAD_DIM * sizeof(uint16_t);
  dst.resize(static_cast<size_t>(active_layers_) * layer_bytes);
  for (int dl = 0; dl < active_layers_; ++dl) {
    const auto& buf = win_kv_[static_cast<size_t>(slot)][static_cast<size_t>(dl)];
    if (!buf || !buf.host_ptr() || buf.size() < layer_bytes) {
      dst.clear();
      return;
    }
    std::memcpy(dst.data() + static_cast<size_t>(dl) * layer_bytes, buf.host_ptr(), layer_bytes);
  }
  out_layers = active_layers_;
}

bool Dsv41DSpark::restore_win_kv(int slot, int prefix_len, int num_layers, const std::vector<uint8_t>& src) {
  if (!ready_ || slot < 0 || slot >= max_seqs_ || active_layers_ <= 0) return false;
  if (num_layers != active_layers_) return false;
  const size_t layer_bytes = static_cast<size_t>(Config::SLIDING_WINDOW) * Config::HEAD_DIM * sizeof(uint16_t);
  if (src.size() < static_cast<size_t>(active_layers_) * layer_bytes) return false;
  for (int dl = 0; dl < active_layers_; ++dl) {
    auto& buf = win_kv_[static_cast<size_t>(slot)][static_cast<size_t>(dl)];
    if (!buf || !buf.host_ptr() || buf.size() < layer_bytes) return false;
    std::memcpy(buf.host_ptr(), src.data() + static_cast<size_t>(dl) * layer_bytes, layer_bytes);
  }
  slot_pos_[static_cast<size_t>(slot)] = prefix_len;
  return true;
}

void Dsv41DSpark::reset_all() {
  for (int s = 0; s < max_seqs_; ++s) reset_slot(s);
}

void Dsv41DSpark::capture_main_h(const htr::HrxContext& ctx,
                                 const htr::HrxBuffer& h_bf16,
                                 int T, int ti_slot, int row0,
                                 const htr::HrxBuffer* dst, size_t dst_off) {
  if (!ready_ || T <= 0 || ti_slot < 0 || ti_slot >= 3) return;
  constexpr int D = Config::HIDDEN_SIZE;
  const int tail = std::min(T, max_mh_rows_);
  const size_t h_off = static_cast<size_t>(row0 + T - tail) * Config::HC_DIM * sizeof(uint16_t);
  hrx_buffer_ref_t refs[3] = {
      (dst ? *dst : b_main_hiddens_).ref(dst_off),
      h_bf16.ref(h_off),
      b_zero_bail_.ref(),
  };
  struct __attribute__((packed)) C {
    int32_t T, D, ti_slot;
  } c{tail, D, ti_slot};
  ctx.dispatch(mod_ops_, kSymHcMeanStrided,
               cdiv(D, 256), static_cast<uint32_t>(tail), 1,
               refs, 3, &c, sizeof(c), 256, 1, 1);
}

void Dsv41DSpark::seed_slot_kv(const htr::HrxContext& ctx,
                               const Dsv41OpsHrx& ops,
                               const HtrW11Kernels& htr,
                               const Dsv41DSparkWeights& ds,
                               int slot, int count, int start_pos,
                               const htr::HrxBuffer& cos0,
                               int src_row_off) {
  if (!ready_ || !ds.loaded || count <= 0) return;
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41DSpark::seed_slot_kv: slot out of range");
  }
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;

  const int kept = std::min(count, max_mh_rows_);
  const int pos_base = start_pos + (count - kept);
  int done = (kept > Config::SLIDING_WINDOW) ? (kept - Config::SLIDING_WINDOW) : 0;

  while (done < kept) {
    const int c = std::min(kSeedChunk, kept - done);
    const size_t src_off = static_cast<size_t>(src_row_off + done) * 3 * D * sizeof(uint16_t);
    const int pos = pos_base + done;

    htr.dense_linear(ctx, b_main_x_, 0, b_main_hiddens_, src_off, ds.main_proj,
                     b_htr_sx_, b_htr_sy_, c, /*out_bf16=*/true);
    ops.rmsnorm(ctx, b_main_x_, 0, b_main_x_, 0, ds.main_norm, c, D, Config::RMS_EPS);

    for (int dl = 0; dl < active_layers_; ++dl) {
      const auto& lw = ds.layers[static_cast<size_t>(dl)];
      htr.dense_linear(ctx, b_kv_seed_, 0, b_main_x_, 0, lw.wkv,
                       b_htr_sx_, b_htr_sy_, c, /*out_bf16=*/true);
      ops.rmsnorm(ctx, b_kv_seed_, 0, b_kv_seed_, 0, lw.kv_norm, c, HD, Config::RMS_EPS);
      ops.rope_inplace(ctx, b_kv_seed_, 0, cos0, c, 1, HD, Config::ROPE_DIM,
                       pos, 1, /*inverse=*/false);
      ops.write_window_kv(ctx, win_kv_[static_cast<size_t>(slot)][static_cast<size_t>(dl)],
                          b_kv_seed_, c, HD, pos, Config::SLIDING_WINDOW);
    }
    done += c;
  }
  slot_pos_[static_cast<size_t>(slot)] = start_pos + count;
}

namespace {

struct DsparkCaptureGuard {
  const htr::HrxContext& ctx;
  DsparkCaptureGuard(const htr::HrxContext& c, htr::HrxGraph* g) : ctx(c) {
    ctx.set_capture_graph(g);
  }
  ~DsparkCaptureGuard() { ctx.set_capture_graph(nullptr); }
};

inline bool dspark_graph_disabled() {
  static const bool off = env_flag("DSV41_NO_DSPARK_GRAPH");
  return off;
}

inline bool dspark_fused_mhc_enabled(const Dsv41OpsHrx& ops) {
  static const bool off = env_flag("DSV41_NO_FUSED_MHC");
  return !off && ops.has_mhc_post_mixes_nt();
}

}  // namespace

bool Dsv41DSpark::run_backbone_and_head(const htr::HrxContext& ctx,
                                        const Dsv41OpsHrx& ops,
                                        const HtrW11Kernels& htr,
                                        const Dsv41Weights& weights,
                                        int slot, int32_t last_tok, int main_pos, int take,
                                        const htr::HrxBuffer& cos0,
                                        uint32_t seed_lo, uint32_t seed_hi,
                                        uint32_t dice_pos0, uint32_t branch_id,
                                        int& out_meta_slot) {
  const auto& ds = weights.dspark();
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int H = Config::NUM_HEADS;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int B = Config::DSPARK_BLOCK_SIZE;
  constexpr int E = Config::DSPARK_N_EXPERTS;
  constexpr int TOPK = Config::DSPARK_TOP_K;

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const int rope_pos = main_pos + 1;
  const bool use_fused_mhc = dspark_fused_mhc_enabled(ops);
  const bool use_graph = !dspark_graph_disabled() && htr.has_moe_dedup();

  // Decide FrSpec-16K zero-copy lm_head slice (52.4 MB vs 413.7 MB full K5 head).
  const bool use_frspec = !frspec_disabled_ && frspec_ready_ && mod_fast_loaded_ && frspec_contiguous_ &&
                          !frspec_oov_fallback(slot) &&
                          weights.head().is_soa && weights.head().k4 == 20 &&
                          weights.head().M >= kFrSpecBase;
  const HtrW11Linear& head_ref = weights.head();
  struct HeadMGuard {
    HtrW11Linear& w;
    int orig_m;
    HeadMGuard(HtrW11Linear& w_, bool slice, int new_m) : w(w_), orig_m(w_.M) {
      if (slice) w.M = new_m;
    }
    ~HeadMGuard() { w.M = orig_m; }
  };

  // Double-buffered 24-B draft metadata + 10-KiB last_emb (0 extra ctx.sync() before draft).
  const int mslot = static_cast<int>(meta_ring_idx_ & 1u);
  ++meta_ring_idx_;
  out_meta_slot = mslot;
  {
    auto* dm = static_cast<DSparkDraftMeta*>(b_draft_meta_[static_cast<size_t>(mslot)].host_ptr());
    dm->main_pos = main_pos;
    dm->rope_pos = static_cast<int32_t>(dice_pos0);
    dm->last_tok = last_tok;
    dm->seed_lo = seed_lo;
    dm->seed_hi = seed_hi;
    dm->branch_id = branch_id;
  }
  weights.embed().gather_bf16(&last_tok, 1,
                              static_cast<uint16_t*>(b_last_emb_[static_cast<size_t>(mslot)].host_ptr()));

  auto emit_seed_mtp_h = [&]() {
    if (mod_fast_loaded_ && !(carry_bf16_ && carry_alpha_ > 0.0f)) {
      hrx_buffer_ref_t refs[5] = {
          b_mtp_h_.ref(),
          b_last_emb_[static_cast<size_t>(mslot)].ref(),
          b_noise_emb_.ref(),
          b_mtp_toks_.ref(),
          b_draft_meta_[static_cast<size_t>(mslot)].ref(),
      };
      struct __attribute__((packed)) C {
        int32_t D, B, HC;
      } c{D, B, Config::HC_MULT};
      ctx.dispatch(mod_fast_, kSymSeedMtpH, 1u, 1u, 1u, refs, 5, &c, sizeof(c), 256u, 1u, 1u);
    } else {
      ctx.sync();
      auto* mh = static_cast<uint16_t*>(b_mtp_h_.host_ptr());
      const auto* emb0 = static_cast<const uint16_t*>(b_last_emb_[static_cast<size_t>(mslot)].host_ptr());
      for (int m = 0; m < Config::HC_MULT; ++m) {
        std::memcpy(mh + static_cast<size_t>(m) * D, emb0, static_cast<size_t>(D) * sizeof(uint16_t));
      }
      auto f32_to_bf16 = [](float x) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
      };
      for (int t = 1; t < B; ++t) {
        const bool do_carry = (carry_bf16_ != nullptr && carry_alpha_ > 0.0f);
        if (!do_carry) {
          for (int m = 0; m < Config::HC_MULT; ++m) {
            std::memcpy(mh + (static_cast<size_t>(t) * Config::HC_MULT + m) * D,
                        noise_emb_.data(), static_cast<size_t>(D) * sizeof(uint16_t));
          }
        } else {
          const uint16_t* crow = carry_bf16_ + static_cast<size_t>(t - 1) * D;
          const float a = carry_alpha_;
          const float b = 1.0f - a;
          uint16_t* dst0 = mh + (static_cast<size_t>(t) * Config::HC_MULT + 0) * D;
          for (int d = 0; d < D; ++d) {
            const float v = b * bf16_to_f32_fast(noise_emb_[static_cast<size_t>(d)]) +
                            a * bf16_to_f32_fast(crow[d]);
            dst0[d] = f32_to_bf16(v);
          }
          for (int m = 1; m < Config::HC_MULT; ++m) {
            std::memcpy(mh + (static_cast<size_t>(t) * Config::HC_MULT + m) * D,
                        dst0, static_cast<size_t>(D) * sizeof(uint16_t));
          }
        }
      }
      static_cast<int32_t*>(b_mtp_toks_.host_ptr())[B] = last_tok;
    }
  };

  auto emit_pre_attn = [&](int dl, bool mhc_ready) {
    const auto& lw = ds.layers[static_cast<size_t>(dl)];
    if (!mhc_ready) {
      ops.mhc_mixes_part(ctx, b_mhc_pmix_, b_mhc_pss_, b_mtp_h_, lw.hc_attn_fn, B, D);
      ops.mhc_sinkhorn_finish(ctx, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                              b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                              B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
    }
    const auto& prev_pre = (dl == 0) ? b_mhc_id_pre_ : b_mhc_pre_;
    ops.mhc_pre_rmsnorm(ctx, b_x_, b_mtp_h_, prev_pre, lw.attn_norm, B, D, Config::RMS_EPS);
    htr.dense_linear(ctx, b_qr_, 0, b_x_, 0, lw.wq_a, b_htr_sx_, b_htr_sy_, B, true);
    ops.rmsnorm(ctx, b_qr_, 0, b_qr_, 0, lw.q_norm, B, QLR, Config::RMS_EPS);
    htr.dense_linear(ctx, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_htr_sy_, B, true);
    htr.dense_linear(ctx, b_kv_, 0, b_x_, 0, lw.wkv, b_htr_sx_, b_htr_sy_, B, true);
    ops.rmsnorm(ctx, b_kv_, 0, b_kv_, 0, lw.kv_norm, B, HD, Config::RMS_EPS);
  };

  auto emit_post_attn_ffn = [&](int dl, bool fuse_next_attn) {
    const auto& lw = ds.layers[static_cast<size_t>(dl)];
    if (lw.wo_a_packed.valid() && htr.has_woa8_packed()) {
      htr.woa_8group_packed(ctx, b_oa_, b_attn_o_, lw.wo_a_packed, b_htr_sx_, b_htr_sy_, B);
    } else {
      htr.woa_8group(ctx, b_oa_, b_attn_o_, lw.wo_a, b_htr_sx_, b_htr_sy_, B);
    }
    htr.dense_linear(ctx, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_htr_sy_, B, true);
    if (use_fused_mhc) {
      ops.mhc_post_mixes_nt(ctx, b_mtp_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                            b_mhc_pmix_, b_mhc_pss_,
                            b_sub_, b_mtp_h_, b_mhc_post_, b_mhc_comb_,
                            lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                            B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                            /*sub_is_f32=*/false);
    } else {
      ops.mhc_post(ctx, b_mtp_h_, b_sub_, b_mtp_h_, b_mhc_post_, b_mhc_comb_, B, D);
      ops.mhc_mixes_part(ctx, b_mhc_pmix_, b_mhc_pss_, b_mtp_h_, lw.hc_ffn_fn, B, D);
      ops.mhc_sinkhorn_finish(ctx, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                              b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                              B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
    }
    ops.mhc_pre_rmsnorm(ctx, b_x_, b_mtp_h_, b_mhc_pre_next_, lw.ffn_norm, B, D, Config::RMS_EPS);

    ops.bf16_linear(ctx, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, B, E, D, false);
    ops.router_topk(ctx, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                    B, E, TOPK, 0, /*route_scale=*/1.0f);

    htr.dense_linear(ctx, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_htr_sy_, B, false);
    htr.dense_linear(ctx, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_htr_sy_, B, false);
    ops.swiglu_bf16(ctx, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, B, INTER, Config::SWIGLU_LIMIT);
    htr.dense_linear(ctx, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_htr_sy_, B, false);

    htr.moe_routed_decode(ctx, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                          b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                          B, TOPK, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR);

    if (fuse_next_attn) {
      const auto& nlw = ds.layers[static_cast<size_t>(dl + 1)];
      ops.mhc_post_mixes_nt(ctx, b_mtp_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                            b_mhc_pmix_, b_mhc_pss_,
                            b_ffn_acc_, b_mtp_h_, b_mhc_post_, b_mhc_comb_,
                            nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                            B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                            /*sub_is_f32=*/true);
    } else if (ops.has_mhc_post_f32()) {
      ops.mhc_post_f32(ctx, b_mtp_h_, b_ffn_acc_, b_mtp_h_, b_mhc_post_, b_mhc_comb_, B, D);
    } else {
      ops.f32_to_bf16(ctx, b_sub_, b_ffn_acc_, static_cast<size_t>(B) * D);
      ops.mhc_post(ctx, b_mtp_h_, b_sub_, b_mtp_h_, b_mhc_post_, b_mhc_comb_, B, D);
    }
  };

  auto emit_final_head = [&](int tk) {
    {
      hrx_buffer_ref_t refs[3] = {b_sub_.ref(), b_mtp_h_.ref(), b_mhc_pre_.ref()};
      struct __attribute__((packed)) C {
        int32_t T, D;
      } c{tk, D};
      ctx.dispatch(mod_ops_, kSymMhcPreOnly,
                   cdiv(D, 256), static_cast<uint32_t>(tk), 1,
                   refs, 3, &c, sizeof(c), 256, 1, 1);
    }
    ops.rmsnorm(ctx, b_x_, 0, b_sub_, 0, ds.final_norm, tk, D, Config::RMS_EPS);
    HeadMGuard hmg(const_cast<HtrW11Linear&>(head_ref), use_frspec, kFrSpecBase);
    htr.dense_linear(ctx, b_mtp_logits_, 0, b_x_, 0, head_ref,
                     b_htr_sx_, b_htr_sy_, tk, /*out_bf16=*/false);
  };

  auto run_attn_bridge = [&](int dl) {
    const auto& lw = ds.layers[static_cast<size_t>(dl)];
    ops.rope_inplace(ctx, b_q_, 0, cos0, B, H, HD, Config::ROPE_DIM,
                     rope_pos, 1, /*inverse=*/false);
    ops.rope_inplace(ctx, b_kv_, 0, cos0, B, 1, HD, Config::ROPE_DIM,
                     rope_pos, 1, /*inverse=*/false);
    {
      hrx_buffer_ref_t refs[5] = {
          b_attn_o_.ref(),
          b_q_.ref(),
          win_kv_[static_cast<size_t>(slot)][static_cast<size_t>(dl)].ref(),
          b_kv_.ref(),
          lw.attn_sink.ref(),
      };
      struct __attribute__((packed)) C {
        int32_t win_size, block_size, H, D, start_pos;
        float scale;
      } c{Config::SLIDING_WINDOW, B, H, HD, main_pos, attn_scale};
      ctx.dispatch(mod_ops_, kSymDsparkAttn,
                   static_cast<uint32_t>(H), static_cast<uint32_t>(B), 1,
                   refs, 5, &c, sizeof(c), 128, 1, 1);
    }
    ops.rope_inplace(ctx, b_attn_o_, 0, cos0, B, H, HD, Config::ROPE_DIM,
                     rope_pos, 1, /*inverse=*/true);
  };

  // NOTE: No ctx.sync() before seed dspark_seed_mtp_h runs directly on GPU stream from
  // double-buffered host-mapped b_last_emb_[mslot] + 24-B b_draft_meta_[mslot].
  if (use_graph && active_layers_ >= 1 && active_layers_ <= 3) {
    emit_seed_mtp_h();
    if (!graph_ready_ || graph_fused_mhc_ != use_fused_mhc ||
        graph_frspec_mode_ != use_frspec || graph_active_layers_ != active_layers_) {
      g_pre0_.begin(ctx.gpu());
      { DsparkCaptureGuard cg(ctx, &g_pre0_); emit_pre_attn(0, false); }
      g_pre0_.instantiate(ctx.compute_queue());

      if (active_layers_ >= 2) {
        g_mid01_.begin(ctx.gpu());
        {
          DsparkCaptureGuard cg(ctx, &g_mid01_);
          emit_post_attn_ffn(0, use_fused_mhc);
          emit_pre_attn(1, use_fused_mhc);
        }
        g_mid01_.instantiate(ctx.compute_queue());
      }
      if (active_layers_ >= 3) {
        g_mid12_.begin(ctx.gpu());
        {
          DsparkCaptureGuard cg(ctx, &g_mid12_);
          emit_post_attn_ffn(1, use_fused_mhc);
          emit_pre_attn(2, use_fused_mhc);
        }
        g_mid12_.instantiate(ctx.compute_queue());
      }

      g_post_ready_.fill(false);
      graph_fused_mhc_ = use_fused_mhc;
      graph_frspec_mode_ = use_frspec;
      graph_active_layers_ = active_layers_;
      graph_ready_ = true;
    }
    if (!g_post_ready_[static_cast<size_t>(take)]) {
      auto& gp = g_post_head_[static_cast<size_t>(take)];
      gp.begin(ctx.gpu());
      {
        DsparkCaptureGuard cg(ctx, &gp);
        emit_post_attn_ffn(active_layers_ - 1, false);
        emit_final_head(take);
      }
      gp.instantiate(ctx.compute_queue());
      g_post_ready_[static_cast<size_t>(take)] = true;
    }
    g_pre0_.launch(ctx.stream());
    run_attn_bridge(0);
    if (active_layers_ >= 2) {
      g_mid01_.launch(ctx.stream());
      run_attn_bridge(1);
    }
    if (active_layers_ >= 3) {
      g_mid12_.launch(ctx.stream());
      run_attn_bridge(2);
    }
    g_post_head_[static_cast<size_t>(take)].launch(ctx.stream());
  } else {
    emit_seed_mtp_h();
    for (int dl = 0; dl < active_layers_; ++dl) {
      const bool mhc_ready = (dl > 0) && use_fused_mhc;
      const bool fuse_next = (dl + 1 < active_layers_) && use_fused_mhc;
      emit_pre_attn(dl, mhc_ready);
      run_attn_bridge(dl);
      emit_post_attn_ffn(dl, fuse_next);
    }
    emit_final_head(take);
  }
  return use_frspec;
}

int Dsv41DSpark::draft_slot(const htr::HrxContext& ctx,
                            const Dsv41OpsHrx& ops,
                            const HtrW11Kernels& htr,
                            const Dsv41Weights& weights,
                            int slot, int32_t last_tok, int main_pos, int K,
                            const htr::HrxBuffer& cos0,
                            int32_t* draft_toks, float* draft_conf) {
  const auto& ds = weights.dspark();
  if (!ready_ || !ds.loaded || K <= 0) return 0;
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41DSpark::draft_slot: slot out of range");
  }
  if (!weights.head().valid()) {
    throw std::runtime_error("Dsv41DSpark::draft_slot: LM head not loaded");
  }

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int B = Config::DSPARK_BLOCK_SIZE;
  constexpr int V = Config::VOCAB_SIZE;
  constexpr int R = Config::DSPARK_MARKOV_RANK;

  const int take = std::min(K, B);
  int mslot = 0;
  const bool use_frspec = run_backbone_and_head(
      ctx, ops, htr, weights, slot, last_tok, main_pos, take, cos0,
      0u, 0u, static_cast<uint32_t>(main_pos + 1), 0u, mslot);

  const bool use_q4_mkv = !frspec_disabled_ && mod_fast_loaded_ && frspec_ready_ && !frspec_oov_fallback(slot);
  const int V_eff = use_frspec ? kFrSpecBase : V;
  const int n_hot_eff = use_frspec ? kFrSpecBase : frspec_n_hot_;
  const int out_mode = use_frspec ? 0 : 1;

  // Chained Markov head addition + argmax + confidence head (ZERO intermediate CPU syncs).
  for (int step = 0; step < take; ++step) {
    if (use_q4_mkv) {
      hrx_buffer_ref_t refs[6] = {
          b_mtp_logits_.ref(),
          ds.markov_embed.ref(),
          b_mkv_q_u4_.ref(),
          b_mkv_q_sc_.ref(),
          b_mkv_hot_ids_.ref(),
          b_mtp_toks_.ref(),
      };
      struct __attribute__((packed)) C {
        int32_t step, init_tok, n_hot, V_eff, out_mode, num_wg;
      } c{step, last_tok, n_hot_eff, V_eff, out_mode, 40};
      ctx.dispatch(mod_fast_, kSymMarkovFrSpecQ4Add,
                   40u, 1u, 1u, refs, 6, &c, sizeof(c), 256u, 1u, 1u);

      hrx_buffer_ref_t prefs[9] = {
          b_mtp_toks_.ref(),
          b_mtp_margins_.ref(),
          b_mtp_confs_.ref(),
          b_mtp_logits_.ref(),
          b_mkv_hot_ids_.ref(),
          ds.conf_proj.ref(),
          b_sub_.ref(),
          ds.markov_embed.ref(),
          b_draft_meta_[static_cast<size_t>(mslot)].ref(),
      };
      struct __attribute__((packed)) PC {
        int32_t step, V_eff, D, R, use_hot_ids, inv_temp_bits;
      } pc{step, V_eff, D, R, use_frspec ? 1 : 0, 0};
      ctx.dispatch(mod_fast_, kSymMarkovFrSpecPickConf,
                   1u, 1u, 1u, prefs, 9, &pc, sizeof(pc), 256u, 1u, 1u);
    } else {
      {
        hrx_buffer_ref_t refs[4] = {
            b_mtp_logits_.ref(),
            ds.markov_embed.ref(),
            ds.markov_head.ref(),
            b_mtp_toks_.ref(),
        };
        struct __attribute__((packed)) C {
          int32_t step, init_tok, V, R;
        } c{step, last_tok, V, R};
        ctx.dispatch(mod_ops_, kSymMarkovAddStep,
                     cdiv(V, 8), 1, 1,
                     refs, 4, &c, sizeof(c), 256, 1, 1);
      }
      {
        hrx_buffer_ref_t refs[7] = {
            b_mtp_toks_.ref(),
            b_mtp_margins_.ref(),
            b_mtp_confs_.ref(),
            b_mtp_logits_.ref(),
            ds.conf_proj.ref(),
            b_sub_.ref(),
            ds.markov_embed.ref(),
        };
        struct __attribute__((packed)) C {
          int32_t step, init_tok, V, D, R;
        } c{step, last_tok, V, D, R};
        ctx.dispatch(mod_ops_, kSymPickConfStep,
                     1, 1, 1,
                     refs, 7, &c, sizeof(c), 256, 1, 1);
      }
    }
  }

  ctx.sync();

  const auto* h_toks = static_cast<const int32_t*>(b_mtp_toks_.host_ptr());
  const auto* h_conf = static_cast<const float*>(b_mtp_confs_.host_ptr());
  for (int i = 0; i < take; ++i) {
    if (draft_toks) draft_toks[i] = h_toks[i];
    if (draft_conf) draft_conf[i] = use_q4_mkv ? h_conf[i] : sigmoid(h_conf[i]);
  }
  return take;
}

int Dsv41DSpark::draft_slot_dice(const htr::HrxContext& ctx,
                                 const Dsv41OpsHrx& ops,
                                 const HtrW11Kernels& htr,
                                 const Dsv41Weights& weights,
                                 int slot, int32_t last_tok, int main_pos, int K,
                                 const htr::HrxBuffer& cos0,
                                 const htr::SamplingParams& sp,
                                 uint32_t seed_lo, uint32_t seed_hi, uint32_t draft_pos0,
                                 htr::SparseProbs& probs, htr::SamplerScratch& scratch,
                                 int32_t* draft_toks, float* draft_conf,
                                 uint32_t branch_id) {
  const auto& ds = weights.dspark();
  if (!ready_ || !ds.loaded || K <= 0) return 0;
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41DSpark::draft_slot_dice: slot out of range");
  }
  if (!weights.head().valid()) {
    throw std::runtime_error("Dsv41DSpark::draft_slot_dice: LM head not loaded");
  }

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int B = Config::DSPARK_BLOCK_SIZE;
  constexpr int V = Config::VOCAB_SIZE;
  constexpr int R = Config::DSPARK_MARKOV_RANK;

  const int take = std::min(K, B);
  int mslot = 0;
  const bool use_frspec = run_backbone_and_head(
      ctx, ops, htr, weights, slot, last_tok, main_pos, take, cos0,
      seed_lo, seed_hi, draft_pos0, branch_id, mslot);

  const bool use_q4_mkv = !frspec_disabled_ && mod_fast_loaded_ && frspec_ready_ && !frspec_oov_fallback(slot);
  const bool gpu_dice_ok = mod_fast_loaded_ && (sp.top_k == 0) && (sp.top_p >= 0.9999f) &&
                           (sp.temperature > 1e-6f);

  // Fast 100% GPU Philox-Gumbel DICE loop: ZERO ctx.sync() inside the 5-step loop
  if (gpu_dice_ok && (use_q4_mkv || !use_frspec)) {
    const int V_eff = use_frspec ? kFrSpecBase : V;
    const int n_hot_eff = use_frspec ? kFrSpecBase : frspec_n_hot_;
    const int out_mode = use_frspec ? 0 : 1;
    const float inv_t = 1.0f / (sp.temperature * draft_tau_);
    int32_t inv_t_bits = 0;
    std::memcpy(&inv_t_bits, &inv_t, sizeof(inv_t_bits));

    for (int step = 0; step < take; ++step) {
      if (use_q4_mkv) {
        hrx_buffer_ref_t refs[6] = {
            b_mtp_logits_.ref(),
            ds.markov_embed.ref(),
            b_mkv_q_u4_.ref(),
            b_mkv_q_sc_.ref(),
            b_mkv_hot_ids_.ref(),
            b_mtp_toks_.ref(),
        };
        struct __attribute__((packed)) C {
          int32_t step, init_tok, n_hot, V_eff, out_mode, num_wg;
        } c{step, last_tok, n_hot_eff, V_eff, out_mode, 40};
        ctx.dispatch(mod_fast_, kSymMarkovFrSpecQ4Add,
                     40u, 1u, 1u, refs, 6, &c, sizeof(c), 256u, 1u, 1u);
      } else {
        hrx_buffer_ref_t refs[4] = {
            b_mtp_logits_.ref(),
            ds.markov_embed.ref(),
            ds.markov_head.ref(),
            b_mtp_toks_.ref(),
        };
        struct __attribute__((packed)) C {
          int32_t step, init_tok, V, R;
        } c{step, last_tok, V, R};
        ctx.dispatch(mod_ops_, kSymMarkovAddStep,
                     cdiv(V, 8), 1, 1, refs, 4, &c, sizeof(c), 256, 1, 1);
      }
      hrx_buffer_ref_t prefs[9] = {
          b_mtp_toks_.ref(),
          b_mtp_margins_.ref(),
          b_mtp_confs_.ref(),
          b_mtp_logits_.ref(),
          (use_frspec ? b_mkv_hot_ids_ : b_mtp_toks_).ref(),
          ds.conf_proj.ref(),
          b_sub_.ref(),
          ds.markov_embed.ref(),
          b_draft_meta_[static_cast<size_t>(mslot)].ref(),
      };
      struct __attribute__((packed)) PC {
        int32_t step, V_eff, D, R, use_hot_ids, inv_temp_bits;
      } pc{step, V_eff, D, R, use_frspec ? 1 : 0, inv_t_bits};
      ctx.dispatch(mod_fast_, kSymMarkovFrSpecPickConf,
                   1u, 1u, 1u, prefs, 9, &pc, sizeof(pc), 256u, 1u, 1u);
    }

    ctx.sync();
    const auto* h_toks = static_cast<const int32_t*>(b_mtp_toks_.host_ptr());
    const auto* h_conf = static_cast<const float*>(b_mtp_confs_.host_ptr());
    for (int i = 0; i < take; ++i) {
      if (draft_toks) draft_toks[i] = h_toks[i];
      if (draft_conf) draft_conf[i] = h_conf[i];
    }
    return take;
  }

  // Fallback for top_k > 0 / top_p < 1.0 (filtered sparse probabilities on CPU, exact branch_id).
  auto* h_logits = static_cast<const float*>(b_mtp_logits_.host_ptr());
  auto* h_toks = static_cast<int32_t*>(b_mtp_toks_.host_ptr());
  auto* h_conf = static_cast<const float*>(b_mtp_confs_.host_ptr());
  const auto* h_hot = use_frspec ? static_cast<const int32_t*>(b_mkv_hot_ids_.host_ptr()) : nullptr;
  const int V_eff = use_frspec ? kFrSpecBase : V;

  for (int step = 0; step < take; ++step) {
    if (use_q4_mkv) {
      hrx_buffer_ref_t refs[6] = {
          b_mtp_logits_.ref(),
          ds.markov_embed.ref(),
          b_mkv_q_u4_.ref(),
          b_mkv_q_sc_.ref(),
          b_mkv_hot_ids_.ref(),
          b_mtp_toks_.ref(),
      };
      struct __attribute__((packed)) C {
        int32_t step, init_tok, n_hot, V_eff, out_mode, num_wg;
      } c{step, last_tok, use_frspec ? kFrSpecBase : frspec_n_hot_, V_eff, use_frspec ? 0 : 1, 40};
      ctx.dispatch(mod_fast_, kSymMarkovFrSpecQ4Add,
                   40u, 1u, 1u, refs, 6, &c, sizeof(c), 256u, 1u, 1u);
    } else {
      hrx_buffer_ref_t refs[4] = {
          b_mtp_logits_.ref(),
          ds.markov_embed.ref(),
          ds.markov_head.ref(),
          b_mtp_toks_.ref(),
      };
      struct __attribute__((packed)) C {
        int32_t step, init_tok, V, R;
      } c{step, last_tok, V, R};
      ctx.dispatch(mod_ops_, kSymMarkovAddStep,
                   cdiv(V, 8), 1, 1, refs, 4, &c, sizeof(c), 256, 1, 1);
    }
    {
      hrx_buffer_ref_t refs[7] = {
          b_mtp_toks_.ref(),
          b_mtp_margins_.ref(),
          b_mtp_confs_.ref(),
          b_mtp_logits_.ref(),
          ds.conf_proj.ref(),
          b_sub_.ref(),
          ds.markov_embed.ref(),
      };
      struct __attribute__((packed)) C {
        int32_t step, init_tok, V, D, R;
      } c{step, last_tok, V_eff, D, R};
      ctx.dispatch(mod_ops_, kSymPickConfStep,
                   1, 1, 1, refs, 7, &c, sizeof(c), 256, 1, 1);
    }
    ctx.sync();
    const float* row = h_logits + static_cast<size_t>(step) * V_eff;
    htr::SamplingParams sp_draft = sp;
    if (sp_draft.temperature > 1e-6f) sp_draft.temperature *= draft_tau_;
    (void)htr::compute_filtered_probs_sparse(row, V_eff, sp_draft, probs, scratch);
    const int32_t local_tok = htr::sample_gumbel_max_sparse(
        probs, seed_lo, seed_hi, draft_pos0 + static_cast<uint32_t>(step), branch_id);
    const int32_t d_tok = h_hot ? h_hot[local_tok] : local_tok;
    h_toks[step] = d_tok;
    if (draft_toks) draft_toks[step] = d_tok;
    if (draft_conf) draft_conf[step] = sigmoid(h_conf[step]);
  }
  return take;
}

bool Dsv41DSpark::draft_backbone_only(const htr::HrxContext& ctx,
                                      const Dsv41OpsHrx& ops,
                                      const HtrW11Kernels& htr,
                                      const Dsv41Weights& weights,
                                      int slot, int32_t last_tok, int main_pos, int K,
                                      const htr::HrxBuffer& cos0) {
  const auto& ds = weights.dspark();
  if (!ready_ || !ds.loaded || K <= 0) return false;
  const int take = std::min(K, Config::DSPARK_BLOCK_SIZE);
  int mslot = 0;
  const bool use_frspec = run_backbone_and_head(
      ctx, ops, htr, weights, slot, last_tok, main_pos, take, cos0,
      0u, 0u, static_cast<uint32_t>(main_pos + 1), 0u, mslot);
  ctx.sync();
  return use_frspec;
}

void Dsv41DSpark::dispatch_markov_add_gpu(const htr::HrxContext& ctx,
                                          const Dsv41Weights& weights,
                                          int step, int32_t prev_tok) {
  const auto& ds = weights.dspark();
  constexpr int V = Config::VOCAB_SIZE;
  constexpr int R = Config::DSPARK_MARKOV_RANK;
  auto* h_toks = static_cast<int32_t*>(b_mtp_toks_.host_ptr());
  if (step > 0) h_toks[step - 1] = prev_tok;
  hrx_buffer_ref_t refs[4] = {
      b_mtp_logits_.ref(),
      ds.markov_embed.ref(),
      ds.markov_head.ref(),
      b_mtp_toks_.ref(),
  };
  struct __attribute__((packed)) C {
    int32_t step, init_tok, V, R;
  } c{step, prev_tok, V, R};
  ctx.dispatch(mod_ops_, kSymMarkovAddStep,
               cdiv(V, 8), 1, 1,
               refs, 4, &c, sizeof(c), 256, 1, 1);
  ctx.sync();
}

}  // namespace dsv41
