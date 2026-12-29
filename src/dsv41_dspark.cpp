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

// True for temperature sampling without top_k or top_p, which the GPU picks by itself.
inline bool gpu_sampled(const DSparkDraftJob& job) {
  return job.sp && job.sp->top_k == 0 && job.sp->top_p >= 0.9999f && job.sp->temperature > 1e-6f;
}

// k_dspark_pick_conf_step returns the confidence head's raw score; the Loom version already returns a probability.
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }


inline constexpr const char* kSymHcMeanStrided = "k_hc_mean_strided";
inline constexpr const char* kSymDsparkAttn =
    "_ZN5dsv4112_GLOBAL__N_113k_dspark_attnEPtPKtS3_iS3_iPKfiiif";
inline constexpr const char* kSymMhcPreOnly = "k_mhc_pre_only";
inline constexpr const char* kSymMarkovAddStep = "k_dspark_markov_add_step";
inline constexpr const char* kSymMarkovAddStepQ4 = "k_dspark_markov_add_step_q4";
inline constexpr const char* kSymMarkovAddStepQ4V2 = "k_dspark_markov_add_step_q4_v2";
inline constexpr const char* kSymKvNormRopeMeta = "k_dspark_kv_norm_rope_meta";
inline constexpr const char* kSymDsparkAttnRopeBf16 = "k_dspark_attn_rope_bf16";
inline constexpr const char* kSymPickConfStep = "k_dspark_pick_conf_step";
inline constexpr const char* kSymPickConfPart = "k_dspark_pick_conf_part";
inline constexpr const char* kSymPickConfFinish = "k_dspark_pick_conf_finish";
inline constexpr const char* kSymCandidates = "k_dspark_candidates";
inline constexpr const char* kSymTop8Step = "k_dspark_top8_step";
inline constexpr const char* kSymTreeInitMeta = "k_dspark_tree_init_meta";
inline constexpr const char* kSymMarkovAddStepQ4V2Oop = "k_dspark_markov_add_step_q4_v2_oop";
inline constexpr const char* kSymCandidatesMeta = "k_dspark_candidates_meta";
inline constexpr const char* kSymTop8StepMeta = "k_dspark_top8_step_meta";

// Pure-Loom fast DSpark kernels (dsv41_dspark_fast.hsaco)
inline constexpr const char* kSymSeedMtpH = "dspark_seed_mtp_h";
inline constexpr const char* kSymZeroWinKv = "dspark_zero_win_kv";
inline constexpr const char* kSymMarkovFrSpecQ4Add = "dspark_markov_frspec_q4_add";
inline constexpr const char* kSymMarkovFrSpecPickConf = "dspark_markov_frspec_pick_conf";

// Bytes between chats in the small per-chat buffers (tokens, margins, confidences, metadata).
inline constexpr size_t kChatStride = 64;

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
  use_markov_q4_ = !env_flag("DSV41_NO_MARKOV_Q4");
  if (use_markov_q4_) {
    try { (void)mod_ops_.get_export(kSymMarkovAddStepQ4); } catch (...) { use_markov_q4_ = false; }
  }
  use_markov_q4_v2_ = use_markov_q4_ && !env_flag("DSV41_NO_DSPARK_MKV_V2");
  if (use_markov_q4_v2_) {
    try { (void)mod_ops_.get_export(kSymMarkovAddStepQ4V2); } catch (...) { use_markov_q4_v2_ = false; }
  }
  has_single_graph_ops_ = !env_flag("DSV41_NO_DSPARK_SINGLE_GRAPH");
  if (has_single_graph_ops_) {
    try {
      (void)mod_ops_.get_export(kSymKvNormRopeMeta);
      (void)mod_ops_.get_export(kSymDsparkAttnRopeBf16);
    } catch (...) {
      has_single_graph_ops_ = false;
    }
  }
  (void)mod_ops_.get_export(kSymPickConfStep);
  has_par_pick_conf_ = !env_flag("DSV41_NO_PAR_DSPARK_PICK");
  if (has_par_pick_conf_) {
    try {
      (void)mod_ops_.get_export(kSymPickConfPart);
      (void)mod_ops_.get_export(kSymPickConfFinish);
    } catch (...) {
      has_par_pick_conf_ = false;
    }
  }
  (void)mod_ops_.get_export(kSymCandidates);
  (void)mod_ops_.get_export(kSymTop8Step);
  has_tree_graph_ops_ = use_markov_q4_v2_ && !env_flag("DSV41_NO_DSPARK_TREE_GRAPH");
  if (has_tree_graph_ops_) {
    try {
      (void)mod_ops_.get_export(kSymTreeInitMeta);
      (void)mod_ops_.get_export(kSymMarkovAddStepQ4V2Oop);
      (void)mod_ops_.get_export(kSymCandidatesMeta);
      (void)mod_ops_.get_export(kSymTop8StepMeta);
    } catch (...) {
      has_tree_graph_ops_ = false;
    }
  }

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
  single_graphs_.clear();
  single_graphs_.resize(static_cast<size_t>(max_seqs_));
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
    b_draft_meta_[static_cast<size_t>(i)] = alloc(kMaxDraftChats * kChatStride);
    std::memset(b_draft_meta_[static_cast<size_t>(i)].host_ptr(), 0, kMaxDraftChats * kChatStride);
    b_last_emb_[static_cast<size_t>(i)] = alloc(static_cast<size_t>(kMaxDraftChats) * D * sizeof(uint16_t));
  }
  b_noise_emb_ = alloc(static_cast<size_t>(D) * sizeof(uint16_t));
  std::memcpy(b_noise_emb_.host_ptr(), noise_emb_.data(), static_cast<size_t>(D) * sizeof(uint16_t));

  b_zero_bail_ = alloc(64);
  std::memset(b_zero_bail_.host_ptr(), 0, b_zero_bail_.size());

  b_main_hiddens_ = alloc(static_cast<size_t>(max_mh_rows_) * 3 * D * sizeof(uint16_t));
  b_main_x_       = alloc(static_cast<size_t>(kSeedChunk) * D * sizeof(uint16_t));
  b_kv_seed_      = alloc(static_cast<size_t>(kSeedChunk) * HD * sizeof(uint16_t));

  const size_t chats = static_cast<size_t>(std::min(max_seqs_, kMaxDraftChats));
  const size_t rows = chats * B;
  b_mtp_h_        = alloc(rows * Config::HC_DIM * sizeof(uint16_t));
  b_x_            = alloc(rows * D * sizeof(uint16_t));
  b_sub_          = alloc(rows * D * sizeof(uint16_t));
  // mt (2<=T<=6) fused mhc_post_mixes_nt writes 40 splits/token
  b_mhc_pmix_     = alloc(rows * Config::HC_MIX * 40 * sizeof(float));
  b_mhc_pss_      = alloc(rows * 40 * sizeof(float));
  b_mhc_pre_      = alloc(rows * Config::HC_MULT * sizeof(float));
  b_mhc_pre_next_ = alloc(rows * Config::HC_MULT * sizeof(float));
  b_mhc_id_pre_   = alloc(rows * Config::HC_MULT * sizeof(float));
  {
    auto* p = static_cast<float*>(b_mhc_id_pre_.host_ptr());
    for (int t = 0; t < static_cast<int>(rows); ++t) {
      p[t * Config::HC_MULT + 0] = 1.0f;
      for (int m = 1; m < Config::HC_MULT; ++m) p[t * Config::HC_MULT + m] = 0.0f;
    }
  }
  b_mhc_post_     = alloc(rows * Config::HC_MULT * sizeof(float));
  b_mhc_comb_     = alloc(rows * Config::HC_MULT * Config::HC_MULT * sizeof(float));

  b_qr_           = alloc(rows * QLR * sizeof(uint16_t));
  b_q_            = alloc(rows * H * HD * sizeof(uint16_t));
  b_kv_           = alloc(rows * HD * sizeof(uint16_t));
  b_attn_o_       = alloc(rows * H * HD * sizeof(uint16_t));
  b_oa_           = alloc(rows * OG * OLR * sizeof(uint16_t));

  b_rlogits_      = alloc(rows * E * sizeof(float));
  b_topk_idx_     = alloc(rows * K * sizeof(int32_t));
  b_topk_w_       = alloc(rows * K * sizeof(float));
  b_sh_gate_      = alloc(rows * INTER * sizeof(float));
  b_sh_up_        = alloc(rows * INTER * sizeof(float));
  b_sh_mid_       = alloc(rows * INTER * sizeof(uint16_t));
  b_ffn_acc_      = alloc(rows * D * sizeof(float));

  b_mtp_logits_   = alloc(rows * Config::VOCAB_SIZE * sizeof(float));
  b_mtp_toks_     = alloc(chats * kChatStride);
  b_mtp_margins_  = alloc(chats * kChatStride);
  b_mtp_confs_    = alloc(chats * kChatStride);
  b_tree_base_    = alloc(static_cast<size_t>(Config::DSPARK_BLOCK_SIZE) * Config::VOCAB_SIZE * sizeof(float));
  b_row_max_      = alloc(64);
  if (has_par_pick_conf_) {
    const size_t part_elems = static_cast<size_t>(chats) * 128u;
    b_pick_v1_ = alloc(part_elems * sizeof(float));
    b_pick_v2_ = alloc(part_elems * sizeof(float));
    b_pick_i1_ = alloc(part_elems * sizeof(int32_t));
  }
  b_cand_         = alloc(static_cast<size_t>(Config::VOCAB_SIZE) * sizeof(int32_t));
  b_cand_count_   = alloc(64);
  if (use_markov_q4_) {
    b_mkv_full_q4_  = alloc(static_cast<size_t>(Config::VOCAB_SIZE) * (Config::DSPARK_MARKOV_RANK / 2));
    b_mkv_full_q4s_ = alloc(static_cast<size_t>(Config::VOCAB_SIZE) * (Config::DSPARK_MARKOV_RANK / 32) * sizeof(uint16_t));
    init_markov_q4(weights.dspark());
  } else {
    b_mkv_q8_       = alloc(static_cast<size_t>(Config::VOCAB_SIZE) * Config::DSPARK_MARKOV_RANK);
    b_mkv_scale_    = alloc(static_cast<size_t>(Config::VOCAB_SIZE) * sizeof(float));
    init_markov_q8(weights.dspark());
  }
  b_top_ids_      = alloc(static_cast<size_t>(Config::DSPARK_BLOCK_SIZE) * 16 * sizeof(int32_t));
  b_top_scores_   = alloc(static_cast<size_t>(Config::DSPARK_BLOCK_SIZE) * 16 * sizeof(float));

  const size_t sx_elems = std::max(static_cast<size_t>(kSeedChunk) * 3 * D,
                                   rows * OG * (static_cast<size_t>(HD) * H / OG + 128));  // wo_a pads each group
  b_htr_sx_       = alloc(sx_elems * sizeof(uint16_t));
  b_htr_sy_       = alloc(std::max(rows * H * HD,
                                   rows * Config::VOCAB_SIZE) * sizeof(float));
  b_moe_xrot_     = alloc(rows * D * sizeof(uint16_t));
  b_moe_mid_      = alloc(rows * K * (2 * INTER) * sizeof(float));
  b_moe_h_        = alloc(rows * K * INTER * sizeof(uint16_t));
  b_moe_out_      = alloc(rows * K * D * sizeof(float));

  init_frspec_markov_q4(ctx, weights);
  reset_all();
  ready_ = true;
}

// The Markov head only adjusts drafts, so INT8 is plenty and halves what each drafted token has to read.
void Dsv41DSpark::init_markov_q8(const Dsv41DSparkWeights& ds) {
  constexpr int R = Config::DSPARK_MARKOV_RANK;
  const auto* src = static_cast<const uint16_t*>(ds.markov_head.host_ptr());
  auto* q8 = static_cast<int8_t*>(b_mkv_q8_.host_ptr());
  auto* scale = static_cast<float*>(b_mkv_scale_.host_ptr());
  for (int v = 0; v < Config::VOCAB_SIZE; ++v) {
    const uint16_t* row = src + static_cast<size_t>(v) * R;
    float top = 1e-20f;
    for (int i = 0; i < R; ++i) top = std::max(top, std::fabs(bf16_to_f32_fast(row[i])));
    scale[v] = top / 127.0f;
    for (int i = 0; i < R; ++i) q8[static_cast<size_t>(v) * R + i] = static_cast<int8_t>(std::lrint(bf16_to_f32_fast(row[i]) / scale[v]));
  }
}

static inline uint16_t f32_to_f16_mkv(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  const uint32_t s = (b >> 16) & 0x8000u;
  int32_t e = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
  uint32_t m = b & 0x7FFFFFu;
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(s);
    m = (m | 0x800000u) >> (1 - e);
    return static_cast<uint16_t>(s | ((m + 0x1000u) >> 13));
  }
  if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu);
  uint32_t r = s | (static_cast<uint32_t>(e) << 10) | ((m + 0x1000u) >> 13);
  return static_cast<uint16_t>(r);
}

static inline float f16_to_f32_mkv(uint16_t h) {
  const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t e = (h >> 10) & 0x1Fu;
  const uint32_t m = h & 0x3FFu;
  uint32_t out = 0;
  if (e == 0) {
    if (m == 0) out = s;
    else {
      float f = std::ldexp(static_cast<float>(m), -24);
      return (h & 0x8000u) ? -f : f;
    }
  } else if (e == 31) {
    out = s | 0x7F800000u | (m << 13);
  } else {
    out = s | ((e + 112u) << 23) | (m << 13);
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

void Dsv41DSpark::init_markov_q4(const Dsv41DSparkWeights& ds) {
  constexpr int R = Config::DSPARK_MARKOV_RANK;
  static_assert(R == 256, "Full-vocab Q4 markov_head expects rank=256");
  const auto* src = static_cast<const uint16_t*>(ds.markov_head.host_ptr());
  auto* dst_q = static_cast<uint32_t*>(b_mkv_full_q4_.host_ptr());
  auto* dst_s = static_cast<uint16_t*>(b_mkv_full_q4s_.host_ptr());
  for (int v = 0; v < Config::VOCAB_SIZE; ++v) {
    const uint16_t* row = src + static_cast<size_t>(v) * R;
    uint32_t* qrow = dst_q + static_cast<size_t>(v) * 32u;
    uint16_t* srow = dst_s + static_cast<size_t>(v) * 8u;
    for (int g = 0; g < 8; ++g) {
      float vals[32];
      float top = 1e-20f;
      for (int i = 0; i < 32; ++i) {
        vals[i] = bf16_to_f32_fast(row[g * 32 + i]);
        top = std::max(top, std::fabs(vals[i]));
      }
      const uint16_t sh = f32_to_f16_mkv(top / 7.0f);
      srow[g] = sh;
      const float sf = std::max(1e-20f, f16_to_f32_mkv(sh));
      const float inv = 1.0f / sf;
      uint8_t q[32];
      for (int i = 0; i < 32; ++i) {
        int qi = static_cast<int>(std::lrint(vals[i] * inv)) + 8;
        q[i] = static_cast<uint8_t>(std::clamp(qi, 1, 15));
      }
      // Pack 2 lanes (col = g*2 and g*2+1), each lane owns 16 elems -> 2 uint32:
      // w0 bytes k=0..3: lo=elem k, hi=elem k+4; w1 bytes k=0..3: lo=elem k+8, hi=elem k+12
      for (int half = 0; half < 2; ++half) {
        const uint8_t* hq = q + half * 16;
        uint32_t w0 = 0, w1 = 0;
        for (int k = 0; k < 4; ++k) {
          w0 |= static_cast<uint32_t>((hq[k] & 0xFu) | ((hq[k + 4] & 0xFu) << 4)) << (8 * k);
          w1 |= static_cast<uint32_t>((hq[k + 8] & 0xFu) | ((hq[k + 12] & 0xFu) << 4)) << (8 * k);
        }
        qrow[g * 4 + half * 2 + 0] = w0;
        qrow[g * 4 + half * 2 + 1] = w1;
      }
    }
  }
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
                                        const DSparkDraftJob* jobs, int n, int take,
                                        const htr::HrxBuffer& cos0,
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
  const int rows = n * B;
  const bool use_fused_mhc = dspark_fused_mhc_enabled(ops);
  const bool use_graph = !dspark_graph_disabled() && htr.has_moe_dedup();

  // Decide FrSpec-16K zero-copy lm_head slice (52.4 MB vs 413.7 MB full K5 head).
  const bool use_frspec = !frspec_disabled_ && frspec_ready_ && mod_fast_loaded_ && frspec_contiguous_ &&
                          n == 1 && !frspec_oov_fallback(jobs[0].slot) &&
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
    auto* meta = static_cast<uint8_t*>(b_draft_meta_[static_cast<size_t>(mslot)].host_ptr());
    auto* emb = static_cast<uint16_t*>(b_last_emb_[static_cast<size_t>(mslot)].host_ptr());
    for (int b = 0; b < n; ++b) {
      const DSparkDraftJob& job = jobs[b];
      auto* dm = reinterpret_cast<DSparkDraftMeta*>(meta + static_cast<size_t>(b) * kChatStride);
      dm->main_pos = job.main_pos;
      dm->rope_pos = static_cast<int32_t>(job.pos0);
      dm->last_tok = job.last_tok;
      dm->seed_lo = job.seed_lo;
      dm->seed_hi = job.seed_hi;
      dm->branch_id = job.branch_id;
      dm->inv_t = gpu_sampled(job) ? 1.0f / (job.sp->temperature * draft_tau_) : 0.0f;
      weights.embed().gather_bf16(&job.last_tok, 1, emb + static_cast<size_t>(b) * D);
    }
  }

  auto emit_seed_mtp_h = [&](int b) {
    const size_t h_off = static_cast<size_t>(b) * B * Config::HC_DIM;
    if (mod_fast_loaded_ && !(carry_bf16_ && carry_alpha_ > 0.0f)) {
      hrx_buffer_ref_t refs[5] = {
          b_mtp_h_.ref(h_off * sizeof(uint16_t)),
          b_last_emb_[static_cast<size_t>(mslot)].ref(static_cast<size_t>(b) * D * sizeof(uint16_t)),
          b_noise_emb_.ref(),
          b_mtp_toks_.ref(static_cast<size_t>(b) * kChatStride),
          b_draft_meta_[static_cast<size_t>(mslot)].ref(static_cast<size_t>(b) * kChatStride),
      };
      struct __attribute__((packed)) C {
        int32_t D, B, HC;
      } c{D, B, Config::HC_MULT};
      ctx.dispatch(mod_fast_, kSymSeedMtpH, 1u, 1u, 1u, refs, 5, &c, sizeof(c), 256u, 1u, 1u);
    } else {
      ctx.sync();
      auto* mh = static_cast<uint16_t*>(b_mtp_h_.host_ptr()) + h_off;
      const auto* emb0 = static_cast<const uint16_t*>(b_last_emb_[static_cast<size_t>(mslot)].host_ptr()) + static_cast<size_t>(b) * D;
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
          const float keep = 1.0f - a;
          uint16_t* dst0 = mh + (static_cast<size_t>(t) * Config::HC_MULT + 0) * D;
          for (int d = 0; d < D; ++d) {
            const float v = keep * bf16_to_f32_fast(noise_emb_[static_cast<size_t>(d)]) +
                            a * bf16_to_f32_fast(crow[d]);
            dst0[d] = f32_to_bf16(v);
          }
          for (int m = 1; m < Config::HC_MULT; ++m) {
            std::memcpy(mh + (static_cast<size_t>(t) * Config::HC_MULT + m) * D,
                        dst0, static_cast<size_t>(D) * sizeof(uint16_t));
          }
        }
      }
      static_cast<int32_t*>(b_mtp_toks_.host_ptr())[static_cast<size_t>(b) * (kChatStride / 4) + B] = jobs[b].last_tok;
    }
  };

  auto emit_pre_attn = [&](int dl, bool mhc_ready) {
    const auto& lw = ds.layers[static_cast<size_t>(dl)];
    if (!mhc_ready) {
      ops.mhc_mixes_part(ctx, b_mhc_pmix_, b_mhc_pss_, b_mtp_h_, lw.hc_attn_fn, rows, D);
      ops.mhc_sinkhorn_finish(ctx, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                              b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                              rows, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
    }
    const auto& prev_pre = (dl == 0) ? b_mhc_id_pre_ : b_mhc_pre_;
    ops.mhc_pre_rmsnorm(ctx, b_x_, b_mtp_h_, prev_pre, lw.attn_norm, rows, D, Config::RMS_EPS);
    htr.dense_linear(ctx, b_qr_, 0, b_x_, 0, lw.wq_a, b_htr_sx_, b_htr_sy_, rows, true);
    ops.rmsnorm(ctx, b_qr_, 0, b_qr_, 0, lw.q_norm, rows, QLR, Config::RMS_EPS);
    htr.dense_linear(ctx, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_htr_sy_, rows, true);
    htr.dense_linear(ctx, b_kv_, 0, b_x_, 0, lw.wkv, b_htr_sx_, b_htr_sy_, rows, true);
    ops.rmsnorm(ctx, b_kv_, 0, b_kv_, 0, lw.kv_norm, rows, HD, Config::RMS_EPS);
  };

  auto emit_post_attn_ffn = [&](int dl, bool fuse_next_attn) {
    const auto& lw = ds.layers[static_cast<size_t>(dl)];
    if (lw.wo_a_packed.valid() && htr.has_woa8_packed()) {
      htr.woa_8group_packed(ctx, b_oa_, b_attn_o_, lw.wo_a_packed, b_htr_sx_, b_htr_sy_, rows);
    } else {
      htr.woa_8group(ctx, b_oa_, b_attn_o_, lw.wo_a, b_htr_sx_, b_htr_sy_, rows);
    }
    htr.dense_linear(ctx, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_htr_sy_, rows, true);
    if (use_fused_mhc) {
      ops.mhc_post_mixes_nt(ctx, b_mtp_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                            b_mhc_pmix_, b_mhc_pss_,
                            b_sub_, b_mtp_h_, b_mhc_post_, b_mhc_comb_,
                            lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                            rows, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                            /*sub_is_f32=*/false);
    } else {
      ops.mhc_post(ctx, b_mtp_h_, b_sub_, b_mtp_h_, b_mhc_post_, b_mhc_comb_, rows, D);
      ops.mhc_mixes_part(ctx, b_mhc_pmix_, b_mhc_pss_, b_mtp_h_, lw.hc_ffn_fn, rows, D);
      ops.mhc_sinkhorn_finish(ctx, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                              b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                              rows, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
    }
    ops.mhc_pre_rmsnorm(ctx, b_x_, b_mtp_h_, b_mhc_pre_next_, lw.ffn_norm, rows, D, Config::RMS_EPS);

    ops.bf16_linear(ctx, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, rows, E, D, false);
    ops.router_topk(ctx, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                    rows, E, TOPK, 0, /*route_scale=*/1.0f);

    static const bool no_ds_dual_sh = env_flag("DSV41_NO_DSPARK_DUAL");
    const size_t x_f16_str_sh = static_cast<size_t>(rows) * static_cast<size_t>(D) * sizeof(uint16_t);
    const bool use_dual_sh = !no_ds_dual_sh && rows <= 16 && htr.has_multi_su_f16() && htr.has_dual_soa_k16_t16() &&
                             lw.sh_w1.is_soa && lw.sh_w3.is_soa && lw.sh_w1.k4 == 16 && lw.sh_w3.k4 == 16 &&
                             lw.sh_w1.N == D && lw.sh_w3.N == D && lw.moe.w13.shared_layer_su &&
                             b_htr_sx_.size() >= 2u * x_f16_str_sh && b_moe_xrot_.size() >= x_f16_str_sh;
    if (use_dual_sh) {
      htr.rht128_multi_su_3_f16(ctx, b_x_, 0,
                                lw.sh_w1.su, b_htr_sx_, 0,
                                lw.sh_w3.su, b_htr_sx_, x_f16_str_sh,
                                lw.moe.w13.su, b_moe_xrot_, 0, rows, D);
      htr.dual_dense_linear_prequant_f16(ctx, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1,
                                         b_sh_up_, 0, b_htr_sx_, x_f16_str_sh, lw.sh_w3, rows, false);
    } else {
      htr.dense_linear(ctx, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_htr_sy_, rows, false);
      htr.dense_linear(ctx, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_htr_sy_, rows, false);
    }
    ops.swiglu_bf16(ctx, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, rows, INTER, Config::SWIGLU_LIMIT);
    htr.dense_linear(ctx, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_htr_sy_, rows, false);

    htr.moe_routed_decode(ctx, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                          b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                          rows, TOPK, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
                          /*skip_rht_x=*/use_dual_sh);

    if (fuse_next_attn) {
      const auto& nlw = ds.layers[static_cast<size_t>(dl + 1)];
      ops.mhc_post_mixes_nt(ctx, b_mtp_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                            b_mhc_pmix_, b_mhc_pss_,
                            b_ffn_acc_, b_mtp_h_, b_mhc_post_, b_mhc_comb_,
                            nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                            rows, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                            /*sub_is_f32=*/true);
    } else if (ops.has_mhc_post_f32()) {
      ops.mhc_post_f32(ctx, b_mtp_h_, b_ffn_acc_, b_mtp_h_, b_mhc_post_, b_mhc_comb_, rows, D);
    } else {
      ops.f32_to_bf16(ctx, b_sub_, b_ffn_acc_, static_cast<size_t>(rows) * D);
      ops.mhc_post(ctx, b_mtp_h_, b_sub_, b_mtp_h_, b_mhc_post_, b_mhc_comb_, rows, D);
    }
  };

  auto emit_final_head = [&](int tk) {
    for (int b = 0; b < n; ++b) {  // keeps only the rows to draft from, chats back to back
      const size_t row0 = static_cast<size_t>(b) * B;
      hrx_buffer_ref_t refs[3] = {b_sub_.ref(static_cast<size_t>(b * tk) * D * sizeof(uint16_t)),
                                  b_mtp_h_.ref(row0 * Config::HC_DIM * sizeof(uint16_t)),
                                  b_mhc_pre_.ref(row0 * Config::HC_MULT * sizeof(float))};
      struct __attribute__((packed)) C {
        int32_t T, D;
      } c{tk, D};
      ctx.dispatch(mod_ops_, kSymMhcPreOnly,
                   cdiv(D, 256), static_cast<uint32_t>(tk), 1,
                   refs, 3, &c, sizeof(c), 256, 1, 1);
    }
    ops.rmsnorm(ctx, b_x_, 0, b_sub_, 0, ds.final_norm, n * tk, D, Config::RMS_EPS);
    HeadMGuard hmg(const_cast<HtrW11Linear&>(head_ref), use_frspec, kFrSpecBase);
    htr.dense_linear(ctx, b_mtp_logits_, 0, b_x_, 0, head_ref,
                     b_htr_sx_, b_htr_sy_, n * tk, /*out_bf16=*/false);
  };

  auto run_attn_bridge = [&](int dl) {
    const auto& lw = ds.layers[static_cast<size_t>(dl)];
    constexpr size_t kQBytes = static_cast<size_t>(B) * H * HD * sizeof(uint16_t);
    constexpr size_t kKvBytes = static_cast<size_t>(B) * HD * sizeof(uint16_t);
    for (int b = 0; b < n; ++b) {
      const size_t q_off = static_cast<size_t>(b) * kQBytes, kv_off = static_cast<size_t>(b) * kKvBytes;
      const int main_pos = jobs[b].main_pos, rope_pos = main_pos + 1;
      ops.rope_inplace(ctx, b_q_, q_off, cos0, B, H, HD, Config::ROPE_DIM,
                       rope_pos, 1, /*inverse=*/false);
      ops.rope_inplace(ctx, b_kv_, kv_off, cos0, B, 1, HD, Config::ROPE_DIM,
                       rope_pos, 1, /*inverse=*/false);
      hrx_buffer_ref_t refs[5] = {
          b_attn_o_.ref(q_off),
          b_q_.ref(q_off),
          win_kv_[static_cast<size_t>(jobs[b].slot)][static_cast<size_t>(dl)].ref(),
          b_kv_.ref(kv_off),
          lw.attn_sink.ref(),
      };
      struct __attribute__((packed)) C {
        int32_t win_size, block_size, H, D, start_pos;
        float scale;
      } c{Config::SLIDING_WINDOW, B, H, HD, main_pos, attn_scale};
      ctx.dispatch(mod_ops_, kSymDsparkAttn,
                   static_cast<uint32_t>(H), static_cast<uint32_t>(B), 1,
                   refs, 5, &c, sizeof(c), 128, 1, 1);
      ops.rope_inplace(ctx, b_attn_o_, q_off, cos0, B, H, HD, Config::ROPE_DIM,
                       rope_pos, 1, /*inverse=*/true);
    }
  };

  const bool use_single_graph = use_graph && has_single_graph_ops_ && mod_fast_loaded_ &&
                                n == 1 && !(carry_bf16_ && carry_alpha_ > 0.0f) &&
                                active_layers_ >= 1 && active_layers_ <= 3 &&
                                jobs[0].slot >= 0 && jobs[0].slot < max_seqs_;
  if (use_single_graph) {
    auto& sg = single_graphs_[static_cast<size_t>(jobs[0].slot)][static_cast<size_t>(mslot)][static_cast<size_t>(take)];
    if (!sg.ready || sg.fused_mhc != use_fused_mhc || sg.frspec_mode != use_frspec ||
        sg.active_layers != active_layers_ || sg.cos0_handle != cos0.handle()) {
      const auto& meta_buf = b_draft_meta_[static_cast<size_t>(mslot)];
      sg.g.begin(ctx.gpu());
      {
        DsparkCaptureGuard cg(ctx, &sg.g);
        emit_seed_mtp_h(0);
        for (int dl = 0; dl < active_layers_; ++dl) {
          const auto& lw = ds.layers[static_cast<size_t>(dl)];
          const bool mhc_ready = (dl > 0) && use_fused_mhc;
          const bool fuse_next = (dl + 1 < active_layers_) && use_fused_mhc;
          if (!mhc_ready) {
            ops.mhc_mixes_part(ctx, b_mhc_pmix_, b_mhc_pss_, b_mtp_h_, lw.hc_attn_fn, rows, D);
            ops.mhc_sinkhorn_finish(ctx, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                                    b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                                    rows, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
          }
          const auto& prev_pre = (dl == 0) ? b_mhc_id_pre_ : b_mhc_pre_;
          ops.mhc_pre_rmsnorm(ctx, b_x_, b_mtp_h_, prev_pre, lw.attn_norm, rows, D, Config::RMS_EPS);
          static const bool no_ds_dual = env_flag("DSV41_NO_DSPARK_DUAL");
          const size_t x_f16_str = static_cast<size_t>(rows) * static_cast<size_t>(D) * sizeof(uint16_t);
          const bool use_dual_qkv = !no_ds_dual && rows <= 16 && htr.has_multi_su_f16() && htr.has_dual_soa_k16_t16() &&
                                    lw.wq_a.is_soa && lw.wkv.is_soa && lw.wq_a.k4 == 16 && lw.wkv.k4 == 16 &&
                                    lw.wq_a.N == D && lw.wkv.N == D && b_htr_sx_.size() >= 2u * x_f16_str;
          if (use_dual_qkv) {
            htr.rht128_multi_su_2_f16(ctx, b_x_, 0, lw.wq_a.su, b_htr_sx_, 0,
                                      lw.wkv.su, b_htr_sx_, x_f16_str, rows, D);
            htr.dual_dense_linear_prequant_f16(ctx, b_qr_, 0, b_htr_sx_, 0, lw.wq_a,
                                               b_kv_, 0, b_htr_sx_, x_f16_str, lw.wkv, rows, true);
            ops.rmsnorm(ctx, b_qr_, 0, b_qr_, 0, lw.q_norm, rows, QLR, Config::RMS_EPS);
            htr.dense_linear(ctx, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_htr_sy_, rows, true);
          } else {
            htr.dense_linear(ctx, b_qr_, 0, b_x_, 0, lw.wq_a, b_htr_sx_, b_htr_sy_, rows, true);
            ops.rmsnorm(ctx, b_qr_, 0, b_qr_, 0, lw.q_norm, rows, QLR, Config::RMS_EPS);
            htr.dense_linear(ctx, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_htr_sy_, rows, true);
            htr.dense_linear(ctx, b_kv_, 0, b_x_, 0, lw.wkv, b_htr_sx_, b_htr_sy_, rows, true);
          }
          {
            hrx_buffer_ref_t krefs[4] = {b_kv_.ref(), lw.kv_norm.ref(), cos0.ref(), meta_buf.ref()};
            struct __attribute__((packed)) KC { int32_t D, rope_dim; float eps; } kc{HD, Config::ROPE_DIM, Config::RMS_EPS};
            ctx.dispatch(mod_ops_, kSymKvNormRopeMeta, static_cast<uint32_t>(B), 1u, 1u,
                         krefs, 4, &kc, sizeof(kc), 256u, 1u, 1u);
          }
          {
            hrx_buffer_ref_t arefs[7] = {
                b_attn_o_.ref(), b_q_.ref(),
                win_kv_[static_cast<size_t>(jobs[0].slot)][static_cast<size_t>(dl)].ref(),
                b_kv_.ref(), lw.attn_sink.ref(), cos0.ref(), meta_buf.ref(),
            };
            struct __attribute__((packed)) AC {
              int32_t win_size, block_size, H, D, rope_dim;
              float scale;
            } ac{Config::SLIDING_WINDOW, B, H, HD, Config::ROPE_DIM, attn_scale};
            ctx.dispatch(mod_ops_, kSymDsparkAttnRopeBf16,
                         static_cast<uint32_t>(H), static_cast<uint32_t>(B), 1u,
                         arefs, 7, &ac, sizeof(ac), 32u, 1u, 1u);
          }
          emit_post_attn_ffn(dl, fuse_next);
        }
        emit_final_head(take);
      }
      sg.g.instantiate(ctx.compute_queue());
      sg.fused_mhc = use_fused_mhc;
      sg.frspec_mode = use_frspec;
      sg.active_layers = active_layers_;
      sg.cos0_handle = cos0.handle();
      sg.ready = true;
    }
    sg.g.launch(ctx.stream());
    return use_frspec;
  }

  for (int b = 0; b < n; ++b) emit_seed_mtp_h(b);
  if (use_graph && active_layers_ >= 1 && active_layers_ <= 3) {
    DraftGraphs& gs = graphs_[static_cast<size_t>(n - 1)];
    if (!gs.ready || gs.fused_mhc != use_fused_mhc ||
        gs.frspec_mode != use_frspec || gs.active_layers != active_layers_) {
      gs.pre0.begin(ctx.gpu());
      { DsparkCaptureGuard cg(ctx, &gs.pre0); emit_pre_attn(0, false); }
      gs.pre0.instantiate(ctx.compute_queue());

      if (active_layers_ >= 2) {
        gs.mid01.begin(ctx.gpu());
        {
          DsparkCaptureGuard cg(ctx, &gs.mid01);
          emit_post_attn_ffn(0, use_fused_mhc);
          emit_pre_attn(1, use_fused_mhc);
        }
        gs.mid01.instantiate(ctx.compute_queue());
      }
      if (active_layers_ >= 3) {
        gs.mid12.begin(ctx.gpu());
        {
          DsparkCaptureGuard cg(ctx, &gs.mid12);
          emit_post_attn_ffn(1, use_fused_mhc);
          emit_pre_attn(2, use_fused_mhc);
        }
        gs.mid12.instantiate(ctx.compute_queue());
      }

      gs.post_ready.fill(false);
      gs.fused_mhc = use_fused_mhc;
      gs.frspec_mode = use_frspec;
      gs.active_layers = active_layers_;
      gs.ready = true;
    }
    if (!gs.post_ready[static_cast<size_t>(take)]) {
      auto& gp = gs.post_head[static_cast<size_t>(take)];
      gp.begin(ctx.gpu());
      {
        DsparkCaptureGuard cg(ctx, &gp);
        emit_post_attn_ffn(active_layers_ - 1, false);
        emit_final_head(take);
      }
      gp.instantiate(ctx.compute_queue());
      gs.post_ready[static_cast<size_t>(take)] = true;
    }
    gs.pre0.launch(ctx.stream());
    run_attn_bridge(0);
    if (active_layers_ >= 2) {
      gs.mid01.launch(ctx.stream());
      run_attn_bridge(1);
    }
    if (active_layers_ >= 3) {
      gs.mid12.launch(ctx.stream());
      run_attn_bridge(2);
    }
    gs.post_head[static_cast<size_t>(take)].launch(ctx.stream());
  } else {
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

void Dsv41DSpark::draft_batch(const htr::HrxContext& ctx,
                              const Dsv41OpsHrx& ops,
                              const HtrW11Kernels& htr,
                              const Dsv41Weights& weights,
                              const DSparkDraftJob* jobs, int n,
                              const htr::HrxBuffer& cos0,
                              htr::SparseProbs* probs, htr::SamplerScratch* scratch) {
  // The 16K-token head is chosen per chat, so it only drafts one chat at a time.
  const int group = frspec_disabled_ ? std::min(max_seqs_, kMaxDraftChats) : 1;
  for (int b = 0; b < n; b += group) {
    draft_group(ctx, ops, htr, weights, jobs + b, std::min(group, n - b), cos0, probs, scratch);
  }
}

void Dsv41DSpark::draft_group(const htr::HrxContext& ctx,
                              const Dsv41OpsHrx& ops,
                              const HtrW11Kernels& htr,
                              const Dsv41Weights& weights,
                              const DSparkDraftJob* jobs, int n,
                              const htr::HrxBuffer& cos0,
                              htr::SparseProbs* probs, htr::SamplerScratch* scratch) {
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int V = Config::VOCAB_SIZE;
  constexpr int R = Config::DSPARK_MARKOV_RANK;
  const auto& ds = weights.dspark();

  int take = 0;
  for (int b = 0; b < n; ++b) take = std::max(take, jobs[b].K);
  int mslot = 0;
  const bool use_frspec = run_backbone_and_head(ctx, ops, htr, weights, jobs, n, take, cos0, mslot);

  const bool use_q4_mkv = !frspec_disabled_ && mod_fast_loaded_ && frspec_ready_ && !frspec_oov_fallback(jobs[0].slot);
  const int V_eff = use_frspec ? kFrSpecBase : V;
  const int n_hot_eff = use_frspec ? kFrSpecBase : frspec_n_hot_;
  const int out_mode = use_frspec ? 0 : 1;

  // Each step adds the Markov head for the previous token to one row of logits, then picks a token and scores it.
  // Greedy and plain temperature sampling pick on the GPU, so a whole batch needs one sync. top_k and top_p pick
  // on the CPU, which needs a sync for each step.
  auto on_cpu = [&](const DSparkDraftJob& job) { return job.sp && !gpu_sampled(job); };
  const bool q4_pick = use_q4_mkv && !on_cpu(jobs[0]);  // the 16K-token kernels; their confidence is a probability

  auto* h_toks = static_cast<int32_t*>(b_mtp_toks_.host_ptr());
  const auto* h_conf = static_cast<const float*>(b_mtp_confs_.host_ptr());
  const auto* h_logits = static_cast<const float*>(b_mtp_logits_.host_ptr());
  const auto* h_hot = use_frspec ? static_cast<const int32_t*>(b_mkv_hot_ids_.host_ptr()) : nullptr;
  constexpr size_t kStride = kChatStride / 4;

  for (int step = 0; step < take; ++step) {
    int32_t mask = 0;
    bool any_cpu = false;
    for (int b = 0; b < n; ++b) {
      if (step >= jobs[b].K) continue;
      mask |= 1 << b;
      any_cpu |= on_cpu(jobs[b]);
    }
    if (use_q4_mkv) {
      hrx_buffer_ref_t refs[6] = {
          b_mtp_logits_.ref(), ds.markov_embed.ref(), b_mkv_q_u4_.ref(),
          b_mkv_q_sc_.ref(), b_mkv_hot_ids_.ref(), b_mtp_toks_.ref(),
      };
      struct __attribute__((packed)) C {
        int32_t step, init_tok, n_hot, V_eff, out_mode, num_wg;
      } c{step, jobs[0].last_tok, n_hot_eff, V_eff, out_mode, 40};
      ctx.dispatch(mod_fast_, kSymMarkovFrSpecQ4Add,
                   40u, 1u, 1u, refs, 6, &c, sizeof(c), 256u, 1u, 1u);
    } else {
      dispatch_markov_add(ctx, ds, step, mask, take);
    }
    if (q4_pick) {
      hrx_buffer_ref_t refs[9] = {
          b_mtp_toks_.ref(), b_mtp_margins_.ref(), b_mtp_confs_.ref(), b_mtp_logits_.ref(),
          b_mkv_hot_ids_.ref(), ds.conf_proj.ref(), b_sub_.ref(), ds.markov_embed.ref(),
          b_draft_meta_[static_cast<size_t>(mslot)].ref(),
      };
      struct __attribute__((packed)) C {
        int32_t step, V_eff, D, R, use_hot_ids;
        float inv_t;
      } c{step, V_eff, D, R, use_frspec ? 1 : 0,
          gpu_sampled(jobs[0]) ? 1.0f / (jobs[0].sp->temperature * draft_tau_) : 0.0f};
      ctx.dispatch(mod_fast_, kSymMarkovFrSpecPickConf,
                   1u, 1u, 1u, refs, 9, &c, sizeof(c), 256u, 1u, 1u);
    } else {
      hrx_buffer_ref_t refs[8] = {
          b_mtp_toks_.ref(), b_mtp_margins_.ref(), b_mtp_confs_.ref(), b_mtp_logits_.ref(),
          ds.conf_proj.ref(), b_sub_.ref(), ds.markov_embed.ref(),
          b_draft_meta_[static_cast<size_t>(mslot)].ref(),
      };
      struct __attribute__((packed)) C {
        int32_t step, mask, rows, V, D, R;
      } c{step, mask, take, V_eff, D, R};
      if (has_par_pick_conf_ && V_eff >= 8192) {
        constexpr int kP = 128;
        hrx_buffer_ref_t prefs[5] = {
            b_pick_v1_.ref(), b_pick_v2_.ref(), b_pick_i1_.ref(),
            b_mtp_logits_.ref(), b_draft_meta_[static_cast<size_t>(mslot)].ref(),
        };
        struct __attribute__((packed)) CP { int32_t step, mask, rows, V; } cp{step, mask, take, V_eff};
        ctx.dispatch(mod_ops_, kSymPickConfPart, kP, static_cast<uint32_t>(n), 1, prefs, 5, &cp, sizeof(cp), 256, 1, 1);
        hrx_buffer_ref_t frefs[9] = {
            b_mtp_toks_.ref(), b_mtp_margins_.ref(), b_mtp_confs_.ref(),
            b_pick_v1_.ref(), b_pick_v2_.ref(), b_pick_i1_.ref(),
            ds.conf_proj.ref(), b_sub_.ref(), ds.markov_embed.ref(),
        };
        struct __attribute__((packed)) CF { int32_t step, mask, rows, P, D, R; } cf{step, mask, take, kP, D, R};
        ctx.dispatch(mod_ops_, kSymPickConfFinish, static_cast<uint32_t>(n), 1, 1, frefs, 9, &cf, sizeof(cf), 256, 1, 1);
      } else {
        ctx.dispatch(mod_ops_, kSymPickConfStep,
                     static_cast<uint32_t>(n), 1, 1, refs, 8, &c, sizeof(c), 256, 1, 1);
      }
    }
    if (!any_cpu) continue;
    ctx.sync();
    for (int b = 0; b < n; ++b) {
      const DSparkDraftJob& job = jobs[b];
      if (step >= job.K || !on_cpu(job)) continue;
      const float* row = h_logits + (static_cast<size_t>(b) * static_cast<size_t>(take) + static_cast<size_t>(step)) *
                                        static_cast<size_t>(V_eff);
      htr::SamplingParams sp = *job.sp;
      if (sp.temperature > 1e-6f) sp.temperature *= draft_tau_;
      (void)htr::compute_filtered_probs_sparse(row, V_eff, sp, *probs, *scratch);
      const int32_t tok = htr::sample_gumbel_max_sparse(
          *probs, job.seed_lo, job.seed_hi, job.pos0 + static_cast<uint32_t>(step), job.branch_id);
      h_toks[static_cast<size_t>(b) * kStride + static_cast<size_t>(step)] = h_hot ? h_hot[tok] : tok;
    }
  }
  ctx.sync();

  for (int b = 0; b < n; ++b) {
    const DSparkDraftJob& job = jobs[b];
    const int32_t* t = h_toks + static_cast<size_t>(b) * kStride;
    const float* c = h_conf + static_cast<size_t>(b) * kStride;
    for (int i = 0; i < job.K; ++i) {
      if (job.toks) job.toks[i] = t[i];
      if (job.conf) job.conf[i] = q4_pick ? c[i] : sigmoid(c[i]);
    }
  }
}

void Dsv41DSpark::dispatch_markov_add(const htr::HrxContext& ctx, const Dsv41DSparkWeights& ds,
                                      int step, int mask, int rows) {
  struct __attribute__((packed)) C {
    int32_t step, mask, rows, V;
  } c{step, mask, rows, Config::VOCAB_SIZE};
  if (use_markov_q4_) {
    hrx_buffer_ref_t refs[6] = {b_mtp_logits_.ref(), ds.markov_embed.ref(), b_mkv_full_q4_.ref(),
                                b_mkv_full_q4s_.ref(), b_mtp_toks_.ref(), b_row_max_.ref()};
    if (use_markov_q4_v2_ && mask == 1) {
      struct __attribute__((packed)) C2 { int32_t step, rows, V; } c2{step, rows, Config::VOCAB_SIZE};
      ctx.dispatch(mod_ops_, kSymMarkovAddStepQ4V2, cdiv(Config::VOCAB_SIZE, 128), 1, 1, refs, 6, &c2, sizeof(c2), 256, 1, 1);
    } else {
      ctx.dispatch(mod_ops_, kSymMarkovAddStepQ4, cdiv(Config::VOCAB_SIZE, 16), 1, 1, refs, 6, &c, sizeof(c), 256, 1, 1);
    }
  } else {
    hrx_buffer_ref_t refs[6] = {b_mtp_logits_.ref(), ds.markov_embed.ref(), b_mkv_q8_.ref(), b_mkv_scale_.ref(),
                                b_mtp_toks_.ref(), b_row_max_.ref()};
    ctx.dispatch(mod_ops_, kSymMarkovAddStep, cdiv(Config::VOCAB_SIZE, 16), 1, 1, refs, 6, &c, sizeof(c), 256, 1, 1);
  }
}

int Dsv41DSpark::draft_slot(const htr::HrxContext& ctx,
                            const Dsv41OpsHrx& ops,
                            const HtrW11Kernels& htr,
                            const Dsv41Weights& weights,
                            int slot, int32_t last_tok, int main_pos, int K,
                            const htr::HrxBuffer& cos0,
                            int32_t* draft_toks, float* draft_conf) {
  if (!can_draft(weights, slot, K)) return 0;
  DSparkDraftJob job{slot, last_tok, main_pos, std::min(K, Config::DSPARK_BLOCK_SIZE)};
  job.pos0 = static_cast<uint32_t>(main_pos + 1);
  job.toks = draft_toks;
  job.conf = draft_conf;
  draft_group(ctx, ops, htr, weights, &job, 1, cos0, nullptr, nullptr);
  return job.K;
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
  if (!can_draft(weights, slot, K)) return 0;
  const DSparkDraftJob job{slot, last_tok, main_pos, std::min(K, Config::DSPARK_BLOCK_SIZE), &sp,
                           seed_lo, seed_hi, draft_pos0, branch_id, draft_toks, draft_conf};
  draft_group(ctx, ops, htr, weights, &job, 1, cos0, &probs, &scratch);
  return job.K;
}

bool Dsv41DSpark::can_draft(const Dsv41Weights& weights, int slot, int K) const {
  if (!ready_ || !weights.dspark().loaded || K <= 0) return false;
  if (slot < 0 || slot >= max_seqs_) throw std::runtime_error("Dsv41DSpark: slot out of range");
  if (!weights.head().valid()) throw std::runtime_error("Dsv41DSpark: LM head not loaded");
  return true;
}

void Dsv41DSpark::dispatch_top8(const htr::HrxContext& ctx, int step, const DraftSampling& how,
                                const htr::HrxBuffer* logits_buf) {
  const auto& lg = logits_buf ? *logits_buf : b_mtp_logits_;
  const size_t row = static_cast<size_t>(step);
  const size_t logits = row * Config::VOCAB_SIZE * sizeof(float);
  struct __attribute__((packed)) C {
    int32_t step;
    float inv_t, top_p, min_p;
    int32_t top_k;
    uint32_t seed_lo, seed_hi, pos, branch;
  } c{step, 0.0f, 1.0f, 0.0f, 0,
      how.seed_lo, how.seed_hi, how.pos0 + static_cast<uint32_t>(step), how.branch_id};
  if (how.sp) {
    c.inv_t = 1.0f / std::max(1e-4f, how.sp->temperature);
    c.top_p = how.sp->top_p;
    c.min_p = how.sp->min_p;
    c.top_k = how.sp->top_k;
  }
  hrx_buffer_ref_t lrefs[4] = {b_cand_.ref(), b_cand_count_.ref(row * 4), lg.ref(logits), b_row_max_.ref()};
  struct __attribute__((packed)) L {
    int32_t step, V;
    float inv_t;
  } l{step, Config::VOCAB_SIZE, c.inv_t};
  ctx.dispatch(mod_ops_, kSymCandidates, cdiv(Config::VOCAB_SIZE, 1024), 1, 1, lrefs, 4, &l, sizeof(l), 256, 1, 1);
  hrx_buffer_ref_t refs[7] = {b_mtp_toks_.ref(), b_top_ids_.ref(row * 64), b_top_scores_.ref(row * 64),
                              lg.ref(logits), b_row_max_.ref(), b_cand_.ref(), b_cand_count_.ref(row * 4)};
  ctx.dispatch(mod_ops_, kSymTop8Step, 1, 1, 1, refs, 7, &c, sizeof(c), 256, 1, 1);
}

DraftTop8 Dsv41DSpark::read_top8(int step, bool greedy) const {
  const int32_t* id = static_cast<const int32_t*>(b_top_ids_.host_ptr()) + step * 16;
  const float* score = static_cast<const float*>(b_top_scores_.host_ptr()) + step * 16;
  float log_sum = score[8];
  if (!greedy) {  // the odds among the eight, noise included
    double sum = 0.0;
    for (int i = 0; i < 8; ++i) sum += std::exp(static_cast<double>(score[i] - score[0]));
    log_sum = score[0] + static_cast<float>(std::log(sum));
  }
  DraftTop8 t;
  for (int i = 0; i < 8; ++i) {
    t.id[static_cast<size_t>(i)] = id[i];
    t.lp[static_cast<size_t>(i)] = std::max(score[i] - log_sum, -1e30f);
  }
  return t;
}

bool Dsv41DSpark::draft_tree_chain(const htr::HrxContext& ctx,
                                   const Dsv41OpsHrx& ops,
                                   const HtrW11Kernels& htr,
                                   const Dsv41Weights& weights,
                                   int slot, int32_t last_tok, int main_pos, int K,
                                   const htr::HrxBuffer& cos0,
                                   const DraftSampling& how, DraftTop8* out) {
  if (!can_draft(weights, slot, K)) return false;
  DSparkDraftJob job{slot, last_tok, main_pos, std::min(K, Config::DSPARK_BLOCK_SIZE)};
  job.pos0 = static_cast<uint32_t>(main_pos + 1);
  job.seed_lo = how.seed_lo;
  job.seed_hi = how.seed_hi;
  job.branch_id = how.branch_id;
  const bool no_frspec = std::exchange(frspec_disabled_, true);  // the tree needs logits for every token
  int mslot = 0;
  run_backbone_and_head(ctx, ops, htr, weights, &job, 1, job.K, cos0, mslot);
  frspec_disabled_ = no_frspec;

  static const bool use_graph = !env_flag("DSV41_NO_DSPARK_GRAPH");
  if (has_tree_graph_ops_ && use_graph) {
    auto* dm = reinterpret_cast<DSparkDraftMeta*>(b_draft_meta_[static_cast<size_t>(mslot)].host_ptr());
    dm->tree_inv_t = how.sp ? (1.0f / std::max(1e-4f, how.sp->temperature)) : 0.0f;
    dm->tree_top_p = how.sp ? how.sp->top_p : 1.0f;
    dm->tree_min_p = how.sp ? how.sp->min_p : 0.0f;
    dm->tree_top_k = how.sp ? how.sp->top_k : 0;
    dm->tree_pos0  = how.pos0;

    auto& tg = tree_tail_graphs_[static_cast<size_t>(mslot)][static_cast<size_t>(job.K)];
    if (!tg.ready) {
      const auto& meta_buf = b_draft_meta_[static_cast<size_t>(mslot)];
      const auto& ds = weights.dspark();
      tg.g.begin(ctx.gpu());
      {
        DsparkCaptureGuard cg(ctx, &tg.g);
        {
          hrx_buffer_ref_t irefs[2] = {b_row_max_.ref(), b_cand_count_.ref()};
          int32_t ki = job.K;
          ctx.dispatch(mod_ops_, kSymTreeInitMeta, 1u, 1u, 1u, irefs, 2, &ki, sizeof(ki), 32u, 1u, 1u);
        }
        for (int step = 0; step < job.K; ++step) {
          const size_t row = static_cast<size_t>(step);
          const size_t loff = row * Config::VOCAB_SIZE * sizeof(float);
          {
            hrx_buffer_ref_t mrefs[7] = {
                b_tree_base_.ref(), b_mtp_logits_.ref(), ds.markov_embed.ref(),
                b_mkv_full_q4_.ref(), b_mkv_full_q4s_.ref(), b_mtp_toks_.ref(), b_row_max_.ref()};
            struct __attribute__((packed)) C2 { int32_t step, rows, V; } c2{step, job.K, Config::VOCAB_SIZE};
            ctx.dispatch(mod_ops_, kSymMarkovAddStepQ4V2Oop, cdiv(Config::VOCAB_SIZE, 128), 1u, 1u,
                         mrefs, 7, &c2, sizeof(c2), 256u, 1u, 1u);
          }
          {
            hrx_buffer_ref_t lrefs[5] = {
                b_cand_.ref(), b_cand_count_.ref(row * 4), b_tree_base_.ref(loff),
                b_row_max_.ref(), meta_buf.ref()};
            struct __attribute__((packed)) LM { int32_t step, V; } lm{step, Config::VOCAB_SIZE};
            ctx.dispatch(mod_ops_, kSymCandidatesMeta, cdiv(Config::VOCAB_SIZE, 1024), 1u, 1u,
                         lrefs, 5, &lm, sizeof(lm), 256u, 1u, 1u);
          }
          {
            hrx_buffer_ref_t trefs[8] = {
                b_mtp_toks_.ref(), b_top_ids_.ref(row * 64), b_top_scores_.ref(row * 64),
                b_tree_base_.ref(loff), b_row_max_.ref(), b_cand_.ref(),
                b_cand_count_.ref(row * 4), meta_buf.ref()};
            int32_t st_i = step;
            ctx.dispatch(mod_ops_, kSymTop8StepMeta, 1u, 1u, 1u,
                         trefs, 8, &st_i, sizeof(st_i), 256u, 1u, 1u);
          }
        }
      }
      tg.g.instantiate(ctx.compute_queue());
      tg.ready = true;
    }
    tg.g.launch(ctx.stream());
    ctx.sync();
    for (int step = 0; step < job.K; ++step) out[step] = read_top8(step, how.sp == nullptr);
    return true;
  }

  for (int step = 0; step < job.K; ++step) {
    static_cast<float*>(b_row_max_.host_ptr())[step] = -1e30f;
    static_cast<int32_t*>(b_cand_count_.host_ptr())[step] = 0;
  }
  ctx.copy_d2d(b_mtp_logits_, 0, b_tree_base_, 0, static_cast<size_t>(job.K) * Config::VOCAB_SIZE * sizeof(float));
  for (int step = 0; step < job.K; ++step) {
    dispatch_markov_add(ctx, weights.dspark(), step, /*mask=*/1, job.K);
    dispatch_top8(ctx, step, how);
  }
  ctx.sync();
  for (int step = 0; step < job.K; ++step) out[step] = read_top8(step, how.sp == nullptr);
  return true;
}

DraftTop8 Dsv41DSpark::draft_tree_branch(const htr::HrxContext& ctx, const Dsv41Weights& weights,
                                         int step, int32_t prev_tok, const DraftSampling& how) {
  static_cast<int32_t*>(b_mtp_toks_.host_ptr())[step > 0 ? step - 1 : Config::DSPARK_BLOCK_SIZE] = prev_tok;
  static_cast<float*>(b_row_max_.host_ptr())[step] = -1e30f;
  static_cast<int32_t*>(b_cand_count_.host_ptr())[step] = 0;
  static const bool use_graph = !env_flag("DSV41_NO_DSPARK_GRAPH");
  if (has_tree_graph_ops_ && use_graph) {
    // b_mtp_logits_ holds pristine pre-Markov logits; write post-Markov directly into b_tree_base_ (zero copy_d2d!).
    const auto& ds = weights.dspark();
    hrx_buffer_ref_t mrefs[7] = {
        b_tree_base_.ref(), b_mtp_logits_.ref(), ds.markov_embed.ref(),
        b_mkv_full_q4_.ref(), b_mkv_full_q4s_.ref(), b_mtp_toks_.ref(), b_row_max_.ref()};
    struct __attribute__((packed)) C2 { int32_t step, rows, V; } c2{step, 0, Config::VOCAB_SIZE};
    ctx.dispatch(mod_ops_, kSymMarkovAddStepQ4V2Oop, cdiv(Config::VOCAB_SIZE, 128), 1u, 1u,
                 mrefs, 7, &c2, sizeof(c2), 256u, 1u, 1u);
    dispatch_top8(ctx, step, how, &b_tree_base_);
    ctx.sync();
    return read_top8(step, how.sp == nullptr);
  }
  const size_t bytes = static_cast<size_t>(Config::VOCAB_SIZE) * sizeof(float), off = static_cast<size_t>(step) * bytes;
  ctx.copy_d2d(b_tree_base_, off, b_mtp_logits_, off, bytes);
  dispatch_markov_add(ctx, weights.dspark(), step, /*mask=*/1, /*rows=*/0);
  dispatch_top8(ctx, step, how);
  ctx.sync();
  return read_top8(step, how.sp == nullptr);
}

}  // namespace dsv41
