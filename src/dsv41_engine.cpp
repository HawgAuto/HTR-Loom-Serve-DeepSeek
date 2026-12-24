#include <filesystem>
#include "dsv41_engine.hpp"
#include "dsv41_dspark.hpp"
#include "dsv41_npu_shared.hpp"
#include "prefix_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <list>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace dsv41 {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline bool env_flag_enabled(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline bool fused_mhc_enabled(const Dsv41OpsHrx& ops) {
  static const bool no_fused_mhc = env_flag_enabled("DSV41_NO_FUSED_MHC");
  return !no_fused_mhc && ops.has_mhc_post_mixes_nt();
}

struct LayerProf {
  bool enabled = false;
  int cur_T = 0;
  int cur_layers = 0;
  double engram = 0, mhc = 0, qkv = 0, attn = 0, idx = 0, woa = 0, wob = 0, moe = 0, shared = 0, head = 0;
  static LayerProf& get() {
    static LayerProf p = []() {
      LayerProf x;
      const char* e = std::getenv("DSV41_PROFILE");
      x.enabled = (e && std::atoi(e) != 0);
      return x;
    }();
    return p;
  }
  void reset(int T) {
    cur_T = T; cur_layers = 0;
    engram = mhc = qkv = attn = idx = woa = wob = moe = shared = head = 0;
  }
  void dump(const char* tag) {
    if (!enabled || cur_layers == 0) return;
    double tot = engram + mhc + qkv + attn + idx + woa + wob + moe + shared + head;
    std::printf("[PROF %s T=%d L=%d] tot=%.2f | eng=%.2f mhc=%.2f qkv=%.2f attn=%.2f idx=%.2f woa=%.2f wob=%.2f sh=%.2f moe=%.2f head=%.2f\n",
                tag, cur_T, cur_layers, tot, engram, mhc, qkv, attn, idx, woa, wob, shared, moe, head);
    std::fflush(stdout);
    cur_layers = 0;
  }
};
inline double prof_ms(const htr::HrxContext& ctx, std::chrono::steady_clock::time_point& t0) {
  ctx.sync();
  auto now = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(now - t0).count();
  t0 = now;
  return ms;
}


struct ForceF16Guard {
  HtrW11Kernels& h;
  bool prev_d;
  bool prev_w;
  ForceF16Guard(HtrW11Kernels& hh, bool v)
      : h(hh), prev_d(hh.force_f16_dense()), prev_w(hh.force_f16_woa8()) {
    h.set_force_f16_dense(v);
    h.set_force_f16_woa8(v);
  }
  ~ForceF16Guard() {
    h.set_force_f16_dense(prev_d);
    h.set_force_f16_woa8(prev_w);
  }
};
struct ForceBf16Wmma64Guard {
  Dsv41OpsHrx& o;
  bool prev;
  ForceBf16Wmma64Guard(Dsv41OpsHrx& oo, bool v) : o(oo), prev(oo.force_bf16_wmma64()) {
    o.set_force_bf16_wmma64(v);
  }
  ~ForceBf16Wmma64Guard() { o.set_force_bf16_wmma64(prev); }
};

struct CaptureGuard {
  const htr::HrxContext& ctx;
  CaptureGuard(const htr::HrxContext& c, htr::HrxGraph* g) : ctx(c) {
    ctx.set_capture_graph(g);
  }
  ~CaptureGuard() { ctx.set_capture_graph(nullptr); }
};

std::array<int64_t, 4> make_tail4(const std::vector<int64_t>& hist) {
  std::array<int64_t, 4> t{-1, -1, -1, -1};
  const size_t n = hist.size();
  for (size_t k = 0; k < 4 && k < n; ++k) {
    const int64_t v = hist[n - 1 - k];
    if (v < 0) break;  // kEngramDeadToken (-1) on image spans blocks all earlier n-gram slots
    t[k] = v;
  }
  return t;
}

int dspark_target_idx(int l) {
  for (int ti = 0; ti < 3; ++ti) {
    if (l == Config::DSPARK_TARGET_LAYERS[ti]) return ti;
  }
  return -1;
}

// Per-instance Phase 2 auxiliary state (kept in .cpp to preserve frozen dsv41_engine.hpp ABI).
// Holds:
//   - Position-independent HrxGraph DAGs for 0-recapture B=1 slot=0 decode (3 logical segments:
//     L00 | L01..L13 | L14..L39+head, bridged by tiny eager pure-BF16 RoPE/KV/sparse_attn ops).
//   - Per-slot L20 candidate block masks (512 B/slot @ 32K).
//   - 1-token Q/O scratch buffers (128 KiB total) for aliasing-free multi-slot sparse_attn.
//   - Separate L14 Engram staging buffer (sized to max_t_, 24 MiB @ 2048) so L1 and L14 need zero mid-forward sync.
constexpr int kCarryRingSlots = 64; // covers up to 128 tokens (SLIDING_WINDOW) of exact cr=2 rollback
constexpr int kMaxVerifyGraphT = 48; // lazy 0-recapture HrxGraph sets for T in {1..48} (covers full Deep-SAM)
constexpr int kMaxBatchGraphB = 32; // lazy 0-recapture HrxGraph sets for all B in {2..32}

inline int batch_graph_slot(int B) {
  return (B >= 2 && B <= kMaxBatchGraphB) ? B : -1;
}

inline int mqa_wmma_min_t() {
  static const int min_t = []() {
    const char* e = std::getenv("DSV41_MQA_MIN_T");
    if (e && *e) {
      const int v = std::atoi(e);
      return (v >= 1) ? v : 1;
    }
    return 8; // T=1 keeps 64-WG CU saturation on k_sparse_attn; T>=8 uses 64-head WMMA
  }();
  return min_t;
}

inline bool mqa_wmma_disabled() {
  static const bool dis = []() {
    const char* e = std::getenv("DSV41_NO_MQA_WMMA");
    return (e && std::atoi(e) != 0);
  }();
  return dis;
}

inline bool ced_swa_clamp_disabled() {
  static const bool dis = []() {
    const char* e = std::getenv("DSV41_NO_CED_SWA_CLAMP");
    return (e && *e && std::atoi(e) != 0);
  }();
  return dis;
}

inline bool loom_attn_cr2_enabled() {
  static const bool v = []() {
    const char* e = std::getenv("DSV41_LOOM_ATTN_CR2");
    return (e && *e && std::atoi(e) != 0);
  }();
  return v;
}

inline bool fused_attn_woa_cr2_enabled() {
  static const bool v = []() {
    const char* e = std::getenv("DSV41_FUSED_ATTN_WOA_CR2");
    return (e && *e && std::atoi(e) != 0);
  }();
  return v;
}

inline void dispatch_sparse_attn(const Dsv41OpsHrx& ops, const htr::HrxContext& ctx,
                                 const htr::HrxBuffer& out_bf16,
                                 const htr::HrxBuffer& q_bf16,
                                 const htr::HrxBuffer& win_kv_bf16, int win_size,
                                 bool win_is_ring, int win_base_pos,
                                 const htr::HrxBuffer* comp_kv_nvfp4,
                                 const htr::HrxBuffer* comp_idxs_i32, int n_comp_sel,
                                 const htr::HrxBuffer& attn_sink_f32,
                                 int T, int H, int D, int start_pos, float scale,
                                 size_t win_kv_off = 0,
                                 size_t comp_kv_off = 0,
                                 size_t cidx_off = 0,
                                 bool ced_clamp = false) {
  // DeepInfer #1 / §3.2.2 CED tail SWA clamp: when ced_clamp is set,
  // use Loom sparse attention which clamps w_begin = max(pos - W + 1, win_base_pos, 0).
  const bool use_loom_cr2 = loom_attn_cr2_enabled() && !ced_clamp &&
                            comp_kv_nvfp4 != nullptr && n_comp_sel > 0 &&
                            ops.has_loom_sparse_attn() && (H % 32 == 0) && D == 512;
  if ((ced_clamp && ops.has_loom_sparse_attn() &&
       !ced_swa_clamp_disabled() && (H % 32 == 0) && D == 512) ||
      use_loom_cr2) {
    ops.sparse_attn_prefill_loom(ctx, out_bf16, 0, q_bf16, 0,
                                 win_kv_bf16, win_size, win_is_ring, win_base_pos,
                                 comp_kv_nvfp4, comp_idxs_i32, cidx_off, n_comp_sel,
                                 attn_sink_f32, T, H, D, start_pos, scale,
                                 0, 0, win_kv_off, comp_kv_off);
  } else if (ops.has_mqa_wmma() && !mqa_wmma_disabled() && T >= mqa_wmma_min_t() &&
      (H % 64 == 0) && D == 512 && (!win_is_ring || ((win_size & (win_size - 1)) == 0))) {
    // rope_dim=0: pure BF16 attention (no fused Q/O RoPE or FP8 AQ); caller handles RoPE.
    ops.sparse_attn_mqa_wmma(ctx, out_bf16, 0, q_bf16, 0,
                             win_kv_bf16, win_size, win_is_ring, win_base_pos,
                             comp_kv_nvfp4, comp_idxs_i32, cidx_off, n_comp_sel,
                             attn_sink_f32, nullptr, nullptr,
                             T, H, D, /*rope_dim=*/0, start_pos, scale, 0, 0,
                             win_kv_off, comp_kv_off);
  } else {
    ops.sparse_attn_off(ctx, out_bf16, 0, q_bf16, 0,
                        win_kv_bf16, win_size, win_is_ring, win_base_pos,
                        comp_kv_nvfp4, comp_idxs_i32, n_comp_sel,
                        attn_sink_f32, T, H, D, start_pos, scale,
                        win_kv_off, comp_kv_off, cidx_off);
  }
}

inline void dispatch_woa8(const HtrW11Kernels& htr, const htr::HrxContext& ctx,
                          const htr::HrxBuffer& y_bf16, const htr::HrxBuffer& x_bf16,
                          const Dsv41LayerWeights& lw,
                          const htr::HrxBuffer& scratch_x,
                          const htr::HrxBuffer& scratch_y, int T) {
  if (lw.wo_a_packed.valid() && htr.has_woa8_packed()) {
    htr.woa_8group_packed(ctx, y_bf16, x_bf16, lw.wo_a_packed, scratch_x, scratch_y, T);
  } else {
    htr.woa_8group(ctx, y_bf16, x_bf16, lw.wo_a, scratch_x, scratch_y, T);
  }
}

struct __attribute__((packed)) RopeBatchTableConsts {
  int32_t B, H, head_dim, rope_dim, inverse;
};
static_assert(sizeof(RopeBatchTableConsts) == 20, "RopeBatchTableConsts must be 20 B");

inline void dispatch_rope_batch_table(const htr::HrxContext& ctx,
                                      const htr::HrxModule& mod,
                                      const htr::HrxBuffer& x_bf16,
                                      const htr::HrxBuffer& cos_tab,
                                      const htr::HrxBuffer& sin_tab,
                                      const htr::HrxBuffer& pos_i32,
                                      int B, int H, int head_dim,
                                      int rope_dim, int inverse) {
  hrx_buffer_ref_t refs[4] = {
      x_bf16.ref(), cos_tab.ref(), sin_tab.ref(), pos_i32.ref()
  };
  RopeBatchTableConsts c{B, H, head_dim, rope_dim, inverse};
  const uint32_t gx = static_cast<uint32_t>((H + 7) / 8);
  const uint32_t gy = static_cast<uint32_t>(B);
  ctx.dispatch(mod, "htr_w11_rope_batch_table_bf16",
               gx, gy, 1, refs, 4, &c, sizeof(c), 256, 1, 1);
}

struct __attribute__((packed)) WinKvScatterBatchConsts {
  int32_t HD, win_size;
};
static_assert(sizeof(WinKvScatterBatchConsts) == 8, "WinKvScatterBatchConsts must be 8 B");

struct __attribute__((packed)) SparseAttnBatchConsts {
  int32_t H, HD, win_size, comp_cap, cids_stride;
  float scale;
};
static_assert(sizeof(SparseAttnBatchConsts) == 24, "SparseAttnBatchConsts must be 24 B");

inline void dispatch_win_kv_scatter_batch(const htr::HrxContext& ctx,
                                          const htr::HrxModule& mod,
                                          const htr::HrxBuffer& b_kv_bf16,
                                          const htr::HrxBuffer& win_kv_pool_bf16,
                                          const htr::HrxBuffer& batch_meta_i32,
                                          size_t meta_off,
                                          int B, int HD, int win_size) {
  hrx_buffer_ref_t refs[3] = {
      b_kv_bf16.ref(), win_kv_pool_bf16.ref(), batch_meta_i32.ref(meta_off)
  };
  WinKvScatterBatchConsts c{HD, win_size};
  ctx.dispatch(mod, "htr_w11_win_kv_scatter_batch_bf16",
               static_cast<uint32_t>(B), 1u, 1u,
               refs, 3, &c, sizeof(c), 256u, 1u, 1u);
}

inline void dispatch_sparse_attn_batch(const htr::HrxContext& ctx,
                                       const htr::HrxModule& mod,
                                       const htr::HrxBuffer& out_bf16,
                                       const htr::HrxBuffer& q_bf16,
                                       const htr::HrxBuffer& win_kv_pool_bf16,
                                       const htr::HrxBuffer& comp_kv_pool_u8,
                                       const htr::HrxBuffer& comp_idxs_pool_i32,
                                       const htr::HrxBuffer& attn_sink_f32,
                                       const htr::HrxBuffer& batch_meta_i32,
                                       size_t meta_off,
                                       int B, int H, int HD, int win_size,
                                       int comp_cap, int cids_stride, float scale) {
  hrx_buffer_ref_t refs[7] = {
      out_bf16.ref(), q_bf16.ref(), win_kv_pool_bf16.ref(),
      comp_kv_pool_u8.ref(), comp_idxs_pool_i32.ref(),
      attn_sink_f32.ref(), batch_meta_i32.ref(meta_off)
  };
  SparseAttnBatchConsts c{H, HD, win_size, comp_cap, cids_stride, scale};
  ctx.dispatch(mod, "htr_w11_sparse_attn_batch_bf16",
               static_cast<uint32_t>(H), static_cast<uint32_t>(B), 1u,
               refs, 7, &c, sizeof(c), 32u, 1u, 1u);
}

struct GraphSetT {
  bool ready = false;
  int layers = 0;
  bool engram = false;
  bool dspark = false;
  bool batch_attn = false;
  bool batch_comp = false;
  bool batch_moe_wmma = false;
  std::array<htr::HrxGraph, Config::NUM_LAYERS> pre_g;
  std::array<htr::HrxGraph, Config::NUM_LAYERS> post_g;
  // 3 unbroken Super-Segment graphs with batched compressors (L00 | L01..L13 | L14..L39+head),
  // or 7-segment fallback when DSV41_NO_BATCH_COMP=1.
  std::array<htr::HrxGraph, 7> super_g;
  bool has_super_g = false;
  bool super_has_head = false;
  bool super_has_argmax = false;
};

struct EngineAux {
  struct VerifyWinBackup {
    int start_pos = -1;
    int count = 0;
    int cap_k = 0;
    htr::HrxBuffer b_data; // GPU UMA [NUM_LAYERS, cap_k, HEAD_DIM] BF16 (async D2D, zero sync)
  };
  std::vector<VerifyWinBackup> verify_win_bak;
  std::vector<htr::HrxBuffer> cand_mask;
  std::vector<std::array<htr::HrxBuffer, 3>> carry_kv_ring;
  std::vector<std::array<htr::HrxBuffer, 3>> carry_sc_ring;
  std::vector<std::array<int32_t, kCarryRingSlots>> carry_ring_pos;
  htr::HrxBuffer b_eng_in_l14;
  htr::HrxBuffer b_argmax_batch;
  htr::HrxBuffer b_gumbel_params;
  htr::HrxBuffer comp_iota;

  // Batched multi-prompt prefill staging (kv/x only when max_seqs_ > 1; cids always allocated).
  htr::HrxBuffer b_prefill_kv_stg;   // BF16 [max_t_, HEAD_DIM]
  htr::HrxBuffer b_win_hist;         // BF16 [SLIDING_WINDOW + max_t_, HEAD_DIM]
  htr::HrxBuffer b_prefill_x_stg;    // BF16 [max_t_, HIDDEN_SIZE]
  htr::HrxBuffer b_prefill_cids_cr2; // I32  [max_t_, INDEX_TOPK]
  htr::HrxBuffer b_prefill_cids_cr1; // I32  [max_t_, INDEX_TOPK]
  bool prefill_cids_cr2_ready = false;
  bool prefill_cids_cr1_ready = false;
  // Lazily allocated only if DSV41_NO_MQA_WMMA=1 or !has_mqa_wmma().
  htr::HrxBuffer b_prefill_q_stg;    // BF16 [max_t_, H * HEAD_DIM]
  htr::HrxBuffer b_prefill_o_stg;    // BF16 [max_t_, H * HEAD_DIM]

  htr::HrxModule mod_rht_rope;
  bool has_batch_rope = false;
  bool has_batch_argmax = false;
  bool has_batch_win_scatter = false;
  bool has_batch_sparse_attn = false;
  // Bucketed prefill HrxGraph cache (<= 4 graphs, ~11.6 MiB @ 4 KiB/node) + GPU cids kernel.
  struct PrefillGraphKey {
    int32_t stage = 0;   // 0=ced_enc (pos0=0), 1=ced_tail (T=128)
    int32_t T = 0;
    int32_t comp_t = 0;
    int32_t layers = 0;
    uint16_t flags = 0;  // bit0:l39_sc, bit1:dsp
    bool operator==(const PrefillGraphKey& o) const {
      return stage == o.stage && T == o.T && comp_t == o.comp_t &&
             layers == o.layers && flags == o.flags;
    }
  };
  struct PrefillGraphEntry {
    PrefillGraphKey key;
    htr::HrxGraph graph;
  };
  static constexpr size_t kMaxPrefillGraphLru = 4;
  std::vector<PrefillGraphEntry> prefill_graphs;
  // Chunked YOCO CED state for step_mixed_yoco (1 active chunked prefill job at a time).
  int mixed_ced_slot = -1;
  int mixed_ced_pos = 0;
  bool mixed_ced_active = false;
  htr::HrxModule mod_w6_graph_utils;
  bool has_w6_fill_cids = false;
  htr::HrxBuffer b_rope_cos_f32[2];
  htr::HrxBuffer b_rope_sin_f32[2];
  htr::HrxBuffer b_batch_pos;
  htr::HrxBuffer b_batch_attn_meta; // [NUM_LAYERS, max_seqs_, 4] I32 (host-mapped)
  htr::HrxBuffer b_batch_tok_meta;  // [max_seqs_] BatchTokMeta (64 B each, host-mapped)

  // Lazily allocated only if T > 512 and comp_len > 16384 (non-CED full-40L long prefill).
  htr::HrxBuffer b_cand_mask_full;
  // Exact-BMW-CSA2 per-kv_src block-64 min/max pools (512 B/block = 8 B/slot).
  std::array<htr::HrxBuffer, 4> idx_bmw_pool;
  std::array<size_t, 4> bmw_slot_stride_bytes{0, 0, 0, 0};
  std::vector<std::array<int, 4>> bmw_valid_slots;
  int max_bmw_blks = 0;
  htr::HrxBuffer b_bmw_ub;   // [idx_t, max_bmw_blks] F32
  htr::HrxBuffer b_bmw_seed; // [idx_t, max_bmw_blks] U8
  htr::HrxBuffer b_bmw_surv; // [idx_t, max_bmw_blks] U8

  // Optional next-chunk Engram prefetch-ahead hint (set only during prefill_slot).
  const std::array<int64_t, 4>* next_engram_tails = nullptr;
  int next_engram_n = 0;
  bool moe_skipped_comb_pending = false;

  // Active only during prefill_slot_vl() chunks (false on all text-only paths).
  bool vl_active = false;
  const int8_t* vl_token_types = nullptr;
  const uint16_t* const* vl_row_ptrs = nullptr;
  int vl_total_len = 0;
  // Deferred DSpark post-verify seeding + per-slot row offset in b_main_hiddens_ for verify_batch.
  bool defer_dspark_seed = false;
  std::vector<int> verify_batch_row_off;

  int pending_graph_t = 1;
  std::array<GraphSetT, kMaxVerifyGraphT + 1> verify_graphs;
  struct BatchGraphKey {
    int32_t B = 0;
    int32_t layers = 0;
    uint16_t flags = 0; // bit0:eng bit1:dsp bit2:battn bit3:bcomp bit4:bmoe_wmma bit5:super bit6:head bit7:argmax
    bool operator==(const BatchGraphKey& o) const noexcept {
      return B == o.B && layers == o.layers && flags == o.flags;
    }
  };
  struct BatchGraphKeyHash {
    size_t operator()(const BatchGraphKey& k) const noexcept {
      return (static_cast<size_t>(k.B) * 1315423911u) ^
             (static_cast<size_t>(k.layers) << 16) ^
             static_cast<size_t>(k.flags);
    }
  };
  static constexpr size_t kMaxBatchGraphLru = 32;
  std::list<std::pair<BatchGraphKey, GraphSetT>> batch_graph_lru;
  std::unordered_map<BatchGraphKey, std::list<std::pair<BatchGraphKey, GraphSetT>>::iterator, BatchGraphKeyHash> batch_graph_map;

  // Exact WMMA tree verification resources (T <= 16, ~1.2 MiB total, lazily initialized)
  bool tree_ready = false;
  htr::HrxModule mod_tree_attn;
  htr::HrxBuffer b_tree_depths;         // I32 [16]
  htr::HrxBuffer b_tree_parents;        // I32 [16]
  htr::HrxBuffer b_tree_win_mask;       // U32 [16] (hi16=pref_begin, lo16=anc_mask)
  htr::HrxBuffer b_tree_comp_mask_cr2;  // U32 [16]
  htr::HrxBuffer b_tree_comp_mask_cr1;  // U32 [16]
  htr::HrxBuffer b_tree_zero_mask;      // U32 [16] all zeros (for cr==0)
  htr::HrxBuffer b_tree_win_stash;      // BF16 [40, 16, 512]
  htr::HrxBuffer b_tree_comp_kv[4];     // U8 [16, 288] per kv_src
  htr::HrxBuffer b_tree_comp_kv_f32[3]; // F32 [16, 512] for L2, L8, L14
  htr::HrxBuffer b_tree_comp_sc_f32[3]; // F32 [16, 512] for L2, L8, L14
  htr::HrxBuffer b_tree_comp_lat_l20;   // BF16 [16, 512] for L20
  htr::HrxBuffer b_tree_commit_kv;      // F32 [16, 512] host-mapped staging for commit_tree_path
  htr::HrxBuffer b_tree_commit_sc;      // F32 [16, 512] host-mapped staging for commit_tree_path
  htr::HrxBuffer b_tree_commit_lat;     // BF16 [16, 512] host-mapped staging for commit_tree_path
  htr::HrxBuffer b_tree_prefix_cids_cr2;// I32 [16, INDEX_TOPK]
  htr::HrxBuffer b_tree_prefix_cids_cr1;// I32 [16, INDEX_TOPK]
  htr::HrxBuffer b_tree_cos_f32[2];     // F32 [16, 32] tiny per-step tree RoPE table (works at 1M ctx)
  htr::HrxBuffer b_tree_sin_f32[2];     // F32 [16, 32]
  int tree_last_start_pos = 0;
  int tree_last_T = 0;
  GraphSetT& get_batch_graph(const BatchGraphKey& key) {
    auto it = batch_graph_map.find(key);
    if (it != batch_graph_map.end()) {
      batch_graph_lru.splice(batch_graph_lru.begin(), batch_graph_lru, it->second);
      return it->second->second;
    }
    if (batch_graph_lru.size() >= kMaxBatchGraphLru) {
      auto last = std::prev(batch_graph_lru.end());
      batch_graph_map.erase(last->first);
      batch_graph_lru.pop_back();
    }
    batch_graph_lru.emplace_front(key, GraphSetT{});
    batch_graph_map.emplace(key, batch_graph_lru.begin());
    return batch_graph_lru.front().second;
  }
};

std::mutex g_aux_mu;
std::unordered_map<const Dsv41Engine*, std::unique_ptr<EngineAux>> g_aux_map;

EngineAux& get_aux(const Dsv41Engine* self) {
  std::lock_guard<std::mutex> lk(g_aux_mu);
  auto& ptr = g_aux_map[self];
  if (!ptr) ptr = std::make_unique<EngineAux>();
  return *ptr;
}

void drop_aux(const Dsv41Engine* self) {
  std::lock_guard<std::mutex> lk(g_aux_mu);
  g_aux_map.erase(self);
}

}  // namespace

Dsv41Engine::Dsv41Engine() = default;

Dsv41Engine::~Dsv41Engine() {
  if (npu_sh_) npu_sh_->wait_npu_done();
  if (ctx_) { try { ctx_->sync(); } catch (...) {} }
  npu_sh_.reset();
  engram_.shutdown();
  drop_aux(this);
}

bool Dsv41Engine::dspark_ready() const {
  return dspark_ != nullptr && dspark_->ready();
}

int Dsv41Engine::dspark_active_layers() const {
  return dspark_ready() ? dspark_->active_layers() : 0;
}

bool Dsv41Engine::npu_shared_ready() const {
  return npu_sh_ != nullptr && npu_sh_->ready();
}

void Dsv41Engine::set_ced_tail(int n) {
  if (n <= 0) ced_tail_ = 0;
  else if (n > kMaxCedTail) ced_tail_ = kMaxCedTail;
  else ced_tail_ = n;
}

void Dsv41Engine::init(const htr::HrxContext& ctx, const Dsv41EngineOptions& opts) {
  ctx_ = &ctx;
  opts_ = opts;
  max_seqs_ = std::max(1, std::min(48, opts_.max_seqs));
  max_t_ = std::max({1, opts_.max_prefill_t, max_seqs_, 48});
  max_comp_cap_ = opts_.max_seq_len + 16;
  if (opts_.ced_tail >= 0) {
    set_ced_tail(opts_.ced_tail);
  } else {
    const char* e = std::getenv("DSV41_CED_TAIL");
    const int def_ced = 256;  // Quality-safe default: 128-tok SWA warmup + 128-tok window (4/4 top1=MATCH, cos=0.984..0.993)
    set_ced_tail((e && *e) ? std::atoi(e) : def_ced);
  }
  ced_stash_len_ = 0;

  graphs_ready_ = false;
  graph_pos_ = -1;
  graph_seg0_.reset();
  graph_seg1_.reset();
  graph_seg2_.reset();

  const std::string ops_path = opts_.kernel_dir + "/dsv41_ops.hsaco";
  ops_.init(ctx, ops_path);
  htr_.init(ctx, opts_.kernel_dir);
  htr_.enable_wmma_prefill(ctx, ops_path);
  {
    auto& aux = get_aux(this);
    aux.has_batch_rope = false;
    aux.has_batch_argmax = false;
    aux.has_batch_win_scatter = false;
    aux.has_batch_sparse_attn = false;
    aux.has_w6_fill_cids = false;
    aux.prefill_graphs.clear();
    aux.mod_w6_graph_utils.reset();
    try {
      aux.mod_w6_graph_utils = ctx.load_hsaco(opts_.kernel_dir + "/dsv41_w6_graph_utils.hsaco");
      (void)aux.mod_w6_graph_utils.get_export("dsv41_fill_causal_cids_loom");
      aux.has_w6_fill_cids = true;
    } catch (...) {
      aux.has_w6_fill_cids = false;
    }
    aux.mod_rht_rope.reset();
    try {
      aux.mod_rht_rope = ctx.load_hsaco(opts_.kernel_dir + "/htr_w11_rht128.hsaco");
      for (const auto& name : aux.mod_rht_rope.list_exports()) {
        if (name == "htr_w11_rope_batch_table_bf16") {
          aux.has_batch_rope = true;
        } else if (name == "htr_w11_argmax_batch_f32") {
          aux.has_batch_argmax = true;
        } else if (name == "htr_w11_win_kv_scatter_batch_bf16") {
          aux.has_batch_win_scatter = true;
        } else if (name == "htr_w11_sparse_attn_batch_bf16") {
          aux.has_batch_sparse_attn = true;
        }
      }
    } catch (...) {
      aux.mod_rht_rope.reset();
      aux.has_batch_rope = false;
      aux.has_batch_argmax = false;
      aux.has_batch_win_scatter = false;
      aux.has_batch_sparse_attn = false;
    }
  }

  const bool want_dspark = (opts_.dspark_k > 0);
  weights_.load(ctx, opts_.model_dir, opts_.load_threads,
                opts_.load_layers, opts_.load_head, want_dspark,
                opts_.enable_engram);

  if (opts_.enable_engram) {
    const std::string& ed = opts_.engram_dir.empty() ? opts_.model_dir : opts_.engram_dir;
    bool ok = engram_.init_dir(ed, opts_.engram_meta_bin, opts_.engram_lru_mib);
    if (!ok) {
      std::fprintf(stderr,
                   "[Dsv41Engine] WARNING: Engram SSD reader not ready (continuing without Engram)\n");
    }
  }

  init_rope_freqs();
  alloc_runtime_buffers();

  dspark_.reset();
  if (want_dspark && weights_.dspark().loaded) {
    dspark_ = std::make_unique<Dsv41DSpark>();
    dspark_->init(ctx, ops_path, weights_, max_seqs_);
  } else if (want_dspark) {
    std::fprintf(stderr,
                 "[Dsv41Engine] WARNING: dspark_k=%d requested but draft weights not loaded\n",
                 opts_.dspark_k);
  }

  npu_sh_.reset();
  const char* en_npu = std::getenv("DSV41_ENABLE_NPU");
  const bool want_npu = (en_npu && *en_npu && std::atoi(en_npu) != 0);
  if (want_npu && ctx.has_npu() && ctx.has_q2() && std::getenv("DSV41_NO_NPU_SH") == nullptr) {
    int npu_layers = 20;
    if (const char* el = std::getenv("DSV41_NPU_SH_LAYERS"); el && *el) {
      npu_layers = std::atoi(el);
    }
    if (npu_layers > 0) {
      auto candidate = std::make_unique<Dsv41NpuSharedExpert>();
      if (candidate->init(ctx, opts_.kernel_dir, weights_, htr_, max_t_, npu_layers)) {
        npu_sh_ = std::move(candidate);
      }
    }
  }

  vision_.reset();
  if (weights_.has_image_delims()) {
    auto vcand = std::make_unique<Dsv41Vision>();
    if (vcand->init(ctx, opts_.model_dir, opts_.kernel_dir, opts_.vision_resident)) {
      vision_ = std::move(vcand);
    }
  }

  reset_kv();
}

void Dsv41Engine::init_rope_freqs() {
  constexpr int kHalf = Config::ROPE_DIM / 2; // 32
  auto& aux = get_aux(this);
  auto build = [&](int idx, float theta, bool yarn) {
    b_cos_[idx] = ctx_->alloc_buffer(static_cast<size_t>(kHalf) * sizeof(double), true, true);
    auto* hf = static_cast<double*>(b_cos_[idx].host_ptr());
    double low = 0.0, high = 0.0;
    if (yarn) {
      auto find_corr = [&](double n_rot) {
        return Config::ROPE_DIM * std::log(Config::ORIG_MAX_POS / (n_rot * 2.0 * kPi)) /
               (2.0 * std::log(static_cast<double>(theta)));
      };
      low = std::max(std::floor(find_corr(Config::YARN_BETA_FAST)), 0.0);
      high = std::min(std::ceil(find_corr(Config::YARN_BETA_SLOW)),
                      static_cast<double>(Config::ROPE_DIM - 1));
      if (low == high) high += 0.001;
    }
    for (int i = 0; i < kHalf; ++i) {
      double freq = 1.0 / std::pow(static_cast<double>(theta),
                                   (2.0 * i) / static_cast<double>(Config::ROPE_DIM));
      if (yarn) {
        double ramp = std::min(std::max((i - low) / (high - low), 0.0), 1.0);
        double smooth = 1.0 - ramp;
        freq = (freq / Config::YARN_FACTOR) * (1.0 - smooth) + freq * smooth;
      }
      hf[i] = freq;
    }
    // Table-free FP64-turns RoPE (512 B total vs 512 MiB @ 1M; 0/704 BF16 flips).
    // Default ON when max_seq_len >= 128K (override via DSV41_ROPE_CW=0|1).
    const char* rope_cw_env = std::getenv("DSV41_ROPE_CW");
    const bool rope_cw = (rope_cw_env && *rope_cw_env)
                             ? (rope_cw_env[0] != '0')
                             : (opts_.max_seq_len >= 131072);
    if (aux.has_batch_rope && !rope_cw) {
      const int n_pos = std::max(1, opts_.max_seq_len);
      const size_t tab_bytes =
          std::max<size_t>(64, static_cast<size_t>(n_pos) * kHalf * sizeof(float));
      aux.b_rope_cos_f32[idx] = ctx_->alloc_buffer(tab_bytes, true, true);
      aux.b_rope_sin_f32[idx] = ctx_->alloc_buffer(tab_bytes, true, true);
      auto* c_dst = static_cast<float*>(aux.b_rope_cos_f32[idx].host_ptr());
      auto* s_dst = static_cast<float*>(aux.b_rope_sin_f32[idx].host_ptr());
      for (int p = 0; p < n_pos; ++p) {
        const double pd = static_cast<double>(p);
        float* cr = c_dst + static_cast<size_t>(p) * kHalf;
        float* sr = s_dst + static_cast<size_t>(p) * kHalf;
        for (int i = 0; i < kHalf; ++i) {
          const double ang = pd * hf[i];
          cr[i] = static_cast<float>(std::cos(ang));
          sr[i] = static_cast<float>(std::sin(ang));
        }
      }
    } else {
      aux.b_rope_cos_f32[idx].reset();
      aux.b_rope_sin_f32[idx].reset();
    }
  };
  build(0, Config::ROPE_THETA, false);
  build(1, Config::COMPRESS_ROPE_THETA, true);
}

void Dsv41Engine::alloc_slot_kv(SlotState& s) {
  s.cur_pos = 0;
  s.engram_hist.clear();
}

void Dsv41Engine::alloc_runtime_buffers() {
  auto alloc = [&](size_t bytes) -> htr::HrxBuffer {
    return ctx_->alloc_buffer(std::max<size_t>(64, bytes), true, true);
  };
  auto alloc_dev = [&](size_t bytes) -> htr::HrxBuffer {
    return ctx_->alloc_buffer(std::max<size_t>(64, bytes), false, false);
  };
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int H = Config::NUM_HEADS;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;

  win_kv_pool_.clear();
  win_kv_pool_.resize(static_cast<size_t>(Config::NUM_LAYERS));
  const size_t win_pool_bytes = static_cast<size_t>(max_seqs_) * win_kv_slot_bytes();
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    win_kv_pool_[static_cast<size_t>(l)] = alloc(win_pool_bytes);
  }
  for (int k = 0; k < 4; ++k) {
    comp_kv_pool_[static_cast<size_t>(k)] =
        alloc(static_cast<size_t>(max_seqs_) * comp_kv_slot_bytes(k));
    idx_k_pool_[static_cast<size_t>(k)] =
        alloc(static_cast<size_t>(max_seqs_) * idx_k_slot_bytes(k));
  }
  for (int k = 0; k < 3; ++k) {
    const size_t carry_pool_bytes = static_cast<size_t>(max_seqs_) * comp_carry_slot_bytes();
    comp_carry_kv_pool_[static_cast<size_t>(k)] = alloc(carry_pool_bytes);
    comp_carry_sc_pool_[static_cast<size_t>(k)] = alloc(carry_pool_bytes);
    std::memset(comp_carry_kv_pool_[static_cast<size_t>(k)].host_ptr(), 0, carry_pool_bytes);
    std::memset(comp_carry_sc_pool_[static_cast<size_t>(k)].host_ptr(), 0, carry_pool_bytes);
  }
  comp_idxs_pool_ =
      alloc(static_cast<size_t>(max_seqs_) * Config::INDEX_TOPK * sizeof(int32_t));

  slots_.clear();
  slots_.resize(static_cast<size_t>(max_seqs_));
  for (int s = 0; s < max_seqs_; ++s) {
    alloc_slot_kv(slots_[static_cast<size_t>(s)]);
  }

  const size_t T = static_cast<size_t>(max_t_);
  const size_t max_logits_t = static_cast<size_t>(std::max(max_seqs_, 48));

  // --- Single lifetime-colored static scratch arena (zero overlaps, 256 B aligned) ---
  // Opt-out via DSV41_NO_ARENA=1. Async Engram direct-write inputs (b_eng_in_, b_eng_in_l14)
  // stay live [0..27] when enable_engram=true so worker threads never race with GPU phases.
  static const bool use_arena = []() {
    const char* e = std::getenv("DSV41_NO_ARENA");
    return !(e && *e && std::atoi(e) != 0);
  }();
  static const size_t bmw_blk_bytes = []() -> size_t {
    const char* e = std::getenv("DSV41_BMW_BYTES");
    const int v = (e && *e) ? std::atoi(e) : 512;
    return (v == 272 || v == 512) ? static_cast<size_t>(v) : 512u;
  }();

  // Dynamically strip-chunk b_idx_scores_ <= 132 MiB so 1M ctx uses 128 MiB (idx_strip=32, aliased in b_arena_)
  // instead of 2048 MiB un-stripped; <=64K ctx stays at idx_strip=512 with zero change.
  const size_t row_score_bytes = std::max<size_t>(1, static_cast<size_t>(max_comp_cap_) * sizeof(float));
  size_t strip_cap = (132u << 20) / row_score_bytes;
  if (strip_cap >= 512) strip_cap = 512;
  else if (strip_cap >= 256) strip_cap = 256;
  else if (strip_cap >= 128) strip_cap = 128;
  else if (strip_cap >= 64) strip_cap = 64;
  else if (strip_cap >= 32) strip_cap = 32;
  else strip_cap = std::max<size_t>(1, strip_cap);
  const size_t idx_t = std::min(T, strip_cap);
  idx_strip_ = static_cast<int>(std::max<size_t>(1, idx_t));
  const size_t cb_stride = static_cast<size_t>((max_comp_cap_ + 63) >> 6);
  const bool lean_sh = htr_.use_iu8_dense() && htr_.has_dense_swiglu_i8() &&
                       (std::getenv("DSV41_NO_FUSED_SH") == nullptr || std::atoi(std::getenv("DSV41_NO_FUSED_SH")) == 0);
  const size_t sh_bytes = lean_sh ? std::max<size_t>(128u * INTER * sizeof(float), T * INTER * sizeof(uint16_t))
                                  : (T * INTER * sizeof(float));
  const bool lean_moe = htr_.use_iu8_moe_prefill();
  // INT8 MoE runs a whole prefill chunk in one pass (up to 16384 tokens), so its scratch must hold all of T.
  // The FP16 path splits into passes of at most 2048 tokens.
  const size_t moe_t = std::min(T, static_cast<size_t>(lean_moe ? 16384 : 4096));
  const size_t moe_mid_b = lean_moe ? std::max<size_t>(48u * K * (2 * INTER) * sizeof(float), moe_t * K * (2 * INTER) * sizeof(uint16_t))
                                    : (moe_t * K * (2 * INTER) * sizeof(float));
  const size_t moe_h_b   = lean_moe ? std::max<size_t>(48u * K * INTER * sizeof(uint16_t), moe_t * K * INTER)
                                    : (moe_t * K * INTER * sizeof(uint16_t));
  const size_t moe_out_b = lean_moe ? std::max<size_t>(48u * K * D * sizeof(float), moe_t * K * D * sizeof(uint16_t))
                                    : (moe_t * K * D * sizeof(float));
  // Fix 2x over-allocation on b_htr_sx_: IU8 path uses INT8 (8*4352 B/tok), F16 multi_su only runs for B<=48.
  const size_t sx_bytes = htr_.use_iu8_dense()
      ? std::max(T * 8u * 4352u, max_logits_t * 2u * static_cast<size_t>(D) * sizeof(uint16_t))
      : std::max(T * static_cast<size_t>(D), T * static_cast<size_t>(H) * HD) * sizeof(uint16_t);
  const size_t idx_scores_bytes = idx_t * static_cast<size_t>(max_comp_cap_) * sizeof(float);
  if (idx_strip_ < 512) {
    std::printf("[IDX_STRIP] max_comp_cap=%d idx_strip=%d b_idx_scores=%.1f MiB\n",
                max_comp_cap_, idx_strip_,
                static_cast<double>(idx_scores_bytes) / (1024.0 * 1024.0));
  }

  // Persistent per-pool BMW buffers (exact per-pool comp_kv_cap(k) instead of cr=1 for all 4 pools)
  {
    auto& aux_b = get_aux(this);
    aux_b.max_bmw_blks = std::max(1, (max_comp_cap_ + 63) >> 6);
    aux_b.bmw_valid_slots.assign(static_cast<size_t>(max_seqs_), {0, 0, 0, 0});
    for (int k = 0; k < 4; ++k) {
      const int k_cap = std::max(1, static_cast<int>(comp_kv_slot_bytes(k) / 288u));
      const int k_blks = std::max(1, (k_cap + 63) >> 6);
      const size_t bmw_slot_bytes = static_cast<size_t>(k_blks) * bmw_blk_bytes;
      aux_b.bmw_slot_stride_bytes[static_cast<size_t>(k)] = bmw_slot_bytes;
      aux_b.idx_bmw_pool[static_cast<size_t>(k)] = alloc_dev(static_cast<size_t>(max_seqs_) * bmw_slot_bytes);
    }
    aux_b.b_bmw_ub   = alloc_dev(std::max<size_t>(4096, idx_t * static_cast<size_t>(aux_b.max_bmw_blks) * 4u));
    aux_b.b_bmw_seed = alloc_dev(std::max<size_t>(4096, idx_t * static_cast<size_t>(aux_b.max_bmw_blks)));
    aux_b.b_bmw_surv = alloc_dev(std::max<size_t>(4096, idx_t * static_cast<size_t>(aux_b.max_bmw_blks)));
  }

  struct ArenaItem {
    htr::HrxBuffer* dst;
    size_t bytes;
    int s, e;
    size_t off;
  };
  auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

  std::vector<ArenaItem> aitems;
  auto add_item = [&](htr::HrxBuffer& buf, size_t bytes, int s, int e) {
    aitems.push_back(ArenaItem{&buf, std::max<size_t>(64, bytes), s, e, 0});
  };
  // Keep host-visible CPU-touched buffers as dedicated alloc() so b_arena_ is 100% DEVICE_LOCAL (full MALL/GL2 caching).
  b_h_           = alloc(T * Config::HC_DIM * sizeof(uint16_t));
  b_ced_stash_h_ = alloc(static_cast<size_t>(kMaxCedTail) * Config::HC_DIM * sizeof(uint16_t));
  b_ced_stash_pre_ = alloc(static_cast<size_t>(kMaxCedTail) * Config::HC_MULT * sizeof(float));
  b_mhc_pre_     = alloc(T * Config::HC_MULT * sizeof(float));
  b_mhc_pre_next_ = alloc(T * Config::HC_MULT * sizeof(float));
  b_mhc_id_pre_  = alloc(T * Config::HC_MULT * sizeof(float));
  {
    auto* p = static_cast<float*>(b_mhc_id_pre_.host_ptr());
    for (size_t t = 0; t < T; ++t) {
      p[t * Config::HC_MULT + 0] = 1.0f;
      for (int m = 1; m < Config::HC_MULT; ++m) p[t * Config::HC_MULT + m] = 0.0f;
    }
  }
  b_x_           = alloc(T * D * sizeof(uint16_t));
  b_comp_lat_    = alloc(T * HD * sizeof(uint16_t));
  b_comp_idxs_   = alloc(T * Config::INDEX_TOPK * sizeof(int32_t));
  b_logits_      = alloc(max_logits_t * Config::VOCAB_SIZE * sizeof(float));
  if (opts_.enable_engram) {
    b_eng_in_ = alloc(T * Config::ENGRAM_HASH_COLS * Config::ENGRAM_HEAD_DIM * sizeof(uint16_t));
    add_item(b_eng_kv_, T * (Config::HC_MULT + 1) * D * sizeof(uint16_t), 0, 2);
  } else {
    b_eng_in_ = alloc(64);
    b_eng_kv_ = alloc_dev(64);
  }
  add_item(b_sub_,         T * D * sizeof(uint16_t), 15, 25);
  add_item(b_mhc_pmix_,    std::max(T * Config::HC_MIX * 8, size_t(std::max(32, max_seqs_)) * Config::HC_MIX * 40) * sizeof(float), 3, 25);
  add_item(b_mhc_pss_,     std::max(T * 8, size_t(std::max(32, max_seqs_)) * 40) * sizeof(float), 3, 25);

  add_item(b_mhc_post_,    T * Config::HC_MULT * sizeof(float), 3, 25);
  add_item(b_mhc_comb_,    T * Config::HC_MULT * Config::HC_MULT * sizeof(float), 3, 25);
  // prefill_batch_slots loops g=0..G-1 writing b_attn_o_ (14..15) per sequence
  // while subsequent sequences read b_qr_ and write compressor/indexer scratch (7..12).
  // Keep those lifetimes >= 16 so none can alias b_attn_o_ across iterations.
  add_item(b_qr_,          T * QLR * sizeof(uint16_t), 5, 16);
  add_item(b_kv_,          T * HD * sizeof(uint16_t), 5, 14);
  add_item(b_comp_kv_f32_, T * HD * sizeof(float), 7, 16);
  add_item(b_comp_sc_f32_, T * HD * sizeof(float), 7, 16);
  add_item(b_idx_k_tmp_,   T * Config::INDEX_HEAD_DIM * sizeof(uint16_t), 9, 16);
  add_item(b_idx_q_,       idx_t * Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM * sizeof(uint16_t), 10, 16);
  add_item(b_idx_w_,       idx_t * Config::INDEX_N_HEADS * sizeof(float), 10, 16);
  // Keep b_idx_scores_ aliased in b_arena_ when <= 136 MiB (includes 1M strip=32 at 128.0 MiB).
  if (idx_scores_bytes <= (136u << 20)) {
    add_item(b_idx_scores_, idx_scores_bytes, 11, 16);
  } else {
    b_idx_scores_ = alloc_dev(idx_scores_bytes);
  }
  add_item(b_cand_mask_,   std::max<size_t>(64, idx_t * cb_stride), 11, 16);
  add_item(b_q_,           T * (H * HD + 128) * sizeof(uint16_t), 5, 14);
  add_item(b_attn_o_,      T * (H * HD + 128) * sizeof(uint16_t), 14, 15);
  add_item(b_oa_,          T * (Config::O_GROUPS * Config::O_LORA_RANK + 128) * sizeof(uint16_t), 15, 15);
  // b_htr_sx_ spans msu2 (op 4..5), wq_b (13), woa (15), msu3 (18..19) -> keep conservative [4..19] unless split
  add_item(b_htr_sx_,      sx_bytes, 0, 27);
  add_item(b_rlogits_,     T * E * sizeof(float), 17, 17);
  add_item(b_topk_idx_,    T * K * sizeof(int32_t), 17, 25);
  add_item(b_topk_w_,      T * K * sizeof(float), 17, 25);
  const size_t sh_f32_bytes = T * INTER * sizeof(float);
  add_item(b_sh_gate_,     std::max(sh_bytes, sh_f32_bytes), 19, 20);
  add_item(b_sh_up_,       std::max(sh_bytes, sh_f32_bytes), 19, 20);
  add_item(b_sh_mid_,      T * INTER * sizeof(uint16_t), 20, 21);
  add_item(b_ffn_acc_,     T * D * sizeof(float), 21, 25);
  add_item(b_moe_xrot_,    T * D * sizeof(uint16_t), 18, 22);
  add_item(b_moe_mid_,     moe_mid_b, 22, 23);
  add_item(b_moe_h_,       moe_h_b, 22, 24);
  add_item(b_moe_out_,     moe_out_b, 24, 25);
  add_item(b_final_x_,     max_logits_t * D * sizeof(uint16_t), 26, 27);

  if (use_arena) {
    // Descending-size first-fit interval graph coloring.
    std::vector<size_t> order(aitems.size());
    for (size_t i = 0; i < aitems.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      if (aitems[a].bytes != aitems[b].bytes) return aitems[a].bytes > aitems[b].bytes;
      return aitems[a].s < aitems[b].s;
    });
    size_t raw_sum = 0, arena_total = 0;
    std::vector<size_t> placed;
    placed.reserve(aitems.size());
    for (size_t idx : order) {
      auto& it = aitems[idx];
      const size_t sz = align256(it.bytes);
      raw_sum += it.bytes;
      std::vector<std::pair<size_t, size_t>> busy;
      for (size_t pidx : placed) {
        const auto& p = aitems[pidx];
        if (!(p.e < it.s || p.s > it.e)) {
          busy.emplace_back(p.off, p.off + align256(p.bytes));
        }
      }
      std::sort(busy.begin(), busy.end());
      size_t off = 0;
      for (const auto& iv : busy) {
        if (off + sz <= iv.first) break;
        if (off < iv.second) off = align256(iv.second);
      }
      it.off = off;
      arena_total = std::max(arena_total, off + sz);
      placed.push_back(idx);
    }
    b_arena_ = alloc_dev(arena_total);
    for (const auto& it : aitems) {
      *it.dst = b_arena_.alias_slice(it.off, it.bytes);
    }
    std::printf("[ARENA] Packed %zu buffers: raw=%.1f MiB -> b_arena_=%.1f MiB (saved %.1f MiB, zero overlaps)\n",
                aitems.size(), double(raw_sum) / (1024.0 * 1024.0),
                double(arena_total) / (1024.0 * 1024.0),
                double(raw_sum - arena_total) / (1024.0 * 1024.0));
  } else {
    for (const auto& it : aitems) {
      *it.dst = alloc(it.bytes);
    }
  }
  std::memset(b_comp_lat_.host_ptr(), 0, b_comp_lat_.size());
  b_argmax_      = alloc(64);
  b_last_main_h_ = alloc_dev((opts_.dspark_k > 0) ? (T * D * sizeof(uint16_t)) : 64);
  ced_stash_len_ = 0;
  ced_stash_len_ = 0;

  auto& aux = get_aux(this);
  aux.pending_graph_t = 1;
  for (auto& gs : aux.verify_graphs) {
    gs.ready = false;
    gs.layers = 0;
    gs.engram = false;
    gs.dspark = false;
  }
  aux.batch_graph_map.clear();
  aux.batch_graph_lru.clear();
  aux.cand_mask.clear();
  aux.cand_mask.resize(static_cast<size_t>(max_seqs_));
  aux.carry_kv_ring.clear();
  aux.carry_sc_ring.clear();
  aux.carry_ring_pos.clear();
  aux.carry_kv_ring.resize(static_cast<size_t>(max_seqs_));
  aux.carry_sc_ring.resize(static_cast<size_t>(max_seqs_));
  aux.carry_ring_pos.resize(static_cast<size_t>(max_seqs_));
  aux.verify_win_bak.clear();
  aux.verify_win_bak.resize(static_cast<size_t>(max_seqs_));
  const size_t ring_bytes = static_cast<size_t>(kCarryRingSlots) * HD * sizeof(float);
  for (int s = 0; s < max_seqs_; ++s) {
    aux.cand_mask[static_cast<size_t>(s)] = alloc(std::max<size_t>(64, cb_stride));
    aux.carry_ring_pos[static_cast<size_t>(s)].fill(-1);
    for (int k = 0; k < 3; ++k) {
      aux.carry_kv_ring[static_cast<size_t>(s)][static_cast<size_t>(k)] = alloc(ring_bytes);
      aux.carry_sc_ring[static_cast<size_t>(s)][static_cast<size_t>(k)] = alloc(ring_bytes);
    }
  }
  aux.b_argmax_batch = alloc(static_cast<size_t>(max_seqs_) * sizeof(int32_t));
  aux.b_gumbel_params = alloc(static_cast<size_t>(max_seqs_) * sizeof(HtrW11Kernels::GumbelArgmaxParams));
  aux.b_eng_in_l14 = opts_.enable_engram ? alloc(T * Config::ENGRAM_HASH_COLS *
                           Config::ENGRAM_HEAD_DIM * sizeof(uint16_t)) : alloc(64);
  aux.comp_iota = alloc(static_cast<size_t>(Config::INDEX_TOPK) * sizeof(int32_t));
  auto* iota = static_cast<int32_t*>(aux.comp_iota.host_ptr());
  for (int i = 0; i < Config::INDEX_TOPK; ++i) iota[i] = i;
  aux.b_win_hist = alloc((static_cast<size_t>(Config::SLIDING_WINDOW) + T) * HD * sizeof(uint16_t));
  aux.b_prefill_cids_cr2 = alloc(T * Config::INDEX_TOPK * sizeof(int32_t));
  aux.b_prefill_cids_cr1 = alloc(T * Config::INDEX_TOPK * sizeof(int32_t));
  aux.prefill_cids_cr2_ready = false;
  aux.prefill_cids_cr1_ready = false;
  aux.b_cand_mask_full.reset();
  aux.next_engram_tails = nullptr;
  aux.next_engram_n = 0;
  if (max_seqs_ > 1) {
    aux.b_prefill_kv_stg = alloc(T * HD * sizeof(uint16_t));
    aux.b_prefill_x_stg = alloc(T * D * sizeof(uint16_t));
  } else {
    aux.b_prefill_kv_stg.reset();
    aux.b_prefill_x_stg.reset();
  }
  aux.b_prefill_q_stg.reset();
  aux.b_prefill_o_stg.reset();
  aux.b_batch_pos = alloc(static_cast<size_t>(std::max(max_seqs_, kMaxBatchGraphB)) * sizeof(int32_t));
  aux.b_batch_attn_meta = alloc(static_cast<size_t>(Config::NUM_LAYERS) *
                                static_cast<size_t>(max_seqs_) * 4u * sizeof(int32_t));
  const size_t tok_meta_bytes = static_cast<size_t>(max_seqs_) * sizeof(BatchTokMeta);
  aux.b_batch_tok_meta = alloc(tok_meta_bytes);
  std::memset(aux.b_batch_tok_meta.host_ptr(), 0, tok_meta_bytes);
}

void Dsv41Engine::reset_slot(int slot) {
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::reset_slot: slot out of range");
  }
  if (ctx_) ctx_->sync();
  auto& s = slots_[static_cast<size_t>(slot)];
  s.cur_pos = 0;
  s.engram_hist.clear();
  const size_t win_slot_bytes = win_kv_slot_bytes();
  const size_t win_slot_off = static_cast<size_t>(slot) * win_slot_bytes;
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    std::memset(static_cast<uint8_t*>(win_kv_pool_[static_cast<size_t>(l)].host_ptr()) +
                    win_slot_off,
                0, win_slot_bytes);
  }
  const size_t carry_slot_bytes = comp_carry_slot_bytes();
  const size_t carry_slot_off = static_cast<size_t>(slot) * carry_slot_bytes;
  for (int k = 0; k < 3; ++k) {
    std::memset(static_cast<uint8_t*>(comp_carry_kv_pool_[static_cast<size_t>(k)].host_ptr()) +
                    carry_slot_off,
                0, carry_slot_bytes);
    std::memset(static_cast<uint8_t*>(comp_carry_sc_pool_[static_cast<size_t>(k)].host_ptr()) +
                    carry_slot_off,
                0, carry_slot_bytes);
  }
  auto& aux = get_aux(this);
  if (static_cast<size_t>(slot) < aux.cand_mask.size()) {
    auto& cm = aux.cand_mask[static_cast<size_t>(slot)];
    std::memset(cm.host_ptr(), 0, cm.size());
  }
  if (static_cast<size_t>(slot) < aux.carry_ring_pos.size()) {
    aux.carry_ring_pos[static_cast<size_t>(slot)].fill(-1);
  }
  if (static_cast<size_t>(slot) < aux.bmw_valid_slots.size()) {
    aux.bmw_valid_slots[static_cast<size_t>(slot)].fill(0);
  }
  if (aux.mixed_ced_slot == slot) {
    aux.mixed_ced_slot = -1;
    aux.mixed_ced_pos = 0;
    aux.mixed_ced_active = false;
  }
  if (static_cast<size_t>(slot) < aux.verify_win_bak.size()) {
    aux.verify_win_bak[static_cast<size_t>(slot)].count = 0;
  }
  if (dspark_) dspark_->reset_slot(slot);
}

void Dsv41Engine::reset_kv() {
  for (int s = 0; s < max_seqs_; ++s) {
    reset_slot(s);
  }
  engram_.reset_history();
}

void Dsv41Engine::rollback_slot(int slot, int n_tokens) {
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::rollback_slot: slot out of range");
  }
  if (n_tokens <= 0) return;
  auto& s = slots_[static_cast<size_t>(slot)];
  const int actual = std::min(n_tokens, s.cur_pos);
  s.cur_pos -= actual;
  if (static_cast<size_t>(actual) <= s.engram_hist.size()) {
    s.engram_hist.resize(s.engram_hist.size() - static_cast<size_t>(actual));
  } else {
    s.engram_hist.clear();
  }
  // Ensure no in-flight GPU writes race with UMA carry/mask/DSpark rollback mutations.
  if (ctx_) ctx_->sync();
  auto& aux = get_aux(this);
  // Restore any sliding-window ring slots overwritten by speculative verify_slot() when pos >= SLIDING_WINDOW.
  if (static_cast<size_t>(slot) < aux.verify_win_bak.size()) {
    auto& bak = aux.verify_win_bak[static_cast<size_t>(slot)];
    if (bak.count > 0 && bak.b_data) {
      const int n_layers = weights_.loaded_layers();
      constexpr int WIN = Config::SLIDING_WINDOW;
      constexpr int HD = Config::HEAD_DIM;
      const size_t win_slot_off = static_cast<size_t>(slot) * win_kv_slot_bytes();
      const size_t row_bytes = static_cast<size_t>(HD) * sizeof(uint16_t);
      const auto* bak_base = static_cast<const uint8_t*>(bak.b_data.host_ptr());
      for (int p = s.cur_pos; p < s.cur_pos + actual; ++p) {
        if (p >= WIN && p >= bak.start_pos && p < bak.start_pos + bak.count) {
          const int bi = p - bak.start_pos;
          const int rslot = p & (WIN - 1);
          const size_t dst_off = win_slot_off + static_cast<size_t>(rslot) * row_bytes;
          for (int l = 0; l < n_layers; ++l) {
            const uint8_t* src = bak_base +
                (static_cast<size_t>(l) * static_cast<size_t>(bak.cap_k) + static_cast<size_t>(bi)) * row_bytes;
            std::memcpy(static_cast<uint8_t*>(win_kv_pool_[static_cast<size_t>(l)].host_ptr()) + dst_off,
                        src, row_bytes);
          }
        }
      }
      bak.count = 0;
    }
  }
  const size_t carry_slot_bytes = comp_carry_slot_bytes();
  const size_t carry_slot_off = static_cast<size_t>(slot) * carry_slot_bytes;
  if (s.cur_pos == 0) {
    for (int k = 0; k < 3; ++k) {
      std::memset(static_cast<uint8_t*>(comp_carry_kv_pool_[static_cast<size_t>(k)].host_ptr()) +
                      carry_slot_off,
                  0, carry_slot_bytes);
      std::memset(static_cast<uint8_t*>(comp_carry_sc_pool_[static_cast<size_t>(k)].host_ptr()) +
                      carry_slot_off,
                  0, carry_slot_bytes);
    }
    if (static_cast<size_t>(slot) < aux.cand_mask.size()) {
      auto& cm = aux.cand_mask[static_cast<size_t>(slot)];
      std::memset(cm.host_ptr(), 0, cm.size());
    }
    if (static_cast<size_t>(slot) < aux.carry_ring_pos.size()) {
      aux.carry_ring_pos[static_cast<size_t>(slot)].fill(-1);
    }
  } else if ((s.cur_pos & 1) == 1) {
    // Restore exact cr=2 compressor carry when rolled back to an odd position (so pos-1 is even).
    if (static_cast<size_t>(slot) < aux.carry_kv_ring.size()) {
      const int need_even_pos = s.cur_pos - 1;
      const int rslot = (need_even_pos >> 1) & (kCarryRingSlots - 1);
      if (static_cast<size_t>(slot) < aux.carry_ring_pos.size()) {
        const int saved_pos = aux.carry_ring_pos[static_cast<size_t>(slot)][static_cast<size_t>(rslot)];
        if (saved_pos != need_even_pos) {
          std::fprintf(stderr,
                       "[Dsv41Engine] WARNING: rollback_slot(%d, -%d) carry ring mismatch "
                       "(need_even_pos=%d, saved_pos=%d, ring_cap=%d)\n",
                       slot, actual, need_even_pos, saved_pos, 2 * kCarryRingSlots);
        }
      }
      const size_t off = static_cast<size_t>(rslot) * Config::HEAD_DIM * sizeof(float);
      const size_t bytes = static_cast<size_t>(Config::HEAD_DIM) * sizeof(float);
      // Restore into slot 0 of the [2, HEAD_DIM] pair (matching (pos & 1) == 0).
      for (int k = 0; k < 3; ++k) {
        std::memcpy(static_cast<uint8_t*>(comp_carry_kv_pool_[static_cast<size_t>(k)].host_ptr()) +
                        carry_slot_off,
                    static_cast<const uint8_t*>(
                        aux.carry_kv_ring[static_cast<size_t>(slot)][static_cast<size_t>(k)].host_ptr()) + off,
                    bytes);
        std::memcpy(static_cast<uint8_t*>(comp_carry_sc_pool_[static_cast<size_t>(k)].host_ptr()) +
                        carry_slot_off,
                    static_cast<const uint8_t*>(
                        aux.carry_sc_ring[static_cast<size_t>(slot)][static_cast<size_t>(k)].host_ptr()) + off,
                    bytes);
      }
    }
  }
  if (static_cast<size_t>(slot) < aux.bmw_valid_slots.size()) {
    auto& bv = aux.bmw_valid_slots[static_cast<size_t>(slot)];
    for (int k = 0; k < 4; ++k) {
      const int valid_k = (k < 3) ? (s.cur_pos >> 1) : s.cur_pos;
      bv[static_cast<size_t>(k)] = std::min(bv[static_cast<size_t>(k)], valid_k & ~63);
    }
  }
  if (dspark_) {
    const int ds_pos = dspark_->slot_pos(slot);
    if (ds_pos > s.cur_pos) {
      dspark_->rollback_slot(slot, ds_pos - s.cur_pos);
    }
  }
}

int Dsv41Engine::slot_pos(int slot) const {
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::slot_pos: slot out of range");
  }
  return slots_[static_cast<size_t>(slot)].cur_pos;
}

void Dsv41Engine::push_slot_engram_hist(int slot, const int32_t* tokens, int T) {
  auto& hist = slots_[static_cast<size_t>(slot)].engram_hist;
  hist.reserve(hist.size() + static_cast<size_t>(T));
  for (int t = 0; t < T; ++t) {
    hist.push_back(engram_.ready() ? engram_.compress_token(tokens[t])
                                   : static_cast<int64_t>(tokens[t]));
  }
}

void Dsv41Engine::ensure_graphs_slot0() {
  auto& aux = get_aux(this);
  const int T = aux.pending_graph_t;
  aux.pending_graph_t = 1;
  if (T < 1 || T > kMaxVerifyGraphT) return;
  // T>=2 HrxGraph capture requires GPU-planned dedup MoE (zero host syncs inside moe_routed_decode).
  if (T >= 2 && !htr_.has_moe_dedup()) return;

  auto& gs = aux.verify_graphs[static_cast<size_t>(T)];
  const int n_layers = weights_.loaded_layers();
  const bool eng_on = engram_.ready();
  const bool dsp_on = dspark_ready();
  if (gs.ready && gs.layers == n_layers &&
      gs.engram == eng_on && gs.dspark == dsp_on) {
    return;
  }

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;

  const bool use_fused_mhc = fused_mhc_enabled(ops_);
  for (int l = 0; l < n_layers; ++l) {
    const auto& lw = weights_.layer(l);
    const bool attn_mhc_ready = use_fused_mhc && (l > 0) && (Config::engram_idx(l) < 0);
    const bool fuse_next_attn = use_fused_mhc && (l + 1 < n_layers) && (Config::engram_idx(l + 1) < 0);

    {
      auto& g = gs.pre_g[static_cast<size_t>(l)];
      g.begin(ctx_->gpu());
      {
        CaptureGuard cg(*ctx_, &g);
        const int ti = dsp_on ? dspark_target_idx(l) : -1;
        if (ti >= 0) {
          dspark_->capture_main_h(*ctx_, b_h_, T, ti);
        }
        const int ei = Config::engram_idx(l);
        if (ei >= 0 && lw.has_engram && eng_on) {
          const auto& ein = (ei == 1) ? aux.b_eng_in_l14 : b_eng_in_;
          htr_.dense_linear(*ctx_, b_eng_kv_, 0, ein, 0, lw.eng_wkv,
                            b_htr_sx_, b_logits_, T, /*out_bf16=*/true);
          ops_.engram_gate_fused(*ctx_, b_h_, b_eng_kv_, lw.eng_xk_w, T, D, Config::RMS_EPS);
        }
        if (!attn_mhc_ready) {
          ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_attn_fn, T, D);
          ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                                   b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                                   T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
        }
        const auto& prev_pre_g = (l == 0) ? b_mhc_id_pre_ : b_mhc_pre_;
        ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, prev_pre_g, lw.attn_norm, T, D, Config::RMS_EPS);

        static const bool no_msu_f16 = env_flag_enabled("DSV41_NO_MULTI_SU_F16");
        const size_t x_f16_stride = static_cast<size_t>(T) * static_cast<size_t>(D) * 2u;
        static const bool no_b1_fus = env_flag_enabled("DSV41_NO_B1_FUSIONS");
        if (!no_msu_f16 && htr_.has_multi_su_f16() && D == 5120 &&
            b_htr_sx_.size() >= 2u * x_f16_stride) {
          htr_.rht128_multi_su_2_f16(*ctx_, b_x_, 0, lw.wq_a.su, b_htr_sx_, 0, lw.wkv.su, b_htr_sx_, x_f16_stride, T, D);
          if (!no_b1_fus && T == 1 && htr_.has_b1_fusions() &&
              lw.wq_a.is_soa && lw.wkv.is_soa && lw.wq_a.k4 == 20 && lw.wkv.k4 == 20) {
            auto sx_k = b_htr_sx_.alias_slice(x_f16_stride, x_f16_stride); htr_.b1_wqa_wkv_fused(*ctx_, b_qr_, b_kv_, b_htr_sx_, sx_k, lw.wq_a, lw.wkv);
          } else {
            htr_.dense_linear_prequant_f16(*ctx_, b_qr_, 0, b_htr_sx_, 0, lw.wq_a, T, true);
            htr_.dense_linear_prequant_f16(*ctx_, b_kv_, 0, b_htr_sx_, x_f16_stride, lw.wkv, T, true);
          }
        } else {
          htr_.dense_linear(*ctx_, b_qr_, 0, b_x_, 0, lw.wq_a, b_htr_sx_, b_logits_, T, true);
          htr_.dense_linear(*ctx_, b_kv_, 0, b_x_, 0, lw.wkv, b_htr_sx_, b_logits_, T, true);
        }
        ops_.rmsnorm(*ctx_, b_qr_, 0, b_qr_, 0, lw.q_norm, T, QLR, Config::RMS_EPS);
        htr_.dense_linear(*ctx_, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_logits_, T, true);
        ops_.rmsnorm(*ctx_, b_kv_, 0, b_kv_, 0, lw.kv_norm, T, HD, Config::RMS_EPS);
      }
      g.instantiate(ctx_->compute_queue());
    }

    {
      auto& g = gs.post_g[static_cast<size_t>(l)];
      g.begin(ctx_->gpu());
      {
        CaptureGuard cg(*ctx_, &g);
        dispatch_woa8(htr_, *ctx_, b_oa_, b_attn_o_, lw, b_htr_sx_, b_logits_, T);
        htr_.dense_linear(*ctx_, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_logits_, T, true);
        if (use_fused_mhc) {
          ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                                 b_mhc_pmix_, b_mhc_pss_,
                                 b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                                 lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                 T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                 /*sub_is_f32=*/false);
        } else {
          ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, T, D);
          ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_ffn_fn, T, D);
          ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                                   b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                                   T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
        }
        ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, T, D, Config::RMS_EPS);

        ops_.bf16_linear(*ctx_, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, T, E, D, false);
        ops_.router_topk(*ctx_, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                         T, E, K, 0, /*route_scale=*/1.0f);

        static const bool no_msu_f16 = env_flag_enabled("DSV41_NO_MULTI_SU_F16");
        const size_t x_f16_stride = static_cast<size_t>(T) * static_cast<size_t>(D) * 2u;
        const bool use_msu3_f16 = !no_msu_f16 && htr_.has_multi_su_f16() && D == 5120 &&
                                  lw.moe.w13.shared_layer_su && 
                                  b_htr_sx_.size() >= 2u * x_f16_stride &&
                                  b_moe_xrot_.size() >= x_f16_stride;
        if (use_msu3_f16) {
          htr_.rht128_multi_su_3_f16(*ctx_, b_x_, 0,
                                     lw.sh_w1.su, b_htr_sx_, 0,
                                     lw.sh_w3.su, b_htr_sx_, x_f16_stride,
                                     lw.moe.w13.su, b_moe_xrot_, 0, T, D);
          static const bool no_b1_sh_fus = env_flag_enabled("DSV41_NO_B1_FUSIONS");
          if (!no_b1_sh_fus && T == 1 && htr_.has_b1_fusions() &&
              lw.sh_w1.is_soa && lw.sh_w3.is_soa && lw.sh_w1.k4 == 20 && lw.sh_w3.k4 == 20) {
            auto sx_w3 = b_htr_sx_.alias_slice(x_f16_stride, x_f16_stride);
            htr_.b1_sh_w1w3_swiglu_rht128_f16(*ctx_, b_sh_mid_, b_htr_sx_, sx_w3,
                                              lw.sh_w1, lw.sh_w3, lw.sh_w2.su, Config::SWIGLU_LIMIT);
            htr_.dense_linear_prequant_f16(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, T, false);
          } else {
            htr_.dense_linear_prequant_f16(*ctx_, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1, T, false);
            htr_.dense_linear_prequant_f16(*ctx_, b_sh_up_, 0, b_htr_sx_, x_f16_stride, lw.sh_w3, T, false);
            ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, T, INTER, Config::SWIGLU_LIMIT);
            htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, T, false);
          }
        } else {
          htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, T, false);
          htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, T, false);
          ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, T, INTER, Config::SWIGLU_LIMIT);
          htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, T, false);
        }

        htr_.moe_routed_decode(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                               b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                               T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
                               /*skip_rht_x=*/use_msu3_f16);

        if (fuse_next_attn) {
          const auto& nlw = weights_.layer(l + 1);
          ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                                 b_mhc_pmix_, b_mhc_pss_,
                                 b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_,
                                 nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                                 T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                 /*sub_is_f32=*/true);
        } else if (ops_.has_mhc_post_f32()) {
          ops_.mhc_post_f32(*ctx_, b_h_, b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_, T, D);
        } else {
          ops_.f32_to_bf16(*ctx_, b_sub_, b_ffn_acc_, static_cast<size_t>(T) * D);
          ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, T, D);
        }

        if (l == n_layers - 1 && weights_.head().valid()) {
          ops_.mhc_pre_rmsnorm(*ctx_, b_final_x_, b_h_, b_mhc_pre_, weights_.final_norm(), T, D, Config::RMS_EPS);
          htr_.dense_linear(*ctx_, b_logits_, 0, b_final_x_, 0, weights_.head(),
                            b_htr_sx_, b_logits_, T, /*out_bf16=*/false);
          ops_.argmax_f32(*ctx_, b_argmax_, b_logits_, Config::VOCAB_SIZE);
        }
      }
      g.instantiate(ctx_->compute_queue());
    }
  }

  gs.ready = true;
  gs.layers = n_layers;
  gs.engram = eng_on;
  gs.dspark = dsp_on;
  if (T == 1) {
    graphs_ready_ = true;
    graph_pos_ = -1; // position-independent -> 0 recaptures across all positions
  }
}

void Dsv41Engine::forward_layer_slot(int slot, int l, int T, int start_pos,
                                     bool use_engram_stage, const StageDumpHook& hook,
                                     bool skip_l20_comp_write) {
  const auto& lw = weights_.layer(l);
  auto& aux = get_aux(this);

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int H = Config::NUM_HEADS;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;

  const int cr = Config::compress_ratio(l);
  const int rope_idx = (cr == 0) ? 0 : 1;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  auto emit_hook = [&](const char* stage, const htr::HrxBuffer& buf, int dim, bool is_f32) {
    if (hook) {
      ctx_->sync();
      hook(l, stage, buf.host_ptr(), T, dim, is_f32);
    }
  };

  const bool use_g = use_engram_stage && slot >= 0 && !hook &&
                     T >= 1 && T <= kMaxVerifyGraphT &&
                     aux.verify_graphs[static_cast<size_t>(T)].ready;

  if (!use_g && dspark_ready()) {
    const int ti = dspark_target_idx(l);
    if (ti >= 0) {
      dspark_->capture_main_h(*ctx_, b_h_, T, ti);
    }
  }

  auto& pr = LayerProf::get();
  const bool do_prof = pr.enabled && !use_g && !hook;
  std::chrono::steady_clock::time_point pt0;
  if (do_prof) {
    if (l == 0) pr.reset(T);
    ++pr.cur_layers;
    ctx_->sync();
    pt0 = std::chrono::steady_clock::now();
  }
  bool q_rope_done = false;
  int aux_q_ldy = H * HD;
  if (use_g) {
    aux.verify_graphs[static_cast<size_t>(T)].pre_g[static_cast<size_t>(l)].launch(ctx_->stream());
  } else {
    const int ei = Config::engram_idx(l);
    if (ei >= 0 && lw.has_engram && engram_.ready()) {
      ctx_->flush(); // Submit prior GPU layers before blocking on Engram SSD I/O
      const auto& rows_bf16 = engram_.wait_and_get(ei);
      const auto& ein = (ei == 1) ? aux.b_eng_in_l14 : b_eng_in_;
      if (!engram_.last_used_direct(ei)) {
        std::memcpy(ein.host_ptr(), rows_bf16.data(), rows_bf16.size() * sizeof(uint16_t));
      }
      if (ei == 0 && aux.next_engram_tails != nullptr && aux.next_engram_n > 0) {
        // Both workers are idle right after L14 wait_and_get; warm next chunk's LRU during L14..L19/L39.
        engram_.queue_next_prefetch(aux.next_engram_tails, aux.next_engram_n);
        aux.next_engram_tails = nullptr;
        aux.next_engram_n = 0;
      }
      htr_.dense_linear(*ctx_, b_eng_kv_, 0, ein, 0, lw.eng_wkv,
                        b_htr_sx_, b_logits_, T, /*out_bf16=*/true);
      if (aux.vl_active && aux.vl_token_types) {
        // Exact inference/model.py engram_mask = ~image_mask: preserve b_h_ unchanged on image rows.
        constexpr size_t kRowBytes = static_cast<size_t>(Config::HC_DIM) * sizeof(uint16_t);
        std::vector<std::pair<int, int>> img_runs;
        int total_img = 0;
        for (int t = 0; t < T; ) {
          const int p = start_pos + t;
          if (p >= 0 && p < aux.vl_total_len && aux.vl_token_types[p] >= 0) {
            int t1 = t + 1;
            while (t1 < T && (start_pos + t1) < aux.vl_total_len &&
                   aux.vl_token_types[start_pos + t1] >= 0) {
              ++t1;
            }
            img_runs.emplace_back(t, t1 - t);
            total_img += (t1 - t);
            t = t1;
          } else {
            ++t;
          }
        }
        if (total_img > 0) {
          auto b_saved = ctx_->alloc_buffer(static_cast<size_t>(total_img) * kRowBytes, false, false);
          size_t off = 0;
          for (const auto& [r0, rlen] : img_runs) {
            const size_t nb = static_cast<size_t>(rlen) * kRowBytes;
            ctx_->copy_d2d(b_h_, static_cast<size_t>(r0) * kRowBytes, b_saved, off, nb);
            off += nb;
          }
          ops_.engram_gate_fused(*ctx_, b_h_, b_eng_kv_, lw.eng_xk_w, T, D, Config::RMS_EPS);
          off = 0;
          for (const auto& [r0, rlen] : img_runs) {
            const size_t nb = static_cast<size_t>(rlen) * kRowBytes;
            ctx_->copy_d2d(b_saved, off, b_h_, static_cast<size_t>(r0) * kRowBytes, nb);
            off += nb;
          }
          ctx_->sync();
        } else {
          ops_.engram_gate_fused(*ctx_, b_h_, b_eng_kv_, lw.eng_xk_w, T, D, Config::RMS_EPS);
        }
      } else {
        ops_.engram_gate_fused(*ctx_, b_h_, b_eng_kv_, lw.eng_xk_w, T, D, Config::RMS_EPS);
      }
      emit_hook("engram_out", b_h_, Config::HC_DIM, false);
    }
    if (do_prof) pr.engram += prof_ms(*ctx_, pt0);

    const bool use_fused_mhc = fused_mhc_enabled(ops_);
    const bool attn_mhc_ready = use_fused_mhc && !hook && (l > 0) &&
                                (Config::engram_idx(l) < 0) &&
                                !(skip_l20_comp_write && l == 20);
    const bool attn_pre_ready =
        attn_mhc_ready && ops_.can_mhc_post_mixes_pre_chunked(T, D, lw.hc_attn_fn);
    if (!attn_mhc_ready) {
      ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_attn_fn, T, D);
      ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                               b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                               T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
    }
    if (!attn_pre_ready) {
      const auto& prev_pre = (l == 0) ? b_mhc_id_pre_ : b_mhc_pre_;
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, prev_pre, lw.attn_norm, T, D, Config::RMS_EPS);
    }
    emit_hook("mhc_pre", b_x_, D, false);
    if (do_prof) pr.mhc += prof_ms(*ctx_, pt0);

    static const bool no_fused_qr_i8 = []() {
      const char* e = std::getenv("DSV41_NO_FUSED_QR_I8");
      const char* q = std::getenv("DSV41_NO_FUSED_QKV");
      return (e && *e && std::atoi(e) != 0) || (q && *q && std::atoi(q) != 0);
    }();
    const bool use_fused_q_norm_i8 =
        !no_fused_qr_i8 && !hook && T >= 128 && T <= 16384 &&
        (lw.wq_b.k4 == 16 || lw.wq_b.k4 == 20) && QLR <= 1280 &&
        ops_.has_loom_qkv_fused() && htr_.use_iu8_dense() &&
        b_htr_sx_.size() >= static_cast<size_t>(1024) * static_cast<size_t>(QLR);

    static const bool no_fused_qkv_rope_top = env_flag_enabled("DSV41_NO_FUSED_QKV");
    static const bool no_attn_opt_top = env_flag_enabled("DSV41_NO_ATTN_OPT");
    const bool will_use_ced_clamp =
        (ced_tail_ > 0 && l >= 20 && start_pos > 0);
    const bool will_use_attn_opt_qrope =
        !no_attn_opt_top && !no_fused_qkv_rope_top && !hook && !use_g &&
        T > kMaxVerifyGraphT && T >= 16 && !skip_l20_comp_write && !will_use_ced_clamp && ops_.has_attn_opt() &&
        aux.has_batch_rope && aux.b_rope_cos_f32[rope_idx] && aux.b_rope_sin_f32[rope_idx] &&
        Config::ROPE_DIM == 64 && HD == 512 && (H % 64 == 0);
    const bool can_rope_in_wqb =
        !will_use_attn_opt_qrope &&
        !no_fused_qkv_rope_top && !hook && !use_g &&
        ops_.has_loom_qkv_fused() &&
        aux.has_batch_rope && aux.b_rope_cos_f32[rope_idx] && aux.b_rope_sin_f32[rope_idx] &&
        Config::ROPE_DIM == 64 && HD == 512 && (H % 2 == 0);

    static const bool no_multi_su = env_flag_enabled("DSV41_NO_MULTI_SU");
    const bool use_msu2_attn = !no_multi_su && !hook && T >= 128 && D == 5120 &&
                               htr_.use_iu8_dense() && htr_.has_multi_su() &&
                               (lw.wq_a.k4 == 16 || lw.wq_a.k4 == 20) &&
                               (lw.wkv.k4 == 16 || lw.wkv.k4 == 20) &&
                               b_htr_sx_.size() >= 2u * static_cast<size_t>(T) * static_cast<size_t>(D);
    if (use_msu2_attn) {
      const size_t x_stride = static_cast<size_t>(T) * static_cast<size_t>(D);
      htr_.rht128_multi_su_2_i8(*ctx_, b_x_, 0,
                                lw.wq_a.su, b_htr_sx_, 0,
                                lw.wkv.su,  b_htr_sx_, x_stride,
                                T, D);
      static const bool no_f2_t128 = env_flag_enabled("DSV41_NO_F2_T128");
      if (!no_f2_t128 && T == 128 && htr_.has_f2_w6() &&
          lw.wq_a.is_soa && lw.wkv.is_soa && lw.wq_a.k4 == 20 && lw.wkv.k4 == 20) {
        auto sx_k = b_htr_sx_.alias_slice(x_stride, x_stride);
        htr_.f2_wqa_wkv_t64_sk(*ctx_, b_qr_, b_kv_, b_htr_sx_, sx_k, lw.wq_a, lw.wkv, T, 0, 1, 4);
      } else {
        htr_.dense_linear_prequant_slot(*ctx_, b_qr_, 0, b_htr_sx_, 0, lw.wq_a, T, true, 0);
        htr_.dense_linear_prequant_slot(*ctx_, b_kv_, 0, b_htr_sx_, x_stride, lw.wkv, T, true, 1);
      }
    } else {
      htr_.dense_linear(*ctx_, b_qr_, 0, b_x_, 0, lw.wq_a, b_htr_sx_, b_logits_, T, true);
      htr_.dense_linear(*ctx_, b_kv_, 0, b_x_, 0, lw.wkv, b_htr_sx_, b_logits_, T, true);
    }
    static const bool no_q_pad = env_flag_enabled("DSV41_NO_Q_PAD");
    const bool use_q_pad =
        !no_q_pad && use_fused_q_norm_i8 && will_use_attn_opt_qrope && T >= 512 && lw.wq_b.M == H * HD &&
        b_q_.size() >= static_cast<size_t>(T) * static_cast<size_t>(H * HD + 128) * 2u &&
        !env_flag_enabled("DSV41_USE_HIP_ATTN_OPT") &&
        (ops_.has_loom_mqa_v5_bk16() || ops_.has_loom_mqa_v4_dual());
    const int q_ldy_active = use_q_pad ? (H * HD + 128) : (H * HD);
    aux_q_ldy = q_ldy_active;
    if (use_fused_q_norm_i8) {
      // Pad q_b ldy 32768 -> 32896 (+256 B) to break 65536 B (2^16) LPDDR5X channel collision + single-pass wq_b
      const int kWqBTc = (use_q_pad && b_htr_sx_.size() >= static_cast<size_t>(T) * static_cast<size_t>(QLR)) ? T : 1024;
      for (int t0 = 0; t0 < T; t0 += kWqBTc) {
        const int tc = std::min(T - t0, kWqBTc);
        const size_t qr_off = static_cast<size_t>(t0) * static_cast<size_t>(QLR) * 2u;
        const size_t q_off = static_cast<size_t>(t0) * static_cast<size_t>(q_ldy_active) * 2u;
        ops_.rmsnorm_rht128_bf16_to_i8(*ctx_, b_qr_, lw.q_norm, lw.wq_b.su, b_htr_sx_,
                                       htr_.iu8_ascale(), htr_.iu8_abias(),
                                       tc, QLR, Config::RMS_EPS, qr_off);
        htr_.dense_linear_prequant(*ctx_, b_q_, q_off, b_htr_sx_, lw.wq_b, tc, true, q_ldy_active);
        if (can_rope_in_wqb) {
          ops_.q_rope_inplace_loom(*ctx_, b_q_,
                                   aux.b_rope_cos_f32[rope_idx], aux.b_rope_sin_f32[rope_idx],
                                   tc, H, HD, start_pos + t0, /*inverse=*/false, q_off);
          q_rope_done = true;
        }
      }
      if (will_use_attn_opt_qrope) q_rope_done = true;
    } else {
      ops_.rmsnorm(*ctx_, b_qr_, 0, b_qr_, 0, lw.q_norm, T, QLR, Config::RMS_EPS);
      htr_.dense_linear(*ctx_, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_logits_, T, true);
    }
    // wkv moved right after wq_a to keep b_x_ L0/GL1-hot
    if (do_prof) pr.qkv += prof_ms(*ctx_, pt0);
  }

  static const bool no_fused_qkv_rope = []() {
    const char* e = std::getenv("DSV41_NO_FUSED_QKV");
    return (e && *e && std::atoi(e) != 0);
  }();
  const size_t win_slot_off = static_cast<size_t>(slot) * win_kv_slot_bytes();
  const bool can_fused_rope =
      !no_fused_qkv_rope && !hook && !use_g && T > kMaxVerifyGraphT &&
      ops_.has_loom_qkv_fused() &&
      aux.has_batch_rope && aux.b_rope_cos_f32[rope_idx] && aux.b_rope_sin_f32[rope_idx] &&
      Config::ROPE_DIM == 64 && HD == 512 && (H % 2 == 0);
  const bool is_case_c = (T > 1 && !skip_l20_comp_write && start_pos > 0);
  bool kv_ring_written = false;

  static const bool no_attn_opt_fb = env_flag_enabled("DSV41_NO_ATTN_OPT");
  const bool may_use_ced_clamp =
      (ced_tail_ > 0 && l >= 20 && start_pos > 0);
  const bool use_attn_opt_qrope =
      !no_attn_opt_fb && can_fused_rope &&
      T >= 16 && !skip_l20_comp_write && !may_use_ced_clamp && ops_.has_attn_opt() &&
      aux.has_batch_rope && aux.b_rope_cos_f32[rope_idx] && aux.b_rope_sin_f32[rope_idx] &&
      Config::ROPE_DIM == 64 && HD == 512 && (H % 64 == 0);
  if (can_fused_rope) {
    if (!q_rope_done && !use_attn_opt_qrope) {
      ops_.q_rope_inplace_loom(*ctx_, b_q_,
                               aux.b_rope_cos_f32[rope_idx], aux.b_rope_sin_f32[rope_idx],
                               T, H, HD, start_pos, /*inverse=*/false);
    }
    // CRITICAL Case C invariant: do NOT overwrite win_kv_pool_ before copy_window_hist reads it
    const bool write_ring_now = !is_case_c;
    ops_.kv_norm_rope_win_loom(*ctx_, b_kv_, lw.kv_norm,
                               aux.b_rope_cos_f32[rope_idx], aux.b_rope_sin_f32[rope_idx],
                               win_kv_pool_[static_cast<size_t>(l)], win_slot_off,
                               T, start_pos, Config::SLIDING_WINDOW,
                               write_ring_now, Config::RMS_EPS);
    kv_ring_written = write_ring_now;
  } else {
    if (!use_g) {
      ops_.rmsnorm(*ctx_, b_kv_, 0, b_kv_, 0, lw.kv_norm, T, HD, Config::RMS_EPS);
    }
    ops_.rope_inplace(*ctx_, b_q_, 0, b_cos_[rope_idx], T, H, HD, Config::ROPE_DIM,
                      start_pos, 1, /*inverse=*/false);
    ops_.rope_inplace(*ctx_, b_kv_, 0, b_cos_[rope_idx], T, 1, HD, Config::ROPE_DIM,
                      start_pos, 1, /*inverse=*/false);
  }
  const htr::HrxBuffer* attn_win_buf = &win_kv_pool_[static_cast<size_t>(l)];
  size_t attn_win_off = win_slot_off;
  bool attn_win_is_ring = true;
  int attn_win_base_pos = 0;
  bool attn_ced_clamp = false;
  if (T == 1) {
    if (!kv_ring_written) {
      ops_.write_window_kv(*ctx_, win_kv_pool_[static_cast<size_t>(l)], b_kv_, T, HD,
                           start_pos, Config::SLIDING_WINDOW, win_slot_off);
    }
  } else if (skip_l20_comp_write) {
    // Case A: CED tail replay (L20..L39, start_pos == tail_start) -> linear b_kv_ + §3.2.2 clamp.
    if (!kv_ring_written) {
      ops_.write_window_kv(*ctx_, win_kv_pool_[static_cast<size_t>(l)], b_kv_, T, HD,
                           start_pos, Config::SLIDING_WINDOW, win_slot_off);
    }
    attn_win_buf = &b_kv_;
    attn_win_off = 0;
    attn_win_is_ring = false;
    attn_win_base_pos = start_pos;
    attn_ced_clamp = (start_pos > 0);
  } else if (start_pos == 0) {
    // Case B: Chunk 0 -> linear b_kv_ (prevents 128-slot ring overwrite on T > 128).
    if (!kv_ring_written) {
      ops_.write_window_kv(*ctx_, win_kv_pool_[static_cast<size_t>(l)], b_kv_, T, HD,
                           0, Config::SLIDING_WINDOW, win_slot_off);
    }
    attn_win_buf = &b_kv_;
    attn_win_off = 0;
    attn_win_is_ring = false;
    attn_win_base_pos = 0;
  } else {
    // Case C: Chunks 1..N -> snapshot prior ring window + current b_kv_ into linear b_win_hist BEFORE write.
    const int hist_len = std::min(start_pos, Config::SLIDING_WINDOW - 1);
    const int win_base_pos = start_pos - hist_len;
    ops_.copy_window_hist(*ctx_, aux.b_win_hist, win_kv_pool_[static_cast<size_t>(l)], win_slot_off,
                          b_kv_, 0, hist_len, T, HD, win_base_pos, Config::SLIDING_WINDOW);
    ops_.write_window_kv(*ctx_, win_kv_pool_[static_cast<size_t>(l)], b_kv_, T, HD,
                         start_pos, Config::SLIDING_WINDOW, win_slot_off);
    attn_win_buf = &aux.b_win_hist;
    attn_win_off = 0;
    attn_win_is_ring = false;
    attn_win_base_pos = win_base_pos;
  }

  const htr::HrxBuffer* comp_kv_ptr = nullptr;
  const htr::HrxBuffer* comp_idx_ptr = nullptr;
  int comp_len_for_attn = 0;
  size_t comp_slot_off = 0;
  int n_comp_sel = 0;

  if (cr > 0) {
    const int kv_src = Config::kv_source_idx(l);
    const int end_pos = start_pos + T;
    const int comp_len = end_pos / cr;
    comp_len_for_attn = comp_len;
    comp_slot_off = static_cast<size_t>(slot) * comp_kv_slot_bytes(kv_src);
    const size_t idx_k_slot_off = static_cast<size_t>(slot) * idx_k_slot_bytes(kv_src);
    const size_t carry_slot_off = static_cast<size_t>(slot) * comp_carry_slot_bytes();
    comp_kv_ptr = &comp_kv_pool_[static_cast<size_t>(kv_src)];

    int lat_count = 0;
    const int lat_start_slot = start_pos / cr;

    if (lw.has_compressor && !(skip_l20_comp_write && l == 20)) {
      if (cr == 1) {
        ops_.bf16_linear(*ctx_, b_comp_lat_, 0, b_x_, 0, lw.comp_wkv, 0, T, HD, D, true);
        ops_.rmsnorm(*ctx_, b_comp_lat_, 0, b_comp_lat_, 0, lw.comp_norm, T, HD, Config::RMS_EPS);
        lat_count = T;
      } else {
        ops_.bf16_linear(*ctx_, b_comp_kv_f32_, 0, b_x_, 0, lw.comp_wkv, 0, T, HD, D, false);
        ops_.bf16_linear(*ctx_, b_comp_sc_f32_, 0, b_x_, 0, lw.comp_wgate, 0, T, HD, D, false);
        const int has_carry = (start_pos & 1);
        const int avail = has_carry + T;
        lat_count = avail / 2;
        if (lat_count > 0) {
          ops_.compressor_pool2_batch(*ctx_, b_comp_lat_, 0, b_comp_kv_f32_, b_comp_sc_f32_,
                                      comp_carry_kv_pool_[static_cast<size_t>(kv_src)],
                                      comp_carry_sc_pool_[static_cast<size_t>(kv_src)],
                                      lw.comp_norm, lat_count, has_carry, HD, Config::RMS_EPS,
                                      carry_slot_off);
        }
        // Snapshot trailing even positions (up to 64 tok rollback window) on-GPU.
        const int t_begin = std::max(0, T - 2 * kCarryRingSlots);
        const size_t vec_bytes = static_cast<size_t>(HD) * sizeof(float);
        if (ops_.has_snapshot_carry_ring() && t_begin < T) {
          ops_.snapshot_carry_ring(
              *ctx_,
              aux.carry_kv_ring[static_cast<size_t>(slot)][static_cast<size_t>(kv_src)],
              aux.carry_sc_ring[static_cast<size_t>(slot)][static_cast<size_t>(kv_src)],
              b_comp_kv_f32_, b_comp_sc_f32_,
              t_begin, T, start_pos, HD, kCarryRingSlots - 1);
          for (int t = t_begin; t < T; ++t) {
            const int p = start_pos + t;
            if ((p & 1) == 0) {
              const int rslot = (p >> 1) & (kCarryRingSlots - 1);
              aux.carry_ring_pos[static_cast<size_t>(slot)][static_cast<size_t>(rslot)] = p;
            }
          }
        } else {
          for (int t = t_begin; t < T; ++t) {
            const int p = start_pos + t;
            if ((p & 1) == 0) {
              const int rslot = (p >> 1) & (kCarryRingSlots - 1);
              ctx_->copy_d2d(b_comp_kv_f32_, static_cast<size_t>(t) * vec_bytes,
                             aux.carry_kv_ring[static_cast<size_t>(slot)][static_cast<size_t>(kv_src)],
                             static_cast<size_t>(rslot) * vec_bytes, vec_bytes);
              ctx_->copy_d2d(b_comp_sc_f32_, static_cast<size_t>(t) * vec_bytes,
                             aux.carry_sc_ring[static_cast<size_t>(slot)][static_cast<size_t>(kv_src)],
                             static_cast<size_t>(rslot) * vec_bytes, vec_bytes);
              aux.carry_ring_pos[static_cast<size_t>(slot)][static_cast<size_t>(rslot)] = p;
            }
          }
        }
        if ((avail & 1) == 1) {
          ctx_->copy_d2d(b_comp_kv_f32_, static_cast<size_t>(T - 1) * vec_bytes,
                         comp_carry_kv_pool_[static_cast<size_t>(kv_src)], carry_slot_off, vec_bytes);
          ctx_->copy_d2d(b_comp_sc_f32_, static_cast<size_t>(T - 1) * vec_bytes,
                         comp_carry_sc_pool_[static_cast<size_t>(kv_src)], carry_slot_off, vec_bytes);
        }
      }

      if (lat_count > 0) {
        ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src)],
                           comp_slot_off + static_cast<size_t>(lat_start_slot) * Config::COMP_KV_SLOT_BYTES,
                           b_comp_lat_, 0, b_cos_[1], lat_count, HD, lat_start_slot * cr, cr);
        if (lw.has_indexer_kv) {
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0,
                           lat_count, Config::INDEX_HEAD_DIM, HD, true);
          ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src)],
                                        idx_k_slot_off + static_cast<size_t>(lat_start_slot) * Config::IDX_K_SLOT_BYTES,
                                        b_idx_k_tmp_, 0, lw.idx_k_norm, b_cos_[1],
                                        lat_count, lat_start_slot * cr, cr, Config::RMS_EPS);
        }
      }
    }

    if (comp_len > 0) {
      if (comp_len <= Config::INDEX_TOPK) {
        n_comp_sel = comp_len;
        if (T == 1) {
          comp_idx_ptr = &aux.comp_iota;
        } else if (cr == 2 && aux.prefill_cids_cr2_ready) {
          comp_idx_ptr = &aux.b_prefill_cids_cr2;
        } else if (cr == 1 && aux.prefill_cids_cr1_ready) {
          comp_idx_ptr = &aux.b_prefill_cids_cr1;
        } else {
          comp_idx_ptr = &b_comp_idxs_;
          if (lw.has_indexer) {
            ctx_->sync();
            auto* cids = static_cast<int32_t*>(b_comp_idxs_.host_ptr());
            for (int t = 0; t < T; ++t) {
              int clen = std::min(comp_len, (start_pos + t + 1) / cr);
              int32_t* row = cids + static_cast<size_t>(t) * n_comp_sel;
              for (int j = 0; j < n_comp_sel; ++j) {
                row[j] = (j < clen) ? j : -1;
              }
            }
          }
        }
      } else {
        n_comp_sel = Config::INDEX_TOPK;
        comp_idx_ptr = &b_comp_idxs_;
        if (lw.has_indexer) {
          if (do_prof) pr.attn += prof_ms(*ctx_, pt0);
          const int kIdxStrip = std::max(1, idx_strip_);
          const bool cm_active =
              (comp_len > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
          const bool use_cm = cm_active && (l > Config::CANDIDATE_SOURCE_LAYER);
          const bool make_cm = cm_active && (l == Config::CANDIDATE_SOURCE_LAYER);
          const bool need_full_cm = cm_active && (T > kIdxStrip);
          const size_t cb_stride = static_cast<size_t>((max_comp_cap_ + 63) >> 6);
          if (need_full_cm && !aux.b_cand_mask_full) {
            aux.b_cand_mask_full = ctx_->alloc_buffer(
                std::max<size_t>(64, static_cast<size_t>(max_t_) * cb_stride), true, true);
          }
          const auto& cm_buf = (T == 1) ? aux.cand_mask[static_cast<size_t>(slot)] : b_cand_mask_;
          for (int t0 = 0; t0 < T; t0 += kIdxStrip) {
            const int ts = std::min(kIdxStrip, T - t0);
            const int sp_t = start_pos + t0;
            ops_.bf16_linear(*ctx_, b_idx_q_, 0,
                             b_qr_, static_cast<size_t>(t0) * QLR * sizeof(uint16_t),
                             lw.idx_wq_b_bf16, 0,
                             ts, Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, QLR, true);
            ops_.bf16_linear(*ctx_, b_idx_w_, 0,
                             b_x_, static_cast<size_t>(t0) * D * sizeof(uint16_t),
                             lw.idx_weights_proj, 0,
                             ts, Config::INDEX_N_HEADS, D, false);
            ops_.rope_inplace(*ctx_, b_idx_q_, 0, b_cos_[1],
                              ts, Config::INDEX_N_HEADS, Config::INDEX_HEAD_DIM, Config::ROPE_DIM,
                              sp_t, 1, /*inverse=*/false);
            if (use_cm && need_full_cm) {
              ctx_->copy_d2d(aux.b_cand_mask_full, static_cast<size_t>(t0) * cb_stride,
                             b_cand_mask_, 0, static_cast<size_t>(ts) * cb_stride);
            }
            static const bool no_bmw = []() {
              const char* e = std::getenv("DSV41_NO_BMW");
              return (e && *e && std::atoi(e) != 0);
            }();
            static const int bmw_min_len_env = []() {
              const char* e = std::getenv("DSV41_BMW_MIN_LEN");
              return (e && *e) ? std::atoi(e) : 16384;
            }();
            const int min_bmw_len = make_cm ? std::max(bmw_min_len_env, 32768) : bmw_min_len_env;
            if (!no_bmw && !use_cm && ops_.has_idx_bmw() && comp_len >= min_bmw_len &&
                static_cast<size_t>(slot) < aux.bmw_valid_slots.size() &&
                aux.b_bmw_ub && aux.b_bmw_seed && aux.b_bmw_surv) {
              const size_t bmw_slot_off =
                  static_cast<size_t>(slot) * aux.bmw_slot_stride_bytes[static_cast<size_t>(kv_src)];
              int& valid_s = aux.bmw_valid_slots[static_cast<size_t>(slot)][static_cast<size_t>(kv_src)];
              if (comp_len > valid_s) {
                const int blk0 = valid_s >> 6;
                const int blk1 = (comp_len - 1) >> 6;
                ops_.build_idx_bmw(*ctx_, aux.idx_bmw_pool[static_cast<size_t>(kv_src)], bmw_slot_off,
                                   idx_k_pool_[static_cast<size_t>(kv_src)], idx_k_slot_off,
                                   blk0, blk1 - blk0 + 1, comp_len);
                valid_s = comp_len;
              }
              const int n_blks = (comp_len + 63) >> 6;
              ops_.indexer_bmw_ub_wmma(*ctx_, aux.b_bmw_ub, b_idx_q_,
                                       aux.idx_bmw_pool[static_cast<size_t>(kv_src)], bmw_slot_off,
                                       b_idx_w_, ts, comp_len, n_blks, sp_t, cr);
              ops_.bmw_make_seed_mask(*ctx_, aux.b_bmw_seed, aux.b_bmw_ub,
                                      ts, n_blks, n_blks, sp_t, cr,
                                      make_cm ? 256 : 32, make_cm ? 16 : 8);
              ops_.indexer_scores(*ctx_, b_idx_scores_, b_idx_q_,
                                  idx_k_pool_[static_cast<size_t>(kv_src)], b_idx_w_,
                                  &aux.b_bmw_seed, ts, comp_len, sp_t, cr, idx_k_slot_off);
              ops_.bmw_make_surv_mask(*ctx_, aux.b_bmw_surv, aux.b_bmw_seed, b_idx_scores_, aux.b_bmw_ub,
                                      ts, comp_len, n_blks, n_blks, sp_t, cr,
                                      make_cm ? (Config::CANDIDATE_TOPK_BLOCKS - 1) : Config::INDEX_TOPK,
                                      make_cm ? 1 : 0);
              ops_.indexer_scores(*ctx_, b_idx_scores_, b_idx_q_,
                                  idx_k_pool_[static_cast<size_t>(kv_src)], b_idx_w_,
                                  &aux.b_bmw_surv, ts, comp_len, sp_t, cr + 16, idx_k_slot_off);
            } else {
              ops_.indexer_scores(*ctx_, b_idx_scores_, b_idx_q_,
                                  idx_k_pool_[static_cast<size_t>(kv_src)], b_idx_w_,
                                  use_cm ? &cm_buf : nullptr, ts, comp_len, sp_t, cr,
                                  idx_k_slot_off, /*unpack_k=*/(t0 == 0));
            }
            if (make_cm) {
              ops_.select_candidate_blocks(*ctx_, cm_buf, b_idx_scores_,
                                           ts, comp_len, sp_t, cr,
                                           Config::CANDIDATE_TOPK_BLOCKS,
                                           Config::CANDIDATE_BLOCK_SIZE);
              if (need_full_cm) {
                ctx_->copy_d2d(b_cand_mask_, 0,
                               aux.b_cand_mask_full, static_cast<size_t>(t0) * cb_stride,
                               static_cast<size_t>(ts) * cb_stride);
              }
            }
            ops_.indexer_topk_causal(*ctx_, b_comp_idxs_, b_idx_scores_,
                                     ts, comp_len, n_comp_sel, sp_t, cr,
                                     static_cast<size_t>(t0) * static_cast<size_t>(n_comp_sel) * sizeof(int32_t));
          }
          if (do_prof) pr.idx += prof_ms(*ctx_, pt0);
        }
      }
    }
  }

  static const bool no_fused_attn_woa = []() {
    const char* e = std::getenv("DSV41_NO_FUSED_ATTN_WOA");
    return (e && *e && std::atoi(e) != 0);
  }();
  // Empirical Step 1B: for !attn_ced_clamp at T>=512, mqa_wmma + single-pass woa8(tc=4096)
  // beats sparse_attn_woa8_i8_prefill_loom by -62.5 ms at 4K (-53.9 ms at 16K).
  // For attn_ced_clamp (ced_tail=256), sparse_attn_woa8_i8_prefill_loom WINS (-4.1 ms).
  const bool use_fused_attn_woa =
      !no_fused_attn_woa && !hook && !use_g &&
      (attn_ced_clamp || (fused_attn_woa_cr2_enabled() && comp_kv_ptr != nullptr && n_comp_sel > 0)) &&
      T >= 128 && T <= 8192 &&
      lw.wo_a_packed.valid() && lw.wo_a_packed.k4 == 16 &&
      aux.has_batch_rope && aux.b_rope_cos_f32[rope_idx] && aux.b_rope_sin_f32[rope_idx] &&
      ops_.has_loom_sparse_attn_woa8() &&
      htr_.use_iu8_dense() &&
      b_attn_o_.size() >= size_t(8) * static_cast<size_t>(T) * 4352u &&
      !ced_swa_clamp_disabled() &&
      (aux_q_ldy == H * HD) && (H % 32 == 0) && HD == 512;

  if (use_fused_attn_woa) {
    ops_.sparse_attn_woa8_i8_prefill_loom(
        *ctx_, b_attn_o_, 0, lw.wo_a_packed.su,
        aux.b_rope_cos_f32[rope_idx], aux.b_rope_sin_f32[rope_idx],
        htr_.iu8_ascale(), htr_.iu8_abias(),
        b_q_, 0,
        *attn_win_buf, Config::SLIDING_WINDOW, attn_win_is_ring, attn_win_base_pos,
        comp_kv_ptr, comp_idx_ptr, 0, n_comp_sel,
        lw.attn_sink, T, H, HD, start_pos, attn_scale,
        static_cast<int>(lw.wo_a_packed.group_su_bytes),
        attn_win_off, comp_slot_off);
    if (do_prof) pr.attn += prof_ms(*ctx_, pt0);
    htr_.woa_8group_packed_prequant(*ctx_, b_oa_, b_attn_o_, lw.wo_a_packed, T);
    if (do_prof) pr.woa += prof_ms(*ctx_, pt0);
  }
  static const bool no_fused_inv_rope_woa = env_flag_enabled("DSV41_NO_FUSED_INV_ROPE_WOA");
  const bool fuse_inv_rope_woa =
      !use_fused_attn_woa && !no_fused_inv_rope_woa && !hook && !use_g &&
      can_fused_rope && lw.wo_a_packed.valid() && lw.wo_a_packed.k4 == 16 &&
      htr_.has_woa8_inv_rope() && htr_.use_iu8_dense() && T >= 128 &&
      (lw.wo_a_packed.N_g & 511) == 0;
  static const bool no_ao_pad = env_flag_enabled("DSV41_NO_AO_PAD");
  const bool use_ao_pad =
      !no_ao_pad && !use_fused_attn_woa && use_attn_opt_qrope && !attn_ced_clamp &&
      fuse_inv_rope_woa && T >= 512 && H * HD == 32768 &&
      !env_flag_enabled("DSV41_USE_HIP_ATTN_OPT") &&
      (ops_.has_loom_mqa_v5_bk16() || ops_.has_loom_mqa_v4_dual()) &&
      b_attn_o_.size() >= static_cast<size_t>(T) * static_cast<size_t>(H * HD + 128) * 2u;
  const int attn_o_stride = use_ao_pad ? (H * HD + 128) : (H * HD);
  static const bool no_oa_pad = env_flag_enabled("DSV41_NO_OA_PAD");
  const bool use_oa_pad =
      !no_oa_pad && !use_fused_attn_woa && fuse_inv_rope_woa && T >= 512 &&
      lw.wo_b.N == Config::O_GROUPS * Config::O_LORA_RANK && lw.wo_b.N == 8192 &&
      htr_.use_iu8_dense() && (lw.wo_b.k4 == 16 || lw.wo_b.k4 == 20) &&
      b_oa_.size() >= static_cast<size_t>(T) * static_cast<size_t>(Config::O_GROUPS * Config::O_LORA_RANK + 128) * 2u;
  const int oa_stride = use_oa_pad ? (Config::O_GROUPS * Config::O_LORA_RANK + 128) : (Config::O_GROUPS * Config::O_LORA_RANK);
  if (!use_fused_attn_woa) {
    static const bool attn_opt_bk16 = env_flag_enabled("DSV41_ATTN_OPT_BK16");
    if (use_attn_opt_qrope && !attn_ced_clamp &&
        (attn_opt_bk16 ? ops_.has_attn_opt_bk16() : ops_.has_attn_opt())) {
      ops_.sparse_attn_mqa_wmma_v2(*ctx_, b_attn_o_, 0, b_q_, 0,
                                   *attn_win_buf, Config::SLIDING_WINDOW, attn_win_is_ring, attn_win_base_pos,
                                   comp_kv_ptr, comp_idx_ptr, 0, n_comp_sel,
                                   lw.attn_sink,
                                   &aux.b_rope_cos_f32[rope_idx], &aux.b_rope_sin_f32[rope_idx],
                                   T, H, HD, /*rope_dim=*/-Config::ROPE_DIM, start_pos, attn_scale,
                                   attn_o_stride, aux_q_ldy, attn_win_off, comp_slot_off, attn_opt_bk16, comp_len_for_attn);
    } else {
      dispatch_sparse_attn(ops_, *ctx_, b_attn_o_, b_q_,
                           *attn_win_buf, Config::SLIDING_WINDOW, attn_win_is_ring, attn_win_base_pos,
                           comp_kv_ptr, comp_idx_ptr, n_comp_sel,
                           lw.attn_sink, T, H, HD, start_pos, attn_scale,
                           attn_win_off, comp_slot_off, 0, attn_ced_clamp);
    }
    if (!fuse_inv_rope_woa) {
      if (can_fused_rope) {
        ops_.q_rope_inplace_loom(*ctx_, b_attn_o_,
                                 aux.b_rope_cos_f32[rope_idx], aux.b_rope_sin_f32[rope_idx],
                                 T, H, HD, start_pos, /*inverse=*/true);
      } else {
        ops_.rope_inplace(*ctx_, b_attn_o_, 0, b_cos_[rope_idx], T, H, HD, Config::ROPE_DIM,
                          start_pos, 1, /*inverse=*/true);
      }
    }
  }

  if (use_g) {
    aux.verify_graphs[static_cast<size_t>(T)].post_g[static_cast<size_t>(l)].launch(ctx_->stream());
  } else {
    if (!use_fused_attn_woa) {
      if (do_prof) pr.attn += prof_ms(*ctx_, pt0);
      if (fuse_inv_rope_woa) {
        htr_.woa_8group_packed_inv_rope(*ctx_, b_oa_, b_attn_o_, lw.wo_a_packed,
                                        b_htr_sx_, b_logits_,
                                        aux.b_rope_cos_f32[rope_idx], aux.b_rope_sin_f32[rope_idx],
                                        T, start_pos, attn_o_stride, oa_stride);
      } else {
        dispatch_woa8(htr_, *ctx_, b_oa_, b_attn_o_, lw, b_htr_sx_, b_logits_, T);
      }
      if (do_prof) pr.woa += prof_ms(*ctx_, pt0);
    }
    htr_.dense_linear(*ctx_, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_logits_, T, true,
                      use_fused_attn_woa ? 0 : oa_stride);
    emit_hook("attn_out", b_sub_, D, false);
    if (do_prof) pr.wob += prof_ms(*ctx_, pt0);

    const bool use_fused_mhc = fused_mhc_enabled(ops_);
  bool sh_w2_bf16 = false;
    if (use_fused_mhc && ops_.can_mhc_post_mixes_pre_chunked(T, D, lw.hc_ffn_fn)) {
      ops_.mhc_post_mixes_pre_rmsnorm_chunked(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                                              b_mhc_pmix_, b_mhc_pss_,
                                              b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                                              lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                              b_x_, lw.ffn_norm,
                                              T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                              /*sub_is_f32=*/false, nullptr, nullptr, 1.5f, &b_mhc_pre_next_);
    } else if (use_fused_mhc) {
      ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                             b_mhc_pmix_, b_mhc_pss_,
                             b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                             lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                             T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                             /*sub_is_f32=*/false);
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, T, D, Config::RMS_EPS);
    } else {
      ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, T, D);
      ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_ffn_fn, T, D);
      ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                               b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                               T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, T, D, Config::RMS_EPS);
    }
    if (do_prof) pr.mhc += prof_ms(*ctx_, pt0);

    static const int npu_sh_min_t = []() {
      const char* e = std::getenv("DSV41_NPU_SH_MIN_T");
      return (e && *e) ? std::atoi(e) : 512;
    }();
    const bool use_npu_sh = !hook && npu_sh_ && npu_sh_->can_run(l, T) &&
                            T >= npu_sh_min_t && htr_.use_iu8_moe_prefill() &&
                            lw.moe.w13.shared_layer_su;
    if (use_npu_sh) {
      npu_sh_->launch_async(l, b_x_, T);
      if (do_prof) pr.shared += prof_ms(*ctx_, pt0);
      ops_.bf16_linear(*ctx_, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, T, E, D, false);
      if (aux.vl_active && aux.vl_token_types && lw.gate_bias_vl) {
        int rt = 0;
        while (rt < T) {
          const bool img0 = (start_pos + rt < aux.vl_total_len && aux.vl_token_types[start_pos + rt] >= 0);
          int rt1 = rt + 1;
          while (rt1 < T && ((start_pos + rt1 < aux.vl_total_len && aux.vl_token_types[start_pos + rt1] >= 0) == img0)) ++rt1;
          ops_.router_topk_off(*ctx_,
                               b_topk_idx_, static_cast<size_t>(rt) * K * sizeof(int32_t),
                               b_topk_w_,   static_cast<size_t>(rt) * K * sizeof(float),
                               nullptr,
                               b_rlogits_,  static_cast<size_t>(rt) * E * sizeof(float),
                               img0 ? lw.gate_bias_vl : lw.gate_bias,
                               rt1 - rt, E, K, 0, /*route_scale=*/1.0f);
          rt = rt1;
        }
      } else {
        ops_.router_topk(*ctx_, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                         T, E, K, 0, /*route_scale=*/1.0f);
      }
      htr_.moe_routed_prefill(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                              b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                              T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
                              /*overwrite_y=*/true);
      if (do_prof) pr.moe += prof_ms(*ctx_, pt0);
      npu_sh_->wait_and_add(l, b_ffn_acc_, T);
      if (do_prof) pr.shared += prof_ms(*ctx_, pt0);
      aux.moe_skipped_comb_pending = false;
    } else {
      ops_.bf16_linear(*ctx_, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, T, E, D, false);
      if (aux.vl_active && aux.vl_token_types && lw.gate_bias_vl) {
        int rt = 0;
        while (rt < T) {
          const bool img0 = (start_pos + rt < aux.vl_total_len && aux.vl_token_types[start_pos + rt] >= 0);
          int rt1 = rt + 1;
          while (rt1 < T && ((start_pos + rt1 < aux.vl_total_len && aux.vl_token_types[start_pos + rt1] >= 0) == img0)) ++rt1;
          ops_.router_topk_off(*ctx_,
                               b_topk_idx_, static_cast<size_t>(rt) * K * sizeof(int32_t),
                               b_topk_w_,   static_cast<size_t>(rt) * K * sizeof(float),
                               nullptr,
                               b_rlogits_,  static_cast<size_t>(rt) * E * sizeof(float),
                               img0 ? lw.gate_bias_vl : lw.gate_bias,
                               rt1 - rt, E, K, 0, /*route_scale=*/1.0f);
          rt = rt1;
        }
      } else {
        ops_.router_topk(*ctx_, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                         T, E, K, 0, /*route_scale=*/1.0f);
      }

      static const bool no_fused_sh = env_flag_enabled("DSV41_NO_FUSED_SH");
      const bool use_fused_sh = !no_fused_sh && !hook && T >= 128 && INTER <= 3072 &&
                                htr_.use_iu8_dense() && htr_.has_dense_swiglu_i8() &&
                                (lw.sh_w2.k4 == 16 || lw.sh_w2.k4 == 20) &&
                                b_htr_sx_.size() >= static_cast<size_t>(T) * static_cast<size_t>(INTER);
      static const bool no_multi_su_ffn = env_flag_enabled("DSV41_NO_MULTI_SU");
      const int dedup_max_t = htr_.has_moe_dedup() ? (htr_.has_fused_wmma() ? 31 : 48) : 8;
      const bool use_msu3_ffn = !no_multi_su_ffn && use_fused_sh && T > dedup_max_t && T <= 16384 &&
                                D == 5120 && htr_.has_multi_su() && htr_.use_iu8_moe_prefill() &&
                                lw.moe.w13.shared_layer_su &&
                                (lw.sh_w1.k4 == 16 || lw.sh_w1.k4 == 20) &&
                                (lw.sh_w3.k4 == 16 || lw.sh_w3.k4 == 20) &&
                                b_htr_sx_.size() >= 2u * static_cast<size_t>(T) * static_cast<size_t>(D) &&
                                b_moe_xrot_.size() >= static_cast<size_t>(T) * static_cast<size_t>(D);
      const bool fuse_next_attn_pre =
          use_fused_mhc && !hook && (l + 1 < weights_.loaded_layers()) && (Config::engram_idx(l + 1) < 0);
      static const bool no_mhc_comb6 = []() {
        if (env_flag_enabled("DSV41_NO_MHC_COMB6")) return true;
        const char* e = std::getenv("DSV41_USE_MHC_COMB6");
        if (e && *e) return std::atoi(e) == 0;
        return false;
      }();
      const bool want_mhc_comb6 =
          !no_mhc_comb6 && fuse_next_attn_pre && ops_.has_mhc_post_comb6() && T > dedup_max_t &&
          htr_.moe_prefill_can_skip_combine(lw.moe, b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_, T, K) &&
          ops_.can_mhc_post_mixes_pre_chunked(T, D, weights_.layer(l + 1).hc_attn_fn);
      static const bool no_sh_w2_bf16 = env_flag_enabled("DSV41_NO_COMB6_BF16");
      // Keep FP32 sh_w2 accumulation for short sequences (T < 128) so serial and mixed-length
      // batched prefills match bit-for-bit; full comb6_bf16 stays active for all T >= 128.
      sh_w2_bf16 = want_mhc_comb6 && !no_sh_w2_bf16 && ops_.has_mhc_post_comb6_bf16() && (T >= 128);
      if (use_msu3_ffn) {
        const size_t x_stride = static_cast<size_t>(T) * static_cast<size_t>(D);
        htr_.rht128_multi_su_3_i8(*ctx_, b_x_, 0,
                                  lw.sh_w1.su, b_htr_sx_, 0,
                                  lw.sh_w3.su, b_htr_sx_, x_stride,
                                  lw.moe.w13.su, b_moe_xrot_, 0,
                                  T, D);
        htr_.dense_linear_prequant_slot(*ctx_, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1, T, /*out_bf16=*/true, 0);
        htr_.dense_linear_prequant_slot(*ctx_, b_sh_up_, 0, b_htr_sx_, x_stride, lw.sh_w3, T, /*out_bf16=*/true, 1);
        htr_.dense_swiglu_rht128_i8(*ctx_, b_htr_sx_, b_sh_gate_, b_sh_up_, lw.sh_w2.su,
                                    T, INTER, Config::SWIGLU_LIMIT);
        htr_.dense_linear_prequant(*ctx_, b_ffn_acc_, 0, b_htr_sx_, lw.sh_w2, T, /*out_bf16=*/sh_w2_bf16);
      } else if (use_fused_sh) {
        htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, T, /*out_bf16=*/true);
        htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, T, /*out_bf16=*/true);
        htr_.dense_swiglu_rht128_i8(*ctx_, b_htr_sx_, b_sh_gate_, b_sh_up_, lw.sh_w2.su,
                                    T, INTER, Config::SWIGLU_LIMIT);
        htr_.dense_linear_prequant(*ctx_, b_ffn_acc_, 0, b_htr_sx_, lw.sh_w2, T, /*out_bf16=*/sh_w2_bf16);
      } else {
        htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, T, false);
        htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, T, false);
        ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, T, INTER, Config::SWIGLU_LIMIT);
        htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, T, sh_w2_bf16);
      }

      if (do_prof) pr.shared += prof_ms(*ctx_, pt0);
      bool moe_skipped_comb = false;
      if (T <= dedup_max_t) {
        htr_.moe_routed_decode(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                               b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                               T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR);
      } else {
        moe_skipped_comb = htr_.moe_routed_prefill(
            *ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
            b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
            T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
            /*overwrite_y=*/false, /*skip_combine=*/want_mhc_comb6,
            /*x_rot_ab_slot=*/use_msu3_ffn ? 2 : -1);
      }
      if (sh_w2_bf16 && !moe_skipped_comb) {
        throw std::runtime_error("prefill: shared expert wrote BF16 but the MoE step added FP32");
      }
      aux.moe_skipped_comb_pending = moe_skipped_comb;
    }

    const bool fuse_next_attn =
        use_fused_mhc && !hook && (l + 1 < weights_.loaded_layers()) && (Config::engram_idx(l + 1) < 0);
    if (fuse_next_attn) {
      if (do_prof) pr.moe += prof_ms(*ctx_, pt0);
      const auto& nlw = weights_.layer(l + 1);
      const bool use_comb6 = aux.moe_skipped_comb_pending;
      aux.moe_skipped_comb_pending = false;
      if (ops_.can_mhc_post_mixes_pre_chunked(T, D, nlw.hc_attn_fn)) {
        ops_.mhc_post_mixes_pre_rmsnorm_chunked(*ctx_, b_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                                                b_mhc_pmix_, b_mhc_pss_,
                                                b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_,
                                                nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                                                b_x_, nlw.attn_norm,
                                                T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                                /*sub_is_f32=*/!(use_comb6 && sh_w2_bf16),
                                                use_comb6 ? &b_moe_out_ : nullptr,
                                                use_comb6 ? &b_topk_w_ : nullptr,
                                                Config::ROUTED_SCALING_FACTOR,
                                                &b_mhc_pre_);
      } else {
        ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                               b_mhc_pmix_, b_mhc_pss_,
                               b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_,
                               nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                               T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                               /*sub_is_f32=*/true);
      }
    } else if (hook || !ops_.has_mhc_post_f32()) {
      ops_.f32_to_bf16(*ctx_, b_sub_, b_ffn_acc_, static_cast<size_t>(T) * D);
      emit_hook("moe_out", b_sub_, D, false);
      if (do_prof) pr.moe += prof_ms(*ctx_, pt0);

      ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, T, D);
    } else {
      if (do_prof) pr.moe += prof_ms(*ctx_, pt0);
      ops_.mhc_post_f32(*ctx_, b_h_, b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_, T, D);
    }
    emit_hook("res_out", b_h_, Config::HC_DIM, false);
    if (do_prof) pr.mhc += prof_ms(*ctx_, pt0);
  }
}

void Dsv41Engine::forward_layer_range_slot(int slot, int l0, int l1, int T, int start_pos,
                                           bool use_engram_l0, const StageDumpHook& hook,
                                           bool skip_l20_comp_write) {
  for (int l = l0; l < l1; ++l) {
    forward_layer_slot(slot, l, T, start_pos, use_engram_l0, hook, skip_l20_comp_write);
  }
}

void Dsv41Engine::forward_chunk_slot(int slot, const int32_t* tokens, int T, int start_pos,
                                     bool compute_logits, bool all_logits, float* out_logits,
                                     const StageDumpHook& hook) {
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine: slot out of range");
  }
  if (start_pos + T > opts_.max_seq_len) {
    throw std::runtime_error("Dsv41Engine: sequence length exceeds max_seq_len");
  }
  if (T <= 0) return;
  constexpr int D = Config::HIDDEN_SIZE;
  auto& st = slots_[static_cast<size_t>(slot)];
  auto& aux = get_aux(this);

  // Gather embed.weight BEFORE launching Engram io_uring flood to avoid QD=1 NVMe stalls.
  if (hook) {
    weights_.embed().gather_bf16(tokens, T, static_cast<uint16_t*>(b_x_.host_ptr()));
    const auto* emb = static_cast<const uint16_t*>(b_x_.host_ptr());
    auto* h_dst = static_cast<uint16_t*>(b_h_.host_ptr());
    for (int t = 0; t < T; ++t) {
      const uint16_t* row = emb + static_cast<size_t>(t) * D;
      for (int m = 0; m < Config::HC_MULT; ++m) {
        std::memcpy(h_dst + (static_cast<size_t>(t) * Config::HC_MULT + m) * D,
                    row, static_cast<size_t>(D) * sizeof(uint16_t));
      }
    }
    hook(-1, "embed", b_x_.host_ptr(), T, D, false);
  } else {
    ctx_->sync();
    weights_.embed().gather_hc_bf16(tokens, T, Config::HC_MULT, static_cast<uint16_t*>(b_h_.host_ptr()));
    if (aux.vl_active && aux.vl_row_ptrs) {
      auto* h_dst = static_cast<uint16_t*>(b_h_.host_ptr());
      for (int t = 0; t < T; ++t) {
        const int p = start_pos + t;
        if (p >= 0 && p < aux.vl_total_len && aux.vl_row_ptrs[p] != nullptr) {
          const uint16_t* row = aux.vl_row_ptrs[p];
          for (int m = 0; m < Config::HC_MULT; ++m) {
            std::memcpy(h_dst + (static_cast<size_t>(t) * Config::HC_MULT + m) * D,
                        row, static_cast<size_t>(D) * sizeof(uint16_t));
          }
        }
      }
    }
  }

  if (engram_.ready()) {
    std::vector<std::array<int64_t, 4>> tails;
    tails.reserve(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
      const int p = start_pos + t;
      const bool is_img = (aux.vl_active && aux.vl_token_types &&
                           p >= 0 && p < aux.vl_total_len && aux.vl_token_types[p] >= 0);
      st.engram_hist.push_back(is_img ? -1LL : engram_.compress_token(tokens[t]));
      tails.push_back(make_tail4(st.engram_hist));
    }
    engram_.start_read_batch_tails_async(tails.data(), T);
  } else {
    push_slot_engram_hist(slot, tokens, T);
  }

  aux.prefill_cids_cr2_ready = false;
  aux.prefill_cids_cr1_ready = false;
  if (T > 1 && T <= max_t_) {
    auto fill_chunk_cids = [&](const htr::HrxBuffer& buf, int cr, bool& ready_flag) {
      const int comp_len = (start_pos + T) / cr;
      if (!buf.host_ptr() || comp_len <= 0 || comp_len > Config::INDEX_TOPK) return;
      auto* cids = static_cast<int32_t*>(buf.host_ptr());
      for (int t = 0; t < T; ++t) {
        const int clen = std::min(comp_len, (start_pos + t + 1) / cr);
        int32_t* row = cids + static_cast<size_t>(t) * comp_len;
        for (int j = 0; j < comp_len; ++j) {
          row[j] = (j < clen) ? j : -1;
        }
      }
      ready_flag = true;
    };
    fill_chunk_cids(aux.b_prefill_cids_cr2, 2, aux.prefill_cids_cr2_ready);
    fill_chunk_cids(aux.b_prefill_cids_cr1, 1, aux.prefill_cids_cr1_ready);
  }

  const int n_layers = weights_.loaded_layers();
  const bool graph_t1 = (T == 1);
  const bool graph_tv = (T >= 2 && T <= kMaxVerifyGraphT && all_logits && htr_.has_moe_dedup());
  const bool use_graph_3seg = (opts_.use_graph && !hook && !aux.vl_active && slot >= 0 &&
                               compute_logits && weights_.head().valid() &&
                               !LayerProf::get().enabled &&
                               (graph_t1 || graph_tv));
  if (use_graph_3seg) {
    aux.pending_graph_t = T;
    ensure_graphs_slot0();

    // Segment 0: L00 (overlaps with Engram L1 async I/O)
    const int s1 = std::min(1, n_layers);
    forward_layer_range_slot(slot, 0, s1, T, start_pos, true, hook);

    if (engram_.ready() && n_layers > 1 && weights_.layer(1).has_engram) {
      ctx_->flush(); // Submit prior GPU layers before blocking on Engram SSD I/O
      const auto& rows0 = engram_.wait_and_get(0);
      if (!engram_.last_used_direct(0)) {
        std::memcpy(b_eng_in_.host_ptr(), rows0.data(), rows0.size() * sizeof(uint16_t));
      }
    }

    // Segment 1: L01..L13 (overlaps with Engram L14 async I/O)
    const int s2 = std::min(14, n_layers);
    forward_layer_range_slot(slot, s1, s2, T, start_pos, true, hook);

    if (engram_.ready() && n_layers > 14 && weights_.layer(14).has_engram) {
      ctx_->flush(); // Submit prior GPU layers before blocking on Engram SSD I/O
      const auto& rows1 = engram_.wait_and_get(1);
      if (!engram_.last_used_direct(1)) {
        std::memcpy(aux.b_eng_in_l14.host_ptr(), rows1.data(), rows1.size() * sizeof(uint16_t));
      }
    }

    // Segment 2: L14..L39 + final head + argmax
    forward_layer_range_slot(slot, s2, n_layers, T, start_pos, true, hook);

    if (dspark_ready() && !aux.defer_dspark_seed && n_layers > Config::DSPARK_TARGET_LAYERS[2]) {
      dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(),
                            slot, T, start_pos, b_cos_[0], 0);
    }

    ctx_->sync();
    const int n_out = all_logits ? T : 1;
    if (out_logits) {
      std::memcpy(out_logits, b_logits_.host_ptr(),
                  static_cast<size_t>(n_out) * Config::VOCAB_SIZE * sizeof(float));
    }
    st.cur_pos = start_pos + T;
    return;
  }

  forward_layer_range_slot(slot, 0, n_layers, T, start_pos, false, hook);

  if (dspark_ready() && !aux.defer_dspark_seed && n_layers > Config::DSPARK_TARGET_LAYERS[2]) {
    dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(),
                          slot, T, start_pos, b_cos_[0], 0);
  }

  if (compute_logits) {
    if (!weights_.head().valid()) {
      throw std::runtime_error("Dsv41Engine: LM head not loaded");
    }
    const int n_out = all_logits ? T : 1;
    if (!all_logits && T > 1) {
      const size_t row_bytes = static_cast<size_t>(Config::HC_DIM) * sizeof(uint16_t);
      const size_t pre_bytes = static_cast<size_t>(Config::HC_MULT) * sizeof(float);
      ctx_->copy_d2d(b_h_, static_cast<size_t>(T - 1) * row_bytes, b_h_, 0, row_bytes);
      ctx_->copy_d2d(b_mhc_pre_, static_cast<size_t>(T - 1) * pre_bytes, b_mhc_pre_, 0, pre_bytes);
    }
    ops_.mhc_pre_rmsnorm(*ctx_, b_final_x_, b_h_, b_mhc_pre_, weights_.final_norm(), n_out, D, Config::RMS_EPS);
    std::chrono::steady_clock::time_point ht0; if (LayerProf::get().enabled) { ctx_->sync(); ht0 = std::chrono::steady_clock::now(); }
    htr_.dense_linear(*ctx_, b_logits_, 0, b_final_x_, 0, weights_.head(),
                      b_htr_sx_, b_logits_, n_out, /*out_bf16=*/false);
    if (LayerProf::get().enabled) { LayerProf::get().head += prof_ms(*ctx_, ht0); }
    ops_.argmax_f32(*ctx_, b_argmax_, b_logits_, Config::VOCAB_SIZE);
    ctx_->sync();
    if (out_logits) {
      std::memcpy(out_logits, b_logits_.host_ptr(),
                  static_cast<size_t>(n_out) * Config::VOCAB_SIZE * sizeof(float));
    }
    if (hook) {
      hook(n_layers, "logits", b_logits_.host_ptr(), n_out, Config::VOCAB_SIZE, true);
    }
  } else {
    ctx_->sync();
  }
  if (LayerProf::get().enabled && !hook) LayerProf::get().dump("slot");

  // Release transient long-prefill candidate mask immediately once GPU has synced (-32 MiB idle GTT).
  {
    auto& aux_rel = get_aux(this);
    if (aux_rel.b_cand_mask_full) aux_rel.b_cand_mask_full.reset();
  }

  st.cur_pos = start_pos + T;
}

void Dsv41Engine::forward(const int32_t* tokens, int T, int start_pos,
                          bool compute_logits, float* out_logits,
                          const StageDumpHook& hook) {
  int done = 0;
  while (done < T) {
    int chunk = std::min(max_t_, T - done);
    bool is_last = (done + chunk == T);
    forward_chunk_slot(0, tokens + done, chunk, start_pos + done,
                       compute_logits && is_last, false,
                       is_last ? out_logits : nullptr, hook);
    done += chunk;
  }
}

void Dsv41Engine::prefill(const std::vector<int32_t>& prompt_tokens,
                          float* out_logits, const StageDumpHook& hook) {
  reset_slot(0);
  if (prompt_tokens.empty()) return;
  forward(prompt_tokens.data(), static_cast<int>(prompt_tokens.size()), 0,
          true, out_logits, hook);
}

void Dsv41Engine::export_kv_page(int slot, int block_idx, KvPage128* dst) const {
  if (!dst) throw std::runtime_error("Dsv41Engine::export_kv_page: null dst");
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::export_kv_page: slot out of range");
  }
  if (block_idx < 0 || (block_idx + 1) * static_cast<int>(kPrefixBlockSize) > max_comp_cap_) {
    throw std::runtime_error("Dsv41Engine::export_kv_page: block_idx out of range");
  }
  for (int k = 0; k < 3; ++k) {
    const size_t c_off = static_cast<size_t>(slot) * comp_kv_slot_bytes(k) +
                         static_cast<size_t>(block_idx) * kCr2SlotsPerPage * kCompKvSlotBytes;
    const size_t i_off = static_cast<size_t>(slot) * idx_k_slot_bytes(k) +
                         static_cast<size_t>(block_idx) * kCr2SlotsPerPage * kIdxKSlotBytes;
    std::memcpy(dst->comp_kv_cr2[k],
                static_cast<const uint8_t*>(comp_kv_pool_[static_cast<size_t>(k)].host_ptr()) + c_off,
                kCr2SlotsPerPage * kCompKvSlotBytes);
    std::memcpy(dst->idx_k_cr2[k],
                static_cast<const uint8_t*>(idx_k_pool_[static_cast<size_t>(k)].host_ptr()) + i_off,
                kCr2SlotsPerPage * kIdxKSlotBytes);
  }
  {
    const size_t c_off = static_cast<size_t>(slot) * comp_kv_slot_bytes(3) +
                         static_cast<size_t>(block_idx) * kCr1SlotsPerPage * kCompKvSlotBytes;
    const size_t i_off = static_cast<size_t>(slot) * idx_k_slot_bytes(3) +
                         static_cast<size_t>(block_idx) * kCr1SlotsPerPage * kIdxKSlotBytes;
    std::memcpy(dst->comp_kv_cr1,
                static_cast<const uint8_t*>(comp_kv_pool_[3].host_ptr()) + c_off,
                kCr1SlotsPerPage * kCompKvSlotBytes);
    std::memcpy(dst->idx_k_cr1,
                static_cast<const uint8_t*>(idx_k_pool_[3].host_ptr()) + i_off,
                kCr1SlotsPerPage * kIdxKSlotBytes);
  }
  std::memset(dst->bmw_v2_cr2, 0, sizeof(dst->bmw_v2_cr2));
  std::memset(dst->bmw_v2_cr1, 0, sizeof(dst->bmw_v2_cr1));
}

void Dsv41Engine::import_kv_pages(int slot, const std::vector<const KvPage128*>& pages,
                                  const int32_t* prefix_tokens, int prefix_len,
                                  const WinKvSnapshot* win_snap) {
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::import_kv_pages: slot out of range");
  }
  if (prefix_len < 0 || (prefix_len % static_cast<int>(kPrefixBlockSize)) != 0 ||
      static_cast<size_t>(prefix_len / static_cast<int>(kPrefixBlockSize)) != pages.size() ||
      prefix_len > opts_.max_seq_len) {
    throw std::runtime_error("Dsv41Engine::import_kv_pages: invalid prefix_len/pages");
  }
  reset_slot(slot);
  for (size_t b = 0; b < pages.size(); ++b) {
    const KvPage128* pg = pages[b];
    if (!pg) throw std::runtime_error("Dsv41Engine::import_kv_pages: null page");
    for (int k = 0; k < 3; ++k) {
      const size_t c_off = static_cast<size_t>(slot) * comp_kv_slot_bytes(k) +
                           b * kCr2SlotsPerPage * kCompKvSlotBytes;
      const size_t i_off = static_cast<size_t>(slot) * idx_k_slot_bytes(k) +
                           b * kCr2SlotsPerPage * kIdxKSlotBytes;
      std::memcpy(static_cast<uint8_t*>(comp_kv_pool_[static_cast<size_t>(k)].host_ptr()) + c_off,
                  pg->comp_kv_cr2[k], kCr2SlotsPerPage * kCompKvSlotBytes);
      std::memcpy(static_cast<uint8_t*>(idx_k_pool_[static_cast<size_t>(k)].host_ptr()) + i_off,
                  pg->idx_k_cr2[k], kCr2SlotsPerPage * kIdxKSlotBytes);
    }
    {
      const size_t c_off = static_cast<size_t>(slot) * comp_kv_slot_bytes(3) +
                           b * kCr1SlotsPerPage * kCompKvSlotBytes;
      const size_t i_off = static_cast<size_t>(slot) * idx_k_slot_bytes(3) +
                           b * kCr1SlotsPerPage * kIdxKSlotBytes;
      std::memcpy(static_cast<uint8_t*>(comp_kv_pool_[3].host_ptr()) + c_off,
                  pg->comp_kv_cr1, kCr1SlotsPerPage * kCompKvSlotBytes);
      std::memcpy(static_cast<uint8_t*>(idx_k_pool_[3].host_ptr()) + i_off,
                  pg->idx_k_cr1, kCr1SlotsPerPage * kIdxKSlotBytes);
    }
  }
  if (win_snap && win_snap->num_layers > 0) {
    const size_t wbytes = win_kv_slot_bytes();
    const size_t woff = static_cast<size_t>(slot) * wbytes;
    const int nl = std::min(win_snap->num_layers, Config::NUM_LAYERS);
    if (win_snap->data.size() >= static_cast<size_t>(nl) * wbytes) {
      for (int l = 0; l < nl; ++l) {
        std::memcpy(static_cast<uint8_t*>(win_kv_pool_[static_cast<size_t>(l)].host_ptr()) + woff,
                    win_snap->data.data() + static_cast<size_t>(l) * wbytes, wbytes);
      }
    }
    if (nl >= Config::NUM_LAYERS && dspark_ready() &&
        win_snap->dspark_layers == dspark_->active_layers() && !win_snap->dspark_data.empty()) {
      if (ctx_) ctx_->sync();
      dspark_->restore_win_kv(slot, prefix_len, win_snap->dspark_layers, win_snap->dspark_data);
    }
  }
  if (prefix_tokens && prefix_len > 0) {
    push_slot_engram_hist(slot, prefix_tokens, prefix_len);
  }
  slots_[static_cast<size_t>(slot)].cur_pos = prefix_len;
}

void Dsv41Engine::capture_win_kv(int slot, int num_layers, WinKvSnapshot& dst) const {
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::capture_win_kv: slot out of range");
  }
  if (ctx_) ctx_->sync();
  const int nl = std::max(0, std::min(num_layers, Config::NUM_LAYERS));
  const size_t wbytes = win_kv_slot_bytes();
  const size_t woff = static_cast<size_t>(slot) * wbytes;
  dst.num_layers = nl;
  dst.data.resize(static_cast<size_t>(nl) * wbytes);
  for (int l = 0; l < nl; ++l) {
    std::memcpy(dst.data.data() + static_cast<size_t>(l) * wbytes,
                static_cast<const uint8_t*>(win_kv_pool_[static_cast<size_t>(l)].host_ptr()) + woff,
                wbytes);
  }
  dst.dspark_layers = 0;
  dst.dspark_data.clear();
  if (nl >= Config::NUM_LAYERS && dspark_ready() &&
      dspark_->slot_pos(slot) == slots_[static_cast<size_t>(slot)].cur_pos) {
    dspark_->capture_win_kv(slot, dst.dspark_layers, dst.dspark_data);
  }
}

void Dsv41Engine::prefill_slot(int slot, const int32_t* tokens, int T, float* out_logits,
                               std::atomic<bool>* cancelled) {
  prefill_slot_from_prefix(slot, tokens, T, /*prefix_len=*/0, /*has_full_win40=*/false,
                           out_logits, cancelled, -1, nullptr, nullptr);
}

void Dsv41Engine::prefill_slot_from_prefix(int slot, const int32_t* tokens, int T,
                                           int prefix_len, bool has_full_win40,
                                           float* out_logits,
                                           std::atomic<bool>* cancelled,
                                           int enc_checkpoint_pos,
                                           WinKvSnapshot* out_enc_win20,
                                           WinKvSnapshot* out_end_win) {
  if (prefix_len <= 0) {
    reset_slot(slot);
    prefix_len = 0;
  }
  if (!tokens || T <= 0) return;
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::prefill_slot: slot out of range");
  }
  if (T > opts_.max_seq_len) {
    throw std::runtime_error("Dsv41Engine::prefill_slot: sequence length exceeds max_seq_len");
  }
  if (prefix_len >= T || (prefix_len % static_cast<int>(kPrefixBlockSize)) != 0) {
    throw std::runtime_error("Dsv41Engine::prefill_slot_from_prefix: invalid prefix_len");
  }

  auto& aux = get_aux(this);
  struct ClearHintGuard {
    EngineAux& a;
    ~ClearHintGuard() { a.next_engram_tails = nullptr; a.next_engram_n = 0; }
  } clear_hint{aux};

  const int rem_total = T - prefix_len;
  const int comp_base = std::max(0, prefix_len - 3);
  // Precompute compressed token IDs when Engram is ready so chunk N+1 can be warmed
  // during chunk N's post-L14 GPU execution.
  std::vector<int64_t> comp_ids;
  std::vector<std::array<int64_t, 4>> tails_cur, tails_next;
  auto build_tails = [&](int start, int len, std::vector<std::array<int64_t, 4>>& dst) {
    dst.resize(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) {
      const int p = start + i;
      std::array<int64_t, 4> t4{-1, -1, -1, -1};
      for (int k = 0; k < 4 && p >= k; ++k) {
        t4[static_cast<size_t>(k)] = comp_ids[static_cast<size_t>(p - k - comp_base)];
      }
      dst[static_cast<size_t>(i)] = t4;
    }
  };
  if (engram_.ready() && rem_total > max_t_) {
    comp_ids.resize(static_cast<size_t>(T - comp_base));
    for (int i = comp_base; i < T; ++i) {
      comp_ids[static_cast<size_t>(i - comp_base)] = engram_.compress_token(tokens[i]);
    }
  }

  const int n_layers = weights_.loaded_layers();
  // DeepInfer #6: YOCO-native DSpark requires tail >= SLIDING_WINDOW (128) so draft SWA ring stays full.
  const int eff_ced_tail = dspark_ready() ? std::max(ced_tail_, Config::SLIDING_WINDOW) : ced_tail_;
  const bool use_full_40l_fast = (prefix_len > 0 && has_full_win40 && rem_total <= eff_ced_tail);
  const bool use_ced = (!use_full_40l_fast && ced_tail_ > 0 && rem_total >= eff_ced_tail &&
                        T > eff_ced_tail && n_layers == Config::NUM_LAYERS);
  if (!use_ced) {
    int done = prefix_len;
    while (done < T) {
      const int chunk = std::min(max_t_, T - done);
      const bool is_last = (done + chunk == T);
      if (!comp_ids.empty() && !is_last) {
        const int next_pos = done + chunk;
        const int next_tc = std::min(max_t_, T - next_pos);
        build_tails(next_pos, next_tc, tails_next);
        aux.next_engram_tails = tails_next.data();
        aux.next_engram_n = next_tc;
      } else {
        aux.next_engram_tails = nullptr;
        aux.next_engram_n = 0;
      }
      forward_chunk_slot(slot, tokens + done, chunk, done,
                         is_last && weights_.head().valid(), false,
                         is_last ? out_logits : nullptr, {});
      aux.next_engram_tails = nullptr;
      aux.next_engram_n = 0;
      done += chunk;
    }
    if (out_end_win && (T % static_cast<int>(kPrefixBlockSize)) == 0 &&
        !(cancelled && cancelled->load(std::memory_order_relaxed))) {
      capture_win_kv(slot, n_layers, *out_end_win);
    }
    return;
  }

  // ---- CED (Chunked Encoder-Decoder) L20..L39 Decoder-Tail Replay ----
  // 1. Encoder pass over tokens [prefix_len..T-1]: run L00..L19 + L20 compressor ONLY
  //    (bit-exact comp_kv_pool_[3] & idx_k_pool_[3] for ALL tokens), stash final
  //    ced_tail_ rows of L19 output into b_ced_stash_h_ (10 MiB).
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;
  constexpr size_t kRowBytes = static_cast<size_t>(Config::HC_DIM) * sizeof(uint16_t);
  auto& st = slots_[static_cast<size_t>(slot)];
  const auto& lw20 = weights_.layer(20);
  const int kv_src20 = Config::kv_source_idx(20); // 3
  const size_t comp_slot_off20 = static_cast<size_t>(slot) * comp_kv_slot_bytes(kv_src20);
  const size_t idx_k_slot_off20 = static_cast<size_t>(slot) * idx_k_slot_bytes(kv_src20);

  if (engram_.ready() && comp_ids.empty()) {
    comp_ids.resize(static_cast<size_t>(T - comp_base));
    for (int i = comp_base; i < T; ++i) {
      comp_ids[static_cast<size_t>(i - comp_base)] = engram_.compress_token(tokens[i]);
    }
  }
  static const int ramp0_t = []() {
    const char* e = std::getenv("DSV41_ENGRAM_RAMP0");
    if (e && *e) return std::atoi(e);
    return 2048;
  }();
  auto chunk_len_at = [&](int p0) -> int {
    int rem = T - p0;
    int c = (p0 == prefix_len && engram_.ready() && ramp0_t > 0 && ramp0_t < max_t_ && rem_total > max_t_)
                ? std::min(ramp0_t, rem)
                : std::min(max_t_, rem);
    if (out_enc_win20 && enc_checkpoint_pos > p0 && enc_checkpoint_pos < p0 + c) {
      c = enc_checkpoint_pos - p0;
    }
    return c;
  };
  if (!comp_ids.empty()) {
    build_tails(prefix_len, chunk_len_at(prefix_len), tails_cur);
  }

  ced_stash_len_ = 0;
  for (int pos0 = prefix_len; pos0 < T; ) {
    if (cancelled && cancelled->load(std::memory_order_relaxed)) {
      if (engram_.ready()) engram_.set_direct_outputs(nullptr, 0, nullptr, 0);
      ctx_->sync();
      st.cur_pos = pos0;
      return;
    }
    const int tc = chunk_len_at(pos0);
    const bool has_next_enc = (pos0 + tc < T);

    const bool do_gap_prof = LayerProf::get().enabled;
    auto gt0 = std::chrono::steady_clock::now();
    // Ensure prior chunk's GPU reads/writes (b_h_, b_prefill_cids_cr2) are complete before CPU overwrite.
    ctx_->sync();
    auto gt1 = std::chrono::steady_clock::now();
    double gap_emb_ms = 0.0, gap_eng_ms = 0.0;
    auto gt3 = gt1;
    auto ms_gap = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (weights_.embed().is_resident()) {
      // Embed is pure host RAM (~5 ms memcpy): launch Engram SSD I/O FIRST to overlap
      if (engram_.ready()) {
        st.engram_hist.insert(st.engram_hist.end(),
                              comp_ids.begin() + (pos0 - comp_base),
                              comp_ids.begin() + (pos0 + tc - comp_base));
        engram_.set_direct_outputs(
            static_cast<uint16_t*>(b_eng_in_.host_ptr()), b_eng_in_.size() / sizeof(uint16_t),
            static_cast<uint16_t*>(aux.b_eng_in_l14.host_ptr()), aux.b_eng_in_l14.size() / sizeof(uint16_t));
        engram_.start_read_batch_tails_async(tails_cur.data(), tc);
        if (has_next_enc) {
          const int next_pos = pos0 + tc;
          const int next_tc = chunk_len_at(next_pos);
          build_tails(next_pos, next_tc, tails_next);
          // Step 9D: Auto-chain next chunk LRU prefetch as soon as this chunk's L1+L14 reads finish
          engram_.queue_next_prefetch(tails_next.data(), next_tc);
        }
        aux.next_engram_tails = nullptr;
        aux.next_engram_n = 0;
      } else {
        push_slot_engram_hist(slot, tokens + pos0, tc);
        aux.next_engram_tails = nullptr;
        aux.next_engram_n = 0;
      }
      auto g_mid = std::chrono::steady_clock::now();
      gap_eng_ms = ms_gap(gt1, g_mid);
      weights_.embed().gather_hc_bf16(tokens + pos0, tc, Config::HC_MULT, static_cast<uint16_t*>(b_h_.host_ptr()));
      gt3 = std::chrono::steady_clock::now();
      gap_emb_ms = ms_gap(g_mid, gt3);
    } else {
      // Gather embed.weight BEFORE launching Engram io_uring flood to avoid QD=1 NVMe stalls.
      weights_.embed().gather_hc_bf16(tokens + pos0, tc, Config::HC_MULT, static_cast<uint16_t*>(b_h_.host_ptr()));
      auto g_mid = std::chrono::steady_clock::now();
      gap_emb_ms = ms_gap(gt1, g_mid);
      if (engram_.ready()) {
        st.engram_hist.insert(st.engram_hist.end(),
                              comp_ids.begin() + (pos0 - comp_base),
                              comp_ids.begin() + (pos0 + tc - comp_base));
        engram_.set_direct_outputs(
            static_cast<uint16_t*>(b_eng_in_.host_ptr()), b_eng_in_.size() / sizeof(uint16_t),
            static_cast<uint16_t*>(aux.b_eng_in_l14.host_ptr()), aux.b_eng_in_l14.size() / sizeof(uint16_t));
        engram_.start_read_batch_tails_async(tails_cur.data(), tc);
        if (has_next_enc) {
          const int next_pos = pos0 + tc;
          const int next_tc = chunk_len_at(next_pos);
          build_tails(next_pos, next_tc, tails_next);
          engram_.queue_next_prefetch(tails_next.data(), next_tc);
        }
        aux.next_engram_tails = nullptr;
        aux.next_engram_n = 0;
      } else {
        push_slot_engram_hist(slot, tokens + pos0, tc);
        aux.next_engram_tails = nullptr;
        aux.next_engram_n = 0;
      }
      gt3 = std::chrono::steady_clock::now();
      gap_eng_ms = ms_gap(g_mid, gt3);
    }

    aux.prefill_cids_cr2_ready = false;
    aux.prefill_cids_cr1_ready = false;
    if (tc > 1 && tc <= max_t_) {
      const int comp_len2 = (pos0 + tc) / 2;
      if (aux.b_prefill_cids_cr2.host_ptr() && comp_len2 > 0 && comp_len2 <= Config::INDEX_TOPK) {
        auto* cids = static_cast<int32_t*>(aux.b_prefill_cids_cr2.host_ptr());
        for (int t = 0; t < tc; ++t) {
          const int clen = std::min(comp_len2, (pos0 + t + 1) / 2);
          int32_t* row = cids + static_cast<size_t>(t) * comp_len2;
          for (int j = 0; j < comp_len2; ++j) row[j] = (j < clen) ? j : -1;
        }
        aux.prefill_cids_cr2_ready = true;
      }
    }
    if (do_gap_prof) {
      auto gt4 = std::chrono::steady_clock::now();
      auto ms_d = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::printf("[PROF ced_gap pos=%d tc=%d] sync=%.2f embed=%.2f eng_wait=%.2f cids=%.2f\n",
                  pos0, tc, ms_d(gt0, gt1), gap_emb_ms, gap_eng_ms, ms_d(gt3, gt4));
    }

    static const bool use_pf_graph_enc = env_flag_enabled("DSV41_PREFILL_GRAPH");
    const bool do_prof = LayerProf::get().enabled;
    const bool can_cap_enc_g = use_pf_graph_enc && opts_.use_graph && slot == 0 && prefix_len == 0 && pos0 == 0 &&
                               ((tc & 1) == 0) && tc <= 2048 && !do_prof && !engram_.ready() &&
                               !env_flag_enabled("DSV41_MOE_SUBPROF") && ops_.has_snapshot_carry_ring() &&
                               aux.prefill_cids_cr2_ready;
    auto emit_enc_and_l20_comp = [&]() {
      // Encoder L00..L19
      forward_layer_range_slot(slot, 0, 20, tc, pos0, false, {}, false);
      aux.next_engram_tails = nullptr;
      aux.next_engram_n = 0;

      // L20 compressor ONLY (cr=1, kv_src=3) -> bit-exact comp_kv_pool_[3] & idx_k_pool_[3].
      // L19 already computed L19.ffn_pre into b_mhc_pre_, which feeds L20.attn_norm directly.
      std::chrono::steady_clock::time_point ct0;
      if (do_prof) { ctx_->sync(); ct0 = std::chrono::steady_clock::now(); }
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_, lw20.attn_norm, tc, D, Config::RMS_EPS);
      if (lw20.has_compressor) {
        ops_.bf16_linear(*ctx_, b_comp_lat_, 0, b_x_, 0, lw20.comp_wkv, 0, tc, HD, D, true);
        ops_.rmsnorm(*ctx_, b_comp_lat_, 0, b_comp_lat_, 0, lw20.comp_norm, tc, HD, Config::RMS_EPS);
        ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src20)],
                           comp_slot_off20 + static_cast<size_t>(pos0) * Config::COMP_KV_SLOT_BYTES,
                           b_comp_lat_, 0, b_cos_[1], tc, HD, pos0, 1);
        if (lw20.has_indexer_kv) {
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw20.idx_wk, 0,
                           tc, Config::INDEX_HEAD_DIM, HD, true);
          ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src20)],
                                        idx_k_slot_off20 + static_cast<size_t>(pos0) * Config::IDX_K_SLOT_BYTES,
                                        b_idx_k_tmp_, 0, lw20.idx_k_norm, b_cos_[1],
                                        tc, pos0, 1, Config::RMS_EPS);
        }
      }
      if (do_prof) LayerProf::get().attn += prof_ms(*ctx_, ct0);
    };
    if (can_cap_enc_g) {
      EngineAux::PrefillGraphKey gkey{0, tc, tc, 20, static_cast<uint16_t>(fused_mhc_enabled(ops_) ? 1u : 0u)};
      htr::HrxGraph* hit = nullptr;
      for (auto& e : aux.prefill_graphs) {
        if (e.key == gkey) { hit = &e.graph; break; }
      }
      if (!hit) {
        if (aux.prefill_graphs.size() >= EngineAux::kMaxPrefillGraphLru) {
          aux.prefill_graphs.erase(aux.prefill_graphs.begin());
        }
        EngineAux::PrefillGraphEntry ne;
        ne.key = gkey;
        ne.graph.begin(ctx_->gpu());
        ctx_->set_capture_graph(&ne.graph);
        emit_enc_and_l20_comp();
        ctx_->set_capture_graph(nullptr);
        ne.graph.instantiate(ctx_->compute_queue());
        aux.prefill_graphs.push_back(std::move(ne));
        hit = &aux.prefill_graphs.back().graph;
      }
      hit->launch(ctx_->stream());
    } else {
      emit_enc_and_l20_comp();
    }

    // Stash trailing rows of L19's b_h_ and L19.ffn_pre (b_mhc_pre_) into CED stash buffers.
    constexpr size_t kPreBytes = static_cast<size_t>(Config::HC_MULT) * sizeof(float);
    if (tc >= eff_ced_tail) {
      ctx_->copy_d2d(b_h_, static_cast<size_t>(tc - eff_ced_tail) * kRowBytes,
                     b_ced_stash_h_, 0,
                     static_cast<size_t>(eff_ced_tail) * kRowBytes);
      ctx_->copy_d2d(b_mhc_pre_, static_cast<size_t>(tc - eff_ced_tail) * kPreBytes,
                     b_ced_stash_pre_, 0,
                     static_cast<size_t>(eff_ced_tail) * kPreBytes);
      ced_stash_len_ = eff_ced_tail;
    } else {
      const int keep = std::min(ced_stash_len_, eff_ced_tail - tc);
      if (keep > 0) {
        ctx_->sync();
        auto* sp = static_cast<uint8_t*>(b_ced_stash_h_.host_ptr());
        std::memmove(sp,
                     sp + static_cast<size_t>(ced_stash_len_ - keep) * kRowBytes,
                     static_cast<size_t>(keep) * kRowBytes);
        auto* pp = static_cast<uint8_t*>(b_ced_stash_pre_.host_ptr());
        std::memmove(pp,
                     pp + static_cast<size_t>(ced_stash_len_ - keep) * kPreBytes,
                     static_cast<size_t>(keep) * kPreBytes);
      }
      ctx_->copy_d2d(b_h_, 0,
                     b_ced_stash_h_, static_cast<size_t>(keep) * kRowBytes,
                     static_cast<size_t>(tc) * kRowBytes);
      ctx_->copy_d2d(b_mhc_pre_, 0,
                     b_ced_stash_pre_, static_cast<size_t>(keep) * kPreBytes,
                     static_cast<size_t>(tc) * kPreBytes);
      ced_stash_len_ = keep + tc;
    }

    if (do_prof) LayerProf::get().dump("ced_enc");
    st.cur_pos = pos0 + tc;
    if (out_enc_win20 && enc_checkpoint_pos > 0 && (pos0 + tc) == enc_checkpoint_pos) {
      capture_win_kv(slot, 20, *out_enc_win20);
    }
    if (has_next_enc && engram_.ready()) tails_cur.swap(tails_next);
    pos0 += tc;
  }

  if (engram_.ready()) engram_.set_direct_outputs(nullptr, 0, nullptr, 0);

  if (cancelled && cancelled->load(std::memory_order_relaxed)) {
    ctx_->sync();
    st.cur_pos = T;
    return;
  }

  // 2. Single Decoder-Tail pass over L20..L39 for the final ced_tail_ tokens.
  const int tail_t = eff_ced_tail;
  const int tail_start = T - tail_t;
  ctx_->copy_d2d(b_ced_stash_h_, 0, b_h_, 0, static_cast<size_t>(tail_t) * kRowBytes);
  ctx_->copy_d2d(b_ced_stash_pre_, 0, b_mhc_pre_, 0,
                 static_cast<size_t>(tail_t) * static_cast<size_t>(Config::HC_MULT) * sizeof(float));
  aux.prefill_cids_cr2_ready = false;
  aux.prefill_cids_cr1_ready = false;
  if (tail_t > 1 && T <= Config::INDEX_TOPK && aux.b_prefill_cids_cr1) {
    if (aux.has_w6_fill_cids) {
      hrx_buffer_ref_t crefs[1] = {aux.b_prefill_cids_cr1.ref(0)};
      struct __attribute__((packed)) CF { int32_t tail_t, tail_start, comp_len, cr; } cf{tail_t, tail_start, T, 1};
      ctx_->dispatch(aux.mod_w6_graph_utils, "dsv41_fill_causal_cids_loom",
                     static_cast<uint32_t>((T + 255) / 256), static_cast<uint32_t>(tail_t), 1u,
                     crefs, 1, &cf, sizeof(cf), 256u, 1u, 1u);
      aux.prefill_cids_cr1_ready = true;
    } else if (aux.b_prefill_cids_cr1.host_ptr()) {
      ctx_->sync();
      auto* cids = static_cast<int32_t*>(aux.b_prefill_cids_cr1.host_ptr());
      for (int t = 0; t < tail_t; ++t) {
        const int clen = std::min(T, tail_start + t + 1);
        int32_t* row = cids + static_cast<size_t>(t) * T;
        for (int j = 0; j < T; ++j) row[j] = (j < clen) ? j : -1;
      }
      aux.prefill_cids_cr1_ready = true;
    }
  }

  // W3.5-L1: Bit-exact L39 last-token shortcut (cos=1.000000).
  // L39 only feeds final_norm/lm_head via token T-1; tokens [0..tail_t-2] only need wkv+rope -> win_kv_pool_[39].
  static const bool no_l39_sc = env_flag_enabled("DSV41_NO_L39_SHORTCUT");
  const bool use_l39_sc =
      !no_l39_sc && !dspark_ready() && weights_.head().valid() &&
      n_layers == Config::NUM_LAYERS && tail_t > 1 &&
      fused_mhc_enabled(ops_) && ops_.has_loom_qkv_fused() &&
      aux.has_batch_rope && aux.b_rope_cos_f32[1] && aux.b_rope_sin_f32[1] &&
      Config::engram_idx(Config::NUM_LAYERS - 1) < 0 &&
      !weights_.layer(Config::NUM_LAYERS - 1).has_indexer;
  if (LayerProf::get().enabled) LayerProf::get().reset(tail_t);
  static const bool use_pf_graph = env_flag_enabled("DSV41_PREFILL_GRAPH");
  const bool can_cap_tail_g = use_pf_graph && opts_.use_graph && slot == 0 &&
                              !LayerProf::get().enabled && !engram_.ready() &&
                              !env_flag_enabled("DSV41_MOE_SUBPROF") &&
                              (tail_t == 128) && (T <= Config::INDEX_TOPK ? aux.has_w6_fill_cids : true);
  if (can_cap_tail_g) {
    const uint16_t gflags = static_cast<uint16_t>((use_l39_sc ? 1u : 0u) | (dspark_ready() ? 2u : 0u));
    EngineAux::PrefillGraphKey gkey{1, tail_t, T, n_layers, gflags};
    htr::HrxGraph* hit = nullptr;
    for (auto& e : aux.prefill_graphs) {
      if (e.key == gkey) { hit = &e.graph; break; }
    }
    if (!hit) {
      if (aux.prefill_graphs.size() >= EngineAux::kMaxPrefillGraphLru) {
        aux.prefill_graphs.erase(aux.prefill_graphs.begin());
      }
      EngineAux::PrefillGraphEntry ne;
      ne.key = gkey;
      ne.graph.begin(ctx_->gpu());
      ctx_->set_capture_graph(&ne.graph);
      if (use_l39_sc) {
        constexpr int kLast = Config::NUM_LAYERS - 1;
        forward_layer_range_slot(slot, 20, kLast, tail_t, tail_start, false, {}, /*skip_l20_comp_write=*/true);
        const auto& lw39 = weights_.layer(kLast);
        const size_t win_off39 = static_cast<size_t>(slot) * win_kv_slot_bytes();
        htr_.dense_linear(*ctx_, b_kv_, 0, b_x_, 0, lw39.wkv, b_htr_sx_, b_logits_, tail_t, /*out_bf16=*/true);
        ops_.kv_norm_rope_win_loom(*ctx_, b_kv_, lw39.kv_norm,
                                   aux.b_rope_cos_f32[1], aux.b_rope_sin_f32[1],
                                   win_kv_pool_[static_cast<size_t>(kLast)], win_off39,
                                   tail_t, tail_start, Config::SLIDING_WINDOW,
                                   /*write_ring=*/true, Config::RMS_EPS);
      } else {
        forward_layer_range_slot(slot, 20, n_layers, tail_t, tail_start, false, {}, /*skip_l20_comp_write=*/true);
      }
      ctx_->set_capture_graph(nullptr);
      ne.graph.instantiate(ctx_->compute_queue());
      aux.prefill_graphs.push_back(std::move(ne));
      hit = &aux.prefill_graphs.back().graph;
    }
    hit->launch(ctx_->stream());
    // copy_d2d runs directly on stream_ (not captured in HrxGraph), so run the
    // 53 KiB last-row gather + 1-token L39 eagerly right after the L20..L38 graph finishes.
    if (use_l39_sc) {
      constexpr int kLast = Config::NUM_LAYERS - 1;
      const size_t last_t = static_cast<size_t>(tail_t - 1);
      ctx_->copy_d2d(b_h_, last_t * kRowBytes, b_h_, 0, kRowBytes);
      ctx_->copy_d2d(b_x_, last_t * static_cast<size_t>(D) * 2u, b_x_, 0, static_cast<size_t>(D) * 2u);
      ctx_->copy_d2d(b_mhc_pre_, last_t * static_cast<size_t>(Config::HC_MULT) * 4u, b_mhc_pre_, 0, static_cast<size_t>(Config::HC_MULT) * 4u);
      ctx_->copy_d2d(b_mhc_pre_next_, last_t * static_cast<size_t>(Config::HC_MULT) * 4u, b_mhc_pre_next_, 0, static_cast<size_t>(Config::HC_MULT) * 4u);
      ctx_->copy_d2d(b_mhc_post_, last_t * static_cast<size_t>(Config::HC_MULT) * 4u, b_mhc_post_, 0, static_cast<size_t>(Config::HC_MULT) * 4u);
      ctx_->copy_d2d(b_mhc_comb_, last_t * static_cast<size_t>(Config::HC_MULT * Config::HC_MULT) * 4u, b_mhc_comb_, 0, static_cast<size_t>(Config::HC_MULT * Config::HC_MULT) * 4u);
      if (T > Config::INDEX_TOPK) {
        ctx_->copy_d2d(b_comp_idxs_, last_t * static_cast<size_t>(Config::INDEX_TOPK) * 4u, b_comp_idxs_, 0, static_cast<size_t>(Config::INDEX_TOPK) * 4u);
      }
      aux.prefill_cids_cr1_ready = false;
      forward_layer_slot(slot, kLast, 1, tail_start + tail_t - 1, false, {}, /*skip_l20_comp_write=*/true);
    }
  } else if (use_l39_sc) {
    constexpr int kLast = Config::NUM_LAYERS - 1;
    forward_layer_range_slot(slot, 20, kLast, tail_t, tail_start, false, {}, /*skip_l20_comp_write=*/true);
    const auto& lw39 = weights_.layer(kLast);
    const size_t win_off39 = static_cast<size_t>(slot) * win_kv_slot_bytes();
    // 1. Populate win_kv_pool_[39] bit-exactly for all tail_t tokens (decode-safe).
    htr_.dense_linear(*ctx_, b_kv_, 0, b_x_, 0, lw39.wkv, b_htr_sx_, b_logits_, tail_t, /*out_bf16=*/true);
    ops_.kv_norm_rope_win_loom(*ctx_, b_kv_, lw39.kv_norm,
                               aux.b_rope_cos_f32[1], aux.b_rope_sin_f32[1],
                               win_kv_pool_[static_cast<size_t>(kLast)], win_off39,
                               tail_t, tail_start, Config::SLIDING_WINDOW,
                               /*write_ring=*/true, Config::RMS_EPS);
    // 2. Copy token tail_t-1 row (53 KiB total) to row 0 and run L39 for T=1 only.
    const size_t last_t = static_cast<size_t>(tail_t - 1);
    ctx_->copy_d2d(b_h_, last_t * kRowBytes, b_h_, 0, kRowBytes);
    ctx_->copy_d2d(b_x_, last_t * static_cast<size_t>(D) * 2u, b_x_, 0, static_cast<size_t>(D) * 2u);
    ctx_->copy_d2d(b_mhc_pre_, last_t * static_cast<size_t>(Config::HC_MULT) * 4u, b_mhc_pre_, 0,
                   static_cast<size_t>(Config::HC_MULT) * 4u);
    ctx_->copy_d2d(b_mhc_pre_next_, last_t * static_cast<size_t>(Config::HC_MULT) * 4u, b_mhc_pre_next_, 0,
                   static_cast<size_t>(Config::HC_MULT) * 4u);
    ctx_->copy_d2d(b_mhc_post_, last_t * static_cast<size_t>(Config::HC_MULT) * 4u, b_mhc_post_, 0,
                   static_cast<size_t>(Config::HC_MULT) * 4u);
    ctx_->copy_d2d(b_mhc_comb_, last_t * static_cast<size_t>(Config::HC_MULT * Config::HC_MULT) * 4u,
                   b_mhc_comb_, 0, static_cast<size_t>(Config::HC_MULT * Config::HC_MULT) * 4u);
    if (T > Config::INDEX_TOPK) {
      ctx_->copy_d2d(b_comp_idxs_, last_t * static_cast<size_t>(Config::INDEX_TOPK) * 4u,
                     b_comp_idxs_, 0, static_cast<size_t>(Config::INDEX_TOPK) * 4u);
    }
    aux.prefill_cids_cr1_ready = false;
    forward_layer_slot(slot, kLast, 1, tail_start + tail_t - 1, false, {}, /*skip_l20_comp_write=*/true);
  } else {
    forward_layer_range_slot(slot, 20, n_layers, tail_t, tail_start, false, {}, /*skip_l20_comp_write=*/true);
  }

  if (dspark_ready() && n_layers > Config::DSPARK_TARGET_LAYERS[2]) {
    dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(),
                          slot, tail_t, tail_start, b_cos_[0], 0);
  }

  if (weights_.head().valid()) {
    if (tail_t > 1 && !use_l39_sc) {
      ctx_->copy_d2d(b_h_, static_cast<size_t>(tail_t - 1) * kRowBytes, b_h_, 0, kRowBytes);
      ctx_->copy_d2d(b_mhc_pre_, static_cast<size_t>(tail_t - 1) * static_cast<size_t>(Config::HC_MULT) * 4u,
                     b_mhc_pre_, 0, static_cast<size_t>(Config::HC_MULT) * 4u);
    }
    ops_.mhc_pre_rmsnorm(*ctx_, b_final_x_, b_h_, b_mhc_pre_, weights_.final_norm(), 1, D, Config::RMS_EPS);
    std::chrono::steady_clock::time_point ht0;
    if (LayerProf::get().enabled) { ctx_->sync(); ht0 = std::chrono::steady_clock::now(); }
    htr_.dense_linear(*ctx_, b_logits_, 0, b_final_x_, 0, weights_.head(),
                      b_htr_sx_, b_logits_, 1, /*out_bf16=*/false);
    if (LayerProf::get().enabled) LayerProf::get().head += prof_ms(*ctx_, ht0);
    ops_.argmax_f32(*ctx_, b_argmax_, b_logits_, Config::VOCAB_SIZE);
    ctx_->sync();
    if (out_logits) {
      std::memcpy(out_logits, b_logits_.host_ptr(),
                  static_cast<size_t>(Config::VOCAB_SIZE) * sizeof(float));
    }
  } else {
    ctx_->sync();
  }
  if (LayerProf::get().enabled) LayerProf::get().dump("ced_tail");
  st.cur_pos = T;
  if (out_end_win && (T % static_cast<int>(kPrefixBlockSize)) == 0 &&
      !(cancelled && cancelled->load(std::memory_order_relaxed))) {
    capture_win_kv(slot, n_layers, *out_end_win);
  }
}

void Dsv41Engine::prefill_batch_slots(const int* slots,
                                      const int32_t* const* tokens,
                                      const int* lens,
                                      int B,
                                      float* out_logits_batch,
                                      std::atomic<bool>* const* cancelled_batch) {
  if (B <= 0) return;
  if (!slots || !tokens || !lens) {
    throw std::runtime_error("Dsv41Engine::prefill_batch_slots: null argument pointer");
  }
  if (B == 1) {
    prefill_slot(slots[0], tokens[0], lens[0], out_logits_batch,
                 cancelled_batch ? cancelled_batch[0] : nullptr);
    return;
  }

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int H = Config::NUM_HEADS;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;
  constexpr int V = Config::VOCAB_SIZE;
  constexpr int WIN = Config::SLIDING_WINDOW;

  for (int b = 0; b < B; ++b) {
    const int s = slots[b];
    if (s < 0 || s >= max_seqs_) {
      throw std::runtime_error("Dsv41Engine::prefill_batch_slots: slot out of range");
    }
    if (!tokens[b] || lens[b] <= 0 || lens[b] > opts_.max_seq_len) {
      throw std::runtime_error("Dsv41Engine::prefill_batch_slots: invalid prompt tokens/length");
    }
    for (int prev = 0; prev < b; ++prev) {
      if (slots[prev] == s) {
        throw std::runtime_error("Dsv41Engine::prefill_batch_slots: duplicate slot in batch");
      }
    }
  }

  // 64 B host-mapped BatchSeqMeta[G] aligned with @attn-mhc-ragged.
  struct alignas(16) BatchSeqMeta {
    int32_t slot;
    int32_t t_off;
    int32_t Tg;
    int32_t start_pos;
    int32_t comp_len;
    int32_t n_comp_sel;
    int32_t tail_start;
    int32_t tail_off;
    uint64_t win_off;
    uint64_t comp_off;
    uint64_t idx_k_off;
    uint64_t cidx_off;
  };
  static_assert(sizeof(BatchSeqMeta) == 64, "BatchSeqMeta must be 64 B");

  // DeepInfer #6: YOCO-aware FLOPs-budgeted chunk packing (csrc/engine/flops_estimator.hpp).
  auto estimate_yoco_flops = [](int len, int tail_keep) -> double {
    const double q = static_cast<double>(len);
    const double qt = static_cast<double>(std::min(len, std::max(1, tail_keep)));
    // Linear per-token: dense attn + MoE (top-6 routed + 1 shared) + mHC for 20 producer & 20 consumer layers.
    const double dense_moe_per_tok = 2.0 * (
        5120.0 * 1280.0 + 1280.0 * 64.0 * 512.0 + 5120.0 * 512.0 +
        64.0 * 512.0 * 1024.0 + 8192.0 * 5120.0 +
        7.0 * 3.0 * 5120.0 * 2304.0);
    const double attn_per_tok_p = 2.0 * 64.0 * 512.0 * (128.0 + std::min(q * 0.5, 512.0));
    const double attn_per_tok_c = 2.0 * 64.0 * 512.0 * (128.0 + std::min(q, 512.0));
    const double idx_per_tok_p  = 2.0 * 32.0 * 128.0 * (q * 0.25);
    return 20.0 * q * (dense_moe_per_tok + attn_per_tok_p + idx_per_tok_p) +
           20.0 * qt * (dense_moe_per_tok + attn_per_tok_c);
  };
  static const double flop_budget_env = []() {
    const char* e = std::getenv("DSV41_PREFILL_FLOP_BUDGET");
    return (e && *e) ? std::atof(e) : 0.0;
  }();
  const double flop_budget = (flop_budget_env > 0.0)
      ? flop_budget_env
      : estimate_yoco_flops(std::max(1, max_t_), ced_tail_ > 0 ? ced_tail_ : 256);

  // Handle oversized prompts individually and greedily pack remaining prompts into chunks <= max_t_ & flop_budget.
  std::vector<std::vector<int>> chunks;
  std::vector<int> cur_chunk;
  int cur_t = 0;
  double cur_flops = 0.0;
  for (int b = 0; b < B; ++b) {
    const int len = lens[b];
    if (len > max_t_) {
      float* dst = out_logits_batch ? (out_logits_batch + static_cast<size_t>(b) * V) : nullptr;
      prefill_slot(slots[b], tokens[b], len, dst,
                   cancelled_batch ? cancelled_batch[b] : nullptr);
      continue;
    }
    const double req_flops = estimate_yoco_flops(len, ced_tail_ > 0 ? ced_tail_ : 256);
    if (!cur_chunk.empty() && (cur_t + len > max_t_ || cur_flops + req_flops > flop_budget)) {
      chunks.push_back(std::move(cur_chunk));
      cur_chunk.clear();
      cur_t = 0;
      cur_flops = 0.0;
    }
    cur_chunk.push_back(b);
    cur_t += len;
    cur_flops += req_flops;
  }
  if (!cur_chunk.empty()) {
    chunks.push_back(std::move(cur_chunk));
  }

  auto& aux = get_aux(this);
  const int n_layers = weights_.loaded_layers();
  const bool eng_on = engram_.ready();
  const bool dsp_on = dspark_ready();
  const bool use_mqa_wmma =
      ops_.has_mqa_wmma() && !mqa_wmma_disabled() && ((H % 64) == 0) && (HD == 512);
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const size_t vec_bytes = static_cast<size_t>(HD) * sizeof(float);

  for (const auto& chunk : chunks) {
    const int G = static_cast<int>(chunk.size());
    if (G == 1) {
      const int b = chunk[0];
      float* dst = out_logits_batch ? (out_logits_batch + static_cast<size_t>(b) * V) : nullptr;
      prefill_slot(slots[b], tokens[b], lens[b], dst,
                   cancelled_batch ? cancelled_batch[b] : nullptr);
      continue;
    }
    if (cancelled_batch) {
      bool all_cancelled = true;
      for (int g = 0; g < G; ++g) {
        const int b = chunk[static_cast<size_t>(g)];
        if (!cancelled_batch[b] || !cancelled_batch[b]->load(std::memory_order_relaxed)) {
          all_cancelled = false;
          break;
        }
      }
      if (all_cancelled) continue;
    }

    std::vector<int> seq_slot(static_cast<size_t>(G));
    std::vector<int> seq_off(static_cast<size_t>(G));
    std::vector<int> seq_len(static_cast<size_t>(G));
    int total_T = 0;
    for (int g = 0; g < G; ++g) {
      const int b = chunk[static_cast<size_t>(g)];
      const int sg = slots[b];
      reset_slot(sg);
      seq_slot[static_cast<size_t>(g)] = sg;
      seq_off[static_cast<size_t>(g)] = total_T;
      seq_len[static_cast<size_t>(g)] = lens[b];
      total_T += lens[b];
    }

    // 1. Gather concatenated BF16 embeddings directly into b_h_ BEFORE Engram io_uring flood.
    ctx_->sync();
    auto* h_dst = static_cast<uint16_t*>(b_h_.host_ptr());
    for (int g = 0; g < G; ++g) {
      const int b = chunk[static_cast<size_t>(g)];
      const int t_off = seq_off[static_cast<size_t>(g)];
      const int Tg = seq_len[static_cast<size_t>(g)];
      weights_.embed().gather_hc_bf16(tokens[b], Tg, Config::HC_MULT,
                                      h_dst + static_cast<size_t>(t_off) * Config::HC_DIM);
    }

    // 2. Populate Engram histories per sequence (fresh start_pos=0) & kick off single async read.
    if (eng_on) {
      std::vector<std::array<int64_t, 4>> all_tails;
      all_tails.reserve(static_cast<size_t>(total_T));
      for (int g = 0; g < G; ++g) {
        const int b = chunk[static_cast<size_t>(g)];
        const int sg = seq_slot[static_cast<size_t>(g)];
        const int Tg = seq_len[static_cast<size_t>(g)];
        auto& hist = slots_[static_cast<size_t>(sg)].engram_hist;
        hist.reserve(static_cast<size_t>(Tg));
        for (int t = 0; t < Tg; ++t) {
          hist.push_back(engram_.compress_token(tokens[b][t]));
          all_tails.push_back(make_tail4(hist));
        }
      }
      engram_.start_read_batch_tails_async(all_tails.data(), total_T);
    } else {
      for (int g = 0; g < G; ++g) {
        const int b = chunk[static_cast<size_t>(g)];
        push_slot_engram_hist(seq_slot[static_cast<size_t>(g)], tokens[b],
                              seq_len[static_cast<size_t>(g)]);
      }
    }

    // 3. Pre-populate immutable causal compressed-KV index slices for comp_len <= INDEX_TOPK.
    //    Zero mid-layer ctx_->sync() needed across all cr=2 (L2..19) and cr=1 (L20..39) layers.
    aux.prefill_cids_cr2_ready = false;
    aux.prefill_cids_cr1_ready = false;
    auto fill_cids = [&](const htr::HrxBuffer& buf, int cr) {
      auto* base = static_cast<int32_t*>(buf.host_ptr());
      for (int g = 0; g < G; ++g) {
        const int Tg = seq_len[static_cast<size_t>(g)];
        const int clen_max = Tg / cr;
        if (clen_max <= 0 || clen_max > Config::INDEX_TOPK) continue;
        int32_t* gbase = base + static_cast<size_t>(seq_off[static_cast<size_t>(g)]) * Config::INDEX_TOPK;
        for (int t = 0; t < Tg; ++t) {
          const int clen = std::min(clen_max, (t + 1) / cr);
          int32_t* row = gbase + static_cast<size_t>(t) * clen_max;
          for (int j = 0; j < clen_max; ++j) {
            row[j] = (j < clen) ? j : -1;
          }
        }
      }
    };
    fill_cids(aux.b_prefill_cids_cr2, 2);
    fill_cids(aux.b_prefill_cids_cr1, 1);

    // DSpark b_main_hiddens_ holds at most SLIDING_WINDOW (128) rows: seed cleanly when total_T fits,
    // otherwise leave each slot cleanly reset (reset_slot called above) to avoid cross-seq corruption.
    const bool seed_dspark = dsp_on && (n_layers > Config::DSPARK_TARGET_LAYERS[2]) &&
                             (total_T <= Config::SLIDING_WINDOW);

    auto& pr = LayerProf::get();
    const bool do_prof = pr.enabled;
    std::chrono::steady_clock::time_point pt0;
    if (do_prof) {
      pr.reset(total_T);
    }

    // 4. YOCO ced_enc (20L) / ced_tail (20L) + BatchSeqMeta[G] + bit-exact L39 last-token shortcut.
    //    NOTE: prefill_slot() already runs L39 shortcut at src/dsv41_engine.cpp:2276-2312.
    const bool use_fused_mhc = fused_mhc_enabled(ops_);
    const int eff_ced_tail_b = (ced_tail_ > 0) ? ced_tail_ : 128;
    const bool can_batch_yoco = !env_flag_enabled("DSV41_NO_BATCH_YOCO") &&
                                (n_layers == Config::NUM_LAYERS) && !seed_dspark;
    bool any_trimmed = false;
    int total_tail_T = 0;
    std::vector<int> seq_tail_start(static_cast<size_t>(G), 0);
    std::vector<int> seq_tail_len(static_cast<size_t>(G), 0);
    std::vector<int> seq_tail_off(static_cast<size_t>(G), 0);
    std::vector<BatchSeqMeta> seq_meta(static_cast<size_t>(G));
    for (int g = 0; g < G; ++g) {
      const int Tg = seq_len[static_cast<size_t>(g)];
      const int tl = can_batch_yoco ? std::min(Tg, eff_ced_tail_b) : Tg;
      const int ts = Tg - tl;
      seq_tail_start[static_cast<size_t>(g)] = ts;
      seq_tail_len[static_cast<size_t>(g)] = tl;
      seq_tail_off[static_cast<size_t>(g)] = total_tail_T;
      total_tail_T += tl;
      if (ts > 0) any_trimmed = true;
      auto& m = seq_meta[static_cast<size_t>(g)];
      m.slot = seq_slot[static_cast<size_t>(g)];
      m.t_off = seq_off[static_cast<size_t>(g)];
      m.Tg = Tg;
      m.start_pos = 0;
      m.comp_len = Tg / 2;
      m.n_comp_sel = std::min(Tg / 2, Config::INDEX_TOPK);
      m.tail_start = ts;
      m.tail_off = seq_tail_off[static_cast<size_t>(g)];
      m.win_off = static_cast<uint64_t>(seq_slot[static_cast<size_t>(g)]) * win_kv_slot_bytes();
      m.comp_off = 0;
      m.idx_k_off = 0;
      m.cidx_off = static_cast<uint64_t>(m.t_off) * Config::INDEX_TOPK * sizeof(int32_t);
    }
    // Enable +128 BF16 row pad when total_T >= 1024 to break 64 KiB LPDDR5X channel aliasing.
    const bool use_batch_row_pad = (total_T >= 1024);
    (void)use_batch_row_pad;
    (void)any_trimmed;
    // Numeric parity for short-sequence batches (min_seq_len < 128):
    // serial prefill_slot uses F16 dense/woa8 + wmma64 bf16_linear (and non-chunked mHC for <64,
    // fused RoPE + mqa_v2 for >kMaxVerifyGraphT). Mirror those kernel selections while staying
    // fully batched across total_T; long-sequence batches (min_seq_len >= 128) keep full INT8 fast path.
    int min_seq_len = 0x7fffffff;
    for (int g = 0; g < G; ++g) min_seq_len = std::min(min_seq_len, seq_len[static_cast<size_t>(g)]);
    const bool f16_parity = (min_seq_len < 128);
    const bool allow_chunked_mhc_b = !f16_parity || (min_seq_len >= 64);
    ForceF16Guard f16_guard(htr_, f16_parity);
    ForceBf16Wmma64Guard bf16_wmma64_guard(ops_, f16_parity);
    static const bool no_attn_opt_pf = env_flag_enabled("DSV41_NO_ATTN_OPT");
    const bool parity_fused_avail =
        !no_attn_opt_pf &&
        !env_flag_enabled("DSV41_NO_FUSED_QKV") &&
        ops_.has_loom_qkv_fused() && ops_.has_attn_opt() &&
        aux.has_batch_rope && aux.b_rope_cos_f32[0] && aux.b_rope_sin_f32[0] &&
        aux.b_rope_cos_f32[1] && aux.b_rope_sin_f32[1] &&
        Config::ROPE_DIM == 64 && HD == 512 && (H % 64 == 0);
    // Wire ragged attention exports from <kernel_dir>/dsv41_attn_b2_ragged.hsaco:
    //   1) dsv41_kv_norm_rope_win_ragged_loom (V=34 S=24 LDS=0)
    //      grid=(total_T,1,1) blk=32
    //      refs=(kv_bf16, kv_norm, inv_freq_f64, win_kv_pool, meta_buf)
    //      consts=(i32 G, i32 win_size, i32 write_ring, u32 eps_bits)
    //   2) dsv41_q_rope_inplace_ragged_loom (V=18 S=24 LDS=0)
    //      grid=((H+31)/32, total_T, 1) blk=256
    //      refs=(q_bf16, inv_freq_f64, meta_buf)
    //      consts=(i32 G, i32 H, i32 HD, i32 q_stride, i32 inverse, i32 use_tail)
    //   3) dsv41_woa_8group_packed_inv_rope_ragged_loom (V=42 S=34 LDS=32)
    //      grid=(1, total_T, 8) blk=256
    //      refs=(x, su, out_i8, ascale, abias, inv_freq_f64, meta_buf)
    //      consts=(i32 G, i32 N_g, i32 x_stride, i32 out_stride, i32 out_g_stride, i32 su_g_stride, i32 meta_g_stride, i32 use_tail)
    //   4) dsv41_sparse_attn_mqa_wmma_v2_ragged_loom (V=192 S=46 LDS=65536)
    //      grid=(H/64, total_T, 1) blk=512
    //      refs=(out_bf16, q_bf16, win_kv, comp_kv, comp_idxs, attn_sink, inv_freq_f64, meta_buf)
    //      consts=(i32 G, i32 win_size, i32 win_is_ring, i32 use_tail, i32 ced_clamp, i32 H, i32 D, i32 rope_dim, u32 scale_bits, i32 out_stride, i32 q_stride)
    //   Pass seq_meta.data() in a 64B*G host-mapped HrxBuffer.
    //   At l == 20, compact trailing tl=seq_tail_len[g] rows of b_h_ into contiguous [total_tail_T, HC_DIM].
    //   At l == 39 (when !dsp_on && !env_flag_enabled("DSV41_NO_L39_SHORTCUT")):
    //     run wkv+kv_norm+rope->win_kv_pool_[39] for all tail rows, then run full L39 only on the G final rows
    for (int l = 0; l < n_layers; ++l) {
      const auto& lw = weights_.layer(l);
      const int cr = Config::compress_ratio(l);
      const int rope_idx = (cr == 0) ? 0 : 1;
      const bool attn_mhc_ready = use_fused_mhc && (l > 0) && (Config::engram_idx(l) < 0);
      const bool fuse_next_attn = use_fused_mhc && (l + 1 < n_layers) && (Config::engram_idx(l + 1) < 0);

      if (seed_dspark) {
        const int ti = dspark_target_idx(l);
        if (ti >= 0) {
          dspark_->capture_main_h(*ctx_, b_h_, total_T, ti);
        }
      }

      if (do_prof) {
        ++pr.cur_layers;
        ctx_->sync();
        pt0 = std::chrono::steady_clock::now();
      }

      const int ei = Config::engram_idx(l);
      if (ei >= 0 && lw.has_engram && eng_on) {
        ctx_->flush(); // Submit prior GPU layers before blocking on Engram SSD I/O
        const auto& rows_bf16 = engram_.wait_and_get(ei);
        const auto& ein = (ei == 1) ? aux.b_eng_in_l14 : b_eng_in_;
        if (!engram_.last_used_direct(ei)) {
          std::memcpy(ein.host_ptr(), rows_bf16.data(), rows_bf16.size() * sizeof(uint16_t));
        }
        htr_.dense_linear(*ctx_, b_eng_kv_, 0, ein, 0, lw.eng_wkv,
                          b_htr_sx_, b_logits_, total_T, /*out_bf16=*/true);
        ops_.engram_gate_fused(*ctx_, b_h_, b_eng_kv_, lw.eng_xk_w, total_T, D, Config::RMS_EPS);
      }
      if (do_prof) pr.engram += prof_ms(*ctx_, pt0);

      const bool attn_pre_ready =
          attn_mhc_ready && allow_chunked_mhc_b && ops_.can_mhc_post_mixes_pre_chunked(total_T, D, lw.hc_attn_fn);
      if (!attn_mhc_ready) {
        ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_attn_fn, total_T, D);
        ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                                 b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                                 total_T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      }
      if (!attn_pre_ready) {
        const auto& prev_pre_b = (l == 0) ? b_mhc_id_pre_ : b_mhc_pre_;
        ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, prev_pre_b, lw.attn_norm, total_T, D, Config::RMS_EPS);
      }
      if (do_prof) pr.mhc += prof_ms(*ctx_, pt0);

      static const bool no_multi_su_b = env_flag_enabled("DSV41_NO_MULTI_SU");
      static const bool no_fused_qr_b =
          env_flag_enabled("DSV41_NO_FUSED_QR_I8") || env_flag_enabled("DSV41_NO_FUSED_QKV");
      const bool use_msu2_b = !no_multi_su_b && !f16_parity && total_T >= 128 && D == 5120 &&
                              htr_.use_iu8_dense() && htr_.has_multi_su() &&
                              (lw.wq_a.k4 == 16 || lw.wq_a.k4 == 20) &&
                              (lw.wkv.k4 == 16 || lw.wkv.k4 == 20) &&
                              b_htr_sx_.size() >= 2u * static_cast<size_t>(total_T) * static_cast<size_t>(D);
      if (use_msu2_b) {
        const size_t x_stride = static_cast<size_t>(total_T) * static_cast<size_t>(D);
        htr_.rht128_multi_su_2_i8(*ctx_, b_x_, 0,
                                  lw.wq_a.su, b_htr_sx_, 0,
                                  lw.wkv.su,  b_htr_sx_, x_stride,
                                  total_T, D);
        htr_.dense_linear_prequant_slot(*ctx_, b_qr_, 0, b_htr_sx_, 0, lw.wq_a, total_T, true, 0);
        htr_.dense_linear_prequant_slot(*ctx_, b_kv_, 0, b_htr_sx_, x_stride, lw.wkv, total_T, true, 1);
      } else {
        htr_.dense_linear(*ctx_, b_qr_, 0, b_x_, 0, lw.wq_a, b_htr_sx_, b_logits_, total_T, true);
        htr_.dense_linear(*ctx_, b_kv_, 0, b_x_, 0, lw.wkv, b_htr_sx_, b_logits_, total_T, true);
      }
      const bool use_fused_qr_b =
          !no_fused_qr_b && !f16_parity && total_T >= 128 && total_T <= 16384 &&
          (lw.wq_b.k4 == 16 || lw.wq_b.k4 == 20) && QLR <= 1280 &&
          ops_.has_loom_qkv_fused() && htr_.use_iu8_dense() &&
          b_htr_sx_.size() >= static_cast<size_t>(1024) * static_cast<size_t>(QLR);
      if (use_fused_qr_b) {
        const int kWqBTc = (total_T >= 2048) ? 16384 : 1024;
        for (int t0 = 0; t0 < total_T; t0 += kWqBTc) {
          const int tc = std::min(total_T - t0, kWqBTc);
          const size_t qr_off_c = static_cast<size_t>(t0) * static_cast<size_t>(QLR) * 2u;
          const size_t q_off_c = static_cast<size_t>(t0) * static_cast<size_t>(H * HD) * 2u;
          ops_.rmsnorm_rht128_bf16_to_i8(*ctx_, b_qr_, lw.q_norm, lw.wq_b.su, b_htr_sx_,
                                         htr_.iu8_ascale(), htr_.iu8_abias(),
                                         tc, QLR, Config::RMS_EPS, qr_off_c);
          htr_.dense_linear_prequant(*ctx_, b_q_, q_off_c, b_htr_sx_, lw.wq_b, tc, true, H * HD);
        }
      } else {
        ops_.rmsnorm(*ctx_, b_qr_, 0, b_qr_, 0, lw.q_norm, total_T, QLR, Config::RMS_EPS);
        htr_.dense_linear(*ctx_, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_logits_, total_T, true);
      }
      if (!parity_fused_avail) {
        ops_.rmsnorm(*ctx_, b_kv_, 0, b_kv_, 0, lw.kv_norm, total_T, HD, Config::RMS_EPS);
      }
      if (do_prof) pr.qkv += prof_ms(*ctx_, pt0);

      // 4-kernel ragged BatchSeqMeta[G] dispatch (kills 4,800-launch serial G-loop).
      // Loads <kernel_dir>/dsv41_attn_b2_ragged.hsaco once.
      static bool s_rag_init = false, s_rag_ok = false;
      static htr::HrxModule s_rag_mod;
      static htr::HrxBuffer s_rag_meta, s_rag_invf[2];
      static const bool no_batch_ragged = !env_flag_enabled("DSV41_BATCH_RAGGED");
      if (!s_rag_init && !no_batch_ragged) {
        s_rag_init = true;
        std::string rpath = opts_.kernel_dir + "/dsv41_attn_b2_ragged.hsaco";
        if (std::filesystem::exists(rpath)) {
          try {
            s_rag_mod = ctx_->load_hsaco(rpath);
            (void)s_rag_mod.get_export("dsv41_kv_norm_rope_win_ragged_loom");
            (void)s_rag_mod.get_export("dsv41_q_rope_inplace_ragged_loom");
            (void)s_rag_mod.get_export("dsv41_woa_8group_packed_inv_rope_ragged_loom");
            (void)s_rag_mod.get_export("dsv41_sparse_attn_mqa_wmma_v2_ragged_loom");
            s_rag_meta = ctx_->alloc_buffer(64u * 64u, true, true);
            for (int ri = 0; ri < 2; ++ri) {
              s_rag_invf[ri] = ctx_->alloc_buffer(32u * sizeof(double), true, true);
              auto* fp = static_cast<double*>(s_rag_invf[ri].host_ptr());
              constexpr double kTwoPi = 6.283185307179586476925286766559;
              const auto* src_f = static_cast<const double*>(b_cos_[ri].host_ptr());
              for (int d = 0; d < Config::ROPE_DIM / 2; ++d) {
                fp[d] = src_f[d] / kTwoPi;
              }
            }
            s_rag_ok = true;
          } catch (...) { s_rag_ok = false; }
        }
      }
      // Fast ragged path fires when no compressor/indexer work is required (cr==0 layers: L0, L1, L21..39 w/o idx
      // or cr>0 layers whose comp_kv_pool_ is populated). Zero per-seq RoPE/window/attention launches
      const bool use_ragged_here = s_rag_ok && !no_batch_ragged && (G >= 2) && (G <= 64) && (Config::kv_source_idx(l) < 0);
      if (use_ragged_here) {
        std::vector<BatchSeqMeta> cur_meta = seq_meta;
        for (int g = 0; g < G; ++g) { cur_meta[static_cast<size_t>(g)].comp_len = 0; cur_meta[static_cast<size_t>(g)].n_comp_sel = 0; }
        std::memcpy(s_rag_meta.host_ptr(), cur_meta.data(), static_cast<size_t>(G) * sizeof(BatchSeqMeta));
        uint32_t eps_bits = 0; const float eps_f = Config::RMS_EPS; std::memcpy(&eps_bits, &eps_f, 4);
        uint32_t scale_bits = 0; std::memcpy(&scale_bits, &attn_scale, 4);
        // 1) Ragged kv_norm + FP64-turns RoPE + win_kv_pool_[l] ring write (1 launch across total_T)
        {
          hrx_buffer_ref_t rf[5] = {b_kv_.ref(), lw.kv_norm.ref(), s_rag_invf[rope_idx].ref(),
                                    win_kv_pool_[static_cast<size_t>(l)].ref(), s_rag_meta.ref()};
          struct __attribute__((packed)) C { int32_t G, win_size, write_ring; uint32_t eps_bits; }
              c{G, WIN, 1, eps_bits};
          ctx_->dispatch(s_rag_mod, "dsv41_kv_norm_rope_win_ragged_loom",
                         static_cast<uint32_t>(total_T), 1u, 1u, rf, 5, &c, sizeof(c), 32u, 1u, 1u);
        }
        // 2) Ragged q_rope_inplace (1 launch across total_T)
        {
          hrx_buffer_ref_t rf[3] = {b_q_.ref(), s_rag_invf[rope_idx].ref(), s_rag_meta.ref()};
          struct __attribute__((packed)) C { int32_t G, H, HD, q_stride, inverse, use_tail; }
              c{G, H, HD, H * HD, 0, 0};
          ctx_->dispatch(s_rag_mod, "dsv41_q_rope_inplace_ragged_loom",
                         static_cast<uint32_t>((H + 31) / 32), static_cast<uint32_t>(total_T), 1u,
                         rf, 3, &c, sizeof(c), 256u, 1u, 1u);
        }
        // 3) Ragged sparse_attn_mqa_wmma_v2 (1 launch, grid=(H/64, total_T, 1), fills all 40 CUs)
        {
          hrx_buffer_ref_t rf[8] = {b_attn_o_.ref(), b_q_.ref(),
                                    win_kv_pool_[static_cast<size_t>(l)].ref(),
                                    win_kv_pool_[static_cast<size_t>(l)].ref(),
                                    aux.b_prefill_cids_cr1.ref(), lw.attn_sink.ref(),
                                    s_rag_invf[rope_idx].ref(), s_rag_meta.ref()};
          struct __attribute__((packed)) C {
            int32_t G, win_size, win_is_ring, use_tail, ced_clamp, H, D, rope_dim;
            uint32_t scale_bits; int32_t out_stride, q_stride;
          } c{G, WIN, 1, 0, 0, H, HD, 0, scale_bits, H * HD, H * HD};
          ctx_->dispatch(s_rag_mod, "dsv41_sparse_attn_mqa_wmma_v2_ragged_loom",
                         static_cast<uint32_t>(H / 64), static_cast<uint32_t>(total_T), 1u,
                         rf, 8, &c, sizeof(c), 512u, 1u, 1u);
        }
        // 4) Ragged inverse RoPE on b_attn_o_ before wo_a8 (1 launch; F5 ragged woa8_inv_rope hooks right here)
        {
          hrx_buffer_ref_t rf[3] = {b_attn_o_.ref(), s_rag_invf[rope_idx].ref(), s_rag_meta.ref()};
          struct __attribute__((packed)) C { int32_t G, H, HD, q_stride, inverse, use_tail; }
              c{G, H, HD, H * HD, 1, 0};
          ctx_->dispatch(s_rag_mod, "dsv41_q_rope_inplace_ragged_loom",
                         static_cast<uint32_t>((H + 31) / 32), static_cast<uint32_t>(total_T), 1u,
                         rf, 3, &c, sizeof(c), 256u, 1u, 1u);
        }
      } else
      // Per-sequence attention bridge (start_pos = 0 for every prompt in batch).
      for (int g = 0; g < G; ++g) {
        const int sg = seq_slot[static_cast<size_t>(g)];
        const int t_off = seq_off[static_cast<size_t>(g)];
        const int Tg = seq_len[static_cast<size_t>(g)];
        const size_t q_off = static_cast<size_t>(t_off) * H * HD * sizeof(uint16_t);
        const size_t kv_off = static_cast<size_t>(t_off) * HD * sizeof(uint16_t);
        const size_t x_off = static_cast<size_t>(t_off) * D * sizeof(uint16_t);
        const size_t qr_off = static_cast<size_t>(t_off) * QLR * sizeof(uint16_t);

        const size_t win_slot_off = static_cast<size_t>(sg) * win_kv_slot_bytes();
        const bool parity_fused_g = parity_fused_avail && (Tg > kMaxVerifyGraphT);
        if (parity_fused_g) {
          auto kv_slice = b_kv_.alias_slice(kv_off, static_cast<size_t>(Tg) * HD * sizeof(uint16_t));
          ops_.kv_norm_rope_win_loom(*ctx_, kv_slice, lw.kv_norm,
                                     aux.b_rope_cos_f32[rope_idx], aux.b_rope_sin_f32[rope_idx],
                                     win_kv_pool_[static_cast<size_t>(l)], win_slot_off,
                                     Tg, /*start_pos=*/0, Config::SLIDING_WINDOW,
                                     /*write_ring=*/true, Config::RMS_EPS);
        } else {
          if (parity_fused_avail) {
            ops_.rmsnorm(*ctx_, b_kv_, kv_off, b_kv_, kv_off, lw.kv_norm, Tg, HD, Config::RMS_EPS);
          }
          ops_.rope_inplace(*ctx_, b_q_, q_off, b_cos_[rope_idx], Tg, H, HD, Config::ROPE_DIM,
                            0, 1, /*inverse=*/false);
          ops_.rope_inplace(*ctx_, b_kv_, kv_off, b_cos_[rope_idx], Tg, 1, HD, Config::ROPE_DIM,
                            0, 1, /*inverse=*/false);
          ctx_->copy_d2d(b_kv_, kv_off, aux.b_prefill_kv_stg, 0,
                         static_cast<size_t>(Tg) * HD * sizeof(uint16_t));
          ops_.write_window_kv(*ctx_, win_kv_pool_[static_cast<size_t>(l)],
                               aux.b_prefill_kv_stg, Tg, HD, 0, WIN, win_slot_off);
        }

        const htr::HrxBuffer* comp_kv_ptr = nullptr;
        const htr::HrxBuffer* comp_idx_ptr = nullptr;
        size_t comp_slot_off = 0;
        size_t cidx_off = 0;
        int n_comp_sel = 0;

        if (cr > 0) {
          const int kv_src = Config::kv_source_idx(l);
          const int comp_len = Tg / cr;
          comp_slot_off = static_cast<size_t>(sg) * comp_kv_slot_bytes(kv_src);
          const size_t idx_k_slot_off = static_cast<size_t>(sg) * idx_k_slot_bytes(kv_src);
          const size_t carry_slot_off = static_cast<size_t>(sg) * comp_carry_slot_bytes();
          bool x_stg_ready = false;

          if (lw.has_compressor) {
            ctx_->copy_d2d(b_x_, x_off, aux.b_prefill_x_stg, 0,
                           static_cast<size_t>(Tg) * D * sizeof(uint16_t));
            x_stg_ready = true;
            int lat_count = 0;
            if (cr == 1) {
              ops_.bf16_linear(*ctx_, b_comp_lat_, 0, aux.b_prefill_x_stg, 0, lw.comp_wkv, 0,
                               Tg, HD, D, true);
              ops_.rmsnorm(*ctx_, b_comp_lat_, 0, b_comp_lat_, 0, lw.comp_norm,
                           Tg, HD, Config::RMS_EPS);
              lat_count = Tg;
            } else {
              ops_.bf16_linear(*ctx_, b_comp_kv_f32_, 0, aux.b_prefill_x_stg, 0, lw.comp_wkv, 0,
                               Tg, HD, D, false);
              ops_.bf16_linear(*ctx_, b_comp_sc_f32_, 0, aux.b_prefill_x_stg, 0, lw.comp_wgate, 0,
                               Tg, HD, D, false);
              lat_count = Tg / 2;
              if (lat_count > 0) {
                ops_.compressor_pool2_batch(*ctx_, b_comp_lat_, 0, b_comp_kv_f32_, b_comp_sc_f32_,
                                            comp_carry_kv_pool_[static_cast<size_t>(kv_src)],
                                            comp_carry_sc_pool_[static_cast<size_t>(kv_src)],
                                            lw.comp_norm, lat_count, /*has_carry=*/0, HD,
                                            Config::RMS_EPS, carry_slot_off);
              }
              // Snapshot trailing even positions (up to 64-pair rollback window) identically to forward_layer_slot.
              const int t_begin = std::max(0, Tg - 2 * kCarryRingSlots);
              for (int t = t_begin; t < Tg; ++t) {
                if ((t & 1) == 0) {
                  const int rslot = (t >> 1) & (kCarryRingSlots - 1);
                  ctx_->copy_d2d(b_comp_kv_f32_, static_cast<size_t>(t) * vec_bytes,
                                 aux.carry_kv_ring[static_cast<size_t>(sg)][static_cast<size_t>(kv_src)],
                                 static_cast<size_t>(rslot) * vec_bytes, vec_bytes);
                  ctx_->copy_d2d(b_comp_sc_f32_, static_cast<size_t>(t) * vec_bytes,
                                 aux.carry_sc_ring[static_cast<size_t>(sg)][static_cast<size_t>(kv_src)],
                                 static_cast<size_t>(rslot) * vec_bytes, vec_bytes);
                  aux.carry_ring_pos[static_cast<size_t>(sg)][static_cast<size_t>(rslot)] = t;
                }
              }
              if ((Tg & 1) == 1) {
                ctx_->copy_d2d(b_comp_kv_f32_, static_cast<size_t>(Tg - 1) * vec_bytes,
                               comp_carry_kv_pool_[static_cast<size_t>(kv_src)], carry_slot_off, vec_bytes);
                ctx_->copy_d2d(b_comp_sc_f32_, static_cast<size_t>(Tg - 1) * vec_bytes,
                               comp_carry_sc_pool_[static_cast<size_t>(kv_src)], carry_slot_off, vec_bytes);
              }
            }

            if (lat_count > 0) {
              ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src)], comp_slot_off,
                                 b_comp_lat_, 0, b_cos_[1], lat_count, HD, 0, cr);
              if (lw.has_indexer_kv) {
                ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0,
                                 lat_count, Config::INDEX_HEAD_DIM, HD, true);
                ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src)],
                                              idx_k_slot_off,
                                              b_idx_k_tmp_, 0, lw.idx_k_norm, b_cos_[1],
                                              lat_count, 0, cr, Config::RMS_EPS);
              }
            }
          }

          if (comp_len > 0) {
            comp_kv_ptr = &comp_kv_pool_[static_cast<size_t>(kv_src)];
            if (comp_len <= Config::INDEX_TOPK) {
              n_comp_sel = comp_len;
              comp_idx_ptr = (cr == 2) ? &aux.b_prefill_cids_cr2 : &aux.b_prefill_cids_cr1;
              cidx_off = static_cast<size_t>(t_off) * Config::INDEX_TOPK * sizeof(int32_t);
            } else {
              n_comp_sel = Config::INDEX_TOPK;
              comp_idx_ptr = &b_comp_idxs_;
              // Store each sequence's top-K indices at its own t_off slice so downstream layers
              // without lw.has_indexer (L21..23, L25..27, L29..31, L33..35, L37..39) read the
              // right sequence's indices instead of sequence G-1's overwritten slice
              cidx_off = static_cast<size_t>(t_off) * Config::INDEX_TOPK * sizeof(int32_t);
              if (lw.has_indexer) {
                if (do_prof) pr.attn += prof_ms(*ctx_, pt0);
                if (!x_stg_ready) {
                  ctx_->copy_d2d(b_x_, x_off, aux.b_prefill_x_stg, 0,
                                 static_cast<size_t>(Tg) * D * sizeof(uint16_t));
                }
                const int kIdxStrip = std::max(1, idx_strip_);
                const bool cm_active =
                    (comp_len > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
                const bool use_cm = cm_active && (l > Config::CANDIDATE_SOURCE_LAYER);
                const bool make_cm = cm_active && (l == Config::CANDIDATE_SOURCE_LAYER);
                const bool need_full_cm = cm_active && (Tg > kIdxStrip);
                const size_t cb_stride = static_cast<size_t>((max_comp_cap_ + 63) >> 6);
                if (need_full_cm && !aux.b_cand_mask_full) {
                  aux.b_cand_mask_full = ctx_->alloc_buffer(
                      std::max<size_t>(64, static_cast<size_t>(max_t_) * cb_stride), true, true);
                }
                for (int t0 = 0; t0 < Tg; t0 += kIdxStrip) {
                  const int ts = std::min(kIdxStrip, Tg - t0);
                  ops_.bf16_linear(*ctx_, b_idx_q_, 0,
                                   b_qr_, qr_off + static_cast<size_t>(t0) * QLR * sizeof(uint16_t),
                                   lw.idx_wq_b_bf16, 0,
                                   ts, Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, QLR, true);
                  ops_.bf16_linear(*ctx_, b_idx_w_, 0,
                                   aux.b_prefill_x_stg, static_cast<size_t>(t0) * D * sizeof(uint16_t),
                                   lw.idx_weights_proj, 0,
                                   ts, Config::INDEX_N_HEADS, D, false);
                  ops_.rope_inplace(*ctx_, b_idx_q_, 0, b_cos_[1],
                                    ts, Config::INDEX_N_HEADS, Config::INDEX_HEAD_DIM, Config::ROPE_DIM,
                                    t0, 1, /*inverse=*/false);
                  if (use_cm && need_full_cm) {
                    ctx_->copy_d2d(aux.b_cand_mask_full, static_cast<size_t>(t0) * cb_stride,
                                   b_cand_mask_, 0, static_cast<size_t>(ts) * cb_stride);
                  }
                  ops_.indexer_scores(*ctx_, b_idx_scores_, b_idx_q_,
                                      idx_k_pool_[static_cast<size_t>(kv_src)], b_idx_w_,
                                      use_cm ? &b_cand_mask_ : nullptr, ts, comp_len, t0, cr,
                                      idx_k_slot_off);
                  if (make_cm) {
                    ops_.select_candidate_blocks(*ctx_, b_cand_mask_, b_idx_scores_,
                                                 ts, comp_len, t0, cr,
                                                 Config::CANDIDATE_TOPK_BLOCKS,
                                                 Config::CANDIDATE_BLOCK_SIZE);
                    if (need_full_cm) {
                      ctx_->copy_d2d(b_cand_mask_, 0,
                                     aux.b_cand_mask_full, static_cast<size_t>(t0) * cb_stride,
                                     static_cast<size_t>(ts) * cb_stride);
                    }
                  }
                  ops_.indexer_topk_causal(*ctx_, b_comp_idxs_, b_idx_scores_,
                                           ts, comp_len, n_comp_sel, t0, cr,
                                           cidx_off + static_cast<size_t>(t0) * static_cast<size_t>(n_comp_sel) * sizeof(int32_t));
                }
                if (do_prof) pr.idx += prof_ms(*ctx_, pt0);
              }
            }
          }
        }

        const int comp_len_attn = (cr > 0) ? (Tg / cr) : 0;
        if (parity_fused_g) {
          static const bool attn_opt_bk16_p = env_flag_enabled("DSV41_ATTN_OPT_BK16");
          ops_.sparse_attn_mqa_wmma_v2(*ctx_, b_attn_o_, q_off, b_q_, q_off,
                                       b_kv_, WIN, false, 0,
                                       comp_kv_ptr, comp_idx_ptr, cidx_off, n_comp_sel,
                                       lw.attn_sink,
                                       &aux.b_rope_cos_f32[rope_idx], &aux.b_rope_sin_f32[rope_idx],
                                       Tg, H, HD, /*rope_dim=*/-Config::ROPE_DIM, /*start_pos=*/0,
                                       attn_scale, 0, 0, kv_off, comp_slot_off, attn_opt_bk16_p,
                                       comp_len_attn);
        } else if (use_mqa_wmma) {
          // Linear aux.b_prefill_kv_stg avoids 128-slot ring overwrite on Tg > 128.
          ops_.sparse_attn_mqa_wmma(*ctx_, b_attn_o_, q_off, b_q_, q_off,
                                    aux.b_prefill_kv_stg, WIN, false, 0,
                                    comp_kv_ptr, comp_idx_ptr, cidx_off, n_comp_sel,
                                    lw.attn_sink, nullptr, nullptr,
                                    Tg, H, HD, /*rope_dim=*/0, /*start_pos=*/0, attn_scale, 0, 0,
                                    0, comp_slot_off);
        } else {
          if (!aux.b_prefill_q_stg) {
            const size_t qbuf_bytes = static_cast<size_t>(max_t_) * H * HD * sizeof(uint16_t);
            aux.b_prefill_q_stg = ctx_->alloc_buffer(qbuf_bytes, true, true);
            aux.b_prefill_o_stg = ctx_->alloc_buffer(qbuf_bytes, true, true);
          }
          const size_t slice_bytes = static_cast<size_t>(Tg) * H * HD * sizeof(uint16_t);
          ctx_->copy_d2d(b_q_, q_off, aux.b_prefill_q_stg, 0, slice_bytes);
          const htr::HrxBuffer* fb_idx_ptr = comp_idx_ptr;
          if (comp_idx_ptr && cidx_off != 0) {
            ctx_->copy_d2d(*comp_idx_ptr, cidx_off, b_comp_idxs_, 0,
                           static_cast<size_t>(Tg) * n_comp_sel * sizeof(int32_t));
            fb_idx_ptr = &b_comp_idxs_;
          }
          ops_.sparse_attn_off(*ctx_, aux.b_prefill_o_stg, 0, aux.b_prefill_q_stg, 0,
                               aux.b_prefill_kv_stg, WIN, false, 0,
                               comp_kv_ptr, fb_idx_ptr, n_comp_sel,
                               lw.attn_sink, Tg, H, HD, /*start_pos=*/0, attn_scale,
                               0, comp_slot_off, 0);
          ctx_->copy_d2d(aux.b_prefill_o_stg, 0, b_attn_o_, q_off, slice_bytes);
        }
        if (parity_fused_g) {
          ops_.q_rope_inplace_loom(*ctx_, b_attn_o_,
                                   aux.b_rope_cos_f32[rope_idx], aux.b_rope_sin_f32[rope_idx],
                                   Tg, H, HD, /*start_pos=*/0, /*inverse=*/true, q_off);
        } else {
          ops_.rope_inplace(*ctx_, b_attn_o_, q_off, b_cos_[rope_idx], Tg, H, HD, Config::ROPE_DIM,
                            0, 1, /*inverse=*/true);
        }
      }

      if (do_prof) pr.attn += prof_ms(*ctx_, pt0);
      dispatch_woa8(htr_, *ctx_, b_oa_, b_attn_o_, lw, b_htr_sx_, b_logits_, total_T);
      if (do_prof) pr.woa += prof_ms(*ctx_, pt0);
      htr_.dense_linear(*ctx_, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_logits_, total_T, true);
      if (do_prof) pr.wob += prof_ms(*ctx_, pt0);

      if (use_fused_mhc && allow_chunked_mhc_b && ops_.can_mhc_post_mixes_pre_chunked(total_T, D, lw.hc_ffn_fn)) {
        ops_.mhc_post_mixes_pre_rmsnorm_chunked(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                                                b_mhc_pmix_, b_mhc_pss_,
                                                b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                                                lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                                b_x_, lw.ffn_norm,
                                                total_T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                                /*sub_is_f32=*/false, nullptr, nullptr, 1.5f, &b_mhc_pre_next_);
      } else if (use_fused_mhc) {
        ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                               b_mhc_pmix_, b_mhc_pss_,
                               b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                               lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                               total_T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                               /*sub_is_f32=*/false);
        ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, total_T, D, Config::RMS_EPS);
      } else {
        ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, total_T, D);
        ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_ffn_fn, total_T, D);
        ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                                 b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                                 total_T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
        ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, total_T, D, Config::RMS_EPS);
      }
      if (do_prof) pr.mhc += prof_ms(*ctx_, pt0);

      static const int npu_sh_min_t_b = []() {
        const char* e = std::getenv("DSV41_NPU_SH_MIN_T");
        return (e && *e) ? std::atoi(e) : 256;
      }();
      const bool use_npu_sh_b = npu_sh_ && npu_sh_->can_run(l, total_T) &&
                                total_T >= npu_sh_min_t_b && htr_.use_iu8_moe_prefill() &&
                                lw.moe.w13.shared_layer_su;
      bool moe_skipped_comb_b = false;
      bool sh_w2_bf16_b = false;
      if (use_npu_sh_b) {
        npu_sh_->launch_async(l, b_x_, total_T);
        if (do_prof) pr.shared += prof_ms(*ctx_, pt0);
        ops_.bf16_linear(*ctx_, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, total_T, E, D, false);
        ops_.router_topk(*ctx_, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                         total_T, E, K, 0, /*route_scale=*/1.0f);
        htr_.moe_routed_prefill(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                                b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                                total_T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
                                /*overwrite_y=*/true);
        if (do_prof) pr.moe += prof_ms(*ctx_, pt0);
        npu_sh_->wait_and_add(l, b_ffn_acc_, total_T);
        if (do_prof) pr.shared += prof_ms(*ctx_, pt0);
      } else {
        ops_.bf16_linear(*ctx_, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, total_T, E, D, false);
        ops_.router_topk(*ctx_, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                         total_T, E, K, 0, /*route_scale=*/1.0f);

        static const bool no_fused_sh_b = env_flag_enabled("DSV41_NO_FUSED_SH");
        static const bool no_msu3_b = env_flag_enabled("DSV41_NO_MULTI_SU");
        static const bool no_comb6_b = []() {
          if (env_flag_enabled("DSV41_NO_MHC_COMB6")) return true;
          const char* e = std::getenv("DSV41_USE_MHC_COMB6");
          if (e && *e) return std::atoi(e) == 0;
          return false;
        }();
        static const bool no_comb6_bf16_b = env_flag_enabled("DSV41_NO_COMB6_BF16");
        const int dedup_max_t_b = htr_.has_moe_dedup() ? (htr_.has_fused_wmma() ? 31 : 48) : 8;
        const bool use_fused_sh_b = !no_fused_sh_b && !f16_parity && total_T >= 128 && INTER <= 3072 &&
                                    htr_.use_iu8_dense() && htr_.has_dense_swiglu_i8() &&
                                    (lw.sh_w2.k4 == 16 || lw.sh_w2.k4 == 20) &&
                                    b_htr_sx_.size() >= static_cast<size_t>(total_T) * static_cast<size_t>(INTER);
        const bool use_msu3_b = !no_msu3_b && use_fused_sh_b && total_T > dedup_max_t_b && total_T <= 16384 &&
                                D == 5120 && htr_.has_multi_su() && htr_.use_iu8_moe_prefill() &&
                                lw.moe.w13.shared_layer_su &&
                                (lw.sh_w1.k4 == 16 || lw.sh_w1.k4 == 20) &&
                                (lw.sh_w3.k4 == 16 || lw.sh_w3.k4 == 20) &&
                                b_htr_sx_.size() >= 2u * static_cast<size_t>(total_T) * static_cast<size_t>(D) &&
                                b_moe_xrot_.size() >= static_cast<size_t>(total_T) * static_cast<size_t>(D);
        const bool want_comb6_b =
            !no_comb6_b && fuse_next_attn && ops_.has_mhc_post_comb6() && total_T > dedup_max_t_b &&
            htr_.moe_prefill_can_skip_combine(lw.moe, b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_, total_T, K) &&
            allow_chunked_mhc_b && ops_.can_mhc_post_mixes_pre_chunked(total_T, D, weights_.layer(l + 1).hc_attn_fn);
        sh_w2_bf16_b = !f16_parity && want_comb6_b && !no_comb6_bf16_b && ops_.has_mhc_post_comb6_bf16();

        if (use_msu3_b) {
          const size_t x_stride = static_cast<size_t>(total_T) * static_cast<size_t>(D);
          htr_.rht128_multi_su_3_i8(*ctx_, b_x_, 0,
                                    lw.sh_w1.su, b_htr_sx_, 0,
                                    lw.sh_w3.su, b_htr_sx_, x_stride,
                                    lw.moe.w13.su, b_moe_xrot_, 0,
                                    total_T, D);
          htr_.dense_linear_prequant_slot(*ctx_, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1, total_T, /*out_bf16=*/true, 0);
          htr_.dense_linear_prequant_slot(*ctx_, b_sh_up_, 0, b_htr_sx_, x_stride, lw.sh_w3, total_T, /*out_bf16=*/true, 1);
          htr_.dense_swiglu_rht128_i8(*ctx_, b_htr_sx_, b_sh_gate_, b_sh_up_, lw.sh_w2.su,
                                      total_T, INTER, Config::SWIGLU_LIMIT);
          htr_.dense_linear_prequant(*ctx_, b_ffn_acc_, 0, b_htr_sx_, lw.sh_w2, total_T, /*out_bf16=*/sh_w2_bf16_b);
        } else if (use_fused_sh_b) {
          htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, total_T, /*out_bf16=*/true);
          htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, total_T, /*out_bf16=*/true);
          htr_.dense_swiglu_rht128_i8(*ctx_, b_htr_sx_, b_sh_gate_, b_sh_up_, lw.sh_w2.su,
                                      total_T, INTER, Config::SWIGLU_LIMIT);
          htr_.dense_linear_prequant(*ctx_, b_ffn_acc_, 0, b_htr_sx_, lw.sh_w2, total_T, /*out_bf16=*/sh_w2_bf16_b);
        } else {
          htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, total_T, false);
          htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, total_T, false);
          ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, total_T, INTER,
                           Config::SWIGLU_LIMIT);
          htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_,
                            total_T, sh_w2_bf16_b);
        }

        if (do_prof) pr.shared += prof_ms(*ctx_, pt0);
        if (total_T <= dedup_max_t_b) {
          htr_.moe_routed_decode(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                                 b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                                 total_T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR);
        } else {
          moe_skipped_comb_b = htr_.moe_routed_prefill(
              *ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
              b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
              total_T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
              /*overwrite_y=*/false, /*skip_combine=*/want_comb6_b,
              /*x_rot_ab_slot=*/use_msu3_b ? 2 : -1);
        }
        if (sh_w2_bf16_b && !moe_skipped_comb_b) {
          throw std::runtime_error("batched prefill: shared expert wrote BF16 but the MoE step added FP32");
        }
      }

      if (fuse_next_attn) {
        if (do_prof) pr.moe += prof_ms(*ctx_, pt0);
        const auto& nlw = weights_.layer(l + 1);
        if (allow_chunked_mhc_b && ops_.can_mhc_post_mixes_pre_chunked(total_T, D, nlw.hc_attn_fn)) {
          ops_.mhc_post_mixes_pre_rmsnorm_chunked(*ctx_, b_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                                                  b_mhc_pmix_, b_mhc_pss_,
                                                  b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_,
                                                  nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                                                  b_x_, nlw.attn_norm,
                                                  total_T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                                  /*sub_is_f32=*/!(moe_skipped_comb_b && sh_w2_bf16_b),
                                                  moe_skipped_comb_b ? &b_moe_out_ : nullptr,
                                                  moe_skipped_comb_b ? &b_topk_w_ : nullptr,
                                                  Config::ROUTED_SCALING_FACTOR,
                                                  &b_mhc_pre_);
        } else {
          ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                                 b_mhc_pmix_, b_mhc_pss_,
                                 b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_,
                                 nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                                 total_T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                 /*sub_is_f32=*/true);
        }
      } else if (ops_.has_mhc_post_f32()) {
        if (do_prof) pr.moe += prof_ms(*ctx_, pt0);
        ops_.mhc_post_f32(*ctx_, b_h_, b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_, total_T, D);
      } else {
        ops_.f32_to_bf16(*ctx_, b_sub_, b_ffn_acc_, static_cast<size_t>(total_T) * D);
        if (do_prof) pr.moe += prof_ms(*ctx_, pt0);
        ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, total_T, D);
      }
      if (do_prof) pr.mhc += prof_ms(*ctx_, pt0);
    }

    if (seed_dspark) {
      for (int g = 0; g < G; ++g) {
        dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(),
                              seq_slot[static_cast<size_t>(g)], seq_len[static_cast<size_t>(g)],
                              0, b_cos_[0], seq_off[static_cast<size_t>(g)]);
      }
    }

    if (out_logits_batch && weights_.head().valid()) {
      const size_t hc_row_bytes = static_cast<size_t>(Config::HC_DIM) * sizeof(uint16_t);
      const size_t pre_row_bytes = static_cast<size_t>(Config::HC_MULT) * sizeof(float);
      for (int g = 0; g < G; ++g) {
        const size_t src_row = static_cast<size_t>(seq_off[static_cast<size_t>(g)] +
                                                   seq_len[static_cast<size_t>(g)] - 1);
        if (src_row != static_cast<size_t>(g)) {
          // src_row > g strictly since every prior prompt has len >= 1; ascending g order is
          // strictly non-overlapping and never overwrites a future src_row.
          ctx_->copy_d2d(b_h_, src_row * hc_row_bytes,
                         b_h_, static_cast<size_t>(g) * hc_row_bytes, hc_row_bytes);
          ctx_->copy_d2d(b_mhc_pre_, src_row * pre_row_bytes,
                         b_mhc_pre_, static_cast<size_t>(g) * pre_row_bytes, pre_row_bytes);
        }
      }
      if (do_prof) { ctx_->sync(); pt0 = std::chrono::steady_clock::now(); }
      ops_.mhc_pre_rmsnorm(*ctx_, b_final_x_, b_h_, b_mhc_pre_, weights_.final_norm(),
                           G, D, Config::RMS_EPS);
      htr_.dense_linear(*ctx_, b_logits_, 0, b_final_x_, 0, weights_.head(),
                        b_htr_sx_, b_logits_, G, /*out_bf16=*/false);
      if (do_prof) {
        pr.head += prof_ms(*ctx_, pt0);
      } else {
        ctx_->sync();
      }
      const auto* lg = static_cast<const float*>(b_logits_.host_ptr());
      for (int g = 0; g < G; ++g) {
        const int b = chunk[static_cast<size_t>(g)];
        std::memcpy(out_logits_batch + static_cast<size_t>(b) * V,
                    lg + static_cast<size_t>(g) * V, static_cast<size_t>(V) * sizeof(float));
      }
    } else {
      ctx_->sync();
    }

    if (do_prof) pr.dump("batch_pf");

    // Release transient prefill-only staging buffers after GPU sync (-32..-289 MiB idle GTT).
    if (aux.b_cand_mask_full) aux.b_cand_mask_full.reset();
    if (aux.b_prefill_q_stg) aux.b_prefill_q_stg.reset();
    if (aux.b_prefill_o_stg) aux.b_prefill_o_stg.reset();

    for (int g = 0; g < G; ++g) {
      slots_[static_cast<size_t>(seq_slot[static_cast<size_t>(g)])].cur_pos =
          seq_len[static_cast<size_t>(g)];
    }
  }
}

void Dsv41Engine::decode_batch(const int* slots, const int32_t* tokens, int B,
                               float* out_logits_batch) {
  decode_batch_impl(slots, tokens, B, out_logits_batch, nullptr);
}

void Dsv41Engine::decode_batch_argmax(const int* slots, const int32_t* tokens, int B,
                                      int32_t* out_ids) {
  decode_batch_impl(slots, tokens, B, nullptr, out_ids, nullptr);
}

void Dsv41Engine::decode_batch_gumbel(const int* slots, const int32_t* tokens,
                                      const HtrW11Kernels::GumbelArgmaxParams* params,
                                      int B, int32_t* out_ids) {
  decode_batch_impl(slots, tokens, B, nullptr, out_ids, params);
}

void Dsv41Engine::decode_batch_impl(const int* slots, const int32_t* tokens, int B,
                                    float* out_logits_batch, int32_t* out_argmax_ids,
                                    const HtrW11Kernels::GumbelArgmaxParams* gumbel_params) {
  if (B <= 0) return;
  if (B > max_seqs_) {
    throw std::runtime_error("Dsv41Engine::decode_batch: B exceeds max_seqs");
  }
  if (B == 1) {
    const int s = slots[0];
    forward_chunk_slot(s, tokens, 1, slot_pos(s),
                       weights_.head().valid(), false, out_logits_batch, {});
    if (out_argmax_ids && weights_.head().valid()) {
      if (gumbel_params) {
        auto& aux1 = get_aux(this);
        std::memcpy(aux1.b_gumbel_params.host_ptr(), gumbel_params, sizeof(*gumbel_params));
        htr_.gumbel_argmax_batch_f32(*ctx_, b_logits_, aux1.b_gumbel_params, aux1.b_argmax_batch,
                                     1, Config::VOCAB_SIZE, Config::VOCAB_SIZE);
        ctx_->sync();
        out_argmax_ids[0] = *static_cast<const int32_t*>(aux1.b_argmax_batch.host_ptr());
      } else {
        out_argmax_ids[0] = argmax_logits();
      }
    }
    return;
  }

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int H = Config::NUM_HEADS;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;
  constexpr int WIN = Config::SLIDING_WINDOW;

  auto& aux = get_aux(this);
  std::vector<int> start_pos(static_cast<size_t>(B));
  std::vector<std::array<int64_t, 4>> tails;
  tails.reserve(static_cast<size_t>(B));

  for (int b = 0; b < B; ++b) {
    const int s = slots[b];
    if (s < 0 || s >= max_seqs_) {
      throw std::runtime_error("Dsv41Engine::decode_batch: slot out of range");
    }
    auto& st = slots_[static_cast<size_t>(s)];
    if (st.cur_pos + 1 > opts_.max_seq_len) {
      throw std::runtime_error("Dsv41Engine::decode_batch: sequence length exceeds max_seq_len");
    }
    start_pos[static_cast<size_t>(b)] = st.cur_pos;
    st.engram_hist.push_back(engram_.ready() ? engram_.compress_token(tokens[b])
                                             : static_cast<int64_t>(tokens[b]));
    tails.push_back(make_tail4(st.engram_hist));
  }

  if (engram_.ready()) {
    engram_.start_read_batch_tails_async(tails.data(), B);
  }

  ctx_->sync();
  weights_.embed().gather_bf16(tokens, B, static_cast<uint16_t*>(b_x_.host_ptr()));
  const auto* emb = static_cast<const uint16_t*>(b_x_.host_ptr());
  auto* h_dst = static_cast<uint16_t*>(b_h_.host_ptr());
  for (int b = 0; b < B; ++b) {
    const uint16_t* row = emb + static_cast<size_t>(b) * D;
    for (int m = 0; m < Config::HC_MULT; ++m) {
      std::memcpy(h_dst + (static_cast<size_t>(b) * Config::HC_MULT + m) * D,
                  row, static_cast<size_t>(D) * sizeof(uint16_t));
    }
  }

  const int n_layers = weights_.loaded_layers();
  const bool eng_on = engram_.ready();
  const bool dsp_on = dspark_ready();
  const int bg_slot = batch_graph_slot(B);
  const char* bg_env = std::getenv("DSV41_DISABLE_BATCH_GRAPH");
  const bool disable_bg = (bg_env && std::atoi(bg_env) != 0);
  const bool use_batch_rope = aux.has_batch_rope && (B <= kMaxBatchGraphB);
  if (use_batch_rope) {
    auto* pos_dst = static_cast<int32_t*>(aux.b_batch_pos.host_ptr());
    for (int b = 0; b < B; ++b) {
      pos_dst[b] = start_pos[static_cast<size_t>(b)];
    }
  }
  const char* ba_env = std::getenv("DSV41_NO_BATCH_ATTN");
  const bool disable_batch_attn = (ba_env && std::atoi(ba_env) != 0);
  const bool use_batch_attn = use_batch_rope &&
                              aux.has_batch_win_scatter &&
                              aux.has_batch_sparse_attn &&
                              !disable_batch_attn;
  const char* bc_env = std::getenv("DSV41_NO_BATCH_COMP");
  const bool disable_batch_comp = (bc_env && std::atoi(bc_env) != 0);
  bool all_kv_have_idx_k = true;
  for (int l = 0; l < n_layers; ++l) {
    if (weights_.layer(l).has_compressor && !weights_.layer(l).has_indexer_kv) {
      all_kv_have_idx_k = false;
      break;
    }
  }
  const bool use_batch_comp = use_batch_attn && !disable_batch_comp && all_kv_have_idx_k;
  if (use_batch_comp) {
    auto* tm = static_cast<BatchTokMeta*>(aux.b_batch_tok_meta.host_ptr());
    for (int b = 0; b < B; ++b) {
      const int pos = start_pos[static_cast<size_t>(b)];
      BatchTokMeta m{};
      m.seq_id = slots[b];
      m.pos = pos;
      m.comp_len_cr2 = pos >> 1;
      m.comp_len_cr1 = pos;
      tm[b] = m;
    }
  }
  const size_t meta_layer_elems = static_cast<size_t>(max_seqs_) * 4u;
  const size_t meta_layer_bytes = meta_layer_elems * sizeof(int32_t);
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  if (use_batch_attn) {
    auto* meta_base = static_cast<int32_t*>(aux.b_batch_attn_meta.host_ptr());
    for (int l = 0; l < n_layers; ++l) {
      const int cr = Config::compress_ratio(l);
      int32_t* lm = meta_base + static_cast<size_t>(l) * meta_layer_elems;
      for (int b = 0; b < B; ++b) {
        const int s = slots[b];
        const int pos = start_pos[static_cast<size_t>(b)];
        int n_comp_sel = 0;
        int use_cids = 0;
        if (cr > 0) {
          const int comp_len = (pos + 1) / cr;
          if (comp_len > 0) {
            if (comp_len <= Config::INDEX_TOPK) {
              n_comp_sel = comp_len;
              use_cids = 0;
            } else {
              n_comp_sel = Config::INDEX_TOPK;
              use_cids = 1;
            }
          }
        }
        lm[b * 4 + 0] = s;
        lm[b * 4 + 1] = pos;
        lm[b * 4 + 2] = n_comp_sel;
        lm[b * 4 + 3] = use_cids;
      }
    }
  }
  const bool use_bg = (bg_slot >= 0) && opts_.use_graph && htr_.has_moe_dedup() &&
                      !LayerProf::get().enabled && !disable_bg;
  bool all_direct_comp = true;
  for (int b = 0; b < B; ++b) {
    if (start_pos[static_cast<size_t>(b)] + 1 > Config::INDEX_TOPK) {
      all_direct_comp = false;
      break;
    }
  }
  const char* sg_env = std::getenv("DSV41_NO_SUPER_GRAPH");
  const bool disable_sg = (sg_env && std::atoi(sg_env) != 0);
  bool exact_comp_layout = false;
  if (n_layers == Config::NUM_LAYERS) {
    exact_comp_layout = true;
    for (int l = 0; l < n_layers; ++l) {
      if (weights_.layer(l).has_compressor != Config::is_kv_source(l)) {
        exact_comp_layout = false;
        break;
      }
    }
  }
  const bool use_super_g = use_bg && use_batch_attn &&
                           (n_layers == Config::NUM_LAYERS) &&
                           exact_comp_layout && all_direct_comp && !disable_sg;
  const char* bmw_env = std::getenv("DSV41_BATCH_MOE_WMMA_MIN_B");
  const int bmw_parsed = (bmw_env && *bmw_env) ? std::atoi(bmw_env) : -1;
  const int batch_moe_wmma_min_b =
      (bmw_parsed > 0) ? bmw_parsed : (htr_.has_fused_wmma() ? 16 : 32);
  const bool use_batch_moe_wmma = htr_.has_moe_dedup() && (B >= batch_moe_wmma_min_b);
  const bool head_valid = weights_.head().valid();
  const bool can_batch_argmax = aux.has_batch_argmax && (aux.mod_rht_rope.handle() != nullptr);
  const bool super_want_argmax = head_valid && can_batch_argmax;

  auto emit_argmax_batch = [&]() {
    hrx_buffer_ref_t refs[2] = {b_logits_.ref(0), aux.b_argmax_batch.ref(0)};
    struct ArgmaxBatchConsts {
      int32_t V;
      int32_t stride_elems;
    } ac{Config::VOCAB_SIZE, Config::VOCAB_SIZE};
    ctx_->dispatch(aux.mod_rht_rope, "htr_w11_argmax_batch_f32",
                   static_cast<uint32_t>(B), 1u, 1u,
                   refs, 2, &ac, sizeof(ac), 256u, 1u, 1u);
  };

  const bool use_fused_mhc = fused_mhc_enabled(ops_);
  auto emit_pre_layer = [&](int l) {
    const auto& lw = weights_.layer(l);
    const bool attn_mhc_ready = use_fused_mhc && (l > 0) && (Config::engram_idx(l) < 0);
    const int ti = dsp_on ? dspark_target_idx(l) : -1;
    if (ti >= 0) {
      dspark_->capture_main_h(*ctx_, b_h_, B, ti);
    }
    const int ei = Config::engram_idx(l);
    if (ei >= 0 && lw.has_engram && eng_on) {
      const auto& ein = (ei == 1) ? aux.b_eng_in_l14 : b_eng_in_;
      htr_.dense_linear(*ctx_, b_eng_kv_, 0, ein, 0, lw.eng_wkv,
                        b_htr_sx_, b_logits_, B, /*out_bf16=*/true);
      ops_.engram_gate_fused(*ctx_, b_h_, b_eng_kv_, lw.eng_xk_w, B, D, Config::RMS_EPS);
    }
    if (!attn_mhc_ready) {
      ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_attn_fn, B, D);
      ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                               b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                               B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
    }
    const auto& prev_pre_db = (l == 0) ? b_mhc_id_pre_ : b_mhc_pre_;
    ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, prev_pre_db, lw.attn_norm, B, D, Config::RMS_EPS);

    static const bool no_msu_f16_q = env_flag_enabled("DSV41_NO_MULTI_SU_F16");
    const size_t x_f16_str_q = static_cast<size_t>(B) * static_cast<size_t>(D) * 2u;
    if (!no_msu_f16_q && htr_.has_multi_su_f16() && D == 5120 && B <= 32 &&
        b_htr_sx_.size() >= 2u * x_f16_str_q) {
      htr_.rht128_multi_su_2_f16(*ctx_, b_x_, 0, lw.wq_a.su, b_htr_sx_, 0, lw.wkv.su, b_htr_sx_, x_f16_str_q, B, D);
      htr_.dense_linear_prequant_f16(*ctx_, b_qr_, 0, b_htr_sx_, 0, lw.wq_a, B, true);
      htr_.dense_linear_prequant_f16(*ctx_, b_kv_, 0, b_htr_sx_, x_f16_str_q, lw.wkv, B, true);
    } else {
      htr_.dense_linear(*ctx_, b_qr_, 0, b_x_, 0, lw.wq_a, b_htr_sx_, b_logits_, B, true);
      htr_.dense_linear(*ctx_, b_kv_, 0, b_x_, 0, lw.wkv, b_htr_sx_, b_logits_, B, true);
    }
    ops_.rmsnorm(*ctx_, b_qr_, 0, b_qr_, 0, lw.q_norm, B, QLR, Config::RMS_EPS);
    htr_.dense_linear(*ctx_, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_logits_, B, true);
    ops_.rmsnorm(*ctx_, b_kv_, 0, b_kv_, 0, lw.kv_norm, B, HD, Config::RMS_EPS);

    const int cr = Config::compress_ratio(l);
    if (lw.has_compressor && cr > 0) {
      if (use_batch_comp && lw.has_indexer_kv) {
        const int kv_src = Config::kv_source_idx(l);
        if (cr == 2) {
          ops_.bf16_linear(*ctx_, b_comp_kv_f32_, 0, b_x_, 0, lw.comp_wkv, 0, B, HD, D, false);
          ops_.bf16_linear(*ctx_, b_comp_sc_f32_, 0, b_x_, 0, lw.comp_wgate, 0, B, HD, D, false);
          ops_.comp_cr2_step_batched(*ctx_, b_comp_lat_,
                                     comp_carry_kv_pool_[static_cast<size_t>(kv_src)],
                                     comp_carry_sc_pool_[static_cast<size_t>(kv_src)],
                                     b_comp_kv_f32_, b_comp_sc_f32_,
                                     lw.comp_norm, aux.b_batch_tok_meta,
                                     B, HD, Config::RMS_EPS);
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0,
                           B, Config::INDEX_HEAD_DIM, HD, true);
          ops_.comp_write_kv_idx_batched(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src)],
                                         idx_k_pool_[static_cast<size_t>(kv_src)],
                                         b_comp_lat_, b_idx_k_tmp_, lw.idx_k_norm, b_cos_[1],
                                         aux.b_batch_tok_meta,
                                         B, 2, 0, comp_kv_cap(kv_src),
                                         HD, Config::INDEX_HEAD_DIM, Config::ROPE_DIM,
                                         Config::RMS_EPS);
        } else {
          ops_.bf16_linear(*ctx_, b_comp_lat_, 0, b_x_, 0, lw.comp_wkv, 0, B, HD, D, true);
          ops_.rmsnorm(*ctx_, b_comp_lat_, 0, b_comp_lat_, 0, lw.comp_norm, B, HD, Config::RMS_EPS);
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0,
                           B, Config::INDEX_HEAD_DIM, HD, true);
          ops_.comp_write_kv_idx_batched(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src)],
                                         idx_k_pool_[static_cast<size_t>(kv_src)],
                                         b_comp_lat_, b_idx_k_tmp_, lw.idx_k_norm, b_cos_[1],
                                         aux.b_batch_tok_meta,
                                         B, 1, 0, comp_kv_cap(kv_src),
                                         HD, Config::INDEX_HEAD_DIM, Config::ROPE_DIM,
                                         Config::RMS_EPS);
        }
      } else if (cr == 1) {
        ops_.bf16_linear(*ctx_, b_comp_lat_, 0, b_x_, 0, lw.comp_wkv, 0, B, HD, D, true);
        ops_.rmsnorm(*ctx_, b_comp_lat_, 0, b_comp_lat_, 0, lw.comp_norm, B, HD, Config::RMS_EPS);
        if (lw.has_indexer_kv) {
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0,
                           B, Config::INDEX_HEAD_DIM, HD, true);
        }
      } else {
        ops_.bf16_linear(*ctx_, b_comp_kv_f32_, 0, b_x_, 0, lw.comp_wkv, 0, B, HD, D, false);
        ops_.bf16_linear(*ctx_, b_comp_sc_f32_, 0, b_x_, 0, lw.comp_wgate, 0, B, HD, D, false);
      }
    }
    if (use_batch_rope) {
      const int rope_idx = (cr == 0) ? 0 : 1;
      dispatch_rope_batch_table(*ctx_, aux.mod_rht_rope,
                                b_q_, aux.b_rope_cos_f32[rope_idx],
                                aux.b_rope_sin_f32[rope_idx], aux.b_batch_pos,
                                B, H, HD, Config::ROPE_DIM, /*inverse=*/0);
      dispatch_rope_batch_table(*ctx_, aux.mod_rht_rope,
                                b_kv_, aux.b_rope_cos_f32[rope_idx],
                                aux.b_rope_sin_f32[rope_idx], aux.b_batch_pos,
                                B, 1, HD, Config::ROPE_DIM, /*inverse=*/0);
      if (use_batch_attn) {
        const size_t meta_off = static_cast<size_t>(l) * meta_layer_bytes;
        dispatch_win_kv_scatter_batch(*ctx_, aux.mod_rht_rope,
                                      b_kv_, win_kv_pool_[static_cast<size_t>(l)],
                                      aux.b_batch_attn_meta, meta_off,
                                      B, HD, WIN);
        if (cr == 0) {
          dispatch_sparse_attn_batch(*ctx_, aux.mod_rht_rope,
                                     b_attn_o_, b_q_,
                                     win_kv_pool_[static_cast<size_t>(l)],
                                     comp_kv_pool_[0], comp_idxs_pool_,
                                     lw.attn_sink, aux.b_batch_attn_meta, meta_off,
                                     B, H, HD, WIN, /*comp_cap=*/0,
                                     Config::INDEX_TOPK, attn_scale);
        }
      }
    }
  };

  auto emit_post_layer = [&](int l, bool graph_capture) {
    const auto& lw = weights_.layer(l);
    if (use_batch_rope) {
      const int cr = Config::compress_ratio(l);
      if (use_batch_attn && cr > 0) {
        const int kv_src = Config::kv_source_idx(l);
        const size_t meta_off = static_cast<size_t>(l) * meta_layer_bytes;
        dispatch_sparse_attn_batch(*ctx_, aux.mod_rht_rope,
                                   b_attn_o_, b_q_,
                                   win_kv_pool_[static_cast<size_t>(l)],
                                   comp_kv_pool_[static_cast<size_t>(kv_src)],
                                   comp_idxs_pool_,
                                   lw.attn_sink, aux.b_batch_attn_meta, meta_off,
                                   B, H, HD, WIN, comp_kv_cap(kv_src),
                                   Config::INDEX_TOPK, attn_scale);
      }
      const int rope_idx = (cr == 0) ? 0 : 1;
      dispatch_rope_batch_table(*ctx_, aux.mod_rht_rope,
                                b_attn_o_, aux.b_rope_cos_f32[rope_idx],
                                aux.b_rope_sin_f32[rope_idx], aux.b_batch_pos,
                                B, H, HD, Config::ROPE_DIM, /*inverse=*/1);
    }
    dispatch_woa8(htr_, *ctx_, b_oa_, b_attn_o_, lw, b_htr_sx_, b_logits_, B);
    htr_.dense_linear(*ctx_, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_logits_, B, true);
    if (use_fused_mhc) {
      ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                             b_mhc_pmix_, b_mhc_pss_,
                             b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                             lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                             B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                             /*sub_is_f32=*/false);
    } else {
      ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, B, D);
      ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_ffn_fn, B, D);
      ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                               b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                               B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
    }
    ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, B, D, Config::RMS_EPS);

    ops_.bf16_linear(*ctx_, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, B, E, D, false);
    ops_.router_topk(*ctx_, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                     B, E, K, 0, /*route_scale=*/1.0f);

    static const bool no_msu_f16_b = env_flag_enabled("DSV41_NO_MULTI_SU_F16");
    const bool use_moe_wmma_b = use_batch_moe_wmma || (!graph_capture && B > (htr_.has_moe_dedup() ? 48 : 8));
    const size_t x_f16_str_b = static_cast<size_t>(B) * static_cast<size_t>(D) * 2u;
    const bool use_msu3_f16_b = !use_moe_wmma_b && !no_msu_f16_b && htr_.has_multi_su_f16() &&
                                D == 5120 && lw.moe.w13.shared_layer_su && 
                                B <= 32 && b_htr_sx_.size() >= 2u * x_f16_str_b && b_moe_xrot_.size() >= x_f16_str_b;
    if (use_msu3_f16_b) {
      htr_.rht128_multi_su_3_f16(*ctx_, b_x_, 0,
                                 lw.sh_w1.su, b_htr_sx_, 0,
                                 lw.sh_w3.su, b_htr_sx_, x_f16_str_b,
                                 lw.moe.w13.su, b_moe_xrot_, 0, B, D);
      htr_.dense_linear_prequant_f16(*ctx_, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1, B, false);
      htr_.dense_linear_prequant_f16(*ctx_, b_sh_up_, 0, b_htr_sx_, x_f16_str_b, lw.sh_w3, B, false);
    } else {
      htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, B, false);
      htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, B, false);
    }
    ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, B, INTER, Config::SWIGLU_LIMIT);
    htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, B, false);

    if (use_moe_wmma_b) {
      htr_.moe_routed_prefill(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                              b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                              B, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR);
    } else {
      htr_.moe_routed_decode(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                             b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                             B, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
                             /*skip_rht_x=*/use_msu3_f16_b);
    }

    const bool fuse_next_attn = use_fused_mhc && (l + 1 < n_layers) && (Config::engram_idx(l + 1) < 0);
    if (fuse_next_attn) {
      const auto& nlw = weights_.layer(l + 1);
      ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                             b_mhc_pmix_, b_mhc_pss_,
                             b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_,
                             nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                             B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                             /*sub_is_f32=*/true);
    } else if (ops_.has_mhc_post_f32()) {
      ops_.mhc_post_f32(*ctx_, b_h_, b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_, B, D);
    } else {
      ops_.f32_to_bf16(*ctx_, b_sub_, b_ffn_acc_, static_cast<size_t>(B) * D);
      ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, B, D);
    }

    if (graph_capture && l == n_layers - 1 && head_valid) {
      ops_.mhc_pre_rmsnorm(*ctx_, b_final_x_, b_h_, b_mhc_pre_, weights_.final_norm(), B, D, Config::RMS_EPS);
      htr_.dense_linear(*ctx_, b_logits_, 0, b_final_x_, 0, weights_.head(),
                        b_htr_sx_, b_logits_, B, /*out_bf16=*/false);
    }
  };

  auto run_host_layer = [&](int l) {
    const auto& lw = weights_.layer(l);
    const int cr = Config::compress_ratio(l);
    const int rope_idx = (cr == 0) ? 0 : 1;
    for (int b = 0; b < B; ++b) {
      if (use_batch_attn && cr == 0) break;
      const int s = slots[b];
      const int pos = start_pos[static_cast<size_t>(b)];
      const int comp_len_pre = (cr > 0) ? ((pos + 1) / cr) : 0;
      const bool need_host_comp = lw.has_compressor && !(use_batch_comp && lw.has_indexer_kv);
      if (use_batch_attn && !need_host_comp &&
          !(comp_len_pre > Config::INDEX_TOPK && lw.has_indexer)) {
        continue;
      }

      const size_t q_off = static_cast<size_t>(b) * H * HD * sizeof(uint16_t);
      const size_t kv_off = static_cast<size_t>(b) * HD * sizeof(uint16_t);
      const size_t x_off = static_cast<size_t>(b) * D * sizeof(uint16_t);
      const size_t qr_off = static_cast<size_t>(b) * QLR * sizeof(uint16_t);
      const size_t win_slot_off = static_cast<size_t>(s) * win_kv_slot_bytes();

      if (!use_batch_rope) {
        ops_.rope_inplace(*ctx_, b_q_, q_off, b_cos_[rope_idx], 1, H, HD, Config::ROPE_DIM,
                          pos, 1, /*inverse=*/false);
        ops_.rope_inplace(*ctx_, b_kv_, kv_off, b_cos_[rope_idx], 1, 1, HD, Config::ROPE_DIM,
                          pos, 1, /*inverse=*/false);
      }
      if (!use_batch_attn) {
        ctx_->copy_d2d(b_kv_, kv_off, win_kv_pool_[static_cast<size_t>(l)],
                       win_slot_off + static_cast<size_t>(pos & (WIN - 1)) * HD * sizeof(uint16_t),
                       static_cast<size_t>(HD) * sizeof(uint16_t));
      }

      const htr::HrxBuffer* comp_kv_ptr = nullptr;
      const htr::HrxBuffer* comp_idx_ptr = nullptr;
      size_t comp_slot_off = 0;
      size_t cidx_off = 0;
      int n_comp_sel = 0;

      if (cr > 0) {
        const int kv_src = Config::kv_source_idx(l);
        const int comp_len = comp_len_pre;
        comp_slot_off = static_cast<size_t>(s) * comp_kv_slot_bytes(kv_src);
        const size_t idx_k_slot_off = static_cast<size_t>(s) * idx_k_slot_bytes(kv_src);
        const size_t carry_slot_off = static_cast<size_t>(s) * comp_carry_slot_bytes();
        comp_kv_ptr = &comp_kv_pool_[static_cast<size_t>(kv_src)];

        int lat_count = 0;
        const int lat_slot = pos / cr;

        if (need_host_comp) {
          if (cr == 1) {
            lat_count = 1;
          } else {
            const size_t vec_bytes = static_cast<size_t>(HD) * sizeof(float);
            const size_t comp_row_off = static_cast<size_t>(b) * vec_bytes;
            if ((pos & 1) == 0) {
              const int rslot = (pos >> 1) & (kCarryRingSlots - 1);
              ctx_->copy_d2d(b_comp_kv_f32_, comp_row_off,
                             comp_carry_kv_pool_[static_cast<size_t>(kv_src)], carry_slot_off, vec_bytes);
              ctx_->copy_d2d(b_comp_sc_f32_, comp_row_off,
                             comp_carry_sc_pool_[static_cast<size_t>(kv_src)], carry_slot_off, vec_bytes);
              ctx_->copy_d2d(b_comp_kv_f32_, comp_row_off,
                             aux.carry_kv_ring[static_cast<size_t>(s)][static_cast<size_t>(kv_src)],
                             static_cast<size_t>(rslot) * vec_bytes, vec_bytes);
              ctx_->copy_d2d(b_comp_sc_f32_, comp_row_off,
                             aux.carry_sc_ring[static_cast<size_t>(s)][static_cast<size_t>(kv_src)],
                             static_cast<size_t>(rslot) * vec_bytes, vec_bytes);
              aux.carry_ring_pos[static_cast<size_t>(s)][static_cast<size_t>(rslot)] = pos;
            } else {
              if (b > 0) {
                ctx_->copy_d2d(b_comp_kv_f32_, comp_row_off, b_comp_kv_f32_, 0, vec_bytes);
                ctx_->copy_d2d(b_comp_sc_f32_, comp_row_off, b_comp_sc_f32_, 0, vec_bytes);
              }
              ops_.compressor_pool2_batch(*ctx_, b_comp_lat_, 0, b_comp_kv_f32_, b_comp_sc_f32_,
                                          comp_carry_kv_pool_[static_cast<size_t>(kv_src)],
                                          comp_carry_sc_pool_[static_cast<size_t>(kv_src)],
                                          lw.comp_norm, 1, 1, HD, Config::RMS_EPS,
                                          carry_slot_off);
              lat_count = 1;
            }
          }

          if (lat_count > 0) {
            const size_t comp_lat_off =
                (cr == 1) ? static_cast<size_t>(b) * HD * sizeof(uint16_t) : 0;
            ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src)],
                               comp_slot_off + static_cast<size_t>(lat_slot) * Config::COMP_KV_SLOT_BYTES,
                               b_comp_lat_, comp_lat_off, b_cos_[1], 1, HD, lat_slot * cr, cr);
            if (lw.has_indexer_kv) {
              size_t idx_k_off = 0;
              if (cr == 1) {
                idx_k_off = static_cast<size_t>(b) * Config::INDEX_HEAD_DIM * sizeof(uint16_t);
              } else {
                ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0,
                                 1, Config::INDEX_HEAD_DIM, HD, true);
              }
              ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src)],
                                            idx_k_slot_off + static_cast<size_t>(lat_slot) * Config::IDX_K_SLOT_BYTES,
                                            b_idx_k_tmp_, idx_k_off, lw.idx_k_norm, b_cos_[1],
                                            1, lat_slot * cr, cr, Config::RMS_EPS);
            }
          }
        }

        if (comp_len > 0) {
          if (comp_len <= Config::INDEX_TOPK) {
            n_comp_sel = comp_len;
            comp_idx_ptr = &aux.comp_iota;
            cidx_off = 0;
          } else {
            n_comp_sel = Config::INDEX_TOPK;
            comp_idx_ptr = &comp_idxs_pool_;
            cidx_off = static_cast<size_t>(s) * Config::INDEX_TOPK * sizeof(int32_t);
            if (lw.has_indexer) {
              ops_.bf16_linear(*ctx_, b_idx_q_, 0, b_qr_, qr_off, lw.idx_wq_b_bf16, 0,
                               1, Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, QLR, true);
              ops_.bf16_linear(*ctx_, b_idx_w_, 0, b_x_, x_off, lw.idx_weights_proj, 0,
                               1, Config::INDEX_N_HEADS, D, false);
              ops_.rope_inplace(*ctx_, b_idx_q_, 0, b_cos_[1],
                                1, Config::INDEX_N_HEADS, Config::INDEX_HEAD_DIM, Config::ROPE_DIM,
                                pos, 1, /*inverse=*/false);
              const bool cm_active =
                  (comp_len > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
              const bool use_cm = cm_active && (l > Config::CANDIDATE_SOURCE_LAYER);
              const bool make_cm = cm_active && (l == Config::CANDIDATE_SOURCE_LAYER);
              const auto& cm_buf = aux.cand_mask[static_cast<size_t>(s)];
              ops_.indexer_scores(*ctx_, b_idx_scores_, b_idx_q_,
                                  idx_k_pool_[static_cast<size_t>(kv_src)], b_idx_w_,
                                  use_cm ? &cm_buf : nullptr, 1, comp_len, pos, cr,
                                  idx_k_slot_off);
              if (make_cm) {
                ops_.select_candidate_blocks(*ctx_, cm_buf, b_idx_scores_,
                                             1, comp_len, pos, cr,
                                             Config::CANDIDATE_TOPK_BLOCKS,
                                             Config::CANDIDATE_BLOCK_SIZE);
              }
              ops_.indexer_topk_causal(*ctx_, comp_idxs_pool_, b_idx_scores_,
                                       1, comp_len, n_comp_sel, pos, cr, cidx_off);
            }
          }
        }
      }

      if (!use_batch_attn) {
        ops_.sparse_attn_off(*ctx_, b_attn_o_, q_off, b_q_, q_off,
                             win_kv_pool_[static_cast<size_t>(l)], WIN, true, 0,
                             comp_kv_ptr, comp_idx_ptr, n_comp_sel,
                             lw.attn_sink, 1, H, HD, pos, attn_scale,
                             win_slot_off, comp_slot_off, cidx_off);
        if (!use_batch_rope) {
          ops_.rope_inplace(*ctx_, b_attn_o_, q_off, b_cos_[rope_idx], 1, H, HD, Config::ROPE_DIM,
                            pos, 1, /*inverse=*/true);
        }
      }
    }
  };

  GraphSetT* active_bg = nullptr;
  if (use_bg) {
    const uint16_t bg_flags = static_cast<uint16_t>(
        (eng_on ? 1u : 0u) |
        (dsp_on ? 2u : 0u) |
        (use_batch_attn ? 4u : 0u) |
        (use_batch_comp ? 8u : 0u) |
        (use_batch_moe_wmma ? 16u : 0u) |
        (use_super_g ? 32u : 0u) |
        (head_valid ? 64u : 0u) |
        (super_want_argmax ? 128u : 0u));
    EngineAux::BatchGraphKey bg_key{bg_slot, n_layers, bg_flags};
    auto& gs = aux.get_batch_graph(bg_key);
    active_bg = &gs;
    const bool cfg_match = (gs.layers == n_layers && gs.engram == eng_on &&
                            gs.dspark == dsp_on && gs.batch_attn == use_batch_attn &&
                            gs.batch_comp == use_batch_comp &&
                            gs.batch_moe_wmma == use_batch_moe_wmma);
    if (!cfg_match) {
      gs.ready = false;
      gs.has_super_g = false;
      gs.layers = n_layers;
      gs.engram = eng_on;
      gs.dspark = dsp_on;
      gs.batch_attn = use_batch_attn;
      gs.batch_comp = use_batch_comp;
      gs.batch_moe_wmma = use_batch_moe_wmma;
    }

    if (use_super_g) {
      if (!gs.has_super_g || gs.super_has_head != head_valid ||
          gs.super_has_argmax != super_want_argmax) {
        auto capture_seg = [&](int idx, auto&& fn) {
          auto& g = gs.super_g[static_cast<size_t>(idx)];
          g.begin(ctx_->gpu());
          {
            CaptureGuard cg(*ctx_, &g);
            fn();
          }
          g.instantiate(ctx_->compute_queue());
        };
        if (use_batch_comp) {
          // 3 unbroken segments: L00 | L01..L13 | L14..L39 + head (+ argmax_batch).
          capture_seg(0, [&]() {
            emit_pre_layer(0);
            emit_post_layer(0, true);
          });
          capture_seg(1, [&]() {
            for (int l = 1; l <= 13; ++l) {
              emit_pre_layer(l);
              emit_post_layer(l, true);
            }
          });
          capture_seg(2, [&]() {
            for (int l = 14; l < n_layers; ++l) {
              emit_pre_layer(l);
              emit_post_layer(l, true);
            }
            if (super_want_argmax) {
              emit_argmax_batch();
            }
          });
        } else {
          // Fallback 7-segment path when DSV41_NO_BATCH_COMP=1.
          capture_seg(0, [&]() {
            emit_pre_layer(0);
            emit_post_layer(0, true);
          });
          capture_seg(1, [&]() {
            emit_pre_layer(1);
            emit_post_layer(1, true);
            emit_pre_layer(2);
          });
          capture_seg(2, [&]() {
            emit_post_layer(2, true);
            for (int l = 3; l <= 7; ++l) {
              emit_pre_layer(l);
              emit_post_layer(l, true);
            }
            emit_pre_layer(8);
          });
          capture_seg(3, [&]() {
            emit_post_layer(8, true);
            for (int l = 9; l <= 13; ++l) {
              emit_pre_layer(l);
              emit_post_layer(l, true);
            }
          });
          capture_seg(4, [&]() {
            emit_pre_layer(14);
          });
          capture_seg(5, [&]() {
            emit_post_layer(14, true);
            for (int l = 15; l <= 19; ++l) {
              emit_pre_layer(l);
              emit_post_layer(l, true);
            }
            emit_pre_layer(20);
          });
          capture_seg(6, [&]() {
            emit_post_layer(20, true);
            for (int l = 21; l < n_layers; ++l) {
              emit_pre_layer(l);
              emit_post_layer(l, true);
            }
            if (super_want_argmax) {
              emit_argmax_batch();
            }
          });
        }
        gs.has_super_g = true;
        gs.super_has_head = head_valid;
        gs.super_has_argmax = super_want_argmax;
        std::printf("[SUPER_GRAPH] captured %d segments for B=%d (batch_comp=%s head=%s argmax=%s moe_wmma=%s)\n",
                    use_batch_comp ? 3 : 7, B, use_batch_comp ? "ON" : "OFF",
                    head_valid ? "ON" : "OFF", super_want_argmax ? "ON" : "OFF",
                    use_batch_moe_wmma ? "ON" : "OFF");
      }
    } else if (!gs.ready) {
      for (int l = 0; l < n_layers; ++l) {
        {
          auto& g = gs.pre_g[static_cast<size_t>(l)];
          g.begin(ctx_->gpu());
          {
            CaptureGuard cg(*ctx_, &g);
            emit_pre_layer(l);
          }
          g.instantiate(ctx_->compute_queue());
        }
        {
          auto& g = gs.post_g[static_cast<size_t>(l)];
          g.begin(ctx_->gpu());
          {
            CaptureGuard cg(*ctx_, &g);
            emit_post_layer(l, true);
          }
          g.instantiate(ctx_->compute_queue());
        }
      }
      gs.ready = true;
    }
  }

  if (use_super_g) {
    auto& sg = active_bg->super_g;
    if (use_batch_comp) {
      // 3-segment replay: L00 | L01..L13 | L14..L39 + head (+ argmax_batch)
      sg[0].launch(ctx_->stream());
      if (eng_on && weights_.layer(1).has_engram) {
        ctx_->flush(); // Submit sg[0] before blocking on Engram L1 SSD I/O
        const auto& rows0 = engram_.wait_and_get(0);
        if (!engram_.last_used_direct(0)) {
          std::memcpy(b_eng_in_.host_ptr(), rows0.data(), rows0.size() * sizeof(uint16_t));
        }
      }
      sg[1].launch(ctx_->stream());
      if (eng_on && weights_.layer(14).has_engram) {
        ctx_->flush(); // Submit sg[1] before blocking on Engram L14 SSD I/O
        const auto& rows1 = engram_.wait_and_get(1);
        if (!engram_.last_used_direct(1)) {
          std::memcpy(aux.b_eng_in_l14.host_ptr(), rows1.data(), rows1.size() * sizeof(uint16_t));
        }
      }
      sg[2].launch(ctx_->stream());
    } else {
      // super_g[0]: L00 (overlaps with Engram L1 async I/O)
      sg[0].launch(ctx_->stream());
      if (eng_on && weights_.layer(1).has_engram) {
        const auto& rows0 = engram_.wait_and_get(0);
        if (!engram_.last_used_direct(0)) {
          std::memcpy(b_eng_in_.host_ptr(), rows0.data(), rows0.size() * sizeof(uint16_t));
        }
      }
      // super_g[1]: L01 (Engram L1) + L02_pre
      sg[1].launch(ctx_->stream());
      run_host_layer(2);
      // super_g[2]: L02_post + L03..L07 + L08_pre
      sg[2].launch(ctx_->stream());
      run_host_layer(8);
      // super_g[3]: L08_post + L09..L13 (overlaps with Engram L14 async I/O)
      sg[3].launch(ctx_->stream());
      if (eng_on && weights_.layer(14).has_engram) {
        const auto& rows1 = engram_.wait_and_get(1);
        if (!engram_.last_used_direct(1)) {
          std::memcpy(aux.b_eng_in_l14.host_ptr(), rows1.data(), rows1.size() * sizeof(uint16_t));
        }
      }
      // super_g[4]: L14_pre (Engram L14)
      sg[4].launch(ctx_->stream());
      run_host_layer(14);
      // super_g[5]: L14_post + L15..L19 + L20_pre
      sg[5].launch(ctx_->stream());
      run_host_layer(20);
      // super_g[6]: L20_post + L21..L39 + head (+ argmax_batch)
      sg[6].launch(ctx_->stream());
    }
  } else {
    for (int l = 0; l < n_layers; ++l) {
      const auto& lw = weights_.layer(l);
      const int ei = Config::engram_idx(l);
      if (ei >= 0 && lw.has_engram && eng_on) {
        ctx_->flush(); // Submit prior GPU layers before blocking on Engram SSD I/O
        const auto& rows_bf16 = engram_.wait_and_get(ei);
        const auto& ein = (ei == 1) ? aux.b_eng_in_l14 : b_eng_in_;
        if (!engram_.last_used_direct(ei)) {
          std::memcpy(ein.host_ptr(), rows_bf16.data(), rows_bf16.size() * sizeof(uint16_t));
        }
      }
      if (use_bg) {
        active_bg->pre_g[static_cast<size_t>(l)].launch(ctx_->stream());
      } else {
        emit_pre_layer(l);
      }
      run_host_layer(l);
      if (use_bg) {
        active_bg->post_g[static_cast<size_t>(l)].launch(ctx_->stream());
      } else {
        emit_post_layer(l, false);
      }
    }
  }

  if (dsp_on && n_layers > Config::DSPARK_TARGET_LAYERS[2]) {
    for (int b = 0; b < B; ++b) {
      dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(),
                            slots[b], 1, start_pos[static_cast<size_t>(b)], b_cos_[0], b);
    }
  }

  const bool want_head = (out_logits_batch != nullptr || out_argmax_ids != nullptr) && head_valid;
  if (want_head) {
    if (!use_bg) {
      ops_.mhc_pre_rmsnorm(*ctx_, b_final_x_, b_h_, b_mhc_pre_, weights_.final_norm(), B, D, Config::RMS_EPS);
      htr_.dense_linear(*ctx_, b_logits_, 0, b_final_x_, 0, weights_.head(),
                        b_htr_sx_, b_logits_, B, /*out_bf16=*/false);
    }
    if (out_argmax_ids != nullptr && out_logits_batch == nullptr && gumbel_params != nullptr) {
      std::memcpy(aux.b_gumbel_params.host_ptr(), gumbel_params,
                  static_cast<size_t>(B) * sizeof(HtrW11Kernels::GumbelArgmaxParams));
      htr_.gumbel_argmax_batch_f32(*ctx_, b_logits_, aux.b_gumbel_params, aux.b_argmax_batch,
                                   B, Config::VOCAB_SIZE, Config::VOCAB_SIZE);
      ctx_->sync();
      std::memcpy(out_argmax_ids, aux.b_argmax_batch.host_ptr(),
                  static_cast<size_t>(B) * sizeof(int32_t));
    } else if (out_argmax_ids != nullptr && out_logits_batch == nullptr) {
      if (!(use_super_g && super_want_argmax)) {
        if (!can_batch_argmax) {
          throw std::runtime_error(
              "Dsv41Engine::decode_batch_argmax: htr_w11_argmax_batch_f32 not available in htr_w11_rht128.hsaco");
        }
        emit_argmax_batch();
      }
      ctx_->sync();
      std::memcpy(out_argmax_ids, aux.b_argmax_batch.host_ptr(),
                  static_cast<size_t>(B) * sizeof(int32_t));
    } else if (out_logits_batch != nullptr) {
      ctx_->sync();
      std::memcpy(out_logits_batch, b_logits_.host_ptr(),
                  static_cast<size_t>(B) * Config::VOCAB_SIZE * sizeof(float));
    } else {
      ctx_->sync();
    }
  } else {
    ctx_->sync();
  }

  for (int b = 0; b < B; ++b) {
    slots_[static_cast<size_t>(slots[b])].cur_pos = start_pos[static_cast<size_t>(b)] + 1;
  }
}

void Dsv41Engine::verify_slot(int slot, const int32_t* tokens, int K_plus_1, float* out_logits_k1,
                              bool defer_dspark_seed) {
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::verify_slot: slot out of range");
  }
  if (K_plus_1 < 1 || K_plus_1 > 48) {
    throw std::runtime_error("Dsv41Engine::verify_slot: K_plus_1 must be in [1, 48]");
  }
  const int sp = slot_pos(slot);
  auto& aux = get_aux(this);
  if (static_cast<size_t>(slot) >= aux.verify_batch_row_off.size()) {
    aux.verify_batch_row_off.resize(static_cast<size_t>(max_seqs_), 0);
  }
  aux.verify_batch_row_off[static_cast<size_t>(slot)] = 0;
  if (K_plus_1 > 1 && sp + K_plus_1 > Config::SLIDING_WINDOW &&
      static_cast<size_t>(slot) < aux.verify_win_bak.size()) {
    // Async GPU D2D backup of overwritten ring rows — zero ctx_->sync() & zero CPU uncached UMA reads
    auto& bak = aux.verify_win_bak[static_cast<size_t>(slot)];
    const int n_layers = weights_.loaded_layers();
    constexpr int WIN = Config::SLIDING_WINDOW;
    constexpr int HD = Config::HEAD_DIM;
    const size_t row_bytes = static_cast<size_t>(HD) * sizeof(uint16_t);
    const int need_cap = std::max(16, K_plus_1);
    if (!bak.b_data || bak.cap_k < K_plus_1) {
      bak.cap_k = need_cap;
      bak.b_data = ctx_->alloc_buffer(
          static_cast<size_t>(n_layers) * static_cast<size_t>(bak.cap_k) * row_bytes, true, true);
    }
    bak.start_pos = sp;
    bak.count = K_plus_1;
    const size_t win_slot_off = static_cast<size_t>(slot) * win_kv_slot_bytes();
    const int first_j = (sp < WIN) ? (WIN - sp) : 0;
    const int n_copy = K_plus_1 - first_j;
    if (n_copy > 0) {
      const int r0 = (sp + first_j) & (WIN - 1);
      const int seg1 = std::min(n_copy, WIN - r0);
      const int seg2 = n_copy - seg1;
      for (int l = 0; l < n_layers; ++l) {
        const size_t l_dst_base =
            (static_cast<size_t>(l) * static_cast<size_t>(bak.cap_k) + static_cast<size_t>(first_j)) * row_bytes;
        ctx_->copy_d2d(win_kv_pool_[static_cast<size_t>(l)],
                       win_slot_off + static_cast<size_t>(r0) * row_bytes,
                       bak.b_data, l_dst_base,
                       static_cast<size_t>(seg1) * row_bytes);
        if (seg2 > 0) {
          ctx_->copy_d2d(win_kv_pool_[static_cast<size_t>(l)],
                         win_slot_off,
                         bak.b_data, l_dst_base + static_cast<size_t>(seg1) * row_bytes,
                         static_cast<size_t>(seg2) * row_bytes);
        }
      }
    }
  } else if (static_cast<size_t>(slot) < aux.verify_win_bak.size()) {
    aux.verify_win_bak[static_cast<size_t>(slot)].count = 0;
  }
  struct DeferGuard {
    bool& flag;
    bool prev;
    ~DeferGuard() { flag = prev; }
  } dg{aux.defer_dspark_seed, aux.defer_dspark_seed};
  aux.defer_dspark_seed = defer_dspark_seed;
  forward_chunk_slot(slot, tokens, K_plus_1, slot_pos(slot),
                     true, true, out_logits_k1, {});
}

int Dsv41Engine::dspark_draft_slot(int slot, int32_t last_tok, int K,
                                   int32_t* draft_toks, float* draft_conf) {
  if (!dspark_ready() || K <= 0) return 0;
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::dspark_draft_slot: slot out of range");
  }
  const int main_pos = slot_pos(slot) - 1;
  return dspark_->draft_slot(*ctx_, ops_, htr_, weights_, slot, last_tok, main_pos,
                             std::min(K, Config::DSPARK_BLOCK_SIZE), b_cos_[0],
                             draft_toks, draft_conf);
}

int Dsv41Engine::dspark_draft_slot_dice(int slot, int32_t last_tok, int K,
                                        const htr::SamplingParams& sp,
                                        uint32_t seed_lo, uint32_t seed_hi, uint32_t draft_pos0,
                                        htr::SparseProbs& probs, htr::SamplerScratch& scratch,
                                        int32_t* draft_toks, float* draft_conf,
                                        uint32_t branch_id) {
  if (!dspark_ready() || K <= 0) return 0;
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::dspark_draft_slot_dice: slot out of range");
  }
  const int main_pos = slot_pos(slot) - 1;
  return dspark_->draft_slot_dice(*ctx_, ops_, htr_, weights_, slot, last_tok, main_pos,
                                  std::min(K, Config::DSPARK_BLOCK_SIZE), b_cos_[0],
                                  sp, seed_lo, seed_hi, draft_pos0, probs, scratch,
                                  draft_toks, draft_conf, branch_id);
}

void Dsv41Engine::dspark_seed_after_verify(int slot, int accepted_plus_1) {
  if (!dspark_ready() || accepted_plus_1 <= 0) return;
  if (slot < 0 || slot >= max_seqs_) return;
  auto& aux = get_aux(this);
  const int row_off = (static_cast<size_t>(slot) < aux.verify_batch_row_off.size())
                          ? aux.verify_batch_row_off[static_cast<size_t>(slot)]
                          : 0;
  // #75: Seed ONLY the accepted+1 committed tokens (saves streaming rejected drafts through 43.3 MB main_proj+wkv).
  const int start_pos = std::max(0, slot_pos(slot) - accepted_plus_1);
  dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(),
                        slot, accepted_plus_1, start_pos, b_cos_[0], row_off);
}

void Dsv41Engine::dspark_note_emitted_token(int slot, int32_t tok) {
  if (!dspark_ready()) return;
  dspark_->note_emitted_token(slot, tok);
}

void Dsv41Engine::verify_batch(const int* slots, const int32_t* const* toks, const int* lens,
                               int B, float* out_logits, bool defer_dspark_seed) {
  if (B <= 0 || !slots || !toks || !lens) return;
  constexpr int V = Config::VOCAB_SIZE;
  if (B == 1) {
    verify_slot(slots[0], toks[0], lens[0], out_logits, defer_dspark_seed);
    return;
  }

  int total_T = 0;
  std::vector<int> row_off(static_cast<size_t>(B), 0);
  std::vector<int> start_pos(static_cast<size_t>(B), 0);
  bool any_cm_active = false;
  for (int b = 0; b < B; ++b) {
    const int sl = slots[b];
    const int Tb = lens[b];
    if (sl < 0 || sl >= max_seqs_) {
      throw std::runtime_error("Dsv41Engine::verify_batch: slot out of range");
    }
    if (Tb < 1 || Tb > 48) {
      throw std::runtime_error("Dsv41Engine::verify_batch: lens[b] must be in [1, 48]");
    }
    const int sp = slot_pos(sl);
    if (sp + Tb > opts_.max_seq_len) {
      throw std::runtime_error("Dsv41Engine::verify_batch: sequence exceeds max_seq_len");
    }
    row_off[static_cast<size_t>(b)] = total_T;
    start_pos[static_cast<size_t>(b)] = sp;
    total_T += Tb;
    if ((sp + Tb) > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE) {
      any_cm_active = true;
    }
  }

  static const bool no_fused_vb = env_flag_enabled("DSV41_NO_FUSED_VERIFY_BATCH");
  const int n_layers = weights_.loaded_layers();
  if (no_fused_vb || total_T > 48 || total_T > max_t_ || any_cm_active || !weights_.head().valid()) {
    int roff = 0;
    for (int b = 0; b < B; ++b) {
      float* dst = out_logits ? (out_logits + static_cast<size_t>(roff) * V) : nullptr;
      verify_slot(slots[b], toks[b], lens[b], dst, defer_dspark_seed);
      roff += lens[b];
    }
    return;
  }

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int H = Config::NUM_HEADS;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int WIN = Config::SLIDING_WINDOW;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  auto& aux = get_aux(this);
  if (aux.verify_batch_row_off.size() < static_cast<size_t>(max_seqs_)) {
    aux.verify_batch_row_off.resize(static_cast<size_t>(max_seqs_), 0);
  }

  const size_t win_row_bytes = static_cast<size_t>(HD) * sizeof(uint16_t);
  for (int b = 0; b < B; ++b) {
    const int sl = slots[b];
    const int Tb = lens[b];
    const int sp = start_pos[static_cast<size_t>(b)];
    aux.verify_batch_row_off[static_cast<size_t>(sl)] = row_off[static_cast<size_t>(b)];
    if (Tb > 1 && sp + Tb > WIN && static_cast<size_t>(sl) < aux.verify_win_bak.size()) {
      auto& bak = aux.verify_win_bak[static_cast<size_t>(sl)];
      const int need_cap = std::max(16, Tb);
      if (!bak.b_data || bak.cap_k < Tb) {
        bak.cap_k = need_cap;
        bak.b_data = ctx_->alloc_buffer(
            static_cast<size_t>(n_layers) * static_cast<size_t>(bak.cap_k) * win_row_bytes, true, true);
      }
      bak.start_pos = sp;
      bak.count = Tb;
      const size_t win_slot_off = static_cast<size_t>(sl) * win_kv_slot_bytes();
      const int first_j = (sp < WIN) ? (WIN - sp) : 0;
      const int n_copy = Tb - first_j;
      if (n_copy > 0) {
        const int r0 = (sp + first_j) & (WIN - 1);
        const int seg1 = std::min(n_copy, WIN - r0);
        const int seg2 = n_copy - seg1;
        for (int l = 0; l < n_layers; ++l) {
          const size_t l_dst_base =
              (static_cast<size_t>(l) * static_cast<size_t>(bak.cap_k) + static_cast<size_t>(first_j)) * win_row_bytes;
          ctx_->copy_d2d(win_kv_pool_[static_cast<size_t>(l)],
                         win_slot_off + static_cast<size_t>(r0) * win_row_bytes,
                         bak.b_data, l_dst_base,
                         static_cast<size_t>(seg1) * win_row_bytes);
          if (seg2 > 0) {
            ctx_->copy_d2d(win_kv_pool_[static_cast<size_t>(l)],
                           win_slot_off,
                           bak.b_data, l_dst_base + static_cast<size_t>(seg1) * win_row_bytes,
                           static_cast<size_t>(seg2) * win_row_bytes);
          }
        }
      }
    } else if (static_cast<size_t>(sl) < aux.verify_win_bak.size()) {
      aux.verify_win_bak[static_cast<size_t>(sl)].count = 0;
    }
  }

  ctx_->sync();
  auto* h_dst = static_cast<uint16_t*>(b_h_.host_ptr());
  for (int b = 0; b < B; ++b) {
    weights_.embed().gather_hc_bf16(
        toks[b], lens[b], Config::HC_MULT,
        h_dst + static_cast<size_t>(row_off[static_cast<size_t>(b)]) * Config::HC_DIM);
  }

  const bool eng_on = engram_.ready();
  if (eng_on) {
    std::vector<std::array<int64_t, 4>> all_tails;
    all_tails.reserve(static_cast<size_t>(total_T));
    for (int b = 0; b < B; ++b) {
      auto& hist = slots_[static_cast<size_t>(slots[b])].engram_hist;
      const int Tb = lens[b];
      for (int t = 0; t < Tb; ++t) {
        hist.push_back(engram_.compress_token(toks[b][t]));
        all_tails.push_back(make_tail4(hist));
      }
    }
    engram_.start_read_batch_tails_async(all_tails.data(), total_T);
  } else {
    for (int b = 0; b < B; ++b) {
      push_slot_engram_hist(slots[b], toks[b], lens[b]);
    }
  }

  auto fill_vb_cids = [&](const htr::HrxBuffer& buf, int cr) {
    if (!buf.host_ptr()) return;
    auto* base = static_cast<int32_t*>(buf.host_ptr());
    for (int b = 0; b < B; ++b) {
      const int Tb = lens[b];
      const int sp = start_pos[static_cast<size_t>(b)];
      const int comp_len = (sp + Tb) / cr;
      if (comp_len <= 0 || comp_len > Config::INDEX_TOPK) continue;
      int32_t* gbase = base + static_cast<size_t>(row_off[static_cast<size_t>(b)]) * Config::INDEX_TOPK;
      for (int t = 0; t < Tb; ++t) {
        const int clen = std::min(comp_len, (sp + t + 1) / cr);
        int32_t* row = gbase + static_cast<size_t>(t) * comp_len;
        for (int j = 0; j < comp_len; ++j) {
          row[j] = (j < clen) ? j : -1;
        }
      }
    }
  };
  fill_vb_cids(aux.b_prefill_cids_cr2, 2);
  fill_vb_cids(aux.b_prefill_cids_cr1, 1);

  const bool use_fused_mhc = fused_mhc_enabled(ops_);
  const bool dsp_on = dspark_ready();
  static const bool no_msu_f16 = env_flag_enabled("DSV41_NO_MULTI_SU_F16");
  const size_t x_f16_stride = static_cast<size_t>(total_T) * static_cast<size_t>(D) * 2u;

  const bool use_vg = (opts_.use_graph && total_T >= 2 && total_T <= kMaxVerifyGraphT &&
                       htr_.has_moe_dedup() && !LayerProf::get().enabled);
  if (use_vg) {
    aux.pending_graph_t = total_T;
    ensure_graphs_slot0();
  }
  const bool vg_ready = use_vg && aux.verify_graphs[static_cast<size_t>(total_T)].ready;

  for (int l = 0; l < n_layers; ++l) {
    const auto& lw = weights_.layer(l);
    const int cr = Config::compress_ratio(l);
    const int rope_idx = (cr == 0) ? 0 : 1;

    const int ei = Config::engram_idx(l);
    if (ei >= 0 && lw.has_engram && eng_on) {
      ctx_->flush();
      const auto& rows_bf16 = engram_.wait_and_get(ei);
      const auto& ein = (ei == 1) ? aux.b_eng_in_l14 : b_eng_in_;
      if (!engram_.last_used_direct(ei)) {
        std::memcpy(ein.host_ptr(), rows_bf16.data(), rows_bf16.size() * sizeof(uint16_t));
      }
    }

    if (vg_ready) {
      aux.verify_graphs[static_cast<size_t>(total_T)].pre_g[static_cast<size_t>(l)].launch(ctx_->stream());
    } else {
      if (dsp_on) {
        const int ti = dspark_target_idx(l);
        if (ti >= 0) {
          dspark_->capture_main_h(*ctx_, b_h_, total_T, ti);
        }
      }

      if (ei >= 0 && lw.has_engram && eng_on) {
        const auto& ein = (ei == 1) ? aux.b_eng_in_l14 : b_eng_in_;
        htr_.dense_linear(*ctx_, b_eng_kv_, 0, ein, 0, lw.eng_wkv,
                          b_htr_sx_, b_logits_, total_T, /*out_bf16=*/true);
        ops_.engram_gate_fused(*ctx_, b_h_, b_eng_kv_, lw.eng_xk_w, total_T, D, Config::RMS_EPS);
      }

      const bool attn_mhc_ready = use_fused_mhc && (l > 0) && (Config::engram_idx(l) < 0);
      if (!attn_mhc_ready) {
        ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_attn_fn, total_T, D);
        ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                                 b_mhc_pmix_, b_mhc_pss_, lw.hc_attn_scale, lw.hc_attn_base,
                                 total_T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      }
      const auto& prev_pre = (l == 0) ? b_mhc_id_pre_ : b_mhc_pre_;
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, prev_pre, lw.attn_norm, total_T, D, Config::RMS_EPS);

      if (!no_msu_f16 && htr_.has_multi_su_f16() && D == 5120 &&
          b_htr_sx_.size() >= 2u * x_f16_stride) {
        htr_.rht128_multi_su_2_f16(*ctx_, b_x_, 0,
                                   lw.wq_a.su, b_htr_sx_, 0,
                                   lw.wkv.su, b_htr_sx_, x_f16_stride, total_T, D);
        htr_.dense_linear_prequant_f16(*ctx_, b_qr_, 0, b_htr_sx_, 0, lw.wq_a, total_T, true);
        htr_.dense_linear_prequant_f16(*ctx_, b_kv_, 0, b_htr_sx_, x_f16_stride, lw.wkv, total_T, true);
      } else {
        htr_.dense_linear(*ctx_, b_qr_, 0, b_x_, 0, lw.wq_a, b_htr_sx_, b_logits_, total_T, true);
        htr_.dense_linear(*ctx_, b_kv_, 0, b_x_, 0, lw.wkv, b_htr_sx_, b_logits_, total_T, true);
      }
      ops_.rmsnorm(*ctx_, b_qr_, 0, b_qr_, 0, lw.q_norm, total_T, QLR, Config::RMS_EPS);
      htr_.dense_linear(*ctx_, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_logits_, total_T, true);
      ops_.rmsnorm(*ctx_, b_kv_, 0, b_kv_, 0, lw.kv_norm, total_T, HD, Config::RMS_EPS);
    }

    for (int b = 0; b < B; ++b) {
      const int sl = slots[b];
      const int Tb = lens[b];
      const int sp = start_pos[static_cast<size_t>(b)];
      const int off = row_off[static_cast<size_t>(b)];
      const size_t q_off_b = static_cast<size_t>(off) * static_cast<size_t>(H) * HD * sizeof(uint16_t);
      const size_t q_bytes = static_cast<size_t>(Tb) * static_cast<size_t>(H) * HD * sizeof(uint16_t);
      const size_t kv_off_b = static_cast<size_t>(off) * HD * sizeof(uint16_t);
      const size_t kv_bytes = static_cast<size_t>(Tb) * HD * sizeof(uint16_t);
      auto q_sl = b_q_.alias_slice(q_off_b, q_bytes);
      auto kv_sl = b_kv_.alias_slice(kv_off_b, kv_bytes);
      auto o_sl = b_attn_o_.alias_slice(q_off_b, q_bytes);

      ops_.rope_inplace(*ctx_, q_sl, 0, b_cos_[rope_idx], Tb, H, HD, Config::ROPE_DIM, sp, 1, false);
      ops_.rope_inplace(*ctx_, kv_sl, 0, b_cos_[rope_idx], Tb, 1, HD, Config::ROPE_DIM, sp, 1, false);

      const size_t win_slot_off = static_cast<size_t>(sl) * win_kv_slot_bytes();
      const htr::HrxBuffer* attn_win_buf = &win_kv_pool_[static_cast<size_t>(l)];
      size_t attn_win_off = win_slot_off;
      bool attn_win_is_ring = true;
      int attn_win_base_pos = 0;
      if (Tb == 1) {
        ops_.write_window_kv(*ctx_, win_kv_pool_[static_cast<size_t>(l)], kv_sl, 1, HD,
                             sp, WIN, win_slot_off);
      } else if (sp == 0) {
        ops_.write_window_kv(*ctx_, win_kv_pool_[static_cast<size_t>(l)], kv_sl, Tb, HD,
                             0, WIN, win_slot_off);
        attn_win_buf = &kv_sl;
        attn_win_off = 0;
        attn_win_is_ring = false;
        attn_win_base_pos = 0;
      } else {
        const int hist_len = std::min(sp, WIN - 1);
        const int win_base_pos = sp - hist_len;
        ops_.copy_window_hist(*ctx_, aux.b_win_hist, win_kv_pool_[static_cast<size_t>(l)], win_slot_off,
                              kv_sl, 0, hist_len, Tb, HD, win_base_pos, WIN);
        ops_.write_window_kv(*ctx_, win_kv_pool_[static_cast<size_t>(l)], kv_sl, Tb, HD,
                             sp, WIN, win_slot_off);
        attn_win_buf = &aux.b_win_hist;
        attn_win_off = 0;
        attn_win_is_ring = false;
        attn_win_base_pos = win_base_pos;
      }

      const htr::HrxBuffer* comp_kv_ptr = nullptr;
      const htr::HrxBuffer* comp_idx_ptr = nullptr;
      size_t comp_slot_off = 0;
      size_t cidx_off = 0;
      int n_comp_sel = 0;

      if (cr > 0) {
        const int kv_src = Config::kv_source_idx(l);
        const int end_pos = sp + Tb;
        const int comp_len = end_pos / cr;
        comp_slot_off = static_cast<size_t>(sl) * comp_kv_slot_bytes(kv_src);
        const size_t idx_k_slot_off = static_cast<size_t>(sl) * idx_k_slot_bytes(kv_src);
        const size_t carry_slot_off = static_cast<size_t>(sl) * comp_carry_slot_bytes();
        comp_kv_ptr = &comp_kv_pool_[static_cast<size_t>(kv_src)];

        int lat_count = 0;
        const int lat_start_slot = sp / cr;
        if (lw.has_compressor) {
          const size_t x_off_b = static_cast<size_t>(off) * D * sizeof(uint16_t);
          if (cr == 1) {
            ops_.bf16_linear(*ctx_, b_comp_lat_, 0, b_x_, x_off_b, lw.comp_wkv, 0, Tb, HD, D, true);
            ops_.rmsnorm(*ctx_, b_comp_lat_, 0, b_comp_lat_, 0, lw.comp_norm, Tb, HD, Config::RMS_EPS);
            lat_count = Tb;
          } else {
            ops_.bf16_linear(*ctx_, b_comp_kv_f32_, 0, b_x_, x_off_b, lw.comp_wkv, 0, Tb, HD, D, false);
            ops_.bf16_linear(*ctx_, b_comp_sc_f32_, 0, b_x_, x_off_b, lw.comp_wgate, 0, Tb, HD, D, false);
            const int has_carry = (sp & 1);
            const int avail = has_carry + Tb;
            lat_count = avail / 2;
            if (lat_count > 0) {
              ops_.compressor_pool2_batch(*ctx_, b_comp_lat_, 0, b_comp_kv_f32_, b_comp_sc_f32_,
                                          comp_carry_kv_pool_[static_cast<size_t>(kv_src)],
                                          comp_carry_sc_pool_[static_cast<size_t>(kv_src)],
                                          lw.comp_norm, lat_count, has_carry, HD, Config::RMS_EPS,
                                          carry_slot_off);
            }
            const int t_begin = std::max(0, Tb - 2 * kCarryRingSlots);
            const size_t vec_bytes = static_cast<size_t>(HD) * sizeof(float);
            if (ops_.has_snapshot_carry_ring() && t_begin < Tb) {
              ops_.snapshot_carry_ring(
                  *ctx_,
                  aux.carry_kv_ring[static_cast<size_t>(sl)][static_cast<size_t>(kv_src)],
                  aux.carry_sc_ring[static_cast<size_t>(sl)][static_cast<size_t>(kv_src)],
                  b_comp_kv_f32_, b_comp_sc_f32_,
                  t_begin, Tb, sp, HD, kCarryRingSlots - 1);
              for (int t = t_begin; t < Tb; ++t) {
                const int p = sp + t;
                if ((p & 1) == 0) {
                  const int rslot = (p >> 1) & (kCarryRingSlots - 1);
                  aux.carry_ring_pos[static_cast<size_t>(sl)][static_cast<size_t>(rslot)] = p;
                }
              }
            } else {
              for (int t = t_begin; t < Tb; ++t) {
                const int p = sp + t;
                if ((p & 1) == 0) {
                  const int rslot = (p >> 1) & (kCarryRingSlots - 1);
                  ctx_->copy_d2d(b_comp_kv_f32_, static_cast<size_t>(t) * vec_bytes,
                                 aux.carry_kv_ring[static_cast<size_t>(sl)][static_cast<size_t>(kv_src)],
                                 static_cast<size_t>(rslot) * vec_bytes, vec_bytes);
                  ctx_->copy_d2d(b_comp_sc_f32_, static_cast<size_t>(t) * vec_bytes,
                                 aux.carry_sc_ring[static_cast<size_t>(sl)][static_cast<size_t>(kv_src)],
                                 static_cast<size_t>(rslot) * vec_bytes, vec_bytes);
                  aux.carry_ring_pos[static_cast<size_t>(sl)][static_cast<size_t>(rslot)] = p;
                }
              }
            }
            if ((avail & 1) == 1) {
              ctx_->copy_d2d(b_comp_kv_f32_, static_cast<size_t>(Tb - 1) * vec_bytes,
                             comp_carry_kv_pool_[static_cast<size_t>(kv_src)], carry_slot_off, vec_bytes);
              ctx_->copy_d2d(b_comp_sc_f32_, static_cast<size_t>(Tb - 1) * vec_bytes,
                             comp_carry_sc_pool_[static_cast<size_t>(kv_src)], carry_slot_off, vec_bytes);
            }
          }

          if (lat_count > 0) {
            ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src)],
                               comp_slot_off + static_cast<size_t>(lat_start_slot) * Config::COMP_KV_SLOT_BYTES,
                               b_comp_lat_, 0, b_cos_[1], lat_count, HD, lat_start_slot * cr, cr);
            if (lw.has_indexer_kv) {
              ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0,
                               lat_count, Config::INDEX_HEAD_DIM, HD, true);
              ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src)],
                                            idx_k_slot_off + static_cast<size_t>(lat_start_slot) * Config::IDX_K_SLOT_BYTES,
                                            b_idx_k_tmp_, 0, lw.idx_k_norm, b_cos_[1],
                                            lat_count, lat_start_slot * cr, cr, Config::RMS_EPS);
            }
          }
        }

        if (comp_len > 0) {
          if (comp_len <= Config::INDEX_TOPK) {
            n_comp_sel = comp_len;
            if (Tb == 1) {
              comp_idx_ptr = &aux.comp_iota;
              cidx_off = 0;
            } else {
              comp_idx_ptr = (cr == 2) ? &aux.b_prefill_cids_cr2 : &aux.b_prefill_cids_cr1;
              cidx_off = static_cast<size_t>(off) * Config::INDEX_TOPK * sizeof(int32_t);
            }
          } else {
            n_comp_sel = Config::INDEX_TOPK;
            comp_idx_ptr = &b_comp_idxs_;
            cidx_off = 0;
            if (lw.has_indexer) {
              const int kIdxStrip = std::max(1, idx_strip_);
              for (int t0 = 0; t0 < Tb; t0 += kIdxStrip) {
                const int ts = std::min(kIdxStrip, Tb - t0);
                const int sp_t = sp + t0;
                ops_.bf16_linear(*ctx_, b_idx_q_, 0,
                                 b_qr_, static_cast<size_t>(off + t0) * QLR * sizeof(uint16_t),
                                 lw.idx_wq_b_bf16, 0,
                                 ts, Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, QLR, true);
                ops_.bf16_linear(*ctx_, b_idx_w_, 0,
                                 b_x_, static_cast<size_t>(off + t0) * D * sizeof(uint16_t),
                                 lw.idx_weights_proj, 0,
                                 ts, Config::INDEX_N_HEADS, D, false);
                ops_.rope_inplace(*ctx_, b_idx_q_, 0, b_cos_[1],
                                  ts, Config::INDEX_N_HEADS, Config::INDEX_HEAD_DIM, Config::ROPE_DIM,
                                  sp_t, 1, /*inverse=*/false);
                ops_.indexer_scores(*ctx_, b_idx_scores_, b_idx_q_,
                                    idx_k_pool_[static_cast<size_t>(kv_src)], b_idx_w_,
                                    nullptr, ts, comp_len, sp_t, cr,
                                    idx_k_slot_off, /*unpack_k=*/(t0 == 0));
                ops_.indexer_topk_causal(*ctx_, b_comp_idxs_, b_idx_scores_,
                                         ts, comp_len, n_comp_sel, sp_t, cr,
                                         static_cast<size_t>(t0) * static_cast<size_t>(n_comp_sel) * sizeof(int32_t));
              }
            }
          }
        }
      }

      dispatch_sparse_attn(ops_, *ctx_, o_sl, q_sl,
                           *attn_win_buf, WIN, attn_win_is_ring, attn_win_base_pos,
                           comp_kv_ptr, comp_idx_ptr, n_comp_sel,
                           lw.attn_sink, Tb, H, HD, sp, attn_scale,
                           attn_win_off, comp_slot_off, cidx_off, false);
      ops_.rope_inplace(*ctx_, o_sl, 0, b_cos_[rope_idx], Tb, H, HD, Config::ROPE_DIM, sp, 1, true);
    }

    if (vg_ready) {
      aux.verify_graphs[static_cast<size_t>(total_T)].post_g[static_cast<size_t>(l)].launch(ctx_->stream());
    } else {
      dispatch_woa8(htr_, *ctx_, b_oa_, b_attn_o_, lw, b_htr_sx_, b_logits_, total_T);
      htr_.dense_linear(*ctx_, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_logits_, total_T, true);

      if (use_fused_mhc) {
        ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                               b_mhc_pmix_, b_mhc_pss_,
                               b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                               lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                               total_T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                               /*sub_is_f32=*/false);
      } else {
        ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, total_T, D);
        ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_ffn_fn, total_T, D);
        ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                                 b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                                 total_T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
      }
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, total_T, D, Config::RMS_EPS);

      ops_.bf16_linear(*ctx_, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, total_T, E, D, false);
      ops_.router_topk(*ctx_, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                       total_T, E, K, 0, /*route_scale=*/1.0f);

      const bool use_msu3_f16 = !no_msu_f16 && htr_.has_multi_su_f16() && D == 5120 &&
                                lw.moe.w13.shared_layer_su &&
                                b_htr_sx_.size() >= 2u * x_f16_stride &&
                                b_moe_xrot_.size() >= x_f16_stride;
      if (use_msu3_f16) {
        htr_.rht128_multi_su_3_f16(*ctx_, b_x_, 0,
                                   lw.sh_w1.su, b_htr_sx_, 0,
                                   lw.sh_w3.su, b_htr_sx_, x_f16_stride,
                                   lw.moe.w13.su, b_moe_xrot_, 0, total_T, D);
        htr_.dense_linear_prequant_f16(*ctx_, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1, total_T, false);
        htr_.dense_linear_prequant_f16(*ctx_, b_sh_up_, 0, b_htr_sx_, x_f16_stride, lw.sh_w3, total_T, false);
        ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, total_T, INTER, Config::SWIGLU_LIMIT);
        htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, total_T, false);
      } else {
        htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, total_T, false);
        htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, total_T, false);
        ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, total_T, INTER, Config::SWIGLU_LIMIT);
        htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, total_T, false);
      }

      htr_.moe_routed_decode(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                             b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                             total_T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
                             /*skip_rht_x=*/use_msu3_f16);

      const bool fuse_next_attn = use_fused_mhc && (l + 1 < n_layers) && (Config::engram_idx(l + 1) < 0);
      if (fuse_next_attn) {
        const auto& nlw = weights_.layer(l + 1);
        ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                               b_mhc_pmix_, b_mhc_pss_,
                               b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_,
                               nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                               total_T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                               /*sub_is_f32=*/true);
      } else if (ops_.has_mhc_post_f32()) {
        ops_.mhc_post_f32(*ctx_, b_h_, b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_, total_T, D);
      } else {
        ops_.f32_to_bf16(*ctx_, b_sub_, b_ffn_acc_, static_cast<size_t>(total_T) * D);
        ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, total_T, D);
      }
    }
  }

  if (dsp_on && !defer_dspark_seed && n_layers > Config::DSPARK_TARGET_LAYERS[2]) {
    for (int b = 0; b < B; ++b) {
      dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(),
                            slots[b], lens[b], start_pos[static_cast<size_t>(b)],
                            b_cos_[0], row_off[static_cast<size_t>(b)]);
    }
  }

  if (!vg_ready) {
    ops_.mhc_pre_rmsnorm(*ctx_, b_final_x_, b_h_, b_mhc_pre_, weights_.final_norm(),
                         total_T, D, Config::RMS_EPS);
    htr_.dense_linear(*ctx_, b_logits_, 0, b_final_x_, 0, weights_.head(),
                      b_htr_sx_, b_logits_, total_T, /*out_bf16=*/false);
  }
  ctx_->sync();
  if (out_logits) {
    std::memcpy(out_logits, b_logits_.host_ptr(),
                static_cast<size_t>(total_T) * V * sizeof(float));
  }
  for (int b = 0; b < B; ++b) {
    slots_[static_cast<size_t>(slots[b])].cur_pos = start_pos[static_cast<size_t>(b)] + lens[b];
  }
}

void Dsv41Engine::step_mixed_yoco(const int* pf_slots, const int32_t* const* pf_toks,
                                  const int* pf_pos, const int* pf_lens, const int* pf_is_last,
                                  int n_pf, float* out_pf_logits,
                                  const int* dec_slots, const int32_t* dec_toks, int n_dec,
                                  float* out_dec_logits,
                                  uint64_t* out_pf_ns) {
  constexpr int V = Config::VOCAB_SIZE;
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;
  constexpr size_t kRowBytes = static_cast<size_t>(Config::HC_DIM) * sizeof(uint16_t);
  constexpr size_t kPreBytes = static_cast<size_t>(Config::HC_MULT) * sizeof(float);

  const auto t_pf0 = std::chrono::steady_clock::now();
  auto& aux = get_aux(this);
  const int n_layers = weights_.loaded_layers();
  const int eff_ced_tail = dspark_ready() ? std::max(ced_tail_, Config::SLIDING_WINDOW) : ced_tail_;

  bool handled_ced = false;
  if (n_pf == 1 && ced_tail_ > 0 && n_layers == Config::NUM_LAYERS && pf_lens[0] > 0) {
    const int slot = pf_slots[0];
    const int pos0 = pf_pos[0];
    const int tc = pf_lens[0];
    const bool is_last = (pf_is_last && pf_is_last[0] != 0);
    const bool continuing = aux.mixed_ced_active && aux.mixed_ced_slot == slot && aux.mixed_ced_pos == pos0;
    const bool can_start = !is_last && !aux.mixed_ced_active && tc >= eff_ced_tail;
    if (continuing || can_start) {
      if (can_start) {
        ced_stash_len_ = 0;
        aux.mixed_ced_slot = slot;
        aux.mixed_ced_pos = pos0;
        aux.mixed_ced_active = true;
      }
      auto& st = slots_[static_cast<size_t>(slot)];
      ctx_->sync();
      weights_.embed().gather_hc_bf16(pf_toks[0], tc, Config::HC_MULT,
                                      static_cast<uint16_t*>(b_h_.host_ptr()));
      if (engram_.ready()) {
        std::vector<std::array<int64_t, 4>> tails;
        tails.reserve(static_cast<size_t>(tc));
        for (int t = 0; t < tc; ++t) {
          st.engram_hist.push_back(engram_.compress_token(pf_toks[0][t]));
          tails.push_back(make_tail4(st.engram_hist));
        }
        engram_.set_direct_outputs(
            static_cast<uint16_t*>(b_eng_in_.host_ptr()), b_eng_in_.size() / sizeof(uint16_t),
            static_cast<uint16_t*>(aux.b_eng_in_l14.host_ptr()), aux.b_eng_in_l14.size() / sizeof(uint16_t));
        engram_.start_read_batch_tails_async(tails.data(), tc);
      } else {
        push_slot_engram_hist(slot, pf_toks[0], tc);
      }

      aux.prefill_cids_cr2_ready = false;
      aux.prefill_cids_cr1_ready = false;
      if (tc > 1 && tc <= max_t_) {
        const int comp_len2 = (pos0 + tc) / 2;
        if (aux.b_prefill_cids_cr2.host_ptr() && comp_len2 > 0 && comp_len2 <= Config::INDEX_TOPK) {
          auto* cids = static_cast<int32_t*>(aux.b_prefill_cids_cr2.host_ptr());
          for (int t = 0; t < tc; ++t) {
            const int clen = std::min(comp_len2, (pos0 + t + 1) / 2);
            int32_t* row = cids + static_cast<size_t>(t) * comp_len2;
            for (int j = 0; j < comp_len2; ++j) row[j] = (j < clen) ? j : -1;
          }
          aux.prefill_cids_cr2_ready = true;
        }
      }

      forward_layer_range_slot(slot, 0, 20, tc, pos0, false, {}, false);
      if (engram_.ready()) engram_.set_direct_outputs(nullptr, 0, nullptr, 0);

      const auto& lw20 = weights_.layer(20);
      const int kv_src20 = Config::kv_source_idx(20);
      const size_t comp_slot_off20 = static_cast<size_t>(slot) * comp_kv_slot_bytes(kv_src20);
      const size_t idx_k_slot_off20 = static_cast<size_t>(slot) * idx_k_slot_bytes(kv_src20);
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_, lw20.attn_norm, tc, D, Config::RMS_EPS);
      if (lw20.has_compressor) {
        ops_.bf16_linear(*ctx_, b_comp_lat_, 0, b_x_, 0, lw20.comp_wkv, 0, tc, HD, D, true);
        ops_.rmsnorm(*ctx_, b_comp_lat_, 0, b_comp_lat_, 0, lw20.comp_norm, tc, HD, Config::RMS_EPS);
        ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src20)],
                           comp_slot_off20 + static_cast<size_t>(pos0) * Config::COMP_KV_SLOT_BYTES,
                           b_comp_lat_, 0, b_cos_[1], tc, HD, pos0, 1);
        if (lw20.has_indexer_kv) {
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw20.idx_wk, 0,
                           tc, Config::INDEX_HEAD_DIM, HD, true);
          ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src20)],
                                        idx_k_slot_off20 + static_cast<size_t>(pos0) * Config::IDX_K_SLOT_BYTES,
                                        b_idx_k_tmp_, 0, lw20.idx_k_norm, b_cos_[1],
                                        tc, pos0, 1, Config::RMS_EPS);
        }
      }

      if (tc >= eff_ced_tail) {
        ctx_->copy_d2d(b_h_, static_cast<size_t>(tc - eff_ced_tail) * kRowBytes,
                       b_ced_stash_h_, 0,
                       static_cast<size_t>(eff_ced_tail) * kRowBytes);
        ctx_->copy_d2d(b_mhc_pre_, static_cast<size_t>(tc - eff_ced_tail) * kPreBytes,
                       b_ced_stash_pre_, 0,
                       static_cast<size_t>(eff_ced_tail) * kPreBytes);
        ced_stash_len_ = eff_ced_tail;
      } else {
        const int keep = std::min(ced_stash_len_, eff_ced_tail - tc);
        if (keep > 0) {
          ctx_->sync();
          auto* sp = static_cast<uint8_t*>(b_ced_stash_h_.host_ptr());
          std::memmove(sp,
                       sp + static_cast<size_t>(ced_stash_len_ - keep) * kRowBytes,
                       static_cast<size_t>(keep) * kRowBytes);
          auto* pp = static_cast<uint8_t*>(b_ced_stash_pre_.host_ptr());
          std::memmove(pp,
                       pp + static_cast<size_t>(ced_stash_len_ - keep) * kPreBytes,
                       static_cast<size_t>(keep) * kPreBytes);
        }
        ctx_->copy_d2d(b_h_, 0,
                       b_ced_stash_h_, static_cast<size_t>(keep) * kRowBytes,
                       static_cast<size_t>(tc) * kRowBytes);
        ctx_->copy_d2d(b_mhc_pre_, 0,
                       b_ced_stash_pre_, static_cast<size_t>(keep) * kPreBytes,
                       static_cast<size_t>(tc) * kPreBytes);
        ced_stash_len_ = keep + tc;
      }

      const int T_now = pos0 + tc;
      st.cur_pos = T_now;
      aux.mixed_ced_pos = T_now;

      if (is_last) {
        const int tail_t = std::min(ced_stash_len_, eff_ced_tail);
        const int tail_start = T_now - tail_t;
        ctx_->copy_d2d(b_ced_stash_h_, 0, b_h_, 0, static_cast<size_t>(tail_t) * kRowBytes);
        ctx_->copy_d2d(b_ced_stash_pre_, 0, b_mhc_pre_, 0, static_cast<size_t>(tail_t) * kPreBytes);
        aux.prefill_cids_cr2_ready = false;
        aux.prefill_cids_cr1_ready = false;
        if (tail_t > 1 && T_now <= Config::INDEX_TOPK && aux.b_prefill_cids_cr1) {
          if (aux.has_w6_fill_cids) {
            hrx_buffer_ref_t crefs[1] = {aux.b_prefill_cids_cr1.ref(0)};
            struct __attribute__((packed)) CF { int32_t tail_t, tail_start, comp_len, cr; } cf{tail_t, tail_start, T_now, 1};
            ctx_->dispatch(aux.mod_w6_graph_utils, "dsv41_fill_causal_cids_loom",
                           static_cast<uint32_t>((T_now + 255) / 256), static_cast<uint32_t>(tail_t), 1u,
                           crefs, 1, &cf, sizeof(cf), 256u, 1u, 1u);
            aux.prefill_cids_cr1_ready = true;
          } else if (aux.b_prefill_cids_cr1.host_ptr()) {
            ctx_->sync();
            auto* cids = static_cast<int32_t*>(aux.b_prefill_cids_cr1.host_ptr());
            for (int t = 0; t < tail_t; ++t) {
              const int clen = std::min(T_now, tail_start + t + 1);
              int32_t* row = cids + static_cast<size_t>(t) * T_now;
              for (int j = 0; j < T_now; ++j) row[j] = (j < clen) ? j : -1;
            }
            aux.prefill_cids_cr1_ready = true;
          }
        }

        forward_layer_range_slot(slot, 20, n_layers, tail_t, tail_start, false, {}, /*skip_l20_comp_write=*/true);

        if (dspark_ready() && n_layers > Config::DSPARK_TARGET_LAYERS[2]) {
          dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(),
                                slot, tail_t, tail_start, b_cos_[0], 0);
        }
        if (out_pf_logits && weights_.head().valid()) {
          if (tail_t > 1) {
            ctx_->copy_d2d(b_h_, static_cast<size_t>(tail_t - 1) * kRowBytes, b_h_, 0, kRowBytes);
            ctx_->copy_d2d(b_mhc_pre_, static_cast<size_t>(tail_t - 1) * kPreBytes, b_mhc_pre_, 0, kPreBytes);
          }
          ops_.mhc_pre_rmsnorm(*ctx_, b_final_x_, b_h_, b_mhc_pre_, weights_.final_norm(), 1, D, Config::RMS_EPS);
          htr_.dense_linear(*ctx_, b_logits_, 0, b_final_x_, 0, weights_.head(),
                            b_htr_sx_, b_logits_, 1, /*out_bf16=*/false);
          ops_.argmax_f32(*ctx_, b_argmax_, b_logits_, V);
          ctx_->sync();
          std::memcpy(out_pf_logits, b_logits_.host_ptr(), static_cast<size_t>(V) * sizeof(float));
        } else {
          ctx_->sync();
        }
        aux.mixed_ced_active = false;
        aux.mixed_ced_slot = -1;
        aux.mixed_ced_pos = 0;
      } else {
        ctx_->sync();
      }
      handled_ced = true;
    }
  }
  if (!handled_ced) {
    for (int i = 0; i < n_pf; ++i) {
      const bool want_lg = (pf_is_last && pf_is_last[i] != 0 && out_pf_logits != nullptr);
      float* dst = want_lg ? (out_pf_logits + static_cast<size_t>(i) * V) : nullptr;
      forward_chunk_slot(pf_slots[i], pf_toks[i], pf_lens[i], pf_pos[i], want_lg, false, dst, {});
    }
  }
  const auto t_pf1 = std::chrono::steady_clock::now();
  if (out_pf_ns) {
    *out_pf_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t_pf1 - t_pf0).count());
  }
  if (n_dec > 0) {
    decode_batch(dec_slots, dec_toks, n_dec, out_dec_logits);
  }
}

int32_t Dsv41Engine::decode_step(int32_t token, float* out_logits,
                                 const StageDumpHook& hook) {
  forward_chunk_slot(0, &token, 1, slot_pos(0), true, false, out_logits, hook);
  return argmax_logits();
}

int32_t Dsv41Engine::argmax_logits() const {
  return *static_cast<const int32_t*>(b_argmax_.host_ptr());
}

std::vector<EncodedVisionImage> Dsv41Engine::encode_vision_patches(
    const std::vector<PreparedVisionPatches>& patches) {
  if (!vision_ || !vision_->ready()) {
    throw std::runtime_error("Dsv41Engine: vision tower not initialized");
  }
  return vision_->encode_patches_batch(ops_, patches);
}

void Dsv41Engine::prefill_slot_vl(int slot,
                                  const int32_t* tokens,
                                  const int8_t* token_types,
                                  const std::vector<EncodedVisionImage>& images,
                                  int total_len,
                                  float* out_logits,
                                  std::atomic<bool>* cancelled) {
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::prefill_slot_vl: slot out of range");
  }
  if (!tokens || !token_types || total_len <= 0) return;
  if (total_len > opts_.max_seq_len) {
    throw std::runtime_error("Dsv41Engine::prefill_slot_vl: sequence exceeds max_seq_len");
  }
  reset_slot(slot);

  // Build exact per-position BF16[5120] override pointers matching inference/model.py merge_image_embeddings().
  std::vector<const uint16_t*> row_ptrs(static_cast<size_t>(total_len), nullptr);
  size_t img_idx = 0;
  size_t img_row = 0;
  const uint16_t* p_start = weights_.image_start();
  const uint16_t* p_nl    = weights_.image_newline();
  const uint16_t* p_end   = weights_.image_end();
  for (int pos = 0; pos < total_len; ++pos) {
    const int8_t tt = token_types[pos];
    if (tt < 0) continue;
    if (tt == static_cast<int8_t>(VlTokenType::ImageStart)) {
      row_ptrs[static_cast<size_t>(pos)] = p_start;
    } else if (tt == static_cast<int8_t>(VlTokenType::ImageNewLine)) {
      row_ptrs[static_cast<size_t>(pos)] = p_nl;
    } else if (tt == static_cast<int8_t>(VlTokenType::ImageEnd)) {
      row_ptrs[static_cast<size_t>(pos)] = p_end;
      if (img_idx < images.size()) {
        ++img_idx;
        img_row = 0;
      }
    } else if (tt == static_cast<int8_t>(VlTokenType::Image)) {
      if (img_idx < images.size()) {
        const auto& emb = images[img_idx].embeddings;
        const size_t n_rows = emb.size() / static_cast<size_t>(Config::HIDDEN_SIZE);
        if (img_row < n_rows) {
          row_ptrs[static_cast<size_t>(pos)] =
              emb.data() + img_row * static_cast<size_t>(Config::HIDDEN_SIZE);
          ++img_row;
        }
      }
    }
  }

  auto& aux = get_aux(this);
  struct VlGuard {
    EngineAux& a;
    ~VlGuard() {
      a.vl_active = false;
      a.vl_token_types = nullptr;
      a.vl_row_ptrs = nullptr;
      a.vl_total_len = 0;
    }
  } guard{aux};
  aux.vl_active = true;
  aux.vl_token_types = token_types;
  aux.vl_row_ptrs = row_ptrs.data();
  aux.vl_total_len = total_len;

  int done = 0;
  while (done < total_len) {
    if (cancelled && cancelled->load(std::memory_order_relaxed)) break;
    const int chunk = std::min(max_t_, total_len - done);
    const bool is_last = (done + chunk == total_len);
    forward_chunk_slot(slot, tokens + done, chunk, done,
                       is_last, /*all_logits=*/false,
                       is_last ? out_logits : nullptr, {});
    done += chunk;
  }
}

void Dsv41Engine::verify_tree_slot(int slot, const int32_t* tokens, const int32_t* parents,
                                   const int32_t* depths, int T, float* out_logits_t) {
  if (slot < 0 || slot >= max_seqs_ || T < 1 || T > 16) {
    throw std::runtime_error("Dsv41Engine::verify_tree_slot: requires valid slot and 1 <= T <= 16");
  }
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int H = Config::NUM_HEADS;
  constexpr int WIN = Config::SLIDING_WINDOW;
  constexpr int QLR = Config::Q_LORA_RANK;

  auto& st = slots_[static_cast<size_t>(slot)];
  auto& aux = get_aux(this);
  const int start_pos = st.cur_pos;
  const int n_layers = weights_.loaded_layers();
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  if (!aux.tree_ready) {
    aux.mod_tree_attn = ctx_->load_hsaco(opts_.kernel_dir + "/dsv41_tree_attn.hsaco");
    (void)aux.mod_tree_attn.get_export("k_rope_tree_inplace");
    (void)aux.mod_tree_attn.get_export("k_sparse_attn_mqa_wmma_tree");
    (void)aux.mod_tree_attn.get_export("k_tree_comp_pack_nvfp4");
    auto alloc_t = [&](size_t bytes) { return ctx_->alloc_buffer(std::max<size_t>(64, bytes), true, true); };
    aux.b_tree_depths = alloc_t(16 * sizeof(int32_t));
    aux.b_tree_parents = alloc_t(16 * sizeof(int32_t));
    aux.b_tree_win_mask = alloc_t(16 * sizeof(uint32_t));
    aux.b_tree_comp_mask_cr2 = alloc_t(16 * sizeof(uint32_t));
    aux.b_tree_comp_mask_cr1 = alloc_t(16 * sizeof(uint32_t));
    aux.b_tree_zero_mask = alloc_t(16 * sizeof(uint32_t));
    std::memset(aux.b_tree_zero_mask.host_ptr(), 0, 16 * sizeof(uint32_t));
    aux.b_tree_win_stash = alloc_t(static_cast<size_t>(Config::NUM_LAYERS) * 16u * HD * sizeof(uint16_t));
    for (int k = 0; k < 4; ++k) aux.b_tree_comp_kv[k] = alloc_t(16u * Config::COMP_KV_SLOT_BYTES);
    for (int k = 0; k < 3; ++k) {
      aux.b_tree_comp_kv_f32[k] = alloc_t(16u * HD * sizeof(float));
      aux.b_tree_comp_sc_f32[k] = alloc_t(16u * HD * sizeof(float));
    }
    aux.b_tree_comp_lat_l20 = alloc_t(16u * HD * sizeof(uint16_t));
    aux.b_tree_commit_kv = alloc_t(16u * HD * sizeof(float));
    aux.b_tree_commit_sc = alloc_t(16u * HD * sizeof(float));
    aux.b_tree_commit_lat = alloc_t(16u * HD * sizeof(uint16_t));
    aux.b_tree_prefix_cids_cr2 = alloc_t(16u * Config::INDEX_TOPK * sizeof(int32_t));
    aux.b_tree_prefix_cids_cr1 = alloc_t(16u * Config::INDEX_TOPK * sizeof(int32_t));
    for (int ri = 0; ri < 2; ++ri) {
      aux.b_tree_cos_f32[ri] = alloc_t(16u * (Config::ROPE_DIM / 2) * sizeof(float));
      aux.b_tree_sin_f32[ri] = alloc_t(16u * (Config::ROPE_DIM / 2) * sizeof(float));
    }
    aux.tree_ready = true;
  }

  aux.tree_last_start_pos = start_pos;
  aux.tree_last_T = T;

  // Populate tiny 16-row per-step RoPE cos/sin table so tree verification works at full 1M context
  // even when table-free RoPE (DSV41_ROPE_CW=1) skips allocating b_rope_cos_f32
  // rope_sp = 2 + (start_pos & 1) preserves exact odd/even parity for cr=2 and ensures pos_u - 1 >= 1.
  const int rope_sp = 2 + (start_pos & 1);
  constexpr int kHalfRope = Config::ROPE_DIM / 2;
  for (int ri = 0; ri < 2; ++ri) {
    const auto* hf = static_cast<const double*>(b_cos_[ri].host_ptr());
    auto* cd = static_cast<float*>(aux.b_tree_cos_f32[ri].host_ptr());
    auto* sd = static_cast<float*>(aux.b_tree_sin_f32[ri].host_ptr());
    for (int k = 0; k < 16; ++k) {
      const int p_abs = std::max(0, start_pos - rope_sp + k);
      const double pd = static_cast<double>(p_abs);
      float* cr_row = cd + static_cast<size_t>(k) * kHalfRope;
      float* sr_row = sd + static_cast<size_t>(k) * kHalfRope;
      for (int i = 0; i < kHalfRope; ++i) {
        const double ang = pd * hf[i];
        cr_row[i] = static_cast<float>(std::cos(ang));
        sr_row[i] = static_cast<float>(std::sin(ang));
      }
    }
  }

  const int hist_len = std::min(start_pos, WIN - 1);
  const int win_base_pos = start_pos - hist_len;
  auto* d_dep = static_cast<int32_t*>(aux.b_tree_depths.host_ptr());
  auto* d_par = static_cast<int32_t*>(aux.b_tree_parents.host_ptr());
  auto* d_wm  = static_cast<uint32_t*>(aux.b_tree_win_mask.host_ptr());
  auto* d_cm2 = static_cast<uint32_t*>(aux.b_tree_comp_mask_cr2.host_ptr());
  auto* d_cm1 = static_cast<uint32_t*>(aux.b_tree_comp_mask_cr1.host_ptr());

  for (int t = 0; t < T; ++t) {
    d_dep[t] = depths[t];
    d_par[t] = parents[t];
    uint32_t anc = 0u;
    uint32_t anc_odd = 0u;
    int u = t;
    while (u >= 0) {
      anc |= (1u << u);
      if (((start_pos + depths[u]) & 1) == 1) anc_odd |= (1u << u);
      u = parents[u];
    }
    const int pos_t = start_pos + depths[t];
    const int w_begin = std::max(0, pos_t - WIN + 1);
    const int pref_begin = std::clamp(w_begin - win_base_pos, 0, hist_len);
    d_wm[t] = (static_cast<uint32_t>(pref_begin) << 16) | (anc & 0xFFFFu);
    d_cm1[t] = anc;
    d_cm2[t] = anc_odd;
  }

  ctx_->sync();
  weights_.embed().gather_hc_bf16(tokens, T, Config::HC_MULT, static_cast<uint16_t*>(b_h_.host_ptr()));

  if (engram_.ready()) {
    std::vector<int64_t> comp_toks(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) comp_toks[static_cast<size_t>(t)] = engram_.compress_token(tokens[t]);
    std::vector<std::array<int64_t, 4>> tails(static_cast<size_t>(T));
    const int hsz = static_cast<int>(st.engram_hist.size());
    for (int t = 0; t < T; ++t) {
      std::array<int64_t, 4> tail{-1, -1, -1, -1};
      int u = t;
      int hist_back = 0;
      for (int k = 0; k < 4; ++k) {
        if (u >= 0) {
          tail[static_cast<size_t>(k)] = comp_toks[static_cast<size_t>(u)];
          u = parents[u];
        } else {
          const int hi = hsz - 1 - hist_back;
          ++hist_back;
          tail[static_cast<size_t>(k)] = (hi >= 0) ? st.engram_hist[static_cast<size_t>(hi)] : -1;
        }
      }
      tails[static_cast<size_t>(t)] = tail;
    }
    engram_.start_read_batch_tails_async(tails.data(), T);
  }

  aux.pending_graph_t = T;
  ensure_graphs_slot0();
  auto& gs = aux.verify_graphs[static_cast<size_t>(T)];

  const size_t win_slot_off = static_cast<size_t>(slot) * win_kv_slot_bytes();
  const size_t stash_layer_bytes = 16u * HD * sizeof(uint16_t);
  const size_t carry_slot_off = static_cast<size_t>(slot) * comp_carry_slot_bytes();

  const int pref_comp_cr2 = start_pos / 2;
  const int pref_comp_cr1 = start_pos;
  if (pref_comp_cr2 > 0 && pref_comp_cr2 <= Config::INDEX_TOPK) {
    auto* c2 = static_cast<int32_t*>(aux.b_tree_prefix_cids_cr2.host_ptr());
    for (int t = 0; t < T; ++t) {
      int32_t* row = c2 + static_cast<size_t>(t) * pref_comp_cr2;
      for (int j = 0; j < pref_comp_cr2; ++j) row[j] = j;
    }
  }
  if (pref_comp_cr1 > 0 && pref_comp_cr1 <= Config::INDEX_TOPK) {
    auto* c1 = static_cast<int32_t*>(aux.b_tree_prefix_cids_cr1.host_ptr());
    for (int t = 0; t < T; ++t) {
      int32_t* row = c1 + static_cast<size_t>(t) * pref_comp_cr1;
      for (int j = 0; j < pref_comp_cr1; ++j) row[j] = j;
    }
  }

  auto run_layer_tree = [&](int l) {
    const auto& lw = weights_.layer(l);
    const int cr = Config::compress_ratio(l);
    const int rope_idx = (cr == 0) ? 0 : 1;

    gs.pre_g[static_cast<size_t>(l)].launch(ctx_->stream());

    // Tree-depth forward RoPE on K [T, 1, 512] (Q RoPE fused in-register inside k_sparse_attn_mqa_wmma_tree)
    {
      hrx_buffer_ref_t refs[4] = {
          b_kv_.ref(), aux.b_tree_cos_f32[rope_idx].ref(),
          aux.b_tree_sin_f32[rope_idx].ref(), aux.b_tree_depths.ref(),
      };
      struct __attribute__((packed)) RC { int32_t T, H, D, rdim, sp, inv; } rc{T, 1, HD, Config::ROPE_DIM, rope_sp, 0};
      ctx_->dispatch(aux.mod_tree_attn, "k_rope_tree_inplace",
                     1u, static_cast<uint32_t>(T), 1u,
                     refs, 4, &rc, sizeof(rc), 32u, 1u, 1u);
    }

    ctx_->copy_d2d(b_kv_, 0, aux.b_tree_win_stash, static_cast<size_t>(l) * stash_layer_bytes,
                   static_cast<size_t>(T) * HD * sizeof(uint16_t));
    if (hist_len > 0) {
      ops_.copy_window_hist(*ctx_, aux.b_win_hist, win_kv_pool_[static_cast<size_t>(l)], win_slot_off,
                            b_kv_, 0, hist_len, T, HD, win_base_pos, WIN);
    } else {
      ctx_->copy_d2d(b_kv_, 0, aux.b_win_hist, 0, static_cast<size_t>(T) * HD * sizeof(uint16_t));
    }

    int n_pref_comp = 0;
    int kv_src = 0;
    size_t comp_slot_off = 0;
    const htr::HrxBuffer* pref_cids_buf = (cr == 2) ? &aux.b_tree_prefix_cids_cr2 : &aux.b_tree_prefix_cids_cr1;

    if (cr > 0) {
      kv_src = Config::kv_source_idx(l);
      comp_slot_off = static_cast<size_t>(slot) * comp_kv_slot_bytes(kv_src);
      const size_t idx_k_slot_off = static_cast<size_t>(slot) * idx_k_slot_bytes(kv_src);
      const int pref_comp = (cr == 2) ? pref_comp_cr2 : pref_comp_cr1;

      if (lw.has_compressor) {
        if (cr == 1) {
          ops_.bf16_linear(*ctx_, aux.b_tree_comp_lat_l20, 0, b_x_, 0, lw.comp_wkv, 0, T, HD, D, true);
          ops_.rmsnorm(*ctx_, aux.b_tree_comp_lat_l20, 0, aux.b_tree_comp_lat_l20, 0, lw.comp_norm, T, HD, Config::RMS_EPS);
          hrx_buffer_ref_t refs[11] = {
              aux.b_tree_comp_kv[3].ref(),
              aux.b_tree_comp_kv_f32[0].ref(), aux.b_tree_comp_sc_f32[0].ref(),
              aux.b_tree_comp_lat_l20.ref(),
              comp_carry_kv_pool_[0].ref(), comp_carry_sc_pool_[0].ref(),
              lw.comp_norm.ref(),
              aux.b_tree_cos_f32[1].ref(), aux.b_tree_sin_f32[1].ref(),
              aux.b_tree_parents.ref(), aux.b_tree_depths.ref(),
          };
          struct __attribute__((packed)) PC { int32_t T, D, cr, sp; float eps; } pc{T, HD, 1, rope_sp, Config::RMS_EPS};
          ctx_->dispatch(aux.mod_tree_attn, "k_tree_comp_pack_nvfp4",
                         static_cast<uint32_t>(T), 1u, 1u, refs, 11, &pc, sizeof(pc), 32u, 1u, 1u);
        } else {
          ops_.bf16_linear(*ctx_, aux.b_tree_comp_kv_f32[kv_src], 0, b_x_, 0, lw.comp_wkv, 0, T, HD, D, false);
          ops_.bf16_linear(*ctx_, aux.b_tree_comp_sc_f32[kv_src], 0, b_x_, 0, lw.comp_wgate, 0, T, HD, D, false);
          hrx_buffer_ref_t refs[11] = {
              aux.b_tree_comp_kv[kv_src].ref(),
              aux.b_tree_comp_kv_f32[kv_src].ref(), aux.b_tree_comp_sc_f32[kv_src].ref(),
              aux.b_tree_comp_lat_l20.ref(),
              comp_carry_kv_pool_[kv_src].ref(carry_slot_off),
              comp_carry_sc_pool_[kv_src].ref(carry_slot_off),
              lw.comp_norm.ref(),
              aux.b_tree_cos_f32[1].ref(), aux.b_tree_sin_f32[1].ref(),
              aux.b_tree_parents.ref(), aux.b_tree_depths.ref(),
          };
          struct __attribute__((packed)) PC { int32_t T, D, cr, sp; float eps; } pc{T, HD, 2, rope_sp, Config::RMS_EPS};
          ctx_->dispatch(aux.mod_tree_attn, "k_tree_comp_pack_nvfp4",
                         static_cast<uint32_t>(T), 1u, 1u, refs, 11, &pc, sizeof(pc), 32u, 1u, 1u);
        }
      }

      if (pref_comp > 0) {
        if (pref_comp <= Config::INDEX_TOPK) {
          n_pref_comp = pref_comp;
        } else {
          n_pref_comp = Config::INDEX_TOPK;
          pref_cids_buf = &b_comp_idxs_;
          if (lw.has_indexer) {
            ops_.bf16_linear(*ctx_, b_idx_q_, 0, b_qr_, 0, lw.idx_wq_b_bf16, 0,
                             T, Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, QLR, true);
            ops_.bf16_linear(*ctx_, b_idx_w_, 0, b_x_, 0, lw.idx_weights_proj, 0,
                             T, Config::INDEX_N_HEADS, D, false);
            {
              hrx_buffer_ref_t rrefs[4] = {
                  b_idx_q_.ref(), aux.b_tree_cos_f32[1].ref(),
                  aux.b_tree_sin_f32[1].ref(), aux.b_tree_depths.ref(),
              };
              struct __attribute__((packed)) RC { int32_t T, H, D, rdim, sp, inv; } rc{
                  T, Config::INDEX_N_HEADS, Config::INDEX_HEAD_DIM, Config::ROPE_DIM, rope_sp, 0};
              ctx_->dispatch(aux.mod_tree_attn, "k_rope_tree_inplace",
                             static_cast<uint32_t>(Config::INDEX_N_HEADS), static_cast<uint32_t>(T), 1u,
                             rrefs, 4, &rc, sizeof(rc), 32u, 1u, 1u);
            }
            ops_.indexer_scores(*ctx_, b_idx_scores_, b_idx_q_,
                                idx_k_pool_[static_cast<size_t>(kv_src)], b_idx_w_,
                                nullptr, T, pref_comp, start_pos, cr, idx_k_slot_off, true);
            ops_.indexer_topk_causal(*ctx_, b_comp_idxs_, b_idx_scores_,
                                     T, pref_comp, n_pref_comp, start_pos, cr, 0);
          }
        }
      }
    }

    // Exact WMMA Tree Sparse Attention (1 WG per tree node across ALL 64 heads + fused fwd Q-RoPE)
    {
      const htr::HrxBuffer& comp_mask_buf =
          (cr == 0) ? aux.b_tree_zero_mask : ((cr == 2) ? aux.b_tree_comp_mask_cr2 : aux.b_tree_comp_mask_cr1);
      hrx_buffer_ref_t refs[12] = {
          b_attn_o_.ref(),
          b_q_.ref(),
          aux.b_win_hist.ref(),
          comp_kv_pool_[static_cast<size_t>(kv_src)].ref(comp_slot_off),
          aux.b_tree_comp_kv[kv_src].ref(),
          pref_cids_buf->ref(),
          lw.attn_sink.ref(),
          aux.b_tree_cos_f32[rope_idx].ref(),
          aux.b_tree_sin_f32[rope_idx].ref(),
          aux.b_tree_depths.ref(),
          aux.b_tree_win_mask.ref(),
          comp_mask_buf.ref(),
      };
      struct __attribute__((packed)) AC {
        int32_t T, H, D, hist_len, n_prefix_comp, start_pos;
        float scale;
      } ac{T, H, HD, hist_len, n_pref_comp, rope_sp, attn_scale};
      ctx_->dispatch(aux.mod_tree_attn, "k_sparse_attn_mqa_wmma_tree",
                     static_cast<uint32_t>((H + 63) / 64), static_cast<uint32_t>(T), 1u,
                     refs, 12, &ac, sizeof(ac), 512u, 1u, 1u);
    }

    {
      hrx_buffer_ref_t refs[4] = {
          b_attn_o_.ref(), aux.b_tree_cos_f32[rope_idx].ref(),
          aux.b_tree_sin_f32[rope_idx].ref(), aux.b_tree_depths.ref(),
      };
      struct __attribute__((packed)) RC { int32_t T, H, D, rdim, sp, inv; } rc{T, H, HD, Config::ROPE_DIM, rope_sp, 1};
      ctx_->dispatch(aux.mod_tree_attn, "k_rope_tree_inplace",
                     static_cast<uint32_t>(H), static_cast<uint32_t>(T), 1u,
                     refs, 4, &rc, sizeof(rc), 32u, 1u, 1u);
    }

    gs.post_g[static_cast<size_t>(l)].launch(ctx_->stream());
  };

  if (n_layers > 0) run_layer_tree(0);
  if (engram_.ready() && n_layers > 1 && weights_.layer(1).has_engram) {
    ctx_->flush();
    const auto& rows0 = engram_.wait_and_get(0);
    if (!engram_.last_used_direct(0)) {
      std::memcpy(b_eng_in_.host_ptr(), rows0.data(), rows0.size() * sizeof(uint16_t));
    }
  }
  for (int l = 1; l < std::min(14, n_layers); ++l) run_layer_tree(l);
  if (engram_.ready() && n_layers > 14 && weights_.layer(14).has_engram) {
    ctx_->flush();
    const auto& rows1 = engram_.wait_and_get(1);
    if (!engram_.last_used_direct(1)) {
      std::memcpy(aux.b_eng_in_l14.host_ptr(), rows1.data(), rows1.size() * sizeof(uint16_t));
    }
  }
  for (int l = 14; l < n_layers; ++l) run_layer_tree(l);

  ctx_->sync();
  if (out_logits_t) {
    std::memcpy(out_logits_t, b_logits_.host_ptr(),
                static_cast<size_t>(T) * Config::VOCAB_SIZE * sizeof(float));
  }
}

void Dsv41Engine::commit_tree_path(int slot, const int32_t* tokens, const int32_t* path_nodes, int L) {
  if (slot < 0 || slot >= max_seqs_ || L < 1 || L > 16) {
    throw std::runtime_error("Dsv41Engine::commit_tree_path: invalid slot or L");
  }
  constexpr int HD = Config::HEAD_DIM;
  constexpr int WIN = Config::SLIDING_WINDOW;
  auto& st = slots_[static_cast<size_t>(slot)];
  auto& aux = get_aux(this);
  const int start_pos = aux.tree_last_start_pos;
  const int n_layers = weights_.loaded_layers();
  const size_t win_slot_off = static_cast<size_t>(slot) * win_kv_slot_bytes();
  const size_t row_bytes_bf16 = static_cast<size_t>(HD) * sizeof(uint16_t);
  const size_t stash_layer_bytes = 16u * row_bytes_bf16;

  const auto* stash_base = static_cast<const uint8_t*>(aux.b_tree_win_stash.host_ptr());
  for (int l = 0; l < n_layers; ++l) {
    const uint8_t* lsrc = stash_base + static_cast<size_t>(l) * stash_layer_bytes;
    uint8_t* ldst = static_cast<uint8_t*>(win_kv_pool_[static_cast<size_t>(l)].host_ptr()) + win_slot_off;
    for (int k = 0; k < L; ++k) {
      const int u = path_nodes[k];
      const int rslot = (start_pos + k) & (WIN - 1);
      std::memcpy(ldst + static_cast<size_t>(rslot) * row_bytes_bf16,
                  lsrc + static_cast<size_t>(u) * row_bytes_bf16,
                  row_bytes_bf16);
    }
  }

  const int src_layers[4] = {2, 8, 14, 20};
  const size_t vec_f32_bytes = static_cast<size_t>(HD) * sizeof(float);
  const size_t carry_slot_off = static_cast<size_t>(slot) * comp_carry_slot_bytes();

  for (int kv_src = 0; kv_src < 4; ++kv_src) {
    const int l = src_layers[kv_src];
    if (l >= n_layers) continue;
    const auto& lw = weights_.layer(l);
    const int cr = Config::compress_ratio(l);
    const size_t comp_slot_off = static_cast<size_t>(slot) * comp_kv_slot_bytes(kv_src);
    const size_t idx_k_slot_off = static_cast<size_t>(slot) * idx_k_slot_bytes(kv_src);
    const int lat_start_slot = start_pos / cr;
    int lat_count = 0;

    if (cr == 1) {
      const auto* s_lat = static_cast<const uint8_t*>(aux.b_tree_comp_lat_l20.host_ptr());
      auto* d_lat = static_cast<uint8_t*>(aux.b_tree_commit_lat.host_ptr());
      for (int k = 0; k < L; ++k) {
        std::memcpy(d_lat + static_cast<size_t>(k) * row_bytes_bf16,
                    s_lat + static_cast<size_t>(path_nodes[k]) * row_bytes_bf16,
                    row_bytes_bf16);
      }
      lat_count = L;
    } else {
      const auto* s_kv = static_cast<const uint8_t*>(aux.b_tree_comp_kv_f32[kv_src].host_ptr());
      const auto* s_sc = static_cast<const uint8_t*>(aux.b_tree_comp_sc_f32[kv_src].host_ptr());
      auto* d_kv = static_cast<uint8_t*>(aux.b_tree_commit_kv.host_ptr());
      auto* d_sc = static_cast<uint8_t*>(aux.b_tree_commit_sc.host_ptr());
      for (int k = 0; k < L; ++k) {
        const int u = path_nodes[k];
        std::memcpy(d_kv + static_cast<size_t>(k) * vec_f32_bytes,
                    s_kv + static_cast<size_t>(u) * vec_f32_bytes, vec_f32_bytes);
        std::memcpy(d_sc + static_cast<size_t>(k) * vec_f32_bytes,
                    s_sc + static_cast<size_t>(u) * vec_f32_bytes, vec_f32_bytes);
      }
      const int has_carry = (start_pos & 1);
      const int avail = has_carry + L;
      lat_count = avail / 2;
      if (lat_count > 0) {
        ops_.compressor_pool2_batch(*ctx_, aux.b_tree_commit_lat, 0, aux.b_tree_commit_kv, aux.b_tree_commit_sc,
                                    comp_carry_kv_pool_[static_cast<size_t>(kv_src)],
                                    comp_carry_sc_pool_[static_cast<size_t>(kv_src)],
                                    lw.comp_norm, lat_count, has_carry, HD, Config::RMS_EPS,
                                    carry_slot_off);
      }
      for (int k = 0; k < L; ++k) {
        const int p = start_pos + k;
        if ((p & 1) == 0) {
          const int rslot = (p >> 1) & (kCarryRingSlots - 1);
          ctx_->copy_d2d(aux.b_tree_commit_kv, static_cast<size_t>(k) * vec_f32_bytes,
                         aux.carry_kv_ring[static_cast<size_t>(slot)][static_cast<size_t>(kv_src)],
                         static_cast<size_t>(rslot) * vec_f32_bytes, vec_f32_bytes);
          ctx_->copy_d2d(aux.b_tree_commit_sc, static_cast<size_t>(k) * vec_f32_bytes,
                         aux.carry_sc_ring[static_cast<size_t>(slot)][static_cast<size_t>(kv_src)],
                         static_cast<size_t>(rslot) * vec_f32_bytes, vec_f32_bytes);
          aux.carry_ring_pos[static_cast<size_t>(slot)][static_cast<size_t>(rslot)] = p;
        }
      }
      if ((avail & 1) == 1) {
        ctx_->copy_d2d(aux.b_tree_commit_kv, static_cast<size_t>(L - 1) * vec_f32_bytes,
                       comp_carry_kv_pool_[static_cast<size_t>(kv_src)], carry_slot_off, vec_f32_bytes);
        ctx_->copy_d2d(aux.b_tree_commit_sc, static_cast<size_t>(L - 1) * vec_f32_bytes,
                       comp_carry_sc_pool_[static_cast<size_t>(kv_src)], carry_slot_off, vec_f32_bytes);
      }
    }

    if (lat_count > 0) {
      ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src)],
                         comp_slot_off + static_cast<size_t>(lat_start_slot) * Config::COMP_KV_SLOT_BYTES,
                         aux.b_tree_commit_lat, 0, b_cos_[1], lat_count, HD, lat_start_slot * cr, cr);
      if (lw.has_indexer_kv) {
        ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, aux.b_tree_commit_lat, 0, lw.idx_wk, 0,
                         lat_count, Config::INDEX_HEAD_DIM, HD, true);
        ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src)],
                                      idx_k_slot_off + static_cast<size_t>(lat_start_slot) * Config::IDX_K_SLOT_BYTES,
                                      b_idx_k_tmp_, 0, lw.idx_k_norm, b_cos_[1],
                                      lat_count, lat_start_slot * cr, cr, Config::RMS_EPS);
      }
    }
    ctx_->sync();
  }

  if (dspark_ready() && n_layers > Config::DSPARK_TARGET_LAYERS[2]) {
    constexpr size_t mh_row_bytes = static_cast<size_t>(3 * Config::HIDDEN_SIZE) * sizeof(uint16_t);
    auto* mh = static_cast<uint8_t*>(dspark_->main_hiddens_buf_mut().host_ptr());
    std::vector<uint8_t> tmp(static_cast<size_t>(L) * mh_row_bytes);
    for (int k = 0; k < L; ++k) {
      std::memcpy(tmp.data() + static_cast<size_t>(k) * mh_row_bytes,
                  mh + static_cast<size_t>(path_nodes[k]) * mh_row_bytes,
                  mh_row_bytes);
    }
    std::memcpy(mh, tmp.data(), tmp.size());
    dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(), slot, L, start_pos, b_cos_[0], 0);
  }

  std::vector<int32_t> win_toks(static_cast<size_t>(L));
  for (int k = 0; k < L; ++k) win_toks[static_cast<size_t>(k)] = tokens[path_nodes[k]];
  push_slot_engram_hist(slot, win_toks.data(), L);
  st.cur_pos = start_pos + L;
}

}  // namespace dsv41
