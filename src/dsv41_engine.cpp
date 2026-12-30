#include <optional>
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
#include <numeric>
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
constexpr int kTreeAttnParts = 8;  // most workgroups to split one tree node's keys over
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


inline bool dispatch_sparse_attn(const Dsv41OpsHrx& ops, const htr::HrxContext& ctx,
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
                                 bool ced_clamp = false,
                                 int n_comp_slots = 0,
                                 const htr::HrxBuffer* rope_cos_f32 = nullptr,
                                 const htr::HrxBuffer* rope_sin_f32 = nullptr) {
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
  } else if (T >= 2 && ops.has_loom_mqa_v6_bk32() && !mqa_wmma_disabled() && H == 64 && D == 512) {
    ops.sparse_attn_mqa_wmma_v2(ctx, out_bf16, 0, q_bf16, 0, win_kv_bf16, win_size, win_is_ring, win_base_pos,
                                comp_kv_nvfp4, comp_idxs_i32, cidx_off, n_comp_sel, attn_sink_f32, nullptr, nullptr,
                                T, H, D, /*rope_dim=*/0, start_pos, scale, 0, 0, win_kv_off, comp_kv_off, false, n_comp_slots);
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
    return ops.sparse_attn_off(ctx, out_bf16, 0, q_bf16, 0,
                               win_kv_bf16, win_size, win_is_ring, win_base_pos,
                               comp_kv_nvfp4, comp_idxs_i32, n_comp_sel,
                               attn_sink_f32, T, H, D, start_pos, scale,
                               win_kv_off, comp_kv_off, cidx_off,
                               rope_cos_f32, rope_sin_f32);
  }
  return false;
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

// Prefill queues thousands of dispatches per chunk; submitting them in small groups is about 10% faster than all at once.
struct PrefillSubmit {
  const htr::HrxContext& ctx;
  const bool on;
  PrefillSubmit(const htr::HrxContext& c, int T) : ctx(c), on(T >= 64) { if (on) ctx.set_flush_every(16); }
  ~PrefillSubmit() { if (on) ctx.set_flush_every(0); }
};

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
  bool streaming = false;
  std::array<uint8_t, Config::NUM_LAYERS> stream_use_msu3_f16{};
  std::array<uint8_t, Config::NUM_LAYERS> stream_fused_next_pre{};
  std::array<htr::HrxGraph, Config::NUM_LAYERS> pre_g;
  std::array<htr::HrxGraph, Config::NUM_LAYERS> post_g;
  std::array<htr::HrxGraph, Config::NUM_LAYERS> stream_route_g;
  std::array<htr::HrxGraph, Config::NUM_LAYERS> stream_sh_g;
  std::array<htr::HrxGraph, Config::NUM_LAYERS> stream_tail_g;
  std::array<htr::HrxGraph, Config::NUM_LAYERS> stream_tail_pre_g;
  // 3 unbroken Super-Segment graphs with batched compressors (L00 | L01..L13 | L14..L39+head),
  // or 7-segment fallback when DSV41_NO_BATCH_COMP=1.
  std::array<htr::HrxGraph, 7> super_g;
  bool has_super_g = false;
  bool super_has_head = false;
  bool super_has_argmax = false;
};


struct MissTimelineAgg {
  struct Bucket {
    uint64_t cnt = 0;
    uint64_t sum_miss = 0;
    double ev_wait_us = 0;
    double req_q_us = 0;
    double io_wake_us = 0;
    double pass_a_sub_us = 0;
    double first_cqe_us = 0;
    double gu_min_us = 0;
    double gu_max_us = 0;
    double all_min_us = 0;
    double all_max_us = 0;
    double drv0_us = 0;
    double drv1_us = 0;
    double wake_us = 0;
    double blk_gu_us = 0;
    double blk_w2_us = 0;
    double moe_wall_us = 0;
    uint64_t drv0_bytes = 0;
    uint64_t drv1_bytes = 0;
  };
  Bucket b[6]; // 0, 1, 2, 3, 4, 5+ misses
  uint64_t t_ev_enter_ns = 0;
  uint64_t t_ev_done_ns = 0;
  uint64_t t_req_done_ns = 0;
  int cur_layer = -1;
  int cur_T = 0;
  uint64_t total_layers = 0;

  static inline uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
  }

  void dump_and_reset(const char* label) {
    uint64_t tot = 0;
    for (int i = 0; i < 6; ++i) tot += b[i].cnt;
    if (tot == 0) return;
    std::printf("\n=== [MISS_TIMELINE] %s (layers=%llu) ===\n", label, (unsigned long long)tot);
    std::printf("%-5s %6s %5s | %7s %6s %6s %7s | %7s %7s %7s %7s %7s | %7s %7s | %6s %7s %7s %7s\n",
                "nMiss", "layers", "avgM",
                "evWait", "reqQ", "ioWak", "passA",
                "1stCQE", "guMin", "guMax", "allMin", "allMax",
                "drv0(P)", "drv1(L)",
                "wake", "blkGU", "blkW2", "moeWal");
    for (int i = 0; i < 6; ++i) {
      const auto& x = b[i];
      if (!x.cnt) continue;
      double c = static_cast<double>(x.cnt);
      const char* nm = (i == 5) ? "5+" : (i == 0 ? "0" : (i == 1 ? "1" : (i == 2 ? "2" : (i == 3 ? "3" : "4"))));
      std::printf("%-5s %6llu %5.2f | %7.1f %6.1f %6.1f %7.1f | %7.1f %7.1f %7.1f %7.1f %7.1f | %7.1f %7.1f | %6.1f %7.1f %7.1f %7.1f\n",
                  nm, (unsigned long long)x.cnt, x.sum_miss / c,
                  x.ev_wait_us / c, x.req_q_us / c, x.io_wake_us / c, x.pass_a_sub_us / c,
                  x.first_cqe_us / c, x.gu_min_us / c, x.gu_max_us / c, x.all_min_us / c, x.all_max_us / c,
                  x.drv0_us / c, x.drv1_us / c,
                  x.wake_us / c, x.blk_gu_us / c, x.blk_w2_us / c, x.moe_wall_us / c);
    }
    std::fflush(stdout);
    for (int i = 0; i < 6; ++i) b[i] = Bucket{};
  }
  ~MissTimelineAgg() { dump_and_reset("SUMMARY"); }
};
static MissTimelineAgg g_miss_tl;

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
  const htr::HrxBuffer* prefill_eng_in_override = nullptr;
  bool lf_attn_mhc_pre_ready = false;
  const htr::HrxBuffer* lf_attn_x_override = nullptr;
  const htr::HrxBuffer* lf_moe_xrot_dst = nullptr;
  size_t lf_moe_xrot_off = 0;
  bool lf_moe_xrot_done = false;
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
  // Last encoder rows of each unfinished prompt, so several prompts can be in flight at once.
  struct PrefillStash {
    htr::HrxBuffer h, pre;
    htr::HrxBuffer x, pre_next, post, comb;  // L20 inputs, kept only for whole prompts that fit in the tail
    int len = 0;
    int pos = -1;
  };
  std::vector<PrefillStash> pf_stash;
  htr::HrxBuffer b_shared_mh;  // draft-model inputs of a shared step, [rows, 3 * HIDDEN_SIZE]
  // Chunked YOCO CED state for step_mixed_yoco (1 active chunked prefill job at a time).
  int mixed_ced_slot = -1;
  int mixed_ced_pos = 0;
  bool mixed_ced_active = false;
  htr::HrxModule mod_w6_graph_utils;
  bool has_w6_fill_cids = false;
  htr::HrxBuffer b_rope_cos_f32[2];
  htr::HrxBuffer b_rope_sin_f32[2];
  int rope_table_cap = 0;
  int full_rope_need = 0;
  htr::HrxBuffer b_batch_pos;
  // Large contexts have no full RoPE tables, so decode_batch fills one row per sequence here (b_batch_pos is then 0, 1, ...).
  htr::HrxBuffer b_batch_cos_f32[2], b_batch_sin_f32[2];
  bool has_rope_tables() const {
    return full_rope_need > 0 && rope_table_cap >= full_rope_need &&
           b_rope_cos_f32[0] && b_rope_sin_f32[0] && b_rope_cos_f32[1] && b_rope_sin_f32[1];
  }
  bool has_rope_range(int end_pos) const {
    return end_pos > 0 && end_pos <= rope_table_cap &&
           b_rope_cos_f32[0] && b_rope_sin_f32[0] && b_rope_cos_f32[1] && b_rope_sin_f32[1];
  }
  htr::HrxBuffer b_batch_attn_meta; // [NUM_LAYERS, max_seqs_, 4] I32 (host-mapped)
  htr::HrxBuffer b_ragged_seqs;     // [NUM_LAYERS, max_seqs_] RaggedSeq (host-mapped)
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
  htr::HrxBuffer b_lane_rlogits, b_lane_sh_gate, b_lane_sh_up, b_lane_sh_mid;  // for layers that overlap the two expert paths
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
  htr::HrxBuffer b_tree_part_o, b_tree_part_ml;  // unfinished sums when the keys are split over workgroups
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
  hrx_event_t stream_route_ev = nullptr;
  hrx_event_t stream_tail_la_ev = nullptr;
  htr::HrxBuffer b_la_x;                // BF16 [kMaxVerifyGraphT, D] for Probe B
  htr::HrxBuffer b_la_logits;           // F32 [kMaxVerifyGraphT, E]
  htr::HrxBuffer b_la_idx[3];           // I32 [kMaxVerifyGraphT, 8] host-mapped (L+1, L+2, L+3)
  htr::HrxBuffer b_la_w[3];             // F32 [kMaxVerifyGraphT, 8] host-mapped (router weights!)
  int la_depth = 0;
  int la_topk = 6;
  int la_probe_mode = 0;                // 0=Probe A (route_g), 1=Probe B1 (tail_pre_g), 2=Probe B2 (split tail_g)
  int pending_tail_la_layer = -1;
  int pending_tail_la_T = 0;
  ~EngineAux() {
    if (stream_route_ev) {
      hrx_event_release(stream_route_ev);
      stream_route_ev = nullptr;
    }
    if (stream_tail_la_ev) {
      hrx_event_release(stream_tail_la_ev);
      stream_tail_la_ev = nullptr;
    }
  }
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

static void issue_router_lookahead_for_layer(HtrExpertCache& cache, EngineAux& aux, int src_l, int T) {
  constexpr int E = Config::N_ROUTED_EXPERTS;
  if (aux.la_depth <= 0 || T <= 0 || T > kMaxVerifyGraphT || !aux.b_la_idx[0]) return;
  static const int max_per_l_env = []() {
    const char* e = std::getenv("DSV41_LA_MAX_PER_LAYER");
    return (e && *e) ? std::max(1, std::atoi(e)) : 0;
  }();
  static const int max_active_env = []() {
    const char* e = std::getenv("DSV41_LA_MAX_ACTIVE");
    return (e && *e) ? std::max(1, std::atoi(e)) : 0;
  }();
  static const int min_freq_mt = []() {
    const char* e = std::getenv("DSV41_LA_MIN_FREQ");
    return (e && *e) ? std::max(1, std::atoi(e)) : 2;
  }();
  static const int max_rank_t1 = []() {
    const char* e = std::getenv("DSV41_LA_MAX_RANK");
    return (e && *e) ? std::max(1, std::atoi(e)) : 6;
  }();
  static const float min_w_gate = []() {
    const char* e = std::getenv("DSV41_LA_MIN_W");
    return (e && *e) ? std::strtof(e, nullptr) : 0.0f;
  }();
  static const int rank0_bypass = []() {
    const char* e = std::getenv("DSV41_LA_RANK0_BYPASS");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  const int max_per_l = (max_per_l_env > 0) ? max_per_l_env : ((T == 1) ? 2 : 3);
  const int max_active = (max_active_env > 0) ? max_active_env : ((T == 1) ? 3 : 4);
  const int la_k = aux.la_topk;
  const int req_freq = (T >= 2) ? min_freq_mt : 1;
  std::vector<int> cands;
  cands.reserve(static_cast<size_t>(max_per_l));
  for (int d = 1; d <= aux.la_depth; ++d) {
    const int tl = src_l + d;
    if (tl >= Config::NUM_LAYERS) break;
    const auto* pids = static_cast<const int32_t*>(aux.b_la_idx[d - 1].host_ptr());
    const auto* pws  = static_cast<const float*>(aux.b_la_w[d - 1].host_ptr());
    if (!pids) continue;
    uint8_t freq[E] = {};
    uint8_t best_r[E];
    float sum_w[E] = {};
    float max_w[E] = {};
    int touched[128];
    int n_t = 0;
    const int lim_k = std::min(la_k, max_rank_t1);
    for (int t = 0; t < T; ++t) {
      for (int k = 0; k < lim_k; ++k) {
        const int le = pids[t * la_k + k];
        if (le < 0 || le >= E) continue;
        const int gid = tl * E + le;
        if (cache.is_cached_or_loading(gid)) continue;
        const float wk = pws ? pws[t * la_k + k] : 0.0f;
        if (freq[le] == 0) {
          best_r[le] = static_cast<uint8_t>(k);
          max_w[le] = wk;
          if (n_t < 128) touched[n_t++] = le;
        } else {
          if (static_cast<uint8_t>(k) < best_r[le]) best_r[le] = static_cast<uint8_t>(k);
          if (wk > max_w[le]) max_w[le] = wk;
        }
        sum_w[le] += wk;
        if (freq[le] < 255) freq[le]++;
      }
    }
    if (n_t == 0) continue;
    int filt[128];
    int n_f = 0;
    for (int i = 0; i < n_t; ++i) {
      const int le = touched[i];
      const bool ok_freq = (freq[le] >= req_freq) || (rank0_bypass && best_r[le] < rank0_bypass);
      const bool ok_w = (min_w_gate <= 0.0f) || (max_w[le] >= min_w_gate);
      if (ok_freq && ok_w) filt[n_f++] = le;
    }
    if (n_f == 0) continue;
    cands.clear();
    const int take = std::min(n_f, max_per_l);
    for (int pi = 0; pi < take; ++pi) {
      int best_i = pi;
      for (int j = pi + 1; j < n_f; ++j) {
        const int ea = filt[j], eb = filt[best_i];
        if (freq[ea] > freq[eb] ||
            (freq[ea] == freq[eb] && (sum_w[ea] > sum_w[eb] || (sum_w[ea] == sum_w[eb] && best_r[ea] < best_r[eb])))) {
          best_i = j;
        }
      }
      std::swap(filt[pi], filt[best_i]);
      cands.push_back(tl * E + filt[pi]);
    }
    if (!cands.empty()) {
      cache.prefetch_layer(tl, cands, max_per_l, max_active);
    }
  }
}

static void drain_tail_router_lookahead(const htr::HrxContext& ctx, HtrExpertCache& cache, EngineAux& aux) {
  if (aux.pending_tail_la_layer < 0 || !aux.stream_tail_la_ev) return;
  static const uint32_t wait_flags = []() -> uint32_t {
    const char* e = std::getenv("DSV41_EVENT_WAIT_MODE");
    int m = (e && *e) ? std::atoi(e) : 1;
    if (m == 2) return HRX_WAIT_FLAG_ACTIVE;
    if (m == 1) return HRX_WAIT_FLAG_YIELD;
    return HRX_WAIT_FLAG_NONE;
  }();
  ctx.flush();
  ctx.sync_event(aux.stream_tail_la_ev, wait_flags);
  const int src_l = aux.pending_tail_la_layer;
  const int la_t = aux.pending_tail_la_T;
  aux.pending_tail_la_layer = -1;
  issue_router_lookahead_for_layer(cache, aux, src_l, la_t);
}


}  // namespace

Dsv41Engine::Dsv41Engine() = default;

static uint64_t read_mem_available_bytes_engine() {
  std::FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  uint64_t kb = 0;
  while (std::fgets(line, sizeof(line), f)) {
    if (std::strncmp(line, "MemAvailable:", 13) == 0) {
      unsigned long long v = 0;
      if (std::sscanf(line + 13, "%llu", &v) == 1) kb = static_cast<uint64_t>(v);
      break;
    }
  }
  std::fclose(f);
  return kb * 1024ULL;
}

Dsv41Engine::~Dsv41Engine() {
  if (npu_sh_) npu_sh_->wait_npu_done();
  if (ctx_) { try { ctx_->sync(); } catch (...) {} }
  if (moe_streaming_) {
    save_hot_experts_now();
    crystal_prefetch_.shutdown();
    if (!streaming_pinned_prev_.empty()) {
      expert_cache_.unpin_slots(streaming_pinned_prev_);
      streaming_pinned_prev_.clear();
    }
    expert_cache_.shutdown();
  }
  npu_sh_.reset();
  engram_.shutdown();
  g_miss_tl.dump_and_reset("ENGINE_SHUTDOWN");
  drop_aux(this);
}

void Dsv41Engine::save_hot_experts_now() const {
  if (moe_streaming_ && !opts_.save_hot_experts.empty()) {
    expert_cache_.save_hot_experts(opts_.save_hot_experts);
  }
}

int Dsv41Engine::recommended_dspark_k(int base_k) const {
  if (!moe_streaming_ || !opts_.spec_shed || base_k <= 0) return base_k;
  const float bud = static_cast<float>(std::max(1, opts_.spec_miss_budget));
  if (ema_moe_misses_per_tok_ >= 2.0f * bud) return 0;
  if (ema_moe_misses_per_tok_ >= bud) return std::max(1, base_k / 2);
  return base_k;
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

void Dsv41Engine::npu_touch() const {
  if (npu_sh_) npu_sh_->touch();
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
  l39_shortcut_ = !env_flag_enabled("DSV41_NO_L39_SHORTCUT");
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

  // Phase 3A: Decide resident vs SSD-streamed MoE via authoritative .meta pre-scan
  MoePrescanInfo moe_scan;
  if (opts_.moe_streaming_mode == "on") {
    moe_streaming_ = true;
    moe_scan = Dsv41Weights::prescan_moe(opts_.model_dir, opts_.load_layers);
  } else if (opts_.moe_streaming_mode == "off") {
    moe_streaming_ = false;
  } else {
    moe_scan = Dsv41Weights::prescan_moe(opts_.model_dir, opts_.load_layers);
    // Auto mode enables K3P SSD streaming strictly for K3Plus (k4 in {12,16}) models
    // so 1.55/1.65 bpw (mixed k4 in {4..12}) ALWAYS stay on their zero-overhead RAM-resident path.
    moe_streaming_ = (moe_scan.routed_moe_qw_bytes > 0) && moe_scan.is_k3p;
  }
  int num_pool_a_layers = 0, num_pool_b_layers = 0;
  for (int l = 0; l < moe_scan.num_layers; ++l) {
    if (moe_scan.layer_pool_id[static_cast<size_t>(l)] == 0) num_pool_a_layers++;
    else num_pool_b_layers++;
  }
  if (moe_streaming_) {
    opts_.use_graph = false;
    htr_.set_t16_min_t(1);
    if (!htr_.has_moe_k3p() || !htr_.has_moe_k3p_f16()) {
      throw std::runtime_error("Dsv41Engine: K3P streaming mode requires htr_w11_moe_k3p*.hsaco");
    }
    // Layer-First streaming prefill hard-caps micro-chunks to ub <= 2048; capping max_t_ here
    // reclaims ~2.4 GiB of unused T=11264 scratch buffers and hands ~190 extra resident expert
    // slots straight to HtrExpertCache with identical OS headroom (opt-out: DSV41_STREAM_KEEP_MAX_T=1).
    if (!env_flag_enabled("DSV41_STREAM_KEEP_MAX_T") && max_t_ > 2048) {
      max_t_ = 2048;
    }
    std::printf("[Dsv41Engine] MoE streaming ENABLED (mode=%s, max_t=%d, raw_moe=%.2f GiB, poolA=%dL poolB=%dL, w13=0x%06X w2=0x%06X)\n",
                opts_.moe_streaming_mode.c_str(), max_t_,
                static_cast<double>(moe_scan.routed_moe_qw_bytes) / (1024.0 * 1024.0 * 1024.0),
                num_pool_a_layers, num_pool_b_layers,
                moe_scan.w13_k4_mask, moe_scan.w2_k4_mask);
  }

  const bool want_dspark = (opts_.dspark_k > 0);
  weights_.load(ctx, opts_.model_dir, opts_.load_threads,
                opts_.load_layers, opts_.load_head, want_dspark,
                opts_.enable_engram, moe_streaming_);

  if (opts_.enable_engram) {
    const std::string& ed = opts_.engram_dir.empty() ? opts_.model_dir : opts_.engram_dir;
    bool ok = engram_.init_dir(ed, opts_.engram_meta_bin, opts_.engram_lru_mib);
    if (!ok) {
      std::fprintf(stderr,
                   "[Dsv41Engine] WARNING: Engram SSD reader not ready (continuing without Engram)\n");
    } else if (moe_streaming_) {
      engram_.set_io_arbiter(&io_arbiter_);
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

  if (moe_streaming_) {
    // Size UMA expert cache AFTER all resident weights, KV pools, Engram, and DSpark are allocated!
    const uint64_t avail_b = read_mem_available_bytes_engine();
    const double avail_gib = static_cast<double>(avail_b) / (1024.0 * 1024.0 * 1024.0);
    const double safe_headroom = std::max(2.0, opts_.headroom_gb);
    const double max_safe_gib = std::max(4.0, avail_gib - safe_headroom);
    double target_gib = (opts_.expert_cache_gb > 0.0)
                            ? std::min(opts_.expert_cache_gb, max_safe_gib)
                            : max_safe_gib;
    if (opts_.expert_cache_gb > max_safe_gib) {
      std::fprintf(stderr,
                   "[Dsv41Engine] WARNING: clamping --expert-cache-gb %.1f -> %.1f GiB "
                   "(MemAvailable=%.1f GiB, headroom=%.1f GiB)\n",
                   opts_.expert_cache_gb, target_gib, avail_gib, safe_headroom);
    }
    const double target_bytes = target_gib * 1024.0 * 1024.0 * 1024.0;
    float pa_raw = opts_.pool_a_frac;
    if (const char* ep = std::getenv("DSV41_POOL_A_FRAC"); ep && *ep) {
      pa_raw = static_cast<float>(std::atof(ep));
    }
    const float pa_frac = std::clamp(pa_raw, 0.25f, 0.85f);
    const int max_a_experts = std::max(384, num_pool_a_layers * Config::N_ROUTED_EXPERTS);
    const int max_b_experts = std::max(384, num_pool_b_layers * Config::N_ROUTED_EXPERTS);
    int slots_a = static_cast<int>((target_bytes * pa_frac) / static_cast<double>(K3P_POOL_A_BYTES));
    int slots_b = static_cast<int>((target_bytes * (1.0f - pa_frac)) / static_cast<double>(K3P_POOL_B_BYTES));
    slots_a = std::clamp(slots_a, 64, max_a_experts);
    slots_b = std::clamp(slots_b, 64, max_b_experts);
    // If one pool hit its full-model ceiling, give surplus bytes to the other pool
    const double used_bytes = static_cast<double>(slots_a) * K3P_POOL_A_BYTES +
                              static_cast<double>(slots_b) * K3P_POOL_B_BYTES;
    if (used_bytes + static_cast<double>(K3P_POOL_B_BYTES) < target_bytes) {
      const double rem_b = target_bytes - used_bytes;
      if (slots_a < max_a_experts) {
        slots_a = std::min(max_a_experts, slots_a + static_cast<int>(rem_b / static_cast<double>(K3P_POOL_A_BYTES)));
      } else if (slots_b < max_b_experts) {
        slots_b = std::min(max_b_experts, slots_b + static_cast<int>(rem_b / static_cast<double>(K3P_POOL_B_BYTES)));
      }
    }

    HtrExpertCache::Options copts;
    copts.num_slots_a = slots_a;
    copts.num_slots_b = slots_b;
    copts.io_qd = std::clamp(opts_.io_qd, 16, 128);
    copts.load_layers = weights_.loaded_layers();
    copts.packed_dirs = opts_.packed_dirs;
    if (copts.packed_dirs.empty()) {
      const std::string auto_pack = opts_.model_dir + "/k3p_pack";
      std::FILE* fchk = std::fopen((auto_pack + "/k3p_index.bin").c_str(), "rb");
      if (fchk) {
        std::fclose(fchk);
        copts.packed_dirs.push_back(auto_pack);
      }
    }
    expert_cache_.init(ctx, opts_.model_dir, copts, &io_arbiter_);
    weights_.attach_streaming_arena(expert_cache_.arena_buffer());
    for (int l = 0; l < weights_.loaded_layers(); ++l) {
      const auto& lw = weights_.layer(l);
      expert_cache_.attach_layer_meta(
          l,
          static_cast<uint64_t*>(lw.moe.w13.meta.host_ptr()),
          static_cast<uint64_t*>(lw.moe.w2.meta.host_ptr()),
          lw.moe.w13.orig_meta_info,
          lw.moe.w2.orig_meta_info);
    }
    if (!opts_.load_hot_experts.empty()) {
      expert_cache_.preload_hot_experts(opts_.load_hot_experts);
    }
    if (!opts_.crystal_moe_prefetch_bin.empty()) {
      if (crystal_prefetch_.init(opts_.crystal_moe_prefetch_bin)) {
        crystal_prefetch_.start_async_worker([this](int target_l, const std::vector<int>& eids) {
          expert_cache_.prefetch_layer(target_l, eids);
        });
      }
    }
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

  Dsv41Vision::set_max_image_tokens(opts_.vision_max_tokens);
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
    // Table-free FP64-turns RoPE for >64K multi-seq decode, while keeping a compact 64K-pos
    // (32 MiB total) table so fused Q/O RoPE + MQA-BF16 + AO/OA padding stay active at 1M ctx!
    // Explicit DSV41_ROPE_CW=1 disables all RoPE tables; DSV41_ROPE_CW=0 forces full max_seq_len.
    const char* rope_cw_env = std::getenv("DSV41_ROPE_CW");
    const bool explicit_cw_on  = (rope_cw_env && *rope_cw_env && rope_cw_env[0] != '0');
    const bool explicit_cw_off = (rope_cw_env && *rope_cw_env && rope_cw_env[0] == '0');
    const char* cap_env = std::getenv("DSV41_ROPE_TABLE_CAP");
    const int def_cap = (cap_env && *cap_env) ? std::max(0, std::atoi(cap_env)) : 65536;
    const int full_n = std::max(1, opts_.max_seq_len);
    const int n_pos = explicit_cw_on ? 0 : (explicit_cw_off || full_n < 131072 ? full_n : std::min(full_n, def_cap));
    aux.full_rope_need = full_n;
    aux.rope_table_cap = aux.has_batch_rope ? n_pos : 0;
    if (aux.has_batch_rope && n_pos > 0) {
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
    if (aux.has_batch_rope && n_pos < full_n) {
      const size_t bytes = static_cast<size_t>(kMaxBatchGraphB) * kHalf * sizeof(float);
      aux.b_batch_cos_f32[idx] = ctx_->alloc_buffer(bytes, true, true);
      aux.b_batch_sin_f32[idx] = ctx_->alloc_buffer(bytes, true, true);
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
      alloc((static_cast<size_t>(max_seqs_) + 1) * Config::INDEX_TOPK * sizeof(int32_t));
  // The extra row is 0, 1, 2, ... for sequences short enough to read all of their compressed history.
  std::iota(static_cast<int32_t*>(comp_idxs_pool_.host_ptr()) + static_cast<size_t>(max_seqs_) * Config::INDEX_TOPK,
            static_cast<int32_t*>(comp_idxs_pool_.host_ptr()) + (static_cast<size_t>(max_seqs_) + 1) * Config::INDEX_TOPK, 0);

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
  const size_t idx_q_t = std::min<size_t>(T, std::max<size_t>(idx_t, 512u));
  idx_strip_ = static_cast<int>(std::max<size_t>(1, idx_t));
  idx_q_cap_ = static_cast<int>(std::max<size_t>(1, idx_q_t));
  const size_t cb_stride = static_cast<size_t>((max_comp_cap_ + 63) >> 6);
  const bool lean_moe = htr_.moe_one_pass(weights_.layer(0).moe);
  // MoE on the packed weights runs a whole prefill chunk in one pass (up to 16384 tokens), so its scratch must hold
  // all of T. The unpacked path splits into passes of at most 2048 tokens.
  // In K3P streaming mode, b_moe_mid_ is ONLY used for T<=48 decode (prefill uses fused256 -> b_moe_h_ -> BF16 b_moe_out_).
  const size_t moe_t = std::min(T, static_cast<size_t>(lean_moe ? 16384 : 4096));
  const size_t moe_mid_b = moe_streaming_
      ? (48u * K * (2 * INTER) * sizeof(float))
      : (lean_moe ? std::max<size_t>(48u * K * (2 * INTER) * sizeof(float), moe_t * K * (2 * INTER) * sizeof(uint16_t))
                  : (moe_t * K * (2 * INTER) * sizeof(float)));
  const size_t moe_h_b   = (lean_moe || moe_streaming_)
      ? std::max<size_t>(48u * K * INTER * sizeof(uint16_t), moe_t * K * INTER * sizeof(uint16_t))
      : (moe_t * K * INTER * sizeof(uint16_t));
  const size_t moe_out_b = (lean_moe || moe_streaming_)
      ? std::max<size_t>(48u * K * D * sizeof(float), moe_t * K * D * sizeof(uint16_t))
      : (moe_t * K * D * sizeof(float));
  // Rotated input: fit one full FP16 woa8 pass up to T=2048 (132 MiB) to halve wo_a weight reads & dispatches.
  const size_t woa8_f16_1pass = env_flag_enabled("DSV41_NO_WOA8_1PASS")
      ? 0u : (std::min<size_t>(T, 2048u) * 8u * (4096u + 128u) * sizeof(uint16_t));
  const size_t sx_bytes = std::max({T * 8u * 4352u, woa8_f16_1pass,
                                    max_logits_t * 2u * static_cast<size_t>(D) * sizeof(uint16_t)});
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
  add_item(b_idx_q_,       idx_q_t * Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM * sizeof(uint16_t), 10, 16);
  add_item(b_idx_w_,       idx_q_t * Config::INDEX_N_HEADS * sizeof(float), 10, 16);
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
  if (moe_streaming_) {
    b_topk_idx_ = alloc(T * K * sizeof(int32_t));
    b_topk_w_   = alloc(T * K * sizeof(float));
    const size_t max_pairs = std::max<size_t>(T * K, 36864u);
    const size_t max_k3p_groups = std::max<size_t>(2048u, static_cast<size_t>(E) + max_pairs / 256u + 64u);
    b_k3p_grp_e_      = alloc(max_k3p_groups * sizeof(int32_t));
    b_dec_hbm_plan_   = alloc(static_cast<size_t>(Config::NUM_LAYERS) * 16384u);
    b_dec_hbm_mid_    = alloc_dev(48u * static_cast<size_t>(K) * 2u * static_cast<size_t>(Config::MOE_INTER_SIZE) * sizeof(float));
    b_k3p_grp_off_    = alloc(max_k3p_groups * sizeof(int32_t));
    b_k3p_grp_cnt_    = alloc(max_k3p_groups * sizeof(int32_t));
    b_k3p_ssl_        = alloc(max_pairs * sizeof(int32_t));
    b_k3p_stk_        = alloc(max_pairs * sizeof(int32_t));
    b_k3p_ngrp_       = alloc(64);
    b_k3p_d8_lsl_     = alloc(288u * sizeof(int32_t));
    b_k3p_d8_topk_    = alloc(288u * sizeof(int32_t));
    b_k3p_sc_tok_ids_ = alloc(max_pairs * sizeof(int32_t));
    b_k3p_sc_tok_off_ = alloc(max_pairs * sizeof(int32_t));
    b_k3p_sc_tok_cnt_ = alloc(max_pairs * sizeof(int32_t));
    b_k3p_sc_pair_idx_= alloc(max_pairs * sizeof(int32_t));
    b_k3p_sc_pair_w_  = alloc(max_pairs * sizeof(float));
  } else {
    add_item(b_topk_idx_,    T * K * sizeof(int32_t), 17, 25);
    add_item(b_topk_w_,      T * K * sizeof(float), 17, 25);
  }
  const size_t sh_f32_bytes = T * INTER * sizeof(float);
  add_item(b_sh_gate_,     sh_f32_bytes, 19, 20);
  add_item(b_sh_up_,       sh_f32_bytes, 19, 20);
  add_item(b_sh_mid_,      T * INTER * sizeof(uint16_t), 20, 21);
  add_item(b_ffn_acc_,     T * D * sizeof(float), 21, 25);
  add_item(b_moe_xrot_,    T * D * sizeof(uint16_t), 18, moe_streaming_ ? 25 : 22);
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
  b_last_main_h_ = alloc_dev(64); // legacy unused placeholder (DSpark reads b_h_ directly)
  ced_stash_len_ = 0;

  auto& aux = get_aux(this);
  aux.pending_graph_t = 1;
  for (auto& gs : aux.verify_graphs) {
    gs.ready = false;
    gs.layers = 0;
    gs.engram = false;
    gs.dspark = false;
    gs.streaming = false;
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
  aux.b_ragged_seqs = alloc(static_cast<size_t>(Config::NUM_LAYERS) * static_cast<size_t>(max_seqs_) * sizeof(Dsv41OpsHrx::RaggedSeq));
  aux.b_batch_attn_meta = alloc(static_cast<size_t>(Config::NUM_LAYERS) *
                                static_cast<size_t>(max_seqs_) * 4u * sizeof(int32_t));
  const size_t tok_meta_bytes = static_cast<size_t>(max_seqs_) * sizeof(BatchTokMeta);
  aux.b_batch_tok_meta = alloc(tok_meta_bytes);
  std::memset(aux.b_batch_tok_meta.host_ptr(), 0, tok_meta_bytes);
}

void Dsv41Engine::reset_slot(int slot) {
  ops_.invalidate_comp_kv_cache();
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::reset_slot: slot out of range");
  }
  if (ctx_) ctx_->sync();
  auto& s = slots_[static_cast<size_t>(slot)];
  s.cur_pos = 0;
  s.win_first[0] = s.win_first[1] = 0;
  s.cached_kv = 0;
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
  ops_.invalidate_comp_kv_cache();
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::rollback_slot: slot out of range");
  }
  if (n_tokens <= 0) return;
  auto& s = slots_[static_cast<size_t>(slot)];
  const int actual = std::min(n_tokens, s.cur_pos);
  s.cur_pos -= actual;
  s.cached_kv = std::min(s.cached_kv, s.cur_pos);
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
    if (tokens[t] == Config::IMAGE_TOKEN_ID) {
      hist.push_back(-1LL);
    } else {
      hist.push_back(engram_.ready() ? engram_.compress_token(tokens[t])
                                     : static_cast<int64_t>(tokens[t]));
    }
  }
}

void Dsv41Engine::prefetch_engram_drafts(int slot, int32_t cur_tok,
                                         const int32_t* drafts, int n_drafts) {
  if (!engram_.ready() || slot < 0 || slot >= max_seqs_) return;
  const auto& hist = slots_[static_cast<size_t>(slot)].engram_hist;
  const int n_d = std::clamp(n_drafts, 0, 12);
  std::array<int64_t, 4> cur_tail{-1, -1, -1, -1};
  const size_t hn = hist.size();
  for (size_t k = 0; k < 3 && k < hn; ++k) {
    cur_tail[k + 1] = hist[hn - 1 - k];
  }
  cur_tail[0] = engram_.compress_token(cur_tok);
  std::array<std::array<int64_t, 4>, 16> tails{};
  int cnt = 0;
  tails[static_cast<size_t>(cnt++)] = cur_tail;
  for (int i = 0; i < n_d && drafts != nullptr; ++i) {
    std::array<int64_t, 4> nxt{
        engram_.compress_token(drafts[i]),
        cur_tail[0], cur_tail[1], cur_tail[2]};
    tails[static_cast<size_t>(cnt++)] = nxt;
    cur_tail = nxt;
  }
  engram_.prefetch_hint(tails.data(), cnt);
}

void Dsv41Engine::ensure_graphs_slot0() {
  auto& aux = get_aux(this);
  const int T = aux.pending_graph_t;
  aux.pending_graph_t = 1;
  if (T < 1 || T > kMaxVerifyGraphT) return;
  // T>=2 non-streaming HrxGraph capture requires GPU-planned dedup MoE.
  if (T >= 2 && !moe_streaming_ && !htr_.has_moe_dedup()) return;

  auto& gs = aux.verify_graphs[static_cast<size_t>(T)];
  const int n_layers = weights_.loaded_layers();
  const bool eng_on = engram_.ready();
  const bool dsp_on = dspark_ready();
  if (gs.ready && gs.layers == n_layers &&
      gs.engram == eng_on && gs.dspark == dsp_on &&
      gs.streaming == moe_streaming_) {
    return;
  }

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;

  const bool use_fused_mhc = fused_mhc_enabled(ops_);
  static const bool no_stream_lanes = env_flag_enabled("DSV41_NO_STREAM_LANES");
  const bool stream_lanes = moe_streaming_ && !no_stream_lanes && ((T >= 2 && T <= 3) || T >= 9);
  const bool lanes = (!moe_streaming_ && (T >= 9)) || stream_lanes;
  if (!moe_streaming_ && lanes && !aux.b_lane_sh_gate) {
    const size_t rows = static_cast<size_t>(kMaxVerifyGraphT);
    aux.b_lane_rlogits = ctx_->alloc_buffer(rows * E * sizeof(float), false, false);
    aux.b_lane_sh_gate = ctx_->alloc_buffer(rows * INTER * sizeof(float), false, false);
    aux.b_lane_sh_up = ctx_->alloc_buffer(rows * INTER * sizeof(float), false, false);
    aux.b_lane_sh_mid = ctx_->alloc_buffer(rows * INTER * sizeof(uint16_t), false, false);
  }
  auto emit_pre_layer = [&](int ll, bool skip_pre_rmsnorm = false) {
    const auto& llw = weights_.layer(ll);
    const bool ll_attn_mhc_ready = use_fused_mhc && (ll > 0) && (Config::engram_idx(ll) < 0);
    const int ti = dsp_on ? dspark_target_idx(ll) : -1;
    if (ti >= 0) {
      dspark_->capture_main_h(*ctx_, b_h_, T, ti);
    }
    const int ei = Config::engram_idx(ll);
    if (ei >= 0 && llw.has_engram && eng_on) {
      const auto& ein = (ei == 1) ? aux.b_eng_in_l14 : b_eng_in_;
      htr_.dense_linear(*ctx_, b_eng_kv_, 0, ein, 0, llw.eng_wkv,
                        b_htr_sx_, b_logits_, T, /*out_bf16=*/true);
      ops_.engram_gate_fused(*ctx_, b_h_, b_eng_kv_, llw.eng_xk_w, T, D, Config::RMS_EPS);
    }
    if (!ll_attn_mhc_ready) {
      ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, llw.hc_attn_fn, T, D);
      ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                               b_mhc_pmix_, b_mhc_pss_, llw.hc_attn_scale, llw.hc_attn_base,
                               T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
    }
    if (!skip_pre_rmsnorm) {
      const auto& prev_pre_g = (ll == 0) ? b_mhc_id_pre_ : b_mhc_pre_;
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, prev_pre_g, llw.attn_norm, T, D, Config::RMS_EPS);
    }

    static const bool no_msu_f16 = env_flag_enabled("DSV41_NO_MULTI_SU_F16");
    const size_t x_f16_stride = static_cast<size_t>(T) * static_cast<size_t>(D) * 2u;
    static const bool no_b1_fus = env_flag_enabled("DSV41_NO_B1_FUSIONS");
    if (!no_msu_f16 && htr_.has_multi_su_f16() && D == 5120 &&
        b_htr_sx_.size() >= 2u * x_f16_stride) {
      htr_.rht128_multi_su_2_f16(*ctx_, b_x_, 0, llw.wq_a.su, b_htr_sx_, 0, llw.wkv.su, b_htr_sx_, x_f16_stride, T, D);
      static const bool no_dual_qkv = env_flag_enabled("DSV41_NO_DUAL_QKV");
      static const int dual_qkv_t1_env = []() {
        const char* e = std::getenv("DSV41_DUAL_QKV_T1");
        if (!e || !*e) return -1;
        return (std::atoi(e) != 0) ? 1 : 0;
      }();
      const bool dual_qkv_t1 = (dual_qkv_t1_env >= 0) ? (dual_qkv_t1_env != 0) : moe_streaming_;
      if (!no_b1_fus && !dual_qkv_t1 && T == 1 && htr_.has_b1_fusions() &&
          llw.wq_a.is_soa && llw.wkv.is_soa && llw.wq_a.k4 == 20 && llw.wkv.k4 == 20) {
        auto sx_k = b_htr_sx_.alias_slice(x_f16_stride, x_f16_stride); htr_.b1_wqa_wkv_fused(*ctx_, b_qr_, b_kv_, b_htr_sx_, sx_k, llw.wq_a, llw.wkv);
      } else if (!no_dual_qkv && T >= (dual_qkv_t1 ? 1 : 2) && T <= 16 && htr_.has_dual_soa_k20_t16_ks4() &&
                 llw.wq_a.is_soa && llw.wkv.is_soa && llw.wq_a.k4 == 20 && llw.wkv.k4 == 20 &&
                 (llw.wq_a.M % 128) == 0 && (llw.wkv.M % 128) == 0) {
        htr_.dual_dense_linear_prequant_f16(*ctx_, b_qr_, 0, b_htr_sx_, 0, llw.wq_a,
                                            b_kv_, 0, b_htr_sx_, x_f16_stride, llw.wkv, T, true);
        if (lanes) {
          ctx_->graph_lanes_begin();
          ctx_->graph_lane(0);
        }
      } else {
        if (lanes) {
          ctx_->graph_lanes_begin();
          ctx_->graph_lane(1);
          htr_.swap_partial();
          htr_.dense_linear_prequant_f16(*ctx_, b_kv_, 0, b_htr_sx_, x_f16_stride, llw.wkv, T, true);
          htr_.swap_partial();
          ctx_->graph_lane(0);
          htr_.dense_linear_prequant_f16(*ctx_, b_qr_, 0, b_htr_sx_, 0, llw.wq_a, T, true);
        } else {
          htr_.dense_linear_prequant_f16(*ctx_, b_qr_, 0, b_htr_sx_, 0, llw.wq_a, T, true);
          htr_.dense_linear_prequant_f16(*ctx_, b_kv_, 0, b_htr_sx_, x_f16_stride, llw.wkv, T, true);
        }
      }
    } else {
      htr_.dense_linear(*ctx_, b_qr_, 0, b_x_, 0, llw.wq_a, b_htr_sx_, b_logits_, T, true);
      htr_.dense_linear(*ctx_, b_kv_, 0, b_x_, 0, llw.wkv, b_htr_sx_, b_logits_, T, true);
    }
    ops_.rmsnorm(*ctx_, b_qr_, 0, b_qr_, 0, llw.q_norm, T, QLR, Config::RMS_EPS);
    htr_.dense_linear(*ctx_, b_q_, 0, b_qr_, 0, llw.wq_b, b_htr_sx_, b_logits_, T, true);
    ctx_->graph_lane(1);
    ops_.rmsnorm(*ctx_, b_kv_, 0, b_kv_, 0, llw.kv_norm, T, HD, Config::RMS_EPS);
    ctx_->graph_lanes_end();
  };

  static const bool no_rla_cap = env_flag_enabled("DSV41_NO_ROUTER_LOOKAHEAD");
  static const int rla_depth_cap_cfg = []() {
    const char* e = std::getenv("DSV41_LA_DEPTH");
    return (e && *e) ? std::max(0, std::min(3, std::atoi(e))) : 1;
  }();
  static const int rla_topk_cap_cfg = []() {
    const char* e = std::getenv("DSV41_LA_TOPK");
    return (e && *e) ? std::max(1, std::min(8, std::atoi(e))) : 6;
  }();
  static const int rla_probe_cap_cfg = []() {
    const char* e = std::getenv("DSV41_LA_PROBE");
    if (!e || !*e) return 0; // A by default until ABBA-proven
    if (std::strcmp(e, "B2") == 0 || std::strcmp(e, "b2") == 0) return 2;
    if (std::strcmp(e, "B1") == 0 || std::strcmp(e, "b1") == 0 || std::strcmp(e, "B") == 0 || std::strcmp(e, "b") == 0) return 1;
    return 0;
  }();
  const int rla_depth_eff = (moe_streaming_ && !no_rla_cap) ? rla_depth_cap_cfg : 0;
  const int la_probe_eff = (rla_depth_eff > 0) ? rla_probe_cap_cfg : 0;
  if (moe_streaming_) {
    aux.la_depth = rla_depth_eff;
    aux.la_topk = rla_topk_cap_cfg;
    aux.la_probe_mode = la_probe_eff;
    if (rla_depth_eff > 0) {
      if (!aux.b_la_logits) {
        aux.b_la_logits = ctx_->alloc_buffer(static_cast<size_t>(kMaxVerifyGraphT) * E * sizeof(float), false, false);
        for (int d = 0; d < 3; ++d) {
          aux.b_la_idx[d] = ctx_->alloc_buffer(static_cast<size_t>(kMaxVerifyGraphT) * 8u * sizeof(int32_t), true, true);
          aux.b_la_w[d] = ctx_->alloc_buffer(static_cast<size_t>(kMaxVerifyGraphT) * 8u * sizeof(float), true, true);
        }
      }
      if (la_probe_eff >= 1 && !aux.b_la_x) {
        aux.b_la_x = ctx_->alloc_buffer(static_cast<size_t>(kMaxVerifyGraphT) * D * sizeof(uint16_t), false, false);
      }
    }
  }

  bool prev_fused_attn_pre = false;
  for (int l = 0; l < n_layers; ++l) {
    const auto& lw = weights_.layer(l);
    const bool fuse_next_attn = use_fused_mhc && (l + 1 < n_layers) && (Config::engram_idx(l + 1) < 0);
    const bool stream_fuse_pre = moe_streaming_ && (la_probe_eff != 2) && (l + 1 < n_layers) && (Config::engram_idx(l + 1) < 0);
    gs.stream_fused_next_pre[static_cast<size_t>(l)] = stream_fuse_pre ? 1u : 0u;

    if (!moe_streaming_ || la_probe_eff == 2 || l == 0 || Config::engram_idx(l) >= 0) {
      auto& g = gs.pre_g[static_cast<size_t>(l)];
      g.begin(ctx_->gpu());
      {
        CaptureGuard cg(*ctx_, &g);
        emit_pre_layer(l, /*skip_pre_rmsnorm=*/prev_fused_attn_pre);
      }
      g.instantiate(ctx_->compute_queue());
    }
    prev_fused_attn_pre = false;

    if (moe_streaming_) {
      static const bool no_msu_f16 = env_flag_enabled("DSV41_NO_MULTI_SU_F16");
      const size_t x_f16_stride = static_cast<size_t>(T) * static_cast<size_t>(D) * 2u;
      const bool use_msu3_f16 = !no_msu_f16 && htr_.has_multi_su_f16() && D == 5120 &&
                                lw.moe.w13.shared_layer_su &&
                                b_htr_sx_.size() >= 2u * x_f16_stride &&
                                b_moe_xrot_.size() >= x_f16_stride;
      gs.stream_use_msu3_f16[static_cast<size_t>(l)] = use_msu3_f16 ? 1u : 0u;

      // Sub-graph A: wo_a + wo_b + post-attn mHC + ffn_norm + Router (stops cleanly for host router prefetch)
      {
        auto& g = gs.stream_route_g[static_cast<size_t>(l)];
        g.begin(ctx_->gpu());
        {
          CaptureGuard cg(*ctx_, &g);
          dispatch_woa8(htr_, *ctx_, b_oa_, b_attn_o_, lw, b_htr_sx_, b_logits_, T);
          htr_.dense_linear(*ctx_, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_logits_, T, true);
          bool fused_ffn_pre = false;
          if (use_fused_mhc) {
            fused_ffn_pre = ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                                   b_mhc_pmix_, b_mhc_pss_,
                                   b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                                   lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                   T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                   /*sub_is_f32=*/false, &b_mhc_pre_next_, &b_x_, &lw.ffn_norm);
          } else {
            ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, T, D);
            ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_ffn_fn, T, D);
            ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                                     b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                                     T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
          }
          if (!fused_ffn_pre) {
            ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, T, D, Config::RMS_EPS);
          }
          ops_.bf16_linear(*ctx_, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, T, E, D, false);
          ops_.router_topk(*ctx_, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                           T, E, K, 0, /*route_scale=*/1.0f);
          if (rla_depth_eff > 0 && la_probe_eff == 0) {
            for (int d = 1; d <= rla_depth_eff; ++d) {
              if (l + d < n_layers) {
                const auto& flw = weights_.layer(l + d);
                ops_.bf16_linear(*ctx_, aux.b_la_logits, 0, b_x_, 0, flw.gate_w, 0, T, E, D, false);
                ops_.router_topk(*ctx_, aux.b_la_idx[d - 1], aux.b_la_w[d - 1], nullptr,
                                 aux.b_la_logits, flw.gate_bias, T, E, rla_topk_cap_cfg, 0, /*route_scale=*/1.0f);
              }
            }
          }
        }
        g.instantiate(ctx_->compute_queue());
      }

      // Sub-graph B: RHT128(x) + Shared Expert (overlaps with io_uring NVMe demand misses!)
      {
        auto& g = gs.stream_sh_g[static_cast<size_t>(l)];
        g.begin(ctx_->gpu());
        {
          CaptureGuard cg(*ctx_, &g);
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
              static const bool no_dual_sh = env_flag_enabled("DSV41_NO_DUAL_SH");
              if (!no_dual_sh && T >= 2 && T <= 16 && htr_.has_dual_soa_k20_t16_ks4() &&
                  lw.sh_w1.is_soa && lw.sh_w3.is_soa && lw.sh_w1.k4 == 20 && lw.sh_w3.k4 == 20 &&
                  (lw.sh_w1.M % 128) == 0 && (lw.sh_w3.M % 128) == 0) {
                htr_.dual_dense_linear_prequant_f16(*ctx_, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1,
                                                    b_sh_up_, 0, b_htr_sx_, x_f16_stride, lw.sh_w3, T, false);
              } else if (stream_lanes) {
                ctx_->graph_lanes_begin();
                ctx_->graph_lane(0);
                htr_.dense_linear_prequant_f16(*ctx_, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1, T, false);
                ctx_->graph_lane(1);
                htr_.swap_partial();
                htr_.dense_linear_prequant_f16(*ctx_, b_sh_up_, 0, b_htr_sx_, x_f16_stride, lw.sh_w3, T, false);
                htr_.swap_partial();
                ctx_->graph_lanes_end();
              } else {
                htr_.dense_linear_prequant_f16(*ctx_, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1, T, false);
                htr_.dense_linear_prequant_f16(*ctx_, b_sh_up_, 0, b_htr_sx_, x_f16_stride, lw.sh_w3, T, false);
              }
              static const bool no_swiglu_rht = env_flag_enabled("DSV41_NO_SWIGLU_RHT");
              if (!no_swiglu_rht && htr_.has_swiglu_rht128_f16() && T < 128 &&
                  lw.sh_w2.is_soa && (lw.sh_w2.k4 == 20 || lw.sh_w2.k4 == 16)) {
                htr_.swiglu_rht128_f16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, lw.sh_w2.su, T, INTER, Config::SWIGLU_LIMIT);
                htr_.dense_linear_prequant_f16(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, T, false);
              } else {
                ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, T, INTER, Config::SWIGLU_LIMIT);
                htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, T, false);
              }
            }
          } else {
            htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, T, false);
            htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, T, false);
            ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, T, INTER, Config::SWIGLU_LIMIT);
            htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, T, false);
          }
        }
        g.instantiate(ctx_->compute_queue());
      }

      // Sub-graph C: post-FFN mHC (+ fused pre_g[l+1] across all 37 non-Engram transitions, or final head on L39!)
      {
        auto& g = stream_fuse_pre ? gs.stream_tail_pre_g[static_cast<size_t>(l)] : gs.stream_tail_g[static_cast<size_t>(l)];
        g.begin(ctx_->gpu());
        {
          CaptureGuard cg(*ctx_, &g);
          static const bool no_graph_comb = env_flag_enabled("DSV41_NO_GRAPH_K3P_COMBINE");
          if (!no_graph_comb) {
            htr_.moe_routed_decode_k3p_combine(*ctx_, b_ffn_acc_, lw.moe, b_topk_w_, b_moe_out_,
                                               T, K, Config::ROUTED_SCALING_FACTOR);
          }
          bool fused_next_pre = false;
          if (fuse_next_attn) {
            const auto& nlw = weights_.layer(l + 1);
            const bool do_fuse_x = stream_fuse_pre || (la_probe_eff == 2);
            fused_next_pre = ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                                   b_mhc_pmix_, b_mhc_pss_,
                                   b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_,
                                   nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                                   T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                   /*sub_is_f32=*/true,
                                   do_fuse_x ? &b_mhc_pre_ : nullptr,
                                   do_fuse_x ? &b_x_ : nullptr,
                                   do_fuse_x ? &nlw.attn_norm : nullptr);
          } else if (ops_.has_mhc_post_f32()) {
            ops_.mhc_post_f32(*ctx_, b_h_, b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_, T, D);
          } else {
            ops_.f32_to_bf16(*ctx_, b_sub_, b_ffn_acc_, static_cast<size_t>(T) * D);
            ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, T, D);
          }
          if (stream_fuse_pre) {
            emit_pre_layer(l + 1, /*skip_pre_rmsnorm=*/fused_next_pre);
          } else if (l == n_layers - 1 && weights_.head().valid()) {
            ops_.mhc_pre_rmsnorm(*ctx_, b_final_x_, b_h_, b_mhc_pre_, weights_.final_norm(), T, D, Config::RMS_EPS);
            htr_.dense_linear(*ctx_, b_logits_, 0, b_final_x_, 0, weights_.head(),
                              b_htr_sx_, b_logits_, T, /*out_bf16=*/false);
            ops_.argmax_f32(*ctx_, b_argmax_, b_logits_, Config::VOCAB_SIZE);
          }
          if (la_probe_eff >= 1 && rla_depth_eff > 0 && l + 1 < n_layers) {
            const auto& pre_mix_b = (Config::engram_idx(l + 1) < 0) ? b_mhc_pre_next_ : b_mhc_pre_;
            for (int d = 1; d <= rla_depth_eff; ++d) {
              if (l + d < n_layers) {
                const auto& flw = weights_.layer(l + d);
                ops_.mhc_pre_rmsnorm(*ctx_, aux.b_la_x, b_h_, pre_mix_b, flw.ffn_norm, T, D, Config::RMS_EPS);
                ops_.bf16_linear(*ctx_, aux.b_la_logits, 0, aux.b_la_x, 0, flw.gate_w, 0, T, E, D, false);
                ops_.router_topk(*ctx_, aux.b_la_idx[d - 1], aux.b_la_w[d - 1], nullptr,
                                 aux.b_la_logits, flw.gate_bias, T, E, rla_topk_cap_cfg, 0, /*route_scale=*/1.0f);
              }
            }
          }
          prev_fused_attn_pre = (!stream_fuse_pre) ? fused_next_pre : false;
        }
        g.instantiate(ctx_->compute_queue());
      }
    } else {
      auto& g = gs.post_g[static_cast<size_t>(l)];
      g.begin(ctx_->gpu());
      {
        CaptureGuard cg(*ctx_, &g);
        dispatch_woa8(htr_, *ctx_, b_oa_, b_attn_o_, lw, b_htr_sx_, b_logits_, T);
        htr_.dense_linear(*ctx_, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_logits_, T, true);
        bool fused_ffn_pre = false;
        if (use_fused_mhc) {
          fused_ffn_pre = ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                                 b_mhc_pmix_, b_mhc_pss_,
                                 b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                                 lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                 T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                 /*sub_is_f32=*/false, &b_mhc_pre_next_, &b_x_, &lw.ffn_norm);
        } else {
          ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, T, D);
          ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_ffn_fn, T, D);
          ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                                   b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                                   T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
        }
        if (!fused_ffn_pre) {
          ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, T, D, Config::RMS_EPS);
        }

        static const bool no_msu_f16 = env_flag_enabled("DSV41_NO_MULTI_SU_F16");
        const size_t x_f16_stride = static_cast<size_t>(T) * static_cast<size_t>(D) * 2u;
        const bool use_msu3_f16 = !no_msu_f16 && htr_.has_multi_su_f16() && D == 5120 &&
                                  lw.moe.w13.shared_layer_su && 
                                  b_htr_sx_.size() >= 2u * x_f16_stride &&
                                  b_moe_xrot_.size() >= x_f16_stride;
        const bool side_by_side = lanes && use_msu3_f16;
        // The arena gives these the same memory as the routed experts' buffers, so a layer that overlaps them needs its own.
        const auto& rlogits = side_by_side ? aux.b_lane_rlogits : b_rlogits_;
        const auto& sh_gate = side_by_side ? aux.b_lane_sh_gate : b_sh_gate_;
        const auto& sh_up = side_by_side ? aux.b_lane_sh_up : b_sh_up_;
        const auto& sh_mid = side_by_side ? aux.b_lane_sh_mid : b_sh_mid_;
        auto route = [&] {
          ops_.bf16_linear(*ctx_, rlogits, 0, b_x_, 0, lw.gate_w, 0, T, E, D, false);
          ops_.router_topk(*ctx_, b_topk_idx_, b_topk_w_, nullptr, rlogits, lw.gate_bias,
                           T, E, K, 0, /*route_scale=*/1.0f);
        };
        if (!side_by_side) route();
        if (use_msu3_f16) {
          htr_.rht128_multi_su_3_f16(*ctx_, b_x_, 0,
                                     lw.sh_w1.su, b_htr_sx_, 0,
                                     lw.sh_w3.su, b_htr_sx_, x_f16_stride,
                                     lw.moe.w13.su, b_moe_xrot_, 0, T, D);
          if (side_by_side) {  // lane 0: routed experts; 1 to 3: shared expert
            ctx_->graph_lanes_begin();
            route();
            ctx_->graph_lane(1);
          }
          static const bool no_b1_sh_fus = env_flag_enabled("DSV41_NO_B1_FUSIONS");
          if (!no_b1_sh_fus && T == 1 && htr_.has_b1_fusions() &&
              lw.sh_w1.is_soa && lw.sh_w3.is_soa && lw.sh_w1.k4 == 20 && lw.sh_w3.k4 == 20) {
            auto sx_w3 = b_htr_sx_.alias_slice(x_f16_stride, x_f16_stride);
            htr_.b1_sh_w1w3_swiglu_rht128_f16(*ctx_, sh_mid, b_htr_sx_, sx_w3,
                                              lw.sh_w1, lw.sh_w3, lw.sh_w2.su, Config::SWIGLU_LIMIT);
            htr_.dense_linear_prequant_f16(*ctx_, b_ffn_acc_, 0, sh_mid, 0, lw.sh_w2, T, false);
          } else {
            static const bool no_dual_sh_ns = env_flag_enabled("DSV41_NO_DUAL_SH");
            if (!no_dual_sh_ns && T >= 2 && T <= 16 && htr_.has_dual_soa_k20_t16_ks4() &&
                lw.sh_w1.is_soa && lw.sh_w3.is_soa && lw.sh_w1.k4 == 20 && lw.sh_w3.k4 == 20 &&
                (lw.sh_w1.M % 128) == 0 && (lw.sh_w3.M % 128) == 0) {
              htr_.dual_dense_linear_prequant_f16(*ctx_, sh_gate, 0, b_htr_sx_, 0, lw.sh_w1,
                                                  sh_up, 0, b_htr_sx_, x_f16_stride, lw.sh_w3, T, false);
            } else {
              htr_.dense_linear_prequant_f16(*ctx_, sh_gate, 0, b_htr_sx_, 0, lw.sh_w1, T, false);
              ctx_->graph_lane(2);
              if (side_by_side) htr_.swap_partial();
              htr_.dense_linear_prequant_f16(*ctx_, sh_up, 0, b_htr_sx_, x_f16_stride, lw.sh_w3, T, false);
              if (side_by_side) htr_.swap_partial();
              ctx_->graph_lane(3, {1, 2});
            }
            static const bool no_swiglu_rht_p = env_flag_enabled("DSV41_NO_SWIGLU_RHT");
            if (!no_swiglu_rht_p && htr_.has_swiglu_rht128_f16() && T < 128 &&
                lw.sh_w2.is_soa && (lw.sh_w2.k4 == 20 || lw.sh_w2.k4 == 16)) {
              htr_.swiglu_rht128_f16(*ctx_, sh_mid, sh_gate, sh_up, lw.sh_w2.su, T, INTER, Config::SWIGLU_LIMIT);
              htr_.dense_linear_prequant_f16(*ctx_, b_ffn_acc_, 0, sh_mid, 0, lw.sh_w2, T, false);
            } else {
              ops_.swiglu_bf16(*ctx_, sh_mid, sh_gate, sh_up, nullptr, T, INTER, Config::SWIGLU_LIMIT);
              htr_.dense_linear(*ctx_, b_ffn_acc_, 0, sh_mid, 0, lw.sh_w2, b_htr_sx_, b_logits_, T, false);
            }
          }
        } else {
          htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, T, false);
          htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, T, false);
          ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, T, INTER, Config::SWIGLU_LIMIT);
          htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, T, false);
        }

        ctx_->graph_lane(0);
        htr_.moe_routed_decode(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                               b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                               T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
                               /*skip_rht_x=*/use_msu3_f16);
        ctx_->graph_lanes_end();

        if (fuse_next_attn) {
          const auto& nlw = weights_.layer(l + 1);
          prev_fused_attn_pre = ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                                 b_mhc_pmix_, b_mhc_pss_,
                                 b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_,
                                 nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                                 T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                                 /*sub_is_f32=*/true, &b_mhc_pre_, &b_x_, &nlw.attn_norm);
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
  gs.streaming = moe_streaming_;
  if (T == 1) {
    graphs_ready_ = true;
    graph_pos_ = -1; // position-independent -> 0 recaptures across all positions
  }
}

void Dsv41Engine::forward_layer_slot(int slot, int l, int T, int start_pos,
                                     bool use_engram_stage, const StageDumpHook& hook,
                                     bool skip_l20_comp_write,
                                     bool stop_before_moe) {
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
  if (l == 0) aux.pending_tail_la_layer = -1;
  if (use_g) {
    auto& gs = aux.verify_graphs[static_cast<size_t>(T)];
    if (!moe_streaming_ || l == 0 || !gs.stream_fused_next_pre[static_cast<size_t>(l - 1)]) {
      gs.pre_g[static_cast<size_t>(l)].launch(ctx_->stream());
    }
  } else {
    const int ei = Config::engram_idx(l);
    if (ei >= 0 && lw.has_engram && engram_.ready()) {
      const htr::HrxBuffer* ein_ptr = aux.prefill_eng_in_override;
      if (!ein_ptr) {
        ctx_->flush(); // Submit prior GPU layers before blocking on Engram SSD I/O
        const auto& rows_bf16 = engram_.wait_and_get(ei);
        ein_ptr = (ei == 1) ? &aux.b_eng_in_l14 : &b_eng_in_;
        if (!engram_.last_used_direct(ei)) {
          std::memcpy(ein_ptr->host_ptr(), rows_bf16.data(), rows_bf16.size() * sizeof(uint16_t));
        }
      }
      const auto& ein = *ein_ptr;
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
    const bool attn_mhc_ready = aux.lf_attn_mhc_pre_ready ||
                                (!stop_before_moe && use_fused_mhc && !hook && (l > 0) &&
                                 (Config::engram_idx(l) < 0) &&
                                 !(skip_l20_comp_write && l == 20));
    const bool attn_pre_ready = aux.lf_attn_mhc_pre_ready ||
        (attn_mhc_ready && ops_.can_mhc_post_mixes_pre_chunked(T, D, lw.hc_attn_fn));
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
    const htr::HrxBuffer& ax_in = aux.lf_attn_x_override ? *aux.lf_attn_x_override : b_x_;
    emit_hook("mhc_pre", ax_in, D, false);
    if (do_prof) pr.mhc += prof_ms(*ctx_, pt0);

    static const bool no_pf_fused_rht = env_flag_enabled("DSV41_NO_PF_FUSED_RHT");
    const size_t x_f16_qkv_str = static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(uint16_t);
    if (!no_pf_fused_rht && T >= 49 && htr_.has_multi_su_f16() &&
        htr_.can_dense_f16_prequant(lw.wq_a, T) && htr_.can_dense_f16_prequant(lw.wkv, T) &&
        b_htr_sx_.size() >= 2u * x_f16_qkv_str) {
      htr_.rht128_multi_su_2_f16(*ctx_, ax_in, 0, lw.wq_a.su, b_htr_sx_, 0,
                                 lw.wkv.su, b_htr_sx_, x_f16_qkv_str, T, D);
      htr_.dense_linear_prequant_f16(*ctx_, b_qr_, 0, b_htr_sx_, 0, lw.wq_a, T, true);
      htr_.dense_linear_prequant_f16(*ctx_, b_kv_, 0, b_htr_sx_, x_f16_qkv_str, lw.wkv, T, true);
    } else {
      htr_.dense_linear(*ctx_, b_qr_, 0, ax_in, 0, lw.wq_a, b_htr_sx_, b_logits_, T, true);
      htr_.dense_linear(*ctx_, b_kv_, 0, ax_in, 0, lw.wkv, b_htr_sx_, b_logits_, T, true);
    }
    ops_.rmsnorm(*ctx_, b_qr_, 0, b_qr_, 0, lw.q_norm, T, QLR, Config::RMS_EPS);
    htr_.dense_linear(*ctx_, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_logits_, T, true);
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
      aux.has_batch_rope && aux.has_rope_range(start_pos + T) &&
      Config::ROPE_DIM == 64 && HD == 512 && (H % 2 == 0);
  const bool is_case_c = (T > 1 && !skip_l20_comp_write && start_pos > 0);
  bool kv_ring_written = false;

  static const bool no_attn_opt_fb = env_flag_enabled("DSV41_NO_ATTN_OPT");
  static const bool allow_attn_opt_ced = env_flag_enabled("DSV41_ATTN_OPT_CED");
  const bool may_use_ced_clamp =
      !allow_attn_opt_ced && (ced_tail_ > 0 && l >= 20 && start_pos > 0);
  const bool use_attn_opt_qrope =
      !no_attn_opt_fb && can_fused_rope &&
      T >= 16 && (allow_attn_opt_ced || !skip_l20_comp_write) && !may_use_ced_clamp && ops_.has_attn_opt() &&
      aux.has_batch_rope && aux.has_rope_range(start_pos + T) &&
      Config::ROPE_DIM == 64 && HD == 512 && (H % 64 == 0);
  if (can_fused_rope) {
    if (!use_attn_opt_qrope) {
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
    static const bool no_qkv_rope_win = env_flag_enabled("DSV41_NO_QKV_ROPE_WIN");
    const bool can_qkv_rope_win =
        !no_qkv_rope_win && !hook && ops_.has_loom_qkv_rope_win() &&
        aux.has_batch_rope && aux.has_rope_range(start_pos + T) &&
        HD == 512 && Config::ROPE_DIM == 64 && (H % 16 == 0) &&
        ((Config::SLIDING_WINDOW & (Config::SLIDING_WINDOW - 1)) == 0);
    if (can_qkv_rope_win) {
      const bool write_ring_now = (T == 1);
      ops_.qkv_rope_win_loom(*ctx_, b_q_, b_kv_,
                             aux.b_rope_cos_f32[rope_idx], aux.b_rope_sin_f32[rope_idx],
                             win_kv_pool_[static_cast<size_t>(l)], win_slot_off,
                             T, H, HD, start_pos, Config::SLIDING_WINDOW, write_ring_now);
      kv_ring_written = write_ring_now;
    } else {
      ops_.rope_inplace(*ctx_, b_q_, 0, b_cos_[rope_idx], T, H, HD, Config::ROPE_DIM,
                        start_pos, 1, /*inverse=*/false);
      ops_.rope_inplace(*ctx_, b_kv_, 0, b_cos_[rope_idx], T, 1, HD, Config::ROPE_DIM,
                        start_pos, 1, /*inverse=*/false);
    }
  }
  if (use_g && moe_streaming_ && aux.pending_tail_la_layer >= 0) {
    drain_tail_router_lookahead(*ctx_, expert_cache_, aux);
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
    const int hist_len = window_rows(slot, l, start_pos);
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
      const htr::HrxBuffer& ax_comp = aux.lf_attn_x_override ? *aux.lf_attn_x_override : b_x_;
      if (cr == 1) {
        ops_.bf16_linear(*ctx_, b_comp_lat_, 0, ax_comp, 0, lw.comp_wkv, 0, T, HD, D, true);
        ops_.rmsnorm(*ctx_, b_comp_lat_, 0, b_comp_lat_, 0, lw.comp_norm, T, HD, Config::RMS_EPS);
        lat_count = T;
      } else {
        ops_.bf16_linear(*ctx_, b_comp_kv_f32_, 0, ax_comp, 0, lw.comp_wkv, 0, T, HD, D, false);
        ops_.bf16_linear(*ctx_, b_comp_sc_f32_, 0, ax_comp, 0, lw.comp_wgate, 0, T, HD, D, false);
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

      const int have = cached_entries(slot, lat_start_slot, lat_count, cr);
      const int lat_new = lat_count - have, lat0 = lat_start_slot + have;
      const size_t lat_off = static_cast<size_t>(have) * HD * sizeof(uint16_t);
      if (lat_new > 0) {
        ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src)],
                           comp_slot_off + static_cast<size_t>(lat0) * Config::COMP_KV_SLOT_BYTES,
                           b_comp_lat_, lat_off, b_cos_[1], lat_new, HD, lat0 * cr, cr);
        if (lw.has_indexer_kv) {
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, lat_off, lw.idx_wk, 0,
                           lat_new, Config::INDEX_HEAD_DIM, HD, true);
          ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src)],
                                        idx_k_slot_off + static_cast<size_t>(lat0) * Config::IDX_K_SLOT_BYTES,
                                        b_idx_k_tmp_, 0, lw.idx_k_norm, b_cos_[1],
                                        lat_new, lat0 * cr, cr, Config::RMS_EPS);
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
          const bool cm_active =
              (comp_len > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE);
          const bool use_cm = cm_active && (l > Config::CANDIDATE_SOURCE_LAYER);
          const bool make_cm = cm_active && (l == Config::CANDIDATE_SOURCE_LAYER);
          static const bool no_dyn_idx_strip = env_flag_enabled("DSV41_NO_DYN_IDX_STRIP");
          static const bool no_bmw_chk = env_flag_enabled("DSV41_NO_BMW");
          static const int bmw_min_chk = []() {
            const char* e = std::getenv("DSV41_BMW_MIN_LEN");
            return (e && *e) ? std::atoi(e) : 16384;
          }();
          const int min_bmw_chk = make_cm ? std::max(bmw_min_chk, 32768) : bmw_min_chk;
          const bool may_bmw = !no_bmw_chk && !use_cm && ops_.has_idx_bmw() && comp_len >= min_bmw_chk;
          int kIdxStrip = std::max(1, idx_strip_);
          if (!no_dyn_idx_strip && !use_cm && !make_cm && !may_bmw && comp_len > 0 && idx_q_cap_ > kIdxStrip) {
            const int max_ts_scores = static_cast<int>(
                b_idx_scores_.size() / (static_cast<size_t>(comp_len) * sizeof(float)));
            int dyn_ts = std::min({T, idx_q_cap_, max_ts_scores});
            if (dyn_ts >= 64) dyn_ts = (dyn_ts / 64) * 64;
            if (dyn_ts > kIdxStrip) kIdxStrip = dyn_ts;
          }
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
            const htr::HrxBuffer& ax_idx = aux.lf_attn_x_override ? *aux.lf_attn_x_override : b_x_;
            ops_.bf16_linear(*ctx_, b_idx_w_, 0,
                             ax_idx, static_cast<size_t>(t0) * D * sizeof(uint16_t),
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

  static const bool no_fused_inv_rope_woa = env_flag_enabled("DSV41_NO_FUSED_INV_ROPE_WOA");
  const bool fuse_inv_rope_woa =
      !no_fused_inv_rope_woa && !hook && !use_g &&
      can_fused_rope && lw.wo_a_packed.valid() && htr_.can_fuse_inv_rope(lw.wo_a_packed, T);
  static const bool no_ao_pad = env_flag_enabled("DSV41_NO_AO_PAD");
  const bool use_ao_pad =
      !no_ao_pad && use_attn_opt_qrope && !attn_ced_clamp &&
      fuse_inv_rope_woa && T >= 512 && H * HD == 32768 &&
      !env_flag_enabled("DSV41_USE_HIP_ATTN_OPT") &&
      (ops_.has_loom_mqa_v5_bk16() || ops_.has_loom_mqa_v4_dual()) &&
      b_attn_o_.size() >= static_cast<size_t>(T) * static_cast<size_t>(H * HD + 128) * 2u;
  const int attn_o_stride = use_ao_pad ? (H * HD + 128) : (H * HD);
  static const bool no_oa_pad = env_flag_enabled("DSV41_NO_OA_PAD");
  const bool use_oa_pad =
      !no_oa_pad && fuse_inv_rope_woa && T >= 512 &&
      lw.wo_b.N == Config::O_GROUPS * Config::O_LORA_RANK && lw.wo_b.N == 8192 &&
      (lw.wo_b.k4 == 16 || lw.wo_b.k4 == 20) &&
      b_oa_.size() >= static_cast<size_t>(T) * static_cast<size_t>(Config::O_GROUPS * Config::O_LORA_RANK + 128) * 2u;
  const int oa_stride = use_oa_pad ? (Config::O_GROUPS * Config::O_LORA_RANK + 128) : (Config::O_GROUPS * Config::O_LORA_RANK);
  static const bool attn_opt_bk16 = env_flag_enabled("DSV41_ATTN_OPT_BK16");
  bool inv_rope_done = false;
  if (use_attn_opt_qrope && (allow_attn_opt_ced || !attn_ced_clamp) &&
      (attn_opt_bk16 ? ops_.has_attn_opt_bk16() : ops_.has_attn_opt())) {
    ops_.sparse_attn_mqa_wmma_v2(*ctx_, b_attn_o_, 0, b_q_, 0,
                                 *attn_win_buf, Config::SLIDING_WINDOW, attn_win_is_ring, attn_win_base_pos,
                                 comp_kv_ptr, comp_idx_ptr, 0, n_comp_sel,
                                 lw.attn_sink,
                                 &aux.b_rope_cos_f32[rope_idx], &aux.b_rope_sin_f32[rope_idx],
                                 T, H, HD, /*rope_dim=*/-Config::ROPE_DIM, start_pos, attn_scale,
                                 attn_o_stride, H * HD, attn_win_off, comp_slot_off, attn_opt_bk16, comp_len_for_attn);
  } else {
    const bool can_inline_inv_rope =
        !fuse_inv_rope_woa && !hook &&
        aux.has_batch_rope && aux.has_rope_range(start_pos + T) &&
        HD == 512 && Config::ROPE_DIM == 64;
    inv_rope_done = dispatch_sparse_attn(
        ops_, *ctx_, b_attn_o_, b_q_,
        *attn_win_buf, Config::SLIDING_WINDOW, attn_win_is_ring, attn_win_base_pos,
        comp_kv_ptr, comp_idx_ptr, n_comp_sel,
        lw.attn_sink, T, H, HD, start_pos, attn_scale,
        attn_win_off, comp_slot_off, 0, attn_ced_clamp, comp_len_for_attn,
        can_inline_inv_rope ? &aux.b_rope_cos_f32[rope_idx] : nullptr,
        can_inline_inv_rope ? &aux.b_rope_sin_f32[rope_idx] : nullptr);
  }
  if (!fuse_inv_rope_woa && !inv_rope_done) {
    if (can_fused_rope || (!hook && ops_.has_loom_qkv_fused() &&
                           aux.has_batch_rope && aux.has_rope_range(start_pos + T) &&
                           Config::ROPE_DIM == 64 && HD == 512 && (H % 2 == 0))) {
      ops_.q_rope_inplace_loom(*ctx_, b_attn_o_,
                               aux.b_rope_cos_f32[rope_idx], aux.b_rope_sin_f32[rope_idx],
                               T, H, HD, start_pos, /*inverse=*/true);
    } else {
      ops_.rope_inplace(*ctx_, b_attn_o_, 0, b_cos_[rope_idx], T, H, HD, Config::ROPE_DIM,
                        start_pos, 1, /*inverse=*/true);
    }
  }

  if (use_g) {
    auto& gs = aux.verify_graphs[static_cast<size_t>(T)];
    if (moe_streaming_) {
      static const bool use_route_ev = !env_flag_enabled("DSV41_NO_ROUTE_EVENT");
      gs.stream_route_g[static_cast<size_t>(l)].launch(ctx_->stream());
      if (use_route_ev) {
        if (!aux.stream_route_ev) aux.stream_route_ev = ctx_->create_event(/*timed=*/false);
        ctx_->record_event(aux.stream_route_ev);
        gs.stream_sh_g[static_cast<size_t>(l)].launch(ctx_->stream());
        ctx_->flush();
        prefetch_streaming_moe_after_router(l, T, /*is_prefill_chunk=*/false, aux.stream_route_ev);
      } else {
        prefetch_streaming_moe_after_router(l, T, /*is_prefill_chunk=*/false);
        gs.stream_sh_g[static_cast<size_t>(l)].launch(ctx_->stream());
      }
      dispatch_streaming_moe(l, T, /*skip_rht_x=*/(gs.stream_use_msu3_f16[static_cast<size_t>(l)] != 0),
                             /*is_prefill_chunk=*/false, /*overwrite_y=*/false,
                             /*use_prefill_groups=*/false, /*skip_combine=*/!env_flag_enabled("DSV41_NO_GRAPH_K3P_COMBINE"));
      (gs.stream_fused_next_pre[static_cast<size_t>(l)] ? gs.stream_tail_pre_g[static_cast<size_t>(l)] : gs.stream_tail_g[static_cast<size_t>(l)]).launch(ctx_->stream());
      if (aux.la_probe_mode >= 1 && aux.la_depth > 0 && l + 1 < Config::NUM_LAYERS) {
        if (!aux.stream_tail_la_ev) aux.stream_tail_la_ev = ctx_->create_event(/*timed=*/false);
        ctx_->record_event(aux.stream_tail_la_ev);
        aux.pending_tail_la_layer = l;
        aux.pending_tail_la_T = T;
      }
    } else {
      gs.post_g[static_cast<size_t>(l)].launch(ctx_->stream());
    }
  } else {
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
    htr_.dense_linear(*ctx_, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_logits_, T, true,
                      oa_stride);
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
      const bool fused_ffn_pre = ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                             b_mhc_pmix_, b_mhc_pss_,
                             b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                             lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                             T, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                             /*sub_is_f32=*/false, &b_mhc_pre_next_, &b_x_, &lw.ffn_norm);
      if (!fused_ffn_pre) {
        ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, T, D, Config::RMS_EPS);
      }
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
    const bool use_npu_sh = !moe_streaming_ && !stop_before_moe && !hook && npu_sh_ && npu_sh_->can_run(l, T) &&
                            T >= npu_sh_min_t && htr_.moe_one_pass(lw.moe) &&
                            lw.moe.w13.shared_layer_su && npu_sh_->awake();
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
      if (routing_trace_cb_) {
        ctx_->sync();
        std::vector<int32_t> rt_tmp(static_cast<size_t>(T) * K);
        ctx_->copy_d2h(b_topk_idx_, 0, rt_tmp.data(), rt_tmp.size() * sizeof(int32_t));
        routing_trace_cb_(l, T, rt_tmp.data());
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

      if (routing_trace_cb_ && !(moe_streaming_ && !stop_before_moe && T <= 48)) {
        ctx_->sync();
        std::vector<int32_t> rt_tmp(static_cast<size_t>(T) * K);
        ctx_->copy_d2h(b_topk_idx_, 0, rt_tmp.data(), rt_tmp.size() * sizeof(int32_t));
        routing_trace_cb_(l, T, rt_tmp.data());
      }
      const int dedup_max_t = htr_.has_moe_dedup() ? (htr_.has_fused_wmma() ? 31 : 48) : 8;
      const bool fuse_next_attn_pre =
          use_fused_mhc && !hook && (l + 1 < weights_.loaded_layers()) && (Config::engram_idx(l + 1) < 0);
      static const bool no_mhc_comb6 = []() {
        if (env_flag_enabled("DSV41_NO_MHC_COMB6")) return true;
        const char* e = std::getenv("DSV41_USE_MHC_COMB6");
        if (e && *e) return std::atoi(e) == 0;
        return false;
      }();
      const bool want_mhc_comb6 =
          !moe_streaming_ && !stop_before_moe && !no_mhc_comb6 && fuse_next_attn_pre && ops_.has_mhc_post_comb6() && T > dedup_max_t &&
          htr_.moe_prefill_can_skip_combine(lw.moe, b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_, T, K) &&
          ops_.can_mhc_post_mixes_pre_chunked(T, D, weights_.layer(l + 1).hc_attn_fn);
      static const bool no_sh_w2_bf16 = env_flag_enabled("DSV41_NO_COMB6_BF16");
      sh_w2_bf16 = want_mhc_comb6 && !no_sh_w2_bf16 && ops_.has_mhc_post_comb6_bf16();
      static const int pf_demote_t = []() {
        const char* e = std::getenv("DSV41_PREFILL_DEMOTE_T");
        return (e && *e) ? std::max(1, std::atoi(e)) : 96;
      }();
      if (moe_streaming_ && !stop_before_moe && T <= 48) {
        prefetch_streaming_moe_after_router(l, T, /*is_prefill_chunk=*/(T > pf_demote_t));
      }
      static const bool no_pf_fused_rht_sh = env_flag_enabled("DSV41_NO_PF_FUSED_RHT");
      const size_t x_f16_sh_str = static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(uint16_t);
      if (!no_pf_fused_rht_sh && T >= 49 && htr_.has_multi_su_f16() &&
          htr_.can_dense_f16_prequant(lw.sh_w1, T) && htr_.can_dense_f16_prequant(lw.sh_w3, T) &&
          b_htr_sx_.size() >= 2u * x_f16_sh_str) {
        if (aux.lf_moe_xrot_dst && lw.moe.w13.shared_layer_su) {
          htr_.rht128_multi_su_3_f16(*ctx_, b_x_, 0,
                                     lw.sh_w1.su, b_htr_sx_, 0,
                                     lw.sh_w3.su, b_htr_sx_, x_f16_sh_str,
                                     lw.moe.w13.su, *aux.lf_moe_xrot_dst, aux.lf_moe_xrot_off, T, D);
          aux.lf_moe_xrot_done = true;
        } else {
          htr_.rht128_multi_su_2_f16(*ctx_, b_x_, 0,
                                     lw.sh_w1.su, b_htr_sx_, 0,
                                     lw.sh_w3.su, b_htr_sx_, x_f16_sh_str, T, D);
        }
        htr_.dense_linear_prequant_f16(*ctx_, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1, T, false);
        htr_.dense_linear_prequant_f16(*ctx_, b_sh_up_, 0, b_htr_sx_, x_f16_sh_str, lw.sh_w3, T, false);
      } else {
        htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, T, false);
        htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, T, false);
      }
      if (!no_pf_fused_rht_sh && T >= 49 && htr_.has_swiglu_rht128_f16() &&
          htr_.can_dense_f16_prequant(lw.sh_w2, T)) {
        htr_.swiglu_rht128_f16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, lw.sh_w2.su, T, INTER, Config::SWIGLU_LIMIT);
        htr_.dense_linear_prequant_f16(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, T, sh_w2_bf16);
      } else {
        ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, T, INTER, Config::SWIGLU_LIMIT);
        htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, T, sh_w2_bf16);
      }

      if (do_prof) pr.shared += prof_ms(*ctx_, pt0);
      if (stop_before_moe) return;
      bool moe_skipped_comb = false;
      if (moe_streaming_) {
        dispatch_streaming_moe(l, T, /*skip_rht_x=*/false, /*is_prefill_chunk=*/(T > pf_demote_t),
                               /*overwrite_y=*/false, /*use_prefill_groups=*/(T > 48));
      } else if (T <= dedup_max_t) {
        htr_.moe_routed_decode(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                               b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                               T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR);
      } else {
        moe_skipped_comb = htr_.moe_routed_prefill(
            *ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
            b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
            T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
            /*overwrite_y=*/false, /*skip_combine=*/want_mhc_comb6);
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
  const PrefillSubmit submit(*ctx_, T);
  for (int l = l0; l < l1; ++l) {
    forward_layer_slot(slot, l, T, start_pos, use_engram_l0, hook, skip_l20_comp_write);
  }
  if (moe_streaming_ && (!use_engram_l0 || l1 == weights_.loaded_layers())) {
    const bool is_dec = (T <= 16) && (l1 == weights_.loaded_layers());
    finish_streaming_step(is_dec, T);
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
  const bool stream_g_ok = moe_streaming_ && !env_flag_enabled("DSV41_NO_STREAMING_GRAPH");
  const bool graph_t1 = (T == 1);
  const bool graph_tv = (T >= 2 && T <= kMaxVerifyGraphT && all_logits && (htr_.has_moe_dedup() || stream_g_ok));
  const bool use_graph_3seg = ((opts_.use_graph || stream_g_ok) && !hook && !aux.vl_active && slot >= 0 &&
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
      if (moe_streaming_ && aux.pending_tail_la_layer >= 0) drain_tail_router_lookahead(*ctx_, expert_cache_, aux);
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
      if (moe_streaming_ && aux.pending_tail_la_layer >= 0) drain_tail_router_lookahead(*ctx_, expert_cache_, aux);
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
                                  const WinKvSnapshot* win_snap, int resume_at) {
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::import_kv_pages: slot out of range");
  }
  if (prefix_len < 0 || (prefix_len % static_cast<int>(kPrefixBlockSize)) != 0 ||
      static_cast<size_t>(prefix_len / static_cast<int>(kPrefixBlockSize)) != pages.size() ||
      prefix_len > opts_.max_seq_len) {
    throw std::runtime_error("Dsv41Engine::import_kv_pages: invalid prefix_len/pages");
  }
  if (resume_at < 0) resume_at = prefix_len;
  if (resume_at > prefix_len || resume_at % static_cast<int>(kPrefixBlockSize) != 0) {
    throw std::runtime_error("Dsv41Engine::import_kv_pages: invalid resume_at");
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
  if (prefix_tokens && resume_at > 0) {
    push_slot_engram_hist(slot, prefix_tokens, resume_at);
  }
  auto& st = slots_[static_cast<size_t>(slot)];
  st.cur_pos = resume_at;
  st.cached_kv = prefix_len;
  // Only the Loom attention kernels can start a window part-way; with the older ones the empty rows stay zero.
  static const bool old_attn = env_flag_enabled("DSV41_USE_HIP_ATTN_OPT") || env_flag_enabled("DSV41_ATTN_OPT_BK16");
  if (ops_.has_loom_mqa_v6_bk32() && !mqa_wmma_disabled() && !old_attn) {
    const int have = win_snap ? win_snap->num_layers : 0;
    st.win_first[0] = have >= 20 ? 0 : resume_at;
    st.win_first[1] = have >= Config::NUM_LAYERS ? 0 : resume_at;
  }
  ops_.invalidate_comp_kv_cache();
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
  if (!moe_streaming_ && prefix_len == 0 && !aux.vl_active && T >= min_shared_prompt() && T < kMinSharedRows && aux.has_rope_tables()) {  // same path as in a shared step
    PrefillItem it;
    it.slot = slot;
    it.tokens = tokens;
    it.len = T;
    it.last = true;
    it.out_logits = out_logits;
    prefill_step(&it, 1);
    return;
  }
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
  auto compress_engram_pos = [&](int pos) -> int64_t {
    if ((aux.vl_active && aux.vl_token_types && pos >= 0 && pos < aux.vl_total_len &&
         aux.vl_token_types[pos] >= 0) ||
        tokens[pos] == Config::IMAGE_TOKEN_ID) {
      return -1LL;
    }
    return engram_.compress_token(tokens[pos]);
  };
  if (engram_.ready() && rem_total > max_t_) {
    comp_ids.resize(static_cast<size_t>(T - comp_base));
    for (int i = comp_base; i < T; ++i) {
      comp_ids[static_cast<size_t>(i - comp_base)] = compress_engram_pos(i);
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
      const int chunk = prefill_chunk(done, T - done, max_t_);
      const bool is_last = (done + chunk == T);
      if (!comp_ids.empty() && !is_last) {
        const int next_pos = done + chunk;
        const int next_tc = prefill_chunk(next_pos, T - next_pos, max_t_);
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

  // Phase 3A: Snapshot hot decode experts before long streaming prefill, restore on exit!
  std::vector<int> saved_decode_hot;
  struct StreamingPrefillRestoreGuard {
    Dsv41Engine* eng;
    std::vector<int>* saved;
    ~StreamingPrefillRestoreGuard() {
      if (eng->moe_streaming_) {
        eng->finish_streaming_step(false, 0);
        if (saved && !saved->empty()) {
          const size_t n_rest = eng->expert_cache_.replay_warm_pass(*saved);
          if (n_rest > 0) {
            std::fprintf(stderr, "[HtrExpertCache] post-prefill decode restore: re-warmed %zu hot experts\n", n_rest);
          }
        }
      }
    }
  } streaming_pf_guard{this, &saved_decode_hot};
  if (moe_streaming_ && rem_total >= 512) {
    saved_decode_hot = expert_cache_.snapshot_hot_decode_experts();
    expert_cache_.begin_prefill_epoch();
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
      comp_ids[static_cast<size_t>(i - comp_base)] = compress_engram_pos(i);
    }
  }
  static const int ramp0_t = []() {
    const char* e = std::getenv("DSV41_ENGRAM_RAMP0");
    if (e && *e) return std::atoi(e);
    return 2048;
  }();
  auto chunk_len_at = [&](int p0) -> int {
    const bool ramp = p0 == prefix_len && engram_.ready() && ramp0_t > 0 && ramp0_t < max_t_ && rem_total > max_t_;
    int c = prefill_chunk(p0, T - p0, ramp ? ramp0_t : max_t_);
    if (out_enc_win20 && enc_checkpoint_pos > p0 && enc_checkpoint_pos < p0 + c) {
      c = enc_checkpoint_pos - p0;
    }
    return c;
  };
  if (!comp_ids.empty()) {
    build_tails(prefix_len, chunk_len_at(prefix_len), tails_cur);
  }

  ced_stash_len_ = 0;
  bool used_layer_first = false;
  if (moe_streaming_ && rem_total > max_t_ && opts_.super_chunk_t > max_t_) {
    used_layer_first = prefill_slot_streaming_layer_first(
        slot, tokens, T, prefix_len, eff_ced_tail, comp_ids, comp_base,
        cancelled, enc_checkpoint_pos, out_enc_win20);
  }
  for (int pos0 = used_layer_first ? T : prefix_len; pos0 < T; ) {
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
      if (aux.vl_active && aux.vl_row_ptrs) {
        auto* h_dst = static_cast<uint16_t*>(b_h_.host_ptr());
        for (int t = 0; t < tc; ++t) {
          const int p = pos0 + t;
          if (p >= 0 && p < aux.vl_total_len && aux.vl_row_ptrs[p] != nullptr) {
            const uint16_t* row = aux.vl_row_ptrs[p];
            for (int m = 0; m < Config::HC_MULT; ++m) {
              std::memcpy(h_dst + (static_cast<size_t>(t) * Config::HC_MULT + m) * D,
                          row, static_cast<size_t>(D) * sizeof(uint16_t));
            }
          }
        }
      }
      gt3 = std::chrono::steady_clock::now();
      gap_emb_ms = ms_gap(g_mid, gt3);
    } else {
      // Gather embed.weight BEFORE launching Engram io_uring flood to avoid QD=1 NVMe stalls.
      weights_.embed().gather_hc_bf16(tokens + pos0, tc, Config::HC_MULT, static_cast<uint16_t*>(b_h_.host_ptr()));
      if (aux.vl_active && aux.vl_row_ptrs) {
        auto* h_dst = static_cast<uint16_t*>(b_h_.host_ptr());
        for (int t = 0; t < tc; ++t) {
          const int p = pos0 + t;
          if (p >= 0 && p < aux.vl_total_len && aux.vl_row_ptrs[p] != nullptr) {
            const uint16_t* row = aux.vl_row_ptrs[p];
            for (int m = 0; m < Config::HC_MULT; ++m) {
              std::memcpy(h_dst + (static_cast<size_t>(t) * Config::HC_MULT + m) * D,
                          row, static_cast<size_t>(D) * sizeof(uint16_t));
            }
          }
        }
      }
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
    const bool can_cap_enc_g = use_pf_graph_enc && opts_.use_graph && !aux.vl_active && slot == 0 && prefix_len == 0 && pos0 == 0 &&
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
        const int have = cached_entries(slot, pos0, tc, 1), first = pos0 + have, fresh = tc - have;
        const size_t lat_off = static_cast<size_t>(have) * HD * sizeof(uint16_t);
        if (fresh > 0) {
          ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src20)],
                             comp_slot_off20 + static_cast<size_t>(first) * Config::COMP_KV_SLOT_BYTES,
                             b_comp_lat_, lat_off, b_cos_[1], fresh, HD, first, 1);
        }
        if (lw20.has_indexer_kv && fresh > 0) {
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, lat_off, lw20.idx_wk, 0,
                           fresh, Config::INDEX_HEAD_DIM, HD, true);
          ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src20)],
                                        idx_k_slot_off20 + static_cast<size_t>(first) * Config::IDX_K_SLOT_BYTES,
                                        b_idx_k_tmp_, 0, lw20.idx_k_norm, b_cos_[1],
                                        fresh, first, 1, Config::RMS_EPS);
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

  // L39 last-token shortcut: one token takes the T=1 kernels, so it rounds differently from the full tail.
  // L39 only feeds final_norm/lm_head via token T-1; tokens [0..tail_t-2] only need wkv+rope -> win_kv_pool_[39].
  const bool use_l39_sc =
      l39_shortcut_ && !dspark_ready() && weights_.head().valid() &&
      n_layers == Config::NUM_LAYERS && tail_t > 1 &&
      fused_mhc_enabled(ops_) && ops_.has_loom_qkv_fused() &&
      aux.has_batch_rope && aux.has_rope_range(tail_start + tail_t) &&
      Config::engram_idx(Config::NUM_LAYERS - 1) < 0 &&
      !weights_.layer(Config::NUM_LAYERS - 1).has_indexer;
  if (LayerProf::get().enabled) LayerProf::get().reset(tail_t);
  static const bool use_pf_graph = env_flag_enabled("DSV41_PREFILL_GRAPH");
  const bool can_cap_tail_g = use_pf_graph && opts_.use_graph && !aux.vl_active && slot == 0 &&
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

int Dsv41Engine::prefill_tail_len() const {
  return dspark_ready() ? std::max(ced_tail_, Config::SLIDING_WINDOW) : ced_tail_;
}

// With INT8 on, steps under kMinPrefillSlice tokens still use the FP16 kernels. A prompt must not change precision
// because of how busy the server is, so no slice, and no remainder it leaves behind, may be shorter than that.
int Dsv41Engine::prefill_slice(int pos0, int rem, int room) const {
  if (rem <= room) return rem;
  int n = room & ~(kMinPrefillSlice - 1);
  if (rem - n < kMinPrefillSlice) n -= kMinPrefillSlice;
  if (pos0 == 0 && rem <= prefill_tail_len()) n = 0;  // runs all layers in one pass: wait for a step with room
  if (n <= 0) return room >= max_t_ ? room : 0;       // no step will ever have more room than this one
  return n;
}

// Shorter prompts run on their own: the decode kernels they use are faster for so few rows, but round differently.
int Dsv41Engine::min_shared_prompt() const { return htr_.prefill_uses_int8() ? kMinPrefillSlice : 32; }

int Dsv41Engine::prefill_chunk(int pos0, int rem, int room) const {
  const int n = prefill_slice(pos0, rem, room);
  return n > 0 ? n : std::min(rem, room);
}

// Attention for one sequence's rows of a shared step. L00..L19 can start at any position. L20..L39 take whole prompts,
// or with `tail` the last rows of longer ones, whose window starts at the first of those rows.
void Dsv41Engine::shared_attention(int l, const SharedSeq& q, bool tail) {
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int HD = Config::HEAD_DIM;
  constexpr int H = Config::NUM_HEADS;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int WIN = Config::SLIDING_WINDOW;
  constexpr size_t vec_bytes = static_cast<size_t>(HD) * sizeof(float);
  const auto& lw = weights_.layer(l);
  auto& aux = get_aux(this);
  const int cr = Config::compress_ratio(l);
  const int rope_idx = (cr == 0) ? 0 : 1;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const int T = q.len, pos0 = q.pos0;
  const size_t slot = static_cast<size_t>(q.slot);
  const size_t q_off = static_cast<size_t>(q.t_off) * H * HD * sizeof(uint16_t);
  const size_t kv_off = static_cast<size_t>(q.t_off) * HD * sizeof(uint16_t);
  const size_t x_off = static_cast<size_t>(q.t_off) * D * sizeof(uint16_t);
  const size_t qr_off = static_cast<size_t>(q.t_off) * QLR * sizeof(uint16_t);
  const size_t cidx_off = static_cast<size_t>(q.t_off) * Config::INDEX_TOPK * sizeof(int32_t);
  const auto& win_pool = win_kv_pool_[static_cast<size_t>(l)];
  const size_t win_off = slot * win_kv_slot_bytes();
  const auto& rcos = aux.b_rope_cos_f32[rope_idx];
  const auto& rsin = aux.b_rope_sin_f32[rope_idx];

  // 1. Normalize + rotate this sequence's KV rows. Rows after position 0 also need the previous window,
  //    which has to be read out of the ring before the new rows overwrite it.
  auto kv = b_kv_.alias_slice(kv_off, static_cast<size_t>(T) * HD * sizeof(uint16_t));
  ops_.kv_norm_rope_win_loom(*ctx_, kv, lw.kv_norm, rcos, rsin, win_pool, win_off,
                             T, pos0, WIN, /*write_ring=*/tail || pos0 == 0, Config::RMS_EPS);
  const htr::HrxBuffer* win_buf = &b_kv_;
  size_t win_buf_off = kv_off;
  int win_base = tail ? pos0 : 0;
  if (pos0 > 0 && !tail) {
    const int hist = window_rows(q.slot, l, pos0);
    win_base = pos0 - hist;
    ops_.copy_window_hist(*ctx_, aux.b_win_hist, win_pool, win_off, b_kv_, kv_off, hist, T, HD, win_base, WIN);
    ops_.write_window_kv(*ctx_, win_pool, kv, T, HD, pos0, WIN, win_off);
    win_buf = &aux.b_win_hist;
    win_buf_off = 0;
  }

  // 2. Compressed KV: append this step's latents, then pick each token's entries.
  const htr::HrxBuffer* comp_kv = nullptr;
  const htr::HrxBuffer* comp_idx = nullptr;
  size_t comp_off = 0;
  int n_sel = 0, comp_len = 0;
  if (cr > 0) {
    const size_t src = static_cast<size_t>(Config::kv_source_idx(l));
    comp_len = (pos0 + T) / cr;
    comp_off = slot * comp_kv_slot_bytes(static_cast<int>(src));
    const size_t idx_k_off = slot * idx_k_slot_bytes(static_cast<int>(src));
    const size_t carry_off = slot * comp_carry_slot_bytes();
    auto x = b_x_.alias_slice(x_off, static_cast<size_t>(T) * D * sizeof(uint16_t));

    if (lw.has_compressor && cr == 1) {
      if (!tail) compress_l20(q.slot, pos0, T, q.t_off);
    } else if (lw.has_compressor) {
      ops_.bf16_linear(*ctx_, b_comp_kv_f32_, 0, x, 0, lw.comp_wkv, 0, T, HD, D, false);
      ops_.bf16_linear(*ctx_, b_comp_sc_f32_, 0, x, 0, lw.comp_wgate, 0, T, HD, D, false);
      const int has_carry = pos0 & 1;
      const int avail = has_carry + T;
      const int lat = avail / 2, lat0 = pos0 / 2;
      if (lat > 0) {
        ops_.compressor_pool2_batch(*ctx_, b_comp_lat_, 0, b_comp_kv_f32_, b_comp_sc_f32_,
                                    comp_carry_kv_pool_[src], comp_carry_sc_pool_[src],
                                    lw.comp_norm, lat, has_carry, HD, Config::RMS_EPS, carry_off);
      }
      for (int t = std::max(0, T - 2 * kCarryRingSlots); t < T; ++t) {
        const int p = pos0 + t;
        if (p & 1) continue;
        const size_t r = static_cast<size_t>((p >> 1) & (kCarryRingSlots - 1));
        if (!ops_.has_snapshot_carry_ring()) {
          ctx_->copy_d2d(b_comp_kv_f32_, static_cast<size_t>(t) * vec_bytes, aux.carry_kv_ring[slot][src], r * vec_bytes, vec_bytes);
          ctx_->copy_d2d(b_comp_sc_f32_, static_cast<size_t>(t) * vec_bytes, aux.carry_sc_ring[slot][src], r * vec_bytes, vec_bytes);
        }
        aux.carry_ring_pos[slot][r] = p;
      }
      if (ops_.has_snapshot_carry_ring()) {
        ops_.snapshot_carry_ring(*ctx_, aux.carry_kv_ring[slot][src], aux.carry_sc_ring[slot][src],
                                 b_comp_kv_f32_, b_comp_sc_f32_, std::max(0, T - 2 * kCarryRingSlots),
                                 T, pos0, HD, kCarryRingSlots - 1);
      }
      if (avail & 1) {
        ctx_->copy_d2d(b_comp_kv_f32_, static_cast<size_t>(T - 1) * vec_bytes, comp_carry_kv_pool_[src], carry_off, vec_bytes);
        ctx_->copy_d2d(b_comp_sc_f32_, static_cast<size_t>(T - 1) * vec_bytes, comp_carry_sc_pool_[src], carry_off, vec_bytes);
      }
      if (lat > 0) {
        ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[src], comp_off + static_cast<size_t>(lat0) * Config::COMP_KV_SLOT_BYTES,
                           b_comp_lat_, 0, b_cos_[1], lat, HD, lat0 * cr, cr);
        if (lw.has_indexer_kv) {
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0, lat, Config::INDEX_HEAD_DIM, HD, true);
          ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[src], idx_k_off + static_cast<size_t>(lat0) * Config::IDX_K_SLOT_BYTES,
                                        b_idx_k_tmp_, 0, lw.idx_k_norm, b_cos_[1], lat, lat0 * cr, cr, Config::RMS_EPS);
        }
      }
    }

    if (comp_len > 0) {
      comp_kv = &comp_kv_pool_[src];
      n_sel = std::min(comp_len, Config::INDEX_TOPK);
      comp_idx = (comp_len > Config::INDEX_TOPK) ? &b_comp_idxs_ : (cr == 2) ? &aux.b_prefill_cids_cr2 : &aux.b_prefill_cids_cr1;
      if (comp_len > Config::INDEX_TOPK && lw.has_indexer) {
        const int strip = std::max(1, idx_strip_);
        const bool cm = comp_len > Config::CANDIDATE_TOPK_BLOCKS * Config::CANDIDATE_BLOCK_SIZE;
        const bool use_cm = cm && l > Config::CANDIDATE_SOURCE_LAYER;
        const bool make_cm = cm && l == Config::CANDIDATE_SOURCE_LAYER;
        const size_t cb = static_cast<size_t>((max_comp_cap_ + 63) >> 6);
        // Later layers reuse this mask, so every sequence keeps its own rows of it.
        if (cm && !aux.b_cand_mask_full) {
          aux.b_cand_mask_full = ctx_->alloc_buffer(std::max<size_t>(64, static_cast<size_t>(max_t_) * cb), true, true);
        }
        for (int t0 = 0; t0 < T; t0 += strip) {
          const int ts = std::min(strip, T - t0);
          const size_t cm_off = static_cast<size_t>(q.t_off + t0) * cb;
          ops_.bf16_linear(*ctx_, b_idx_q_, 0, b_qr_, qr_off + static_cast<size_t>(t0) * QLR * sizeof(uint16_t),
                           lw.idx_wq_b_bf16, 0, ts, Config::INDEX_N_HEADS * Config::INDEX_HEAD_DIM, QLR, true);
          ops_.bf16_linear(*ctx_, b_idx_w_, 0, x, static_cast<size_t>(t0) * D * sizeof(uint16_t),
                           lw.idx_weights_proj, 0, ts, Config::INDEX_N_HEADS, D, false);
          ops_.rope_inplace(*ctx_, b_idx_q_, 0, b_cos_[1], ts, Config::INDEX_N_HEADS, Config::INDEX_HEAD_DIM,
                            Config::ROPE_DIM, pos0 + t0, 1, /*inverse=*/false);
          if (use_cm) ctx_->copy_d2d(aux.b_cand_mask_full, cm_off, b_cand_mask_, 0, static_cast<size_t>(ts) * cb);
          ops_.indexer_scores(*ctx_, b_idx_scores_, b_idx_q_, idx_k_pool_[src], b_idx_w_,
                              use_cm ? &b_cand_mask_ : nullptr, ts, comp_len, pos0 + t0, cr, idx_k_off,
                              /*unpack_k=*/t0 == 0);
          if (make_cm) {
            ops_.select_candidate_blocks(*ctx_, b_cand_mask_, b_idx_scores_, ts, comp_len, pos0 + t0, cr,
                                         Config::CANDIDATE_TOPK_BLOCKS, Config::CANDIDATE_BLOCK_SIZE);
            ctx_->copy_d2d(b_cand_mask_, 0, aux.b_cand_mask_full, cm_off, static_cast<size_t>(ts) * cb);
          }
          ops_.indexer_topk_causal(*ctx_, b_comp_idxs_, b_idx_scores_, ts, comp_len, n_sel, pos0 + t0, cr,
                                   cidx_off + static_cast<size_t>(t0) * static_cast<size_t>(n_sel) * sizeof(int32_t));
        }
      }
    }
  }

  // 3. Attention. The caller undoes the rotation on the output.
  if (tail) {
    ops_.q_rope_inplace_loom(*ctx_, b_q_, rcos, rsin, T, H, HD, pos0, /*inverse=*/false, q_off);
    ops_.sparse_attn_prefill_loom(*ctx_, b_attn_o_, q_off, b_q_, q_off, *win_buf, WIN, /*win_is_ring=*/false, win_base,
                                  comp_kv, comp_idx, cidx_off, n_sel, lw.attn_sink, T, H, HD, pos0, attn_scale,
                                  0, 0, win_buf_off, comp_off);
    return;
  }
  ops_.sparse_attn_mqa_wmma_v2(*ctx_, b_attn_o_, q_off, b_q_, q_off, *win_buf, WIN, /*win_is_ring=*/false, win_base,
                               comp_kv, comp_idx, cidx_off, n_sel, lw.attn_sink, &rcos, &rsin,
                               T, H, HD, /*rope_dim=*/-Config::ROPE_DIM, pos0, attn_scale, 0, 0,
                               win_buf_off, comp_off, false, comp_len);
}

// Compressed KV of L20, which L20..L39 all read. b_x_ holds the layer's input rows, this sequence's from t_off.
void Dsv41Engine::compress_l20(int slot, int pos0, int T, int t_off) {
  constexpr int D = Config::HIDDEN_SIZE, HD = Config::HEAD_DIM;
  const auto& lw = weights_.layer(20);
  const int src = Config::kv_source_idx(20);
  const size_t s = static_cast<size_t>(slot), pos = static_cast<size_t>(pos0);
  ops_.bf16_linear(*ctx_, b_comp_lat_, 0, b_x_, static_cast<size_t>(t_off) * D * sizeof(uint16_t),
                   lw.comp_wkv, 0, T, HD, D, true);
  ops_.rmsnorm(*ctx_, b_comp_lat_, 0, b_comp_lat_, 0, lw.comp_norm, T, HD, Config::RMS_EPS);
  ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(src)], s * comp_kv_slot_bytes(src) + pos * Config::COMP_KV_SLOT_BYTES,
                     b_comp_lat_, 0, b_cos_[1], T, HD, pos0, 1);
  if (!lw.has_indexer_kv) return;
  ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, 0, lw.idx_wk, 0, T, Config::INDEX_HEAD_DIM, HD, true);
  ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(src)], s * idx_k_slot_bytes(src) + pos * Config::IDX_K_SLOT_BYTES,
                                b_idx_k_tmp_, 0, lw.idx_k_norm, b_cos_[1], T, pos0, 1, Config::RMS_EPS);
}

// Layers l0..l1-1 over the concatenated rows of several sequences. Only attention looks at sequence boundaries.
void Dsv41Engine::forward_shared(const std::vector<SharedSeq>& seqs, int total_T, int l0, int l1, bool tail) {
  const PrefillSubmit submit(*ctx_, total_T);
  // Small steps use the same kernels as large ones, so a prompt's answer does not depend on what it shares a step with.
  struct PrefillKernels {
    HtrW11Kernels& h;
    Dsv41OpsHrx& o;
    PrefillKernels(HtrW11Kernels& h_, Dsv41OpsHrx& o_) : h(h_), o(o_) { h.set_prefill_kernels(true); o.set_prefill_kernels(true); }
    ~PrefillKernels() { h.set_prefill_kernels(false); o.set_prefill_kernels(false); }
  } prefill_kernels(htr_, ops_);
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int QLR = Config::Q_LORA_RANK;
  constexpr int INTER = Config::MOE_INTER_SIZE;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;
  auto& aux = get_aux(this);
  const int G = static_cast<int>(seqs.size());
  const int n_layers = weights_.loaded_layers();
  const bool eng_on = engram_.ready();
  const bool use_fused_mhc = fused_mhc_enabled(ops_);
  auto& pr = LayerProf::get();
  const bool do_prof = pr.enabled;
  std::chrono::steady_clock::time_point pt0;
  if (do_prof) pr.reset(total_T);

  const int cr = Config::compress_ratio(l1 - 1);
  auto* cids = static_cast<int32_t*>((cr == 2 ? aux.b_prefill_cids_cr2 : aux.b_prefill_cids_cr1).host_ptr());
  for (const auto& q : seqs) {
    const int comp_len = (q.pos0 + q.len) / cr;
    if (comp_len <= 0 || comp_len > Config::INDEX_TOPK) continue;
    int32_t* base = cids + static_cast<size_t>(q.t_off) * Config::INDEX_TOPK;
    for (int t = 0; t < q.len; ++t) {
      const int clen = std::min(comp_len, (q.pos0 + t + 1) / cr);
      int32_t* row = base + static_cast<size_t>(t) * comp_len;
      for (int j = 0; j < comp_len; ++j) row[j] = (j < clen) ? j : -1;
    }
  }

  constexpr size_t kMhRow = static_cast<size_t>(3 * D) * sizeof(uint16_t);
  for (int l = l0; l < l1; ++l) {
    const auto& lw = weights_.layer(l);
    if (const int ti = dspark_ready() ? dspark_target_idx(l) : -1; ti >= 0) {
      const size_t need = static_cast<size_t>(total_T) * kMhRow;
      if (aux.b_shared_mh.size() < need) { ctx_->sync(); aux.b_shared_mh = ctx_->alloc_buffer(need, true, true); }
      for (const auto& q : seqs) {
        dspark_->capture_main_h(*ctx_, b_h_, q.len, ti, q.t_off, &aux.b_shared_mh, static_cast<size_t>(q.t_off) * kMhRow);
      }
    }
    const bool attn_mhc_ready = use_fused_mhc && (l > 0) && (Config::engram_idx(l) < 0) && !(tail && l == l0);
    const bool fuse_next_attn = use_fused_mhc && (l + 1 < n_layers) && (Config::engram_idx(l + 1) < 0);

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
        attn_mhc_ready && ops_.can_mhc_post_mixes_pre_chunked(total_T, D, lw.hc_attn_fn);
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

    htr_.dense_linear(*ctx_, b_qr_, 0, b_x_, 0, lw.wq_a, b_htr_sx_, b_logits_, total_T, true);
    htr_.dense_linear(*ctx_, b_kv_, 0, b_x_, 0, lw.wkv, b_htr_sx_, b_logits_, total_T, true);
    ops_.rmsnorm(*ctx_, b_qr_, 0, b_qr_, 0, lw.q_norm, total_T, QLR, Config::RMS_EPS);
    htr_.dense_linear(*ctx_, b_q_, 0, b_qr_, 0, lw.wq_b, b_htr_sx_, b_logits_, total_T, true);
    if (do_prof) pr.qkv += prof_ms(*ctx_, pt0);

    for (int g = 0; g < G; ++g) {
      shared_attention(l, seqs[static_cast<size_t>(g)], tail);
    }

    if (do_prof) pr.attn += prof_ms(*ctx_, pt0);
    {
      const int rope_idx = (Config::compress_ratio(l) == 0) ? 0 : 1;
      const auto& rcos = aux.b_rope_cos_f32[rope_idx];
      const auto& rsin = aux.b_rope_sin_f32[rope_idx];
      std::vector<HtrW11Kernels::RopeSpan> spans;
      for (const auto& q : seqs) spans.push_back({q.t_off, q.len, q.pos0});
      if (!lw.wo_a_packed.valid() ||
          !htr_.woa_8group_packed_inv_rope_batch(*ctx_, b_oa_, b_attn_o_, lw.wo_a_packed, b_htr_sx_, rcos, rsin, total_T, spans)) {
        constexpr int H = Config::NUM_HEADS, HD = Config::HEAD_DIM;
        for (const auto& q : seqs) {
          ops_.q_rope_inplace_loom(*ctx_, b_attn_o_, rcos, rsin, q.len, H, HD, q.pos0, /*inverse=*/true,
                                   static_cast<size_t>(q.t_off) * H * HD * sizeof(uint16_t));
        }
        dispatch_woa8(htr_, *ctx_, b_oa_, b_attn_o_, lw, b_htr_sx_, b_logits_, total_T);
      }
    }
    if (do_prof) pr.woa += prof_ms(*ctx_, pt0);
    htr_.dense_linear(*ctx_, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_logits_, total_T, true);
    if (do_prof) pr.wob += prof_ms(*ctx_, pt0);

    if (use_fused_mhc && ops_.can_mhc_post_mixes_pre_chunked(total_T, D, lw.hc_ffn_fn)) {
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
    const bool use_npu_sh_b = !moe_streaming_ && npu_sh_ && npu_sh_->can_run(l, total_T) &&
                              total_T >= npu_sh_min_t_b && htr_.moe_one_pass(lw.moe) &&
                              lw.moe.w13.shared_layer_su && npu_sh_->awake();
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

      static const bool no_comb6_b = []() {
        if (env_flag_enabled("DSV41_NO_MHC_COMB6")) return true;
        const char* e = std::getenv("DSV41_USE_MHC_COMB6");
        if (e && *e) return std::atoi(e) == 0;
        return false;
      }();
      static const bool no_comb6_bf16_b = env_flag_enabled("DSV41_NO_COMB6_BF16");
      const int dedup_max_t_b = htr_.has_moe_dedup() ? (htr_.has_fused_wmma() ? 31 : 48) : 8;
      const bool want_comb6_b =
          !moe_streaming_ && !no_comb6_b && fuse_next_attn && ops_.has_mhc_post_comb6() && total_T > dedup_max_t_b &&
          htr_.moe_prefill_can_skip_combine(lw.moe, b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_, total_T, K) &&
          ops_.can_mhc_post_mixes_pre_chunked(total_T, D, weights_.layer(l + 1).hc_attn_fn);
      sh_w2_bf16_b = want_comb6_b && !no_comb6_bf16_b && ops_.has_mhc_post_comb6_bf16();

      htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, total_T, false);
      htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, total_T, false);
      ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, total_T, INTER,
                       Config::SWIGLU_LIMIT);
      htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_,
                        total_T, sh_w2_bf16_b);

      if (do_prof) pr.shared += prof_ms(*ctx_, pt0);
      if (moe_streaming_) {
        static const int pf_demote_t_b = []() {
          const char* e = std::getenv("DSV41_PREFILL_DEMOTE_T");
          return (e && *e) ? std::max(1, std::atoi(e)) : 96;
        }();
        dispatch_streaming_moe(l, total_T, /*skip_rht_x=*/false, /*is_prefill_chunk=*/(total_T > pf_demote_t_b),
                               /*overwrite_y=*/false, /*use_prefill_groups=*/(total_T > 48));
      } else if (total_T <= dedup_max_t_b) {
        htr_.moe_routed_decode(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                               b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                               total_T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR);
      } else {
        moe_skipped_comb_b = htr_.moe_routed_prefill(
            *ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
            b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
            total_T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
            /*overwrite_y=*/false, /*skip_combine=*/want_comb6_b);
      }
      if (sh_w2_bf16_b && !moe_skipped_comb_b) {
        throw std::runtime_error("batched prefill: shared expert wrote BF16 but the MoE step added FP32");
      }
    }

    if (fuse_next_attn) {
      if (do_prof) pr.moe += prof_ms(*ctx_, pt0);
      const auto& nlw = weights_.layer(l + 1);
      if (ops_.can_mhc_post_mixes_pre_chunked(total_T, D, nlw.hc_attn_fn)) {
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

  if (do_prof) pr.dump(l0 == 0 ? "shared_lo" : "shared_hi");
}

void Dsv41Engine::prefill_step(const PrefillItem* items, int n) {
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int V = Config::VOCAB_SIZE;
  constexpr size_t kRow = static_cast<size_t>(Config::HC_DIM) * sizeof(uint16_t);
  constexpr size_t kPre = static_cast<size_t>(Config::HC_MULT) * sizeof(float);
  auto& aux = get_aux(this);
  const int n_layers = weights_.loaded_layers();
  const int tail_cap = prefill_tail_len();
  const bool split_ok = ced_tail_ > 0 && n_layers == Config::NUM_LAYERS && aux.has_batch_rope && aux.has_rope_tables() &&
                        ops_.has_loom_qkv_fused() && ops_.has_attn_opt();

  int total = 0;
  std::vector<bool> seen(static_cast<size_t>(max_seqs_), false);
  for (int i = 0; i < n; ++i) {
    const auto& it = items[i];
    if (it.slot < 0 || it.slot >= max_seqs_ || seen[static_cast<size_t>(it.slot)]) {
      throw std::runtime_error("prefill_step: bad or repeated slot");
    }
    seen[static_cast<size_t>(it.slot)] = true;
    if (!it.tokens || it.len <= 0 || it.pos0 != slots_[static_cast<size_t>(it.slot)].cur_pos ||
        it.pos0 + it.len > opts_.max_seq_len) {
      throw std::runtime_error("prefill_step: bad token range");
    }
    total += it.len;
  }
  if (total > max_t_) throw std::runtime_error("prefill_step: more tokens than max_prefill_t");

  std::vector<PrefillItem> batch;
  for (int i = 0; i < n; ++i) {
    // Short remainders need real history in every layer's window, so they run all 40 layers on their own.
    // The same goes for whole prompts under min_shared_prompt(): sharing a step would move them to other kernels.
    const bool whole_short = items[i].pos0 == 0 && items[i].last && items[i].len <= tail_cap;
    if (!split_ok || items[i].all_layers || (whole_short && ((n == 1 && items[i].len >= kMinSharedRows) || items[i].len < min_shared_prompt()))) {
      const auto& it = items[i];
      forward_chunk_slot(it.slot, it.tokens, it.len, it.pos0, it.last && it.out_logits, false,
                         it.last ? it.out_logits : nullptr, {});
    } else {
      batch.push_back(items[i]);
    }
  }
  if (batch.empty()) return;

  std::vector<SharedSeq> seqs;
  int total_T = 0;
  for (const auto& it : batch) {
    seqs.push_back({it.slot, total_T, it.len, it.pos0});
    total_T += it.len;
  }

  // Embeddings + Engram rows for every sequence.
  ctx_->sync();
  for (size_t g = 0; g < batch.size(); ++g) {
    weights_.embed().gather_hc_bf16(batch[g].tokens, batch[g].len, Config::HC_MULT,
                                    static_cast<uint16_t*>(b_h_.host_ptr()) + static_cast<size_t>(seqs[g].t_off) * Config::HC_DIM);
  }
  if (engram_.ready()) {
    std::vector<std::array<int64_t, 4>> tails, next;
    tails.reserve(static_cast<size_t>(total_T));
    for (const auto& it : batch) {
      auto& hist = slots_[static_cast<size_t>(it.slot)].engram_hist;
      for (int t = 0; t < it.len; ++t) {
        hist.push_back(engram_.compress_token(it.tokens[t]));
        tails.push_back(make_tail4(hist));
      }
      std::vector<int64_t> peek(hist.end() - std::min<ptrdiff_t>(3, static_cast<ptrdiff_t>(hist.size())), hist.end());
      for (int t = 0; t < it.lookahead && static_cast<int>(next.size()) < max_t_; ++t) {
        peek.push_back(engram_.compress_token(it.tokens[it.len + t]));
        next.push_back(make_tail4(peek));
      }
    }
    engram_.set_direct_outputs(
        static_cast<uint16_t*>(b_eng_in_.host_ptr()), b_eng_in_.size() / sizeof(uint16_t),
        static_cast<uint16_t*>(aux.b_eng_in_l14.host_ptr()), aux.b_eng_in_l14.size() / sizeof(uint16_t));
    engram_.start_read_batch_tails_async(tails.data(), total_T);
    if (!next.empty()) engram_.queue_next_prefetch(next.data(), static_cast<int>(next.size()));
  } else {
    for (const auto& it : batch) push_slot_engram_hist(it.slot, it.tokens, it.len);
  }

  // L00..L19.
  aux.prefill_cids_cr2_ready = false;
  aux.prefill_cids_cr1_ready = false;
  if (batch.size() == 1 && total_T >= kMinSharedRows) {
    const auto& it = batch[0];
    const int comp_len = (it.pos0 + it.len) / 2;
    if (it.len > 1 && comp_len > 0 && comp_len <= Config::INDEX_TOPK) {
      auto* cids = static_cast<int32_t*>(aux.b_prefill_cids_cr2.host_ptr());
      for (int t = 0; t < it.len; ++t) {
        const int clen = std::min(comp_len, (it.pos0 + t + 1) / 2);
        int32_t* row = cids + static_cast<size_t>(t) * comp_len;
        for (int j = 0; j < comp_len; ++j) row[j] = (j < clen) ? j : -1;
      }
      aux.prefill_cids_cr2_ready = true;
    }
    forward_layer_range_slot(it.slot, 0, 20, it.len, it.pos0, false, {}, false);
  } else {
    forward_shared(seqs, total_T, 0, 20, /*tail=*/false);
  }
  if (engram_.ready()) engram_.set_direct_outputs(nullptr, 0, nullptr, 0);

  // A whole prompt that fits in the tail runs L20..L39 exactly as it would alone, so keep the L20 inputs that L19
  // already produced (the compressor step below overwrites b_x_).
  constexpr size_t kX = static_cast<size_t>(D) * sizeof(uint16_t);
  constexpr size_t kComb = kPre * Config::HC_MULT;
  if (aux.pf_stash.size() < static_cast<size_t>(max_seqs_)) aux.pf_stash.resize(static_cast<size_t>(max_seqs_));
  std::vector<bool> whole(batch.size(), false);
  for (size_t g = 0; g < batch.size(); ++g) {
    const auto& it = batch[g];
    whole[g] = it.pos0 == 0 && it.last && it.len <= tail_cap && fused_mhc_enabled(ops_) && Config::engram_idx(20) < 0 &&
               ops_.can_mhc_post_mixes_pre_chunked(std::max(total_T, kMinSharedRows), D, weights_.layer(20).hc_attn_fn);
    if (!whole[g]) continue;
    auto& st = aux.pf_stash[static_cast<size_t>(it.slot)];
    const size_t cap = static_cast<size_t>(std::max(kMaxCedTail, tail_cap)), len = static_cast<size_t>(it.len);
    const size_t off = static_cast<size_t>(seqs[g].t_off);
    if (!st.x) {
      st.x = ctx_->alloc_buffer(cap * kX, true, true);
      st.pre_next = ctx_->alloc_buffer(cap * kPre, true, true);
      st.post = ctx_->alloc_buffer(cap * kPre, true, true);
      st.comb = ctx_->alloc_buffer(cap * kComb, true, true);
    }
    ctx_->copy_d2d(b_x_, off * kX, st.x, 0, len * kX);
    ctx_->copy_d2d(b_mhc_pre_next_, off * kPre, st.pre_next, 0, len * kPre);
    ctx_->copy_d2d(b_mhc_post_, off * kPre, st.post, 0, len * kPre);
    ctx_->copy_d2d(b_mhc_comb_, off * kComb, st.comb, 0, len * kComb);
  }

  // L20 compressor for every token, then keep the last rows each prompt will need for L20..L39.
  const auto& lw20 = weights_.layer(20);
  ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_, lw20.attn_norm, total_T, D, Config::RMS_EPS);
  for (const auto& q : seqs) {
    compress_l20(q.slot, q.pos0, q.len, q.t_off);
    auto& st = aux.pf_stash[static_cast<size_t>(q.slot)];
    if (!st.h) {
      st.h = ctx_->alloc_buffer(static_cast<size_t>(std::max(kMaxCedTail, tail_cap)) * kRow, true, true);
      st.pre = ctx_->alloc_buffer(static_cast<size_t>(std::max(kMaxCedTail, tail_cap)) * kPre, true, true);
    }
    if (st.pos != q.pos0 || q.pos0 == 0) st.len = 0;
    const int add = std::min(q.len, tail_cap);
    const int keep = std::min(st.len, tail_cap - add);
    if (keep > 0 && keep < st.len) {
      ctx_->sync();
      auto* h = static_cast<uint8_t*>(st.h.host_ptr());
      auto* pre = static_cast<uint8_t*>(st.pre.host_ptr());
      std::memmove(h, h + static_cast<size_t>(st.len - keep) * kRow, static_cast<size_t>(keep) * kRow);
      std::memmove(pre, pre + static_cast<size_t>(st.len - keep) * kPre, static_cast<size_t>(keep) * kPre);
    }
    const size_t from = static_cast<size_t>(q.t_off + q.len - add);
    ctx_->copy_d2d(b_h_, from * kRow, st.h, static_cast<size_t>(keep) * kRow, static_cast<size_t>(add) * kRow);
    ctx_->copy_d2d(b_mhc_pre_, from * kPre, st.pre, static_cast<size_t>(keep) * kPre, static_cast<size_t>(add) * kPre);
    st.len = keep + add;
    st.pos = q.pos0 + q.len;
    slots_[static_cast<size_t>(q.slot)].cur_pos = st.pos;
  }

  // L20..L39 for the prompts that end in this step. Whole prompts share one pass and tails of longer ones another.
  auto load = [&](const PrefillItem& it, bool w, int row) {  // put a prompt's stashed L20 inputs at `row`
    auto& st = aux.pf_stash[static_cast<size_t>(it.slot)];
    const size_t n = static_cast<size_t>(st.len), r = static_cast<size_t>(row);
    ctx_->copy_d2d(st.h, 0, b_h_, r * kRow, n * kRow);
    ctx_->copy_d2d(st.pre, 0, b_mhc_pre_, r * kPre, n * kPre);
    if (!w) return;
    ctx_->copy_d2d(st.x, 0, b_x_, r * kX, n * kX);
    ctx_->copy_d2d(st.pre_next, 0, b_mhc_pre_next_, r * kPre, n * kPre);
    ctx_->copy_d2d(st.post, 0, b_mhc_post_, r * kPre, n * kPre);
    ctx_->copy_d2d(st.comb, 0, b_mhc_comb_, r * kComb, n * kComb);
  };
  auto finish = [&](const PrefillItem& it, int tl, int ts) {  // row 0 of b_h_ holds the last token
    if (dspark_ready()) {
      dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(), it.slot, tl, ts, b_cos_[0], 0);
    }
    if (it.out_logits && weights_.head().valid()) {
      ops_.mhc_pre_rmsnorm(*ctx_, b_final_x_, b_h_, b_mhc_pre_, weights_.final_norm(), 1, D, Config::RMS_EPS);
      htr_.dense_linear(*ctx_, b_logits_, 0, b_final_x_, 0, weights_.head(), b_htr_sx_, b_logits_, 1, /*out_bf16=*/false);
      ctx_->sync();
      std::memcpy(it.out_logits, b_logits_.host_ptr(), static_cast<size_t>(V) * sizeof(float));
    }
    auto& st = aux.pf_stash[static_cast<size_t>(it.slot)];
    st.len = 0;
    st.pos = -1;
  };

  std::vector<size_t> alone, shared[2];  // shared[0]: tails, shared[1]: whole prompts
  for (size_t g = 0; g < batch.size(); ++g) {
    const auto& it = batch[g];
    if (!it.last) continue;
    const int end = it.pos0 + it.len, tl = aux.pf_stash[static_cast<size_t>(it.slot)].len;
    if (tl < std::min(end, tail_cap)) throw std::runtime_error("prefill_step: prompt tail is incomplete");
    // Very long prompts pick their context with a faster search that only the one-prompt path has.
    const bool tail_ok = end > tl && end < 16384 && ops_.has_loom_sparse_attn() && !ced_swa_clamp_disabled();
    if ((batch.size() > 1 || tl < kMinSharedRows) && (whole[g] || tail_ok)) shared[whole[g] ? 1 : 0].push_back(g);
    else alone.push_back(g);
  }
  for (int w = 0; w < 2; ++w) {
    if (shared[w].size() == 1 && aux.pf_stash[static_cast<size_t>(batch[shared[w][0]].slot)].len >= kMinSharedRows) {
      alone.push_back(shared[w][0]);
      continue;
    }
    for (size_t i = 0; i < shared[w].size();) {
      std::vector<SharedSeq> part;
      const size_t first = i;
      int rows = 0;
      ctx_->sync();
      for (; i < shared[w].size(); ++i) {
        const auto& it = batch[shared[w][i]];
        const int tl = std::min(it.pos0 + it.len, tail_cap);
        if (rows + tl > max_t_) break;
        load(it, w == 1, rows);
        part.push_back({it.slot, rows, tl, it.pos0 + it.len - tl});
        rows += tl;
      }
      forward_shared(part, rows, 20, n_layers, /*tail=*/w == 0);
      for (const auto& q : part) {
        const size_t r = static_cast<size_t>(q.t_off + q.len - 1);
        auto& st = aux.pf_stash[static_cast<size_t>(q.slot)];
        ctx_->copy_d2d(b_h_, r * kRow, st.h, 0, kRow);
        ctx_->copy_d2d(b_mhc_pre_, r * kPre, st.pre, 0, kPre);
      }
      for (size_t j = 0; j < part.size(); ++j) {
        const auto& q = part[j];
        auto& st = aux.pf_stash[static_cast<size_t>(q.slot)];
        ctx_->copy_d2d(st.h, 0, b_h_, 0, kRow);
        ctx_->copy_d2d(st.pre, 0, b_mhc_pre_, 0, kPre);
        if (dspark_ready()) {
          constexpr size_t kMh = static_cast<size_t>(3 * D) * sizeof(uint16_t);
          auto& mh = dspark_->main_hiddens_buf_mut();
          ctx_->copy_d2d(aux.b_shared_mh, static_cast<size_t>(q.t_off) * kMh, mh, 0, std::min(static_cast<size_t>(q.len) * kMh, mh.size()));
        }
        finish(batch[shared[w][first + j]], q.len, q.pos0);
      }
    }
  }
  for (const size_t g : alone) {
    const auto& it = batch[g];
    const int end = it.pos0 + it.len, tl = aux.pf_stash[static_cast<size_t>(it.slot)].len, ts = end - tl;
    ctx_->sync();
    load(it, whole[g], 0);
    aux.prefill_cids_cr2_ready = false;
    aux.prefill_cids_cr1_ready = false;
    if (tl > 1 && end <= Config::INDEX_TOPK) {
      auto* cids = static_cast<int32_t*>(aux.b_prefill_cids_cr1.host_ptr());
      for (int t = 0; t < tl; ++t) {
        int32_t* row = cids + static_cast<size_t>(t) * end;
        for (int j = 0; j < end; ++j) row[j] = (j < ts + t + 1) ? j : -1;
      }
      aux.prefill_cids_cr1_ready = true;
    }
    forward_layer_range_slot(it.slot, 20, n_layers, tl, ts, false, {}, /*skip_l20_comp_write=*/!whole[g]);
    if (tl > 1) {
      ctx_->copy_d2d(b_h_, static_cast<size_t>(tl - 1) * kRow, b_h_, 0, kRow);
      ctx_->copy_d2d(b_mhc_pre_, static_cast<size_t>(tl - 1) * kPre, b_mhc_pre_, 0, kPre);
    }
    finish(it, tl, ts);
  }
  ctx_->sync();
  aux.prefill_cids_cr2_ready = false;
  aux.prefill_cids_cr1_ready = false;
  if (aux.b_cand_mask_full) aux.b_cand_mask_full.reset();
}

void Dsv41Engine::prefill_batch_slots(const int* slots, const int32_t* const* tokens, const int* lens, int B,
                                      float* out_logits_batch, std::atomic<bool>* const* cancelled_batch) {
  if (!get_aux(this).has_rope_tables()) {  // shared steps read the full RoPE tables, which large contexts do without
    for (int b = 0; b < B; ++b) {
      std::atomic<bool>* cancelled = cancelled_batch ? cancelled_batch[b] : nullptr;
      if (cancelled && cancelled->load(std::memory_order_relaxed)) continue;
      prefill_slot(slots[b], tokens[b], lens[b],
                   out_logits_batch ? out_logits_batch + static_cast<size_t>(b) * Config::VOCAB_SIZE : nullptr, cancelled);
    }
    return;
  }
  std::vector<int> pos(static_cast<size_t>(std::max(0, B)), 0);
  for (int b = 0; b < B; ++b) reset_slot(slots[b]);
  while (true) {
    std::vector<PrefillItem> step;
    int room = max_t_;
    for (int b = 0; b < B && room > 0; ++b) {
      int& p = pos[static_cast<size_t>(b)];
      const int rem = lens[b] - p;
      if (rem <= 0 || (cancelled_batch && cancelled_batch[b] && cancelled_batch[b]->load(std::memory_order_relaxed))) continue;
      const int len = prefill_slice(p, rem, room);
      if (len <= 0) continue;
      PrefillItem it;
      it.slot = slots[b];
      it.tokens = tokens[b] + p;
      it.pos0 = p;
      it.len = len;
      it.last = len == rem;
      it.lookahead = std::min(rem - len, max_t_);
      it.out_logits = out_logits_batch ? out_logits_batch + static_cast<size_t>(b) * Config::VOCAB_SIZE : nullptr;
      step.push_back(it);
      p += len;
      room -= len;
    }
    if (step.empty()) break;
    prefill_step(step.data(), static_cast<int>(step.size()));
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
  const bool full_rope = aux.has_rope_tables();
  const auto& batch_cos = full_rope ? aux.b_rope_cos_f32 : aux.b_batch_cos_f32;
  const auto& batch_sin = full_rope ? aux.b_rope_sin_f32 : aux.b_batch_sin_f32;
  if (use_batch_rope) {
    auto* pos_dst = static_cast<int32_t*>(aux.b_batch_pos.host_ptr());
    for (int b = 0; b < B; ++b) {
      pos_dst[b] = full_rope ? start_pos[static_cast<size_t>(b)] : b;
    }
    for (int ri = 0; ri < 2 && !full_rope; ++ri) {
      constexpr int kHalf = Config::ROPE_DIM / 2;
      const auto* freq = static_cast<const double*>(b_cos_[ri].host_ptr());
      auto* c = static_cast<float*>(aux.b_batch_cos_f32[ri].host_ptr());
      auto* sn = static_cast<float*>(aux.b_batch_sin_f32[ri].host_ptr());
      for (int i = 0; i < B * kHalf; ++i) {
        const double ang = static_cast<double>(start_pos[static_cast<size_t>(i / kHalf)]) * freq[i % kHalf];
        c[i] = static_cast<float>(std::cos(ang));
        sn[i] = static_cast<float>(std::sin(ang));
      }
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
        const int src = Config::kv_source_idx(l);
        Dsv41OpsHrx::RaggedSeq q{};
        q.slot = s;
        q.t_off = b;
        q.len = 1;
        q.start_pos = pos;
        q.n_comp_sel = n_comp_sel;
        q.win_off = static_cast<size_t>(s) * win_kv_slot_bytes();
        q.comp_off = cr > 0 ? static_cast<size_t>(s) * comp_kv_slot_bytes(src) : 0;
        q.cidx_off = static_cast<size_t>(use_cids ? s : max_seqs_) * Config::INDEX_TOPK * sizeof(int32_t);
        static_cast<Dsv41OpsHrx::RaggedSeq*>(aux.b_ragged_seqs.host_ptr())[static_cast<size_t>(l) * static_cast<size_t>(max_seqs_) + static_cast<size_t>(b)] = q;
      }
    }
  }
  auto batch_attention = [&](int l) {
    const int src = std::max(0, Config::kv_source_idx(l));
    const auto& win = win_kv_pool_[static_cast<size_t>(l)];
    const auto& comp = comp_kv_pool_[static_cast<size_t>(src)];
    const auto& sink = weights_.layer(l).attn_sink;
    if (ops_.has_attn_b2_ragged()) {
      ops_.sparse_attn_ragged(*ctx_, b_attn_o_, b_q_, win, comp, comp_idxs_pool_, sink, aux.b_ragged_seqs,
                              static_cast<size_t>(l) * static_cast<size_t>(max_seqs_) * sizeof(Dsv41OpsHrx::RaggedSeq),
                              B, B, WIN, /*win_is_ring=*/true, H, HD, attn_scale);
    } else {
      dispatch_sparse_attn_batch(*ctx_, aux.mod_rht_rope, b_attn_o_, b_q_, win, comp, comp_idxs_pool_, sink,
                                 aux.b_batch_attn_meta, static_cast<size_t>(l) * meta_layer_bytes, B, H, HD, WIN,
                                 Config::compress_ratio(l) > 0 ? comp_kv_cap(src) : 0, Config::INDEX_TOPK, attn_scale);
    }
  };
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
  bool db_attn_pre_fused = false;
  auto emit_pre_layer = [&](int l) {
    const auto& lw = weights_.layer(l);
    const bool attn_mhc_ready = use_fused_mhc && (l > 0) && (Config::engram_idx(l) < 0);
    const bool skip_db_pre = attn_mhc_ready && db_attn_pre_fused;
    db_attn_pre_fused = false;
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
    if (!skip_db_pre) {
      const auto& prev_pre_db = (l == 0) ? b_mhc_id_pre_ : b_mhc_pre_;
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, prev_pre_db, lw.attn_norm, B, D, Config::RMS_EPS);
    }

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
                                b_q_, batch_cos[rope_idx],
                                batch_sin[rope_idx], aux.b_batch_pos,
                                B, H, HD, Config::ROPE_DIM, /*inverse=*/0);
      dispatch_rope_batch_table(*ctx_, aux.mod_rht_rope,
                                b_kv_, batch_cos[rope_idx],
                                batch_sin[rope_idx], aux.b_batch_pos,
                                B, 1, HD, Config::ROPE_DIM, /*inverse=*/0);
      if (use_batch_attn) {
        const size_t meta_off = static_cast<size_t>(l) * meta_layer_bytes;
        dispatch_win_kv_scatter_batch(*ctx_, aux.mod_rht_rope,
                                      b_kv_, win_kv_pool_[static_cast<size_t>(l)],
                                      aux.b_batch_attn_meta, meta_off,
                                      B, HD, WIN);
        if (cr == 0) {
          batch_attention(l);
        }
      }
    }
  };

  auto emit_post_layer = [&](int l, bool graph_capture) {
    const auto& lw = weights_.layer(l);
    if (use_batch_rope) {
      const int cr = Config::compress_ratio(l);
      if (use_batch_attn && cr > 0) {
        batch_attention(l);
      }
      const int rope_idx = (cr == 0) ? 0 : 1;
      dispatch_rope_batch_table(*ctx_, aux.mod_rht_rope,
                                b_attn_o_, batch_cos[rope_idx],
                                batch_sin[rope_idx], aux.b_batch_pos,
                                B, H, HD, Config::ROPE_DIM, /*inverse=*/1);
    }
    dispatch_woa8(htr_, *ctx_, b_oa_, b_attn_o_, lw, b_htr_sx_, b_logits_, B);
    htr_.dense_linear(*ctx_, b_sub_, 0, b_oa_, 0, lw.wo_b, b_htr_sx_, b_logits_, B, true);
    bool db_fused_ffn = false;
    if (use_fused_mhc) {
      db_fused_ffn = ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                             b_mhc_pmix_, b_mhc_pss_,
                             b_sub_, b_h_, b_mhc_post_, b_mhc_comb_,
                             lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                             B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                             /*sub_is_f32=*/false, &b_mhc_pre_next_, &b_x_, &lw.ffn_norm);
    } else {
      ops_.mhc_post(*ctx_, b_h_, b_sub_, b_h_, b_mhc_post_, b_mhc_comb_, B, D);
      ops_.mhc_mixes_part(*ctx_, b_mhc_pmix_, b_mhc_pss_, b_h_, lw.hc_ffn_fn, B, D);
      ops_.mhc_sinkhorn_finish(*ctx_, b_mhc_pre_, b_mhc_post_, b_mhc_comb_,
                               b_mhc_pmix_, b_mhc_pss_, lw.hc_ffn_scale, lw.hc_ffn_base,
                               B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS);
    }
    if (!db_fused_ffn) {
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, b_h_, b_mhc_pre_next_, lw.ffn_norm, B, D, Config::RMS_EPS);
    }

    ops_.bf16_linear(*ctx_, b_rlogits_, 0, b_x_, 0, lw.gate_w, 0, B, E, D, false);
    ops_.router_topk(*ctx_, b_topk_idx_, b_topk_w_, nullptr, b_rlogits_, lw.gate_bias,
                     B, E, K, 0, /*route_scale=*/1.0f);

    static const bool no_msu_f16_b = env_flag_enabled("DSV41_NO_MULTI_SU_F16");
    const bool use_moe_wmma_b = use_batch_moe_wmma || (!graph_capture && B > (htr_.has_moe_dedup() ? 48 : 8));
    const size_t x_f16_str_b = static_cast<size_t>(B) * static_cast<size_t>(D) * 2u;
    const bool use_msu3_f16_b = !use_moe_wmma_b && !no_msu_f16_b && htr_.has_multi_su_f16() &&
                                D == 5120 && lw.moe.w13.shared_layer_su && 
                                B <= 32 && b_htr_sx_.size() >= 2u * x_f16_str_b && b_moe_xrot_.size() >= x_f16_str_b;
    if (moe_streaming_ && B <= 48) {
      prefetch_streaming_moe_after_router(l, B, /*is_prefill_chunk=*/false);
    }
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

    if (moe_streaming_) {
      dispatch_streaming_moe(l, B, /*skip_rht_x=*/use_msu3_f16_b, /*is_prefill_chunk=*/false,
                             /*overwrite_y=*/false, /*use_prefill_groups=*/(B > 48));
    } else if (use_moe_wmma_b) {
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
    db_attn_pre_fused = false;
    if (fuse_next_attn) {
      const auto& nlw = weights_.layer(l + 1);
      db_attn_pre_fused = ops_.mhc_post_mixes_nt(*ctx_, b_h_, b_mhc_pre_next_, b_mhc_post_, b_mhc_comb_,
                             b_mhc_pmix_, b_mhc_pss_,
                             b_ffn_acc_, b_h_, b_mhc_post_, b_mhc_comb_,
                             nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
                             B, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
                             /*sub_is_f32=*/true, &b_mhc_pre_, &b_x_, &nlw.attn_norm);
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
    if (moe_streaming_ && l == n_layers - 1) finish_streaming_step(true, B);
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

void Dsv41Engine::dspark_draft_batch(DSparkDraftJob* jobs, int n, htr::SparseProbs& probs,
                                     htr::SamplerScratch& scratch) {
  if (!dspark_ready() || n <= 0) return;
  for (int b = 0; b < n; ++b) {
    if (jobs[b].slot < 0 || jobs[b].slot >= max_seqs_ || jobs[b].K < 1 || jobs[b].K > Config::DSPARK_BLOCK_SIZE) {
      throw std::runtime_error("Dsv41Engine::dspark_draft_batch: bad slot or draft count");
    }
    jobs[b].main_pos = slot_pos(jobs[b].slot) - 1;
  }
  dspark_->draft_batch(*ctx_, ops_, htr_, weights_, jobs, n, b_cos_[0], &probs, &scratch);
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
    // Each verify_slot() leaves its draft-model inputs in rows [0, len). When seeding is deferred, move them to
    // the sequence's own rows. Going backwards keeps the next call from overwriting rows already moved.
    constexpr size_t kMhRow = static_cast<size_t>(3 * Config::HIDDEN_SIZE) * sizeof(uint16_t);
    const bool keep_mh = defer_dspark_seed && dspark_ready() &&
                         static_cast<size_t>(total_T) * kMhRow <= dspark_->main_hiddens_buf_mut().size();
    for (int b = B - 1; b >= 0; --b) {
      const int roff = row_off[static_cast<size_t>(b)];
      float* dst = out_logits ? (out_logits + static_cast<size_t>(roff) * V) : nullptr;
      verify_slot(slots[b], toks[b], lens[b], dst, defer_dspark_seed);
      if (keep_mh && roff > 0) {
        ctx_->sync();
        auto* mh = static_cast<uint8_t*>(dspark_->main_hiddens_buf_mut().host_ptr());
        std::memmove(mh + static_cast<size_t>(roff) * kMhRow, mh, static_cast<size_t>(lens[b]) * kMhRow);
        get_aux(this).verify_batch_row_off[static_cast<size_t>(slots[b])] = roff;
      }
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

  // One attention launch per layer for all sequences. Each gets its own part of b_win_hist: up to 127 earlier rows,
  // then its new ones.
  std::vector<int> hist_row(static_cast<size_t>(B)), hist_len(static_cast<size_t>(B));
  int hist_rows = 0, n_picked[2] = {0, 0};
  bool ragged_attn = ops_.has_attn_b2_ragged() && B > 1;
  for (int b = 0; b < B; ++b) {
    const int sp = start_pos[static_cast<size_t>(b)];
    hist_row[static_cast<size_t>(b)] = hist_rows;
    hist_len[static_cast<size_t>(b)] = std::min(sp, WIN - 1);
    hist_rows += hist_len[static_cast<size_t>(b)] + lens[b];
    ragged_attn &= sp > 0;
    for (const int cr : {1, 2}) n_picked[cr - 1] += (sp + lens[b]) / cr > Config::INDEX_TOPK;
  }
  ragged_attn &= hist_rows <= WIN + max_t_;
  if (ragged_attn) {
    auto* q = static_cast<Dsv41OpsHrx::RaggedSeq*>(aux.b_ragged_seqs.host_ptr());
    for (int l = 0; l < n_layers; ++l) {
      const int cr = Config::compress_ratio(l), src = Config::kv_source_idx(l);
      for (int b = 0; b < B; ++b) {
        const size_t i = static_cast<size_t>(b);
        const int sp = start_pos[i], base = sp - hist_len[i];
        Dsv41OpsHrx::RaggedSeq r{};
        r.slot = slots[b];
        r.t_off = row_off[i];
        r.len = lens[b];
        r.start_pos = sp;
        r.win_off = (static_cast<uint64_t>(hist_row[i]) - static_cast<uint64_t>(base)) * HD * sizeof(uint16_t);  // may wrap
        if (cr > 0) {
          r.n_comp_sel = std::min((sp + lens[b]) / cr, Config::INDEX_TOPK);
          r.comp_off = static_cast<size_t>(slots[b]) * comp_kv_slot_bytes(src);
          r.cidx_off = static_cast<size_t>(row_off[i]) * Config::INDEX_TOPK * sizeof(int32_t);
        }
        q[static_cast<size_t>(l) * static_cast<size_t>(max_seqs_) + i] = r;
      }
    }
  }

  const bool use_fused_mhc = fused_mhc_enabled(ops_);
  const bool dsp_on = dspark_ready();
  static const bool no_msu_f16 = env_flag_enabled("DSV41_NO_MULTI_SU_F16");
  const size_t x_f16_stride = static_cast<size_t>(total_T) * static_cast<size_t>(D) * 2u;

  const bool stream_vg_ok = moe_streaming_ && !env_flag_enabled("DSV41_NO_STREAMING_GRAPH");
  const bool use_vg = ((opts_.use_graph || stream_vg_ok) && total_T >= 2 && total_T <= kMaxVerifyGraphT &&
                       (htr_.has_moe_dedup() || stream_vg_ok) && !LayerProf::get().enabled);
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
      auto& gs = aux.verify_graphs[static_cast<size_t>(total_T)];
      if (l == 0) aux.pending_tail_la_layer = -1;
      if (!moe_streaming_ || l == 0 || !gs.stream_fused_next_pre[static_cast<size_t>(l - 1)]) {
        gs.pre_g[static_cast<size_t>(l)].launch(ctx_->stream());
      }
      if (moe_streaming_ && aux.pending_tail_la_layer >= 0) {
        drain_tail_router_lookahead(*ctx_, expert_cache_, aux);
      }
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
      if (ragged_attn) {
        const size_t i = static_cast<size_t>(b);
        constexpr size_t kKvRow = static_cast<size_t>(HD) * sizeof(uint16_t);
        const auto hist = aux.b_win_hist.alias_slice(static_cast<size_t>(hist_row[i]) * kKvRow, static_cast<size_t>(hist_len[i] + Tb) * kKvRow);
        ops_.copy_window_hist(*ctx_, hist, win_kv_pool_[static_cast<size_t>(l)], win_slot_off, kv_sl, 0, hist_len[i], Tb, HD, sp - hist_len[i], WIN);
        ops_.write_window_kv(*ctx_, win_kv_pool_[static_cast<size_t>(l)], kv_sl, Tb, HD, sp, WIN, win_slot_off);
      } else if (Tb == 1) {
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
            // Later layers reuse these picks, so each sequence needs its own rows.
            cidx_off = static_cast<size_t>(off) * Config::INDEX_TOPK * sizeof(int32_t);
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
                                         cidx_off + static_cast<size_t>(t0) * static_cast<size_t>(n_comp_sel) * sizeof(int32_t));
              }
            }
          }
        }
      }

      if (ragged_attn) continue;
      dispatch_sparse_attn(ops_, *ctx_, o_sl, q_sl,
                           *attn_win_buf, WIN, attn_win_is_ring, attn_win_base_pos,
                           comp_kv_ptr, comp_idx_ptr, n_comp_sel,
                           lw.attn_sink, Tb, H, HD, sp, attn_scale,
                           attn_win_off, comp_slot_off, cidx_off, false);
      ops_.rope_inplace(*ctx_, o_sl, 0, b_cos_[rope_idx], Tb, H, HD, Config::ROPE_DIM, sp, 1, true);
    }
    if (ragged_attn) {
      // Sequences short enough to read all their history have their picks elsewhere; bring them to the shared buffer.
      if (cr > 0 && n_picked[cr - 1] > 0 && Config::compress_ratio(l - 1) != cr) {
        for (int b = 0; b < B; ++b) {
          const size_t i = static_cast<size_t>(b), off = static_cast<size_t>(row_off[i]) * Config::INDEX_TOPK * sizeof(int32_t);
          if ((start_pos[i] + lens[b]) / cr > Config::INDEX_TOPK) continue;
          ctx_->copy_d2d(cr == 2 ? aux.b_prefill_cids_cr2 : aux.b_prefill_cids_cr1, off, b_comp_idxs_, off,
                         static_cast<size_t>(lens[b]) * Config::INDEX_TOPK * sizeof(int32_t));
        }
      }
      const auto& picks = cr == 0 || n_picked[cr - 1] > 0 ? b_comp_idxs_ : cr == 2 ? aux.b_prefill_cids_cr2 : aux.b_prefill_cids_cr1;
      ops_.sparse_attn_ragged(*ctx_, b_attn_o_, b_q_, aux.b_win_hist, comp_kv_pool_[static_cast<size_t>(std::max(0, Config::kv_source_idx(l)))],
                              picks, lw.attn_sink, aux.b_ragged_seqs,
                              static_cast<size_t>(l) * static_cast<size_t>(max_seqs_) * sizeof(Dsv41OpsHrx::RaggedSeq),
                              total_T, B, WIN, /*win_is_ring=*/false, H, HD, attn_scale);
      for (int b = 0; b < B; ++b) {
        const size_t off = static_cast<size_t>(row_off[static_cast<size_t>(b)]) * H * HD * sizeof(uint16_t);
        ops_.rope_inplace(*ctx_, b_attn_o_, off, b_cos_[rope_idx], lens[b], H, HD, Config::ROPE_DIM, start_pos[static_cast<size_t>(b)], 1, true);
      }
    }

    if (vg_ready) {
      auto& gs = aux.verify_graphs[static_cast<size_t>(total_T)];
      if (moe_streaming_) {
        static const bool use_route_ev_vb = !env_flag_enabled("DSV41_NO_ROUTE_EVENT");
        gs.stream_route_g[static_cast<size_t>(l)].launch(ctx_->stream());
        if (use_route_ev_vb) {
          if (!aux.stream_route_ev) aux.stream_route_ev = ctx_->create_event(/*timed=*/false);
          ctx_->record_event(aux.stream_route_ev);
          gs.stream_sh_g[static_cast<size_t>(l)].launch(ctx_->stream());
          ctx_->flush();
          prefetch_streaming_moe_after_router(l, total_T, /*is_prefill_chunk=*/false, aux.stream_route_ev);
        } else {
          prefetch_streaming_moe_after_router(l, total_T, /*is_prefill_chunk=*/false);
          gs.stream_sh_g[static_cast<size_t>(l)].launch(ctx_->stream());
        }
        dispatch_streaming_moe(l, total_T, /*skip_rht_x=*/(gs.stream_use_msu3_f16[static_cast<size_t>(l)] != 0),
                               /*is_prefill_chunk=*/false, /*overwrite_y=*/false,
                               /*use_prefill_groups=*/false, /*skip_combine=*/!env_flag_enabled("DSV41_NO_GRAPH_K3P_COMBINE"));
        (gs.stream_fused_next_pre[static_cast<size_t>(l)] ? gs.stream_tail_pre_g[static_cast<size_t>(l)] : gs.stream_tail_g[static_cast<size_t>(l)]).launch(ctx_->stream());
        if (aux.la_probe_mode >= 1 && aux.la_depth > 0 && l + 1 < Config::NUM_LAYERS) {
          if (!aux.stream_tail_la_ev) aux.stream_tail_la_ev = ctx_->create_event(/*timed=*/false);
          ctx_->record_event(aux.stream_tail_la_ev);
          aux.pending_tail_la_layer = l;
          aux.pending_tail_la_T = total_T;
        }
      } else {
        gs.post_g[static_cast<size_t>(l)].launch(ctx_->stream());
      }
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
      if (moe_streaming_ && total_T <= 48) {
        prefetch_streaming_moe_after_router(l, total_T, /*is_prefill_chunk=*/false);
      }
      if (use_msu3_f16) {
        htr_.rht128_multi_su_3_f16(*ctx_, b_x_, 0,
                                   lw.sh_w1.su, b_htr_sx_, 0,
                                   lw.sh_w3.su, b_htr_sx_, x_f16_stride,
                                   lw.moe.w13.su, b_moe_xrot_, 0, total_T, D);
        htr_.dense_linear_prequant_f16(*ctx_, b_sh_gate_, 0, b_htr_sx_, 0, lw.sh_w1, total_T, false);
        htr_.dense_linear_prequant_f16(*ctx_, b_sh_up_, 0, b_htr_sx_, x_f16_stride, lw.sh_w3, total_T, false);
        static const bool no_swiglu_rht_vb = env_flag_enabled("DSV41_NO_SWIGLU_RHT");
        if (!no_swiglu_rht_vb && htr_.has_swiglu_rht128_f16() && total_T < 128 &&
            lw.sh_w2.is_soa && (lw.sh_w2.k4 == 20 || lw.sh_w2.k4 == 16)) {
          htr_.swiglu_rht128_f16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, lw.sh_w2.su, total_T, INTER, Config::SWIGLU_LIMIT);
          htr_.dense_linear_prequant_f16(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, total_T, false);
        } else {
          ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, total_T, INTER, Config::SWIGLU_LIMIT);
          htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, total_T, false);
        }
      } else {
        htr_.dense_linear(*ctx_, b_sh_gate_, 0, b_x_, 0, lw.sh_w1, b_htr_sx_, b_logits_, total_T, false);
        htr_.dense_linear(*ctx_, b_sh_up_, 0, b_x_, 0, lw.sh_w3, b_htr_sx_, b_logits_, total_T, false);
        ops_.swiglu_bf16(*ctx_, b_sh_mid_, b_sh_gate_, b_sh_up_, nullptr, total_T, INTER, Config::SWIGLU_LIMIT);
        htr_.dense_linear(*ctx_, b_ffn_acc_, 0, b_sh_mid_, 0, lw.sh_w2, b_htr_sx_, b_logits_, total_T, false);
      }

      if (moe_streaming_) {
        dispatch_streaming_moe(l, total_T, /*skip_rht_x=*/use_msu3_f16, /*is_prefill_chunk=*/false,
                               /*overwrite_y=*/false, /*use_prefill_groups=*/(total_T > 48));
      } else {
        htr_.moe_routed_decode(*ctx_, b_ffn_acc_, b_x_, lw.moe, b_topk_idx_, b_topk_w_,
                               b_moe_xrot_, b_moe_mid_, b_moe_h_, b_moe_out_,
                               total_T, K, Config::SWIGLU_LIMIT, Config::ROUTED_SCALING_FACTOR,
                               /*skip_rht_x=*/use_msu3_f16);
      }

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
  if (moe_streaming_) finish_streaming_step(true, total_T);
  else ctx_->sync();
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
        const int have = cached_entries(slot, pos0, tc, 1), first = pos0 + have, fresh = tc - have;
        const size_t lat_off = static_cast<size_t>(have) * HD * sizeof(uint16_t);
        if (fresh > 0) {
          ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src20)],
                             comp_slot_off20 + static_cast<size_t>(first) * Config::COMP_KV_SLOT_BYTES,
                             b_comp_lat_, lat_off, b_cos_[1], fresh, HD, first, 1);
        }
        if (lw20.has_indexer_kv && fresh > 0) {
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, lat_off, lw20.idx_wk, 0,
                           fresh, Config::INDEX_HEAD_DIM, HD, true);
          ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src20)],
                                        idx_k_slot_off20 + static_cast<size_t>(first) * Config::IDX_K_SLOT_BYTES,
                                        b_idx_k_tmp_, 0, lw20.idx_k_norm, b_cos_[1],
                                        fresh, first, 1, Config::RMS_EPS);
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
    const std::vector<PreparedVisionPatches>& patches,
    std::atomic<bool>* cancelled) {
  if (!vision_ || !vision_->ready()) {
    throw std::runtime_error("Dsv41Engine: vision tower not initialized");
  }
  return vision_->encode_patches_batch(ops_, patches, cancelled);
}

void Dsv41Engine::prefill_slot_vl(int slot,
                                  const int32_t* tokens,
                                  const int8_t* token_types,
                                  const std::vector<EncodedVisionImage>& images,
                                  int total_len,
                                  float* out_logits,
                                  std::atomic<bool>* cancelled) {
  std::vector<const EncodedVisionImage*> ptrs;
  ptrs.reserve(images.size());
  for (const auto& img : images) ptrs.push_back(&img);
  prefill_slot_vl_from_prefix(slot, tokens, token_types, ptrs, total_len,
                              /*prefix_len=*/0, /*has_full_win40=*/false,
                              out_logits, cancelled, -1, nullptr, nullptr);
}

void Dsv41Engine::prefill_slot_vl_from_prefix(int slot,
                                              const int32_t* tokens,
                                              const int8_t* token_types,
                                              const std::vector<const EncodedVisionImage*>& images,
                                              int total_len,
                                              int prefix_len,
                                              bool has_full_win40,
                                              float* out_logits,
                                              std::atomic<bool>* cancelled,
                                              int enc_checkpoint_pos,
                                              WinKvSnapshot* out_enc_win20,
                                              WinKvSnapshot* out_end_win) {
  if (slot < 0 || slot >= max_seqs_) {
    throw std::runtime_error("Dsv41Engine::prefill_slot_vl: slot out of range");
  }
  if (!tokens || !token_types || total_len <= 0) return;
  if (total_len > opts_.max_seq_len) {
    throw std::runtime_error("Dsv41Engine::prefill_slot_vl: sequence exceeds max_seq_len");
  }

  // Build exact per-position BF16[5120] override pointers matching inference/model.py merge_image_embeddings().
  // Cached images wholly within [0, prefix_len) may pass nullptr in `images[img_idx]`.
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
        const EncodedVisionImage* img = images[img_idx];
        if (img != nullptr) {
          const auto& emb = img->embeddings;
          const size_t n_rows = emb.size() / static_cast<size_t>(Config::HIDDEN_SIZE);
          if (img_row < n_rows) {
            row_ptrs[static_cast<size_t>(pos)] =
                emb.data() + img_row * static_cast<size_t>(Config::HIDDEN_SIZE);
            ++img_row;
          }
        } else if (pos >= prefix_len) {
          throw std::runtime_error("Dsv41Engine::prefill_slot_vl_from_prefix: missing uncached image embedding");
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

  prefill_slot_from_prefix(slot, tokens, total_len, prefix_len, has_full_win40,
                           out_logits, cancelled, enc_checkpoint_pos,
                           out_enc_win20, out_end_win);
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
    (void)aux.mod_tree_attn.get_export("k_tree_attn_merge");
    (void)aux.mod_tree_attn.get_export("k_tree_comp_pack_nvfp4");
    auto alloc_t = [&](size_t bytes) { return ctx_->alloc_buffer(std::max<size_t>(64, bytes), true, true); };
    aux.b_tree_part_o = ctx_->alloc_buffer(static_cast<size_t>(16 * kTreeAttnParts) * H * HD * sizeof(float), false, false);
    aux.b_tree_part_ml = ctx_->alloc_buffer(static_cast<size_t>(16 * kTreeAttnParts) * H * 2 * sizeof(float), false, false);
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

    if (!moe_streaming_ || l == 0 || !gs.stream_fused_next_pre[static_cast<size_t>(l - 1)]) {
      gs.pre_g[static_cast<size_t>(l)].launch(ctx_->stream());
    }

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

    if (l == 0) aux.pending_tail_la_layer = -1;
    if (moe_streaming_ && aux.pending_tail_la_layer >= 0) {
      drain_tail_router_lookahead(*ctx_, expert_cache_, aux);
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

    // Tree attention over all 64 heads, with the forward RoPE of Q built in
    {
      const htr::HrxBuffer& comp_mask_buf =
          (cr == 0) ? aux.b_tree_zero_mask : ((cr == 2) ? aux.b_tree_comp_mask_cr2 : aux.b_tree_comp_mask_cr1);
      static const int max_parts = []() {
        const char* v = std::getenv("DSV41_TREE_ATTN_PARTS");
        return v && *v ? std::clamp(std::atoi(v), 1, kTreeAttnParts) : 4;
      }();
      const int pairs = (hist_len + n_pref_comp + 2 * T + 31) / 32;
      const int parts = std::clamp(pairs / 2, 1, max_parts);
      hrx_buffer_ref_t refs[14] = {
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
          aux.b_tree_part_o.ref(),
          aux.b_tree_part_ml.ref(),
      };
      struct __attribute__((packed)) AC {
        int32_t T, parts, hist_len, n_prefix_comp, start_pos;
        float scale;
      } ac{T, parts, hist_len, n_pref_comp, rope_sp, attn_scale};
      ctx_->dispatch(aux.mod_tree_attn, "k_sparse_attn_mqa_wmma_tree",
                     static_cast<uint32_t>(parts), static_cast<uint32_t>(T), 1u,
                     refs, 14, &ac, sizeof(ac), 512u, 1u, 1u);
      if (parts > 1) {
        hrx_buffer_ref_t mrefs[4] = {b_attn_o_.ref(), aux.b_tree_part_o.ref(), aux.b_tree_part_ml.ref(), lw.attn_sink.ref()};
        const int32_t mc = parts;
        ctx_->dispatch(aux.mod_tree_attn, "k_tree_attn_merge", static_cast<uint32_t>(H), static_cast<uint32_t>(T), 1u,
                       mrefs, 4, &mc, sizeof(mc), 128u, 1u, 1u);
      }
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

    if (moe_streaming_) {
      static const bool use_route_ev = !env_flag_enabled("DSV41_NO_ROUTE_EVENT");
      gs.stream_route_g[static_cast<size_t>(l)].launch(ctx_->stream());
      if (use_route_ev) {
        if (!aux.stream_route_ev) aux.stream_route_ev = ctx_->create_event(/*timed=*/false);
        ctx_->record_event(aux.stream_route_ev);
        gs.stream_sh_g[static_cast<size_t>(l)].launch(ctx_->stream());
        ctx_->flush();
        prefetch_streaming_moe_after_router(l, T, /*is_prefill_chunk=*/false, aux.stream_route_ev);
      } else {
        prefetch_streaming_moe_after_router(l, T, /*is_prefill_chunk=*/false);
        gs.stream_sh_g[static_cast<size_t>(l)].launch(ctx_->stream());
      }
      dispatch_streaming_moe(l, T, /*skip_rht_x=*/(gs.stream_use_msu3_f16[static_cast<size_t>(l)] != 0),
                             /*is_prefill_chunk=*/false, /*overwrite_y=*/false,
                             /*use_prefill_groups=*/false, /*skip_combine=*/!env_flag_enabled("DSV41_NO_GRAPH_K3P_COMBINE"));
      (gs.stream_fused_next_pre[static_cast<size_t>(l)] ? gs.stream_tail_pre_g[static_cast<size_t>(l)] : gs.stream_tail_g[static_cast<size_t>(l)]).launch(ctx_->stream());
      if (aux.la_probe_mode >= 1 && aux.la_depth > 0 && l + 1 < Config::NUM_LAYERS) {
        if (!aux.stream_tail_la_ev) aux.stream_tail_la_ev = ctx_->create_event(/*timed=*/false);
        ctx_->record_event(aux.stream_tail_la_ev);
        aux.pending_tail_la_layer = l;
        aux.pending_tail_la_T = T;
      }
    } else {
      gs.post_g[static_cast<size_t>(l)].launch(ctx_->stream());
    }
  };

  if (n_layers > 0) run_layer_tree(0);
  if (engram_.ready() && n_layers > 1 && weights_.layer(1).has_engram) {
    if (moe_streaming_ && aux.pending_tail_la_layer >= 0) drain_tail_router_lookahead(*ctx_, expert_cache_, aux);
    ctx_->flush();
    const auto& rows0 = engram_.wait_and_get(0);
    if (!engram_.last_used_direct(0)) {
      std::memcpy(b_eng_in_.host_ptr(), rows0.data(), rows0.size() * sizeof(uint16_t));
    }
  }
  for (int l = 1; l < std::min(14, n_layers); ++l) run_layer_tree(l);
  if (engram_.ready() && n_layers > 14 && weights_.layer(14).has_engram) {
    if (moe_streaming_ && aux.pending_tail_la_layer >= 0) drain_tail_router_lookahead(*ctx_, expert_cache_, aux);
    ctx_->flush();
    const auto& rows1 = engram_.wait_and_get(1);
    if (!engram_.last_used_direct(1)) {
      std::memcpy(aux.b_eng_in_l14.host_ptr(), rows1.data(), rows1.size() * sizeof(uint16_t));
    }
  }
  for (int l = 14; l < n_layers; ++l) run_layer_tree(l);

  if (moe_streaming_) finish_streaming_step(true, T);
  ctx_->sync();
  if (out_logits_t) {
    std::memcpy(out_logits_t, b_logits_.host_ptr(),
                static_cast<size_t>(T) * Config::VOCAB_SIZE * sizeof(float));
  }
}

void Dsv41Engine::commit_tree_path(int slot, const int32_t* tokens, const int32_t* path_nodes, int L,
                                   int* out_win_pos, WinKvSnapshot* out_win40) {
  if (slot < 0 || slot >= max_seqs_ || L < 1 || L > 16) {
    throw std::runtime_error("Dsv41Engine::commit_tree_path: invalid slot or L");
  }
  constexpr int HD = Config::HEAD_DIM;
  constexpr int WIN = Config::SLIDING_WINDOW;
  constexpr int kBlock = static_cast<int>(kPrefixBlockSize);
  auto& st = slots_[static_cast<size_t>(slot)];
  auto& aux = get_aux(this);
  const int start_pos = aux.tree_last_start_pos;
  const int n_layers = weights_.loaded_layers();
  const size_t wbytes = win_kv_slot_bytes();
  const size_t win_slot_off = static_cast<size_t>(slot) * wbytes;
  const size_t row_bytes_bf16 = static_cast<size_t>(HD) * sizeof(uint16_t);
  const size_t stash_layer_bytes = 16u * row_bytes_bf16;

  // Wave 22A: Detect crossing a 128-token prefix-cache block boundary during multi-token
  // speculative tree commit so we capture an exact full-40L + DSpark WinKvSnapshot right
  // at `next_b` before overwriting post-boundary sliding-window slots.
  const int next_b = ((start_pos / kBlock) + 1) * kBlock;
  const bool hit_boundary = (out_win40 != nullptr && out_win_pos != nullptr &&
                             start_pos < next_b && start_pos + L >= next_b);
  const int k_cut = hit_boundary ? (next_b - start_pos) : L;
  if (out_win_pos) *out_win_pos = 0;

  const auto* stash_base = static_cast<const uint8_t*>(aux.b_tree_win_stash.host_ptr());
  for (int l = 0; l < n_layers; ++l) {
    const uint8_t* lsrc = stash_base + static_cast<size_t>(l) * stash_layer_bytes;
    uint8_t* ldst = static_cast<uint8_t*>(win_kv_pool_[static_cast<size_t>(l)].host_ptr()) + win_slot_off;
    for (int k = 0; k < k_cut; ++k) {
      const int u = path_nodes[k];
      const int rslot = (start_pos + k) & (WIN - 1);
      std::memcpy(ldst + static_cast<size_t>(rslot) * row_bytes_bf16,
                  lsrc + static_cast<size_t>(u) * row_bytes_bf16,
                  row_bytes_bf16);
    }
  }
  if (hit_boundary) {
    out_win40->num_layers = n_layers;
    out_win40->data.resize(static_cast<size_t>(n_layers) * wbytes);
    for (int l = 0; l < n_layers; ++l) {
      std::memcpy(out_win40->data.data() + static_cast<size_t>(l) * wbytes,
                  static_cast<const uint8_t*>(win_kv_pool_[static_cast<size_t>(l)].host_ptr()) + win_slot_off,
                  wbytes);
    }
    out_win40->dspark_layers = 0;
    out_win40->dspark_data.clear();
    *out_win_pos = next_b;
    if (k_cut < L) {
      for (int l = 0; l < n_layers; ++l) {
        const uint8_t* lsrc = stash_base + static_cast<size_t>(l) * stash_layer_bytes;
        uint8_t* ldst = static_cast<uint8_t*>(win_kv_pool_[static_cast<size_t>(l)].host_ptr()) + win_slot_off;
        for (int k = k_cut; k < L; ++k) {
          const int u = path_nodes[k];
          const int rslot = (start_pos + k) & (WIN - 1);
          std::memcpy(ldst + static_cast<size_t>(rslot) * row_bytes_bf16,
                      lsrc + static_cast<size_t>(u) * row_bytes_bf16,
                      row_bytes_bf16);
        }
      }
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
    if (hit_boundary && n_layers >= Config::NUM_LAYERS) {
      dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(), slot, k_cut, start_pos, b_cos_[0], 0);
      ctx_->sync();
      if (dspark_->slot_pos(slot) == next_b) {
        dspark_->capture_win_kv(slot, out_win40->dspark_layers, out_win40->dspark_data);
      }
      if (k_cut < L) {
        dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(), slot, L - k_cut, next_b, b_cos_[0], k_cut);
      }
    } else {
      dspark_->seed_slot_kv(*ctx_, ops_, htr_, weights_.dspark(), slot, L, start_pos, b_cos_[0], 0);
    }
  }

  std::vector<int32_t> win_toks(static_cast<size_t>(L));
  for (int k = 0; k < L; ++k) win_toks[static_cast<size_t>(k)] = tokens[path_nodes[k]];
  push_slot_engram_hist(slot, win_toks.data(), L);
  st.cur_pos = start_pos + L;
}


void Dsv41Engine::finish_streaming_step(bool is_decode_step, int n_toks) {
  if (!moe_streaming_) return;
  if (!streaming_pinned_cur_.empty()) {
    ctx_->sync();
    expert_cache_.unpin_slots(streaming_pinned_cur_);
    streaming_pinned_cur_.clear();
  }
  streaming_prefetched_layer_ = -1;
  streaming_prefetched_all_hit_ = false;
  if (!streaming_pinned_prev_.empty()) {
    ctx_->sync();
    expert_cache_.unpin_slots(streaming_pinned_prev_);
    streaming_pinned_prev_.clear();
  }
  if (is_decode_step && n_toks > 0) {
    const float mpt = static_cast<float>(step_moe_misses_) / static_cast<float>(n_toks);
    ema_moe_misses_per_tok_ = 0.80f * ema_moe_misses_per_tok_ + 0.20f * mpt;
    expert_cache_.step_decay(n_toks, step_moe_misses_);
  }
  step_moe_misses_ = 0;
}

void Dsv41Engine::prefetch_streaming_moe_after_router(int l, int T, bool is_prefill_chunk,
                                                      hrx_event_t route_ev) {
  static const bool no_early = env_flag_enabled("DSV41_NO_EARLY_ROUTER_PREFETCH");
  if (no_early || !moe_streaming_ || T <= 0 || T > 48) return;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;

  const bool tl_on = expert_cache_.timeline_enabled();
  const uint64_t t_ev0 = tl_on ? MissTimelineAgg::now_ns() : 0ULL;
  if (route_ev) {
    static const uint32_t wait_flags = []() -> uint32_t {
      const char* e = std::getenv("DSV41_EVENT_WAIT_MODE");
      int m = (e && *e) ? std::atoi(e) : 1; // 0=NONE, 1=YIELD (bounded spin), 2=ACTIVE
      if (m == 2) return HRX_WAIT_FLAG_ACTIVE;
      if (m == 1) return HRX_WAIT_FLAG_YIELD;
      return HRX_WAIT_FLAG_NONE;
    }();
    ctx_->sync_event(route_ev, wait_flags);
  } else {
    ctx_->sync();
  }
  const uint64_t t_ev1 = tl_on ? MissTimelineAgg::now_ns() : 0ULL;
  const auto* ids = static_cast<const int32_t*>(b_topk_idx_.host_ptr());
  if (routing_trace_cb_) routing_trace_cb_(l, T, ids);
  const int n_pairs = T * K;
  auto& aux = get_aux(this);
  const bool use_rla = !is_prefill_chunk && (route_ev != nullptr) &&
                       (aux.la_depth > 0) && (T <= kMaxVerifyGraphT) && aux.b_la_idx[0];
  if (!use_rla && T <= 16 && crystal_prefetch_.loaded()) {
    const bool nvme_idle = (ema_moe_misses_per_tok_ < 12.0f) && expert_cache_.demand_nvme_idle();
    crystal_prefetch_.observe_and_trigger_async(l, ids, n_pairs, /*lookahead=*/4, /*max_experts=*/4, nvme_idle);
  }
  uint8_t seen[E] = {};
  int uniq_g[E];
  int n_uniq = 0;
  for (int i = 0; i < n_pairs; ++i) {
    int le = ids[i];
    if (le >= 0 && le < E && !seen[le]) {
      seen[le] = 1;
      uniq_g[n_uniq++] = l * E + le;
    }
  }
  if (use_rla) {
    expert_cache_.prune_layer_preds_ex(l, uniq_g, n_uniq);
  }
  auto issue_router_lookahead = [&]() {
    if (!use_rla || aux.la_probe_mode != 0) return;
    issue_router_lookahead_for_layer(expert_cache_, aux, l, T);
  };
  streaming_pinned_cur_.clear();
  if (expert_cache_.try_pin_layer_all(uniq_g, n_uniq, streaming_pinned_cur_)) {
    if (!streaming_pinned_prev_.empty()) {
      expert_cache_.unpin_slots(streaming_pinned_prev_);
      streaming_pinned_prev_.clear();
    }
    issue_router_lookahead();
    if (tl_on) {
      g_miss_tl.t_ev_enter_ns = t_ev0;
      g_miss_tl.t_ev_done_ns = t_ev1;
      g_miss_tl.t_req_done_ns = MissTimelineAgg::now_ns();
      g_miss_tl.cur_layer = l;
      g_miss_tl.cur_T = T;
    }
    streaming_prefetched_layer_ = l;
    streaming_prefetched_all_hit_ = true;
    return;
  }
  // Launch io_uring NVMe DMA IMMEDIATELY before Shared Expert runs on GPU!
  expert_cache_.request_layer_into(l, uniq_g, n_uniq, nullptr, 0, is_prefill_chunk,
                                   nullptr, streaming_pinned_cur_, &streaming_pinned_prev_);
  for (const auto& r : streaming_pinned_cur_) {
    if (!r.already_ready) step_moe_misses_++;
  }
  issue_router_lookahead();
  if (tl_on) {
    g_miss_tl.t_ev_enter_ns = t_ev0;
    g_miss_tl.t_ev_done_ns = t_ev1;
    g_miss_tl.t_req_done_ns = MissTimelineAgg::now_ns();
    g_miss_tl.cur_layer = l;
    g_miss_tl.cur_T = T;
  }
  streaming_prefetched_layer_ = l;
  streaming_prefetched_all_hit_ = false;
}

void Dsv41Engine::dispatch_streaming_moe(int l, int T, bool skip_rht_x,
                                         bool is_prefill_chunk, bool overwrite_y,
                                         bool use_prefill_groups,
                                         bool skip_combine) {
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;
  const auto& lw = weights_.layer(l);

  if (!use_prefill_groups && T <= 48) {
    if (streaming_prefetched_layer_ != l) {
      ctx_->sync();
      const auto* ids = static_cast<const int32_t*>(b_topk_idx_.host_ptr());
      const int n_pairs = T * K;
      if (T <= 16 && crystal_prefetch_.loaded()) {
        const bool nvme_idle = (ema_moe_misses_per_tok_ < 12.0f) && expert_cache_.demand_nvme_idle();
        crystal_prefetch_.observe_and_trigger_async(l, ids, n_pairs, /*lookahead=*/4, /*max_experts=*/4, nvme_idle);
      }
      uint8_t seen[E] = {};
      int uniq_g[E];
      int n_uniq = 0;
      for (int i = 0; i < n_pairs; ++i) {
        int le = ids[i];
        if (le >= 0 && le < E && !seen[le]) {
          seen[le] = 1;
          uniq_g[n_uniq++] = l * E + le;
        }
      }
      streaming_pinned_cur_.clear();
      if (expert_cache_.try_pin_layer_all(uniq_g, n_uniq, streaming_pinned_cur_)) {
        if (!streaming_pinned_prev_.empty()) {
          expert_cache_.unpin_slots(streaming_pinned_prev_);
          streaming_pinned_prev_.clear();
        }
        streaming_prefetched_all_hit_ = true;
      } else {
        expert_cache_.request_layer_into(l, uniq_g, n_uniq, nullptr, 0, is_prefill_chunk,
                                         nullptr, streaming_pinned_cur_, &streaming_pinned_prev_);
        for (const auto& r : streaming_pinned_cur_) {
          if (!r.already_ready) step_moe_misses_++;
        }
        streaming_prefetched_all_hit_ = false;
      }
    }
    const bool all_hit = streaming_prefetched_all_hit_;
    streaming_prefetched_layer_ = -1;
    streaming_prefetched_all_hit_ = false;

    static const bool no_cpu_plan = env_flag_enabled("DSV41_NO_CPU_MOE_PLAN");
    const size_t layer_plan_off = static_cast<size_t>(l) * 16384u;
    auto dispatch_all_hit_single_pass = [&]() {
      if (!no_cpu_plan && T >= 2 && b_dec_hbm_plan_.host_ptr() != nullptr) {
        const auto* ids = static_cast<const int32_t*>(b_topk_idx_.host_ptr());
        const int n_pairs = T * K;
        int16_t e_head[E], e_tail[E], p_next[288];
        for (int e = 0; e < E; ++e) { e_head[e] = -1; e_tail[e] = -1; }
        int touched[E];
        int n_touched = 0;
        for (int s = 0; s < n_pairs; ++s) {
          const int le = ids[s];
          if (le < 0 || le >= E) continue;
          p_next[s] = -1;
          if (e_head[le] < 0) {
            e_head[le] = static_cast<int16_t>(s);
            e_tail[le] = static_cast<int16_t>(s);
            touched[n_touched++] = le;
          } else {
            p_next[e_tail[le]] = static_cast<int16_t>(s);
            e_tail[le] = static_cast<int16_t>(s);
          }
        }
        constexpr size_t kArrBytes = 1280u;
        auto* base = static_cast<uint8_t*>(b_dec_hbm_plan_.host_ptr()) + layer_plan_off;
        auto* ge   = reinterpret_cast<int32_t*>(base + 0u * kArrBytes);
        auto* goff = reinterpret_cast<int32_t*>(base + 1u * kArrBytes);
        auto* gcnt = reinterpret_cast<int32_t*>(base + 2u * kArrBytes);
        auto* ssl  = reinterpret_cast<int32_t*>(base + 3u * kArrBytes);
        auto* stk  = reinterpret_cast<int32_t*>(base + 4u * kArrBytes);
        auto* ngrp = reinterpret_cast<int32_t*>(base + 5u * kArrBytes);
        int ng = 0, cur = 0, max_c = 0;
        for (int ti = 0; ti < n_touched; ++ti) {
          const int le = touched[ti];
          int s = e_head[le];
          while (s >= 0) {
            ge[ng] = le;
            goff[ng] = cur;
            int c = 0;
            while (s >= 0 && c < 8) {
              ssl[cur] = s;
              stk[cur] = s / K;
              cur++;
              c++;
              s = p_next[s];
            }
            gcnt[ng] = c;
            if (c > max_c) max_c = c;
            ng++;
          }
        }
        *ngrp = ng;
        auto p_ge   = b_dec_hbm_plan_.alias_slice(layer_plan_off + 0u * kArrBytes, kArrBytes);
        auto p_goff = b_dec_hbm_plan_.alias_slice(layer_plan_off + 1u * kArrBytes, kArrBytes);
        auto p_gcnt = b_dec_hbm_plan_.alias_slice(layer_plan_off + 2u * kArrBytes, kArrBytes);
        auto p_ssl  = b_dec_hbm_plan_.alias_slice(layer_plan_off + 3u * kArrBytes, kArrBytes);
        auto p_stk  = b_dec_hbm_plan_.alias_slice(layer_plan_off + 4u * kArrBytes, kArrBytes);
        auto p_ng   = b_dec_hbm_plan_.alias_slice(layer_plan_off + 5u * kArrBytes, 64u);
        htr_.moe_routed_decode_k3p_rht_x(*ctx_, b_x_, lw.moe, b_topk_idx_, b_moe_xrot_, T, K, skip_rht_x);
        htr_.moe_routed_decode_k3p_plan_w13(*ctx_, lw.moe, b_topk_idx_, b_moe_xrot_, b_moe_mid_, b_moe_h_,
                                            p_ge, p_goff, p_gcnt, p_ssl, p_stk, p_ng,
                                            static_cast<uint32_t>(ng), max_c, T, K, Config::SWIGLU_LIMIT);
        htr_.moe_routed_decode_k3p_plan_w2(*ctx_, lw.moe, b_moe_h_, b_moe_out_,
                                           p_ge, p_goff, p_gcnt, p_ssl, p_ng,
                                           static_cast<uint32_t>(ng), max_c);
        if (!skip_combine) {
          htr_.moe_routed_decode_k3p_combine(*ctx_, b_ffn_acc_, lw.moe, b_topk_w_, b_moe_out_,
                                             T, K, Config::ROUTED_SCALING_FACTOR);
        }
        return;
      }
      htr_.moe_routed_decode_k3p_w13(*ctx_, b_x_, lw.moe, b_topk_idx_,
                                     b_moe_xrot_, b_moe_mid_, b_moe_h_,
                                     T, K, Config::SWIGLU_LIMIT, skip_rht_x);
      htr_.moe_routed_decode_k3p_w2(*ctx_, b_ffn_acc_, lw.moe, b_topk_idx_, b_topk_w_,
                                    b_moe_h_, b_moe_out_,
                                    T, K, Config::ROUTED_SCALING_FACTOR, skip_combine);
    };

    if (all_hit) {
      const bool tl_on = expert_cache_.timeline_enabled() && g_miss_tl.cur_layer == l;
      const uint64_t t_m0 = tl_on ? MissTimelineAgg::now_ns() : 0ULL;
      dispatch_all_hit_single_pass();
      if (tl_on) {
        const uint64_t t_m1 = MissTimelineAgg::now_ns();
        auto& bk = g_miss_tl.b[0];
        bk.cnt++;
        bk.ev_wait_us += (g_miss_tl.t_ev_done_ns - g_miss_tl.t_ev_enter_ns) * 1e-3;
        bk.req_q_us += (g_miss_tl.t_req_done_ns - g_miss_tl.t_ev_done_ns) * 1e-3;
        bk.moe_wall_us += (t_m1 - g_miss_tl.t_ev_done_ns) * 1e-3;
        (void)t_m0;
      }
      streaming_pinned_prev_.swap(streaming_pinned_cur_);
      streaming_pinned_cur_.clear();
      return;
    }

    // Wave 5B: Hits-Before-Misses Decode GPU/NVMe Overlap!
    // Check live completion: any miss that already landed during Shared Expert joins Pass A (Hits).
    static const bool no_hbm = env_flag_enabled("DSV41_NO_HBM_OVERLAP");
    uint8_t exp_ready[E] = {};
    int n_hit_exp = 0;
    int n_miss_exp = 0;
    for (const auto& r : streaming_pinned_cur_) {
      const int le = r.expert_id % E;
      if (r.already_ready || expert_cache_.is_all_ready(r.slot_id)) {
        exp_ready[le] = 1;
        n_hit_exp++;
      } else {
        n_miss_exp++;
      }
    }
    if (!no_hbm && n_miss_exp == 0) {
      // Every miss already landed during Shared Expert — take zero-wait single pass!
      dispatch_all_hit_single_pass();
      streaming_pinned_prev_.swap(streaming_pinned_cur_);
      streaming_pinned_cur_.clear();
      return;
    }

    if (!no_hbm && n_hit_exp > 0 && b_dec_hbm_plan_.host_ptr() != nullptr) {
      // Partition T*K <= 288 slots into disjoint Hit (Pass A) and Miss (Pass B) expert groups (<=8 toks/grp).
      // Pass A runs ALL cached hit experts' w13 + SwiGLU + w2 on GPU IN PARALLEL with 2x NVMe DMA for misses!
      const auto* ids = static_cast<const int32_t*>(b_topk_idx_.host_ptr());
      const int n_pairs = T * K;
      int16_t e_head[E];
      int16_t e_tail[E];
      int16_t p_next[288];
      for (int e = 0; e < E; ++e) { e_head[e] = -1; e_tail[e] = -1; }
      int touched[E];
      int n_touched = 0;
      for (int s = 0; s < n_pairs; ++s) {
        const int le = ids[s];
        if (le < 0 || le >= E) continue;
        p_next[s] = -1;
        if (e_head[le] < 0) {
          e_head[le] = static_cast<int16_t>(s);
          e_tail[le] = static_cast<int16_t>(s);
          touched[n_touched++] = le;
        } else {
          p_next[e_tail[le]] = static_cast<int16_t>(s);
          e_tail[le] = static_cast<int16_t>(s);
        }
      }

      // Slice 16 KiB host-mapped plan buffer: [0..8192) = Hit plan, [8192..16384) = Miss plan
      constexpr size_t kArrBytes = 1280u; // 320 * int32 (> 288), 256-byte aligned
      constexpr size_t kHalfOff  = 8192u;
      auto* base = static_cast<uint8_t*>(b_dec_hbm_plan_.host_ptr()) + layer_plan_off;
      auto fill_plan = [&](size_t base_off, uint8_t want_ready, uint32_t& out_ng, int& out_max_c, int& out_nsl) {
        auto* ge   = reinterpret_cast<int32_t*>(base + base_off + 0u * kArrBytes);
        auto* goff = reinterpret_cast<int32_t*>(base + base_off + 1u * kArrBytes);
        auto* gcnt = reinterpret_cast<int32_t*>(base + base_off + 2u * kArrBytes);
        auto* ssl  = reinterpret_cast<int32_t*>(base + base_off + 3u * kArrBytes);
        auto* stk  = reinterpret_cast<int32_t*>(base + base_off + 4u * kArrBytes);
        auto* ngrp = reinterpret_cast<int32_t*>(base + base_off + 5u * kArrBytes);
        int ng = 0, cur = 0, max_c = 0;
        for (int ti = 0; ti < n_touched; ++ti) {
          const int le = touched[ti];
          if (exp_ready[le] != want_ready) continue;
          int s = e_head[le];
          while (s >= 0) {
            ge[ng] = le;
            goff[ng] = cur;
            int c = 0;
            while (s >= 0 && c < 8) {
              ssl[cur] = s;
              stk[cur] = s / K;
              cur++;
              c++;
              s = p_next[s];
            }
            gcnt[ng] = c;
            if (c > max_c) max_c = c;
            ng++;
          }
        }
        *ngrp = ng;
        out_ng = static_cast<uint32_t>(ng);
        out_max_c = max_c;
        out_nsl = cur;
      };

      uint32_t ng_hit = 0, ng_miss = 0;
      int max_c_hit = 0, max_c_miss = 0;
      int nsl_hit = 0, nsl_miss = 0;
      fill_plan(0u,       1u, ng_hit,  max_c_hit,  nsl_hit);
      fill_plan(kHalfOff, 0u, ng_miss, max_c_miss, nsl_miss);

      auto h_ge   = b_dec_hbm_plan_.alias_slice(layer_plan_off + 0u * kArrBytes, kArrBytes);
      auto h_goff = b_dec_hbm_plan_.alias_slice(layer_plan_off + 1u * kArrBytes, kArrBytes);
      auto h_gcnt = b_dec_hbm_plan_.alias_slice(layer_plan_off + 2u * kArrBytes, kArrBytes);
      auto h_ssl  = b_dec_hbm_plan_.alias_slice(layer_plan_off + 3u * kArrBytes, kArrBytes);
      auto h_stk  = b_dec_hbm_plan_.alias_slice(layer_plan_off + 4u * kArrBytes, kArrBytes);
      auto h_ng   = b_dec_hbm_plan_.alias_slice(layer_plan_off + 5u * kArrBytes, 64u);

      auto m_ge   = b_dec_hbm_plan_.alias_slice(layer_plan_off + kHalfOff + 0u * kArrBytes, kArrBytes);
      auto m_goff = b_dec_hbm_plan_.alias_slice(layer_plan_off + kHalfOff + 1u * kArrBytes, kArrBytes);
      auto m_gcnt = b_dec_hbm_plan_.alias_slice(layer_plan_off + kHalfOff + 2u * kArrBytes, kArrBytes);
      auto m_ssl  = b_dec_hbm_plan_.alias_slice(layer_plan_off + kHalfOff + 3u * kArrBytes, kArrBytes);
      auto m_stk  = b_dec_hbm_plan_.alias_slice(layer_plan_off + kHalfOff + 4u * kArrBytes, kArrBytes);
      auto m_ng   = b_dec_hbm_plan_.alias_slice(layer_plan_off + kHalfOff + 5u * kArrBytes, 64u);

      static const bool no_ssl_sw_ab = env_flag_enabled("DSV41_NO_SSL_SWIGLU");
      const bool use_ssl_sw_ab = !no_ssl_sw_ab && ops_.has_k3p_ssl_swiglu();
      const bool tl_on = expert_cache_.timeline_enabled() && g_miss_tl.cur_layer == l;
      const uint64_t t_pa0 = tl_on ? MissTimelineAgg::now_ns() : 0ULL;
      // PASS A (Hits — ZERO NVMe wait! Overlaps ~1.5 ms GPU compute with missed experts' NVMe DMA!)
      htr_.moe_routed_decode_k3p_rht_x(*ctx_, b_x_, lw.moe, b_topk_idx_, b_moe_xrot_, T, K, skip_rht_x);
      htr_.moe_routed_decode_k3p_plan_w13(*ctx_, lw.moe, b_topk_idx_, b_moe_xrot_, b_moe_mid_, b_moe_h_,
                                          h_ge, h_goff, h_gcnt, h_ssl, h_stk, h_ng,
                                          ng_hit, max_c_hit, T, K, Config::SWIGLU_LIMIT,
                                          /*run_swiglu=*/!use_ssl_sw_ab);
      if (use_ssl_sw_ab) {
        ops_.k3p_swiglu_rht128_ssl_f16(*ctx_, b_moe_mid_, b_topk_idx_, h_ssl, lw.moe.w2.su, b_moe_h_,
                                       nsl_hit, lw.moe.w2.N, Config::SWIGLU_LIMIT);
      }
      htr_.moe_routed_decode_k3p_plan_w2(*ctx_, lw.moe, b_moe_h_, b_moe_out_,
                                         h_ge, h_goff, h_gcnt, h_ssl, h_ng,
                                         ng_hit, max_c_hit);
      ctx_->flush();
      const uint64_t t_pa1 = tl_on ? MissTimelineAgg::now_ns() : 0ULL;

      // PASS B (Misses — wait ONLY for missed experts; overlap miss w13 with miss w2 DMA!)
      for (const auto& r : streaming_pinned_cur_) {
        if (!exp_ready[r.expert_id % E]) expert_cache_.wait_gu_ready(r.slot_id);
      }
      const uint64_t t_gu_w = tl_on ? MissTimelineAgg::now_ns() : 0ULL;
      htr_.moe_routed_decode_k3p_plan_w13(*ctx_, lw.moe, b_topk_idx_, b_moe_xrot_, b_dec_hbm_mid_, b_moe_h_,
                                          m_ge, m_goff, m_gcnt, m_ssl, m_stk, m_ng,
                                          ng_miss, max_c_miss, T, K, Config::SWIGLU_LIMIT,
                                          /*run_swiglu=*/!use_ssl_sw_ab);
      if (use_ssl_sw_ab) {
        ops_.k3p_swiglu_rht128_ssl_f16(*ctx_, b_dec_hbm_mid_, b_topk_idx_, m_ssl, lw.moe.w2.su, b_moe_h_,
                                       nsl_miss, lw.moe.w2.N, Config::SWIGLU_LIMIT);
      }
      ctx_->flush();
      const uint64_t t_w2_w0 = tl_on ? MissTimelineAgg::now_ns() : 0ULL;
      for (const auto& r : streaming_pinned_cur_) {
        if (!exp_ready[r.expert_id % E]) expert_cache_.wait_all_ready(r.slot_id);
      }
      const uint64_t t_all_w = tl_on ? MissTimelineAgg::now_ns() : 0ULL;
      htr_.moe_routed_decode_k3p_plan_w2(*ctx_, lw.moe, b_moe_h_, b_moe_out_,
                                         m_ge, m_goff, m_gcnt, m_ssl, m_ng,
                                         ng_miss, max_c_miss);

      // Single bit-exact k=0..top_k-1 combine into b_ffn_acc_
      if (!skip_combine) {
        htr_.moe_routed_decode_k3p_combine(*ctx_, b_ffn_acc_, lw.moe, b_topk_w_, b_moe_out_,
                                           T, K, Config::ROUTED_SCALING_FACTOR);
      }
      if (tl_on) {
        const uint64_t t_end = MissTimelineAgg::now_ns();
        int n_real_m = 0;
        uint64_t min_q = UINT64_MAX, min_sub = UINT64_MAX, min_1cqe = UINT64_MAX;
        uint64_t min_gu = UINT64_MAX, max_gu = 0, min_all = UINT64_MAX, max_all = 0;
        uint64_t max_d0 = 0, max_d1 = 0, sum_b0 = 0, sum_b1 = 0;
        for (const auto& r : streaming_pinned_cur_) {
          if (r.already_ready) continue;
          auto sl_tl = expert_cache_.get_slot_timeline(r.slot_id);
          if (sl_tl.t_queued_ns == 0) continue;
          n_real_m++;
          if (sl_tl.t_queued_ns < min_q) min_q = sl_tl.t_queued_ns;
          if (sl_tl.t_submit_ns && sl_tl.t_submit_ns < min_sub) min_sub = sl_tl.t_submit_ns;
          if (sl_tl.t_first_cqe_ns && sl_tl.t_first_cqe_ns < min_1cqe) min_1cqe = sl_tl.t_first_cqe_ns;
          if (sl_tl.t_gu_done_ns) {
            if (sl_tl.t_gu_done_ns < min_gu) min_gu = sl_tl.t_gu_done_ns;
            if (sl_tl.t_gu_done_ns > max_gu) max_gu = sl_tl.t_gu_done_ns;
          }
          if (sl_tl.t_all_done_ns) {
            if (sl_tl.t_all_done_ns < min_all) min_all = sl_tl.t_all_done_ns;
            if (sl_tl.t_all_done_ns > max_all) max_all = sl_tl.t_all_done_ns;
          }
          if (sl_tl.t_drv0_done_ns > max_d0) max_d0 = sl_tl.t_drv0_done_ns;
          if (sl_tl.t_drv1_done_ns > max_d1) max_d1 = sl_tl.t_drv1_done_ns;
          sum_b0 += sl_tl.drv0_bytes;
          sum_b1 += sl_tl.drv1_bytes;
        }
        if (n_real_m > 0 && min_q < UINT64_MAX) {
          auto& bk = g_miss_tl.b[std::min(n_real_m, 5)];
          bk.cnt++;
          bk.sum_miss += static_cast<uint64_t>(n_real_m);
          bk.ev_wait_us += (g_miss_tl.t_ev_done_ns - g_miss_tl.t_ev_enter_ns) * 1e-3;
          bk.req_q_us += (g_miss_tl.t_req_done_ns - g_miss_tl.t_ev_done_ns) * 1e-3;
          if (min_sub < UINT64_MAX && min_sub >= min_q) bk.io_wake_us += (min_sub - min_q) * 1e-3;
          bk.pass_a_sub_us += (t_pa1 - t_pa0) * 1e-3;
          if (min_1cqe < UINT64_MAX && min_sub < UINT64_MAX && min_1cqe >= min_sub) bk.first_cqe_us += (min_1cqe - min_sub) * 1e-3;
          if (min_gu < UINT64_MAX && min_gu >= min_q) bk.gu_min_us += (min_gu - min_q) * 1e-3;
          if (max_gu >= min_q) bk.gu_max_us += (max_gu - min_q) * 1e-3;
          if (min_all < UINT64_MAX && min_all >= min_q) bk.all_min_us += (min_all - min_q) * 1e-3;
          if (max_all >= min_q) bk.all_max_us += (max_all - min_q) * 1e-3;
          if (max_d0 >= min_q) bk.drv0_us += (max_d0 - min_q) * 1e-3;
          if (max_d1 >= min_q) bk.drv1_us += (max_d1 - min_q) * 1e-3;
          if (max_all > 0 && t_all_w >= max_all) bk.wake_us += (t_all_w - max_all) * 1e-3;
          bk.blk_gu_us += (t_gu_w - t_pa1) * 1e-3;
          bk.blk_w2_us += (t_all_w - t_w2_w0) * 1e-3;
          bk.moe_wall_us += (t_end - g_miss_tl.t_ev_done_ns) * 1e-3;
          bk.drv0_bytes += sum_b0;
          bk.drv1_bytes += sum_b1;
        }
      }
      streaming_pinned_prev_.swap(streaming_pinned_cur_);
      streaming_pinned_cur_.clear();
      return;
    }

    // Fallback (all misses or DSV41_NO_HBM_OVERLAP=1): wait gu_ready -> w13 -> wait all_ready -> w2
    ctx_->flush();
    for (const auto& r : streaming_pinned_cur_) expert_cache_.wait_gu_ready(r.slot_id);
    htr_.moe_routed_decode_k3p_w13(*ctx_, b_x_, lw.moe, b_topk_idx_,
                                   b_moe_xrot_, b_moe_mid_, b_moe_h_,
                                   T, K, Config::SWIGLU_LIMIT, skip_rht_x);
    ctx_->flush(); // GPU runs w13+SwiGLU+RHT128 while io_uring finishes w2!
    for (const auto& r : streaming_pinned_cur_) expert_cache_.wait_all_ready(r.slot_id);
    htr_.moe_routed_decode_k3p_w2(*ctx_, b_ffn_acc_, lw.moe, b_topk_idx_, b_topk_w_,
                                  b_moe_h_, b_moe_out_,
                                  T, K, Config::ROUTED_SCALING_FACTOR, skip_combine);
    streaming_pinned_prev_.swap(streaming_pinned_cur_);
    streaming_pinned_cur_.clear();
    return;
  }

  ctx_->sync();
  const auto* ids = static_cast<const int32_t*>(b_topk_idx_.host_ptr());
  const int n_pairs = T * K;

  // Large-chunk K3P prefill: partition hits vs misses + overlap hits GPU compute with borrowed prefill_ring DMA!
  if (!streaming_pinned_prev_.empty()) {
    expert_cache_.unpin_slots(streaming_pinned_prev_);
    streaming_pinned_prev_.clear();
  }
  if (!skip_rht_x) {
    htr_.rht128_bf16(*ctx_, b_moe_xrot_, 0, b_x_, 0, lw.moe.w13.su, 0, T, D, /*out_f16=*/true);
  }

  // Group all (slot, tok) pairs by local expert on CPU
  std::array<std::vector<int32_t>, E> exp_slots;
  std::vector<int> active_gids;
  std::vector<float> active_utils;
  active_gids.reserve(E);
  active_utils.reserve(E);
  for (int i = 0; i < n_pairs; ++i) {
    int le = ids[i];
    if (le >= 0 && le < E) exp_slots[static_cast<size_t>(le)].push_back(i);
  }
  for (int le = 0; le < E; ++le) {
    if (!exp_slots[static_cast<size_t>(le)].empty()) {
      active_gids.push_back(l * E + le);
      active_utils.push_back(static_cast<float>(exp_slots[static_cast<size_t>(le)].size()));
    }
  }

  std::vector<HtrExpertReq> hit_reqs;
  std::vector<int> miss_gids;
  const bool use_ring_for_chunk = is_prefill_chunk;
  expert_cache_.partition_prefill_layer(l, active_gids, hit_reqs, miss_gids, &active_utils,
                                        /*count_misses=*/use_ring_for_chunk);

  static const bool no_d8_pf = env_flag_enabled("DSV41_NO_K3P_D8_PREFILL");
  static const int d8_pf_max = []() {
    const char* e = std::getenv("DSV41_K3P_D8_PF_MAX");
    return (e && *e) ? std::clamp(std::atoi(e), 0, 8) : 8;
  }();
  const bool can_d8_pf = !no_d8_pf && d8_pf_max > 0 && htr_.has_moe_k3p_d8_bf16() &&
                         ops_.has_k3p_ssl_swiglu() && lw.moe.w13.shared_layer_su &&
                         b_k3p_d8_lsl_.host_ptr() != nullptr && b_k3p_d8_topk_.host_ptr() != nullptr;

  auto run_group_subset = [&](const std::vector<int>& local_eids) {
    if (local_eids.empty()) return;
    auto* ge   = static_cast<int32_t*>(b_k3p_grp_e_.host_ptr());
    auto* goff = static_cast<int32_t*>(b_k3p_grp_off_.host_ptr());
    auto* gcnt = static_cast<int32_t*>(b_k3p_grp_cnt_.host_ptr());
    auto* ssl  = static_cast<int32_t*>(b_k3p_ssl_.host_ptr());
    auto* stk  = static_cast<int32_t*>(b_k3p_stk_.host_ptr());
    auto* ngrp = static_cast<int32_t*>(b_k3p_ngrp_.host_ptr());
    const int max_grps = static_cast<int>(b_k3p_grp_e_.size() / sizeof(int32_t));

    std::vector<int> small_eids, big_eids;
    if (can_d8_pf) {
      small_eids.reserve(local_eids.size());
      big_eids.reserve(local_eids.size());
      for (int le : local_eids) {
        const size_t sz = exp_slots[static_cast<size_t>(le)].size();
        if (sz > 0 && static_cast<int>(sz) <= d8_pf_max) small_eids.push_back(le);
        else if (sz > 0) big_eids.push_back(le);
      }
    } else {
      big_eids = local_eids;
    }

    // 1. Small groups (cnt <= 8): 1.25-1.35x faster branchless dedup8 + ssl_swiglu + dedup8_bf16!
    if (!small_eids.empty()) {
      auto* lsl  = static_cast<int32_t*>(b_k3p_d8_lsl_.host_ptr());
      auto* d8tk = static_cast<int32_t*>(b_k3p_d8_topk_.host_ptr());
      constexpr int kMaxD8Slots = 288; // matches b_dec_hbm_mid_ (48 * 6 rows, zero extra UMA!)
      auto flush_d8 = [&](int ng, int cur, int max_c, bool need_sync) {
        if (ng <= 0) return;
        *ngrp = ng;
        htr_.moe_routed_decode_k3p_plan_w13(*ctx_, lw.moe, b_k3p_d8_topk_, b_moe_xrot_,
                                            b_dec_hbm_mid_, b_moe_h_,
                                            b_k3p_grp_e_, b_k3p_grp_off_, b_k3p_grp_cnt_,
                                            b_k3p_d8_lsl_, b_k3p_stk_, b_k3p_ngrp_,
                                            static_cast<uint32_t>(ng), max_c, T, K,
                                            Config::SWIGLU_LIMIT, /*run_swiglu=*/false);
        ops_.k3p_swiglu_rht128_ssl_f16(*ctx_, b_dec_hbm_mid_, b_k3p_d8_topk_, b_k3p_d8_lsl_,
                                       lw.moe.w2.su, b_moe_h_, cur, lw.moe.w2.N, Config::SWIGLU_LIMIT);
        htr_.moe_routed_decode_k3p_plan_w2_bf16(*ctx_, lw.moe, b_moe_h_, b_moe_out_,
                                                b_k3p_grp_e_, b_k3p_grp_off_, b_k3p_grp_cnt_,
                                                b_k3p_ssl_, b_k3p_d8_lsl_, b_k3p_ngrp_,
                                                static_cast<uint32_t>(ng));
        if (need_sync) ctx_->sync();
      };
      int ng = 0, cur = 0, max_c = 0;
      for (int le : small_eids) {
        const auto& vec = exp_slots[static_cast<size_t>(le)];
        const int c = static_cast<int>(vec.size());
        if (ng >= max_grps || cur + c > kMaxD8Slots) {
          flush_d8(ng, cur, max_c, /*need_sync=*/true);
          ng = 0; cur = 0; max_c = 0;
        }
        ge[ng] = le;
        goff[ng] = cur;
        gcnt[ng] = c;
        if (c > max_c) max_c = c;
        for (int j = 0; j < c; ++j) {
          const int32_t sl = vec[static_cast<size_t>(j)];
          lsl[cur]  = cur;
          d8tk[cur] = le;
          ssl[cur]  = sl;
          stk[cur]  = sl / K;
          cur++;
        }
        ng++;
      }
      flush_d8(ng, cur, max_c, /*need_sync=*/!big_eids.empty());
    }

    // 2. Large groups (cnt > 8): fused64/256 + s64/g256 WMMA into the exact same BF16 b_moe_out_!
    if (!big_eids.empty()) {
      int cur = 0;
      int min_c = 1000000;
      int max_c = 0;
      int ng = 0;
      for (int le : big_eids) {
        const auto& vec = exp_slots[static_cast<size_t>(le)];
        for (size_t off = 0; off < vec.size(); off += 256u) {
          const int chunk = static_cast<int>(std::min<size_t>(256u, vec.size() - off));
          if (ng >= max_grps) {
            *ngrp = ng;
            htr_.moe_k3p_prefill_groups(*ctx_, lw.moe, b_moe_xrot_, b_moe_h_, b_moe_out_,
                                        b_k3p_grp_e_, b_k3p_grp_off_, b_k3p_grp_cnt_,
                                        b_k3p_ssl_, b_k3p_stk_, b_k3p_ngrp_,
                                        static_cast<uint32_t>(ng), max_c, Config::SWIGLU_LIMIT, min_c);
            ctx_->sync();
            ng = 0; cur = 0; min_c = 1000000; max_c = 0;
          }
          ge[ng] = le;
          goff[ng] = cur;
          gcnt[ng] = chunk;
          if (chunk < min_c) min_c = chunk;
          if (chunk > max_c) max_c = chunk;
          for (int j = 0; j < chunk; ++j) {
            const int32_t sl = vec[off + static_cast<size_t>(j)];
            ssl[cur] = sl;
            stk[cur] = sl / K;
            cur++;
          }
          ng++;
        }
      }
      if (ng > 0) {
        *ngrp = ng;
        htr_.moe_k3p_prefill_groups(*ctx_, lw.moe, b_moe_xrot_, b_moe_h_, b_moe_out_,
                                    b_k3p_grp_e_, b_k3p_grp_off_, b_k3p_grp_cnt_,
                                    b_k3p_ssl_, b_k3p_stk_, b_k3p_ngrp_,
                                    static_cast<uint32_t>(ng), max_c, Config::SWIGLU_LIMIT, min_c);
      }
    }
  };

  static const int ced_ring_want = []() {
    const char* e = std::getenv("DSV41_CED_RING_N");
    return (e && *e) ? std::clamp(std::atoi(e), 16, 96) : 32;
  }();
  int ring_n = 0;
  if (use_ring_for_chunk && !miss_gids.empty()) ring_n = expert_cache_.acquire_prefill_ring(ced_ring_want);

  expert_cache_.interleave_by_drive(miss_gids);
  // Submit initial misses to saturate 2x NVMe while GPU computes hits!
  std::vector<HtrExpertReq> ring_inflight;
  std::vector<HtrExpertReq> direct_first_reqs;
  size_t next_miss = 0;
  if (ring_n > 0) {
    ring_inflight.resize(static_cast<size_t>(ring_n));
    for (int r = 0; r < ring_n && next_miss < miss_gids.size(); ++r) {
      ring_inflight[static_cast<size_t>(r)] = expert_cache_.prefill_ring_submit(r, l, miss_gids[next_miss++]);
    }
  } else if (!use_ring_for_chunk && !miss_gids.empty()) {
    const int nb = static_cast<int>(std::min<size_t>(32, miss_gids.size()));
    expert_cache_.request_layer_into(l, miss_gids.data(), nb, nullptr, 0, /*is_prefill=*/false,
                                     nullptr, direct_first_reqs, nullptr);
    next_miss = static_cast<size_t>(nb);
  }

  // Execute all cached hits on GPU (in parallel with initial NVMe DMA!)
  if (!hit_reqs.empty()) {
    std::vector<int> hit_locals;
    hit_locals.reserve(hit_reqs.size());
    for (const auto& r : hit_reqs) hit_locals.push_back(r.expert_id % E);
    run_group_subset(hit_locals);
    ctx_->sync();
    expert_cache_.unpin_slots(hit_reqs);
  }

  // Pipeline misses through borrowed prefill_ring (long chunks) or direct S3-FIFO slots (short prompts)
  if (!miss_gids.empty()) {
    if (ring_n > 0) {
      const int half = (ring_n >= 48) ? std::max(1, ring_n / 3) : std::max(1, ring_n / 4);
      size_t done_miss = 0;
      int head = 0;
      while (done_miss < miss_gids.size()) {
        const int batch = static_cast<int>(std::min<size_t>(static_cast<size_t>(half), miss_gids.size() - done_miss));
        std::vector<int> b_locals;
        b_locals.reserve(static_cast<size_t>(batch));
        for (int i = 0; i < batch; ++i) {
          int ridx = (head + i) % ring_n;
          const auto& req = ring_inflight[static_cast<size_t>(ridx)];
          expert_cache_.wait_all_ready(req.slot_id);
          expert_cache_.prefill_ring_publish_meta(ridx, req.expert_id);
          b_locals.push_back(req.expert_id % E);
        }
        run_group_subset(b_locals);
        ctx_->sync();
        for (int i = 0; i < batch; ++i) {
          int ridx = (head + i) % ring_n;
          const auto& req = ring_inflight[static_cast<size_t>(ridx)];
          const int le = req.expert_id % E;
          expert_cache_.promote_from_prefill_ring(
              l, req.expert_id, ridx, static_cast<float>(exp_slots[static_cast<size_t>(le)].size()));
          expert_cache_.prefill_ring_clear_meta(ridx, req.expert_id);
          if (next_miss < miss_gids.size()) {
            ring_inflight[static_cast<size_t>(ridx)] = expert_cache_.prefill_ring_submit(ridx, l, miss_gids[next_miss++]);
          }
        }
        head = (head + batch) % ring_n;
        done_miss += static_cast<size_t>(batch);
      }
      expert_cache_.release_prefill_ring();
    } else {
      // Direct cache slots: short prompts (!is_prefill_chunk) warm S3-FIFO Small/Main directly!
      if (!direct_first_reqs.empty()) {
        std::vector<int> locals;
        locals.reserve(direct_first_reqs.size());
        for (const auto& r : direct_first_reqs) {
          expert_cache_.wait_all_ready(r.slot_id);
          locals.push_back(r.expert_id % E);
        }
        run_group_subset(locals);
        ctx_->sync();
        expert_cache_.unpin_slots(direct_first_reqs);
      }
      for (size_t off = next_miss; off < miss_gids.size(); off += 32) {
        int nb = static_cast<int>(std::min<size_t>(32, miss_gids.size() - off));
        std::vector<HtrExpertReq> reqs;
        expert_cache_.request_layer_into(l, miss_gids.data() + off, nb, nullptr, 0, is_prefill_chunk,
                                         nullptr, reqs, nullptr);
        std::vector<int> locals;
        locals.reserve(reqs.size());
        for (const auto& r : reqs) {
          expert_cache_.wait_all_ready(r.slot_id);
          locals.push_back(r.expert_id % E);
        }
        run_group_subset(locals);
        ctx_->sync();
        expert_cache_.unpin_slots(reqs);
      }
    }
  }

  htr_.moe_combine_bf16_to_f32(*ctx_, b_moe_out_, b_topk_w_, 0, b_ffn_acc_, 0,
                               D, T, K, Config::ROUTED_SCALING_FACTOR, overwrite_y);
}

bool Dsv41Engine::prefill_slot_streaming_layer_first(
    int slot, const int32_t* tokens, int T, int prefix_len,
    int eff_ced_tail, const std::vector<int64_t>& comp_ids, int comp_base,
    std::atomic<bool>* cancelled,
    int enc_checkpoint_pos, WinKvSnapshot* out_enc_win20) {
  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int E = Config::N_ROUTED_EXPERTS;
  constexpr int K = Config::TOP_K;
  constexpr int HD = Config::HEAD_DIM;
  constexpr size_t kRowBytes  = static_cast<size_t>(Config::HC_DIM) * sizeof(uint16_t);
  constexpr size_t kPreBytes  = static_cast<size_t>(Config::HC_MULT) * sizeof(float);
  constexpr size_t kPostBytes = static_cast<size_t>(Config::HC_MULT) * sizeof(float);
  constexpr size_t kCombBytes = static_cast<size_t>(Config::HC_MULT * Config::HC_MULT) * sizeof(float);
  constexpr size_t kXBytes    = static_cast<size_t>(D) * sizeof(uint16_t);
  constexpr size_t kAccBytes  = static_cast<size_t>(D) * sizeof(float);
  constexpr size_t kCidsBytes = static_cast<size_t>(Config::INDEX_TOPK) * sizeof(int32_t);
  const size_t kTopkIdxBytes = static_cast<size_t>(K) * sizeof(int32_t);
  const size_t kTopkWBytes   = static_cast<size_t>(K) * sizeof(float);
  const size_t kPerTokScratch = kRowBytes + 2u * kPreBytes + kPostBytes + kCombBytes + kXBytes + kAccBytes + kCidsBytes + kTopkIdxBytes + kTopkWBytes; // ~79.5 KiB/tok

  const int ub = std::min(max_t_, 2048);
  const int rem_total = T - prefix_len;
  int sb_max = std::min(rem_total, std::max(ub * 2, opts_.super_chunk_t));
  // Align sb_max down to ub unless rem_total < sb_max
  if (sb_max > ub && sb_max < rem_total) sb_max = (sb_max / ub) * ub;

  static const bool no_big_moe_batch = env_flag_enabled("DSV41_NO_BIG_MOE_BATCH");
  const size_t kBigPairs = std::min<size_t>(36864u, static_cast<size_t>(sb_max) * K);
  const size_t kBigMoeHBytes   = kBigPairs * static_cast<size_t>(Config::MOE_INTER_SIZE) * sizeof(uint16_t);
  const size_t kBigMoeOutBytes = kBigPairs * static_cast<size_t>(D) * sizeof(uint16_t);
  const size_t kBigMoeExtra    = align_up(kBigMoeHBytes, 256u) + align_up(kBigMoeOutBytes, 256u) + 512u;
  bool use_big_moe = false;

  size_t sb_byte_off = 0;
  size_t need_bytes = align_up(static_cast<size_t>(sb_max) * kPerTokScratch + 4096u, 4096u);
  bool got_sb = false;
  if (!no_big_moe_batch && sb_max >= 4096 && kBigPairs > static_cast<size_t>(max_t_) * K &&
      b_k3p_ssl_.size() >= kBigPairs * sizeof(int32_t) &&
      expert_cache_.acquire_super_block_scratch(align_up(need_bytes + kBigMoeExtra, 4096u), sb_byte_off)) {
    need_bytes = align_up(need_bytes + kBigMoeExtra, 4096u);
    use_big_moe = true;
    got_sb = true;
  } else {
    while (sb_max >= ub * 2) {
      if (expert_cache_.acquire_super_block_scratch(need_bytes, sb_byte_off)) { got_sb = true; break; }
      sb_max /= 2;
      need_bytes = align_up(static_cast<size_t>(sb_max) * kPerTokScratch + 4096u, 4096u);
    }
  }
  if (!got_sb) {
    return false; // Not enough Pool A tail slots; cleanly fall back to chunked CED!
  }

  struct SbReleaseGuard {
    HtrExpertCache* c;
    ~SbReleaseGuard() {
      c->release_prefill_ring();
      c->release_super_block_scratch();
    }
  } sb_guard{&expert_cache_};

  auto& aux = get_aux(this);
  auto& st = slots_[static_cast<size_t>(slot)];
  const auto& arena = expert_cache_.arena_buffer();

  const size_t off_h        = sb_byte_off;
  const size_t off_pre      = align_up(off_h        + static_cast<size_t>(sb_max) * kRowBytes, 256u);
  const size_t off_pre_next = align_up(off_pre      + static_cast<size_t>(sb_max) * kPreBytes, 256u);
  const size_t off_post     = align_up(off_pre_next + static_cast<size_t>(sb_max) * kPreBytes, 256u);
  const size_t off_comb     = align_up(off_post     + static_cast<size_t>(sb_max) * kPostBytes, 256u);
  const size_t off_x        = align_up(off_comb     + static_cast<size_t>(sb_max) * kCombBytes, 256u);
  const size_t off_acc      = align_up(off_x        + static_cast<size_t>(sb_max) * kXBytes, 256u);
  const size_t off_cids     = align_up(off_acc      + static_cast<size_t>(sb_max) * kAccBytes, 256u);
  const size_t off_tidx     = align_up(off_cids     + static_cast<size_t>(sb_max) * kCidsBytes, 256u);
  const size_t off_tw       = align_up(off_tidx     + static_cast<size_t>(sb_max) * kTopkIdxBytes, 256u);
  const size_t off_sb_mh    = align_up(off_tw       + static_cast<size_t>(sb_max) * kTopkWBytes, 256u);
  const size_t off_sb_mout  = align_up(off_sb_mh    + (use_big_moe ? kBigMoeHBytes : 0u), 256u);

  const auto& lw20 = weights_.layer(20);
  const int kv_src20 = Config::kv_source_idx(20);
  const size_t comp_slot_off20 = static_cast<size_t>(slot) * comp_kv_slot_bytes(kv_src20);
  const size_t idx_k_slot_off20 = static_cast<size_t>(slot) * idx_k_slot_bytes(kv_src20);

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

  static const int lf_ring_want = []() {
    const char* e = std::getenv("DSV41_LF_RING_N");
    return (e && *e) ? std::clamp(std::atoi(e), 16, 192) : 32;
  }();
  const int ring_n = expert_cache_.acquire_prefill_ring(lf_ring_want, /*prefer_pool=*/1);
  htr::HrxBuffer sb_moe_h_slice, sb_moe_out_slice;
  if (use_big_moe) {
    sb_moe_h_slice   = arena.alias_slice(off_sb_mh,   kBigMoeHBytes);
    sb_moe_out_slice = arena.alias_slice(off_sb_mout, kBigMoeOutBytes);
  }
  const htr::HrxBuffer& lf_moe_h   = use_big_moe ? sb_moe_h_slice   : b_moe_h_;
  const htr::HrxBuffer& lf_moe_out = use_big_moe ? sb_moe_out_slice : b_moe_out_;
  const size_t max_batch_pairs = std::min<size_t>({
      use_big_moe ? kBigPairs : (static_cast<size_t>(max_t_) * K),
      lf_moe_h.size() / (static_cast<size_t>(Config::MOE_INTER_SIZE) * sizeof(uint16_t)),
      lf_moe_out.size() / (static_cast<size_t>(D) * sizeof(uint16_t)),
      b_k3p_ssl_.size() / sizeof(int32_t),
  });
  int yoco_prewarm_cursor = 0;
  int yoco_prewarm_b_cursor = 0;
  static const bool no_early_yoco_pw = !env_flag_enabled("DSV41_EARLY_YOCO_PW");

  std::fprintf(stderr, "[LayerFirstPrefill] slot=%d rem=%d super_block=%d ub=%d ring=%d scratch=%.1f MiB\n",
               slot, rem_total, sb_max, ub, ring_n, static_cast<double>(need_bytes) / (1024.0 * 1024.0));

  for (int sb_pos = prefix_len; sb_pos < T; ) {
    if (cancelled && cancelled->load(std::memory_order_relaxed)) {
      ctx_->sync();
      st.cur_pos = sb_pos;
      return true;
    }
    const int S = std::min(sb_max, T - sb_pos);
    const bool has_inline_enc_ckpt =
        (out_enc_win20 != nullptr && enc_checkpoint_pos > sb_pos && enc_checkpoint_pos <= sb_pos + S);
    const size_t ckpt_wbytes = has_inline_enc_ckpt ? win_kv_slot_bytes() : 0u;
    const size_t ckpt_woff = static_cast<size_t>(slot) * ckpt_wbytes;
    if (has_inline_enc_ckpt) {
      out_enc_win20->num_layers = 20;
      out_enc_win20->data.resize(20u * ckpt_wbytes);
      out_enc_win20->dspark_layers = 0;
      out_enc_win20->dspark_data.clear();
    }

    // 0. Embed tokens [sb_pos .. sb_pos + S) into h_sb (micro-chunked) + record engram history
    if (engram_.ready() && !comp_ids.empty()) {
      st.engram_hist.insert(st.engram_hist.end(),
                            comp_ids.begin() + (sb_pos - comp_base),
                            comp_ids.begin() + (sb_pos + S - comp_base));
    } else {
      push_slot_engram_hist(slot, tokens + sb_pos, S);
    }
    static const bool no_lf_zerocopy = env_flag_enabled("DSV41_NO_LF_ZEROCOPY");
    if (!no_lf_zerocopy && arena.host_ptr() != nullptr) {
      // Zero-copy embed directly into host-mapped UMA arena (saves 19.7 GB/20L + 12 syncs!)
      ctx_->sync();
      auto* h_base = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(arena.host_ptr()) + off_h);
      weights_.embed().gather_hc_bf16(tokens + sb_pos, S, Config::HC_MULT, h_base);
      if (aux.vl_active && aux.vl_row_ptrs) {
        for (int t = 0; t < S; ++t) {
          const int p = sb_pos + t;
          if (p >= 0 && p < aux.vl_total_len && aux.vl_row_ptrs[p] != nullptr) {
            const uint16_t* row = aux.vl_row_ptrs[p];
            for (int m = 0; m < Config::HC_MULT; ++m) {
              std::memcpy(h_base + (static_cast<size_t>(t) * Config::HC_MULT + m) * D,
                          row, static_cast<size_t>(D) * sizeof(uint16_t));
            }
          }
        }
      }
    } else {
      for (int mc = 0; mc < S; mc += ub) {
        const int tc = std::min(ub, S - mc);
        weights_.embed().gather_hc_bf16(tokens + sb_pos + mc, tc, Config::HC_MULT,
                                        static_cast<uint16_t*>(b_h_.host_ptr()));
        if (aux.vl_active && aux.vl_row_ptrs) {
          auto* h_dst = static_cast<uint16_t*>(b_h_.host_ptr());
          for (int t = 0; t < tc; ++t) {
            const int p = sb_pos + mc + t;
            if (p >= 0 && p < aux.vl_total_len && aux.vl_row_ptrs[p] != nullptr) {
              const uint16_t* row = aux.vl_row_ptrs[p];
              for (int m = 0; m < Config::HC_MULT; ++m) {
                std::memcpy(h_dst + (static_cast<size_t>(t) * Config::HC_MULT + m) * D,
                            row, static_cast<size_t>(D) * sizeof(uint16_t));
              }
            }
          }
        }
        ctx_->copy_d2d(b_h_, 0, arena, off_h + static_cast<size_t>(mc) * kRowBytes,
                       static_cast<size_t>(tc) * kRowBytes);
        ctx_->sync(); // MUST complete D2D before next mc overwrites host-mapped b_h_!
      }
    }

    std::vector<int32_t> sb_topk_idx(static_cast<size_t>(S) * K);
    std::vector<float>   sb_topk_w(static_cast<size_t>(S) * K);
    std::vector<std::array<int64_t, 4>> tails_mc;

    const bool lf_prof = env_flag_enabled("DSV41_LF_PROF");
    if (LayerProf::get().enabled) LayerProf::get().reset(S);
    double p_sub1_ms = 0, p_hits_ms = 0, p_miss_wait_ms = 0, p_miss_gpu_ms = 0, p_sub3_ms = 0, p_l20_ms = 0;
    uint64_t p_tot_hits = 0, p_tot_misses = 0;
    auto lf_now = []() { return std::chrono::steady_clock::now(); };
    auto lf_ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    struct PairRef { int32_t tok; float w; };
    std::array<std::vector<PairRef>, E> exp_pairs;
    for (auto& v : exp_pairs) v.reserve(static_cast<size_t>((S * K) / E + 32));
    std::vector<int32_t> tok_map(static_cast<size_t>(S), -1);
    std::vector<int32_t> touched_toks; touched_toks.reserve(static_cast<size_t>(S));
    std::vector<std::array<int32_t, 6>> tok_pidx; tok_pidx.reserve(static_cast<size_t>(S));
    std::vector<std::array<float, 6>>   tok_pw;   tok_pw.reserve(static_cast<size_t>(S));
    std::vector<int32_t>                tok_pcnt; tok_pcnt.reserve(static_cast<size_t>(S));
    int cached_cids_pos = -1, cached_cids_tc = -1;
    static const bool no_lf_eng_ovl = env_flag_enabled("DSV41_NO_LF_ENGRAM_OVERLAP");
    int l14_pf_mc = 0;
    const int l14_pf_slice = std::min(1024, std::max(512, (S + 11) / 12));
    // Pre-build micro-chunk schedule for this super-block (respecting inline enc_checkpoint_pos split)
    struct McStep { int mc; int tc; bool hit_ckpt; };
    std::vector<McStep> mc_steps;
    for (int mc = 0; mc < S; ) {
      int tc = std::min(ub, S - mc);
      const int pos_mc = sb_pos + mc;
      const bool hit_ckpt = (has_inline_enc_ckpt && pos_mc < enc_checkpoint_pos && pos_mc + tc >= enc_checkpoint_pos);
      if (hit_ckpt) tc = enc_checkpoint_pos - pos_mc;
      mc_steps.push_back({mc, tc, hit_ckpt});
      mc += tc;
    }

    // Submit queued GPU dispatches periodically so the GPU starts executing mc 0 immediately
    // while the CPU queues mc 1..N (recovers ~2.3 s/24K of HRX queue-batching stall!).
    static const int lf_flush_every = []() {
      const char* e = std::getenv("DSV41_LF_FLUSH_EVERY");
      return (e && *e) ? std::max(0, std::atoi(e)) : 8;
    }();
    struct LfSubmitGuard {
      const htr::HrxContext& c;
      int n;
      LfSubmitGuard(const htr::HrxContext& ctx, int every) : c(ctx), n(every) { if (n > 0) c.set_flush_every(n); }
      ~LfSubmitGuard() { if (n > 0) c.set_flush_every(0); }
    } lf_submit(*ctx_, lf_flush_every);

    static const bool no_lf_fused_s3 = env_flag_enabled("DSV41_NO_LF_FUSED_S3");
    bool cur_layer_mhc_ready = false;

    // 1. Layer-First loop: ONE layer l = 0..19 at a time across ALL S tokens!
    for (int l = 0; l < 20; ++l) {
      if (cancelled && cancelled->load(std::memory_order_relaxed)) {
        aux.prefill_eng_in_override = nullptr;
        if (engram_.ready()) engram_.set_direct_outputs(nullptr, 0, nullptr, 0);
        ctx_->sync();
        st.cur_pos = sb_pos;
        return true;
      }
      const auto& lw = weights_.layer(l);
      const int ei = Config::engram_idx(l);
      const bool has_eng = (ei >= 0) && lw.has_engram && engram_.ready();
      const bool use_eng_pingpong = !no_lf_eng_ovl && has_eng && !comp_ids.empty() &&
                                    b_eng_in_.host_ptr() != nullptr && aux.b_eng_in_l14.host_ptr() != nullptr;

      // Wave 5C: Overlap Engram cold NVMe reads with NVMe-idle sub1_attn_sh GPU windows!
      // - During L0 sub1_attn_sh: warm L1's first micro-chunk into lru_[0]
      // - During L2..L13 sub1_attn_sh (12 NVMe-idle windows): warm all S tokens of L14 into lru_[1] (~54 MiB LM4)
      if (!no_lf_eng_ovl && engram_.ready() && !comp_ids.empty()) {
        if (l == 0 && weights_.layer(1).has_engram && !mc_steps.empty()) {
          const int l0_pf_n = std::min(1024, mc_steps[0].tc);
          build_tails(sb_pos, l0_pf_n, tails_mc);
          engram_.prefetch_layer_hint(0, tails_mc.data(), l0_pf_n);
        } else if (l >= 2 && l <= 13 && weights_.layer(14).has_engram && l14_pf_mc < S) {
          const int slen = std::min(l14_pf_slice, S - l14_pf_mc);
          build_tails(sb_pos + l14_pf_mc, slen, tails_mc);
          if (engram_.prefetch_layer_hint(1, tails_mc.data(), slen)) {
            l14_pf_mc += slen;
          }
        }
      }

      htr::HrxBuffer* eng_bufs[2] = { &b_eng_in_, &aux.b_eng_in_l14 };
      auto start_eng_step = [&](int step_i, int buf_idx) {
        auto* dst = static_cast<uint16_t*>(eng_bufs[buf_idx]->host_ptr());
        const size_t cap = eng_bufs[buf_idx]->size() / sizeof(uint16_t);
        engram_.set_direct_outputs(dst, cap, dst, cap);
        build_tails(sb_pos + mc_steps[static_cast<size_t>(step_i)].mc,
                    mc_steps[static_cast<size_t>(step_i)].tc, tails_mc);
        engram_.start_read_batch_layer_async(ei, tails_mc.data(),
                                             mc_steps[static_cast<size_t>(step_i)].tc);
      };

      // Overlap Pool B (L25..L39, 100% disjoint from Pool A L0..L19!) prewarm with NVMe-idle sub1_attn_sh GPU windows!
      if (!no_early_yoco_pw && sb_pos + S == T && l >= 2 && !has_eng && expert_cache_.free_slots_b() > 512) {
        expert_cache_.set_prefill_bg_mode(true);
        expert_cache_.prefetch_yoco_tail_batch(yoco_prewarm_b_cursor, 256, 512, /*pool_b_only=*/true);
      }
      auto t_s1_0 = lf_now();
      if (use_eng_pingpong && !mc_steps.empty()) {
        start_eng_step(0, 0);
      }
      std::vector<HtrExpertReq> early_ring_inflight;
      std::array<uint8_t, E> early_ring_le{};
      int n_early_ring = 0;
      // Sub-pass 1: Attention + Shared Expert + Router TopK across micro-chunks mc = 0..S
      for (size_t si = 0; si < mc_steps.size(); ++si) {
        const int mc = mc_steps[si].mc;
        const int tc = mc_steps[si].tc;
        const int pos_mc = sb_pos + mc;
        const bool hit_enc_ckpt = mc_steps[si].hit_ckpt;
        if (use_eng_pingpong) {
          const int cur_b = static_cast<int>(si & 1u);
          const int nxt_b = cur_b ^ 1;
          ctx_->flush(); // Keep prior mc GPU work running in parallel while waiting for cur mc Engram!
          const auto& rows_bf16 = engram_.wait_and_get(ei);
          if (!engram_.last_used_direct(ei)) {
            std::memcpy(eng_bufs[cur_b]->host_ptr(), rows_bf16.data(), rows_bf16.size() * sizeof(uint16_t));
          }
          if (si + 1 < mc_steps.size()) {
            // Ensure GPU has finished reading eng_bufs[nxt_b] (from si - 1) before worker overwrites it.
            // On cold L1/L14, si - 1 GPU already finished during wait_and_get(si), so sync is ~0 ms!
            if (si > 0) ctx_->sync();
            start_eng_step(static_cast<int>(si + 1), nxt_b);
          }
          aux.prefill_eng_in_override = eng_bufs[cur_b];
        } else if (has_eng && !comp_ids.empty()) {
          build_tails(pos_mc, tc, tails_mc);
          engram_.set_direct_outputs(
              static_cast<uint16_t*>(b_eng_in_.host_ptr()), b_eng_in_.size() / sizeof(uint16_t),
              static_cast<uint16_t*>(aux.b_eng_in_l14.host_ptr()), aux.b_eng_in_l14.size() / sizeof(uint16_t));
          engram_.start_read_batch_layer_async(ei, tails_mc.data(), tc);
        }
        // Prepare causal cids for cr=2 only when this layer uses cr=2 (and skip redundant CPU refills!)
        const int cr_l = Config::compress_ratio(l);
        aux.prefill_cids_cr2_ready = false;
        aux.prefill_cids_cr1_ready = false;
        const int comp_len2 = (pos_mc + tc) / 2;
        if (cr_l == 2 && comp_len2 > 0 && comp_len2 <= Config::INDEX_TOPK && aux.b_prefill_cids_cr2) {
          if (cached_cids_pos != pos_mc || cached_cids_tc != tc) {
            static const bool no_gpu_cids = env_flag_enabled("DSV41_NO_LF_GPU_CIDS");
            if (!no_gpu_cids && aux.has_w6_fill_cids) {
              hrx_buffer_ref_t crefs[1] = {aux.b_prefill_cids_cr2.ref(0)};
              struct __attribute__((packed)) CF { int32_t tail_t, tail_start, comp_len, cr; } cf{tc, pos_mc, comp_len2, 2};
              ctx_->dispatch(aux.mod_w6_graph_utils, "dsv41_fill_causal_cids_loom",
                             static_cast<uint32_t>((comp_len2 + 255) / 256), static_cast<uint32_t>(tc), 1u,
                             crefs, 1, &cf, sizeof(cf), 256u, 1u, 1u);
            } else if (aux.b_prefill_cids_cr2.host_ptr()) {
              ctx_->sync();
              auto* cids = static_cast<int32_t*>(aux.b_prefill_cids_cr2.host_ptr());
              for (int t = 0; t < tc; ++t) {
                const int clen = std::min(comp_len2, (pos_mc + t + 1) / 2);
                int32_t* row = cids + static_cast<size_t>(t) * comp_len2;
                for (int j = 0; j < comp_len2; ++j) row[j] = (j < clen) ? j : -1;
              }
            }
            cached_cids_pos = pos_mc;
            cached_cids_tc = tc;
          }
          aux.prefill_cids_cr2_ready = true;
        }
        const bool need_cids_save = (cr_l > 0 && comp_len2 > Config::INDEX_TOPK);
        const bool use_zc = !no_lf_zerocopy && ((mc & 1) == 0);
        if (use_zc) {
          // Zero-copy Sub-pass 1: run forward_layer_slot directly on arena super-block slices!
          // Eliminates ~53 GB of copy_d2d + 1,920 SDMA blits across 20 layers at 24.7K!
          struct BufSwapGuard {
            htr::HrxBuffer* ptr;
            htr::HrxBuffer saved;
            BufSwapGuard(htr::HrxBuffer& target, htr::HrxBuffer slice)
                : ptr(&target), saved(std::move(target)) { target = std::move(slice); }
            ~BufSwapGuard() { if (ptr) *ptr = std::move(saved); }
          };
          BufSwapGuard g_h(b_h_, arena.alias_slice(off_h + static_cast<size_t>(mc) * kRowBytes, static_cast<size_t>(tc) * kRowBytes));
          BufSwapGuard g_pre(b_mhc_pre_, arena.alias_slice(off_pre + static_cast<size_t>(mc) * kPreBytes, static_cast<size_t>(tc) * kPreBytes));
          BufSwapGuard g_post(b_mhc_post_, arena.alias_slice(off_post + static_cast<size_t>(mc) * kPostBytes, static_cast<size_t>(tc) * kPostBytes));
          BufSwapGuard g_comb(b_mhc_comb_, arena.alias_slice(off_comb + static_cast<size_t>(mc) * kCombBytes, static_cast<size_t>(tc) * kCombBytes));
          BufSwapGuard g_acc(b_ffn_acc_, arena.alias_slice(off_acc + static_cast<size_t>(mc) * kAccBytes, static_cast<size_t>(tc) * kAccBytes));
          BufSwapGuard g_tidx(b_topk_idx_, arena.alias_slice(off_tidx + static_cast<size_t>(mc) * kTopkIdxBytes, static_cast<size_t>(tc) * kTopkIdxBytes));
          BufSwapGuard g_tw(b_topk_w_, arena.alias_slice(off_tw + static_cast<size_t>(mc) * kTopkWBytes, static_cast<size_t>(tc) * kTopkWBytes));
          std::optional<BufSwapGuard> g_cids;
          if (need_cids_save) {
            g_cids.emplace(b_comp_idxs_, arena.alias_slice(off_cids + static_cast<size_t>(mc) * kCidsBytes, static_cast<size_t>(tc) * kCidsBytes));
          }
          std::optional<BufSwapGuard> g_pre_next;
          htr::HrxBuffer sl_ax;
          if (cur_layer_mhc_ready) {
            g_pre_next.emplace(b_mhc_pre_next_, arena.alias_slice(off_pre_next + static_cast<size_t>(mc) * kPreBytes, static_cast<size_t>(tc) * kPreBytes));
            sl_ax = arena.alias_slice(off_x + static_cast<size_t>(mc) * kXBytes, static_cast<size_t>(tc) * kXBytes);
            aux.lf_attn_mhc_pre_ready = true;
            aux.lf_attn_x_override = &sl_ax;
          }
          aux.lf_moe_xrot_dst = &arena;
          aux.lf_moe_xrot_off = off_x + static_cast<size_t>(mc) * kXBytes;
          aux.lf_moe_xrot_done = false;
          forward_layer_slot(slot, l, tc, pos_mc, /*use_engram_stage=*/false, {},
                             /*skip_l20_comp_write=*/false, /*stop_before_moe=*/true);
          aux.lf_attn_mhc_pre_ready = false;
          aux.lf_attn_x_override = nullptr;
          aux.prefill_eng_in_override = nullptr;
          aux.lf_moe_xrot_dst = nullptr;
          if (!aux.lf_moe_xrot_done) {
            htr_.rht128_bf16(*ctx_, arena, off_x + static_cast<size_t>(mc) * kXBytes,
                             b_x_, 0, lw.moe.w13.su, 0, tc, D, /*out_f16=*/true);
          }
        } else {
          ctx_->copy_d2d(arena, off_h + static_cast<size_t>(mc) * kRowBytes,
                         b_h_, 0, static_cast<size_t>(tc) * kRowBytes);
          if (l > 0) {
            ctx_->copy_d2d(arena, off_pre + static_cast<size_t>(mc) * kPreBytes,
                           b_mhc_pre_, 0, static_cast<size_t>(tc) * kPreBytes);
          }
          if (need_cids_save && !Config::is_index_source(l)) {
            ctx_->copy_d2d(arena, off_cids + static_cast<size_t>(mc) * kCidsBytes,
                           b_comp_idxs_, 0, static_cast<size_t>(tc) * kCidsBytes);
          }
          forward_layer_slot(slot, l, tc, pos_mc, /*use_engram_stage=*/false, {},
                             /*skip_l20_comp_write=*/false, /*stop_before_moe=*/true);
          aux.prefill_eng_in_override = nullptr;
          if (need_cids_save && Config::is_index_source(l)) {
            ctx_->copy_d2d(b_comp_idxs_, 0, arena, off_cids + static_cast<size_t>(mc) * kCidsBytes,
                           static_cast<size_t>(tc) * kCidsBytes);
          }

          // Save per-token state to super-block scratch + in-place RHT128(b_x_ -> F16) into x_sb!
          ctx_->copy_d2d(b_h_, 0, arena, off_h + static_cast<size_t>(mc) * kRowBytes,
                         static_cast<size_t>(tc) * kRowBytes);
          ctx_->copy_d2d(b_mhc_pre_, 0, arena, off_pre + static_cast<size_t>(mc) * kPreBytes,
                         static_cast<size_t>(tc) * kPreBytes);
          ctx_->copy_d2d(b_mhc_post_, 0, arena, off_post + static_cast<size_t>(mc) * kPostBytes,
                         static_cast<size_t>(tc) * kPostBytes);
          ctx_->copy_d2d(b_mhc_comb_, 0, arena, off_comb + static_cast<size_t>(mc) * kCombBytes,
                         static_cast<size_t>(tc) * kCombBytes);
          ctx_->copy_d2d(b_ffn_acc_, 0, arena, off_acc + static_cast<size_t>(mc) * kAccBytes,
                         static_cast<size_t>(tc) * kAccBytes);
          htr_.rht128_bf16(*ctx_, arena, off_x + static_cast<size_t>(mc) * kXBytes,
                           b_x_, 0, lw.moe.w13.su, 0, tc, D, /*out_f16=*/true);
          ctx_->copy_d2d(b_topk_idx_, 0, arena, off_tidx + static_cast<size_t>(mc) * kTopkIdxBytes,
                         static_cast<size_t>(tc) * kTopkIdxBytes);
          ctx_->copy_d2d(b_topk_w_, 0, arena, off_tw + static_cast<size_t>(mc) * kTopkWBytes,
                         static_cast<size_t>(tc) * kTopkWBytes);
        }
        if (hit_enc_ckpt) {
          ctx_->sync();
          std::memcpy(out_enc_win20->data.data() + static_cast<size_t>(l) * ckpt_wbytes,
                      static_cast<const uint8_t*>(win_kv_pool_[static_cast<size_t>(l)].host_ptr()) + ckpt_woff,
                      ckpt_wbytes);
        } else if (has_eng && !use_eng_pingpong) {
          ctx_->sync(); // Engram direct output buffer b_eng_in_ is reused by next mc!
        }

      }
      if (!has_eng || use_eng_pingpong) ctx_->sync();
      if (has_eng) engram_.set_direct_outputs(nullptr, 0, nullptr, 0);
      std::memcpy(sb_topk_idx.data(),
                  static_cast<const uint8_t*>(arena.host_ptr()) + off_tidx,
                  static_cast<size_t>(S) * kTopkIdxBytes);
      std::memcpy(sb_topk_w.data(),
                  static_cast<const uint8_t*>(arena.host_ptr()) + off_tw,
                  static_cast<size_t>(S) * kTopkWBytes);

      if (lf_prof) p_sub1_ms += lf_ms(t_s1_0, lf_now());
      // Sub-pass 2: Layer-First Routed MoE across ALL S tokens (each expert read <= ONCE!)
      for (auto& v : exp_pairs) v.clear();
      for (int t = 0; t < S; ++t) {
        for (int k = 0; k < K; ++k) {
          const int le = sb_topk_idx[static_cast<size_t>(t) * K + k];
          if (le >= 0 && le < E) {
            exp_pairs[static_cast<size_t>(le)].push_back({t, sb_topk_w[static_cast<size_t>(t) * K + k]});
          }
        }
      }
      std::vector<int> active_gids;
      std::vector<float> active_utils;
      active_gids.reserve(E);
      active_utils.reserve(E);
      for (int le = 0; le < E; ++le) {
        if (!exp_pairs[static_cast<size_t>(le)].empty()) {
          active_gids.push_back(l * E + le);
          active_utils.push_back(static_cast<float>(exp_pairs[static_cast<size_t>(le)].size()));
        }
      }

      std::vector<HtrExpertReq> hit_reqs;
      std::vector<int> miss_gids;
      expert_cache_.partition_prefill_layer(l, active_gids, hit_reqs, miss_gids, &active_utils);

      // Slice view of xrot_sb (`F16 [S, 5120]`) inside arena
      auto b_xrot_sb = arena.alias_slice(off_x, static_cast<size_t>(S) * kXBytes);

      // Execute a subset of resident experts in compact batches (sum(pairs) <= max_batch_pairs)
      // and deterministically scatter-add into ffn_acc_sb (`F32 [S, 5120]`).

      auto run_sb_expert_batch = [&](const std::vector<int>& local_eids) {
        const int max_grps = static_cast<int>(b_k3p_grp_e_.size() / sizeof(int32_t));
        size_t pos = 0;
        int pair_off = 0;
        while (pos < local_eids.size()) {
          auto* ge   = static_cast<int32_t*>(b_k3p_grp_e_.host_ptr());
          auto* goff = static_cast<int32_t*>(b_k3p_grp_off_.host_ptr());
          auto* gcnt = static_cast<int32_t*>(b_k3p_grp_cnt_.host_ptr());
          auto* ssl  = static_cast<int32_t*>(b_k3p_ssl_.host_ptr());
          auto* stk  = static_cast<int32_t*>(b_k3p_stk_.host_ptr());
          auto* ngrp = static_cast<int32_t*>(b_k3p_ngrp_.host_ptr());

          int ng = 0;
          int cur_p = 0;
          int min_c = 1000000;
          int max_c = 0;
          touched_toks.clear();
          tok_pidx.clear();
          tok_pw.clear();
          tok_pcnt.clear();

          // Split every expert strictly into <=256-token sub-groups (hard upper bound of fused256/g256)
          // while packing up to max_batch_pairs pairs and max_grps sub-groups per GPU dispatch.
          while (pos < local_eids.size() && ng < max_grps && static_cast<size_t>(cur_p) < max_batch_pairs) {
            const int le = local_eids[pos];
            const auto& pv = exp_pairs[static_cast<size_t>(le)];
            const int cnt = static_cast<int>(pv.size());
            if (pair_off >= cnt) {
              pos++;
              pair_off = 0;
              continue;
            }
            const int rem_exp = cnt - pair_off;
            const int rem_buf = static_cast<int>(max_batch_pairs - static_cast<size_t>(cur_p));
            const int take = std::min(256, std::min(rem_exp, rem_buf));
            ge[ng] = le;
            goff[ng] = cur_p;
            gcnt[ng] = take;
            if (take < min_c) min_c = take;
            if (take > max_c) max_c = take;
            for (int j = 0; j < take; ++j) {
              const int32_t t = pv[static_cast<size_t>(pair_off + j)].tok;
              const float   w = pv[static_cast<size_t>(pair_off + j)].w;
              ssl[cur_p] = cur_p; // compact row index into b_moe_h_ / b_moe_out_!
              stk[cur_p] = t;     // token index into b_xrot_sb[0..S)!
              int32_t ti = tok_map[static_cast<size_t>(t)];
              if (ti < 0) {
                ti = static_cast<int32_t>(touched_toks.size());
                tok_map[static_cast<size_t>(t)] = ti;
                touched_toks.push_back(t);
                tok_pidx.push_back({});
                tok_pw.push_back({});
                tok_pcnt.push_back(0);
              }
              int c = tok_pcnt[static_cast<size_t>(ti)];
              if (c < 6) {
                tok_pidx[static_cast<size_t>(ti)][static_cast<size_t>(c)] = cur_p;
                tok_pw[static_cast<size_t>(ti)][static_cast<size_t>(c)] = w;
                tok_pcnt[static_cast<size_t>(ti)] = c + 1;
              }
              cur_p++;
            }
            ng++;
            pair_off += take;
            if (pair_off >= cnt) {
              pos++;
              pair_off = 0;
            }
          }
          if (ng > 0) {
            *ngrp = ng;
            htr_.moe_k3p_prefill_groups(*ctx_, lw.moe, b_xrot_sb, lf_moe_h, lf_moe_out,
                                        b_k3p_grp_e_, b_k3p_grp_off_, b_k3p_grp_cnt_,
                                        b_k3p_ssl_, b_k3p_stk_, b_k3p_ngrp_,
                                        static_cast<uint32_t>(ng), max_c, Config::SWIGLU_LIMIT, min_c);
            ctx_->flush(); // overlap GPU k3p_moe_f16 with CPU scatter-add table packing!
            auto* stids = static_cast<int32_t*>(b_k3p_sc_tok_ids_.host_ptr());
            auto* stoff = static_cast<int32_t*>(b_k3p_sc_tok_off_.host_ptr());
            auto* stcnt = static_cast<int32_t*>(b_k3p_sc_tok_cnt_.host_ptr());
            auto* spidx = static_cast<int32_t*>(b_k3p_sc_pair_idx_.host_ptr());
            auto* spw   = static_cast<float*>(b_k3p_sc_pair_w_.host_ptr());
            int sc_cur = 0;
            const int nt = static_cast<int>(touched_toks.size());
            for (int i = 0; i < nt; ++i) {
              stids[i] = touched_toks[static_cast<size_t>(i)];
              stoff[i] = sc_cur;
              stcnt[i] = tok_pcnt[static_cast<size_t>(i)];
              for (int c = 0; c < stcnt[i]; ++c) {
                spidx[sc_cur] = tok_pidx[static_cast<size_t>(i)][static_cast<size_t>(c)];
                spw[sc_cur]   = tok_pw[static_cast<size_t>(i)][static_cast<size_t>(c)];
                sc_cur++;
              }
              tok_map[static_cast<size_t>(touched_toks[static_cast<size_t>(i)])] = -1;
            }
            ops_.k3p_scatter_add_bf16_to_f32(*ctx_, arena, off_acc, lf_moe_out,
                                             b_k3p_sc_tok_ids_, b_k3p_sc_tok_off_, b_k3p_sc_tok_cnt_,
                                             b_k3p_sc_pair_idx_, b_k3p_sc_pair_w_,
                                             nt, D, Config::ROUTED_SCALING_FACTOR);
            ctx_->sync();
          }
        }
      };

      // Filter out experts already streaming in early_ring_inflight[0..n_early_ring-1]
      if (n_early_ring > 0) {
        std::vector<int> rem_miss;
        rem_miss.reserve(miss_gids.size());
        for (int gid : miss_gids) {
          if (!early_ring_le[static_cast<size_t>(gid % E)]) rem_miss.push_back(gid);
        }
        miss_gids.swap(rem_miss);
      }
      expert_cache_.interleave_by_drive(miss_gids);
      // Drain any background Engram prefetch BEFORE starting MoE prefill ring O_DIRECT reads!
      // Prevents concurrent 8-thread 4 KiB random Engram + 128-QD 1 MiB MoE livelock on DRAMless NVMe.
      if (!miss_gids.empty() && engram_.ready()) {
        engram_.wait_idle();
      }
      // Submit remaining initial misses to 2x NVMe while GPU computes cached hits!
      std::vector<HtrExpertReq> ring_inflight = std::move(early_ring_inflight);
      size_t next_miss = 0;
      const size_t total_ring_misses = static_cast<size_t>(n_early_ring) + miss_gids.size();
      if (ring_n > 0 && total_ring_misses > 0) {
        if (static_cast<int>(ring_inflight.size()) < ring_n) ring_inflight.resize(static_cast<size_t>(ring_n));
        for (int r = n_early_ring; r < ring_n && next_miss < miss_gids.size(); ++r) {
          ring_inflight[static_cast<size_t>(r)] = expert_cache_.prefill_ring_submit(r, l, miss_gids[next_miss++]);
        }
      }

      if (lf_prof) { p_tot_hits += hit_reqs.size(); p_tot_misses += total_ring_misses; }
      if (!hit_reqs.empty()) {
        auto th0 = lf_now();
        std::vector<int> hit_locals;
        hit_locals.reserve(hit_reqs.size());
        for (const auto& r : hit_reqs) hit_locals.push_back(r.expert_id % E);
        std::sort(hit_locals.begin(), hit_locals.end(), [&](int a, int b) {
          return exp_pairs[static_cast<size_t>(a)].size() > exp_pairs[static_cast<size_t>(b)].size();
        });
        run_sb_expert_batch(hit_locals);
        expert_cache_.unpin_slots(hit_reqs);
        if (lf_prof) p_hits_ms += lf_ms(th0, lf_now());
      }

      if (total_ring_misses > 0) {
        if (ring_n > 0) {
          const int half = (ring_n >= 64) ? std::max(1, ring_n / 3) : std::max(1, ring_n / 4);
          size_t done_miss = 0;
          int head = 0;
          while (done_miss < total_ring_misses) {
            auto tw0 = lf_now();
            const int batch = static_cast<int>(std::min<size_t>(static_cast<size_t>(half), total_ring_misses - done_miss));
            std::vector<int> b_locals;
            b_locals.reserve(static_cast<size_t>(batch));
            for (int i = 0; i < batch; ++i) {
              int ridx = (head + i) % ring_n;
              const auto& req = ring_inflight[static_cast<size_t>(ridx)];
              expert_cache_.wait_all_ready(req.slot_id);
              expert_cache_.prefill_ring_publish_meta(ridx, req.expert_id);
              b_locals.push_back(req.expert_id % E);
            }
            auto tg0 = lf_now();
            if (lf_prof) p_miss_wait_ms += lf_ms(tw0, tg0);
            run_sb_expert_batch(b_locals);
            if (lf_prof) p_miss_gpu_ms += lf_ms(tg0, lf_now());
            for (int i = 0; i < batch; ++i) {
              int ridx = (head + i) % ring_n;
              const auto& req = ring_inflight[static_cast<size_t>(ridx)];
              const int le = req.expert_id % E;
              expert_cache_.promote_from_prefill_ring(
                  l, req.expert_id, ridx, static_cast<float>(exp_pairs[static_cast<size_t>(le)].size()));
              expert_cache_.prefill_ring_clear_meta(ridx, req.expert_id);
              if (next_miss < miss_gids.size()) {
                ring_inflight[static_cast<size_t>(ridx)] = expert_cache_.prefill_ring_submit(ridx, l, miss_gids[next_miss++]);
              }
            }
            head = (head + batch) % ring_n;
            done_miss += static_cast<size_t>(batch);
          }
        } else {
          for (size_t off = 0; off < miss_gids.size(); off += 16) {
            int nb = static_cast<int>(std::min<size_t>(16, miss_gids.size() - off));
            std::vector<HtrExpertReq> reqs;
            expert_cache_.request_layer_into(l, miss_gids.data() + off, nb, nullptr, 0, true, nullptr, reqs, nullptr);
            std::vector<int> locals;
            for (const auto& r : reqs) {
              expert_cache_.wait_all_ready(r.slot_id);
              locals.push_back(r.expert_id % E);
            }
            run_sb_expert_batch(locals);
            expert_cache_.unpin_slots(reqs);
          }
        }
      }

      // During encoder layers (L6..L19) when NVMe has idle headroom, prewarm hot L20..L39 experts
      // so the 128-token YOCO CED tail hits cache instead of blocking on Pool B SSD misses!
      if (sb_pos + S == T) {
        if (!no_early_yoco_pw) {
          if (total_ring_misses <= 32 && expert_cache_.free_slots_b() > 512) {
            expert_cache_.set_prefill_bg_mode(true);
            expert_cache_.prefetch_yoco_tail_batch(yoco_prewarm_b_cursor, 256, 512, /*pool_b_only=*/true);
          }
          if ((l >= 14 && total_ring_misses <= 32) || l >= 16) {
            expert_cache_.set_prefill_bg_mode(true);
            const int batch_n = (total_ring_misses <= 32) ? 64 : 24;
            expert_cache_.prefetch_yoco_tail_batch(yoco_prewarm_cursor, batch_n, 64, /*pool_b_only=*/false);
          }
        } else if ((l >= 6 && total_ring_misses <= 32) || l >= 15) {
          expert_cache_.set_prefill_bg_mode(true);
          const int batch_n = (total_ring_misses <= 32 && l >= 6) ? 64 : 24;
          expert_cache_.prefetch_yoco_tail_batch(yoco_prewarm_cursor, batch_n, 64, /*pool_b_only=*/false);
        }
      }

      auto ts3_0 = lf_now();
      // Sub-pass 3: Zero-copy fused Post-FFN mHC + next layer attn mixes + MALL-hot pre_rmsnorm!
      {
        auto sl_h    = arena.alias_slice(off_h,    static_cast<size_t>(S) * kRowBytes);
        auto sl_acc  = arena.alias_slice(off_acc,  static_cast<size_t>(S) * kAccBytes);
        auto sl_post = arena.alias_slice(off_post, static_cast<size_t>(S) * kPostBytes);
        auto sl_comb = arena.alias_slice(off_comb, static_cast<size_t>(S) * kCombBytes);
        bool all_mc_even = true;
        for (const auto& ms : mc_steps) { if (ms.mc & 1) { all_mc_even = false; break; } }
        const bool can_fuse_s3 = !no_lf_zerocopy && !no_lf_fused_s3 && all_mc_even &&
                                 (l + 1 < 20) && (Config::engram_idx(l + 1) < 0) &&
                                 fused_mhc_enabled(ops_) &&
                                 ops_.can_mhc_post_mixes_pre_chunked(S, D, weights_.layer(l + 1).hc_attn_fn);
        if (can_fuse_s3) {
          const auto& nlw = weights_.layer(l + 1);
          auto sl_pre      = arena.alias_slice(off_pre,      static_cast<size_t>(S) * kPreBytes);
          auto sl_pre_next = arena.alias_slice(off_pre_next, static_cast<size_t>(S) * kPreBytes);
          auto sl_x        = arena.alias_slice(off_x,        static_cast<size_t>(S) * kXBytes);
          ops_.mhc_post_mixes_pre_rmsnorm_chunked(
              *ctx_, sl_h, sl_pre_next, sl_post, sl_comb,
              b_mhc_pmix_, b_mhc_pss_,
              sl_acc, sl_h, sl_post, sl_comb,
              nlw.hc_attn_fn, nlw.hc_attn_scale, nlw.hc_attn_base,
              sl_x, nlw.attn_norm,
              S, D, Config::RMS_EPS, Config::HC_EPS, Config::HC_SINKHORN_ITERS,
              /*sub_is_f32=*/true, nullptr, nullptr, 1.5f, &sl_pre);
          cur_layer_mhc_ready = true;
        } else {
          ops_.mhc_post_f32(*ctx_, sl_h, sl_acc, sl_h, sl_post, sl_comb, S, D);
          cur_layer_mhc_ready = false;
        }
      }
      ctx_->sync();
      if (lf_prof) p_sub3_ms += lf_ms(ts3_0, lf_now());
    } // end layer l = 0..19
    auto tl20_0 = lf_now();

    expert_cache_.set_prefill_bg_mode(false);

    // 2. Run L20 compressor ONLY across micro-chunks mc = 0..S
    for (int mc = 0; mc < S; mc += ub) {
      const int tc = std::min(ub, S - mc);
      const int pos_mc = sb_pos + mc;
      auto sl_h20   = arena.alias_slice(off_h   + static_cast<size_t>(mc) * kRowBytes, static_cast<size_t>(tc) * kRowBytes);
      auto sl_pre20 = arena.alias_slice(off_pre + static_cast<size_t>(mc) * kPreBytes, static_cast<size_t>(tc) * kPreBytes);
      ops_.mhc_pre_rmsnorm(*ctx_, b_x_, sl_h20, sl_pre20, lw20.attn_norm, tc, D, Config::RMS_EPS);
      if (lw20.has_compressor) {
        ops_.bf16_linear(*ctx_, b_comp_lat_, 0, b_x_, 0, lw20.comp_wkv, 0, tc, HD, D, true);
        ops_.rmsnorm(*ctx_, b_comp_lat_, 0, b_comp_lat_, 0, lw20.comp_norm, tc, HD, Config::RMS_EPS);
        const int have = cached_entries(slot, pos_mc, tc, 1), first = pos_mc + have, fresh = tc - have;
        const size_t lat_off = static_cast<size_t>(have) * HD * sizeof(uint16_t);
        if (fresh > 0) {
          ops_.pack_nvfp4_kv(*ctx_, comp_kv_pool_[static_cast<size_t>(kv_src20)],
                             comp_slot_off20 + static_cast<size_t>(first) * Config::COMP_KV_SLOT_BYTES,
                             b_comp_lat_, lat_off, b_cos_[1], fresh, HD, first, 1);
        }
        if (lw20.has_indexer_kv && fresh > 0) {
          ops_.bf16_linear(*ctx_, b_idx_k_tmp_, 0, b_comp_lat_, lat_off, lw20.idx_wk, 0,
                           fresh, Config::INDEX_HEAD_DIM, HD, true);
          ops_.idx_k_norm_rope_pack_fp4(*ctx_, idx_k_pool_[static_cast<size_t>(kv_src20)],
                                        idx_k_slot_off20 + static_cast<size_t>(first) * Config::IDX_K_SLOT_BYTES,
                                        b_idx_k_tmp_, 0, lw20.idx_k_norm, b_cos_[1],
                                        fresh, first, 1, Config::RMS_EPS);
        }
      }
    }

    // 3. Stash trailing eff_ced_tail rows of L19 into b_ced_stash_h_ & b_ced_stash_pre_
    if (S >= eff_ced_tail) {
      ctx_->copy_d2d(arena, off_h + static_cast<size_t>(S - eff_ced_tail) * kRowBytes,
                     b_ced_stash_h_, 0, static_cast<size_t>(eff_ced_tail) * kRowBytes);
      ctx_->copy_d2d(arena, off_pre + static_cast<size_t>(S - eff_ced_tail) * kPreBytes,
                     b_ced_stash_pre_, 0, static_cast<size_t>(eff_ced_tail) * kPreBytes);
      ced_stash_len_ = eff_ced_tail;
    } else {
      const int keep = std::min(ced_stash_len_, eff_ced_tail - S);
      if (keep > 0) {
        ctx_->sync();
        auto* sp = static_cast<uint8_t*>(b_ced_stash_h_.host_ptr());
        std::memmove(sp, sp + static_cast<size_t>(ced_stash_len_ - keep) * kRowBytes,
                     static_cast<size_t>(keep) * kRowBytes);
        auto* pp = static_cast<uint8_t*>(b_ced_stash_pre_.host_ptr());
        std::memmove(pp, pp + static_cast<size_t>(ced_stash_len_ - keep) * kPreBytes,
                     static_cast<size_t>(keep) * kPreBytes);
      }
      ctx_->copy_d2d(arena, off_h, b_ced_stash_h_, static_cast<size_t>(keep) * kRowBytes,
                     static_cast<size_t>(S) * kRowBytes);
      ctx_->copy_d2d(arena, off_pre, b_ced_stash_pre_, static_cast<size_t>(keep) * kPreBytes,
                     static_cast<size_t>(S) * kPreBytes);
      ced_stash_len_ = keep + S;
    }
    ctx_->sync();

    if (lf_prof) {
      p_l20_ms += lf_ms(tl20_0, lf_now());
      std::fprintf(stderr,
                   "[LF_PROF S=%d] sub1_attn_sh=%.0fms hits_gpu=%.0fms miss_wait=%.0fms miss_gpu=%.0fms sub3_mhc=%.0fms l20_comp=%.0fms | experts hits=%lu misses=%lu\n",
                   S, p_sub1_ms, p_hits_ms, p_miss_wait_ms, p_miss_gpu_ms, p_sub3_ms, p_l20_ms,
                   (unsigned long)p_tot_hits, (unsigned long)p_tot_misses);
    }
    st.cur_pos = sb_pos + S;
    // Note: out_enc_win20 (L0..L19) is captured inline per-layer above at exact pos == enc_checkpoint_pos!
    sb_pos += S;
  }

  return true;
}

}  // namespace dsv41
