#pragma once

#include "dsv41_config.hpp"
#include "hrx_ctx.hpp"
#include "htr_w11_kernels.hpp"
#include "k3p_packed_format.hpp"
#include "nvme_io_arbiter.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace dsv41 {

struct HtrExpertCacheStats {
  uint64_t demand_hits = 0;
  uint64_t demand_misses = 0;
  uint64_t pool_a_misses = 0;
  uint64_t pool_b_misses = 0;
  uint64_t pred_hits = 0;
  uint64_t pred_promoted = 0;
  uint64_t pred_canceled = 0;
  uint64_t pred_abandoned = 0;
  uint64_t pred_demoted = 0;
  uint64_t bytes_demand = 0;
  uint64_t bytes_pred = 0;
  uint64_t bytes_bg = 0;
  double blocked_ms = 0.0;
};

struct HtrSlotTimeline {
  uint64_t t_queued_ns = 0;
  uint64_t t_submit_ns = 0;
  uint64_t t_first_cqe_ns = 0;
  uint64_t t_gu_done_ns = 0;
  uint64_t t_all_done_ns = 0;
  uint64_t t_drv0_done_ns = 0;
  uint64_t t_drv1_done_ns = 0;
  uint32_t drv0_bytes = 0;
  uint32_t drv1_bytes = 0;
  int32_t expert_id = -1;
};

struct HtrExpertReq {
  int expert_id = -1;       // global id = layer * 384 + local_e
  int slot_id = -1;
  uint64_t w13_byte_off = 0;
  uint64_t w2_byte_off = 0;
  bool already_ready = false;
};

// Two-pool exact UMA SSD-streaming cache for DeepSeek-V4.1-Flash 3.125 bpw (K3Plus).
// - Pool A (K3/K3, 25 layers): exact 12.65625 MiB slots (w13=8.4375 MiB | w2=4.21875 MiB)
// - Pool B (K3/K4, 15 layers): exact 14.06250 MiB slots (w13=8.4375 MiB | w2=5.62500 MiB)
// - Single contiguous mmap(MADV_NOHUGEPAGE) imported ONCE via HrxContext::import_buffer()
// - Zero-ABI-change integration: updates each layer's resident meta[e,0]=byte_off/4 and meta[e,1]=info
// - Hard non-zero evicted sentinel: meta[e,0]=UINT64_MAX, meta[e,1]=0 (k4=0)
// - Raw Linux io_uring O_DIRECT (QD=64, IORING_REGISTER_FILES, demand > pred > bg, per-drive NvmeIoArbiter)
// - 2Q/ARC adaptive eviction + A1out ghost ring + SpecMD cyclic layer distance + warm backbone persistence
// - Borrowed in-place prefill ring & super-block scratch (0 B extra UMA) + post-prefill replay_warm_pass()
class HtrExpertCache {
 public:
  struct Options {
    double cache_gib = 0.0;       // 0 = auto-size from MemAvailable - headroom_gib
    double headroom_gib = 6.0;    // OS/transient safety margin when cache_gib == 0
    float pool_a_frac = 0.57f;    // Fraction of cache bytes assigned to Pool A (K3/K3)
    int num_slots_a = 0;          // Optional explicit Pool A slot override (tests)
    int num_slots_b = 0;          // Optional explicit Pool B slot override (tests)
    int io_qd = 64;
    int pred_max_inflight = 2;    // auto-scaled: 1 on 1x NVMe, 2 on 2x+ NVMe (override via DSV41_PRED_MAX_INFLIGHT)
    int bg_max_inflight = 2;
    float use_decay = 0.99f;
    std::vector<std::string> packed_dirs;
    bool allow_raw_fallback = false; // Allow raw safetensors O_DIRECT + CPU repack if packed_dirs empty
    int load_layers = Config::NUM_LAYERS;
  };

  HtrExpertCache();
  ~HtrExpertCache();
  HtrExpertCache(const HtrExpertCache&) = delete;
  HtrExpertCache& operator=(const HtrExpertCache&) = delete;

  // Initializes the two-pool arena, imports into HRX, opens packed stripes (or raw safetensors),
  // and launches the io_uring background worker thread.
  void init(const htr::HrxContext& ctx,
            const std::string& model_dir,
            const Options& opts,
            NvmeIoArbiter* arbiter = nullptr);

  // Attaches each layer's resident GPU-mapped meta[E,2] buffers so HtrExpertCache atomically
  // writes valid word_off/info on land and K3P_EVICTED_WORD_OFF/0 on eviction!
  void attach_layer_meta(int layer, uint64_t* w13_meta_u64, uint64_t* w2_meta_u64,
                         const std::vector<uint64_t>& w13_orig_info,
                         const std::vector<uint64_t>& w2_orig_info);

  void shutdown();

  // Imported single GPU-visible UMA arena buffer (aliased by every layer's qweight_pool).
  const htr::HrxBuffer& arena_buffer() const { return arena_buf_; }
  uint8_t* arena_base() const { return base_; }
  size_t arena_bytes() const { return total_bytes_; }
  int num_slots() const { return num_slots_; }
  int num_slots_a() const { return num_slots_a_; }
  int num_slots_b() const { return num_slots_b_; }
  int num_stripes() const { return num_stripes_; }
  bool using_packed() const { return used_packed_; }

  bool has_expert_on_disk(int expert_id) const;
  bool is_cached_or_loading(int expert_id) const;
  uint8_t expert_pool_id(int expert_id) const;
  int expert_slot(int expert_id) const;

  // Decode / verify demand request (fuses unpinning previous layer under the same mutex).
  void request_layer_into(int layer,
                          const int* expert_ids, int n_experts,
                          const int* credit_experts, int n_credits,
                          bool is_prefill,
                          const uint8_t* demote_new,
                          std::vector<HtrExpertReq>& out,
                          std::vector<HtrExpertReq>* unpin_prev = nullptr);

  // Zero-miss lock-free/fast pin attempt for a layer's unique routed experts.
  // Returns true iff ALL experts are already Landed and pinned; on false, leaves none pinned.
  bool try_pin_layer_all(const int* expert_ids, int n_experts, std::vector<HtrExpertReq>& out);

  // Wait for w13 (GU) vs full expert (w13 + w2) readiness.
  bool is_gu_ready(int slot_id) const;
  bool is_all_ready(int slot_id) const;
  void wait_gu_ready(int slot_id);
  void wait_all_ready(int slot_id);
  void unpin_slots(const std::vector<HtrExpertReq>& reqs);

  // Speculative & background prefetching
  void prefetch_layer(int next_layer, const std::vector<int>& expert_ids,
                      int max_add = 2, int max_active_jobs = 6);
  int prune_layer_preds(int next_layer, const std::vector<int>& keep_ids);
  int prune_layer_preds_ex(int cur_layer, const int* keep_ids, int n_keep);
  void prefetch_background(const std::vector<int>& expert_ids, int free_reserve = -1);
  int prefetch_yoco_tail_batch(int& cursor_idx, int max_experts, int free_reserve = 64, bool pool_b_only = false);
  int free_slots_b() const;
  void cancel_pending_bg();
  int pending_bg_pieces() const;
  bool demand_nvme_idle() const { return demand_pending_pieces_.load(std::memory_order_relaxed) == 0; }
  int pending_demand_pieces() const;
  void set_prefill_bg_mode(bool on) { prefill_bg_mode_.store(on, std::memory_order_release); }

  // 2Q/ARC epoch, decay, warm-set save/restore
  void step_decay(int steps = 1, int step_misses = -1);
  void begin_prefill_epoch();
  void begin_decode_turn() { begin_prefill_epoch(); }
  bool is_quiescent() const;

  // Save/load hot 2Q Am backbone across runs
  size_t save_hot_experts(const std::string& path, int max_count = 0) const;
  size_t preload_hot_experts(const std::string& path, int max_count = 0);

  // Snapshot top hot decode experts before a long prefill, and restore them after prefill!
  std::vector<int> snapshot_hot_decode_experts(int max_count = 2048) const;
  size_t replay_warm_pass(const std::vector<int>& hot_experts);

  // Layer-First super-block scratch borrowing (0 B extra UMA, borrows contiguous Pool A tail)
  bool acquire_super_block_scratch(size_t want_bytes, size_t& out_byte_off);
  void release_super_block_scratch();

  // Borrowed in-place prefill ring (0 B extra UMA) + hit/miss partitioning + O(1) zero-copy promote
  void partition_prefill_layer(int layer,
                               const std::vector<int>& expert_ids,
                               std::vector<HtrExpertReq>& out_hits,
                               std::vector<int>& out_misses,
                               const std::vector<float>* utilities = nullptr,
                               bool count_misses = true);
  void sort_by_disk_offset(std::vector<int>& expert_ids) const;
  int acquire_prefill_ring(int want_slots = 32, int prefer_pool = 1);
  void release_prefill_ring();
  HtrExpertReq prefill_ring_submit(int ring_idx, int layer, int expert_id);
  // Publishes ring_slot into layer meta for GPU execution of the current miss batch, and clears after!
  void prefill_ring_publish_meta(int ring_idx, int expert_id);
  void prefill_ring_clear_meta(int ring_idx, int expert_id);
  // Reorder expert IDs to strictly alternate across NVMe drives (stripe 0 / 1 / ...) and ascending offset.
  void interleave_by_drive(std::vector<int>& gids) const;
  bool promote_from_prefill_ring(int cur_layer, int expert_id, int ring_idx, float utility);

  // Force eviction of a specific unpinned expert (for coherence unit testing!)
  bool force_evict_expert(int expert_id);

  // Assert every expert in `expert_ids` has valid non-evicted meta (word_off != UINT64_MAX && k4 != 0).
  void assert_meta_valid(int layer, const int* local_eids, int n) const;

  HtrExpertCacheStats stats() const;
  void reset_stats();
  bool timeline_enabled() const { return timeline_enabled_; }
  HtrSlotTimeline get_slot_timeline(int slot_id) const;

 private:
  static constexpr int kMaxExperts = Config::NUM_LAYERS * Config::N_ROUTED_EXPERTS; // 15,360
  static constexpr int kA1OutCap = 2800;

  enum class SlotState : uint8_t {
    Free = 0,
    LoadingDemand = 1,
    LoadingPred = 2,
    LoadingBg = 3,
    Landed = 4,
    Abandoning = 5,
  };

  struct DiskLoc {
    int fd = -1;
    int fixed_idx = -1;
    int drive_id = 0;
    int fd2 = -1;
    int fixed_idx2 = -1;
    int drive_id2 = 0;
    bool intra_striped = false;
    uint8_t pool_id = 0;       // 0 = Pool A (K3/K3), 1 = Pool B (K3/K4)
    uint8_t w13_k4 = 12;
    uint8_t w2_k4 = 12;
    uint64_t w13_file_off = 0;
    uint64_t w2_file_off = 0;
    uint64_t w13_file_off2 = 0;
    uint64_t w2_file_off2 = 0;
    uint32_t w13_bytes = 0;
    uint32_t w2_bytes = 0;
    uint32_t w13_s0_bytes = 0;
    uint32_t w2_s0_bytes = 0;
    uint64_t w13_info = 0;
    uint64_t w2_info = 0;
    bool is_raw_safetensors = false;
    bool valid = false;
  };

  struct Job;
  struct Piece {
    int slot_id = -1;
    int fd = -1;
    int fixed_idx = -1;
    int drive_id = 0;
    uint64_t file_off = 0;
    uint32_t len = 0;
    uint8_t* dst = nullptr;
    uint8_t mat_group = 0; // 0 = w13 (GU), 1 = w2 (Down)
    uint8_t prio = 0;      // 0 = demand, 1 = pred, 2 = bg
    uint16_t piece_id = 0;
    bool needs_raw_repack = false;
    uint32_t raw_lead_trim = 0;
    uint32_t raw_actual_bytes = 0;
    int raw_k4 = 12;
    std::shared_ptr<Job> job;
  };

  struct Job {
    int expert_id = -1;
    int layer = -1;
    int slot_id = -1;
    uint8_t prio = 0;
    bool is_ring = false;
    std::atomic<int> gu_left{0};
    std::atomic<int> total_left{0};
    std::atomic<int> inflight{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> abandoned{false};
    std::deque<Piece> unsent;
  };

  struct Slot {
    size_t byte_off = 0;
    uint8_t pool_id = 0; // 0 = Pool A, 1 = Pool B
    int expert_id = -1;
    SlotState state = SlotState::Free;
    int pin_count = 0;
    uint64_t lru_tick = 0;
    float use_count = 0.0f;
    uint32_t hit_count = 0;
    uint64_t last_prompt_id = 0;
    bool promoted = false;
    bool demoted = false;
    bool is_pred_landed = false;
    uint8_t s3_q = 0;       // 0=none, 1=Small, 2=Main, 3=Demoted
    uint8_t s3_freq = 0;    // 2-bit saturating CLOCK counter [0..3]
    uint32_t s3_gen = 0;    // generation counter for O(1) lazy deque invalidation
    std::shared_ptr<Job> job;
  };

  struct S3Entry {
    int sid = -1;
    uint32_t gen = 0;
  };

  struct LayerMetaBinding {
    uint64_t* w13_meta = nullptr;
    uint64_t* w2_meta = nullptr;
    std::vector<uint64_t> w13_orig_info;
    std::vector<uint64_t> w2_orig_info;
  };

  void publish_meta_w13_locked(int slot_id, int expert_id);
  void publish_meta_w2_locked(int slot_id, int expert_id);
  void clear_meta_evicted_locked(int expert_id);

  void build_pieces_locked(int slot_id, int expert_id, int layer, uint8_t prio,
                           const std::shared_ptr<Job>& job);
  int alloc_slot_locked(uint8_t pool_id, bool is_prefill, bool allow_evict_am,
                        int max_evict_layer, bool protect_cur_prompt, float new_utility,
                        int cur_layer);
  void free_slot_locked(int slot_id);
  void record_a1out_locked(int eid);
  bool consume_a1out_locked(int eid);
  void s3_detach_locked(int sid);
  void s3_attach_locked(int sid, uint8_t q, uint8_t freq);
  void hyp_touch_locked(int sid, int eid, bool bump_freq);
  void s3_record_ghost_locked(uint8_t pool_id, int eid);
  bool s3_consume_ghost_locked(int eid);
  void seed_hot_l20_l39_from_routing_stats(const std::string& model_dir);

  inline int find_slot_locked(int eid) const {
    return (eid >= 0 && eid < kMaxExperts) ? expert_to_slot_[eid] : -1;
  }
  inline void set_slot_locked(int eid, int sid) {
    if (eid >= 0 && eid < kMaxExperts) {
      expert_to_slot_[eid] = sid;
      expert_resident_[eid].store(1u, std::memory_order_release);
    }
  }
  inline void clear_slot_if_match_locked(int eid, int sid) {
    if (eid >= 0 && eid < kMaxExperts && expert_to_slot_[eid] == sid) {
      expert_to_slot_[eid] = -1;
      expert_resident_[eid].store(0u, std::memory_order_release);
    }
  }

  void io_thread_main();

  Options opts_;
  NvmeIoArbiter* arbiter_ = nullptr;
  int num_stripes_ = 0;
  bool used_packed_ = false;

  std::vector<int> open_fds_;
  std::vector<int> fixed_fds_;
  std::vector<DiskLoc> disk_locs_;
  std::array<LayerMetaBinding, Config::NUM_LAYERS> layer_meta_{};

  uint8_t* base_ = nullptr;
  size_t total_bytes_ = 0;
  htr::HrxBuffer arena_buf_;
  int num_slots_a_ = 0;
  int num_slots_b_ = 0;
  int num_slots_ = 0;

  mutable std::mutex mu_;
  std::condition_variable cv_io_;
  std::condition_variable cv_wait_;

  std::vector<Slot> slots_;
  std::unique_ptr<std::atomic<uint8_t>[]> slot_ready_flags_;
  std::array<int, kMaxExperts> expert_to_slot_;
  std::array<std::atomic<uint8_t>, kMaxExperts> expert_resident_;
  std::vector<int> free_list_a_;
  std::vector<int> free_list_b_;
  std::array<std::vector<int>, Config::NUM_LAYERS> layer_preds_;

  std::array<int, kA1OutCap> a1out_ring_;
  std::array<uint8_t, kMaxExperts> a1out_present_;
  int a1out_pos_ = 0;
  float a1_target_frac_ = 0.20f;
  bool use_eb_hyp_ = true;
  bool use_s3fifo_ = false;
  float s3_small_frac_ = 0.16f;
  float hyp_prior_w_ = 0.5f;
  float hyp_decay_ = 0.9998f;
  float hyp_burst_decay_ = 0.940f;
  float hyp_ema_mpt_ = 8.0f;
  bool hyp_log_age_ = true;
  double hyp_scale_ = 1.0;
  int32_t hyp_step_ = 0;
  std::array<float, kMaxExperts> hyp_prior_{};
  std::array<float, kMaxExperts> hyp_global_freq_{};
  std::vector<float> hyp_slot_f_;
  std::vector<int32_t> hyp_slot_lt_;
  std::deque<S3Entry> s3_small_q_[2];
  std::deque<S3Entry> s3_main_q_[2];
  std::deque<S3Entry> s3_dem_q_[2];
  int s3_small_cnt_[2] = {0, 0};
  int s3_main_cnt_[2] = {0, 0};
  int s3_dem_cnt_[2] = {0, 0};
  std::deque<int> s3_ghost_q_[2];
  std::array<uint8_t, kMaxExperts> s3_ghost_set_{};
  uint64_t lru_clock_ = 0;
  float decay_scale_ = 1.0f;
  uint64_t cur_prompt_id_ = 0;

  // Super-block scratch borrow (contiguous tail of Pool A)
  bool sb_borrowed_ = false;
  int sb_borrow_begin_ = 0;
  int sb_borrow_end_ = 0;

  // Borrowed prefill ring (in-place Pool B slots, which fit BOTH Pool A and Pool B experts!)
  std::vector<int> borrowed_ring_sids_;
  std::vector<int> hot_l20_l39_order_;

  std::deque<Piece> demand_q_;
  std::deque<Piece> pred_q_;
  std::deque<Piece> bg_q_;
  std::atomic<int> demand_pending_pieces_{0};
  std::atomic<int> io_inflight_{0};
  std::atomic<bool> prefill_bg_mode_{false};
  bool stop_ = false;
  int wake_efd_ = -1;
  std::thread io_thread_;

  HtrExpertCacheStats stats_{};
  bool timeline_enabled_ = false;
  std::vector<HtrSlotTimeline> slot_tl_;
};

}  // namespace dsv41
