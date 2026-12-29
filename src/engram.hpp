#pragma once
#include "dsv41_config.hpp"
#include "nvme_io_arbiter.hpp"
#ifdef DSV41_HAS_CHECKPOINT_INDEX
#include "safetensors.hpp"
#endif

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace dsv41 {

// Exact DeepSeek-V4.1 Engram N-gram hash state + ple_gather_v25-inspired SSD reader:
// - Auto-detects LM4_G32_FP16 (144 B/row, 1 contiguous read/row) via
//   <model_dir>/engram_ssd/engram_meta.json, or falls back to upstream FP8+E8M0 safetensors
// - Disjoint per-layer O(1) bounded hot-row BF16 LRU caches (zero cross-layer lock contention,
//   512 MiB default = 256 MiB / 524,288 rows per layer, MADV_NOHUGEPAGE, zero heap churn)
// - In-batch deduplication of identical row_ids via flat open-addressed scratch table
// - Two dedicated per-layer io_uring workers (li=0: L1, li=1: L14) with hybrid scheduling:
//   * n < kParallelMaxN (latency-bound): launch both in parallel at t=0 (2xQD=128)
//   * n >= kParallelMaxN (BW-bound prefill): L1-priority solo QD=256, chaining L14 solo QD=256
//     immediately after L1 completes so L14 overlaps behind GPU layers L1..L13
// - Persistent per-worker io_uring (SINGLE_ISSUER | DEFER_TASKRUN, QD=128/layer dual (256 combined) / 256 solo, RWF_DONTCACHE
//   with pread fallback) batched SSD reads
// - Precomputed LM4[-8..7] & IEEE FP16->FP32 LUTs (and E4M3 & E8M0 LUTs for FP8 path)
class EngramReader {
 public:
  static constexpr uint64_t kLm4RowBytes = 144;
  static constexpr int kLm4Groups = Config::ENGRAM_HEAD_DIM / 32; // 8
  static constexpr int kParallelMaxN = 128; // DSV41_ENGRAM_PAR_MAX_N override

  EngramReader() = default;
  ~EngramReader();
  EngramReader(const EngramReader&) = delete;
  EngramReader& operator=(const EngramReader&) = delete;

#ifdef DSV41_HAS_CHECKPOINT_INDEX
  bool init(const CheckpointIndex& ckpt, const std::string& meta_bin_path,
            size_t lru_cache_mib = 256);
#endif
  // Initialize directly from a model directory (auto-detects LM4_G32_FP16 in engram_ssd/
  // or falls back to FP8+E8M0 safetensors via model.safetensors.index.json).
  bool init_dir(const std::string& model_dir, const std::string& meta_bin_path,
                size_t lru_cache_mib = 256);

  void shutdown();
  bool ready() const { return ready_; }
  bool is_lm4() const { return is_lm4_; }
  uint64_t table_rows(int li) const {
    return (li >= 0 && li < 2) ? tables_[li].num_rows : 0;
  }

  // Optional Phase 2 NVMe I/O arbiter: marks active Engram demand reads per physical drive
  // so MoE streaming yields speculative reads during Engram bursts. Zero-cost when nullptr.
  void set_io_arbiter(NvmeIoArbiter* arb) {
    io_arbiter_ = arb;
    io_drive_id_[0] = (arb && tables_[0].valid && tables_[0].fd_w >= 0)
                          ? arb->register_fd(tables_[0].fd_w) : -1;
    io_drive_id_[1] = (arb && tables_[1].valid && tables_[1].fd_w >= 0)
                          ? arb->register_fd(tables_[1].fd_w) : -1;
  }

  // Decode one raw 144-byte LM4_G32_FP16 row into 256 BF16 elements (RNE).
  // Safe to call after init_dir() / init() (or after init_luts()).
  void decode_lm4_row_bf16(const uint8_t* raw, uint16_t* dst) const;

  void reset_history() { history_.clear(); }
  void rollback(int n) {
    if (n > 0 && static_cast<size_t>(n) <= history_.size()) {
      history_.resize(history_.size() - static_cast<size_t>(n));
    }
  }
  void push_tokens(const int32_t* tokens, int n);

  // Start async SSD reads for the last `n` tokens in history across both Engram layers.
  void start_read_async(int n);

  // Start async SSD reads for a specific span [end_hist_len - n .. end_hist_len) & optional single layer (0 or 1).
  void start_read_span_async(int end_hist_len, int n, int only_li = -1);

  // Zero-contamination per-branch 4-gram tail Engram reads for Best-of-N
  int64_t compress_token(int32_t tid) const;
  std::array<int64_t, 4> current_tail4() const;
  // tails[b] = {cur_cid, prev1_cid, prev2_cid, prev3_cid} (-1 = start-of-seq / DEAD)
  void start_read_batch_tails_async(const std::array<int64_t, 4>* tails, int B);
  // Single-layer batch read (li in {0=L1, 1=L14}) for Layer-First prefill: avoids reading both tables twice!
  void start_read_batch_layer_async(int li, const std::array<int64_t, 4>* tails, int B);

  // Non-blocking next-chunk LRU warm hint. Skips silently if either worker is busy
  // or a worker error is pending; does not touch stage_bf16_ or wait_and_get outputs.
  void prefetch_hint(const std::array<int64_t, 4>* tails, int B);
  // Non-blocking single-layer (li in {0=L1, 1=L14}) LRU warm hint. Returns true if dispatched.
  bool prefetch_layer_hint(int li, const std::array<int64_t, 4>* tails, int B);
  // Wait until all in-flight Engram demand and prefetch worker jobs complete (prevents NVMe contention with MoE ring).
  void wait_idle();
  bool is_idle() const;

  // Step 9D: Queue next chunk's LRU prefetch to auto-chain immediately when the current
  // chunk's L1+L14 data reads finish (overlapping through L14..L19 + L20comp).
  void queue_next_prefetch(const std::array<int64_t, 4>* tails, int B);

  // Wait ONLY for engram layer index `li` (0 or 1) and return dequantized BF16 rows [n, 24 * 256].
  // Zero-copy direct-write targets (optional): when set and n*24*256 <= cap_elems,
  // worker writes decoded BF16 rows directly into caller's UMA buffer (skips 48 MiB memcpy).
  void set_direct_outputs(uint16_t* l1_dst, size_t l1_cap_elems,
                          uint16_t* l14_dst, size_t l14_cap_elems);
  bool last_used_direct(int li) const {
    return (li >= 0 && li < 2) ? used_direct_[li] : false;
  }

  const std::vector<uint16_t>& wait_and_get(int li);

  // Reclaim large prefill staging buffers (~486 MiB) once prefill completes.
  void shrink_staging();

  void set_strict_odirect(bool strict) { ple_strict_odirect_ = strict; }
  bool strict_odirect() const { return ple_strict_odirect_; }
  size_t lru_cap_rows(int li) const { return (li >= 0 && li < 2) ? static_cast<size_t>(lru_[li].cap) : 0; }
  size_t lru_win_cap_rows(int li) const { return (li >= 0 && li < 2) ? static_cast<size_t>(lru_[li].win_cap) : 0; }
  size_t lru_row_bytes(int li) const { return (li >= 0 && li < 2) ? lru_[li].row_bytes : 0; }
  bool lru_is_packed_lm4(int li) const { return (li >= 0 && li < 2) ? lru_[li].packed_lm4 : false; }
  bool lru_is_wtinylfu(int li) const { return (li >= 0 && li < 2) ? lru_[li].use_wtinylfu : false; }
  size_t lru_data_bytes(int li) const { return (li >= 0 && li < 2) ? lru_[li].data_bytes : 0; }
  size_t lru_total_bytes(int li) const {
    if (li < 0 || li >= 2) return 0;
    const auto& l = lru_[li];
    return l.data_bytes + l.keys.size() * sizeof(uint64_t) +
           l.prev.size() * sizeof(uint32_t) + l.next.size() * sizeof(uint32_t) +
           l.ht_slot.size() * sizeof(uint32_t) + l.in_win.size() * sizeof(uint8_t) +
           l.cms.size() * sizeof(uint8_t);
  }
  size_t bounce_slot_bytes() const { return bounce_slot_bytes_; }
  size_t stage_capacity_elems(int li) const { return (li >= 0 && li < 2) ? stage_bf16_[li].capacity() : 0; }

  uint64_t lru_hits() const { return stat_hits_.load(std::memory_order_acquire); }
  uint64_t lru_misses() const { return stat_misses_.load(std::memory_order_acquire); }
  uint64_t batch_dedups() const { return stat_dedups_.load(std::memory_order_acquire); }
  uint64_t wtinylfu_promotes() const { return stat_wtinylfu_promotes_.load(std::memory_order_acquire); }
  uint64_t wtinylfu_rejects() const { return stat_wtinylfu_rejects_.load(std::memory_order_acquire); }

 private:
  static constexpr uint32_t kNil = 0xffffffffu;

  struct TableDisk {
    int fd_w = -1;
    uint64_t off_w = 0;
    int fd_s = -1;
    uint64_t off_s = 0;
    uint64_t num_rows = 0;
    bool is_lm4 = false;
    bool is_direct = false;
    bool valid = false;
  };

  struct UringCtx {
    int fd = -1;
    void* sq_ptr = nullptr;
    void* cq_ptr = nullptr;
    void* sqe_ptr = nullptr;
    size_t sq_sz = 0;
    size_t cq_sz = 0;
    size_t sqe_sz = 0;
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    void* sqes = nullptr;
    void* cqes = nullptr;
    bool ok = false;
  };

  struct LayerLru {
    static constexpr int kCmsDepth = 4;
    uint32_t cap = 0;
    uint32_t used = 0;
    uint32_t head = kNil; // Main MRU (or sole LRU MRU when !use_wtinylfu)
    uint32_t tail = kNil; // Main LRU
    uint32_t win_cap = 0;
    uint32_t win_used = 0;
    uint32_t win_head = kNil; // Window MRU (W-TinyLFU)
    uint32_t win_tail = kNil; // Window LRU (W-TinyLFU)
    uint32_t ht_mask = 0;
    size_t row_bytes = 0; // 144 B (packed LM4) or 512 B (BF16)
    bool packed_lm4 = false;
    bool use_wtinylfu = false;
    uint8_t* data = nullptr; // [cap * row_bytes] (mmap + MADV_NOHUGEPAGE)
    size_t data_bytes = 0;
    std::vector<uint64_t> keys;
    std::vector<uint32_t> prev;
    std::vector<uint32_t> next;
    std::vector<uint32_t> ht_slot; // open-addressed table: kNil = empty
    std::vector<uint8_t> in_win;   // 1 = slot in Window list, 0 = slot in Main list
    // 4-bit Count-Min Sketch (4 rows x W nibbles packed 2/byte) for W-TinyLFU admission
    uint32_t cms_mask = 0;
    uint64_t cms_ops = 0;
    uint64_t cms_reset_at = 0;
    std::vector<uint8_t> cms;
  };

  bool load_meta_and_start(const std::string& meta_bin_path, size_t lru_cache_mib);
  bool try_open_lm4_dir(const std::string& model_dir);
  bool try_open_fp8_dir(const std::string& model_dir);
  void close_owned_fds();

  void init_luts();
  void init_layer_lru(int li, size_t max_bytes, bool packed_lm4, bool use_wtinylfu, int win_pct);
  void free_layer_lru(int li);
  void init_lru(size_t cache_mib);
  void free_lru();
  void init_uring(int li);
  void free_uring(int li);

  void cms_inc(int li, uint64_t key);
  uint8_t cms_est(int li, uint64_t key) const;
  const uint8_t* lru_lookup_touch(int li, uint64_t key);
  uint8_t* lru_insert(int li, uint64_t key);

  void read_layer_rows(int li, int n, int hist_len, bool batch_mode, bool solo, bool prefetch_only = false);
  void worker_loop(int li);

  bool ready_ = false;
  bool is_lm4_ = false;
  bool ple_strict_odirect_ = true;
  int32_t pad_id_ = 0;
  std::vector<int32_t> token_map_; // [vocab_size]
  uint64_t primes_[2][24] = {};
  uint64_t offsets_[2][24] = {};
  uint64_t mult_[2][4] = {};
  TableDisk tables_[2];
  std::vector<int> owned_fds_;

  float e4m3_lut_[256] = {};
  float e8m0_lut_[256] = {};
  float lm4_lut_[16] = {};
  std::vector<float> f16_lut_; // [65536] exact IEEE binary16 -> binary32

  // Disjoint per-layer O(1) bounded hot-row BF16 LRU caches (accessed solely by worker_[li])
  LayerLru lru_[2];

  // Per-layer persistent io_uring + reusable scratch buffers (owned solely by worker_[li])
  UringCtx uring_[2]{};
  bool uring_dontcache_[2] = {true, true};
  bool worker_fixed_ok_[2] = {false, false};
  int worker_fixed_fd0_[2] = {-1, -1};
  int worker_fixed_fd1_[2] = {-1, -1};
  std::vector<uint64_t> row_ids_buf_[2];
  std::vector<uint8_t> raw_w_buf_[2];
  std::vector<uint8_t> raw_s_buf_[2];
  // Generation-stamped open-addressed in-batch dedup scratch (zero per-miss heap allocations)
  std::vector<uint64_t> dedup_keys_[2];
  std::vector<uint32_t> dedup_vals_[2];
  std::vector<uint32_t> dedup_tags_[2];
  uint32_t dedup_gen_[2] = {0, 0};

  std::vector<int64_t> history_;
  std::vector<int64_t> snap_hist_; // immutable while workers run
  std::vector<std::array<int64_t, 4>> snap_batch_tails_; // per-branch 4-gram tails
  std::vector<uint16_t> stage_bf16_[2]; // [n * 24 * 256]
  uint16_t* direct_dst_[2] = {nullptr, nullptr};
  size_t direct_cap_[2] = {0, 0};
  bool used_direct_[2] = {false, false};

  // Two dedicated per-layer worker threads with independent completion signaling
  mutable std::mutex mu_;
  std::condition_variable cv_req_[2];
  std::condition_variable cv_done_;
  std::thread worker_[2];
  bool stop_ = false;
  bool worker_ready_[2] = {false, false};
  uint64_t req_gen_[2] = {0, 0};
  uint64_t done_gen_[2] = {0, 0};
  uint64_t data_req_gen_[2] = {0, 0};
  uint64_t data_done_gen_[2] = {0, 0};
  std::vector<std::array<int64_t, 4>> queued_pf_tails_;
  int queued_pf_n_ = 0;
  bool has_queued_pf_ = false;
  int req_n_ = 0;
  int req_hist_len_ = 0;
  bool req_batch_mode_ = false;
  bool req_solo_ = false;
  bool req_prefetch_only_ = false;
  bool l14_deferred_ = false;
  int par_max_n_ = kParallelMaxN;
  std::string worker_err_[2];

  std::atomic<uint64_t> stat_hits_{0};
  std::atomic<uint64_t> stat_misses_{0};
  std::atomic<uint64_t> stat_dedups_{0};
  std::atomic<uint64_t> stat_nowait_{0};
  std::atomic<uint64_t> stat_uring_{0};
  std::atomic<uint64_t> stat_wtinylfu_promotes_{0};
  std::atomic<uint64_t> stat_wtinylfu_rejects_{0};

  // Multi-ring parallel cold SSD I/O + LM4 decode pool (DeepInfer #5 / Pillar 4D).
  static constexpr int kMaxIoSub = 16;
  struct ReadOp {
    int fd = -1;
    uint8_t* dst = nullptr;
    uint32_t len = 0;
    uint64_t off = 0;
  };
  void init_uring_ctx(UringCtx& u);
  void free_uring_ctx(UringCtx& u);
  struct HitCopy {
    size_t dst_pos;
    const uint8_t* src;
  };
  void register_fixed_ring(UringCtx& u, uint8_t* bounce_buf, size_t bounce_bytes,
                           bool& fixed_ok, int& fixed_fd0, int& fixed_fd1);
  void exec_uring_slice(UringCtx& u, bool& dontcache, bool is_direct,
                        uint8_t* bounce_buf, const ReadOp* ops, size_t n, uint32_t target_qd,
                        bool fixed_ok = false, int fixed_fd0 = -1, int fixed_fd1 = -1,
                        std::atomic<size_t>* work_cursor = nullptr);
  void init_sub_pool();
  void stop_sub_pool();
  void sub_worker_loop(int ti);
  void run_sub_parallel(int n_active, int mode, bool is_direct, const ReadOp* ops, size_t n_ops,
                        const uint8_t* raw_w, const uint64_t* first_pos,
                        uint16_t* const* slot_ptrs, uint16_t* stage,
                        const HitCopy* hits, size_t nm, bool packed_lm4_hits = false);

  static constexpr size_t kDirectBounceSlots = 256;
  static constexpr size_t kDirectBounceSlotBytesCoal = 16384;
  static constexpr size_t kDirectBounceSlotBytesDirect = 4096;
  size_t bounce_slot_bytes_ = kDirectBounceSlotBytesDirect;
  uint8_t* worker_bounce_[2] = {nullptr, nullptr};
  uint8_t* sub_bounce_[kMaxIoSub] = {};
  std::atomic<size_t> sub_cursor_{0};

  int io_sub_threads_ = 4;
  int io_read_threads_ = 4;
  UringCtx sub_uring_[kMaxIoSub]{};
  bool sub_dontcache_[kMaxIoSub]{};
  bool sub_fixed_ok_[kMaxIoSub]{};
  int sub_fixed_fd0_[kMaxIoSub]{};
  int sub_fixed_fd1_[kMaxIoSub]{};
  std::thread sub_worker_[kMaxIoSub];
  std::mutex sub_exec_mu_;
  std::mutex sub_mu_;
  std::condition_variable sub_cv_go_;
  std::condition_variable sub_cv_done_;
  bool sub_stop_ = false;
  int sub_ready_cnt_ = 0;
  uint64_t sub_gen_ = 0;
  int sub_done_cnt_ = 0;
  int sub_active_ = 0;
  int sub_mode_ = 0; // 0=read, 1=decode_lm4(slots+optional out), 2=copy_or_decode_hits
  bool sub_is_direct_ = false;
  bool sub_packed_lm4_hits_ = false;
  const ReadOp* sub_ops_ = nullptr;
  size_t sub_n_ops_ = 0;
  const uint8_t* sub_raw_w_ = nullptr;
  const uint64_t* sub_first_pos_ = nullptr;
  uint16_t* const* sub_slot_ptrs_ = nullptr;
  uint16_t* sub_stage_ = nullptr;
  const HitCopy* sub_hits_ = nullptr;
  size_t sub_nm_ = 0;
  std::string sub_err_[kMaxIoSub];
  NvmeIoArbiter* io_arbiter_ = nullptr;
  int io_drive_id_[2] = {-1, -1};
};

}  // namespace dsv41
