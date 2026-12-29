#pragma once

#include "dsv41_config.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

// Standalone zero-copy DSV4.1-Flash unified KV + Prefix Radix Cache (no ERNIE-5.5 deps).
// - Exact strides derived from dsv41::Config:
//     COMP_KV_SLOT_BYTES = 288 B (NVFP4 E2M1 + E4M3)
//     IDX_K_SLOT_BYTES   =  68 B (FP4 E2M1 + E8M0)
//     BMW_V2_BLOCK_BYTES = 272 B (64 slots/block)
// - Block-128 physical page (KvPage128) = exact 115,280 B (112.58 KiB/pg):
//     3x cr=2 pools (L2, L8, L14): 64 slots/pg each
//     1x cr=1 pool  (L20):        128 slots/pg
// - Zero-copy refcounted page handles (KvPageHandle): active requests pin pages (refcount >= 1);
//   finished requests unpin pages (refcount == 0) so they remain warm in the radix DAG until
//   reused (0 B copied) or evicted in O(1) LRU order.
// - Optional NVMe Tier-2 uses O_DIRECT + raw io_uring (READ_FIXED/WRITE_FIXED with O_DIRECT
//   READ/WRITE and pread/pwrite fallbacks — ZERO std::fopen/setvbuf/fwrite/fread, ZERO page cache)
//   with a single 4 KiB-aligned staging buffer, 4 KiB-aligned SSE4.2 CRC32C header, and pages
//   padded to 29 * 4096 = 118,784 B on disk.

inline constexpr size_t kPrefixBlockSize = 128;
inline constexpr size_t kCompKvSlotBytes = Config::COMP_KV_SLOT_BYTES;  // 288 B
inline constexpr size_t kIdxKSlotBytes = Config::IDX_K_SLOT_BYTES;      //  68 B
inline constexpr size_t kBmwV2BlockBytes = 272;
inline constexpr size_t kCr2SlotsPerPage = kPrefixBlockSize / 2;        //  64
inline constexpr size_t kCr1SlotsPerPage = kPrefixBlockSize;            // 128
inline constexpr size_t kNumCr2Pools = 3;                               // L2, L8, L14
inline constexpr size_t kNilPageId = 0xffffffffu;

inline constexpr size_t kPageRawKvBytes =
    kNumCr2Pools * kCr2SlotsPerPage * (kCompKvSlotBytes + kIdxKSlotBytes) +
    kCr1SlotsPerPage * (kCompKvSlotBytes + kIdxKSlotBytes);  // 113,920 B
inline constexpr size_t kPageBmwBytes =
    (kNumCr2Pools * 1 + 2) * kBmwV2BlockBytes;  // 1,360 B
inline constexpr size_t kKvPage128Bytes = kPageRawKvBytes + kPageBmwBytes;  // 115,280 B

inline constexpr size_t kDiskAlign = 4096;
inline constexpr size_t kDiskHeaderAlignedBytes = kDiskAlign;  // 4,096 B (holds one DiskHead)
inline constexpr size_t kDiskPagesPerFile = 128;  // 16K tokens, 14.5 MiB
inline constexpr size_t kDiskPagePaddedBytes =
    ((kKvPage128Bytes + kDiskAlign - 1) / kDiskAlign) * kDiskAlign;  // 118,784 B (29 * 4 KiB)

static_assert(kCompKvSlotBytes == 288, "DSV4.1 COMP_KV_SLOT_BYTES must be 288");
static_assert(kIdxKSlotBytes == 68, "DSV4.1 IDX_K_SLOT_BYTES must be 68");
static_assert(kKvPage128Bytes == 115280, "KvPage128 must be exact 115,280 B");
static_assert(kDiskPagePaddedBytes == 118784, "On-disk padded page must be exact 118,784 B");

struct alignas(16) KvPage128 {
  uint8_t comp_kv_cr2[kNumCr2Pools][kCr2SlotsPerPage][kCompKvSlotBytes];  // 55,296 B
  uint8_t comp_kv_cr1[kCr1SlotsPerPage][kCompKvSlotBytes];                // 36,864 B
  uint8_t idx_k_cr2[kNumCr2Pools][kCr2SlotsPerPage][kIdxKSlotBytes];      // 13,056 B
  uint8_t idx_k_cr1[kCr1SlotsPerPage][kIdxKSlotBytes];                    //  8,704 B
  uint8_t bmw_v2_cr2[kNumCr2Pools][kBmwV2BlockBytes];                     //    816 B
  uint8_t bmw_v2_cr1[2][kBmwV2BlockBytes];                                //    544 B
};
static_assert(sizeof(KvPage128) == 115280, "KvPage128 size mismatch");

struct PageMeta {
  static constexpr uint16_t kFlagSealed = 1u << 0;
  static constexpr uint16_t kFlagOnNvme = 1u << 1;
  static constexpr uint16_t kFlagDirty  = 1u << 2;

  uint64_t hash_lo = 0;          // BLAKE3-128 chained prefix digest (0 if unsealed)
  uint64_t hash_hi = 0;
  uint32_t parent_page = static_cast<uint32_t>(kNilPageId);
  uint32_t refcount = 0;         // active seqs pinning this page (0 = evictable prefix cache)
  uint64_t last_touch_tick = 0;
  int32_t  block_idx = -1;       // token_pos / 128
  uint16_t flags = 0;
  uint16_t reserved = 0;
};
static_assert(sizeof(PageMeta) == 40, "PageMeta must be exact 40 B");

struct BlockHash {
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool operator==(const BlockHash& o) const noexcept { return lo == o.lo && hi == o.hi; }
};

struct PrefixLookupResult {
  int cached_tokens = 0;            // multiple of 128 (0 on miss)
  bool from_disk = false;           // true if hit resides in NVMe Tier-2 (not all pages in RAM)
  std::vector<uint32_t> page_ids;   // populated (and unpinned unless pin=true) on RAM hit
};

struct PrefixCacheStats {
  uint64_t hash_updates = 0;
  uint64_t ram_hits = 0;
  uint64_t ram_hit_tokens = 0;
  uint64_t lookup_misses = 0;
  uint64_t blocks_reused = 0;
  uint64_t pages_allocated = 0;
  uint64_t pages_evicted = 0;
  uint64_t disk_restore_hits = 0;
  uint64_t disk_restore_bytes = 0;
  uint64_t disk_saves = 0;
  uint64_t disk_save_bytes = 0;
  uint64_t disk_crc_failures = 0;
  uint64_t disk_used_bytes = 0;
  uint64_t disk_entries = 0;
  uint64_t unique_pages = 0;
  uint64_t pinned_pages = 0;
  uint64_t free_pages = 0;
};

class Dsv41PrefixCache;

// Zero-copy RAII refcounted handle to a physical KvPage128 inside Dsv41PrefixCache.
class KvPageHandle {
 public:
  KvPageHandle() = default;
  KvPageHandle(Dsv41PrefixCache* owner, uint32_t page_id) noexcept
      : owner_(owner), page_id_(page_id) {}
  ~KvPageHandle();

  KvPageHandle(const KvPageHandle& o);
  KvPageHandle& operator=(const KvPageHandle& o);
  KvPageHandle(KvPageHandle&& o) noexcept;
  KvPageHandle& operator=(KvPageHandle&& o) noexcept;

  bool valid() const noexcept { return owner_ != nullptr && page_id_ != static_cast<uint32_t>(kNilPageId); }
  explicit operator bool() const noexcept { return valid(); }
  uint32_t id() const noexcept { return page_id_; }
  KvPage128* mutable_page() const noexcept;
  const KvPage128* page() const noexcept;
  void reset() noexcept;

 private:
  Dsv41PrefixCache* owner_ = nullptr;
  uint32_t page_id_ = static_cast<uint32_t>(kNilPageId);
};

// Hardware-accelerated SSE4.2 CRC32C (with portable fallback when SSE4.2 is disabled).
uint32_t crc32c_checksum(const void* data, size_t len, uint32_t init = 0) noexcept;

class Dsv41PrefixCache {
 public:
  static constexpr uint32_t kDiskVersion = 3;
  static constexpr uint32_t kStateVersion = 4;  // DSV4.1 COMP=288, IDX=68, BMW=272
  static constexpr size_t kDefaultStagingBytes = 4ULL * 1024 * 1024;  // 4 MiB aligned staging buffer
  static constexpr size_t kSlabPages = 145;  // ~16 MiB per slab (145 * 115,280 = 16.7 MiB)

  explicit Dsv41PrefixCache(size_t max_bytes = 0, uint64_t model_fingerprint = 0);
  ~Dsv41PrefixCache();

  Dsv41PrefixCache(const Dsv41PrefixCache&) = delete;
  Dsv41PrefixCache& operator=(const Dsv41PrefixCache&) = delete;

  bool enabled() const;
  size_t max_bytes() const;
  size_t max_pages() const;
  size_t used_bytes() const;
  size_t allocated_pages() const;
  size_t unique_sealed_pages() const;
  size_t num_entries() const;
  void set_max_bytes(size_t max_bytes);

  // --- Zero-copy unified KV+Prefix page pool API ---
  // Allocate a fresh unsealed page (refcount = 1). Evicts the oldest unpinned (refcount == 0)
  // sealed page if the pool is at max_pages(). Returns invalid handle if all pages are pinned
  // or max_pages() == 0.
  KvPageHandle allocate_page();
  KvPageHandle pin_page_handle(uint32_t page_id);
  bool pin_page(uint32_t page_id);
  void unpin_page(uint32_t page_id);

  KvPage128* page_ptr(uint32_t page_id) noexcept;
  const KvPage128* page_ptr(uint32_t page_id) const noexcept;
  PageMeta page_meta(uint32_t page_id) const;

  // Seal a filled 128-token page in place (zero copy) and register it in the radix DAG.
  // If an identical sealed page (same parent, block_idx, chained digest, and exact 128 tokens)
  // already exists, returns a handle to the existing page (dedup) and unpins the caller's duplicate.
  KvPageHandle seal_and_insert_page(KvPageHandle page,
                                    const int32_t* tokens_128,
                                    int32_t block_idx,
                                    uint32_t parent_page);

  // Batch insert a sequence of already-populated page handles (prefix_len = pages.size() * 128).
  // Replaces entries in `pages` with deduplicated handles on reuse.
  int insert_pages(const std::vector<int32_t>& prompt_ids,
                   int prefix_len,
                   std::vector<KvPageHandle>& pages);

  // Find longest cached Block-128 prefix length P (P % 128 == 0, P <= min(prompt.size()-1, max_prefix_len)).
  // Returns 0 on miss. Checks RAM radix DAG first; falls back to NVMe Tier-2 index if configured.
  int lookup_longest(const std::vector<int32_t>& prompt_ids, int max_prefix_len) const;

  // Extended lookup returning cached_tokens and (if pin==true on RAM hit) pinned handles.
  // When check_disk=true and NVMe Tier-2 holds a strictly longer prefix than RAM, returns from_disk=true.
  PrefixLookupResult lookup_longest_handles(const std::vector<int32_t>& prompt_ids,
                                            int max_prefix_len,
                                            std::vector<KvPageHandle>* out_pinned = nullptr,
                                            bool check_disk = true);

  // Return all prefix lengths on disk that have a window state and are <= min(prompt_ids.size()-1, max_prefix_len)
  // in descending order (longest first).
  std::vector<int> lookup_disk_candidates(const std::vector<int32_t>& prompt_ids,
                                          int max_prefix_len) const;

  // Tokens at the start of this prompt whose pages are all on disk, with or without a window state.
  int lookup_disk_pages(const std::vector<int32_t>& prompt_ids, int max_prefix_len) const;

  // --- NVMe Tier-2 (O_DIRECT + raw io_uring on 4 KiB-aligned staging buffer) ---
  bool configure_disk_tier(const std::string& dir,
                           size_t max_disk_bytes,
                           uint64_t model_fingerprint,
                           size_t staging_bytes = kDefaultStagingBytes);
  size_t disk_max_bytes() const;
  size_t disk_used_bytes() const;
  size_t disk_num_entries() const;
  bool disk_has_entry(const std::vector<int32_t>& prompt_ids, int prefix_len) const;
  bool disk_uring_ready() const;
  bool disk_fixed_buf_ready() const;

  // Save the prefix and the sliding-window state at its end. Blocks already on disk are not written again.
  bool save_pages_to_disk(const std::vector<int32_t>& prompt_ids,
                          int prefix_len,
                          const std::vector<const KvPage128*>& pages,
                          const void* boundary_data = nullptr,
                          size_t boundary_bytes = 0);

  // Hash of every block of the prefix, the same in every run. Names a window state in save_window_to_disk.
  std::vector<BlockHash> block_hashes(const std::vector<int32_t>& prompt_ids, int num_blocks) const;
  // Save the window state at the end of a prefix whose pages are on disk already.
  bool save_window_to_disk(int prefix_len, const BlockHash& digest, const void* data, size_t bytes);

  // Read blocks [first_block, prefix_len / 128) into `out_pages`, and the window state at prefix_len into `out_boundary`
  // if given. Checks the CRC of every page. A damaged or missing file is dropped, together with the files that need it,
  // and the call fails.
  bool restore_pages_from_disk(const std::vector<int32_t>& prompt_ids,
                               int prefix_len,
                               const std::vector<KvPage128*>& out_pages,
                               std::vector<uint8_t>* out_boundary = nullptr,
                               int first_block = 0);

  void clear();
  PrefixCacheStats stats() const;
  void reset_stats();

  // Test helpers
  void set_hash_mask_for_test(uint64_t mask);
  void set_strict_odirect_for_test(bool strict);

  // Pure static chained Block-128 BLAKE3-128 hashing (also usable by external callers/tests).
  static void hash_prefix_blocks(const int32_t* toks, int num_blocks, uint64_t epoch, uint64_t mask,
                                 std::vector<BlockHash>& out_hashes,
                                 std::atomic<uint64_t>* hash_counter = nullptr);
  static BlockHash hash_prefix_final(const int32_t* toks, int prefix_len, uint64_t epoch, uint64_t mask,
                                     std::atomic<uint64_t>* hash_counter = nullptr);

 private:
  friend class KvPageHandle;

  struct BlockKey {
    uint64_t epoch = 0;
    uint32_t state_version = kStateVersion;
    int32_t block_idx = 0;
    BlockHash digest;
    bool operator==(const BlockKey& o) const noexcept {
      return epoch == o.epoch && state_version == o.state_version &&
             block_idx == o.block_idx && digest == o.digest;
    }
  };
  struct BlockKeyHash {
    size_t operator()(const BlockKey& k) const noexcept {
      uint64_t h = k.digest.lo ^ (k.digest.hi * 0x9e3779b97f4a7c15ULL);
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.block_idx)) * 0xbf58476d1ce4e5b9ULL;
      h ^= k.epoch * 0x94d049bb133111ebULL;
      h ^= static_cast<uint64_t>(k.state_version) * 0x517cc1b727220a95ULL;
      return static_cast<size_t>(h ^ (h >> 32));
    }
  };

  struct DiskKey {
    int32_t prefix_len = 0;
    BlockHash digest;
    bool operator==(const DiskKey& o) const noexcept {
      return prefix_len == o.prefix_len && digest == o.digest;
    }
  };
  struct DiskKeyHash {
    size_t operator()(const DiskKey& k) const noexcept {
      uint64_t h = k.digest.lo ^ (k.digest.hi * 0x9e3779b97f4a7c15ULL);
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.prefix_len)) * 0xbf58476d1ce4e5b9ULL;
      return static_cast<size_t>(h ^ (h >> 32));
    }
  };

  struct DiskMeta {
    bool window = false;
    DiskKey key;                     // window: the block it belongs to; pages: the last block
    DiskKey parent;                  // block this file needs (prefix_len 0 = none)
    std::vector<BlockHash> digests;  // one per page
    std::string path;
    size_t file_bytes = 0;
  };
  using DiskIt = std::list<DiskMeta>::iterator;
  struct DiskLoc {
    DiskIt file;
    uint32_t page = 0;
  };

  struct SlotRec {
    PageMeta meta;
    std::array<int32_t, kPrefixBlockSize> tokens{};
    std::list<uint32_t>::iterator evict_it{};
    bool in_evict_lru = false;
    bool in_radix = false;
    bool allocated = false;
    BlockKey radix_key{};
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
    bool buf_registered = false;
  };

  struct IoSpan {
    uint64_t file_off = 0;
    uint32_t buf_off = 0;
    uint32_t len = 0;
  };

  KvPage128* page_ptr_unlocked(uint32_t page_id) const noexcept;
  bool grow_slab_locked();
  uint32_t evict_one_locked();
  void unlink_radix_locked(uint32_t page_id);
  void touch_evict_lru_locked(uint32_t page_id);
  void remove_evict_lru_locked(uint32_t page_id);
  void add_evict_lru_locked(uint32_t page_id);
  uint32_t find_radix_match_locked(const BlockKey& key,
                                   uint32_t parent_page,
                                   const int32_t* tokens_128) const;
  int lookup_ram_chain_locked(const std::vector<int32_t>& prompt_ids,
                              int max_prefix_len,
                              std::vector<uint32_t>* out_pages,
                              bool pin_pages);

  // Disk helpers
  static constexpr uint64_t kDiskEpoch = 0;
  bool ensure_disk_io_locked(size_t staging_bytes);
  void free_disk_io_locked();
  bool exec_disk_uring_spans_locked(int fd, bool is_write, const IoSpan* spans, size_t n);
  int open_disk_file(const std::string& path, int flags) const;
  bool write_disk_file_locked(DiskMeta meta, const KvPage128* const* pages, const void* window, size_t window_bytes);
  bool read_disk_pages_locked(const DiskMeta& meta, uint32_t first, uint32_t count, KvPage128* const* out);
  bool read_disk_window_locked(const DiskMeta& meta, std::vector<uint8_t>& out);
  void add_disk_file_locked(DiskMeta meta, bool newest);
  void remove_disk_file_locked(DiskIt it);
  void drop_disk_file_and_orphans_locked(DiskIt it);
  void drop_disk_orphans_locked();
  void touch_disk_chain_locked(DiskIt it, bool save_time);
  bool make_disk_room_locked(size_t needed, const DiskKey& keep);
  int disk_chain_blocks_locked(const std::vector<BlockHash>& hashes) const;
  std::vector<int> disk_prefixes_locked(const std::vector<int32_t>& prompt_ids, int max_prefix_len) const;
  std::string make_disk_path(const std::string& dir, const DiskMeta& meta) const;

  mutable std::mutex mu_;
  size_t max_bytes_ = 0;
  size_t max_pages_ = 0;
  uint64_t epoch_ = 1;
  uint64_t hash_mask_ = ~0ULL;
  uint64_t model_fp_ = 0;
  uint64_t tick_ = 1;

  // Slab storage: KvPage128* pointers stay stable across growth
  std::vector<std::unique_ptr<uint8_t, void (*)(void*)>> slabs_;
  std::vector<SlotRec> slots_;
  std::vector<uint32_t> free_list_;
  std::list<uint32_t> evict_lru_;  // MRU at front, LRU at back; contains ONLY unpinned sealed pages
  std::unordered_map<BlockKey, std::vector<uint32_t>, BlockKeyHash> radix_;
  std::map<int, size_t> ram_len_counts_;
  size_t unique_sealed_pages_ = 0;
  size_t pinned_pages_ = 0;

  // NVMe Tier-2 state
  mutable std::mutex disk_io_mu_;
  std::string disk_dir_;
  size_t disk_max_bytes_ = 0;
  size_t disk_used_bytes_ = 0;
  uint64_t disk_model_fp_ = 0;
  bool strict_odirect_ = true;
  // Newest first. A file is always ahead of the files that need it, so the oldest can be removed on its own.
  // Changed only while holding both disk_io_mu_ and mu_.
  std::list<DiskMeta> disk_lru_;
  std::unordered_map<DiskKey, DiskLoc, DiskKeyHash> disk_blocks_;
  std::unordered_map<DiskKey, DiskIt, DiskKeyHash> disk_windows_;
  uint8_t* staging_buf_ = nullptr;
  size_t staging_bytes_ = 0;
  UringCtx disk_uring_{};

  mutable std::atomic<uint64_t> stat_hash_updates_{0};
  mutable std::atomic<uint64_t> stat_ram_hits_{0};
  mutable std::atomic<uint64_t> stat_ram_hit_tokens_{0};
  mutable std::atomic<uint64_t> stat_lookup_misses_{0};
  mutable std::atomic<uint64_t> stat_blocks_reused_{0};
  mutable std::atomic<uint64_t> stat_pages_allocated_{0};
  mutable std::atomic<uint64_t> stat_pages_evicted_{0};
  mutable std::atomic<uint64_t> stat_disk_restore_hits_{0};
  mutable std::atomic<uint64_t> stat_disk_restore_bytes_{0};
  mutable std::atomic<uint64_t> stat_disk_saves_{0};
  mutable std::atomic<uint64_t> stat_disk_save_bytes_{0};
  mutable std::atomic<uint64_t> stat_disk_crc_failures_{0};
};

}  // namespace dsv41
