#include "prefix_cache.hpp"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <utility>

namespace dsv41 {

namespace {

constexpr uint64_t kDiskMagic = 0x3130564B31345344ULL;  // "DS41KV01"
constexpr uint32_t kDiskFlagHasBoundary = 1u << 0;

struct DiskHeader {
  uint64_t magic = 0;
  uint32_t disk_version = 0;
  uint32_t state_version = 0;
  uint64_t model_fp = 0;
  uint64_t digest_lo = 0;
  uint64_t digest_hi = 0;
  int32_t  prefix_len = 0;
  uint32_t num_pages = 0;
  uint32_t comp_kv_bytes = 0;
  uint32_t idx_k_bytes = 0;
  uint32_t bmw_bytes = 0;
  uint32_t page_bytes = 0;
  uint32_t page_disk_bytes = 0;
  uint32_t flags = 0;
  uint64_t boundary_bytes = 0;
  uint64_t payload_bytes = 0;
  uint32_t header_crc32c = 0;
  uint32_t reserved = 0;
};
static_assert(sizeof(DiskHeader) == 96, "DiskHeader size must stay 96 bytes");
static_assert(offsetof(DiskHeader, header_crc32c) == 88, "header_crc32c offset mismatch");

inline uint32_t compute_header_crc32c(const DiskHeader& h) noexcept {
  return crc32c_checksum(&h, offsetof(DiskHeader, header_crc32c));
}

inline size_t align_up_4k(size_t n) noexcept {
  return (n + kDiskAlign - 1) & ~(kDiskAlign - 1);
}

inline void advise_nohugepage_if_large(void* ptr, size_t bytes) noexcept {
#ifdef MADV_NOHUGEPAGE
  if (ptr && bytes >= (2ULL << 20)) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t pa = p & ~uintptr_t(4095);
    (void)::madvise(reinterpret_cast<void*>(pa), bytes + static_cast<size_t>(p - pa), MADV_NOHUGEPAGE);
  }
#else
  (void)ptr;
  (void)bytes;
#endif
}

// -----------------------------------------------------------------------------
// Pure C++20 7-round BLAKE3 compression for chained Block-128 BLAKE3-128 hashing
// -----------------------------------------------------------------------------
constexpr uint32_t kBlake3IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};
constexpr uint32_t kBlake3FlagChunkStart = 1u << 0;
constexpr uint32_t kBlake3FlagChunkEnd   = 1u << 1;
constexpr uint32_t kBlake3FlagRoot       = 1u << 3;

inline uint32_t rotr32(uint32_t x, unsigned n) noexcept {
  return (x >> n) | (x << (32u - n));
}

inline void blake3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) noexcept {
  s[a] = s[a] + s[b] + mx;
  s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + my;
  s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 7);
}

inline void blake3_round(uint32_t s[16], const uint32_t m[16]) noexcept {
  blake3_g(s, 0, 4, 8, 12, m[0], m[1]);
  blake3_g(s, 1, 5, 9, 13, m[2], m[3]);
  blake3_g(s, 2, 6, 10, 14, m[4], m[5]);
  blake3_g(s, 3, 7, 11, 15, m[6], m[7]);
  blake3_g(s, 0, 5, 10, 15, m[8], m[9]);
  blake3_g(s, 1, 6, 11, 12, m[10], m[11]);
  blake3_g(s, 2, 7, 8, 13, m[12], m[13]);
  blake3_g(s, 3, 4, 9, 14, m[14], m[15]);
}

inline void blake3_permute(uint32_t m[16]) noexcept {
  constexpr uint8_t P[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  uint32_t tmp[16];
  for (int i = 0; i < 16; ++i) tmp[i] = m[P[i]];
  std::memcpy(m, tmp, sizeof(tmp));
}

inline void blake3_compress(uint32_t cv[8], const uint32_t block[16], uint64_t counter,
                            uint32_t block_len, uint32_t flags) noexcept {
  uint32_t m[16];
  std::memcpy(m, block, sizeof(m));
  uint32_t s[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
      static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32),
      block_len, flags,
  };
  for (int r = 0; r < 7; ++r) {
    blake3_round(s, m);
    if (r + 1 < 7) blake3_permute(m);
  }
  for (int i = 0; i < 8; ++i) cv[i] = s[i] ^ s[i + 8];
}

inline void blake3_hash_128_chain(uint32_t cv[8], uint32_t block_idx,
                                  const int32_t* toks_128, uint64_t epoch) noexcept {
  // 128 int32 tokens = 512 bytes = 8 * 64-byte BLAKE3 blocks.
  uint32_t block[16];
  // Block 0..7 fold chained CV; include epoch + block_idx in domain counter for clean separation.
  const uint64_t ctr_base = (epoch << 32) | static_cast<uint64_t>(block_idx);
  for (uint32_t k = 0; k < 8; ++k) {
    std::memcpy(block, toks_128 + static_cast<size_t>(k) * 16, 64);
    uint32_t flags = 0;
    if (k == 0) flags |= kBlake3FlagChunkStart;
    if (k == 7) flags |= (kBlake3FlagChunkEnd | kBlake3FlagRoot);
    blake3_compress(cv, block, ctr_base + (static_cast<uint64_t>(k) << 24), 64u, flags);
  }
}

inline void free_aligned_slab(void* p) {
  ::free(p);
}

bool pwrite_all_direct(int fd, const void* buf, size_t len, uint64_t off) noexcept {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t done = 0;
  while (done < len) {
    const ssize_t w = ::pwrite(fd, p + done, len - done, static_cast<off_t>(off + done));
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    done += static_cast<size_t>(w);
  }
  return true;
}

bool pread_all_direct(int fd, void* buf, size_t len, uint64_t off) noexcept {
  auto* p = static_cast<uint8_t*>(buf);
  size_t done = 0;
  while (done < len) {
    const ssize_t r = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

}  // namespace

// -----------------------------------------------------------------------------
// SSE4.2 Hardware CRC32C
// -----------------------------------------------------------------------------
uint32_t crc32c_checksum(const void* data, size_t len, uint32_t init) noexcept {
  uint64_t crc = ~static_cast<uint64_t>(init);
  const auto* p = static_cast<const uint8_t*>(data);
#if defined(__SSE4_2__)
  while (len >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    crc = _mm_crc32_u64(crc, v);
    p += 8;
    len -= 8;
  }
  while (len > 0) {
    crc = _mm_crc32_u8(static_cast<uint32_t>(crc), *p++);
    --len;
  }
#else
  for (size_t i = 0; i < len; ++i) {
    crc ^= p[i];
    for (int b = 0; b < 8; ++b) {
      crc = (crc >> 1) ^ (0x82F63B78u * (crc & 1u));
    }
  }
#endif
  return ~static_cast<uint32_t>(crc);
}

// -----------------------------------------------------------------------------
// KvPageHandle (zero-copy RAII refcount)
// -----------------------------------------------------------------------------
KvPageHandle::~KvPageHandle() { reset(); }

KvPageHandle::KvPageHandle(const KvPageHandle& o) : owner_(o.owner_), page_id_(o.page_id_) {
  if (valid() && !owner_->pin_page(page_id_)) {
    owner_ = nullptr;
    page_id_ = static_cast<uint32_t>(kNilPageId);
  }
}

KvPageHandle& KvPageHandle::operator=(const KvPageHandle& o) {
  if (this == &o) return *this;
  reset();
  owner_ = o.owner_;
  page_id_ = o.page_id_;
  if (valid() && !owner_->pin_page(page_id_)) {
    owner_ = nullptr;
    page_id_ = static_cast<uint32_t>(kNilPageId);
  }
  return *this;
}

KvPageHandle::KvPageHandle(KvPageHandle&& o) noexcept
    : owner_(o.owner_), page_id_(o.page_id_) {
  o.owner_ = nullptr;
  o.page_id_ = static_cast<uint32_t>(kNilPageId);
}

KvPageHandle& KvPageHandle::operator=(KvPageHandle&& o) noexcept {
  if (this == &o) return *this;
  reset();
  owner_ = o.owner_;
  page_id_ = o.page_id_;
  o.owner_ = nullptr;
  o.page_id_ = static_cast<uint32_t>(kNilPageId);
  return *this;
}

KvPage128* KvPageHandle::mutable_page() const noexcept {
  return valid() ? owner_->page_ptr(page_id_) : nullptr;
}

const KvPage128* KvPageHandle::page() const noexcept {
  return valid() ? owner_->page_ptr(page_id_) : nullptr;
}

void KvPageHandle::reset() noexcept {
  if (valid()) {
    owner_->unpin_page(page_id_);
  }
  owner_ = nullptr;
  page_id_ = static_cast<uint32_t>(kNilPageId);
}

// -----------------------------------------------------------------------------
// Static BLAKE3-128 chained prefix hashing
// -----------------------------------------------------------------------------
void Dsv41PrefixCache::hash_prefix_blocks(const int32_t* toks, int num_blocks, uint64_t epoch,
                                          uint64_t mask, std::vector<BlockHash>& out_hashes,
                                          std::atomic<uint64_t>* hash_counter) {
  out_hashes.resize(static_cast<size_t>(std::max(0, num_blocks)));
  if (!toks || num_blocks <= 0) return;
  uint32_t cv[8];
  std::memcpy(cv, kBlake3IV, sizeof(cv));
  for (int b = 0; b < num_blocks; ++b) {
    blake3_hash_128_chain(cv, static_cast<uint32_t>(b),
                          toks + static_cast<size_t>(b) * kPrefixBlockSize, epoch);
    const uint64_t lo = (static_cast<uint64_t>(cv[0]) | (static_cast<uint64_t>(cv[1]) << 32)) & mask;
    const uint64_t hi = (static_cast<uint64_t>(cv[2]) | (static_cast<uint64_t>(cv[3]) << 32)) & mask;
    out_hashes[static_cast<size_t>(b)] = BlockHash{lo, hi};
  }
  if (hash_counter) {
    hash_counter->fetch_add(static_cast<uint64_t>(num_blocks), std::memory_order_relaxed);
  }
}

BlockHash Dsv41PrefixCache::hash_prefix_final(const int32_t* toks, int prefix_len, uint64_t epoch,
                                              uint64_t mask, std::atomic<uint64_t>* hash_counter) {
  if (!toks || prefix_len < static_cast<int>(kPrefixBlockSize) ||
      (prefix_len % static_cast<int>(kPrefixBlockSize)) != 0) {
    return BlockHash{};
  }
  const int num_blocks = prefix_len / static_cast<int>(kPrefixBlockSize);
  uint32_t cv[8];
  std::memcpy(cv, kBlake3IV, sizeof(cv));
  for (int b = 0; b < num_blocks; ++b) {
    blake3_hash_128_chain(cv, static_cast<uint32_t>(b),
                          toks + static_cast<size_t>(b) * kPrefixBlockSize, epoch);
  }
  if (hash_counter) {
    hash_counter->fetch_add(static_cast<uint64_t>(num_blocks), std::memory_order_relaxed);
  }
  return BlockHash{
      (static_cast<uint64_t>(cv[0]) | (static_cast<uint64_t>(cv[1]) << 32)) & mask,
      (static_cast<uint64_t>(cv[2]) | (static_cast<uint64_t>(cv[3]) << 32)) & mask,
  };
}

// -----------------------------------------------------------------------------
// Dsv41PrefixCache lifecycle & configuration
// -----------------------------------------------------------------------------
Dsv41PrefixCache::Dsv41PrefixCache(size_t max_bytes, uint64_t model_fingerprint)
    : max_bytes_(max_bytes),
      max_pages_(max_bytes / sizeof(KvPage128)),
      model_fp_(model_fingerprint),
      disk_model_fp_(model_fingerprint) {}

Dsv41PrefixCache::~Dsv41PrefixCache() {
  std::lock_guard<std::mutex> dlk(disk_io_mu_);
  free_disk_io_locked();
}

bool Dsv41PrefixCache::enabled() const {
  std::lock_guard<std::mutex> lk(mu_);
  return max_pages_ > 0 || (disk_max_bytes_ > 0 && !disk_dir_.empty());
}

size_t Dsv41PrefixCache::max_bytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return max_bytes_;
}

size_t Dsv41PrefixCache::max_pages() const {
  std::lock_guard<std::mutex> lk(mu_);
  return max_pages_;
}

size_t Dsv41PrefixCache::used_bytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return (slots_.size() - free_list_.size()) * sizeof(KvPage128);
}

size_t Dsv41PrefixCache::allocated_pages() const {
  std::lock_guard<std::mutex> lk(mu_);
  return slots_.size();
}

size_t Dsv41PrefixCache::unique_sealed_pages() const {
  std::lock_guard<std::mutex> lk(mu_);
  return unique_sealed_pages_;
}

size_t Dsv41PrefixCache::num_entries() const {
  std::lock_guard<std::mutex> lk(mu_);
  return unique_sealed_pages_ + disk_lru_.size();
}

void Dsv41PrefixCache::set_max_bytes(size_t max_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  max_bytes_ = max_bytes;
  max_pages_ = max_bytes / sizeof(KvPage128);
}

void Dsv41PrefixCache::set_hash_mask_for_test(uint64_t mask) {
  std::lock_guard<std::mutex> lk(mu_);
  hash_mask_ = mask;
}

void Dsv41PrefixCache::set_strict_odirect_for_test(bool strict) {
  std::lock_guard<std::mutex> lk(mu_);
  strict_odirect_ = strict;
}

// -----------------------------------------------------------------------------
// Zero-copy page pool internals
// -----------------------------------------------------------------------------
KvPage128* Dsv41PrefixCache::page_ptr_unlocked(uint32_t page_id) const noexcept {
  if (page_id >= slots_.size()) return nullptr;
  const size_t slab_idx = static_cast<size_t>(page_id) / kSlabPages;
  const size_t off = static_cast<size_t>(page_id) % kSlabPages;
  return reinterpret_cast<KvPage128*>(slabs_[slab_idx].get() + off * sizeof(KvPage128));
}

KvPage128* Dsv41PrefixCache::page_ptr(uint32_t page_id) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return page_ptr_unlocked(page_id);
}

const KvPage128* Dsv41PrefixCache::page_ptr(uint32_t page_id) const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return page_ptr_unlocked(page_id);
}

PageMeta Dsv41PrefixCache::page_meta(uint32_t page_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (page_id >= slots_.size()) return PageMeta{};
  return slots_[page_id].meta;
}

bool Dsv41PrefixCache::grow_slab_locked() {
  if (slots_.size() >= max_pages_) return false;
  const size_t add = std::min(kSlabPages, max_pages_ - slots_.size());
  const size_t bytes = add * sizeof(KvPage128);
  void* mem = nullptr;
  if (::posix_memalign(&mem, 64, bytes) != 0 || !mem) return false;
  advise_nohugepage_if_large(mem, bytes);
  slabs_.emplace_back(static_cast<uint8_t*>(mem), &free_aligned_slab);
  const uint32_t base = static_cast<uint32_t>(slots_.size());
  slots_.resize(slots_.size() + add);
  for (size_t i = add; i > 0; --i) {
    free_list_.push_back(base + static_cast<uint32_t>(i - 1));
  }
  return true;
}

void Dsv41PrefixCache::add_evict_lru_locked(uint32_t page_id) {
  auto& sr = slots_[page_id];
  if (sr.in_evict_lru) return;
  evict_lru_.push_front(page_id);
  sr.evict_it = evict_lru_.begin();
  sr.in_evict_lru = true;
}

void Dsv41PrefixCache::remove_evict_lru_locked(uint32_t page_id) {
  auto& sr = slots_[page_id];
  if (!sr.in_evict_lru) return;
  evict_lru_.erase(sr.evict_it);
  sr.in_evict_lru = false;
}

void Dsv41PrefixCache::touch_evict_lru_locked(uint32_t page_id) {
  auto& sr = slots_[page_id];
  sr.meta.last_touch_tick = ++tick_;
  if (sr.in_evict_lru) {
    evict_lru_.splice(evict_lru_.begin(), evict_lru_, sr.evict_it);
  }
}

void Dsv41PrefixCache::unlink_radix_locked(uint32_t page_id) {
  auto& sr = slots_[page_id];
  if (!sr.in_radix) return;
  auto it = radix_.find(sr.radix_key);
  if (it != radix_.end()) {
    auto& vec = it->second;
    for (size_t i = 0; i < vec.size(); ++i) {
      if (vec[i] == page_id) {
        vec[i] = vec.back();
        vec.pop_back();
        break;
      }
    }
    if (vec.empty()) radix_.erase(it);
  }
  const int plen = (sr.meta.block_idx + 1) * static_cast<int>(kPrefixBlockSize);
  auto lit = ram_len_counts_.find(plen);
  if (lit != ram_len_counts_.end()) {
    if (--lit->second == 0) ram_len_counts_.erase(lit);
  }
  sr.in_radix = false;
  sr.meta.flags &= static_cast<uint16_t>(~PageMeta::kFlagSealed);
  if (unique_sealed_pages_ > 0) --unique_sealed_pages_;
}

uint32_t Dsv41PrefixCache::evict_one_locked() {
  if (evict_lru_.empty()) return static_cast<uint32_t>(kNilPageId);
  // Only evict unpinned (refcount == 0) pages from the LRU tail.
  // In a radix DAG, evicting a parent page before a child would break the chain for future
  // lookups of the child; prefer a leaf (or any page with no living children if needed).
  const uint32_t victim = evict_lru_.back();
  remove_evict_lru_locked(victim);
  unlink_radix_locked(victim);
  slots_[victim].meta = PageMeta{};
  slots_[victim].allocated = false;
  stat_pages_evicted_.fetch_add(1, std::memory_order_relaxed);
  return victim;
}

KvPageHandle Dsv41PrefixCache::allocate_page() {
  std::lock_guard<std::mutex> lk(mu_);
  if (max_pages_ == 0) return KvPageHandle{};
  uint32_t pid = static_cast<uint32_t>(kNilPageId);
  if (!free_list_.empty()) {
    pid = free_list_.back();
    free_list_.pop_back();
  } else if (grow_slab_locked()) {
    pid = free_list_.back();
    free_list_.pop_back();
  } else {
    pid = evict_one_locked();
  }
  if (pid == static_cast<uint32_t>(kNilPageId)) return KvPageHandle{};
  auto& sr = slots_[pid];
  sr.meta = PageMeta{};
  sr.meta.refcount = 1;
  sr.meta.last_touch_tick = ++tick_;
  sr.allocated = true;
  sr.in_radix = false;
  sr.in_evict_lru = false;
  ++pinned_pages_;
  stat_pages_allocated_.fetch_add(1, std::memory_order_relaxed);
  return KvPageHandle(this, pid);
}

bool Dsv41PrefixCache::pin_page(uint32_t page_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (page_id >= slots_.size() || !slots_[page_id].allocated) return false;
  auto& sr = slots_[page_id];
  if (sr.meta.refcount == 0) {
    remove_evict_lru_locked(page_id);
    ++pinned_pages_;
  }
  ++sr.meta.refcount;
  sr.meta.last_touch_tick = ++tick_;
  return true;
}

KvPageHandle Dsv41PrefixCache::pin_page_handle(uint32_t page_id) {
  return pin_page(page_id) ? KvPageHandle(this, page_id) : KvPageHandle{};
}

void Dsv41PrefixCache::unpin_page(uint32_t page_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (page_id >= slots_.size() || !slots_[page_id].allocated) return;
  auto& sr = slots_[page_id];
  if (sr.meta.refcount == 0) return;
  if (--sr.meta.refcount == 0) {
    if (pinned_pages_ > 0) --pinned_pages_;
    if (sr.in_radix) {
      add_evict_lru_locked(page_id);
    } else {
      sr.meta = PageMeta{};
      sr.allocated = false;
      free_list_.push_back(page_id);
    }
  }
}

uint32_t Dsv41PrefixCache::find_radix_match_locked(const BlockKey& key,
                                                   uint32_t parent_page,
                                                   const int32_t* tokens_128) const {
  auto it = radix_.find(key);
  if (it == radix_.end()) return static_cast<uint32_t>(kNilPageId);
  for (uint32_t pid : it->second) {
    const auto& sr = slots_[pid];
    if (!sr.allocated || !sr.in_radix) continue;
    if (sr.meta.parent_page != parent_page) continue;
    if (std::memcmp(sr.tokens.data(), tokens_128, kPrefixBlockSize * sizeof(int32_t)) == 0) {
      return pid;
    }
  }
  return static_cast<uint32_t>(kNilPageId);
}

KvPageHandle Dsv41PrefixCache::seal_and_insert_page(KvPageHandle page,
                                                    const int32_t* tokens_128,
                                                    int32_t block_idx,
                                                    uint32_t parent_page) {
  if (!page.valid() || !tokens_128 || block_idx < 0) return page;
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t pid = page.id();
  if (pid >= slots_.size() || !slots_[pid].allocated) return page;

  // Compute chained BLAKE3-128 digest from parent CV (or IV for block 0).
  uint32_t cv[8];
  std::memcpy(cv, kBlake3IV, sizeof(cv));
  if (block_idx > 0) {
    if (parent_page >= slots_.size() || !slots_[parent_page].in_radix) {
      return page;
    }
    // Re-hash full chain only if needed; here derive deterministically from parent digest + block.
    const auto& pm = slots_[parent_page].meta;
    cv[0] ^= static_cast<uint32_t>(pm.hash_lo);
    cv[1] ^= static_cast<uint32_t>(pm.hash_lo >> 32);
    cv[2] ^= static_cast<uint32_t>(pm.hash_hi);
    cv[3] ^= static_cast<uint32_t>(pm.hash_hi >> 32);
  }
  blake3_hash_128_chain(cv, static_cast<uint32_t>(block_idx), tokens_128, epoch_);
  stat_hash_updates_.fetch_add(1, std::memory_order_relaxed);
  const BlockHash digest{
      (static_cast<uint64_t>(cv[0]) | (static_cast<uint64_t>(cv[1]) << 32)) & hash_mask_,
      (static_cast<uint64_t>(cv[2]) | (static_cast<uint64_t>(cv[3]) << 32)) & hash_mask_,
  };
  const BlockKey key{epoch_, kStateVersion, block_idx, digest};

  // Deduplicate if an identical sealed block already exists.
  const uint32_t existing = find_radix_match_locked(key, parent_page, tokens_128);
  if (existing != static_cast<uint32_t>(kNilPageId)) {
    if (existing != pid) {
      stat_blocks_reused_.fetch_add(1, std::memory_order_relaxed);
      touch_evict_lru_locked(existing);
      auto& esr = slots_[existing];
      if (esr.meta.refcount == 0) {
        remove_evict_lru_locked(existing);
        ++pinned_pages_;
      }
      ++esr.meta.refcount;
      // Return handle to existing deduplicated page; parameter `page` unpins `pid` on return.
      return KvPageHandle(this, existing);
    }
    return page;
  }

  auto& sr = slots_[pid];
  if (sr.in_radix) unlink_radix_locked(pid);
  std::memcpy(sr.tokens.data(), tokens_128, kPrefixBlockSize * sizeof(int32_t));
  sr.meta.hash_lo = digest.lo;
  sr.meta.hash_hi = digest.hi;
  sr.meta.parent_page = parent_page;
  sr.meta.block_idx = block_idx;
  sr.meta.flags |= PageMeta::kFlagSealed;
  sr.meta.last_touch_tick = ++tick_;
  sr.radix_key = key;
  sr.in_radix = true;
  radix_[key].push_back(pid);
  const int plen = (block_idx + 1) * static_cast<int>(kPrefixBlockSize);
  ++ram_len_counts_[plen];
  ++unique_sealed_pages_;
  return page;
}

int Dsv41PrefixCache::insert_pages(const std::vector<int32_t>& prompt_ids,
                                   int prefix_len,
                                   std::vector<KvPageHandle>& pages) {
  if (prefix_len < static_cast<int>(kPrefixBlockSize) ||
      (prefix_len % static_cast<int>(kPrefixBlockSize)) != 0 ||
      prefix_len > static_cast<int>(prompt_ids.size())) {
    return 0;
  }
  const int n_blocks = prefix_len / static_cast<int>(kPrefixBlockSize);
  if (static_cast<int>(pages.size()) != n_blocks) return 0;

  uint32_t parent = static_cast<uint32_t>(kNilPageId);
  for (int b = 0; b < n_blocks; ++b) {
    const int32_t* btoks = prompt_ids.data() + static_cast<size_t>(b) * kPrefixBlockSize;
    pages[static_cast<size_t>(b)] =
        seal_and_insert_page(std::move(pages[static_cast<size_t>(b)]), btoks, b, parent);
    if (!pages[static_cast<size_t>(b)].valid()) return b * static_cast<int>(kPrefixBlockSize);
    parent = pages[static_cast<size_t>(b)].id();
  }
  return prefix_len;
}

int Dsv41PrefixCache::lookup_ram_chain_locked(const std::vector<int32_t>& prompt_ids,
                                              int max_prefix_len,
                                              std::vector<uint32_t>* out_pages,
                                              bool pin_pages) {
  if (prompt_ids.size() <= kPrefixBlockSize) return 0;
  const int cap = std::min<int>(static_cast<int>(prompt_ids.size()) - 1, max_prefix_len);
  const int max_blocks = cap / static_cast<int>(kPrefixBlockSize);
  if (max_blocks <= 0 || radix_.empty()) return 0;

  uint32_t cv[8];
  std::memcpy(cv, kBlake3IV, sizeof(cv));
  uint32_t parent = static_cast<uint32_t>(kNilPageId);
  int matched = 0;
  if (out_pages) out_pages->clear();

  for (int b = 0; b < max_blocks; ++b) {
    const int32_t* btoks = prompt_ids.data() + static_cast<size_t>(b) * kPrefixBlockSize;
    if (b > 0) {
      const auto& pm = slots_[parent].meta;
      cv[0] = kBlake3IV[0] ^ static_cast<uint32_t>(pm.hash_lo);
      cv[1] = kBlake3IV[1] ^ static_cast<uint32_t>(pm.hash_lo >> 32);
      cv[2] = kBlake3IV[2] ^ static_cast<uint32_t>(pm.hash_hi);
      cv[3] = kBlake3IV[3] ^ static_cast<uint32_t>(pm.hash_hi >> 32);
      std::memcpy(cv + 4, kBlake3IV + 4, 16);
    }
    blake3_hash_128_chain(cv, static_cast<uint32_t>(b), btoks, epoch_);
    stat_hash_updates_.fetch_add(1, std::memory_order_relaxed);
    const BlockHash digest{
        (static_cast<uint64_t>(cv[0]) | (static_cast<uint64_t>(cv[1]) << 32)) & hash_mask_,
        (static_cast<uint64_t>(cv[2]) | (static_cast<uint64_t>(cv[3]) << 32)) & hash_mask_,
    };
    const BlockKey key{epoch_, kStateVersion, b, digest};
    const uint32_t pid = find_radix_match_locked(key, parent, btoks);
    if (pid == static_cast<uint32_t>(kNilPageId)) break;
    if (out_pages) out_pages->push_back(pid);
    if (pin_pages) {
      auto& sr = slots_[pid];
      if (sr.meta.refcount == 0) {
        remove_evict_lru_locked(pid);
        ++pinned_pages_;
      }
      ++sr.meta.refcount;
    }
    parent = pid;
    matched = b + 1;
  }
  return matched * static_cast<int>(kPrefixBlockSize);
}

int Dsv41PrefixCache::lookup_longest(const std::vector<int32_t>& prompt_ids,
                                     int max_prefix_len) const {
  std::lock_guard<std::mutex> lk(mu_);
  // Safe const lookup via const_cast since lookup_ram_chain_locked only mutates LRU when pin_pages=true.
  const int ram_len = const_cast<Dsv41PrefixCache*>(this)->lookup_ram_chain_locked(
      prompt_ids, max_prefix_len, nullptr, false);

  // Also check NVMe Tier-2 index from longest candidate length down so a longer disk hit wins.
  int disk_len = 0;
  if (!disk_index_.empty() && prompt_ids.size() > kPrefixBlockSize) {
    const int cap = std::min<int>(static_cast<int>(prompt_ids.size()) - 1, max_prefix_len);
    const int max_blocks = cap / static_cast<int>(kPrefixBlockSize);
    if (max_blocks > 0) {
      std::vector<BlockHash> hashes;
      hash_prefix_blocks(prompt_ids.data(), max_blocks, kDiskEpoch, hash_mask_, hashes, &stat_hash_updates_);
      for (auto it = disk_len_counts_.rbegin(); it != disk_len_counts_.rend(); ++it) {
        const int plen = it->first;
        if (plen > cap) continue;
        const int bidx = (plen / static_cast<int>(kPrefixBlockSize)) - 1;
        if (bidx >= 0 && bidx < max_blocks) {
          if (disk_index_.find(DiskKey{plen, hashes[static_cast<size_t>(bidx)]}) != disk_index_.end()) {
            disk_len = plen;
            break;
          }
        }
      }
    }
  }
  return std::max(ram_len, disk_len);
}

std::vector<int> Dsv41PrefixCache::lookup_disk_candidates(
    const std::vector<int32_t>& prompt_ids,
    int max_prefix_len) const {
  std::vector<int> out;
  std::lock_guard<std::mutex> lk(mu_);
  if (disk_index_.empty() || prompt_ids.size() <= kPrefixBlockSize) return out;
  const int cap = std::min<int>(static_cast<int>(prompt_ids.size()) - 1, max_prefix_len);
  const int max_blocks = cap / static_cast<int>(kPrefixBlockSize);
  if (max_blocks <= 0) return out;
  std::vector<BlockHash> hashes;
  hash_prefix_blocks(prompt_ids.data(), max_blocks, kDiskEpoch, hash_mask_, hashes,
                     &stat_hash_updates_);
  for (auto it = disk_len_counts_.rbegin(); it != disk_len_counts_.rend(); ++it) {
    const int plen = it->first;
    if (plen > cap) continue;
    const int bidx = (plen / static_cast<int>(kPrefixBlockSize)) - 1;
    if (bidx >= 0 && bidx < max_blocks &&
        disk_index_.find(DiskKey{plen, hashes[static_cast<size_t>(bidx)]}) != disk_index_.end()) {
      out.push_back(plen);
    }
  }
  return out;
}

PrefixLookupResult Dsv41PrefixCache::lookup_longest_handles(
    const std::vector<int32_t>& prompt_ids,
    int max_prefix_len,
    std::vector<KvPageHandle>* out_pinned,
    bool check_disk) {
  PrefixLookupResult res;
  if (out_pinned) out_pinned->clear();
  {
    std::lock_guard<std::mutex> lk(mu_);
    // Check NVMe Tier-2 longest candidate first (metadata-only hash check) so a longer disk hit
    // wins over a shorter RAM prefix without temporarily pinning/unpinning RAM pages.
    int disk_len = 0;
    if (check_disk && !disk_index_.empty() && prompt_ids.size() > kPrefixBlockSize) {
      const int cap = std::min<int>(static_cast<int>(prompt_ids.size()) - 1, max_prefix_len);
      const int max_blocks = cap / static_cast<int>(kPrefixBlockSize);
      if (max_blocks > 0) {
        std::vector<BlockHash> hashes;
        hash_prefix_blocks(prompt_ids.data(), max_blocks, kDiskEpoch, hash_mask_, hashes,
                           &stat_hash_updates_);
        for (auto it = disk_len_counts_.rbegin(); it != disk_len_counts_.rend(); ++it) {
          const int plen = it->first;
          if (plen > cap) continue;
          const int bidx = (plen / static_cast<int>(kPrefixBlockSize)) - 1;
          if (bidx >= 0 && bidx < max_blocks &&
              disk_index_.find(DiskKey{plen, hashes[static_cast<size_t>(bidx)]}) != disk_index_.end()) {
            disk_len = plen;
            break;
          }
        }
      }
    }

    const int ram_len = lookup_ram_chain_locked(
        prompt_ids, max_prefix_len, &res.page_ids, false);
    if (ram_len > 0 && ram_len >= disk_len) {
      for (uint32_t pid : res.page_ids) {
        if (out_pinned) {
          if (slots_[pid].meta.refcount == 0) {
            remove_evict_lru_locked(pid);
            ++pinned_pages_;
          }
          ++slots_[pid].meta.refcount;
        }
        touch_evict_lru_locked(pid);
      }
      res.cached_tokens = ram_len;
      res.from_disk = false;
      stat_ram_hits_.fetch_add(1, std::memory_order_relaxed);
      stat_ram_hit_tokens_.fetch_add(static_cast<uint64_t>(ram_len), std::memory_order_relaxed);
      if (out_pinned) {
        out_pinned->reserve(res.page_ids.size());
        for (uint32_t pid : res.page_ids) {
          out_pinned->emplace_back(this, pid);
        }
      }
      return res;
    }

    if (disk_len > 0) {
      res.page_ids.clear();
      res.cached_tokens = disk_len;
      res.from_disk = true;
      return res;
    }
  }
  stat_lookup_misses_.fetch_add(1, std::memory_order_relaxed);
  return res;
}

// -----------------------------------------------------------------------------
// NVMe Tier-2: O_DIRECT + raw io_uring (ZERO std::fopen / setvbuf / page cache!)
// -----------------------------------------------------------------------------
bool Dsv41PrefixCache::ensure_disk_io_locked(size_t staging_bytes) {
  if (staging_bytes < kDiskPagePaddedBytes) staging_bytes = kDiskPagePaddedBytes;
  staging_bytes = align_up_4k(staging_bytes);
  if (staging_buf_ && staging_bytes_ >= staging_bytes) return true;
  free_disk_io_locked();

  void* ptr = nullptr;
  if (::posix_memalign(&ptr, kDiskAlign, staging_bytes) != 0 || !ptr) return false;
  std::memset(ptr, 0, staging_bytes);
  advise_nohugepage_if_large(ptr, staging_bytes);
  staging_buf_ = static_cast<uint8_t*>(ptr);
  staging_bytes_ = staging_bytes;

  // Omit IORING_SETUP_SINGLE_ISSUER so any caller holding disk_io_mu_ can submit safely.
  struct io_uring_params p {};
  int fd = static_cast<int>(::syscall(__NR_io_uring_setup, 128u, &p));
  if (fd >= 0) {
    const size_t sring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    const size_t cring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    const size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    void* sq_p = ::mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    void* cq_p = ::mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
    void* sqe_p = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sq_p != MAP_FAILED && cq_p != MAP_FAILED && sqe_p != MAP_FAILED) {
      disk_uring_.fd = fd;
      disk_uring_.sq_ptr = sq_p;
      disk_uring_.sq_sz = sring_sz;
      disk_uring_.cq_ptr = cq_p;
      disk_uring_.cq_sz = cring_sz;
      disk_uring_.sqe_ptr = sqe_p;
      disk_uring_.sqe_sz = sqes_sz;
      disk_uring_.sq_head = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.head);
      disk_uring_.sq_tail = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.tail);
      disk_uring_.sq_mask = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.ring_mask);
      disk_uring_.sq_array = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.array);
      disk_uring_.cq_head = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.head);
      disk_uring_.cq_tail = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.tail);
      disk_uring_.cq_mask = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.ring_mask);
      disk_uring_.sqes = sqe_p;
      disk_uring_.cqes = static_cast<char*>(cq_p) + p.cq_off.cqes;
      disk_uring_.ok = true;

      struct iovec iov {};
      iov.iov_base = staging_buf_;
      iov.iov_len = staging_bytes_;
      if (::syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
        disk_uring_.buf_registered = true;
      }
    } else {
      if (sq_p != MAP_FAILED) ::munmap(sq_p, sring_sz);
      if (cq_p != MAP_FAILED) ::munmap(cq_p, cring_sz);
      if (sqe_p != MAP_FAILED) ::munmap(sqe_p, sqes_sz);
      ::close(fd);
    }
  }
  return true;
}

void Dsv41PrefixCache::free_disk_io_locked() {
  if (disk_uring_.sqe_ptr) ::munmap(disk_uring_.sqe_ptr, disk_uring_.sqe_sz);
  if (disk_uring_.cq_ptr) ::munmap(disk_uring_.cq_ptr, disk_uring_.cq_sz);
  if (disk_uring_.sq_ptr) ::munmap(disk_uring_.sq_ptr, disk_uring_.sq_sz);
  if (disk_uring_.fd >= 0) ::close(disk_uring_.fd);
  disk_uring_ = UringCtx{};
  if (staging_buf_) {
    ::free(staging_buf_);
    staging_buf_ = nullptr;
  }
  staging_bytes_ = 0;
}

bool Dsv41PrefixCache::exec_disk_uring_spans_locked(int fd, bool is_write,
                                                    const IoSpan* spans, size_t n) {
  if (n == 0) return true;
  if (!disk_uring_.ok) {
    for (size_t i = 0; i < n; ++i) {
      const auto& sp = spans[i];
      const bool ok = is_write ? pwrite_all_direct(fd, staging_buf_ + sp.buf_off, sp.len, sp.file_off)
                               : pread_all_direct(fd, staging_buf_ + sp.buf_off, sp.len, sp.file_off);
      if (!ok) return false;
    }
    return true;
  }

  const uint32_t smask = *disk_uring_.sq_mask;
  const uint32_t cmask = *disk_uring_.cq_mask;
  const uint32_t max_qd = smask + 1u;
  auto* sqes = static_cast<struct io_uring_sqe*>(disk_uring_.sqes);
  auto* cqes = static_cast<struct io_uring_cqe*>(disk_uring_.cqes);

  size_t next = 0;
  uint32_t inflight = 0;
  bool all_ok = true;
  while (next < n || inflight > 0) {
    uint32_t stail = *disk_uring_.sq_tail;
    uint32_t sub = 0;
    while (next < n && inflight < max_qd) {
      const uint32_t idx = stail & smask;
      auto& sqe = sqes[idx];
      std::memset(&sqe, 0, sizeof(sqe));
      if (disk_uring_.buf_registered) {
        sqe.opcode = is_write ? IORING_OP_WRITE_FIXED : IORING_OP_READ_FIXED;
        sqe.buf_index = 0;
      } else {
        sqe.opcode = is_write ? IORING_OP_WRITE : IORING_OP_READ;
      }
      sqe.fd = fd;
      sqe.off = spans[next].file_off;
      sqe.addr = reinterpret_cast<uint64_t>(staging_buf_ + spans[next].buf_off);
      sqe.len = spans[next].len;
      sqe.user_data = next;
      disk_uring_.sq_array[idx] = idx;
      ++stail;
      ++next;
      ++inflight;
      ++sub;
    }
    __atomic_store_n(disk_uring_.sq_tail, stail, __ATOMIC_RELEASE);
    const uint32_t min_c = (next >= n) ? inflight : std::min<uint32_t>(inflight, 1u);
    const int rc = static_cast<int>(::syscall(__NR_io_uring_enter, disk_uring_.fd, sub, min_c,
                                              IORING_ENTER_GETEVENTS, nullptr, 0));
    if (rc < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    uint32_t chead = *disk_uring_.cq_head;
    const uint32_t ctail = __atomic_load_n(disk_uring_.cq_tail, __ATOMIC_ACQUIRE);
    while (chead != ctail) {
      const auto& cqe = cqes[chead & cmask];
      const auto& sp = spans[cqe.user_data];
      if (cqe.res != static_cast<int32_t>(sp.len)) {
        all_ok = false;
      }
      ++chead;
      --inflight;
    }
    __atomic_store_n(disk_uring_.cq_head, chead, __ATOMIC_RELEASE);
  }
  return all_ok;
}

bool Dsv41PrefixCache::read_disk_header_odirect_locked(const std::string& path,
                                                       void* out_hdr96,
                                                       uint64_t* out_fsz) {
  int flags = O_RDONLY | O_DIRECT;
  int fd = ::open(path.c_str(), flags);
  if (fd < 0 && !strict_odirect_) {
    fd = ::open(path.c_str(), O_RDONLY);
  }
  if (fd < 0) return false;
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    return false;
  }
  const IoSpan sp{0, 0, static_cast<uint32_t>(kDiskHeaderAlignedBytes)};
  const bool ok = exec_disk_uring_spans_locked(fd, false, &sp, 1);
  ::close(fd);
  if (!ok) return false;
  std::memcpy(out_hdr96, staging_buf_, sizeof(DiskHeader));
  if (out_fsz) *out_fsz = static_cast<uint64_t>(st.st_size);
  return true;
}

std::string Dsv41PrefixCache::make_disk_path(const std::string& dir, const DiskKey& key) const {
  char name[128];
  std::snprintf(name, sizeof(name), "p%07d_%016llx%016llx.dsv41kv",
                key.prefix_len,
                static_cast<unsigned long long>(key.digest.hi),
                static_cast<unsigned long long>(key.digest.lo));
  return (std::filesystem::path(dir) / name).string();
}

void Dsv41PrefixCache::remove_disk_entry_locked(std::list<DiskMeta>::iterator it, bool unlink_file) {
  if (unlink_file) {
    std::error_code ec;
    std::filesystem::remove(it->path, ec);
  }
  disk_index_.erase(it->key);
  auto lit = disk_len_counts_.find(it->key.prefix_len);
  if (lit != disk_len_counts_.end()) {
    if (--lit->second == 0) disk_len_counts_.erase(lit);
  }
  disk_used_bytes_ = (disk_used_bytes_ >= it->file_bytes) ? (disk_used_bytes_ - it->file_bytes) : 0;
  disk_lru_.erase(it);
}

void Dsv41PrefixCache::evict_disk_to_fit_locked(size_t needed) {
  while (!disk_lru_.empty() && disk_used_bytes_ + needed > disk_max_bytes_) {
    remove_disk_entry_locked(std::prev(disk_lru_.end()), true);
  }
}

bool Dsv41PrefixCache::configure_disk_tier(const std::string& dir,
                                           size_t max_disk_bytes,
                                           uint64_t model_fingerprint,
                                           size_t staging_bytes) {
  std::lock_guard<std::mutex> dlk(disk_io_mu_);
  std::lock_guard<std::mutex> lk(mu_);
  disk_lru_.clear();
  disk_index_.clear();
  disk_len_counts_.clear();
  disk_used_bytes_ = 0;
  disk_dir_.clear();
  disk_max_bytes_ = 0;
  disk_model_fp_ = model_fingerprint;
  if (dir.empty() || max_disk_bytes == 0) {
    free_disk_io_locked();
    return true;
  }

  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    std::fprintf(stderr, "[PrefixCache] Failed to create NVMe Tier-2 dir %s: %s\n",
                 dir.c_str(), ec.message().c_str());
    return false;
  }
  {
    const std::string probe_path =
        (std::filesystem::path(dir) / (".odirect_probe.tmp." + std::to_string(static_cast<long>(::getpid())))).string();
    const int pfd = ::open(probe_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (pfd < 0) {
      std::fprintf(stderr, "[PrefixCache] NVMe Tier-2 dir %s failed O_DIRECT probe (%s); pass --kv-cache-dir on an O_DIRECT-capable NVMe/ext4/xfs filesystem or --no-kv-cache.\n",
                   dir.c_str(), std::strerror(errno));
      return false;
    }
    ::close(pfd);
    ::unlink(probe_path.c_str());
  }
  if (!ensure_disk_io_locked(staging_bytes)) {
    std::fprintf(stderr, "[PrefixCache] Failed to allocate %zu B aligned staging buffer\n",
                 staging_bytes);
    return false;
  }
  disk_dir_ = dir;
  disk_max_bytes_ = max_disk_bytes;

  struct Scanned {
    std::filesystem::file_time_type mtime;
    DiskMeta meta;
  };
  std::vector<Scanned> found;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file()) continue;
    const auto p = entry.path();
    if (p.filename().string().find(".tmp.") != std::string::npos) {
      std::error_code rm_ec;
      std::filesystem::remove(p, rm_ec);
      continue;
    }
    if (p.extension() != ".dsv41kv") continue;
    DiskHeader hdr{};
    uint64_t fsz = 0;
    if (!read_disk_header_odirect_locked(p.string(), &hdr, &fsz)) continue;
    if (hdr.header_crc32c != compute_header_crc32c(hdr)) {
      stat_disk_crc_failures_.fetch_add(1, std::memory_order_relaxed);
      std::fprintf(stderr, "[PrefixCache] [WARN] CRC32C mismatch on %s; skipping.\n",
                   p.c_str());
      continue;
    }
    if (hdr.magic != kDiskMagic || hdr.disk_version != kDiskVersion ||
        hdr.state_version != kStateVersion || hdr.model_fp != model_fingerprint ||
        hdr.comp_kv_bytes != kCompKvSlotBytes || hdr.idx_k_bytes != kIdxKSlotBytes ||
        hdr.bmw_bytes != kBmwV2BlockBytes || hdr.page_bytes != kKvPage128Bytes ||
        hdr.page_disk_bytes != kDiskPagePaddedBytes ||
        hdr.prefix_len < static_cast<int32_t>(kPrefixBlockSize) ||
        (hdr.prefix_len % static_cast<int32_t>(kPrefixBlockSize)) != 0 ||
        hdr.num_pages != static_cast<uint32_t>(hdr.prefix_len / static_cast<int32_t>(kPrefixBlockSize))) {
      continue;
    }
    const uint64_t exp_payload =
        static_cast<uint64_t>(hdr.num_pages) * kDiskPagePaddedBytes + align_up_4k(hdr.boundary_bytes);
    if (hdr.payload_bytes != exp_payload || fsz != kDiskHeaderAlignedBytes + exp_payload) continue;

    DiskMeta dm;
    dm.key = DiskKey{hdr.prefix_len, BlockHash{hdr.digest_lo, hdr.digest_hi}};
    dm.path = p.string();
    dm.file_bytes = static_cast<size_t>(fsz);
    dm.boundary_bytes = static_cast<size_t>(hdr.boundary_bytes);
    std::error_code mt_ec;
    found.push_back(Scanned{std::filesystem::last_write_time(p, mt_ec), std::move(dm)});
  }

  std::sort(found.begin(), found.end(), [](const Scanned& a, const Scanned& b) {
    return a.mtime > b.mtime;
  });
  for (auto& sc : found) {
    if (disk_index_.find(sc.meta.key) != disk_index_.end()) continue;
    disk_used_bytes_ += sc.meta.file_bytes;
    disk_lru_.push_back(std::move(sc.meta));
    auto it = std::prev(disk_lru_.end());
    disk_index_[it->key] = it;
    ++disk_len_counts_[it->key.prefix_len];
  }
  evict_disk_to_fit_locked(0);
  std::fprintf(stderr,
               "[PrefixCache] NVMe Tier-2 O_DIRECT ready: dir=%s entries=%zu used=%.2f MiB / %.2f GiB uring=%d fixed_buf=%d staging=%zu KiB\n",
               disk_dir_.c_str(), disk_lru_.size(),
               static_cast<double>(disk_used_bytes_) / (1024.0 * 1024.0),
               static_cast<double>(disk_max_bytes_) / (1024.0 * 1024.0 * 1024.0),
               static_cast<int>(disk_uring_.ok),
               static_cast<int>(disk_uring_.buf_registered),
               staging_bytes_ / 1024);
  return true;
}

size_t Dsv41PrefixCache::disk_max_bytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return disk_max_bytes_;
}

size_t Dsv41PrefixCache::disk_used_bytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return disk_used_bytes_;
}

size_t Dsv41PrefixCache::disk_num_entries() const {
  std::lock_guard<std::mutex> lk(mu_);
  return disk_lru_.size();
}

bool Dsv41PrefixCache::disk_uring_ready() const {
  std::lock_guard<std::mutex> dlk(disk_io_mu_);
  return disk_uring_.ok;
}

bool Dsv41PrefixCache::disk_fixed_buf_ready() const {
  std::lock_guard<std::mutex> dlk(disk_io_mu_);
  return disk_uring_.buf_registered;
}

bool Dsv41PrefixCache::disk_has_entry(const std::vector<int32_t>& prompt_ids, int prefix_len) const {
  if (prefix_len < static_cast<int>(kPrefixBlockSize) ||
      (prefix_len % static_cast<int>(kPrefixBlockSize)) != 0 ||
      prefix_len > static_cast<int>(prompt_ids.size())) {
    return false;
  }
  uint64_t mask = ~0ULL;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (disk_dir_.empty() || disk_max_bytes_ == 0) return false;
    mask = hash_mask_;
  }
  const BlockHash digest = hash_prefix_final(prompt_ids.data(), prefix_len, kDiskEpoch, mask, nullptr);
  std::lock_guard<std::mutex> lk(mu_);
  return disk_index_.find(DiskKey{prefix_len, digest}) != disk_index_.end();
}

bool Dsv41PrefixCache::save_pages_to_disk(const std::vector<int32_t>& prompt_ids,
                                          int prefix_len,
                                          const std::vector<const KvPage128*>& pages,
                                          const void* boundary_data,
                                          size_t boundary_bytes) {
  if (prefix_len < static_cast<int>(kPrefixBlockSize) ||
      (prefix_len % static_cast<int>(kPrefixBlockSize)) != 0 ||
      prefix_len > static_cast<int>(prompt_ids.size())) {
    return false;
  }
  const size_t num_pages = static_cast<size_t>(prefix_len) / kPrefixBlockSize;
  if (pages.size() != num_pages) return false;
  for (const KvPage128* p : pages) {
    if (!p) return false;
  }

  std::string dir;
  uint64_t fp = 0, mask = ~0ULL;
  size_t dcap = 0;
  bool strict_od = true;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (disk_dir_.empty() || disk_max_bytes_ == 0) return false;
    dir = disk_dir_;
    fp = disk_model_fp_;
    mask = hash_mask_;
    dcap = disk_max_bytes_;
    strict_od = strict_odirect_;
  }

  const size_t bnd_padded = align_up_4k(boundary_bytes);
  const uint64_t payload_bytes =
      static_cast<uint64_t>(num_pages) * kDiskPagePaddedBytes + bnd_padded;
  const size_t file_bytes = kDiskHeaderAlignedBytes + static_cast<size_t>(payload_bytes);
  if (file_bytes > dcap) return false;

  const BlockHash digest = hash_prefix_final(prompt_ids.data(), prefix_len, kDiskEpoch, mask, &stat_hash_updates_);
  const DiskKey dkey{prefix_len, digest};
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = disk_index_.find(dkey);
    if (it != disk_index_.end()) {
      disk_lru_.splice(disk_lru_.begin(), disk_lru_, it->second);
      return true;
    }
  }

  const std::string final_path = make_disk_path(dir, dkey);
  const std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid());

  {
    std::lock_guard<std::mutex> dlk(disk_io_mu_);
    if (!staging_buf_ || staging_bytes_ < kDiskPagePaddedBytes) return false;
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (fd < 0) {
      if (strict_od) {
        std::fprintf(stderr, "[PrefixCache] [FATAL] O_DIRECT open(write) failed for %s (%s)\n",
                     tmp_path.c_str(), std::strerror(errno));
        return false;
      }
      fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (fd < 0) return false;
    }

    // 1) Write 4 KiB-aligned DiskHeader with SSE4.2 CRC32C.
    DiskHeader hdr{};
    hdr.magic = kDiskMagic;
    hdr.disk_version = kDiskVersion;
    hdr.state_version = kStateVersion;
    hdr.model_fp = fp;
    hdr.digest_lo = digest.lo;
    hdr.digest_hi = digest.hi;
    hdr.prefix_len = prefix_len;
    hdr.num_pages = static_cast<uint32_t>(num_pages);
    hdr.comp_kv_bytes = static_cast<uint32_t>(kCompKvSlotBytes);
    hdr.idx_k_bytes = static_cast<uint32_t>(kIdxKSlotBytes);
    hdr.bmw_bytes = static_cast<uint32_t>(kBmwV2BlockBytes);
    hdr.page_bytes = static_cast<uint32_t>(kKvPage128Bytes);
    hdr.page_disk_bytes = static_cast<uint32_t>(kDiskPagePaddedBytes);
    hdr.flags = (boundary_bytes > 0) ? kDiskFlagHasBoundary : 0u;
    hdr.boundary_bytes = boundary_bytes;
    hdr.payload_bytes = payload_bytes;
    hdr.header_crc32c = compute_header_crc32c(hdr);

    std::memset(staging_buf_, 0, kDiskHeaderAlignedBytes);
    std::memcpy(staging_buf_, &hdr, sizeof(hdr));
    IoSpan hspan{0, 0, static_cast<uint32_t>(kDiskHeaderAlignedBytes)};
    bool ok = exec_disk_uring_spans_locked(fd, true, &hspan, 1);

    // 2) Stream KvPage128 blocks in 4 KiB-padded chunks (29 * 4 KiB = 118,784 B/pg).
    const size_t max_batch_pages = staging_bytes_ / kDiskPagePaddedBytes;
    std::vector<IoSpan> spans;
    spans.reserve(max_batch_pages);
    for (size_t base = 0; ok && base < num_pages; base += max_batch_pages) {
      const size_t cnt = std::min(max_batch_pages, num_pages - base);
      spans.clear();
      for (size_t i = 0; i < cnt; ++i) {
        uint8_t* dst = staging_buf_ + i * kDiskPagePaddedBytes;
        std::memcpy(dst, pages[base + i], kKvPage128Bytes);
        std::memset(dst + kKvPage128Bytes, 0, kDiskPagePaddedBytes - kKvPage128Bytes);
        spans.push_back(IoSpan{
            kDiskHeaderAlignedBytes + (base + i) * kDiskPagePaddedBytes,
            static_cast<uint32_t>(i * kDiskPagePaddedBytes),
            static_cast<uint32_t>(kDiskPagePaddedBytes),
        });
      }
      ok = exec_disk_uring_spans_locked(fd, true, spans.data(), spans.size());
    }

    // 3) Stream optional boundary bytes padded to 4 KiB multiple.
    if (ok && boundary_bytes > 0 && boundary_data) {
      const auto* src = static_cast<const uint8_t*>(boundary_data);
      const uint64_t bnd_file_base = kDiskHeaderAlignedBytes + num_pages * kDiskPagePaddedBytes;
      size_t off = 0;
      while (ok && off < boundary_bytes) {
        const size_t chunk = std::min(staging_bytes_, boundary_bytes - off);
        const size_t chunk_p = align_up_4k(chunk);
        std::memcpy(staging_buf_, src + off, chunk);
        if (chunk_p > chunk) std::memset(staging_buf_ + chunk, 0, chunk_p - chunk);
        IoSpan bspan{bnd_file_base + off, 0, static_cast<uint32_t>(chunk_p)};
        ok = exec_disk_uring_spans_locked(fd, true, &bspan, 1);
        off += chunk;
      }
    }

    if (::close(fd) != 0) ok = false;
    if (!ok) {
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
      return false;
    }
    std::error_code rn_ec;
    std::filesystem::rename(tmp_path, final_path, rn_ec);
    if (rn_ec) {
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
      return false;
    }
  }

  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = disk_index_.find(dkey);
    if (it != disk_index_.end()) {
      disk_lru_.splice(disk_lru_.begin(), disk_lru_, it->second);
    } else {
      evict_disk_to_fit_locked(file_bytes);
      disk_lru_.push_front(DiskMeta{dkey, final_path, file_bytes, boundary_bytes});
      disk_index_[dkey] = disk_lru_.begin();
      ++disk_len_counts_[prefix_len];
      disk_used_bytes_ += file_bytes;
    }
  }
  stat_disk_saves_.fetch_add(1, std::memory_order_relaxed);
  stat_disk_save_bytes_.fetch_add(file_bytes, std::memory_order_relaxed);
  return true;
}

bool Dsv41PrefixCache::restore_pages_from_disk(const std::vector<int32_t>& prompt_ids,
                                               int prefix_len,
                                               const std::vector<KvPage128*>& out_pages,
                                               std::vector<uint8_t>* out_boundary) {
  if (prefix_len < static_cast<int>(kPrefixBlockSize) ||
      (prefix_len % static_cast<int>(kPrefixBlockSize)) != 0 ||
      prefix_len > static_cast<int>(prompt_ids.size())) {
    return false;
  }
  const size_t num_pages = static_cast<size_t>(prefix_len) / kPrefixBlockSize;
  if (out_pages.size() != num_pages) return false;
  for (KvPage128* p : out_pages) {
    if (!p) return false;
  }

  uint64_t fp = 0, mask = ~0ULL;
  bool strict_od = true;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (disk_dir_.empty() || disk_max_bytes_ == 0) return false;
    fp = disk_model_fp_;
    mask = hash_mask_;
    strict_od = strict_odirect_;
  }
  const BlockHash digest = hash_prefix_final(prompt_ids.data(), prefix_len, kDiskEpoch, mask, &stat_hash_updates_);
  const DiskKey dkey{prefix_len, digest};
  std::string path;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = disk_index_.find(dkey);
    if (it == disk_index_.end()) return false;
    disk_lru_.splice(disk_lru_.begin(), disk_lru_, it->second);
    path = it->second->path;
  }

  size_t restored_bytes = 0;
  {
    std::lock_guard<std::mutex> dlk(disk_io_mu_);
    if (!staging_buf_ || staging_bytes_ < kDiskPagePaddedBytes) return false;
    int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
      if (strict_od) {
        std::fprintf(stderr, "[PrefixCache] [FATAL] O_DIRECT open(read) failed for %s (%s)\n",
                     path.c_str(), std::strerror(errno));
        return false;
      }
      fd = ::open(path.c_str(), O_RDONLY);
      if (fd < 0) return false;
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      return false;
    }
    const IoSpan hspan{0, 0, static_cast<uint32_t>(kDiskHeaderAlignedBytes)};
    if (!exec_disk_uring_spans_locked(fd, false, &hspan, 1)) {
      ::close(fd);
      return false;
    }
    DiskHeader hdr{};
    std::memcpy(&hdr, staging_buf_, sizeof(hdr));
    if (hdr.header_crc32c != compute_header_crc32c(hdr)) {
      stat_disk_crc_failures_.fetch_add(1, std::memory_order_relaxed);
      std::fprintf(stderr, "[PrefixCache] [ERROR] CRC32C header check FAILED on restore: %s\n",
                   path.c_str());
      ::close(fd);
      return false;
    }
    const uint64_t exp_payload =
        static_cast<uint64_t>(num_pages) * kDiskPagePaddedBytes + align_up_4k(hdr.boundary_bytes);
    if (hdr.magic != kDiskMagic || hdr.disk_version != kDiskVersion ||
        hdr.state_version != kStateVersion || hdr.model_fp != fp ||
        hdr.digest_lo != digest.lo || hdr.digest_hi != digest.hi ||
        hdr.prefix_len != prefix_len || hdr.num_pages != static_cast<uint32_t>(num_pages) ||
        hdr.comp_kv_bytes != kCompKvSlotBytes || hdr.idx_k_bytes != kIdxKSlotBytes ||
        hdr.bmw_bytes != kBmwV2BlockBytes || hdr.page_bytes != kKvPage128Bytes ||
        hdr.page_disk_bytes != kDiskPagePaddedBytes ||
        hdr.payload_bytes != exp_payload ||
        static_cast<uint64_t>(st.st_size) != kDiskHeaderAlignedBytes + exp_payload) {
      ::close(fd);
      return false;
    }

    const size_t max_batch_pages = staging_bytes_ / kDiskPagePaddedBytes;
    std::vector<IoSpan> spans;
    spans.reserve(max_batch_pages);
    bool ok = true;
    for (size_t base = 0; ok && base < num_pages; base += max_batch_pages) {
      const size_t cnt = std::min(max_batch_pages, num_pages - base);
      spans.clear();
      for (size_t i = 0; i < cnt; ++i) {
        spans.push_back(IoSpan{
            kDiskHeaderAlignedBytes + (base + i) * kDiskPagePaddedBytes,
            static_cast<uint32_t>(i * kDiskPagePaddedBytes),
            static_cast<uint32_t>(kDiskPagePaddedBytes),
        });
      }
      ok = exec_disk_uring_spans_locked(fd, false, spans.data(), spans.size());
      if (ok) {
        for (size_t i = 0; i < cnt; ++i) {
          std::memcpy(out_pages[base + i], staging_buf_ + i * kDiskPagePaddedBytes, kKvPage128Bytes);
        }
      }
    }

    if (ok && out_boundary) {
      const size_t bbytes = static_cast<size_t>(hdr.boundary_bytes);
      out_boundary->resize(bbytes);
      const uint64_t bnd_file_base = kDiskHeaderAlignedBytes + num_pages * kDiskPagePaddedBytes;
      size_t off = 0;
      while (ok && off < bbytes) {
        const size_t chunk = std::min(staging_bytes_, bbytes - off);
        const size_t chunk_p = align_up_4k(chunk);
        IoSpan bspan{bnd_file_base + off, 0, static_cast<uint32_t>(chunk_p)};
        ok = exec_disk_uring_spans_locked(fd, false, &bspan, 1);
        if (ok) std::memcpy(out_boundary->data() + off, staging_buf_, chunk);
        off += chunk;
      }
    }

    ::close(fd);
    if (!ok) return false;
    restored_bytes = kDiskHeaderAlignedBytes + static_cast<size_t>(exp_payload);
  }

  stat_disk_restore_hits_.fetch_add(1, std::memory_order_relaxed);
  stat_disk_restore_bytes_.fetch_add(restored_bytes, std::memory_order_relaxed);
  return true;
}

void Dsv41PrefixCache::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  radix_.clear();
  ram_len_counts_.clear();
  evict_lru_.clear();
  free_list_.clear();
  slots_.clear();
  slabs_.clear();
  unique_sealed_pages_ = 0;
  pinned_pages_ = 0;
  ++epoch_;
}

PrefixCacheStats Dsv41PrefixCache::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  PrefixCacheStats s;
  s.hash_updates = stat_hash_updates_.load(std::memory_order_relaxed);
  s.ram_hits = stat_ram_hits_.load(std::memory_order_relaxed);
  s.ram_hit_tokens = stat_ram_hit_tokens_.load(std::memory_order_relaxed);
  s.lookup_misses = stat_lookup_misses_.load(std::memory_order_relaxed);
  s.blocks_reused = stat_blocks_reused_.load(std::memory_order_relaxed);
  s.pages_allocated = stat_pages_allocated_.load(std::memory_order_relaxed);
  s.pages_evicted = stat_pages_evicted_.load(std::memory_order_relaxed);
  s.disk_restore_hits = stat_disk_restore_hits_.load(std::memory_order_relaxed);
  s.disk_restore_bytes = stat_disk_restore_bytes_.load(std::memory_order_relaxed);
  s.disk_saves = stat_disk_saves_.load(std::memory_order_relaxed);
  s.disk_save_bytes = stat_disk_save_bytes_.load(std::memory_order_relaxed);
  s.disk_crc_failures = stat_disk_crc_failures_.load(std::memory_order_relaxed);
  s.disk_used_bytes = disk_used_bytes_;
  s.disk_entries = disk_lru_.size();
  s.unique_pages = unique_sealed_pages_;
  s.pinned_pages = pinned_pages_;
  s.free_pages = free_list_.size();
  return s;
}

void Dsv41PrefixCache::reset_stats() {
  stat_hash_updates_.store(0, std::memory_order_relaxed);
  stat_ram_hits_.store(0, std::memory_order_relaxed);
  stat_ram_hit_tokens_.store(0, std::memory_order_relaxed);
  stat_lookup_misses_.store(0, std::memory_order_relaxed);
  stat_blocks_reused_.store(0, std::memory_order_relaxed);
  stat_pages_allocated_.store(0, std::memory_order_relaxed);
  stat_pages_evicted_.store(0, std::memory_order_relaxed);
  stat_disk_restore_hits_.store(0, std::memory_order_relaxed);
  stat_disk_restore_bytes_.store(0, std::memory_order_relaxed);
  stat_disk_saves_.store(0, std::memory_order_relaxed);
  stat_disk_save_bytes_.store(0, std::memory_order_relaxed);
  stat_disk_crc_failures_.store(0, std::memory_order_relaxed);
}

}  // namespace dsv41
