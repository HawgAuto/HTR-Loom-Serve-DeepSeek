#include <sys/mman.h>
#include "dsv41_weights.hpp"
#include <cstring>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include "htr_soa_repack.hpp"
#include "k3p_packed_format.hpp"
using dsv41::repack_htr_w11_to_wave32_soa_inplace;

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace dsv41 {

namespace {

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + bias) >> 16);
}

void pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset, const std::string& label) {
  uint8_t* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t n = ::pread(fd, out + done, nbytes - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("pread failed on " + label + ": " + std::strerror(errno));
    }
    if (n == 0) {
      throw std::runtime_error("unexpected EOF reading " + label);
    }
    done += static_cast<size_t>(n);
  }
}

void drop_page_cache(int fd, uint64_t offset, uint64_t nbytes) {
  if (fd >= 0 && nbytes > 0) {
    ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(nbytes),
                    POSIX_FADV_DONTNEED);
  }
}

struct ReadJob {
  int fd = -1;
  uint64_t file_offset = 0;
  size_t nbytes = 0;
  void* dst = nullptr;
  std::string label;
  bool drop_after = true;
  bool f32_to_bf16 = false;
  bool is_odirect = false;
  size_t slab_idx = SIZE_MAX;
  size_t slab_off = 0;
};

struct OwnedShard {
  std::string path;
  int fd = -1;
  bool is_odirect = false;
  htr::ShardedSafetensors st;

  explicit OwnedShard(const std::string& p) : path(p), st(htr::ShardedSafetensors::open(p)) {
    static const bool use_odirect = []() {
      const char* e = std::getenv("DSV41_WEIGHT_ODIRECT");
      return !(e && *e && std::atoi(e) == 0);
    }();
    fd = use_odirect ? ::open(p.c_str(), O_RDONLY | O_DIRECT) : -1;
    if (fd >= 0) {
      is_odirect = true;
    } else {
      fd = ::open(p.c_str(), O_RDONLY);
    }
    if (fd < 0) {
      throw std::runtime_error("Failed to open shard for direct pread: " + p);
    }
  }
  ~OwnedShard() {
    if (fd >= 0) ::close(fd);
  }
  OwnedShard(const OwnedShard&) = delete;
  OwnedShard& operator=(const OwnedShard&) = delete;
  OwnedShard(OwnedShard&& o) noexcept : path(std::move(o.path)), fd(o.fd), st(std::move(o.st)) {
    o.fd = -1;
  }
};

const htr::TensorEntry* require_tensor(const OwnedShard& sh, const std::string& name) {
  const auto* e = sh.st.find(name);
  if (!e) {
    throw std::runtime_error("Missing tensor '" + name + "' in " + sh.path);
  }
  return e;
}

std::string layer_file(const std::string& model_dir, const char* subdir, int l) {
  char buf[512];
  std::snprintf(buf, sizeof(buf), "%s/%s/layer_%02d.safetensors", model_dir.c_str(), subdir, l);
  return std::string(buf);
}

void build_fp8_luts(float e4m3_lut[256], float e8m0_lut[256]) {
  for (int i = 0; i < 256; ++i) {
    float sign = (i & 0x80) ? -1.0f : 1.0f;
    int exp = (i >> 3) & 0x0F;
    int mant = i & 0x07;
    if (exp == 0) {
      e4m3_lut[i] = sign * (static_cast<float>(mant) * (1.0f / 512.0f));
    } else if (exp == 15 && mant == 7) {
      e4m3_lut[i] = 0.0f;
    } else {
      e4m3_lut[i] = sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
    }
  }
  for (int i = 0; i < 256; ++i) {
    e8m0_lut[i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 127);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// EmbedRowCache
// ---------------------------------------------------------------------------
EmbedRowCache::~EmbedRowCache() { close(); }

void EmbedRowCache::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  tags_.clear();
  data_.clear();
  cache_bytes_ = 0;
  full_resident_ = false;
}

void EmbedRowCache::open(const std::string& shard_path, uint64_t file_offset,
                         int vocab_size, int hidden_size) {
  close();
  fd_ = ::open(shard_path.c_str(), O_RDONLY);
  if (fd_ < 0) throw std::runtime_error("EmbedRowCache: failed to open " + shard_path);
  // Disable Linux 4 MiB sequential readahead on random 10 KiB token lookups so embed reads
  // never flood the NVMe queue right before Engram L0 io_uring bursts.
  ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
  base_offset_ = file_offset;
  vocab_size_ = vocab_size;
  hidden_size_ = hidden_size;
  row_bytes_ = static_cast<size_t>(hidden_size) * sizeof(uint16_t);

  // Lean default: Top-8K lock-free hot RAM (80 MiB) + SSD cache slots (16 MiB) = 96 MiB total
  // instead of 1,262.5 MiB full host-RAM resident (-1.14 GiB RAM). Opt in to full resident via DSV41_EMBED_SSD_CACHE=0.
  const char* ssd_env = std::getenv("DSV41_EMBED_SSD_CACHE");
  const bool use_ssd_cache = !(ssd_env && *ssd_env && std::atoi(ssd_env) == 0);
  if (!use_ssd_cache) {
    const size_t total_bytes = static_cast<size_t>(vocab_size_) * row_bytes_;
    tags_.clear();
    data_.resize(total_bytes);
    cache_bytes_ = total_bytes;
    constexpr int kReadThreads = 8;
    const int rows_per_thr = (vocab_size_ + kReadThreads - 1) / kReadThreads;
    std::vector<std::thread> thrs;
    thrs.reserve(kReadThreads);
    for (int wi = 0; wi < kReadThreads; ++wi) {
      const int r0 = wi * rows_per_thr;
      const int r1 = std::min(vocab_size_, r0 + rows_per_thr);
      if (r0 >= r1) break;
      thrs.emplace_back([this, r0, r1]() {
        const size_t off_bytes = static_cast<size_t>(r0) * row_bytes_;
        const size_t len_bytes = static_cast<size_t>(r1 - r0) * row_bytes_;
        pread_exact(fd_, data_.data() + off_bytes, len_bytes,
                    base_offset_ + off_bytes, "embed.weight");
      });
    }
    for (auto& th : thrs) th.join();
    ::posix_fadvise(fd_, static_cast<off_t>(base_offset_), static_cast<off_t>(total_bytes), POSIX_FADV_DONTNEED);
    ::close(fd_);
    fd_ = -1;
    full_resident_ = true;
    std::printf("[EmbedRowCache] Resident in host RAM: %.1f MiB (%d x %d BF16)\n",
                static_cast<double>(total_bytes) / (1024.0 * 1024.0), vocab_size_, hidden_size_);
    return;
  }

  int n_slots = kSlots;
  if (const char* es = std::getenv("DSV41_EMBED_SLOTS"); es && *es) {
    n_slots = std::max(1, std::atoi(es));
  }
  tags_.assign(static_cast<size_t>(n_slots), -1);
  cache_bytes_ = static_cast<size_t>(n_slots) * row_bytes_;
  data_.resize(cache_bytes_);

  int n_hot = kHotSlots;
  if (const char* eh = std::getenv("DSV41_EMBED_HOT_SLOTS"); eh && *eh) {
    n_hot = std::max(0, std::atoi(eh));
  }
  n_hot = std::min(n_hot, vocab_size_);
  hot_id_to_slot_.assign(static_cast<size_t>(vocab_size_), -1);
  hot_data_.clear();
  hot_count_ = 0;
  if (n_hot > 0) {
    hot_count_ = n_hot;
    const size_t hot_bytes = static_cast<size_t>(hot_count_) * row_bytes_;
    hot_data_.resize(hot_bytes);
    for (int i = 0; i < hot_count_; ++i) hot_id_to_slot_[static_cast<size_t>(i)] = i;
    constexpr int kHotThreads = 8;
    const int per = (hot_count_ + kHotThreads - 1) / kHotThreads;
    std::vector<std::thread> thrs;
    thrs.reserve(kHotThreads);
    for (int wi = 0; wi < kHotThreads; ++wi) {
      const int r0 = wi * per;
      const int r1 = std::min(hot_count_, r0 + per);
      if (r0 >= r1) break;
      thrs.emplace_back([this, r0, r1]() {
        const size_t off_b = static_cast<size_t>(r0) * row_bytes_;
        const size_t len_b = static_cast<size_t>(r1 - r0) * row_bytes_;
        pread_exact(fd_, hot_data_.data() + off_b, len_b, base_offset_ + off_b, "embed.hot8k");
      });
    }
    for (auto& th : thrs) th.join();
    ::posix_fadvise(fd_, static_cast<off_t>(base_offset_), static_cast<off_t>(hot_bytes), POSIX_FADV_DONTNEED);
    cache_bytes_ += hot_bytes;
    std::printf("[EmbedRowCache] Pre-warmed Top-%d hot cache (%.1f MiB lock-free) + %d SSD slots (%.1f MiB)\n",
                hot_count_, double(hot_bytes) / (1024.0 * 1024.0), n_slots,
                double(static_cast<size_t>(n_slots) * row_bytes_) / (1024.0 * 1024.0));
  }
}

void EmbedRowCache::gather_bf16(const int32_t* token_ids, int T, uint16_t* dst_bf16) const {
  if (full_resident_) {
    for (int t = 0; t < T; ++t) {
      int32_t tid = token_ids[t];
      if (tid < 0 || tid >= vocab_size_) {
        throw std::runtime_error("EmbedRowCache: token_id out of range: " + std::to_string(tid));
      }
      const uint8_t* src_ptr = data_.data() + static_cast<size_t>(tid) * row_bytes_;
      std::memcpy(dst_bf16 + static_cast<size_t>(t) * hidden_size_, src_ptr, row_bytes_);
    }
    return;
  }
  const bool has_hot = (hot_count_ > 0 && static_cast<int>(hot_id_to_slot_.size()) == vocab_size_);
  bool need_lock = false;
  if (has_hot) {
    for (int t = 0; t < T; ++t) {
      int32_t tid = token_ids[t];
      if (tid < 0 || tid >= vocab_size_) {
        throw std::runtime_error("EmbedRowCache: token_id out of range: " + std::to_string(tid));
      }
      int hs = hot_id_to_slot_[static_cast<size_t>(tid)];
      if (hs >= 0) {
        std::memcpy(dst_bf16 + static_cast<size_t>(t) * hidden_size_,
                    hot_data_.data() + static_cast<size_t>(hs) * row_bytes_, row_bytes_);
      } else {
        need_lock = true;
      }
    }
    if (!need_lock) return;
  }
  std::lock_guard<std::mutex> lock(mu_);
  for (int t = 0; t < T; ++t) {
    int32_t tid = token_ids[t];
    if (tid < 0 || tid >= vocab_size_) {
      throw std::runtime_error("EmbedRowCache: token_id out of range: " + std::to_string(tid));
    }
    if (has_hot && hot_id_to_slot_[static_cast<size_t>(tid)] >= 0) continue;
    int slot = tid % static_cast<int>(tags_.size());
    uint8_t* slot_ptr = data_.data() + static_cast<size_t>(slot) * row_bytes_;
    if (tags_[slot] != tid) {
      pread_exact(fd_, slot_ptr, row_bytes_,
                  base_offset_ + static_cast<uint64_t>(tid) * row_bytes_, "embed.weight");
      tags_[slot] = tid;
    }
    std::memcpy(dst_bf16 + static_cast<size_t>(t) * hidden_size_, slot_ptr, row_bytes_);
  }
}

void EmbedRowCache::gather_hc_bf16(const int32_t* token_ids, int T, int hc_mult, uint16_t* dst_h_bf16) const {
  if (!token_ids || !dst_h_bf16 || T <= 0 || hc_mult <= 0) return;
  if (full_resident_) {
    const size_t h_row_elems = static_cast<size_t>(hc_mult) * static_cast<size_t>(hidden_size_);
    auto copy_range = [&](int t0, int t1) {
      for (int t = t0; t < t1; ++t) {
        int32_t tid = token_ids[t];
        if (tid < 0 || tid >= vocab_size_) {
          throw std::runtime_error("EmbedRowCache: token_id out of range: " + std::to_string(tid));
        }
        const uint8_t* src_ptr = data_.data() + static_cast<size_t>(tid) * row_bytes_;
        uint16_t* row_dst = dst_h_bf16 + static_cast<size_t>(t) * h_row_elems;
        for (int m = 0; m < hc_mult; ++m) {
          std::memcpy(row_dst + static_cast<size_t>(m) * hidden_size_, src_ptr, row_bytes_);
        }
      }
    };
    if (T >= 128) {
      const int n_thr = std::min(8, T / 32);
      const int chunk = (T + n_thr - 1) / n_thr;
      std::vector<std::thread> thrs;
      thrs.reserve(n_thr);
      for (int wi = 0; wi < n_thr; ++wi) {
        const int t0 = wi * chunk;
        const int t1 = std::min(T, t0 + chunk);
        if (t0 >= t1) break;
        thrs.emplace_back([copy_range, t0, t1]() { copy_range(t0, t1); });
      }
      for (auto& th : thrs) th.join();
    } else {
      copy_range(0, T);
    }
    return;
  }
  const size_t h_row_elems = static_cast<size_t>(hc_mult) * static_cast<size_t>(hidden_size_);
  const bool has_hot = (hot_count_ > 0 && static_cast<int>(hot_id_to_slot_.size()) == vocab_size_);

  // Fast collision-free path for prefill batches (T >= 64):
  //   1) Serve Top-8K hot tokens directly from lock-free RAM (hot_data_).
  //   2) Deduplicate non-hot tokens by tid and read each unique row once into dst_h_bf16
  //      in parallel across 8 threads (no 1638-slot modulo thrashing or single-thread fallback).
  //   3) Replicate HC_MULT streams and copy duplicates in parallel.
  if (T >= 64) {
    struct MissTask {
      int32_t tid;
      int first_t;
    };
    std::vector<MissTask> uniq_misses;
    std::vector<int> dup_first_t(static_cast<size_t>(T), -1);
    std::vector<int> tok_src(static_cast<size_t>(T), -1);  // >=0: hot_slot, -1: unique miss, -2: dup
    size_t ht_sz = 128;
    while (ht_sz < static_cast<size_t>(T) * 2u) ht_sz <<= 1;
    std::vector<int32_t> ht_key(ht_sz, -1);
    std::vector<int> ht_first(ht_sz, -1);
    const size_t ht_mask = ht_sz - 1u;

    for (int t = 0; t < T; ++t) {
      const int32_t tid = token_ids[t];
      if (tid < 0 || tid >= vocab_size_) {
        throw std::runtime_error("EmbedRowCache: token_id out of range: " + std::to_string(tid));
      }
      if (has_hot) {
        const int hs = hot_id_to_slot_[static_cast<size_t>(tid)];
        if (hs >= 0) {
          tok_src[static_cast<size_t>(t)] = hs;
          continue;
        }
      }
      size_t h = (static_cast<size_t>(tid) * 2654435761u) & ht_mask;
      while (ht_key[h] != -1 && ht_key[h] != tid) h = (h + 1u) & ht_mask;
      if (ht_key[h] == tid) {
        tok_src[static_cast<size_t>(t)] = -2;
        dup_first_t[static_cast<size_t>(t)] = ht_first[h];
      } else {
        ht_key[h] = tid;
        ht_first[h] = t;
        tok_src[static_cast<size_t>(t)] = -1;
        uniq_misses.push_back({tid, t});
      }
    }

    if (!uniq_misses.empty()) {
      const int n_slots = static_cast<int>(tags_.size());
      std::vector<MissTask> ssd_reads;
      ssd_reads.reserve(uniq_misses.size());
      {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& mt : uniq_misses) {
          const int slot = mt.tid % n_slots;
          if (tags_[static_cast<size_t>(slot)] == mt.tid) {
            const uint8_t* slot_ptr = data_.data() + static_cast<size_t>(slot) * row_bytes_;
            uint16_t* row_dst = dst_h_bf16 + static_cast<size_t>(mt.first_t) * h_row_elems;
            std::memcpy(row_dst, slot_ptr, row_bytes_);
          } else {
            ssd_reads.push_back(mt);
          }
        }
      }
      if (!ssd_reads.empty()) {
        const int n_thr = std::min<int>(8, static_cast<int>(ssd_reads.size()));
        std::atomic<size_t> next_i{0};
        std::vector<std::thread> thrs;
        thrs.reserve(n_thr);
        for (int wi = 0; wi < n_thr; ++wi) {
          thrs.emplace_back([&]() {
            while (true) {
              const size_t idx = next_i.fetch_add(1, std::memory_order_relaxed);
              if (idx >= ssd_reads.size()) break;
              const auto& mt = ssd_reads[idx];
              uint16_t* row_dst = dst_h_bf16 + static_cast<size_t>(mt.first_t) * h_row_elems;
              pread_exact(fd_, row_dst, row_bytes_,
                          base_offset_ + static_cast<uint64_t>(mt.tid) * row_bytes_, "embed.weight");
            }
          });
        }
        for (auto& th : thrs) th.join();
      }
    }

    const int n_thr = std::min<int>(8, std::max(1, T / 32));
    const int chunk = (T + n_thr - 1) / n_thr;
    auto fill_range = [&](int t0, int t1) {
      for (int t = t0; t < t1; ++t) {
        const int src = tok_src[static_cast<size_t>(t)];
        uint16_t* row_dst = dst_h_bf16 + static_cast<size_t>(t) * h_row_elems;
        if (src >= 0) {
          const uint8_t* hp = hot_data_.data() + static_cast<size_t>(src) * row_bytes_;
          for (int m = 0; m < hc_mult; ++m) {
            std::memcpy(row_dst + static_cast<size_t>(m) * hidden_size_, hp, row_bytes_);
          }
        } else if (src == -1) {
          for (int m = 1; m < hc_mult; ++m) {
            std::memcpy(row_dst + static_cast<size_t>(m) * hidden_size_, row_dst, row_bytes_);
          }
        }
      }
      for (int t = t0; t < t1; ++t) {
        if (tok_src[static_cast<size_t>(t)] == -2) {
          const uint16_t* src_row = dst_h_bf16 + static_cast<size_t>(dup_first_t[static_cast<size_t>(t)]) * h_row_elems;
          uint16_t* row_dst = dst_h_bf16 + static_cast<size_t>(t) * h_row_elems;
          for (int m = 0; m < hc_mult; ++m) {
            std::memcpy(row_dst + static_cast<size_t>(m) * hidden_size_, src_row, row_bytes_);
          }
        }
      }
    };
    if (n_thr > 1) {
      std::vector<std::thread> thrs;
      thrs.reserve(n_thr);
      for (int wi = 0; wi < n_thr; ++wi) {
        const int t0 = wi * chunk;
        const int t1 = std::min(T, t0 + chunk);
        if (t0 >= t1) break;
        thrs.emplace_back([&, t0, t1]() { fill_range(t0, t1); });
      }
      for (auto& th : thrs) th.join();
    } else {
      fill_range(0, T);
    }
    return;
  }

  std::lock_guard<std::mutex> lock(mu_);
  for (int t = 0; t < T; ++t) {
    int32_t tid = token_ids[t];
    if (tid < 0 || tid >= vocab_size_) {
      throw std::runtime_error("EmbedRowCache: token_id out of range: " + std::to_string(tid));
    }
    int slot = tid % static_cast<int>(tags_.size());
    uint8_t* slot_ptr = data_.data() + static_cast<size_t>(slot) * row_bytes_;
    if (tags_[slot] != tid) {
      pread_exact(fd_, slot_ptr, row_bytes_,
                  base_offset_ + static_cast<uint64_t>(tid) * row_bytes_, "embed.weight");
      tags_[slot] = tid;
    }
    uint16_t* row_dst = dst_h_bf16 + static_cast<size_t>(t) * h_row_elems;
    for (int m = 0; m < hc_mult; ++m) {
      std::memcpy(row_dst + static_cast<size_t>(m) * hidden_size_, slot_ptr, row_bytes_);
    }
  }
}

// ---------------------------------------------------------------------------
// Dsv41Weights
// ---------------------------------------------------------------------------
void Dsv41Weights::release_slabs() {
  head_ = HtrW11Linear{};
  final_norm_.reset();
  dspark_ = Dsv41DSparkWeights{};
  for (auto& lw : layers_) lw = Dsv41LayerWeights{};
  slabs_.clear();
  for (auto& ms : mmap_slabs_) {
    if (ms.base && ms.length > 0) ::munmap(ms.base, ms.length);
  }
  mmap_slabs_.clear();
}

static void pread_odirect_aligned(int fd, void* dst, size_t nbytes, uint64_t offset,
                                  uint8_t* ring, size_t ring_cap, const std::string& label) {
  constexpr size_t kAlign = 4096u;
  if (!ring || ring_cap < 2 * kAlign) {
    pread_exact(fd, dst, nbytes, offset, label);
    return;
  }
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    const uint64_t cur_off = offset + done;
    const uint64_t aln_off = cur_off & ~uint64_t(kAlign - 1);
    const size_t lead = static_cast<size_t>(cur_off - aln_off);
    const size_t rem = nbytes - done;
    const size_t take_max = std::min(rem, ring_cap - lead);
    const size_t aln_len = (lead + take_max + kAlign - 1) & ~size_t(kAlign - 1);
    ssize_t got = 0;
    while (true) {
      got = ::pread(fd, ring, std::min(aln_len, ring_cap), static_cast<off_t>(aln_off));
      if (got < 0 && errno == EINTR) continue;
      break;
    }
    if (got <= static_cast<ssize_t>(lead)) {
      pread_exact(fd, out + done, rem, cur_off, label);
      return;
    }
    const size_t avail = static_cast<size_t>(got) - lead;
    const size_t copy_n = std::min(take_max, avail);
    std::memcpy(out + done, ring + lead, copy_n);
    done += copy_n;
  }
}

MoePrescanInfo Dsv41Weights::prescan_moe(const std::string& model_dir, int load_layers) {
  if (load_layers <= 0 || load_layers > Config::NUM_LAYERS) {
    load_layers = Config::NUM_LAYERS;
  }
  MoePrescanInfo info;
  info.num_layers = load_layers;
  info.layer_pool_id.fill(0u);

  for (int l = 0; l < load_layers; ++l) {
    const std::string path = layer_file(model_dir, "routed_moe", l);
    auto st = htr::ShardedSafetensors::open(path);
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      throw std::runtime_error("prescan_moe: failed to open " + path);
    }
    const std::string pfx = "layers." + std::to_string(l) + ".ffn.experts.";
    auto scan_pool = [&](const char* which, bool is_w13) {
      const std::string p = pfx + which;
      const auto* qw = st.find(p + ".qweight_pool");
      const auto* mt = st.find(p + ".meta");
      const auto* sc = st.find(p + ".scales");
      const auto* su = st.find(p + ".su");
      const auto* sv = st.find(p + ".sv");
      if (!qw || !mt || !sc || !su || !sv) {
        ::close(fd);
        throw std::runtime_error("prescan_moe: missing MoE tensor for " + p);
      }
      info.routed_moe_qw_bytes += qw->nbytes;
      info.routed_moe_meta_bytes += mt->nbytes + sc->nbytes + su->nbytes + sv->nbytes;
      const int E = static_cast<int>(sc->shape[0]);
      if (info.experts_per_layer == 0) info.experts_per_layer = E;
      std::vector<uint64_t> mbuf(static_cast<size_t>(E) * 2u);
      if (mt->nbytes != mbuf.size() * sizeof(uint64_t)) {
        ::close(fd);
        throw std::runtime_error("prescan_moe: unexpected meta size for " + p);
      }
      pread_exact(fd, mbuf.data(), mt->nbytes, mt->file_offset, p + ".meta");
      for (int e = 0; e < E; ++e) {
        const int k4 = static_cast<int>(mbuf[static_cast<size_t>(e) * 2u + 1u] & 0xFFu);
        if (k4 > 0 && k4 < 31) {
          if (is_w13) {
            info.w13_k4_mask |= (1u << k4);
            info.w13_k4_hist[static_cast<size_t>(k4)]++;
          } else {
            info.w2_k4_mask |= (1u << k4);
            info.w2_k4_hist[static_cast<size_t>(k4)]++;
            if (k4 == 16) info.layer_pool_id[static_cast<size_t>(l)] = 1u;
          }
        }
      }
    };
    scan_pool("w13", true);
    scan_pool("w2", false);
    ::close(fd);
  }

  info.is_k3p = (info.w13_k4_mask == HTR_W11_K4_SOA_W13_K3P_MASK) &&
                (info.w2_k4_mask != 0u) &&
                ((info.w2_k4_mask & ~HTR_W11_K4_SOA_W2_K3P_MASK) == 0u);
  return info;
}

void Dsv41Weights::attach_streaming_arena(const htr::HrxBuffer& arena) {
  if (!moe_streaming_) return;
  if (!arena) {
    throw std::runtime_error("Dsv41Weights::attach_streaming_arena: null arena buffer");
  }
  for (int l = 0; l < loaded_layers_; ++l) {
    auto& moe = layers_[static_cast<size_t>(l)].moe;
    auto bind_pool = [&](HtrW11MoePool& pool) {
      pool.qweight_pool = arena.alias_slice(0, arena.size());
      pool.streaming = true;
      pool.is_soa = true;
      auto* m = static_cast<uint64_t*>(pool.meta.host_ptr());
      if (!m) throw std::runtime_error("attach_streaming_arena: meta buffer not host-mapped");
      for (int e = 0; e < pool.E; ++e) {
        m[static_cast<size_t>(e) * 2u + 0u] = K3P_EVICTED_WORD_OFF;
        m[static_cast<size_t>(e) * 2u + 1u] = K3P_EVICTED_META_INFO;
      }
    };
    bind_pool(moe.w13);
    bind_pool(moe.w2);
  }
}

void Dsv41Weights::load(const htr::HrxContext& ctx, const std::string& model_dir,
                        int num_threads, int load_layers, bool load_head, bool load_dspark,
                        bool load_engram, bool moe_streaming) {
  auto t0 = std::chrono::steady_clock::now();
  model_dir_ = model_dir;
  if (load_layers <= 0 || load_layers > Config::NUM_LAYERS) {
    load_layers = Config::NUM_LAYERS;
  }
  loaded_layers_ = load_layers;
  moe_streaming_ = moe_streaming;
  moe_prescan_ = prescan_moe(model_dir, load_layers);
  resident_bytes_ = 0;
  dspark_.loaded = false;
  dspark_.resident_bytes = 0;

  release_slabs();
  static const bool use_slab_pack = []() {
    const char* e = std::getenv("DSV41_WEIGHT_SLABS");
    return !(e && *e && std::atoi(e) == 0);
  }();
  static const int hugepage_mode = []() {
    const char* e = std::getenv("DSV41_WEIGHT_HUGEPAGES");
    return (e && *e) ? std::atoi(e) : 0; // 0=normal KFD BO, 1=MADV_HUGEPAGE+import, 2=MAP_HUGETLB+import
  }();
  constexpr size_t kMaxSlabBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
  constexpr size_t kSlabAlign = 256u;
  constexpr size_t kHugeAlign = 2u * 1024u * 1024u;
  struct SlabAllocReq {
    htr::HrxBuffer* dst_buf = nullptr;
    size_t slab_idx = 0;
    size_t off = 0;
    size_t nbytes = 0;
  };
  std::vector<size_t> slab_sizes;
  std::vector<SlabAllocReq> slab_reqs;
  slab_reqs.reserve(4096);
  auto plan_slab = [&](htr::HrxBuffer& target, size_t nbytes, size_t& out_idx, size_t& out_off) {
    const size_t aln = (nbytes + kSlabAlign - 1) & ~(kSlabAlign - 1);
    if (slab_sizes.empty() || slab_sizes.back() + aln > kMaxSlabBytes) {
      slab_sizes.push_back(0);
    }
    out_idx = slab_sizes.size() - 1;
    out_off = slab_sizes.back();
    slab_sizes.back() += aln;
    slab_reqs.push_back(SlabAllocReq{&target, out_idx, out_off, nbytes});
  };
  std::vector<ReadJob> jobs;
  jobs.reserve(4096);

  const char* keep_hcfn_env = std::getenv("DSV41_KEEP_F32_HCFN");
  const bool keep_f32_hcfn = (keep_hcfn_env && std::atoi(keep_hcfn_env) != 0);
  uint64_t hcfn_saved_bytes = 0;
  int hcfn_converted = 0;

  auto alloc_enqueue_into = [&](htr::HrxBuffer& dst_buf, const OwnedShard& sh, const std::string& name) {
    const auto* e = require_tensor(sh, name);
    const size_t nb = static_cast<size_t>(e->nbytes);
    if (use_slab_pack) {
      size_t si = 0, so = 0;
      plan_slab(dst_buf, nb, si, so);
      jobs.push_back(ReadJob{sh.fd, e->file_offset, nb, nullptr, name, true, false, sh.is_odirect, si, so});
    } else {
      dst_buf = ctx.alloc_buffer(nb, true, true);
      jobs.push_back(ReadJob{sh.fd, e->file_offset, nb, dst_buf.host_ptr(), name, true, false, sh.is_odirect});
    }
    resident_bytes_ += e->nbytes;
  };

  auto alloc_enqueue_f32_as_bf16_into = [&](htr::HrxBuffer& dst_buf, const OwnedShard& sh, const std::string& name) {
    const auto* e = require_tensor(sh, name);
    if (!keep_f32_hcfn && e->dtype == "F32") {
      if ((e->nbytes % sizeof(float)) != 0) {
        throw std::runtime_error("F32 tensor byte size not divisible by 4: " + name);
      }
      const size_t n_elems = static_cast<size_t>(e->nbytes) / sizeof(float);
      const size_t dst_bytes = n_elems * sizeof(uint16_t);
      if (use_slab_pack) {
        size_t si = 0, so = 0;
        plan_slab(dst_buf, dst_bytes, si, so);
        jobs.push_back(ReadJob{sh.fd, e->file_offset, static_cast<size_t>(e->nbytes), nullptr, name, true, true, sh.is_odirect, si, so});
      } else {
        dst_buf = ctx.alloc_buffer(dst_bytes, true, true);
        jobs.push_back(ReadJob{sh.fd, e->file_offset, static_cast<size_t>(e->nbytes), dst_buf.host_ptr(), name, true, true, sh.is_odirect});
      }
      resident_bytes_ += dst_bytes;
      hcfn_saved_bytes += (e->nbytes - dst_bytes);
      ++hcfn_converted;
      return;
    }
    alloc_enqueue_into(dst_buf, sh, name);
  };

  auto load_htr_linear_into = [&](HtrW11Linear& w, const OwnedShard& sh, const std::string& prefix) {
    const auto* qe = require_tensor(sh, prefix + ".htr_qweight");
    if (qe->shape.size() != 3 || (qe->shape[2] & 1) != 0) {
      throw std::runtime_error("Unexpected HTR-W1.1 qweight shape for " + prefix);
    }
    w.M = static_cast<int>(qe->shape[0] * 16);
    w.N = static_cast<int>(qe->shape[1] * 16);
    w.k4 = static_cast<int>(qe->shape[2] / 2);
    alloc_enqueue_into(w.qweight, sh, prefix + ".htr_qweight");
    alloc_enqueue_into(w.scales,  sh, prefix + ".htr_scales");
    alloc_enqueue_into(w.su,      sh, prefix + ".htr_su");
    alloc_enqueue_into(w.sv,      sh, prefix + ".htr_sv");
  };

  auto load_woa8_packed = [&](const OwnedShard& sh,
                              const std::string& base_pfx) -> HtrW11Woa8Packed {
    HtrW11Woa8Packed wp;
    const htr::TensorEntry* qes[Config::O_GROUPS];
    const htr::TensorEntry* ses[Config::O_GROUPS];
    const htr::TensorEntry* ues[Config::O_GROUPS];
    const htr::TensorEntry* ves[Config::O_GROUPS];
    for (int g = 0; g < Config::O_GROUPS; ++g) {
      const std::string pfx = base_pfx + ".g" + std::to_string(g);
      qes[g] = sh.st.find(pfx + ".htr_qweight");
      ses[g] = sh.st.find(pfx + ".htr_scales");
      ues[g] = sh.st.find(pfx + ".htr_su");
      ves[g] = sh.st.find(pfx + ".htr_sv");
      if (!qes[g] || !ses[g] || !ues[g] || !ves[g]) {
        return {};
      }
      if (qes[g]->shape.size() != 3 || (qes[g]->shape[2] & 1) != 0) {
        return {};
      }
    }
    const int M_g = static_cast<int>(qes[0]->shape[0] * 16);
    const int N_g = static_cast<int>(qes[0]->shape[1] * 16);
    const int k4 = static_cast<int>(qes[0]->shape[2] / 2);
    const size_t g_qw = static_cast<size_t>(qes[0]->nbytes);
    const size_t g_sc = static_cast<size_t>(ses[0]->nbytes);
    const size_t g_su = static_cast<size_t>(ues[0]->nbytes);
    const size_t g_sv = static_cast<size_t>(ves[0]->nbytes);
    for (int g = 1; g < Config::O_GROUPS; ++g) {
      if (static_cast<int>(qes[g]->shape[0] * 16) != M_g ||
          static_cast<int>(qes[g]->shape[1] * 16) != N_g ||
          static_cast<int>(qes[g]->shape[2] / 2) != k4 ||
          static_cast<size_t>(qes[g]->nbytes) != g_qw ||
          static_cast<size_t>(ses[g]->nbytes) != g_sc ||
          static_cast<size_t>(ues[g]->nbytes) != g_su ||
          static_cast<size_t>(ves[g]->nbytes) != g_sv) {
        return {};
      }
    }
    wp.M_g = M_g;
    wp.N_g = N_g;
    wp.k4 = k4;
    wp.group_qw_bytes = g_qw;
    wp.group_sc_bytes = g_sc;
    wp.group_su_bytes = g_su;
    wp.group_sv_bytes = g_sv;
    const size_t G = static_cast<size_t>(Config::O_GROUPS);
    wp.qweight = ctx.alloc_buffer(G * g_qw, true, true);
    wp.scales  = ctx.alloc_buffer(G * g_sc, true, true);
    wp.su      = ctx.alloc_buffer(G * g_su, true, true);
    wp.sv      = ctx.alloc_buffer(G * g_sv, true, true);
    resident_bytes_ += G * (g_qw + g_sc + g_su + g_sv);
    auto* q_dst = static_cast<uint8_t*>(wp.qweight.host_ptr());
    auto* s_dst = static_cast<uint8_t*>(wp.scales.host_ptr());
    auto* u_dst = static_cast<uint8_t*>(wp.su.host_ptr());
    auto* v_dst = static_cast<uint8_t*>(wp.sv.host_ptr());
    for (int g = 0; g < Config::O_GROUPS; ++g) {
      const std::string pfx = base_pfx + ".g" + std::to_string(g);
      jobs.push_back(ReadJob{sh.fd, qes[g]->file_offset, g_qw,
                             q_dst + static_cast<size_t>(g) * g_qw,
                             pfx + ".htr_qweight", true, false, sh.is_odirect});
      jobs.push_back(ReadJob{sh.fd, ses[g]->file_offset, g_sc,
                             s_dst + static_cast<size_t>(g) * g_sc,
                             pfx + ".htr_scales", true, false, sh.is_odirect});
      jobs.push_back(ReadJob{sh.fd, ues[g]->file_offset, g_su,
                             u_dst + static_cast<size_t>(g) * g_su,
                             pfx + ".htr_su", true, false, sh.is_odirect});
      jobs.push_back(ReadJob{sh.fd, ves[g]->file_offset, g_sv,
                             v_dst + static_cast<size_t>(g) * g_sv,
                             pfx + ".htr_sv", true, false, sh.is_odirect});
    }
    return wp;
  };

  auto load_moe_pool_into = [&](HtrW11MoePool& p, const OwnedShard& sh, const std::string& prefix,
                                bool skip_qweight = false) {
    const auto* sc_e = require_tensor(sh, prefix + ".scales");
    const auto* su_e = require_tensor(sh, prefix + ".su");
    if (sc_e->shape.size() != 2) {
      throw std::runtime_error("Unexpected MoE scales shape for " + prefix);
    }
    p.E = static_cast<int>(sc_e->shape[0]);
    p.M = static_cast<int>(sc_e->shape[1]);
    p.shared_layer_su = (su_e->shape.size() == 1);
    p.N = static_cast<int>((p.shared_layer_su ? su_e->shape[0] : su_e->shape[1]) * 8);
    p.streaming = skip_qweight;
    if (!skip_qweight) {
      alloc_enqueue_into(p.qweight_pool, sh, prefix + ".qweight_pool");
    }
    alloc_enqueue_into(p.meta,         sh, prefix + ".meta");
    alloc_enqueue_into(p.scales,       sh, prefix + ".scales");
    alloc_enqueue_into(p.su,           sh, prefix + ".su");
    alloc_enqueue_into(p.sv,           sh, prefix + ".sv");
  };

  // Deferred CPU transform jobs (small tensors: eng_xk_w fusion, indexer.wq_b FP8->BF16 dequant)
  struct EngramFuseJob {
    int fd;
    uint64_t q_off, k_off;
    size_t nbytes;
    float* dst;
    std::string label;
  };
  struct Fp8DequantJob {
    int fd;
    uint64_t w_off, s_off;
    int M, N, sm, sn;
    uint16_t* dst;
    std::string label;
  };
  std::vector<EngramFuseJob> eng_jobs;
  std::vector<Fp8DequantJob> fp8_jobs;

  // Keep shard fds alive until all parallel preads complete.
  std::vector<OwnedShard> shards;
  shards.reserve(1 + 1 + static_cast<size_t>(load_layers) * 4 + (load_dspark ? Config::NUM_DRAFT_LAYERS : 0));

  // 1. Top unquantized tensors (embed.weight via the row cache, plus the three image delimiter embeddings)
  {
    shards.emplace_back(model_dir + "/unquantized/top.safetensors");
    const auto& top = shards.back();
    const auto* emb_e = require_tensor(top, "embed.weight");
    embed_.open(top.path, emb_e->file_offset,
                static_cast<int>(emb_e->shape[0]), static_cast<int>(emb_e->shape[1]));
    alloc_enqueue_into(final_norm_, top, "norm.weight");
    auto load_host_bf16 = [&](const std::string& tname, std::vector<uint16_t>& dst) {
      dst.clear();
      const auto* te = top.st.find(tname);
      if (!te || te->nbytes != static_cast<size_t>(Config::HIDDEN_SIZE) * sizeof(uint16_t)) return;
      dst.resize(static_cast<size_t>(Config::HIDDEN_SIZE));
      int tfd = ::open(top.path.c_str(), O_RDONLY);
      if (tfd >= 0) {
        pread_exact(tfd, dst.data(), te->nbytes, te->file_offset, tname.c_str());
        ::close(tfd);
      } else {
        dst.clear();
      }
    };
    load_host_bf16("image_start", image_start_);
    load_host_bf16("image_newline", image_newline_);
    load_host_bf16("image_end", image_end_);
  }

  // 2. LM Head (HTR-W1.1 K5)
  if (load_head) {
    shards.emplace_back(model_dir + "/dense/head.safetensors");
    load_htr_linear_into(head_, shards.back(), "head");
  }

  // 3. Per-layer weights (allocate on main thread, enqueue zero-copy pread jobs)
  for (int l = 0; l < load_layers; ++l) {
    auto& lw = layers_[static_cast<size_t>(l)];
    const std::string pfx = "layers." + std::to_string(l) + ".";

    shards.emplace_back(layer_file(model_dir, "dense", l));
    const auto& sh_dense = shards.back();
    load_htr_linear_into(lw.wq_a, sh_dense, pfx + "attn.wq_a");
    load_htr_linear_into(lw.wq_b, sh_dense, pfx + "attn.wq_b");
    load_htr_linear_into(lw.wkv, sh_dense, pfx + "attn.wkv");
    lw.wo_a_packed = load_woa8_packed(sh_dense, pfx + "attn.wo_a");
    if (!lw.wo_a_packed.valid()) {
      for (int g = 0; g < Config::O_GROUPS; ++g) {
        load_htr_linear_into(lw.wo_a[g], sh_dense, pfx + "attn.wo_a.g" + std::to_string(g));
      }
    }
    load_htr_linear_into(lw.wo_b, sh_dense, pfx + "attn.wo_b");
    if (load_engram && Config::engram_idx(l) >= 0) {
      lw.has_engram = true;
      load_htr_linear_into(lw.eng_wkv, sh_dense, pfx + "engram.wkv");
    }

    shards.emplace_back(layer_file(model_dir, "shared_experts", l));
    const auto& sh_exp = shards.back();
    load_htr_linear_into(lw.sh_w1, sh_exp, pfx + "ffn.shared_experts.w1");
    load_htr_linear_into(lw.sh_w2, sh_exp, pfx + "ffn.shared_experts.w2");
    load_htr_linear_into(lw.sh_w3, sh_exp, pfx + "ffn.shared_experts.w3");

    shards.emplace_back(layer_file(model_dir, "routed_moe", l));
    const auto& sh_moe = shards.back();
    load_moe_pool_into(lw.moe.w13, sh_moe, pfx + "ffn.experts.w13", moe_streaming);
    load_moe_pool_into(lw.moe.w2, sh_moe, pfx + "ffn.experts.w2", moe_streaming);

    shards.emplace_back(layer_file(model_dir, "unquantized", l));
    const auto& sh_unq = shards.back();
    alloc_enqueue_into(lw.attn_norm, sh_unq, pfx + "attn_norm.weight");
    alloc_enqueue_into(lw.ffn_norm, sh_unq, pfx + "ffn_norm.weight");
    alloc_enqueue_into(lw.q_norm, sh_unq, pfx + "attn.q_norm.weight");
    alloc_enqueue_into(lw.kv_norm, sh_unq, pfx + "attn.kv_norm.weight");
    alloc_enqueue_into(lw.attn_sink, sh_unq, pfx + "attn.attn_sink");
    alloc_enqueue_into(lw.hc_attn_base, sh_unq, pfx + "hc_attn_base");
    alloc_enqueue_into(lw.hc_attn_scale, sh_unq, pfx + "hc_attn_scale");
    alloc_enqueue_f32_as_bf16_into(lw.hc_attn_fn, sh_unq, pfx + "hc_attn_fn");
    alloc_enqueue_into(lw.hc_ffn_base, sh_unq, pfx + "hc_ffn_base");
    alloc_enqueue_into(lw.hc_ffn_scale, sh_unq, pfx + "hc_ffn_scale");
    alloc_enqueue_f32_as_bf16_into(lw.hc_ffn_fn, sh_unq, pfx + "hc_ffn_fn");
    alloc_enqueue_into(lw.gate_w, sh_unq, pfx + "ffn.gate.weight");
    alloc_enqueue_into(lw.gate_bias, sh_unq, pfx + "ffn.gate.bias");
    if (sh_unq.st.find(pfx + "ffn.gate.bias_vl") != nullptr) {
      alloc_enqueue_into(lw.gate_bias_vl, sh_unq, pfx + "ffn.gate.bias_vl");
    }

    if (lw.has_engram) {
      const auto* qe = require_tensor(sh_unq, pfx + "engram.q_weight");
      const auto* ke = require_tensor(sh_unq, pfx + "engram.k_weight");
      const size_t elems = static_cast<size_t>(Config::HC_MULT) * Config::HIDDEN_SIZE;
      lw.eng_xk_w = ctx.alloc_buffer(elems * sizeof(float), true, true);
      resident_bytes_ += elems * sizeof(float);
      eng_jobs.push_back(EngramFuseJob{
          sh_unq.fd, qe->file_offset, ke->file_offset, qe->nbytes,
          static_cast<float*>(lw.eng_xk_w.host_ptr()), pfx + "engram.xk_w"});
    }

    if (Config::is_kv_source(l)) {
      lw.has_compressor = true;
      alloc_enqueue_into(lw.comp_norm, sh_unq, pfx + "attn.compressor.norm.weight");
      alloc_enqueue_into(lw.comp_wkv, sh_unq, pfx + "attn.compressor.wkv.weight");
      if (Config::compress_ratio(l) > 1) {
        alloc_enqueue_into(lw.comp_wgate, sh_unq, pfx + "attn.compressor.wgate.weight");
      }
    }

    if (Config::is_index_source(l)) {
      lw.has_indexer = true;
      alloc_enqueue_into(lw.idx_weights_proj, sh_unq, pfx + "attn.indexer.weights_proj.weight");
      const auto* we = require_tensor(sh_unq, pfx + "attn.indexer.wq_b.weight");
      const auto* se = require_tensor(sh_unq, pfx + "attn.indexer.wq_b.scale");
      int M = static_cast<int>(we->shape[0]);
      int N = static_cast<int>(we->shape[1]);
      int sm = static_cast<int>(se->shape[0]);
      int sn = static_cast<int>(se->shape[1]);
      size_t out_bytes = static_cast<size_t>(M) * N * sizeof(uint16_t);
      lw.idx_wq_b_bf16 = ctx.alloc_buffer(out_bytes, true, true);
      resident_bytes_ += out_bytes;
      fp8_jobs.push_back(Fp8DequantJob{
          sh_unq.fd, we->file_offset, se->file_offset, M, N, sm, sn,
          static_cast<uint16_t*>(lw.idx_wq_b_bf16.host_ptr()), pfx + "attn.indexer.wq_b"});
      if (sh_unq.st.find(pfx + "attn.indexer.wk.weight")) {
        lw.has_indexer_kv = true;
        alloc_enqueue_into(lw.idx_wk, sh_unq, pfx + "attn.indexer.wk.weight");
        alloc_enqueue_into(lw.idx_k_norm, sh_unq, pfx + "attn.indexer.k_norm.weight");
      }
    }
  }

  // 3b. Optional DSpark-5 HTR draft layers (draft/mtp_00..02.safetensors, ~3.55 GiB).
  if (load_dspark) {
    const uint64_t bytes_before = resident_bytes_;
    int n_draft_load = Config::NUM_DRAFT_LAYERS;
    if (const char* ev = std::getenv("DSV41_DSPARK_LAYERS"); ev && *ev) {
      n_draft_load = std::max(1, std::min(Config::NUM_DRAFT_LAYERS, std::atoi(ev)));
    }
    for (int dl = 0; dl < n_draft_load; ++dl) {
      char mbuf[512];
      std::snprintf(mbuf, sizeof(mbuf), "%s/draft/mtp_%02d.safetensors", model_dir.c_str(), dl);
      shards.emplace_back(std::string(mbuf));
      const auto& sh_mtp = shards.back();
      const std::string pfx = "mtp." + std::to_string(dl) + ".";
      auto& lw = dspark_.layers[static_cast<size_t>(dl)];

      if (dl == 0) {
        load_htr_linear_into(dspark_.main_proj, sh_mtp, pfx + "main_proj");
        alloc_enqueue_into(dspark_.main_norm, sh_mtp, pfx + "main_norm.weight");
      }

      load_htr_linear_into(lw.wq_a, sh_mtp, pfx + "attn.wq_a");
      load_htr_linear_into(lw.wq_b, sh_mtp, pfx + "attn.wq_b");
      load_htr_linear_into(lw.wkv, sh_mtp, pfx + "attn.wkv");
      lw.wo_a_packed = load_woa8_packed(sh_mtp, pfx + "attn.wo_a");
      if (!lw.wo_a_packed.valid()) {
        for (int g = 0; g < Config::O_GROUPS; ++g) {
          load_htr_linear_into(lw.wo_a[g], sh_mtp, pfx + "attn.wo_a.g" + std::to_string(g));
        }
      }
      load_htr_linear_into(lw.wo_b, sh_mtp, pfx + "attn.wo_b");

      load_htr_linear_into(lw.sh_w1, sh_mtp, pfx + "ffn.shared_experts.w1");
      load_htr_linear_into(lw.sh_w2, sh_mtp, pfx + "ffn.shared_experts.w2");
      load_htr_linear_into(lw.sh_w3, sh_mtp, pfx + "ffn.shared_experts.w3");

      load_moe_pool_into(lw.moe.w13, sh_mtp, pfx + "ffn.experts.w13");
      load_moe_pool_into(lw.moe.w2, sh_mtp, pfx + "ffn.experts.w2");

      alloc_enqueue_into(lw.attn_norm, sh_mtp, pfx + "attn_norm.weight");
      alloc_enqueue_into(lw.ffn_norm, sh_mtp, pfx + "ffn_norm.weight");
      alloc_enqueue_into(lw.q_norm, sh_mtp, pfx + "attn.q_norm.weight");
      alloc_enqueue_into(lw.kv_norm, sh_mtp, pfx + "attn.kv_norm.weight");
      alloc_enqueue_into(lw.attn_sink, sh_mtp, pfx + "attn.attn_sink");

      alloc_enqueue_into(lw.hc_attn_base, sh_mtp, pfx + "hc_attn_base");
      alloc_enqueue_into(lw.hc_attn_scale, sh_mtp, pfx + "hc_attn_scale");
      alloc_enqueue_f32_as_bf16_into(lw.hc_attn_fn, sh_mtp, pfx + "hc_attn_fn");
      alloc_enqueue_into(lw.hc_ffn_base, sh_mtp, pfx + "hc_ffn_base");
      alloc_enqueue_into(lw.hc_ffn_scale, sh_mtp, pfx + "hc_ffn_scale");
      alloc_enqueue_f32_as_bf16_into(lw.hc_ffn_fn, sh_mtp, pfx + "hc_ffn_fn");

      alloc_enqueue_into(lw.gate_w, sh_mtp, pfx + "ffn.gate.weight");
      alloc_enqueue_into(lw.gate_bias, sh_mtp, pfx + "ffn.gate.bias");

      if (dl == n_draft_load - 1) {
        const auto* sh_tail = &sh_mtp;
        if (n_draft_load < Config::NUM_DRAFT_LAYERS && !sh_mtp.st.find(pfx + "norm.weight")) {
          char tbuf[512];
          std::snprintf(tbuf, sizeof(tbuf), "%s/draft/mtp_%02d.safetensors",
                        model_dir.c_str(), Config::NUM_DRAFT_LAYERS - 1);
          shards.emplace_back(std::string(tbuf));
          sh_tail = &shards.back();
        }
        const std::string tpfx = (sh_tail == &sh_mtp)
            ? pfx : ("mtp." + std::to_string(Config::NUM_DRAFT_LAYERS - 1) + ".");
        alloc_enqueue_into(dspark_.final_norm, *sh_tail, tpfx + "norm.weight");
        alloc_enqueue_into(dspark_.markov_embed, *sh_tail, tpfx + "markov_head.embed.weight");
        alloc_enqueue_into(dspark_.markov_head, *sh_tail, tpfx + "markov_head.head.weight");
        alloc_enqueue_into(dspark_.conf_proj, *sh_tail, tpfx + "confidence_head.proj.weight");
      }
    }
    dspark_.resident_bytes = resident_bytes_ - bytes_before;
    dspark_.loaded = true;
  }

  // 3c. Materialize slab-packed backing BOs (with optional 2 MiB hugepages via import_buffer).
  if (use_slab_pack && !slab_sizes.empty()) {
    slabs_.reserve(slab_sizes.size());
    for (size_t si = 0; si < slab_sizes.size(); ++si) {
      const size_t raw_sz = slab_sizes[si];
      const size_t alloc_sz = (raw_sz + kHugeAlign - 1) & ~(kHugeAlign - 1);
      bool imported = false;
      if (hugepage_mode == 2) {
        void* p = ::mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (p != MAP_FAILED) {
          mmap_slabs_.push_back(MmapSlab{p, alloc_sz});
          slabs_.push_back(ctx.import_buffer(p, alloc_sz, true));
          imported = true;
        }
      }
      if (!imported && hugepage_mode >= 1) {
        void* p = ::mmap(nullptr, alloc_sz + kHugeAlign, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
          uintptr_t aligned = (reinterpret_cast<uintptr_t>(p) + kHugeAlign - 1) & ~(kHugeAlign - 1);
          ::madvise(reinterpret_cast<void*>(aligned), alloc_sz, MADV_HUGEPAGE);
          mmap_slabs_.push_back(MmapSlab{p, alloc_sz + kHugeAlign});
          slabs_.push_back(ctx.import_buffer(reinterpret_cast<void*>(aligned), alloc_sz, true));
          imported = true;
        }
      }
      if (!imported) {
        slabs_.push_back(ctx.alloc_buffer(alloc_sz, true, true));
      }
    }
    for (const auto& r : slab_reqs) {
      *r.dst_buf = slabs_[r.slab_idx].alias_slice(r.off, r.nbytes);
    }
    for (auto& j : jobs) {
      if (j.slab_idx != SIZE_MAX) {
        j.dst = static_cast<uint8_t*>(slabs_[j.slab_idx].host_ptr()) + j.slab_off;
      }
    }
    std::printf("[WEIGHT_SLABS] Packed %zu tensors into %zu slab BO(s) (hugepage_mode=%d)\n",
                slab_reqs.size(), slabs_.size(), hugepage_mode);
  }

  // 4. Execute all direct pread jobs in parallel (zero duplicate host copies).
  const int n_workers = std::max(1, std::min(num_threads, static_cast<int>(jobs.size())));
  std::atomic<size_t> next_job{0};
  std::mutex err_mu;
  std::string first_err;
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(n_workers));
  for (int w = 0; w < n_workers; ++w) {
    workers.emplace_back([&]() {
      std::vector<float> f32_scratch;
      constexpr size_t kWorkerRingBytes = 8u * 1024u * 1024u; // 64 MiB aggregate across 8 workers
      void* raw_ring = nullptr;
      if (::posix_memalign(&raw_ring, 4096u, kWorkerRingBytes) != 0) raw_ring = nullptr;
      auto* od_ring = static_cast<uint8_t*>(raw_ring);
      try {
        while (true) {
          size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
          if (idx >= jobs.size()) break;
          const auto& j = jobs[idx];
          if (j.f32_to_bf16) {
            const size_t n_elems = j.nbytes / sizeof(float);
            if (f32_scratch.size() < n_elems) f32_scratch.resize(n_elems);
            if (j.is_odirect) {
              pread_odirect_aligned(j.fd, f32_scratch.data(), j.nbytes, j.file_offset,
                                    od_ring, kWorkerRingBytes, j.label);
            } else {
              pread_exact(j.fd, f32_scratch.data(), j.nbytes, j.file_offset, j.label);
              if (j.drop_after) drop_page_cache(j.fd, j.file_offset, j.nbytes);
            }
            auto* dst = static_cast<uint16_t*>(j.dst);
            for (size_t i = 0; i < n_elems; ++i) {
              dst[i] = f32_to_bf16_rne(f32_scratch[i]);
            }
          } else {
            if (j.is_odirect) {
              pread_odirect_aligned(j.fd, j.dst, j.nbytes, j.file_offset,
                                    od_ring, kWorkerRingBytes, j.label);
            } else {
              pread_exact(j.fd, j.dst, j.nbytes, j.file_offset, j.label);
              if (j.drop_after) drop_page_cache(j.fd, j.file_offset, j.nbytes);
            }
          }
        }
      } catch (const std::exception& ex) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (first_err.empty()) first_err = ex.what();
      }
      if (raw_ring) ::free(raw_ring);
    });
  }
  for (auto& th : workers) th.join();
  if (!first_err.empty()) throw std::runtime_error("Dsv41Weights load error: " + first_err);

  static const bool no_soa_head = []() {
    const char* e = std::getenv("DSV41_NO_SOA_HEAD");
    return (e && *e && std::atoi(e) != 0);
  }();
  if (!no_soa_head && load_head && head_.valid() && head_.k4 == 20 &&
      ((head_.M / 16) % 4) == 0 && ((head_.N / 16) % 8) == 0) {
    repack_htr_w11_to_wave32_soa_inplace(
        static_cast<uint32_t*>(head_.qweight.host_ptr()),
        static_cast<uint32_t>(head_.M / 16),
        static_cast<uint32_t>(head_.N / 16),
        head_.k4);
    head_.is_soa = true;
    std::printf("[SOA_HEAD] repacked lm_head %dx%d k4=%d in-place (0 B extra RAM)\n", head_.M, head_.N, head_.k4);
  }
  // DSV41_SOA_DENSE_MODE: big (default: wo_b+sh_w2), wob (wo_b only), all (all 6 k4=20), off (none).
  static const int soa_dense_mode = []() {
    const char* no = std::getenv("DSV41_NO_SOA_DENSE");
    if (no && *no && std::atoi(no) != 0) return 0;
    const char* m = std::getenv("DSV41_SOA_DENSE_MODE");
    if (m && *m) {
      if (std::strcmp(m, "off") == 0) return 0;
      if (std::strcmp(m, "wob") == 0) return 1;
      if (std::strcmp(m, "big") == 0) return 2;
      if (std::strcmp(m, "all") == 0) return 3;
    }
    return 2; // big: wo_b + sh_w2 (proven wins at B=4..16 and T=512..4096 without small-M split-K loss)
  }();
  if (soa_dense_mode > 0) {
    auto t_sd0 = std::chrono::steady_clock::now();
    std::vector<HtrW11Linear*> dlist;
    static const bool no_soa_wqb = []() {
      const char* e = std::getenv("DSV41_NO_SOA_WQB");
      return e && *e && std::atoi(e) != 0;
    }();
    auto push_if_ok = [&](HtrW11Linear& w) {
      if (w.valid() && (w.k4 == 20 || w.k4 == 16) && ((w.M / 16) % 4) == 0 && ((w.N / 16) % 8) == 0) {
        dlist.push_back(&w);
      }
    };
    auto push_k12_if_ok = [&](HtrW11Linear& w) {
      if (w.valid() && w.k4 == 12 && ((w.M / 16) % 4) == 0 && ((w.N / 16) % 8) == 0) {
        dlist.push_back(&w);
      }
    };
    static const bool no_soa_engram = []() {
      const char* e = std::getenv("DSV41_NO_SOA_ENGRAM");
      return e && *e && std::atoi(e) != 0;
    }();
    for (auto& lw : layers_) {
      push_if_ok(lw.wo_b);
      if (!no_soa_wqb && lw.wq_b.k4 == 16) push_if_ok(lw.wq_b);
      if (soa_dense_mode >= 2) push_if_ok(lw.sh_w2);
      if (!no_soa_engram && lw.has_engram) push_if_ok(lw.eng_wkv);
      if (soa_dense_mode >= 3) {
        push_if_ok(lw.wq_a);
        push_if_ok(lw.wkv);
        push_if_ok(lw.sh_w1);
        push_if_ok(lw.sh_w3);
      }
    }
    static const bool no_soa_dspark = []() {
      const char* e = std::getenv("DSV41_NO_SOA_DSPARK");
      return e && *e && std::atoi(e) != 0;
    }();
    if (!no_soa_dspark && dspark_.loaded) {
      push_if_ok(dspark_.main_proj);
      for (auto& dw : dspark_.layers) {
        if (!dw.wq_a.valid()) continue;
        push_if_ok(dw.wo_b);
        push_if_ok(dw.sh_w1);
        push_if_ok(dw.sh_w2);
        push_if_ok(dw.sh_w3);
        push_if_ok(dw.wq_a);
        push_if_ok(dw.wkv);
        static const bool no_soa_k12 = []() {
          const char* e = std::getenv("DSV41_NO_SOA_K12");
          return e && *e && std::atoi(e) != 0;
        }();
        if (!no_soa_k12) push_k12_if_ok(dw.wq_b);
      }
    }
    if (!dlist.empty()) {
      std::atomic<size_t> next_d{0};
      std::vector<std::thread> dth;
      const int nw = std::max(1, std::min(num_threads, static_cast<int>(dlist.size())));
      for (int wi = 0; wi < nw; ++wi) {
        dth.emplace_back([&]() {
          while (true) {
            size_t di = next_d.fetch_add(1, std::memory_order_relaxed);
            if (di >= dlist.size()) break;
            HtrW11Linear* w = dlist[di];
            repack_htr_w11_to_wave32_soa_inplace(
                static_cast<uint32_t*>(w->qweight.host_ptr()),
                static_cast<uint32_t>(w->M / 16),
                static_cast<uint32_t>(w->N / 16),
                w->k4);
            w->is_soa = true;
          }
        });
      }
      for (auto& th : dth) th.join();
      double sd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sd0).count();
      std::printf("[SOA_DENSE] repacked %zu dense (k16+k20) tensors in %.1f ms (0 B extra RAM)\n", dlist.size(), sd_ms);
    }
  }
  static const bool no_soa_woa = []() {
    const char* e = std::getenv("DSV41_NO_SOA_WOA");
    return e && *e && std::atoi(e) != 0;
  }();
  if (!no_soa_woa && soa_dense_mode > 0) {
    auto t_w0 = std::chrono::steady_clock::now();
    std::vector<HtrW11Woa8Packed*> wlist;
    for (auto& lw : layers_) {
      auto& wp = lw.wo_a_packed;
      if (wp.valid() && wp.k4 == 16 && ((wp.M_g / 16) % 4) == 0 && ((wp.N_g / 16) % 8) == 0) {
        wlist.push_back(&wp);
      }
    }
    static const bool no_soa_dspark_woa = []() {
      const char* e = std::getenv("DSV41_NO_SOA_DSPARK");
      return e && *e && std::atoi(e) != 0;
    }();
    if (!no_soa_dspark_woa && dspark_.loaded) {
      for (auto& dw : dspark_.layers) {
        auto& wp = dw.wo_a_packed;
        static const bool no_soa_k12_woa = []() {
          const char* e = std::getenv("DSV41_NO_SOA_K12");
          return e && *e && std::atoi(e) != 0;
        }();
        if (wp.valid() && (wp.k4 == 16 || (!no_soa_k12_woa && wp.k4 == 12)) && ((wp.M_g / 16) % 4) == 0 && ((wp.N_g / 16) % 8) == 0) {
          wlist.push_back(&wp);
        }
      }
    }
    if (!wlist.empty()) {
      std::atomic<size_t> next_w{0};
      std::vector<std::thread> wth;
      const int nw = std::max(1, std::min(num_threads, static_cast<int>(wlist.size())));
      for (int wi = 0; wi < nw; ++wi) {
        wth.emplace_back([&]() {
          while (true) {
            size_t i = next_w.fetch_add(1, std::memory_order_relaxed);
            if (i >= wlist.size()) break;
            HtrW11Woa8Packed* wp = wlist[i];
            auto* base = static_cast<uint32_t*>(wp->qweight.host_ptr());
            const size_t g_words = wp->group_qw_bytes / sizeof(uint32_t);
            for (int g = 0; g < Config::O_GROUPS; ++g) {
              repack_htr_w11_to_wave32_soa_inplace(
                  base + static_cast<size_t>(g) * g_words,
                  static_cast<uint32_t>(wp->M_g / 16),
                  static_cast<uint32_t>(wp->N_g / 16),
                  wp->k4);
            }
            wp->is_soa = true;
          }
        });
      }
      for (auto& th : wth) th.join();
      double ws_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_w0).count();
      std::printf("[SOA_WOA8] repacked %zu packed wo_a layers (8 groups each, k4=16) in %.1f ms (0 B extra RAM)\n", wlist.size(), ws_ms);
    }
  }
  static const bool soa_moe = []() {
    const char* e = std::getenv("DSV41_SOA_MOE");
    return !(e && *e && std::atoi(e) == 0);
  }();
  if (soa_moe) {
    auto t_sm0 = std::chrono::steady_clock::now();
    struct PoolJob {
      HtrW11MoePool* pool;
      bool is_w13;
      int layer_idx;
      bool is_draft;
    };
    std::vector<PoolJob> pools;
    for (int l = 0; l < load_layers; ++l) {
      if (layers_[static_cast<size_t>(l)].moe.w13.valid())
        pools.push_back({&layers_[static_cast<size_t>(l)].moe.w13, true, l, false});
      if (layers_[static_cast<size_t>(l)].moe.w2.valid())
        pools.push_back({&layers_[static_cast<size_t>(l)].moe.w2, false, l, false});
    }
    static const bool no_soa_dspark_moe = []() {
      const char* e = std::getenv("DSV41_NO_SOA_DSPARK");
      return e && *e && std::atoi(e) != 0;
    }();
    if (!no_soa_dspark_moe && dspark_.loaded) {
      for (int l = 0; l < static_cast<int>(dspark_.layers.size()); ++l) {
        if (dspark_.layers[static_cast<size_t>(l)].moe.w13.valid())
          pools.push_back({&dspark_.layers[static_cast<size_t>(l)].moe.w13, true, l, true});
        if (dspark_.layers[static_cast<size_t>(l)].moe.w2.valid())
          pools.push_back({&dspark_.layers[static_cast<size_t>(l)].moe.w2, false, l, true});
      }
    }
    // Fail-fast authoritative .meta validation across all pools BEFORE repacking (zero silent skips)
    uint32_t model_w13_mask = 0u, model_w2_mask = 0u;
    size_t k7_w13 = 0, k7_w2 = 0, k12_w2 = 0;
    for (const auto& pj : pools) {
      HtrW11MoePool* pool = pj.pool;
      if ((pool->M % 64) != 0 || (pool->N % 256) != 0) {
        throw std::runtime_error(
            "[SOA_MOE] pool alignment error: " + std::string(pj.is_draft ? "draft." : "") +
            "L" + std::to_string(pj.layer_idx) + (pj.is_w13 ? ".w13" : ".w2") +
            " M=" + std::to_string(pool->M) + " N=" + std::to_string(pool->N));
      }
      const uint32_t mt = static_cast<uint32_t>(pool->M / 16);
      const uint32_t nt = static_cast<uint32_t>(pool->N / 16);
      const uint64_t total_words = pool->streaming ? 0ULL : (pool->qweight_pool.size() / sizeof(uint32_t));
      const uint64_t* meta = static_cast<const uint64_t*>(pool->meta.host_ptr());
      const uint32_t allowed_mask = pj.is_w13
          ? (HTR_W11_K4_SOA_W13_MASK | HTR_W11_K4_SOA_W13_K3P_MASK)
          : (HTR_W11_K4_SOA_W2_MASK  | HTR_W11_K4_SOA_W2_K3P_MASK);
      pool->k4_mask = 0u;
      pool->k4_hist.fill(0u);
      if (pool->streaming) pool->orig_meta_info.resize(static_cast<size_t>(pool->E));
      for (int e_idx = 0; e_idx < pool->E; ++e_idx) {
        const uint64_t minfo = meta[e_idx * 2 + 1];
        const int k4 = static_cast<int>(minfo & 0xFFu);
        if (k4 <= 0 || k4 >= 31 || ((allowed_mask >> k4) & 1u) == 0u) {
          char hexbuf[16];
          std::snprintf(hexbuf, sizeof(hexbuf), "0x%06X", allowed_mask);
          throw std::runtime_error(
              "[SOA_MOE] unsupported k4=" + std::to_string(k4) + " in " +
              std::string(pj.is_draft ? "draft." : "") + "L" + std::to_string(pj.layer_idx) +
              (pj.is_w13 ? ".w13" : ".w2") + " expert=" + std::to_string(e_idx) +
              " (allowed_mask=" + std::string(hexbuf) + ")");
        }
        if (pool->streaming) {
          pool->orig_meta_info[static_cast<size_t>(e_idx)] = minfo;
        } else {
          const uint64_t woff = meta[e_idx * 2 + 0];
          const uint64_t e_words = uint64_t(mt) * uint64_t(nt) * uint64_t(2 * k4);
          if ((woff & 3u) != 0u || woff + e_words > total_words) {
            throw std::runtime_error(
                "[SOA_MOE] pool OOB/unaligned expert in " +
                std::string(pj.is_draft ? "draft." : "") + "L" + std::to_string(pj.layer_idx) +
                (pj.is_w13 ? ".w13" : ".w2") + " expert=" + std::to_string(e_idx) +
                " woff=" + std::to_string(woff) + " e_words=" + std::to_string(e_words) +
                " total_words=" + std::to_string(total_words));
          }
        }
        pool->k4_mask |= (1u << k4);
        pool->k4_hist[static_cast<size_t>(k4)]++;
      }
      if (!pj.is_draft) {
        if (pj.is_w13) {
          model_w13_mask |= pool->k4_mask;
          k7_w13 += pool->k4_hist[7];
        } else {
          model_w2_mask |= pool->k4_mask;
          k7_w2 += pool->k4_hist[7];
          k12_w2 += pool->k4_hist[12];
        }
      }
    }
    std::atomic<size_t> next_p{0};
    std::atomic<size_t> n_exp_done{0};
    std::vector<std::thread> sth;
    const int nw = std::max(1, std::min(num_threads, static_cast<int>(pools.size())));
    for (int wi = 0; wi < nw; ++wi) {
      sth.emplace_back([&]() {
        while (true) {
          size_t pi = next_p.fetch_add(1, std::memory_order_relaxed);
          if (pi >= pools.size()) break;
          HtrW11MoePool* pool = pools[pi].pool;
          if (pool->streaming) {
            pool->is_soa = true;
            continue;
          }
          const uint32_t mt = static_cast<uint32_t>(pool->M / 16);
          const uint32_t nt = static_cast<uint32_t>(pool->N / 16);
          uint32_t* qbase = static_cast<uint32_t*>(pool->qweight_pool.host_ptr());
          const uint64_t* meta = static_cast<const uint64_t*>(pool->meta.host_ptr());
          for (int e_idx = 0; e_idx < pool->E; ++e_idx) {
            const uint64_t woff = meta[e_idx * 2 + 0];
            const int k4 = static_cast<int>(meta[e_idx * 2 + 1] & 0xFFu);
            repack_htr_w11_to_wave32_soa_inplace(qbase + woff, mt, nt, k4);
          }
          pool->is_soa = true;
          n_exp_done.fetch_add(static_cast<size_t>(pool->E), std::memory_order_relaxed);
        }
      });
    }
    for (auto& th : sth) th.join();
    double sm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sm0).count();
    std::printf("[SOA_MOE] repacked %zu pools (%zu experts) in %.2f s (w13_k4=0x%06X w2_k4=0x%06X k7_w13=%zu k7_w2=%zu k12_w2=%zu, 0 B extra RAM)\n",
                pools.size(), n_exp_done.load(), sm_s, model_w13_mask, model_w2_mask, k7_w13, k7_w2, k12_w2);
  }

  // 5. Run tiny CPU transforms (eng_xk_w fusion & indexer.wq_b FP8->BF16 dequant).
  void* aux_ring_raw = nullptr;
  constexpr size_t kAuxRingBytes = 4u * 1024u * 1024u;
  if (::posix_memalign(&aux_ring_raw, 4096u, kAuxRingBytes) != 0) aux_ring_raw = nullptr;
  auto* aux_ring = static_cast<uint8_t*>(aux_ring_raw);
  auto read_any = [&](int fd, void* dst, size_t nbytes, uint64_t off, const std::string& lbl) {
    if (aux_ring) {
      pread_odirect_aligned(fd, dst, nbytes, off, aux_ring, kAuxRingBytes, lbl);
    } else {
      pread_exact(fd, dst, nbytes, off, lbl);
      drop_page_cache(fd, off, nbytes);
    }
  };
  for (const auto& ej : eng_jobs) {
    const size_t n = ej.nbytes / sizeof(uint16_t);
    std::vector<uint16_t> qw(n), kw(n);
    read_any(ej.fd, qw.data(), ej.nbytes, ej.q_off, ej.label + ".q");
    read_any(ej.fd, kw.data(), ej.nbytes, ej.k_off, ej.label + ".k");
    for (size_t i = 0; i < n; ++i) {
      ej.dst[i] = bf16_to_f32(qw[i]) * bf16_to_f32(kw[i]);
    }
  }

  float e4m3_lut[256], e8m0_lut[256];
  build_fp8_luts(e4m3_lut, e8m0_lut);
  for (const auto& fj : fp8_jobs) {
    const size_t wbytes = static_cast<size_t>(fj.M) * fj.N;
    const size_t sbytes = static_cast<size_t>(fj.sm) * fj.sn;
    std::vector<uint8_t> wraw(wbytes), sraw(sbytes);
    read_any(fj.fd, wraw.data(), wbytes, fj.w_off, fj.label + ".w");
    read_any(fj.fd, sraw.data(), sbytes, fj.s_off, fj.label + ".s");
    for (int r = 0; r < fj.M; ++r) {
      const int sr = r >> 5;
      const uint8_t* wr = wraw.data() + static_cast<size_t>(r) * fj.N;
      const uint8_t* srow = sraw.data() + static_cast<size_t>(sr) * fj.sn;
      uint16_t* dr = fj.dst + static_cast<size_t>(r) * fj.N;
      for (int c = 0; c < fj.N; ++c) {
        float val = e4m3_lut[wr[c]] * e8m0_lut[srow[c >> 5]];
        dr[c] = f32_to_bf16_rne(val);
      }
    }
  }

  // Verify MoE meta shared_layer_su flag matches tensor shape on each layer.
  for (int l = 0; l < load_layers; ++l) {
    const auto& pool = layers_[static_cast<size_t>(l)].moe.w13;
    const auto* m = static_cast<const uint64_t*>(pool.meta.host_ptr());
    uint32_t flags = static_cast<uint32_t>((m[1] >> 16) & 0xffffu);
    bool flag_shared = (flags & HTR_W11_FLAG_SHARED_LAYER_SU) != 0;
    if (flag_shared != pool.shared_layer_su) {
      throw std::runtime_error("MoE w13 shared_layer_su mismatch at layer " + std::to_string(l));
    }
  }
  if (dspark_.loaded) {
    for (int dl = 0; dl < Config::NUM_DRAFT_LAYERS; ++dl) {
      const auto& pool = dspark_.layers[static_cast<size_t>(dl)].moe.w13;
      if (!pool.valid()) continue;
      const auto* m = static_cast<const uint64_t*>(pool.meta.host_ptr());
      uint32_t flags = static_cast<uint32_t>((m[1] >> 16) & 0xffffu);
      bool flag_shared = (flags & HTR_W11_FLAG_SHARED_LAYER_SU) != 0;
      if (flag_shared != pool.shared_layer_su) {
        throw std::runtime_error("DSpark MoE w13 shared_layer_su mismatch at mtp layer " +
                                 std::to_string(dl));
      }
    }
  }

  if (aux_ring_raw) ::free(aux_ring_raw);

  if (hcfn_converted > 0) {
    std::printf("[Dsv41Weights] hc_fn F32->BF16 RNE: %d tensors converted (saved %.2f MiB VRAM)\n",
                hcfn_converted, static_cast<double>(hcfn_saved_bytes) / (1024.0 * 1024.0));
  } else if (keep_f32_hcfn) {
    std::printf("[Dsv41Weights] DSV41_KEEP_F32_HCFN=1: keeping hc_fn in F32\n");
  }
  load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace dsv41
