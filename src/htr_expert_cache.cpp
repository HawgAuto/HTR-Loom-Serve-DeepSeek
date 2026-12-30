#include "htr_expert_cache.hpp"
#include "htr_soa_repack.hpp"
#include "safetensors.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif
#ifndef IORING_SETUP_DEFER_TASKRUN
#define IORING_SETUP_DEFER_TASKRUN (1U << 13)
#endif
#ifndef IORING_REGISTER_FILES
#define IORING_REGISTER_FILES 2
#endif
#ifndef IOSQE_FIXED_FILE
#define IOSQE_FIXED_FILE (1U << 0)
#endif

namespace dsv41 {

static inline uint64_t tl_now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count());
}

namespace {


double read_mem_available_gib() {
  std::ifstream f("/proc/meminfo");
  std::string key;
  uint64_t kb = 0;
  std::string unit;
  while (f >> key >> kb >> unit) {
    if (key == "MemAvailable:") {
      return static_cast<double>(kb) / (1024.0 * 1024.0);
    }
  }
  return 0.0;
}

void pread_exact_ec(int fd, void* dst, size_t nbytes, uint64_t off, const std::string& lbl) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("HtrExpertCache pread failed (" + lbl + "): " + std::strerror(errno));
    }
    if (r == 0) throw std::runtime_error("HtrExpertCache unexpected EOF (" + lbl + ")");
    done += static_cast<size_t>(r);
  }
}

}  // namespace

HtrExpertCache::HtrExpertCache() {
  expert_to_slot_.fill(-1);
  for (int i = 0; i < kMaxExperts; ++i) {
    expert_resident_[i].store(0u, std::memory_order_relaxed);
  }
  a1out_ring_.fill(-1);
  a1out_present_.fill(0u);
}

HtrExpertCache::~HtrExpertCache() { shutdown(); }

void HtrExpertCache::init(const htr::HrxContext& ctx,
                          const std::string& model_dir,
                          const Options& opts,
                          NvmeIoArbiter* arbiter) {
  shutdown();
  opts_ = opts;
  arbiter_ = arbiter;
  const int n_layers = std::max(1, std::min(Config::NUM_LAYERS, opts_.load_layers));
  disk_locs_.assign(kMaxExperts, DiskLoc{});

  int found_a = 0, found_b = 0;
  used_packed_ = false;
  num_stripes_ = 0;

  // 1. Open pre-repacked Wave32-SoA stripe files if --packed-dirs was provided
  if (!opts_.packed_dirs.empty()) {
    const std::string idx_path = opts_.packed_dirs[0] + "/k3p_index.bin";
    int ifd = ::open(idx_path.c_str(), O_RDONLY);
    if (ifd < 0) {
      throw std::runtime_error("HtrExpertCache: failed to open packed index " + idx_path);
    }
    K3pIndexHeader hdr{};
    pread_exact_ec(ifd, &hdr, sizeof(hdr), 0, idx_path);
    if (std::memcmp(hdr.magic, "HTRK3P01", 8) != 0 || (hdr.version != 1 && hdr.version != 2 && hdr.version != 3)) {
      ::close(ifd);
      throw std::runtime_error("HtrExpertCache: invalid k3p_index.bin header in " + idx_path);
    }
    if (hdr.num_stripes != opts_.packed_dirs.size()) {
      ::close(ifd);
      throw std::runtime_error("HtrExpertCache: packed_dirs count (" +
                               std::to_string(opts_.packed_dirs.size()) +
                               ") != index num_stripes (" + std::to_string(hdr.num_stripes) + ")");
    }
    const size_t total_recs = static_cast<size_t>(hdr.num_layers) * static_cast<size_t>(hdr.experts_per_layer);
    std::vector<K3pExpertRec> recs(total_recs);
    pread_exact_ec(ifd, recs.data(), recs.size() * sizeof(K3pExpertRec), sizeof(hdr), idx_path);
    ::close(ifd);

    num_stripes_ = static_cast<int>(hdr.num_stripes);
    std::vector<int> fd_a(hdr.num_stripes, -1), fd_b(hdr.num_stripes, -1);
    std::vector<int> fidx_a(hdr.num_stripes, -1), fidx_b(hdr.num_stripes, -1);
    std::vector<int> drv_a(hdr.num_stripes, 0), drv_b(hdr.num_stripes, 0);

    for (uint32_t s = 0; s < hdr.num_stripes; ++s) {
      const std::string pa = opts_.packed_dirs[s] + "/k3p_poolA_s" + std::to_string(s) + ".bin";
      const std::string pb = opts_.packed_dirs[s] + "/k3p_poolB_s" + std::to_string(s) + ".bin";
      int fa = ::open(pa.c_str(), O_RDONLY | O_DIRECT);
      if (fa < 0) fa = ::open(pa.c_str(), O_RDONLY);
      int fb = ::open(pb.c_str(), O_RDONLY | O_DIRECT);
      if (fb < 0) fb = ::open(pb.c_str(), O_RDONLY);
      if (fa < 0 || fb < 0) {
        if (fa >= 0) ::close(fa);
        if (fb >= 0) ::close(fb);
        throw std::runtime_error("HtrExpertCache: failed to open packed stripe files in " + opts_.packed_dirs[s]);
      }
      fd_a[s] = fa;
      fd_b[s] = fb;
      fidx_a[s] = static_cast<int>(fixed_fds_.size());
      fixed_fds_.push_back(fa);
      open_fds_.push_back(fa);
      fidx_b[s] = static_cast<int>(fixed_fds_.size());
      fixed_fds_.push_back(fb);
      open_fds_.push_back(fb);
      drv_a[s] = arbiter_ ? arbiter_->register_fd(fa) : static_cast<int>(s);
      drv_b[s] = arbiter_ ? arbiter_->register_fd(fb) : static_cast<int>(s);
    }

    const int use_layers = std::min<int>(n_layers, static_cast<int>(hdr.num_layers));
    const int E = static_cast<int>(hdr.experts_per_layer);
    for (int l = 0; l < use_layers; ++l) {
      for (int e = 0; e < E; ++e) {
        const int gid = l * Config::N_ROUTED_EXPERTS + e;
        const auto& rec = recs[static_cast<size_t>(l) * E + e];
        if (!rec.valid || rec.stripe >= hdr.num_stripes) continue;
        DiskLoc loc;
        loc.pool_id = rec.pool_id;
        if ((hdr.version == 2 || hdr.version == 3) && hdr.num_stripes >= 2) {
          loc.intra_striped = true;
          loc.fd = (rec.pool_id == 0) ? fd_a[0] : fd_b[0];
          loc.fixed_idx = (rec.pool_id == 0) ? fidx_a[0] : fidx_b[0];
          loc.drive_id = (rec.pool_id == 0) ? drv_a[0] : drv_b[0];
          loc.fd2 = (rec.pool_id == 0) ? fd_a[1] : fd_b[1];
          loc.fixed_idx2 = (rec.pool_id == 0) ? fidx_a[1] : fidx_b[1];
          loc.drive_id2 = (rec.pool_id == 0) ? drv_a[1] : drv_b[1];
          const uint64_t w0 = (hdr.version == 3 && hdr.stripe_weights[0] > 0) ? hdr.stripe_weights[0] : 1u;
          const uint64_t w1 = (hdr.version == 3 && hdr.stripe_weights[1] > 0) ? hdr.stripe_weights[1] : 1u;
          const uint64_t wsum = w0 + w1;
          const uint32_t w13_s0 = static_cast<uint32_t>((static_cast<uint64_t>(rec.w13_bytes) * w0 / wsum) & ~4095ull);
          const uint32_t w2_s0  = static_cast<uint32_t>((static_cast<uint64_t>(rec.w2_bytes)  * w0 / wsum) & ~4095ull);
          const uint32_t w13_s1 = rec.w13_bytes - w13_s0;
          const uint32_t w2_s1  = rec.w2_bytes  - w2_s0;
          const uint64_t stride0 = static_cast<uint64_t>(w13_s0) + static_cast<uint64_t>(w2_s0);
          const uint64_t stride1 = static_cast<uint64_t>(w13_s1) + static_cast<uint64_t>(w2_s1);
          const uint64_t slot_idx = stride0 ? (rec.file_off / stride0) : 0u;
          loc.w13_s0_bytes = w13_s0;
          loc.w2_s0_bytes  = w2_s0;
          loc.w13_file_off  = rec.file_off;
          loc.w2_file_off   = rec.file_off + w13_s0;
          loc.w13_file_off2 = slot_idx * stride1;
          loc.w2_file_off2  = loc.w13_file_off2 + w13_s1;
        } else {
          loc.fd = (rec.pool_id == 0) ? fd_a[rec.stripe] : fd_b[rec.stripe];
          loc.fixed_idx = (rec.pool_id == 0) ? fidx_a[rec.stripe] : fidx_b[rec.stripe];
          loc.drive_id = (rec.pool_id == 0) ? drv_a[rec.stripe] : drv_b[rec.stripe];
          loc.w13_file_off = rec.file_off;
          loc.w2_file_off = rec.file_off + rec.w13_bytes;
        }
        loc.w13_k4 = rec.w13_k4;
        loc.w2_k4 = rec.w2_k4;
        loc.w13_bytes = rec.w13_bytes;
        loc.w2_bytes = rec.w2_bytes;
        loc.w13_info = rec.w13_info;
        loc.w2_info = rec.w2_info;
        loc.is_raw_safetensors = false;
        loc.valid = true;
        disk_locs_[gid] = loc;
        if (rec.pool_id == 0) found_a++; else found_b++;
      }
    }
    used_packed_ = true;
  } else {
    // Zero-extra-disk raw safetensors fallback (CPU Wave32-SoA repack on completion)
    const char* env_fb = std::getenv("DSV41_K3P_NOCOMP_FALLBACK");
    const bool allow_fb = opts_.allow_raw_fallback || (env_fb && *env_fb && std::atoi(env_fb) != 0);
    if (!allow_fb) {
      throw std::runtime_error(
          "HtrExpertCache: --packed-dirs required (or set DSV41_K3P_NOCOMP_FALLBACK=1 for slower raw safetensors fallback)");
    }
    num_stripes_ = 1;
    for (int l = 0; l < n_layers; ++l) {
      char buf[512];
      std::snprintf(buf, sizeof(buf), "%s/routed_moe/layer_%02d.safetensors", model_dir.c_str(), l);
      const std::string spath(buf);
      auto st = htr::ShardedSafetensors::open(spath);
      int fd = ::open(spath.c_str(), O_RDONLY);
      if (fd < 0) throw std::runtime_error("HtrExpertCache: failed to open " + spath);
      const int drv = arbiter_ ? arbiter_->register_fd(fd) : 0;
      const int fidx = static_cast<int>(fixed_fds_.size());
      fixed_fds_.push_back(fd);
      open_fds_.push_back(fd);

      const std::string pfx = "layers." + std::to_string(l) + ".ffn.experts.";
      const auto* w13_qw = st.find(pfx + "w13.qweight_pool");
      const auto* w13_mt = st.find(pfx + "w13.meta");
      const auto* w2_qw  = st.find(pfx + "w2.qweight_pool");
      const auto* w2_mt  = st.find(pfx + "w2.meta");
      if (!w13_qw || !w13_mt || !w2_qw || !w2_mt) {
        throw std::runtime_error("HtrExpertCache: missing MoE tensors in " + spath);
      }
      constexpr int E = Config::N_ROUTED_EXPERTS;
      std::vector<uint64_t> m13(E * 2), m2(E * 2);
      pread_exact_ec(fd, m13.data(), w13_mt->nbytes, w13_mt->file_offset, "w13.meta");
      pread_exact_ec(fd, m2.data(),  w2_mt->nbytes,  w2_mt->file_offset,  "w2.meta");

      uint8_t pool_id = 0;
      for (int e = 0; e < E; ++e) {
        if ((m2[e * 2 + 1] & 0xFFu) == 16) pool_id = 1;
      }
      for (int e = 0; e < E; ++e) {
        const int gid = l * E + e;
        const int k13 = static_cast<int>(m13[e * 2 + 1] & 0xFFu);
        const int k2  = static_cast<int>(m2[e * 2 + 1] & 0xFFu);
        DiskLoc loc;
        loc.fd = fd;
        loc.fixed_idx = fidx;
        loc.drive_id = drv;
        loc.pool_id = pool_id;
        loc.w13_k4 = static_cast<uint8_t>(k13);
        loc.w2_k4 = static_cast<uint8_t>(k2);
        loc.w13_file_off = w13_qw->file_offset + m13[e * 2 + 0] * 4ULL;
        loc.w2_file_off  = w2_qw->file_offset  + m2[e * 2 + 0]  * 4ULL;
        loc.w13_bytes = static_cast<uint32_t>((4608 / 16) * (5120 / 16) * (2 * k13) * 4u);
        loc.w2_bytes  = static_cast<uint32_t>((5120 / 16) * (2304 / 16) * (2 * k2)  * 4u);
        loc.w13_info = m13[e * 2 + 1];
        loc.w2_info  = m2[e * 2 + 1];
        loc.is_raw_safetensors = true;
        loc.valid = true;
        disk_locs_[gid] = loc;
        if (pool_id == 0) found_a++; else found_b++;
      }
    }
  }

  // 2. Determine two-pool slot counts (fail-fast anti-OOM guard!)
  const double avail_gib = read_mem_available_gib();
  if (opts_.num_slots_a > 0 || opts_.num_slots_b > 0) {
    num_slots_a_ = std::max(0, opts_.num_slots_a);
    num_slots_b_ = std::max(0, opts_.num_slots_b);
  } else {
    double target_gib = opts_.cache_gib;
    if (target_gib <= 0.0) {
      target_gib = avail_gib - opts_.headroom_gib;
    }
    if (avail_gib > 0.0 && target_gib > avail_gib - 2.0) {
      throw std::runtime_error(
          "HtrExpertCache: requested cache (" + std::to_string(target_gib) +
          " GiB) exceeds MemAvailable - 2 GiB (" + std::to_string(avail_gib - 2.0) + " GiB)");
    }
    if (target_gib < 1.8) {
      throw std::runtime_error(
          "HtrExpertCache: insufficient MemAvailable for minimum 64+64 expert slots (avail=" +
          std::to_string(avail_gib) + " GiB, headroom=" + std::to_string(opts_.headroom_gib) + " GiB)");
    }
    const size_t target_bytes = static_cast<size_t>(target_gib * (1024.0 * 1024.0 * 1024.0));
    float paf_raw = opts_.pool_a_frac;
    if (const char* ep = std::getenv("DSV41_POOL_A_FRAC"); ep && *ep) {
      paf_raw = static_cast<float>(std::atof(ep));
    }
    const float paf = std::clamp(paf_raw, 0.05f, 0.95f);
    if (found_a == 0) {
      num_slots_a_ = 0;
      num_slots_b_ = std::max(16, static_cast<int>(target_bytes / K3P_POOL_B_BYTES));
    } else if (found_b == 0) {
      num_slots_a_ = std::max(16, static_cast<int>(target_bytes / K3P_POOL_A_BYTES));
      num_slots_b_ = 0;
    } else {
      num_slots_a_ = std::max(64, static_cast<int>((static_cast<double>(target_bytes) * paf) / K3P_POOL_A_BYTES));
      const size_t used_a = static_cast<size_t>(num_slots_a_) * K3P_POOL_A_BYTES;
      const size_t rem_b = (target_bytes > used_a) ? (target_bytes - used_a) : 0;
      num_slots_b_ = std::max(64, static_cast<int>(rem_b / K3P_POOL_B_BYTES));
    }
  }
  num_slots_ = num_slots_a_ + num_slots_b_;
  if (num_slots_ <= 0) {
    throw std::runtime_error("HtrExpertCache: zero total slots");
  }

  const size_t raw_bytes = static_cast<size_t>(num_slots_a_) * K3P_POOL_A_BYTES +
                           static_cast<size_t>(num_slots_b_) * K3P_POOL_B_BYTES;
  total_bytes_ = align_up(raw_bytes, 2ULL << 20);

  // 3. Allocate contiguous 2 MiB-aligned UMA arena with MADV_NOHUGEPAGE and import ONCE into HRX!
  void* mem = ::mmap(nullptr, total_bytes_, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) {
    throw std::runtime_error("HtrExpertCache: mmap failed for " +
                             std::to_string(total_bytes_ >> 20) + " MiB");
  }
  ::madvise(mem, total_bytes_, MADV_NOHUGEPAGE);
  base_ = static_cast<uint8_t*>(mem);
  for (size_t off = 0; off < total_bytes_; off += (2ULL << 20)) {
    base_[off] = 0;
  }

  // host_cached=false -> HRX_MEMORY_TYPE_HOST_COHERENT | DEVICE_VISIBLE (zero stale host cache!)
  arena_buf_ = ctx.import_buffer(base_, total_bytes_, /*host_cached=*/false);

  // 4. Initialize two-pool slot tables
  slots_.assign(static_cast<size_t>(num_slots_), Slot{});
  free_list_a_.clear();
  free_list_b_.clear();
  free_list_a_.reserve(static_cast<size_t>(num_slots_a_));
  free_list_b_.reserve(static_cast<size_t>(num_slots_b_));

  size_t cur_off = 0;
  for (int i = 0; i < num_slots_a_; ++i) {
    slots_[i].byte_off = cur_off;
    slots_[i].pool_id = 0;
    cur_off += K3P_POOL_A_BYTES;
  }
  for (int i = num_slots_a_; i < num_slots_; ++i) {
    slots_[i].byte_off = cur_off;
    slots_[i].pool_id = 1;
    cur_off += K3P_POOL_B_BYTES;
  }
  for (int i = num_slots_a_ - 1; i >= 0; --i) free_list_a_.push_back(i);
  for (int i = num_slots_ - 1; i >= num_slots_a_; --i) free_list_b_.push_back(i);

  slot_ready_flags_ = std::make_unique<std::atomic<uint8_t>[]>(static_cast<size_t>(num_slots_));
  {
    const char* te = std::getenv("DSV41_MISS_TIMELINE");
    timeline_enabled_ = (te && *te && std::strcmp(te, "0") != 0);
    if (timeline_enabled_) slot_tl_.assign(static_cast<size_t>(num_slots_), HtrSlotTimeline{});
  }
  for (int i = 0; i < num_slots_; ++i) slot_ready_flags_[i].store(0u, std::memory_order_relaxed);
  expert_to_slot_.fill(-1);
  for (int i = 0; i < kMaxExperts; ++i) expert_resident_[i].store(0u, std::memory_order_relaxed);
  for (auto& lp : layer_preds_) lp.clear();
  a1out_ring_.fill(-1);
  a1out_present_.fill(0u);
  a1out_pos_ = 0;
  a1_target_frac_ = 0.20f;
  use_eb_hyp_ = true;
  use_s3fifo_ = false;
  if (const char* pol = std::getenv("DSV41_CACHE_POLICY"); pol && *pol) {
    if (std::strcmp(pol, "s3fifo") == 0 || std::strcmp(pol, "S3FIFO") == 0) {
      use_eb_hyp_ = false; use_s3fifo_ = true;
    } else if (std::strcmp(pol, "2q") == 0 || std::strcmp(pol, "2Q") == 0) {
      use_eb_hyp_ = false; use_s3fifo_ = false;
    } else if (std::strcmp(pol, "ebhyp") == 0 || std::strcmp(pol, "EBHYP") == 0) {
      use_eb_hyp_ = true; use_s3fifo_ = false;
    }
  }
  s3_small_frac_ = 0.16f;
  if (const char* sf = std::getenv("DSV41_S3_SMALL_FRAC"); sf && *sf) {
    s3_small_frac_ = std::clamp(static_cast<float>(std::atof(sf)), 0.05f, 0.45f);
  }
  hyp_prior_w_ = 0.5f;
  if (const char* pw = std::getenv("DSV41_HYP_PW"); pw && *pw) {
    hyp_prior_w_ = std::clamp(static_cast<float>(std::atof(pw)), 0.0f, 50.0f);
  }
  hyp_decay_ = 0.9998f;
  if (const char* hd = std::getenv("DSV41_HYP_DECAY"); hd && *hd) {
    hyp_decay_ = std::clamp(static_cast<float>(std::atof(hd)), 0.90f, 1.0f);
  }
  hyp_burst_decay_ = 0.940f;
  if (const char* hbd = std::getenv("DSV41_HYP_BURST_DECAY"); hbd && *hbd) {
    hyp_burst_decay_ = std::clamp(static_cast<float>(std::atof(hbd)), 0.80f, 1.0f);
  }
  hyp_ema_mpt_ = 8.0f;
  hyp_log_age_ = true;
  if (const char* am = std::getenv("DSV41_HYP_AGE_MODE"); am && *am) {
    if (std::strcmp(am, "pow125") == 0 || std::strcmp(am, "POW125") == 0) hyp_log_age_ = false;
    else if (std::strcmp(am, "log25") == 0 || std::strcmp(am, "LOG25") == 0) hyp_log_age_ = true;
  }
  hyp_scale_ = 1.0;
  hyp_step_ = 0;
  hyp_prior_.fill(1.0f);
  hyp_global_freq_.fill(0.0f);
  hyp_slot_f_.assign(static_cast<size_t>(num_slots_), 0.0f);
  hyp_slot_lt_.assign(static_cast<size_t>(num_slots_), 0);
  for (int p = 0; p < 2; ++p) {
    s3_small_q_[p].clear();
    s3_main_q_[p].clear();
    s3_dem_q_[p].clear();
    s3_ghost_q_[p].clear();
    s3_small_cnt_[p] = s3_main_cnt_[p] = s3_dem_cnt_[p] = 0;
  }
  s3_ghost_set_.fill(0u);
  lru_clock_ = 0;
  decay_scale_ = 1.0f;
  cur_prompt_id_ = 0;
  sb_borrowed_ = false;
  borrowed_ring_sids_.clear();
  seed_hot_l20_l39_from_routing_stats(model_dir);

  // 5. Launch io_uring I/O worker thread
  stop_ = false;
  wake_efd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  io_thread_ = std::thread(&HtrExpertCache::io_thread_main, this);

  std::fprintf(stderr,
               "[HtrExpertCache] init: %d slots (%d PoolA 12.66M + %d PoolB 14.06M = %.2f GiB imported UMA, "
               "NOHUGEPAGE), policy=%s(%.2f) experts A=%d B=%d, packed=%d stripes=%d qd=%d hotL20=%zu\n",
               num_slots_, num_slots_a_, num_slots_b_,
               static_cast<double>(total_bytes_) / (1024.0 * 1024.0 * 1024.0),
               use_eb_hyp_ ? (hyp_log_age_ ? "ebhyp-log25" : "ebhyp-pow125") : (use_s3fifo_ ? "s3fifo" : "2q"),
               use_eb_hyp_ ? hyp_prior_w_ : s3_small_frac_,
               found_a, found_b, (int)used_packed_, num_stripes_, opts_.io_qd,
               hot_l20_l39_order_.size());
}

void HtrExpertCache::attach_layer_meta(int layer, uint64_t* w13_meta_u64, uint64_t* w2_meta_u64,
                                       const std::vector<uint64_t>& w13_orig_info,
                                       const std::vector<uint64_t>& w2_orig_info) {
  if (layer < 0 || layer >= Config::NUM_LAYERS) return;
  std::lock_guard<std::mutex> lk(mu_);
  auto& lm = layer_meta_[static_cast<size_t>(layer)];
  lm.w13_meta = w13_meta_u64;
  lm.w2_meta = w2_meta_u64;
  lm.w13_orig_info = w13_orig_info;
  lm.w2_orig_info = w2_orig_info;
  // Initialize all experts in this layer to the hard non-zero evicted sentinel!
  for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
    const int gid = layer * Config::N_ROUTED_EXPERTS + e;
    const int sid = find_slot_locked(gid);
    if (sid >= 0 && slots_[sid].state == SlotState::Landed) {
      publish_meta_w13_locked(sid, gid);
      publish_meta_w2_locked(sid, gid);
    } else {
      if (lm.w13_meta) {
        lm.w13_meta[e * 2 + 0] = K3P_EVICTED_WORD_OFF;
        lm.w13_meta[e * 2 + 1] = K3P_EVICTED_META_INFO;
      }
      if (lm.w2_meta) {
        lm.w2_meta[e * 2 + 0] = K3P_EVICTED_WORD_OFF;
        lm.w2_meta[e * 2 + 1] = K3P_EVICTED_META_INFO;
      }
    }
  }
  std::atomic_thread_fence(std::memory_order_release);
}

void HtrExpertCache::shutdown() {
  if (io_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_io_.notify_all();
    if (wake_efd_ >= 0) {
      uint64_t one = 1;
      [[maybe_unused]] ssize_t _wr = ::write(wake_efd_, &one, sizeof(one));
    }
    io_thread_.join();
  }
  if (wake_efd_ >= 0) {
    ::close(wake_efd_);
    wake_efd_ = -1;
  }
  for (int fd : open_fds_) {
    if (fd >= 0) ::close(fd);
  }
  open_fds_.clear();
  fixed_fds_.clear();
  arena_buf_.reset();
  if (base_) {
    ::munmap(base_, total_bytes_);
    base_ = nullptr;
  }
  total_bytes_ = 0;
  slots_.clear();
  free_list_a_.clear();
  free_list_b_.clear();
  borrowed_ring_sids_.clear();
  demand_q_.clear();
  pred_q_.clear();
  bg_q_.clear();
  expert_to_slot_.fill(-1);
  for (int i = 0; i < kMaxExperts; ++i) expert_resident_[i].store(0u, std::memory_order_relaxed);
  for (auto& lp : layer_preds_) lp.clear();
  for (auto& lm : layer_meta_) lm = LayerMetaBinding{};
  num_slots_ = num_slots_a_ = num_slots_b_ = 0;
  used_packed_ = false;
  num_stripes_ = 0;
  sb_borrowed_ = false;
}

void HtrExpertCache::publish_meta_w13_locked(int slot_id, int expert_id) {
  if (expert_id < 0 || expert_id >= kMaxExperts || slot_id < 0 || slot_id >= num_slots_) return;
  const int l = expert_id / Config::N_ROUTED_EXPERTS;
  const int le = expert_id % Config::N_ROUTED_EXPERTS;
  auto& lm = layer_meta_[static_cast<size_t>(l)];
  if (!lm.w13_meta) return;
  const uint64_t woff = static_cast<uint64_t>(slots_[slot_id].byte_off) >> 2;
  const uint64_t info = (le < static_cast<int>(lm.w13_orig_info.size()))
                            ? lm.w13_orig_info[static_cast<size_t>(le)]
                            : disk_locs_[expert_id].w13_info;
  lm.w13_meta[le * 2 + 0] = woff;
  lm.w13_meta[le * 2 + 1] = info;
  std::atomic_thread_fence(std::memory_order_release);
}

void HtrExpertCache::publish_meta_w2_locked(int slot_id, int expert_id) {
  if (expert_id < 0 || expert_id >= kMaxExperts || slot_id < 0 || slot_id >= num_slots_) return;
  const int l = expert_id / Config::N_ROUTED_EXPERTS;
  const int le = expert_id % Config::N_ROUTED_EXPERTS;
  auto& lm = layer_meta_[static_cast<size_t>(l)];
  if (!lm.w2_meta) return;
  const uint64_t woff = static_cast<uint64_t>(slots_[slot_id].byte_off + disk_locs_[expert_id].w13_bytes) >> 2;
  const uint64_t info = (le < static_cast<int>(lm.w2_orig_info.size()))
                            ? lm.w2_orig_info[static_cast<size_t>(le)]
                            : disk_locs_[expert_id].w2_info;
  lm.w2_meta[le * 2 + 0] = woff;
  lm.w2_meta[le * 2 + 1] = info;
  std::atomic_thread_fence(std::memory_order_release);
}

void HtrExpertCache::clear_meta_evicted_locked(int expert_id) {
  if (expert_id < 0 || expert_id >= kMaxExperts) return;
  const int l = expert_id / Config::N_ROUTED_EXPERTS;
  const int le = expert_id % Config::N_ROUTED_EXPERTS;
  auto& lm = layer_meta_[static_cast<size_t>(l)];
  if (lm.w13_meta) {
    lm.w13_meta[le * 2 + 0] = K3P_EVICTED_WORD_OFF;
    lm.w13_meta[le * 2 + 1] = K3P_EVICTED_META_INFO;
  }
  if (lm.w2_meta) {
    lm.w2_meta[le * 2 + 0] = K3P_EVICTED_WORD_OFF;
    lm.w2_meta[le * 2 + 1] = K3P_EVICTED_META_INFO;
  }
  std::atomic_thread_fence(std::memory_order_release);
}

bool HtrExpertCache::has_expert_on_disk(int expert_id) const {
  return expert_id >= 0 && expert_id < static_cast<int>(disk_locs_.size()) &&
         disk_locs_[expert_id].valid;
}

bool HtrExpertCache::is_cached_or_loading(int expert_id) const {
  return (expert_id >= 0 && expert_id < kMaxExperts) &&
         (expert_resident_[expert_id].load(std::memory_order_acquire) != 0u);
}

uint8_t HtrExpertCache::expert_pool_id(int expert_id) const {
  return has_expert_on_disk(expert_id) ? disk_locs_[expert_id].pool_id : 0u;
}

int HtrExpertCache::expert_slot(int expert_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  return find_slot_locked(expert_id);
}

void HtrExpertCache::record_a1out_locked(int eid) {
  if (eid < 0 || eid >= kMaxExperts || a1out_present_[eid]) return;
  int old = a1out_ring_[a1out_pos_];
  if (old >= 0 && old < kMaxExperts) a1out_present_[old] = 0u;
  a1out_ring_[a1out_pos_] = eid;
  a1out_present_[eid] = 1u;
  a1out_pos_++;
  if (a1out_pos_ >= kA1OutCap) a1out_pos_ = 0;
}

bool HtrExpertCache::consume_a1out_locked(int eid) {
  if (eid < 0 || eid >= kMaxExperts || !a1out_present_[eid]) return false;
  a1out_present_[eid] = 0u;
  return true;
}

void HtrExpertCache::s3_detach_locked(int sid) {
  if (sid < 0 || sid >= num_slots_) return;
  auto& sl = slots_[sid];
  const uint8_t p = sl.pool_id;
  if (sl.s3_q == 1) s3_small_cnt_[p] = std::max(0, s3_small_cnt_[p] - 1);
  else if (sl.s3_q == 2) s3_main_cnt_[p] = std::max(0, s3_main_cnt_[p] - 1);
  else if (sl.s3_q == 3) s3_dem_cnt_[p] = std::max(0, s3_dem_cnt_[p] - 1);
  sl.s3_q = 0;
  sl.s3_freq = 0;
  sl.s3_gen++;
}

void HtrExpertCache::s3_attach_locked(int sid, uint8_t q, uint8_t freq) {
  if (sid < 0 || sid >= num_slots_) return;
  s3_detach_locked(sid);
  auto& sl = slots_[sid];
  const uint8_t p = sl.pool_id;
  sl.s3_q = q;
  sl.s3_freq = std::min<uint8_t>(3u, freq);
  sl.promoted = (q == 2);
  sl.demoted = (q == 3);
  if (q == 1) {
    s3_small_q_[p].push_back(S3Entry{sid, sl.s3_gen});
    s3_small_cnt_[p]++;
  } else if (q == 2) {
    s3_main_q_[p].push_back(S3Entry{sid, sl.s3_gen});
    s3_main_cnt_[p]++;
  } else if (q == 3) {
    s3_dem_q_[p].push_back(S3Entry{sid, sl.s3_gen});
    s3_dem_cnt_[p]++;
  }
}

void HtrExpertCache::s3_record_ghost_locked(uint8_t pool_id, int eid) {
  if (eid < 0 || eid >= kMaxExperts) return;
  const uint8_t p = (pool_id == 0) ? 0u : 1u;
  if (s3_ghost_set_[static_cast<size_t>(eid)]) return;
  s3_ghost_set_[static_cast<size_t>(eid)] = 1u;
  s3_ghost_q_[p].push_back(eid);
  const size_t cap = static_cast<size_t>(std::max(64, (p == 0) ? num_slots_a_ : num_slots_b_));
  while (s3_ghost_q_[p].size() > cap) {
    int old = s3_ghost_q_[p].front();
    s3_ghost_q_[p].pop_front();
    if (old >= 0 && old < kMaxExperts) s3_ghost_set_[static_cast<size_t>(old)] = 0u;
  }
}

bool HtrExpertCache::s3_consume_ghost_locked(int eid) {
  if (eid < 0 || eid >= kMaxExperts) return false;
  if (!s3_ghost_set_[static_cast<size_t>(eid)]) return false;
  s3_ghost_set_[static_cast<size_t>(eid)] = 0u;
  return true;
}

void HtrExpertCache::hyp_touch_locked(int sid, int eid, bool bump_freq) {
  if (eid < 0 || eid >= kMaxExperts) return;
  const float sc_f = static_cast<float>(hyp_scale_);
  if (bump_freq) {
    hyp_global_freq_[static_cast<size_t>(eid)] += sc_f;
  }
  if (sid >= 0 && sid < num_slots_) {
    hyp_slot_f_[static_cast<size_t>(sid)] =
        hyp_global_freq_[static_cast<size_t>(eid)] +
        hyp_prior_w_ * sc_f * hyp_prior_[static_cast<size_t>(eid)];
    hyp_slot_lt_[static_cast<size_t>(sid)] = hyp_step_;
  }
}

void HtrExpertCache::seed_hot_l20_l39_from_routing_stats(const std::string& model_dir) {
  if (!hot_l20_l39_order_.empty()) return;
  const std::string path = model_dir + "/routing_stats.safetensors";
  struct stat st_buf{};
  if (::stat(path.c_str(), &st_buf) != 0) return;
  try {
    auto st = htr::ShardedSafetensors::open(path);
    const auto* ti = st.find("tok_count");
    if (!ti || ti->dtype != "I64" || ti->nbytes != static_cast<size_t>(kMaxExperts) * sizeof(int64_t)) {
      return;
    }
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    std::vector<int64_t> counts(static_cast<size_t>(kMaxExperts));
    pread_exact_ec(fd, counts.data(), ti->nbytes, ti->file_offset, "routing_stats.tok_count");
    ::close(fd);
    double sum_cnt = 0.0;
    for (int i = 0; i < kMaxExperts; ++i) sum_cnt += static_cast<double>(std::max<int64_t>(0, counts[static_cast<size_t>(i)]));
    const double mean_cnt = sum_cnt / static_cast<double>(kMaxExperts);
    if (mean_cnt > 0.0) {
      for (int i = 0; i < kMaxExperts; ++i) {
        hyp_prior_[static_cast<size_t>(i)] = static_cast<float>(
            static_cast<double>(std::max<int64_t>(0, counts[static_cast<size_t>(i)])) / mean_cnt);
      }
    }
    std::vector<std::pair<int64_t, int>> ranked;
    ranked.reserve(20u * Config::N_ROUTED_EXPERTS);
    for (int l = 20; l < Config::NUM_LAYERS; ++l) {
      for (int e = 0; e < Config::N_ROUTED_EXPERTS; ++e) {
        const int eid = l * Config::N_ROUTED_EXPERTS + e;
        if (has_expert_on_disk(eid)) {
          ranked.push_back({counts[static_cast<size_t>(eid)], eid});
        }
      }
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
      return a.first > b.first;
    });
    hot_l20_l39_order_.reserve(ranked.size());
    for (const auto& kv : ranked) hot_l20_l39_order_.push_back(kv.second);
  } catch (...) {
  }
}

void HtrExpertCache::build_pieces_locked(int slot_id, int expert_id, int /*layer*/, uint8_t prio,
                                         const std::shared_ptr<Job>& job) {
  const auto& loc = disk_locs_[expert_id];
  uint8_t* sb = base_ + slots_[slot_id].byte_off;

  if (!loc.is_raw_safetensors) {
    if (loc.intra_striped && loc.fd2 >= 0) {
      // Intra-expert 2x NVMe RAID0 striping (50/50 v2 or weighted v3 e.g. 3:5):
      // Sub-chunk into <=1 MiB SQEs (matches NVMe max_sectors_kb=512 parallelism) and interleave
      // stripe 0 and stripe 1 pieces so both drives engage simultaneously on the first SQE!
      static const uint32_t io_chunk_bytes = []() -> uint32_t {
        const char* e = std::getenv("DSV41_IO_CHUNK_KB");
        if (!e || !*e) return 1024u * 1024u;
        int kb = std::atoi(e);
        if (kb <= 0) return 0u;
        return static_cast<uint32_t>(std::max(64, kb)) * 1024u;
      }();
      const uint32_t s0_13 = loc.w13_s0_bytes ? loc.w13_s0_bytes : (loc.w13_bytes / 2u);
      const uint32_t s1_13 = loc.w13_bytes - s0_13;
      const uint32_t s0_2  = loc.w2_s0_bytes ? loc.w2_s0_bytes : (loc.w2_bytes / 2u);
      const uint32_t s1_2  = loc.w2_bytes - s0_2;
      auto push_pc = [&](int fd, int fidx, int drv, uint64_t foff, uint32_t len, uint8_t* dst, uint8_t mg) {
        Piece pc;
        pc.slot_id = slot_id;
        pc.fd = fd;
        pc.fixed_idx = fidx;
        pc.drive_id = drv;
        pc.file_off = foff;
        pc.len = len;
        pc.dst = dst;
        pc.mat_group = mg;
        pc.prio = prio;
        pc.job = job;
        job->unsent.push_back(std::move(pc));
      };
      auto emit_interleaved = [&](uint64_t off0, uint32_t len0, uint8_t* dst0,
                                  uint64_t off1, uint32_t len1, uint8_t* dst1, uint8_t mg) -> int {
        const uint32_t step = (io_chunk_bytes > 0) ? ((io_chunk_bytes + 4095u) & ~4095u) : std::max(len0, len1);
        uint32_t o0 = 0, o1 = 0;
        int cnt = 0;
        while (o0 < len0 || o1 < len1) {
          if (o0 < len0) {
            uint32_t l0 = std::min(step, len0 - o0);
            push_pc(loc.fd, loc.fixed_idx, loc.drive_id, off0 + o0, l0, dst0 + o0, mg);
            o0 += l0;
            cnt++;
          }
          if (o1 < len1) {
            uint32_t l1 = std::min(step, len1 - o1);
            push_pc(loc.fd2, loc.fixed_idx2, loc.drive_id2, off1 + o1, l1, dst1 + o1, mg);
            o1 += l1;
            cnt++;
          }
        }
        return cnt;
      };
      const int n_gu = emit_interleaved(loc.w13_file_off,  s0_13, sb,
                                        loc.w13_file_off2, s1_13, sb + s0_13, 0);
      const int n_w2 = emit_interleaved(loc.w2_file_off,   s0_2,  sb + loc.w13_bytes,
                                        loc.w2_file_off2,  s1_2,  sb + loc.w13_bytes + s0_2, 1);
      for (size_t pi = 0; pi < job->unsent.size(); ++pi) job->unsent[pi].piece_id = static_cast<uint16_t>(pi);
      job->gu_left.store(n_gu, std::memory_order_relaxed);
      job->total_left.store(n_gu + n_w2, std::memory_order_relaxed);
      return;
    }
    if (prio == 0) {
      Piece p_gu;
      p_gu.slot_id = slot_id;
      p_gu.fd = loc.fd;
      p_gu.fixed_idx = loc.fixed_idx;
      p_gu.drive_id = loc.drive_id;
      p_gu.file_off = loc.w13_file_off;
      p_gu.len = loc.w13_bytes;
      p_gu.dst = sb;
      p_gu.mat_group = 0;
      p_gu.prio = prio;
      p_gu.job = job;
      job->unsent.push_back(std::move(p_gu));

      Piece p_dn;
      p_dn.slot_id = slot_id;
      p_dn.fd = loc.fd;
      p_dn.fixed_idx = loc.fixed_idx;
      p_dn.drive_id = loc.drive_id;
      p_dn.file_off = loc.w2_file_off;
      p_dn.len = loc.w2_bytes;
      p_dn.dst = sb + loc.w13_bytes;
      p_dn.mat_group = 1;
      p_dn.prio = prio;
      p_dn.job = job;
      job->unsent.push_back(std::move(p_dn));

      for (size_t pi = 0; pi < job->unsent.size(); ++pi) job->unsent[pi].piece_id = static_cast<uint16_t>(pi);
      job->gu_left.store(1, std::memory_order_relaxed);
      job->total_left.store(2, std::memory_order_relaxed);
    } else {
      const uint32_t half_gu = (loc.w13_bytes / 2u) & ~(static_cast<uint32_t>(K3P_DIO_ALIGN) - 1u);
      Piece p0;
      p0.slot_id = slot_id;
      p0.fd = loc.fd;
      p0.fixed_idx = loc.fixed_idx;
      p0.drive_id = loc.drive_id;
      p0.file_off = loc.w13_file_off;
      p0.len = half_gu;
      p0.dst = sb;
      p0.mat_group = 0;
      p0.prio = prio;
      p0.job = job;
      job->unsent.push_back(std::move(p0));

      Piece p1;
      p1.slot_id = slot_id;
      p1.fd = loc.fd;
      p1.fixed_idx = loc.fixed_idx;
      p1.drive_id = loc.drive_id;
      p1.file_off = loc.w13_file_off + half_gu;
      p1.len = loc.w13_bytes - half_gu;
      p1.dst = sb + half_gu;
      p1.mat_group = 0;
      p1.prio = prio;
      p1.job = job;
      job->unsent.push_back(std::move(p1));

      Piece p2;
      p2.slot_id = slot_id;
      p2.fd = loc.fd;
      p2.fixed_idx = loc.fixed_idx;
      p2.drive_id = loc.drive_id;
      p2.file_off = loc.w2_file_off;
      p2.len = loc.w2_bytes;
      p2.dst = sb + loc.w13_bytes;
      p2.mat_group = 1;
      p2.prio = prio;
      p2.job = job;
      job->unsent.push_back(std::move(p2));

      for (size_t pi = 0; pi < job->unsent.size(); ++pi) job->unsent[pi].piece_id = static_cast<uint16_t>(pi);
      job->gu_left.store(2, std::memory_order_relaxed);
      job->total_left.store(3, std::memory_order_relaxed);
    }
    return;
  }

  // Raw safetensors fallback (buffered read + in-place Wave32-SoA repack on completion)
  Piece p_gu;
  p_gu.slot_id = slot_id;
  p_gu.fd = loc.fd;
  p_gu.fixed_idx = loc.fixed_idx;
  p_gu.drive_id = loc.drive_id;
  p_gu.file_off = loc.w13_file_off;
  p_gu.len = loc.w13_bytes;
  p_gu.dst = sb;
  p_gu.mat_group = 0;
  p_gu.prio = prio;
  p_gu.needs_raw_repack = true;
  p_gu.raw_actual_bytes = loc.w13_bytes;
  p_gu.raw_k4 = loc.w13_k4;
  p_gu.job = job;
  job->unsent.push_back(std::move(p_gu));

  Piece p_dn;
  p_dn.slot_id = slot_id;
  p_dn.fd = loc.fd;
  p_dn.fixed_idx = loc.fixed_idx;
  p_dn.drive_id = loc.drive_id;
  p_dn.file_off = loc.w2_file_off;
  p_dn.len = loc.w2_bytes;
  p_dn.dst = sb + loc.w13_bytes;
  p_dn.mat_group = 1;
  p_dn.prio = prio;
  p_dn.needs_raw_repack = true;
  p_dn.raw_actual_bytes = loc.w2_bytes;
  p_dn.raw_k4 = loc.w2_k4;
  p_dn.job = job;
  job->unsent.push_back(std::move(p_dn));

  for (size_t pi = 0; pi < job->unsent.size(); ++pi) job->unsent[pi].piece_id = static_cast<uint16_t>(pi);
  job->gu_left.store(1, std::memory_order_relaxed);
  job->total_left.store(2, std::memory_order_relaxed);
}

int HtrExpertCache::alloc_slot_locked(uint8_t pool_id, bool is_prefill, bool allow_evict_am,
                                      int max_evict_layer, bool protect_cur_prompt, float new_utility,
                                      int cur_layer) {
  auto& fl = (pool_id == 0) ? free_list_a_ : free_list_b_;
  if (!fl.empty()) {
    int s = fl.back();
    fl.pop_back();
    return s;
  }
  // Pool A (12.66 MiB) can also spill into free Pool B (14.06 MiB) slots!
  if (pool_id == 0 && !free_list_b_.empty()) {
    int s = free_list_b_.back();
    free_list_b_.pop_back();
    return s;
  }

  const int pool_begin = (pool_id == 0) ? 0 : num_slots_a_;
  const int pool_end   = (pool_id == 0) ? num_slots_a_ : num_slots_;
  const int pool_size  = pool_end - pool_begin;

  auto layer_ok = [&](int eid) -> bool {
    if (max_evict_layer < 0 || eid < 0) return true;
    return (eid / Config::N_ROUTED_EXPERTS) <= max_evict_layer;
  };

  auto claim_victim = [&](int victim) -> int {
    if (slots_[victim].expert_id >= 0) {
      if (!use_s3fifo_ && !use_eb_hyp_ && !slots_[victim].promoted && !slots_[victim].demoted) {
        record_a1out_locked(slots_[victim].expert_id);
      }
      clear_meta_evicted_locked(slots_[victim].expert_id);
      clear_slot_if_match_locked(slots_[victim].expert_id, victim);
    }
    s3_detach_locked(victim);
    slots_[victim].expert_id = -1;
    slots_[victim].state = SlotState::Free;
    slot_ready_flags_[victim].store(0u, std::memory_order_release);
    slots_[victim].hit_count = 0;
    slots_[victim].last_prompt_id = 0;
    slots_[victim].promoted = false;
    slots_[victim].demoted = false;
    slots_[victim].is_pred_landed = false;
    return victim;
  };

  if (protect_cur_prompt && cur_prompt_id_ > 0) {
    int dead_victim = -1, dead_tier = 99;
    float dead_use = std::numeric_limits<float>::max();
    uint64_t dead_tick = std::numeric_limits<uint64_t>::max();
    int live_victim = -1;
    float live_use = std::numeric_limits<float>::max();
    uint64_t live_tick = std::numeric_limits<uint64_t>::max();
    for (int i = pool_begin; i < pool_end; ++i) {
      const auto& sl = slots_[i];
      if (sl.state != SlotState::Landed || sl.pin_count != 0) continue;
      const int sl_layer = (sl.expert_id >= 0) ? (sl.expert_id / Config::N_ROUTED_EXPERTS) : -1;
      if (sl.last_prompt_id < cur_prompt_id_) {
        const bool passed = (max_evict_layer < 0 || sl_layer <= max_evict_layer);
        int base_t = sl.demoted ? 0 : (!sl.promoted ? 1 : 2);
        int tier = passed ? base_t : (3 + base_t);
        if (tier < dead_tier ||
            (tier == dead_tier && (sl.use_count < dead_use ||
             (sl.use_count == dead_use && sl.lru_tick < dead_tick)))) {
          dead_tier = tier;
          dead_use = sl.use_count;
          dead_tick = sl.lru_tick;
          dead_victim = i;
        }
      } else {
        if (max_evict_layer >= 0 && sl_layer >= max_evict_layer) continue;
        if (sl.use_count < live_use || (sl.use_count == live_use && sl.lru_tick < live_tick)) {
          live_use = sl.use_count;
          live_tick = sl.lru_tick;
          live_victim = i;
        }
      }
    }
    if (dead_victim >= 0) return claim_victim(dead_victim);
    if (live_victim >= 0 && new_utility > 0.0f && (new_utility * decay_scale_) > live_use) {
      return claim_victim(live_victim);
    }
    return -1;
  }

  // Exact Empirical-Bayes Hyperbolic Eviction: score(i) = (f_global + pw * prior) / (age + 1)^1.25
  // Flat contiguous float/int32 arrays fit in L1 cache (~36 KiB) -> ~2-5 us scan vs 1.8 ms NVMe miss!
  if (use_eb_hyp_ && max_evict_layer < 0) {
    const uint8_t p = (pool_id == 0) ? 0u : 1u;
    size_t guard = s3_dem_q_[p].size();
    while (guard-- > 0 && !s3_dem_q_[p].empty()) {
      S3Entry ent = is_prefill ? s3_dem_q_[p].back() : s3_dem_q_[p].front();
      if (is_prefill) s3_dem_q_[p].pop_back(); else s3_dem_q_[p].pop_front();
      auto& sl = slots_[ent.sid];
      if (sl.s3_gen != ent.gen || sl.s3_q != 3) continue;
      if (sl.state != SlotState::Landed || sl.pin_count != 0) {
        if (is_prefill) s3_dem_q_[p].push_front(ent); else s3_dem_q_[p].push_back(ent);
        continue;
      }
      return claim_victim(ent.sid);
    }
    if (!allow_evict_am) return -1;
    // Precomputed 1/log2(age+2)^2.5 (default ADAPT_LOG) & 1/(age+1)^1.25 LUTs (32 KiB L1-hot, 1 mul!)
    static const std::array<float, 8192> kInvAgeLog25 = []() {
      std::array<float, 8192> lut{};
      for (int a = 0; a < 8192; ++a) {
        const double lg = std::log2(static_cast<double>(a) + 2.0);
        lut[static_cast<size_t>(a)] = static_cast<float>(1.0 / (lg * lg * std::sqrt(lg)));
      }
      return lut;
    }();
    static const std::array<float, 8192> kInvAgePow125 = []() {
      std::array<float, 8192> lut{};
      for (int a = 0; a < 8192; ++a) {
        const double d = static_cast<double>(a) + 1.0;
        lut[static_cast<size_t>(a)] = static_cast<float>(1.0 / (d * std::sqrt(std::sqrt(d))));
      }
      return lut;
    }();
    const bool log_age = hyp_log_age_;
    const float* __restrict__ lut = log_age ? kInvAgeLog25.data() : kInvAgePow125.data();
    const float* __restrict__ fp = hyp_slot_f_.data();
    const int32_t* __restrict__ lp = hyp_slot_lt_.data();
    const int32_t cur_t = hyp_step_;
    auto inv_age = [lut, log_age](int32_t age_i) noexcept -> float {
      if (age_i <= 0) return 1.0f;
      if (age_i < 8192) return lut[age_i];
      if (log_age) {
        const float lg = std::log2(static_cast<float>(age_i) + 2.0f);
        return 1.0f / (lg * lg * std::sqrt(lg));
      }
      const float d = static_cast<float>(age_i) + 1.0f;
      return 1.0f / (d * std::sqrt(std::sqrt(d)));
    };
    // Fast L1-only pass (zero Slot struct touches!): coldest slot is almost never pinned/loading.
    int best_i = -1;
    float best_sc = 1e38f;
    int32_t best_lt = 0x7fffffff;
    for (int i = pool_begin; i < pool_end; ++i) {
      const int32_t lt = lp[i];
      const float sc = fp[i] * inv_age(cur_t - lt);
      if (sc < best_sc || (sc == best_sc && lt < best_lt)) {
        best_sc = sc;
        best_lt = lt;
        best_i = i;
      }
    }
    if (best_i >= 0 && slots_[best_i].state == SlotState::Landed && slots_[best_i].pin_count == 0) {
      return claim_victim(best_i);
    }
    // Safe fallback if coldest slot happened to be pinned/loading/borrowed.
    best_i = -1;
    best_sc = 1e38f;
    best_lt = 0x7fffffff;
    for (int i = pool_begin; i < pool_end; ++i) {
      const auto& sl = slots_[i];
      if (sl.state != SlotState::Landed || sl.pin_count != 0) continue;
      const int32_t lt = lp[i];
      const float sc = fp[i] * inv_age(cur_t - lt);
      if (sc < best_sc || (sc == best_sc && lt < best_lt)) {
        best_sc = sc;
        best_lt = lt;
        best_i = i;
      }
    }
    if (best_i >= 0) return claim_victim(best_i);
  }

  // O(1) S3-FIFO (Small FIFO + Main 2-bit CLOCK + Ghost) for standard decode/streaming path!
  if (use_s3fifo_ && max_evict_layer < 0) {
    const uint8_t p = (pool_id == 0) ? 0u : 1u;
    const int small_cap = std::max(8, static_cast<int>(pool_size * s3_small_frac_));

    auto try_evict_dem = [&]() -> int {
      size_t guard = s3_dem_q_[p].size();
      while (guard-- > 0 && !s3_dem_q_[p].empty()) {
        S3Entry ent = is_prefill ? s3_dem_q_[p].back() : s3_dem_q_[p].front();
        if (is_prefill) s3_dem_q_[p].pop_back(); else s3_dem_q_[p].pop_front();
        auto& sl = slots_[ent.sid];
        if (sl.s3_gen != ent.gen || sl.s3_q != 3) continue;
        if (sl.state != SlotState::Landed || sl.pin_count != 0) {
          if (is_prefill) s3_dem_q_[p].push_front(ent); else s3_dem_q_[p].push_back(ent);
          continue;
        }
        return claim_victim(ent.sid);
      }
      return -1;
    };

    auto try_evict_main = [&]() -> int {
      size_t guard = s3_main_q_[p].size() * 4u + 16u;
      while (guard-- > 0 && !s3_main_q_[p].empty()) {
        S3Entry ent = s3_main_q_[p].front();
        s3_main_q_[p].pop_front();
        auto& sl = slots_[ent.sid];
        if (sl.s3_gen != ent.gen || sl.s3_q != 2) continue;
        if (sl.state != SlotState::Landed || sl.pin_count != 0) {
          s3_main_q_[p].push_back(ent);
          continue;
        }
        if (sl.s3_freq > 0) {
          sl.s3_freq--;
          s3_main_q_[p].push_back(ent);
        } else {
          return claim_victim(ent.sid);
        }
      }
      return -1;
    };

    if (int dv = try_evict_dem(); dv >= 0) return dv;

    if (s3_small_cnt_[p] >= small_cap || !allow_evict_am) {
      size_t guard = s3_small_q_[p].size() + 4u;
      while (guard-- > 0 && !s3_small_q_[p].empty()) {
        S3Entry ent = s3_small_q_[p].front();
        s3_small_q_[p].pop_front();
        auto& sl = slots_[ent.sid];
        if (sl.s3_gen != ent.gen || sl.s3_q != 1) continue;
        if (sl.state != SlotState::Landed || sl.pin_count != 0) {
          s3_small_q_[p].push_back(ent);
          continue;
        }
        if (sl.s3_freq > 0) {
          s3_attach_locked(ent.sid, 2, 0);
          if (allow_evict_am && s3_main_cnt_[p] > pool_size - small_cap) {
            if (int mv = try_evict_main(); mv >= 0) return mv;
          }
          if (s3_small_cnt_[p] < small_cap && allow_evict_am) break;
        } else {
          const int ev_eid = sl.expert_id;
          if (ev_eid >= 0) s3_record_ghost_locked(disk_locs_[ev_eid].pool_id, ev_eid);
          return claim_victim(ent.sid);
        }
      }
    }

    if (!allow_evict_am) return -1;
    if (int mv = try_evict_main(); mv >= 0) return mv;

    size_t sguard = s3_small_q_[p].size();
    while (sguard-- > 0 && !s3_small_q_[p].empty()) {
      S3Entry ent = s3_small_q_[p].front();
      s3_small_q_[p].pop_front();
      auto& sl = slots_[ent.sid];
      if (sl.s3_gen != ent.gen || sl.s3_q != 1) continue;
      if (sl.state != SlotState::Landed || sl.pin_count != 0) {
        s3_small_q_[p].push_back(ent);
        continue;
      }
      const int ev_eid = sl.expert_id;
      if (ev_eid >= 0) s3_record_ghost_locked(disk_locs_[ev_eid].pool_id, ev_eid);
      return claim_victim(ent.sid);
    }
  }

  // 1. Scan-resistant demoted slots first
  int demoted_v = -1;
  uint64_t demoted_tk = is_prefill ? 0ULL : std::numeric_limits<uint64_t>::max();
  for (int i = pool_begin; i < pool_end; ++i) {
    const auto& sl = slots_[i];
    if (sl.state == SlotState::Landed && sl.pin_count == 0 && sl.demoted && layer_ok(sl.expert_id)) {
      if (is_prefill ? (sl.lru_tick > demoted_tk) : (sl.lru_tick < demoted_tk)) {
        demoted_tk = sl.lru_tick;
        demoted_v = i;
      }
    }
  }
  if (demoted_v >= 0) return claim_victim(demoted_v);

  auto cyc_mult = [&](int eid, float amp) -> float {
    if (cur_layer < 0 || cur_layer >= Config::NUM_LAYERS || eid < 0) return 1.0f;
    int sl_l = eid / Config::N_ROUTED_EXPERTS;
    int d_cyc = (sl_l - cur_layer - 1 + Config::NUM_LAYERS) % Config::NUM_LAYERS + 1;
    return 1.0f + amp * (1.0f - static_cast<float>(d_cyc - 1) * (1.0f / 39.0f));
  };

  // 2. 2Q / ARC-adaptive A1in FIFO before touching Am
  int a1_cnt = 0;
  int a1_v = -1;
  uint64_t a1_tk = std::numeric_limits<uint64_t>::max();
  for (int i = pool_begin; i < pool_end; ++i) {
    const auto& sl = slots_[i];
    if (sl.state == SlotState::Landed && sl.pin_count == 0 && !sl.promoted && layer_ok(sl.expert_id)) {
      a1_cnt++;
      if (sl.lru_tick < a1_tk) {
        a1_tk = sl.lru_tick;
        a1_v = i;
      }
    }
  }
  const int a1_budget = std::max(8, static_cast<int>(pool_size * a1_target_frac_));
  if (a1_v >= 0 && (a1_cnt >= a1_budget || !allow_evict_am || max_evict_layer >= 0)) {
    return claim_victim(a1_v);
  }
  if (!allow_evict_am) return -1;

  // 3. Global Am scan weighted by SpecMD cyclic layer distance
  int victim = -1;
  float best_sc = std::numeric_limits<float>::max();
  uint64_t best_tk = std::numeric_limits<uint64_t>::max();
  for (int i = pool_begin; i < pool_end; ++i) {
    const auto& sl = slots_[i];
    if (sl.state == SlotState::Landed && sl.pin_count == 0 && layer_ok(sl.expert_id)) {
      float sc = sl.use_count * cyc_mult(sl.expert_id, 0.14f);
      if (sc < best_sc || (sc == best_sc && sl.lru_tick < best_tk)) {
        best_sc = sc;
        best_tk = sl.lru_tick;
        victim = i;
      }
    }
  }
  if (victim < 0) {
    if (max_evict_layer >= 0) return -1;
    throw std::runtime_error("HtrExpertCache: no unpinned evictable slots in pool " +
                             std::to_string(pool_id));
  }
  return claim_victim(victim);
}

void HtrExpertCache::free_slot_locked(int slot_id) {
  s3_detach_locked(slot_id);
  auto& sl = slots_[slot_id];
  if (sl.expert_id >= 0 && find_slot_locked(sl.expert_id) == slot_id) {
    clear_meta_evicted_locked(sl.expert_id);
    clear_slot_if_match_locked(sl.expert_id, slot_id);
  }
  sl.expert_id = -1;
  sl.state = SlotState::Free;
  slot_ready_flags_[slot_id].store(0u, std::memory_order_release);
  sl.pin_count = 0;
  sl.use_count = 0.0f;
  sl.hit_count = 0;
  sl.promoted = false;
  sl.demoted = false;
  sl.is_pred_landed = false;
  sl.job.reset();
  if (sl.pool_id == 0) free_list_a_.push_back(slot_id);
  else free_list_b_.push_back(slot_id);
}

bool HtrExpertCache::try_pin_layer_all(const int* expert_ids, int n_experts,
                                       std::vector<HtrExpertReq>& out) {
  out.clear();
  std::lock_guard<std::mutex> lk(mu_);
  // Verify all experts are already Landed before mutating any pin count
  for (int i = 0; i < n_experts; ++i) {
    const int eid = expert_ids[i];
    const int sid = find_slot_locked(eid);
    if (sid < 0 || slots_[sid].state != SlotState::Landed) return false;
  }
  out.reserve(static_cast<size_t>(n_experts));
  for (int i = 0; i < n_experts; ++i) {
    const int eid = expert_ids[i];
    const int sid = find_slot_locked(eid);
    auto& sl = slots_[sid];
    sl.pin_count++;
    sl.lru_tick = ++lru_clock_;
    if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
    sl.use_count += decay_scale_;
    sl.hit_count++;
    if (sl.is_pred_landed) {
      stats_.pred_hits++;
      sl.is_pred_landed = false;
    }
    if (use_eb_hyp_) {
      if (sl.s3_q == 3) s3_detach_locked(sid);
      sl.demoted = false;
      hyp_touch_locked(sid, eid, /*bump_freq=*/true);
    } else if (use_s3fifo_) {
      if (sl.s3_q == 3 || sl.s3_q == 0) s3_attach_locked(sid, 1, 1);
      else if (sl.s3_freq < 3u) sl.s3_freq++;
    } else {
      if (sl.promoted) a1_target_frac_ = std::max(0.10f, a1_target_frac_ - 0.0002f);
      if (sl.hit_count >= 2) sl.promoted = true;
      sl.demoted = false;
    }
    stats_.demand_hits++;
    out.push_back(HtrExpertReq{eid, sid, sl.byte_off, sl.byte_off + disk_locs_[eid].w13_bytes, true});
  }
  return true;
}

void HtrExpertCache::request_layer_into(int layer,
                                        const int* expert_ids, int n_experts,
                                        const int* credit_experts, int n_credits,
                                        bool is_prefill,
                                        const uint8_t* demote_new,
                                        std::vector<HtrExpertReq>& out,
                                        std::vector<HtrExpertReq>* unpin_prev) {
  out.clear();
  if (static_cast<int>(out.capacity()) < n_experts) out.reserve(static_cast<size_t>(n_experts));

  std::unique_lock<std::mutex> lk(mu_);

  if (unpin_prev && !unpin_prev->empty()) {
    for (const auto& r : *unpin_prev) {
      if (r.slot_id >= 0 && r.slot_id < num_slots_ && slots_[r.slot_id].pin_count > 0) {
        slots_[r.slot_id].pin_count--;
      }
    }
    unpin_prev->clear();
  }

  bool queued_any = false;
  std::vector<Piece> new_w13_pcs;
  std::vector<Piece> new_w2_pcs;

  // 1. Settle outstanding speculative predictions for `layer`
  if (layer >= 0 && layer < Config::NUM_LAYERS && !layer_preds_[layer].empty()) {
    auto& preds = layer_preds_[layer];
    auto is_selected = [&](int eid) {
      for (int i = 0; i < n_experts; ++i) if (expert_ids[i] == eid) return true;
      return false;
    };
    for (int sid : preds) {
      auto& sl = slots_[sid];
      if (sl.expert_id < 0 || sl.state == SlotState::Free || sl.state == SlotState::Abandoning) continue;
      if (sl.job && sl.job->layer != layer) continue;
      if (is_selected(sl.expert_id)) {
        if (sl.state == SlotState::Landed) {
          if (sl.is_pred_landed) {
            stats_.pred_hits++;
            sl.is_pred_landed = false;
          }
          sl.demoted = false;
        } else if (sl.state == SlotState::LoadingPred && sl.job) {
          stats_.pred_promoted++;
          sl.is_pred_landed = false;
          sl.demoted = false;
          sl.state = SlotState::LoadingDemand;
          sl.job->prio = 0;
          if (timeline_enabled_ && sid >= 0 && sid < static_cast<int>(slot_tl_.size())) {
            auto& tl = slot_tl_[static_cast<size_t>(sid)];
            if (tl.t_queued_ns == 0) {
              tl = HtrSlotTimeline{};
              tl.t_queued_ns = tl_now_ns();
              tl.expert_id = sl.expert_id;
            }
          }
          int moved = 0;
          while (!sl.job->unsent.empty()) {
            Piece pc = std::move(sl.job->unsent.front());
            sl.job->unsent.pop_front();
            pc.prio = 0;
            if (pc.mat_group == 0) new_w13_pcs.push_back(std::move(pc));
            else new_w2_pcs.push_back(std::move(pc));
            moved++;
          }
          demand_pending_pieces_.fetch_add(moved + sl.job->inflight.load(std::memory_order_relaxed),
                                           std::memory_order_relaxed);
          queued_any = true;
        }
      } else {
        if (sl.state == SlotState::Landed) {
          stats_.pred_demoted++;
          if (use_s3fifo_ || use_eb_hyp_) s3_attach_locked(sid, 3, 0);
          else sl.demoted = true;
        } else if (sl.state == SlotState::LoadingPred && sl.job) {
          int inf = sl.job->inflight.load(std::memory_order_acquire);
          int uns = static_cast<int>(sl.job->unsent.size());
          int tot = sl.job->total_left.load(std::memory_order_acquire);
          if (inf == 0 && uns == tot) {
            sl.job->abandoned.store(true, std::memory_order_release);
            sl.job->unsent.clear();
            stats_.pred_canceled++;
            free_slot_locked(sid);
          } else if (uns >= 1) {
            sl.job->abandoned.store(true, std::memory_order_release);
            sl.job->unsent.clear();
            stats_.pred_abandoned++;
            clear_meta_evicted_locked(sl.expert_id);
            clear_slot_if_match_locked(sl.expert_id, sid);
            sl.expert_id = -1;
            if (inf == 0) free_slot_locked(sid);
            else sl.state = SlotState::Abandoning;
          } else {
            stats_.pred_demoted++;
            sl.state = SlotState::LoadingBg;
            sl.demoted = true;
            sl.job->prio = 2;
            for (const auto& upc : sl.job->unsent) {
              Piece pc = upc;
              pc.prio = 2;
              bg_q_.push_back(std::move(pc));
            }
          }
        }
      }
    }
    preds.clear();
  }

  // 2. Pin hits or enqueue demand misses (stage w13 pieces ahead of w2 across all misses!)

  for (int ei = 0; ei < n_experts; ++ei) {
    const int eid = expert_ids[ei];
    const bool is_draft_only = (demote_new && demote_new[ei] != 0);
    if (!has_expert_on_disk(eid)) {
      throw std::runtime_error("HtrExpertCache: requested expert " + std::to_string(eid) + " not on disk");
    }
    HtrExpertReq res;
    res.expert_id = eid;

    int sid = find_slot_locked(eid);
    if (sid >= 0) {
      auto& sl = slots_[sid];
      sl.pin_count++;
      sl.lru_tick = ++lru_clock_;
      if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
      sl.use_count += (is_draft_only ? 0.35f : 1.0f) * decay_scale_;
      sl.hit_count++;
      if (use_eb_hyp_) {
        if (!is_prefill) {
          if (sl.s3_q == 3) s3_detach_locked(sid);
          sl.demoted = false;
          hyp_touch_locked(sid, eid, /*bump_freq=*/true);
        }
      } else if (use_s3fifo_) {
        if (sl.s3_q == 3 && !is_prefill) s3_attach_locked(sid, 1, 1);
        else if (sl.s3_q == 0) s3_attach_locked(sid, is_prefill ? 3 : 1, is_prefill ? 0 : 1);
        else if (sl.s3_freq < 3u) sl.s3_freq++;
      } else {
        if (!is_prefill) {
          if (sl.promoted) a1_target_frac_ = std::max(0.10f, a1_target_frac_ - 0.0002f);
          if ((!is_draft_only && sl.hit_count >= 2) || sl.hit_count >= 3) sl.promoted = true;
        }
        sl.demoted = false;
      }
      res.slot_id = sid;
      res.w13_byte_off = sl.byte_off;
      res.w2_byte_off = sl.byte_off + disk_locs_[eid].w13_bytes;
      if (sl.state == SlotState::Landed) {
        if (sl.is_pred_landed) {
          stats_.pred_hits++;
          sl.is_pred_landed = false;
        }
        stats_.demand_hits++;
        res.already_ready = true;
      } else {
        if (sl.state != SlotState::LoadingDemand && sl.job) {
          sl.state = SlotState::LoadingDemand;
          sl.job->prio = 0;
          if (timeline_enabled_ && sid >= 0 && sid < static_cast<int>(slot_tl_.size())) {
            auto& tl = slot_tl_[static_cast<size_t>(sid)];
            if (tl.t_queued_ns == 0) {
              tl = HtrSlotTimeline{};
              tl.t_queued_ns = tl_now_ns();
              tl.expert_id = sl.expert_id;
            }
          }
          int moved = 0;
          while (!sl.job->unsent.empty()) {
            Piece pc = std::move(sl.job->unsent.front());
            sl.job->unsent.pop_front();
            pc.prio = 0;
            if (pc.mat_group == 0) new_w13_pcs.push_back(std::move(pc));
            else new_w2_pcs.push_back(std::move(pc));
            moved++;
          }
          demand_pending_pieces_.fetch_add(moved + sl.job->inflight.load(std::memory_order_relaxed),
                                           std::memory_order_relaxed);
          queued_any = true;
        }
        res.already_ready = false;
      }
    } else {
      stats_.demand_misses++;
      const uint8_t pid = disk_locs_[eid].pool_id;
      if (pid == 0) stats_.pool_a_misses++; else stats_.pool_b_misses++;
      const bool ghost_hit = (!is_prefill && !use_eb_hyp_ && (use_s3fifo_ ? s3_consume_ghost_locked(eid) : consume_a1out_locked(eid)));
      if (!use_s3fifo_ && !use_eb_hyp_ && ghost_hit) a1_target_frac_ = std::min(0.45f, a1_target_frac_ + 0.003f);
      sid = alloc_slot_locked(pid, is_prefill, /*allow_evict_am=*/true, -1, false, -1.0f, layer);
      auto& sl = slots_[sid];
      auto job = std::make_shared<Job>();
      job->expert_id = eid;
      job->layer = layer;
      job->slot_id = sid;
      job->prio = 0;

      sl.expert_id = eid;
      sl.state = SlotState::LoadingDemand;
      slot_ready_flags_[sid].store(0u, std::memory_order_release);
      sl.pin_count = 1;
      sl.lru_tick = ++lru_clock_;
      if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
      sl.use_count = is_prefill ? (0.1f * decay_scale_)
                                : (ghost_hit ? (1.40f * decay_scale_) : ((is_draft_only ? 0.35f : 1.0f) * decay_scale_));
      sl.hit_count = is_prefill ? 0 : (ghost_hit ? 2 : 1);
      if (use_eb_hyp_) {
        if (is_prefill) s3_attach_locked(sid, 3, 0);
        else s3_detach_locked(sid);
        sl.demoted = is_prefill;
        hyp_touch_locked(sid, eid, /*bump_freq=*/!is_prefill);
      } else if (use_s3fifo_) {
        if (is_prefill) s3_attach_locked(sid, 3, 0);
        else if (ghost_hit) s3_attach_locked(sid, 2, 0);
        else s3_attach_locked(sid, 1, 0);
      } else {
        sl.promoted = ghost_hit;
        sl.demoted = is_prefill;
      }
      sl.job = job;
      set_slot_locked(eid, sid);

      if (timeline_enabled_ && sid >= 0 && sid < static_cast<int>(slot_tl_.size())) {
        auto& tl = slot_tl_[static_cast<size_t>(sid)];
        tl = HtrSlotTimeline{};
        tl.t_queued_ns = tl_now_ns();
        tl.expert_id = eid;
      }
      build_pieces_locked(sid, eid, layer, 0, job);
      int np = static_cast<int>(job->unsent.size());
      while (!job->unsent.empty()) {
        Piece pc = std::move(job->unsent.front());
        job->unsent.pop_front();
        if (pc.mat_group == 0) new_w13_pcs.push_back(std::move(pc));
        else new_w2_pcs.push_back(std::move(pc));
      }
      demand_pending_pieces_.fetch_add(np, std::memory_order_relaxed);
      queued_any = true;

      res.slot_id = sid;
      res.w13_byte_off = sl.byte_off;
      res.w2_byte_off = sl.byte_off + disk_locs_[eid].w13_bytes;
      res.already_ready = false;
    }
    out.push_back(res);
  }

  for (auto& pc : new_w13_pcs) demand_q_.push_back(std::move(pc));
  for (auto& pc : new_w2_pcs)  demand_q_.push_back(std::move(pc));

  // 3. Runner-up decayed credit
  float credit = 0.5f * decay_scale_;
  for (int ci = 0; ci < n_credits; ++ci) {
    int sid = find_slot_locked(credit_experts[ci]);
    if (sid >= 0) slots_[sid].use_count += credit;
    credit *= 0.5f;
  }

  lk.unlock();
  if (queued_any) {
    cv_io_.notify_one();
    if (wake_efd_ >= 0 && io_inflight_.load(std::memory_order_acquire) > 0) {
      uint64_t one = 1;
      [[maybe_unused]] ssize_t _wr = ::write(wake_efd_, &one, sizeof(one));
    }
  }
}

bool HtrExpertCache::is_gu_ready(int slot_id) const {
  return (slot_ready_flags_[slot_id].load(std::memory_order_acquire) & 1u) != 0u;
}

bool HtrExpertCache::is_all_ready(int slot_id) const {
  return (slot_ready_flags_[slot_id].load(std::memory_order_acquire) & 2u) != 0u;
}

void HtrExpertCache::wait_gu_ready(int slot_id) {
  if (is_gu_ready(slot_id)) return;
  std::unique_lock<std::mutex> lk(mu_);
  auto ready = [&]() {
    const auto& sl = slots_[slot_id];
    if (sl.state == SlotState::Landed) return true;
    return sl.job && (sl.job->gu_left.load(std::memory_order_acquire) == 0 ||
                      sl.job->failed.load(std::memory_order_acquire));
  };
  if (ready()) return;
  auto t0 = std::chrono::steady_clock::now();
  cv_wait_.wait(lk, ready);
  stats_.blocked_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (slots_[slot_id].job && slots_[slot_id].job->failed.load(std::memory_order_acquire)) {
    throw std::runtime_error("HtrExpertCache: I/O read failed on slot " + std::to_string(slot_id));
  }
}

void HtrExpertCache::wait_all_ready(int slot_id) {
  if (is_all_ready(slot_id)) return;
  std::unique_lock<std::mutex> lk(mu_);
  auto ready = [&]() {
    const auto& sl = slots_[slot_id];
    if (sl.state == SlotState::Landed) return true;
    return sl.job && sl.job->failed.load(std::memory_order_acquire);
  };
  if (ready()) return;
  auto t0 = std::chrono::steady_clock::now();
  cv_wait_.wait(lk, ready);
  stats_.blocked_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (slots_[slot_id].job && slots_[slot_id].job->failed.load(std::memory_order_acquire)) {
    throw std::runtime_error("HtrExpertCache: I/O read failed on slot " + std::to_string(slot_id));
  }
}

void HtrExpertCache::unpin_slots(const std::vector<HtrExpertReq>& reqs) {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& r : reqs) {
    if (r.slot_id >= 0 && r.slot_id < num_slots_ && slots_[r.slot_id].pin_count > 0) {
      slots_[r.slot_id].pin_count--;
    }
  }
}

void HtrExpertCache::prefetch_layer(int next_layer, const std::vector<int>& expert_ids,
                                    int max_add, int max_active_jobs) {
  if (next_layer < 0 || next_layer >= Config::NUM_LAYERS || expert_ids.empty() || max_add <= 0) return;
  std::unique_lock<std::mutex> lk(mu_);
  int active_jobs = 0;
  int active_pool[2] = {0, 0};
  for (int l = 0; l < Config::NUM_LAYERS; ++l) {
    for (int sid : layer_preds_[static_cast<size_t>(l)]) {
      const auto& s = slots_[sid];
      if (s.state == SlotState::LoadingPred) {
        active_jobs++;
        active_pool[s.pool_id ? 1 : 0]++;
      }
    }
  }
  if (active_jobs >= max_active_jobs) return;
  static const int stage_cap = []() {
    const char* e = std::getenv("DSV41_PRED_STAGE_CAP");
    return (e && *e) ? std::max(2, std::atoi(e)) : 16;
  }();
  bool queued_any = false;
  int added = 0;
  auto& pred_list = layer_preds_[static_cast<size_t>(next_layer)];
  for (int eid : expert_ids) {
    if (added >= max_add || active_jobs >= max_active_jobs) break;
    if (!has_expert_on_disk(eid) || find_slot_locked(eid) >= 0) continue;
    const uint8_t pid = disk_locs_[eid].pool_id;
    int sid = -1;
    try {
      // First try free list / recycled s3_dem_q_ staging slots (zero ADAPT_LOG eviction!)
      sid = alloc_slot_locked(pid, false, /*allow_evict_am=*/false, -1, false, -1.0f, next_layer);
      // Bounded <=16-slot staging borrow per pool (<=0.3% of cache) so ADAPT_LOG stays protected!
      if (sid < 0 &&
          (static_cast<int>(s3_dem_q_[pid ? 1 : 0].size()) + active_pool[pid ? 1 : 0]) < stage_cap) {
        sid = alloc_slot_locked(pid, false, /*allow_evict_am=*/true, -1, false, -1.0f, next_layer);
      }
    } catch (...) { break; }
    if (sid < 0) continue;
    auto& sl = slots_[sid];
    auto job = std::make_shared<Job>();
    job->expert_id = eid;
    job->layer = next_layer;
    job->slot_id = sid;
    job->prio = 1;
    sl.expert_id = eid;
    sl.state = SlotState::LoadingPred;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 0;
    sl.lru_tick = ++lru_clock_;
    if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
    sl.use_count = 0.05f * decay_scale_;
    sl.hit_count = 0;
    sl.demoted = true;
    sl.is_pred_landed = true;
    if (use_eb_hyp_) {
      s3_detach_locked(sid);
      hyp_touch_locked(sid, eid, false);
    } else if (use_s3fifo_) {
      s3_attach_locked(sid, 3, 0);
    } else {
      sl.promoted = false;
    }
    sl.job = job;
    set_slot_locked(eid, sid);
    pred_list.push_back(sid);
    build_pieces_locked(sid, eid, next_layer, 1, job);
    // Queue w13 pieces before w2 so mid-flight promotion finishes w13 first!
    for (const auto& pc : job->unsent) if (pc.mat_group == 0) pred_q_.push_back(pc);
    for (const auto& pc : job->unsent) if (pc.mat_group != 0) pred_q_.push_back(pc);
    queued_any = true;
    added++;
    active_jobs++;
    active_pool[pid ? 1 : 0]++;
  }
  lk.unlock();
  if (queued_any) cv_io_.notify_one();
}

int HtrExpertCache::prune_layer_preds_ex(int cur_layer, const int* keep_ids, int n_keep) {
  if (cur_layer < 0 || cur_layer >= Config::NUM_LAYERS) return 0;
  std::lock_guard<std::mutex> lk(mu_);
  int pruned = 0;
  auto is_kept = [&](int eid) {
    for (int i = 0; i < n_keep; ++i) if (keep_ids[i] == eid) return true;
    return false;
  };
  for (int l = 0; l <= cur_layer; ++l) {
    auto& pred_list = layer_preds_[static_cast<size_t>(l)];
    if (pred_list.empty()) continue;
    for (size_t i = 0; i < pred_list.size(); ) {
      int sid = pred_list[i];
      auto& sl = slots_[sid];
      const bool keep = (l == cur_layer) && sl.expert_id >= 0 && is_kept(sl.expert_id);
      if (keep) {
        ++i;
        continue;
      }
      if (sl.state == SlotState::LoadingPred && sl.job && sl.job->layer == l) {
        int inf = sl.job->inflight.load(std::memory_order_acquire);
        int uns = static_cast<int>(sl.job->unsent.size());
        if (inf == 0) {
          sl.job->abandoned.store(true, std::memory_order_release);
          sl.job->unsent.clear();
          stats_.pred_canceled++;
          free_slot_locked(sid);
          pred_list.erase(pred_list.begin() + static_cast<std::ptrdiff_t>(i));
          pruned++;
          continue;
        } else if (uns >= 1) {
          sl.job->abandoned.store(true, std::memory_order_release);
          sl.job->unsent.clear();
          stats_.pred_abandoned++;
          clear_meta_evicted_locked(sl.expert_id);
          clear_slot_if_match_locked(sl.expert_id, sid);
          sl.expert_id = -1;
          sl.is_pred_landed = false;
          sl.state = SlotState::Abandoning;
          pred_list.erase(pred_list.begin() + static_cast<std::ptrdiff_t>(i));
          pruned++;
          continue;
        }
      } else if (sl.state == SlotState::Landed && sl.is_pred_landed && sl.pin_count == 0) {
        stats_.pred_demoted++;
        sl.demoted = true;
        if (use_eb_hyp_ || use_s3fifo_) s3_attach_locked(sid, 3, 0);
        pred_list.erase(pred_list.begin() + static_cast<std::ptrdiff_t>(i));
        pruned++;
        continue;
      } else if (l < cur_layer) {
        pred_list.erase(pred_list.begin() + static_cast<std::ptrdiff_t>(i));
        continue;
      }
      ++i;
    }
  }
  return pruned;
}

int HtrExpertCache::prune_layer_preds(int next_layer, const std::vector<int>& keep_ids) {
  if (next_layer < 0 || next_layer >= Config::NUM_LAYERS) return 0;
  std::lock_guard<std::mutex> lk(mu_);
  auto& pred_list = layer_preds_[next_layer];
  int pruned = 0;
  auto is_kept = [&](int eid) {
    for (int k : keep_ids) if (k == eid) return true;
    return false;
  };
  for (size_t i = 0; i < pred_list.size(); ) {
    int sid = pred_list[i];
    auto& sl = slots_[sid];
    if (sl.state == SlotState::LoadingPred && sl.job && sl.job->layer == next_layer &&
        sl.expert_id >= 0 && !is_kept(sl.expert_id)) {
      int inf = sl.job->inflight.load(std::memory_order_acquire);
      int uns = static_cast<int>(sl.job->unsent.size());
      if (inf == 0) {
        sl.job->abandoned.store(true, std::memory_order_release);
        sl.job->unsent.clear();
        stats_.pred_canceled++;
        free_slot_locked(sid);
        pred_list.erase(pred_list.begin() + static_cast<std::ptrdiff_t>(i));
        pruned++;
        continue;
      } else if (uns >= 1) {
        sl.job->abandoned.store(true, std::memory_order_release);
        sl.job->unsent.clear();
        stats_.pred_abandoned++;
        clear_meta_evicted_locked(sl.expert_id);
        clear_slot_if_match_locked(sl.expert_id, sid);
        sl.state = SlotState::Abandoning;
        pred_list.erase(pred_list.begin() + static_cast<std::ptrdiff_t>(i));
        pruned++;
        continue;
      }
    }
    ++i;
  }
  return pruned;
}

void HtrExpertCache::prefetch_background(const std::vector<int>& expert_ids, int free_reserve) {
  std::unique_lock<std::mutex> lk(mu_);
  bool queued_any = false;
  for (int eid : expert_ids) {
    if (!has_expert_on_disk(eid) || find_slot_locked(eid) >= 0) continue;
    int sid = -1;
    const uint8_t pid = disk_locs_[eid].pool_id;
    if (free_reserve >= 0) {
      if (free_list_a_.size() + free_list_b_.size() <= static_cast<size_t>(free_reserve)) break;
      auto& fl = (pid == 0) ? free_list_a_ : free_list_b_;
      if (!fl.empty()) { sid = fl.back(); fl.pop_back(); }
      else if (pid == 0 && !free_list_b_.empty()) { sid = free_list_b_.back(); free_list_b_.pop_back(); }
      else continue;
    } else {
      try {
        sid = alloc_slot_locked(pid, false, /*allow_evict_am=*/false, -1, false, -1.0f, -1);
      } catch (...) { break; }
    }
    if (sid < 0) continue;
    auto& sl = slots_[sid];
    auto job = std::make_shared<Job>();
    job->expert_id = eid;
    job->layer = -1;
    job->slot_id = sid;
    job->prio = 2;
    sl.expert_id = eid;
    sl.state = SlotState::LoadingBg;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 0;
    sl.lru_tick = ++lru_clock_;
    sl.use_count = (free_reserve >= 0 && cur_prompt_id_ > 0) ? (1.5f * decay_scale_) : (0.25f * decay_scale_);
    if (free_reserve >= 0 && cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
    sl.hit_count = 0;
    if (use_eb_hyp_) { s3_detach_locked(sid); sl.demoted = false; hyp_touch_locked(sid, eid, false); }
    else if (use_s3fifo_) s3_attach_locked(sid, 1, 0);
    else { sl.promoted = false; sl.demoted = false; }
    sl.job = job;
    set_slot_locked(eid, sid);
    build_pieces_locked(sid, eid, -1, 2, job);
    for (const auto& pc : job->unsent) bg_q_.push_back(pc);
    queued_any = true;
  }
  lk.unlock();
  if (queued_any) cv_io_.notify_one();
}

int HtrExpertCache::free_slots_b() const {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<int>(free_list_b_.size());
}

int HtrExpertCache::prefetch_yoco_tail_batch(int& cursor_idx, int max_experts, int free_reserve, bool pool_b_only) {
  if (max_experts <= 0) return 0;
  constexpr int kTotalScan = 20 * Config::N_ROUTED_EXPERTS;
  std::vector<int> cands;
  cands.reserve(static_cast<size_t>(max_experts));
  while (cursor_idx < static_cast<int>(hot_l20_l39_order_.size()) &&
         static_cast<int>(cands.size()) < max_experts) {
    int eid = hot_l20_l39_order_[static_cast<size_t>(cursor_idx++)];
    if (pool_b_only && disk_locs_[eid].pool_id != 1) continue;
    if (has_expert_on_disk(eid) && !is_cached_or_loading(eid)) cands.push_back(eid);
  }
  const int hot_n = static_cast<int>(hot_l20_l39_order_.size());
  while (cursor_idx < hot_n + kTotalScan && static_cast<int>(cands.size()) < max_experts) {
    int off = cursor_idx - hot_n;
    cursor_idx++;
    int l = 20 + (off / Config::N_ROUTED_EXPERTS);
    if (pool_b_only && l < 25) continue;
    int e = off % Config::N_ROUTED_EXPERTS;
    int eid = l * Config::N_ROUTED_EXPERTS + e;
    if (pool_b_only && disk_locs_[eid].pool_id != 1) continue;
    if (has_expert_on_disk(eid) && !is_cached_or_loading(eid)) cands.push_back(eid);
  }
  if (cands.empty()) return 0;
  sort_by_disk_offset(cands);
  prefetch_background(cands, free_reserve);
  return static_cast<int>(cands.size());
}

void HtrExpertCache::cancel_pending_bg() {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<std::shared_ptr<Job>> jobs;
  while (!bg_q_.empty()) {
    auto& pc = bg_q_.front();
    if (pc.job && !pc.job->abandoned.load(std::memory_order_acquire)) {
      pc.job->abandoned.store(true, std::memory_order_release);
      jobs.push_back(pc.job);
    }
    bg_q_.pop_front();
  }
  for (auto& job : jobs) {
    int sid = job->slot_id;
    if (sid < 0 || sid >= num_slots_) continue;
    auto& sl = slots_[sid];
    if (sl.job != job) continue;
    clear_meta_evicted_locked(sl.expert_id);
    clear_slot_if_match_locked(sl.expert_id, sid);
    if (job->inflight.load(std::memory_order_acquire) == 0) {
      free_slot_locked(sid);
    } else {
      sl.state = SlotState::Abandoning;
    }
  }
}

int HtrExpertCache::pending_bg_pieces() const {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<int>(bg_q_.size());
}

int HtrExpertCache::pending_demand_pieces() const {
  return demand_pending_pieces_.load(std::memory_order_relaxed);
}

void HtrExpertCache::step_decay(int steps, int step_misses) {
  std::lock_guard<std::mutex> lk(mu_);
  int n = std::max(1, steps);
  for (int i = 0; i < n; ++i) decay_scale_ /= opts_.use_decay;
  if (decay_scale_ > 1e12f) {
    float inv = 1.0f / decay_scale_;
    for (auto& sl : slots_) sl.use_count *= inv;
    decay_scale_ = 1.0f;
  }
  if (use_eb_hyp_) {
    hyp_step_++;
    if (step_misses >= 0) {
      const float mpt = static_cast<float>(step_misses) / static_cast<float>(n);
      hyp_ema_mpt_ = 0.80f * hyp_ema_mpt_ + 0.20f * mpt;
    }
    const float t_burst = std::clamp((hyp_ema_mpt_ - 12.0f) / 8.0f, 0.0f, 1.0f);
    const float eff_decay = hyp_decay_ + t_burst * (hyp_burst_decay_ - hyp_decay_);
    if (eff_decay < 1.0f) {
      hyp_scale_ /= static_cast<double>(eff_decay);
      if (hyp_scale_ > 1e20) {
        const float inv = static_cast<float>(1.0 / hyp_scale_);
        for (float& f : hyp_global_freq_) f *= inv;
        for (int sid = 0; sid < num_slots_; ++sid) {
          const int eid = slots_[sid].expert_id;
          if (eid >= 0 && eid < kMaxExperts) {
            hyp_slot_f_[static_cast<size_t>(sid)] =
                hyp_global_freq_[static_cast<size_t>(eid)] + hyp_prior_w_ * hyp_prior_[static_cast<size_t>(eid)];
          }
        }
        hyp_scale_ = 1.0;
      }
    }
  }
}

void HtrExpertCache::begin_prefill_epoch() {
  std::lock_guard<std::mutex> lk(mu_);
  ++cur_prompt_id_;
  if (cur_prompt_id_ == 0) {
    for (auto& sl : slots_) sl.last_prompt_id = 0;
    cur_prompt_id_ = 1;
  }
}

bool HtrExpertCache::is_quiescent() const {
  std::lock_guard<std::mutex> lk(mu_);
  return io_inflight_.load(std::memory_order_acquire) == 0 &&
         demand_q_.empty() && pred_q_.empty() && bg_q_.empty();
}

std::vector<int> HtrExpertCache::snapshot_hot_decode_experts(int max_count) const {
  struct Entry { int eid; bool promoted; float use; uint32_t hits; uint64_t tick; };
  std::vector<Entry> list;
  {
    std::lock_guard<std::mutex> lk(mu_);
    list.reserve(static_cast<size_t>(num_slots_));
    for (int i = 0; i < num_slots_; ++i) {
      const auto& sl = slots_[i];
      if (sl.state == SlotState::Landed && sl.expert_id >= 0 && !sl.demoted) {
        list.push_back({sl.expert_id, sl.promoted, sl.use_count, sl.hit_count, sl.lru_tick});
      }
    }
  }
  std::sort(list.begin(), list.end(), [](const Entry& a, const Entry& b) {
    if (a.promoted != b.promoted) return a.promoted > b.promoted;
    if (a.use != b.use) return a.use > b.use;
    if (a.hits != b.hits) return a.hits > b.hits;
    return a.tick > b.tick;
  });
  size_t keep = list.size();
  if (max_count > 0 && keep > static_cast<size_t>(max_count)) keep = static_cast<size_t>(max_count);
  std::vector<int> out(keep);
  for (size_t i = 0; i < keep; ++i) out[i] = list[i].eid;
  return out;
}

size_t HtrExpertCache::replay_warm_pass(const std::vector<int>& hot_experts) {
  if (hot_experts.empty()) return 0;
  std::vector<int> missing;
  missing.reserve(hot_experts.size());
  for (int eid : hot_experts) {
    if (has_expert_on_disk(eid) && !is_cached_or_loading(eid)) {
      missing.push_back(eid);
    }
  }
  if (missing.empty()) return 0;
  sort_by_disk_offset(missing);
  constexpr size_t kBatch = 64;
  std::vector<HtrExpertReq> reqs;
  size_t restored = 0;
  for (size_t off = 0; off < missing.size(); off += kBatch) {
    const int n = static_cast<int>(std::min(kBatch, missing.size() - off));
    request_layer_into(-1, missing.data() + off, n, nullptr, 0, false, nullptr, reqs, nullptr);
    for (const auto& r : reqs) wait_all_ready(r.slot_id);
    unpin_slots(reqs);
    restored += static_cast<size_t>(n);
  }
  return restored;
}

size_t HtrExpertCache::save_hot_experts(const std::string& path, int max_count) const {
  if (path.empty()) return 0;
  auto ids = snapshot_hot_decode_experts(max_count);
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "[HtrExpertCache] WARN: failed to open %s for save_hot_experts\n", path.c_str());
    return 0;
  }
  const char magic[8] = {'D', 'S', 'V', '4', '1', 'H', '0', '1'};
  uint32_t cnt = static_cast<uint32_t>(ids.size());
  std::fwrite(magic, 1, 8, f);
  std::fwrite(&cnt, sizeof(cnt), 1, f);
  if (cnt > 0) std::fwrite(ids.data(), sizeof(int32_t), cnt, f);
  std::fclose(f);
  std::fprintf(stderr, "[HtrExpertCache] saved %u hot experts to %s\n", cnt, path.c_str());
  return cnt;
}

size_t HtrExpertCache::preload_hot_experts(const std::string& path, int max_count) {
  if (path.empty() || num_slots_ <= 32) return 0;
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "[HtrExpertCache] note: hot-experts file %s not found (starting cold)\n", path.c_str());
    return 0;
  }
  char magic[8] = {};
  uint32_t cnt = 0;
  if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "DSV41H01", 8) != 0 ||
      std::fread(&cnt, sizeof(cnt), 1, f) != 1) {
    std::fclose(f);
    return 0;
  }
  std::vector<int32_t> raw_ids(cnt);
  if (cnt > 0 && std::fread(raw_ids.data(), sizeof(int32_t), cnt, f) != cnt) {
    std::fclose(f);
    return 0;
  }
  std::fclose(f);

  const size_t cap_a = static_cast<size_t>(std::max(0, num_slots_a_ - 16));
  const size_t cap_b = static_cast<size_t>(std::max(0, num_slots_b_ - 16));
  size_t taken_a = 0, taken_b = 0;
  struct PreItem { int eid; size_t orig_rank; };
  std::vector<PreItem> items;
  for (uint32_t i = 0; i < cnt; ++i) {
    if (max_count > 0 && static_cast<int>(items.size()) >= max_count) break;
    int eid = raw_ids[i];
    if (!has_expert_on_disk(eid)) continue;
    if (disk_locs_[eid].pool_id == 0) {
      if (taken_a >= cap_a) continue;
      taken_a++;
    } else {
      if (taken_b >= cap_b) continue;
      taken_b++;
    }
    items.push_back({eid, items.size()});
  }
  if (items.empty()) return 0;

  hot_l20_l39_order_.clear();
  for (const auto& it : items) {
    if (it.eid >= 20 * Config::N_ROUTED_EXPERTS) hot_l20_l39_order_.push_back(it.eid);
  }

  // Sort ascending per drive and round-robin interleave across drives for max 2x NVMe BW!
  std::unordered_map<int, std::vector<PreItem>> by_fd;
  for (const auto& it : items) by_fd[disk_locs_[it.eid].fd].push_back(it);
  std::vector<std::vector<PreItem>> qs;
  for (auto& kv : by_fd) {
    std::sort(kv.second.begin(), kv.second.end(), [&](const PreItem& a, const PreItem& b) {
      return disk_locs_[a.eid].w13_file_off < disk_locs_[b.eid].w13_file_off;
    });
    qs.push_back(std::move(kv.second));
  }
  items.clear();
  size_t idx = 0;
  bool more = true;
  while (more) {
    more = false;
    for (const auto& q : qs) {
      if (idx < q.size()) { items.push_back(q[idx]); more = true; }
    }
    idx++;
  }

  auto t0 = std::chrono::steady_clock::now();
  uint64_t base_clock = 0;
  { std::lock_guard<std::mutex> lk(mu_); base_clock = lru_clock_; }
  const size_t total_items = items.size();
  constexpr size_t kBatch = 64;
  std::vector<HtrExpertReq> reqs;
  for (size_t off = 0; off < items.size(); off += kBatch) {
    const int n = static_cast<int>(std::min(kBatch, items.size() - off));
    std::vector<int> batch(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) batch[j] = items[off + j].eid;
    request_layer_into(-1, batch.data(), n, nullptr, 0, false, nullptr, reqs, nullptr);
    for (const auto& r : reqs) wait_all_ready(r.slot_id);
    unpin_slots(reqs);
    std::lock_guard<std::mutex> lk(mu_);
    for (int j = 0; j < n; ++j) {
      int sid = reqs[j].slot_id;
      if (use_eb_hyp_) { s3_detach_locked(sid); slots_[sid].demoted = false; hyp_touch_locked(sid, reqs[j].expert_id, false); }
      else if (use_s3fifo_) s3_attach_locked(sid, 1, 0);
      else { slots_[sid].promoted = false; slots_[sid].demoted = false; }
      slots_[sid].hit_count = 1;
      slots_[sid].use_count = 0.5f * decay_scale_;
      slots_[sid].lru_tick = base_clock + (total_items - items[off + j].orig_rank);
    }
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (lru_clock_ < base_clock + total_items + 1) lru_clock_ = base_clock + total_items + 1;
  }
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double gib = static_cast<double>(stats().bytes_demand) / (1024.0 * 1024.0 * 1024.0);
  reset_stats();
  std::fprintf(stderr, "[HtrExpertCache] preloaded %zu hot experts (%.2f GiB) in %.2f s (%.2f GB/s)\n",
               total_items, gib, sec, sec > 0.0 ? (gib * 1.073741824 / sec) : 0.0);
  return total_items;
}

bool HtrExpertCache::acquire_super_block_scratch(size_t want_bytes, size_t& out_byte_off) {
  out_byte_off = 0;
  if (!base_ || want_bytes == 0 || num_slots_a_ <= 256) return false;
  std::lock_guard<std::mutex> lk(mu_);
  if (sb_borrowed_) return false;
  const int n_borrow = static_cast<int>((want_bytes + K3P_POOL_A_BYTES - 1u) / K3P_POOL_A_BYTES);
  if (n_borrow <= 0 || num_slots_a_ - n_borrow < 256) return false;
  const int tail_begin = num_slots_a_ - n_borrow;
  for (int sid = tail_begin; sid < num_slots_a_; ++sid) {
    const auto& sl = slots_[sid];
    if (sl.pin_count != 0 || (sl.state != SlotState::Free && sl.state != SlotState::Landed)) {
      return false;
    }
  }
  for (int sid = tail_begin; sid < num_slots_a_; ++sid) {
    s3_detach_locked(sid);
    auto& sl = slots_[sid];
    if (sl.expert_id >= 0 && find_slot_locked(sl.expert_id) == sid) {
      clear_meta_evicted_locked(sl.expert_id);
      clear_slot_if_match_locked(sl.expert_id, sid);
    }
    sl.expert_id = -1;
    sl.state = SlotState::Free;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 1; // Pinned so alloc_slot_locked never touches borrowed scratch!
    if (use_eb_hyp_) hyp_slot_f_[static_cast<size_t>(sid)] = 1e30f;
    sl.use_count = 0.0f;
    sl.hit_count = 0;
    sl.promoted = false;
    sl.demoted = false;
    sl.job.reset();
  }
  free_list_a_.erase(std::remove_if(free_list_a_.begin(), free_list_a_.end(),
                                    [&](int s) { return s >= tail_begin && s < num_slots_a_; }),
                     free_list_a_.end());
  sb_borrowed_ = true;
  sb_borrow_begin_ = tail_begin;
  sb_borrow_end_ = num_slots_a_;
  out_byte_off = slots_[tail_begin].byte_off;
  return true;
}

void HtrExpertCache::release_super_block_scratch() {
  std::lock_guard<std::mutex> lk(mu_);
  if (!sb_borrowed_) return;
  for (int sid = sb_borrow_end_ - 1; sid >= sb_borrow_begin_; --sid) {
    auto& sl = slots_[sid];
    sl.expert_id = -1;
    sl.state = SlotState::Free;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 0;
    sl.use_count = 0.0f;
    sl.hit_count = 0;
    sl.promoted = false;
    sl.demoted = false;
    sl.job.reset();
    free_list_a_.push_back(sid);
  }
  sb_borrowed_ = false;
  sb_borrow_begin_ = sb_borrow_end_ = 0;
}

void HtrExpertCache::partition_prefill_layer(int /*layer*/,
                                             const std::vector<int>& expert_ids,
                                             std::vector<HtrExpertReq>& out_hits,
                                             std::vector<int>& out_misses,
                                             const std::vector<float>* utilities,
                                             bool count_misses) {
  out_hits.clear();
  out_misses.clear();
  out_hits.reserve(expert_ids.size());
  out_misses.reserve(expert_ids.size());
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < expert_ids.size(); ++i) {
      int eid = expert_ids[i];
      if (!has_expert_on_disk(eid)) continue;
      int sid = find_slot_locked(eid);
      if (sid >= 0 && slots_[sid].state == SlotState::Landed) {
        auto& sl = slots_[sid];
        sl.pin_count++;
        sl.lru_tick = ++lru_clock_;
        if (cur_prompt_id_ > 0) sl.last_prompt_id = cur_prompt_id_;
        if (use_s3fifo_) {
          if (sl.s3_q == 3 || sl.s3_q == 0) s3_attach_locked(sid, 1, 1);
          else if (sl.s3_freq < 3u) sl.s3_freq++;
        }
        if (utilities && i < utilities->size() && (*utilities)[i] > 0.0f) {
          sl.use_count = std::max(sl.use_count, (*utilities)[i] * decay_scale_);
          sl.hit_count = std::max<uint32_t>(sl.hit_count + 1, 2u);
          if (!use_s3fifo_) {
            sl.promoted = true;
            sl.demoted = false;
          }
        }
        stats_.demand_hits++;
        out_hits.push_back(HtrExpertReq{eid, sid, sl.byte_off, sl.byte_off + disk_locs_[eid].w13_bytes, true});
      } else {
        if (count_misses) stats_.demand_misses++;
        out_misses.push_back(eid);
      }
    }
  }
  sort_by_disk_offset(out_misses);
}

void HtrExpertCache::sort_by_disk_offset(std::vector<int>& expert_ids) const {
  if (expert_ids.size() <= 1) return;
  std::unordered_map<int, std::vector<int>> by_fd;
  for (int eid : expert_ids) by_fd[disk_locs_[eid].fd].push_back(eid);
  if (by_fd.size() <= 1) {
    std::sort(expert_ids.begin(), expert_ids.end(), [&](int a, int b) {
      return disk_locs_[a].w13_file_off < disk_locs_[b].w13_file_off;
    });
    return;
  }
  std::vector<std::vector<int>> qs;
  qs.reserve(by_fd.size());
  for (auto& kv : by_fd) {
    std::sort(kv.second.begin(), kv.second.end(), [&](int a, int b) {
      return disk_locs_[a].w13_file_off < disk_locs_[b].w13_file_off;
    });
    qs.push_back(std::move(kv.second));
  }
  expert_ids.clear();
  size_t idx = 0;
  bool more = true;
  while (more) {
    more = false;
    for (const auto& q : qs) {
      if (idx < q.size()) { expert_ids.push_back(q[idx]); more = true; }
    }
    idx++;
  }
}

int HtrExpertCache::acquire_prefill_ring(int want_slots, int prefer_pool) {
  std::lock_guard<std::mutex> lk(mu_);
  if (!borrowed_ring_sids_.empty()) return static_cast<int>(borrowed_ring_sids_.size());
  const bool use_a = (prefer_pool == 0 && num_slots_a_ > 64);
  const int avail = use_a ? std::max(0, num_slots_a_ - 32) : std::max(0, num_slots_b_ - 32);
  int take = std::min(want_slots, avail);
  if (take <= 0) return 0;

  std::vector<int> picked;
  picked.reserve(static_cast<size_t>(take));
  auto& fl = use_a ? free_list_a_ : free_list_b_;
  while (static_cast<int>(picked.size()) < take && !fl.empty()) {
    picked.push_back(fl.back());
    fl.pop_back();
  }
  if (static_cast<int>(picked.size()) < take) {
    struct Cand { int sid; int tier; uint64_t tick; };
    std::vector<Cand> cands;
    const int i0 = use_a ? 0 : num_slots_a_;
    const int i1 = use_a ? num_slots_a_ : num_slots_;
    for (int i = i0; i < i1; ++i) {
      const auto& sl = slots_[i];
      if (sl.state == SlotState::Landed && sl.pin_count == 0) {
        int tier = sl.demoted ? 0 : (!sl.promoted ? 1 : 2);
        cands.push_back({i, tier, sl.lru_tick});
      }
    }
    int need = take - static_cast<int>(picked.size());
    int n_grab = std::min<int>(need, static_cast<int>(cands.size()));
    if (n_grab > 0) {
      std::nth_element(cands.begin(), cands.begin() + n_grab, cands.end(),
                       [](const Cand& a, const Cand& b) {
                         if (a.tier != b.tier) return a.tier < b.tier;
                         return a.tick < b.tick;
                       });
      for (int k = 0; k < n_grab; ++k) picked.push_back(cands[k].sid);
    }
  }
  for (int sid : picked) {
    s3_detach_locked(sid);
    auto& sl = slots_[sid];
    if (sl.expert_id >= 0 && find_slot_locked(sl.expert_id) == sid) {
      clear_meta_evicted_locked(sl.expert_id);
      clear_slot_if_match_locked(sl.expert_id, sid);
    }
    sl.expert_id = -1;
    sl.state = SlotState::Free;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 1; // Pinned while owned by prefill ring!
    if (use_eb_hyp_) hyp_slot_f_[static_cast<size_t>(sid)] = 1e30f;
    sl.use_count = 0.0f;
    sl.hit_count = 0;
    sl.promoted = false;
    sl.demoted = false;
    sl.job.reset();
  }
  borrowed_ring_sids_ = std::move(picked);
  return static_cast<int>(borrowed_ring_sids_.size());
}

void HtrExpertCache::release_prefill_ring() {
  std::lock_guard<std::mutex> lk(mu_);
  for (int sid : borrowed_ring_sids_) {
    s3_detach_locked(sid);
    auto& sl = slots_[sid];
    sl.expert_id = -1;
    sl.state = SlotState::Free;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 0;
    sl.use_count = 0.0f;
    sl.hit_count = 0;
    sl.promoted = false;
    sl.demoted = false;
    sl.job.reset();
    if (sl.pool_id == 0) free_list_a_.push_back(sid);
    else free_list_b_.push_back(sid);
  }
  borrowed_ring_sids_.clear();
}

HtrExpertReq HtrExpertCache::prefill_ring_submit(int ring_idx, int layer, int expert_id) {
  int sid = -1;
  uint64_t w13_off = 0, w2_off = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (ring_idx < 0 || ring_idx >= static_cast<int>(borrowed_ring_sids_.size())) {
      throw std::runtime_error("HtrExpertCache::prefill_ring_submit: invalid ring_idx");
    }
    sid = borrowed_ring_sids_[ring_idx];
    // Match ring slot pool_id EXACTLY to disk_locs_[expert_id].pool_id in O(1) so Pool A experts
    // zero-copy promote into Pool A (5,100 slots) instead of thrashing Pool B!
    const int want_pool = disk_locs_[expert_id].pool_id;
    if (slots_[sid].pool_id != want_pool) {
      int nsid = alloc_slot_locked(want_pool, true, true, layer, true, 0.0f, layer);
      if (nsid < 0) nsid = alloc_slot_locked(want_pool, true, true, -1, false, 0.0f, layer);
      if (nsid >= 0) {
        free_slot_locked(sid);
        slots_[nsid].pin_count = 1;
        borrowed_ring_sids_[ring_idx] = nsid;
        sid = nsid;
      }
    }
    auto job = std::make_shared<Job>();
    job->expert_id = expert_id;
    job->layer = layer;
    job->slot_id = sid;
    job->prio = 0;
    job->is_ring = true;

    auto& sl = slots_[sid];
    sl.expert_id = expert_id;
    sl.state = SlotState::LoadingDemand;
    slot_ready_flags_[sid].store(0u, std::memory_order_release);
    sl.pin_count = 1;
    sl.job = job;
    build_pieces_locked(sid, expert_id, layer, 0, job);
    int np = static_cast<int>(job->unsent.size());
    while (!job->unsent.empty()) {
      demand_q_.push_back(std::move(job->unsent.front()));
      job->unsent.pop_front();
    }
    demand_pending_pieces_.fetch_add(np, std::memory_order_relaxed);
    w13_off = sl.byte_off;
    w2_off = sl.byte_off + disk_locs_[expert_id].w13_bytes;
  }
  cv_io_.notify_one();
  return HtrExpertReq{expert_id, sid, w13_off, w2_off, false};
}

void HtrExpertCache::prefill_ring_publish_meta(int ring_idx, int expert_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (ring_idx < 0 || ring_idx >= static_cast<int>(borrowed_ring_sids_.size())) return;
  const int sid = borrowed_ring_sids_[ring_idx];
  publish_meta_w13_locked(sid, expert_id);
  publish_meta_w2_locked(sid, expert_id);
}

void HtrExpertCache::interleave_by_drive(std::vector<int>& gids) const {
  if (gids.size() <= 2) return;
  std::unordered_map<int, std::vector<int>> by_fd;
  for (int g : gids) {
    int fd = has_expert_on_disk(g) ? disk_locs_[g].fd : -1;
    by_fd[fd].push_back(g);
  }
  if (by_fd.size() <= 1) {
    std::sort(gids.begin(), gids.end(), [&](int a, int b) {
      uint64_t oa = has_expert_on_disk(a) ? disk_locs_[a].w13_file_off : 0;
      uint64_t ob = has_expert_on_disk(b) ? disk_locs_[b].w13_file_off : 0;
      return oa < ob;
    });
    return;
  }
  std::vector<std::vector<int>> qs;
  qs.reserve(by_fd.size());
  for (auto& kv : by_fd) {
    std::sort(kv.second.begin(), kv.second.end(), [&](int a, int b) {
      uint64_t oa = has_expert_on_disk(a) ? disk_locs_[a].w13_file_off : 0;
      uint64_t ob = has_expert_on_disk(b) ? disk_locs_[b].w13_file_off : 0;
      return oa < ob;
    });
    qs.push_back(std::move(kv.second));
  }
  gids.clear();
  size_t idx = 0;
  bool more = true;
  while (more) {
    more = false;
    for (const auto& q : qs) {
      if (idx < q.size()) {
        gids.push_back(q[idx]);
        more = true;
      }
    }
    idx++;
  }
}

void HtrExpertCache::prefill_ring_clear_meta(int /*ring_idx*/, int expert_id) {
  std::lock_guard<std::mutex> lk(mu_);
  // Only clear if expert was NOT promoted into the main cache!
  if (find_slot_locked(expert_id) < 0) {
    clear_meta_evicted_locked(expert_id);
  }
}

bool HtrExpertCache::promote_from_prefill_ring(int cur_layer, int expert_id, int ring_idx, float utility) {
  if (!has_expert_on_disk(expert_id)) return false;
  const float eff_u = std::clamp(utility, 1.0f, 4.5f);
  std::lock_guard<std::mutex> lk(mu_);
  if (ring_idx < 0 || ring_idx >= static_cast<int>(borrowed_ring_sids_.size())) return false;
  if (find_slot_locked(expert_id) >= 0) return false;
  const int ring_sid = borrowed_ring_sids_[ring_idx];
  auto& rsl = slots_[ring_sid];
  if (rsl.state != SlotState::Landed || rsl.expert_id != expert_id) return false;

  // Match pool_id of the slot we swap back into the ring so pool capacities never drift!
  int dst_sid = -1;
  try {
    dst_sid = alloc_slot_locked(rsl.pool_id, false, true, cur_layer, true, eff_u, cur_layer);
  } catch (...) { return false; }
  if (dst_sid < 0) return false;

  // O(1) 10ns ZERO-COPY slot swap!
  rsl.pin_count = 0;
  rsl.lru_tick = ++lru_clock_;
  rsl.use_count = eff_u * decay_scale_;
  rsl.hit_count = 2;
  if (cur_prompt_id_ > 0) rsl.last_prompt_id = cur_prompt_id_;
  if (use_eb_hyp_) { s3_detach_locked(ring_sid); rsl.demoted = false; hyp_touch_locked(ring_sid, rsl.expert_id, false); }
  else if (use_s3fifo_) s3_attach_locked(ring_sid, 2, 0);
  else { rsl.promoted = true; rsl.demoted = false; }
  rsl.job.reset();
  slot_ready_flags_[ring_sid].store(3u, std::memory_order_release);
  set_slot_locked(expert_id, ring_sid);
  publish_meta_w13_locked(ring_sid, expert_id);
  publish_meta_w2_locked(ring_sid, expert_id);

  s3_detach_locked(dst_sid);
  auto& dsl = slots_[dst_sid];
  dsl.expert_id = -1;
  dsl.state = SlotState::Free;
  slot_ready_flags_[dst_sid].store(0u, std::memory_order_release);
  dsl.pin_count = 1; // Pinned as new prefill ring slot
  if (use_eb_hyp_) hyp_slot_f_[static_cast<size_t>(dst_sid)] = 1e30f;
  dsl.use_count = 0.0f;
  dsl.hit_count = 0;
  dsl.promoted = false;
  dsl.demoted = false;
  dsl.job.reset();
  borrowed_ring_sids_[ring_idx] = dst_sid;
  return true;
}

bool HtrExpertCache::force_evict_expert(int expert_id) {
  std::lock_guard<std::mutex> lk(mu_);
  int sid = find_slot_locked(expert_id);
  if (sid < 0) return false;
  auto& sl = slots_[sid];
  if (sl.pin_count != 0 || sl.state != SlotState::Landed) return false;
  free_slot_locked(sid);
  return true;
}

void HtrExpertCache::assert_meta_valid(int layer, const int* local_eids, int n) const {
  if (layer < 0 || layer >= Config::NUM_LAYERS) return;
  const auto& lm = layer_meta_[static_cast<size_t>(layer)];
  for (int i = 0; i < n; ++i) {
    const int le = local_eids[i];
    if (le < 0 || le >= Config::N_ROUTED_EXPERTS) {
      throw std::runtime_error("assert_meta_valid: OOB expert id");
    }
    if (lm.w13_meta) {
      uint64_t wo = lm.w13_meta[le * 2 + 0];
      uint64_t inf = lm.w13_meta[le * 2 + 1];
      if (wo == K3P_EVICTED_WORD_OFF || (inf & 0xFFu) == 0u) {
        throw std::runtime_error("assert_meta_valid: EVICTED w13 sentinel hit at L" +
                                 std::to_string(layer) + " e" + std::to_string(le));
      }
    }
    if (lm.w2_meta) {
      uint64_t wo = lm.w2_meta[le * 2 + 0];
      uint64_t inf = lm.w2_meta[le * 2 + 1];
      if (wo == K3P_EVICTED_WORD_OFF || (inf & 0xFFu) == 0u) {
        throw std::runtime_error("assert_meta_valid: EVICTED w2 sentinel hit at L" +
                                 std::to_string(layer) + " e" + std::to_string(le));
      }
    }
  }
}

HtrExpertCacheStats HtrExpertCache::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_;
}

void HtrExpertCache::reset_stats() {
  std::lock_guard<std::mutex> lk(mu_);
  stats_ = HtrExpertCacheStats{};
}

HtrSlotTimeline HtrExpertCache::get_slot_timeline(int slot_id) const {
  if (!timeline_enabled_ || slot_id < 0 || slot_id >= static_cast<int>(slot_tl_.size())) {
    return HtrSlotTimeline{};
  }
  std::lock_guard<std::mutex> lk(mu_);
  return slot_tl_[static_cast<size_t>(slot_id)];
}

void HtrExpertCache::io_thread_main() {
  struct io_uring_params p = {};
  const unsigned ring_entries = 256;
  p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
  int rfd = static_cast<int>(::syscall(__NR_io_uring_setup, ring_entries, &p));
  if (rfd < 0) {
    std::memset(&p, 0, sizeof(p));
    rfd = static_cast<int>(::syscall(__NR_io_uring_setup, ring_entries, &p));
  }
  if (rfd < 0) {
    std::perror("HtrExpertCache: io_uring_setup");
    return;
  }

  bool fixed_files_ok = false;
  if (!fixed_fds_.empty()) {
    int rc_reg = static_cast<int>(::syscall(__NR_io_uring_register, rfd, IORING_REGISTER_FILES,
                                            fixed_fds_.data(), static_cast<unsigned>(fixed_fds_.size())));
    fixed_files_ok = (rc_reg == 0);
  }

  const size_t sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
  const size_t cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
  void* sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
  void* cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
  auto* sqes = static_cast<struct io_uring_sqe*>(
      ::mmap(nullptr, p.sq_entries * sizeof(struct io_uring_sqe), PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES));

  unsigned* sq_tail = reinterpret_cast<unsigned*>(static_cast<char*>(sq_ptr) + p.sq_off.tail);
  unsigned* sq_mask = reinterpret_cast<unsigned*>(static_cast<char*>(sq_ptr) + p.sq_off.ring_mask);
  unsigned* sq_arr  = reinterpret_cast<unsigned*>(static_cast<char*>(sq_ptr) + p.sq_off.array);
  unsigned* cq_head = reinterpret_cast<unsigned*>(static_cast<char*>(cq_ptr) + p.cq_off.head);
  unsigned* cq_tail = reinterpret_cast<unsigned*>(static_cast<char*>(cq_ptr) + p.cq_off.tail);
  unsigned* cq_mask = reinterpret_cast<unsigned*>(static_cast<char*>(cq_ptr) + p.cq_off.ring_mask);
  auto* cqes = reinterpret_cast<struct io_uring_cqe*>(static_cast<char*>(cq_ptr) + p.cq_off.cqes);

  const int max_qd = std::min<int>(std::max(opts_.io_qd, 128), static_cast<int>(p.sq_entries));
  std::vector<Piece> inflight_slots(static_cast<size_t>(max_qd));
  std::vector<int> free_ids;
  free_ids.reserve(static_cast<size_t>(max_qd));
  for (int i = max_qd - 1; i >= 0; --i) free_ids.push_back(i);

  int total_inflight = 0;
  int demand_inflight = 0;
  int pred_inflight = 0;
  int bg_inflight = 0;

  const bool is_2x = (num_stripes_ >= 2);
  // Strict NVMe-idle gate: with K3P v2 intra-expert 2x striping, demand misses use both drives,
  // so only submit speculative Crystal reads when zero demand pieces are in-flight!
  const int pred_tail_thresh = 0;
  static const int pred_inf_env = []() {
    const char* e = std::getenv("DSV41_PRED_MAX_INFLIGHT");
    return (e && *e) ? std::max(1, std::atoi(e)) : 0;
  }();
  const int eff_pred_max = (pred_inf_env > 0) ? pred_inf_env
                           : (is_2x ? std::min(opts_.pred_max_inflight, 2) : std::min(opts_.pred_max_inflight, 1));
  static constexpr uint64_t kWakeUserData = 0xFFFFFFFFFFFFFFFEULL;
  bool wake_armed = false;

  auto pop_next_piece_locked = [&](Piece& out) -> bool {
    if (!demand_q_.empty()) {
      out = std::move(demand_q_.front());
      demand_q_.pop_front();
      return true;
    }
    if (!pred_q_.empty() && pred_inflight < eff_pred_max) {
      size_t best_idx = SIZE_MAX;
      int best_layer = 1000000;
      for (size_t i = 0; i < pred_q_.size(); ) {
        const auto& pc = pred_q_[i];
        if (!pc.job || pc.job->abandoned.load(std::memory_order_acquire) || pc.job->prio != 1) {
          pred_q_.erase(pred_q_.begin() + static_cast<std::ptrdiff_t>(i));
          continue;
        }
        // Per-drive arbiter gate: never stall demand Engram/MoE on this drive!
        if (arbiter_ && !arbiter_->allow_spec_on_drive(pc.drive_id, pred_tail_thresh)) {
          ++i;
          continue;
        }
        if (!arbiter_ && demand_inflight > pred_tail_thresh) {
          break;
        }
        if (pc.job->layer < best_layer) {
          best_layer = pc.job->layer;
          best_idx = i;
        }
        ++i;
      }
      if (best_idx != SIZE_MAX) {
        Piece pc = std::move(pred_q_[best_idx]);
        pred_q_.erase(pred_q_.begin() + static_cast<std::ptrdiff_t>(best_idx));
        bool found_unsent = false;
        auto& uq = pc.job->unsent;
        for (auto it = uq.begin(); it != uq.end(); ++it) {
          if (it->piece_id == pc.piece_id) {
            uq.erase(it);
            found_unsent = true;
            break;
          }
        }
        if (!found_unsent) return false;
        out = std::move(pc);
        return true;
      }
    }
    const int bg_cap = prefill_bg_mode_.load(std::memory_order_acquire)
                           ? std::max(opts_.bg_max_inflight, 6)
                           : opts_.bg_max_inflight;
    if (bg_inflight < bg_cap && !bg_q_.empty()) {
      for (size_t i = 0; i < bg_q_.size(); ) {
        const auto& pc = bg_q_[i];
        if (!pc.job || pc.job->abandoned.load(std::memory_order_acquire) || pc.job->prio != 2) {
          bg_q_.erase(bg_q_.begin() + static_cast<std::ptrdiff_t>(i));
          continue;
        }
        if (arbiter_ && !arbiter_->allow_bg_on_drive(pc.drive_id)) {
          ++i;
          continue;
        }
        if (!arbiter_ && demand_inflight > 0) break;
        Piece chosen = std::move(bg_q_[i]);
        bg_q_.erase(bg_q_.begin() + static_cast<std::ptrdiff_t>(i));
        bool found_unsent = false;
        auto& uq = chosen.job->unsent;
        for (auto it = uq.begin(); it != uq.end(); ++it) {
          if (it->piece_id == chosen.piece_id) {
            uq.erase(it);
            found_unsent = true;
            break;
          }
        }
        if (!found_unsent) continue;
        out = std::move(chosen);
        return true;
      }
    }
    return false;
  };

  while (true) {
    unsigned to_submit = 0;
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (total_inflight == 0) {
        cv_io_.wait(lk, [&]() {
          return stop_ || !demand_q_.empty() || !pred_q_.empty() || !bg_q_.empty();
        });
        if (stop_ && demand_q_.empty()) break;
      }
      while (!free_ids.empty()) {
        Piece pc;
        if (!pop_next_piece_locked(pc)) break;
        int id = free_ids.back();
        free_ids.pop_back();
        pc.job->inflight.fetch_add(1, std::memory_order_relaxed);
        if (pc.prio == 0) {
          demand_inflight++;
          if (arbiter_) arbiter_->moe_demand_begin(pc.drive_id);
        } else if (pc.prio == 1) {
          pred_inflight++;
          if (arbiter_) arbiter_->moe_spec_begin(pc.drive_id);
        } else {
          bg_inflight++;
          if (arbiter_) arbiter_->moe_spec_begin(pc.drive_id);
        }
        total_inflight++;
        io_inflight_.fetch_add(1, std::memory_order_release);
        inflight_slots[id] = std::move(pc);

        const Piece& ref = inflight_slots[id];
        unsigned sq_idx = (*sq_tail) & (*sq_mask);
        struct io_uring_sqe* sqe = &sqes[sq_idx];
        std::memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        if (fixed_files_ok && ref.fixed_idx >= 0) {
          sqe->flags = IOSQE_FIXED_FILE;
          sqe->fd = ref.fixed_idx;
        } else {
          sqe->fd = ref.fd;
        }
        sqe->off = ref.file_off;
        sqe->addr = reinterpret_cast<uint64_t>(ref.dst);
        sqe->len = ref.len;
        sqe->user_data = static_cast<uint64_t>(id);
        sq_arr[sq_idx] = sq_idx;
        __atomic_store_n(sq_tail, *sq_tail + 1, __ATOMIC_RELEASE);
        to_submit++;
      }
    }

    if (total_inflight == 0) {
      // Arbiter temporarily paused pred/bg while Engram holds a drive; yield briefly without spinning hot
      if (!stop_) std::this_thread::sleep_for(std::chrono::microseconds(50));
      continue;
    }
    if (wake_efd_ >= 0 && !wake_armed) {
      unsigned sq_idx = (*sq_tail) & (*sq_mask);
      struct io_uring_sqe* sqe = &sqes[sq_idx];
      std::memset(sqe, 0, sizeof(*sqe));
      sqe->opcode = IORING_OP_POLL_ADD;
      sqe->fd = wake_efd_;
      sqe->poll32_events = POLLIN;
      sqe->user_data = kWakeUserData;
      sq_arr[sq_idx] = sq_idx;
      __atomic_store_n(sq_tail, *sq_tail + 1, __ATOMIC_RELEASE);
      to_submit++;
      wake_armed = true;
    }

    if (timeline_enabled_ && to_submit > 0) {
      const uint64_t ts = tl_now_ns();
      for (int id = 0; id < max_qd; ++id) {
        const auto& pc = inflight_slots[id];
        if (pc.job && pc.prio == 0 && !pc.job->is_ring &&
            pc.slot_id >= 0 && pc.slot_id < static_cast<int>(slot_tl_.size())) {
          auto& tl = slot_tl_[static_cast<size_t>(pc.slot_id)];
          if (tl.t_submit_ns == 0) tl.t_submit_ns = ts;
        }
      }
    }
    int rc = static_cast<int>(::syscall(__NR_io_uring_enter, rfd, to_submit, 1,
                                        IORING_ENTER_GETEVENTS, nullptr, 0));
    if (rc < 0 && errno == EINTR) continue;

    unsigned head = *cq_head;
    unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
    if (head != tail) {
      struct DoneCqe { Piece pc; int id; int res; };
      DoneCqe done_batch[128];
      int n_done = 0;
      while (head != tail && n_done < 128) {
        struct io_uring_cqe* cqe = &cqes[head & (*cq_mask)];
        uint64_t ud = cqe->user_data;
        int res = cqe->res;
        head++;
        if (ud == kWakeUserData) {
          wake_armed = false;
          uint64_t drain = 0;
          if (wake_efd_ >= 0) [[maybe_unused]] ssize_t _rd = ::read(wake_efd_, &drain, sizeof(drain));
          continue;
        }
        int id = static_cast<int>(ud);
        done_batch[n_done++] = {std::move(inflight_slots[id]), id, res};
      }
      __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);

      // Optional raw-safetensors fallback Wave32-SoA repack OUTSIDE mu_!
      for (int di = 0; di < n_done; ++di) {
        auto& d = done_batch[di];
        if (d.pc.needs_raw_repack && d.res == static_cast<int>(d.pc.len) &&
            d.pc.job && !d.pc.job->abandoned.load(std::memory_order_acquire)) {
          const uint32_t mt = (d.pc.mat_group == 0) ? (4608u / 16u) : (5120u / 16u);
          const uint32_t nt = (d.pc.mat_group == 0) ? (5120u / 16u) : (2304u / 16u);
          repack_htr_w11_to_wave32_soa_inplace(reinterpret_cast<uint32_t*>(d.pc.dst), mt, nt, d.pc.raw_k4);
        }
      }

      const uint64_t t_cqe_now = timeline_enabled_ ? tl_now_ns() : 0ULL;
      std::lock_guard<std::mutex> lk(mu_);
      bool notify_waiters = false;
      for (int di = 0; di < n_done; ++di) {
        Piece& pc = done_batch[di].pc;
        int id = done_batch[di].id;
        int res = done_batch[di].res;
        free_ids.push_back(id);
        total_inflight--;
        io_inflight_.fetch_sub(1, std::memory_order_release);

        if (pc.prio == 0) {
          demand_inflight--;
          if (arbiter_) arbiter_->moe_demand_end(pc.drive_id);
          demand_pending_pieces_.fetch_sub(1, std::memory_order_relaxed);
          stats_.bytes_demand += (res > 0 ? static_cast<uint64_t>(res) : 0ULL);
          if (timeline_enabled_ && !pc.job->is_ring &&
              pc.slot_id >= 0 && pc.slot_id < static_cast<int>(slot_tl_.size())) {
            auto& tl = slot_tl_[static_cast<size_t>(pc.slot_id)];
            if (tl.t_first_cqe_ns == 0) tl.t_first_cqe_ns = t_cqe_now;
            if (pc.drive_id == 0) {
              tl.t_drv0_done_ns = t_cqe_now;
              tl.drv0_bytes += (res > 0 ? static_cast<uint32_t>(res) : 0u);
            } else {
              tl.t_drv1_done_ns = t_cqe_now;
              tl.drv1_bytes += (res > 0 ? static_cast<uint32_t>(res) : 0u);
            }
          }
        } else if (pc.prio == 1) {
          pred_inflight--;
          if (arbiter_) arbiter_->moe_spec_end(pc.drive_id);
          if (pc.job->prio == 0) demand_pending_pieces_.fetch_sub(1, std::memory_order_relaxed);
          stats_.bytes_pred += (res > 0 ? static_cast<uint64_t>(res) : 0ULL);
        } else {
          bg_inflight--;
          if (arbiter_) arbiter_->moe_spec_end(pc.drive_id);
          if (pc.job->prio == 0) demand_pending_pieces_.fetch_sub(1, std::memory_order_relaxed);
          stats_.bytes_bg += (res > 0 ? static_cast<uint64_t>(res) : 0ULL);
        }

        auto& job = *pc.job;
        int rem_inf = job.inflight.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (res < 0 || static_cast<uint32_t>(res) != pc.len) {
          job.failed.store(true, std::memory_order_release);
          notify_waiters = true;
        }
        if (job.abandoned.load(std::memory_order_acquire)) {
          if (rem_inf == 0 && slots_[pc.slot_id].state == SlotState::Abandoning) {
            free_slot_locked(pc.slot_id);
          }
          continue;
        }
        if (pc.mat_group == 0) {
          int gu = job.gu_left.fetch_sub(1, std::memory_order_acq_rel) - 1;
          if (gu == 0) {
            // Publish w13 meta BEFORE waking wait_gu_ready()!
            if (!job.is_ring && find_slot_locked(job.expert_id) == pc.slot_id) {
              publish_meta_w13_locked(pc.slot_id, job.expert_id);
            }
            if (timeline_enabled_ && !job.is_ring &&
                pc.slot_id >= 0 && pc.slot_id < static_cast<int>(slot_tl_.size())) {
              slot_tl_[static_cast<size_t>(pc.slot_id)].t_gu_done_ns = t_cqe_now;
            }
            slot_ready_flags_[pc.slot_id].fetch_or(1u, std::memory_order_release);
            notify_waiters = true;
          }
        }
        int tot = job.total_left.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (tot == 0) {
          auto& sl = slots_[pc.slot_id];
          sl.state = SlotState::Landed;
          if (sl.is_pred_landed && use_eb_hyp_) {
            s3_attach_locked(pc.slot_id, 3, 0);
          }
          // Publish w2 meta BEFORE setting all_ready flag!
          if (!job.is_ring && find_slot_locked(job.expert_id) == pc.slot_id) {
            publish_meta_w13_locked(pc.slot_id, job.expert_id);
            publish_meta_w2_locked(pc.slot_id, job.expert_id);
          }
          if (timeline_enabled_ && !job.is_ring &&
              pc.slot_id >= 0 && pc.slot_id < static_cast<int>(slot_tl_.size())) {
            slot_tl_[static_cast<size_t>(pc.slot_id)].t_all_done_ns = t_cqe_now;
          }
          slot_ready_flags_[pc.slot_id].store(3u, std::memory_order_release);
          sl.job.reset();
          notify_waiters = true;
        }
      }
      if (notify_waiters) cv_wait_.notify_all();
    }
  }

  ::munmap(sqes, p.sq_entries * sizeof(struct io_uring_sqe));
  ::munmap(cq_ptr, cq_sz);
  ::munmap(sq_ptr, sq_sz);
  ::close(rfd);
}

}  // namespace dsv41
