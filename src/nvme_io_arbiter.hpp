#pragma once

#include <sys/stat.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace dsv41 {

// Lock-free per-NVMe-drive I/O priority arbiter shared between EngramReader (random 4 KiB LM4)
// and HtrExpertCache (12.66-14.06 MiB sequential/striped MoE reads).
// Priority contract (per physical block device):
//   1. demand_engram & demand_moe ALWAYS issue immediately.
//   2. While demand_engram[d] > 0 or demand_moe[d] > 0, HtrExpertCache pauses issuing NEW
//      speculative (pred) or background (bg) pieces targeting drive `d`, while drives without
//      active demand reads continue freely.
class NvmeIoArbiter {
 public:
  static constexpr int kMaxDrives = 8;

  NvmeIoArbiter() {
    for (int i = 0; i < kMaxDrives; ++i) {
      demand_engram_[i].store(0, std::memory_order_relaxed);
      demand_moe_[i].store(0, std::memory_order_relaxed);
      spec_moe_[i].store(0, std::memory_order_relaxed);
      dev_ids_[i] = 0;
    }
  }

  // Maps an open file descriptor's underlying st_dev to a stable drive slot [0..kMaxDrives-1].
  int register_fd(int fd) {
    if (fd < 0) return 0;
    struct stat st{};
    if (::fstat(fd, &st) != 0) return 0;
    const uint64_t dev = static_cast<uint64_t>(st.st_dev);
    std::lock_guard<std::mutex> lk(reg_mu_);
    for (int i = 0; i < num_drives_; ++i) {
      if (dev_ids_[i] == dev) return i;
    }
    if (num_drives_ < kMaxDrives) {
      int idx = num_drives_++;
      dev_ids_[idx] = dev;
      return idx;
    }
    return static_cast<int>(dev % kMaxDrives);
  }

  int num_drives() const {
    std::lock_guard<std::mutex> lk(reg_mu_);
    return num_drives_;
  }

  void engram_demand_begin(int drive) {
    demand_engram_[clamp_d(drive)].fetch_add(1, std::memory_order_acq_rel);
  }
  void engram_demand_end(int drive) {
    demand_engram_[clamp_d(drive)].fetch_sub(1, std::memory_order_acq_rel);
  }

  void moe_demand_begin(int drive) {
    demand_moe_[clamp_d(drive)].fetch_add(1, std::memory_order_acq_rel);
  }
  void moe_demand_end(int drive) {
    demand_moe_[clamp_d(drive)].fetch_sub(1, std::memory_order_acq_rel);
  }

  void moe_spec_begin(int drive) {
    spec_moe_[clamp_d(drive)].fetch_add(1, std::memory_order_acq_rel);
  }
  void moe_spec_end(int drive) {
    spec_moe_[clamp_d(drive)].fetch_sub(1, std::memory_order_acq_rel);
  }

  // True iff drive `drive` has zero active demand Engram reads and <= max_demand_tail MoE demand reads.
  bool allow_spec_on_drive(int drive, int max_demand_tail = 0) const {
    const int d = clamp_d(drive);
    return demand_engram_[d].load(std::memory_order_acquire) == 0 &&
           demand_moe_[d].load(std::memory_order_acquire) <= max_demand_tail;
  }

  bool allow_bg_on_drive(int drive) const {
    const int d = clamp_d(drive);
    return demand_engram_[d].load(std::memory_order_acquire) == 0 &&
           demand_moe_[d].load(std::memory_order_acquire) == 0;
  }

  int demand_engram_inflight(int drive) const {
    return demand_engram_[clamp_d(drive)].load(std::memory_order_acquire);
  }
  int demand_moe_inflight(int drive) const {
    return demand_moe_[clamp_d(drive)].load(std::memory_order_acquire);
  }
  int spec_moe_inflight(int drive) const {
    return spec_moe_[clamp_d(drive)].load(std::memory_order_acquire);
  }

  struct ScopedEngramDemand {
    NvmeIoArbiter* arb;
    int drive;
    ScopedEngramDemand(NvmeIoArbiter* a, int d) : arb(a), drive(d) {
      if (arb) arb->engram_demand_begin(drive);
    }
    ~ScopedEngramDemand() {
      if (arb) arb->engram_demand_end(drive);
    }
    ScopedEngramDemand(const ScopedEngramDemand&) = delete;
    ScopedEngramDemand& operator=(const ScopedEngramDemand&) = delete;
  };

 private:
  static inline int clamp_d(int d) {
    return (d >= 0 && d < kMaxDrives) ? d : 0;
  }

  mutable std::mutex reg_mu_;
  int num_drives_ = 0;
  std::array<uint64_t, kMaxDrives> dev_ids_{};
  alignas(64) std::array<std::atomic<int>, kMaxDrives> demand_engram_{};
  alignas(64) std::array<std::atomic<int>, kMaxDrives> demand_moe_{};
  alignas(64) std::array<std::atomic<int>, kMaxDrives> spec_moe_{};
};

}  // namespace dsv41
