#include "dsv41_npu_shared.hpp"

#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

#include "dsv41_config.hpp"

namespace dsv41 {

namespace {

constexpr int kD = Config::HIDDEN_SIZE;      // 5120
constexpr int kI = Config::MOE_INTER_SIZE;   // 2304
constexpr int kNPasses = 5;                  // 5120 / 1024
constexpr int kKTiles13 = 40;                // 5120 / 128
constexpr int kKTiles2 = 18;                 // 2304 / 128

constexpr size_t kLhs13BlkBytes = 4ULL * kNPasses * kKTiles13 * 16384ULL;    // 13,107,200
constexpr size_t kW13Bytes      = 8ULL * kNPasses * kKTiles13 * 2ULL * 8192ULL; // 26,214,400
constexpr size_t kLhs2BlkBytes  = 4ULL * kNPasses * kKTiles2 * 16384ULL;     //  5,898,240
constexpr size_t kW2Bytes       = 8ULL * kNPasses * kKTiles2 * 2ULL * 8192ULL;  // 11,796,480
constexpr size_t kOutBlkBytes   = 8ULL * 2ULL * kNPasses * 65536ULL;         //  5,242,880

constexpr size_t kW13ScCount = 2ULL * kI;    // 4608 floats ([w1_sc, w3_sc])
constexpr size_t kW2ScCount  = kD;           // 5120 floats

inline float bf16_to_f32(uint16_t u) {
  uint32_t bits = static_cast<uint32_t>(u) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline int8_t clamp_i8(float v) {
  int iv = static_cast<int>(std::lrintf(v));
  if (iv > 127) return 127;
  if (iv < -127) return -127;
  return static_cast<int8_t>(iv);
}

// Quantize row-major BF16 weight [M_out, K_in] per output channel and pack into K128_VSW layout.
// map_ng(row) maps logical output channel row in [0, M_out) to N-slot ng in [0, 5120).
template <typename MapNgFn>
void quant_pack_rowmajor_k128(int8_t* dst_packed, float* dst_scales,
                              const uint16_t* src_bf16, int M_out, int K_in,
                              int n_threads, MapNgFn map_ng) {
  const int k_tiles_128 = K_in / 128;
  n_threads = std::max(1, std::min(n_threads, M_out));
  std::vector<std::thread> ths;
  ths.reserve(static_cast<size_t>(n_threads));
  for (int ti = 0; ti < n_threads; ++ti) {
    const int n0 = (M_out * ti) / n_threads;
    const int n1 = (M_out * (ti + 1)) / n_threads;
    ths.emplace_back([=]() {
      std::vector<int8_t> col_q(static_cast<size_t>(K_in));
      for (int n = n0; n < n1; ++n) {
        const uint16_t* row = src_bf16 + static_cast<size_t>(n) * static_cast<size_t>(K_in);
        float amax = 0.0f;
        for (int k = 0; k < K_in; ++k) {
          float av = std::fabs(bf16_to_f32(row[k]));
          if (av > amax) amax = av;
        }
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        dst_scales[n] = sc;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int k = 0; k < K_in; ++k) {
          col_q[static_cast<size_t>(k)] = clamp_i8(bf16_to_f32(row[k]) * inv);
        }
        const int ng = map_ng(n);
        const int np_i = ng >> 10;
        const int h_i = (ng >> 9) & 1;
        const int col = (ng >> 6) & 7;
        const int nb = (ng >> 4) & 3;
        const int wh = (ng >> 3) & 1;
        const int n8 = ng & 7;
        const size_t base_col_np =
            (static_cast<size_t>(col) * kNPasses + static_cast<size_t>(np_i)) *
            static_cast<size_t>(k_tiles_128);
        const size_t sub_base =
            static_cast<size_t>(nb) * 2048ULL + static_cast<size_t>(wh) * 64ULL +
            static_cast<size_t>(n8);
        for (int kt128 = 0; kt128 < k_tiles_128; ++kt128) {
          const size_t rec = (base_col_np + static_cast<size_t>(kt128)) * 2ULL +
                             static_cast<size_t>(h_i);
          int8_t* dst_tile = dst_packed + rec * 8192ULL + sub_base;
          const int8_t* src_k = col_q.data() + static_cast<size_t>(kt128) * 128ULL;
          for (int k16 = 0; k16 < 16; ++k16) {
            int8_t* dst_k = dst_tile + static_cast<size_t>(k16) * 128ULL;
            const int8_t* sk = src_k + static_cast<size_t>(k16) * 8ULL;
            for (int k8 = 0; k8 < 8; ++k8) {
              dst_k[static_cast<size_t>(k8) * 8ULL] = sk[k8];
            }
          }
        }
      }
    });
  }
  for (auto& th : ths) th.join();
}

inline void unrepack_wave32_soa_to_aos(const uint32_t* src_soa, uint32_t* dst_aos,
                                       uint32_t mt, uint32_t nt, int k4) {
  constexpr uint32_t GM = 4u, GN = 8u;
  const uint32_t W = static_cast<uint32_t>(2 * k4);
  const uint32_t Pk = ((W & 3u) == 0u) ? 1u : 2u;
  const uint32_t Wg = W * Pk;
  const uint32_t nb = Wg >> 2;
  const uint32_t mg_words = GM * nt * W;
  const uint32_t st_words = nb << 7;
  const uint32_t row_words = nt * W;
  for (uint32_t mg = 0; mg < mt / GM; ++mg) {
    const uint32_t* sbase = src_soa + static_cast<size_t>(mg) * mg_words;
    uint32_t* dbase = dst_aos + static_cast<size_t>(mg) * mg_words;
    for (uint32_t ng = 0; ng < nt / (GN * Pk); ++ng) {
      const uint32_t* src = sbase + static_cast<size_t>(ng) * st_words;
      const uint32_t n0 = ng * (GN * Pk);
      for (uint32_t ml = 0; ml < GM; ++ml) {
        uint32_t* drow = dbase + static_cast<size_t>(ml) * row_words + static_cast<size_t>(n0) * W;
        for (uint32_t nl = 0; nl < GN; ++nl) {
          const uint32_t lane = (ml << 3) | nl;
          uint32_t* dlane = drow + static_cast<size_t>(nl) * Wg;
          for (uint32_t b = 0; b < nb; ++b) {
            std::memcpy(dlane + (b << 2), src + (b << 7) + (lane << 2), 16u);
          }
        }
      }
    }
  }
}

}  // namespace

int64_t NpuKeepAwake::now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool NpuKeepAwake::query() {
  // DRM_IOCTL_AMDXDNA_GET_INFO / DRM_AMDXDNA_QUERY_AIE_VERSION from the kernel's amdxdna_accel.h
  struct { uint32_t major, minor; } ver{};
  struct { uint32_t param, buffer_size; uint64_t buffer; } info{2u, sizeof(ver), reinterpret_cast<uintptr_t>(&ver)};
  static_assert(sizeof(info) == 16);
  int rc;
  do { rc = ::ioctl(fd_, _IOWR('d', 0x40 + 7, info), &info); } while (rc != 0 && errno == EINTR);
  return rc == 0;
}

void NpuKeepAwake::start() {
  if (const char* e = std::getenv("DSV41_NPU_KEEP_AWAKE_S"); e && *e) keep_ms_ = std::atoll(e) * 1000;
  if (keep_ms_ <= 0 || th_.joinable()) return;
  std::error_code ec;
  for (const auto& d : std::filesystem::directory_iterator("/sys/class/accel", ec)) {
    const auto dev = d.path() / "device";
    if (std::filesystem::read_symlink(dev / "driver", ec).filename() != "amdxdna") continue;
    std::string control;
    long long delay = -1;
    std::ifstream(dev / "power/control") >> control;
    std::ifstream(dev / "power/autosuspend_delay_ms") >> delay;
    if (control != "auto" || delay < 0) return;  // never sleeps
    delay_ms_ = std::max<int64_t>(delay, 500);
    fd_ = ::open(("/dev/accel/" + d.path().filename().string()).c_str(), O_RDWR | O_CLOEXEC);
    break;
  }
  if (fd_ < 0 || !query()) {
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    std::printf("[NPU ShExp] Cannot keep the NPU awake; the first prompt after an idle spell may be slower\n");
    return;
  }
  used();
  awake_until_ms_ = now_ms() + delay_ms_ * 3 / 4;
  managed_ = true;
  th_ = std::thread(&NpuKeepAwake::loop, this);
}

void NpuKeepAwake::stop() {
  if (th_.joinable()) {
    { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
    cv_.notify_all();
    th_.join();
  }
  if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
}

void NpuKeepAwake::touch() {
  if (!managed_) return;
  used();
  { std::lock_guard<std::mutex> lk(mu_); poke_ = true; }
  cv_.notify_one();
}

void NpuKeepAwake::loop() {
  std::unique_lock<std::mutex> lk(mu_);
  while (!quit_) {
    const auto woken = [&] { return quit_ || poke_; };
    if (now_ms() - last_ms_.load(std::memory_order_relaxed) > keep_ms_) cv_.wait(lk, woken);
    else cv_.wait_for(lk, std::chrono::milliseconds(std::min<int64_t>(delay_ms_ / 3, 2000)), woken);
    if (quit_) break;
    poke_ = false;
    lk.unlock();
    const int64_t t = now_ms();  // the driver restarts its idle timer after this, so counting from here is safe
    if (query()) awake_until_ms_.store(t + delay_ms_ * 3 / 4, std::memory_order_release);
    else managed_ = false;
    lk.lock();
  }
}

bool Dsv41NpuSharedExpert::init(const htr::HrxContext& ctx, const std::string& kernel_dir,
                                const Dsv41Weights& weights, const HtrW11Kernels& htr,
                                int max_tokens, int num_layers_npu) {
  ready_ = false;
  inflight_ = false;
  if (!ctx.has_npu() || !ctx.has_q2()) {
    std::printf("[NPU ShExp] Disabled (has_npu=%d has_q2=%d)\n",
                ctx.has_npu() ? 1 : 0, ctx.has_q2() ? 1 : 0);
    return false;
  }
  const std::string p_gpu = kernel_dir + "/dsv41_fullbox_sh.hsaco";
  const std::string p_w13 = kernel_dir + "/i8_pf512_128_5120x5120.xdna";
  const std::string p_w2  = kernel_dir + "/i8_pf512_128_5120x2304.xdna";
  if (!std::filesystem::exists(p_gpu) || !std::filesystem::exists(p_w13) ||
      !std::filesystem::exists(p_w2)) {
    std::printf("[NPU ShExp] Missing kernels in %s\n", kernel_dir.c_str());
    return false;
  }

  const int n_layers = std::max(0, std::min(num_layers_npu, weights.loaded_layers()));
  if (n_layers <= 0 || max_tokens <= 0) return false;

  const auto t0 = std::chrono::steady_clock::now();
  ctx_ = &ctx;
  mod_gpu_ = ctx.load_hsaco(p_gpu);
  mod_w13_ = ctx.load_xdna(p_w13);
  mod_w2_  = ctx.load_xdna(p_w2);

  (void)mod_gpu_.get_export("dsv41_fullbox_pack_x_5120_bf16");
  (void)mod_gpu_.get_export("dsv41_fullbox_swiglu_pack_2304_i16_to_i8");
  (void)mod_gpu_.get_export("dsv41_fullbox_unpack_y_5120_add_f32");

  layers_.assign(static_cast<size_t>(n_layers), LayerMeta{});
  int n_active = 0;
  for (int l = 0; l < n_layers; ++l) {
    const auto& lw = weights.layer(l);
    if (lw.sh_w1.valid() && lw.sh_w2.valid() && lw.sh_w3.valid() &&
        lw.sh_w1.M == kI && lw.sh_w1.N == kD &&
        lw.sh_w3.M == kI && lw.sh_w3.N == kD &&
        lw.sh_w2.M == kD && lw.sh_w2.N == kI) {
      layers_[static_cast<size_t>(l)].active = true;
      ++n_active;
    }
  }
  if (n_active == 0) return false;

  constexpr size_t kLayerWBytes = kW13Bytes + kW2Bytes;
  w_slab_   = ctx.alloc_shared_buffer(static_cast<size_t>(n_active) * kLayerWBytes);
  d_w13_sc_ = ctx.alloc_buffer(static_cast<size_t>(n_active) * kW13ScCount * sizeof(float), true, false);
  d_w2_sc_  = ctx.alloc_buffer(static_cast<size_t>(n_active) * kW2ScCount * sizeof(float), true, false);

  const size_t max_elems = static_cast<size_t>(kD) * static_cast<size_t>(kI);
  htr::HrxBuffer d_tmp_bf16 = ctx.alloc_buffer(max_elems * sizeof(uint16_t), true, false);
  // Reusable AoS bounce buffer when GPU dense weights were repacked in-place to Wave32-SoA.
  const size_t max_qw_bytes = static_cast<size_t>(kD / 16) * static_cast<size_t>(kI / 16) * 160u;
  htr::HrxBuffer d_tmp_aos_qw = ctx.alloc_buffer(max_qw_bytes, true, false);
  std::vector<uint16_t> h_bf16(max_elems);
  auto dequant_sh_linear = [&](const HtrW11Linear& w, int M_out, int K_in) {
    const htr::HrxBuffer* qw_src = &w.qweight;
    if (w.is_soa) {
      unrepack_wave32_soa_to_aos(static_cast<const uint32_t*>(w.qweight.host_ptr()),
                                 static_cast<uint32_t*>(d_tmp_aos_qw.host_ptr()),
                                 static_cast<uint32_t>(M_out / 16),
                                 static_cast<uint32_t>(K_in / 16), w.k4);
      qw_src = &d_tmp_aos_qw;
    }
    htr.dequant_linear_bf16(ctx, d_tmp_bf16, *qw_src, 0, w.scales, 0,
                            w.su, 0, w.sv, 0, M_out, K_in, w.k4);
    ctx.sync();
    ctx.copy_d2h(d_tmp_bf16, 0, h_bf16.data(), max_elems * sizeof(uint16_t));
  };
  std::vector<int8_t> h_w13(kW13Bytes);
  std::vector<int8_t> h_w2(kW2Bytes);
  std::vector<float> h_w13_sc(kW13ScCount);
  std::vector<float> h_w2_sc(kW2ScCount);

  constexpr int kPackThreads = 16;
  size_t w_off = 0;
  size_t sc13_off = 0;
  size_t sc2_off = 0;
  for (int l = 0; l < n_layers; ++l) {
    auto& lm = layers_[static_cast<size_t>(l)];
    if (!lm.active) continue;
    const auto& lw = weights.layer(l);

    std::memset(h_w13.data(), 0, h_w13.size());
    std::memset(h_w2.data(), 0, h_w2.size());

    // 1) sh_w1 [2304, 5120] -> ng = j (0..2303)
    dequant_sh_linear(lw.sh_w1, kI, kD);
    quant_pack_rowmajor_k128(h_w13.data(), h_w13_sc.data(), h_bf16.data(), kI, kD,
                             kPackThreads, [](int n) { return n; });

    // 2) sh_w3 [2304, 5120] -> n<2048: ng=n+3072 (+196608 B), n>=2048: ng=n+512 (+16384 B)
    dequant_sh_linear(lw.sh_w3, kI, kD);
    quant_pack_rowmajor_k128(h_w13.data(), h_w13_sc.data() + kI, h_bf16.data(), kI, kD,
                             kPackThreads, [](int n) { return (n < 2048) ? (n + 3072) : (n + 512); });

    // 3) sh_w2 [5120, 2304] -> ng = n (0..5119)
    dequant_sh_linear(lw.sh_w2, kD, kI);
    quant_pack_rowmajor_k128(h_w2.data(), h_w2_sc.data(), h_bf16.data(), kD, kI,
                             kPackThreads, [](int n) { return n; });

    lm.w13_off = w_off;
    ctx.copy_h2d(h_w13.data(), w_slab_, lm.w13_off, kW13Bytes);
    w_off += kW13Bytes;

    lm.w2_off = w_off;
    ctx.copy_h2d(h_w2.data(), w_slab_, lm.w2_off, kW2Bytes);
    w_off += kW2Bytes;

    lm.w13_sc_off = sc13_off;
    ctx.copy_h2d(h_w13_sc.data(), d_w13_sc_, lm.w13_sc_off, kW13ScCount * sizeof(float));
    sc13_off += kW13ScCount * sizeof(float);

    lm.w2_sc_off = sc2_off;
    ctx.copy_h2d(h_w2_sc.data(), d_w2_sc_, lm.w2_sc_off, kW2ScCount * sizeof(float));
    sc2_off += kW2ScCount * sizeof(float);
  }
  ctx.sync();

  const int max_mblks = (max_tokens + 511) / 512;
  max_T_pad_ = max_mblks * 512;
  d_lhs_5120_ = ctx.alloc_shared_buffer(static_cast<size_t>(max_mblks) * kLhs13BlkBytes);
  d_x_sc_     = ctx.alloc_shared_buffer(static_cast<size_t>(max_T_pad_) * sizeof(float));
  d_out_13_   = ctx.alloc_shared_buffer(static_cast<size_t>(max_mblks) * kOutBlkBytes);
  d_lhs_2304_ = ctx.alloc_shared_buffer(static_cast<size_t>(max_mblks) * kLhs2BlkBytes);
  d_act_sc_   = ctx.alloc_shared_buffer(static_cast<size_t>(max_T_pad_) * sizeof(float));
  d_out_y_    = ctx.alloc_shared_buffer(static_cast<size_t>(max_mblks) * kOutBlkBytes);
  // Step 7D: pre-fault 225 MiB UMA activation buffers so ch1 avoids ~100 ms first-touch faults.
  for (auto* b : {&d_lhs_5120_, &d_x_sc_, &d_out_13_, &d_lhs_2304_, &d_act_sc_, &d_out_y_}) {
    if (b->host_ptr() && b->size() > 0) std::memset(b->host_ptr(), 0, b->size());
  }

  ready_ = true;
  // Step 8C: Single T=512 XDNA2 warmup to wake firmware/clocks & fault driver page tables at load time.
  if (n_active > 0) {
    const auto& lm0 = layers_[0];
    const uint32_t wu_T = 512u;
    ctx.gpu_to_npu_handoff();
    hrx_buffer_ref_t w1[3] = {
        {d_lhs_5120_.handle(), 0, kLhs13BlkBytes},
        {w_slab_.handle(), lm0.w13_off, kW13Bytes},
        {d_out_13_.handle(), 0, kOutBlkBytes},
    };
    ctx.dispatch_npu(mod_w13_, "i8_pf512_128_5120x5120", 1u, 1u, 1u, w1, 3, nullptr, 0);
    ctx.flush_npu();
    ctx.npu_to_q2_handoff();
    hrx_buffer_ref_t w13sc_ref{d_w13_sc_.handle(), lm0.w13_sc_off, kW13ScCount * sizeof(float)};
    hrx_buffer_ref_t srefs[5] = {
        d_out_13_.ref(), d_x_sc_.ref(), w13sc_ref, d_lhs_2304_.ref(), d_act_sc_.ref(),
    };
    ctx.dispatch_q2(mod_gpu_, "dsv41_fullbox_swiglu_pack_2304_i16_to_i8",
                    32u, 1u, 1u, srefs, 5, &wu_T, sizeof(wu_T), 256u, 1u, 1u);
    ctx.q2_to_npu_handoff();
    hrx_buffer_ref_t w2[3] = {
        {d_lhs_2304_.handle(), 0, kLhs2BlkBytes},
        {w_slab_.handle(), lm0.w2_off, kW2Bytes},
        {d_out_y_.handle(), 0, kOutBlkBytes},
    };
    ctx.dispatch_npu(mod_w2_, "i8_pf512_128_5120x2304", 1u, 1u, 1u, w2, 3, nullptr, 0);
    ctx.flush_npu();
    ctx.sync_npu();
    ctx.sync();
  }
  keep_.start();
  const double act_mib = static_cast<double>(
      static_cast<size_t>(max_mblks) * (kLhs13BlkBytes + kLhs2BlkBytes + 2ULL * kOutBlkBytes) +
      2ULL * static_cast<size_t>(max_T_pad_) * sizeof(float)) / (1024.0 * 1024.0);
  const double init_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[NPU ShExp] READY (XDNA2 8-col K128_VSW, zero-CPU-sync Q1->NPU->Q2->NPU->Q1): "
              "%d layers (%.1f MiB W + %.1f MiB UMA act for max_T=%d) in %.2f s\n",
              n_active, static_cast<double>(w_off) / (1024.0 * 1024.0), act_mib, max_T_pad_, init_s);
  return true;
}

void Dsv41NpuSharedExpert::launch_async(int layer_idx, const htr::HrxBuffer& x_bf16, int T) {
  if (!can_run(layer_idx, T)) return;
  keep_.used();
  ++launches_;
  const int m_blks = (T + 511) / 512;
  const auto& lm = layers_[static_cast<size_t>(layer_idx)];
  const uint32_t T_u32 = static_cast<uint32_t>(T);

  // 1) GPU Q1: pack x_bf16 -> INT8 K128_VSW
  hrx_buffer_ref_t prefs[3] = {x_bf16.ref(), d_lhs_5120_.ref(), d_x_sc_.ref()};
  ctx_->dispatch(mod_gpu_, "dsv41_fullbox_pack_x_5120_bf16",
                 static_cast<uint32_t>(m_blks * 32), 1u, 1u,
                 prefs, 3, &T_u32, sizeof(T_u32), 256u, 1u, 1u);

  // 2) GPU Q1 -> NPU W13 (5120x5120)
  ctx_->gpu_to_npu_handoff();
  for (int mb = 0; mb < m_blks; ++mb) {
    hrx_buffer_ref_t refs[3] = {
        {d_lhs_5120_.handle(), static_cast<size_t>(mb) * kLhs13BlkBytes, kLhs13BlkBytes},
        {w_slab_.handle(), lm.w13_off, kW13Bytes},
        {d_out_13_.handle(), static_cast<size_t>(mb) * kOutBlkBytes, kOutBlkBytes},
    };
    ctx_->dispatch_npu(mod_w13_, "i8_pf512_128_5120x5120", 1u, 1u, 1u, refs, 3, nullptr, 0);
  }
  ctx_->flush_npu();

  // 3) NPU W13 -> GPU Q2 SwiGLU+pack -> NPU W2 (5120x2304)
  ctx_->npu_to_q2_handoff();
  hrx_buffer_ref_t w13sc_ref{d_w13_sc_.handle(), lm.w13_sc_off, kW13ScCount * sizeof(float)};
  hrx_buffer_ref_t srefs[5] = {
      d_out_13_.ref(), d_x_sc_.ref(), w13sc_ref, d_lhs_2304_.ref(), d_act_sc_.ref(),
  };
  ctx_->dispatch_q2(mod_gpu_, "dsv41_fullbox_swiglu_pack_2304_i16_to_i8",
                    static_cast<uint32_t>(m_blks * 32), 1u, 1u,
                    srefs, 5, &T_u32, sizeof(T_u32), 256u, 1u, 1u);
  ctx_->q2_to_npu_handoff();
  for (int mb = 0; mb < m_blks; ++mb) {
    hrx_buffer_ref_t refs2[3] = {
        {d_lhs_2304_.handle(), static_cast<size_t>(mb) * kLhs2BlkBytes, kLhs2BlkBytes},
        {w_slab_.handle(), lm.w2_off, kW2Bytes},
        {d_out_y_.handle(), static_cast<size_t>(mb) * kOutBlkBytes, kOutBlkBytes},
    };
    ctx_->dispatch_npu(mod_w2_, "i8_pf512_128_5120x2304", 1u, 1u, 1u, refs2, 3, nullptr, 0);
  }
  ctx_->flush_npu();
  inflight_ = true;
}

void Dsv41NpuSharedExpert::wait_and_add(int layer_idx, const htr::HrxBuffer& ffn_acc_f32, int T) {
  if (!inflight_ || !can_run(layer_idx, T)) return;
  const auto& lm = layers_[static_cast<size_t>(layer_idx)];
  const uint32_t T_u32 = static_cast<uint32_t>(T);

  ctx_->npu_to_gpu_handoff();
  hrx_buffer_ref_t w2sc_ref{d_w2_sc_.handle(), lm.w2_sc_off, kW2ScCount * sizeof(float)};
  hrx_buffer_ref_t urefs[4] = {
      d_out_y_.ref(), d_act_sc_.ref(), w2sc_ref, ffn_acc_f32.ref(),
  };
  ctx_->dispatch(mod_gpu_, "dsv41_fullbox_unpack_y_5120_add_f32",
                 static_cast<uint32_t>(T), static_cast<uint32_t>(kNPasses), 1u,
                 urefs, 4, &T_u32, sizeof(T_u32), 256u, 1u, 1u);
  inflight_ = false;
}

void Dsv41NpuSharedExpert::wait_npu_done() {
  if (!ready_) return;
  ctx_->sync_npu();
  inflight_ = false;
}

}  // namespace dsv41
