#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "dsv41_weights.hpp"
#include "hrx_ctx.hpp"
#include "htr_w11_kernels.hpp"

namespace dsv41 {

// Zero-CPU-sync XDNA2 8-col NPU shared-expert offload for DeepSeek-V4.1-Flash (L0..L19).
// Pipeline per layer (overlapped with GPU router_topk + routed MoE):
//   GPU Q1: dsv41_fullbox_pack_x_5120_bf16
//   -> HW semaphore (gpu_to_npu)
//   NPU:    i8_pf512_128_5120x5120 (sh_w1 + sh_w3 packed in N=5120)
//   -> HW semaphore (npu_to_q2)
//   GPU Q2: dsv41_fullbox_swiglu_pack_2304_i16_to_i8
//   -> HW semaphore (q2_to_npu)
//   NPU:    i8_pf512_128_5120x2304 (sh_w2)
//   -> HW semaphore (npu_to_gpu, waited in wait_and_add)
//   GPU Q1: dsv41_fullbox_unpack_y_5120_add_f32 (adds directly into FP32 ffn_acc_f32)
class Dsv41NpuSharedExpert {
 public:
  Dsv41NpuSharedExpert() = default;
  ~Dsv41NpuSharedExpert() = default;

  Dsv41NpuSharedExpert(const Dsv41NpuSharedExpert&) = delete;
  Dsv41NpuSharedExpert& operator=(const Dsv41NpuSharedExpert&) = delete;

  bool init(const htr::HrxContext& ctx, const std::string& kernel_dir,
            const Dsv41Weights& weights, const HtrW11Kernels& htr,
            int max_tokens, int num_layers_npu = 20);

  bool ready() const { return ready_; }
  int num_layers() const { return static_cast<int>(layers_.size()); }
  int max_tokens() const { return max_T_pad_; }

  bool can_run(int layer_idx, int T) const {
    return ready_ && layer_idx >= 0 && layer_idx < static_cast<int>(layers_.size()) &&
           layers_[static_cast<size_t>(layer_idx)].active &&
           T > 0 && T <= max_T_pad_;
  }

  void launch_async(int layer_idx, const htr::HrxBuffer& x_bf16, int T);
  void wait_and_add(int layer_idx, const htr::HrxBuffer& ffn_acc_f32, int T);
  void wait_npu_done();

 private:
  struct LayerMeta {
    bool active = false;
    size_t w13_off = 0;
    size_t w2_off = 0;
    size_t w13_sc_off = 0;
    size_t w2_sc_off = 0;
  };

  const htr::HrxContext* ctx_ = nullptr;
  htr::HrxModule mod_gpu_;
  htr::HrxModule mod_w13_;
  htr::HrxModule mod_w2_;

  htr::HrxBuffer w_slab_;
  htr::HrxBuffer d_w13_sc_;
  htr::HrxBuffer d_w2_sc_;

  htr::HrxBuffer d_lhs_5120_;
  htr::HrxBuffer d_x_sc_;
  htr::HrxBuffer d_out_13_;
  htr::HrxBuffer d_lhs_2304_;
  htr::HrxBuffer d_act_sc_;
  htr::HrxBuffer d_out_y_;

  std::vector<LayerMeta> layers_;
  int max_T_pad_ = 0;
  bool ready_ = false;
  bool inflight_ = false;
};

}  // namespace dsv41
