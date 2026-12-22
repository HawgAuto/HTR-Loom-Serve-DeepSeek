#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "dsv41_config.hpp"
#include "dsv41_npu_shared.hpp"
#include "dsv41_ops_hrx.hpp"
#include "dsv41_weights.hpp"
#include "hrx_ctx.hpp"
#include "htr_w11_kernels.hpp"

using namespace dsv41;

static inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t rb = (u >> 16) & 1u;
  u += 0x7FFFu + rb;
  return static_cast<uint16_t>(u >> 16);
}

static double cosine_sim(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double x = a[i], y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if (na <= 0.0 || nb <= 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const char* env_m = std::getenv("DSV41_MODEL_DIR");
  if (!env_m || !*env_m) env_m = std::getenv("HTR_MODEL_DIR");
  std::string model_dir = (env_m && *env_m) ? env_m : "models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW";
  std::string kernel_dir = "build";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--kernel-dir" && i + 1 < argc) kernel_dir = argv[++i];
  }

  htr::HrxOptions hopts;
  hopts.enable_npu = true;
  auto ctx = htr::HrxContext::create(hopts);
  std::printf("[test_npu_sh] gpu=%s npu=%d(%s) q2=%d\n",
              ctx.gpu_name().c_str(), ctx.has_npu() ? 1 : 0,
              ctx.npu_name().c_str(), ctx.has_q2() ? 1 : 0);

  Dsv41OpsHrx ops;
  ops.init(ctx, kernel_dir + "/dsv41_ops.hsaco");
  HtrW11Kernels htr;
  htr.init(ctx, kernel_dir);
  htr.enable_wmma_prefill(ctx, kernel_dir + "/dsv41_ops.hsaco");

  Dsv41Weights weights;
  weights.load(ctx, model_dir, /*num_threads=*/8, /*load_layers=*/1, /*load_head=*/false,
               /*load_dspark=*/false);

  const int max_T = 4096;
  Dsv41NpuSharedExpert npu_sh;
  if (!npu_sh.init(ctx, kernel_dir, weights, htr, max_T, /*num_layers_npu=*/1)) {
    std::printf("[FAIL] Dsv41NpuSharedExpert::init failed\n");
    return 1;
  }

  constexpr int D = Config::HIDDEN_SIZE;
  constexpr int I = Config::MOE_INTER_SIZE;
  auto b_x    = ctx.alloc_buffer(size_t(max_T) * D * 2, true, false);
  auto b_gate = ctx.alloc_buffer(size_t(max_T) * I * 4, true, false);
  auto b_up   = ctx.alloc_buffer(size_t(max_T) * I * 4, true, false);
  auto b_mid  = ctx.alloc_buffer(size_t(max_T) * I * 2, true, false);
  auto b_ref  = ctx.alloc_buffer(size_t(max_T) * D * 4, true, false);
  auto b_got  = ctx.alloc_buffer(size_t(max_T) * D * 4, true, false);
  auto b_sx   = ctx.alloc_buffer(size_t(max_T) * D * 2, true, false);
  auto b_sy   = ctx.alloc_buffer(size_t(max_T) * I * 2, true, false);

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<uint16_t> hx(size_t(max_T) * D);
  for (auto& v : hx) v = f32_to_bf16(dist(rng));
  ctx.copy_h2d(hx.data(), b_x, 0, hx.size() * 2);

  std::vector<float> hinit(size_t(max_T) * D);
  for (auto& v : hinit) v = dist(rng) * 0.25f;

  const auto& lw = weights.layer(0);
  int fails = 0;
  for (int T : {256, 512, 1024, 4096}) {
    const size_t n = size_t(T) * D;
    // GPU reference
    htr.dense_linear(ctx, b_gate, 0, b_x, 0, lw.sh_w1, b_sx, b_sy, T, false);
    htr.dense_linear(ctx, b_up,   0, b_x, 0, lw.sh_w3, b_sx, b_sy, T, false);
    ops.swiglu_bf16(ctx, b_mid, b_gate, b_up, nullptr, T, I, Config::SWIGLU_LIMIT);
    htr.dense_linear(ctx, b_ref,  0, b_mid, 0, lw.sh_w2, b_sx, b_sy, T, false);
    ctx.sync();

    std::vector<float> ref(n), got(n);
    ctx.copy_d2h(b_ref, 0, ref.data(), n * 4);

    // Zeroed acc test
    std::memset(b_got.host_ptr(), 0, n * 4);
    npu_sh.launch_async(0, b_x, T);
    npu_sh.wait_and_add(0, b_got, T);
    ctx.sync();
    ctx.copy_d2h(b_got, 0, got.data(), n * 4);

    double cos0 = cosine_sim(got.data(), ref.data(), n);
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
      double d = std::fabs(double(got[i]) - double(ref[i]));
      if (d > max_abs) max_abs = d;
    }

    // Add-in-place test: init + npu == init + ref
    ctx.copy_h2d(hinit.data(), b_got, 0, n * 4);
    auto t0 = std::chrono::steady_clock::now();
    npu_sh.launch_async(0, b_x, T);
    npu_sh.wait_and_add(0, b_got, T);
    ctx.sync();
    double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    ctx.copy_d2h(b_got, 0, got.data(), n * 4);
    std::vector<float> ref_add(n);
    for (size_t i = 0; i < n; ++i) ref_add[i] = ref[i] + hinit[i];
    double cos_add = cosine_sim(got.data(), ref_add.data(), n);

    bool ok = (cos0 >= 0.995 && cos_add >= 0.995);
    if (!ok) ++fails;
    std::printf("[T=%4d] cos=%.6f cos_add=%.6f max_abs=%.4f npu_ms=%.2f %s\n",
                T, cos0, cos_add, max_abs, ms, ok ? "PASS" : "FAIL");
  }

  std::printf("TOTAL FAILS: %d\n", fails);
  return fails ? 1 : 0;
}
