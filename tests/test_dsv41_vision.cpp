#include "dsv41_vision.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

static uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}

static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s MODEL_DIR KERNEL_DIR OUT_BIN [IMAGE]\n", argv[0]);
    return 2;
  }
  const std::string model_dir = argv[1];
  const std::string kernel_dir = argv[2];
  const std::string out_path = argv[3];
  const std::string img_path = (argc > 4) ? argv[4] : "";

  auto ctx = htr::HrxContext::create();
  dsv41::Dsv41OpsHrx ops;
  ops.init(ctx, kernel_dir + "/dsv41_ops.hsaco");

  dsv41::Dsv41Vision vis;
  if (!vis.init(ctx, model_dir, kernel_dir, /*resident=*/false)) {
    std::fprintf(stderr, "FAIL: Dsv41Vision::init failed\n");
    return 1;
  }

  // Test 1: Deterministic non-square synthetic patch grid (n_vit_h=8, n_vit_w=11 -> exercises pad + 3x3 unfold).
  dsv41::PreparedVisionPatches prep;
  prep.n_vit_h = 8;
  prep.n_vit_w = 11;
  prep.n_llm_h = (8 + 2) / 3;   // 3
  prep.n_llm_w = (11 + 2) / 3;  // 4
  const int N = prep.n_vit_h * prep.n_vit_w;
  prep.patches_pad.assign(static_cast<size_t>(N) * dsv41::Config::VISION_PATCH_DIM_PAD, 0u);
  for (int p = 0; p < N; ++p) {
    for (int d = 0; d < dsv41::Config::VISION_PATCH_DIM; ++d) {
      float v = std::sin(static_cast<float>(p * 13 + d * 7) * 0.01f);
      prep.patches_pad[static_cast<size_t>(p) * dsv41::Config::VISION_PATCH_DIM_PAD + d] = f32_to_bf16(v);
    }
  }

  auto t0 = std::chrono::steady_clock::now();
  auto res = vis.encode_patches_batch(ops, {prep});
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const auto& e = res[0];
  double sum_sq = 0.0;
  int n_nonfinite = 0;
  for (uint16_t b : e.embeddings) {
    float f = bf16_to_f32(b);
    if (!std::isfinite(f)) ++n_nonfinite;
    else sum_sq += static_cast<double>(f) * f;
  }
  std::printf("[Test1 synthetic 8x11 -> 3x4] on-demand total=%.1f ms | elems=%zu | rms=%.6f | nonfinite=%d\n",
              ms, e.embeddings.size(), std::sqrt(sum_sq / e.embeddings.size()), n_nonfinite);

  std::ofstream ofs(out_path, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(e.embeddings.data()),
            static_cast<std::streamsize>(e.embeddings.size() * sizeof(uint16_t)));
  ofs.close();

  // Optional Test 2: Real image file end-to-end (stb_image + bicubic pad + GPU ViT + Aligner).
  if (!img_path.empty()) {
    auto t1 = std::chrono::steady_clock::now();
    dsv41::VisionImageSource src;
    src.url = img_path;
    auto r2 = vis.encode_sources(ops, {src});
    double ms2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    double sq2 = 0.0;
    int nf2 = 0;
    for (uint16_t b : r2[0].embeddings) {
      float f = bf16_to_f32(b);
      if (!std::isfinite(f)) ++nf2;
      else sq2 += static_cast<double>(f) * f;
    }
    std::ofstream img(out_path + ".image", std::ios::binary);
    img.write(reinterpret_cast<const char*>(r2[0].embeddings.data()),
              static_cast<std::streamsize>(r2[0].embeddings.size() * sizeof(uint16_t)));
    n_nonfinite += nf2;
    std::printf("[Test2 real image %s] vit=%dx%d llm=%dx%d tokens=%zu | on-demand total=%.1f ms | rms=%.6f | nonfinite=%d\n",
                img_path.c_str(), r2[0].n_vit_h, r2[0].n_vit_w, r2[0].n_llm_h, r2[0].n_llm_w,
                r2[0].token_types.size(), ms2, std::sqrt(sq2 / r2[0].embeddings.size()), nf2);
  }
  return (n_nonfinite == 0) ? 0 : 1;
}
