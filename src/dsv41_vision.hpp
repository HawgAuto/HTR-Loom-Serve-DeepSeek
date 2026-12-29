#pragma once

#include "dsv41_config.hpp"
#include "dsv41_ops_hrx.hpp"
#include "hrx_ctx.hpp"
#include "safetensors.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

// Token types matching DeepSeek-V4.1 inference/image_processor.py
enum class VlTokenType : int8_t {
  Text = -1,
  ImageStart = 0,
  Image = 1,
  ImageNewLine = 2,
  ImageEnd = 3,
};

struct VisionImageSource {
  std::string url;         // data:image/...;base64,..., http(s)://..., file://... or a local path
  std::string base64_data; // optional raw base64 payload (Anthropic source.data)
};

struct EncodedVisionImage {
  int n_vit_h = 0;
  int n_vit_w = 0;
  int n_llm_h = 0;
  int n_llm_w = 0;
  std::vector<int8_t> token_types;  // length = n_llm_h * (n_llm_w + 1) + 2
  std::vector<uint16_t> embeddings; // BF16 [n_llm_h * n_llm_w, HIDDEN_SIZE] (aligner rows in reading order)
};

// Prepared patch grid (CPU output before GPU ViT + Aligner).
struct PreparedVisionPatches {
  int n_vit_h = 0;
  int n_vit_w = 0;
  int n_llm_h = 0;
  int n_llm_w = 0;
  std::vector<uint16_t> patches_pad; // BF16 [n_vit_h * n_vit_w, VISION_PATCH_DIM_PAD (640)]
  std::vector<int8_t> token_types;
};

// DeepSeek-V4.1 vision tower (32-layer ViT + 3x3 aligner).
// By default unquantized/vision.safetensors (926 MiB) is loaded when a request contains images and
// freed afterwards. resident=true (--vision-resident) keeps it loaded.
class Dsv41Vision {
 public:
  Dsv41Vision() = default;
  ~Dsv41Vision();

  Dsv41Vision(const Dsv41Vision&) = delete;
  Dsv41Vision& operator=(const Dsv41Vision&) = delete;

  bool init(const htr::HrxContext& ctx,
            const std::string& model_dir,
            const std::string& kernel_dir,
            bool resident = false);

  bool ready() const { return ready_; }
  bool is_resident() const { return resident_; }

  // Runtime configurable max image tokens (default 1024; matches --vision-max-tokens).
  static void set_max_image_tokens(int n);
  static int max_image_tokens();

  // Pure CPU decode + resize + pad + BF16 patch extraction (matches inference/image_processor.py).
  static PreparedVisionPatches preprocess_image_bytes(const uint8_t* bytes, size_t len);
  static PreparedVisionPatches preprocess_source(const VisionImageSource& src);

  // Encode one or more pre-extracted patch grids through ViT (32L) + 3x3 Aligner on GPU.
  // In on-demand mode, weights are loaded once for the whole vector and freed before returning.
  std::vector<EncodedVisionImage> encode_patches_batch(
      const Dsv41OpsHrx& ops,
      const std::vector<PreparedVisionPatches>& batch,
      std::atomic<bool>* cancelled = nullptr);

  // Convenience: decode + preprocess + encode a list of image sources in one on-demand load.
  std::vector<EncodedVisionImage> encode_sources(
      const Dsv41OpsHrx& ops,
      const std::vector<VisionImageSource>& sources);

 private:
  struct BlockWeights {
    htr::HrxBuffer norm1;
    htr::HrxBuffer wqkv_w;
    htr::HrxBuffer wqkv_b;
    htr::HrxBuffer wo_w;
    htr::HrxBuffer wo_b;
    htr::HrxBuffer norm2;
    htr::HrxBuffer mlp_w1;
    htr::HrxBuffer mlp_w2;
  };

  struct GpuWeights {
    htr::HrxBuffer patch_w_pad; // BF16 [1024, 640] (588 real cols + 52 zero cols)
    htr::HrxBuffer patch_b;     // BF16 [1024]
    std::vector<BlockWeights> blocks;
    htr::HrxBuffer norm;        // BF16 [1024]
    htr::HrxBuffer align_w1_w;  // BF16 [5120, 9216]
    htr::HrxBuffer align_w1_b;  // BF16 [5120]
    htr::HrxBuffer align_w2_w;  // BF16 [5120, 5120]
    htr::HrxBuffer align_w2_b;  // BF16 [5120]
    bool loaded = false;

    void reset() {
      patch_w_pad.reset();
      patch_b.reset();
      blocks.clear();
      norm.reset();
      align_w1_w.reset();
      align_w1_b.reset();
      align_w2_w.reset();
      align_w2_b.reset();
      loaded = false;
    }
  };

  void load_gpu_weights(GpuWeights& dst) const;
  EncodedVisionImage run_single_gpu(const Dsv41OpsHrx& ops,
                                    const GpuWeights& w,
                                    const PreparedVisionPatches& prep,
                                    std::atomic<bool>* cancelled = nullptr) const;

  const htr::HrxContext* ctx_ = nullptr;
  std::string vision_sf_path_;
  htr::HrxModule mod_vision_;
  GpuWeights resident_weights_;
  bool resident_ = false;
  bool ready_ = false;
};

}  // namespace dsv41
