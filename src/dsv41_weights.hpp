#pragma once

#include "dsv41_config.hpp"
#include "hrx_ctx.hpp"
#include "htr_w11_kernels.hpp"
#include "safetensors.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace dsv41 {

struct Dsv41LayerWeights {
  // Dense attention (HTR-W1.1)
  HtrW11Linear wq_a;              // [1280, 5120]
  HtrW11Linear wq_b;              // [32768, 1280]
  HtrW11Linear wkv;               // [512, 5120]
  HtrW11Linear wo_a[Config::O_GROUPS]; // 8 x [1024, 4096]
  HtrW11Woa8Packed wo_a_packed;
  HtrW11Linear wo_b;              // [5120, 8192]

  // Shared expert (HTR-W1.1)
  HtrW11Linear sh_w1;             // [2304, 5120]
  HtrW11Linear sh_w2;             // [5120, 2304]
  HtrW11Linear sh_w3;             // [2304, 5120]

  // Routed MoE (HTR-W1.1 flat pools)
  HtrW11MoeLayer moe;

  // Norms & sinks
  htr::HrxBuffer attn_norm;       // BF16 [5120]
  htr::HrxBuffer ffn_norm;        // BF16 [5120]
  htr::HrxBuffer q_norm;          // BF16 [1280]
  htr::HrxBuffer kv_norm;         // BF16 [512]
  htr::HrxBuffer attn_sink;       // F32  [64]

  // mHC (exact F32)
  htr::HrxBuffer hc_attn_base;    // F32 [24]
  htr::HrxBuffer hc_attn_scale;   // F32 [3]
  htr::HrxBuffer hc_attn_fn;      // F32 [24, 20480]
  htr::HrxBuffer hc_ffn_base;     // F32 [24]
  htr::HrxBuffer hc_ffn_scale;    // F32 [3]
  htr::HrxBuffer hc_ffn_fn;       // F32 [24, 20480]

  // Router
  htr::HrxBuffer gate_w;          // BF16 [384, 5120]
  htr::HrxBuffer gate_bias;       // F32  [384]
  htr::HrxBuffer gate_bias_vl;    // F32  [384] (vision-token routing bias, optional 60 KiB total)

  // Engram (layers 1 & 14)
  bool has_engram = false;
  HtrW11Linear eng_wkv;           // [25600, 6144] K5
  htr::HrxBuffer eng_xk_w;        // F32 [4, 5120] = pre-fused bf16(q_w) * bf16(k_w)

  // Compressor (layers 2, 8, 14 cr=2; layer 20 cr=1)
  bool has_compressor = false;
  htr::HrxBuffer comp_norm;       // BF16 [512]
  htr::HrxBuffer comp_wkv;        // BF16 [512, 5120]
  htr::HrxBuffer comp_wgate;      // BF16 [512, 5120] (only cr > 1)

  // Indexer (layers 2, 8, 14, 20 with wk+k_norm; layers 24, 28, 32, 36 query-only)
  bool has_indexer = false;
  bool has_indexer_kv = false;
  htr::HrxBuffer idx_wq_b_bf16;   // BF16 [4096, 1280] (dequantized from F8_E4M3+E8M0 32x32 once at boot)
  htr::HrxBuffer idx_weights_proj;// BF16 [32, 5120]
  htr::HrxBuffer idx_wk;          // BF16 [128, 512]
  htr::HrxBuffer idx_k_norm;      // BF16 [128]
};

struct Dsv41DSparkLayerWeights {
  // Dense attention (HTR-W1.1: wq_a/wkv/wo_b K4, wq_b/wo_a.g0..7 K3)
  HtrW11Linear wq_a;                   // [1280, 5120]
  HtrW11Linear wq_b;                   // [32768, 1280]
  HtrW11Linear wkv;                    // [512, 5120]
  HtrW11Linear wo_a[Config::O_GROUPS]; // 8 x [1024, 4096]
  HtrW11Woa8Packed wo_a_packed;
  HtrW11Linear wo_b;                   // [5120, 8192]

  // Shared expert (HTR-W1.1 K4)
  HtrW11Linear sh_w1;                  // [2304, 5120]
  HtrW11Linear sh_w2;                  // [5120, 2304]
  HtrW11Linear sh_w3;                  // [2304, 5120]

  // Routed MoE (128 experts, w13 shared_layer_su=true, w2 shared_layer_su=false)
  HtrW11MoeLayer moe;

  // Norms & sinks
  htr::HrxBuffer attn_norm;            // BF16 [5120]
  htr::HrxBuffer ffn_norm;             // BF16 [5120]
  htr::HrxBuffer q_norm;               // BF16 [1280]
  htr::HrxBuffer kv_norm;              // BF16 [512]
  htr::HrxBuffer attn_sink;            // F32  [64]

  // mHC (exact F32)
  htr::HrxBuffer hc_attn_base;         // F32 [24]
  htr::HrxBuffer hc_attn_scale;        // F32 [3]
  htr::HrxBuffer hc_attn_fn;           // F32 [24, 20480]
  htr::HrxBuffer hc_ffn_base;          // F32 [24]
  htr::HrxBuffer hc_ffn_scale;         // F32 [3]
  htr::HrxBuffer hc_ffn_fn;            // F32 [24, 20480]

  // Router
  htr::HrxBuffer gate_w;               // BF16 [128, 5120]
  htr::HrxBuffer gate_bias;            // F32  [128]
};

struct Dsv41DSparkWeights {
  bool loaded = false;
  HtrW11Linear main_proj;              // [5120, 15360] K4 (3 * HIDDEN_SIZE from layers {37,38,39})
  htr::HrxBuffer main_norm;            // BF16 [5120]
  std::array<Dsv41DSparkLayerWeights, Config::NUM_DRAFT_LAYERS> layers;
  htr::HrxBuffer final_norm;           // BF16 [5120] (mtp.2.norm.weight)
  htr::HrxBuffer markov_embed;         // BF16 [129280, 256]
  htr::HrxBuffer markov_head;          // BF16 [129280, 256]
  htr::HrxBuffer conf_proj;            // BF16 [1, 5376] (5120 + 256)
  uint64_t resident_bytes = 0;
};

// Direct-mapped bounded host pread cache for embed.weight (<= 16 MiB, zero 1.23 GiB GPU alloc).
class EmbedRowCache {
 public:
  EmbedRowCache() = default;
  ~EmbedRowCache();
  EmbedRowCache(const EmbedRowCache&) = delete;
  EmbedRowCache& operator=(const EmbedRowCache&) = delete;

  void open(const std::string& shard_path, uint64_t file_offset, int vocab_size, int hidden_size);
  void gather_bf16(const int32_t* token_ids, int T, uint16_t* dst_bf16) const;
  void gather_hc_bf16(const int32_t* token_ids, int T, int hc_mult, uint16_t* dst_h_bf16) const;
  size_t cache_bytes() const { return cache_bytes_; }
  bool is_resident() const { return full_resident_; }
  void close();

 private:
  int fd_ = -1;
  uint64_t base_offset_ = 0;
  int vocab_size_ = 0;
  int hidden_size_ = 0;
  size_t row_bytes_ = 0;
  static constexpr int kSlots = 1638;     // Default 16.0 MiB direct-mapped SSD cache (DSV41_EMBED_SLOTS)
  static constexpr int kHotSlots = 8192;  // Default 80.0 MiB lock-free Top-8K BF16 hot cache (DSV41_EMBED_HOT_SLOTS)
  mutable std::mutex mu_;
  mutable std::vector<int32_t> tags_;
  mutable std::vector<uint8_t> data_;
  std::vector<int32_t> hot_id_to_slot_;
  std::vector<uint8_t> hot_data_;
  int hot_count_ = 0;
  size_t cache_bytes_ = 0;
  bool full_resident_ = false;
};

struct MoePrescanInfo {
  uint64_t routed_moe_qw_bytes = 0;
  uint64_t routed_moe_meta_bytes = 0;
  uint32_t w13_k4_mask = 0;
  uint32_t w2_k4_mask = 0;
  std::array<uint32_t, 32> w13_k4_hist{};
  std::array<uint32_t, 32> w2_k4_hist{};
  std::array<uint8_t, Config::NUM_LAYERS> layer_pool_id{}; // 0 = K3/K3 (Pool A), 1 = K3/K4 (Pool B)
  int num_layers = 0;
  int experts_per_layer = 0;
  bool is_k3p = false;
};

class Dsv41Weights {
 public:
  Dsv41Weights() = default;

  // Streams all text-only weights (skips vision.safetensors & keeps embed.weight in 15 MiB host cache)
  // directly into GPU-mapped HrxBuffers via parallel pread + POSIX_FADV_DONTNEED.
  // If load_layers > 0 and < 40, loads only [0..load_layers-1] (useful for fast layer tests).
  // If load_dspark=true, also loads draft/mtp_00..02.safetensors (~3.55 GiB).
  // Authoritative .meta pre-scan (never reads alloc_plan.json).
  static MoePrescanInfo prescan_moe(const std::string& model_dir,
                                    int load_layers = Config::NUM_LAYERS);

  void load(const htr::HrxContext& ctx, const std::string& model_dir,
            int num_threads = 8, int load_layers = Config::NUM_LAYERS,
            bool load_head = true, bool load_dspark = false,
            bool load_engram = true, bool moe_streaming = false);

  // Binds all streaming main MoE pools' qweight_pool to the imported HtrExpertCache arena
  // and initializes every meta[e,0] = K3P_EVICTED_WORD_OFF (UINT64_MAX), meta[e,1] = 0.
  void attach_streaming_arena(const htr::HrxBuffer& arena);

  Dsv41LayerWeights& mutable_layer(int l) { return layers_.at(static_cast<size_t>(l)); }
  bool is_moe_streaming() const { return moe_streaming_; }
  const MoePrescanInfo& moe_prescan() const { return moe_prescan_; }

  const Dsv41LayerWeights& layer(int l) const { return layers_.at(static_cast<size_t>(l)); }
  const Dsv41DSparkWeights& dspark() const { return dspark_; }
  const htr::HrxBuffer& final_norm() const { return final_norm_; }
  const HtrW11Linear& head() const { return head_; }
  const EmbedRowCache& embed() const { return embed_; }

  bool has_image_delims() const {
    return !image_start_.empty() && !image_newline_.empty() && !image_end_.empty();
  }
  const uint16_t* image_start() const { return image_start_.data(); }
  const uint16_t* image_newline() const { return image_newline_.data(); }
  const uint16_t* image_end() const { return image_end_.data(); }

  uint64_t resident_bytes() const { return resident_bytes_; }
  double load_seconds() const { return load_seconds_; }
  int loaded_layers() const { return loaded_layers_; }
  const std::string& model_dir() const { return model_dir_; }

 private:
  std::string model_dir_;
  int loaded_layers_ = 0;
  bool moe_streaming_ = false;
  MoePrescanInfo moe_prescan_;
  uint64_t resident_bytes_ = 0;
  double load_seconds_ = 0.0;

  EmbedRowCache embed_;
  htr::HrxBuffer final_norm_;
  HtrW11Linear head_;
  std::vector<uint16_t> image_start_;
  std::vector<uint16_t> image_newline_;
  std::vector<uint16_t> image_end_;
  std::array<Dsv41LayerWeights, Config::NUM_LAYERS> layers_;
  Dsv41DSparkWeights dspark_;

  struct MmapSlab {
    void* base = nullptr;
    size_t length = 0;
  };
  std::vector<htr::HrxBuffer> slabs_;
  std::vector<MmapSlab> mmap_slabs_;
  void release_slabs();
 public:
  ~Dsv41Weights() { release_slabs(); }
  Dsv41Weights(const Dsv41Weights&) = delete;
  Dsv41Weights& operator=(const Dsv41Weights&) = delete;
  Dsv41Weights(Dsv41Weights&&) noexcept = default;
  Dsv41Weights& operator=(Dsv41Weights&&) noexcept = default;
};

}  // namespace dsv41
