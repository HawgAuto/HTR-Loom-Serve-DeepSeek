#include "dsv41_vision.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#include "stb_image.h"

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <exception>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace dsv41 {

namespace {

inline uint16_t f32_to_bf16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}

inline int div_up(int a, int b) { return (a + b - 1) / b; }

void pread_exact_vis(int fd, void* dst, size_t nbytes, uint64_t offset, const char* label) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
    if (r <= 0) {
      if (r < 0 && errno == EINTR) continue;
      throw std::runtime_error(std::string("Dsv41Vision: pread failed for ") + label);
    }
    done += static_cast<size_t>(r);
  }
}

void pread_odirect_aligned_vis(int fd, void* dst, size_t nbytes, uint64_t offset,
                               uint8_t* ring, size_t ring_cap, const char* label) {
  constexpr size_t kAlign = 4096u;
  if (!ring || ring_cap < 2u * kAlign) {
    pread_exact_vis(fd, dst, nbytes, offset, label);
    return;
  }
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    const uint64_t cur_off = offset + done;
    const uint64_t aln_off = cur_off & ~uint64_t(kAlign - 1u);
    const size_t lead = static_cast<size_t>(cur_off - aln_off);
    const size_t rem = nbytes - done;
    const size_t take_max = std::min(rem, ring_cap - lead);
    const size_t aln_len = (lead + take_max + kAlign - 1u) & ~size_t(kAlign - 1u);
    ssize_t got = 0;
    for (;;) {
      got = ::pread(fd, ring, std::min(aln_len, ring_cap), static_cast<off_t>(aln_off));
      if (got < 0 && errno == EINTR) continue;
      break;
    }
    if (got <= static_cast<ssize_t>(lead)) {
      pread_exact_vis(fd, out + done, rem, cur_off, label);
      return;
    }
    const size_t avail = static_cast<size_t>(got) - lead;
    const size_t copy_n = std::min(take_max, avail);
    std::memcpy(out + done, ring + lead, copy_n);
    done += copy_n;
  }
}

std::vector<uint8_t> base64_decode(const std::string& in) {
  static constexpr int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  std::vector<uint8_t> out;
  out.reserve((in.size() * 3) / 4);
  uint32_t val = 0;
  int valb = -8;
  for (unsigned char c : in) {
    const int8_t d = kDec[c];
    if (d == -1) continue;
    if (d == -2) break;
    val = (val << 6) | static_cast<uint32_t>(d);
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
      valb -= 8;
    }
  }
  return out;
}

std::vector<uint8_t> fetch_http_url(const std::string& url) {
  // Runs curl directly, without a shell: 32 MiB cap, 30 s timeout. posix_spawn avoids
  // copying the page tables of a process that maps more than 100 GB.
  int pipefd[2];
  if (::pipe2(pipefd, O_CLOEXEC) != 0) throw std::runtime_error("cannot create a pipe for the image download");
  posix_spawn_file_actions_t fa;
  ::posix_spawn_file_actions_init(&fa);
  ::posix_spawn_file_actions_adddup2(&fa, pipefd[1], STDOUT_FILENO);
  ::posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  const char* argv[] = {"curl", "-sfL", "--max-time", "30", "--max-filesize", "33554432",
                        "--", url.c_str(), nullptr};
  pid_t pid = -1;
  const int rc = ::posix_spawnp(&pid, argv[0], &fa, nullptr, const_cast<char* const*>(argv), environ);
  ::posix_spawn_file_actions_destroy(&fa);
  ::close(pipefd[1]);
  if (rc != 0) {
    ::close(pipefd[0]);
    throw std::runtime_error("image links need curl, which could not be started");
  }
  std::vector<uint8_t> out;
  uint8_t buf[16384];
  constexpr size_t kMaxBytes = 32u * 1024u * 1024u;
  for (;;) {
    ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    if (out.size() + static_cast<size_t>(n) > kMaxBytes) {
      ::close(pipefd[0]);
      ::kill(pid, SIGKILL);
      int st = 0;
      ::waitpid(pid, &st, 0);
      throw std::runtime_error("image download exceeded 32 MiB");
    }
    out.insert(out.end(), buf, buf + n);
  }
  ::close(pipefd[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || out.empty()) {
    throw std::runtime_error("could not download image: " + url);
  }
  return out;
}

// file:///a%20b.png or file://localhost/a%20b.png -> /a b.png
std::string file_url_path(const std::string& url) {
  std::string in = url.substr(7);
  if (in.rfind("localhost/", 0) == 0) in.erase(0, 9);
  auto hex = [](char c) {
    if (c >= '0' && c <= '9') return c - '0';
    c = static_cast<char>(c | 0x20);
    return (c >= 'a' && c <= 'f') ? c - 'a' + 10 : -1;
  };
  std::string out;
  for (size_t i = 0; i < in.size(); ++i) {
    if (in[i] == '%' && i + 2 < in.size() && hex(in[i + 1]) >= 0 && hex(in[i + 2]) >= 0) {
      out.push_back(static_cast<char>(hex(in[i + 1]) * 16 + hex(in[i + 2])));
      i += 2;
    } else {
      out.push_back(in[i]);
    }
  }
  return out;
}

std::vector<uint8_t> load_source_bytes(const VisionImageSource& src) {
  if (!src.base64_data.empty()) {
    return base64_decode(src.base64_data);
  }
  const std::string& url = src.url;
  if (url.empty()) {
    throw std::runtime_error("image has no data or URL");
  }
  if (url.rfind("data:", 0) == 0) {
    const size_t comma = url.find(',');
    if (comma == std::string::npos) {
      throw std::runtime_error("malformed image data URL");
    }
    const std::string header = url.substr(0, comma);
    if (header.find(";base64") == std::string::npos) {
      throw std::runtime_error("image data URLs must be base64");
    }
    return base64_decode(url.substr(comma + 1));
  }
  if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
    return fetch_http_url(url);
  }
  const std::string path = url.rfind("file://", 0) == 0 ? file_url_path(url) : url;
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    throw std::runtime_error("image file not found: " + path);
  }
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("could not open image file: " + path);
  }
  const auto sz = ifs.tellg();
  if (sz <= 0 || sz > 64 * 1024 * 1024) {
    throw std::runtime_error("image file is empty or larger than 64 MiB: " + path);
  }
  std::vector<uint8_t> out(static_cast<size_t>(sz));
  ifs.seekg(0);
  ifs.read(reinterpret_cast<char*>(out.data()), sz);
  return out;
}

// ---- Exact DeepSeek-V4.1 image_processor.py resize planning ----

int num_image_tokens(int n_llm_h, int n_llm_w) {
  return n_llm_h * (n_llm_w + 1) + 2;
}

void llm_grid(int best_h, int best_w, int p, int r, int& n_llm_h, int& n_llm_w) {
  n_llm_h = div_up(best_h / p, r);
  n_llm_w = div_up(best_w / p, r);
}

void solve_resize_ratio(int height, int width, int p, int r, int max_n_token,
                        int& out_h, int& out_w) {
  const double ratio = static_cast<double>(height) / static_cast<double>(width);
  const double max_w_f = std::sqrt(static_cast<double>(max_n_token - 2) / ratio + 0.25) - 0.5;
  const double max_h_f = max_w_f * ratio;
  const int cell = p * r;
  if (max_w_f < 1.0) {
    out_h = ((max_n_token - 2) / 2) * cell;
    out_w = cell;
    return;
  }
  if (max_h_f < 1.0) {
    out_h = cell;
    out_w = (max_n_token - 3) * cell;
    return;
  }
  const double beta = std::min(std::floor(max_w_f) * cell / static_cast<double>(width),
                               std::floor(max_h_f) * cell / static_cast<double>(height));
  out_h = static_cast<int>(std::floor(static_cast<double>(height) * beta / p)) * p;
  out_w = static_cast<int>(std::floor(static_cast<double>(width) * beta / p)) * p;
}

std::atomic<int> g_vision_max_tokens{Config::VISION_MAX_IMAGE_TOKENS};

void plan_image_grid(int width, int height,
                     int& n_llm_h, int& n_llm_w,
                     int& best_h, int& best_w) {
  constexpr int p = Config::VISION_PATCH_SIZE;
  constexpr int r = Config::VISION_DOWNSAMPLE_RATIO;
  const int max_n = g_vision_max_tokens.load(std::memory_order_relaxed);
  constexpr int min_pix = Config::VISION_MIN_PIXELS;

  int w = width;
  int h = height;
  if (w > 0 && h > 0 && static_cast<int64_t>(w) * h < min_pix) {
    const double scale = std::sqrt(static_cast<double>(min_pix) / (static_cast<double>(w) * h));
    w = static_cast<int>(w * scale);
    h = static_cast<int>(h * scale);
  }
  best_w = div_up(w, p) * p;
  best_h = div_up(h, p) * p;
  llm_grid(best_h, best_w, p, r, n_llm_h, n_llm_w);
  if (num_image_tokens(n_llm_h, n_llm_w) > max_n) {
    solve_resize_ratio(h, w, p, r, max_n, best_h, best_w);
    llm_grid(best_h, best_w, p, r, n_llm_h, n_llm_w);
  }
}

// Bicubic RGB resize with the same arithmetic as Pillow's Image.resize(BICUBIC): horizontal pass,
// then vertical, 22-bit fixed-point weights, rounded and clipped to 8 bits after each pass.
double cubic_weight(double x) {
  constexpr double a = -0.5;
  x = std::fabs(x);
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  return 0.0;
}

struct ResizeSpan {
  int first = 0;
  std::vector<int32_t> w;
};

constexpr int kResizeBits = 22;

std::vector<ResizeSpan> resize_spans(int in, int out) {
  const double scale = static_cast<double>(in) / out;
  const double fscale = std::max(1.0, scale);
  const double support = 2.0 * fscale;
  std::vector<ResizeSpan> spans(static_cast<size_t>(out));
  std::vector<double> k;
  for (int i = 0; i < out; ++i) {
    const double center = (i + 0.5) * scale;
    const int lo = std::max(0, static_cast<int>(center - support + 0.5));
    const int hi = std::min(in, static_cast<int>(center + support + 0.5));
    k.assign(static_cast<size_t>(hi - lo), 0.0);
    double sum = 0.0;
    for (int j = lo; j < hi; ++j) sum += k[static_cast<size_t>(j - lo)] = cubic_weight((j - center + 0.5) / fscale);
    auto& s = spans[static_cast<size_t>(i)];
    s.first = lo;
    for (double v : k) {
      if (sum != 0.0) v /= sum;
      s.w.push_back(static_cast<int32_t>((v < 0 ? -0.5 : 0.5) + v * (1 << kResizeBits)));
    }
  }
  return spans;
}

inline uint8_t resize_clip8(int64_t acc) {
  return static_cast<uint8_t>(std::clamp<int64_t>(acc >> kResizeBits, 0, 255));
}

std::vector<uint8_t> resize_rgb_bicubic(const uint8_t* src, int sw, int sh, int dw, int dh) {
  std::vector<uint8_t> cur(src, src + static_cast<size_t>(sw) * sh * 3);
  constexpr int64_t kHalf = int64_t(1) << (kResizeBits - 1);
  if (dw != sw) {
    const auto spans = resize_spans(sw, dw);
    std::vector<uint8_t> dst(static_cast<size_t>(sh) * dw * 3);
    for (int y = 0; y < sh; ++y) {
      const uint8_t* row = cur.data() + static_cast<size_t>(y) * sw * 3;
      uint8_t* out = dst.data() + static_cast<size_t>(y) * dw * 3;
      for (int x = 0; x < dw; ++x) {
        const auto& s = spans[static_cast<size_t>(x)];
        int64_t acc[3] = {kHalf, kHalf, kHalf};
        const uint8_t* px = row + static_cast<size_t>(s.first) * 3;
        for (int32_t w : s.w) {
          for (int c = 0; c < 3; ++c) acc[c] += int64_t(w) * px[c];
          px += 3;
        }
        for (int c = 0; c < 3; ++c) out[x * 3 + c] = resize_clip8(acc[c]);
      }
    }
    cur = std::move(dst);
  }
  if (dh != sh) {
    const auto spans = resize_spans(sh, dh);
    const size_t stride = static_cast<size_t>(dw) * 3;
    std::vector<uint8_t> dst(static_cast<size_t>(dh) * stride);
    std::vector<int64_t> acc(stride);
    for (int y = 0; y < dh; ++y) {
      const auto& s = spans[static_cast<size_t>(y)];
      std::fill(acc.begin(), acc.end(), kHalf);
      const uint8_t* row = cur.data() + static_cast<size_t>(s.first) * stride;
      for (int32_t w : s.w) {
        for (size_t i = 0; i < stride; ++i) acc[i] += int64_t(w) * row[i];
        row += stride;
      }
      for (size_t i = 0; i < stride; ++i) dst[static_cast<size_t>(y) * stride + i] = resize_clip8(acc[i]);
    }
    cur = std::move(dst);
  }
  return cur;
}

// Same as Pillow's ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127)). Python's round()
// rounds halves to even, like nearbyint().
std::vector<uint8_t> image_ops_pad_rgb(const uint8_t* src, int sw, int sh, int best_w, int best_h) {
  int new_w = best_w, new_h = best_h;
  const double src_ratio = static_cast<double>(sw) / sh;
  const double dst_ratio = static_cast<double>(best_w) / best_h;
  if (src_ratio > dst_ratio) {
    new_h = std::max(1, static_cast<int>(std::nearbyint(static_cast<double>(sh) / sw * best_w)));
  } else if (src_ratio < dst_ratio) {
    new_w = std::max(1, static_cast<int>(std::nearbyint(src_ratio * best_h)));
  }
  std::vector<uint8_t> resized = resize_rgb_bicubic(src, sw, sh, new_w, new_h);
  if (new_w == best_w && new_h == best_h) return resized;
  std::vector<uint8_t> canvas(static_cast<size_t>(best_h) * best_w * 3, 127u);
  const int ox = static_cast<int>(std::nearbyint((best_w - new_w) * 0.5));
  const int oy = static_cast<int>(std::nearbyint((best_h - new_h) * 0.5));
  for (int y = 0; y < new_h; ++y) {
    std::memcpy(canvas.data() + (static_cast<size_t>(oy + y) * best_w + ox) * 3,
                resized.data() + static_cast<size_t>(y) * new_w * 3,
                static_cast<size_t>(new_w) * 3);
  }
  return canvas;
}

}  // namespace

Dsv41Vision::~Dsv41Vision() {
  resident_weights_.reset();
}

bool Dsv41Vision::init(const htr::HrxContext& ctx,
                       const std::string& model_dir,
                       const std::string& kernel_dir,
                       bool resident) {
  ctx_ = &ctx;
  resident_ = resident;
  ready_ = false;
  resident_weights_.reset();

  vision_sf_path_ = model_dir + "/unquantized/vision.safetensors";
  if (!std::filesystem::exists(vision_sf_path_)) {
    std::fprintf(stderr, "[Vision] %s not found; vision disabled.\n", vision_sf_path_.c_str());
    return false;
  }
  const std::string hsaco_path = kernel_dir + "/dsv41_vision.hsaco";
  if (!std::filesystem::exists(hsaco_path)) {
    std::fprintf(stderr, "[Vision] %s not found; vision disabled.\n", hsaco_path.c_str());
    return false;
  }
  try {
    mod_vision_ = ctx.load_hsaco(hsaco_path);
    (void)mod_vision_.get_export("k_vision_add_bias_bf16");
    (void)mod_vision_.get_export("k_vision_add_residual_bf16");
    (void)mod_vision_.get_export("k_vision_qkv_2drope_bf16");
    (void)mod_vision_.get_export("k_vision_sdpa_bidir_bf16");
    (void)mod_vision_.get_export("k_vision_swiglu_split_bf16");
    (void)mod_vision_.get_export("k_vision_unfold_3x3_bf16");
    (void)mod_vision_.get_export("k_vision_gelu_bias_bf16");
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[Vision] failed to load %s: %s\n", hsaco_path.c_str(), ex.what());
    return false;
  }

  if (resident_) {
    load_gpu_weights(resident_weights_);
    std::printf("[Vision] Native deepseek_v41_vision READY (resident=1, 925.6 MiB GTT)\n");
  } else {
    std::printf("[Vision] Native deepseek_v41_vision READY (on-demand=1, 0 MiB idle GTT)\n");
  }
  ready_ = true;
  return true;
}

PreparedVisionPatches Dsv41Vision::preprocess_image_bytes(const uint8_t* bytes, size_t len) {
  if (!bytes || len == 0) {
    throw std::runtime_error("image is empty");
  }
  int w = 0, h = 0, ch = 0;
  stbi_uc* rgb = stbi_load_from_memory(bytes, static_cast<int>(len), &w, &h, &ch, 3);
  if (!rgb || w <= 0 || h <= 0) {
    if (rgb) stbi_image_free(rgb);
    throw std::runtime_error("could not decode image; supported formats include JPEG, PNG, GIF and BMP");
  }

  PreparedVisionPatches out;
  int best_h = 0, best_w = 0;
  plan_image_grid(w, h, out.n_llm_h, out.n_llm_w, best_h, best_w);
  constexpr int p = Config::VISION_PATCH_SIZE;
  out.n_vit_h = best_h / p;
  out.n_vit_w = best_w / p;

  std::vector<uint8_t> padded = image_ops_pad_rgb(rgb, w, h, best_w, best_h);
  stbi_image_free(rgb);

  // Build padded BF16 patches: [n_vit_h * n_vit_w, 640] where first 588 = [3, 14, 14] in CHW order.
  const int n_patches = out.n_vit_h * out.n_vit_w;
  out.patches_pad.assign(static_cast<size_t>(n_patches) * Config::VISION_PATCH_DIM_PAD, 0u);
  for (int ph = 0; ph < out.n_vit_h; ++ph) {
    for (int pw = 0; pw < out.n_vit_w; ++pw) {
      uint16_t* dst = out.patches_pad.data() +
                      static_cast<size_t>(ph * out.n_vit_w + pw) * Config::VISION_PATCH_DIM_PAD;
      for (int c = 0; c < 3; ++c) {
        for (int dy = 0; dy < p; ++dy) {
          const int y = ph * p + dy;
          const uint8_t* row = padded.data() + (static_cast<size_t>(y) * best_w + pw * p) * 3;
          for (int dx = 0; dx < p; ++dx) {
            const float norm = (static_cast<float>(row[dx * 3 + c]) / 255.0f - 0.5f) * 2.0f;
            dst[(c * p + dy) * p + dx] = f32_to_bf16_rne(norm);
          }
        }
      }
    }
  }

  // Exact DeepSeek-V4.1 token_types layout:
  // [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]
  out.token_types.reserve(static_cast<size_t>(num_image_tokens(out.n_llm_h, out.n_llm_w)));
  out.token_types.push_back(static_cast<int8_t>(VlTokenType::ImageStart));
  for (int r = 0; r < out.n_llm_h; ++r) {
    for (int c = 0; c < out.n_llm_w; ++c) {
      out.token_types.push_back(static_cast<int8_t>(VlTokenType::Image));
    }
    out.token_types.push_back(static_cast<int8_t>(VlTokenType::ImageNewLine));
  }
  out.token_types.push_back(static_cast<int8_t>(VlTokenType::ImageEnd));
  return out;
}

PreparedVisionPatches Dsv41Vision::preprocess_source(const VisionImageSource& src) {
  std::vector<uint8_t> raw = load_source_bytes(src);
  return preprocess_image_bytes(raw.data(), raw.size());
}

void Dsv41Vision::load_gpu_weights(GpuWeights& dst) const {
  dst.reset();
  auto sf = htr::ShardedSafetensors::open(vision_sf_path_);
  static const bool use_odirect = []() {
    const char* e = std::getenv("DSV41_WEIGHT_ODIRECT");
    return !(e && *e && std::atoi(e) == 0);
  }();
  bool is_odirect = false;
  int fd = use_odirect ? ::open(vision_sf_path_.c_str(), O_RDONLY | O_DIRECT) : -1;
  if (fd >= 0) {
    is_odirect = true;
  } else {
    fd = ::open(vision_sf_path_.c_str(), O_RDONLY);
  }
  if (fd < 0) {
    throw std::runtime_error("Dsv41Vision: failed to open " + vision_sf_path_);
  }

  struct LoadJob {
    void* dst_ptr = nullptr;
    uint64_t offset = 0;
    size_t nbytes = 0;
    std::string name;
  };
  std::vector<LoadJob> jobs;
  jobs.reserve(270);

  auto alloc_enqueue = [&](htr::HrxBuffer& buf, const std::string& name) {
    const auto* e = sf.find(name);
    if (!e) {
      ::close(fd);
      throw std::runtime_error("Dsv41Vision: missing tensor " + name);
    }
    buf = ctx_->alloc_buffer(e->nbytes, true, true);
    jobs.push_back(LoadJob{buf.host_ptr(), e->file_offset, e->nbytes, name});
  };

  // Patch embed weight [1024, 588] -> padded [1024, 640] BF16 for WMMA bf16_linear (K % 64 == 0).
  const auto* pe_e = sf.find("vision.patch_embed.proj.weight");
  if (!pe_e) {
    ::close(fd);
    throw std::runtime_error("Dsv41Vision: missing vision.patch_embed.proj.weight");
  }
  dst.patch_w_pad = ctx_->alloc_buffer(
      static_cast<size_t>(Config::VISION_HIDDEN_SIZE) * Config::VISION_PATCH_DIM_PAD * sizeof(uint16_t),
      true, true);
  std::memset(dst.patch_w_pad.host_ptr(), 0, dst.patch_w_pad.size());
  {
    std::vector<uint16_t> raw_pe(static_cast<size_t>(Config::VISION_HIDDEN_SIZE) * Config::VISION_PATCH_DIM);
    if (is_odirect) {
      constexpr size_t kPeRingBytes = 2u * 1024u * 1024u;
      void* raw_ring = nullptr;
      if (::posix_memalign(&raw_ring, 4096u, kPeRingBytes) != 0) raw_ring = nullptr;
      try {
        pread_odirect_aligned_vis(fd, raw_pe.data(), pe_e->nbytes, pe_e->file_offset,
                                  static_cast<uint8_t*>(raw_ring), kPeRingBytes,
                                  "patch_embed.proj.weight");
      } catch (...) {
        std::free(raw_ring);
        ::close(fd);
        throw;
      }
      std::free(raw_ring);
    } else {
      pread_exact_vis(fd, raw_pe.data(), pe_e->nbytes, pe_e->file_offset, "patch_embed.proj.weight");
    }
    auto* pdst = static_cast<uint16_t*>(dst.patch_w_pad.host_ptr());
    for (int r = 0; r < Config::VISION_HIDDEN_SIZE; ++r) {
      std::memcpy(pdst + static_cast<size_t>(r) * Config::VISION_PATCH_DIM_PAD,
                  raw_pe.data() + static_cast<size_t>(r) * Config::VISION_PATCH_DIM,
                  static_cast<size_t>(Config::VISION_PATCH_DIM) * sizeof(uint16_t));
    }
  }
  alloc_enqueue(dst.patch_b, "vision.patch_embed.proj.bias");

  dst.blocks.resize(Config::VISION_NUM_LAYERS);
  for (int l = 0; l < Config::VISION_NUM_LAYERS; ++l) {
    const std::string p = "vision.blocks." + std::to_string(l) + ".";
    auto& bw = dst.blocks[static_cast<size_t>(l)];
    alloc_enqueue(bw.norm1, p + "norm1.weight");
    alloc_enqueue(bw.wqkv_w, p + "attn.wqkv.weight");
    alloc_enqueue(bw.wqkv_b, p + "attn.wqkv.bias");
    alloc_enqueue(bw.wo_w, p + "attn.wo.weight");
    alloc_enqueue(bw.wo_b, p + "attn.wo.bias");
    alloc_enqueue(bw.norm2, p + "norm2.weight");
    alloc_enqueue(bw.mlp_w1, p + "mlp.w1.weight");
    alloc_enqueue(bw.mlp_w2, p + "mlp.w2.weight");
  }
  alloc_enqueue(dst.norm, "vision.norm.weight");
  alloc_enqueue(dst.align_w1_w, "aligner.w1.weight");
  alloc_enqueue(dst.align_w1_b, "aligner.w1.bias");
  alloc_enqueue(dst.align_w2_w, "aligner.w2.weight");
  alloc_enqueue(dst.align_w2_b, "aligner.w2.bias");

  // Parallel O_DIRECT pread across 8 worker threads (~150 ms on NVMe, 0 B page-cache bloat).
  constexpr int kThreads = 8;
  std::atomic<size_t> next_job{0};
  std::exception_ptr first_err;
  std::mutex err_mu;
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int ti = 0; ti < kThreads; ++ti) {
    workers.emplace_back([&]() {
      constexpr size_t kWorkerRingBytes = 4u * 1024u * 1024u;  // 32 MiB aggregate across 8 workers
      void* raw_ring = nullptr;
      if (is_odirect && ::posix_memalign(&raw_ring, 4096u, kWorkerRingBytes) != 0) {
        raw_ring = nullptr;
      }
      auto* od_ring = static_cast<uint8_t*>(raw_ring);
      try {
        for (;;) {
          const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
          if (idx >= jobs.size()) break;
          const auto& j = jobs[idx];
          if (is_odirect) {
            pread_odirect_aligned_vis(fd, j.dst_ptr, j.nbytes, j.offset,
                                      od_ring, kWorkerRingBytes, j.name.c_str());
          } else {
            pread_exact_vis(fd, j.dst_ptr, j.nbytes, j.offset, j.name.c_str());
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
      std::free(raw_ring);
    });
  }
  for (auto& th : workers) th.join();
  if (!is_odirect) {
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  }
  ::close(fd);
  if (first_err) {
    dst.reset();
    std::rethrow_exception(first_err);
  }
  dst.loaded = true;
}

void Dsv41Vision::set_max_image_tokens(int n) {
  g_vision_max_tokens.store(std::clamp(n, 64, 4096), std::memory_order_relaxed);
}

int Dsv41Vision::max_image_tokens() {
  return g_vision_max_tokens.load(std::memory_order_relaxed);
}

EncodedVisionImage Dsv41Vision::run_single_gpu(const Dsv41OpsHrx& ops,
                                               const GpuWeights& w,
                                               const PreparedVisionPatches& prep,
                                               std::atomic<bool>* cancelled) const {
  constexpr int Dv = Config::VISION_HIDDEN_SIZE;      // 1024
  constexpr int Hv = Config::VISION_NUM_HEADS;        // 16
  constexpr int HDv = Config::VISION_HEAD_DIM;        // 64
  constexpr int Iv = Config::VISION_INTER_SIZE;       // 2816
  constexpr int R = Config::VISION_DOWNSAMPLE_RATIO;  // 3
  constexpr int AlignIn = Config::VISION_ALIGN_IN_DIM;// 9216
  constexpr int Dllm = Config::HIDDEN_SIZE;           // 5120

  const int N = prep.n_vit_h * prep.n_vit_w;
  const int N_llm = prep.n_llm_h * prep.n_llm_w;

  // Allocate transient activations for this image (freed immediately on return).
  // Alias non-overlapping Attention vs MLP buffers (saves ~152 MiB peak GTT at 1024 image tokens).
  auto b_patches = ctx_->alloc_buffer(static_cast<size_t>(N) * Config::VISION_PATCH_DIM_PAD * 2u, true, true);
  std::memcpy(b_patches.host_ptr(), prep.patches_pad.data(), b_patches.size());

  const size_t sz_x    = static_cast<size_t>(N) * Dv * 2u;
  const size_t sz_x_al = align_up(sz_x, 256u);
  const size_t sz_qkv  = static_cast<size_t>(N) * 3u * Dv * 2u;
  const size_t sz_mlp1 = static_cast<size_t>(N) * 2u * Iv * 2u;
  const size_t sz_mlp2 = static_cast<size_t>(N) * Iv * 2u;

  auto b_x         = ctx_->alloc_buffer(sz_x, false, false);
  auto b_norm      = ctx_->alloc_buffer(sz_x, false, false);
  auto b_ao        = ctx_->alloc_buffer(sz_x, false, false);
  auto b_scratch_a = ctx_->alloc_buffer(std::max(sz_mlp1, sz_qkv), false, false);
  auto b_scratch_b = ctx_->alloc_buffer(std::max(3u * sz_x_al, sz_mlp2), false, false);

  auto b_qkv  = b_scratch_a.alias_slice(0, sz_qkv);
  auto b_mlp1 = b_scratch_a.alias_slice(0, sz_mlp1);
  auto b_q    = b_scratch_b.alias_slice(0, sz_x);
  auto b_k    = b_scratch_b.alias_slice(sz_x_al, sz_x);
  auto b_v    = b_scratch_b.alias_slice(2u * sz_x_al, sz_x);
  auto b_mlp2 = b_scratch_b.alias_slice(0, sz_mlp2);

  auto add_bias = [&](const htr::HrxBuffer& y, const htr::HrxBuffer& b, int rows, int cols) {
    hrx_buffer_ref_t refs[2] = {y.ref(), b.ref()};
    struct __attribute__((packed)) C { int32_t N, C; } c{rows, cols};
    ctx_->dispatch(mod_vision_, "k_vision_add_bias_bf16",
                   static_cast<uint32_t>(div_up(rows * cols, 256)), 1, 1,
                   refs, 2, &c, sizeof(c), 256, 1, 1);
  };
  auto add_res = [&](const htr::HrxBuffer& x, const htr::HrxBuffer& sub, int total) {
    hrx_buffer_ref_t refs[2] = {x.ref(), sub.ref()};
    struct __attribute__((packed)) C { int32_t total; } c{total};
    ctx_->dispatch(mod_vision_, "k_vision_add_residual_bf16",
                   static_cast<uint32_t>(div_up(total, 256)), 1, 1,
                   refs, 2, &c, sizeof(c), 256, 1, 1);
  };

  // 1. Patch embedding: [N, 640] x [1024, 640]^T + bias -> [N, 1024]
  ops.bf16_linear(*ctx_, b_x, 0, b_patches, 0, w.patch_w_pad, 0,
                  N, Dv, Config::VISION_PATCH_DIM_PAD, /*out_bf16=*/true);
  add_bias(b_x, w.patch_b, N, Dv);

  // 2. 32 ViT blocks (RMSNorm + Bidirectional 2D-RoPE Attention + SwiGLU MLP)
  const float sdpa_scale = 1.0f / std::sqrt(static_cast<float>(HDv));
  for (int l = 0; l < Config::VISION_NUM_LAYERS; ++l) {
    if (cancelled && cancelled->load(std::memory_order_acquire)) {
      ctx_->sync();
      return EncodedVisionImage{};
    }
    const auto& bw = w.blocks[static_cast<size_t>(l)];

    // Attention branch
    ops.rmsnorm(*ctx_, b_norm, 0, b_x, 0, bw.norm1, N, Dv, Config::VISION_RMS_EPS);
    ops.bf16_linear(*ctx_, b_qkv, 0, b_norm, 0, bw.wqkv_w, 0, N, 3 * Dv, Dv, true);
    {
      hrx_buffer_ref_t refs[5] = {b_q.ref(), b_k.ref(), b_v.ref(), b_qkv.ref(), bw.wqkv_b.ref()};
      struct __attribute__((packed)) C {
        int32_t n_h, n_w, H, HD;
        float theta;
      } c{prep.n_vit_h, prep.n_vit_w, Hv, HDv, Config::VISION_ROPE_THETA};
      ctx_->dispatch(mod_vision_, "k_vision_qkv_2drope_bf16",
                     static_cast<uint32_t>(N), static_cast<uint32_t>(Hv), 1,
                     refs, 5, &c, sizeof(c), 32, 1, 1);
    }
    {
      hrx_buffer_ref_t refs[4] = {b_ao.ref(), b_q.ref(), b_k.ref(), b_v.ref()};
      struct __attribute__((packed)) C {
        int32_t N, H;
        float scale;
      } c{N, Hv, sdpa_scale};
      ctx_->dispatch(mod_vision_, "k_vision_sdpa_bidir_bf16",
                     static_cast<uint32_t>(div_up(N, 8)), static_cast<uint32_t>(Hv), 1,
                     refs, 4, &c, sizeof(c), 256, 1, 1);
    }
    ops.bf16_linear(*ctx_, b_norm, 0, b_ao, 0, bw.wo_w, 0, N, Dv, Dv, true);
    add_bias(b_norm, bw.wo_b, N, Dv);
    add_res(b_x, b_norm, N * Dv);

    // MLP branch (SwiGLU)
    ops.rmsnorm(*ctx_, b_norm, 0, b_x, 0, bw.norm2, N, Dv, Config::VISION_RMS_EPS);
    ops.bf16_linear(*ctx_, b_mlp1, 0, b_norm, 0, bw.mlp_w1, 0, N, 2 * Iv, Dv, true);
    {
      hrx_buffer_ref_t refs[2] = {b_mlp2.ref(), b_mlp1.ref()};
      struct __attribute__((packed)) C { int32_t N, I; } c{N, Iv};
      ctx_->dispatch(mod_vision_, "k_vision_swiglu_split_bf16",
                     static_cast<uint32_t>(div_up(N * Iv, 256)), 1, 1,
                     refs, 2, &c, sizeof(c), 256, 1, 1);
    }
    ops.bf16_linear(*ctx_, b_norm, 0, b_mlp2, 0, bw.mlp_w2, 0, N, Dv, Iv, true);
    add_res(b_x, b_norm, N * Dv);
  }

  // 3. Final ViT RMSNorm
  ops.rmsnorm(*ctx_, b_norm, 0, b_x, 0, w.norm, N, Dv, Config::VISION_RMS_EPS);

  // 4. 3x3 Aligner: unfold -> w1 + GELU -> w2 + bias -> [N_llm, 5120] BF16
  auto b_unfold = ctx_->alloc_buffer(static_cast<size_t>(N_llm) * AlignIn * 2u, false, false);
  auto b_a1     = ctx_->alloc_buffer(static_cast<size_t>(N_llm) * Dllm * 2u, false, false);
  auto b_a2     = ctx_->alloc_buffer(static_cast<size_t>(N_llm) * Dllm * 2u, true, true);
  {
    hrx_buffer_ref_t refs[2] = {b_unfold.ref(), b_norm.ref()};
    struct __attribute__((packed)) C {
      int32_t n_h, n_w, n_llm_h, n_llm_w, C, r;
    } c{prep.n_vit_h, prep.n_vit_w, prep.n_llm_h, prep.n_llm_w, Dv, R};
    ctx_->dispatch(mod_vision_, "k_vision_unfold_3x3_bf16",
                   static_cast<uint32_t>(div_up(N_llm * AlignIn, 256)), 1, 1,
                   refs, 2, &c, sizeof(c), 256, 1, 1);
  }
  ops.bf16_linear(*ctx_, b_a1, 0, b_unfold, 0, w.align_w1_w, 0, N_llm, Dllm, AlignIn, true);
  {
    hrx_buffer_ref_t refs[2] = {b_a1.ref(), w.align_w1_b.ref()};
    struct __attribute__((packed)) C { int32_t N, C; } c{N_llm, Dllm};
    ctx_->dispatch(mod_vision_, "k_vision_gelu_bias_bf16",
                   static_cast<uint32_t>(div_up(N_llm * Dllm, 256)), 1, 1,
                   refs, 2, &c, sizeof(c), 256, 1, 1);
  }
  ops.bf16_linear(*ctx_, b_a2, 0, b_a1, 0, w.align_w2_w, 0, N_llm, Dllm, Dllm, true);
  add_bias(b_a2, w.align_w2_b, N_llm, Dllm);
  ctx_->sync();

  EncodedVisionImage res;
  res.n_vit_h = prep.n_vit_h;
  res.n_vit_w = prep.n_vit_w;
  res.n_llm_h = prep.n_llm_h;
  res.n_llm_w = prep.n_llm_w;
  res.token_types = prep.token_types;
  res.embeddings.resize(static_cast<size_t>(N_llm) * Dllm);
  std::memcpy(res.embeddings.data(), b_a2.host_ptr(), res.embeddings.size() * sizeof(uint16_t));
  return res;
}

std::vector<EncodedVisionImage> Dsv41Vision::encode_patches_batch(
    const Dsv41OpsHrx& ops,
    const std::vector<PreparedVisionPatches>& batch,
    std::atomic<bool>* cancelled) {
  if (!ready_) {
    throw std::runtime_error("Dsv41Vision: vision tower not initialized");
  }
  std::vector<EncodedVisionImage> out;
  if (batch.empty() || (cancelled && cancelled->load(std::memory_order_acquire))) return out;
  out.reserve(batch.size());

  if (resident_ && resident_weights_.loaded) {
    for (const auto& p : batch) {
      if (cancelled && cancelled->load(std::memory_order_acquire)) return {};
      out.push_back(run_single_gpu(ops, resident_weights_, p, cancelled));
      if (cancelled && cancelled->load(std::memory_order_acquire)) return {};
    }
    return out;
  }

  // On-demand mode: stream vision.safetensors once for the turn, encode all images, then free immediately.
  GpuWeights transient;
  load_gpu_weights(transient);
  try {
    for (const auto& p : batch) {
      if (cancelled && cancelled->load(std::memory_order_acquire)) {
        transient.reset();
        return {};
      }
      out.push_back(run_single_gpu(ops, transient, p, cancelled));
      if (cancelled && cancelled->load(std::memory_order_acquire)) {
        transient.reset();
        return {};
      }
    }
  } catch (...) {
    transient.reset();
    throw;
  }
  transient.reset();
  return out;
}

std::vector<EncodedVisionImage> Dsv41Vision::encode_sources(
    const Dsv41OpsHrx& ops,
    const std::vector<VisionImageSource>& sources) {
  std::vector<PreparedVisionPatches> preps;
  preps.reserve(sources.size());
  for (const auto& s : sources) {
    preps.push_back(preprocess_source(s));
  }
  return encode_patches_batch(ops, preps);
}

}  // namespace dsv41
