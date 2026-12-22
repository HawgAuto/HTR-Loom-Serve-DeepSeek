#include "dsv41_engine.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

double read_proc_kib(const char* key) {
  std::ifstream f("/proc/self/status");
  std::string line;
  size_t klen = std::strlen(key);
  while (std::getline(f, line)) {
    if (line.compare(0, klen, key) == 0) {
      std::istringstream iss(line.substr(klen));
      double val = 0.0;
      iss >> val;
      return val;
    }
  }
  return 0.0;
}

std::vector<float> load_f32_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  auto sz = f.tellg();
  if (sz <= 0) return {};
  f.seekg(0, std::ios::beg);
  std::vector<float> out(static_cast<size_t>(sz) / sizeof(float));
  f.read(reinterpret_cast<char*>(out.data()), sz);
  return out;
}

struct Metrics {
  double cos = 0.0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

Metrics compare_vs_f32(const void* got_ptr, bool is_f32, const std::vector<float>& ref) {
  double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0, max_abs = 0.0;
  const auto* gf = static_cast<const float*>(got_ptr);
  const auto* gb = static_cast<const uint16_t*>(got_ptr);
  for (size_t i = 0; i < ref.size(); ++i) {
    double g = is_f32 ? static_cast<double>(gf[i]) : static_cast<double>(bf16_to_f32(gb[i]));
    double r = static_cast<double>(ref[i]);
    dot += g * r;
    ng += g * g;
    nr += r * r;
    double e = g - r;
    err2 += e * e;
    double ae = std::fabs(e);
    if (ae > max_abs) max_abs = ae;
  }
  Metrics m;
  m.cos = dot / (std::sqrt(ng * nr) + 1e-30);
  m.rel_l2 = std::sqrt(err2 / (nr + 1e-30));
  m.max_abs = max_abs;
  return m;
}

double gate_for_stage(const std::string& stage) {
  if (stage == "embed") return 0.999999;
  if (stage == "mhc_pre") return 0.9999;
  if (stage == "attn_out") return 0.9995;
  if (stage == "moe_out") return 0.9990;
  if (stage == "res_out") return 0.9990;
  if (stage == "logits") return 0.9990;
  return 0.9990;
}

std::vector<int32_t> parse_tokens_from_manifest(const std::string& manifest_path) {
  std::ifstream f(manifest_path);
  if (!f) return {};
  std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  auto p = content.find("\"tokens\"");
  if (p == std::string::npos) return {};
  auto lb = content.find('[', p);
  auto rb = content.find(']', lb);
  if (lb == std::string::npos || rb == std::string::npos) return {};
  std::string sub = content.substr(lb + 1, rb - lb - 1);
  std::vector<int32_t> out;
  std::istringstream iss(sub);
  std::string tok;
  while (std::getline(iss, tok, ',')) {
    out.push_back(std::atoi(tok.c_str()));
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  dsv41::Dsv41EngineOptions opts;
  std::string ref_dir = "build/fp64_ref_dsv41";
  bool run_prompts = true;
  bool run_prefill512 = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) opts.model_dir = argv[++i];
    else if (a == "--engram-dir" && i + 1 < argc) opts.engram_dir = argv[++i];
    else if (a == "--engram-cache-mib" && i + 1 < argc) opts.engram_lru_mib = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    else if (a == "--engram-meta" && i + 1 < argc) opts.engram_meta_bin = argv[++i];
    else if (a == "--kernel-dir" && i + 1 < argc) opts.kernel_dir = argv[++i];
    else if (a == "--ref-dir" && i + 1 < argc) ref_dir = argv[++i];
    else if (a == "--max-seq" && i + 1 < argc) opts.max_seq_len = std::atoi(argv[++i]);
    else if (a == "--load-layers" && i + 1 < argc) opts.load_layers = std::atoi(argv[++i]);
    else if (a == "--no-engram") opts.enable_engram = false;
    else if (a == "--no-head") opts.load_head = false;
    else if (a == "--no-prompts") run_prompts = false;
    else if (a == "--no-prefill512") run_prefill512 = false;
  }

  htr::HrxOptions hopts;
  hopts.enable_npu = false;
  auto ctx = htr::HrxContext::create(hopts);
  std::printf("[E2E] GPU=%s arch=%s cu=%u mem=%.1f GiB\n",
              ctx.gpu_name().c_str(), ctx.gpu_arch().c_str(),
              ctx.compute_units(), ctx.total_memory_bytes() / (1024.0 * 1024.0 * 1024.0));

  dsv41::Dsv41Engine engine;
  auto t_load0 = std::chrono::steady_clock::now();
  engine.init(ctx, opts);
  double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
  double rss_gib = read_proc_kib("VmRSS:") / (1024.0 * 1024.0);
  double hwm_gib = read_proc_kib("VmHWM:") / (1024.0 * 1024.0);
  std::printf("[E2E] Loaded %d layers (%.2f GiB weights) in %.2f s | RSS=%.2f GiB HWM=%.2f GiB | engram=%s\n",
              engine.weights().loaded_layers(),
              engine.weights().resident_bytes() / (1024.0 * 1024.0 * 1024.0),
              load_s, rss_gib, hwm_gib, engine.engram_ready() ? "ON" : "OFF");

  int failures = 0;

  // 1. FP64 reference layer gates (if manifest present)
  std::string manifest_path = ref_dir + "/manifest.json";
  auto ref_tokens = parse_tokens_from_manifest(manifest_path);
  if (!ref_tokens.empty()) {
    std::printf("[E2E] Running FP64 reference verification (%zu tokens, ref=%s)\n",
                ref_tokens.size(), ref_dir.c_str());
    int checks = 0;
    dsv41::StageDumpHook hook = [&](int layer, const char* stage, const void* ptr,
                                    int T, int dim, bool is_f32) {
      std::string fname;
      if (std::strcmp(stage, "embed") == 0) {
        fname = ref_dir + "/embed.bin";
      } else if (std::strcmp(stage, "logits") == 0) {
        fname = ref_dir + "/logits.bin";
      } else {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "/layer_%02d_%s.bin", layer, stage);
        fname = ref_dir + buf;
      }
      auto ref = load_f32_bin(fname);
      if (ref.empty() || ref.size() != static_cast<size_t>(T) * dim) return;
      auto m = compare_vs_f32(ptr, is_f32, ref);
      double gate = gate_for_stage(stage);
      bool ok = (m.cos >= gate);
      if (!ok) ++failures;
      ++checks;
      std::printf("[GATE] L%02d %-10s cos=%.6f (gate=%.4f) rel_l2=%.3e max_abs=%.3e -> %s\n",
                  layer, stage, m.cos, gate, m.rel_l2, m.max_abs, ok ? "PASS" : "FAIL");
    };
    engine.forward(ref_tokens.data(), static_cast<int>(ref_tokens.size()), 0,
                   opts.load_head, nullptr, hook);
    std::printf("[E2E] FP64 gates checked: %d, failures: %d\n", checks, failures);
  } else {
    std::printf("[E2E] No FP64 reference manifest at %s (skipping layer gates)\n",
                manifest_path.c_str());
  }

  // 2. Two greedy sanity prompts + T=1 decode timing
  if (run_prompts && opts.load_head && opts.load_layers == dsv41::Config::NUM_LAYERS) {
    const std::vector<std::vector<int32_t>> prompts = {
        {0, 671, 6102, 294, 8760, 344},  // Raw completion: "The capital of France is"
        {0, 128799, 77666, 288, 9504, 482, 28, 223, 2402, 343, 16801, 223, 19, 15, 1457, 14, 270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 868, 128803, 3085, 344, 270, 6102, 294, 8760, 33, 9361, 295, 834, 2004, 16, 128804, 128821},
        {0, 128799, 77666, 288, 9504, 482, 28, 223, 2402, 343, 16801, 223, 19, 15, 1457, 14, 270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 868, 128803, 65106, 1192, 54186, 41626, 6464, 2984, 295, 1234, 3107, 15174, 16, 128804, 128821},
    };
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
      std::vector<int32_t> out = prompts[pi];
      engine.prefill(prompts[pi], nullptr);
      int32_t next_tok = engine.argmax_logits();
      out.push_back(next_tok);
      auto t0 = std::chrono::steady_clock::now();
      constexpr int kGen = 64;
      for (int s = 0; s < kGen; ++s) {
        next_tok = engine.decode_step(next_tok, nullptr);
        out.push_back(next_tok);
      }
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::printf("[PROMPT %zu] %.2f ms/tok (%.2f tok/s) | ids:", pi, ms / kGen, (kGen * 1000.0) / ms);
      for (int32_t tid : out) std::printf(" %d", tid);
      std::printf("\n");
    }
  }

  // 3. T=512 prefill timing
  if (run_prefill512 && opts.max_seq_len >= 512) {
    std::vector<int32_t> p512(512, 100);
    p512[0] = 0;
    for (int i = 1; i < 512; ++i) p512[i] = 100 + (i % 1000);
    auto t0 = std::chrono::steady_clock::now();
    engine.prefill(p512, nullptr);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[PREFILL T=512] %.2f ms (%.1f tok/s)\n", ms, (512.0 * 1000.0) / ms);
  }

  return failures == 0 ? 0 : 1;
}
