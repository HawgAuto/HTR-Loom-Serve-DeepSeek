#include "dsv41_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int> parse_csv_ints(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
  }
  return out;
}

static long read_mem_avail_mib() {
  std::ifstream f("/proc/meminfo");
  std::string key, unit;
  long val = 0;
  while (f >> key >> val >> unit) {
    if (key == "MemAvailable:") return val / 1024;
  }
  return -1;
}

static std::vector<int32_t> make_prompt(int T, uint32_t seed) {
  std::vector<int32_t> p(static_cast<size_t>(T));
  uint32_t x = seed ? seed : 0x9e3779b9u;
  for (int i = 0; i < T; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    // Realistic vocab band avoiding pad/BOS/EOS specials.
    p[static_cast<size_t>(i)] = static_cast<int32_t>(100 + (x % 32000u));
  }
  return p;
}

static int argmax_f32(const float* v, int n) {
  int best = 0;
  float bv = v[0];
  for (int i = 1; i < n; ++i) {
    if (v[i] > bv) { bv = v[i]; best = i; }
  }
  return best;
}

struct LogitCmp {
  double cos = 0.0;
  double rel_l2 = 0.0;
  int top1_ref = 0;
  int top1_got = 0;
  int ref_rank_in_got = 1;
};

static LogitCmp compare_logits_fp64(const float* ref, const float* got, int n) {
  LogitCmp r;
  double dot = 0.0, nr2 = 0.0, ng2 = 0.0, diff2 = 0.0;
  for (int i = 0; i < n; ++i) {
    const double a = static_cast<double>(ref[i]);
    const double b = static_cast<double>(got[i]);
    const double d = b - a;
    dot += a * b;
    nr2 += a * a;
    ng2 += b * b;
    diff2 += d * d;
  }
  const double nr = std::sqrt(nr2);
  const double ng = std::sqrt(ng2);
  r.cos = (nr > 0.0 && ng > 0.0) ? (dot / (nr * ng)) : 0.0;
  r.rel_l2 = std::sqrt(diff2) / std::max(nr, 1e-12);
  r.top1_ref = argmax_f32(ref, n);
  r.top1_got = argmax_f32(got, n);
  const float ref_score_in_got = got[r.top1_ref];
  int rank = 1;
  for (int i = 0; i < n; ++i) {
    if (got[i] > ref_score_in_got) ++rank;
  }
  r.ref_rank_in_got = rank;
  return r;
}

int main(int argc, char** argv) {
  dsv41::Dsv41EngineOptions opts;
  if (opts.model_dir.empty()) opts.model_dir = "models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW";
  opts.engram_dir = ""; // auto-load LM4_G32_FP16 from <model_dir>/engram_ssd/
  opts.kernel_dir = "build";
  opts.engram_meta_bin = "build/engram_meta.bin";
  opts.enable_engram = true;
  opts.max_seqs = 1;
  opts.max_seq_len = 32768;
  opts.max_prefill_t = 4096;
  opts.dspark_k = 0;
  opts.ced_tail = -1;

  std::vector<int> depths = {512, 1024, 2048, 4096, 8192, 16384};
  bool check_no_mhc = false;
  bool compare_ced = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) opts.model_dir = argv[++i];
    else if (a == "--engram-dir" && i + 1 < argc) opts.engram_dir = argv[++i];
    else if (a == "--kernel-dir" && i + 1 < argc) opts.kernel_dir = argv[++i];
    else if (a == "--engram-meta" && i + 1 < argc) opts.engram_meta_bin = argv[++i];
    else if (a == "--no-engram") opts.enable_engram = false;
    else if (a == "--max-prefill-t" && i + 1 < argc) opts.max_prefill_t = std::atoi(argv[++i]);
    else if (a == "--max-seq-len" && i + 1 < argc) opts.max_seq_len = std::atoi(argv[++i]);
    else if (a == "--ced-tail" && i + 1 < argc) opts.ced_tail = std::atoi(argv[++i]);
    else if (a == "--depths" && i + 1 < argc) depths = parse_csv_ints(argv[++i]);
    else if (a == "--compare-ced") compare_ced = true;
    else if (a == "--check-no-mhc") check_no_mhc = true;
  }
  (void)check_no_mhc;

  int max_d = 64;
  for (int d : depths) max_d = std::max(max_d, d);
  if (opts.max_seq_len < max_d + 16) opts.max_seq_len = max_d + 16;

  auto t0 = std::chrono::steady_clock::now();
  htr::HrxOptions hopts;
  const char* en_npu = std::getenv("DSV41_ENABLE_NPU");
  hopts.enable_npu = (en_npu && *en_npu && std::atoi(en_npu) != 0);
  auto ctx = [&]() {
    try {
      return htr::HrxContext::create(hopts);
    } catch (const std::exception& e) {
      if (!hopts.enable_npu) throw;
      std::fprintf(stderr, "[WARN] NPU init failed (%s); falling back to GPU-only\n", e.what());
      hopts.enable_npu = false;
      return htr::HrxContext::create(hopts);
    }
  }();
  dsv41::Dsv41Engine engine;
  engine.init(ctx, opts);
  auto t1 = std::chrono::steady_clock::now();
  std::printf("[ENG] ready=%d enable=%d engram_dir='%s' meta='%s'\n",
              engine.engram_ready() ? 1 : 0,
              opts.enable_engram ? 1 : 0,
              opts.engram_dir.c_str(),
              opts.engram_meta_bin.c_str());
  std::printf("[PREFILL_BENCH] Loaded %dL in %.2f s | max_prefill_t=%d max_seq_len=%d ced_tail=%d | MemAvail=%ld MiB\n",
              engine.weights().loaded_layers(),
              std::chrono::duration<double>(t1 - t0).count(),
              opts.max_prefill_t, opts.max_seq_len, engine.ced_tail(),
              read_mem_avail_mib());
  std::fflush(stdout);

  constexpr int V = dsv41::Config::VOCAB_SIZE;
  std::vector<float> logits(static_cast<size_t>(V), 0.0f);

  // Warmup
  {
    auto wp = make_prompt(64, 0x12345678u);
    engine.reset_slot(0);
    engine.prefill_slot(0, wp.data(), static_cast<int>(wp.size()), logits.data());
  }

  if (compare_ced) {
    std::printf("[PREFILL_BENCH] === CED ACCURACY & SPEED COMPARISON (tail=0 vs 128 vs 256) ===\n");
    std::vector<float> ref_logits(static_cast<size_t>(V), 0.0f);
    std::vector<float> got_logits(static_cast<size_t>(V), 0.0f);
    const int tails[3] = {0, 128, 256};

    for (int T : depths) {
      if (T <= 0) continue;
      auto prompt = make_prompt(T, static_cast<uint32_t>(0xA5A50000u ^ T));
      double ref_ms = 0.0;
      int ref_top1 = 0;

      for (int ti = 0; ti < 3; ++ti) {
        const int tail = tails[ti];
        engine.set_ced_tail(tail);
        engine.reset_slot(0);
        float* dst = (tail == 0) ? ref_logits.data() : got_logits.data();
        auto s0 = std::chrono::steady_clock::now();
        engine.prefill_slot(0, prompt.data(), T, dst);
        auto s1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        const double tps = (ms > 0.0) ? (1000.0 * T / ms) : 0.0;
        const int top1 = argmax_f32(dst, V);
        const long mem = read_mem_avail_mib();

        if (tail == 0) {
          ref_ms = ms;
          ref_top1 = top1;
          std::printf("[CED T=%5d tail=  0] ms=%8.2f | %7.1f tok/s | speedup=1.00x | top1=%6d (REF) | eng=%d | MemAvail=%ld MiB\n",
                      T, ms, tps, top1, engine.engram_ready() ? 1 : 0, mem);
        } else {
          const LogitCmp cmp = compare_logits_fp64(ref_logits.data(), got_logits.data(), V);
          const double spd = (ms > 0.0) ? (ref_ms / ms) : 0.0;
          const char* match = (cmp.top1_got == ref_top1) ? "MATCH" : "MISS";
          std::printf("[CED T=%5d tail=%3d] ms=%8.2f | %7.1f tok/s | speedup=%.2fx | "
                      "cos=%.6f rel_l2=%.6e top1=%s got_vs_ref=%d/%d ref_rank_in_got=%d | "
                      "eng=%d | MemAvail=%ld MiB\n",
                      T, tail, ms, tps, spd,
                      cmp.cos, cmp.rel_l2, match,
                      cmp.top1_got, cmp.top1_ref, cmp.ref_rank_in_got,
                      engine.engram_ready() ? 1 : 0, mem);
        }
        std::fflush(stdout);
      }
    }
    std::printf("[PREFILL_BENCH] DONE\n");
    return 0;
  }

  std::printf("[PREFILL_BENCH] === DEPTH SWEEP (ced_tail=%d) ===\n", engine.ced_tail());
  for (int T : depths) {
    if (T <= 0) continue;
    auto prompt = make_prompt(T, static_cast<uint32_t>(0xA5A50000u ^ T));
    engine.reset_slot(0);
    auto s0 = std::chrono::steady_clock::now();
    engine.prefill_slot(0, prompt.data(), T, logits.data());
    auto s1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    double tps = (ms > 0.0) ? (1000.0 * T / ms) : 0.0;
    int top1 = argmax_f32(logits.data(), V);
    std::printf("[DEPTH T=%5d] wall=%8.2f ms | %7.1f tok/s | top1=%6d | eng=%d | ced=%d | MemAvail=%ld MiB\n",
                T, ms, tps, top1, engine.engram_ready() ? 1 : 0, engine.ced_tail(),
                read_mem_avail_mib());
    std::fflush(stdout);
  }
  std::printf("[PREFILL_BENCH] DONE\n");
  return 0;
}
