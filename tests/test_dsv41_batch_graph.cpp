#include "dsv41_engine.hpp"
#include "dsv41_tokenizer.hpp"
#include "verify_passages.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <numeric>
#include <string>
#include <vector>

namespace {

double read_proc_kib(const char* key) {
  std::ifstream f("/proc/self/status");
  std::string line;
  const size_t klen = std::strlen(key);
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

struct Metrics {
  double cos = 0.0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

Metrics compare_f32(const float* got, const float* ref, size_t n) {
  double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double g = static_cast<double>(got[i]);
    const double r = static_cast<double>(ref[i]);
    dot += g * r;
    ng += g * g;
    nr += r * r;
    const double e = g - r;
    err2 += e * e;
    const double ae = std::fabs(e);
    if (ae > max_abs) max_abs = ae;
  }
  Metrics m;
  m.cos = dot / (std::sqrt(ng * nr) + 1e-30);
  m.rel_l2 = std::sqrt(err2 / (nr + 1e-30));
  m.max_abs = max_abs;
  return m;
}

double kl_f32(const float* p, const float* q, int n) {
  const double mp = *std::max_element(p, p + n), mq = *std::max_element(q, q + n);
  double zp = 0.0, zq = 0.0, k = 0.0;
  for (int i = 0; i < n; ++i) { zp += std::exp(p[i] - mp); zq += std::exp(q[i] - mq); }
  for (int i = 0; i < n; ++i) {
    const double a = p[i] - mp - std::log(zp);
    k += std::exp(a) * (a - (q[i] - mq - std::log(zq)));
  }
  return k;
}

int32_t argmax_vec(const float* v, int n) {
  int32_t best = 0;
  float bv = v[0];
  for (int i = 1; i < n; ++i) {
    if (v[i] > bv) {
      bv = v[i];
      best = i;
    }
  }
  return best;
}

struct Top3 {
  int32_t id[3] = {-1, -1, -1};
  float val[3] = {-1e30f, -1e30f, -1e30f};
  float margin12() const { return val[0] - val[1]; }
};

Top3 top3_vec(const float* v, int n) {
  Top3 t;
  for (int i = 0; i < n; ++i) {
    const float x = v[i];
    if (x > t.val[0]) {
      t.id[2] = t.id[1]; t.val[2] = t.val[1];
      t.id[1] = t.id[0]; t.val[1] = t.val[0];
      t.id[0] = i;       t.val[0] = x;
    } else if (x > t.val[1]) {
      t.id[2] = t.id[1]; t.val[2] = t.val[1];
      t.id[1] = i;       t.val[1] = x;
    } else if (x > t.val[2]) {
      t.id[2] = i;       t.val[2] = x;
    }
  }
  return t;
}

// Returns 1-based rank of target in v if within top-K, else 0.
int topk_rank(const float* v, int n, int32_t target, int K) {
  const float tv = v[target];
  int greater = 0;
  for (int i = 0; i < n; ++i) {
    if (v[i] > tv) {
      ++greater;
      if (greater >= K) return 0;
    }
  }
  return greater + 1;
}

void print_dbg_mm(const char* kind, const float* row, int V,
                  int idx_out, int step, int i, int got,
                  int32_t base_tok, int32_t spec_tok, float conf_i) {
  const Top3 t = top3_vec(row, V);
  const float bval = (base_tok >= 0 && base_tok < V) ? row[base_tok] : 0.0f;
  std::printf("  [DBG-MM %s] pos=%d step=%d i=%d got=%d conf=%.2f "
              "base=%d spec=%d (base_logit=%.4f) top3=[%d:%.4f, %d:%.4f, %d:%.4f] margin12=%.4f\n",
              kind, idx_out, step, i, got, conf_i, base_tok, spec_tok, bval,
              t.id[0], t.val[0], t.id[1], t.val[1], t.id[2], t.val[2], t.margin12());
}

int prune_by_conf(int got, const float* dconf, float thresh) {
  if (got <= 0 || !dconf || thresh <= -1e8f) return got;
  for (int i = 0; i < got; ++i) {
    if (!std::isfinite(dconf[i]) || dconf[i] < thresh) return i;
  }
  return got;
}

// Cross-path (T>1 vs T=1) gate for 40L sparse-MoE FP64-era tolerance:
//   - PASS strictly if cos > 0.990 && tok_match
//   - WARN+PASS if cos > 0.985 && tok_match (exact top-1 match, lower cos)
//   - WARN+PASS if cos > 0.985 && ref argmax is in got top-5 (near-tie)
bool check_cross_path_row(const char* label, int row_idx, double cos,
                          const float* got, const float* ref, int V, bool* warned) {
  const int32_t tg = argmax_vec(got, V);
  const int32_t tr = argmax_vec(ref, V);
  if (tg == tr && cos > 0.990) return true;
  const int rk5 = topk_rank(got, V, tr, 5);
  const Top3 rt = top3_vec(ref, V);
  const Top3 gt = top3_vec(got, V);
  if (tg == tr && cos > 0.985) {
    if (warned) *warned = true;
    std::printf("  [WARN %s row=%d] exact top-1 match, lower cos: cos=%.6f got=%d ref=%d "
                "got_m12=%.4f ref_m12=%.4f\n",
                label, row_idx, cos, tg, tr, gt.margin12(), rt.margin12());
    return true;
  }
  if (tg != tr && cos > 0.985 && rk5 > 0) {
    if (warned) *warned = true;
    std::printf("  [WARN %s row=%d] near-tie: cos=%.6f got=%d ref=%d "
                "ref_in_got_top5=rank%d got_m12=%.4f ref_m12=%.4f\n",
                label, row_idx, cos, tg, tr, rk5, gt.margin12(), rt.margin12());
    return true;
  }
  const int exact_rk = (tg == tr) ? 1 : topk_rank(got, V, tr, V);
  std::printf("  [FAIL %s row=%d] cos=%.6f got=%d ref=%d "
              "ref_rank=%d (top5=%d) got_m12=%.4f ref_m12=%.4f\n",
              label, row_idx, cos, tg, tr, exact_rk, rk5, gt.margin12(), rt.margin12());
  return false;
}

std::vector<int32_t> parse_csv_ids(const std::string& s) {
  std::vector<int32_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(static_cast<int32_t>(std::atoi(item.c_str())));
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  dsv41::Dsv41EngineOptions opts;
  opts.max_seqs = 32;
  opts.max_seq_len = 32768;
  opts.max_prefill_t = 2048;
  opts.enable_engram = true; // auto-loads LM4_G32_FP16 from <model_dir>/engram_ssd/ when present
  opts.dspark_k = 0;
  opts.use_graph = true;
  bool run_prefill512 = true;
  bool debug_spec = false;
  float dspark_conf_thresh = 0.0f;
  int gen_tokens = 64;
  std::vector<int32_t> custom_prompt;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) opts.model_dir = argv[++i];
    else if (a == "--engram-dir" && i + 1 < argc) opts.engram_dir = argv[++i];
    else if (a == "--kernel-dir" && i + 1 < argc) opts.kernel_dir = argv[++i];
    else if (a == "--engram-meta" && i + 1 < argc) opts.engram_meta_bin = argv[++i];
    else if (a == "--load-layers" && i + 1 < argc) opts.load_layers = std::atoi(argv[++i]);
    else if (a == "--max-seqs" && i + 1 < argc) opts.max_seqs = std::atoi(argv[++i]);
    else if (a == "--max-seq-len" && i + 1 < argc) opts.max_seq_len = std::atoi(argv[++i]);
    else if (a == "--max-prefill-t" && i + 1 < argc) opts.max_prefill_t = std::atoi(argv[++i]);
    else if (a == "--ced-tail" && i + 1 < argc) opts.ced_tail = std::atoi(argv[++i]);
    else if (a == "--dspark-k" && i + 1 < argc) opts.dspark_k = std::atoi(argv[++i]);
    else if (a == "--gen-tokens" && i + 1 < argc) gen_tokens = std::max(1, std::atoi(argv[++i]));
    else if (a == "--prompt-ids" && i + 1 < argc) custom_prompt = parse_csv_ids(argv[++i]);
    else if (a == "--dspark-conf-thresh" && i + 1 < argc) dspark_conf_thresh = std::strtof(argv[++i], nullptr);
    else if (a == "--debug-spec") debug_spec = true;
    else if (a == "--no-engram") opts.enable_engram = false;
    else if (a == "--no-prefill512") run_prefill512 = false;
  }

  constexpr int V = dsv41::Config::VOCAB_SIZE;
  int failures = 0;

  htr::HrxOptions hopts;
  hopts.enable_npu = false;
  auto ctx = htr::HrxContext::create(hopts);
  std::printf("[BATCH_GRAPH] GPU=%s arch=%s cu=%u mem=%.1f GiB\n",
              ctx.gpu_name().c_str(), ctx.gpu_arch().c_str(),
              ctx.compute_units(), ctx.total_memory_bytes() / (1024.0 * 1024.0 * 1024.0));

  dsv41::Dsv41Engine engine;
  auto t_load0 = std::chrono::steady_clock::now();
  engine.init(ctx, opts);
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
  std::printf("[BATCH_GRAPH] Loaded %dL (%.2f GiB, dspark=%s %.2f GiB) in %.2f s | "
              "max_seqs=%d max_seq_len=%d | engram=%s | wmma=%s moe_dedup=%s fused_wmma=%s woa8=%s moe_sk=%s | "
              "RSS=%.2f GiB\n",
              engine.weights().loaded_layers(),
              engine.weights().resident_bytes() / (1024.0 * 1024.0 * 1024.0),
              engine.dspark_ready() ? "ON" : "OFF",
              engine.weights().dspark().resident_bytes / (1024.0 * 1024.0 * 1024.0),
              load_s, engine.max_seqs(), engine.max_seq_len(),
              engine.engram_ready() ? "ON" : "OFF",
              engine.htr_kernels().wmma_ready() ? "ON" : "OFF",
              engine.htr_kernels().has_moe_dedup() ? "ON" : "OFF",
              engine.htr_kernels().has_fused_wmma() ? "ON" : "OFF",
              engine.htr_kernels().has_woa8_packed() ? "ON" : "OFF",
              engine.htr_kernels().has_moe_gemv_sk() ? "ON" : "OFF",
              read_proc_kib("VmRSS:") / (1024.0 * 1024.0));

  // -------------------------------------------------------------------------
  // Test 1: HrxGraph T=1 ON vs OFF (cos > 0.99999, exact greedy tokens)
  // -------------------------------------------------------------------------
  {
    const std::vector<int32_t> prompt = {0, 671, 6102, 294, 8760, 344};
    constexpr int kSteps = 8;
    std::vector<float> logits_off(static_cast<size_t>(kSteps) * V);
    std::vector<float> logits_on(static_cast<size_t>(kSteps) * V);
    std::vector<int32_t> toks_off, toks_on;

    // Eager reference (slot 1 bypasses slot-0 HrxGraph)
    engine.prefill_slot(1, prompt.data(), static_cast<int>(prompt.size()), nullptr);
    int32_t tok = 11111;
    for (int s = 0; s < kSteps; ++s) {
      const int slot = 1;
      engine.decode_batch(&slot, &tok, 1, logits_off.data() + static_cast<size_t>(s) * V);
      tok = argmax_vec(logits_off.data() + static_cast<size_t>(s) * V, V);
      toks_off.push_back(tok);
    }

    // Graphed slot 0 decode (warmup step captures once, remaining steps replay 0-recapture)
    engine.prefill_slot(0, prompt.data(), static_cast<int>(prompt.size()), nullptr);
    tok = 11111;
    auto tg0 = std::chrono::steady_clock::now();
    for (int s = 0; s < kSteps; ++s) {
      tok = engine.decode_step(tok, logits_on.data() + static_cast<size_t>(s) * V);
      toks_on.push_back(tok);
    }
    const double graph_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();

    double min_cos = 1.0;
    bool tok_match = (toks_off == toks_on);
    for (int s = 0; s < kSteps; ++s) {
      auto m = compare_f32(logits_on.data() + static_cast<size_t>(s) * V,
                           logits_off.data() + static_cast<size_t>(s) * V, V);
      min_cos = std::min(min_cos, m.cos);
    }
    const bool pass = (min_cos > 0.99999) && tok_match;
    if (!pass) ++failures;
    std::printf("[TEST 1] HrxGraph T=1 ON vs OFF: min_cos=%.7f tok_match=%s avg=%.2f ms/tok -> %s\n",
                min_cos, tok_match ? "YES" : "NO", graph_ms / kSteps, pass ? "PASS" : "FAIL");
  }

  // -------------------------------------------------------------------------
  // Test 2A: B=4 decode_batch vs 4x B=1 (mixed prompt lengths & Engram tails)
  // -------------------------------------------------------------------------
  auto run_batch_test = [&](const char* label, int B) {
    const std::vector<std::vector<int32_t>> all_prompts = {
        {0, 671, 6102, 294, 8760, 344},
        {0, 128799, 77666, 288, 9504, 482, 28, 223, 2402, 343},
        {0, 100, 200, 300, 400},
        {0, 512, 1024, 1536, 2048, 2560, 3072, 3584},
        {0, 3465, 10150, 3913, 3395, 361, 855, 313, 8593},
        {0, 19923, 14, 2058, 3, 671, 4787},
        {0, 39, 438, 83359, 64, 20, 14, 71126, 65, 18, 64},
        {0, 223, 6895, 18009, 25744, 18, 41638, 13757, 16, 455, 6102, 294},
        {0, 17, 256, 789, 1024, 4321, 99},
        {0, 42, 888, 1234, 5678, 9012, 345, 678, 901},
        {0, 77, 154, 231, 308, 385, 462},
        {0, 9, 18, 27, 36, 45, 54, 63, 72, 81, 90},
        {0, 314, 159, 265, 358, 979, 323, 846},
        {0, 271, 828, 182, 845, 904, 523},
        {0, 11, 22, 33, 44, 55, 66, 77, 88},
        {0, 1001, 2002, 3003, 4004, 5005},
    };
    const int32_t all_next_toks[16] = {
        11111, 222, 500, 4096, 1354, 1060, 24219, 8760,
        701, 1402, 2103, 2804, 3505, 4206, 4907, 5608
    };
    std::vector<int> slot_ids(static_cast<size_t>(B));
    std::vector<int32_t> next_toks(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
      slot_ids[static_cast<size_t>(b)] = b;
      next_toks[static_cast<size_t>(b)] = all_next_toks[b];
    }
    std::vector<float> ref_logits(static_cast<size_t>(B) * V);
    std::vector<float> bat_logits(static_cast<size_t>(B) * V);

    // Bx sequential B=1
    for (int b = 0; b < B; ++b) {
      engine.prefill_slot(b, all_prompts[b].data(), static_cast<int>(all_prompts[b].size()), nullptr);
      engine.decode_batch(&slot_ids[b], &next_toks[b], 1,
                          ref_logits.data() + static_cast<size_t>(b) * V);
    }

    // Single batched step from identical prefilled states
    for (int b = 0; b < B; ++b) {
      engine.prefill_slot(b, all_prompts[b].data(), static_cast<int>(all_prompts[b].size()), nullptr);
    }
    auto tb0 = std::chrono::steady_clock::now();
    engine.decode_batch(slot_ids.data(), next_toks.data(), B, bat_logits.data());
    const double bat_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();

    double min_cos = 1.0;
    bool tok_match = true;
    bool rows_ok = true;
    bool warned = false;
    bool warned_cos = false;
    for (int b = 0; b < B; ++b) {
      const float* g_row = bat_logits.data() + static_cast<size_t>(b) * V;
      const float* r_row = ref_logits.data() + static_cast<size_t>(b) * V;
      auto m = compare_f32(g_row, r_row, V);
      min_cos = std::min(min_cos, m.cos);
      const int32_t tg = argmax_vec(g_row, V);
      const int32_t tr = argmax_vec(r_row, V);
      if (tg != tr) tok_match = false;
      if (B >= 16 && tg == tr && m.cos <= 0.990 && m.cos > 0.980) {
        warned_cos = true;
        const Top3 gt = top3_vec(g_row, V);
        const Top3 rt = top3_vec(r_row, V);
        std::printf("  [WARN %s row=%d] exact top-1 match, lower cos: cos=%.6f got=%d ref=%d "
                    "got_m12=%.4f ref_m12=%.4f\n",
                    label, b, m.cos, tg, tr, gt.margin12(), rt.margin12());
      } else if (!check_cross_path_row(label, b, m.cos, g_row, r_row, V, &warned)) {
        rows_ok = false;
      }
    }
    const double cos_floor = warned_cos ? 0.980 : (warned ? 0.985 : 0.990);
    const bool pass = rows_ok && (min_cos > cos_floor);
    if (!pass) ++failures;
    const char* status = !pass ? "FAIL"
                               : (warned_cos ? "PASS (WARN cos)"
                                             : (warned ? "PASS (WARN near-tie)" : "PASS"));
    std::printf("[%s] B=%d decode_batch vs %dx B=1: min_cos=%.6f tok_match=%s "
                "bat=%.2f ms (agg=%.2f tok/s) -> %s\n",
                label, B, B, min_cos, tok_match ? "YES" : "NO",
                bat_ms, (B * 1000.0) / bat_ms, status);
  };

  if (engine.max_seqs() >= 4) {
    run_batch_test("TEST 2A", 4);
  }
  if (engine.max_seqs() >= 8) {
    run_batch_test("TEST 2B", 8);
  } else {
    std::printf("[TEST 2B] B=8 decode_batch: SKIPPED (max_seqs=%d < 8)\n", engine.max_seqs());
  }

  // Test 2C: B=16 decode_batch accuracy spot-check + steady-state replay throughput
  if (engine.max_seqs() >= 16) {
    run_batch_test("TEST 2C", 16);
    std::vector<int> slot_ids(16);
    std::vector<int32_t> toks(16);
    for (int b = 0; b < 16; ++b) {
      slot_ids[static_cast<size_t>(b)] = b;
      toks[static_cast<size_t>(b)] = 100 + b * 37;
    }
    std::vector<float> tmp_logits(static_cast<size_t>(16) * V);
    const std::vector<int32_t> p16 = {0, 671, 6102, 294, 8760, 344};
    for (int b = 0; b < 16; ++b) {
      engine.prefill_slot(b, p16.data(), static_cast<int>(p16.size()), nullptr);
    }
    // Warmup/capture
    engine.decode_batch(slot_ids.data(), toks.data(), 16, tmp_logits.data());
    constexpr int kReps = 3;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
      engine.decode_batch(slot_ids.data(), toks.data(), 16, tmp_logits.data());
    }
    const double rep_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kReps;
    std::printf("[TEST 2C-PERF] B=16 steady-state decode_batch: %.2f ms (agg=%.2f tok/s)\n",
                rep_ms, (16.0 * 1000.0) / rep_ms);
  } else {
    std::printf("[TEST 2C] B=16 decode_batch: SKIPPED (max_seqs=%d < 16)\n", engine.max_seqs());
  }

  // Test 2D: HrxGraph decode_batch ON vs OFF for B=4, B=8, B=16, B=24, and B=32 (0-recapture)
  auto run_batch_graph_cmp = [&](int B) {
    if (engine.max_seqs() < B) {
      std::printf("[TEST 2D] B=%d HrxGraph ON vs OFF: SKIPPED (max_seqs=%d < %d)\n",
                  B, engine.max_seqs(), B);
      return;
    }
    if (!engine.htr_kernels().has_moe_dedup()) {
      std::printf("[TEST 2D] B=%d HrxGraph ON vs OFF: SKIPPED (moe_dedup=OFF)\n", B);
      return;
    }
    const std::vector<std::vector<int32_t>> prompts = {
        {0, 671, 6102, 294, 8760, 344},
        {0, 128799, 77666, 288, 9504, 482, 28, 223, 2402, 343},
        {0, 100, 200, 300, 400},
        {0, 512, 1024, 1536, 2048, 2560, 3072, 3584},
        {0, 3465, 10150, 3913, 3395, 361, 855, 313, 8593},
        {0, 19923, 14, 2058, 3, 671, 4787},
        {0, 39, 438, 83359, 64, 20, 14, 71126, 65, 18, 64},
        {0, 223, 6895, 18009, 25744, 18, 41638, 13757, 16, 455, 6102, 294},
        {0, 42, 1337, 2025, 777, 888, 999},
        {0, 17, 34, 51, 68, 85, 102, 119, 136, 153},
        {0, 9001, 1234, 5678, 4321},
        {0, 314, 159, 265, 358, 979, 323, 846},
        {0, 271, 828, 182, 845, 904, 523, 536, 28},
        {0, 1023, 2047, 4095, 8191, 16383, 32767},
        {0, 50, 150, 250, 350, 450, 550, 650, 750, 850, 950},
        {0, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021, 2223, 2425},
        {0, 61, 122, 183, 244, 305, 366, 427},
        {0, 73, 146, 219, 292, 365, 438, 511, 584, 657},
        {0, 89, 178, 267, 356, 445},
        {0, 101, 202, 303, 404, 505, 606, 707, 808},
        {0, 131, 262, 393, 524, 655, 786},
        {0, 151, 302, 453, 604, 755, 906, 1057, 1208, 1359, 1510},
        {0, 191, 382, 573, 764, 955},
        {0, 211, 422, 633, 844, 1055, 1266, 1477},
        {0, 227, 454, 681, 908},
        {0, 239, 478, 717, 956, 1195, 1434},
        {0, 251, 502, 753, 1004, 1255, 1506, 1757, 2008},
        {0, 263, 526, 789, 1052, 1315},
        {0, 277, 554, 831, 1108, 1385, 1662, 1939},
        {0, 283, 566, 849, 1132, 1415, 1698, 1981, 2264, 2547},
        {0, 293, 586, 879, 1172, 1465, 1758},
        {0, 307, 614, 921, 1228, 1535, 1842, 2149},
    };
    const int32_t step_toks[32] = {
        11111, 222, 500, 4096, 1354, 1060, 24219, 8760,
        333, 1777, 2888, 5432, 6789, 9876, 12345, 23456,
        4141, 5252, 6363, 7474, 8585, 9696, 10707, 11818,
        12929, 13031, 14141, 15252, 16363, 17474, 18585, 19696};
    std::vector<int> slot_ids(static_cast<size_t>(B));
    std::vector<int32_t> next_toks(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
      slot_ids[static_cast<size_t>(b)] = b;
      next_toks[static_cast<size_t>(b)] = step_toks[b];
    }
    std::vector<float> logits_off(static_cast<size_t>(B) * V);
    std::vector<float> logits_on(static_cast<size_t>(B) * V);

    // Correctness check across 3 consecutive steps (exercises both even->odd and odd->even
    // pos transitions inside super_g replay with zero recapture).
    constexpr int kCmpSteps = 3;
    std::vector<float> logits_off_steps(static_cast<size_t>(kCmpSteps) * static_cast<size_t>(B) * V);
    ::setenv("DSV41_DISABLE_BATCH_GRAPH", "1", 1);
    for (int b = 0; b < B; ++b) {
      engine.prefill_slot(b, prompts[b].data(), static_cast<int>(prompts[b].size()), nullptr);
    }
    for (int st = 0; st < kCmpSteps; ++st) {
      std::vector<int32_t> cur_toks(static_cast<size_t>(B));
      for (int b = 0; b < B; ++b) cur_toks[static_cast<size_t>(b)] = next_toks[static_cast<size_t>(b)] + st;
      engine.decode_batch(slot_ids.data(), cur_toks.data(), B,
                          logits_off_steps.data() + static_cast<size_t>(st) * static_cast<size_t>(B) * V);
    }

    ::setenv("DSV41_DISABLE_BATCH_GRAPH", "0", 1);
    for (int b = 0; b < B; ++b) {
      engine.prefill_slot(b, prompts[b].data(), static_cast<int>(prompts[b].size()), nullptr);
    }
    double min_cos = 1.0;
    bool tok_match = true;
    for (int st = 0; st < kCmpSteps; ++st) {
      std::vector<int32_t> cur_toks(static_cast<size_t>(B));
      for (int b = 0; b < B; ++b) cur_toks[static_cast<size_t>(b)] = next_toks[static_cast<size_t>(b)] + st;
      // Captures batch_graphs[B] lazily on st==0, replays on st==1,2
      engine.decode_batch(slot_ids.data(), cur_toks.data(), B, logits_on.data());
      const float* off_step = logits_off_steps.data() + static_cast<size_t>(st) * static_cast<size_t>(B) * V;
      for (int b = 0; b < B; ++b) {
        const float* g_row = logits_on.data() + static_cast<size_t>(b) * V;
        const float* r_row = off_step + static_cast<size_t>(b) * V;
        auto m = compare_f32(g_row, r_row, V);
        min_cos = std::min(min_cos, m.cos);
        if (argmax_vec(g_row, V) != argmax_vec(r_row, V)) tok_match = false;
      }
    }

    // Timing comparison (steady-state consecutive decode steps)
    constexpr int kReps = 5;
    ::setenv("DSV41_DISABLE_BATCH_GRAPH", "1", 1);
    for (int b = 0; b < B; ++b) {
      engine.prefill_slot(b, prompts[b].data(), static_cast<int>(prompts[b].size()), nullptr);
    }
    auto t_off0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
      engine.decode_batch(slot_ids.data(), next_toks.data(), B, logits_off.data());
    }
    const double off_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_off0).count() / kReps;

    ::setenv("DSV41_DISABLE_BATCH_GRAPH", "0", 1);
    for (int b = 0; b < B; ++b) {
      engine.prefill_slot(b, prompts[b].data(), static_cast<int>(prompts[b].size()), nullptr);
    }
    auto t_on0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
      engine.decode_batch(slot_ids.data(), next_toks.data(), B, logits_on.data());
    }
    const double on_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_on0).count() / kReps;

    ::unsetenv("DSV41_DISABLE_BATCH_GRAPH");
    const char* sg_env = std::getenv("DSV41_NO_SUPER_GRAPH");
    const bool sg_dis = (sg_env && std::atoi(sg_env) != 0);
    const char* ba_env = std::getenv("DSV41_NO_BATCH_ATTN");
    const bool ba_dis = (ba_env && std::atoi(ba_env) != 0);
    int max_pos_after = 0;
    for (int b = 0; b < B; ++b) {
      max_pos_after = std::max(max_pos_after, engine.slot_pos(b));
    }
    const bool sg_active = !sg_dis && !ba_dis &&
                           engine.weights().loaded_layers() == dsv41::Config::NUM_LAYERS &&
                           engine.htr_kernels().has_moe_dedup() &&
                           B <= 32 &&
                           max_pos_after <= dsv41::Config::INDEX_TOPK;
    const bool pass = (min_cos > 0.99999) && tok_match;
    if (!pass) ++failures;
    std::printf("[TEST 2D] B=%d HrxGraph ON vs OFF (super_g=%s): min_cos=%.7f tok_match=%s "
                "off=%.2f ms on=%.2f ms (%.2fx, agg=%.2f tok/s) -> %s\n",
                B, sg_active ? "ON" : "OFF", min_cos, tok_match ? "YES" : "NO",
                off_ms, on_ms, off_ms / on_ms, (B * 1000.0) / on_ms,
                pass ? "PASS" : "FAIL");

    if (B == 16 || B == 24 || B == 32) {
      ::setenv("DSV41_DISABLE_BATCH_GRAPH", "0", 1);
      std::vector<int32_t> argmax_gpu(static_cast<size_t>(B), -1);
      for (int b = 0; b < B; ++b) {
        engine.prefill_slot(b, prompts[b].data(), static_cast<int>(prompts[b].size()), nullptr);
      }
      engine.decode_batch(slot_ids.data(), next_toks.data(), B, logits_on.data());

      for (int b = 0; b < B; ++b) {
        engine.prefill_slot(b, prompts[b].data(), static_cast<int>(prompts[b].size()), nullptr);
      }
      engine.decode_batch_argmax(slot_ids.data(), next_toks.data(), B, argmax_gpu.data());

      int argmax_mismatches = 0;
      for (int b = 0; b < B; ++b) {
        const float* g_row = logits_on.data() + static_cast<size_t>(b) * V;
        const int32_t cpu_id = argmax_vec(g_row, V);
        if (argmax_gpu[static_cast<size_t>(b)] != cpu_id) {
          ++argmax_mismatches;
          std::printf("  [FAIL TEST 2D-ARGMAX row=%d] gpu=%d cpu=%d\n",
                      b, argmax_gpu[static_cast<size_t>(b)], cpu_id);
        }
      }

      // Steady-state timing comparison: decode_batch (+D2H) vs decode_batch_argmax (zero-copy)
      for (int b = 0; b < B; ++b) {
        engine.prefill_slot(b, prompts[b].data(), static_cast<int>(prompts[b].size()), nullptr);
      }
      auto t_am0 = std::chrono::steady_clock::now();
      for (int r = 0; r < kReps; ++r) {
        engine.decode_batch_argmax(slot_ids.data(), next_toks.data(), B, argmax_gpu.data());
      }
      const double am_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_am0).count() / kReps;
      ::unsetenv("DSV41_DISABLE_BATCH_GRAPH");

      const bool am_pass = (argmax_mismatches == 0);
      if (!am_pass) ++failures;
      std::printf("[TEST 2D-ARGMAX] B=%d GPU vs CPU argmax (super_g=%s): mismatches=%d/%d "
                  "decode_batch=%.2f ms decode_batch_argmax=%.2f ms (delta=%+.2f ms, agg=%.2f tok/s) -> %s\n",
                  B, sg_active ? "ON" : "OFF", argmax_mismatches, B, on_ms, am_ms, am_ms - on_ms,
                  (B * 1000.0) / am_ms, am_pass ? "PASS" : "FAIL");
    }
  };
  run_batch_graph_cmp(4);
  run_batch_graph_cmp(8);
  run_batch_graph_cmp(16);
  if (engine.max_seqs() >= 24) {
    run_batch_graph_cmp(24);
  }
  if (engine.max_seqs() >= 32) {
    run_batch_graph_cmp(32);
    std::vector<int> s32(32);
    std::vector<int32_t> t32(32);
    for (int b = 0; b < 32; ++b) {
      s32[static_cast<size_t>(b)] = b;
      t32[static_cast<size_t>(b)] = 100 + b * 37;
    }
    std::vector<int32_t> am32(32, -1);
    const std::vector<int32_t> p32 = {0, 671, 6102, 294, 8760, 344};
    for (int b = 0; b < 32; ++b) {
      engine.prefill_slot(b, p32.data(), static_cast<int>(p32.size()), nullptr);
    }
    engine.decode_batch_argmax(s32.data(), t32.data(), 32, am32.data());
    constexpr int kReps32 = 3;
    auto t0_32 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps32; ++r) {
      engine.decode_batch_argmax(s32.data(), t32.data(), 32, am32.data());
    }
    const double ms32 =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_32).count() / kReps32;
    std::printf("[TEST 2E-PERF] B=32 steady-state decode_batch_argmax: %.2f ms (agg=%.2f tok/s)\n",
                ms32, (32.0 * 1000.0) / ms32);
  }

  // -------------------------------------------------------------------------
  // Test 3A/3B: verify_slot (K+1=6) vs seq, HrxGraph T=6 ON vs OFF,
  // Test 4A/4B: pure T=1 exact rollback & speculative verify(T=6) -> rollback(-3)
  // -------------------------------------------------------------------------
  {
    const std::vector<int32_t> prompt = {0, 671, 6102, 294, 8760, 344};
    constexpr int kK1 = 6;
    const int32_t draft_seq[kK1] = {11111, 16, 983, 344, 295, 270};
    std::vector<float> seq_logits(static_cast<size_t>(kK1) * V);
    std::vector<float> ver_off_logits(static_cast<size_t>(kK1) * V);
    std::vector<float> ver_on_logits(static_cast<size_t>(kK1) * V);

    // Pure T=1 sequential reference (slot 0, graphed T=1)
    engine.prefill_slot(0, prompt.data(), static_cast<int>(prompt.size()), nullptr);
    auto ts0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kK1; ++i) {
      (void)engine.decode_step(draft_seq[i], seq_logits.data() + static_cast<size_t>(i) * V);
    }
    const double seq_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

    // Test 3A: verify_slot(T=6) eager on slot 1 (bypasses slot-0 HrxGraph) vs seq T=1
    engine.prefill_slot(1, prompt.data(), static_cast<int>(prompt.size()), nullptr);
    auto tv_off0 = std::chrono::steady_clock::now();
    engine.verify_slot(1, draft_seq, kK1, ver_off_logits.data());
    const double ver_off_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_off0).count();

    // Test 3A on real text. Rounding alone can swap two experts with nearly equal router scores, so a row may agree
    // with the plain decode run or with any of 8 whose history has a few bits flipped. The mean KL is against the
    // plain run only. In 40 normal runs it stayed under 0.00084; losing one history entry gave at least 0.00106.
    {
      dsv41::Dsv41Tokenizer tok;
      std::string tok_err;
      if (!tok.load(opts.model_dir, &tok_err)) throw std::runtime_error("tokenizer: " + tok_err);
      constexpr int kRefs = 9;
      const size_t kv_row = static_cast<size_t>(dsv41::Config::HEAD_DIM) * sizeof(uint16_t);
      auto stage = ctx.alloc_buffer(static_cast<size_t>(dsv41::Config::SLIDING_WINDOW) * kv_row, true, true);
      std::vector<std::vector<float>> refs(kRefs, std::vector<float>(static_cast<size_t>(kK1) * V));
      std::vector<float> got(static_cast<size_t>(kK1) * V);
      double min_cos = 1.0, kl_sum = 0.0;
      int rows = 0, wrong_top = 0;
      for (const char* text : kVerifyPassages) {
        const std::vector<int32_t> t = tok.encode(text, true);
        const int n_hist = static_cast<int>(t.size()) - kK1;
        const size_t hist_bytes = static_cast<size_t>(std::min(n_hist, dsv41::Config::SLIDING_WINDOW)) * kv_row;
        for (int s = 0; s < kRefs; ++s) {
          engine.prefill_slot(0, t.data(), n_hist, nullptr);
          if (s > 0) {
            ctx.copy_d2d(engine.win_kv_pool_[0], 0, stage, 0, hist_bytes);
            ctx.sync();
            std::mt19937 rng(static_cast<unsigned>(s));
            auto* h = static_cast<uint16_t*>(stage.host_ptr());
            for (int k = 0; k < 20; ++k) h[rng() % (hist_bytes / 2)] ^= 1;
            ctx.copy_d2d(stage, 0, engine.win_kv_pool_[0], 0, hist_bytes);
            ctx.sync();
          }
          for (int i = 0; i < kK1; ++i) {
            (void)engine.decode_step(t[static_cast<size_t>(n_hist + i)], refs[static_cast<size_t>(s)].data() + static_cast<size_t>(i) * V);
          }
        }
        engine.prefill_slot(1, t.data(), n_hist, nullptr);
        engine.verify_slot(1, t.data() + n_hist, kK1, got.data());
        for (int i = 0; i < kK1; ++i, ++rows) {
          const float* g = got.data() + static_cast<size_t>(i) * V;
          double best = -1.0;
          bool top = false;
          for (const auto& ref : refs) {
            const float* r = ref.data() + static_cast<size_t>(i) * V;
            best = std::max(best, compare_f32(g, r, V).cos);
            top |= argmax_vec(g, V) == argmax_vec(r, V);
          }
          min_cos = std::min(min_cos, best);
          wrong_top += !top;
          kl_sum += kl_f32(refs[0].data() + static_cast<size_t>(i) * V, g, V);
        }
      }
      const double mean_kl = kl_sum / rows;
      const bool pass = min_cos > 0.990 && wrong_top == 0 && mean_kl < 0.001;
      if (!pass) ++failures;
      std::printf("[TEST 3A] %d tokens of real text, 6 together vs one at a time: min_cos=%.6f mean_kl=%.6f "
                  "wrong_top=%d ver=%.2f ms (seq=%.2f ms) -> %s\n",
                  rows, min_cos, mean_kl, wrong_top, ver_off_ms, seq_ms, pass ? "PASS" : "FAIL");
    }

    // Test 3A-LAYER: every layer gets the T=1 run's input, so errors cannot build up and a wrong layer shows directly.
    {
      using dsv41::Config;
      const int n_l = engine.weights().loaded_layers();
      const size_t h_b = static_cast<size_t>(Config::HC_DIM) * sizeof(uint16_t);
      const size_t p_b = static_cast<size_t>(Config::HC_MULT) * sizeof(float);
      const size_t k_b = static_cast<size_t>(Config::TOP_K) * sizeof(int32_t);
      struct LayerOut { std::vector<uint8_t> h, pre; std::vector<int32_t> experts; };
      std::vector<LayerOut> ref(static_cast<size_t>(kK1 * n_l));
      auto topk = ctx.alloc_buffer(static_cast<size_t>(kK1) * k_b, true, true);
      std::vector<double> errs;
      int swaps = 0;
      auto hook = [&](int row0, bool record) {
        return dsv41::StageDumpHook([&, row0, record](int l, const char* stage, const void*, int T, int, bool) {
          if (l < 0 || l >= n_l || std::strcmp(stage, "res_out") != 0) return;
          ctx.copy_d2d(engine.b_topk_idx_, 0, topk, 0, static_cast<size_t>(T) * k_b);
          ctx.sync();
          for (int t = 0; t < T; ++t) {
            LayerOut& r = ref[static_cast<size_t>((row0 + t) * n_l + l)];
            auto* h = static_cast<uint8_t*>(engine.b_h_.host_ptr()) + static_cast<size_t>(t) * h_b;
            auto* pre = static_cast<uint8_t*>(engine.b_mhc_pre_.host_ptr()) + static_cast<size_t>(t) * p_b;
            const auto* ids = static_cast<const int32_t*>(topk.host_ptr()) + t * Config::TOP_K;
            std::vector<int32_t> experts(ids, ids + Config::TOP_K);
            std::sort(experts.begin(), experts.end());
            if (record) {
              r.h.assign(h, h + h_b);
              r.pre.assign(pre, pre + p_b);
              r.experts = experts;
              continue;
            }
            if (experts != r.experts) {
              ++swaps;
            } else {
              double dd = 0.0, rr = 0.0;
              for (size_t i = 0; i < h_b; i += 2) {
                const uint32_t gu = static_cast<uint32_t>(h[i] | (h[i + 1] << 8)) << 16;
                const uint32_t ru = static_cast<uint32_t>(r.h[i] | (r.h[i + 1] << 8)) << 16;
                float g, f;
                std::memcpy(&g, &gu, 4);
                std::memcpy(&f, &ru, 4);
                dd += (double(g) - f) * (double(g) - f);
                rr += double(f) * f;
              }
              errs.push_back(std::sqrt(dd / rr));
            }
            std::memcpy(h, r.h.data(), h_b);
            std::memcpy(pre, r.pre.data(), p_b);
          }
        });
      };
      const int p0 = static_cast<int>(prompt.size());
      std::vector<float> scratch(static_cast<size_t>(kK1) * V);
      engine.prefill_slot(0, prompt.data(), p0, nullptr);
      for (int i = 0; i < kK1; ++i) {
        engine.forward_chunk_slot(0, draft_seq + i, 1, p0 + i, true, false, scratch.data(), hook(i, true));
      }
      engine.prefill_slot(1, prompt.data(), p0, nullptr);
      engine.forward_chunk_slot(1, draft_seq, kK1, p0, true, true, scratch.data(), hook(0, false));
      std::sort(errs.begin(), errs.end());
      const double med = errs.empty() ? 1.0 : errs[errs.size() / 2];
      const double worst = errs.empty() ? 1.0 : errs.back();
      const bool pass = med < 0.003 && worst < 0.006 && swaps <= 4;  // measured: 0.0018, 0.0033, 1
      if (!pass) ++failures;
      std::printf("[TEST 3A-LAYER] same input, T=6 vs T=1: layer error median=%.5f worst=%.5f expert swaps=%d/%d -> %s\n",
                  med, worst, swaps, kK1 * n_l, pass ? "PASS" : "FAIL");
    }

    // Test 3B: HrxGraph T=6 ON (slot 0) vs OFF (slot 1)
    double ver_on_ms = ver_off_ms;
    if (engine.htr_kernels().has_moe_dedup()) {
      // Warmup call captures verify_graphs[6] once (0 recaptures on subsequent calls)
      engine.prefill_slot(0, prompt.data(), static_cast<int>(prompt.size()), nullptr);
      engine.verify_slot(0, draft_seq, kK1, ver_on_logits.data());

      constexpr int kReps = 5;
      double sum_on = 0.0;
      double sum_off = 0.0;
      for (int r = 0; r < kReps; ++r) {
        engine.prefill_slot(1, prompt.data(), static_cast<int>(prompt.size()), nullptr);
        auto t0 = std::chrono::steady_clock::now();
        engine.verify_slot(1, draft_seq, kK1, ver_off_logits.data());
        sum_off += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        engine.prefill_slot(0, prompt.data(), static_cast<int>(prompt.size()), nullptr);
        auto t1 = std::chrono::steady_clock::now();
        engine.verify_slot(0, draft_seq, kK1, ver_on_logits.data());
        sum_on += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
      }
      const double avg_off = sum_off / kReps;
      ver_on_ms = sum_on / kReps;

      double min_cos_g6 = 1.0;
      bool tok_match_g6 = true;
      for (int i = 0; i < kK1; ++i) {
        auto m = compare_f32(ver_on_logits.data() + static_cast<size_t>(i) * V,
                             ver_off_logits.data() + static_cast<size_t>(i) * V, V);
        min_cos_g6 = std::min(min_cos_g6, m.cos);
        int32_t tg = argmax_vec(ver_on_logits.data() + static_cast<size_t>(i) * V, V);
        int32_t tr = argmax_vec(ver_off_logits.data() + static_cast<size_t>(i) * V, V);
        if (tg != tr) tok_match_g6 = false;
      }
      const bool pass_3b = (min_cos_g6 > 0.99999) && tok_match_g6;
      if (!pass_3b) ++failures;
      std::printf("[TEST 3B] HrxGraph T=6 ON vs OFF: min_cos=%.7f tok_match=%s "
                  "off=%.2f ms on=%.2f ms (%.2fx) -> %s\n",
                  min_cos_g6, tok_match_g6 ? "YES" : "NO",
                  avg_off, ver_on_ms, avg_off / ver_on_ms, pass_3b ? "PASS" : "FAIL");
    } else {
      std::printf("[TEST 3B] HrxGraph T=6 ON vs OFF: SKIPPED (moe_dedup=OFF)\n");
    }

    // -----------------------------------------------------------------------
    // Test 4A: Pure T=1 exact rollback
    //   decode(3) -> decode(3) -> rollback(-3) -> decode(1) vs decode(3) -> decode(1)
    //   Stops at odd pos=9 to exercise cr=2 comp_carry_kv/sc ring restoration
    // -----------------------------------------------------------------------
    {
      std::vector<float> rb_t1_logits(V);
      engine.prefill_slot(0, prompt.data(), static_cast<int>(prompt.size()), nullptr);
      for (int i = 0; i < 6; ++i) {
        (void)engine.decode_step(draft_seq[i], nullptr);
      }
      const int pos_before_t1 = engine.slot_pos(0);
      engine.rollback_slot(0, 3);
      const int pos_after_t1 = engine.slot_pos(0);
      const int32_t rb_t1_tok = engine.decode_step(draft_seq[3], rb_t1_logits.data());
      const int32_t ref_tok = argmax_vec(seq_logits.data() + 3ULL * V, V);
      auto m_t1 = compare_f32(rb_t1_logits.data(), seq_logits.data() + 3ULL * V, V);

      // Also verify rollback all the way to pos=0
      engine.rollback_slot(0, engine.slot_pos(0));
      const int pos_zero = engine.slot_pos(0);

      const bool pass_4a = (pos_before_t1 == 12) && (pos_after_t1 == 9) &&
                           (pos_zero == 0) && (rb_t1_tok == ref_tok) &&
                           (m_t1.cos > 0.999999);
      if (!pass_4a) ++failures;
      std::printf("[TEST 4A] pure T=1 rollback(-3): pos %d->%d (zero=%d) "
                  "cos=%.7f rel_l2=%.3e tok=%d (ref=%d) -> %s\n",
                  pos_before_t1, pos_after_t1, pos_zero,
                  m_t1.cos, m_t1.rel_l2, rb_t1_tok, ref_tok, pass_4a ? "PASS" : "FAIL");
    }

    // -----------------------------------------------------------------------
    // Test 4B: Speculative verify_slot(T=6) -> rollback(-3) -> decode(1)
    //   Compared against pure T=1 seq_logits[3] (delta reflects T=6 vs T=1 KV/carry order).
    // -----------------------------------------------------------------------
    {
      engine.prefill_slot(0, prompt.data(), static_cast<int>(prompt.size()), nullptr);
      engine.verify_slot(0, draft_seq, kK1, ver_on_logits.data());
      const int pos_before = engine.slot_pos(0);
      engine.rollback_slot(0, 3);
      const int pos_after = engine.slot_pos(0);
      std::vector<float> rb_logits(V);
      const int32_t rb_tok = engine.decode_step(draft_seq[3], rb_logits.data());
      const int32_t ref_tok = argmax_vec(seq_logits.data() + 3ULL * V, V);
      auto m_rb = compare_f32(rb_logits.data(), seq_logits.data() + 3ULL * V, V);
      auto m_ver3 = compare_f32(ver_on_logits.data() + 3ULL * V, seq_logits.data() + 3ULL * V, V);
      bool warned_4b = false;
      const bool row_ok_4b = check_cross_path_row("TEST 4B", 3, m_rb.cos,
                                                  rb_logits.data(), seq_logits.data() + 3ULL * V,
                                                  V, &warned_4b);
      const bool pass_4b = (pos_after == pos_before - 3) && row_ok_4b;
      if (!pass_4b) ++failures;
      std::printf("[TEST 4B] spec verify(T=6)->rollback(-3): pos %d->%d "
                  "cos=%.6f (ver[3]_vs_seq=%.6f) tok=%d (ref=%d) -> %s\n",
                  pos_before, pos_after, m_rb.cos, m_ver3.cos,
                  rb_tok, ref_tok,
                  pass_4b ? (warned_4b ? "PASS (WARN near-tie)" : "PASS") : "FAIL");
    }
  }

  // -------------------------------------------------------------------------
  // Test 5: DSpark-5 draft smoke + E2E 64-token greedy speculative decoding
  // -------------------------------------------------------------------------
  if (opts.dspark_k > 0) {
    if (!engine.dspark_ready()) {
      std::printf("[TEST 5] DSpark-%d: NOT READY -> FAIL\n", opts.dspark_k);
      ++failures;
    } else {
      // Realistic Python Fibonacci prompt tokenized with DeepSeek-V4.1 (from tok_ref_cases.json)
      const std::vector<int32_t> default_prompt = {
          0, 3465, 10150, 3913, 3395, 361, 855, 313, 8593, 223, 19, 28, 1354, 313,
          201, 361, 1354, 10150, 3913, 15, 19, 11, 940, 10150, 3913, 15, 20, 682,
      };
      const std::vector<int32_t>& prompt = custom_prompt.empty() ? default_prompt : custom_prompt;
      const int K = std::min(opts.dspark_k, dsv41::Config::DSPARK_BLOCK_SIZE);

      // 5A: Draft smoke
      {
        std::vector<float> p_logits(V);
        engine.prefill_slot(0, prompt.data(), static_cast<int>(prompt.size()), p_logits.data());
        const int32_t last_tok = argmax_vec(p_logits.data(), V);
        int32_t dtoks[dsv41::Config::DSPARK_BLOCK_SIZE] = {};
        float dconf[dsv41::Config::DSPARK_BLOCK_SIZE] = {};

        (void)engine.dspark_draft_slot(0, last_tok, K, dtoks, dconf);
        auto td0 = std::chrono::steady_clock::now();
        const int got_k = engine.dspark_draft_slot(0, last_tok, K, dtoks, dconf);
        const double d_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        bool valid_ids = (got_k == K);
        for (int i = 0; i < got_k; ++i) {
          if (dtoks[i] < 0 || dtoks[i] >= V || !std::isfinite(dconf[i])) valid_ids = false;
        }
        if (!valid_ids) ++failures;
        std::printf("[TEST 5A] DSpark-%d draft smoke: got=%d %.2f ms (%.1f draft_tok/s) | toks:",
                    K, got_k, d_ms, (got_k * 1000.0) / d_ms);
        for (int i = 0; i < got_k; ++i) std::printf(" %d(%.2f)", dtoks[i], dconf[i]);
        std::printf(" -> %s\n", valid_ids ? "PASS" : "FAIL");
      }

      // 5B: E2E greedy baseline (HrxGraph T=1) vs DSpark-K speculative loop
      {
        const int N = gen_tokens;
        std::vector<float> p_logits(V);
        std::vector<int32_t> base_toks;
        base_toks.reserve(static_cast<size_t>(N));

        // Baseline T=1 greedy (HrxGraph T=1)
        engine.prefill_slot(0, prompt.data(), static_cast<int>(prompt.size()), p_logits.data());
        int32_t cur = argmax_vec(p_logits.data(), V);
        base_toks.push_back(cur);
        // Warm up T=1 graph once outside timing if not already warmed
        auto tb0 = std::chrono::steady_clock::now();
        while (static_cast<int>(base_toks.size()) < N) {
          cur = engine.decode_step(cur, nullptr);
          base_toks.push_back(cur);
        }
        const double base_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        const int base_gen_steps = std::max(1, N - 1);
        const double base_tps = (base_gen_steps * 1000.0) / base_ms;

        // Speculative DSpark-K greedy (mirrors dsv41_scheduler.cpp), run unpruned & pruned.
        auto run_dspark_e2e = [&](const char* tag, float conf_thresh) {
          std::vector<int32_t> spec_toks;
          spec_toks.reserve(static_cast<size_t>(N));
          std::vector<float> logits_k1(static_cast<size_t>(K + 1) * V);
          std::vector<int32_t> vin(static_cast<size_t>(K + 1));
          int32_t dtoks[dsv41::Config::DSPARK_BLOCK_SIZE] = {};
          float dconf[dsv41::Config::DSPARK_BLOCK_SIZE] = {};

          engine.prefill_slot(0, prompt.data(), static_cast<int>(prompt.size()), p_logits.data());
          int32_t next_tok = argmax_vec(p_logits.data(), V);
          spec_toks.push_back(next_tok);
          int expected_pos = static_cast<int>(prompt.size());
          bool self_ok = (engine.slot_pos(0) == expected_pos) && (next_tok >= 0 && next_tok < V);

          int draft_calls = 0;
          int verify_steps = 0;
          int fallback_t1 = 0;
          int total_accepted = 0;
          int total_proposed = 0;
          double draft_ms_sum = 0.0;
          double verify_ms_sum = 0.0;
          int first_mm_pos = -1;
          float first_mm_margin12 = 0.0f;

          auto note_token_cmp = [&](const char* kind, const float* row,
                                    int idx_out, int step_id, int draft_i, int got_k,
                                    int32_t spec_tok, float conf_i) {
            if (idx_out >= N) return;
            if (spec_tok != base_toks[static_cast<size_t>(idx_out)]) {
              if (first_mm_pos < 0) {
                first_mm_pos = idx_out;
                first_mm_margin12 = top3_vec(row, V).margin12();
              }
              if (debug_spec) {
                print_dbg_mm(kind, row, V, idx_out, step_id, draft_i, got_k,
                             base_toks[static_cast<size_t>(idx_out)], spec_tok, conf_i);
              }
            }
          };

          auto ts0 = std::chrono::steady_clock::now();
          while (static_cast<int>(spec_toks.size()) < N) {
            const int room = N - static_cast<int>(spec_toks.size());
            const int k_req = std::min(K, room);

            auto td0 = std::chrono::steady_clock::now();
            const int raw_got = engine.dspark_draft_slot(0, next_tok, k_req, dtoks, dconf);
            draft_ms_sum +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            const int got = prune_by_conf(raw_got, dconf, conf_thresh);
            ++draft_calls;
            total_proposed += got;

            if (got <= 0) {
              ++fallback_t1;
              auto tv0 = std::chrono::steady_clock::now();
              next_tok = engine.decode_step(next_tok, logits_k1.data());
              verify_ms_sum +=
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
              expected_pos += 1;
              if (engine.slot_pos(0) != expected_pos || next_tok < 0 || next_tok >= V) {
                self_ok = false;
              }
              note_token_cmp("t1_fb", logits_k1.data(),
                             static_cast<int>(spec_toks.size()), draft_calls, -1, 0,
                             next_tok, (raw_got > 0 ? dconf[0] : 0.0f));
              spec_toks.push_back(next_tok);
              continue;
            }

            vin[0] = next_tok;
            for (int i = 0; i < got; ++i) vin[static_cast<size_t>(i + 1)] = dtoks[i];

            auto tv0 = std::chrono::steady_clock::now();
            engine.verify_slot(0, vin.data(), got + 1, logits_k1.data());
            verify_ms_sum +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

            ++verify_steps;
            int n_acc = 0;
            bool mismatched = false;
            for (int i = 0; i < got; ++i) {
              const float* row = logits_k1.data() + static_cast<size_t>(i) * V;
              const int32_t pred = argmax_vec(row, V);
              if (pred < 0 || pred >= V) self_ok = false;
              if (pred == dtoks[i]) {
                ++n_acc;
                note_token_cmp("acc", row, static_cast<int>(spec_toks.size()),
                               draft_calls, i, got, dtoks[i], dconf[i]);
                spec_toks.push_back(dtoks[i]);
              } else {
                note_token_cmp("rej", row, static_cast<int>(spec_toks.size()),
                               draft_calls, i, got, pred, dconf[i]);
                engine.rollback_slot(0, (got + 1) - 1 - i);
                expected_pos += (i + 1);
                if (engine.slot_pos(0) != expected_pos) self_ok = false;
                spec_toks.push_back(pred);
                next_tok = pred;
                mismatched = true;
                break;
              }
            }
            total_accepted += n_acc;
            if (!mismatched) {
              const float* bonus_row = logits_k1.data() + static_cast<size_t>(got) * V;
              const int32_t bonus = argmax_vec(bonus_row, V);
              if (bonus < 0 || bonus >= V) self_ok = false;
              expected_pos += (got + 1);
              if (engine.slot_pos(0) != expected_pos) self_ok = false;
              if (static_cast<int>(spec_toks.size()) < N) {
                note_token_cmp("bonus", bonus_row, static_cast<int>(spec_toks.size()),
                               draft_calls, got, got, bonus,
                               (raw_got > got ? dconf[got] : 0.0f));
                spec_toks.push_back(bonus);
                next_tok = bonus;
              }
            }
          }
          const double spec_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
          if (debug_spec) {
            std::printf("  [DBG %s] base[0..19]:", tag);
            for (int i = 0; i < std::min(20, N); ++i) std::printf(" %d", base_toks[i]);
            std::printf("\n  [DBG %s] spec[0..19]:", tag);
            for (int i = 0; i < std::min(20, static_cast<int>(spec_toks.size())); ++i) std::printf(" %d", spec_toks[i]);
            std::printf("\n");
          }
          const int spec_gen_steps = std::max(1, static_cast<int>(spec_toks.size()) - 1);
          const double spec_tps = (spec_gen_steps * 1000.0) / spec_ms;

          int exact_matches = 0;
          int first_mismatch = -1;
          for (int i = 0; i < N; ++i) {
            if (spec_toks[static_cast<size_t>(i)] == base_toks[static_cast<size_t>(i)]) {
              ++exact_matches;
            } else if (first_mismatch < 0) {
              first_mismatch = i;
            }
          }
          const double mean_k = draft_calls > 0 ? static_cast<double>(total_proposed) / draft_calls : 0.0;
          const double mean_acc = draft_calls > 0 ? static_cast<double>(total_accepted) / draft_calls : 0.0;
          const double avg_d_ms = draft_calls > 0 ? draft_ms_sum / draft_calls : 0.0;
          const double avg_v_ms = draft_calls > 0 ? verify_ms_sum / draft_calls : 0.0;
          const bool pass_run = self_ok;
          if (!pass_run) ++failures;

          char conf_buf[32];
          if (conf_thresh <= -1e8f) std::snprintf(conf_buf, sizeof(conf_buf), "OFF");
          else std::snprintf(conf_buf, sizeof(conf_buf), "%.2f", conf_thresh);
          std::printf("[%s] DSpark-%d (conf>=%s) E2E %d-tok greedy (prompt=%zu): "
                      "match=%d/%d (first_mm=%d, margin12=%.4f) | "
                      "steps=%d (verify=%d t1_fb=%d) mean_k=%.2f mean_acc=%.2f (acc=%d/%d) | "
                      "avg_draft=%.2f ms avg_verify=%.2f ms | "
                      "base=%.2f tok/s (%.2f ms/tok) spec=%.2f tok/s (%.2fx) | self=%s -> %s\n",
                      tag, K, conf_buf,
                      N, prompt.size(), exact_matches, N, first_mismatch, first_mm_margin12,
                      draft_calls, verify_steps, fallback_t1, mean_k, mean_acc, total_accepted, total_proposed,
                      avg_d_ms, avg_v_ms,
                      base_tps, base_ms / base_gen_steps,
                      spec_tps, spec_tps / base_tps,
                      self_ok ? "OK" : "BAD",
                      pass_run ? "PASS" : "FAIL");
        };

        run_dspark_e2e("TEST 5B-unpruned", -1e9f);
        run_dspark_e2e("TEST 5B-pruned", dspark_conf_thresh);
      }
    }
  } else {
    std::printf("[TEST 5] DSpark: SKIPPED (pass --dspark-k 5 to enable)\n");
  }

  // -------------------------------------------------------------------------
  // Test 6: PREFILL T=512 (and T=1024 as 2x512 chunks)
  // -------------------------------------------------------------------------
  if (run_prefill512 && opts.max_seq_len >= 512) {
    std::vector<int32_t> p512(512, 100);
    p512[0] = 0;
    for (int i = 1; i < 512; ++i) p512[i] = 100 + (i % 1000);
    auto tp0 = std::chrono::steady_clock::now();
    engine.prefill_slot(0, p512.data(), 512, nullptr);
    const double p_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    std::printf("[TEST 6A] PREFILL T=512: %.2f ms (%.1f tok/s)\n", p_ms, 512000.0 / p_ms);

    if (opts.max_seq_len >= 1024 && opts.max_prefill_t >= 512) {
      std::vector<int32_t> p1024(1024, 100);
      p1024[0] = 0;
      for (int i = 1; i < 1024; ++i) p1024[i] = 100 + (i % 1000);
      auto tp1 = std::chrono::steady_clock::now();
      engine.prefill_slot(0, p1024.data(), 1024, nullptr);
      const double p1024_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp1).count();
      std::printf("[TEST 6B] PREFILL T=1024 (chunks of %d): %.2f ms (%.1f tok/s)\n",
                  opts.max_prefill_t, p1024_ms, 1024000.0 / p1024_ms);
    }
  }

  // Test 6C-6F: a prompt gets the same answer, bit for bit, alone or sharing prefill steps with others.
  auto run_shared_prefill_test = [&](const char* label, const std::vector<int>& lens) {
    const int n = static_cast<int>(lens.size());
    const int total = std::accumulate(lens.begin(), lens.end(), 0);
    if (engine.max_seqs() < n || opts.max_seq_len <= *std::max_element(lens.begin(), lens.end())) {
      std::printf("[%s] %d prompts, %d tokens: SKIPPED (max_seqs=%d max_seq_len=%d)\n", label, n, total, engine.max_seqs(), opts.max_seq_len);
      return;
    }
    std::vector<std::vector<int32_t>> prompts(lens.size());
    std::vector<const int32_t*> ptrs;
    std::vector<int> slots;
    for (int b = 0; b < n; ++b) {
      auto& p = prompts[static_cast<size_t>(b)];
      p.push_back(0);
      for (int t = 1; t < lens[static_cast<size_t>(b)]; ++t) p.push_back(100 + ((b * 997 + t * 53) % 12000));
      ptrs.push_back(p.data());
      slots.push_back(b);
    }
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    // Logits of every prompt, then of one decoded token after it, which reads the history prefill left behind.
    const size_t row = static_cast<size_t>(V);
    std::vector<float> alone(2 * lens.size() * row), shared(alone.size());
    auto decode_one = [&](std::vector<float>& out) {
      for (int b = 0; b < n; ++b) {
        const int32_t tok = 1000 + b;
        engine.decode_batch(&b, &tok, 1, out.data() + (lens.size() + static_cast<size_t>(b)) * row);
      }
    };
    auto run_alone = [&](std::vector<float>& out) {
      const auto t0 = Clock::now();
      for (int b = 0; b < n; ++b) engine.prefill_slot(b, ptrs[static_cast<size_t>(b)], lens[static_cast<size_t>(b)], out.data() + static_cast<size_t>(b) * row);
      const double ms = ms_since(t0);
      decode_one(out);
      return ms;
    };
    // Without a draft model, a lone prompt computes only its last token in L39, which rounds differently.
    // Compare that with the full layer on its own, so that sharing steps can be held to exact bits.
    const bool shortcut = engine.l39_shortcut_ && !engine.dspark_ready();
    std::vector<float> quick(shortcut ? alone.size() : 0);
    double alone_ms = shortcut ? run_alone(quick) : 0.0;
    engine.l39_shortcut_ = false;
    const double full_ms = run_alone(alone);
    engine.l39_shortcut_ = shortcut;
    if (!shortcut) alone_ms = full_ms;
    const auto t1 = Clock::now();
    engine.prefill_batch_slots(slots.data(), ptrs.data(), lens.data(), n, shared.data());
    const double shared_ms = ms_since(t1);
    bool ok = true;
    for (int b = 0; b < n; ++b) ok &= engine.slot_pos(b) == lens[static_cast<size_t>(b)];
    decode_one(shared);
    for (size_t i = 0; i < 2 * lens.size(); ++i) {
      const float *x = alone.data() + i * row, *y = shared.data() + i * row;
      if (std::memcmp(x, y, row * sizeof(float)) == 0) continue;
      std::printf("  [FAIL %s] prompt %zu (%d tokens)%s: cos=%.6f\n", label, i % lens.size(), lens[i % lens.size()],
                  i < lens.size() ? "" : ", next token", compare_f32(y, x, V).cos);
      ok = false;
    }
    if (!ok) ++failures;
    std::printf("[%s] %d prompts, %d tokens: alone %.0f ms, shared %.0f ms (%.2fx) -> %s\n", label, n, total, alone_ms, shared_ms,
                alone_ms / shared_ms, ok ? "PASS" : "FAIL");
    if (shortcut) {
      double min_cos = 1.0, max_kl = 0.0;
      int wrong_top = 0;
      for (size_t i = 0; i < 2 * lens.size(); ++i) {
        const float *x = alone.data() + i * row, *q = quick.data() + i * row;
        min_cos = std::min(min_cos, compare_f32(q, x, V).cos);
        max_kl = std::max(max_kl, kl_f32(x, q, V));
        wrong_top += argmax_vec(x, V) != argmax_vec(q, V);
      }
      const bool pass = min_cos > 0.990 && max_kl < 0.001 && wrong_top == 0;  // limits of TEST 3A
      if (!pass) ++failures;
      std::printf("[%s-L39] last token only vs all of L39: min_cos=%.7f max_kl=%.7f wrong_top=%d -> %s\n", label, min_cos, max_kl, wrong_top, pass ? "PASS" : "FAIL");
    }
  };
  run_shared_prefill_test("TEST 6C", std::vector<int>(8, 35));  // odd length: the compressor carries half a pair over
  run_shared_prefill_test("TEST 6D", std::vector<int>(16, 65));
  run_shared_prefill_test("TEST 6E", {5, 31, 32, 40, 63, 64, 128, 129, 200, 256});
  run_shared_prefill_test("TEST 6F", {300, 50, 700, 33, 257, 513, 1100, 90});

  std::printf("[BATCH_GRAPH] DONE failures=%d\n", failures);
  return failures == 0 ? 0 : 1;
}
