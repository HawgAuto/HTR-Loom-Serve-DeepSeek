// Focused reproducer for prefill_batch_slots vs prefill_slot divergence (Wave 6).
// Usage: test_prefill_batch_repro [--engram] [--B 16] [--len 65] [--reps 2] [--swap]
//                                 [--serial-only] [--batch-only] [--ced-tail N]
#include "dsv41_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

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

int32_t argmax_vec(const float* v, int n) {
  int32_t best = 0;
  float bv = v[0];
  for (int i = 1; i < n; ++i) {
    if (v[i] > bv) { bv = v[i]; best = i; }
  }
  return best;
}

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

float margin12(const float* v, int n, int32_t* top_id = nullptr) {
  float v0 = -1e30f, v1 = -1e30f;
  int32_t i0 = -1;
  for (int i = 0; i < n; ++i) {
    const float x = v[i];
    if (x > v0) { v1 = v0; v0 = x; i0 = i; }
    else if (x > v1) { v1 = x; }
  }
  if (top_id) *top_id = i0;
  return v0 - v1;
}

}  // namespace

int main(int argc, char** argv) {
  dsv41::Dsv41EngineOptions opts;
  opts.max_seqs = 32;
  opts.max_seq_len = 32768;
  opts.max_prefill_t = 2048;
  opts.enable_engram = false;
  opts.dspark_k = 0;
  opts.use_graph = true;

  int B = 16;
  int kPLen = 65;
  int reps = 1;
  bool swap_rows = false;
  bool serial_only = false;
  bool batch_only = false;
  int serial_row = -1;
  int cont_steps = 0;
  bool mixed_lens = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--engram") opts.enable_engram = true;
    else if (a == "--B" && i + 1 < argc) B = std::atoi(argv[++i]);
    else if (a == "--len" && i + 1 < argc) kPLen = std::atoi(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    else if (a == "--max-prefill-t" && i + 1 < argc) opts.max_prefill_t = std::atoi(argv[++i]);
    else if (a == "--swap") swap_rows = true;
    else if (a == "--serial-only") serial_only = true;
    else if (a == "--batch-only") batch_only = true;
    else if (a == "--serial-row" && i + 1 < argc) serial_row = std::atoi(argv[++i]);
    else if (a == "--ced-tail" && i + 1 < argc) opts.ced_tail = std::atoi(argv[++i]);
    else if (a == "--cont" && i + 1 < argc) cont_steps = std::atoi(argv[++i]);
    else if (a == "--mixed") mixed_lens = true;
  }

  htr::HrxOptions hopts;
  hopts.enable_npu = false;
  auto ctx = htr::HrxContext::create(hopts);
  std::printf("[REPRO] GPU=%s arch=%s cu=%u\n", ctx.gpu_name().c_str(), ctx.gpu_arch().c_str(),
              ctx.compute_units());
  std::fflush(stdout);
  dsv41::Dsv41Engine engine;
  engine.init(ctx, opts);
  const int V = dsv41::Config::VOCAB_SIZE;

  std::vector<std::vector<int32_t>> prompts(static_cast<size_t>(B),
                                            std::vector<int32_t>(static_cast<size_t>(kPLen)));
  std::vector<const int32_t*> p_ptrs(static_cast<size_t>(B));
  std::vector<int> p_slots(static_cast<size_t>(B));
  std::vector<int> p_lens(static_cast<size_t>(B), kPLen);
  for (int b = 0; b < B; ++b) {
    const int len_b = mixed_lens ? ((b & 1) ? 65 : 35) : kPLen;
    p_lens[static_cast<size_t>(b)] = len_b;
    prompts[static_cast<size_t>(b)].resize(static_cast<size_t>(len_b));
    prompts[static_cast<size_t>(b)][0] = 0;
    for (int t = 1; t < len_b; ++t) {
      prompts[static_cast<size_t>(b)][static_cast<size_t>(t)] =
          100 + ((b * 997 + t * 53) % 12000);
    }
    p_slots[static_cast<size_t>(b)] = b;
    p_ptrs[static_cast<size_t>(b)] = prompts[static_cast<size_t>(b)].data();
  }

  if (swap_rows && B > 15) {
    // Swap prompts of rows 7 and 15 (and 6 and 10) to test input vs slot dependence.
    std::swap(p_ptrs[7], p_ptrs[15]);
    std::swap(p_lens[7], p_lens[15]);
    std::swap(p_ptrs[6], p_ptrs[10]);
    std::swap(p_lens[6], p_lens[10]);
  }

  int total_tok = 0;
  for (int b = 0; b < B; ++b) total_tok += p_lens[static_cast<size_t>(b)];
  std::printf("[REPRO] B=%d len=%d mixed=%d total=%d cont=%d\n", B, kPLen, mixed_lens ? 1 : 0, total_tok, cont_steps);
  std::fflush(stdout);

  std::vector<float> ref_logits(static_cast<size_t>(B) * V);
  std::vector<std::vector<int32_t>> ref_cont(static_cast<size_t>(B));
  std::vector<float> tmp_logits(static_cast<size_t>(V));
  if (!batch_only) {
    for (int b = 0; b < B; ++b) {
      if (serial_row >= 0 && b != serial_row) continue;
      engine.prefill_slot(b, p_ptrs[static_cast<size_t>(b)], p_lens[static_cast<size_t>(b)],
                          ref_logits.data() + static_cast<size_t>(b) * V);
      if (cont_steps > 0) {
        int32_t tok = argmax_vec(ref_logits.data() + static_cast<size_t>(b) * V, V);
        ref_cont[static_cast<size_t>(b)].push_back(tok);
        for (int s = 1; s < cont_steps; ++s) {
          engine.decode_batch(&b, &tok, 1, tmp_logits.data());
          tok = argmax_vec(tmp_logits.data(), V);
          ref_cont[static_cast<size_t>(b)].push_back(tok);
        }
      }
    }
  }
  if (serial_only) return 0;

  std::vector<float> bat_logits(static_cast<size_t>(B) * V);
  int total_fail = 0;
  for (int r = 0; r < reps; ++r) {
    engine.prefill_batch_slots(p_slots.data(), p_ptrs.data(), p_lens.data(), B,
                               bat_logits.data());
    int fail = 0;
    int cont_fail = 0;
    for (int b = 0; b < B; ++b) {
      const float* g = bat_logits.data() + static_cast<size_t>(b) * V;
      const float* ref = ref_logits.data() + static_cast<size_t>(b) * V;
      const int32_t tg = argmax_vec(g, V);
      const int32_t tr = argmax_vec(ref, V);
      const Metrics m = batch_only ? Metrics{} : compare_f32(g, ref, V);
      const int rk = batch_only ? -1 : topk_rank(g, V, tr, V);
      const int rk5 = batch_only ? -1 : topk_rank(g, V, tr, 5);
      const float g12 = margin12(g, V);
      const float r12 = batch_only ? 0.f : margin12(ref, V);
      const bool tok_ok = (tg == tr);
      if (!batch_only && !tok_ok) ++fail;
      std::printf("[BATCH rep=%d] row=%d cos=%.6f tg=%d tr=%d tok=%s rank=%d rank5=%d g12=%.4f r12=%.4f%s\n",
                  r, b, m.cos, tg, tr, tok_ok ? "OK" : "MISMATCH", rk, rk5, g12, r12,
                  (!batch_only && !tok_ok) ? "  <-- FAIL" : "");
      if (!batch_only && cont_steps > 0) {
        int32_t tok = tg;
        std::vector<int32_t> got_seq;
        std::vector<float> got_m12;
        got_seq.push_back(tok);
        got_m12.push_back(g12);
        bool seq_ok = (tok == ref_cont[static_cast<size_t>(b)][0]);
        for (int s = 1; s < cont_steps; ++s) {
          engine.decode_batch(&b, &tok, 1, tmp_logits.data());
          tok = argmax_vec(tmp_logits.data(), V);
          got_seq.push_back(tok);
          got_m12.push_back(margin12(tmp_logits.data(), V));
          if (tok != ref_cont[static_cast<size_t>(b)][static_cast<size_t>(s)]) seq_ok = false;
        }
        if (!seq_ok) {
          ++cont_fail;
          std::printf("  [CONT FAIL rep=%d row=%d]", r, b);
          for (int s = 0; s < cont_steps; ++s) {
            const int32_t rt = ref_cont[static_cast<size_t>(b)][static_cast<size_t>(s)];
            if (got_seq[static_cast<size_t>(s)] != rt) {
              std::printf(" s%d:got=%d(m12=%.4f)/ref=%d", s, got_seq[static_cast<size_t>(s)], got_m12[static_cast<size_t>(s)], rt);
              break;
            }
          }
          std::printf("\n");
        }
      }
    }
    if (!batch_only) {
      std::printf("[BATCH rep=%d] DONE mismatches=%d cont_fail=%d\n", r, fail, cont_fail);
      total_fail += fail + cont_fail;
    }
    std::fflush(stdout);
  }
  return total_fail == 0 ? 0 : 1;
}
