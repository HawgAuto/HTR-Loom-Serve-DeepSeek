// Checks drafted tokens for several sequences together and one at a time. Both must agree.
// Run it again with DSV41_NO_FUSED_VERIFY_BATCH=1 to cover the fallback used above 16,384 tokens.
#include "dsv41_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
constexpr int V = dsv41::Config::VOCAB_SIZE;
constexpr int kLen = 4;    // tokens checked per sequence, as the server does for 2 to 4 sequences
constexpr int kSteps = 8;

std::vector<int32_t> make_prompt(int n, uint32_t x) {
  std::vector<int32_t> p(static_cast<size_t>(n));
  for (auto& t : p) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    t = static_cast<int32_t>(100 + x % 32000u);
  }
  return p;
}

double kl(const float* p, const float* q) {
  const double mp = *std::max_element(p, p + V), mq = *std::max_element(q, q + V);
  double zp = 0, zq = 0, k = 0;
  for (int v = 0; v < V; ++v) { zp += std::exp(p[v] - mp); zq += std::exp(q[v] - mq); }
  for (int v = 0; v < V; ++v) {
    const double a = p[v] - mp - std::log(zp);
    k += std::exp(a) * (a - (q[v] - mq - std::log(zq)));
  }
  return k;
}
}  // namespace

int main(int argc, char** argv) try {
  dsv41::Dsv41EngineOptions o;
  const char* env = std::getenv("DSV41_MODEL_DIR");
  o.model_dir = argc > 1 ? argv[1] : (env ? env : "");
  o.enable_engram = false;
  o.max_seqs = 4;
  o.max_seq_len = 8192;
  o.max_prefill_t = 2048;
  o.dspark_k = 5;
  auto ctx = htr::HrxContext::create(htr::HrxOptions{});
  dsv41::Dsv41Engine e;
  e.init(ctx, o);

  // Two long prompts first, so a later sequence would overwrite their picks; one short; one long.
  const int lens[4] = {2370, 3213, 300, 1501};
  int slots[4] = {0, 1, 2, 3}, n[4] = {kLen, kLen, kLen, kLen};
  std::vector<std::vector<int32_t>> prompt, cont;
  for (int b = 0; b < 4; ++b) {
    prompt.push_back(make_prompt(lens[b], 1000u + static_cast<uint32_t>(b)));
    cont.push_back(make_prompt(kLen * kSteps + 1, 77u + static_cast<uint32_t>(b)));
  }
  std::vector<float> row(V), out(static_cast<size_t>(4 * kLen) * V);
  std::vector<float> ref[4];
  std::vector<int32_t> ref_draft[4];
  int32_t d[5];
  float conf[5];
  for (int b = 0; b < 4; ++b) {
    e.prefill_slot(b, prompt[b].data(), lens[b], row.data());
    for (int s = 0; s < kSteps; ++s) {
      e.verify_slot(b, cont[b].data() + s * kLen, kLen, out.data(), true);
      e.rollback_slot(b, 1);
      e.dspark_seed_after_verify(b, kLen - 1);
      ref[b].insert(ref[b].end(), out.begin(), out.begin() + static_cast<size_t>(kLen) * V);
      if (e.dspark_ready()) {
        e.dspark_draft_slot(b, cont[b][static_cast<size_t>((s + 1) * kLen - 1)], 3, d, conf);
        ref_draft[b].insert(ref_draft[b].end(), d, d + 3);
      }
      e.verify_slot(b, cont[b].data() + (s + 1) * kLen - 1, 1, row.data());
    }
  }
  for (int b = 0; b < 4; ++b) e.prefill_slot(b, prompt[b].data(), lens[b], row.data());
  double worst[4] = {}, sum[4] = {};
  int same[4] = {};
  for (int s = 0; s < kSteps; ++s) {
    const int32_t* t[4];
    for (int b = 0; b < 4; ++b) t[b] = cont[b].data() + s * kLen;
    e.verify_batch(slots, t, n, 4, out.data(), true);
    for (int b = 0; b < 4; ++b) {
      for (int i = 0; i < kLen; ++i) {
        const double k = kl(ref[b].data() + static_cast<size_t>(s * kLen + i) * V,
                            out.data() + static_cast<size_t>(b * kLen + i) * V);
        worst[b] = std::max(worst[b], k);
        sum[b] += k;
      }
      e.rollback_slot(b, 1);
      e.dspark_seed_after_verify(b, kLen - 1);
    }
    for (int b = 0; b < 4; ++b) {
      if (e.dspark_ready()) {
        e.dspark_draft_slot(b, cont[b][static_cast<size_t>((s + 1) * kLen - 1)], 3, d, conf);
        for (int i = 0; i < 3; ++i) same[b] += d[i] == ref_draft[b][static_cast<size_t>(s * 3 + i)];
      }
      e.verify_slot(b, cont[b].data() + (s + 1) * kLen - 1, 1, row.data());
    }
  }
  const char* fb = std::getenv("DSV41_NO_FUSED_VERIFY_BATCH");
  const bool fallback = fb && std::atoi(fb) != 0;
  int bad = 0;
  for (int b = 0; b < 4; ++b) {
    const double mean = sum[b] / (kSteps * kLen);
    // The fallback does the same arithmetic both ways, so it must match exactly. Together, rounding differs a
    // little, which can flip these low-confidence drafts.
    const bool ok = fallback ? (worst[b] == 0.0 && (!e.dspark_ready() || same[b] == kSteps * 3))
                             : (mean < 0.01 && (!e.dspark_ready() || same[b] >= kSteps * 3 / 2));
    bad += !ok;
    std::printf("[%s] prompt of %d tokens: mean KL %.5f, worst %.5f, %d of %d drafts the same\n",
                ok ? "PASS" : "FAIL", lens[b], mean, worst[b], same[b], kSteps * 3);
  }

  // The server sends each chat a different number of drafts, so check every total from 5 to 15.
  double worst_mean = 0;
  for (int total = 5; total <= 15; ++total) {
    int len[4], off[4], rows = 0;
    for (int b = 0; b < 4; ++b) {
      len[b] = total / 4 + (b < total % 4);
      off[b] = rows;
      rows += len[b];
    }
    double k_sum = 0;
    for (int s = 0; s < 4; ++s) {
      const int32_t* t[4];
      std::vector<float> alone(static_cast<size_t>(rows) * V);
      for (int b = 0; b < 4; ++b) {
        t[b] = cont[b].data() + s * kLen;
        e.verify_slot(b, t[b], len[b], alone.data() + static_cast<size_t>(off[b]) * V, true);
        e.rollback_slot(b, len[b]);
      }
      e.verify_batch(slots, t, len, 4, out.data(), true);
      for (int i = 0; i < rows; ++i) k_sum += kl(alone.data() + static_cast<size_t>(i) * V, out.data() + static_cast<size_t>(i) * V);
      for (int b = 0; b < 4; ++b) e.rollback_slot(b, len[b]);
    }
    const double mean = k_sum / (4 * rows);
    worst_mean = std::max(worst_mean, mean);
    if (!(fallback ? mean == 0.0 : mean < 0.01)) {
      ++bad;
      std::printf("[FAIL] %d tokens across 4 sequences: mean KL %.5f\n", rows, mean);
    }
  }
  std::printf("5 to 15 tokens across 4 sequences: highest mean KL %.5f\n", worst_mean);
  return bad ? 1 : 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 2;
}
