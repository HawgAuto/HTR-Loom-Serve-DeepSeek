// Drafts for several sequences, and checks drafted tokens, together and one at a time. Both must agree.
// Run it again with DSV41_NO_FUSED_VERIFY_BATCH=1 to cover the fallback used above 16,384 tokens.
#include "dsv41_dspark.hpp"
#include "dsv41_engine.hpp"
#include "philox_gumbel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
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

  // Drafting for 2 to 4 sequences in one pass must give the drafts each gets alone. Where the GPU picks the token, it
  // must be the one the verifier's sampler takes from the same logits, or drafts are rejected for no reason.
  if (e.dspark_ready()) {
    int drafts = 0, alike = 0, picks = 0, matched = 0;
    double conf_diff = 0;
    htr::SparseProbs probs;
    htr::SamplerScratch scratch;
    const float tau = std::getenv("DSV41_DSPARK_TAU") ? std::strtof(std::getenv("DSV41_DSPARK_TAU"), nullptr) : 0.80f;
    for (int s = 0; s < 24; ++s) {
      const int chats = 2 + s % 3;
      htr::SamplingParams plain, top_p;
      plain.temperature = top_p.temperature = 0.6f + 0.05f * static_cast<float>(s);
      top_p.top_p = 0.95f;
      int32_t alone[4][3], together[4][3];
      float conf_alone[4][3], conf_together[4][3];
      std::vector<dsv41::DSparkDraftJob> jobs(static_cast<size_t>(chats));
      for (int b = 0; b < chats; ++b) {
        auto& j = jobs[static_cast<size_t>(b)];
        j.slot = b;
        j.last_tok = cont[b][static_cast<size_t>(s)];
        j.K = 3 - (s + b) % 2;  // sequences near their token limit ask for fewer
        const htr::SamplingParams* kinds[3] = {nullptr, &plain, &top_p};
        j.sp = kinds[(s + b) % 3];
        j.seed_lo = static_cast<uint32_t>(s * 31 + b);
        j.seed_hi = 5;
        j.pos0 = static_cast<uint32_t>(lens[b] + s);
        j.branch_id = static_cast<uint32_t>(b);
        auto one = j;
        one.toks = alone[b];
        one.conf = conf_alone[b];
        e.dspark_draft_batch(&one, 1, probs, scratch);
        j.toks = together[b];
        j.conf = conf_together[b];
      }
      e.dspark_draft_batch(jobs.data(), chats, probs, scratch);
      int longest = 0;
      for (const auto& j : jobs) longest = std::max(longest, j.K);
      for (int b = 0; b < chats; ++b) {
        const auto& j = jobs[static_cast<size_t>(b)];
        ++drafts;  // later drafts follow from the first, so one near-tie would count more than once
        alike += alone[b][0] == together[b][0];
        conf_diff += std::fabs(conf_alone[b][0] - conf_together[b][0]);
        if (j.sp != &plain || !e.dspark_raw()->frspec_disabled()) continue;
        for (int i = 0; i < j.K; ++i) {
          htr::SamplingParams sp = plain;
          sp.temperature *= tau;
          htr::compute_filtered_probs_sparse(e.dspark_raw()->last_mtp_logits() + static_cast<size_t>(b * longest + i) * V, V, sp, probs, scratch);
          ++picks;
          matched += together[b][i] == htr::sample_gumbel_max_sparse(probs, j.seed_lo, j.seed_hi, j.pos0 + static_cast<uint32_t>(i), j.branch_id);
        }
      }
    }
    const bool ok = alike * 10 >= drafts * 9 && conf_diff / drafts < 0.02 && matched == picks;
    bad += !ok;
    std::printf("[%s] drafting together: %d of %d first drafts the same, confidence differs by %.4f, GPU picks match the sampler %d of %d\n",
                ok ? "PASS" : "FAIL", alike, drafts, conf_diff / drafts, matched, picks);
  }

  // Draft tree: the GPU's eight best tokens must be the ones a CPU finds in the same logits.
  if (e.dspark_ready()) {
    auto* ds = e.dspark_raw();
    int rows = 0, same8 = 0, same_first = 0, branches = 0, same_branch = 0;
    double lp_diff = 0;
    htr::SparseProbs probs;
    htr::SamplerScratch scratch;
    for (int s = 0; s < 40; ++s) {
      htr::SamplingParams sp;
      sp.temperature = 0.5f + 0.03f * static_cast<float>(s);
      const int kind = s % 5;  // greedy, plain, top_p, top_k, min_p
      if (kind == 2) sp.top_p = 0.9f;
      if (kind == 3) sp.top_k = 40;
      if (kind == 4) sp.min_p = 0.05f;
      const dsv41::DraftSampling how{kind ? &sp : nullptr, static_cast<uint32_t>(s * 31), 5u, static_cast<uint32_t>(900 + s), 3u};
      const int slot = s % 4;
      const int32_t last = cont[slot][static_cast<size_t>(s % 30)];
      dsv41::DraftTop8 top[5];
      ds->draft_tree_chain(ctx, e.ops(), e.htr_kernels(), e.weights(), slot, last, e.slot_pos(slot) - 1, 5, e.rope_freq(0), how, top);
      for (int i = 0; i < 5; ++i) {
        const float* lg = ds->last_mtp_logits() + static_cast<size_t>(i) * V;
        std::vector<std::pair<double, int32_t>> want;
        double sum = 0;
        if (kind == 0) {
          const float mx = *std::max_element(lg, lg + V);
          for (int v = 0; v < V; ++v) { want.push_back({lg[v], v}); sum += std::exp(static_cast<double>(lg[v] - mx)); }
          sum = mx + std::log(sum);
        } else {
          htr::compute_filtered_probs_sparse(lg, V, sp, probs, scratch);
          auto add = [&](double p, int32_t id) {
            if (p > 0) want.push_back({std::log(p) + dsv41::philox_gumbel_f32(how.seed_lo, how.seed_hi, how.pos0 + static_cast<uint32_t>(i), how.branch_id, static_cast<uint32_t>(id)), id});
          };
          if (probs.is_dense) for (int v = 0; v < V; ++v) add(probs.dense[static_cast<size_t>(v)], v);
          else for (const auto& x : probs.entries) add(x.prob, x.id);
        }
        std::sort(want.begin(), want.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        ++rows;
        same_first += want[0].second == top[i].id[0];
        if (kind == 0) lp_diff = std::max(lp_diff, std::fabs(want[0].first - sum - top[i].lp[0]));
        const size_t n8 = std::min<size_t>(8, want.size());
        bool all = true;
        if (kind <= 1) for (size_t j = 0; j < n8; ++j) all &= want[j].second == top[i].id[j] || want[j].first < want[0].first - 15;
        same8 += all;
      }
      const int step = 1 + s % 4;
      const auto again = ds->draft_tree_branch(ctx, e.weights(), step, top[step - 1].id[0], how);
      ++branches;
      same_branch += again.id == top[step].id && again.lp == top[step].lp;
    }
    const bool ok = same8 == rows && same_first >= rows * 98 / 100 && same_branch == branches && lp_diff < 1e-3;
    bad += !ok;
    std::printf("[%s] draft tree: best token matches the CPU %d of %d, all eight %d of %d, log probability within %.1e, side branches repeat the main one %d of %d\n",
                ok ? "PASS" : "FAIL", same_first, rows, same8, rows, lp_diff, same_branch, branches);
  }
  return bad ? 1 : 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 2;
}
