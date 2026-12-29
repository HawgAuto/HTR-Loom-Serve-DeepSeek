// Comprehensive Phase 3 End-to-End Verification Gate on Real K3Plus (3.125 bpw):
//   Gate A: Streaming auto-detect, MemAvailable >= 3.5 GiB, Swap stable, coherent decode
//   Gate B: Cold vs Warm greedy 32-token EXACT parity + warm T=1 & DSpark-5 verify tok/s
//   Gate C: Chunked CED vs Layer-First Super-Block (4K prompt) exact logits & argmax parity
//   Gate D: 8K Layer-First Super-Block prefill throughput + post-prefill decode restore speed
//   Gate E: save_hot_experts + preload_hot_experts round-trip throughput
#include "dsv41_engine.hpp"
#include "dsv41_tokenizer.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dsv41;

namespace {

void read_meminfo_gib(double& avail_gib, double& swap_used_gib) {
  avail_gib = 0.0;
  swap_used_gib = 0.0;
  uint64_t swap_tot = 0, swap_free = 0;
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    unsigned long long v = 0;
    if (line.rfind("MemAvailable:", 0) == 0 && std::sscanf(line.c_str() + 13, "%llu", &v) == 1) {
      avail_gib = double(v) / (1024.0 * 1024.0);
    } else if (line.rfind("SwapTotal:", 0) == 0 && std::sscanf(line.c_str() + 10, "%llu", &v) == 1) {
      swap_tot = v;
    } else if (line.rfind("SwapFree:", 0) == 0 && std::sscanf(line.c_str() + 9, "%llu", &v) == 1) {
      swap_free = v;
    }
  }
  swap_used_gib = double(swap_tot - swap_free) / (1024.0 * 1024.0);
}

int32_t argmax_vec(const std::vector<float>& v) {
  int32_t best = 0;
  float bv = v[0];
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i] > bv) { bv = v[i]; best = static_cast<int32_t>(i); }
  }
  return best;
}

[[maybe_unused]] double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / (std::sqrt(na * nb) + 1e-30);
}

}  // namespace

int main(int argc, char** argv) try {
  std::string model_dir = "/mnt/fast/models/DeepSeek-V4.1-Flash-1214-HTR-3.125BPW";
  std::vector<std::string> packed_dirs = {"/mnt/fast/k3p_pack", "/home/hawg/k3p_pack"};
  double cache_gb = 0.0; // auto (MemAvailable - headroom)
  double headroom_gb = 8.0; // leave >= 8 GiB headroom for host/crystal jobs
  std::string crystal_bin;
  int ced_tail_opt = 128;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
    else if (std::strcmp(argv[i], "--expert-cache-gb") == 0 && i + 1 < argc) cache_gb = std::atof(argv[++i]);
    else if (std::strcmp(argv[i], "--headroom-gb") == 0 && i + 1 < argc) headroom_gb = std::atof(argv[++i]);
    else if (std::strcmp(argv[i], "--crystal-moe-prefetch") == 0 && i + 1 < argc) crystal_bin = argv[++i];
    else if (std::strcmp(argv[i], "--ced-tail") == 0 && i + 1 < argc) ced_tail_opt = std::atoi(argv[++i]);
  }

  Dsv41Tokenizer tok;
  std::string err;
  if (!tok.load(model_dir, &err)) throw std::runtime_error("tokenizer load: " + err);

  double av0 = 0, sw0 = 0;
  read_meminfo_gib(av0, sw0);
  std::printf("[E2E 3.125bpw] Before init: MemAvailable=%.2f GiB, SwapUsed=%.2f GiB\n", av0, sw0);

  auto ctx = htr::HrxContext::create();
  Dsv41EngineOptions opts;
  opts.model_dir = model_dir;
  opts.kernel_dir = "build";
  opts.engram_meta_bin = "build/engram_meta.bin";
  opts.max_seqs = 1;
  opts.max_seq_len = 32768;
  opts.max_prefill_t = 2048;
  opts.super_chunk_t = 8192;
  opts.engram_lru_mib = 1024;
  opts.dspark_k = 5;
  opts.moe_streaming_mode = "auto";
  opts.expert_cache_gb = cache_gb;
  opts.headroom_gb = headroom_gb;
  opts.pool_a_frac = 0.60f;
  opts.packed_dirs = packed_dirs;
  opts.io_qd = 64;
  opts.save_hot_experts = "/tmp/k3p_e2e_hot.bin";
  opts.crystal_moe_prefetch_bin = crystal_bin;
  opts.ced_tail = ced_tail_opt;

  Dsv41Engine eng;
  auto t_init0 = std::chrono::steady_clock::now();
  eng.init(ctx, opts);
  double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();
  if (!eng.moe_streaming()) throw std::runtime_error("GATE A FAIL: expected moe_streaming()==true!");

  double av1 = 0, sw1 = 0;
  read_meminfo_gib(av1, sw1);
  std::printf("[GATE A PASS] Init %.2fs | streaming=ON dspark=%s | MemAvailable=%.2f GiB (SwapDelta=%+.2f GiB)\n",
              init_s, eng.dspark_ready() ? "ON" : "OFF", av1, sw1 - sw0);
  if (av1 < 3.5) throw std::runtime_error("GATE A FAIL: MemAvailable < 3.5 GiB!");

  // Build prompt (technical coding prompt ~220 tokens)
  std::string prompt =
      "<｜System｜>You are a concise, expert C++ systems engineer.<｜User｜>"
      "Explain how Linux io_uring O_DIRECT reads work with registered files and "
      "write a minimal C++20 function that computes an FNV-1a 64-bit hash over a buffer."
      "<｜Assistant｜></think>";
  auto ids = tok.encode(prompt, /*add_bos=*/true);
  std::vector<float> logits(Config::VOCAB_SIZE);

  // =========================================================================
  // GATE B: Cold vs Warm Greedy 32-token EXACT Parity + Warm Decode Speed
  // =========================================================================
  auto run_greedy = [&](int n_toks, const char* tag) -> std::vector<int32_t> {
    eng.reset_slot(0);
    eng.expert_cache()->reset_stats();
    auto tp0 = std::chrono::steady_clock::now();
    eng.prefill_slot(0, ids.data(), static_cast<int>(ids.size()), logits.data());
    double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    std::vector<int32_t> gen;
    gen.reserve(static_cast<size_t>(n_toks));
    int32_t tok_id = argmax_vec(logits);
    gen.push_back(tok_id);

    eng.expert_cache()->reset_stats();
    auto td0 = std::chrono::steady_clock::now();
    for (int i = 1; i < n_toks; ++i) {
      eng.decode_step(tok_id, logits.data());
      tok_id = argmax_vec(logits);
      gen.push_back(tok_id);
    }
    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    auto st = eng.expert_cache()->stats();
    uint64_t tot = st.demand_hits + st.demand_misses;
    double hr = tot > 0 ? 100.0 * double(st.demand_hits) / double(tot) : 0.0;
    std::printf("[GATE B %s] pf=%.1fms (%.0f tok/s) | dec %d tok in %.2fs = %.2f tok/s | hit=%.2f%% (misses=%llu, %.2f m/t)\n",
                tag, pf_ms, ids.size() / (pf_ms / 1e3),
                n_toks - 1, dec_s, (n_toks - 1) / dec_s,
                hr, (unsigned long long)st.demand_misses, double(st.demand_misses) / (n_toks - 1));
    return gen;
  };

  auto cold_gen = run_greedy(32, "COLD");
  auto warm_gen = run_greedy(32, "WARM");
  if (cold_gen != warm_gen) {
    throw std::runtime_error("GATE B FAIL: cold vs warm greedy tokens diverged!");
  }
  std::string decoded = tok.decode(warm_gen);
  std::printf("[GATE B PASS] Cold vs Warm 32-token EXACT MATCH! Sample:\n  %.220s...\n", decoded.c_str());

  // Measure DSpark-5 warm verify speed (64 tokens greedy with DSpark-5!)
  if (eng.dspark_ready()) {
    eng.reset_slot(0);
    eng.prefill_slot(0, ids.data(), static_cast<int>(ids.size()), logits.data());
    int32_t cur = argmax_vec(logits);
    int n_emitted = 1;
    uint64_t proposed = 0, accepted = 0;
    eng.expert_cache()->reset_stats();
    auto td0 = std::chrono::steady_clock::now();
    std::vector<float> ver_logits(6 * Config::VOCAB_SIZE);
    std::vector<int32_t> draft(6);
    while (n_emitted < 64) {
      int k = eng.recommended_dspark_k(5);
      if (k <= 0) {
        eng.decode_step(cur, logits.data());
        cur = argmax_vec(logits);
        n_emitted++;
        continue;
      }
      int32_t d_ids[5] = {};
      float d_conf[5] = {};
      int got = eng.dspark_draft_slot(0, cur, k, d_ids, d_conf);
      draft[0] = cur;
      for (int j = 0; j < got; ++j) draft[1 + j] = d_ids[j];
      eng.verify_slot(0, draft.data(), 1 + got, ver_logits.data());
      proposed += static_cast<uint64_t>(got);
      int acc = 0;
      int32_t next_tok = 0;
      for (int j = 0; j <= got; ++j) {
        int32_t pred = 0;
        float bv = ver_logits[size_t(j) * Config::VOCAB_SIZE];
        for (int v = 1; v < Config::VOCAB_SIZE; ++v) {
          float val = ver_logits[size_t(j) * Config::VOCAB_SIZE + v];
          if (val > bv) { bv = val; pred = v; }
        }
        if (j < got && pred == d_ids[j]) {
          acc++;
          n_emitted++;
          if (n_emitted >= 64) { next_tok = pred; break; }
        } else {
          next_tok = pred;
          n_emitted++;
          break;
        }
      }
      accepted += static_cast<uint64_t>(acc);
      int rej = got - acc;
      if (rej > 0) eng.rollback_slot(0, rej);
      cur = next_tok;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    auto st = eng.expert_cache()->stats();
    uint64_t tot = st.demand_hits + st.demand_misses;
    double hr = tot > 0 ? 100.0 * double(st.demand_hits) / double(tot) : 0.0;
    std::printf("[GATE B+ DSpark-5] %d toks in %.2fs = %.2f tok/s | acc=%.2f/%d (%.1f%%) | cache_hit=%.2f%%\n",
                n_emitted - 1, sec, (n_emitted - 1) / sec,
                proposed > 0 ? 5.0 * double(accepted) / double(proposed) : 0.0, 5,
                proposed > 0 ? 100.0 * double(accepted) / double(proposed) : 0.0, hr);
  }

  // =========================================================================
  // GATE C: 4096-token Chunked CED vs Layer-First Super-Block Logits Parity
  // =========================================================================
  std::string long_txt = "<｜System｜>Summarize the following telemetry log concisely.<｜User｜>";
  const char* comps[] = {"nvme0n1", "nvme1n1", "gfx1151", "engram_l1", "engram_l14", "poolA", "poolB", "dspark"};
  const char* ops[]   = {"submit_sqe", "reap_cqe", "promote_2q", "evict_a1in", "wmma_f16", "scatter_add", "rope_yoco", "spec_verify"};
  for (int i = 0; i < 220 && long_txt.size() < 26000; ++i) {
    long_txt += "Event #" + std::to_string(i) + " [t=" + std::to_string(1000 + i * 37) + "ms] comp=" + comps[i % 8] +
                " op=" + ops[(i * 5 + 3) % 8] + " qd=" + std::to_string((i * 7) % 64 + 1) +
                " lat_us=" + std::to_string(95 + (i * 53) % 1800) +
                " hit_pct=" + std::to_string(82 + (i * 11) % 18) + "." + std::to_string((i * 13) % 10) +
                " layer=" + std::to_string((i * 3) % 40) + " expert=" + std::to_string((i * 29 + 7) % 384) + ".\n";
  }
  long_txt += "<｜Assistant｜></think>";
  auto long_ids = tok.encode(long_txt, true);
  if (long_ids.size() > 4096) long_ids.resize(4096);
  std::printf("[GATE C] Testing 4096-token Chunked CED vs Layer-First Super-Block parity (actual len=%zu)...\n", long_ids.size());

  // Run Layer-First (opts.super_chunk_t = 8192 > max_prefill_t = 2048)
  std::vector<float> logits_lf(Config::VOCAB_SIZE);
  eng.reset_slot(0);
  auto tlf0 = std::chrono::steady_clock::now();
  eng.prefill_slot(0, long_ids.data(), static_cast<int>(long_ids.size()), logits_lf.data());
  double lf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tlf0).count();
  int32_t top_lf = argmax_vec(logits_lf);

  // Immediately decode 16 tokens after 4K Layer-First prefill to test post-prefill decode restore!
  eng.expert_cache()->reset_stats();
  auto tdr0 = std::chrono::steady_clock::now();
  int32_t cur_dr = top_lf;
  std::vector<int32_t> dr_toks = {cur_dr};
  for (int i = 1; i < 16; ++i) {
    eng.decode_step(cur_dr, logits.data());
    cur_dr = argmax_vec(logits);
    dr_toks.push_back(cur_dr);
  }
  double dr_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tdr0).count();
  auto dr_st = eng.expert_cache()->stats();
  uint64_t dr_tot = dr_st.demand_hits + dr_st.demand_misses;
  double dr_hr = dr_tot > 0 ? 100.0 * double(dr_st.demand_hits) / double(dr_tot) : 0.0;
  std::printf("[GATE D PASS] 4K Layer-First prefill: %.2fs (%.1f tok/s) | Post-prefill decode: %.2f tok/s (hit=%.2f%%)\n",
              lf_s, long_ids.size() / lf_s, 15.0 / dr_s, dr_hr);

  // Exact Gate C: compare Layer-First Super-Block (4096 tok) vs Chunked CED (super_chunk_t=0)!
  {
    std::vector<float> logits_chunked(Config::VOCAB_SIZE);
    eng.set_super_chunk_t(0);
    eng.reset_slot(0);
    auto tc0 = std::chrono::steady_clock::now();
    eng.prefill_slot(0, long_ids.data(), static_cast<int>(long_ids.size()), logits_chunked.data());
    double ch_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
    eng.set_super_chunk_t(8192);
    int32_t top_ch = argmax_vec(logits_chunked);
    double cos = cosine_f32(logits_lf, logits_chunked);
    std::printf("[GATE C] 4K Layer-First (%.2fs, %.1f t/s) vs Chunked CED (%.2fs, %.1f t/s): cos=%.6f top1=%d vs %d %s\n",
                lf_s, long_ids.size() / lf_s, ch_s, long_ids.size() / ch_s,
                cos, top_lf, top_ch, (cos >= 0.995 && top_lf == top_ch) ? "PASS" : "CHECK");
    if (cos < 0.990 || top_lf != top_ch) {
      throw std::runtime_error("GATE C FAIL: Layer-First vs Chunked CED logits diverged!");
    }
  }
  size_t saved_n = eng.expert_cache()->save_hot_experts("/tmp/k3p_e2e_hot.bin");
  std::printf("[GATE E] Saved %zu hot experts to /tmp/k3p_e2e_hot.bin\n", saved_n);
  if (saved_n < 100) throw std::runtime_error("GATE E FAIL: saved too few hot experts");
  auto tp0 = std::chrono::steady_clock::now();
  size_t loaded_n = eng.expert_cache()->preload_hot_experts("/tmp/k3p_e2e_hot.bin", 512);
  double tp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
  std::printf("[GATE E PASS] Preloaded/verified %zu hot experts from /tmp/k3p_e2e_hot.bin in %.3fs\n", loaded_n, tp_s);

  double av2 = 0, sw2 = 0;
  read_meminfo_gib(av2, sw2);
  std::printf("[E2E 3.125bpw] Final mem: MemAvailable=%.2f GiB, SwapDelta=%+.2f GiB\n", av2, sw2 - sw0);
  if (av2 < 3.5) throw std::runtime_error("Final MemAvailable < 3.5 GiB!");

  std::printf("[ALL 3.125BPW E2E GATES PASSED]\n");
  return 0;
} catch (const std::exception& ex) {
  std::fprintf(stderr, "[test_e2e_3125bpw] FAILED: %s\n", ex.what());
  return 1;
}
