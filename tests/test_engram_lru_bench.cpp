#include "engram.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr uint64_t kRealRowsL01 = 384006168ull;
constexpr uint64_t kRealRowsL14 = 384016682ull;
constexpr uint64_t kRowBytes = dsv41::EngramReader::kLm4RowBytes; // 144

struct EnvGuard {
  std::string key;
  bool had = false;
  std::string old;
  EnvGuard(const char* k, const char* v) : key(k) {
    if (const char* cur = std::getenv(k)) {
      had = true;
      old = cur;
    }
    if (v) ::setenv(k, v, 1);
    else ::unsetenv(k);
  }
  ~EnvGuard() {
    if (had) ::setenv(key.c_str(), old.c_str(), 1);
    else ::unsetenv(key.c_str());
  }
};

uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

void write_lm4_meta_json(const fs::path& ssd_dir, uint64_t rows0, uint64_t rows1) {
  fs::create_directories(ssd_dir);
  std::ofstream f(ssd_dir / "engram_meta.json");
  f << "{\n"
    << "  \"format\": \"LM4_G32_FP16\",\n"
    << "  \"row_bytes\": 144,\n"
    << "  \"tables\": {\n"
    << "    \"1\":  {\"file\": \"engram_L01.lm4\", \"rows\": " << rows0 << ", \"dim\": 256, \"row_bytes\": 144},\n"
    << "    \"14\": {\"file\": \"engram_L14.lm4\", \"rows\": " << rows1 << ", \"dim\": 256, \"row_bytes\": 144}\n"
    << "  }\n"
    << "}\n";
}

void create_sparse_lm4_dir(const fs::path& base_dir, uint64_t rows0, uint64_t rows1) {
  const fs::path ssd_dir = base_dir / "engram_ssd";
  write_lm4_meta_json(ssd_dir, rows0, rows1);
  const std::pair<const char*, uint64_t> files[2] = {
      {"engram_L01.lm4", rows0 * kRowBytes},
      {"engram_L14.lm4", rows1 * kRowBytes},
  };
  for (const auto& [name, sz] : files) {
    fs::path p = ssd_dir / name;
    int fd = ::open(p.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("open sparse lm4 failed: " + p.string());
    if (::ftruncate(fd, static_cast<off_t>(sz)) != 0) {
      ::close(fd);
      throw std::runtime_error("ftruncate sparse lm4 failed: " + p.string());
    }
    ::close(fd);
  }
}

// Compute exact Engram row_ids for a token sequence (mirrors EngramReader::read_layer_rows)
// so we can populate non-zero deterministic LM4 payloads ONLY at accessed rows in our sparse file.
struct MetaCpu {
  int32_t pad_id = 0;
  std::vector<int32_t> token_map;
  uint64_t primes[2][24]{};
  uint64_t offsets[2][24]{};
  uint64_t mult[2][4]{};

  void load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("open meta failed: " + path);
    uint32_t magic = 0, vocab = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&vocab), 4);
    f.read(reinterpret_cast<char*>(&pad_id), 4);
    token_map.resize(vocab);
    f.read(reinterpret_cast<char*>(token_map.data()), static_cast<std::streamsize>(vocab * 4));
    f.read(reinterpret_cast<char*>(primes), sizeof(primes));
    f.read(reinterpret_cast<char*>(offsets), sizeof(offsets));
    f.read(reinterpret_cast<char*>(mult), sizeof(mult));
    if (!f) throw std::runtime_error("meta read failed");
  }

  void collect_rows(const std::vector<int32_t>& toks, std::unordered_set<uint64_t> out[2]) const {
    std::vector<int64_t> hist(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) {
      int32_t tid = toks[i];
      hist[i] = (tid >= 0 && tid < static_cast<int32_t>(token_map.size())) ? token_map[tid] : pad_id;
    }
    for (int li = 0; li < 2; ++li) {
      for (size_t p = 0; p < hist.size(); ++p) {
        uint64_t rolling = 0;
        bool blocked = false;
        for (int shift = 0; shift < 4; ++shift) {
          int64_t raw = (p >= static_cast<size_t>(shift)) ? hist[p - shift] : -1;
          if (p < static_cast<size_t>(shift) || raw == -1) blocked = true;
          int64_t tok = blocked ? pad_id : raw;
          uint64_t prod = static_cast<uint64_t>(tok) * mult[li][shift];
          rolling = (shift == 0) ? prod : (rolling ^ prod);
          if (shift == 0) continue;
          for (int h = 0; h < 8; ++h) {
            int col = (shift - 1) * 8 + h;
            uint64_t rid = (rolling % primes[li][col]) + offsets[li][col];
            out[li].insert(rid);
          }
        }
      }
    }
  }
};

void populate_deterministic_rows(const fs::path& base_dir, const std::unordered_set<uint64_t> rows[2]) {
  const char* names[2] = {"engram_L01.lm4", "engram_L14.lm4"};
  // Valid normal FP16 scale encodings in [0.0625 .. 1.0]
  const uint16_t valid_scales[8] = {0x2C00, 0x3000, 0x3400, 0x3800, 0x3C00, 0xB000, 0xB400, 0xB800};
  for (int li = 0; li < 2; ++li) {
    fs::path p = base_dir / "engram_ssd" / names[li];
    int fd = ::open(p.c_str(), O_RDWR);
    if (fd < 0) throw std::runtime_error("open populate failed");
    std::array<uint8_t, kRowBytes> buf{};
    for (uint64_t rid : rows[li]) {
      uint64_t seed = splitmix64(rid ^ (static_cast<uint64_t>(li) * 0x517cc1b727220a95ULL));
      for (size_t i = 0; i < 128; i += 8) {
        uint64_t w = splitmix64(seed + i);
        std::memcpy(buf.data() + i, &w, 8);
      }
      for (int g = 0; g < 8; ++g) {
        uint16_t sc = valid_scales[(seed >> (g * 4)) & 7u];
        std::memcpy(buf.data() + 128 + g * 2, &sc, 2);
      }
      ssize_t nw = ::pwrite(fd, buf.data(), kRowBytes, static_cast<off_t>(rid * kRowBytes));
      if (nw != static_cast<ssize_t>(kRowBytes)) {
        ::close(fd);
        throw std::runtime_error("pwrite populate failed");
      }
    }
    ::close(fd);
  }
}

// ============================================================================
// Unit Test A: Bit-exactness across all 4 modes + heavy eviction churn + prefetch
// ============================================================================
bool run_test_bit_exact_and_churn(const fs::path& work_dir, const std::string& meta_bin) {
  std::printf("\n[Unit Test A] Bit-exactness, prefetch, parallel hit-decode & eviction-churn stress...\n");
  EnvGuard g1("DSV41_ENGRAM_NO_ODIRECT", "1");
  EnvGuard g2("DSV41_ENGRAM_ALLOW_BUFFERED", "1");

  const fs::path sim_dir = work_dir / "sim_exact";
  create_sparse_lm4_dir(sim_dir, kRealRowsL01, kRealRowsL14);

  // Build 3 deterministic sequences:
  // - seq_small (64 tokens, fits in cache)
  // - seq_par   (256 tokens = 6,144 rows/layer -> triggers 8-thread parallel LM4 hit decode!)
  // - seq_churn (600 unique tokens = 14,400 rows/layer -> 3x larger than 1 MiB cache -> heavy evictions!)
  auto make_seq = [](int n, uint64_t seed) {
    std::vector<int32_t> v(n);
    for (int i = 0; i < n; ++i) {
      v[i] = static_cast<int32_t>(100 + (splitmix64(seed + i) % 80000));
    }
    return v;
  };
  auto seq_small = make_seq(64, 1111);
  auto seq_par = make_seq(256, 2222);
  auto seq_churn = make_seq(600, 3333);

  MetaCpu meta;
  meta.load(meta_bin);
  std::unordered_set<uint64_t> used_rows[2];
  meta.collect_rows(seq_small, used_rows);
  meta.collect_rows(seq_par, used_rows);
  meta.collect_rows(seq_churn, used_rows);
  populate_deterministic_rows(sim_dir, used_rows);
  std::printf("  Populated deterministic non-zero LM4 rows: L01=%zu, L14=%zu\n",
              used_rows[0].size(), used_rows[1].size());

  // Ground-truth uncached oracle (cache_mib = 0)
  dsv41::EngramReader oracle;
  if (!oracle.init_dir(sim_dir.string(), meta_bin, 0)) {
    std::printf("  FAIL: oracle init_dir failed\n");
    return false;
  }
  auto run_seq = [](dsv41::EngramReader& r, const std::vector<int32_t>& seq,
                    std::vector<uint16_t>& o0, std::vector<uint16_t>& o1) {
    r.reset_history();
    r.push_tokens(seq.data(), static_cast<int>(seq.size()));
    r.start_read_async(static_cast<int>(seq.size()));
    o0 = r.wait_and_get(0);
    o1 = r.wait_and_get(1);
  };
  std::vector<uint16_t> ref_s0, ref_s1, ref_p0, ref_p1, ref_c0, ref_c1;
  run_seq(oracle, seq_small, ref_s0, ref_s1);
  run_seq(oracle, seq_par, ref_p0, ref_p1);
  run_seq(oracle, seq_churn, ref_c0, ref_c1);
  // Sanity: ensure non-zero reference data!
  uint64_t nz = 0;
  for (uint16_t b : ref_s0) if (b != 0) nz++;
  if (nz < ref_s0.size() / 4) {
    std::printf("  FAIL: reference output mostly zero (%llu/%zu)\n",
                static_cast<unsigned long long>(nz), ref_s0.size());
    return false;
  }
  oracle.shutdown();

  struct ModeCfg {
    const char* name;
    const char* packed;
    const char* policy;
  };
  const ModeCfg modes[4] = {
      {"BF16 + LRU",       "0", "lru"},
      {"BF16 + W-TinyLFU", "0", "wtinylfu"},
      {"LM4  + LRU",       "1", "lru"},
      {"LM4  + W-TinyLFU", "1", "wtinylfu"},
  };

  bool all_ok = true;
  for (const auto& m : modes) {
    EnvGuard gp("DSV41_ENGRAM_PACKED_LM4", m.packed);
    EnvGuard gc("DSV41_ENGRAM_CACHE_POLICY", m.policy);

    // 1) Medium cache (16 MiB) -> verify budget, cold/hot bit-exactness, parallel hit-decode, prefetch, batch_tails
    {
      dsv41::EngramReader r;
      if (!r.init_dir(sim_dir.string(), meta_bin, 16)) {
        std::printf("  FAIL [%s]: init_dir(16) failed\n", m.name);
        return false;
      }
      const size_t tot_bytes = r.lru_total_bytes(0) + r.lru_total_bytes(1);
      const bool budget_ok = (tot_bytes <= 16ull << 20);
      std::vector<uint16_t> g0, g1;
      // Cold + Hot small
      run_seq(r, seq_small, g0, g1);
      bool eq1 = (g0 == ref_s0 && g1 == ref_s1);
      const uint64_t h_before = r.lru_hits();
      run_seq(r, seq_small, g0, g1);
      const uint64_t h_after = r.lru_hits();
      bool eq2 = (g0 == ref_s0 && g1 == ref_s1);
      bool hot_ok = (h_after - h_before == static_cast<uint64_t>(seq_small.size()) * 24u * 2u);

      // Cold + Hot parallel hit-decode (256 tokens = 6,144 rows/layer >= 1024 threshold!)
      run_seq(r, seq_par, g0, g1);
      bool eq3 = (g0 == ref_p0 && g1 == ref_p1);
      const uint64_t hp0 = r.lru_hits();
      run_seq(r, seq_par, g0, g1);
      const uint64_t hp1 = r.lru_hits();
      bool eq4 = (g0 == ref_p0 && g1 == ref_p1);
      bool par_hot_ok = (hp1 - hp0 == static_cast<uint64_t>(seq_par.size()) * 24u * 2u);

      // Batch tails B=6 check against last 6 tokens of seq_par
      std::array<std::array<int64_t, 4>, 6> tails{};
      for (int b = 0; b < 6; ++b) {
        size_t pos = seq_par.size() - 6 + static_cast<size_t>(b);
        for (int s = 0; s < 4; ++s) {
          tails[b][s] = (pos >= static_cast<size_t>(s))
                            ? r.compress_token(seq_par[pos - s])
                            : -1;
        }
      }
      r.start_read_batch_tails_async(tails.data(), 6);
      auto t0 = r.wait_and_get(0);
      auto t1 = r.wait_and_get(1);
      const size_t tail_off = (seq_par.size() - 6) * 24 * 256;
      bool tail_ok = (t0.size() == 6 * 24 * 256 && t1.size() == 6 * 24 * 256 &&
                      std::memcmp(t0.data(), ref_p0.data() + tail_off, t0.size() * 2) == 0 &&
                      std::memcmp(t1.data(), ref_p1.data() + tail_off, t1.size() * 2) == 0);

      const size_t cap0 = r.lru_cap_rows(0);
      const size_t cap1 = r.lru_cap_rows(1);
      // Prefetch hint test on fresh reader
      r.shutdown();
      dsv41::EngramReader rp;
      rp.init_dir(sim_dir.string(), meta_bin, 16);
      rp.prefetch_hint(tails.data(), 6);
      // Immediately start real read (waits for prefetch to finish, then should be 100% cache hits!)
      rp.start_read_batch_tails_async(tails.data(), 6);
      auto pt0 = rp.wait_and_get(0);
      auto pt1 = rp.wait_and_get(1);
      bool pf_ok = (pt0 == t0 && pt1 == t1 && rp.lru_misses() == 0 && rp.lru_hits() == 6 * 24 * 2);
      rp.shutdown();

      bool ok16 = budget_ok && eq1 && eq2 && hot_ok && eq3 && eq4 && par_hot_ok && tail_ok && pf_ok;
      std::printf("  %-18s [16 MiB] cap=[L1=%zu,L14=%zu] ram=%.2f MiB | eq=%d/%d/%d/%d hot=%d par_hot=%d tail=%d pf=%d => %s\n",
                  m.name, cap0, cap1,
                  static_cast<double>(tot_bytes) / (1024.0 * 1024.0),
                  eq1, eq2, eq3, eq4, hot_ok, par_hot_ok, tail_ok, pf_ok,
                  ok16 ? "PASS" : "FAIL");
      all_ok = all_ok && ok16;
    }

    // 2) Tiny cache (1 MiB) heavy eviction/promotion/rejection churn stress test (forces >50K evictions!)
    {
      dsv41::EngramReader rc;
      if (!rc.init_dir(sim_dir.string(), meta_bin, 1)) {
        std::printf("  FAIL [%s]: init_dir(1) failed\n", m.name);
        return false;
      }
      bool churn_ok = true;
      for (int iter = 0; iter < 5; ++iter) {
        std::vector<uint16_t> g0, g1;
        run_seq(rc, seq_small, g0, g1);
        if (g0 != ref_s0 || g1 != ref_s1) churn_ok = false;
        run_seq(rc, seq_churn, g0, g1);
        if (g0 != ref_c0 || g1 != ref_c1) churn_ok = false;
        run_seq(rc, seq_par, g0, g1);
        if (g0 != ref_p0 || g1 != ref_p1) churn_ok = false;
      }
      std::printf("  %-18s [ 1 MiB] churn 5x(small+600+256): hits=%llu misses=%llu prom=%llu rej=%llu bit_exact=%d => %s\n",
                  m.name,
                  static_cast<unsigned long long>(rc.lru_hits()),
                  static_cast<unsigned long long>(rc.lru_misses()),
                  static_cast<unsigned long long>(rc.wtinylfu_promotes()),
                  static_cast<unsigned long long>(rc.wtinylfu_rejects()),
                  static_cast<int>(churn_ok),
                  churn_ok ? "PASS" : "FAIL");
      rc.shutdown();
      all_ok = all_ok && churn_ok;
    }
  }
  fs::remove_all(sim_dir);
  return all_ok;
}

// ============================================================================
// Unit Test B: Adversarial Scan-Resistance (Hot Decode Set + Huge Cold Longdoc Scan)
// ============================================================================
bool run_test_scan_resistance(const fs::path& work_dir, const std::string& meta_bin) {
  std::printf("\n[Unit Test B] Adversarial Scan-Resistance (4 MiB cache + 8x-oversized 1-hit longdoc scan)...\n");
  EnvGuard g1("DSV41_ENGRAM_NO_ODIRECT", "1");
  EnvGuard g2("DSV41_ENGRAM_ALLOW_BUFFERED", "1");
  EnvGuard g3("DSV41_ENGRAM_PACKED_LM4", "1");

  const fs::path sim_dir = work_dir / "sim_scan";
  create_sparse_lm4_dir(sim_dir, kRealRowsL01, kRealRowsL14);

  // Hot decode working set: 120 tokens (~2,880 rows/layer, easily fits in 4 MiB = ~14K L1 / ~9.5K L14 rows)
  std::vector<int32_t> hot_toks(120);
  for (int i = 0; i < 120; ++i) hot_toks[i] = 500 + i * 7;

  // Adversarial cold 1-hit longdoc scan: 4,000 unique tokens (~96,000 unique rows/layer > 6x cache!)
  std::vector<int32_t> cold_scan(4000);
  for (int i = 0; i < 4000; ++i) cold_scan[i] = 20000 + i * 19;

  auto measure_retention = [&](const char* policy) -> double {
    EnvGuard gp("DSV41_ENGRAM_CACHE_POLICY", policy);
    dsv41::EngramReader r;
    r.init_dir(sim_dir.string(), meta_bin, 4);
    // Warm hot decode working set 3 times (builds frequency = 3 in CMS)
    for (int rep = 0; rep < 3; ++rep) {
      r.reset_history();
      r.push_tokens(hot_toks.data(), static_cast<int>(hot_toks.size()));
      r.start_read_async(static_cast<int>(hot_toks.size()));
      (void)r.wait_and_get(0);
      (void)r.wait_and_get(1);
    }
    // Blast 1-hit cold longdoc scan in 512-token chunks
    r.reset_history();
    r.push_tokens(cold_scan.data(), static_cast<int>(cold_scan.size()));
    for (int off = 0; off < static_cast<int>(cold_scan.size()); off += 512) {
      int n = std::min(512, static_cast<int>(cold_scan.size()) - off);
      r.start_read_span_async(off + n, n);
      (void)r.wait_and_get(0);
      (void)r.wait_and_get(1);
    }
    // Re-query hot decode set and measure exact retention!
    const uint64_t h0 = r.lru_hits();
    const uint64_t m0 = r.lru_misses();
    r.reset_history();
    r.push_tokens(hot_toks.data(), static_cast<int>(hot_toks.size()));
    r.start_read_async(static_cast<int>(hot_toks.size()));
    (void)r.wait_and_get(0);
    (void)r.wait_and_get(1);
    const uint64_t dh = r.lru_hits() - h0;
    const uint64_t dm = r.lru_misses() - m0;
    const double ret_pct = 100.0 * static_cast<double>(dh) / static_cast<double>(dh + dm);
    std::printf("  policy=%-9s hot_retention=%.2f%% (hits=%llu, misses=%llu | prom=%llu, rej=%llu)\n",
                policy, ret_pct,
                static_cast<unsigned long long>(dh),
                static_cast<unsigned long long>(dm),
                static_cast<unsigned long long>(r.wtinylfu_promotes()),
                static_cast<unsigned long long>(r.wtinylfu_rejects()));
    r.shutdown();
    return ret_pct;
  };

  const double ret_lru = measure_retention("lru");
  const double ret_wt = measure_retention("wtinylfu");
  fs::remove_all(sim_dir);

  const bool ok = (ret_wt >= 90.0 && ret_wt > ret_lru + 50.0);
  std::printf("  Scan-resistance gate (W-TinyLFU >= 90%% and > LRU+50pp): %s (delta=+%.2f pp)\n",
              ok ? "PASS" : "FAIL", ret_wt - ret_lru);
  return ok;
}

// ============================================================================
// Unit Test C: CPU Hit-Decode Latency Microbenchmark (BF16 memcpy vs LM4 LUT decode)
// ============================================================================
void run_bench_hit_latency(const fs::path& work_dir, const std::string& meta_bin) {
  std::printf("\n[Microbench C] 100%%-Hot Cache Hit Latency (BF16 memcpy vs LM4 LUT decode)...\n");
  EnvGuard g1("DSV41_ENGRAM_NO_ODIRECT", "1");
  EnvGuard g2("DSV41_ENGRAM_ALLOW_BUFFERED", "1");

  const fs::path sim_dir = work_dir / "sim_lat";
  create_sparse_lm4_dir(sim_dir, kRealRowsL01, kRealRowsL14);

  const int sizes[4] = {1, 6, 512, 2048};
  const int iters[4] = {500, 500, 30, 15};

  std::printf("  %-18s | %10s | %10s | %10s | %10s\n",
              "Mode", "B=1 (us)", "B=6 (us)", "T=512 (ms)", "T=2048 (ms)");
  std::printf("  -------------------+------------+------------+------------+-----------\n");

  for (const char* packed : {"0", "1"}) {
    EnvGuard gp("DSV41_ENGRAM_PACKED_LM4", packed);
    EnvGuard gc("DSV41_ENGRAM_CACHE_POLICY", "wtinylfu");
    dsv41::EngramReader r;
    r.init_dir(sim_dir.string(), meta_bin, 128);
    double vals[4]{};
    for (int si = 0; si < 4; ++si) {
      int n = sizes[si];
      std::vector<int32_t> toks(n);
      for (int i = 0; i < n; ++i) toks[i] = 1000 + i * 3;
      r.reset_history();
      r.push_tokens(toks.data(), n);
      // Warm
      r.start_read_async(n);
      (void)r.wait_and_get(0);
      (void)r.wait_and_get(1);

      const auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters[si]; ++it) {
        r.start_read_async(n);
        (void)r.wait_and_get(0);
        (void)r.wait_and_get(1);
      }
      const auto t1 = std::chrono::steady_clock::now();
      const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters[si];
      vals[si] = (si < 2) ? us : (us / 1000.0);
    }
    std::printf("  %-18s | %10.1f | %10.1f | %10.2f | %10.2f\n",
                std::strcmp(packed, "1") == 0 ? "LM4-packed decode" : "BF16 memcpy",
                vals[0], vals[1], vals[2], vals[3]);
    r.shutdown();
  }
  fs::remove_all(sim_dir);
}

// ============================================================================
// Benchmark D: Real 1,200-Prompt Stage 2 Trace (768,973 real DeepSeek tokens!)
// ============================================================================
struct PromptRec {
  uint32_t dom;
  std::vector<int32_t> toks;
};

std::vector<PromptRec> load_trace(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("open trace failed: " + path);
  uint32_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 4);
  std::vector<PromptRec> out(n);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t dom = 0, len = 0;
    f.read(reinterpret_cast<char*>(&dom), 4);
    f.read(reinterpret_cast<char*>(&len), 4);
    out[i].dom = dom;
    out[i].toks.resize(len);
    f.read(reinterpret_cast<char*>(out[i].toks.data()), static_cast<std::streamsize>(len * 4));
  }
  if (!f) throw std::runtime_error("trace truncated");
  return out;
}

struct SimCache {
  static constexpr uint32_t kNil = 0xffffffffu;
  static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
  }
  uint32_t cap = 0, used = 0, head = kNil, tail = kNil;
  uint32_t win_cap = 0, win_used = 0, win_head = kNil, win_tail = kNil;
  uint32_t ht_mask = 0, cms_mask = 0;
  uint64_t cms_ops = 0, cms_reset_at = 0;
  bool use_wt = false;
  std::vector<uint64_t> keys;
  std::vector<uint32_t> prev, next, ht_slot;
  std::vector<uint8_t> in_win, cms;
  uint64_t hits = 0, dedups = 0, misses = 0;

  void init(size_t max_bytes, bool packed_lm4, bool wt) {
    use_wt = wt;
    const size_t row_bytes = packed_lm4 ? 144u : 512u;
    const size_t per_meta = 16u + (wt ? 1u : 0u);
    auto calc_ht = [](size_t rows) -> uint32_t {
      size_t need = std::max<size_t>(2048, (rows * 3 + 1) / 2), p2 = 2048;
      while (p2 < need && p2 < (size_t{1} << 27)) p2 <<= 1;
      return static_cast<uint32_t>(p2);
    };
    auto calc_cms = [](size_t rows) -> uint32_t {
      size_t need = std::max<size_t>(8192, rows * 2u), p2 = 8192;
      while (p2 < need && p2 < (size_t{1} << 24)) p2 <<= 1;
      return static_cast<uint32_t>(p2);
    };
    auto tot_b = [&](size_t rows) -> size_t {
      if (rows == 0) return 0;
      size_t t = rows * (row_bytes + per_meta) + static_cast<size_t>(calc_ht(rows)) * 4u;
      if (wt) t += static_cast<size_t>(calc_cms(rows)) * 2u;
      return t;
    };
    size_t lo = 0, hi = std::min<size_t>(1u << 26, max_bytes / (row_bytes + per_meta));
    while (lo < hi) {
      size_t mid = lo + (hi - lo + 1) / 2;
      if (tot_b(mid) <= max_bytes) lo = mid; else hi = mid - 1;
    }
    cap = static_cast<uint32_t>(lo);
    uint32_t htc = calc_ht(lo);
    ht_mask = htc - 1u;
    keys.assign(cap, UINT64_MAX);
    prev.assign(cap, kNil);
    next.assign(cap, kNil);
    ht_slot.assign(htc, kNil);
    if (use_wt && cap >= 16) {
      win_cap = static_cast<uint32_t>(std::max<size_t>(1, cap / 100u));
      in_win.assign(cap, 0u);
      uint32_t cw = calc_cms(lo);
      cms_mask = cw - 1u;
      cms.assign(static_cast<size_t>(cw) * 2u, 0u);
      cms_reset_at = std::max<uint64_t>(4096, static_cast<uint64_t>(cap) * 10u);
    } else {
      use_wt = false;
    }
  }

  inline void cms_inc(uint64_t key) {
    if (!use_wt) return;
    const size_t stride = static_cast<size_t>(cms_mask + 1u) >> 1;
    uint64_t h1 = mix64(key), h2 = mix64(h1 ^ 0x9e3779b97f4a7c15ULL);
    uint32_t c[4] = {uint32_t(h1) & cms_mask, uint32_t(h1 >> 32) & cms_mask,
                     uint32_t(h2) & cms_mask, uint32_t(h2 >> 32) & cms_mask};
    for (int r = 0; r < 4; ++r) {
      uint8_t& b = cms[size_t(r) * stride + (c[r] >> 1)];
      if (c[r] & 1u) { uint8_t v = b >> 4; if (v < 15) b = uint8_t((b & 0x0Fu) | ((v + 1u) << 4)); }
      else { uint8_t v = b & 0x0Fu; if (v < 15) b = uint8_t((b & 0xF0u) | (v + 1u)); }
    }
    if (++cms_ops >= cms_reset_at) {
      for (uint8_t& b : cms) b = uint8_t((b >> 1) & 0x77u);
      cms_ops = 0;
    }
  }
  inline uint8_t cms_est(uint64_t key) const {
    const size_t stride = static_cast<size_t>(cms_mask + 1u) >> 1;
    uint64_t h1 = mix64(key), h2 = mix64(h1 ^ 0x9e3779b97f4a7c15ULL);
    uint32_t c[4] = {uint32_t(h1) & cms_mask, uint32_t(h1 >> 32) & cms_mask,
                     uint32_t(h2) & cms_mask, uint32_t(h2 >> 32) & cms_mask};
    uint8_t best = 15;
    for (int r = 0; r < 4; ++r) {
      uint8_t b = cms[size_t(r) * stride + (c[r] >> 1)];
      uint8_t v = (c[r] & 1u) ? uint8_t(b >> 4) : uint8_t(b & 0x0Fu);
      if (v < best) best = v;
    }
    return best;
  }
  inline void unlink(uint32_t& lh, uint32_t& lt, uint32_t s) {
    uint32_t p = prev[s], n = next[s];
    if (p != kNil) next[p] = n; else lh = n;
    if (n != kNil) prev[n] = p; else lt = p;
    prev[s] = next[s] = kNil;
  }
  inline void push_front(uint32_t& lh, uint32_t& lt, uint32_t s) {
    prev[s] = kNil; next[s] = lh;
    if (lh != kNil) prev[lh] = s;
    lh = s; if (lt == kNil) lt = s;
  }
  inline void ht_erase(uint32_t slot, uint64_t old_k) {
    uint32_t idx = uint32_t(mix64(old_k)) & ht_mask;
    while (ht_slot[idx] != slot) idx = (idx + 1u) & ht_mask;
    uint32_t hole = idx, cur = (hole + 1u) & ht_mask;
    while (ht_slot[cur] != kNil) {
      uint32_t sc = ht_slot[cur], home = uint32_t(mix64(keys[sc])) & ht_mask;
      bool inr = (home <= cur) ? (hole >= home && hole < cur) : (hole >= home || hole < cur);
      if (inr) { ht_slot[hole] = sc; hole = cur; }
      cur = (cur + 1u) & ht_mask;
    }
    ht_slot[hole] = kNil;
  }
  inline void ht_ins(uint32_t slot, uint64_t k) {
    uint32_t h = uint32_t(mix64(k)) & ht_mask;
    while (ht_slot[h] != kNil) h = (h + 1u) & ht_mask;
    ht_slot[h] = slot;
  }
  inline bool lookup_touch(uint64_t key) {
    if (cap == 0) return false;
    if (use_wt) cms_inc(key);
    uint32_t h = uint32_t(mix64(key)) & ht_mask;
    while (true) {
      uint32_t s = ht_slot[h];
      if (s == kNil) return false;
      if (keys[s] == key) {
        uint32_t& lh = (use_wt && in_win[s]) ? win_head : head;
        uint32_t& lt = (use_wt && in_win[s]) ? win_tail : tail;
        if (s != lh) { unlink(lh, lt, s); push_front(lh, lt, s); }
        return true;
      }
      h = (h + 1u) & ht_mask;
    }
  }
  inline void insert(uint64_t key) {
    if (cap == 0) return;
    if (!use_wt) {
      uint32_t s = (used < cap) ? used++ : tail;
      if (s == tail && used == cap) { uint64_t ok = keys[s]; unlink(head, tail, s); ht_erase(s, ok); }
      keys[s] = key; push_front(head, tail, s); ht_ins(s, key);
      return;
    }
    if (used < cap) {
      uint32_t s = used++;
      keys[s] = key;
      if ((used - 1u) - win_used < cap - win_cap) { in_win[s] = 0; push_front(head, tail, s); }
      else { in_win[s] = 1; win_used++; push_front(win_head, win_tail, s); }
      ht_ins(s, key);
      return;
    }
    uint32_t wv = win_tail, mv = tail, s = kNil;
    if (mv != kNil && cms_est(keys[wv]) > cms_est(keys[mv])) {
      unlink(win_head, win_tail, wv); in_win[wv] = 0; push_front(head, tail, wv);
      uint64_t ok = keys[mv]; unlink(head, tail, mv); ht_erase(mv, ok); s = mv;
    } else {
      uint64_t ok = keys[wv]; unlink(win_head, win_tail, wv); ht_erase(wv, ok); s = wv;
    }
    keys[s] = key; in_win[s] = 1; push_front(win_head, win_tail, s); ht_ins(s, key);
  }
};

void run_bench_stage2_trace(const fs::path& work_dir, const std::string& meta_bin,
                            const std::string& trace_path) {
  std::printf("\n[Benchmark D] Real 1,200-Prompt Stage 2 Stratified Trace (agentic/code/longdoc/reasoning)...\n");
  auto prompts = load_trace(trace_path);
  uint64_t total_toks = 0;
  for (const auto& p : prompts) total_toks += p.toks.size();
  std::printf("  Loaded %zu prompts, %llu tokens (%llu Engram row lookups/pass across L1+L14)\n",
              prompts.size(),
              static_cast<unsigned long long>(total_toks),
              static_cast<unsigned long long>(total_toks * 48ull));

  // Step 1: Real EngramReader io_uring end-to-end A/B on first 160 stratified prompts (40/domain, 2 passes)
  //         so we verify real EngramReader hits/dedups/misses directly with zero syscall timeout!
  const size_t e2e_n = std::min<size_t>(160, prompts.size());
  EnvGuard g1("DSV41_ENGRAM_NO_ODIRECT", "1");
  EnvGuard g2("DSV41_ENGRAM_ALLOW_BUFFERED", "1");

  const fs::path sim_dir = work_dir / "sim_trace";
  create_sparse_lm4_dir(sim_dir, kRealRowsL01, kRealRowsL14);

  struct BenchCfg {
    const char* label;
    const char* packed;
    const char* policy;
    size_t cache_mib;
  };
  const BenchCfg e2e_cfgs[] = {
      {"BF16 + LRU      (baseline)", "0", "lru",      256},
      {"LM4  + LRU                ", "1", "lru",      256},
      {"LM4  + W-TinyLFU          ", "1", "wtinylfu", 256},
      {"BF16 + LRU      (Stage 2!)", "0", "lru",      2048},
      {"LM4  + LRU                ", "1", "lru",      2048},
      {"LM4  + W-TinyLFU          ", "1", "wtinylfu", 2048},
  };

  std::printf("\n  [D.1] Live EngramReader io_uring A/B (%zu stratified real prompts x 2 passes):\n", e2e_n);
  std::printf("  %-26s | %5s | %9s | %7s | %10s | %10s | %10s | %8s | %8s\n",
              "Config", "MiB", "Cap Rows", "RAM MiB", "Hits", "Dedup", "SSD Misses", "Hit+Ded%", "Pass2 H%");
  std::printf("  ---------------------------+-------+-----------+---------+------------+------------+------------+----------+---------\n");

  for (const auto& c : e2e_cfgs) {
    EnvGuard gp("DSV41_ENGRAM_PACKED_LM4", c.packed);
    EnvGuard gc("DSV41_ENGRAM_CACHE_POLICY", c.policy);

    dsv41::EngramReader r;
    if (!r.init_dir(sim_dir.string(), meta_bin, c.cache_mib)) {
      std::printf("  FAIL: init_dir(%zu) failed\n", c.cache_mib);
      continue;
    }
    const size_t cap_rows = r.lru_cap_rows(0) + r.lru_cap_rows(1);
    const double ram_mib = static_cast<double>(r.lru_total_bytes(0) + r.lru_total_bytes(1)) / (1024.0 * 1024.0);

    uint64_t p1_h = 0, p1_d = 0, p1_m = 0;
    for (int pass = 0; pass < 2; ++pass) {
      for (size_t pi = 0; pi < e2e_n; ++pi) {
        const auto& pr = prompts[pi];
        r.reset_history();
        r.push_tokens(pr.toks.data(), static_cast<int>(pr.toks.size()));
        const int total_n = static_cast<int>(pr.toks.size());
        for (int off = 0; off < total_n; off += 2048) {
          int n = std::min(2048, total_n - off);
          r.start_read_span_async(off + n, n);
          (void)r.wait_and_get(0);
          (void)r.wait_and_get(1);
        }
      }
      if (pass == 0) {
        p1_h = r.lru_hits();
        p1_d = r.batch_dedups();
        p1_m = r.lru_misses();
      }
    }
    const uint64_t tot_h = r.lru_hits();
    const uint64_t tot_d = r.batch_dedups();
    const uint64_t tot_m = r.lru_misses();
    const double hd_pct = 100.0 * static_cast<double>(tot_h + tot_d) / static_cast<double>(tot_h + tot_d + tot_m);
    const uint64_t p2_h = tot_h - p1_h;
    const uint64_t p2_d = tot_d - p1_d;
    const uint64_t p2_m = tot_m - p1_m;
    const double p2_hd_pct = 100.0 * static_cast<double>(p2_h + p2_d) / static_cast<double>(p2_h + p2_d + p2_m);

    std::printf("  %-26s | %5zu | %9zu | %7.1f | %10llu | %10llu | %10llu | %7.2f%% | %7.2f%%\n",
                c.label, c.cache_mib, cap_rows, ram_mib,
                static_cast<unsigned long long>(tot_h),
                static_cast<unsigned long long>(tot_d),
                static_cast<unsigned long long>(tot_m),
                hd_pct, p2_hd_pct);
    std::fflush(stdout);
    r.shutdown();
  }
  fs::remove_all(sim_dir);

  // Step 2: Full 1,200-prompt x 2-pass exact cache-policy sweep (73.8M real Engram lookups, zero syscall overhead!)
  // Uses the EXACT same row-hash, capacity sizing, open-addressed HT, 4-bit CMS, and W-TinyLFU transitions as EngramReader.
  std::printf("\n  [D.2] Full 1,200-Prompt x 2-Pass Sweep (73.8M real lookups across 512 MiB -> 5120 MiB):\n");
  MetaCpu meta;
  meta.load(meta_bin);

  struct SweepCfg {
    const char* label;
    bool packed;
    bool wt;
    size_t mib;
  };
  const SweepCfg scfgs[] = {
      {"BF16 + LRU      (baseline)", false, false, 512},
      {"LM4  + LRU                ", true,  false, 512},
      {"LM4  + W-TinyLFU          ", true,  true,  512},
      {"BF16 + LRU      (baseline)", false, false, 1024},
      {"LM4  + LRU                ", true,  false, 1024},
      {"LM4  + W-TinyLFU          ", true,  true,  1024},
      {"BF16 + LRU      (Stage 2!)", false, false, 2048},
      {"LM4  + LRU                ", true,  false, 2048},
      {"LM4  + W-TinyLFU          ", true,  true,  2048},
      {"LM4  + W-TinyLFU (4 GiB)  ", true,  true,  4096},
      {"LM4  + W-TinyLFU (5 GiB)  ", true,  true,  5120},
  };

  std::printf("  %-26s | %5s | %10s | %10s | %10s | %8s | %8s | %8s\n",
              "Config", "MiB", "Cap Rows", "Pass1 Miss", "Pass2 Miss", "P1 H+D%", "P2 H+D%", "Miss Cut");
  std::printf("  ---------------------------+-------+------------+------------+------------+----------+----------+---------\n");

  uint64_t base_2048_tot_miss = 0;
  // Precompute compressed histories once
  std::vector<std::vector<int64_t>> hists(prompts.size());
  for (size_t i = 0; i < prompts.size(); ++i) {
    hists[i].resize(prompts[i].toks.size());
    for (size_t j = 0; j < prompts[i].toks.size(); ++j) {
      int32_t tid = prompts[i].toks[j];
      hists[i][j] = (tid >= 0 && tid < static_cast<int32_t>(meta.token_map.size()))
                        ? meta.token_map[tid] : meta.pad_id;
    }
  }

  std::vector<uint64_t> d_keys(131072, 0);
  std::vector<uint32_t> d_tags(131072, 0);
  uint32_t d_gen = 1;
  const uint32_t d_mask = static_cast<uint32_t>(d_tags.size() - 1);
  std::vector<uint64_t> chunk_misses;
  chunk_misses.reserve(65536);

  for (const auto& c : scfgs) {
    SimCache sc[2];
    const size_t tot_b = c.mib << 20;
    const size_t l14_b = (tot_b * 40u) / 100u;
    sc[0].init(tot_b - l14_b, c.packed, c.wt);
    sc[1].init(l14_b, c.packed, c.wt);

    uint64_t p1_h = 0, p1_d = 0, p1_m = 0;
    for (int pass = 0; pass < 2; ++pass) {
      for (size_t pi = 0; pi < hists.size(); ++pi) {
        const auto& hist = hists[pi];
        const size_t hlen = hist.size();
        for (size_t off = 0; off < hlen; off += 2048) {
          const size_t end = std::min(hlen, off + 2048);
          for (int li = 0; li < 2; ++li) {
            if (++d_gen == 0) { std::fill(d_tags.begin(), d_tags.end(), 0); d_gen = 1; }
            chunk_misses.clear();
            for (size_t p = off; p < end; ++p) {
              uint64_t rolling = 0;
              bool blocked = false;
              for (int shift = 0; shift < 4; ++shift) {
                int64_t raw = (p >= static_cast<size_t>(shift)) ? hist[p - shift] : -1;
                if (p < static_cast<size_t>(shift) || raw == -1) blocked = true;
                int64_t tok = blocked ? meta.pad_id : raw;
                uint64_t prod = static_cast<uint64_t>(tok) * meta.mult[li][shift];
                rolling = (shift == 0) ? prod : (rolling ^ prod);
                if (shift == 0) continue;
                for (int h = 0; h < 8; ++h) {
                  int col = (shift - 1) * 8 + h;
                  uint64_t rid = (rolling % meta.primes[li][col]) + meta.offsets[li][col];
                  if (sc[li].lookup_touch(rid)) {
                    sc[li].hits++;
                  } else {
                    uint32_t dh = uint32_t(SimCache::mix64(rid)) & d_mask;
                    while (d_tags[dh] == d_gen && d_keys[dh] != rid) dh = (dh + 1u) & d_mask;
                    if (d_tags[dh] == d_gen) {
                      sc[li].dedups++;
                    } else {
                      d_tags[dh] = d_gen;
                      d_keys[dh] = rid;
                      chunk_misses.push_back(rid);
                      sc[li].misses++;
                    }
                  }
                }
              }
            }
            for (uint64_t rid : chunk_misses) sc[li].insert(rid);
          }
        }
      }
      if (pass == 0) {
        p1_h = sc[0].hits + sc[1].hits;
        p1_d = sc[0].dedups + sc[1].dedups;
        p1_m = sc[0].misses + sc[1].misses;
      }
    }
    const uint64_t th = sc[0].hits + sc[1].hits;
    const uint64_t td = sc[0].dedups + sc[1].dedups;
    const uint64_t tm = sc[0].misses + sc[1].misses;
    const uint64_t p2_h = th - p1_h, p2_d = td - p1_d, p2_m = tm - p1_m;
    const double p1_pct = 100.0 * double(p1_h + p1_d) / double(p1_h + p1_d + p1_m);
    const double p2_pct = 100.0 * double(p2_h + p2_d) / double(p2_h + p2_d + p2_m);
    if (!c.packed && !c.wt && c.mib == 2048) base_2048_tot_miss = tm;
    char cut_buf[32] = "   --   ";
    if (base_2048_tot_miss > 0) {
      double cut = 100.0 * (1.0 - double(tm) / double(base_2048_tot_miss));
      std::snprintf(cut_buf, sizeof(cut_buf), "%+6.1f%%", -cut);
    }
    std::printf("  %-26s | %5zu | %10u | %10llu | %10llu | %7.2f%% | %7.2f%% | %8s\n",
                c.label, c.mib, sc[0].cap + sc[1].cap,
                static_cast<unsigned long long>(p1_m),
                static_cast<unsigned long long>(p2_m),
                p1_pct, p2_pct, cut_buf);
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string meta_bin = "/home/hawg/work/dsv41-loom-serve/build/engram_meta.bin";
  std::string trace_path = "/home/hawg/.hermes/cache/scratch/stage2_real_prompts_toks.bin";
  std::string scratch_dir = "/home/hawg/.hermes/cache/scratch/engram_lru_test";
  bool skip_trace = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--meta" && i + 1 < argc) meta_bin = argv[++i];
    else if (a == "--trace" && i + 1 < argc) trace_path = argv[++i];
    else if (a == "--skip-trace") skip_trace = true;
  }

  fs::create_directories(scratch_dir);
  bool ok = true;
  ok = run_test_bit_exact_and_churn(scratch_dir, meta_bin) && ok;
  ok = run_test_scan_resistance(scratch_dir, meta_bin) && ok;
  run_bench_hit_latency(scratch_dir, meta_bin);
  if (!skip_trace && fs::exists(trace_path)) {
    run_bench_stage2_trace(scratch_dir, meta_bin, trace_path);
  }
  fs::remove_all(scratch_dir);
  std::printf("\n=== OVERALL UNIT TESTS: %s ===\n", ok ? "ALL PASSED" : "FAILED");
  return ok ? 0 : 1;
}
