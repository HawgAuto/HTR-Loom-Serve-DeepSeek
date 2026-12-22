#include "engram.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint16_t f32_to_bf16_ref(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

struct Metrics {
  double cos = 0.0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  uint64_t nans = 0;
  uint64_t infs = 0;
  uint64_t bit_exact = 0;
  uint64_t total = 0;
};

Metrics compare_bf16_vs_fp64(const uint16_t* got_bf16, const double* ref_fp64, size_t count) {
  double dot = 0.0;
  double ng = 0.0;
  double nr = 0.0;
  double err2 = 0.0;
  Metrics m;
  m.total = count;
  for (size_t i = 0; i < count; ++i) {
    float gf = bf16_to_f32(got_bf16[i]);
    double g = static_cast<double>(gf);
    double r = ref_fp64[i];
    if (std::isnan(g)) { m.nans++; continue; }
    if (std::isinf(g)) { m.infs++; continue; }
    if (got_bf16[i] == f32_to_bf16_ref(static_cast<float>(r))) {
      m.bit_exact++;
    }
    dot += g * r;
    ng += g * g;
    nr += r * r;
    double d = g - r;
    err2 += d * d;
    m.max_abs = std::max(m.max_abs, std::fabs(d));
  }
  double denom = std::sqrt(ng) * std::sqrt(nr);
  m.cos = (denom > 0.0) ? (dot / denom) : 1.0;
  double r_norm = std::sqrt(nr);
  m.rel_l2 = (r_norm > 0.0) ? (std::sqrt(err2) / r_norm) : std::sqrt(err2);
  return m;
}

template <typename T>
std::vector<T> read_bin(const fs::path& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Failed to open " + p.string());
  auto sz = f.tellg();
  if (sz < 0 || static_cast<size_t>(sz) % sizeof(T) != 0) {
    throw std::runtime_error("Bad binary size for " + p.string());
  }
  std::vector<T> out(static_cast<size_t>(sz) / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out.data()), sz);
  if (!f) throw std::runtime_error("Failed to read " + p.string());
  return out;
}

void print_metrics(const char* label, const Metrics& m) {
  std::printf("  %-34s cos=%.9f  rel_l2=%.3e  max_abs=%.3e  nans=%llu  infs=%llu  bf16_exact=%llu/%llu\n",
              label, m.cos, m.rel_l2, m.max_abs,
              static_cast<unsigned long long>(m.nans),
              static_cast<unsigned long long>(m.infs),
              static_cast<unsigned long long>(m.bit_exact),
              static_cast<unsigned long long>(m.total));
}

bool check_gate(const Metrics& m, double min_cos, double max_abs_lim, double max_rel_l2) {
  return m.nans == 0 && m.infs == 0 && m.cos > min_cos &&
         m.max_abs < max_abs_lim && m.rel_l2 < max_rel_l2;
}

bool test_edge_cases(const dsv41::EngramReader& reader) {
  std::printf("[Test 1] LM4_G32_FP16 edge cases (all 16 nibbles, FP16 subnormals, signed zero, RNE)...\n");
  constexpr size_t kRowBytes = dsv41::EngramReader::kLm4RowBytes;
  constexpr size_t kDim = dsv41::Config::ENGRAM_HEAD_DIM;
  std::array<uint8_t, kRowBytes> raw{};
  // 8 group scales: 1.0, -0.5, 0.0, -0.0, smallest subnormal (0x0001), largest subnormal (0x03ff), 2^-14 (0x0400), 0.125
  const uint16_t scales[8] = {0x3C00, 0xB800, 0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3000};
  for (int g = 0; g < 8; ++g) {
    std::memcpy(raw.data() + 128 + g * 2, &scales[g], 2);
    for (int j = 0; j < 16; ++j) {
      uint8_t lo = static_cast<uint8_t>((j * 2) & 0x0F);
      uint8_t hi = static_cast<uint8_t>((j * 2 + 1) & 0x0F);
      raw[g * 16 + j] = static_cast<uint8_t>(lo | (hi << 4));
    }
  }
  std::array<uint16_t, kDim> got{};
  reader.decode_lm4_row_bf16(raw.data(), got.data());
  const double sc_ref[8] = {
      1.0, -0.5, 0.0, -0.0,
      std::ldexp(1.0, -24),
      std::ldexp(1023.0, -24),
      std::ldexp(1.0, -14),
      0.125,
  };
  std::array<double, kDim> ref{};
  for (int g = 0; g < 8; ++g) {
    for (int c = 0; c < 32; ++c) {
      int q = (c & 0x0F) - 8;
      ref[g * 32 + c] = static_cast<double>(q) * sc_ref[g];
    }
  }
  Metrics m = compare_bf16_vs_fp64(got.data(), ref.data(), kDim);
  print_metrics("edge_cases_1row", m);
  bool ok = check_gate(m, 0.99999, 1e-2, 5e-3) && (m.bit_exact == kDim);
  if (!ok) std::printf("  FAIL: edge cases did not match bit-exactly!\n");
  return ok;
}

bool verify_ref_dir(const fs::path& ref_dir, const std::string& meta_bin, bool allow_sparse_e2e) {
  std::printf("[Test 2] Verifying 64 rows each (L01 & L14) vs Python FP64 dequantize_chunk_lm4_fp16 in %s\n",
              ref_dir.c_str());

  // Use reader initialized either from ref_dir (if engram_ssd present) or from sparse/temp dir
  dsv41::EngramReader reader;
  bool e2e_ok = true;
  if (fs::exists(ref_dir / "engram_ssd" / "engram_meta.json")) {
    if (!reader.init_dir(ref_dir.string(), meta_bin, 64)) {
      std::printf("  FAIL: reader.init_dir(%s) returned false!\n", ref_dir.c_str());
      return false;
    }
    if (!reader.is_lm4()) {
      std::printf("  FAIL: expected is_lm4() == true for %s!\n", ref_dir.c_str());
      return false;
    }
  } else {
    std::printf("  FAIL: missing %s/engram_ssd/engram_meta.json\n", ref_dir.c_str());
    return false;
  }

  bool ok = test_edge_cases(reader);

  constexpr size_t kDim = dsv41::Config::ENGRAM_HEAD_DIM;
  constexpr size_t kRowBytes = dsv41::EngramReader::kLm4RowBytes;
  const char* tags[2] = {"L01", "L14"};
  for (int li = 0; li < 2; ++li) {
    fs::path raw_p = ref_dir / (std::string(tags[li]) + "_raw.bin");
    fs::path fp64_p = ref_dir / (std::string(tags[li]) + "_fp64.f64");
    auto raw = read_bin<uint8_t>(raw_p);
    auto ref = read_bin<double>(fp64_p);
    if (raw.size() != 64 * kRowBytes || ref.size() != 64 * kDim) {
      std::printf("  FAIL: unexpected shape for %s (raw=%zu, ref=%zu)\n",
                  tags[li], raw.size(), ref.size());
      return false;
    }
    std::vector<uint16_t> got(64 * kDim, 0);
    for (size_t r = 0; r < 64; ++r) {
      reader.decode_lm4_row_bf16(raw.data() + r * kRowBytes, got.data() + r * kDim);
    }
    Metrics m = compare_bf16_vs_fp64(got.data(), ref.data(), 64 * kDim);
    std::string label = std::string(tags[li]) + "_64rows_decode";
    print_metrics(label.c_str(), m);
    bool layer_ok = check_gate(m, 0.99999, 1e-2, 5e-3);
    if (!layer_ok) std::printf("  FAIL: %s failed gate!\n", label.c_str());
    ok = ok && layer_ok;
  }

  // Full async io_uring / pread + LRU hit + dedup + batch_tails check if seq reference exists
  fs::path tok_p = ref_dir / "seq_tokens.i32";
  if (allow_sparse_e2e && fs::exists(tok_p)) {
    std::printf("[Test 3] Full async EngramReader pipeline (io_uring/pread, LRU hit, batch tails)...\n");
    auto toks = read_bin<int32_t>(tok_p);
    int n = static_cast<int>(toks.size());
    reader.reset_history();
    reader.push_tokens(toks.data(), n);

    // Cold read
    reader.start_read_async(n);
    const std::vector<uint16_t> l0_cold = reader.wait_and_get(0);
    const std::vector<uint16_t> l1_cold = reader.wait_and_get(1);
    uint64_t misses_after_cold = reader.lru_misses();
    uint64_t hits_after_cold = reader.lru_hits();

    // Hot read (should be 100% LRU hits!)
    reader.start_read_async(n);
    const std::vector<uint16_t> l0_hot = reader.wait_and_get(0);
    const std::vector<uint16_t> l1_hot = reader.wait_and_get(1);
    uint64_t hits_after_hot = reader.lru_hits();

    // Batch tails read for last token (should match last row of seq output bit-for-bit!)
    auto tail = reader.current_tail4();
    reader.start_read_batch_tails_async(&tail, 1);
    const std::vector<uint16_t> l0_tail = reader.wait_and_get(0);
    const std::vector<uint16_t> l1_tail = reader.wait_and_get(1);

    constexpr size_t kCols = dsv41::Config::ENGRAM_HASH_COLS;
    const size_t row_elems = kCols * kDim;
    bool tail_match =
        (l0_tail.size() == row_elems && l1_tail.size() == row_elems &&
         std::memcmp(l0_tail.data(), l0_cold.data() + (static_cast<size_t>(n - 1) * row_elems),
                     row_elems * sizeof(uint16_t)) == 0 &&
         std::memcmp(l1_tail.data(), l1_cold.data() + (static_cast<size_t>(n - 1) * row_elems),
                     row_elems * sizeof(uint16_t)) == 0);
    bool hot_match = (l0_hot == l0_cold && l1_hot == l1_cold);

    for (int li = 0; li < 2; ++li) {
      fs::path ref_seq_p = ref_dir / (std::string("seq_") + tags[li] + "_fp64.f64");
      auto ref_seq = read_bin<double>(ref_seq_p);
      const auto& got_seq = (li == 0) ? l0_cold : l1_cold;
      if (got_seq.size() != ref_seq.size()) {
        std::printf("  FAIL: seq size mismatch for %s (%zu vs %zu)\n",
                    tags[li], got_seq.size(), ref_seq.size());
        e2e_ok = false;
        continue;
      }
      Metrics m = compare_bf16_vs_fp64(got_seq.data(), ref_seq.data(), ref_seq.size());
      std::string label = std::string("seq_") + tags[li] + "_async_fp64";
      print_metrics(label.c_str(), m);
      if (!check_gate(m, 0.99999, 1e-2, 5e-3)) e2e_ok = false;
    }

    uint64_t expected_hot_hits = static_cast<uint64_t>(n) * kCols * 2;
    bool lru_ok = (hits_after_hot - hits_after_cold == expected_hot_hits) && hot_match && tail_match;
    std::printf("  LRU check: cold_misses=%llu cold_hits=%llu hot_hits_delta=%llu/%llu hot_eq=%d tail_eq=%d\n",
                static_cast<unsigned long long>(misses_after_cold),
                static_cast<unsigned long long>(hits_after_cold),
                static_cast<unsigned long long>(hits_after_hot - hits_after_cold),
                static_cast<unsigned long long>(expected_hot_hits),
                static_cast<int>(hot_match),
                static_cast<int>(tail_match));
    if (!lru_ok) e2e_ok = false;
  }

  reader.shutdown();
  return ok && e2e_ok;
}

bool verify_real_fp8_fallback(const std::string& fp8_dir, const std::string& meta_bin) {
  if (!fs::exists(fs::path(fp8_dir) / "model.safetensors.index.json")) return true;
  std::printf("[Test 4] FP8 safetensors auto-detect fallback (%s)...\n", fp8_dir.c_str());
  dsv41::EngramReader reader;
  if (!reader.init_dir(fp8_dir, meta_bin, 16)) {
    std::printf("  FAIL: FP8 init_dir failed!\n");
    return false;
  }
  if (reader.is_lm4()) {
    std::printf("  FAIL: expected is_lm4() == false for FP8 dir!\n");
    return false;
  }
  const int32_t toks[4] = {100, 200, 300, 400};
  reader.push_tokens(toks, 4);
  reader.start_read_async(4);
  const auto& l0 = reader.wait_and_get(0);
  const auto& l1 = reader.wait_and_get(1);
  uint64_t nans = 0, infs = 0;
  double norm0 = 0.0, norm1 = 0.0;
  for (uint16_t b : l0) {
    float f = bf16_to_f32(b);
    if (std::isnan(f)) nans++;
    if (std::isinf(f)) infs++;
    norm0 += static_cast<double>(f) * static_cast<double>(f);
  }
  for (uint16_t b : l1) {
    float f = bf16_to_f32(b);
    if (std::isnan(f)) nans++;
    if (std::isinf(f)) infs++;
    norm1 += static_cast<double>(f) * static_cast<double>(f);
  }
  reader.shutdown();
  bool ok = (nans == 0 && infs == 0 && norm0 > 0.0 && norm1 > 0.0 &&
             l0.size() == 4 * 24 * 256 && l1.size() == 4 * 24 * 256);
  std::printf("  FP8 fallback: L0_norm=%.6f L1_norm=%.6f nans=%llu infs=%llu ok=%d\n",
              std::sqrt(norm0), std::sqrt(norm1),
              static_cast<unsigned long long>(nans),
              static_cast<unsigned long long>(infs),
              static_cast<int>(ok));
  return ok;
}


bool verify_real_lm4_dir(const std::string& real_dir,
                         const std::string& fp8_dir,
                         const std::string& meta_bin) {
  std::printf("[Real LM4 --real-dir] Checking %s (ref FP8: %s)...\n",
              real_dir.c_str(), fp8_dir.c_str());
  const fs::path l01 = fs::path(real_dir) / "engram_ssd" / "engram_L01.lm4";
  const fs::path l14 = fs::path(real_dir) / "engram_ssd" / "engram_L14.lm4";
  if (!fs::exists(l01) || !fs::exists(l14)) {
    std::printf("  FAIL: missing %s or %s\n", l01.c_str(), l14.c_str());
    return false;
  }

  dsv41::EngramReader lm4;
  if (!lm4.init_dir(real_dir, meta_bin, 256)) {
    std::printf("  FAIL: LM4 init_dir failed!\n");
    return false;
  }
  if (!lm4.is_lm4()) {
    std::printf("  FAIL: expected is_lm4() == true for %s!\n", real_dir.c_str());
    lm4.shutdown();
    return false;
  }
  const uint64_t r0 = lm4.table_rows(0);
  const uint64_t r1 = lm4.table_rows(1);
  std::printf("  format=LM4_G32_FP16 rows=[%llu, %llu]\n",
              static_cast<unsigned long long>(r0),
              static_cast<unsigned long long>(r1));
  if (r0 != 384006168ull || r1 != 384016682ull) {
    std::printf("  FAIL: unexpected table rows (expected 384006168, 384016682)\n");
    lm4.shutdown();
    return false;
  }

  // Diverse tokens so we read hundreds of real rows across both layers
  const int32_t toks[16] = {
      1, 100, 200, 300, 400, 1234, 5678, 9999,
      12345, 23456, 34567, 45678, 54321, 65432, 77777, 88888
  };
  constexpr int kN = 16;
  lm4.push_tokens(toks, kN);
  lm4.start_read_async(kN);
  const std::vector<uint16_t> lm4_l0 = lm4.wait_and_get(0);
  const std::vector<uint16_t> lm4_l1 = lm4.wait_and_get(1);
  const uint64_t misses = lm4.lru_misses();

  // Capture stderr across shutdown() to verify uring == misses (1 io_uring read/row)
  int pipe_fds[2] = {-1, -1};
  std::string stats_line;
  std::fflush(stderr);
  int saved_stderr = ::dup(STDERR_FILENO);
  if (saved_stderr >= 0 && ::pipe(pipe_fds) == 0) {
    ::dup2(pipe_fds[1], STDERR_FILENO);
    ::close(pipe_fds[1]);
    pipe_fds[1] = -1;
    lm4.shutdown();
    std::fflush(stderr);
    ::dup2(saved_stderr, STDERR_FILENO);
    ::close(saved_stderr);
    char buf[4096];
    ssize_t nr = ::read(pipe_fds[0], buf, sizeof(buf) - 1);
    ::close(pipe_fds[0]);
    if (nr > 0) {
      buf[nr] = '\0';
      stats_line.assign(buf, static_cast<size_t>(nr));
      std::fputs(stats_line.c_str(), stderr);
    }
  } else {
    if (saved_stderr >= 0) ::close(saved_stderr);
    if (pipe_fds[0] >= 0) ::close(pipe_fds[0]);
    if (pipe_fds[1] >= 0) ::close(pipe_fds[1]);
    lm4.shutdown();
  }

  uint64_t uring_ops = 0;
  uint64_t parsed_misses = 0;
  bool parsed_uring = false;
  if (auto p = stats_line.find("uring="); p != std::string::npos) {
    uring_ops = std::strtoull(stats_line.c_str() + p + 6, nullptr, 10);
    parsed_uring = true;
  }
  if (auto p = stats_line.find("misses="); p != std::string::npos) {
    parsed_misses = std::strtoull(stats_line.c_str() + p + 7, nullptr, 10);
  }
  bool uring_ok = parsed_uring && (uring_ops == misses) && (parsed_misses == misses) && (misses > 0);
  std::printf("  io_uring check: uring_ops=%llu misses=%llu (expected 1 read/row) ok=%d\n",
              static_cast<unsigned long long>(uring_ops),
              static_cast<unsigned long long>(misses),
              static_cast<int>(uring_ok));

  const size_t expected_elems = static_cast<size_t>(kN) * 24 * 256;
  bool shape_ok = (lm4_l0.size() == expected_elems && lm4_l1.size() == expected_elems);
  uint64_t nans = 0, infs = 0;
  auto scan_finite = [&](const std::vector<uint16_t>& v) {
    for (uint16_t b : v) {
      float f = bf16_to_f32(b);
      if (std::isnan(f)) nans++;
      if (std::isinf(f)) infs++;
    }
  };
  scan_finite(lm4_l0);
  scan_finite(lm4_l1);
  bool finite_ok = (nans == 0 && infs == 0);

  bool fp8_ok = true;
  if (!fp8_dir.empty() && fs::exists(fs::path(fp8_dir) / "model.safetensors.index.json")) {
    dsv41::EngramReader fp8;
    if (!fp8.init_dir(fp8_dir, meta_bin, 16) || fp8.is_lm4()) {
      std::printf("  FAIL: FP8 reference init_dir failed!\n");
      return false;
    }
    fp8.push_tokens(toks, kN);
    fp8.start_read_async(kN);
    const std::vector<uint16_t> fp8_l0 = fp8.wait_and_get(0);
    const std::vector<uint16_t> fp8_l1 = fp8.wait_and_get(1);
    fp8.shutdown();

    auto cmp_layer = [&](const char* label, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
      if (got.size() != ref.size()) return false;
      double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0;
      double max_abs = 0.0;
      for (size_t i = 0; i < got.size(); ++i) {
        double g = static_cast<double>(bf16_to_f32(got[i]));
        double r = static_cast<double>(bf16_to_f32(ref[i]));
        dot += g * r;
        ng += g * g;
        nr += r * r;
        double d = g - r;
        err2 += d * d;
        max_abs = std::max(max_abs, std::fabs(d));
      }
      double cos_v = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
      double sqnr_db = (err2 > 0.0 && nr > 0.0) ? (10.0 * std::log10(nr / err2)) : 999.0;
      double rel_l2 = (nr > 0.0) ? std::sqrt(err2 / nr) : 0.0;
      bool ok = (cos_v > 0.99 && sqnr_db > 19.0 && nr > 0.0);
      std::printf("  %-12s cos=%.6f  sqnr=%.2f dB  rel_l2=%.4f  max_abs=%.4e  ok=%d\n",
                  label, cos_v, sqnr_db, rel_l2, max_abs, static_cast<int>(ok));
      return ok;
    };
    fp8_ok = cmp_layer("L01 vs FP8", lm4_l0, fp8_l0) && cmp_layer("L14 vs FP8", lm4_l1, fp8_l1);
  } else {
    std::printf("  NOTE: FP8 dir unavailable, skipped SQNR check.\n");
  }

  return uring_ok && shape_ok && finite_ok && fp8_ok;
}

}  // namespace

int main(int argc, char** argv) {
  const char* env_m = std::getenv("DSV41_MODEL_DIR");
  if (!env_m || !*env_m) env_m = std::getenv("HTR_MODEL_DIR");
  std::string model_dir = (env_m && *env_m) ? env_m : "models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW";
  std::string meta_bin = "build/engram_meta.bin";
  std::string ref_dir;
  std::string real_dir;
  const char* env_fp8 = std::getenv("DSV41_FP8_DIR");
  std::string fp8_dir = (env_fp8 && *env_fp8) ? env_fp8 : "models/DeepSeek-V4.1-Flash-1214";
  bool check_real_only = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--meta" && i + 1 < argc) meta_bin = argv[++i];
    else if (a == "--ref-dir" && i + 1 < argc) ref_dir = argv[++i];
    else if (a == "--real-dir" && i + 1 < argc) real_dir = argv[++i];
    else if (a == "--fp8-dir" && i + 1 < argc) fp8_dir = argv[++i];
    else if (a == "--real-only") check_real_only = true;
    else {
      std::fprintf(stderr, "Usage: %s [--model-dir D] [--meta F] [--ref-dir D] [--real-dir D] [--fp8-dir D] [--real-only]\n",
                   argv[0]);
      return 2;
    }
  }

  bool all_ok = true;
  if (!ref_dir.empty()) {
    all_ok = verify_ref_dir(ref_dir, meta_bin, true) && all_ok;
  }

  if (!real_dir.empty()) {
    bool ok = verify_real_lm4_dir(real_dir, fp8_dir, meta_bin);
    std::printf("%s\n", ok ? "ALL TESTS PASSED" : "TESTS FAILED");
    return ok ? 0 : 1;
  }

  if (!check_real_only && !fp8_dir.empty()) {
    all_ok = verify_real_fp8_fallback(fp8_dir, meta_bin) && all_ok;
  }

  // Probe real LM4 files if present in model_dir/engram_ssd/
  fs::path real_l01 = fs::path(model_dir) / "engram_ssd" / "engram_L01.lm4";
  fs::path real_l14 = fs::path(model_dir) / "engram_ssd" / "engram_L14.lm4";
  if (fs::exists(real_l01) && fs::exists(real_l14)) {
    std::printf("[Real LM4] Opening real %s ...\n", model_dir.c_str());
    dsv41::EngramReader reader;
    if (!reader.init_dir(model_dir, meta_bin, 256) || !reader.is_lm4()) {
      std::printf("  FAIL: could not initialize real LM4 EngramReader!\n");
      return 1;
    }
    const int32_t toks[4] = {100, 200, 300, 400};
    reader.push_tokens(toks, 4);
    reader.start_read_async(4);
    const auto& l0 = reader.wait_and_get(0);
    const auto& l1 = reader.wait_and_get(1);
    uint64_t nans = 0, infs = 0;
    for (uint16_t b : l0) {
      float f = bf16_to_f32(b);
      if (std::isnan(f)) nans++;
      if (std::isinf(f)) infs++;
    }
    for (uint16_t b : l1) {
      float f = bf16_to_f32(b);
      if (std::isnan(f)) nans++;
      if (std::isinf(f)) infs++;
    }
    std::printf("  Real LM4 read: L0=%zu L1=%zu nans=%llu infs=%llu\n",
                l0.size(), l1.size(),
                static_cast<unsigned long long>(nans),
                static_cast<unsigned long long>(infs));
    all_ok = all_ok && (nans == 0 && infs == 0 && l0.size() == 4 * 24 * 256 && l1.size() == 4 * 24 * 256);
    reader.shutdown();
  } else {
    std::printf("[Real LM4] NOTE: %s / %s not present yet (still downloading?).\n",
                real_l01.c_str(), real_l14.c_str());
    if (check_real_only) return 3;
  }

  std::printf("%s\n", all_ok ? "ALL TESTS PASSED" : "TESTS FAILED");
  return all_ok ? 0 : 1;
}
