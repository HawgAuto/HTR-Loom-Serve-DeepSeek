// Fast multi-threaded FP8 (F8_E4M3 + F8_E8M0) -> LM4_G32_FP16 converter
// for DeepSeek-V4.1-Flash Engram embedding tables.
//
// Wire format (LM4_G32_FP16, dim=256, 8 groups of 32, 144 bytes/row):
//   bytes [0..127]:   packed signed 4-bit nibbles (offset-binary +8),
//                     byte[k] = ((q_{2k+1} + 8) << 4) | (q_{2k} + 8), q in [-7, +7]
//   bytes [128..143]: 8 little-endian IEEE 754 binary16 group scales
//
// Exact verified quantization formula (0/128,000,000+ byte diffs vs HF targets):
//   x[g*32 + i] = e4m3fn_to_f32(w[g*32 + i]) * ldexpf(1.0f, int(e8m0[g]) - 127)
//   max_abs     = max_i |x[g*32 + i]|
//   scale_f16   = f32_to_f16_rne(max_abs / 7.0f)
//   scale_f32   = f16_to_f32(scale_f16)
//   q[i]        = clamp(nearbyintf(x[g*32 + i] / scale_f32), -7, +7)  (FE_TONEAREST)
//   (when max_abs == 0 or scale_f32 == 0 or non-finite, scale_f16 = 0 and q = 0 -> 0x88)

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(__F16C__)
#include <immintrin.h>
#endif

namespace {

constexpr uint64_t kDim = 256;
constexpr uint64_t kGroups = 8;
constexpr uint64_t kGroupSize = 32;
constexpr uint64_t kLm4RowBytes = 144;
constexpr uint64_t kDefaultChunkRows = 65536;  // ~16 MiB W + 0.5 MiB S -> ~9.4 MiB out

// IEEE-754 binary32 -> binary16 (round-to-nearest-even)
inline uint16_t f32_to_f16_rne(float f) {
#if defined(__F16C__)
  return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  uint32_t exp = (u >> 23) & 0xFFu;
  uint32_t man = u & 0x7FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x0200u : 0u));
  }
  int32_t e = static_cast<int32_t>(exp) - 127 + 15;
  if (e >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    man |= 0x800000u;
    uint32_t shift = static_cast<uint32_t>(14 - e);
    uint32_t half = man >> shift;
    uint32_t rem = man & ((1u << shift) - 1u);
    uint32_t mid = 1u << (shift - 1u);
    if (rem > mid || (rem == mid && (half & 1u))) half++;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t hman = man >> 13;
  uint32_t rem = man & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (hman & 1u))) {
    hman++;
    if (hman == 0x400u) {
      hman = 0;
      e++;
      if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | hman);
#endif
}

// IEEE-754 binary16 -> binary32
inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
  return _cvtsh_ss(h);
#else
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t man = h & 0x3FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (man == 0) {
      out = sign;
    } else {
      exp = 1;
      while ((man & 0x400u) == 0) { man <<= 1; exp--; }
      man &= 0x3FFu;
      out = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (man << 13);
  } else {
    out = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, 4);
  return f;
#endif
}

bool pread_all(int fd, uint8_t* buf, size_t nbytes, uint64_t offset) {
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(fd, buf + done, nbytes - done, static_cast<off_t>(offset + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      std::fprintf(stderr, "pread failed at off=%llu: %s\n",
                   static_cast<unsigned long long>(offset + done), std::strerror(errno));
      return false;
    }
    if (r == 0) {
      std::fprintf(stderr, "pread unexpected EOF at off=%llu (need %zu more)\n",
                   static_cast<unsigned long long>(offset + done), nbytes - done);
      return false;
    }
    done += static_cast<size_t>(r);
  }
  return true;
}

bool pwrite_all(int fd, const uint8_t* buf, size_t nbytes, uint64_t offset) {
  size_t done = 0;
  while (done < nbytes) {
    ssize_t w = ::pwrite(fd, buf + done, nbytes - done, static_cast<off_t>(offset + done));
    if (w < 0) {
      if (errno == EINTR) continue;
      std::fprintf(stderr, "pwrite failed at off=%llu: %s\n",
                   static_cast<unsigned long long>(offset + done), std::strerror(errno));
      return false;
    }
    done += static_cast<size_t>(w);
  }
  return true;
}

// Minimal safetensors JSON lookup for tensor dtype, shape, data_offsets.
struct TensorMeta {
  uint64_t abs_offset = 0;
  uint64_t nbytes = 0;
  uint64_t rows = 0;
  uint64_t cols = 0;
  std::string dtype;
};

struct JsonCursor {
  const char* p;
  const char* end;
  void skip_ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
  }
  bool consume(char c) {
    skip_ws();
    if (p < end && *p == c) { ++p; return true; }
    return false;
  }
  bool expect(char c) { return consume(c); }
  bool parse_string(std::string& out) {
    if (!expect('"')) return false;
    out.clear();
    while (p < end && *p != '"') {
      if (*p == '\\') {
        ++p;
        if (p >= end) return false;
      }
      out.push_back(*p++);
    }
    return expect('"');
  }
  bool parse_u64(uint64_t& out) {
    skip_ws();
    if (p >= end || *p < '0' || *p > '9') return false;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
      v = v * 10 + static_cast<uint64_t>(*p - '0');
      ++p;
    }
    out = v;
    return true;
  }
  bool skip_value() {
    skip_ws();
    if (p >= end) return false;
    if (*p == '"') { std::string s; return parse_string(s); }
    if (*p == '{') {
      ++p;
      if (consume('}')) return true;
      for (;;) {
        std::string k;
        if (!parse_string(k) || !expect(':') || !skip_value()) return false;
        if (consume(',')) continue;
        return expect('}');
      }
    }
    if (*p == '[') {
      ++p;
      if (consume(']')) return true;
      for (;;) {
        if (!skip_value()) return false;
        if (consume(',')) continue;
        return expect(']');
      }
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
    return true;
  }
};

bool parse_safetensors_pair(int fd, const std::string& w_key, const std::string& s_key,
                            TensorMeta& out_w, TensorMeta& out_s, uint64_t& out_hlen) {
  uint8_t hlen_buf[8];
  if (!pread_all(fd, hlen_buf, 8, 0)) return false;
  uint64_t hlen = 0;
  std::memcpy(&hlen, hlen_buf, 8);
  if (hlen == 0 || hlen > (64ull << 20)) {
    std::fprintf(stderr, "Invalid safetensors header length: %llu\n",
                 static_cast<unsigned long long>(hlen));
    return false;
  }
  out_hlen = hlen;
  std::vector<char> hdr(hlen);
  if (!pread_all(fd, reinterpret_cast<uint8_t*>(hdr.data()), hlen, 8)) return false;
  const uint64_t data_base = 8 + hlen;

  bool got_w = false, got_s = false;
  JsonCursor c{hdr.data(), hdr.data() + hdr.size()};
  if (!c.expect('{')) return false;
  if (c.consume('}')) return false;
  for (;;) {
    std::string key;
    if (!c.parse_string(key) || !c.expect(':')) return false;
    if (key == w_key || key == s_key) {
      TensorMeta tm;
      if (!c.expect('{')) return false;
      uint64_t o0 = 0, o1 = 0;
      bool got_off = false;
      if (!c.consume('}')) {
        for (;;) {
          std::string fk;
          if (!c.parse_string(fk) || !c.expect(':')) return false;
          if (fk == "dtype") {
            if (!c.parse_string(tm.dtype)) return false;
          } else if (fk == "shape") {
            if (!c.expect('[')) return false;
            std::vector<uint64_t> sh;
            if (!c.consume(']')) {
              for (;;) {
                uint64_t d = 0;
                if (!c.parse_u64(d)) return false;
                sh.push_back(d);
                if (c.consume(',')) continue;
                if (!c.expect(']')) return false;
                break;
              }
            }
            if (sh.size() != 2) return false;
            tm.rows = sh[0];
            tm.cols = sh[1];
          } else if (fk == "data_offsets") {
            if (!c.expect('[') || !c.parse_u64(o0) || !c.expect(',') ||
                !c.parse_u64(o1) || !c.expect(']')) return false;
            got_off = true;
          } else {
            if (!c.skip_value()) return false;
          }
          if (c.consume(',')) continue;
          if (!c.expect('}')) return false;
          break;
        }
      }
      if (!got_off || o1 < o0) return false;
      tm.abs_offset = data_base + o0;
      tm.nbytes = o1 - o0;
      if (key == w_key) { out_w = tm; got_w = true; }
      else { out_s = tm; got_s = true; }
    } else {
      if (!c.skip_value()) return false;
    }
    if (c.consume(',')) continue;
    if (!c.expect('}')) return false;
    break;
  }
  return got_w && got_s;
}

struct Luts {
  float e4m3[256];
  float e8m0[256];
  Luts() {
    for (int b = 0; b < 256; ++b) {
      float s = (b & 0x80) ? -1.0f : 1.0f;
      int exp = (b >> 3) & 0xF;
      int man = b & 0x7;
      if (exp == 0xF && man == 0x7) {
        e4m3[b] = 0.0f;  // E4M3FN NaN -> 0
      } else if (exp == 0) {
        e4m3[b] = s * (static_cast<float>(man) * 0.125f) * std::ldexp(1.0f, -6);
      } else {
        e4m3[b] = s * (1.0f + static_cast<float>(man) * 0.125f) * std::ldexp(1.0f, exp - 7);
      }
    }
    for (int b = 0; b < 256; ++b) {
      e8m0[b] = (b == 255) ? 0.0f : std::ldexp(1.0f, b - 127);
    }
  }
};

inline void convert_row(const uint8_t* w, const uint8_t* s, uint8_t* out, const Luts& luts) {
  float buf[kGroupSize];
  for (uint64_t g = 0; g < kGroups; ++g) {
    const float e8 = luts.e8m0[s[g]];
    const uint8_t* wg = w + g * kGroupSize;
    uint8_t* og = out + g * (kGroupSize / 2);
    float ma = 0.0f;
    for (uint64_t i = 0; i < kGroupSize; ++i) {
      float v = luts.e4m3[wg[i]] * e8;
      buf[i] = v;
      float av = std::fabs(v);
      if (av > ma) ma = av;
    }
    uint16_t sc16 = 0;
    if (ma > 0.0f && std::isfinite(ma)) {
      sc16 = f32_to_f16_rne(ma / 7.0f);
    }
    float sc32 = f16_to_f32(sc16);
    out[128 + g * 2] = static_cast<uint8_t>(sc16 & 0xFFu);
    out[128 + g * 2 + 1] = static_cast<uint8_t>((sc16 >> 8) & 0xFFu);
    if (ma > 0.0f && sc32 > 0.0f && std::isfinite(sc32)) {
      for (uint64_t i = 0; i < kGroupSize / 2; ++i) {
        float r0 = std::nearbyintf(buf[2 * i] / sc32);
        float r1 = std::nearbyintf(buf[2 * i + 1] / sc32);
        int q0 = std::clamp(static_cast<int>(r0), -7, 7);
        int q1 = std::clamp(static_cast<int>(r1), -7, 7);
        og[i] = static_cast<uint8_t>(((q1 + 8) << 4) | (q0 + 8));
      }
    } else {
      std::memset(og, 0x88, kGroupSize / 2);
    }
  }
}

void print_usage(const char* prog) {
  std::fprintf(stderr,
      "Usage: %s --input <safetensors> --layer <1|14> --output <lm4_path>\n"
      "          [--threads N] [--chunk-rows N] [--start-row R] [--rows N] [--no-fallocate]\n",
      prog);
}

}  // namespace

int main(int argc, char** argv) {
  std::string input_path, output_path;
  int layer_id = -1;
  int threads = 18;
  uint64_t chunk_rows = kDefaultChunkRows;
  uint64_t start_row = 0;
  uint64_t limit_rows = 0;
  bool do_fallocate = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--input" && i + 1 < argc) input_path = argv[++i];
    else if (a == "--output" && i + 1 < argc) output_path = argv[++i];
    else if (a == "--layer" && i + 1 < argc) layer_id = std::atoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
    else if (a == "--chunk-rows" && i + 1 < argc) chunk_rows = std::max<uint64_t>(1, std::strtoull(argv[++i], nullptr, 10));
    else if (a == "--start-row" && i + 1 < argc) start_row = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--rows" && i + 1 < argc) limit_rows = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--no-fallocate") do_fallocate = false;
    else { print_usage(argv[0]); return 2; }
  }

  if (input_path.empty() || output_path.empty() || layer_id < 0) {
    print_usage(argv[0]);
    return 2;
  }

  if (std::fesetround(FE_TONEAREST) != 0) {
    std::fprintf(stderr, "Failed to set FE_TONEAREST rounding mode\n");
    return 1;
  }

  int fd_in = ::open(input_path.c_str(), O_RDONLY);
  if (fd_in < 0) {
    std::fprintf(stderr, "Failed to open input %s: %s\n", input_path.c_str(), std::strerror(errno));
    return 1;
  }

  char w_key[128], s_key[128];
  std::snprintf(w_key, sizeof(w_key), "layers.%d.engram.embed.weight", layer_id);
  std::snprintf(s_key, sizeof(s_key), "layers.%d.engram.embed.scale", layer_id);

  TensorMeta tw, ts;
  uint64_t hlen = 0;
  if (!parse_safetensors_pair(fd_in, w_key, s_key, tw, ts, hlen)) {
    std::fprintf(stderr, "Failed to find %s / %s in %s\n", w_key, s_key, input_path.c_str());
    ::close(fd_in);
    return 1;
  }

  if (tw.dtype != "F8_E4M3" || ts.dtype != "F8_E8M0" ||
      tw.cols != kDim || ts.cols != kGroups || tw.rows != ts.rows ||
      tw.nbytes != tw.rows * kDim || ts.nbytes != ts.rows * kGroups) {
    std::fprintf(stderr, "Unexpected tensor metadata:\n  W: dtype=%s [%llu,%llu] bytes=%llu\n  S: dtype=%s [%llu,%llu] bytes=%llu\n",
                 tw.dtype.c_str(), static_cast<unsigned long long>(tw.rows), static_cast<unsigned long long>(tw.cols),
                 static_cast<unsigned long long>(tw.nbytes),
                 ts.dtype.c_str(), static_cast<unsigned long long>(ts.rows), static_cast<unsigned long long>(ts.cols),
                 static_cast<unsigned long long>(ts.nbytes));
    ::close(fd_in);
    return 1;
  }

  if (start_row >= tw.rows) {
    std::fprintf(stderr, "start-row %llu >= total rows %llu\n",
                 static_cast<unsigned long long>(start_row), static_cast<unsigned long long>(tw.rows));
    ::close(fd_in);
    return 1;
  }
  const uint64_t total_rows = (limit_rows > 0) ? std::min(limit_rows, tw.rows - start_row) : (tw.rows - start_row);
  const uint64_t out_bytes = total_rows * kLm4RowBytes;

  std::printf("[convert] layer=%d hlen=%llu rows=%llu (start=%llu) -> %s (%llu bytes)\n",
              layer_id, static_cast<unsigned long long>(hlen),
              static_cast<unsigned long long>(total_rows),
              static_cast<unsigned long long>(start_row),
              output_path.c_str(),
              static_cast<unsigned long long>(out_bytes));
  std::printf("[convert] W_off=%llu S_off=%llu threads=%d chunk_rows=%llu f16c=%s\n",
              static_cast<unsigned long long>(tw.abs_offset),
              static_cast<unsigned long long>(ts.abs_offset),
              threads, static_cast<unsigned long long>(chunk_rows),
#if defined(__F16C__)
              "yes"
#else
              "no"
#endif
  );
  std::fflush(stdout);

  int fd_out = ::open(output_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);
  if (fd_out < 0) {
    std::fprintf(stderr, "Failed to open output %s: %s\n", output_path.c_str(), std::strerror(errno));
    ::close(fd_in);
    return 1;
  }

  if (do_fallocate && out_bytes > 0) {
    int rc = ::posix_fallocate(fd_out, 0, static_cast<off_t>(out_bytes));
    if (rc != 0) {
      std::fprintf(stderr, "[convert] posix_fallocate warning: %s\n", std::strerror(rc));
    }
  }

  // Self-test f16 conversion on known values
  if (f32_to_f16_rne(0.0f) != 0x0000u ||
      f32_to_f16_rne(1.0f) != 0x3C00u ||
      f32_to_f16_rne(2.75f / 7.0f) != 0x3649u ||
      f16_to_f32(0x3649u) != 0.392822265625f) {
    std::fprintf(stderr, "Internal F16 conversion self-test FAILED!\n");
    ::close(fd_out);
    ::close(fd_in);
    return 1;
  }

  const Luts luts;
  const uint64_t num_chunks = (total_rows + chunk_rows - 1) / chunk_rows;
  std::atomic<uint64_t> next_chunk{0};
  std::atomic<uint64_t> rows_done{0};
  std::atomic<bool> failed{false};
  std::atomic<uint64_t> next_report_pct{5};

  const auto t0 = std::chrono::steady_clock::now();

  auto worker = [&](int tid) {
    (void)tid;
    if (std::fesetround(FE_TONEAREST) != 0) {
      failed.store(true);
      return;
    }
    std::vector<uint8_t> wbuf(chunk_rows * kDim);
    std::vector<uint8_t> sbuf(chunk_rows * kGroups);
    std::vector<uint8_t> obuf(chunk_rows * kLm4RowBytes);

    while (!failed.load(std::memory_order_relaxed)) {
      uint64_t cid = next_chunk.fetch_add(1, std::memory_order_relaxed);
      if (cid >= num_chunks) break;

      const uint64_t rel_r0 = cid * chunk_rows;
      const uint64_t n = std::min(chunk_rows, total_rows - rel_r0);
      const uint64_t abs_r0 = start_row + rel_r0;
      const uint64_t w_off = tw.abs_offset + abs_r0 * kDim;
      const uint64_t s_off = ts.abs_offset + abs_r0 * kGroups;
      const size_t w_len = static_cast<size_t>(n * kDim);
      const size_t s_len = static_cast<size_t>(n * kGroups);
      const size_t o_len = static_cast<size_t>(n * kLm4RowBytes);

      if (!pread_all(fd_in, wbuf.data(), w_len, w_off) ||
          !pread_all(fd_in, sbuf.data(), s_len, s_off)) {
        failed.store(true);
        break;
      }

      // Hint kernel we won't re-read these source pages
      ::posix_fadvise(fd_in, static_cast<off_t>(w_off), static_cast<off_t>(w_len), POSIX_FADV_DONTNEED);
      ::posix_fadvise(fd_in, static_cast<off_t>(s_off), static_cast<off_t>(s_len), POSIX_FADV_DONTNEED);

      for (uint64_t i = 0; i < n; ++i) {
        convert_row(wbuf.data() + i * kDim,
                    sbuf.data() + i * kGroups,
                    obuf.data() + i * kLm4RowBytes,
                    luts);
      }

      if (!pwrite_all(fd_out, obuf.data(), o_len, rel_r0 * kLm4RowBytes)) {
        failed.store(true);
        break;
      }

      uint64_t done = rows_done.fetch_add(n, std::memory_order_relaxed) + n;
      uint64_t pct = (done * 100) / total_rows;
      uint64_t target = next_report_pct.load(std::memory_order_relaxed);
      if (pct >= target && next_report_pct.compare_exchange_strong(target, target + 5)) {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double read_gb = (static_cast<double>(done) * (kDim + kGroups)) / 1e9;
        double write_gb = (static_cast<double>(done) * kLm4RowBytes) / 1e9;
        double eta = (done > 0) ? (dt * static_cast<double>(total_rows - done) / static_cast<double>(done)) : 0.0;
        std::printf("[convert] %3llu%%  %llu/%llu rows  %.1fs  read=%.2f GB/s  write=%.2f GB/s  ETA=%.1fs\n",
                    static_cast<unsigned long long>(pct),
                    static_cast<unsigned long long>(done),
                    static_cast<unsigned long long>(total_rows),
                    dt, read_gb / std::max(dt, 1e-6), write_gb / std::max(dt, 1e-6), eta);
        std::fflush(stdout);
      }
    }
  };

  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(threads));
  for (int t = 0; t < threads; ++t) pool.emplace_back(worker, t);
  for (auto& th : pool) th.join();

  if (failed.load()) {
    std::fprintf(stderr, "[convert] FAILED during conversion!\n");
    ::close(fd_out);
    ::close(fd_in);
    return 1;
  }

  if (::fdatasync(fd_out) != 0) {
    std::fprintf(stderr, "[convert] fdatasync failed: %s\n", std::strerror(errno));
    ::close(fd_out);
    ::close(fd_in);
    return 1;
  }

  struct stat st {};
  if (::fstat(fd_out, &st) != 0 || static_cast<uint64_t>(st.st_size) != out_bytes) {
    std::fprintf(stderr, "[convert] Output size mismatch: got=%lld expected=%llu\n",
                 static_cast<long long>(st.st_size), static_cast<unsigned long long>(out_bytes));
    ::close(fd_out);
    ::close(fd_in);
    return 1;
  }

  ::close(fd_out);
  ::close(fd_in);

  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double total_io_gb = (static_cast<double>(total_rows) * (kDim + kGroups + kLm4RowBytes)) / 1e9;
  std::printf("[convert] DONE layer=%d rows=%llu bytes=%llu time=%.2fs avg_io=%.2f GB/s\n",
              layer_id, static_cast<unsigned long long>(total_rows),
              static_cast<unsigned long long>(out_bytes),
              dt, total_io_gb / std::max(dt, 1e-6));
  return 0;
}
