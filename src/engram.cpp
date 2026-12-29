#include "engram.hpp"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifndef RWF_NOWAIT
#define RWF_NOWAIT 0x00000008
#endif
#ifndef RWF_DONTCACHE
#define RWF_DONTCACHE 0x00000080
#endif
#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif
#ifndef IORING_SETUP_DEFER_TASKRUN
#define IORING_SETUP_DEFER_TASKRUN (1U << 13)
#endif

namespace dsv41 {

namespace fs = std::filesystem;

namespace {

inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

inline float fp16_bits_to_f32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t man = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((man & 0x0400u) == 0) {
        man <<= 1;
        --exp;
      }
      man &= 0x03FFu;
      bits = sign | ((exp + (127u - 15u)) << 23) | (man << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (man << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (man << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

void pread_all(int fd, void* dst, size_t n, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) throw std::runtime_error("Engram pread failed");
    done += static_cast<size_t>(r);
  }
}

// Minimal self-contained JSON cursor for engram_meta.json and safetensors headers.
struct JsonCursor {
  const char* p;
  const char* end;

  void skip_ws() {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
  }
  bool consume(char c) {
    skip_ws();
    if (p < end && *p == c) {
      ++p;
      return true;
    }
    return false;
  }
  void expect(char c) {
    if (!consume(c)) throw std::runtime_error(std::string("Engram JSON expected '") + c + "'");
  }
  std::string parse_string() {
    skip_ws();
    expect('"');
    std::string out;
    while (p < end && *p != '"') {
      if (*p == '\\') {
        ++p;
        if (p >= end) throw std::runtime_error("Engram JSON unterminated escape");
        char c = *p++;
        switch (c) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(c); break;
        }
      } else {
        out.push_back(*p++);
      }
    }
    expect('"');
    return out;
  }
  uint64_t parse_uint64() {
    skip_ws();
    if (p >= end || *p < '0' || *p > '9') {
      throw std::runtime_error("Engram JSON expected unsigned integer");
    }
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
      v = v * 10 + static_cast<uint64_t>(*p - '0');
      ++p;
    }
    return v;
  }
  void skip_value() {
    skip_ws();
    if (p >= end) throw std::runtime_error("Engram JSON unexpected EOF");
    if (*p == '"') {
      (void)parse_string();
    } else if (*p == '{') {
      ++p;
      if (consume('}')) return;
      while (true) {
        (void)parse_string();
        expect(':');
        skip_value();
        if (consume(',')) continue;
        expect('}');
        return;
      }
    } else if (*p == '[') {
      ++p;
      if (consume(']')) return;
      while (true) {
        skip_value();
        if (consume(',')) continue;
        expect(']');
        return;
      }
    } else if (end - p >= 4 && std::strncmp(p, "true", 4) == 0) {
      p += 4;
    } else if (end - p >= 5 && std::strncmp(p, "false", 5) == 0) {
      p += 5;
    } else if (end - p >= 4 && std::strncmp(p, "null", 4) == 0) {
      p += 4;
    } else {
      if (*p == '-') ++p;
      while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' ||
                         *p == '+' || *p == '-')) {
        ++p;
      }
    }
  }
};

struct Lm4TableMeta {
  std::string file;
  uint64_t rows = 0;
  uint64_t dim = 0;
  uint64_t row_bytes = 0;
  bool present = false;
};

struct Lm4Meta {
  std::string format;
  uint64_t row_bytes = 0;
  Lm4TableMeta tables[2];
};

bool read_file_text(const fs::path& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return !out.empty();
}

bool parse_lm4_meta_json(const std::string& json, Lm4Meta& meta) {
  try {
    JsonCursor c{json.data(), json.data() + json.size()};
    c.expect('{');
    if (c.consume('}')) return false;
    while (true) {
      std::string key = c.parse_string();
      c.expect(':');
      if (key == "format") {
        meta.format = c.parse_string();
      } else if (key == "row_bytes") {
        meta.row_bytes = c.parse_uint64();
      } else if (key == "tables") {
        c.expect('{');
        if (!c.consume('}')) {
          while (true) {
            std::string tk = c.parse_string();
            c.expect(':');
            int ti = -1;
            if (tk == std::to_string(Config::ENGRAM_LAYER_IDS[0])) ti = 0;
            else if (tk == std::to_string(Config::ENGRAM_LAYER_IDS[1])) ti = 1;
            if (ti < 0) {
              c.skip_value();
            } else {
              Lm4TableMeta tm;
              c.expect('{');
              if (!c.consume('}')) {
                while (true) {
                  std::string fk = c.parse_string();
                  c.expect(':');
                  if (fk == "file") tm.file = c.parse_string();
                  else if (fk == "rows") tm.rows = c.parse_uint64();
                  else if (fk == "dim") tm.dim = c.parse_uint64();
                  else if (fk == "row_bytes") tm.row_bytes = c.parse_uint64();
                  else c.skip_value();
                  if (c.consume(',')) continue;
                  c.expect('}');
                  break;
                }
              }
              tm.present = true;
              meta.tables[ti] = std::move(tm);
            }
            if (c.consume(',')) continue;
            c.expect('}');
            break;
          }
        }
      } else {
        c.skip_value();
      }
      if (c.consume(',')) continue;
      c.expect('}');
      break;
    }
    return true;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[Engram] failed to parse engram_meta.json: %s\n", ex.what());
    return false;
  }
}

bool parse_safetensors_offset(int fd, const std::string& key, uint64_t& abs_off, uint64_t& nbytes) {
  uint64_t hdr_len = 0;
  try {
    pread_all(fd, &hdr_len, 8, 0);
  } catch (...) {
    return false;
  }
  if (hdr_len == 0 || hdr_len > (256ULL << 20)) return false;
  std::string hdr(static_cast<size_t>(hdr_len), '\0');
  try {
    pread_all(fd, hdr.data(), static_cast<size_t>(hdr_len), 8);
  } catch (...) {
    return false;
  }
  const uint64_t data_base = 8 + hdr_len;
  try {
    JsonCursor c{hdr.data(), hdr.data() + hdr.size()};
    c.expect('{');
    if (c.consume('}')) return false;
    while (true) {
      std::string k = c.parse_string();
      c.expect(':');
      if (k == key) {
        uint64_t b0 = 0, b1 = 0;
        bool got_offsets = false;
        c.expect('{');
        if (!c.consume('}')) {
          while (true) {
            std::string fk = c.parse_string();
            c.expect(':');
            if (fk == "data_offsets") {
              c.expect('[');
              b0 = c.parse_uint64();
              c.expect(',');
              b1 = c.parse_uint64();
              c.expect(']');
              got_offsets = true;
            } else {
              c.skip_value();
            }
            if (c.consume(',')) continue;
            c.expect('}');
            break;
          }
        }
        if (!got_offsets || b1 < b0) return false;
        abs_off = data_base + b0;
        nbytes = b1 - b0;
        return true;
      } else {
        c.skip_value();
      }
      if (c.consume(',')) continue;
      c.expect('}');
      break;
    }
  } catch (...) {
    return false;
  }
  return false;
}

bool parse_index_weight_map(const std::string& json,
                            std::unordered_map<std::string, std::string>& out_map) {
  try {
    JsonCursor c{json.data(), json.data() + json.size()};
    c.expect('{');
    if (c.consume('}')) return false;
    while (true) {
      std::string key = c.parse_string();
      c.expect(':');
      if (key == "weight_map") {
        c.expect('{');
        if (!c.consume('}')) {
          while (true) {
            std::string tk = c.parse_string();
            c.expect(':');
            std::string sv = c.parse_string();
            if (out_map.find(tk) != out_map.end()) {
              out_map[tk] = std::move(sv);
            }
            if (c.consume(',')) continue;
            c.expect('}');
            break;
          }
        }
        return true;
      } else {
        c.skip_value();
      }
      if (c.consume(',')) continue;
      c.expect('}');
      break;
    }
  } catch (...) {
    return false;
  }
  return false;
}

}  // namespace

EngramReader::~EngramReader() { shutdown(); }

void EngramReader::init_luts() {
  for (int b = 0; b < 256; ++b) {
    int sign = (b & 0x80) ? -1 : 1;
    int exp = (b >> 3) & 15;
    int man = b & 7;
    e4m3_lut_[b] = (exp == 0)
        ? sign * std::ldexp(static_cast<float>(man), -9)
        : sign * std::ldexp(1.0f + man * 0.125f, exp - 7);
    uint32_t u = static_cast<uint32_t>(b) << 23;
    float sf = 0.0f;
    std::memcpy(&sf, &u, 4);
    e8m0_lut_[b] = sf;
  }
  for (int q = 0; q < 16; ++q) {
    lm4_lut_[q] = static_cast<float>(q - 8);
  }
  f16_lut_.resize(65536);
  for (uint32_t h = 0; h < 65536; ++h) {
    f16_lut_[h] = fp16_bits_to_f32(static_cast<uint16_t>(h));
  }
}

void EngramReader::decode_lm4_row_bf16(const uint8_t* raw, uint16_t* dst) const {
  const uint8_t* packed = raw;       // [0..127]: 256 biased INT4 nibbles (lo=even, hi=odd)
  const uint8_t* sc_raw = raw + 128; // [128..143]: 8 little-endian IEEE FP16 group scales
  for (int g = 0; g < kLm4Groups; ++g) {
    uint16_t sh = 0;
    std::memcpy(&sh, sc_raw + static_cast<size_t>(g) * 2, 2);
    const float sc = f16_lut_[sh];
    const uint8_t* pb = packed + static_cast<size_t>(g) * 16;
    uint16_t* db = dst + static_cast<size_t>(g) * 32;
    for (int j = 0; j < 16; ++j) {
      const uint8_t b = pb[j];
      db[j * 2 + 0] = f32_to_bf16(lm4_lut_[b & 0x0Fu] * sc);
      db[j * 2 + 1] = f32_to_bf16(lm4_lut_[(b >> 4) & 0x0Fu] * sc);
    }
  }
}

void EngramReader::close_owned_fds() {
  for (int fd : owned_fds_) {
    if (fd >= 0) ::close(fd);
  }
  owned_fds_.clear();
  for (int li = 0; li < 2; ++li) {
    tables_[li] = TableDisk{};
  }
  is_lm4_ = false;
}

void EngramReader::init_layer_lru(int li, size_t max_bytes, bool packed_lm4,
                                  bool use_wtinylfu, int win_pct) {
  free_layer_lru(li);
  if (max_bytes == 0) return;
  const size_t row_bytes =
      packed_lm4 ? static_cast<size_t>(kLm4RowBytes)
                 : (Config::ENGRAM_HEAD_DIM * sizeof(uint16_t)); // 144 B (LM4) or 512 B (BF16)
  const size_t per_row_meta =
      sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint32_t) +
      (use_wtinylfu ? sizeof(uint8_t) : size_t{0}); // 16 B (or 17 B w/ in_win)
  constexpr uint32_t kMaxCap = (1u << 26); // up to 67M rows/layer (~11 GiB in LM4 mode)
  auto calc_ht_cap = [](size_t rows) -> uint32_t {
    const size_t need = std::max<size_t>(2048, (rows * 3 + 1) / 2); // load <= 0.67
    size_t p2 = 2048;
    while (p2 < need && p2 < (size_t{1} << 27)) p2 <<= 1;
    return static_cast<uint32_t>(p2);
  };
  auto calc_cms_w = [](size_t rows) -> uint32_t {
    // 4 rows x W 4-bit counters (2 * W bytes total); W ~= 2*next_pow2(rows), clamped [8192, 16M]
    size_t need = std::max<size_t>(8192, rows * 2u);
    size_t p2 = 8192;
    while (p2 < need && p2 < (size_t{1} << 24)) p2 <<= 1;
    return static_cast<uint32_t>(p2);
  };
  auto total_for_rows = [&](size_t rows) -> size_t {
    if (rows == 0) return 0;
    size_t tot = rows * (row_bytes + per_row_meta) +
                 static_cast<size_t>(calc_ht_cap(rows)) * sizeof(uint32_t);
    if (use_wtinylfu) {
      tot += static_cast<size_t>(calc_cms_w(rows)) * 2u; // 4 rows * W * 0.5 B
    }
    return tot;
  };
  size_t lo = 0, hi = std::min<size_t>(kMaxCap, max_bytes / (row_bytes + per_row_meta));
  while (lo < hi) {
    const size_t mid = lo + (hi - lo + 1) / 2;
    if (total_for_rows(mid) <= max_bytes) lo = mid; else hi = mid - 1;
  }
  if (lo == 0) return;
  auto& lru = lru_[li];
  lru.cap = static_cast<uint32_t>(lo);
  lru.row_bytes = row_bytes;
  lru.packed_lm4 = packed_lm4;
  lru.use_wtinylfu = use_wtinylfu && (lru.cap >= 16);
  const uint32_t ht_cap = calc_ht_cap(lo);
  lru.ht_mask = ht_cap - 1;
  lru.data_bytes = static_cast<size_t>(lru.cap) * row_bytes;

  void* mem = ::mmap(nullptr, lru.data_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) {
    lru.cap = 0;
    lru.data_bytes = 0;
    lru.row_bytes = 0;
    lru.packed_lm4 = false;
    lru.use_wtinylfu = false;
    return;
  }
  ::madvise(mem, lru.data_bytes, MADV_NOHUGEPAGE);
  lru.data = static_cast<uint8_t*>(mem);
  lru.keys.assign(lru.cap, UINT64_MAX);
  lru.prev.assign(lru.cap, kNil);
  lru.next.assign(lru.cap, kNil);
  lru.ht_slot.assign(ht_cap, kNil);
  lru.used = 0;
  lru.head = kNil;
  lru.tail = kNil;
  lru.win_cap = 0;
  lru.win_used = 0;
  lru.win_head = kNil;
  lru.win_tail = kNil;
  lru.in_win.clear();
  lru.cms.clear();
  lru.cms_mask = 0;
  lru.cms_ops = 0;
  lru.cms_reset_at = 0;

  if (lru.use_wtinylfu) {
    const uint32_t wcap = static_cast<uint32_t>(
        std::max<size_t>(1, (static_cast<size_t>(lru.cap) * static_cast<size_t>(win_pct)) / 100u));
    lru.win_cap = std::min<uint32_t>(wcap, lru.cap - 1u);
    lru.in_win.assign(lru.cap, 0u);
    const uint32_t cms_w = calc_cms_w(lo);
    lru.cms_mask = cms_w - 1u;
    lru.cms.assign(static_cast<size_t>(cms_w) * 2u, 0u);
    lru.cms_ops = 0;
    lru.cms_reset_at = std::max<uint64_t>(4096, static_cast<uint64_t>(lru.cap) * 10u);
  }
}

void EngramReader::free_layer_lru(int li) {
  auto& lru = lru_[li];
  if (lru.data) {
    ::munmap(lru.data, lru.data_bytes);
    lru.data = nullptr;
  }
  lru.data_bytes = 0;
  lru.row_bytes = 0;
  lru.packed_lm4 = false;
  lru.use_wtinylfu = false;
  lru.cap = 0;
  lru.used = 0;
  lru.head = kNil;
  lru.tail = kNil;
  lru.win_cap = 0;
  lru.win_used = 0;
  lru.win_head = kNil;
  lru.win_tail = kNil;
  lru.ht_mask = 0;
  lru.keys.clear();
  lru.prev.clear();
  lru.next.clear();
  lru.ht_slot.clear();
  lru.in_win.clear();
  lru.cms_mask = 0;
  lru.cms_ops = 0;
  lru.cms_reset_at = 0;
  lru.cms.clear();
}

void EngramReader::init_lru(size_t cache_mib) {
  free_lru();
  if (cache_mib == 0) return;
  // Split LRU budget between L1 and L14 (default 60% L1 / 40% L14; override via DSV41_ENGRAM_L14_PCT=0..80).
  int l14_pct = 40;
  if (const char* e = std::getenv("DSV41_ENGRAM_L14_PCT"); e && *e) {
    l14_pct = std::max(0, std::min(80, std::atoi(e)));
  }
  // LM4-packed RAM storage (144 B/row vs 512 B/row BF16 -> ~3.2x more cached rows in same RAM).
  // Enabled by default when LM4 tables are active; set DSV41_ENGRAM_PACKED_LM4=0 for legacy BF16 LRU.
  bool packed_lm4 = is_lm4_;
  if (const char* e = std::getenv("DSV41_ENGRAM_PACKED_LM4"); e && *e) {
    packed_lm4 = is_lm4_ && (std::atoi(e) != 0);
  }
  // Scan-resistant W-TinyLFU admission policy (1% Window LRU + 99% Main LRU + 4-bit Count-Min Sketch).
  // Enabled by default; set DSV41_ENGRAM_CACHE_POLICY=lru for legacy pure LRU.
  bool use_wtinylfu = true;
  if (const char* e = std::getenv("DSV41_ENGRAM_CACHE_POLICY"); e && *e) {
    if (std::strcmp(e, "lru") == 0 || std::strcmp(e, "LRU") == 0) {
      use_wtinylfu = false;
    } else if (std::strcmp(e, "wtinylfu") == 0 || std::strcmp(e, "WTINYLFU") == 0) {
      use_wtinylfu = true;
    }
  }
  int win_pct = 1;
  if (const char* e = std::getenv("DSV41_ENGRAM_WIN_PCT"); e && *e) {
    win_pct = std::max(1, std::min(20, std::atoi(e)));
  }
  const size_t total_bytes = cache_mib << 20;
  const size_t l14_bytes = (total_bytes * static_cast<size_t>(l14_pct)) / 100u;
  const size_t l1_bytes = total_bytes - l14_bytes;
  init_layer_lru(0, l1_bytes, packed_lm4, use_wtinylfu, win_pct);
  init_layer_lru(1, l14_bytes, packed_lm4, use_wtinylfu, win_pct);
}

void EngramReader::free_lru() {
  free_layer_lru(0);
  free_layer_lru(1);
}

void EngramReader::init_uring(int li) {
  free_uring(li);
  struct io_uring_params p {};
  // SINGLE_ISSUER | DEFER_TASKRUN cuts io_uring overhead (with clean fallback)
  p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
  int fd = static_cast<int>(::syscall(__NR_io_uring_setup, 512u, &p));
  if (fd < 0) {
    std::memset(&p, 0, sizeof(p));
    fd = static_cast<int>(::syscall(__NR_io_uring_setup, 512u, &p));
  }
  if (fd < 0) return;
  size_t sring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
  size_t cring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
  size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
  void* sq_p = ::mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
  void* cq_p = ::mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
  void* sqe_p = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
  if (sq_p == MAP_FAILED || cq_p == MAP_FAILED || sqe_p == MAP_FAILED) {
    if (sq_p != MAP_FAILED) ::munmap(sq_p, sring_sz);
    if (cq_p != MAP_FAILED) ::munmap(cq_p, cring_sz);
    if (sqe_p != MAP_FAILED) ::munmap(sqe_p, sqes_sz);
    ::close(fd);
    return;
  }
  auto& u = uring_[li];
  u.fd = fd;
  u.sq_ptr = sq_p;   u.sq_sz = sring_sz;
  u.cq_ptr = cq_p;   u.cq_sz = cring_sz;
  u.sqe_ptr = sqe_p; u.sqe_sz = sqes_sz;
  u.sq_head  = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.head);
  u.sq_tail  = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.tail);
  u.sq_mask  = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.ring_mask);
  u.sq_array = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.array);
  u.cq_head  = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.head);
  u.cq_tail  = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.tail);
  u.cq_mask  = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.ring_mask);
  u.sqes = sqe_p;
  u.cqes = static_cast<char*>(cq_p) + p.cq_off.cqes;
  u.ok = true;
}

void EngramReader::free_uring(int li) {
  auto& u = uring_[li];
  if (u.sqe_ptr) ::munmap(u.sqe_ptr, u.sqe_sz);
  if (u.cq_ptr)  ::munmap(u.cq_ptr, u.cq_sz);
  if (u.sq_ptr)  ::munmap(u.sq_ptr, u.sq_sz);
  if (u.fd >= 0) ::close(u.fd);
  u = UringCtx{};
}

void EngramReader::init_uring_ctx(UringCtx& u) {
  free_uring_ctx(u);
  struct io_uring_params p {};
  p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
  int fd = static_cast<int>(::syscall(__NR_io_uring_setup, 512u, &p));
  if (fd < 0) {
    std::memset(&p, 0, sizeof(p));
    fd = static_cast<int>(::syscall(__NR_io_uring_setup, 512u, &p));
  }
  if (fd < 0) return;
  size_t sring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
  size_t cring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
  size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
  void* sq_p = ::mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
  void* cq_p = ::mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
  void* sqe_p = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
  if (sq_p == MAP_FAILED || cq_p == MAP_FAILED || sqe_p == MAP_FAILED) {
    if (sq_p != MAP_FAILED) ::munmap(sq_p, sring_sz);
    if (cq_p != MAP_FAILED) ::munmap(cq_p, cring_sz);
    if (sqe_p != MAP_FAILED) ::munmap(sqe_p, sqes_sz);
    ::close(fd);
    return;
  }
  u.fd = fd;
  u.sq_ptr = sq_p;   u.sq_sz = sring_sz;
  u.cq_ptr = cq_p;   u.cq_sz = cring_sz;
  u.sqe_ptr = sqe_p; u.sqe_sz = sqes_sz;
  u.sq_head  = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.head);
  u.sq_tail  = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.tail);
  u.sq_mask  = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.ring_mask);
  u.sq_array = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_p) + p.sq_off.array);
  u.cq_head  = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.head);
  u.cq_tail  = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.tail);
  u.cq_mask  = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_p) + p.cq_off.ring_mask);
  u.sqes = sqe_p;
  u.cqes = static_cast<char*>(cq_p) + p.cq_off.cqes;
  u.ok = true;
}

void EngramReader::free_uring_ctx(UringCtx& u) {
  if (u.sqe_ptr) ::munmap(u.sqe_ptr, u.sqe_sz);
  if (u.cq_ptr)  ::munmap(u.cq_ptr, u.cq_sz);
  if (u.sq_ptr)  ::munmap(u.sq_ptr, u.sq_sz);
  if (u.fd >= 0) ::close(u.fd);
  u = UringCtx{};
}

void EngramReader::register_fixed_ring(UringCtx& u, uint8_t* bounce_buf, size_t bounce_bytes,
                                       bool& fixed_ok, int& fixed_fd0, int& fixed_fd1) {
  fixed_ok = false;
  fixed_fd0 = -1;
  fixed_fd1 = -1;
  const char* nf = std::getenv("DSV41_ENGRAM_NO_FIXED");
  const bool want_fix = !(nf && *nf && std::atoi(nf) != 0);
  if (!want_fix || !u.ok || !bounce_buf || tables_[0].fd_w < 0 || tables_[1].fd_w < 0) return;
  int fds[2] = {tables_[0].fd_w, tables_[1].fd_w};
  struct iovec iov {};
  iov.iov_base = bounce_buf;
  iov.iov_len = bounce_bytes;
  const long r1 = ::syscall(__NR_io_uring_register, u.fd, IORING_REGISTER_FILES, fds, 2);
  const long r2 = (r1 == 0) ? ::syscall(__NR_io_uring_register, u.fd, IORING_REGISTER_BUFFERS, &iov, 1) : -1;
  if (r1 == 0 && r2 == 0) {
    fixed_ok = true;
    fixed_fd0 = fds[0];
    fixed_fd1 = fds[1];
  }
}

void EngramReader::exec_uring_slice(UringCtx& u, bool& dontcache, bool is_direct,
                                    uint8_t* bounce_buf, const ReadOp* ops,
                                    size_t n, uint32_t target_qd,
                                    bool fixed_ok, int fixed_fd0, int fixed_fd1,
                                    std::atomic<size_t>* work_cursor) {
  if (n == 0) return;
  const size_t slot_bytes = bounce_slot_bytes_;
  constexpr size_t kStealChunk = 64;
  size_t cur_idx = 0;
  size_t cur_end = n;
  auto refill_range = [&]() -> bool {
    if (cur_idx < cur_end) return true;
    if (!work_cursor) return false;
    const size_t s0 = work_cursor->fetch_add(kStealChunk, std::memory_order_relaxed);
    if (s0 >= n) return false;
    cur_idx = s0;
    cur_end = std::min(s0 + kStealChunk, n);
    return true;
  };
  if (work_cursor) {
    cur_idx = 0;
    cur_end = 0;
    if (!refill_range()) return;
  }

  if (!u.ok) {
    while (refill_range()) {
      const auto& op = ops[cur_idx++];
      if (is_direct && bounce_buf) {
        uint64_t off = op.off;
        uint8_t* dst = op.dst;
        uint32_t rem = op.len;
        while (rem > 0) {
          const uint64_t off_a = off & ~4095ULL;
          const uint32_t lead = static_cast<uint32_t>(off - off_a);
          const uint32_t avail = static_cast<uint32_t>(slot_bytes - lead);
          const uint32_t chunk = std::min(rem, avail);
          const uint32_t len_a = (lead + chunk + 4095u) & ~4095u;
          ssize_t r = ::pread(op.fd, bounce_buf, len_a, static_cast<off_t>(off_a));
          if (r < static_cast<ssize_t>(lead + chunk)) {
            throw std::runtime_error("Engram direct pread error");
          }
          std::memcpy(dst, bounce_buf + lead, chunk);
          off += chunk;
          dst += chunk;
          rem -= chunk;
        }
      } else {
        pread_all(op.fd, op.dst, op.len, op.off);
        ::posix_fadvise(op.fd, static_cast<off_t>(op.off),
                        static_cast<off_t>(op.len), POSIX_FADV_DONTNEED);
      }
    }
    return;
  }

  const uint32_t smask = *u.sq_mask;
  const uint32_t cmask = *u.cq_mask;
  auto* sqes = static_cast<struct io_uring_sqe*>(u.sqes);
  auto* cqes = static_cast<struct io_uring_cqe*>(u.cqes);
  uint32_t qd_lim = std::min<uint32_t>(target_qd, smask + 1u);
  if (is_direct && bounce_buf) {
    qd_lim = std::min<uint32_t>(qd_lim, static_cast<uint32_t>(kDirectBounceSlots));
  }
  const uint32_t max_inflight = qd_lim;

  uint16_t free_slots[kDirectBounceSlots];
  uint32_t free_top = 0;
  uint32_t slot_lead[kDirectBounceSlots];
  uint32_t slot_len[kDirectBounceSlots];
  uint8_t* slot_dst[kDirectBounceSlots];
  const bool use_bounce = (is_direct && bounce_buf != nullptr);
  if (use_bounce) {
    for (uint32_t s = 0; s < max_inflight; ++s) free_slots[s] = static_cast<uint16_t>(s);
    free_top = max_inflight;
  }

  uint64_t submitted_ops = 0;
  uint32_t inflight = 0;
  int cont_fd = -1;
  uint64_t cont_off = 0;
  uint8_t* cont_dst = nullptr;
  uint32_t cont_rem = 0;

  while (cont_rem > 0 || refill_range() || inflight > 0) {
    uint32_t stail = *u.sq_tail;
    uint32_t sub_this = 0;
    while (inflight < max_inflight && (cont_rem > 0 || refill_range())) {
      uint32_t idx = stail & smask;
      struct io_uring_sqe& sqe = sqes[idx];
      std::memset(&sqe, 0, sizeof(sqe));
      if (use_bounce) {
        if (cont_rem == 0) {
          const auto& op = ops[cur_idx++];
          cont_fd = op.fd;
          cont_off = op.off;
          cont_dst = op.dst;
          cont_rem = op.len;
          submitted_ops++;
        }
        const uint16_t sl = free_slots[--free_top];
        const uint64_t off_a = cont_off & ~4095ULL;
        const uint32_t lead = static_cast<uint32_t>(cont_off - off_a);
        const uint32_t avail = static_cast<uint32_t>(slot_bytes - lead);
        const uint32_t chunk = std::min(cont_rem, avail);
        const uint32_t len_a = (lead + chunk + 4095u) & ~4095u;
        const int fidx = (cont_fd == fixed_fd0) ? 0 : ((cont_fd == fixed_fd1) ? 1 : -1);
        if (fixed_ok && fidx >= 0) {
          sqe.opcode = IORING_OP_READ_FIXED;
          sqe.flags = IOSQE_FIXED_FILE;
          sqe.fd = fidx;
          sqe.buf_index = 0;
        } else {
          sqe.opcode = IORING_OP_READ;
          sqe.fd = cont_fd;
        }
        slot_lead[sl] = lead;
        slot_len[sl] = chunk;
        slot_dst[sl] = cont_dst;
        sqe.off = off_a;
        sqe.addr = reinterpret_cast<uint64_t>(bounce_buf + static_cast<size_t>(sl) * slot_bytes);
        sqe.len = len_a;
        sqe.rw_flags = 0;
        sqe.user_data = sl;
        cont_off += chunk;
        cont_dst += chunk;
        cont_rem -= chunk;
      } else {
        const size_t op_idx = cur_idx++;
        const auto& op = ops[op_idx];
        sqe.opcode = IORING_OP_READ;
        sqe.fd = op.fd;
        sqe.off = op.off;
        sqe.addr = reinterpret_cast<uint64_t>(op.dst);
        sqe.len = op.len;
        sqe.rw_flags = dontcache ? RWF_DONTCACHE : 0;
        sqe.user_data = op_idx;
        submitted_ops++;
      }
      u.sq_array[idx] = idx;
      stail++; inflight++; sub_this++;
    }
    __atomic_store_n(u.sq_tail, stail, __ATOMIC_RELEASE);
    const bool more_work = (cont_rem > 0) || refill_range();
    uint32_t min_c = (!more_work) ? inflight : std::min<uint32_t>(inflight, 1u);
    int rc = static_cast<int>(::syscall(__NR_io_uring_enter, u.fd, sub_this, min_c,
                                        IORING_ENTER_GETEVENTS, nullptr, 0));
    if (rc < 0 && errno != EINTR) {
      throw std::runtime_error("Engram sub io_uring_enter failed");
    }
    uint32_t chead = *u.cq_head;
    uint32_t ctail = __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE);
    while (chead != ctail) {
      const struct io_uring_cqe& cqe = cqes[chead & cmask];
      if (use_bounce) {
        const uint16_t sl = static_cast<uint16_t>(cqe.user_data);
        const uint32_t lead = slot_lead[sl];
        const uint32_t clen = slot_len[sl];
        if (cqe.res < static_cast<int32_t>(lead + clen)) {
          throw std::runtime_error("Engram direct io_uring read error");
        }
        std::memcpy(slot_dst[sl], bounce_buf + static_cast<size_t>(sl) * slot_bytes + lead, clen);
        free_slots[free_top++] = sl;
      } else {
        const auto& op = ops[cqe.user_data];
        if (cqe.res < 0) {
          if (dontcache && (cqe.res == -EINVAL || cqe.res == -EOPNOTSUPP)) {
            dontcache = false;
            pread_all(op.fd, op.dst, op.len, op.off);
            ::posix_fadvise(op.fd, static_cast<off_t>(op.off),
                            static_cast<off_t>(op.len), POSIX_FADV_DONTNEED);
          } else {
            throw std::runtime_error("Engram sub io_uring read error");
          }
        } else if (static_cast<uint32_t>(cqe.res) < op.len) {
          pread_all(op.fd, op.dst + cqe.res,
                    op.len - static_cast<uint32_t>(cqe.res),
                    op.off + static_cast<uint64_t>(cqe.res));
        }
      }
      chead++; inflight--;
    }
    __atomic_store_n(u.cq_head, chead, __ATOMIC_RELEASE);
  }
  stat_uring_.fetch_add(submitted_ops, std::memory_order_relaxed);
}

void EngramReader::sub_worker_loop(int ti) {
  init_uring_ctx(sub_uring_[ti]);
  sub_dontcache_[ti] = true;
  void* bptr = nullptr;
  sub_fixed_ok_[ti] = false;
  sub_fixed_fd0_[ti] = -1;
  sub_fixed_fd1_[ti] = -1;
  const size_t bbytes = kDirectBounceSlots * bounce_slot_bytes_;
  if (::posix_memalign(&bptr, 4096, bbytes) == 0) {
    sub_bounce_[ti] = static_cast<uint8_t*>(bptr);
    std::memset(sub_bounce_[ti], 0, bbytes);
    register_fixed_ring(sub_uring_[ti], sub_bounce_[ti], bbytes,
                        sub_fixed_ok_[ti], sub_fixed_fd0_[ti], sub_fixed_fd1_[ti]);
  }
  {
    std::lock_guard<std::mutex> lk(sub_mu_);
    sub_ready_cnt_++;
  }
  sub_cv_done_.notify_all();
  uint64_t seen = 0;
  for (;;) {
    int active = 0;
    int mode = 0;
    bool is_direct = false;
    bool packed_lm4_hits = false;
    const ReadOp* ops = nullptr;
    size_t n_ops = 0;
    const uint8_t* raw_w = nullptr;
    const uint64_t* first_pos = nullptr;
    uint16_t* const* slot_ptrs = nullptr;
    uint16_t* stage = nullptr;
    const HitCopy* hits = nullptr;
    size_t nm = 0;
    {
      std::unique_lock<std::mutex> lk(sub_mu_);
      sub_cv_go_.wait(lk, [&]() { return sub_stop_ || sub_gen_ != seen; });
      if (sub_stop_) {
        free_uring_ctx(sub_uring_[ti]);
        if (sub_bounce_[ti]) { ::free(sub_bounce_[ti]); sub_bounce_[ti] = nullptr; }
        return;
      }
      seen = sub_gen_;
      active = sub_active_;
      mode = sub_mode_;
      is_direct = sub_is_direct_;
      packed_lm4_hits = sub_packed_lm4_hits_;
      ops = sub_ops_;
      n_ops = sub_n_ops_;
      raw_w = sub_raw_w_;
      first_pos = sub_first_pos_;
      slot_ptrs = sub_slot_ptrs_;
      stage = sub_stage_;
      hits = sub_hits_;
      nm = sub_nm_;
    }
    try {
      if (ti < active) {
        if (mode == 0 && n_ops > 0) {
          static const int env_qd = []() {
            const char* e = std::getenv("DSV41_ENGRAM_QD");
            return (e && *e) ? std::max(32, std::min(256, std::atoi(e))) : 0;
          }();
          // 8 threads x QD=128 = 1024 inflight <= NVMe nr_requests (1023), avoiding blk-mq tag contention.
          const uint32_t qd = env_qd > 0 ? static_cast<uint32_t>(env_qd) : 128u;
          exec_uring_slice(sub_uring_[ti], sub_dontcache_[ti], is_direct,
                           sub_bounce_[ti], ops, n_ops, qd,
                           sub_fixed_ok_[ti], sub_fixed_fd0_[ti], sub_fixed_fd1_[ti],
                           &sub_cursor_);
        } else if (mode == 1) {
          const size_t i0 = (nm * static_cast<size_t>(ti)) / static_cast<size_t>(active);
          const size_t i1 = (nm * static_cast<size_t>(ti + 1)) / static_cast<size_t>(active);
          for (size_t i = i0; i < i1; ++i) {
            uint16_t* sdst = slot_ptrs ? slot_ptrs[i] : nullptr;
            if (sdst) {
              decode_lm4_row_bf16(raw_w + i * kLm4RowBytes, sdst);
              if (stage && first_pos) {
                std::memcpy(stage + first_pos[i] * Config::ENGRAM_HEAD_DIM, sdst,
                            Config::ENGRAM_HEAD_DIM * sizeof(uint16_t));
              }
            } else if (stage && first_pos) {
              decode_lm4_row_bf16(raw_w + i * kLm4RowBytes,
                                  stage + first_pos[i] * Config::ENGRAM_HEAD_DIM);
            }
          }
        } else if (mode == 2) {
          const size_t i0 = (nm * static_cast<size_t>(ti)) / static_cast<size_t>(active);
          const size_t i1 = (nm * static_cast<size_t>(ti + 1)) / static_cast<size_t>(active);
          if (packed_lm4_hits) {
            for (size_t i = i0; i < i1; ++i) {
              decode_lm4_row_bf16(hits[i].src, stage + hits[i].dst_pos * Config::ENGRAM_HEAD_DIM);
            }
          } else {
            for (size_t i = i0; i < i1; ++i) {
              std::memcpy(stage + hits[i].dst_pos * Config::ENGRAM_HEAD_DIM, hits[i].src,
                          Config::ENGRAM_HEAD_DIM * sizeof(uint16_t));
            }
          }
        }
      }
    } catch (const std::exception& ex) {
      std::lock_guard<std::mutex> lk(sub_mu_);
      sub_err_[ti] = ex.what();
    } catch (...) {
      std::lock_guard<std::mutex> lk(sub_mu_);
      sub_err_[ti] = "Engram sub worker unknown error";
    }
    {
      std::lock_guard<std::mutex> lk(sub_mu_);
      sub_done_cnt_++;
      if (sub_done_cnt_ == io_sub_threads_) sub_cv_done_.notify_all();
    }
  }
}

void EngramReader::init_sub_pool() {
  stop_sub_pool();
  io_sub_threads_ = 8;
  io_read_threads_ = 8; // Adaptive: 4 threads for <20k ops (T<=256), 8 threads x QD=256 for large prefill
  if (const char* e = std::getenv("DSV41_ENGRAM_IO_THREADS"); e && *e) {
    int v = std::max(1, std::min(kMaxIoSub, std::atoi(e)));
    io_sub_threads_ = std::max(v, 4);
    io_read_threads_ = v;
  }
  // worker_bounce_[li] is allocated and registered inside worker_loop(li) for SINGLE_ISSUER.
  if (io_sub_threads_ <= 1) return;
  sub_stop_ = false;
  sub_ready_cnt_ = 0;
  sub_gen_ = 0;
  sub_done_cnt_ = 0;
  for (int ti = 0; ti < io_sub_threads_; ++ti) {
    sub_err_[ti].clear();
    sub_worker_[ti] = std::thread(&EngramReader::sub_worker_loop, this, ti);
  }
  std::unique_lock<std::mutex> lk(sub_mu_);
  sub_cv_done_.wait(lk, [&]() { return sub_ready_cnt_ == io_sub_threads_; });
}

void EngramReader::stop_sub_pool() {
  bool any = false;
  for (int ti = 0; ti < kMaxIoSub; ++ti) {
    if (sub_worker_[ti].joinable()) any = true;
  }
  if (any) {
    {
      std::lock_guard<std::mutex> lk(sub_mu_);
      sub_stop_ = true;
    }
    sub_cv_go_.notify_all();
    for (int ti = 0; ti < kMaxIoSub; ++ti) {
      if (sub_worker_[ti].joinable()) sub_worker_[ti].join();
    }
  }
  // worker_bounce_[li] lifetime matches uring_[li] (freed in shutdown after free_uring).
}

void EngramReader::run_sub_parallel(int n_active, int mode, bool is_direct, const ReadOp* ops, size_t n_ops,
                                    const uint8_t* raw_w, const uint64_t* first_pos,
                                    uint16_t* const* slot_ptrs, uint16_t* stage,
                                    const HitCopy* hits, size_t nm, bool packed_lm4_hits) {
  std::lock_guard<std::mutex> el(sub_exec_mu_);
  {
    std::lock_guard<std::mutex> lk(sub_mu_);
    for (int ti = 0; ti < io_sub_threads_; ++ti) sub_err_[ti].clear();
    sub_active_ = std::max(1, std::min(n_active, io_sub_threads_));
    sub_mode_ = mode;
    sub_is_direct_ = is_direct;
    sub_packed_lm4_hits_ = packed_lm4_hits;
    sub_ops_ = ops;
    sub_n_ops_ = n_ops;
    sub_raw_w_ = raw_w;
    sub_first_pos_ = first_pos;
    sub_slot_ptrs_ = slot_ptrs;
    sub_stage_ = stage;
    sub_hits_ = hits;
    sub_nm_ = nm;
    sub_cursor_.store(0, std::memory_order_relaxed);
    sub_done_cnt_ = 0;
    sub_gen_++;
  }
  sub_cv_go_.notify_all();
  {
    std::unique_lock<std::mutex> lk(sub_mu_);
    sub_cv_done_.wait(lk, [&]() { return sub_done_cnt_ == io_sub_threads_; });
    for (int ti = 0; ti < io_sub_threads_; ++ti) {
      if (!sub_err_[ti].empty()) {
        std::string err = sub_err_[ti];
        sub_err_[ti].clear();
        throw std::runtime_error(err);
      }
    }
  }
}

void EngramReader::cms_inc(int li, uint64_t key) {
  auto& lru = lru_[li];
  if (!lru.use_wtinylfu || lru.cms.empty()) return;
  const uint32_t mask = lru.cms_mask;
  const size_t row_stride = static_cast<size_t>(mask + 1u) >> 1;
  const uint64_t h1 = mix64(key);
  const uint64_t h2 = mix64(h1 ^ 0x9e3779b97f4a7c15ULL);
  const uint32_t cols[4] = {
      static_cast<uint32_t>(h1) & mask,
      static_cast<uint32_t>(h1 >> 32) & mask,
      static_cast<uint32_t>(h2) & mask,
      static_cast<uint32_t>(h2 >> 32) & mask,
  };
  for (int r = 0; r < 4; ++r) {
    uint8_t& byte = lru.cms[static_cast<size_t>(r) * row_stride + (cols[r] >> 1)];
    if (cols[r] & 1u) {
      uint8_t v = byte >> 4;
      if (v < 15u) byte = static_cast<uint8_t>((byte & 0x0Fu) | ((v + 1u) << 4));
    } else {
      uint8_t v = byte & 0x0Fu;
      if (v < 15u) byte = static_cast<uint8_t>((byte & 0xF0u) | (v + 1u));
    }
  }
  if (++lru.cms_ops >= lru.cms_reset_at) {
    for (uint8_t& b : lru.cms) {
      b = static_cast<uint8_t>((b >> 1) & 0x77u);
    }
    lru.cms_ops = 0;
  }
}

uint8_t EngramReader::cms_est(int li, uint64_t key) const {
  const auto& lru = lru_[li];
  if (!lru.use_wtinylfu || lru.cms.empty()) return 0;
  const uint32_t mask = lru.cms_mask;
  const size_t row_stride = static_cast<size_t>(mask + 1u) >> 1;
  const uint64_t h1 = mix64(key);
  const uint64_t h2 = mix64(h1 ^ 0x9e3779b97f4a7c15ULL);
  const uint32_t cols[4] = {
      static_cast<uint32_t>(h1) & mask,
      static_cast<uint32_t>(h1 >> 32) & mask,
      static_cast<uint32_t>(h2) & mask,
      static_cast<uint32_t>(h2 >> 32) & mask,
  };
  uint8_t best = 15u;
  for (int r = 0; r < 4; ++r) {
    const uint8_t byte = lru.cms[static_cast<size_t>(r) * row_stride + (cols[r] >> 1)];
    const uint8_t v = (cols[r] & 1u) ? static_cast<uint8_t>(byte >> 4)
                                     : static_cast<uint8_t>(byte & 0x0Fu);
    if (v < best) best = v;
  }
  return best;
}

const uint8_t* EngramReader::lru_lookup_touch(int li, uint64_t key) {
  auto& lru = lru_[li];
  if (lru.cap == 0) return nullptr;
  if (lru.use_wtinylfu) cms_inc(li, key);
  uint32_t h = static_cast<uint32_t>(mix64(key)) & lru.ht_mask;
  while (true) {
    uint32_t s = lru.ht_slot[h];
    if (s == kNil) return nullptr;
    if (lru.keys[s] == key) {
      uint32_t& list_head = (lru.use_wtinylfu && lru.in_win[s]) ? lru.win_head : lru.head;
      uint32_t& list_tail = (lru.use_wtinylfu && lru.in_win[s]) ? lru.win_tail : lru.tail;
      if (s != list_head) {
        uint32_t p = lru.prev[s];
        uint32_t n = lru.next[s];
        if (p != kNil) lru.next[p] = n;
        if (n != kNil) lru.prev[n] = p;
        else list_tail = p;
        lru.prev[s] = kNil;
        lru.next[s] = list_head;
        if (list_head != kNil) lru.prev[list_head] = s;
        list_head = s;
        if (list_tail == kNil) list_tail = s;
      }
      return lru.data + static_cast<size_t>(s) * lru.row_bytes;
    }
    h = (h + 1) & lru.ht_mask;
  }
}

uint8_t* EngramReader::lru_insert(int li, uint64_t key) {
  auto& lru = lru_[li];
  if (lru.cap == 0) return nullptr;

  auto list_unlink = [&](uint32_t& lh, uint32_t& lt, uint32_t s) {
    uint32_t p = lru.prev[s];
    uint32_t n = lru.next[s];
    if (p != kNil) lru.next[p] = n;
    else lh = n;
    if (n != kNil) lru.prev[n] = p;
    else lt = p;
    lru.prev[s] = kNil;
    lru.next[s] = kNil;
  };
  auto list_push_front = [&](uint32_t& lh, uint32_t& lt, uint32_t s) {
    lru.prev[s] = kNil;
    lru.next[s] = lh;
    if (lh != kNil) lru.prev[lh] = s;
    lh = s;
    if (lt == kNil) lt = s;
  };
  auto ht_erase = [&](uint32_t slot, uint64_t old_key) {
    uint32_t idx = static_cast<uint32_t>(mix64(old_key)) & lru.ht_mask;
    while (lru.ht_slot[idx] != slot) idx = (idx + 1) & lru.ht_mask;
    uint32_t hole = idx;
    uint32_t cur = (hole + 1) & lru.ht_mask;
    while (lru.ht_slot[cur] != kNil) {
      uint32_t sc = lru.ht_slot[cur];
      uint32_t home = static_cast<uint32_t>(mix64(lru.keys[sc])) & lru.ht_mask;
      bool in_range = (home <= cur) ? (hole >= home && hole < cur)
                                    : (hole >= home || hole < cur);
      if (in_range) {
        lru.ht_slot[hole] = sc;
        hole = cur;
      }
      cur = (cur + 1) & lru.ht_mask;
    }
    lru.ht_slot[hole] = kNil;
  };
  auto ht_insert = [&](uint32_t slot, uint64_t k) {
    uint32_t h = static_cast<uint32_t>(mix64(k)) & lru.ht_mask;
    while (lru.ht_slot[h] != kNil) h = (h + 1) & lru.ht_mask;
    lru.ht_slot[h] = slot;
  };

  if (!lru.use_wtinylfu) {
    uint32_t slot = kNil;
    if (lru.used < lru.cap) {
      slot = lru.used++;
    } else {
      slot = lru.tail;
      const uint64_t old_key = lru.keys[slot];
      list_unlink(lru.head, lru.tail, slot);
      ht_erase(slot, old_key);
    }
    lru.keys[slot] = key;
    list_push_front(lru.head, lru.tail, slot);
    ht_insert(slot, key);
    return lru.data + static_cast<size_t>(slot) * lru.row_bytes;
  }

  // W-TinyLFU: unconditional fill while used < cap (fast warmup & 100% unit-test determinism).
  // Fill Main first so early warm-up hot rows start protected in Main, then fill the 1% Window.
  if (lru.used < lru.cap) {
    uint32_t slot = lru.used++;
    lru.keys[slot] = key;
    const uint32_t main_cap = lru.cap - lru.win_cap;
    const uint32_t main_used = (lru.used - 1u) - lru.win_used;
    if (main_used < main_cap) {
      lru.in_win[slot] = 0u;
      list_push_front(lru.head, lru.tail, slot);
    } else {
      lru.in_win[slot] = 1u;
      lru.win_used++;
      list_push_front(lru.win_head, lru.win_tail, slot);
    }
    ht_insert(slot, key);
    return lru.data + static_cast<size_t>(slot) * lru.row_bytes;
  }

  // Cache is FULL: evict win_tail; promote win_tail into Main iff cms_est(win_tail) > cms_est(main_tail).
  uint32_t wv = lru.win_tail;
  uint32_t mv = lru.tail;
  if (wv == kNil) {
    // Degenerate fallback if window empty
    uint32_t slot = mv;
    const uint64_t old_key = lru.keys[slot];
    list_unlink(lru.head, lru.tail, slot);
    ht_erase(slot, old_key);
    lru.keys[slot] = key;
    lru.in_win[slot] = 0u;
    list_push_front(lru.head, lru.tail, slot);
    ht_insert(slot, key);
    return lru.data + static_cast<size_t>(slot) * lru.row_bytes;
  }

  uint32_t slot = kNil;
  if (mv != kNil && cms_est(li, lru.keys[wv]) > cms_est(li, lru.keys[mv])) {
    // Promote window victim -> Main MRU; evict Main LRU victim & reuse its slot in Window MRU.
    list_unlink(lru.win_head, lru.win_tail, wv);
    lru.in_win[wv] = 0u;
    list_push_front(lru.head, lru.tail, wv);

    const uint64_t old_key = lru.keys[mv];
    list_unlink(lru.head, lru.tail, mv);
    ht_erase(mv, old_key);
    slot = mv;
    stat_wtinylfu_promotes_.fetch_add(1, std::memory_order_relaxed);
  } else {
    // Reject window victim (scan protection): evict win_tail directly; Main 99% untouched
    const uint64_t old_key = lru.keys[wv];
    list_unlink(lru.win_head, lru.win_tail, wv);
    ht_erase(wv, old_key);
    slot = wv;
    stat_wtinylfu_rejects_.fetch_add(1, std::memory_order_relaxed);
  }
  lru.keys[slot] = key;
  lru.in_win[slot] = 1u;
  list_push_front(lru.win_head, lru.win_tail, slot);
  ht_insert(slot, key);
  return lru.data + static_cast<size_t>(slot) * lru.row_bytes;
}

bool EngramReader::try_open_lm4_dir(const std::string& model_dir) {
  const fs::path ssd_dir = fs::path(model_dir) / "engram_ssd";
  const fs::path meta_path = ssd_dir / "engram_meta.json";
  std::string json;
  if (!read_file_text(meta_path, json)) return false;

  Lm4Meta meta;
  if (!parse_lm4_meta_json(json, meta)) return false;
  if (meta.format != "LM4_G32_FP16" || meta.row_bytes != kLm4RowBytes) {
    std::fprintf(stderr, "[Engram] unsupported engram_meta.json format=%s row_bytes=%llu\n",
                 meta.format.c_str(), static_cast<unsigned long long>(meta.row_bytes));
    return false;
  }

  int opened[2] = {-1, -1};
  bool opened_direct[2] = {false, false};
  for (int li = 0; li < 2; ++li) {
    const auto& tm = meta.tables[li];
    if (!tm.present || tm.file.empty() || tm.dim != Config::ENGRAM_HEAD_DIM || tm.rows == 0) {
      std::fprintf(stderr, "[Engram] invalid LM4 table metadata for layer %d\n",
                   Config::ENGRAM_LAYER_IDS[li]);
      for (int j = 0; j < li; ++j) ::close(opened[j]);
      return false;
    }
    if (tm.row_bytes != 0 && tm.row_bytes != kLm4RowBytes) {
      std::fprintf(stderr, "[Engram] unexpected LM4 table row_bytes=%llu for layer %d\n",
                   static_cast<unsigned long long>(tm.row_bytes), Config::ENGRAM_LAYER_IDS[li]);
      for (int j = 0; j < li; ++j) ::close(opened[j]);
      return false;
    }
    const fs::path fpath = ssd_dir / tm.file;
    const char* allow_buf_env = std::getenv("DSV41_ENGRAM_ALLOW_BUFFERED");
    const bool allow_buffered = !ple_strict_odirect_ || (allow_buf_env && allow_buf_env[0] == '1');
    bool use_od = true;
    if (const char* e = std::getenv("DSV41_ENGRAM_NO_ODIRECT"); e && e[0] == '1') use_od = false;
    int fd = -1;
    bool is_dir = false;
    if (use_od) {
      fd = ::open(fpath.c_str(), O_RDONLY | O_DIRECT);
      if (fd >= 0) {
        is_dir = true;
      } else {
        const int od_err = errno;
        if (!allow_buffered) {
          std::fprintf(stderr,
                       "[Engram] [FATAL] O_DIRECT open failed for %s (%s). "
                       "Refusing silent buffered fallback (set DSV41_ENGRAM_ALLOW_BUFFERED=1 to override).\n",
                       fpath.c_str(), std::strerror(od_err));
          for (int j = 0; j < li; ++j) ::close(opened[j]);
          return false;
        }
        std::fprintf(stderr,
                     "[Engram] [WARN] O_DIRECT open failed for %s (%s); falling back to buffered O_RDONLY (override active).\n",
                     fpath.c_str(), std::strerror(od_err));
        fd = ::open(fpath.c_str(), O_RDONLY);
      }
    } else {
      if (!allow_buffered) {
        std::fprintf(stderr,
                     "[Engram] [FATAL] DSV41_ENGRAM_NO_ODIRECT=1 with strict O_DIRECT enabled. "
                     "Set DSV41_ENGRAM_ALLOW_BUFFERED=1 to override.\n");
        for (int j = 0; j < li; ++j) ::close(opened[j]);
        return false;
      }
      std::fprintf(stderr, "[Engram] [WARN] DSV41_ENGRAM_NO_ODIRECT=1 active; opening %s buffered.\n",
                   fpath.c_str());
      fd = ::open(fpath.c_str(), O_RDONLY);
    }
    if (fd < 0) {
      std::fprintf(stderr, "[Engram] LM4 file missing/unreadable: %s (%s)\n",
                   fpath.c_str(), std::strerror(errno));
      for (int j = 0; j < li; ++j) ::close(opened[j]);
      return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      for (int j = 0; j < li; ++j) ::close(opened[j]);
      return false;
    }
    const uint64_t need_bytes = tm.rows * kLm4RowBytes;
    if (static_cast<uint64_t>(st.st_size) < need_bytes) {
      std::fprintf(stderr, "[Engram] LM4 file truncated: %s (size=%llu < need=%llu)\n",
                   fpath.c_str(), static_cast<unsigned long long>(st.st_size),
                   static_cast<unsigned long long>(need_bytes));
      ::close(fd);
      for (int j = 0; j < li; ++j) ::close(opened[j]);
      return false;
    }
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    opened[li] = fd;
    opened_direct[li] = is_dir;
  }

  for (int li = 0; li < 2; ++li) {
    owned_fds_.push_back(opened[li]);
    tables_[li] = TableDisk{};
    tables_[li].fd_w = opened[li];
    tables_[li].off_w = 0;
    tables_[li].fd_s = -1;
    tables_[li].off_s = 0;
    tables_[li].num_rows = meta.tables[li].rows;
    tables_[li].is_lm4 = true;
    tables_[li].is_direct = opened_direct[li];
    tables_[li].valid = true;
  }
  is_lm4_ = true;
  return true;
}

bool EngramReader::try_open_fp8_dir(const std::string& model_dir) {
  const fs::path dir(model_dir);
  const fs::path idx_path = dir / "model.safetensors.index.json";
  std::string json;
  if (!read_file_text(idx_path, json)) return false;

  std::string kw[2], ks[2];
  std::unordered_map<std::string, std::string> wmap;
  for (int li = 0; li < 2; ++li) {
    char bw[64], bs[64];
    std::snprintf(bw, sizeof(bw), "layers.%d.engram.embed.weight", Config::ENGRAM_LAYER_IDS[li]);
    std::snprintf(bs, sizeof(bs), "layers.%d.engram.embed.scale", Config::ENGRAM_LAYER_IDS[li]);
    kw[li] = bw;
    ks[li] = bs;
    wmap.emplace(kw[li], "");
    wmap.emplace(ks[li], "");
  }
  if (!parse_index_weight_map(json, wmap)) return false;
  for (int li = 0; li < 2; ++li) {
    if (wmap[kw[li]].empty() || wmap[ks[li]].empty()) return false;
  }

  std::unordered_map<std::string, int> path_to_fd;
  auto open_shard = [&](const std::string& rel) -> int {
    std::string full = (dir / rel).string();
    auto it = path_to_fd.find(full);
    if (it != path_to_fd.end()) return it->second;
    int fd = ::open(full.c_str(), O_RDONLY);
    if (fd < 0) return -1;
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    owned_fds_.push_back(fd);
    path_to_fd.emplace(std::move(full), fd);
    return fd;
  };

  for (int li = 0; li < 2; ++li) {
    int fd_w = open_shard(wmap[kw[li]]);
    int fd_s = open_shard(wmap[ks[li]]);
    uint64_t off_w = 0, nb_w = 0, off_s = 0, nb_s = 0;
    if (fd_w < 0 || fd_s < 0 ||
        !parse_safetensors_offset(fd_w, kw[li], off_w, nb_w) ||
        !parse_safetensors_offset(fd_s, ks[li], off_s, nb_s)) {
      close_owned_fds();
      return false;
    }
    const uint64_t num_rows = Config::ENGRAM_NUM_EMBED[li];
    if (nb_w < num_rows * Config::ENGRAM_HEAD_DIM ||
        nb_s < num_rows * (Config::ENGRAM_HEAD_DIM / 32)) {
      close_owned_fds();
      return false;
    }
    tables_[li] = TableDisk{};
    tables_[li].fd_w = fd_w;
    tables_[li].off_w = off_w;
    tables_[li].fd_s = fd_s;
    tables_[li].off_s = off_s;
    tables_[li].num_rows = num_rows;
    tables_[li].is_lm4 = false;
    tables_[li].valid = true;
  }
  is_lm4_ = false;
  return true;
}

bool EngramReader::load_meta_and_start(const std::string& meta_bin_path, size_t lru_cache_mib) {
  std::ifstream f(meta_bin_path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "[Engram] meta file not found: %s (Engram disabled until generated)\n",
                 meta_bin_path.c_str());
    return false;
  }
  uint32_t magic = 0, vocab = 0;
  f.read(reinterpret_cast<char*>(&magic), 4);
  f.read(reinterpret_cast<char*>(&vocab), 4);
  f.read(reinterpret_cast<char*>(&pad_id_), 4);
  if (magic != 0x454E4731u || vocab != Config::VOCAB_SIZE) {
    throw std::runtime_error("Engram meta magic/vocab mismatch");
  }
  token_map_.resize(vocab);
  f.read(reinterpret_cast<char*>(token_map_.data()),
         static_cast<std::streamsize>(vocab * sizeof(int32_t)));
  f.read(reinterpret_cast<char*>(primes_), sizeof(primes_));
  f.read(reinterpret_cast<char*>(offsets_), sizeof(offsets_));
  f.read(reinterpret_cast<char*>(mult_), sizeof(mult_));
  if (!f) throw std::runtime_error("Engram meta truncated");

  stat_hits_.store(0, std::memory_order_relaxed);
  stat_misses_.store(0, std::memory_order_relaxed);
  stat_dedups_.store(0, std::memory_order_relaxed);
  stat_nowait_.store(0, std::memory_order_relaxed);
  stat_uring_.store(0, std::memory_order_relaxed);
  stat_wtinylfu_promotes_.store(0, std::memory_order_relaxed);
  stat_wtinylfu_rejects_.store(0, std::memory_order_relaxed);
  uring_dontcache_[0] = uring_dontcache_[1] = true;
  dedup_gen_[0] = dedup_gen_[1] = 0;

  par_max_n_ = kParallelMaxN;
  if (const char* env = std::getenv("DSV41_ENGRAM_PAR_MAX_N")) {
    if (env[0] != '\0') {
      char* end = nullptr;
      errno = 0;
      long v = std::strtol(env, &end, 10);
      if (errno == 0 && end != env && *end == '\0' && v >= 0 && v <= INT_MAX) {
        par_max_n_ = static_cast<int>(v);
      } else {
        std::fprintf(stderr,
                     "[Engram] ignoring invalid DSV41_ENGRAM_PAR_MAX_N='%s' (using %d)\n",
                     env, par_max_n_);
      }
    }
  }

  {
    const char* se = std::getenv("DSV41_ENGRAM_SORT");
    const bool sort_on = (se && *se && std::atoi(se) != 0);
    bounce_slot_bytes_ = sort_on ? kDirectBounceSlotBytesCoal : kDirectBounceSlotBytesDirect;
  }
  init_lru(lru_cache_mib);
  stop_ = false;
  l14_deferred_ = false;
  req_gen_[0] = req_gen_[1] = 0;
  done_gen_[0] = done_gen_[1] = 0;
  worker_ready_[0] = worker_ready_[1] = false;
  worker_err_[0].clear();
  worker_err_[1].clear();
  try {
    worker_[0] = std::thread(&EngramReader::worker_loop, this, 0);
    worker_[1] = std::thread(&EngramReader::worker_loop, this, 1);
  } catch (...) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_req_[0].notify_all();
    cv_req_[1].notify_all();
    for (int li = 0; li < 2; ++li) {
      if (worker_[li].joinable()) worker_[li].join();
    }
    free_lru();
    throw;
  }
  // Wait for both workers to initialize io_uring on their own threads (required by IORING_SETUP_SINGLE_ISSUER)
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return worker_ready_[0] && worker_ready_[1]; });
  }

  init_sub_pool();
  ready_ = true;
  const uint64_t total_lru_cap = static_cast<uint64_t>(lru_[0].cap) + static_cast<uint64_t>(lru_[1].cap);
  const double total_lru_mib = static_cast<double>(lru_[0].data_bytes + lru_[1].data_bytes) / (1024.0 * 1024.0);
  const double total_lru_all_mib = static_cast<double>(lru_total_bytes(0) + lru_total_bytes(1)) / (1024.0 * 1024.0);
  const bool any_packed = lru_[0].packed_lm4 || lru_[1].packed_lm4;
  const bool any_wtiny = lru_[0].use_wtinylfu || lru_[1].use_wtinylfu;
  std::fprintf(stderr,
               "[Engram] initialized (%s, 2 SSD tables, rows=[%llu,%llu], pad_id=%d, O(1) %s %s=%llu rows / %.1f MiB data (%.1f MiB incl. meta, cap=%zu MiB) [L1=%u(w=%u),L14=%u(w=%u)], io_uring=[%d,%d], fixed=[%d,%d], bounce=%zuB/slot, workers=2, sub_rings=%d, par_max_n=%d)\n",
               is_lm4_ ? "LM4_G32_FP16 144B/row" : "FP8_E4M3+E8M0 264B/row",
               static_cast<unsigned long long>(tables_[0].num_rows),
               static_cast<unsigned long long>(tables_[1].num_rows),
               pad_id_,
               any_packed ? "LM4-packed" : "BF16",
               any_wtiny ? "W-TinyLFU" : "LRU",
               static_cast<unsigned long long>(total_lru_cap), total_lru_mib, total_lru_all_mib, lru_cache_mib,
               lru_[0].cap, lru_[0].win_cap, lru_[1].cap, lru_[1].win_cap,
               static_cast<int>(uring_[0].ok), static_cast<int>(uring_[1].ok),
               static_cast<int>(worker_fixed_ok_[0]), static_cast<int>(worker_fixed_ok_[1]),
               bounce_slot_bytes_, io_sub_threads_, par_max_n_);
  return true;
}

#ifdef DSV41_HAS_CHECKPOINT_INDEX
bool EngramReader::init(const CheckpointIndex& ckpt, const std::string& meta_bin_path,
                        size_t lru_cache_mib) {
  shutdown();
  ready_ = false;
  is_lm4_ = false;
  init_luts();

  for (int li = 0; li < 2; ++li) {
    int lid = Config::ENGRAM_LAYER_IDS[li];
    char kw[64], ks[64];
    std::snprintf(kw, sizeof(kw), "layers.%d.engram.embed.weight", lid);
    std::snprintf(ks, sizeof(ks), "layers.%d.engram.embed.scale", lid);
    const TensorLoc* tw = ckpt.find(kw);
    const TensorLoc* ts = ckpt.find(ks);
    if (!tw || !ts) return false;
    tables_[li] = TableDisk{};
    tables_[li].fd_w = ckpt.shard(tw->shard_idx).fd_buffered;
    tables_[li].off_w = tw->abs_offset;
    tables_[li].fd_s = ckpt.shard(ts->shard_idx).fd_buffered;
    tables_[li].off_s = ts->abs_offset;
    ::posix_fadvise(tables_[li].fd_w, 0, 0, POSIX_FADV_RANDOM);
    ::posix_fadvise(tables_[li].fd_s, 0, 0, POSIX_FADV_RANDOM);
    tables_[li].num_rows = Config::ENGRAM_NUM_EMBED[li];
    tables_[li].is_lm4 = false;
    tables_[li].valid = true;
  }

  return load_meta_and_start(meta_bin_path, lru_cache_mib);
}
#endif

bool EngramReader::init_dir(const std::string& model_dir, const std::string& meta_bin_path,
                            size_t lru_cache_mib) {
  shutdown();
  ready_ = false;
  init_luts();

  if (!try_open_lm4_dir(model_dir) && !try_open_fp8_dir(model_dir)) {
    std::fprintf(stderr, "[Engram] neither LM4_G32_FP16 nor FP8 Engram tables available in %s\n",
                 model_dir.c_str());
    return false;
  }

  try {
    if (!load_meta_and_start(meta_bin_path, lru_cache_mib)) {
      close_owned_fds();
      return false;
    }
  } catch (...) {
    close_owned_fds();
    throw;
  }
  return true;
}

void EngramReader::shutdown() {
  if (worker_[0].joinable() || worker_[1].joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_req_[0].notify_all();
    cv_req_[1].notify_all();
    for (int li = 0; li < 2; ++li) {
      if (worker_[li].joinable()) worker_[li].join();
    }
  }
  const uint64_t hits = stat_hits_.load(std::memory_order_relaxed);
  const uint64_t misses = stat_misses_.load(std::memory_order_relaxed);
  const uint64_t dedups = stat_dedups_.load(std::memory_order_relaxed);
  const uint64_t nowait = stat_nowait_.load(std::memory_order_relaxed);
  const uint64_t uring_ops = stat_uring_.load(std::memory_order_relaxed);
  const uint64_t wt_prom = stat_wtinylfu_promotes_.load(std::memory_order_relaxed);
  const uint64_t wt_rej = stat_wtinylfu_rejects_.load(std::memory_order_relaxed);
  const uint64_t tot = hits + misses + dedups;
  if (ready_ && tot > 0) {
    std::fprintf(stderr,
                 "[Engram] stats: hits=%llu dedup=%llu misses=%llu (hit+dedup=%.1f%%, nowait=%llu, uring=%llu, wtinylfu_prom=%llu, wtinylfu_rej=%llu)\n",
                 static_cast<unsigned long long>(hits),
                 static_cast<unsigned long long>(dedups),
                 static_cast<unsigned long long>(misses),
                 100.0 * static_cast<double>(hits + dedups) / static_cast<double>(tot),
                 static_cast<unsigned long long>(nowait),
                 static_cast<unsigned long long>(uring_ops),
                 static_cast<unsigned long long>(wt_prom),
                 static_cast<unsigned long long>(wt_rej));
  }
  free_uring(0);
  free_uring(1);
  for (int li = 0; li < 2; ++li) {
    if (worker_bounce_[li]) { ::free(worker_bounce_[li]); worker_bounce_[li] = nullptr; }
    worker_fixed_ok_[li] = false;
    worker_fixed_fd0_[li] = -1;
    worker_fixed_fd1_[li] = -1;
  }
  stop_sub_pool();
  free_lru();
  close_owned_fds();
  ready_ = false;
}

int64_t EngramReader::compress_token(int32_t tid) const {
  if (tid == Config::IMAGE_TOKEN_ID) return -1;
  return (tid >= 0 && tid < static_cast<int32_t>(token_map_.size()))
             ? static_cast<int64_t>(token_map_[tid])
             : static_cast<int64_t>(pad_id_);
}

std::array<int64_t, 4> EngramReader::current_tail4() const {
  std::array<int64_t, 4> out{-1, -1, -1, -1};
  const int sz = static_cast<int>(history_.size());
  for (int s = 0; s < 4; ++s) {
    int idx = sz - 1 - s;
    out[static_cast<size_t>(s)] = (idx >= 0) ? history_[static_cast<size_t>(idx)] : -1;
  }
  return out;
}

void EngramReader::push_tokens(const int32_t* tokens, int n) {
  if (!ready_) return;
  for (int i = 0; i < n; ++i) {
    history_.push_back(compress_token(tokens[i]));
  }
}

void EngramReader::read_layer_rows(int li, int n, int hist_len, bool batch_mode, bool solo, bool prefetch_only) {
  constexpr int kCols = Config::ENGRAM_HASH_COLS; // 24
  constexpr int kDim = Config::ENGRAM_HEAD_DIM;   // 256
  constexpr int kScBytes = kDim / 32;             // 8
  if (n <= 0) {
    if (!prefetch_only) {
      used_direct_[li] = false;
      stage_bf16_[li].clear();
    }
    return;
  }
  if (prefetch_only && lru_[li].cap == 0) return;
  const size_t total = static_cast<size_t>(n) * kCols;
  uint16_t* out_base = nullptr;
  if (!prefetch_only) {
    const size_t need_elems = total * kDim;
    if (direct_dst_[li] != nullptr && need_elems <= direct_cap_[li]) {
      out_base = direct_dst_[li];
      used_direct_[li] = true;
    } else {
      stage_bf16_[li].resize(need_elems);
      out_base = stage_bf16_[li].data();
      used_direct_[li] = false;
    }
  }
  auto& row_ids = row_ids_buf_[li];
  row_ids.resize(total);
  const auto& tb = tables_[li];
  if (!tb.valid) throw std::runtime_error("Engram table not initialized");

  // 1. Compute all row indices (lookback stops at start-of-seq OR any DEAD = -1 image token)
  for (int j = 0; j < n; ++j) {
    int p = hist_len - n + j;
    uint64_t rolling = 0;
    bool blocked = false;
    for (int shift = 0; shift < Config::ENGRAM_MAX_NGRAM; ++shift) {
      int64_t raw = -1;
      if (batch_mode) {
        raw = snap_batch_tails_[static_cast<size_t>(j)][static_cast<size_t>(shift)];
        if (raw == -1) blocked = true;
      } else {
        raw = (p >= shift) ? snap_hist_[static_cast<size_t>(p - shift)] : -1;
        if (p < shift || raw == -1) blocked = true;
      }
      int64_t tok = blocked ? pad_id_ : raw;
      uint64_t prod = static_cast<uint64_t>(tok) * mult_[li][shift];
      rolling = (shift == 0) ? prod : (rolling ^ prod);
      if (shift == 0) continue;
      for (int h = 0; h < Config::ENGRAM_N_HEADS; ++h) {
        int col = (shift - 1) * Config::ENGRAM_N_HEADS + h;
        uint64_t rid = (rolling % primes_[li][col]) + offsets_[li][col];
        if (rid >= tb.num_rows) {
          throw std::runtime_error("Engram row_id out of bounds");
        }
        row_ids[static_cast<size_t>(j) * kCols + static_cast<size_t>(col)] = rid;
      }
    }
  }

  // 2. Disjoint per-layer O(1) Hot-Row BF16 LRU probe + flat generation-stamped dedup
  struct MissItem {
    uint64_t row_id;
    size_t first_pos;
  };
  std::vector<MissItem> misses;
  std::vector<std::pair<size_t, uint32_t>> dup_copies; // (dst_pos, miss_idx)
  misses.reserve(std::min<size_t>(total, 512));

  size_t need_ht = 1024;
  while (need_ht < total * 2) need_ht <<= 1;
  auto& d_keys = dedup_keys_[li];
  auto& d_vals = dedup_vals_[li];
  auto& d_tags = dedup_tags_[li];
  if (d_tags.size() < need_ht) {
    d_keys.resize(need_ht);
    d_vals.resize(need_ht);
    d_tags.assign(need_ht, 0u);
    dedup_gen_[li] = 1u;
  } else {
    dedup_gen_[li]++;
    if (dedup_gen_[li] == 0u) {
      std::fill(d_tags.begin(), d_tags.end(), 0u);
      dedup_gen_[li] = 1u;
    }
  }
  const uint32_t d_gen = dedup_gen_[li];
  const uint32_t d_mask = static_cast<uint32_t>(d_tags.size() - 1);

  uint64_t local_hits = 0;
  uint64_t local_dedups = 0;
  uint64_t local_misses = 0;

  const bool packed_lru = lru_[li].packed_lm4;
  const bool use_wtinylfu = lru_[li].use_wtinylfu;
  const bool par_hits = (!prefetch_only && total >= (packed_lru ? 1024u : 4096u) && io_sub_threads_ > 1);
  std::vector<HitCopy> hit_copies;
  if (par_hits) hit_copies.reserve(total);
  const size_t pf_miss_cap = prefetch_only ? static_cast<size_t>(lru_[li].cap) : total;
  for (size_t idx = 0; idx < total; ++idx) {
    uint64_t r = row_ids[idx];
    const uint8_t* cached = lru_lookup_touch(li, r);
    if (cached) {
      if (!prefetch_only) {
        if (par_hits) {
          hit_copies.push_back({idx, cached});
        } else if (packed_lru) {
          decode_lm4_row_bf16(cached, out_base + idx * kDim);
        } else {
          std::memcpy(out_base + idx * kDim, cached, kDim * sizeof(uint16_t));
        }
      }
      local_hits++;
    } else {
      uint32_t h = static_cast<uint32_t>(mix64(r)) & d_mask;
      while (d_tags[h] == d_gen && d_keys[h] != r) {
        h = (h + 1u) & d_mask;
      }
      if (d_tags[h] == d_gen) {
        if (!prefetch_only) dup_copies.emplace_back(idx, d_vals[h]);
        local_dedups++;
      } else if (misses.size() < pf_miss_cap) {
        uint32_t mi = static_cast<uint32_t>(misses.size());
        d_tags[h] = d_gen;
        d_keys[h] = r;
        d_vals[h] = mi;
        misses.push_back({r, idx});
        local_misses++;
      }
    }
  }

  if (!prefetch_only) {
    stat_hits_.fetch_add(local_hits, std::memory_order_relaxed);
    stat_dedups_.fetch_add(local_dedups, std::memory_order_relaxed);
    stat_misses_.fetch_add(local_misses, std::memory_order_relaxed);
  }

  if (!hit_copies.empty()) {
    const size_t par_thresh = packed_lru ? 1024u : 4096u;
    if (hit_copies.size() >= par_thresh && io_sub_threads_ > 1) {
      run_sub_parallel(io_sub_threads_, /*mode=*/2, false, nullptr, 0,
                       nullptr, nullptr, nullptr, out_base, hit_copies.data(), hit_copies.size(),
                       packed_lru);
    } else if (packed_lru) {
      for (const auto& hc : hit_copies) {
        decode_lm4_row_bf16(hc.src, out_base + hc.dst_pos * kDim);
      }
    } else {
      for (const auto& hc : hit_copies) {
        std::memcpy(out_base + hc.dst_pos * kDim, hc.src, kDim * sizeof(uint16_t));
      }
    }
  }

  const size_t nm = misses.size();
  if (nm == 0) return;

  // 3. Build cold SSD read ops:
  //    - LM4_G32_FP16: 1 contiguous 144 B read per row
  //    - FP8_E4M3+E8M0: 2 reads per row (256 B weight + 8 B scale)

  auto& raw_w = raw_w_buf_[li];
  auto& raw_s = raw_s_buf_[li];
  std::vector<ReadOp> cold_ops;
  if (tb.is_lm4) {
    raw_w.resize(nm * kLm4RowBytes);
    cold_ops.reserve(nm);
    for (size_t i = 0; i < nm; ++i) {
      uint64_t r = misses[i].row_id;
      cold_ops.push_back({tb.fd_w, raw_w.data() + i * kLm4RowBytes,
                          static_cast<uint32_t>(kLm4RowBytes), r * kLm4RowBytes});
    }
  } else {
    raw_w.resize(nm * kDim);
    raw_s.resize(nm * kScBytes);
    cold_ops.reserve(nm * 2);
    for (size_t i = 0; i < nm; ++i) {
      uint64_t r = misses[i].row_id;
      cold_ops.push_back({tb.fd_w, raw_w.data() + i * kDim,
                          static_cast<uint32_t>(kDim), tb.off_w + r * kDim});
      cold_ops.push_back({tb.fd_s, raw_s.data() + i * kScBytes,
                          static_cast<uint32_t>(kScBytes), tb.off_s + r * kScBytes});
    }
  }

  // 4. On DRAMless HMB NVMe (Lexar NQ790), sorting LBAs collapses NAND-channel parallelism (157 vs 276 KIOPS)
  //    Only sort+coalesce when buffered I/O or explicitly requested via DSV41_ENGRAM_SORT=1.
  static const bool env_prof_eng = []() {
    const char* e = std::getenv("DSV41_PROFILE");
    return e && *e && std::atoi(e) != 0;
  }();
  static const bool env_sort_eng = []() {
    const char* e = std::getenv("DSV41_ENGRAM_SORT");
    return e && *e && std::atoi(e) != 0;
  }();
  const bool do_sort = cold_ops.size() >= 64 && (!tb.is_direct || env_sort_eng);
  const auto ep_t0 = env_prof_eng ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (do_sort) {
    std::sort(cold_ops.begin(), cold_ops.end(), [](const ReadOp& a, const ReadOp& b) {
      if (a.fd != b.fd) return a.fd < b.fd;
      return a.off < b.off;
    });
  }
  std::vector<ReadOp> coal_ops;
  std::vector<uint8_t> coal_buf;
  struct CoalCopy { size_t src_off; uint8_t* dst; uint32_t len; };
  std::vector<CoalCopy> coal_copies;
  std::vector<std::pair<size_t, size_t>> coal_op_offs;
  const bool do_coal = (tb.is_lm4 && do_sort);
  if (do_coal) {
    constexpr uint64_t kMaxSpan = 8192u; // merge same/adjacent 4K NVMe pages into 1 io_uring read
    coal_ops.reserve(cold_ops.size());
    coal_copies.reserve(cold_ops.size());
    size_t total_buf = 0;
    size_t i = 0;
    while (i < cold_ops.size()) {
      size_t j = i + 1;
      const uint64_t base = cold_ops[i].off;
      uint64_t end = base + cold_ops[i].len;
      while (j < cold_ops.size() && cold_ops[j].fd == cold_ops[i].fd &&
             (cold_ops[j].off + cold_ops[j].len) - base <= kMaxSpan) {
        uint64_t ne = cold_ops[j].off + cold_ops[j].len;
        if (ne > end) end = ne;
        ++j;
      }
      if (j == i + 1) {
        coal_ops.push_back(cold_ops[i]);
      } else {
        const size_t span = static_cast<size_t>(end - base);
        const size_t buf_off = total_buf;
        total_buf += span;
        coal_ops.push_back({cold_ops[i].fd, nullptr,
                            static_cast<uint32_t>(span), base});
        coal_op_offs.push_back({coal_ops.size() - 1, buf_off});
        for (size_t k = i; k < j; ++k) {
          coal_copies.push_back({buf_off + static_cast<size_t>(cold_ops[k].off - base),
                                 cold_ops[k].dst, cold_ops[k].len});
        }
      }
      i = j;
    }
    if (total_buf > 0) {
      coal_buf.resize(total_buf);
      for (const auto& po : coal_op_offs) {
        coal_ops[po.first].dst = coal_buf.data() + po.second;
      }
    }
  }
  const auto ep_t1 = env_prof_eng ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto& exec_ops = do_coal ? coal_ops : cold_ops;
  int used_rth = 1;
  if (!exec_ops.empty()) {
    NvmeIoArbiter::ScopedEngramDemand arbiter_guard(!prefetch_only ? io_arbiter_ : nullptr, io_drive_id_[li]);
    if (exec_ops.size() >= 1024 && io_sub_threads_ > 1 && io_read_threads_ > 1) {
      const int rth = (exec_ops.size() >= 2048) ? io_read_threads_ : std::min(io_read_threads_, 4);
      used_rth = rth;
      run_sub_parallel(rth, /*mode=*/0, tb.is_direct, exec_ops.data(), exec_ops.size(),
                       nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    } else {
      const uint32_t target_qd = solo ? 256u : 128u;
      exec_uring_slice(uring_[li], uring_dontcache_[li], tb.is_direct, worker_bounce_[li],
                       exec_ops.data(), exec_ops.size(), target_qd,
                       worker_fixed_ok_[li], worker_fixed_fd0_[li], worker_fixed_fd1_[li]);
    }
  }
  for (const auto& cc : coal_copies) {
    std::memcpy(cc.dst, coal_buf.data() + cc.src_off, cc.len);
  }
  const auto ep_t2 = env_prof_eng ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  // 5. Insert misses into cache + LUT-accelerated dequant to first_pos & duplicates
  if (tb.is_lm4) {
    if (packed_lru) {
      // LM4-packed cache: store raw 144 B/row directly (zero slot aliasing even if nm > win_cap),
      // and skip BF16 decode entirely for prefetch_only
      if (lru_[li].cap > 0) {
        for (size_t i = 0; i < nm; ++i) {
          uint8_t* slot_dst = lru_insert(li, misses[i].row_id);
          if (slot_dst) {
            std::memcpy(slot_dst, raw_w.data() + i * kLm4RowBytes, kLm4RowBytes);
          }
        }
      }
      if (!prefetch_only) {
        if (nm >= 1024 && io_sub_threads_ > 1) {
          std::vector<uint64_t> fpos(nm);
          for (size_t i = 0; i < nm; ++i) fpos[i] = misses[i].first_pos;
          run_sub_parallel(io_sub_threads_, /*mode=*/1, false, nullptr, 0,
                           raw_w.data(), fpos.data(), nullptr, out_base, nullptr, nm);
        } else {
          for (size_t i = 0; i < nm; ++i) {
            decode_lm4_row_bf16(raw_w.data() + i * kLm4RowBytes,
                                out_base + misses[i].first_pos * kDim);
          }
        }
      }
    } else if (nm >= 1024 && io_sub_threads_ > 1 && !use_wtinylfu &&
               (lru_[li].cap == 0 || nm <= lru_[li].cap)) {
      std::vector<uint16_t*> slot_ptrs(nm, nullptr);
      for (size_t i = 0; i < nm; ++i) {
        slot_ptrs[i] = reinterpret_cast<uint16_t*>(lru_insert(li, misses[i].row_id));
      }
      if (prefetch_only) {
        run_sub_parallel(io_sub_threads_, /*mode=*/1, false, nullptr, 0,
                         raw_w.data(), nullptr, slot_ptrs.data(), nullptr, nullptr, nm);
      } else {
        std::vector<uint64_t> fpos(nm);
        for (size_t i = 0; i < nm; ++i) fpos[i] = misses[i].first_pos;
        run_sub_parallel(io_sub_threads_, /*mode=*/1, false, nullptr, 0,
                         raw_w.data(), fpos.data(), slot_ptrs.data(), out_base, nullptr, nm);
      }
    } else {
      for (size_t i = 0; i < nm; ++i) {
        const uint8_t* raw = raw_w.data() + i * kLm4RowBytes;
        uint16_t* slot_dst = reinterpret_cast<uint16_t*>(lru_insert(li, misses[i].row_id));
        if (prefetch_only) {
          if (slot_dst) decode_lm4_row_bf16(raw, slot_dst);
        } else if (slot_dst) {
          decode_lm4_row_bf16(raw, slot_dst);
          std::memcpy(out_base + misses[i].first_pos * kDim, slot_dst, kDim * sizeof(uint16_t));
        } else {
          decode_lm4_row_bf16(raw, out_base + misses[i].first_pos * kDim);
        }
      }
    }
    if (env_prof_eng && nm >= 1024) {
      const auto ep_t3 = std::chrono::steady_clock::now();
      auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
      std::fprintf(stderr, "[ENGRAM_PROF L%d] n=%d nm=%zu sort=%d read_th=%d | sort=%.1f io=%.1f dec=%.1f ms\n",
                   li, n, nm, do_sort ? 1 : 0, used_rth, ms(ep_t0, ep_t1), ms(ep_t1, ep_t2), ms(ep_t2, ep_t3));
    }
  } else {
    for (size_t i = 0; i < nm; ++i) {
      const uint8_t* wbuf = raw_w.data() + i * kDim;
      const uint8_t* sbuf = raw_s.data() + i * kScBytes;
      uint16_t* dst = prefetch_only
                          ? reinterpret_cast<uint16_t*>(lru_insert(li, misses[i].row_id))
                          : (out_base + misses[i].first_pos * kDim);
      if (!dst) continue;
      for (int b = 0; b < kScBytes; ++b) {
        const float sc = e8m0_lut_[sbuf[b]];
        const uint8_t* wb = wbuf + b * 32;
        uint16_t* db = dst + b * 32;
        for (int k = 0; k < 32; ++k) {
          db[k] = f32_to_bf16(e4m3_lut_[wb[k]] * sc);
        }
      }
      if (!prefetch_only) {
        uint16_t* slot_dst = reinterpret_cast<uint16_t*>(lru_insert(li, misses[i].row_id));
        if (slot_dst) std::memcpy(slot_dst, dst, kDim * sizeof(uint16_t));
      }
    }
  }
  if (!prefetch_only) {
    for (const auto& dc : dup_copies) {
      const uint16_t* src = out_base + misses[dc.second].first_pos * kDim;
      std::memcpy(out_base + dc.first * kDim, src, kDim * sizeof(uint16_t));
    }
  }
}

void EngramReader::worker_loop(int li) {
  // Initialize io_uring on the owning worker thread so IORING_SETUP_SINGLE_ISSUER | DEFER_TASKRUN succeeds
  init_uring(li);
  worker_fixed_ok_[li] = false;
  worker_fixed_fd0_[li] = -1;
  worker_fixed_fd1_[li] = -1;
  if (!worker_bounce_[li]) {
    void* bptr = nullptr;
    const size_t bbytes = kDirectBounceSlots * bounce_slot_bytes_;
    if (::posix_memalign(&bptr, 4096, bbytes) == 0) {
      worker_bounce_[li] = static_cast<uint8_t*>(bptr);
      std::memset(worker_bounce_[li], 0, bbytes);
    }
  }
  if (worker_bounce_[li]) {
    register_fixed_ring(uring_[li], worker_bounce_[li], kDirectBounceSlots * bounce_slot_bytes_,
                        worker_fixed_ok_[li], worker_fixed_fd0_[li], worker_fixed_fd1_[li]);
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    worker_ready_[li] = true;
  }
  cv_done_.notify_all();
  while (true) {
    int n = 0;
    int hlen = 0;
    bool batch_mode = false;
    bool solo = false;
    bool prefetch_only = false;
    uint64_t gen = 0;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_req_[li].wait(lk, [&]() {
        return stop_ || (req_gen_[li] > done_gen_[li] && !(li == 1 && l14_deferred_));
      });
      if (stop_) return;
      gen = req_gen_[li];
      n = req_n_;
      hlen = req_hist_len_;
      batch_mode = req_batch_mode_;
      solo = req_solo_;
      prefetch_only = req_prefetch_only_;
    }
    bool wake_l0 = false;
    bool wake_l14 = false;
    try {
      read_layer_rows(li, n, hlen, batch_mode, solo, prefetch_only);
      std::lock_guard<std::mutex> lk(mu_);
      done_gen_[li] = gen;
      if (!prefetch_only) data_done_gen_[li] = gen;
      if (li == 0 && l14_deferred_) {
        l14_deferred_ = false;
        if (!stop_) {
          wake_l14 = true;
        } else {
          // Unblock any waiter on L14 if shutdown() raced before handoff.
          done_gen_[1] = req_gen_[1];
          if (!prefetch_only) data_done_gen_[1] = data_req_gen_[1];
        }
      }
      // Step 9D: Auto-chain queued next-chunk LRU prefetch as soon as BOTH real-data workers finish
      if (!prefetch_only && !stop_ && has_queued_pf_ && !l14_deferred_ &&
          done_gen_[0] == req_gen_[0] && done_gen_[1] == req_gen_[1] &&
          worker_err_[0].empty() && worker_err_[1].empty()) {
        snap_batch_tails_.swap(queued_pf_tails_);
        req_n_ = queued_pf_n_;
        req_hist_len_ = queued_pf_n_;
        has_queued_pf_ = false;
        queued_pf_n_ = 0;
        req_batch_mode_ = true;
        req_prefetch_only_ = true;
        const bool do_l14 = (lru_[1].cap > 0);
        const bool chain_l14 = do_l14 && (req_n_ >= par_max_n_);
        req_solo_ = chain_l14 || !do_l14;
        l14_deferred_ = chain_l14;
        req_gen_[0]++;
        if (do_l14) req_gen_[1]++;
        wake_l0 = true;
        wake_l14 = do_l14 && !chain_l14;
      }
    } catch (const std::exception& ex) {
      std::lock_guard<std::mutex> lk(mu_);
      worker_err_[li] = ex.what();
      done_gen_[li] = gen;
      if (!prefetch_only) data_done_gen_[li] = gen;
      if (li == 0 && l14_deferred_) {
        l14_deferred_ = false;
        if (worker_err_[1].empty()) worker_err_[1] = worker_err_[0];
        done_gen_[1] = req_gen_[1];
        if (!prefetch_only) data_done_gen_[1] = data_req_gen_[1];
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(mu_);
      worker_err_[li] = "Engram worker unknown exception";
      done_gen_[li] = gen;
      if (!prefetch_only) data_done_gen_[li] = gen;
      if (li == 0 && l14_deferred_) {
        l14_deferred_ = false;
        if (worker_err_[1].empty()) worker_err_[1] = worker_err_[0];
        done_gen_[1] = req_gen_[1];
        if (!prefetch_only) data_done_gen_[1] = data_req_gen_[1];
      }
    }
    if (wake_l0) cv_req_[0].notify_one();
    if (wake_l14) cv_req_[1].notify_one();
    cv_done_.notify_all();
  }
}

void EngramReader::start_read_async(int n) {
  start_read_span_async(static_cast<int>(history_.size()), n, -1);
}

void EngramReader::start_read_span_async(int end_hist_len, int n, int only_li) {
  if (!ready_) return;
  if (only_li < -1 || only_li > 1) {
    throw std::invalid_argument("Engram start_read_span_async: invalid only_li");
  }
  bool notify0 = false;
  bool notify1 = false;
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() {
      return done_gen_[0] == req_gen_[0] && done_gen_[1] == req_gen_[1];
    });
    if (!worker_err_[0].empty() || !worker_err_[1].empty()) {
      std::string err = !worker_err_[0].empty() ? worker_err_[0] : worker_err_[1];
      worker_err_[0].clear();
      worker_err_[1].clear();
      throw std::runtime_error(err);
    }
    snap_hist_ = history_;
    req_n_ = n;
    req_hist_len_ = std::min(end_hist_len, static_cast<int>(snap_hist_.size()));
    req_batch_mode_ = false;
    const bool chain_l14 = (only_li < 0 && n >= par_max_n_);
    req_solo_ = (only_li >= 0) || chain_l14;
    req_prefetch_only_ = false;
    has_queued_pf_ = false;
    queued_pf_n_ = 0;
    l14_deferred_ = chain_l14;
    if (only_li < 0 || only_li == 0) {
      req_gen_[0]++;
      data_req_gen_[0] = req_gen_[0];
      notify0 = true;
    }
    if (only_li < 0 || only_li == 1) {
      req_gen_[1]++;
      data_req_gen_[1] = req_gen_[1];
      notify1 = !chain_l14;
    }
  }
  if (notify0) cv_req_[0].notify_one();
  if (notify1) cv_req_[1].notify_one();
}

void EngramReader::start_read_batch_tails_async(const std::array<int64_t, 4>* tails, int B) {
  if (!ready_ || B <= 0) return;
  bool notify1 = false;
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() {
      return done_gen_[0] == req_gen_[0] && done_gen_[1] == req_gen_[1];
    });
    if (!worker_err_[0].empty() || !worker_err_[1].empty()) {
      std::string err = !worker_err_[0].empty() ? worker_err_[0] : worker_err_[1];
      worker_err_[0].clear();
      worker_err_[1].clear();
      throw std::runtime_error(err);
    }
    snap_batch_tails_.assign(tails, tails + B);
    req_n_ = B;
    req_hist_len_ = B;
    req_batch_mode_ = true;
    const bool chain_l14 = (B >= par_max_n_);
    req_solo_ = chain_l14;
    req_prefetch_only_ = false;
    has_queued_pf_ = false;
    queued_pf_n_ = 0;
    l14_deferred_ = chain_l14;
    req_gen_[0]++;
    req_gen_[1]++;
    data_req_gen_[0] = req_gen_[0];
    data_req_gen_[1] = req_gen_[1];
    notify1 = !chain_l14;
  }
  cv_req_[0].notify_one();
  if (notify1) cv_req_[1].notify_one();
}

void EngramReader::start_read_batch_layer_async(int li, const std::array<int64_t, 4>* tails, int B) {
  if (!ready_ || B <= 0 || li < 0 || li > 1) return;
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() {
      return done_gen_[0] == req_gen_[0] && done_gen_[1] == req_gen_[1];
    });
    if (!worker_err_[0].empty() || !worker_err_[1].empty()) {
      std::string err = !worker_err_[0].empty() ? worker_err_[0] : worker_err_[1];
      worker_err_[0].clear();
      worker_err_[1].clear();
      throw std::runtime_error(err);
    }
    snap_batch_tails_.assign(tails, tails + B);
    req_n_ = B;
    req_hist_len_ = B;
    req_batch_mode_ = true;
    req_solo_ = true;
    req_prefetch_only_ = false;
    has_queued_pf_ = false;
    queued_pf_n_ = 0;
    l14_deferred_ = false;
    req_gen_[li]++;
    data_req_gen_[li] = req_gen_[li];
  }
  cv_req_[li].notify_one();
}

bool EngramReader::prefetch_layer_hint(int li, const std::array<int64_t, 4>* tails, int B) {
  if (!ready_ || !tails || B <= 0 || li < 0 || li > 1) return false;
  if (lru_[li].cap == 0) return false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ || l14_deferred_ ||
        done_gen_[0] != req_gen_[0] || done_gen_[1] != req_gen_[1] ||
        !worker_err_[0].empty() || !worker_err_[1].empty()) {
      return false;
    }
    snap_batch_tails_.assign(tails, tails + B);
    req_n_ = B;
    req_hist_len_ = B;
    req_batch_mode_ = true;
    req_prefetch_only_ = true;
    req_solo_ = true;
    l14_deferred_ = false;
    req_gen_[li]++;
  }
  cv_req_[li].notify_one();
  return true;
}

void EngramReader::prefetch_hint(const std::array<int64_t, 4>* tails, int B) {
  if (!ready_ || !tails || B <= 0) return;
  bool notify1 = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ || l14_deferred_ ||
        done_gen_[0] != req_gen_[0] || done_gen_[1] != req_gen_[1] ||
        !worker_err_[0].empty() || !worker_err_[1].empty()) {
      return;
    }
    snap_batch_tails_.assign(tails, tails + B);
    req_n_ = B;
    req_hist_len_ = B;
    req_batch_mode_ = true;
    req_prefetch_only_ = true;
    const bool chain_l14 = (B >= par_max_n_);
    req_solo_ = chain_l14;
    l14_deferred_ = chain_l14;
    req_gen_[0]++;
    req_gen_[1]++;
    notify1 = !chain_l14;
  }
  cv_req_[0].notify_one();
  if (notify1) cv_req_[1].notify_one();
}

void EngramReader::queue_next_prefetch(const std::array<int64_t, 4>* tails, int B) {
  if (!ready_ || !tails || B <= 0) return;
  bool notify0 = false;
  bool notify1 = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ || !worker_err_[0].empty() || !worker_err_[1].empty()) return;
    if (!l14_deferred_ && done_gen_[0] == req_gen_[0] && done_gen_[1] == req_gen_[1]) {
      snap_batch_tails_.assign(tails, tails + B);
      req_n_ = B;
      req_hist_len_ = B;
      has_queued_pf_ = false;
      queued_pf_n_ = 0;
      req_batch_mode_ = true;
      req_prefetch_only_ = true;
      const bool do_l14 = (lru_[1].cap > 0);
      const bool chain_l14 = do_l14 && (B >= par_max_n_);
      req_solo_ = chain_l14 || !do_l14;
      l14_deferred_ = chain_l14;
      req_gen_[0]++;
      if (do_l14) req_gen_[1]++;
      notify0 = true;
      notify1 = do_l14 && !chain_l14;
    } else {
      queued_pf_tails_.assign(tails, tails + B);
      queued_pf_n_ = B;
      has_queued_pf_ = true;
    }
  }
  if (notify0) cv_req_[0].notify_one();
  if (notify1) cv_req_[1].notify_one();
}

void EngramReader::shrink_staging() {
  if (!ready_) return;
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&]() {
    return done_gen_[0] == req_gen_[0] && done_gen_[1] == req_gen_[1];
  });
  for (int li = 0; li < 2; ++li) {
    if (stage_bf16_[li].capacity() > 262144) {
      std::vector<uint16_t>().swap(stage_bf16_[li]);
    }
    if (raw_w_buf_[li].capacity() > 1048576) std::vector<uint8_t>().swap(raw_w_buf_[li]);
    if (raw_s_buf_[li].capacity() > 262144) std::vector<uint8_t>().swap(raw_s_buf_[li]);
    if (row_ids_buf_[li].capacity() > 262144) std::vector<uint64_t>().swap(row_ids_buf_[li]);
    if (dedup_tags_[li].capacity() > 16384) {
      std::vector<uint64_t>().swap(dedup_keys_[li]);
      std::vector<uint32_t>().swap(dedup_vals_[li]);
      std::vector<uint32_t>().swap(dedup_tags_[li]);
      dedup_gen_[li] = 0;
    }
  }
}

void EngramReader::set_direct_outputs(uint16_t* l1_dst, size_t l1_cap_elems,
                                      uint16_t* l14_dst, size_t l14_cap_elems) {
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&]() {
    return done_gen_[0] == req_gen_[0] && done_gen_[1] == req_gen_[1];
  });
  direct_dst_[0] = l1_dst;
  direct_cap_[0] = l1_cap_elems;
  direct_dst_[1] = l14_dst;
  direct_cap_[1] = l14_cap_elems;
  if (l1_dst && stage_bf16_[0].capacity() > 0) std::vector<uint16_t>().swap(stage_bf16_[0]);
  if (l14_dst && stage_bf16_[1].capacity() > 0) std::vector<uint16_t>().swap(stage_bf16_[1]);
}

bool EngramReader::is_idle() const {
  if (!ready_) return true;
  std::lock_guard<std::mutex> lk(mu_);
  return done_gen_[0] == req_gen_[0] && done_gen_[1] == req_gen_[1];
}

void EngramReader::wait_idle() {
  if (!ready_) return;
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&]() {
    return done_gen_[0] == req_gen_[0] && done_gen_[1] == req_gen_[1];
  });
}

const std::vector<uint16_t>& EngramReader::wait_and_get(int li) {
  if (li < 0 || li > 1) {
    throw std::invalid_argument("Engram wait_and_get: invalid layer index");
  }
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&]() { return data_done_gen_[li] == data_req_gen_[li]; });
  if (!worker_err_[li].empty()) {
    std::string err = worker_err_[li];
    worker_err_[li].clear();
    throw std::runtime_error(err);
  }
  return stage_bf16_[li];
}

}  // namespace dsv41
