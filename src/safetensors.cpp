#include "safetensors.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

namespace fs = std::filesystem;

namespace htr {

namespace {

struct JsonCursor {
  const char* p;
  const char* end;

  void skip_ws() {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
  }
  void expect(char c) {
    skip_ws();
    if (p >= end || *p != c) throw std::runtime_error(std::string("JSON expected '") + c + "'");
    ++p;
  }
  std::string parse_string() {
    skip_ws();
    expect('"');
    std::string out;
    while (p < end && *p != '"') {
      if (*p == '\\') {
        ++p;
        if (p >= end) throw std::runtime_error("JSON unterminated escape");
        out.push_back(*p++);
      } else {
        out.push_back(*p++);
      }
    }
    expect('"');
    return out;
  }
  int64_t parse_int() {
    skip_ws();
    bool neg = false;
    if (p < end && *p == '-') { neg = true; ++p; }
    int64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
    return neg ? -v : v;
  }
  void skip_value() {
    skip_ws();
    if (p >= end) return;
    if (*p == '"') {
      (void)parse_string();
    } else if (*p == '{') {
      ++p; skip_ws();
      if (p < end && *p == '}') { ++p; return; }
      while (p < end) {
        (void)parse_string(); expect(':'); skip_value(); skip_ws();
        if (p < end && *p == ',') { ++p; continue; }
        expect('}'); break;
      }
    } else if (*p == '[') {
      ++p; skip_ws();
      if (p < end && *p == ']') { ++p; return; }
      while (p < end) {
        skip_value(); skip_ws();
        if (p < end && *p == ',') { ++p; continue; }
        expect(']'); break;
      }
    } else {
      while (p < end && *p != ',' && *p != '}' && *p != ']' &&
             *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
    }
  }
};

}  // namespace

ShardedSafetensors::~ShardedSafetensors() { close_all(); }

ShardedSafetensors::ShardedSafetensors(ShardedSafetensors&& o) noexcept
    : shard_paths_(std::move(o.shard_paths_)),
      shard_fds_(std::move(o.shard_fds_)),
      tensors_(std::move(o.tensors_)),
      total_bytes_(o.total_bytes_) {
  o.shard_fds_.clear();
  o.total_bytes_ = 0;
}

ShardedSafetensors& ShardedSafetensors::operator=(ShardedSafetensors&& o) noexcept {
  if (this != &o) {
    close_all();
    shard_paths_ = std::move(o.shard_paths_);
    shard_fds_ = std::move(o.shard_fds_);
    tensors_ = std::move(o.tensors_);
    total_bytes_ = o.total_bytes_;
    o.shard_fds_.clear();
    o.total_bytes_ = 0;
  }
  return *this;
}

void ShardedSafetensors::close_all() {
  for (int fd : shard_fds_) {
    if (fd >= 0) ::close(fd);
  }
  shard_fds_.clear();
}

void ShardedSafetensors::parse_shard_header(uint32_t shard_idx,
                                            const std::string& filepath) {
  int fd = ::open(filepath.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("Failed to open safetensors shard: " + filepath);
  shard_fds_[shard_idx] = fd;

  uint64_t hdr_len = 0;
  if (::pread(fd, &hdr_len, 8, 0) != 8) {
    throw std::runtime_error("Failed to read 8B header length: " + filepath);
  }
  if (hdr_len == 0 || hdr_len > (256ULL << 20)) {
    throw std::runtime_error("Invalid safetensors header length in " + filepath);
  }
  std::string hdr(hdr_len, '\0');
  ssize_t got = 0;
  while (static_cast<uint64_t>(got) < hdr_len) {
    ssize_t n = ::pread(fd, hdr.data() + got, hdr_len - got, 8 + got);
    if (n <= 0) throw std::runtime_error("Short read on safetensors header: " + filepath);
    got += n;
  }

  const uint64_t data_base = 8ULL + hdr_len;
  JsonCursor c{hdr.data(), hdr.data() + hdr.size()};
  c.expect('{');
  c.skip_ws();
  if (c.p < c.end && *c.p == '}') return;
  while (c.p < c.end) {
    std::string key = c.parse_string();
    c.expect(':');
    if (key == "__metadata__") {
      c.skip_value();
    } else {
      TensorEntry e;
      e.name = key;
      e.shard_idx = shard_idx;
      uint64_t off0 = 0, off1 = 0;
      c.expect('{');
      c.skip_ws();
      while (c.p < c.end && *c.p != '}') {
        std::string fld = c.parse_string();
        c.expect(':');
        if (fld == "dtype") {
          e.dtype = c.parse_string();
        } else if (fld == "shape") {
          c.expect('['); c.skip_ws();
          if (c.p < c.end && *c.p != ']') {
            while (true) {
              e.shape.push_back(c.parse_int());
              c.skip_ws();
              if (c.p < c.end && *c.p == ',') { ++c.p; continue; }
              break;
            }
          }
          c.expect(']');
        } else if (fld == "data_offsets") {
          c.expect('[');
          off0 = static_cast<uint64_t>(c.parse_int());
          c.expect(',');
          off1 = static_cast<uint64_t>(c.parse_int());
          c.expect(']');
        } else {
          c.skip_value();
        }
        c.skip_ws();
        if (c.p < c.end && *c.p == ',') { ++c.p; continue; }
      }
      c.expect('}');
      e.file_offset = data_base + off0;
      e.nbytes = (off1 >= off0) ? (off1 - off0) : 0;
      total_bytes_ += e.nbytes;
      tensors_.emplace(std::move(key), std::move(e));
    }
    c.skip_ws();
    if (c.p < c.end && *c.p == ',') { ++c.p; continue; }
    break;
  }
}

ShardedSafetensors ShardedSafetensors::open(const std::string& path) {
  ShardedSafetensors st;
  fs::path p(path);
  if (fs::is_regular_file(p)) {
    st.shard_paths_.push_back(p.string());
  } else if (fs::is_directory(p)) {
    for (const auto& entry : fs::directory_iterator(p)) {
      if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
        st.shard_paths_.push_back(entry.path().string());
      }
    }
    std::sort(st.shard_paths_.begin(), st.shard_paths_.end());
  } else {
    throw std::runtime_error("Safetensors path not found: " + path);
  }
  if (st.shard_paths_.empty()) {
    throw std::runtime_error("No .safetensors files in: " + path);
  }
  st.shard_fds_.assign(st.shard_paths_.size(), -1);
  for (uint32_t i = 0; i < static_cast<uint32_t>(st.shard_paths_.size()); ++i) {
    st.parse_shard_header(i, st.shard_paths_[i]);
  }
  return st;
}

const TensorEntry* ShardedSafetensors::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return (it == tensors_.end()) ? nullptr : &it->second;
}

void ShardedSafetensors::read_tensor(const TensorEntry& e, void* dst,
                                     size_t max_bytes) const {
  if (e.nbytes > max_bytes) {
    throw std::runtime_error("Buffer too small for tensor " + e.name);
  }
  int fd = shard_fds_.at(e.shard_idx);
  uint8_t* out = static_cast<uint8_t*>(dst);
  uint64_t done = 0;
  while (done < e.nbytes) {
    ssize_t n = ::pread(fd, out + done, e.nbytes - done,
                        static_cast<off_t>(e.file_offset + done));
    if (n <= 0) throw std::runtime_error("Short pread on tensor " + e.name);
    done += static_cast<uint64_t>(n);
  }
}

}  // namespace htr
