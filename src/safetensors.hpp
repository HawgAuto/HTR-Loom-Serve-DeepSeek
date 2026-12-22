#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace htr {

struct TensorEntry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  uint32_t shard_idx = 0;
  uint64_t file_offset = 0;
  uint64_t nbytes = 0;
};

class ShardedSafetensors {
 public:
  ShardedSafetensors() = default;
  ~ShardedSafetensors();
  ShardedSafetensors(const ShardedSafetensors&) = delete;
  ShardedSafetensors& operator=(const ShardedSafetensors&) = delete;
  ShardedSafetensors(ShardedSafetensors&& o) noexcept;
  ShardedSafetensors& operator=(ShardedSafetensors&& o) noexcept;

  static ShardedSafetensors open(const std::string& path);

  size_t num_shards() const { return shard_paths_.size(); }
  size_t num_tensors() const { return tensors_.size(); }
  uint64_t total_payload_bytes() const { return total_bytes_; }
  const std::vector<std::string>& shard_paths() const { return shard_paths_; }

  const TensorEntry* find(const std::string& name) const;
  const std::unordered_map<std::string, TensorEntry>& all() const {
    return tensors_;
  }

  // Thread-safe zero-staging pread using persistent open shard fds.
  void read_tensor(const TensorEntry& e, void* dst, size_t max_bytes) const;

 private:
  void close_all();
  void parse_shard_header(uint32_t shard_idx, const std::string& filepath);

  std::vector<std::string> shard_paths_;
  std::vector<int> shard_fds_;
  std::unordered_map<std::string, TensorEntry> tensors_;
  uint64_t total_bytes_ = 0;
};

}  // namespace htr
