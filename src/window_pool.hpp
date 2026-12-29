#pragma once
// Sliding-window states of recent chats, kept in RAM. Only the newest ones of a chat go to disk: when the chat goes idle,
// when they are pushed out of RAM, or at shutdown. After a crash the window is rebuilt from cached pages instead.
// Used by the scheduler thread only, apart from used_bytes().
#include "prefix_cache.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <list>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dsv41 {

struct WindowKey {
  int32_t prefix_len = 0;
  BlockHash digest;
  bool operator==(const WindowKey& o) const noexcept { return prefix_len == o.prefix_len && digest == o.digest; }
};

template <class Snapshot>
class WindowPool {
 public:
  using Clock = std::chrono::steady_clock;
  using Write = std::function<bool(const WindowKey&, const Snapshot&)>;

  void configure(size_t max_bytes, Clock::duration idle) {
    clear();
    max_bytes_ = max_bytes;
    idle_ = idle;
  }
  void set_writer(Write w) { write_ = std::move(w); }
  void clear() {
    lru_.clear();
    map_.clear();
    used_ = 0;
  }
  size_t used_bytes() const { return used_; }

  const Snapshot* get(const WindowKey& key) {
    const auto it = map_.find(key);
    if (it == map_.end()) return nullptr;
    lru_.splice(lru_.begin(), lru_, it->second);
    return &it->second->snap;
  }

  // A window that is already on disk.
  void put_saved(const WindowKey& key, Snapshot&& snap) { put(key, std::move(snap), 0, true, Clock::now()); }

  // A new window of turn `turn` (a prompt and its reply). `chain` has the hash of every block up to the window: older
  // turns that this one continues no longer need to go to disk.
  void put_new(const WindowKey& key, Snapshot&& snap, uint64_t turn, const std::vector<BlockHash>& chain,
               Clock::time_point now = Clock::now()) {
    std::unordered_set<uint64_t> older;
    for (const Entry& e : lru_) {
      const size_t b = static_cast<size_t>(e.key.prefix_len) / kPrefixBlockSize;
      if (e.unsaved && e.turn != turn && b >= 1 && b <= chain.size() && chain[b - 1] == e.key.digest) older.insert(e.turn);
    }
    for (Entry& e : lru_) {
      if (e.unsaved && older.count(e.turn)) e.unsaved = false;
    }
    put(key, std::move(snap), turn, false, now);
  }

  // When the next window is due, if any.
  std::optional<Clock::time_point> next_due() const {
    std::optional<Clock::time_point> due;
    for (const Entry& e : lru_) {
      if (e.unsaved && (!due || e.since + idle_ < *due)) due = e.since + idle_;
    }
    return due;
  }
  int write_idle(Clock::time_point now = Clock::now()) {
    return write_if([&](const Entry& e) { return e.since + idle_ <= now; });
  }
  int write_all() {
    return write_if([](const Entry&) { return true; });
  }

 private:
  struct Entry {
    WindowKey key;
    Snapshot snap;
    uint64_t turn = 0;
    bool on_disk = false;
    bool unsaved = false;  // still has to go to disk
    Clock::time_point since;
  };
  struct KeyHash {
    size_t operator()(const WindowKey& k) const noexcept {
      return static_cast<size_t>(k.digest.lo ^ (k.digest.hi * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(k.prefix_len));
    }
  };
  static size_t bytes(const Snapshot& s) { return s.data.size() + s.dspark_data.size(); }

  void put(const WindowKey& key, Snapshot&& snap, uint64_t turn, bool on_disk, Clock::time_point now) {
    const size_t n = bytes(snap);
    if (snap.num_layers <= 0 || snap.data.empty() || n > max_bytes_) return;
    const auto it = map_.find(key);
    if (it != map_.end()) {
      Entry& e = *it->second;
      if (snap.num_layers > e.snap.num_layers ||
          (snap.num_layers == e.snap.num_layers && snap.dspark_layers > e.snap.dspark_layers)) {
        used_ += n - bytes(e.snap);
        e.snap = std::move(snap);
      }
      e.on_disk |= on_disk;
      if (!on_disk) {
        e.turn = turn;
        e.since = now;
      }
      e.unsaved = !e.on_disk;
      lru_.splice(lru_.begin(), lru_, it->second);
    } else {
      lru_.push_front(Entry{key, std::move(snap), turn, on_disk, !on_disk, now});
      map_[key] = lru_.begin();
      used_ += n;
    }
    while (used_ > max_bytes_ && lru_.size() > 1) {
      Entry& e = lru_.back();
      if (e.unsaved) save(e);
      used_ -= bytes(e.snap);
      map_.erase(e.key);
      lru_.pop_back();
    }
  }
  // Tried once; without the file, the window is rebuilt when the chat comes back.
  bool save(Entry& e) {
    e.unsaved = false;
    e.on_disk = write_ && write_(e.key, e.snap);
    return e.on_disk;
  }
  template <class Pred>
  int write_if(Pred due) {
    int n = 0;
    for (Entry& e : lru_) {
      if (e.unsaved && due(e)) n += save(e);
    }
    return n;
  }

  std::list<Entry> lru_;
  std::unordered_map<WindowKey, typename std::list<Entry>::iterator, KeyHash> map_;
  size_t max_bytes_ = 0;
  std::atomic<size_t> used_{0};
  Clock::duration idle_{};
  Write write_;
};

}  // namespace dsv41
