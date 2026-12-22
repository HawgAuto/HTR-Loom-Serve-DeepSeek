#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace htr {

// Lightweight bounded-memory 4-gram reverse-chain suffix matcher for zero-cost speculative drafting.
// Memory footprint: ~1.0 MiB per instance (65536-token ring + 131072-entry hash head + 65536 prev links).
// Works for both greedy (bit-exact) and T > 0 sampling (exact 0-TV Dirac rejection sampling).
class SuffixDraftMatcher {
 public:
  static constexpr uint32_t RING_CAP = 131072;
  static constexpr uint32_t RING_MASK = RING_CAP - 1;
  static constexpr uint32_t HT_CAP = 262144;
  static constexpr uint32_t HT_MASK = HT_CAP - 1;
  static constexpr int MAX_CHAIN_PROBES = 16;

  SuffixDraftMatcher()
      : tokens_(RING_CAP, -1),
        prev_(RING_CAP, -1),
        head_(HT_CAP, -1) {}

  void reset() {
    std::fill(head_.begin(), head_.end(), -1);
    len_ = 0;
  }

  void push(int32_t tok) {
    const uint32_t idx = len_ & RING_MASK;
    tokens_[idx] = tok;
    if (len_ >= 3) {
      const uint32_t h = hash4(tokens_[(len_ - 3) & RING_MASK],
                               tokens_[(len_ - 2) & RING_MASK],
                               tokens_[(len_ - 1) & RING_MASK],
                               tok);
      prev_[idx] = head_[h];
      head_[h] = static_cast<int32_t>(len_);
    } else {
      prev_[idx] = -1;
    }
    ++len_;
  }

  void push_many(const int32_t* toks, size_t n) {
    for (size_t i = 0; i < n; ++i) push(toks[i]);
  }

  // Query the most recent suffix match (preferring longer match up to 8 tokens, minimum 4-gram).
  // Returns number of drafted tokens written to out_draft (0 if no confident match).
  int propose(int K, int min_match_len, std::vector<int32_t>& out_draft, int* out_match_len = nullptr) const {
    if (out_match_len) *out_match_len = 0;
    if (len_ < 4 || K <= 0) return 0;
    const int32_t cur_end = static_cast<int32_t>(len_ - 1);
    const int32_t t0 = tokens_[(len_ - 4) & RING_MASK];
    const int32_t t1 = tokens_[(len_ - 3) & RING_MASK];
    const int32_t t2 = tokens_[(len_ - 2) & RING_MASK];
    const int32_t t3 = tokens_[(len_ - 1) & RING_MASK];
    const uint32_t h = hash4(t0, t1, t2, t3);

    const int32_t min_valid = (len_ > RING_CAP) ? static_cast<int32_t>(len_ - RING_CAP) : 0;
    int best_pos = -1;
    int best_mlen = 0;

    int32_t cand = head_[h];
    for (int p = 0; p < MAX_CHAIN_PROBES && cand >= min_valid + 3; ++p) {
      if (cand < cur_end && (cur_end - cand) >= 2) {
        if (tokens_[static_cast<uint32_t>(cand) & RING_MASK] == t3 &&
            tokens_[static_cast<uint32_t>(cand - 1) & RING_MASK] == t2 &&
            tokens_[static_cast<uint32_t>(cand - 2) & RING_MASK] == t1 &&
            tokens_[static_cast<uint32_t>(cand - 3) & RING_MASK] == t0) {
          int mlen = 4;
          const int max_ext = std::min(24, cand - min_valid);
          while (mlen < max_ext && mlen < static_cast<int>(len_) &&
                 tokens_[static_cast<uint32_t>(cand - mlen) & RING_MASK] ==
                     tokens_[static_cast<uint32_t>(cur_end - mlen) & RING_MASK]) {
            ++mlen;
          }
          // Require at least min_match_len AND at least 2 continuation tokens available
          const int avail = cur_end - cand;
          if (mlen >= min_match_len && avail >= 2 && mlen > best_mlen) {
            best_mlen = mlen;
            best_pos = cand;
            if (best_mlen >= 16) break;  // strong recent match found
          }
        }
      }
      int32_t nxt = prev_[static_cast<uint32_t>(cand) & RING_MASK];
      if (nxt >= cand) break;  // ring wrap safety
      cand = nxt;
    }

    if (best_pos < 0) return 0;
    if (out_match_len) *out_match_len = best_mlen;
    const int n_out = std::min(K, cur_end - best_pos);
    out_draft.resize(static_cast<size_t>(n_out));
    for (int i = 0; i < n_out; ++i) {
      out_draft[static_cast<size_t>(i)] =
          tokens_[static_cast<uint32_t>(best_pos + 1 + i) & RING_MASK];
    }
    return n_out;
  }

 private:
  static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ULL;
    x ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 30)) * 0x94D049BB133111EBULL;
    x ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0xD6E8FEB86659FD93ULL;
    x ^= static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0xA0761D6478BD642FULL;
    x ^= x >> 31;
    return static_cast<uint32_t>(x) & HT_MASK;
  }

  std::vector<int32_t> tokens_;
  std::vector<int32_t> prev_;
  std::vector<int32_t> head_;
  uint32_t len_ = 0;
};

}  // namespace htr
