#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dsv41 {

// In-place Wave32-SoA b128 repack (GM=4, GN=8, Pk in {1,2}).
// Shared identically between Dsv41Weights, dsv41_repack_htr, and HtrExpertCache fallback.
inline void repack_htr_w11_to_wave32_soa_inplace(uint32_t* data, uint32_t mt, uint32_t nt, int k4) {
  constexpr uint32_t GM = 4u, GN = 8u;
  const uint32_t W = static_cast<uint32_t>(2 * k4);
  const uint32_t Pk = ((W & 3u) == 0u) ? 1u : 2u;
  const uint32_t Wg = W * Pk;
  const uint32_t nb = Wg >> 2;
  const uint32_t mg_words = GM * nt * W;
  const uint32_t st_words = nb << 7;
  const uint32_t row_words = nt * W;
  std::vector<uint32_t> tmp(mg_words);
  for (uint32_t mg = 0; mg < mt / GM; ++mg) {
    uint32_t* base = data + static_cast<size_t>(mg) * mg_words;
    for (uint32_t ng = 0; ng < nt / (GN * Pk); ++ng) {
      uint32_t* dst = tmp.data() + static_cast<size_t>(ng) * st_words;
      const uint32_t n0 = ng * (GN * Pk);
      for (uint32_t ml = 0; ml < GM; ++ml) {
        const uint32_t* srow = base + static_cast<size_t>(ml) * row_words + static_cast<size_t>(n0) * W;
        for (uint32_t nl = 0; nl < GN; ++nl) {
          const uint32_t lane = (ml << 3) | nl;
          const uint32_t* slane = srow + static_cast<size_t>(nl) * Wg;
          for (uint32_t b = 0; b < nb; ++b) {
            std::memcpy(dst + (b << 7) + (lane << 2), slane + (b << 2), 16u);
          }
        }
      }
    }
    std::memcpy(base, tmp.data(), static_cast<size_t>(mg_words) * sizeof(uint32_t));
  }
}

// Fast 64-bit FNV-1a checksum for repack verification
inline uint64_t fnv1a_64(const void* data, size_t nbytes, uint64_t seed = 14695981039346656037ULL) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = seed;
  // Process 8 bytes at a time for speed (~4 GB/s)
  size_t i = 0;
  for (; i + 8 <= nbytes; i += 8) {
    uint64_t v = 0;
    std::memcpy(&v, p + i, 8);
    h ^= v;
    h *= 1099511628211ULL;
  }
  for (; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

}  // namespace dsv41
