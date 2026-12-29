#pragma once

#include <cstddef>
#include <cstdint>

namespace dsv41 {

// Exact 4 KiB-page O_DIRECT geometry for K3Plus (3.125 bpw) Wave32-SoA experts (zero padding bytes):
//   Q = 1,474,560 B (1.40625 MiB = 360 * 4096 B)
//   w13 (M=4608, N=5120, k4=12): 288 * 320 * 24 * 4 = 8,847,360 B (6Q = 2160 pages)
//   w2  (M=5120, N=2304, k4=12): 320 * 144 * 24 * 4 = 4,423,680 B (3Q = 1080 pages)
//   w2  (M=5120, N=2304, k4=16): 320 * 144 * 32 * 4 = 5,898,240 B (4Q = 1440 pages)
inline constexpr size_t K3P_DIO_ALIGN       = 4096u;
inline constexpr size_t K3P_W13_K12_BYTES   = 8847360u;
inline constexpr size_t K3P_W2_K12_BYTES    = 4423680u;
inline constexpr size_t K3P_W2_K16_BYTES    = 5898240u;
inline constexpr size_t K3P_POOL_A_BYTES    = K3P_W13_K12_BYTES + K3P_W2_K12_BYTES;  // 13,271,040 B (12.65625 MiB)
inline constexpr size_t K3P_POOL_B_BYTES    = K3P_W13_K12_BYTES + K3P_W2_K16_BYTES;  // 14,745,600 B (14.06250 MiB)

// Hard non-zero evicted-expert sentinel (Slot 0 lives at byte offset 0!).
inline constexpr uint64_t K3P_EVICTED_WORD_OFF = ~uint64_t(0);
inline constexpr uint64_t K3P_EVICTED_META_INFO = 0ULL; // k4 = 0 traps/fails loudly

#pragma pack(push, 1)
struct K3pIndexHeader {
  char magic[8];               // "HTRK3P01"
  uint32_t version;            // 1
  uint32_t num_stripes;        // 1..8
  uint32_t num_layers;         // 40
  uint32_t experts_per_layer;  // 384
  uint32_t stripe_weights[8];  // e.g., {1, 1, 0, ...}
  uint8_t layer_pool_id[64];   // 0 = Pool A (K3/K3), 1 = Pool B (K3/K4)
  uint64_t pool_a_slot_bytes;  // 13,271,040
  uint64_t pool_b_slot_bytes;  // 14,745,600
};

struct K3pExpertRec {
  uint8_t valid;       // 1 if present
  uint8_t stripe;      // drive index [0..num_stripes-1]
  uint8_t pool_id;     // 0 = Pool A, 1 = Pool B
  uint8_t w13_k4;      // 12
  uint8_t w2_k4;       // 12 or 16
  uint8_t pad[3];
  uint64_t file_off;   // 4096-aligned offset in k3p_pool{A,B}_s{stripe}.bin
  uint32_t w13_bytes;  // 8,847,360 (4096-aligned)
  uint32_t w2_bytes;   // 4,423,680 or 5,898,240 (4096-aligned)
  uint64_t w13_info;   // exact original meta[e,1] (k4 | codec<<8 | flags<<16)
  uint64_t w2_info;    // exact original meta[e,1]
  uint64_t crc64;      // FNV-1a 64-bit over [w13_soa | w2_soa]
};
#pragma pack(pop)

static_assert(sizeof(K3pExpertRec) == 48);

}  // namespace dsv41
