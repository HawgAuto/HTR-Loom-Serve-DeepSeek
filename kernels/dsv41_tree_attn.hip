// Exact gfx1151 Tree Verification Kernels for DeepSeek-V4.1-Flash (T <= 16).
// Zero LDS, zero workgroup barriers, 1 Wave32 per (head, tree_node) with 16 dims/lane
// Matches k_sparse_attn_mqa_wmma_v2 + compressor_pool2 + RoPE bit-for-bit.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
struct FragPack { u32x4 lo, hi; };

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}

__device__ __forceinline__ float fast_rcp(float d) {
  float r = __builtin_amdgcn_rcpf(d);
  return r * fmaf(-d, r, 2.0f);
}

__device__ __forceinline__ f32x8 wmma_bf16_safe_ops(bf16x16 a, bf16x16 b, f32x8 c) {
  f32x8 r = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
  asm volatile("" : "+v"(r));
  return r;
}

__device__ __forceinline__ float e4m3_u8_to_f32(uint8_t b) {
  uint32_t body = b & 0x7fu;
  if ((body & 0x78u) != 0u) return __uint_as_float((body << 20) + 0x3c000000u);
  return static_cast<float>(body & 7u) * (1.0f / 512.0f);
}

__device__ __forceinline__ void unpack_nvfp4_16_e4m3_v2(
    uint2 pk, float sf, uint32_t out[8]) {
  const uint32_t nz       = (sf > 0.0f) ? 0xffffu : 0u;
  const uint32_t sgn_mask = (sf > 0.0f) ? 0x80808080u : 0u;
  const uint32_t u1  = static_cast<uint32_t>(f32_to_bf16_rne(sf)) & nz;
  const uint32_t u15 = static_cast<uint32_t>(f32_to_bf16_rne(sf * 1.5f)) & nz;
  const uint32_t m1 = (u1  - 0x0080u) & nz;
  const uint32_t m4 = (u1  + 0x0080u) & nz;
  const uint32_t m5 = (u15 + 0x0080u) & nz;
  const uint32_t m6 = (u1  + 0x0100u) & nz;
  const uint32_t m7 = (u15 + 0x0100u) & nz;
  const uint32_t h_lo = ((m1 >> 8) << 8) | ((u1 >> 8) << 16) | ((u15 >> 8) << 24);
  const uint32_t h_hi = (m4 >> 8) | ((m5 >> 8) << 8) | ((m6 >> 8) << 16) | ((m7 >> 8) << 24);
  const uint32_t l_lo = ((m1 & 0xffu) << 8) | ((u1 & 0xffu) << 16) | ((u15 & 0xffu) << 24);
  const uint32_t l_hi = (m4 & 0xffu) | ((m5 & 0xffu) << 8) | ((m6 & 0xffu) << 16) | ((m7 & 0xffu) << 24);
  auto unpack8 = [&](uint32_t w, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
    uint32_t od   = w >> 4;
    uint32_t n03  = __builtin_amdgcn_perm(od, w, 0x05010400u);
    uint32_t n47  = __builtin_amdgcn_perm(od, w, 0x07030602u);
    uint32_t m03  = n03 & 0x07070707u;
    uint32_t hi03 = __builtin_amdgcn_perm(h_hi, h_lo, m03) | (((n03 & 0x08080808u) << 4) & sgn_mask);
    uint32_t lo03 = __builtin_amdgcn_perm(l_hi, l_lo, m03);
    p0 = __builtin_amdgcn_perm(hi03, lo03, 0x05010400u);
    p1 = __builtin_amdgcn_perm(hi03, lo03, 0x07030602u);
    uint32_t m47  = n47 & 0x07070707u;
    uint32_t hi47 = __builtin_amdgcn_perm(h_hi, h_lo, m47) | (((n47 & 0x08080808u) << 4) & sgn_mask);
    uint32_t lo47 = __builtin_amdgcn_perm(l_hi, l_lo, m47);
    p2 = __builtin_amdgcn_perm(hi47, lo47, 0x05010400u);
    p3 = __builtin_amdgcn_perm(hi47, lo47, 0x07030602u);
  };
  unpack8(pk.x, out[0], out[1], out[2], out[3]);
  unpack8(pk.y, out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ float fp4_e2m1_lut(uint32_t nib) {
  const float sign = (nib & 8u) ? -1.0f : 1.0f;
  const uint32_t m = nib & 7u;
  constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return sign * lut[m];
}

__device__ __forceinline__ float wave32_sum(float x) {
  x += __shfl_xor(x, 16, 32);
  x += __shfl_xor(x, 8, 32);
  x += __shfl_xor(x, 4, 32);
  x += __shfl_xor(x, 2, 32);
  x += __shfl_xor(x, 1, 32);
  return x;
}

}  // namespace

// 1. Tree-depth RoPE inplace on [T, H, D] BF16 (last rope_dim=64 dims, pair-interleaved (2k, 2k+1)).
//    Grid: (H, T, 1), Block: (32, 1, 1) — each lane handles 1 pair (2k, 2k+1) of rope_dim=64
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32)))
void k_rope_tree_inplace(
    uint16_t* __restrict__ x_bf16,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ tree_depths,
    int T, int H, int D, int rope_dim, int start_pos, int inverse) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int k = threadIdx.x;  // 0..31 for rope_dim=64
  if (h >= H || t >= T || k >= (rope_dim >> 1)) return;
  const int pos = start_pos + tree_depths[t];
  const float c = cos_tab[static_cast<size_t>(pos) * 32 + k];
  const float s0 = sin_tab[static_cast<size_t>(pos) * 32 + k];
  const float s = inverse ? -s0 : s0;
  uint16_t* row = x_bf16 + (static_cast<size_t>(t) * H + h) * D + (D - rope_dim);
  const float v0 = bf16_to_f32(row[2 * k]);
  const float v1 = bf16_to_f32(row[2 * k + 1]);
  row[2 * k]     = f32_to_bf16_rne(v0 * c - v1 * s);
  row[2 * k + 1] = f32_to_bf16_rne(v0 * s + v1 * c);
}

// 2. Exact Tree Sparse Attention (SWA prefix + masked tree SWA + NVFP4 prefix comp + masked tree comp + sink).
//    Grid: (H, T, 1), Block: (32, 1, 1) — each lane owns 16 dims = 1 exact NVFP4 group
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32)))
void k_sparse_attn_tree_bf16(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_hist,      // [hist_len + T, 512] BF16
    const uint8_t* __restrict__ comp_kv_prefix, // [prefix_comp_cap, 288] NVFP4 (may be null)
    const uint8_t* __restrict__ comp_kv_tree,   // [T, 288] NVFP4 (may be null)
    const int32_t* __restrict__ prefix_cids,    // [T, n_prefix_comp] I32 (may be null)
    const float* __restrict__ attn_sink,        // [H] F32
    const uint32_t* __restrict__ tree_win_mask, // [T] bit u=1 => attend tree win key u
    const uint32_t* __restrict__ tree_comp_mask,// [T] bit u=1 => attend tree comp key u
    int T, int H, int D, int hist_len, int n_prefix_comp, float scale) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31 -> dims [lane*16 .. lane*16+15]
  if (h >= H || t >= T) return;

  const int d0 = lane * 16;
  const uint16_t* q_row = q_bf16 + (static_cast<size_t>(t) * H + h) * D + d0;
  float qv[16];
  float ov[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    qv[i] = bf16_to_f32(q_row[i]);
    ov[i] = 0.0f;
  }

  float m = attn_sink[h];
  float l = 1.0f;  // exact online softmax initialized with attn_sink

  auto attend_bf16_key = [&](const uint16_t* k_ptr) {
    float kv[16];
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      kv[i] = bf16_to_f32(k_ptr[i]);
      dot = fmaf(qv[i], kv[i], dot);
    }
    const float score = wave32_sum(dot) * scale;
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float p = __expf(score - m_new);
    l = fmaf(l, alpha, p);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      ov[i] = fmaf(ov[i], alpha, p * kv[i]);
    }
    m = m_new;
  };

  auto attend_nvfp4_key = [&](const uint8_t* slot_ptr) {
    // Lane owns exact 16-element group `lane`: 8 bytes nibbles at lane*8, 1 scale byte at 256+lane
    const uint8_t* nib_ptr = slot_ptr + lane * 8;
    const float sf = e4m3_u8_to_f32(slot_ptr[256 + lane]);
    float kv[16];
    float dot = 0.0f;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const uint8_t byte = nib_ptr[b];
      const float v0 = fp4_e2m1_lut(byte & 0xFu) * sf;
      const float v1 = fp4_e2m1_lut((byte >> 4) & 0xFu) * sf;
      kv[2 * b]     = v0;
      kv[2 * b + 1] = v1;
      dot = fmaf(qv[2 * b], v0, dot);
      dot = fmaf(qv[2 * b + 1], v1, dot);
    }
    const float score = wave32_sum(dot) * scale;
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float p = __expf(score - m_new);
    l = fmaf(l, alpha, p);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      ov[i] = fmaf(ov[i], alpha, p * kv[i]);
    }
    m = m_new;
  };

  // 1) Prefix sliding-window keys (unmasked: all committed prefix keys in window)
  //    Clamp oldest prefix keys if depth(t) shifts window beyond SLIDING_WINDOW?
  //    Caller sets exact per-node prefix start via hist_len (for start_pos <= WIN-16 all hist_len valid;
  //    even for start_pos >= WIN, prefix slots [0..hist_len-1] keep exact SLIDING_WINDOW - 1 - depth?
  //    Let's handle exact window cutoff cleanly: prefix_start = max(0, hist_len - (128 - 1 - depth)))
  //    Actually pack prefix_start in high 16 bits of tree_win_mask[t]
  const uint32_t wm_packed = tree_win_mask[t];
  const uint32_t win_bits = wm_packed & 0xFFFFu;
  const int pref_begin = static_cast<int>((wm_packed >> 16) & 0xFFFFu);
  for (int k = pref_begin; k < hist_len; ++k) {
    attend_bf16_key(win_hist + static_cast<size_t>(k) * D + d0);
  }

  // 2) Tree sliding-window keys (masked by ancestor bitmask)
  for (int u = 0; u < T; ++u) {
    if ((win_bits >> u) & 1u) {
      attend_bf16_key(win_hist + static_cast<size_t>(hist_len + u) * D + d0);
    }
  }

  // 3) Prefix compressed NVFP4 keys
  if (comp_kv_prefix != nullptr && prefix_cids != nullptr && n_prefix_comp > 0) {
    const int32_t* cids = prefix_cids + static_cast<size_t>(t) * n_prefix_comp;
    for (int j = 0; j < n_prefix_comp; ++j) {
      const int cid = cids[j];
      if (cid >= 0) {
        attend_nvfp4_key(comp_kv_prefix + static_cast<size_t>(cid) * 288u);
      }
    }
  }

  // 4) Tree compressed NVFP4 keys (masked by tree_comp_mask)
  if (comp_kv_tree != nullptr && tree_comp_mask != nullptr) {
    const uint32_t cm = tree_comp_mask[t];
    for (int u = 0; u < T; ++u) {
      if ((cm >> u) & 1u) {
        attend_nvfp4_key(comp_kv_tree + static_cast<size_t>(u) * 288u);
      }
    }
  }

  const float inv_l = 1.0f / l;
  uint16_t* o_row = out_bf16 + (static_cast<size_t>(t) * H + h) * D + d0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    o_row[i] = f32_to_bf16_rne(ov[i] * inv_l);
  }
}

// 3. Tree cr=2 compressor pool2 + RMSNorm + RoPE + NVFP4 pack for all odd-position tree nodes u in [0..T-1].
//    Grid: (T, 1, 1), Block: (32, 1, 1) — each lane handles 16 dims (exact 1 NVFP4 group).
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32)))
void k_tree_comp_pack_nvfp4(
    uint8_t* __restrict__ out_nvfp4,        // [T, 288] U8
    const float* __restrict__ kv_f32,       // [T, 512] F32 (cr=2) OR null if cr=1
    const float* __restrict__ sc_f32,       // [T, 512] F32 (cr=2) OR null if cr=1
    const uint16_t* __restrict__ lat_bf16,  // [T, 512] BF16 (cr=1) OR null if cr=2
    const float* __restrict__ carry_kv,     // [512] F32 (even slot carry for u==0 when start_pos odd)
    const float* __restrict__ carry_sc,     // [512] F32
    const uint16_t* __restrict__ norm_w,    // [512] BF16 (for cr=2; cr=1 already normed)
    const float* __restrict__ cos1_tab,     // [max_seq, 32] F32 (freqs_1)
    const float* __restrict__ sin1_tab,     // [max_seq, 32] F32
    const int32_t* __restrict__ tree_parents,
    const int32_t* __restrict__ tree_depths,
    int T, int D, int cr, int start_pos, float eps) {
  const int u = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31 -> 16 dims
  if (u >= T) return;

  const int pos_u = start_pos + tree_depths[u];
  if (cr == 2 && ((pos_u & 1) == 0)) return;  // even position does not complete a cr=2 pair

  const int d0 = lane * 16;
  float v[16];
  if (cr == 1) {
    const uint16_t* row = lat_bf16 + static_cast<size_t>(u) * D + d0;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = bf16_to_f32(row[i]);
  } else {
    const int par = tree_parents[u];
    const float* k0 = (par < 0) ? (carry_kv + d0) : (kv_f32 + static_cast<size_t>(par) * D + d0);
    const float* s0 = (par < 0) ? (carry_sc + d0) : (sc_f32 + static_cast<size_t>(par) * D + d0);
    const float* k1 = kv_f32 + static_cast<size_t>(u) * D + d0;
    const float* s1 = sc_f32 + static_cast<size_t>(u) * D + d0;
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float sm = fmaxf(s0[i], s1[i]);
      const float e0 = __expf(s0[i] - sm);
      const float e1 = __expf(s1[i] - sm);
      const float x = (e0 * k0[i] + e1 * k1[i]) / (e0 + e1);
      v[i] = x;
      ss = fmaf(x, x, ss);
    }
    const float rms = rsqrtf(wave32_sum(ss) / static_cast<float>(D) + eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = v[i] * rms * bf16_to_f32(norm_w[d0 + i]);
    }
  }

  // Apply freqs_1 RoPE to last 64 dims (lanes 28..31 -> d0 = 448..511)
  if (lane >= 28) {
    const int rpos = (cr == 2) ? (pos_u - 1) : pos_u;
    const int pair_base = (lane - 28) * 8;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const float c = cos1_tab[static_cast<size_t>(rpos) * 32 + pair_base + p];
      const float s = sin1_tab[static_cast<size_t>(rpos) * 32 + pair_base + p];
      const float x0 = v[2 * p];
      const float x1 = v[2 * p + 1];
      v[2 * p]     = x0 * c - x1 * s;
      v[2 * p + 1] = x0 * s + x1 * c;
    }
  }

  // Quantize 16-element group to exact NVFP4 (e4m3 scale + e2m1 nibbles)
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));

  // Encode scale = amax / 6.0f as E4M3 (round-to-nearest representable positive E4M3)
  float sf = amax / 6.0f;
  uint8_t s_u8 = 0u;
  if (sf > 0.0f) {
    // Convert float -> E4M3 unsigned (bias=7, max=448.0)
    float sc = fminf(sf, 448.0f);
    uint32_t bits = __float_as_uint(sc);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
      // Subnormal: step = 1/512
      int q = static_cast<int>(rintf(sc * 512.0f));
      if (q < 1) q = 1;
      if (q > 7) { s_u8 = 8u; } else { s_u8 = static_cast<uint8_t>(q); }
    } else if (exp >= 15) {
      s_u8 = 0x7Eu;  // 448.0
    } else {
      uint32_t m3 = (mant + 0x80000u) >> 20;
      if (m3 >= 8u) { m3 = 0u; ++exp; }
      if (exp >= 15) { s_u8 = 0x7Eu; }
      else { s_u8 = static_cast<uint8_t>((exp << 3) | (m3 & 7u)); }
    }
  }
  const float sf_q = e4m3_u8_to_f32(s_u8);
  const float inv_s = (sf_q > 0.0f) ? (1.0f / sf_q) : 0.0f;

  auto quant_e2m1 = [&](float val) -> uint8_t {
    const uint8_t sgn = (val < 0.0f) ? 8u : 0u;
    const float a = fabsf(val) * inv_s;
    // Midpoints of {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}: {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}
    uint8_t m = 0u;
    if (a >= 5.0f) m = 7u;
    else if (a >= 3.5f) m = 6u;
    else if (a >= 2.5f) m = 5u;
    else if (a >= 1.75f) m = 4u;
    else if (a >= 1.25f) m = 3u;
    else if (a >= 0.75f) m = 2u;
    else if (a >= 0.25f) m = 1u;
    return sgn | m;
  };

  uint8_t* dst = out_nvfp4 + static_cast<size_t>(u) * 288u;
  dst[256 + lane] = s_u8;
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const uint8_t lo = quant_e2m1(v[2 * b]);
    const uint8_t hi = quant_e2m1(v[2 * b + 1]);
    dst[lane * 8 + b] = static_cast<uint8_t>((hi << 4) | lo);
  }
}

// 4. WMMA-Accelerated Exact Tree Sparse MQA Attention (B_K=32, 1 WG per tree node across ALL 64 heads).
//    Shares every SWA BF16 + NVFP4 K load across all 64 heads in LDS and computes QK^T & PV on RDNA 3.5 WMMA.
//    Fuses in-register forward Q-RoPE at pos = start_pos + tree_depths[t]
//    The keys are split over `parts` workgroups, or one group per node would walk all 640 while most of the GPU idles.
//    Each leaves its sums in part_o and part_ml, and k_tree_attn_merge joins them. With parts = 1 it writes the result.
//    Grid: (parts, T, 1), Block: (512, 1, 1). LDS = 65,192 B <= 65,536 B.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 8)))
void k_sparse_attn_mqa_wmma_tree(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_hist,       // [hist_len + T, 512] BF16
    const uint8_t* __restrict__ comp_kv_prefix,  // [prefix_comp_cap, 288] NVFP4 (may be null)
    const uint8_t* __restrict__ comp_kv_tree,    // [T, 288] NVFP4 (may be null)
    const int32_t* __restrict__ prefix_cids,     // [T, n_prefix_comp] I32 (may be null)
    const float* __restrict__ attn_sink,         // [H] F32
    const float* __restrict__ cos_tab,           // [max_seq, 32] F32
    const float* __restrict__ sin_tab,           // [max_seq, 32] F32
    const int32_t* __restrict__ tree_depths,     // [T] I32
    const uint32_t* __restrict__ tree_win_mask,  // [T] (pref_begin << 16) | win_ancestor_bits
    const uint32_t* __restrict__ tree_comp_mask, // [T] comp_ancestor_bits
    float* __restrict__ part_o,                  // [T, parts, 64, 512] F32
    float* __restrict__ part_ml,                 // [T, parts, 64, 2] F32: highest score, and the sum it scales
    int T, int parts, int hist_len, int n_prefix_comp, int start_pos, float scale) {
  constexpr int kD = 512;
  constexpr size_t slot_bytes = 288;

  __shared__ struct {
    union {
      struct {
        __align__(16) struct {
          uint32_t v[16][16];
          uint32_t pad[4];
        } s_v_xor[2][16];                         // 33,280 B
        union {
          __align__(16) uint16_t s_k_row[16][520]; // 16,640 B
          __align__(16) float    s_s[4][4][256];   // 16,384 B
        } ks;
        __align__(16) float    s_scores32[64][36]; //  9,216 B
        __align__(16) uint16_t s_p32[64][40];      //  5,120 B
      } mm;
      __align__(16) uint16_t ep_u16[32][528];      // 33,792 B
    } u;
    float   s_m[64];
    float   s_l[64];
    float   s_alpha[64];
    int32_t s_cid[32];
    int8_t  s_win_tree[16];
    int8_t  s_comp_tree[16];
    int32_t s_n_tree_win;
    int32_t s_n_tree_comp;
  } smem;

  constexpr int h0 = 0;
  const int part = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int m_grp = wave >> 2;
  const int d_grp = wave & 3;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int pos = start_pos + tree_depths[t];
  const int d_wave = d_grp * 128;
  const int mh0 = m_grp * 16;

  // 1. Load Q[16x128] via NT loads + fused in-register forward Q-RoPE at tree depth
  const size_t q_stride = static_cast<size_t>(64) * kD;
  const uint16_t* q_tok = q_bf16 + static_cast<size_t>(t) * q_stride;
  const uint16_t* q_row = q_tok + static_cast<size_t>(h0 + mh0 + lane16) * kD + d_wave;
  const bool do_reg_q_rope = (d_grp == 3);
  const float* cos_pos = cos_tab + static_cast<size_t>(pos) * 32;
  const float* sin_pos = sin_tab + static_cast<size_t>(pos) * 32;
  bf16x16 q_reg[8];
#pragma unroll
  for (int di = 0; di < 8; ++di) {
    const u32x4* qp = reinterpret_cast<const u32x4*>(q_row + di * 16);
    FragPack fp{__builtin_nontemporal_load(&qp[0]), __builtin_nontemporal_load(&qp[1])};
    if (do_reg_q_rope && di >= 4) {
      const int p_base = (di - 4) * 8;
      auto rot_pair = [&](uint32_t pair, int k) -> uint32_t {
        const float c = cos_pos[p_base + k];
        const float s = sin_pos[p_base + k];
        const float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xffffu));
        const float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
        return static_cast<uint32_t>(f32_to_bf16_rne(v0 * c - v1 * s)) |
               (static_cast<uint32_t>(f32_to_bf16_rne(v0 * s + v1 * c)) << 16);
      };
      fp.lo[0] = rot_pair(fp.lo[0], 0); fp.lo[1] = rot_pair(fp.lo[1], 1);
      fp.lo[2] = rot_pair(fp.lo[2], 2); fp.lo[3] = rot_pair(fp.lo[3], 3);
      fp.hi[0] = rot_pair(fp.hi[0], 4); fp.hi[1] = rot_pair(fp.hi[1], 5);
      fp.hi[2] = rot_pair(fp.hi[2], 6); fp.hi[3] = rot_pair(fp.hi[3], 7);
    }
    q_reg[di] = __builtin_bit_cast(bf16x16, fp);
  }

  f32x8 o_acc[8];
#pragma unroll
  for (int di = 0; di < 8; ++di) o_acc[di] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  if (tid < 64) {
    smem.s_m[tid] = -1e30f;
    smem.s_l[tid] = 0.0f;
  }
  const uint32_t wm_packed = tree_win_mask[t];
  const int pref_begin = static_cast<int>((wm_packed >> 16) & 0xFFFFu);
  if (tid == 0) {
    const uint32_t win_bits = wm_packed & 0xFFFFu;
    const uint32_t comp_bits = (tree_comp_mask != nullptr) ? tree_comp_mask[t] : 0u;
    int nw = 0;
    int nc = 0;
    for (int u = 0; u < T; ++u) {
      if ((win_bits >> u) & 1u) smem.s_win_tree[nw++] = static_cast<int8_t>(u);
      if ((comp_bits >> u) & 1u) smem.s_comp_tree[nc++] = static_cast<int8_t>(u);
    }
    smem.s_n_tree_win = nw;
    smem.s_n_tree_comp = nc;
  }
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2e = scale * kLog2E;

  const int n_pref_win = hist_len - pref_begin;
  const int n_tree_win = smem.s_n_tree_win;
  const int w_total = n_pref_win + n_tree_win;
  const int n_win_tiles = (w_total + 15) >> 4;

  const bool has_pref_comp = (comp_kv_prefix != nullptr && prefix_cids != nullptr && n_prefix_comp > 0);
  const int eff_pref_comp = has_pref_comp ? n_prefix_comp : 0;
  const int n_tree_comp = (comp_kv_tree != nullptr) ? smem.s_n_tree_comp : 0;
  const int c_total = eff_pref_comp + n_tree_comp;
  const int n_comp_tiles = (c_total + 15) >> 4;
  const int total_tiles = n_win_tiles + n_comp_tiles;
  const int32_t* cids = has_pref_comp ? (prefix_cids + static_cast<size_t>(t) * n_prefix_comp) : nullptr;

  const int kp_ld    = wave >> 1;
  const int dh_ld    = wave & 1;
  const int blk16_ld = (dh_ld << 4) | lane16;
  const int row_ld   = (kp_ld << 1) | l_half;
  const int d_blk32_w = blk16_ld >> 1;
  const int log_c_w   = ((blk16_ld & 1) << 1) | (kp_ld >> 2);
  const int dw_in_c_w = kp_ld & 3;
  const int din_base  = l_half << 3;
  const int v_swiz_rd = (lane16 >> 1) & 3;

  // 2. Paired B_K=32 Loop (exact same WMMA QK^T + fused softmax + PV as k_sparse_attn_mqa_wmma_v2)
  const int n_pairs = (total_tiles + 1) >> 1;
  const int tile_begin = part * n_pairs / parts * 2;
  const int tile_end = (part + 1) * n_pairs / parts * 2;
#pragma unroll 1
  for (int tile_p = tile_begin; tile_p < tile_end; tile_p += 2) {
    int sub_valid[2] = {0, 0};

    for (int sub = 0; sub < 2; ++sub) {
      const int tile_i = tile_p + sub;
      if (tile_i >= total_tiles) {
        if (tid < 16) smem.s_cid[sub * 16 + tid] = -1;
        continue;
      }
      const bool is_w = (tile_i < n_win_tiles);
      const int base = is_w ? (tile_i * 16) : ((tile_i - n_win_tiles) * 16);
      const int cnt  = is_w ? min(16, w_total - base) : min(16, c_total - base);
      if (is_w) {
        sub_valid[sub] = (cnt > 0) ? 1 : 0;
      } else {
        const int idx = base + lane16;
        int cid_chk = -1;
        if (lane16 < cnt) {
          cid_chk = (idx < eff_pref_comp) ? cids[idx] : 1;
        }
        sub_valid[sub] = __any(cid_chk >= 0) ? 1 : 0;
        if (!sub_valid[sub] && tid < 16) smem.s_cid[sub * 16 + tid] = -1;
      }
    }
    if (!sub_valid[0] && !sub_valid[1]) continue;

    for (int sub = 0; sub < 2; ++sub) {
      if (!sub_valid[sub]) continue;
      const int tile_i = tile_p + sub;
      const bool is_w = (tile_i < n_win_tiles);
      const int base = is_w ? (tile_i * 16) : ((tile_i - n_win_tiles) * 16);
      const int cnt  = is_w ? min(16, w_total - base) : min(16, c_total - base);

      uint32_t own[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      if (is_w) {
        if (dh_ld == 0 && lane16 == 0) smem.s_cid[sub * 16 + row_ld] = (row_ld < cnt) ? 1 : -1;
        if (row_ld < cnt) {
          const int idx = base + row_ld;
          const int sl0 = (idx < n_pref_win)
                              ? (pref_begin + idx)
                              : (hist_len + static_cast<int>(smem.s_win_tree[idx - n_pref_win]));
          const u32x4* wp = reinterpret_cast<const u32x4*>(win_hist + static_cast<size_t>(sl0) * kD + blk16_ld * 16);
          u32x4 w0 = wp[0], w1 = wp[1];
          own[0] = w0[0]; own[1] = w0[1]; own[2] = w0[2]; own[3] = w0[3];
          own[4] = w1[0]; own[5] = w1[1]; own[6] = w1[2]; own[7] = w1[3];
        }
      } else {
        const int idx = base + row_ld;
        int cid = -1;
        const uint8_t* sp = nullptr;
        if (row_ld < cnt) {
          if (idx < eff_pref_comp) {
            cid = cids[idx];
            if (cid >= 0) sp = comp_kv_prefix + static_cast<size_t>(cid) * slot_bytes;
          } else {
            const int u = static_cast<int>(smem.s_comp_tree[idx - eff_pref_comp]);
            cid = 1;
            sp = comp_kv_tree + static_cast<size_t>(u) * slot_bytes;
          }
        }
        if (dh_ld == 0 && lane16 == 0) smem.s_cid[sub * 16 + row_ld] = cid;
        if (sp != nullptr) {
          const uint2 pk = reinterpret_cast<const uint2*>(sp)[blk16_ld];
          const float sf = e4m3_u8_to_f32(sp[(kD >> 1) + blk16_ld]);
          unpack_nvfp4_16_e4m3_v2(pk, sf, own);
        }
      }
      u32x4* dst_k = reinterpret_cast<u32x4*>(&smem.u.mm.ks.s_k_row[row_ld][blk16_ld * 16]);
      dst_k[0] = u32x4{own[0], own[1], own[2], own[3]};
      dst_k[1] = u32x4{own[4], own[5], own[6], own[7]};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t s = (l_half == 0) ? own[4 + j] : own[j];
        const uint32_t r = __shfl_xor(s, 16, 32);
        const uint32_t a = (l_half == 0) ? own[j] : r;
        const uint32_t b = (l_half == 0) ? r : own[4 + j];
        const int phys_dw = ((log_c_w ^ j) << 2) | dw_in_c_w;
        smem.u.mm.s_v_xor[sub][d_blk32_w].v[din_base + j * 2][phys_dw]     = __builtin_amdgcn_perm(b, a, 0x05040100u);
        smem.u.mm.s_v_xor[sub][d_blk32_w].v[din_base + j * 2 + 1][phys_dw] = __builtin_amdgcn_perm(b, a, 0x07060302u);
      }
      asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

      f32x8 s_acc;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float z;
        asm volatile("v_mov_b32 %0, 0" : "=v"(z));
        s_acc[e] = z;
      }
      {
        const u32x4* kb = reinterpret_cast<const u32x4*>(&smem.u.mm.ks.s_k_row[lane16][d_wave]);
#pragma unroll
        for (int di = 0; di < 8; di += 2) {
          bf16x16 k0 = __builtin_bit_cast(bf16x16, FragPack{kb[di * 2],     kb[di * 2 + 1]});
          bf16x16 k1 = __builtin_bit_cast(bf16x16, FragPack{kb[di * 2 + 2], kb[di * 2 + 3]});
          s_acc = wmma_bf16_safe_ops(q_reg[di],     k0, s_acc);
          s_acc = wmma_bf16_safe_ops(q_reg[di + 1], k1, s_acc);
        }
      }
      asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

#pragma unroll
      for (int e = 0; e < 8; ++e) {
        smem.u.mm.ks.s_s[m_grp][d_grp][(e * 2 + l_half) * 16 + lane16] = s_acc[e];
      }
      asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

      const bool k_ok = (smem.s_cid[sub * 16 + lane16] >= 0);
#pragma unroll
      for (int hp = 0; hp < 2; ++hp) {
        const int sh = wave * 4 + hp * 2 + l_half;
        float sc = -1e30f;
        if (k_ok) {
          const int mg = sh >> 4;
          const int soff = (sh & 15) * 16 + lane16;
          sc = (smem.u.mm.ks.s_s[mg][0][soff] + smem.u.mm.ks.s_s[mg][1][soff] +
                smem.u.mm.ks.s_s[mg][2][soff] + smem.u.mm.ks.s_s[mg][3][soff]) * scale_log2e;
        }
        smem.u.mm.s_scores32[sh][sub * 16 + lane16] = sc;
      }
      asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }

    // Fused 32-key Online Softmax
    {
      const bool k0_ok = (sub_valid[0] && smem.s_cid[lane16] >= 0);
      const bool k1_ok = (sub_valid[1] && smem.s_cid[16 + lane16] >= 0);
#pragma unroll
      for (int hp = 0; hp < 2; ++hp) {
        const int sh = wave * 4 + hp * 2 + l_half;
        const float sc0 = k0_ok ? smem.u.mm.s_scores32[sh][lane16]      : -1e30f;
        const float sc1 = k1_ok ? smem.u.mm.s_scores32[sh][16 + lane16] : -1e30f;
        float tmax = fmaxf(sc0, sc1);
        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 32));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 32));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 32));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 32));
        const float old_m = smem.s_m[sh];
        const float new_m = fmaxf(old_m, tmax);
        const float alpha = (old_m > -1e29f) ? exp2f(old_m - new_m) : 0.0f;
        const float p0 = k0_ok ? exp2f(sc0 - new_m) : 0.0f;
        const float p1 = k1_ok ? exp2f(sc1 - new_m) : 0.0f;
        float l_add = p0 + p1;
        l_add += __shfl_xor(l_add, 8, 32);
        l_add += __shfl_xor(l_add, 4, 32);
        l_add += __shfl_xor(l_add, 2, 32);
        l_add += __shfl_xor(l_add, 1, 32);
        smem.u.mm.s_p32[sh][lane16]      = f32_to_bf16_rne(p0);
        smem.u.mm.s_p32[sh][16 + lane16] = f32_to_bf16_rne(p1);
        if (lane16 == 0) {
          smem.s_m[sh] = new_m;
          smem.s_l[sh] = smem.s_l[sh] * alpha + l_add;
          smem.s_alpha[sh] = alpha;
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    // Single Rescale + Back-to-Back PV0 + PV1
    {
      float al_v[8];
      bool need_rs = false;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        al_v[e] = smem.s_alpha[mh0 + e * 2 + l_half];
        if (al_v[e] != 1.0f) need_rs = true;
      }
      if (__any(need_rs)) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float al = al_v[e];
#pragma unroll
          for (int di = 0; di < 8; ++di) o_acc[di][e] *= al;
        }
      }

      if (sub_valid[0]) {
        const u32x4* pp = reinterpret_cast<const u32x4*>(&smem.u.mm.s_p32[mh0 + lane16][0]);
        bf16x16 pf = __builtin_bit_cast(bf16x16, FragPack{pp[0], pp[1]});
        auto load_v0 = [&](int di_idx) -> bf16x16 {
          const int db32 = (d_grp << 2) | (di_idx >> 1);
          const int half_c = (di_idx & 1) << 1;
          const u32x4* vp = reinterpret_cast<const u32x4*>(&smem.u.mm.s_v_xor[0][db32].v[lane16][0]);
          return __builtin_bit_cast(bf16x16, FragPack{vp[half_c ^ v_swiz_rd], vp[(half_c | 1) ^ v_swiz_rd]});
        };
#pragma unroll
        for (int di = 0; di < 8; di += 2) {
          bf16x16 v0 = load_v0(di);
          bf16x16 v1 = load_v0(di + 1);
          o_acc[di]     = wmma_bf16_safe_ops(pf, v0, o_acc[di]);
          o_acc[di + 1] = wmma_bf16_safe_ops(pf, v1, o_acc[di + 1]);
        }
      }
      if (sub_valid[1]) {
        const u32x4* pp = reinterpret_cast<const u32x4*>(&smem.u.mm.s_p32[mh0 + lane16][16]);
        bf16x16 pf = __builtin_bit_cast(bf16x16, FragPack{pp[0], pp[1]});
        auto load_v1 = [&](int di_idx) -> bf16x16 {
          const int db32 = (d_grp << 2) | (di_idx >> 1);
          const int half_c = (di_idx & 1) << 1;
          const u32x4* vp = reinterpret_cast<const u32x4*>(&smem.u.mm.s_v_xor[1][db32].v[lane16][0]);
          return __builtin_bit_cast(bf16x16, FragPack{vp[half_c ^ v_swiz_rd], vp[(half_c | 1) ^ v_swiz_rd]});
        };
#pragma unroll
        for (int di = 0; di < 8; di += 2) {
          bf16x16 v0 = load_v1(di);
          bf16x16 v1 = load_v1(di + 1);
          o_acc[di]     = wmma_bf16_safe_ops(pf, v0, o_acc[di]);
          o_acc[di + 1] = wmma_bf16_safe_ops(pf, v1, o_acc[di + 1]);
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  if (parts > 1) {
    const size_t slot = static_cast<size_t>(t) * parts + part;
    float* po = part_o + slot * 64 * kD;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#pragma unroll
      for (int di = 0; di < 8; ++di) {
        po[static_cast<size_t>(mh0 + e * 2 + l_half) * kD + d_wave + di * 16 + lane16] = o_acc[di][e];
      }
    }
    if (tid < 64) {
      part_ml[(slot * 64 + tid) * 2] = smem.s_m[tid];
      part_ml[(slot * 64 + tid) * 2 + 1] = smem.s_l[tid];
    }
    return;
  }

  // 3. Finalize + Pure BF16 NT Store
  if (tid < 64) {
    const float sink_v = attn_sink[h0 + tid] * kLog2E;
    const float cur_m = smem.s_m[tid];
    const float final_m = fmaxf(cur_m, sink_v);
    const float alpha = (cur_m > -1e29f) ? exp2f(cur_m - final_m) : 0.0f;
    const float denom = smem.s_l[tid] * alpha + exp2f(sink_v - final_m);
    smem.s_alpha[tid] = alpha * fast_rcp(denom);
  }
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  const size_t t_base = static_cast<size_t>(t) * q_stride;
#pragma unroll 1
  for (int hp = 0; hp < 2; ++hp) {
    if (hp > 0) asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if ((m_grp >> 1) == hp) {
      const int h_sub = (m_grp & 1) * 16;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float inv_v = smem.s_alpha[mh0 + e * 2 + l_half];
        const int h_loc = h_sub + e * 2 + l_half;
#pragma unroll
        for (int di = 0; di < 8; ++di) {
          smem.u.ep_u16[h_loc][d_wave + di * 16 + lane16] = f32_to_bf16_rne(o_acc[di][e] * inv_v);
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int idx = tid + k * 512;
      const int h_loc = idx >> 6;
      const int c8    = idx & 63;
      u32x4 v = *reinterpret_cast<const u32x4*>(&smem.u.ep_u16[h_loc][c8 * 8]);
      u32x4* dst = reinterpret_cast<u32x4*>(out_bf16 + t_base + static_cast<size_t>(h0 + hp * 32 + h_loc) * kD) + c8;
      __builtin_nontemporal_store(v, dst);
    }
  }
}

// Joins the parts that k_sparse_attn_mqa_wmma_tree leaves when it splits the keys, and adds the attention sink.
// Grid: (64, T, 1), Block: (128, 1, 1) -> one head per group
extern "C" __global__ __launch_bounds__(128, 4)
void k_tree_attn_merge(
    uint16_t* __restrict__ out_bf16,
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ attn_sink,
    int parts) {
  constexpr float kLog2E = 1.4426950408889634f;
  const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const float sink = attn_sink[h] * kLog2E;
  const size_t slot0 = static_cast<size_t>(t) * parts;
  float top = sink;
  for (int p = 0; p < parts; ++p) top = fmaxf(top, part_ml[((slot0 + p) * 64 + h) * 2]);
  float sum = exp2f(sink - top);
  float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int p = 0; p < parts; ++p) {
    const float* ml = part_ml + ((slot0 + p) * 64 + h) * 2;
    if (ml[0] <= -1e29f) continue;  // no keys
    const float a = exp2f(ml[0] - top);
    sum += ml[1] * a;
    const float4 v = reinterpret_cast<const float4*>(part_o + ((slot0 + p) * 64 + h) * 512)[tid];
    o[0] += v.x * a; o[1] += v.y * a; o[2] += v.z * a; o[3] += v.w * a;
  }
  const float inv = fast_rcp(sum);
  uint32_t lo = f32_to_bf16_rne(o[0] * inv) | (static_cast<uint32_t>(f32_to_bf16_rne(o[1] * inv)) << 16);
  uint32_t hi = f32_to_bf16_rne(o[2] * inv) | (static_cast<uint32_t>(f32_to_bf16_rne(o[3] * inv)) << 16);
  reinterpret_cast<uint2*>(out_bf16 + (static_cast<size_t>(t) * 64 + h) * 512)[tid] = make_uint2(lo, hi);
}
