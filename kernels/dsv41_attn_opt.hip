// Step 10B: Optimized standalone gfx1151 attention + carry-ring kernels (separate HSACO; never modifies dsv41_ops.hsaco).
// 1. k_sparse_attn_mqa_wmma_v2      : B_K=32 fused 2-tile online softmax + fused in-reg fwd Q-RoPE + NT Q-load + early -1 skip + pure BF16 out
// 2. k_sparse_attn_mqa_wmma_v2_bk16 : B_K=16 sibling (same fused Q-RoPE + NT Q-load + early -1 skip + pure BF16 out) for A/B comparison
// 3. k_snapshot_carry_ring          : 1-launch batched compressor carry ring snapshot (replaces 64-128 host copy_d2d dispatches)

#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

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

struct FragPack { u32x4 lo, hi; };

}  // namespace

// Pure BF16 output (NO FP8 AQ), NT Q loads, fused in-reg fwd Q-RoPE when rope_dim == -64,
// early WG-uniform -1 tile skip, and B_K=32 fused 2-tile online softmax (65,152 B <= 65,536 B LDS).
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 8)))
void k_sparse_attn_mqa_wmma_v2(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv,
    const uint8_t* __restrict__ comp_kv,
    const int32_t* __restrict__ comp_idxs,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int win_size, int win_is_ring, int win_base_pos, int n_comp_sel,
    int H, int D, int rope_dim, int start_pos,
    float scale, int out_stride, int q_stride) {
  (void)H;
  (void)D;
  constexpr int kD = 512;
  const bool do_q_rope = (rope_dim < 0);
  const int rdim = do_q_rope ? -rope_dim : rope_dim;

  // Total LDS = 33,280 + 16,640 + 9,216 + 5,120 + 896 = 65,152 B <= 65,536 B
  // Every u32x4 row stride is a multiple of 16 B (1040, 1056, 144, 80).
  __shared__ struct {
    union {
      struct {
        __align__(16) struct {
          uint32_t v[16][16];
          uint32_t pad[4];
        } s_v_xor[2][16];                         // 33,280 B (2 sub-tiles of V)
        union {
          __align__(16) uint16_t s_k_row[16][520]; // 16,640 B (aliased with s_s)
          __align__(16) float    s_s[4][4][256];   // 16,384 B
        } ks;
        __align__(16) float    s_scores32[64][36]; //  9,216 B (144 B/row, 16 B aligned)
        __align__(16) uint16_t s_p32[64][40];      //  5,120 B (80 B/row, 16 B aligned)
      } mm;
      __align__(16) uint16_t ep_u16[32][528];      // 33,792 B (aliased over dead mm)
    } u;
    float   s_m[64];
    float   s_l[64];
    float   s_alpha[64];
    int32_t s_cid[32];
  } smem;

  const int h0 = blockIdx.x * 64;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int m_grp = wave >> 2;
  const int d_grp = wave & 3;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int pos = start_pos + t;
  const int d_wave = d_grp * 128;
  const int mh0 = m_grp * 16;

  // 1. Load Q[16x128] via NT loads (bypass 32 MiB MALL so comp_kv/win_kv stay resident)
  //    + fused in-register forward Q-RoPE from [max_seq_len, 32] FP32 cos_tab/sin_tab.
  const uint16_t* q_tok = q_bf16 + static_cast<size_t>(t) * q_stride;
  const uint16_t* q_row = q_tok + static_cast<size_t>(h0 + mh0 + lane16) * kD + d_wave;
  const bool do_reg_q_rope = (do_q_rope && rdim == 64 && d_grp == 3);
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

  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2e = scale * kLog2E;

  const int w_begin = max(win_is_ring ? 0 : win_base_pos, pos - win_size + 1);
  const int w_total = pos - w_begin + 1;
  const int win_mask = win_size - 1;
  const int n_win_tiles = (w_total + 15) >> 4;
  const bool has_comp = (comp_kv != nullptr && comp_idxs != nullptr && n_comp_sel > 0);
  const int n_comp_tiles = has_comp ? ((n_comp_sel + 15) >> 4) : 0;
  const int total_tiles = n_win_tiles + n_comp_tiles;
  constexpr size_t slot_bytes = 288;
  const int32_t* cids = has_comp ? (comp_idxs + static_cast<size_t>(t) * n_comp_sel) : nullptr;

  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  const int kp_ld    = wave >> 1;                // 0..7 (uniform SGPR)
  const int dh_ld    = wave & 1;                 // 0..1 (uniform SGPR)
  const int blk16_ld = (dh_ld << 4) | lane16;    // 0..31
  const int row_ld   = (kp_ld << 1) | l_half;    // 0..15
  const int d_blk32_w = blk16_ld >> 1;
  const int log_c_w   = ((blk16_ld & 1) << 1) | (kp_ld >> 2);
  const int dw_in_c_w = kp_ld & 3;
  const int din_base  = l_half << 3;
  const int v_swiz_rd = (lane16 >> 1) & 3;

  // 2. Paired B_K=32 Loop (1 softmax + 1 o_acc rescale per 32 keys)
#pragma unroll 1
  for (int tile_p = 0; tile_p < total_tiles; tile_p += 2) {
    int sub_valid[2] = {0, 0};

    // Pre-scan BOTH sub-tiles for WG-uniform early -1 skip BEFORE any KV load / unpack / barrier
    for (int sub = 0; sub < 2; ++sub) {
      const int tile_i = tile_p + sub;
      if (tile_i >= total_tiles) {
        if (tid < 16) smem.s_cid[sub * 16 + tid] = -1;
        continue;
      }
      const bool is_w = (tile_i < n_win_tiles);
      const int base = is_w ? (tile_i * 16) : ((tile_i - n_win_tiles) * 16);
      const int cnt  = is_w ? min(16, w_total - base) : min(16, n_comp_sel - base);
      if (is_w) {
        sub_valid[sub] = (cnt > 0) ? 1 : 0;
      } else {
        // Uniform scalar check across lane16: use warp vote then store to s_cid in sub-tile load
        // Wait: all 512 threads must agree on sub_valid[sub] -> check via tid < 16? Easier: wave 0 checks?
        // Actually every thread reads cids[base + lane16] (L1/K$ hit), so __any is identical across ALL 16 waves
        const int cid_chk = (lane16 < cnt) ? cids[base + lane16] : -1;
        sub_valid[sub] = __any(cid_chk >= 0) ? 1 : 0;
        if (!sub_valid[sub] && tid < 16) smem.s_cid[sub * 16 + tid] = -1;
      }
    }
    if (!sub_valid[0] && !sub_valid[1]) continue;

    // Load + QK^T + 4-way reduce for each valid sub-tile
    for (int sub = 0; sub < 2; ++sub) {
      if (!sub_valid[sub]) continue;
      const int tile_i = tile_p + sub;
      const bool is_w = (tile_i < n_win_tiles);
      const int base = is_w ? (tile_i * 16) : ((tile_i - n_win_tiles) * 16);
      const int cnt  = is_w ? min(16, w_total - base) : min(16, n_comp_sel - base);

      uint32_t own[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      if (is_w) {
        if (dh_ld == 0 && lane16 == 0) smem.s_cid[sub * 16 + row_ld] = (row_ld < cnt) ? 1 : -1;
        if (row_ld < cnt) {
          const int p0 = w_begin + base + row_ld;
          const int sl0 = win_is_ring ? (p0 & win_mask) : (p0 - win_base_pos);
          const u32x4* wp = reinterpret_cast<const u32x4*>(win_kv + static_cast<size_t>(sl0) * kD + blk16_ld * 16);
          u32x4 w0 = wp[0], w1 = wp[1];
          own[0] = w0[0]; own[1] = w0[1]; own[2] = w0[2]; own[3] = w0[3];
          own[4] = w1[0]; own[5] = w1[1]; own[6] = w1[2]; own[7] = w1[3];
        }
      } else {
        const int cid = (row_ld < cnt) ? cids[base + row_ld] : -1;
        if (dh_ld == 0 && lane16 == 0) smem.s_cid[sub * 16 + row_ld] = cid;
        if (cid >= 0) {
          const uint8_t* sp = comp_kv + static_cast<size_t>(cid) * slot_bytes;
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

      // QK^T into private f32x8 s_acc (reads s_k_row cleanly before barrier)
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

      // Now s_k_row is dead -> write s_s in the aliased union
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        smem.u.mm.ks.s_s[m_grp][d_grp][(e * 2 + l_half) * 16 + lane16] = s_acc[e];
      }
      asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

      // Reduce 4 d_grp partials into s_scores32[sh][sub*16 + lane16]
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

    // Fused 32-key Online Softmax (1 exp2f pass, 1 o_acc rescale for BOTH tiles)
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

  // 3. Finalize + Pure BF16 NT Store (ZERO FP8 AQ)
  if (tid < 64) {
    const float sink_v = attn_sink[h0 + tid] * kLog2E;
    const float cur_m = smem.s_m[tid];
    const float final_m = fmaxf(cur_m, sink_v);
    const float alpha = (cur_m > -1e29f) ? exp2f(cur_m - final_m) : 0.0f;
    const float denom = smem.s_l[tid] * alpha + exp2f(sink_v - final_m);
    smem.s_alpha[tid] = alpha * fast_rcp(denom);
  }
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  const size_t t_base = static_cast<size_t>(t) * out_stride;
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
      const int h_loc = idx >> 6; // 0..31
      const int c8    = idx & 63; // 0..63 (x8 BF16 = 512)
      u32x4 v = *reinterpret_cast<const u32x4*>(&smem.u.ep_u16[h_loc][c8 * 8]);
      u32x4* dst = reinterpret_cast<u32x4*>(out_bf16 + t_base + static_cast<size_t>(h0 + hp * 32 + h_loc) * kD) + c8;
      __builtin_nontemporal_store(v, dst);
    }
  }
}

// B_K=16 sibling (same fused Q-RoPE + NT Q-load + early -1 skip + pure BF16 out, lower LDS = 53,056 B, 4 barriers/tile)
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 8)))
void k_sparse_attn_mqa_wmma_v2_bk16(
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ win_kv,
    const uint8_t* __restrict__ comp_kv,
    const int32_t* __restrict__ comp_idxs,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int win_size, int win_is_ring, int win_base_pos, int n_comp_sel,
    int H, int D, int rope_dim, int start_pos,
    float scale, int out_stride, int q_stride) {
  (void)H;
  (void)D;
  constexpr int kD = 512;
  const bool do_q_rope = (rope_dim < 0);
  const int rdim = do_q_rope ? -rope_dim : rope_dim;

  __shared__ struct {
    union {
      struct {
        __align__(16) uint16_t s_k_row[16][520];
        __align__(16) struct {
          uint32_t v[16][16];
          uint32_t pad[4];
        } s_v_xor[16];
        __align__(16) float    s_s[4][4][256];
        __align__(16) uint16_t s_p[64][24];   // 48 B/row (16 B aligned)
      } mm;
      __align__(16) uint16_t ep_u16[32][528];
    } u;
    float   s_m[64];
    float   s_l[64];
    float   s_alpha[64];
    int32_t s_cid[16];
  } smem;

  const int h0 = blockIdx.x * 64;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int m_grp = wave >> 2;
  const int d_grp = wave & 3;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int l_half = lane >> 4;
  const int pos = start_pos + t;
  const int d_wave = d_grp * 128;
  const int mh0 = m_grp * 16;

  const uint16_t* q_tok = q_bf16 + static_cast<size_t>(t) * q_stride;
  const uint16_t* q_row = q_tok + static_cast<size_t>(h0 + mh0 + lane16) * kD + d_wave;
  const bool do_reg_q_rope = (do_q_rope && rdim == 64 && d_grp == 3);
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

  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2e = scale * kLog2E;

  const int w_begin = max(win_is_ring ? 0 : win_base_pos, pos - win_size + 1);
  const int w_total = pos - w_begin + 1;
  const int win_mask = win_size - 1;
  const int n_win_tiles = (w_total + 15) >> 4;
  const bool has_comp = (comp_kv != nullptr && comp_idxs != nullptr && n_comp_sel > 0);
  const int n_comp_tiles = has_comp ? ((n_comp_sel + 15) >> 4) : 0;
  const int total_tiles = n_win_tiles + n_comp_tiles;
  constexpr size_t slot_bytes = 288;
  const int32_t* cids = has_comp ? (comp_idxs + static_cast<size_t>(t) * n_comp_sel) : nullptr;

  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  const int kp_ld     = wave >> 1;
  const int dh_ld     = wave & 1;
  const int blk16_ld  = (dh_ld << 4) | lane16;
  const int row_ld    = (kp_ld << 1) | l_half;
  const int d_blk32_w = blk16_ld >> 1;
  const int log_c_w   = ((blk16_ld & 1) << 1) | (kp_ld >> 2);
  const int dw_in_c_w = kp_ld & 3;
  const int din_base  = l_half << 3;
  const int v_swiz_rd = (lane16 >> 1) & 3;

#pragma unroll 1
  for (int tile_i = 0; tile_i < total_tiles; ++tile_i) {
    const bool is_w = (tile_i < n_win_tiles);
    const int base = is_w ? (tile_i * 16) : ((tile_i - n_win_tiles) * 16);
    const int cnt  = is_w ? min(16, w_total - base) : min(16, n_comp_sel - base);
    if (!is_w) {
      const int cid_chk = (lane16 < cnt) ? cids[base + lane16] : -1;
      if (!__any(cid_chk >= 0)) continue;
    }
    {
      uint32_t own[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      if (is_w) {
        if (dh_ld == 0 && lane16 == 0) smem.s_cid[row_ld] = (row_ld < cnt) ? 1 : -1;
        if (row_ld < cnt) {
          const int p0 = w_begin + base + row_ld;
          const int sl0 = win_is_ring ? (p0 & win_mask) : (p0 - win_base_pos);
          const u32x4* wp = reinterpret_cast<const u32x4*>(win_kv + static_cast<size_t>(sl0) * kD + blk16_ld * 16);
          u32x4 w0 = wp[0], w1 = wp[1];
          own[0] = w0[0]; own[1] = w0[1]; own[2] = w0[2]; own[3] = w0[3];
          own[4] = w1[0]; own[5] = w1[1]; own[6] = w1[2]; own[7] = w1[3];
        }
      } else {
        const int cid = (row_ld < cnt) ? cids[base + row_ld] : -1;
        if (dh_ld == 0 && lane16 == 0) smem.s_cid[row_ld] = cid;
        if (cid >= 0) {
          const uint8_t* sp = comp_kv + static_cast<size_t>(cid) * slot_bytes;
          const uint2 pk = reinterpret_cast<const uint2*>(sp)[blk16_ld];
          const float sf = e4m3_u8_to_f32(sp[(kD >> 1) + blk16_ld]);
          unpack_nvfp4_16_e4m3_v2(pk, sf, own);
        }
      }
      u32x4* dst_k = reinterpret_cast<u32x4*>(&smem.u.mm.s_k_row[row_ld][blk16_ld * 16]);
      dst_k[0] = u32x4{own[0], own[1], own[2], own[3]};
      dst_k[1] = u32x4{own[4], own[5], own[6], own[7]};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t s = (l_half == 0) ? own[4 + j] : own[j];
        const uint32_t r = __shfl_xor(s, 16, 32);
        const uint32_t a = (l_half == 0) ? own[j] : r;
        const uint32_t b = (l_half == 0) ? r : own[4 + j];
        const int phys_dw = ((log_c_w ^ j) << 2) | dw_in_c_w;
        smem.u.mm.s_v_xor[d_blk32_w].v[din_base + j * 2][phys_dw]     = __builtin_amdgcn_perm(b, a, 0x05040100u);
        smem.u.mm.s_v_xor[d_blk32_w].v[din_base + j * 2 + 1][phys_dw] = __builtin_amdgcn_perm(b, a, 0x07060302u);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    {
      const u32x4* kb = reinterpret_cast<const u32x4*>(&smem.u.mm.s_k_row[lane16][d_wave]);
      f32x8 s_acc;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float z;
        asm volatile("v_mov_b32 %0, 0" : "=v"(z));
        s_acc[e] = z;
      }
#pragma unroll
      for (int di = 0; di < 8; di += 2) {
        bf16x16 k0 = __builtin_bit_cast(bf16x16, FragPack{kb[di * 2],     kb[di * 2 + 1]});
        bf16x16 k1 = __builtin_bit_cast(bf16x16, FragPack{kb[di * 2 + 2], kb[di * 2 + 3]});
        s_acc = wmma_bf16_safe_ops(q_reg[di],     k0, s_acc);
        s_acc = wmma_bf16_safe_ops(q_reg[di + 1], k1, s_acc);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        smem.u.mm.s_s[m_grp][d_grp][(e * 2 + l_half) * 16 + lane16] = s_acc[e];
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    {
      const bool k_ok = (smem.s_cid[lane16] >= 0);
#pragma unroll
      for (int hp = 0; hp < 2; ++hp) {
        const int sh = wave * 4 + hp * 2 + l_half;
        float sc = -1e30f;
        if (k_ok) {
          const int mg = sh >> 4;
          const int soff = (sh & 15) * 16 + lane16;
          sc = (smem.u.mm.s_s[mg][0][soff] + smem.u.mm.s_s[mg][1][soff] +
                smem.u.mm.s_s[mg][2][soff] + smem.u.mm.s_s[mg][3][soff]) * scale_log2e;
        }
        float tmax = sc;
        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 32));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 32));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 32));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 32));
        const float old_m = smem.s_m[sh];
        const float new_m = fmaxf(old_m, tmax);
        const float alpha = (old_m > -1e29f) ? exp2f(old_m - new_m) : 0.0f;
        const float p = k_ok ? exp2f(sc - new_m) : 0.0f;
        float l_add = p;
        l_add += __shfl_xor(l_add, 8, 32);
        l_add += __shfl_xor(l_add, 4, 32);
        l_add += __shfl_xor(l_add, 2, 32);
        l_add += __shfl_xor(l_add, 1, 32);
        smem.u.mm.s_p[sh][lane16] = f32_to_bf16_rne(p);
        if (lane16 == 0) {
          smem.s_m[sh] = new_m;
          smem.s_l[sh] = smem.s_l[sh] * alpha + l_add;
          smem.s_alpha[sh] = alpha;
        }
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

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
      const u32x4* pp = reinterpret_cast<const u32x4*>(&smem.u.mm.s_p[mh0 + lane16][0]);
      bf16x16 pf = __builtin_bit_cast(bf16x16, FragPack{pp[0], pp[1]});
      auto load_v_frag = [&](int di_idx) -> bf16x16 {
        const int db32 = (d_grp << 2) | (di_idx >> 1);
        const int half_c = (di_idx & 1) << 1;
        const u32x4* vp = reinterpret_cast<const u32x4*>(&smem.u.mm.s_v_xor[db32].v[lane16][0]);
        return __builtin_bit_cast(bf16x16, FragPack{vp[half_c ^ v_swiz_rd], vp[(half_c | 1) ^ v_swiz_rd]});
      };
#pragma unroll
      for (int di = 0; di < 8; di += 2) {
        bf16x16 v0 = load_v_frag(di);
        bf16x16 v1 = load_v_frag(di + 1);
        o_acc[di]     = wmma_bf16_safe_ops(pf, v0, o_acc[di]);
        o_acc[di + 1] = wmma_bf16_safe_ops(pf, v1, o_acc[di + 1]);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

  if (tid < 64) {
    const float sink_v = attn_sink[h0 + tid] * kLog2E;
    const float cur_m = smem.s_m[tid];
    const float final_m = fmaxf(cur_m, sink_v);
    const float alpha = (cur_m > -1e29f) ? exp2f(cur_m - final_m) : 0.0f;
    const float denom = smem.s_l[tid] * alpha + exp2f(sink_v - final_m);
    smem.s_alpha[tid] = alpha * fast_rcp(denom);
  }
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  const size_t t_base = static_cast<size_t>(t) * out_stride;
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

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void k_snapshot_carry_ring(
    float* __restrict__ ring_kv,
    float* __restrict__ ring_sc,
    const float* __restrict__ src_kv,
    const float* __restrict__ src_sc,
    int t_begin, int T, int start_pos, int HD, int ring_slots_mask) {
  const int tid = threadIdx.x;
  const int p_first = start_pos + t_begin;
  const int t0 = t_begin + (p_first & 1);
  for (int t = t0; t < T; t += 2) {
    const int rslot = ((start_pos + t) >> 1) & ring_slots_mask;
    const size_t src_off = static_cast<size_t>(t) * HD;
    const size_t dst_off = static_cast<size_t>(rslot) * HD;
    for (int i = tid; i < HD; i += 256) {
      ring_kv[dst_off + i] = src_kv[src_off + i];
      ring_sc[dst_off + i] = src_sc[src_off + i];
    }
  }
}
