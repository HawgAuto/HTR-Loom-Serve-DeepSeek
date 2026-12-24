// DeepSeek-V4.1 vision tower (ViT + 3x3 aligner) kernels for gfx1151.
// Zero LUTs: 2D RoPE cos/sin computed on-the-fly in registers.
// Pairs with Dsv41OpsHrx::bf16_linear (WMMA) and Dsv41OpsHrx::rmsnorm.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}

__device__ __forceinline__ float wave_sum_f32(float v) {
  v += __shfl_xor(v, 16, 32);
  v += __shfl_xor(v, 8, 32);
  v += __shfl_xor(v, 4, 32);
  v += __shfl_xor(v, 2, 32);
  v += __shfl_xor(v, 1, 32);
  return v;
}

}  // namespace

// 1. In-place row-wise BF16 bias add: y[n, c] = bf16(f32(y[n, c]) + f32(bias[c]))
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void k_vision_add_bias_bf16(
    uint16_t* __restrict__ y,
    const uint16_t* __restrict__ bias,
    int N, int C) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = N * C;
  if (idx >= total) return;
  const int c = idx % C;
  y[idx] = f32_to_bf16_rne(bf16_to_f32(y[idx]) + bf16_to_f32(bias[c]));
}

// 2. In-place BF16 residual add: x[i] = bf16(f32(x[i]) + f32(sub[i]))
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void k_vision_add_residual_bf16(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ sub,
    int total) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total) return;
  x[idx] = f32_to_bf16_rne(bf16_to_f32(x[idx]) + bf16_to_f32(sub[idx]));
}

// 3. Fused QKV bias + split [N, 3*D] -> Q/K/V [H, N, HD] + table-free 2D RoPE on Q and K.
// Matches inference/vision.py:
//   rope_dim = HD/2 = 32; inv_freq[k] = theta^(-2k/32) for k=0..15.
//   freqs[0..15]  = ph * inv_freq[0..15]
//   freqs[16..31] = pw * inv_freq[0..15]
//   x1, x2 = x[0..31], x[32..63]; out = [x1*cos - x2*sin, x2*cos + x1*sin]
// Grid: (n_patches, H, 1), Block: (32, 1, 1) — lane j handles pair (j, j + 32) for HD=64.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32)))
void k_vision_qkv_2drope_bf16(
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ bias,
    int n_h, int n_w, int H, int HD, float theta) {
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int j = threadIdx.x;  // 0..31 (HD=64 -> half=32)
  const int N = n_h * n_w;
  const int half = HD >> 1;
  if (p >= N || h >= H || j >= half) return;

  const int D = H * HD;
  const int ph = p / n_w;
  const int pw = p - ph * n_w;
  const int freq_idx = (j < (half >> 1)) ? j : (j - (half >> 1));
  const float pos = static_cast<float>((j < (half >> 1)) ? ph : pw);
  const float inv_freq = powf(theta, -static_cast<float>(2 * freq_idx) / static_cast<float>(half));
  const float ang = pos * inv_freq;
  float s, c;
  sincosf(ang, &s, &c);

  const size_t row_base = static_cast<size_t>(p) * static_cast<size_t>(3 * D);
  const int c0 = h * HD + j;
  const int c1 = c0 + half;

  const float q0 = bf16_to_f32(qkv[row_base + c0]) + bf16_to_f32(bias[c0]);
  const float q1 = bf16_to_f32(qkv[row_base + c1]) + bf16_to_f32(bias[c1]);
  const float k0 = bf16_to_f32(qkv[row_base + D + c0]) + bf16_to_f32(bias[D + c0]);
  const float k1 = bf16_to_f32(qkv[row_base + D + c1]) + bf16_to_f32(bias[D + c1]);
  const float v0 = bf16_to_f32(qkv[row_base + 2 * D + c0]) + bf16_to_f32(bias[2 * D + c0]);
  const float v1 = bf16_to_f32(qkv[row_base + 2 * D + c1]) + bf16_to_f32(bias[2 * D + c1]);

  const size_t dst_base = (static_cast<size_t>(h) * static_cast<size_t>(N) + static_cast<size_t>(p)) * static_cast<size_t>(HD);
  q_out[dst_base + j]        = f32_to_bf16_rne(q0 * c - q1 * s);
  q_out[dst_base + j + half] = f32_to_bf16_rne(q1 * c + q0 * s);
  k_out[dst_base + j]        = f32_to_bf16_rne(k0 * c - k1 * s);
  k_out[dst_base + j + half] = f32_to_bf16_rne(k1 * c + k0 * s);
  v_out[dst_base + j]        = f32_to_bf16_rne(v0);
  v_out[dst_base + j + half] = f32_to_bf16_rne(v1);
}

// 4. Full bidirectional online-softmax FlashAttention for ViT (H=16, HD=64).
// Q, K, V: [H, N, 64] BF16. Output: [N, H*64] BF16 directly (zero transpose!).
// Grid: ((N + 7) / 8, H, 1), Block: (256, 1, 1) -> 8 waves, 1 wave per query row, shared BK=32 K/V LDS tiles.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void k_vision_sdpa_bidir_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ q_in,
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    int N, int H, float scale) {
  constexpr int HD = 64;
  constexpr int BK = 32;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31 -> handles dims (lane, lane + 32)
  const int q_idx = blockIdx.x * 8 + wave;
  const int h = blockIdx.y;

  __shared__ uint16_t smem_k[BK][HD];
  __shared__ uint16_t smem_v[BK][HD];

  const size_t head_base = static_cast<size_t>(h) * static_cast<size_t>(N) * HD;
  float q0 = 0.0f, q1 = 0.0f;
  if (q_idx < N) {
    const size_t q_off = head_base + static_cast<size_t>(q_idx) * HD;
    q0 = bf16_to_f32(q_in[q_off + lane]) * scale;
    q1 = bf16_to_f32(q_in[q_off + lane + 32]) * scale;
  }

  float m_i = -1e30f;
  float l_i = 0.0f;
  float o0 = 0.0f, o1 = 0.0f;

  for (int kb = 0; kb < N; kb += BK) {
    // Cooperative load of BK x 64 K and V into LDS (256 threads x 8 elems = 2048 elems).
    for (int e = tid; e < BK * HD; e += 256) {
      const int kr = e >> 6;
      const int kc = e & 63;
      const int gkr = kb + kr;
      if (gkr < N) {
        const size_t kv_off = head_base + static_cast<size_t>(gkr) * HD + kc;
        smem_k[kr][kc] = k_in[kv_off];
        smem_v[kr][kc] = v_in[kv_off];
      } else {
        smem_k[kr][kc] = 0;
        smem_v[kr][kc] = 0;
      }
    }
    __syncthreads();

    if (q_idx < N) {
      const int k_lim = (kb + BK <= N) ? BK : (N - kb);
      for (int kr = 0; kr < k_lim; ++kr) {
        const float k0 = bf16_to_f32(smem_k[kr][lane]);
        const float k1 = bf16_to_f32(smem_k[kr][lane + 32]);
        const float score = wave_sum_f32(q0 * k0 + q1 * k1);
        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        o0 = o0 * alpha + p * bf16_to_f32(smem_v[kr][lane]);
        o1 = o1 * alpha + p * bf16_to_f32(smem_v[kr][lane + 32]);
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  if (q_idx < N) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    const size_t out_off = static_cast<size_t>(q_idx) * static_cast<size_t>(H * HD) + static_cast<size_t>(h * HD);
    out[out_off + lane]      = f32_to_bf16_rne(o0 * inv_l);
    out[out_off + lane + 32] = f32_to_bf16_rne(o1 * inv_l);
  }
}

// 5. ViT MLP SwiGLU split: x[N, 2*I] -> y[N, I] = silu(x[:, :I]) * x[:, I:]
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void k_vision_swiglu_split_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    int N, int I) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = N * I;
  if (idx >= total) return;
  const int n = idx / I;
  const int c = idx - n * I;
  const size_t row = static_cast<size_t>(n) * static_cast<size_t>(2 * I);
  const float g = bf16_to_f32(x[row + c]);
  const float u = bf16_to_f32(x[row + I + c]);
  const float s = g / (1.0f + expf(-g));
  out[idx] = f32_to_bf16_rne(s * u);
}

// 6. Aligner 3x3 unfold: x[n_h, n_w, C] -> out[n_llm_h * n_llm_w, C * r * r]
// Exact match to PyTorch: F.unfold(F.pad(x.view(n_h,n_w,C).permute(2,0,1), (0,-n_w%r,0,-n_h%r)).unsqueeze(0), r, stride=r).squeeze(0).T
// For output token (gh, gw) and col (c * r*r + dh * r + dw): value = x[gh*r + dh, gw*r + dw, c] (0 if padded).
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void k_vision_unfold_3x3_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    int n_h, int n_w, int n_llm_h, int n_llm_w, int C, int r) {
  const int rr = r * r;
  const int out_cols = C * rr;
  const int n_tok = n_llm_h * n_llm_w;
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = n_tok * out_cols;
  if (idx >= total) return;
  const int tok = idx / out_cols;
  const int col = idx - tok * out_cols;
  const int gh = tok / n_llm_w;
  const int gw = tok - gh * n_llm_w;
  const int c = col / rr;
  const int sub = col - c * rr;
  const int dh = sub / r;
  const int dw = sub - dh * r;
  const int ih = gh * r + dh;
  const int iw = gw * r + dw;
  if (ih < n_h && iw < n_w) {
    out[idx] = x[(static_cast<size_t>(ih) * static_cast<size_t>(n_w) + static_cast<size_t>(iw)) * static_cast<size_t>(C) + c];
  } else {
    out[idx] = 0;
  }
}

// 7. In-place exact GELU + bias: y[n, c] = bf16(gelu(f32(y[n, c]) + f32(bias[c])))
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void k_vision_gelu_bias_bf16(
    uint16_t* __restrict__ y,
    const uint16_t* __restrict__ bias,
    int N, int C) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = N * C;
  if (idx >= total) return;
  const int c = idx % C;
  const float v = bf16_to_f32(y[idx]) + bf16_to_f32(bias[c]);
  const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
  y[idx] = f32_to_bf16_rne(g);
}
