#!/usr/bin/env python3
"""CPU FP64-accumulated reference generator for DeepSeek-V4.1-Flash HTR-W1.1 Phase 1 verification.

Uses HTR-W1.1 rdna24 codebook (GEN_A=0xDF6ADF, GEN_B=0x34983, matching htr/wire.py) with exact
periodic 4-step k_sched for fractional k4 in {4,5,6,7,8,10,12,14,16,20} and exact LM4_G32_FP16
row decoding for Engram SSD tables when present.

Dumps FP32 binary tensors + manifest.json for requested layers (default: 0,1,2,20) on a T=16 prompt:
  - embed.bin                      [T, 5120]
  - layer_XX_engram_out.bin        [T, 20480]  (L1, L14 when engram .lm4 present)
  - layer_XX_mhc_pre.bin           [T, 5120]
  - layer_XX_attn_out.bin          [T, 5120]
  - layer_XX_moe_out.bin           [T, 5120]
  - layer_XX_res_out.bin           [T, 20480]
  - logits.bin                     [129280]    (only with --with-logits and --max-layers 40)

Usage:
  python3 tests/gen_fp64_ref_dsv41.py \
      --model-dir models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW \
      --out-dir build/fp64_ref_dsv41 \
      --max-layers 21 \
      --dump-layers 0,1,2,20
"""
import argparse
import json
import math
import os
import struct
import sys
import numpy as np

# DeepSeek-V4.1 constants (must match src/dsv41_config.hpp)
VOCAB_SIZE = 129280
HIDDEN_SIZE = 5120
MOE_INTER_SIZE = 2304
NUM_LAYERS = 40
NUM_HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
Q_LORA_RANK = 1280
O_LORA_RANK = 1024
O_GROUPS = 8
HEADS_PER_GROUP = 8
N_ROUTED_EXPERTS = 384
TOP_K = 6
ROUTED_SCALING_FACTOR = 1.5
SWIGLU_LIMIT = 10.0
RMS_EPS = 1e-20
SLIDING_WINDOW = 128
INDEX_N_HEADS = 32
INDEX_HEAD_DIM = 128
INDEX_TOPK = 512
CANDIDATE_SOURCE_LAYER = 20
CANDIDATE_TOPK_BLOCKS = 2048
CANDIDATE_BLOCK_SIZE = 8
HC_MULT = 4
HC_DIM = HC_MULT * HIDDEN_SIZE
HC_SINKHORN_ITERS = 20
HC_EPS = 1e-6
ROPE_THETA = 10000.0
COMPRESS_ROPE_THETA = 160000.0
ORIG_MAX_POS = 65536.0
YARN_FACTOR = 16.0
YARN_BETA_FAST = 32.0
YARN_BETA_SLOW = 1.0

# HTR-W1.1 rdna24 codebook constants (matches HTR-HaloTrellis-Quantizer/htr/wire.py)
GEN_A = 0xDF6ADF
GEN_B = 0x34983
K_SCHED_TABLE = {
    4:  (1, 1, 1, 1),
    5:  (1, 1, 1, 2),
    6:  (1, 2, 1, 2),
    7:  (1, 2, 2, 2),
    8:  (2, 2, 2, 2),
    10: (2, 3, 2, 3),
    12: (3, 3, 3, 3),
    14: (3, 4, 3, 4),
    16: (4, 4, 4, 4),
    20: (5, 5, 5, 5),
}

# Optional import path for HTR-HaloTrellis-Quantizer wire.py verification
WIRE_PATH = os.environ.get("HTR_QUANTIZER_DIR", "")
if WIRE_PATH and os.path.isdir(WIRE_PATH) and WIRE_PATH not in sys.path:
    sys.path.insert(0, WIRE_PATH)


def build_rdna24_codebook_f64():
    states = np.arange(65536, dtype=np.int64)
    x = (states * GEN_A + GEN_B) & 0xFFFFFFFF
    v = ((x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)) - 510
    v = v.astype(np.float64)
    return v / np.sqrt(np.mean(v * v))


CB_F64 = build_rdna24_codebook_f64()


def build_hadamard_128_f64():
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(128.0)


H128 = build_hadamard_128_f64()


def build_fp8_luts_f64():
    e4m3 = np.zeros(256, dtype=np.float64)
    for i in range(256):
        sign = -1.0 if (i & 0x80) else 1.0
        exp = (i >> 3) & 0x0F
        mant = i & 0x07
        if exp == 0:
            e4m3[i] = sign * (mant / 512.0)
        elif exp == 15 and mant == 7:
            e4m3[i] = 0.0
        else:
            e4m3[i] = sign * math.ldexp(1.0 + mant / 8.0, exp - 7)
    e8m0 = np.zeros(256, dtype=np.float64)
    for i in range(256):
        e8m0[i] = 0.0 if i == 255 else math.ldexp(1.0, i - 127)
    return e4m3, e8m0


E4M3_LUT, E8M0_LUT = build_fp8_luts_f64()


class SafeTensorReader:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        hl = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(hl).decode("utf-8"))
        self.base = 8 + hl

    def close(self):
        self.f.close()

    def has(self, name):
        return name in self.hdr

    def read_raw(self, name):
        meta = self.hdr[name]
        off0, off1 = meta["data_offsets"]
        self.f.seek(self.base + off0)
        raw = self.f.read(off1 - off0)
        return raw, meta["dtype"], tuple(meta["shape"])

    def read_f64(self, name):
        raw, dt, shape = self.read_raw(name)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32).astype(np.float64)
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float64)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).astype(np.float64)
        raise ValueError(f"Unsupported float dtype {dt} for {name}")

    def read_u8(self, name):
        raw, dt, shape = self.read_raw(name)
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape)

    def read_u32(self, name):
        raw, dt, shape = self.read_raw(name)
        return np.frombuffer(raw, dtype=np.uint32).reshape(shape)

    def read_u64(self, name):
        raw, dt, shape = self.read_raw(name)
        return np.frombuffer(raw, dtype=np.uint64).reshape(shape)


def unpack_signs_f64(u8, n):
    bits = np.unpackbits(u8, bitorder="little")[:n]
    return np.where(bits == 0, 1.0, -1.0).astype(np.float64)


def blk_had_cols_T_f64(W):
    # Applies H128 along last axis (block size 128)
    orig = W.shape
    return (W.reshape(-1, 128) @ H128).reshape(orig)


def dequant_htr_w11_f64(qw_u32, scales_f64, su_u8, sv_u8, k4, m, n):
    """Exact FP64 dequant of HTR-W1.1 matrix [m, n] with periodic 4-step shift schedule."""
    if k4 not in K_SCHED_TABLE:
        raise ValueError(f"Unsupported k4={k4}")
    sched = K_SCHED_TABLE[k4]
    mt, nt = m // 16, n // 16
    words = qw_u32.reshape(mt * nt, 2 * k4)
    # Extract MSB-first bit stream across 2*k4 uint32 words = 64*k4 bits per 16x16 tile (256 steps)
    bits = np.unpackbits(words.view(np.uint8).reshape(mt * nt, 2 * k4, 4)[:, :, ::-1].reshape(mt * nt, 8 * k4),
                         axis=1, bitorder="big")
    # Walk 256 steps with periodic k_sched[t & 3] (tail-biting initial state reconstructed from last 16 bits)
    total_bits = bits.shape[1]
    assert total_bits == 64 * k4
    pos = np.empty(256, dtype=np.int32)
    cur = 0
    for t in range(256):
        pos[t] = cur
        cur += sched[t & 3]
    # Duplicate stream for wrap-around tail-biting indexing
    bits2 = np.concatenate([bits[:, -16:], bits], axis=1)
    states = np.zeros((mt * nt, 256), dtype=np.int32)
    for t in range(256):
        k_t = sched[t & 3]
        p_end = 16 + pos[t] + k_t
        # 16-bit window ending at p_end
        win = bits2[:, p_end - 16:p_end]
        st = np.zeros(mt * nt, dtype=np.int32)
        for b in range(16):
            st = (st << 1) | win[:, b]
        states[:, t] = st
    Q = CB_F64[states].reshape(mt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(m, n)
    Q = Q * scales_f64[:, None]
    su = unpack_signs_f64(su_u8, n)
    sv = unpack_signs_f64(sv_u8, m)
    W = blk_had_cols_T_f64(Q.T).T
    W = blk_had_cols_T_f64(W)
    return W * sv[:, None] * su[None, :]


def load_htr_linear_f64(sh, prefix):
    qw = sh.read_u32(prefix + ".htr_qweight")
    sc = sh.read_f64(prefix + ".htr_scales")
    su = sh.read_u8(prefix + ".htr_su")
    sv = sh.read_u8(prefix + ".htr_sv")
    mt, nt, wdim = qw.shape
    m, n, k4 = mt * 16, nt * 16, wdim // 2
    return dequant_htr_w11_f64(qw, sc, su, sv, k4, m, n)


def dequant_fp8_block32_f64(sh, prefix):
    w_u8 = sh.read_u8(prefix + ".weight")
    s_u8 = sh.read_u8(prefix + ".scale")
    M, N = w_u8.shape
    W = E4M3_LUT[w_u8]
    S = E8M0_LUT[s_u8]
    S_exp = np.repeat(np.repeat(S, 32, axis=0), 32, axis=1)[:M, :N]
    return W * S_exp


def rmsnorm_f64(x, w, eps=RMS_EPS):
    ss = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ss + eps) * w


def sigmoid_f64(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def softplus_f64(x):
    return np.where(x > 20.0, x, np.where(x < -20.0, np.exp(x), np.log1p(np.exp(x))))


def build_rope_freqs_f64(theta, yarn):
    half = ROPE_DIM // 2
    low = high = 0.0
    if yarn:
        def find_corr(n_rot):
            return ROPE_DIM * math.log(ORIG_MAX_POS / (n_rot * 2.0 * math.pi)) / (2.0 * math.log(theta))
        low = max(math.floor(find_corr(YARN_BETA_FAST)), 0.0)
        high = min(math.ceil(find_corr(YARN_BETA_SLOW)), float(ROPE_DIM - 1))
        if low == high:
            high += 0.001
    freqs = np.zeros(half, dtype=np.float64)
    for i in range(half):
        f = 1.0 / (theta ** ((2.0 * i) / ROPE_DIM))
        if yarn:
            ramp = min(max((i - low) / (high - low), 0.0), 1.0)
            smooth = 1.0 - ramp
            f = (f / YARN_FACTOR) * (1.0 - smooth) + f * smooth
        freqs[i] = f
    return freqs


def apply_rope_f64(x, freqs, start_pos=0, pos_stride=1, inverse=False):
    # x: [T, H, D]
    T, H, D = x.shape
    out = x.copy()
    rs = D - ROPE_DIM
    pos = (start_pos + np.arange(T, dtype=np.float64) * pos_stride)[:, None]
    ang = pos * freqs[None, :]
    c = np.cos(ang)[:, None, :]
    s = np.sin(ang)[:, None, :]
    if inverse:
        s = -s
    x0 = out[:, :, rs::2].copy()
    x1 = out[:, :, rs + 1::2].copy()
    out[:, :, rs::2] = x0 * c - x1 * s
    out[:, :, rs + 1::2] = x0 * s + x1 * c
    return out


def mhc_sinkhorn_f64(h, hc_fn, hc_scale, hc_base):
    # h: [T, 4, D]
    T = h.shape[0]
    flat = h.reshape(T, HC_DIM)
    rstd = 1.0 / np.sqrt(np.mean(flat * flat, axis=-1, keepdims=True) + RMS_EPS)
    mix = (flat @ hc_fn.T) * rstd  # [T, 24]
    pre = sigmoid_f64(mix[:, 0:4] * hc_scale[0] + hc_base[0:4]) + HC_EPS
    post = 2.0 * sigmoid_f64(mix[:, 4:8] * hc_scale[1] + hc_base[4:8])
    c = mix[:, 8:24].reshape(T, 4, 4) * hc_scale[2] + hc_base[8:24].reshape(1, 4, 4)
    c = c - np.max(c, axis=2, keepdims=True)
    c = np.exp(c)
    c = c / np.sum(c, axis=2, keepdims=True) + HC_EPS
    c = c / (np.sum(c, axis=1, keepdims=True) + HC_EPS)
    for _ in range(1, HC_SINKHORN_ITERS):
        c = c / (np.sum(c, axis=2, keepdims=True) + HC_EPS)
        c = c / (np.sum(c, axis=1, keepdims=True) + HC_EPS)
    return pre, post, c


def mhc_post_f64(sub, res, post, comb):
    # Exact match to d_mhc_post_impl: h_out[t, k, d] = post[t, k]*sub[t, d] + sum_j comb[t, j, k]*res[t, j, d]
    return post[:, :, None] * sub[:, None, :] + np.einsum("tjk,tjd->tkd", comb, res)


def compress_ratio(layer):
    if layer < 2 or layer >= 40:
        return 0
    return 2 if layer < 20 else 1


def is_kv_source(layer):
    return layer in (2, 8, 14, 20)


def kv_source_idx(layer):
    if layer < 2:
        return -1
    if layer < 8:
        return 0
    if layer < 14:
        return 1
    if layer < 20:
        return 2
    return 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("DSV41_MODEL_DIR", os.environ.get("HTR_MODEL_DIR", "models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW")))
    ap.add_argument("--out-dir", default="build/fp64_ref_dsv41")
    ap.add_argument("--tokens", default="0,100,200,300,400,500,600,700,800,900,1000,1100,1200,1300,1400,1500")
    ap.add_argument("--max-layers", type=int, default=3)
    ap.add_argument("--dump-layers", default="0,1,2")
    ap.add_argument("--with-logits", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tokens = [int(x) for x in args.tokens.split(",") if x.strip()]
    T = len(tokens)
    dump_set = set(int(x) for x in args.dump_layers.split(",") if x.strip())
    freqs_0 = build_rope_freqs_f64(ROPE_THETA, False)
    freqs_1 = build_rope_freqs_f64(COMPRESS_ROPE_THETA, True)

    def save_f32(name, arr):
        path = os.path.join(args.out_dir, name)
        np.ascontiguousarray(arr, dtype=np.float32).tofile(path)

    # Read embeddings
    top = SafeTensorReader(os.path.join(args.model_dir, "unquantized/top.safetensors"))
    off0 = top.hdr["embed.weight"]["data_offsets"][0]
    row_bytes = HIDDEN_SIZE * 2
    emb = np.zeros((T, HIDDEN_SIZE), dtype=np.float64)
    for t, tid in enumerate(tokens):
        top.f.seek(top.base + off0 + tid * row_bytes)
        raw = top.f.read(row_bytes)
        emb[t] = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    save_f32("embed.bin", emb)
    final_norm_w = top.read_f64("norm.weight")
    top.close()

    h = np.repeat(emb[:, None, :], HC_MULT, axis=1)  # [T, 4, D]
    comp_kv_cache = [None, None, None, None]
    comp_idx_cache = None

    engram_l1 = os.path.join(args.model_dir, "engram_ssd/engram_L01.lm4")
    engram_l14 = os.path.join(args.model_dir, "engram_ssd/engram_L14.lm4")
    engram_available = os.path.isfile(engram_l1) and os.path.isfile(engram_l14)
    if not engram_available:
        print("[gen_fp64_ref_dsv41] NOTE: engram_L01.lm4 / engram_L14.lm4 not present; L1/L14 Engram skipped.")

    for l in range(args.max_layers):
        print(f"[gen_fp64_ref_dsv41] Layer {l:02d}/{args.max_layers - 1:02d} ...")
        pfx = f"layers.{l}."
        sh_d = SafeTensorReader(os.path.join(args.model_dir, f"dense/layer_{l:02d}.safetensors"))
        sh_s = SafeTensorReader(os.path.join(args.model_dir, f"shared_experts/layer_{l:02d}.safetensors"))
        sh_m = SafeTensorReader(os.path.join(args.model_dir, f"routed_moe/layer_{l:02d}.safetensors"))
        sh_u = SafeTensorReader(os.path.join(args.model_dir, f"unquantized/layer_{l:02d}.safetensors"))

        cr = compress_ratio(l)
        freqs = freqs_0 if cr == 0 else freqs_1

        # 1. Attention mHC pre
        pre, post, comb = mhc_sinkhorn_f64(
            h, sh_u.read_f64(pfx + "hc_attn_fn"),
            sh_u.read_f64(pfx + "hc_attn_scale"),
            sh_u.read_f64(pfx + "hc_attn_base"))
        x_in = np.einsum("ti,tid->td", pre, h)
        x = rmsnorm_f64(x_in, sh_u.read_f64(pfx + "attn_norm.weight"))
        if l in dump_set:
            save_f32(f"layer_{l:02d}_mhc_pre.bin", x)

        # 2. Q / KV + RoPE
        wq_a = load_htr_linear_f64(sh_d, pfx + "attn.wq_a")
        wq_b = load_htr_linear_f64(sh_d, pfx + "attn.wq_b")
        wkv  = load_htr_linear_f64(sh_d, pfx + "attn.wkv")
        qr = rmsnorm_f64(x @ wq_a.T, sh_u.read_f64(pfx + "attn.q_norm.weight"))
        q = (qr @ wq_b.T).reshape(T, NUM_HEADS, HEAD_DIM)
        q = apply_rope_f64(q, freqs, 0, 1, inverse=False)
        kv = rmsnorm_f64(x @ wkv.T, sh_u.read_f64(pfx + "attn.kv_norm.weight")).reshape(T, 1, HEAD_DIM)
        kv = apply_rope_f64(kv, freqs, 0, 1, inverse=False)[:, 0, :]

        # 3. Compressor (short-context exact bypass since T <= 512)
        comp_kv = None
        if cr > 0:
            sidx = kv_source_idx(l)
            if is_kv_source(l):
                c_norm = sh_u.read_f64(pfx + "attn.compressor.norm.weight")
                c_wkv = sh_u.read_f64(pfx + "attn.compressor.wkv.weight")
                if cr == 1:
                    lat = rmsnorm_f64(x @ c_wkv.T, c_norm)
                    comp_kv = apply_rope_f64(lat[:, None, :], freqs_1, 0, 1, inverse=False)[:, 0, :]
                else:
                    c_wgate = sh_u.read_f64(pfx + "attn.compressor.wgate.weight")
                    kraw = x @ c_wkv.T
                    sraw = x @ c_wgate.T
                    ng = T // 2
                    lats = np.zeros((ng, HEAD_DIM), dtype=np.float64)
                    for g in range(ng):
                        s0, s1 = sraw[2 * g], sraw[2 * g + 1]
                        sm = np.maximum(s0, s1)
                        e0, e1 = np.exp(s0 - sm), np.exp(s1 - sm)
                        v = (e0 * kraw[2 * g] + e1 * kraw[2 * g + 1]) / (e0 + e1)
                        lats[g] = rmsnorm_f64(v, c_norm)
                    comp_kv = apply_rope_f64(lats[:, None, :], freqs_1, 0, 2, inverse=False)[:, 0, :]
                comp_kv_cache[sidx] = comp_kv
            else:
                comp_kv = comp_kv_cache[sidx]

        # 4. Sparse attention + inverse O-RoPE
        attn_sink = sh_u.read_f64(pfx + "attn.attn_sink")
        scale = 1.0 / math.sqrt(float(HEAD_DIM))
        attn_o = np.zeros((T, NUM_HEADS, HEAD_DIM), dtype=np.float64)
        for t in range(T):
            w0 = max(0, t - SLIDING_WINDOW + 1)
            k_list = [kv[w0:t + 1]]
            if comp_kv is not None:
                clen = (t + 1) // cr
                if clen > 0:
                    k_list.append(comp_kv[:clen])
            k_all = np.concatenate(k_list, axis=0)  # [S, 512]
            scores = (q[t] @ k_all.T) * scale       # [64, S]
            m = np.maximum(np.max(scores, axis=1, keepdims=True), attn_sink[:, None])
            p = np.exp(scores - m)
            denom = np.sum(p, axis=1, keepdims=True) + np.exp(attn_sink[:, None] - m)
            attn_o[t] = (p @ k_all) / denom
        attn_o = apply_rope_f64(attn_o, freqs, 0, 1, inverse=True)

        # wo_a (8-group) + wo_b
        oa_parts = []
        attn_flat = attn_o.reshape(T, O_GROUPS, HEADS_PER_GROUP * HEAD_DIM)
        for g in range(O_GROUPS):
            wg = load_htr_linear_f64(sh_d, f"{pfx}attn.wo_a.g{g}")
            oa_parts.append(attn_flat[:, g, :] @ wg.T)
        oa = np.concatenate(oa_parts, axis=1)
        wo_b = load_htr_linear_f64(sh_d, pfx + "attn.wo_b")
        sub_attn = oa @ wo_b.T
        if l in dump_set:
            save_f32(f"layer_{l:02d}_attn_out.bin", sub_attn)
        h = mhc_post_f64(sub_attn, h, post, comb)

        # 5. FFN mHC pre
        pre, post, comb = mhc_sinkhorn_f64(
            h, sh_u.read_f64(pfx + "hc_ffn_fn"),
            sh_u.read_f64(pfx + "hc_ffn_scale"),
            sh_u.read_f64(pfx + "hc_ffn_base"))
        x_in = np.einsum("ti,tid->td", pre, h)
        x = rmsnorm_f64(x_in, sh_u.read_f64(pfx + "ffn_norm.weight"))

        # 6. Router
        gate_w = sh_u.read_f64(pfx + "ffn.gate.weight")
        gate_b = sh_u.read_f64(pfx + "ffn.gate.bias")
        rlogits = x @ gate_w.T
        rscore = np.sqrt(np.maximum(softplus_f64(rlogits), 0.0))
        rsel = rscore + gate_b[None, :]
        topk_idx = np.argsort(-rsel, axis=1, kind="stable")[:, :TOP_K]
        topk_w = np.take_along_axis(rscore, topk_idx, axis=1)
        topk_w = topk_w / (np.sum(topk_w, axis=1, keepdims=True) + 1e-20) * ROUTED_SCALING_FACTOR

        # 7. Shared expert
        sh_w1 = load_htr_linear_f64(sh_s, pfx + "ffn.shared_experts.w1")
        sh_w2 = load_htr_linear_f64(sh_s, pfx + "ffn.shared_experts.w2")
        sh_w3 = load_htr_linear_f64(sh_s, pfx + "ffn.shared_experts.w3")
        sg = np.minimum(x @ sh_w1.T, SWIGLU_LIMIT)
        su_v = np.clip(x @ sh_w3.T, -SWIGLU_LIMIT, SWIGLU_LIMIT)
        smid = (sg * sigmoid_f64(sg)) * su_v
        ffn_out = smid @ sh_w2.T

        # 8. Routed MoE (only dequant unique active experts!)
        w13_meta = sh_m.read_u64(pfx + "ffn.experts.w13.meta")
        w2_meta  = sh_m.read_u64(pfx + "ffn.experts.w2.meta")
        w13_pool = sh_m.read_u32(pfx + "ffn.experts.w13.qweight_pool")
        w2_pool  = sh_m.read_u32(pfx + "ffn.experts.w2.qweight_pool")
        w13_sc   = sh_m.read_f64(pfx + "ffn.experts.w13.scales")
        w2_sc    = sh_m.read_f64(pfx + "ffn.experts.w2.scales")
        w13_su   = sh_m.read_u8(pfx + "ffn.experts.w13.su")
        w13_sv   = sh_m.read_u8(pfx + "ffn.experts.w13.sv")
        w2_su    = sh_m.read_u8(pfx + "ffn.experts.w2.su")
        w2_sv    = sh_m.read_u8(pfx + "ffn.experts.w2.sv")
        shared_w13_su = (w13_su.ndim == 1)

        exp_cache = {}
        uniq_e = np.unique(topk_idx)
        for eid in uniq_e.tolist():
            o13, m13 = int(w13_meta[eid, 0]), int(w13_meta[eid, 1])
            k4_13 = m13 & 0xFF
            n13 = (2 * MOE_INTER_SIZE // 16) * (HIDDEN_SIZE // 16) * 2 * k4_13
            W13 = dequant_htr_w11_f64(
                w13_pool[o13:o13 + n13], w13_sc[eid],
                w13_su if shared_w13_su else w13_su[eid], w13_sv[eid],
                k4_13, 2 * MOE_INTER_SIZE, HIDDEN_SIZE)
            o2, m2 = int(w2_meta[eid, 0]), int(w2_meta[eid, 1])
            k4_2 = m2 & 0xFF
            n2 = (HIDDEN_SIZE // 16) * (MOE_INTER_SIZE // 16) * 2 * k4_2
            W2 = dequant_htr_w11_f64(
                w2_pool[o2:o2 + n2], w2_sc[eid],
                w2_su[eid], w2_sv[eid],
                k4_2, HIDDEN_SIZE, MOE_INTER_SIZE)
            exp_cache[eid] = (W13, W2)

        for t in range(T):
            for k in range(TOP_K):
                eid = int(topk_idx[t, k])
                wt = float(topk_w[t, k])
                W13, W2 = exp_cache[eid]
                gu = x[t] @ W13.T
                g = np.minimum(gu[:MOE_INTER_SIZE], SWIGLU_LIMIT)
                u = np.clip(gu[MOE_INTER_SIZE:], -SWIGLU_LIMIT, SWIGLU_LIMIT)
                mid = (g * sigmoid_f64(g)) * u
                ffn_out[t] += wt * (mid @ W2.T)

        if l in dump_set:
            save_f32(f"layer_{l:02d}_moe_out.bin", ffn_out)
        h = mhc_post_f64(ffn_out, h, post, comb)
        if l in dump_set:
            save_f32(f"layer_{l:02d}_res_out.bin", h.reshape(T, HC_DIM))

        sh_d.close()
        sh_s.close()
        sh_m.close()
        sh_u.close()

    has_logits = False
    if args.with_logits and args.max_layers == NUM_LAYERS:
        fx = rmsnorm_f64(np.mean(h[-1], axis=0), final_norm_w)
        sh_head = SafeTensorReader(os.path.join(args.model_dir, "dense/head.safetensors"))
        whead = load_htr_linear_f64(sh_head, "head")
        sh_head.close()
        logits = fx @ whead.T
        save_f32("logits.bin", logits)
        has_logits = True

    manifest = {
        "model_dir": args.model_dir,
        "tokens": tokens,
        "T": T,
        "max_layers": args.max_layers,
        "dump_layers": sorted(dump_set),
        "engram_used": engram_available,
        "has_logits": has_logits,
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[gen_fp64_ref_dsv41] Done -> {args.out_dir}/manifest.json")


if __name__ == "__main__":
    main()
