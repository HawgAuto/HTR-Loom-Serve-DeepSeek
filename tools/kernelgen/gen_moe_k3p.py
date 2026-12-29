#!/usr/bin/env python3
"""Dedicated branchless K3Plus (3.125 bpw, k4 in {12, 16}) MoE kernel suite.

Generates three standalone modules (ZERO edits to 1.55/1.65 bpw hot kernels):
  - kernels/htr_w11_moe_k3p.loom      : GEMV + Dedup (k12, k16; 2-half streaming for k16, sentinel NaN guard)
  - kernels/htr_w11_moe_k3p_few.loom  : FP16 prefill 1..6 tok/expert (fused_few k12; few k12, k16)
  - kernels/htr_w11_moe_k3p_f16.loom  : FP16 WMMA prefill 7..256 tok/expert (fused64/256 k12; s64/g256 k12, k16)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_htr_w11_loom import *

K_SCHED_K3P = {
    12: [3, 3, 3, 3],
    16: [4, 4, 4, 4],
}
FEW_MAX = 6
FEW_N = (1, 2, 3, 4, 6)


def _extract16(e, words_map, r, k4, c_m16, c_sh16, h_cache, pfx=""):
    sched = K_SCHED_K3P[k4]
    cums = []
    ac = 0
    for c in range(16):
        ac += sched[c & 3]
        cums.append(ac)
    B_row = 4 * k4
    W = 2 * k4
    tot_bits = 16 * B_row

    def get_H(wl, wh):
        key = (wl, wh)
        if key not in h_cache:
            H = e.tmp(f"{pfx}H_{wl}_{wh}")
            e.insn(f"{H} = v_alignbit_b32 {words_map[wl]}, {words_map[wh]}, {c_sh16}")
            h_cache[key] = H
        return h_cache[key]

    sts = []
    for c in range(16):
        end_b = (r * B_row + cums[c]) % tot_bits
        start_b = (end_b - 16) % tot_bits
        w_lo = start_b >> 5
        off_lo = start_b & 31
        t = e.tmp(f"{pfx}s_{r}_{c}")
        if off_lo == 16:
            e.insn(f"{t} = v_and_b32 {words_map[w_lo]}, {c_m16}")
        elif off_lo == 0:
            e.insn(f"{t} = v_lshrrev_b32_src0_inline {words_map[w_lo]}, 16")
        elif off_lo < 16:
            e.insn(f"{t} = v_bfe_u32_offset_width_inline {words_map[w_lo]} {{offset = {16 - off_lo}, width = 16}}")
        else:
            w_hi = (w_lo + 1) % W
            H = get_H(w_lo, w_hi)
            e.insn(f"{t} = v_bfe_u32_offset_width_inline {H} {{offset = {32 - off_lo}, width = 16}}")
        sts.append(t)
    return sts


def _emit_row_1(e, words_map, r, k4, xp, acc, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, pfx):
    sts = _extract16(e, words_map, r, k4, c_m16, c_sh16, {}, pfx)
    cur = acc
    for qp in range(8):
        ha = e.tmp(f"{pfx}ha_{r}_{qp}"); hb = e.tmp(f"{pfx}hb_{r}_{qp}")
        lo = e.tmp(f"{pfx}lo_{r}_{qp}"); pk = e.tmp(f"{pfx}pk_{r}_{qp}"); nx = e.tmp(f"{pfx}ac_{r}_{qp}")
        e.insn(f"{ha} = v_mad_u32_u24 {sts[2*qp]}, {c_ga}, {c_gb}")
        e.insn(f"{hb} = v_mad_u32_u24 {sts[2*qp+1]}, {c_ga}, {c_gb}")
        e.insn(f"{lo} = v_sad_u8 {ha}, {c_zero}, {c_bias}")
        e.insn(f"{pk} = v_sad_hi_u8 {hb}, {c_zero}, {lo}")
        e.insn(f"{nx} = v_dot2_f32_f16 {pk}, {xp[qp]}, {cur}")
        cur = nx
    return cur


def _emit_row_2(e, words_map, r, k4, xp0, xp1, a, b, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, pfx):
    sts = _extract16(e, words_map, r, k4, c_m16, c_sh16, {}, pfx)
    for qp in range(8):
        ha = e.tmp(f"{pfx}ha_{r}_{qp}"); hb = e.tmp(f"{pfx}hb_{r}_{qp}")
        lo = e.tmp(f"{pfx}lo_{r}_{qp}"); pk = e.tmp(f"{pfx}pk_{r}_{qp}")
        na = e.tmp(f"{pfx}na_{r}_{qp}"); nb = e.tmp(f"{pfx}nb_{r}_{qp}")
        e.insn(f"{ha} = v_mad_u32_u24 {sts[2*qp]}, {c_ga}, {c_gb}")
        e.insn(f"{hb} = v_mad_u32_u24 {sts[2*qp+1]}, {c_ga}, {c_gb}")
        e.insn(f"{lo} = v_sad_u8 {ha}, {c_zero}, {c_bias}")
        e.insn(f"{pk} = v_sad_hi_u8 {hb}, {c_zero}, {lo}")
        e.insn(f"{na} = v_dot2_f32_f16 {pk}, {xp0[qp]}, {a}")
        e.insn(f"{nb} = v_dot2_f32_f16 {pk}, {xp1[qp]}, {b}")
        a, b = na, nb
    return a, b


def _sum_xp(e, xp_list, sx_cur, tag):
    sx_o = e.v_mov(0, f"{tag}sxo")
    c_1f = e.v_mov(0x3C003C00, f"{tag}c1f")
    for qp in range(0, 8, 2):
        n0 = e.tmp(f"{tag}s0_{qp}"); n1 = e.tmp(f"{tag}s1_{qp}")
        e.insn(f"{n0} = v_dot2_f32_f16 {c_1f}, {xp_list[qp]}, {sx_cur}")
        e.insn(f"{n1} = v_dot2_f32_f16 {c_1f}, {xp_list[qp+1]}, {sx_o}")
        sx_cur, sx_o = n0, n1
    sxf = e.tmp(f"{tag}sxf")
    e.insn(f"{sxf} = v_add_f32 {sx_cur}, {sx_o}")
    return sxf


def _load_and_compute_rows_1(e, qwp_s, ln16, k4, xp, accs, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, p):
    if k4 == 12:
        qs = []
        for b in range(6):
            v = e.tmp(f"{p}q{b}")
            oa = f" {{offset = {b * 512}, slc = 1, dlc = 1}}" if b else " {slc = 1, dlc = 1}"
            e.insn(f"{v} = global_load_b128_saddr {ln16}, {qwp_s}{oa}")
            qs.append(v)
        wmap = {}
        for b in range(6):
            for j in range(4):
                w = e.tmp(f"{p}w{b}_{j}")
                e.insn(f"{w} = slice {qs[b]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                wmap[b * 4 + j] = w
        for r in range(16):
            accs[r] = _emit_row_1(e, wmap, r, 12, xp, accs[r], c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}r{r}_")
    else:
        # k4 == 16: 2-half weight streaming (peak 20 VGPRs!)
        q7 = e.tmp(f"{p}q7")
        e.insn(f"{q7} = global_load_b128_saddr {ln16}, {qwp_s} {{offset = 3584, slc = 1, dlc = 1}}")
        q03 = []
        for b in range(4):
            v = e.tmp(f"{p}q{b}")
            oa = f" {{offset = {b * 512}, slc = 1, dlc = 1}}" if b else " {slc = 1, dlc = 1}"
            e.insn(f"{v} = global_load_b128_saddr {ln16}, {qwp_s}{oa}")
            q03.append(v)
        w31 = e.tmp(f"{p}w31")
        e.insn(f"{w31} = slice {q7}[3] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        wmap0 = {31: w31}
        for b in range(4):
            for j in range(4):
                w = e.tmp(f"{p}w{b}_{j}")
                e.insn(f"{w} = slice {q03[b]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                wmap0[b * 4 + j] = w
        for r in range(8):
            accs[r] = _emit_row_1(e, wmap0, r, 16, xp, accs[r], c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}r{r}_")
        q46 = []
        for b in range(4, 7):
            v = e.tmp(f"{p}q{b}")
            e.insn(f"{v} = global_load_b128_saddr {ln16}, {qwp_s} {{offset = {b * 512}, slc = 1, dlc = 1}}")
            q46.append(v)
        wmap1 = {15: wmap0[15], 31: w31}
        for bi, b in enumerate(range(4, 7)):
            for j in range(4):
                w = e.tmp(f"{p}w{b}_{j}")
                e.insn(f"{w} = slice {q46[bi]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                wmap1[b * 4 + j] = w
        for j in range(3):
            w = e.tmp(f"{p}w7_{j}")
            e.insn(f"{w} = slice {q7}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            wmap1[28 + j] = w
        for r in range(8, 16):
            accs[r] = _emit_row_1(e, wmap1, r, 16, xp, accs[r], c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}r{r}_")


def _load_and_compute_rows_2(e, qwp_s, ln16, k4, xp0, xp1, aa, bb, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, p):
    if k4 == 12:
        qs = []
        for b in range(6):
            v = e.tmp(f"{p}q{b}")
            oa = f" {{offset = {b * 512}, slc = 1, dlc = 1}}" if b else " {slc = 1, dlc = 1}"
            e.insn(f"{v} = global_load_b128_saddr {ln16}, {qwp_s}{oa}")
            qs.append(v)
        wmap = {}
        for b in range(6):
            for j in range(4):
                w = e.tmp(f"{p}w{b}_{j}")
                e.insn(f"{w} = slice {qs[b]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                wmap[b * 4 + j] = w
        for r in range(16):
            aa[r], bb[r] = _emit_row_2(e, wmap, r, 12, xp0, xp1, aa[r], bb[r], c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}r{r}_")
    else:
        q7 = e.tmp(f"{p}q7")
        e.insn(f"{q7} = global_load_b128_saddr {ln16}, {qwp_s} {{offset = 3584, slc = 1, dlc = 1}}")
        q03 = []
        for b in range(4):
            v = e.tmp(f"{p}q{b}")
            oa = f" {{offset = {b * 512}, slc = 1, dlc = 1}}" if b else " {slc = 1, dlc = 1}"
            e.insn(f"{v} = global_load_b128_saddr {ln16}, {qwp_s}{oa}")
            q03.append(v)
        w31 = e.tmp(f"{p}w31")
        e.insn(f"{w31} = slice {q7}[3] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        wmap0 = {31: w31}
        for b in range(4):
            for j in range(4):
                w = e.tmp(f"{p}w{b}_{j}")
                e.insn(f"{w} = slice {q03[b]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                wmap0[b * 4 + j] = w
        for r in range(8):
            aa[r], bb[r] = _emit_row_2(e, wmap0, r, 16, xp0, xp1, aa[r], bb[r], c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}r{r}_")
        q46 = []
        for b in range(4, 7):
            v = e.tmp(f"{p}q{b}")
            e.insn(f"{v} = global_load_b128_saddr {ln16}, {qwp_s} {{offset = {b * 512}, slc = 1, dlc = 1}}")
            q46.append(v)
        wmap1 = {15: wmap0[15], 31: w31}
        for bi, b in enumerate(range(4, 7)):
            for j in range(4):
                w = e.tmp(f"{p}w{b}_{j}")
                e.insn(f"{w} = slice {q46[bi]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                wmap1[b * 4 + j] = w
        for j in range(3):
            w = e.tmp(f"{p}w7_{j}")
            e.insn(f"{w} = slice {q7}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            wmap1[28 + j] = w
        for r in range(8, 16):
            aa[r], bb[r] = _emit_row_2(e, wmap1, r, 16, xp0, xp1, aa[r], bb[r], c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}r{r}_")


def emit_k3p_gemv(e, name, k4):
    p = f"kg{k4}_"
    W = 2 * k4
    n_b128 = W >> 2
    stripe_b = n_b128 * 512

    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(")
    e.emit("    %tid: reg<amdgpu.vgpr>, %bx: reg<amdgpu.sgpr>, %slot: reg<amdgpu.sgpr>, %sk_id: reg<amdgpu.sgpr>,")
    e.emit("    %qw_pool: reg<amdgpu.sgpr x2>, %meta: reg<amdgpu.sgpr x2>, %x_f16: reg<amdgpu.sgpr x2>,")
    e.emit("    %topk_ids: reg<amdgpu.sgpr x2>, %partial_f32: reg<amdgpu.sgpr x2>,")
    e.emit("    %M: reg<amdgpu.sgpr>, %N: reg<amdgpu.sgpr>, %sk_shift: reg<amdgpu.sgpr>, %x_per_slot: reg<amdgpu.sgpr>) asm {")

    s0 = e.s_mov(0, f"{p}s0"); s1 = e.s_mov(1, f"{p}s1"); s2 = e.s_mov(2, f"{p}s2")
    s3 = e.s_mov(3, f"{p}s3"); s4 = e.s_mov(4, f"{p}s4"); s6 = e.s_mov(6, f"{p}s6")
    s30 = e.s_mov(30, f"{p}s30"); sff = e.s_mov(0xFF, f"{p}sff")

    w_v = e.tmp(f"{p}wv"); w_s = e.tmp(f"{p}ws")
    lane = e.tmp(f"{p}ln"); m_loc = e.tmp(f"{p}ml"); n_loc = e.tmp(f"{p}nl")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")
    e.insn(f"{m_loc} = v_lshrrev_b32_src0_inline {lane}, 3")
    e.insn(f"{n_loc} = v_and_b32_src0_inline {lane}, 7")

    eid_bo = e.tmp(f"{p}ebo"); eid_bov = e.tmp(f"{p}ebov"); eid_v = e.tmp(f"{p}eidv"); eid_s = e.tmp(f"{p}eids")
    e.insn(f"{eid_bo} = s_lshl_b32 %slot, {s2}")
    e.insn(f"{eid_bov} = v_mov_b32_copy {eid_bo}")
    e.insn(f"{eid_v} = global_load_b32_saddr {eid_bov}, %topk_ids")
    e.insn(f"{eid_s} = v_readfirstlane_b32 {eid_v}")

    m_bo = e.tmp(f"{p}mbo"); m_bov = e.tmp(f"{p}mbov")
    e.insn(f"{m_bo} = s_lshl_b32 {eid_s}, {s4}")
    e.insn(f"{m_bov} = v_mov_b32_copy {m_bo}")
    wl_v = e.tmp(f"{p}wlv"); wh_v = e.tmp(f"{p}whv"); il_v = e.tmp(f"{p}ilv")
    e.insn(f"{wl_v} = global_load_b32_saddr {m_bov}, %meta")
    e.insn(f"{wh_v} = global_load_b32_saddr {m_bov}, %meta {{offset = 4}}")
    e.insn(f"{il_v} = global_load_b32_saddr {m_bov}, %meta {{offset = 8}}")
    wl_s = e.tmp(f"{p}wls"); wh_s = e.tmp(f"{p}whs"); il_s = e.tmp(f"{p}ils"); k4_s = e.tmp(f"{p}k4s")
    e.insn(f"{wl_s} = v_readfirstlane_b32 {wl_v}")
    e.insn(f"{wh_s} = v_readfirstlane_b32 {wh_v}")
    e.insn(f"{il_s} = v_readfirstlane_b32 {il_v}")
    e.insn(f"{k4_s} = s_and_b32 {il_s}, {sff}")

    sk_eff = e.tmp(f"{p}skeff"); sk_mask = e.tmp(f"{p}skmsk")
    e.insn(f"{sk_eff} = s_lshl_b32 {s1}, %sk_shift")
    e.insn(f"{sk_mask} = s_sub_u32 {sk_eff}, {s1}")
    bz_sh = e.tmp(f"{p}bzs"); eff_bz = e.tmp(f"{p}ebz")
    e.insn(f"{bz_sh} = s_lshl_b32 %sk_id, {s2}")
    e.insn(f"{eff_bz} = s_add_u32 {bz_sh}, {w_s}")
    sl_sk = e.tmp(f"{p}slsk"); pts = e.tmp(f"{p}pts"); m_b4 = e.tmp(f"{p}mb4"); p_ro = e.tmp(f"{p}pro")
    bx64 = e.tmp(f"{p}bx64"); bx_b4 = e.tmp(f"{p}bxb4"); out_off = e.tmp(f"{p}ooff")
    e.insn(f"{sl_sk} = s_mul_i32 %slot, {sk_eff}")
    e.insn(f"{pts} = s_add_u32 {sl_sk}, {eff_bz}")
    e.insn(f"{m_b4} = s_lshl_b32 %M, {s2}")
    e.insn(f"{p_ro} = s_mul_i32 {pts}, {m_b4}")
    e.insn(f"{bx64} = s_lshl_b32 %bx, {s6}")
    e.insn(f"{bx_b4} = s_lshl_b32 {bx64}, {s2}")
    e.insn(f"{out_off} = s_add_u32 {p_ro}, {bx_b4}")
    out_ptr = e.ptr_add_s_u64("%partial_f32", out_off)
    m_row_b = e.tmp(f"{p}mrb")
    e.insn(f"{m_row_b} = v_lshlrev_b32_src0_inline {m_loc}, 6")

    c_zero = e.v_mov(0, f"{p}cz")

    # Evicted-expert sentinel guard: k4==0 (or != expected) writes quiet NaN cleanly without GPU fault.
    k4_ok = e.tmp(f"{p}k4ok")
    e.insn(f"{k4_ok} = s_cmp_eq_i32 {k4_s}, {e.s_mov(k4, f'{p}ck')}")
    e.insn(f"low.cond_br {k4_ok}, ^{p}valid, ^{p}trap_nan : reg<amdgpu.scc>")

    e.label(f"^{p}trap_nan")
    c_nan = e.v_mov(0x7FC00000, f"{p}cnan")
    is_n0n = e.tmp(f"{p}in0n")
    e.insn(f"{is_n0n} = v_cmp_eq_i32 {n_loc}, {c_zero}")
    ex_sn = e.tmp(f"{p}exsn"); ex_cn = e.tmp(f"{p}excn")
    e.insn(f"{ex_sn}, {ex_cn} = s_and_saveexec_b64 {is_n0n}")
    for r in range(16):
        of = f" {{offset = {r * 4}}}" if r else ""
        e.insn(f"global_store_b32_saddr {m_row_b}, {c_nan}, {out_ptr}{of}")
    e.insn(f"s_mov_b64_exec {ex_sn}")
    e.insn("return")

    e.label(f"^{p}valid")
    bo_lo = e.tmp(f"{p}bolo"); bo_h0 = e.tmp(f"{p}boh0"); bo_h1 = e.tmp(f"{p}boh1"); bo_hi = e.tmp(f"{p}bohi")
    e.insn(f"{bo_lo} = s_lshl_b32 {wl_s}, {s2}")
    e.insn(f"{bo_h0} = s_lshr_b32 {wl_s}, {s30}")
    e.insn(f"{bo_h1} = s_lshl_b32 {wh_s}, {s2}")
    e.insn(f"{bo_hi} = s_or_b32 {bo_h0}, {bo_h1}")
    qw_exp_ptr = e.ptr_add_s_u64("%qw_pool", bo_lo, bo_hi)

    is_ps = e.tmp(f"{p}isps"); x_idx_s = e.tmp(f"{p}xis"); x_row_b = e.tmp(f"{p}xrb"); x_tok_off = e.tmp(f"{p}xto")
    e.insn(f"{is_ps} = s_cmp_eq_i32 %x_per_slot, {s0}")
    e.insn(f"{x_idx_s} = s_cselect_b32 {s0}, %slot, {is_ps}")
    e.insn(f"{x_row_b} = s_lshl_b32 %N, {s1}")
    e.insn(f"{x_tok_off} = s_mul_i32 {x_idx_s}, {x_row_b}")
    x_slot_ptr = e.ptr_add_s_u64("%x_f16", x_tok_off)

    nt_s = e.tmp(f"{p}nts")
    e.insn(f"{nt_s} = s_lshr_b32 %N, {s4}")
    ln16 = e.tmp(f"{p}ln16")
    e.insn(f"{ln16} = v_lshlrev_b32_src0_inline {lane}, 4")

    ng_cnt_s = e.tmp(f"{p}ngc"); ng_tmp = e.tmp(f"{p}ngt"); ng_ps = e.tmp(f"{p}ngps")
    e.insn(f"{ng_cnt_s} = s_lshr_b32 {nt_s}, {s3}")
    e.insn(f"{ng_tmp} = s_add_u32 {ng_cnt_s}, {sk_mask}")
    e.insn(f"{ng_ps} = s_lshr_b32 {ng_tmp}, %sk_shift")
    ng_st = e.tmp(f"{p}ngst"); ng_e0 = e.tmp(f"{p}nge0"); ng_en = e.tmp(f"{p}ngen")
    e.insn(f"{ng_st} = s_mul_i32 {eff_bz}, {ng_ps}")
    e.insn(f"{ng_e0} = s_add_u32 {ng_st}, {ng_ps}")
    e.insn(f"{ng_en} = s_min_u32 {ng_e0}, {ng_cnt_s}")
    has_ng = e.tmp(f"{p}hng")
    e.insn(f"{has_ng} = s_cmp_lt_u32 {ng_st}, {ng_en}")
    e.insn(f"low.cond_br {has_ng}, ^{p}pre, ^{p}done_zero : reg<amdgpu.scc>")

    e.label(f"^{p}done_zero")
    is_n0z = e.tmp(f"{p}in0z")
    e.insn(f"{is_n0z} = v_cmp_eq_i32 {n_loc}, {c_zero}")
    ex_sz = e.tmp(f"{p}exsz"); ex_cz = e.tmp(f"{p}excz")
    e.insn(f"{ex_sz}, {ex_cz} = s_and_saveexec_b64 {is_n0z}")
    for r in range(16):
        of = f" {{offset = {r * 4}}}" if r else ""
        e.insn(f"global_store_b32_saddr {m_row_b}, {c_zero}, {out_ptr}{of}")
    e.insn(f"s_mov_b64_exec {ex_sz}")
    e.insn("return")

    e.label(f"^{p}pre")
    s_stb = e.s_mov(stripe_b, f"{p}stb")
    mg_b = e.tmp(f"{p}mgb"); mg_lo = e.tmp(f"{p}mglo"); mg_hi = e.tmp(f"{p}mghi")
    e.insn(f"{mg_b} = s_mul_i32 {ng_cnt_s}, {s_stb}")
    e.insn(f"{mg_lo} = s_mul_i32 %bx, {mg_b}")
    e.insn(f"{mg_hi} = s_mul_hi_u32 %bx, {mg_b}")
    qw_mg = e.ptr_add_s_u64(qw_exp_ptr, mg_lo, mg_hi)
    st_lo = e.tmp(f"{p}stlo"); st_hi = e.tmp(f"{p}sthi")
    e.insn(f"{st_lo} = s_mul_i32 {ng_st}, {s_stb}")
    e.insn(f"{st_hi} = s_mul_hi_u32 {ng_st}, {s_stb}")
    qw_init = e.ptr_add_s_u64(qw_mg, st_lo, st_hi)

    x_off_init = e.tmp(f"{p}xoi")
    e.insn(f"{x_off_init} = v_lshlrev_b32_src0_inline {n_loc}, 5")
    x_st_b_s = e.s_mov(256, f"{p}xstb")
    x_st_init = e.tmp(f"{p}xsti")
    e.insn(f"{x_st_init} = s_mul_i32 {ng_st}, {x_st_b_s}")
    x_ptr_init = e.ptr_add_s_u64(x_slot_ptr, x_st_init)

    c_ga = e.v_mov(GEN_A, f"{p}ga"); c_gb = e.v_mov(GEN_B, f"{p}gb")
    c_bias = e.v_mov(SAD_BIAS, f"{p}cb"); c_m16 = e.v_mov(0xFFFF, f"{p}cm16"); c_sh16 = e.v_mov(16, f"{p}csh16")
    z_v = e.v_mov(0, f"{p}az")

    phi_args = [f"%{p}ng: reg<amdgpu.sgpr>", f"%{p}qwp: reg<amdgpu.sgpr x2>", f"%{p}xp: reg<amdgpu.sgpr x2>"]
    phi_args += [f"%{p}a{r}: reg<amdgpu.vgpr>" for r in range(16)] + [f"%{p}sx: reg<amdgpu.vgpr>"]
    init_vals = [f"{ng_st}: reg<amdgpu.sgpr>", f"{qw_init}: reg<amdgpu.sgpr x2>", f"{x_ptr_init}: reg<amdgpu.sgpr x2>"]
    init_vals += [f"{z_v}: reg<amdgpu.vgpr>"] * 17
    e.insn(f"low.br ^{p}hdr({', '.join(init_vals)})")

    e.label(f"^{p}hdr({', '.join(phi_args)})")
    ng_nxt = e.tmp(f"{p}ngn"); has_nxt = e.tmp(f"{p}hnxt")
    e.insn(f"{ng_nxt} = s_add_u32 %{p}ng, {s1}")
    e.insn(f"{has_nxt} = s_cmp_lt_u32 {ng_nxt}, {ng_en}")
    qwp_n = e.ptr_add_s_u64(f"%{p}qwp", s_stb)
    xp_n = e.ptr_add_s_u64(f"%{p}xp", x_st_b_s)

    xv0 = e.tmp(f"{p}xv0"); xv1 = e.tmp(f"{p}xv1")
    e.insn(f"{xv0} = global_load_b128_saddr {x_off_init}, %{p}xp")
    e.insn(f"{xv1} = global_load_b128_saddr {x_off_init}, %{p}xp {{offset = 16}}")
    xp_list = []
    for j in range(4):
        t = e.tmp(f"{p}xp{j}"); e.insn(f"{t} = slice {xv0}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>"); xp_list.append(t)
    for j in range(4):
        t = e.tmp(f"{p}xp{4+j}"); e.insn(f"{t} = slice {xv1}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>"); xp_list.append(t)
    sx_cur = _sum_xp(e, xp_list, f"%{p}sx", f"{p}sx_")

    accs = [f"%{p}a{r}" for r in range(16)]
    _load_and_compute_rows_1(e, f"%{p}qwp", ln16, k4, xp_list, accs, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}ld_")

    e.insn(f"low.cond_br {has_nxt}, ^{p}next, ^{p}done : reg<amdgpu.scc>")
    e.label(f"^{p}next")
    nx_vals = [f"{ng_nxt}: reg<amdgpu.sgpr>", f"{qwp_n}: reg<amdgpu.sgpr x2>", f"{xp_n}: reg<amdgpu.sgpr x2>"]
    nx_vals += [f"{accs[r]}: reg<amdgpu.vgpr>" for r in range(16)] + [f"{sx_cur}: reg<amdgpu.vgpr>"]
    e.insn(f"low.br ^{p}hdr({', '.join(nx_vals)})")

    e.label(f"^{p}done")
    c_m1534 = e.v_mov(0xC4BFC000, f"{p}cm1534")
    red_rows = []
    for r in range(16):
        ctr = e.tmp(f"{p}ctr_{r}")
        e.insn(f"{ctr} = v_fma_f32 {c_m1534}, {sx_cur}, {accs[r]}")
        cur = ctr
        for ctrl in (353, 354, 356):
            o = e.tmp(f"{p}do_{r}_{ctrl}"); n = e.tmp(f"{p}dn_{r}_{ctrl}")
            e.insn(f"{o} = v_mov_b32_dpp16 {cur} {{dpp_ctrl = {ctrl}}}")
            e.insn(f"{n} = v_add_f32 {cur}, {o}")
            cur = n
        red_rows.append(cur)
    is_n0 = e.tmp(f"{p}in0")
    e.insn(f"{is_n0} = v_cmp_eq_i32 {n_loc}, {c_zero}")
    ex_s = e.tmp(f"{p}exs"); ex_c = e.tmp(f"{p}exc")
    e.insn(f"{ex_s}, {ex_c} = s_and_saveexec_b64 {is_n0}")
    for r in range(16):
        of = f" {{offset = {r * 4}}}" if r else ""
        e.insn(f"global_store_b32_saddr {m_row_b}, {red_rows[r]}, {out_ptr}{of}")
    e.insn(f"s_mov_b64_exec {ex_s}")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index, %gz: index) {{')
    e.emit("  %one = index.constant 1 : index\n  %w128 = index.constant 128 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%w128, %one, %one) : index")
    e.emit("} launch(%qw_pool: buffer, %meta: buffer, %x_f16: buffer, %topk_ids: buffer, %partial_f32: buffer, %M: i32, %N: i32, %sk_shift: i32, %x_per_slot: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index\n  %by = kernel.workgroup.id<y> : index\n  %bz = kernel.workgroup.id<z> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32\n  %by32 = index.cast %by : index to i32\n  %bz32 = index.cast %bz : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %by32, %bz32, %qw_pool, %meta, %x_f16, %topk_ids, %partial_f32, %M, %N, %sk_shift, %x_per_slot)")
    e.emit("      : (vector<1xi32>, i32, i32, i32, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32)\n  kernel.return\n}\n")


def emit_k3p_dedup(e, name, k4):
    p = f"kd{k4}_"
    W = 2 * k4
    n_b128 = W >> 2
    stripe_b = n_b128 * 512

    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(")
    e.emit("    %tid: reg<amdgpu.vgpr>, %bx: reg<amdgpu.sgpr>, %by: reg<amdgpu.sgpr>,")
    e.emit("    %qw_pool: reg<amdgpu.sgpr x2>, %meta: reg<amdgpu.sgpr x2>, %x_f16: reg<amdgpu.sgpr x2>,")
    e.emit("    %grp_e: reg<amdgpu.sgpr x2>, %grp_off: reg<amdgpu.sgpr x2>, %grp_cnt: reg<amdgpu.sgpr x2>,")
    e.emit("    %sorted_sl: reg<amdgpu.sgpr x2>, %sorted_tk: reg<amdgpu.sgpr x2>, %num_grp: reg<amdgpu.sgpr x2>,")
    e.emit("    %scales: reg<amdgpu.sgpr x2>, %sv: reg<amdgpu.sgpr x2>, %out_f32: reg<amdgpu.sgpr x2>,")
    e.emit("    %M: reg<amdgpu.sgpr>, %N: reg<amdgpu.sgpr>, %x_per_slot: reg<amdgpu.sgpr>) asm {")
    e.insn("%lds = storage {byte_alignment = 16, byte_length = 16384} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    v0 = e.v_mov(0, f"{p}v0")
    ng_v = e.tmp(f"{p}ngv"); ng_s = e.tmp(f"{p}ngs"); g_ok = e.tmp(f"{p}gok")
    e.insn(f"{ng_v} = global_load_b32_saddr {v0}, %num_grp")
    e.insn(f"{ng_s} = v_readfirstlane_b32 {ng_v}")
    e.insn(f"{g_ok} = s_cmp_lt_u32 %by, {ng_s}")
    e.insn(f"low.cond_br {g_ok}, ^{p}run, ^{p}exit : reg<amdgpu.scc>")

    e.label(f"^{p}run")
    w_v = e.tmp(f"{p}wv"); w_s = e.tmp(f"{p}ws")
    lane = e.tmp(f"{p}ln"); m_loc = e.tmp(f"{p}ml"); n_loc = e.tmp(f"{p}nl")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")
    e.insn(f"{m_loc} = v_lshrrev_b32_src0_inline {lane}, 3")
    e.insn(f"{n_loc} = v_and_b32_src0_inline {lane}, 7")

    s0 = e.s_mov(0, f"{p}s0"); s1 = e.s_mov(1, f"{p}s1"); s2 = e.s_mov(2, f"{p}s2")
    s3 = e.s_mov(3, f"{p}s3"); s4 = e.s_mov(4, f"{p}s4"); s8 = e.s_mov(8, f"{p}s8")
    s9 = e.s_mov(9, f"{p}s9"); s30 = e.s_mov(30, f"{p}s30"); sff = e.s_mov(0xFF, f"{p}sff")

    mg_l_s = e.tmp(f"{p}mgl"); sk_l_s = e.tmp(f"{p}skl")
    e.insn(f"{mg_l_s} = s_lshr_b32 {w_s}, {s2}")
    e.insn(f"{sk_l_s} = s_and_b32 {w_s}, {s3}")

    g_bo = e.tmp(f"{p}gbo"); g_bov = e.tmp(f"{p}gbov")
    e.insn(f"{g_bo} = s_lshl_b32 %by, {s2}")
    e.insn(f"{g_bov} = v_mov_b32_copy {g_bo}")
    eid_v = e.tmp(f"{p}eidv"); off_v = e.tmp(f"{p}offv"); cnt_v = e.tmp(f"{p}cntv")
    eid_s = e.tmp(f"{p}eids"); off_s = e.tmp(f"{p}offs"); cnt_s = e.tmp(f"{p}cnts")
    e.insn(f"{eid_v} = global_load_b32_saddr {g_bov}, %grp_e")
    e.insn(f"{off_v} = global_load_b32_saddr {g_bov}, %grp_off")
    e.insn(f"{cnt_v} = global_load_b32_saddr {g_bov}, %grp_cnt")
    e.insn(f"{eid_s} = v_readfirstlane_b32 {eid_v}")
    e.insn(f"{off_s} = v_readfirstlane_b32 {off_v}")
    e.insn(f"{cnt_s} = v_readfirstlane_b32 {cnt_v}")

    m_bo = e.tmp(f"{p}mbo"); m_bov = e.tmp(f"{p}mbov")
    e.insn(f"{m_bo} = s_lshl_b32 {eid_s}, {s4}")
    e.insn(f"{m_bov} = v_mov_b32_copy {m_bo}")
    wl_v = e.tmp(f"{p}wlv"); wh_v = e.tmp(f"{p}whv"); il_v = e.tmp(f"{p}ilv")
    e.insn(f"{wl_v} = global_load_b32_saddr {m_bov}, %meta")
    e.insn(f"{wh_v} = global_load_b32_saddr {m_bov}, %meta {{offset = 4}}")
    e.insn(f"{il_v} = global_load_b32_saddr {m_bov}, %meta {{offset = 8}}")
    wl_s = e.tmp(f"{p}wls"); wh_s = e.tmp(f"{p}whs"); il_s = e.tmp(f"{p}ils"); k4_s = e.tmp(f"{p}k4s")
    e.insn(f"{wl_s} = v_readfirstlane_b32 {wl_v}")
    e.insn(f"{wh_s} = v_readfirstlane_b32 {wh_v}")
    e.insn(f"{il_s} = v_readfirstlane_b32 {il_v}")
    e.insn(f"{k4_s} = s_and_b32 {il_s}, {sff}")

    def _store_val_lds(val_v, c_idx_s, tag):
        s12_ = e.s_mov(12, f"{tag}s12"); s9_ = e.s_mov(9, f"{tag}s9"); s8_ = e.s_mov(8, f"{tag}s8")
        skb = e.tmp(f"{tag}skb"); cb = e.tmp(f"{tag}cb"); mb = e.tmp(f"{tag}mb")
        r0s = e.tmp(f"{tag}r0s"); r1s = e.tmp(f"{tag}r1s")
        e.insn(f"{skb} = s_lshl_b32 {sk_l_s}, {s12_}")
        e.insn(f"{cb} = s_lshl_b32 {c_idx_s}, {s9_}")
        e.insn(f"{mb} = s_lshl_b32 {mg_l_s}, {s8_}")
        e.insn(f"{r0s} = s_add_u32 {skb}, {cb}")
        e.insn(f"{r1s} = s_add_u32 {r0s}, {mb}")
        lw0 = e.tmp(f"{tag}lw0"); lw1 = e.tmp(f"{tag}lw1"); lw2 = e.tmp(f"{tag}lw2"); lad = e.tmp(f"{tag}lad")
        e.insn(f"{lw0} = v_mov_b32_copy {r1s}")
        e.insn(f"{lw1} = v_lshlrev_b32_src0_inline {m_loc}, 6")
        e.insn(f"{lw2} = v_add_u32 {lw0}, {lw1}")
        e.insn(f"{lad} = v_add_u32 %lds_base, {lw2}")
        is_n0 = e.tmp(f"{tag}in0")
        e.insn(f"{is_n0} = v_cmp_eq_i32 {n_loc}, {v0}")
        exs = e.tmp(f"{tag}exs"); exc = e.tmp(f"{tag}exc")
        e.insn(f"{exs}, {exc} = s_and_saveexec_b64 {is_n0}")
        for r in range(16):
            of = f" {{offset = {r * 4}}}" if r else ""
            e.insn(f"ds_write_b32 {lad}, {val_v}{of}")
        e.insn(f"s_mov_b64_exec {exs}")

    def _reduce_store_lds(accs, sx_val, c_idx_s, c_m1534, tag):
        s12_ = e.s_mov(12, f"{tag}s12"); s9_ = e.s_mov(9, f"{tag}s9"); s8_ = e.s_mov(8, f"{tag}s8")
        skb = e.tmp(f"{tag}skb"); cb = e.tmp(f"{tag}cb"); mb = e.tmp(f"{tag}mb")
        r0s = e.tmp(f"{tag}r0s"); r1s = e.tmp(f"{tag}r1s")
        e.insn(f"{skb} = s_lshl_b32 {sk_l_s}, {s12_}")
        e.insn(f"{cb} = s_lshl_b32 {c_idx_s}, {s9_}")
        e.insn(f"{mb} = s_lshl_b32 {mg_l_s}, {s8_}")
        e.insn(f"{r0s} = s_add_u32 {skb}, {cb}")
        e.insn(f"{r1s} = s_add_u32 {r0s}, {mb}")
        lw0 = e.tmp(f"{tag}lw0"); lw1 = e.tmp(f"{tag}lw1"); lw2 = e.tmp(f"{tag}lw2"); lad = e.tmp(f"{tag}lad")
        e.insn(f"{lw0} = v_mov_b32_copy {r1s}")
        e.insn(f"{lw1} = v_lshlrev_b32_src0_inline {m_loc}, 6")
        e.insn(f"{lw2} = v_add_u32 {lw0}, {lw1}")
        e.insn(f"{lad} = v_add_u32 %lds_base, {lw2}")
        red = []
        for r in range(16):
            ctr = e.tmp(f"{tag}ctr_{r}")
            e.insn(f"{ctr} = v_fma_f32 {c_m1534}, {sx_val}, {accs[r]}")
            cur = ctr
            for ctrl in (353, 354, 356):
                o = e.tmp(f"{tag}do_{r}_{ctrl}"); n = e.tmp(f"{tag}dn_{r}_{ctrl}")
                e.insn(f"{o} = v_mov_b32_dpp16 {cur} {{dpp_ctrl = {ctrl}}}")
                e.insn(f"{n} = v_add_f32 {cur}, {o}")
                cur = n
            red.append(cur)
        is_n0 = e.tmp(f"{tag}in0")
        e.insn(f"{is_n0} = v_cmp_eq_i32 {n_loc}, {v0}")
        exs = e.tmp(f"{tag}exs"); exc = e.tmp(f"{tag}exc")
        e.insn(f"{exs}, {exc} = s_and_saveexec_b64 {is_n0}")
        for g4 in range(4):
            pk4 = e.tmp(f"{tag}wpk{g4}")
            e.insn(f"{pk4} = concat({red[4*g4]}, {red[4*g4+1]}, {red[4*g4+2]}, {red[4*g4+3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            of = f" {{offset = {g4 * 16}}}" if g4 else ""
            e.insn(f"ds_write_b128 {lad}, {pk4}{of}")
        e.insn(f"s_mov_b64_exec {exs}")

    k4_ok = e.tmp(f"{p}k4ok")
    e.insn(f"{k4_ok} = s_cmp_eq_i32 {k4_s}, {e.s_mov(k4, f'{p}ck')}")
    e.insn(f"low.cond_br {k4_ok}, ^{p}valid, ^{p}nan_loop_go : reg<amdgpu.scc>")

    e.label(f"^{p}nan_loop_go")
    c_nan = e.v_mov(0x7FC00000, f"{p}cnan")
    e.insn(f"low.br ^{p}nl({s0}: reg<amdgpu.sgpr>)")
    e.label(f"^{p}nl(%{p}nc: reg<amdgpu.sgpr>)")
    n_ok = e.tmp(f"{p}nok")
    e.insn(f"{n_ok} = s_cmp_lt_u32 %{p}nc, {cnt_s}")
    e.insn(f"low.cond_br {n_ok}, ^{p}nb, ^{p}ep_sync : reg<amdgpu.scc>")
    e.label(f"^{p}nb")
    _store_val_lds(c_nan, f"%{p}nc", f"{p}nds_")
    ncn = e.tmp(f"{p}ncn")
    e.insn(f"{ncn} = s_add_u32 %{p}nc, {s1}")
    e.insn(f"low.br ^{p}nl({ncn}: reg<amdgpu.sgpr>)")

    e.label(f"^{p}valid")
    bo_lo = e.tmp(f"{p}bolo"); bo_h0 = e.tmp(f"{p}boh0"); bo_h1 = e.tmp(f"{p}boh1"); bo_hi = e.tmp(f"{p}bohi")
    e.insn(f"{bo_lo} = s_lshl_b32 {wl_s}, {s2}")
    e.insn(f"{bo_h0} = s_lshr_b32 {wl_s}, {s30}")
    e.insn(f"{bo_h1} = s_lshl_b32 {wh_s}, {s2}")
    e.insn(f"{bo_hi} = s_or_b32 {bo_h0}, {bo_h1}")
    qw_exp_ptr = e.ptr_add_s_u64("%qw_pool", bo_lo, bo_hi)

    bx2 = e.tmp(f"{p}bx2"); mg_s = e.tmp(f"{p}mgs"); nt_s = e.tmp(f"{p}nts")
    e.insn(f"{bx2} = s_lshl_b32 %bx, {s1}")
    e.insn(f"{mg_s} = s_add_u32 {bx2}, {mg_l_s}")
    e.insn(f"{nt_s} = s_lshr_b32 %N, {s4}")
    x_row_b = e.tmp(f"{p}xrb")
    e.insn(f"{x_row_b} = s_lshl_b32 %N, {s1}")
    ln16 = e.tmp(f"{p}ln16")
    e.insn(f"{ln16} = v_lshlrev_b32_src0_inline {lane}, 4")
    is_ps = e.tmp(f"{p}isps")
    e.insn(f"{is_ps} = s_cmp_eq_i32 %x_per_slot, {s0}")

    c_ga = e.v_mov(GEN_A, f"{p}ga"); c_gb = e.v_mov(GEN_B, f"{p}gb")
    c_zero = e.v_mov(0, f"{p}cz"); c_bias = e.v_mov(SAD_BIAS, f"{p}cb")
    c_m16 = e.v_mov(0xFFFF, f"{p}cm16"); c_sh16 = e.v_mov(16, f"{p}csh16")
    c_m1534 = e.v_mov(0xC4BFC000, f"{p}cm1534"); z_v = e.v_mov(0, f"{p}az")

    ng_cnt_s = e.tmp(f"{p}ngc"); ng_h0 = e.tmp(f"{p}ngh0"); ng_h = e.tmp(f"{p}ngh")
    e.insn(f"{ng_cnt_s} = s_lshr_b32 {nt_s}, {s3}")
    e.insn(f"{ng_h0} = s_add_u32 {ng_cnt_s}, {s3}")
    e.insn(f"{ng_h} = s_lshr_b32 {ng_h0}, {s2}")
    ng_st = e.tmp(f"{p}ngst"); ng_e0 = e.tmp(f"{p}nge0"); ng_en = e.tmp(f"{p}ngen")
    e.insn(f"{ng_st} = s_mul_i32 {sk_l_s}, {ng_h}")
    e.insn(f"{ng_e0} = s_add_u32 {ng_st}, {ng_h}")
    e.insn(f"{ng_en} = s_min_u32 {ng_e0}, {ng_cnt_s}")

    s_stb = e.s_mov(stripe_b, f"{p}stb")
    mg_b = e.tmp(f"{p}mgb"); mg_lo = e.tmp(f"{p}mglo"); mg_hi = e.tmp(f"{p}mghi")
    e.insn(f"{mg_b} = s_mul_i32 {ng_cnt_s}, {s_stb}")
    e.insn(f"{mg_lo} = s_mul_i32 {mg_s}, {mg_b}")
    e.insn(f"{mg_hi} = s_mul_hi_u32 {mg_s}, {mg_b}")
    qw_mg0 = e.ptr_add_s_u64(qw_exp_ptr, mg_lo, mg_hi)
    st_lo = e.tmp(f"{p}stlo"); st_hi = e.tmp(f"{p}sthi")
    e.insn(f"{st_lo} = s_mul_i32 {ng_st}, {s_stb}")
    e.insn(f"{st_hi} = s_mul_hi_u32 {ng_st}, {s_stb}")
    qw_mg = e.ptr_add_s_u64(qw_mg0, st_lo, st_hi)

    x_off_init = e.tmp(f"{p}xoi")
    e.insn(f"{x_off_init} = v_lshlrev_b32_src0_inline {n_loc}, 5")
    x_st_b_s = e.s_mov(256, f"{p}xstb")
    x_st_init = e.tmp(f"{p}xsti")
    e.insn(f"{x_st_init} = s_mul_i32 {ng_st}, {x_st_b_s}")

    def _load_x_ptr(c_idx_s, tag):
        oi = e.tmp(f"{tag}oi"); ob = e.tmp(f"{tag}ob"); ov = e.tmp(f"{tag}ov")
        tv = e.tmp(f"{tag}tv"); sv_ = e.tmp(f"{tag}sv")
        e.insn(f"{oi} = s_add_u32 {off_s}, {c_idx_s}")
        e.insn(f"{ob} = s_lshl_b32 {oi}, {s2}")
        e.insn(f"{ov} = v_mov_b32_copy {ob}")
        e.insn(f"{tv} = global_load_b32_saddr {ov}, %sorted_tk")
        e.insn(f"{sv_} = global_load_b32_saddr {ov}, %sorted_sl")
        ts = e.tmp(f"{tag}ts"); ss_ = e.tmp(f"{tag}ss"); xid = e.tmp(f"{tag}xid")
        xto = e.tmp(f"{tag}xto"); xto2 = e.tmp(f"{tag}xto2")
        e.insn(f"{ts} = v_readfirstlane_b32 {tv}")
        e.insn(f"{ss_} = v_readfirstlane_b32 {sv_}")
        e.insn(f"{xid} = s_cselect_b32 {ts}, {ss_}, {is_ps}")
        e.insn(f"{xto} = s_mul_i32 {xid}, {x_row_b}")
        e.insn(f"{xto2} = s_add_u32 {xto}, {x_st_init}")
        return e.ptr_add_s_u64("%x_f16", xto2)

    has_ng = e.tmp(f"{p}hng")
    e.insn(f"{has_ng} = s_cmp_lt_u32 {ng_st}, {ng_en}")
    e.insn(f"low.cond_br {has_ng}, ^{p}outer_go, ^{p}zloop_go : reg<amdgpu.scc>")

    e.label(f"^{p}zloop_go")
    e.insn(f"low.br ^{p}zl({s0}: reg<amdgpu.sgpr>)")
    e.label(f"^{p}zl(%{p}zc: reg<amdgpu.sgpr>)")
    z_ok = e.tmp(f"{p}zok")
    e.insn(f"{z_ok} = s_cmp_lt_u32 %{p}zc, {cnt_s}")
    e.insn(f"low.cond_br {z_ok}, ^{p}zb, ^{p}ep_sync : reg<amdgpu.scc>")
    e.label(f"^{p}zb")
    _store_val_lds(c_zero, f"%{p}zc", f"{p}zds_")
    zcn = e.tmp(f"{p}zcn")
    e.insn(f"{zcn} = s_add_u32 %{p}zc, {s1}")
    e.insn(f"low.br ^{p}zl({zcn}: reg<amdgpu.sgpr>)")

    e.label(f"^{p}outer_go")
    e.insn(f"low.br ^{p}outer({s0}: reg<amdgpu.sgpr>)")
    e.label(f"^{p}outer(%{p}ci: reg<amdgpu.sgpr>)")
    has_any = e.tmp(f"{p}hany")
    e.insn(f"{has_any} = s_cmp_lt_u32 %{p}ci, {cnt_s}")
    e.insn(f"low.cond_br {has_any}, ^{p}outer_go2, ^{p}ep_sync : reg<amdgpu.scc>")
    e.label(f"^{p}outer_go2")
    rem = e.tmp(f"{p}rem"); has_2 = e.tmp(f"{p}h2")
    e.insn(f"{rem} = s_sub_u32 {cnt_s}, %{p}ci")
    e.insn(f"{has_2} = s_cmp_ge_u32 {rem}, {s2}")
    e.insn(f"low.cond_br {has_2}, ^{p}pair_pre, ^{p}s1_pre : reg<amdgpu.scc>")

    # 2-token reuse path
    e.label(f"^{p}pair_pre")
    ci1 = e.tmp(f"{p}ci1")
    e.insn(f"{ci1} = s_add_u32 %{p}ci, {s1}")
    xp0_i = _load_x_ptr(f"%{p}ci", f"{p}p2x0")
    xp1_i = _load_x_ptr(ci1, f"{p}p2x1")
    p2_in = [f"{ng_st}: reg<amdgpu.sgpr>", f"{qw_mg}: reg<amdgpu.sgpr x2>", f"{xp0_i}: reg<amdgpu.sgpr x2>", f"{xp1_i}: reg<amdgpu.sgpr x2>"] + [f"{z_v}: reg<amdgpu.vgpr>"] * 34
    e.insn(f"low.br ^{p}p2hdr({', '.join(p2_in)})")
    p2_ar = [f"%{p}p2ng: reg<amdgpu.sgpr>", f"%{p}p2qw: reg<amdgpu.sgpr x2>", f"%{p}p2x0: reg<amdgpu.sgpr x2>", f"%{p}p2x1: reg<amdgpu.sgpr x2>"]
    p2_ar += [f"%{p}p2a{r}: reg<amdgpu.vgpr>" for r in range(16)] + [f"%{p}p2b{r}: reg<amdgpu.vgpr>" for r in range(16)]
    p2_ar += [f"%{p}p2sa: reg<amdgpu.vgpr>", f"%{p}p2sb: reg<amdgpu.vgpr>"]
    e.label(f"^{p}p2hdr({', '.join(p2_ar)})")
    ng2_n = e.tmp(f"{p}ng2n"); has2_n = e.tmp(f"{p}h2n")
    e.insn(f"{ng2_n} = s_add_u32 %{p}p2ng, {s1}")
    e.insn(f"{has2_n} = s_cmp_lt_u32 {ng2_n}, {ng_en}")
    qw2_n = e.ptr_add_s_u64(f"%{p}p2qw", s_stb)
    x0_n = e.ptr_add_s_u64(f"%{p}p2x0", x_st_b_s)
    x1_n = e.ptr_add_s_u64(f"%{p}p2x1", x_st_b_s)
    xv0a = e.tmp(f"{p}x0a"); xv1a = e.tmp(f"{p}x1a"); xv0b = e.tmp(f"{p}x0b"); xv1b = e.tmp(f"{p}x1b")
    e.insn(f"{xv0a} = global_load_b128_saddr {x_off_init}, %{p}p2x0")
    e.insn(f"{xv1a} = global_load_b128_saddr {x_off_init}, %{p}p2x0 {{offset = 16}}")
    e.insn(f"{xv0b} = global_load_b128_saddr {x_off_init}, %{p}p2x1")
    e.insn(f"{xv1b} = global_load_b128_saddr {x_off_init}, %{p}p2x1 {{offset = 16}}")
    xp0 = [e.tmp(f"{p}u0_{j}") for j in range(8)]; xp1 = [e.tmp(f"{p}u1_{j}") for j in range(8)]
    for j in range(4):
        e.insn(f"{xp0[j]} = slice {xv0a}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{xp0[4+j]} = slice {xv1a}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{xp1[j]} = slice {xv0b}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{xp1[4+j]} = slice {xv1b}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
    sa_c = _sum_xp(e, xp0, f"%{p}p2sa", f"{p}sa_")
    sb_c = _sum_xp(e, xp1, f"%{p}p2sb", f"{p}sb_")
    aa = [f"%{p}p2a{r}" for r in range(16)]; bb = [f"%{p}p2b{r}" for r in range(16)]
    _load_and_compute_rows_2(e, f"%{p}p2qw", ln16, k4, xp0, xp1, aa, bb, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}2_")
    e.insn(f"low.cond_br {has2_n}, ^{p}p2nxt, ^{p}p2done : reg<amdgpu.scc>")
    e.label(f"^{p}p2nxt")
    nx2 = [f"{ng2_n}: reg<amdgpu.sgpr>", f"{qw2_n}: reg<amdgpu.sgpr x2>", f"{x0_n}: reg<amdgpu.sgpr x2>", f"{x1_n}: reg<amdgpu.sgpr x2>"]
    nx2 += [f"{v}: reg<amdgpu.vgpr>" for v in aa] + [f"{v}: reg<amdgpu.vgpr>" for v in bb] + [f"{sa_c}: reg<amdgpu.vgpr>", f"{sb_c}: reg<amdgpu.vgpr>"]
    e.insn(f"low.br ^{p}p2hdr({', '.join(nx2)})")
    e.label(f"^{p}p2done")
    _reduce_store_lds(aa, sa_c, f"%{p}ci", c_m1534, f"{p}rd2a_")
    _reduce_store_lds(bb, sb_c, ci1, c_m1534, f"{p}rd2b_")
    ci_n2 = e.tmp(f"{p}cin2")
    e.insn(f"{ci_n2} = s_add_u32 %{p}ci, {s2}")
    e.insn(f"low.br ^{p}outer({ci_n2}: reg<amdgpu.sgpr>)")

    # 1-token tail path
    e.label(f"^{p}s1_pre")
    xp_i = _load_x_ptr(f"%{p}ci", f"{p}s1x")
    p1_in = [f"{ng_st}: reg<amdgpu.sgpr>", f"{qw_mg}: reg<amdgpu.sgpr x2>", f"{xp_i}: reg<amdgpu.sgpr x2>"] + [f"{z_v}: reg<amdgpu.vgpr>"] * 17
    e.insn(f"low.br ^{p}p1hdr({', '.join(p1_in)})")
    p1_ar = [f"%{p}p1ng: reg<amdgpu.sgpr>", f"%{p}p1qw: reg<amdgpu.sgpr x2>", f"%{p}p1x: reg<amdgpu.sgpr x2>"]
    p1_ar += [f"%{p}p1a{r}: reg<amdgpu.vgpr>" for r in range(16)] + [f"%{p}p1sx: reg<amdgpu.vgpr>"]
    e.label(f"^{p}p1hdr({', '.join(p1_ar)})")
    ng1_n = e.tmp(f"{p}ng1n"); has1_n = e.tmp(f"{p}h1n")
    e.insn(f"{ng1_n} = s_add_u32 %{p}p1ng, {s1}")
    e.insn(f"{has1_n} = s_cmp_lt_u32 {ng1_n}, {ng_en}")
    qw1_n = e.ptr_add_s_u64(f"%{p}p1qw", s_stb)
    x_n1 = e.ptr_add_s_u64(f"%{p}p1x", x_st_b_s)
    xv0 = e.tmp(f"{p}s1xv0"); xv1 = e.tmp(f"{p}s1xv1")
    e.insn(f"{xv0} = global_load_b128_saddr {x_off_init}, %{p}p1x")
    e.insn(f"{xv1} = global_load_b128_saddr {x_off_init}, %{p}p1x {{offset = 16}}")
    xp = [e.tmp(f"{p}s1u_{j}") for j in range(8)]
    for j in range(4):
        e.insn(f"{xp[j]} = slice {xv0}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{xp[4+j]} = slice {xv1}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
    sx1 = _sum_xp(e, xp, f"%{p}p1sx", f"{p}sx1_")
    accs1 = [f"%{p}p1a{r}" for r in range(16)]
    _load_and_compute_rows_1(e, f"%{p}p1qw", ln16, k4, xp, accs1, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}1_")
    e.insn(f"low.cond_br {has1_n}, ^{p}p1nxt, ^{p}p1done : reg<amdgpu.scc>")
    e.label(f"^{p}p1nxt")
    nx1 = [f"{ng1_n}: reg<amdgpu.sgpr>", f"{qw1_n}: reg<amdgpu.sgpr x2>", f"{x_n1}: reg<amdgpu.sgpr x2>"] + [f"{v}: reg<amdgpu.vgpr>" for v in accs1] + [f"{sx1}: reg<amdgpu.vgpr>"]
    e.insn(f"low.br ^{p}p1hdr({', '.join(nx1)})")
    e.label(f"^{p}p1done")
    _reduce_store_lds(accs1, sx1, f"%{p}ci", c_m1534, f"{p}rd1_")
    e.insn(f"low.br ^{p}ep_sync")

    # Epilogue (exact match to htr_w11_soa_moe_dedup_kswitch)
    e.label(f"^{p}ep_sync")
    e.insn("s_barrier")
    is_w0 = e.tmp(f"{p}isw0")
    e.insn(f"{is_w0} = s_cmp_eq_i32 {w_s}, {s0}")
    e.insn(f"low.cond_br {is_w0}, ^{p}ep_w0, ^{p}exit : reg<amdgpu.scc>")

    e.label(f"^{p}ep_w0")
    lx16 = e.tmp(f"{p}elx16"); lx8 = e.tmp(f"{p}elx8"); l_rd = e.tmp(f"{p}elrd")
    e.insn(f"{lx16} = v_lshlrev_b32_src0_inline {lane}, 4")
    e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {lane}, 3")
    e.insn(f"{l_rd} = v_add_u32 %lds_base, {lx16}")
    sc_rb = e.tmp(f"{p}scrb"); sc_of = e.tmp(f"{p}scof"); bx_x256 = e.tmp(f"{p}bx256")
    sc_s = e.tmp(f"{p}scs"); sc_v = e.tmp(f"{p}scv"); sc_ad = e.tmp(f"{p}scad")
    e.insn(f"{sc_rb} = s_lshl_b32 %M, {s1}")
    e.insn(f"{sc_of} = s_mul_i32 {eid_s}, {sc_rb}")
    e.insn(f"{bx_x256} = s_lshl_b32 %bx, {s8}")
    e.insn(f"{sc_s} = s_add_u32 {sc_of}, {bx_x256}")
    e.insn(f"{sc_v} = v_mov_b32_copy {sc_s}")
    e.insn(f"{sc_ad} = v_add_u32 {sc_v}, {lx8}")
    sc0 = e.tmp(f"{p}esc0"); sc1 = e.tmp(f"{p}esc1")
    e.insn(f"{sc0} = global_load_b32_saddr {sc_ad}, %scales")
    e.insn(f"{sc1} = global_load_b32_saddr {sc_ad}, %scales {{offset = 4}}")
    sfs = [e.tmp(f"{p}esf{j}") for j in range(4)]
    e.insn(f"{sfs[0]} = v_cvt_f32_f16 {sc0}")
    e.insn(f"{sfs[1]} = v_cvt_f32_f16_input_high {sc0}")
    e.insn(f"{sfs[2]} = v_cvt_f32_f16 {sc1}")
    e.insn(f"{sfs[3]} = v_cvt_f32_f16_input_high {sc1}")

    sv_rb = e.tmp(f"{p}svrb"); sv_of = e.tmp(f"{p}svof"); bx_x16 = e.tmp(f"{p}bx16")
    sv_s = e.tmp(f"{p}svs"); sv_v = e.tmp(f"{p}svv")
    e.insn(f"{sv_rb} = s_lshr_b32 %M, {s3}")
    e.insn(f"{sv_of} = s_mul_i32 {eid_s}, {sv_rb}")
    e.insn(f"{bx_x16} = s_lshl_b32 %bx, {s4}")
    e.insn(f"{sv_s} = s_add_u32 {sv_of}, {bx_x16}")
    e.insn(f"{sv_v} = v_mov_b32_copy {sv_s}")
    lw_sv = e.tmp(f"{p}lwsv"); lwx4_sv = e.tmp(f"{p}lwx4sv"); sv_ad = e.tmp(f"{p}svad"); sv_u32 = e.tmp(f"{p}svu32")
    ln_sv = e.tmp(f"{p}lnsv"); sv_sh = e.tmp(f"{p}svsh"); sv4 = e.tmp(f"{p}sv4")
    e.insn(f"{lw_sv} = v_lshrrev_b32_src0_inline {lane}, 3")
    e.insn(f"{lwx4_sv} = v_lshlrev_b32_src0_inline {lw_sv}, 2")
    e.insn(f"{sv_ad} = v_add_u32 {sv_v}, {lwx4_sv}")
    e.insn(f"{sv_u32} = global_load_b32_saddr {sv_ad}, %sv")
    e.insn(f"{ln_sv} = v_and_b32_src0_inline {lane}, 7")
    e.insn(f"{sv_sh} = v_lshlrev_b32_src0_inline {ln_sv}, 2")
    e.insn(f"{sv4} = v_lshrrev_b32 {sv_sh}, {sv_u32}")
    sv_masks = []
    for j in range(4):
        src_sv = sv4 if j == 0 else e.tmp(f"{p}svs{j}")
        if j > 0: e.insn(f"{src_sv} = v_lshrrev_b32_src0_inline {sv4}, {j}")
        sb = e.tmp(f"{p}svb{j}"); sm = e.tmp(f"{p}svm{j}")
        e.insn(f"{sb} = v_and_b32_src0_inline {src_sv}, 1")
        e.insn(f"{sm} = v_lshlrev_b32_src0_inline {sb}, 31")
        sv_masks.append(sm)

    c_inv = e.v_mov(U32_CBSCALE_INV_SQRT128, f"{p}ecinv")
    out_rb = e.tmp(f"{p}orb"); blk_b = e.tmp(f"{p}obb")
    e.insn(f"{out_rb} = s_lshl_b32 %M, {s2}")
    e.insn(f"{blk_b} = s_lshl_b32 %bx, {s9}")
    for c in range(8):
        c_s = e.s_mov(c, f"{p}epc{c}"); c_ok = e.tmp(f"{p}epok{c}")
        e.insn(f"{c_ok} = s_cmp_lt_u32 {c_s}, {cnt_s}")
        b_do = f"^{p}ep_do_{c}"
        b_nx = f"^{p}ep_nx_{c}" if c < 7 else f"^{p}exit"
        e.insn(f"low.cond_br {c_ok}, {b_do}, {b_nx} : reg<amdgpu.scc>")
        e.label(b_do)
        ysc = []
        for j in range(4):
            y0 = e.tmp(f"{p}ey0_{c}_{j}"); y1 = e.tmp(f"{p}ey1_{c}_{j}")
            y2 = e.tmp(f"{p}ey2_{c}_{j}"); y3 = e.tmp(f"{p}ey3_{c}_{j}")
            s01 = e.tmp(f"{p}es01_{c}_{j}"); s23 = e.tmp(f"{p}es23_{c}_{j}"); ys = e.tmp(f"{p}eys_{c}_{j}")
            t = e.tmp(f"{p}eysc{c}_{j}")
            e.insn(f"{y0} = ds_read_b32 {l_rd} {{offset = {0 + c * 512 + j * 4}}}")
            e.insn(f"{y1} = ds_read_b32 {l_rd} {{offset = {4096 + c * 512 + j * 4}}}")
            e.insn(f"{y2} = ds_read_b32 {l_rd} {{offset = {8192 + c * 512 + j * 4}}}")
            e.insn(f"{y3} = ds_read_b32 {l_rd} {{offset = {12288 + c * 512 + j * 4}}}")
            e.insn(f"{s01} = v_add_f32 {y0}, {y1}")
            e.insn(f"{s23} = v_add_f32 {y2}, {y3}")
            e.insn(f"{ys} = v_add_f32 {s01}, {s23}")
            e.insn(f"{t} = v_mul_f32 {ys}, {sfs[j]}")
            ysc.append(t)
        hf = e.fwht128_wave4(ysc, lane)
        sl_oi = e.tmp(f"{p}sloi{c}"); sl_ob = e.tmp(f"{p}slob{c}"); sl_ov = e.tmp(f"{p}slov{c}")
        sl_v = e.tmp(f"{p}slvo{c}"); sl_s = e.tmp(f"{p}slso{c}")
        e.insn(f"{sl_oi} = s_add_u32 {off_s}, {c_s}")
        e.insn(f"{sl_ob} = s_lshl_b32 {sl_oi}, {s2}")
        e.insn(f"{sl_ov} = v_mov_b32_copy {sl_ob}")
        e.insn(f"{sl_v} = global_load_b32_saddr {sl_ov}, %sorted_sl")
        e.insn(f"{sl_s} = v_readfirstlane_b32 {sl_v}")
        otb = e.tmp(f"{p}otb{c}"); obs = e.tmp(f"{p}obs{c}"); obv = e.tmp(f"{p}obv{c}"); oad = e.tmp(f"{p}oad{c}")
        e.insn(f"{otb} = s_mul_i32 {sl_s}, {out_rb}")
        e.insn(f"{obs} = s_add_u32 {otb}, {blk_b}")
        e.insn(f"{obv} = v_mov_b32_copy {obs}")
        e.insn(f"{oad} = v_add_u32 {obv}, {lx16}")
        for j in range(4):
            ym = e.tmp(f"{p}eym{c}_{j}"); yf = e.tmp(f"{p}eyf{c}_{j}")
            e.insn(f"{ym} = v_mul_f32 {hf[j]}, {c_inv}")
            e.insn(f"{yf} = v_xor_b32 {ym}, {sv_masks[j]}")
            e.insn(f"global_store_b32_saddr {oad}, {yf}, %out_f32 {{offset = {j * 4}}}")
        e.insn(f"low.br {b_nx}")
        if c < 7: e.label(b_nx)

    e.label(f"^{p}exit")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index, %gz: index) {{')
    e.emit("  %one = index.constant 1 : index\n  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%qw_pool: buffer, %meta: buffer, %x_f16: buffer, %grp_e: buffer, %grp_off: buffer, %grp_cnt: buffer, %sorted_sl: buffer, %sorted_tk: buffer, %num_grp: buffer, %scales: buffer, %sv: buffer, %out_f32: buffer, %M: i32, %N: i32, %x_per_slot: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index\n  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32\n  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %by32, %qw_pool, %meta, %x_f16, %grp_e, %grp_off, %grp_cnt, %sorted_sl, %sorted_tk, %num_grp, %scales, %sv, %out_f32, %M, %N, %x_per_slot)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32)\n  kernel.return\n}\n")


def emit_k3p_few_module(path):
    """Dedicated branchless FP16 few-token (1..6) prefill kernels for k4 in {12, 16}."""
    import gen_moe_few as gmf
    e = Emitter()
    e.emit("// Generated by tools/kernelgen/gen_moe_k3p.py (few 1..6 tok/expert)")
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()

    orig_few_k4 = gmf.FEW_K4
    orig_x_lds = gmf.X_LDS
    try:
        for name, fused, k4 in [
            ("k3p_moe_f16_fused_few_k12", True, 12),
            ("k3p_moe_f16_few_k12", False, 12),
            ("k3p_moe_f16_few_k16", False, 16),
        ]:
            nb = (2 * k4) >> 2  # 6 for k12, 8 for k16
            gmf.FEW_K4 = (k4,)
            gmf.X_LDS = 2048 * nb  # 12288 for k12, 16384 for k16
            gmf.emit_few(e, name, fused)
    finally:
        gmf.FEW_K4 = orig_few_k4
        gmf.X_LDS = orig_x_lds

    with open(path, "w") as f:
        f.write(e.text())


def emit_k3p_f16_module(path):
    """Dedicated branchless FP16 WMMA prefill kernels (7..64 and 65..256) for k4 in {12, 16}."""
    import gen_moe_f16 as gmf16
    src = open(gmf16.__file__, "r").read()
    e = Emitter()
    e.emit("// Generated by tools/kernelgen/gen_moe_k3p.py (FP16 WMMA prefill)")
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()

    ns = dict(globals())
    ns["e"] = e
    ns["FEW_K4"] = ()
    ns["FEW_MAX"] = FEW_MAX
    lines = src.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("def emit_moe_launch2"))
    end = next(i for i, l in enumerate(lines) if l.strip().startswith('emit_f16_cx("htr_w11_moe_f16_s64'))
    body = "\n".join(l[4:] if l.startswith("    ") else l for l in lines[start:end])
    exec(compile(body, "gen_moe_f16_defs", "exec"), ns)

    emit_cx = ns["emit_f16_cx"]
    emit_g = ns["emit_f16_g"]

    ns["HOT_W2_K4"] = (12,)
    ns["FEW_K4"] = ()
    emit_g("k3p_moe_f16_fused64_k12",  0,  64, "kfu64_12", 1)
    emit_g("k3p_moe_f16_fused256_k12", 64, 256, "kfu256_12", 1)
    emit_cx("k3p_moe_f16_s64_k12",     0,  64, "ks64_12")
    emit_g("k3p_moe_f16_g256_k12",     64, 256, "kg256_12", 0)

    ns["HOT_W2_K4"] = (16,)
    ns["FEW_K4"] = ()
    emit_cx("k3p_moe_f16_s64_k16",     0,  64, "ks64_16")
    emit_g("k3p_moe_f16_g256_k16",     64, 256, "kg256_16", 0)

    with open(path, "w") as f:
        f.write(e.text())


def _emit_row_N(e, words_map, r, k4, xps, accs, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, pfx):
    sts = _extract16(e, words_map, r, k4, c_m16, c_sh16, {}, pfx)
    nt = len(xps)
    cur = list(accs)
    for qp in range(8):
        ha = e.tmp(f"{pfx}ha_{r}_{qp}"); hb = e.tmp(f"{pfx}hb_{r}_{qp}")
        lo = e.tmp(f"{pfx}lo_{r}_{qp}"); pk = e.tmp(f"{pfx}pk_{r}_{qp}")
        e.insn(f"{ha} = v_mad_u32_u24 {sts[2*qp]}, {c_ga}, {c_gb}")
        e.insn(f"{hb} = v_mad_u32_u24 {sts[2*qp+1]}, {c_ga}, {c_gb}")
        e.insn(f"{lo} = v_sad_u8 {ha}, {c_zero}, {c_bias}")
        e.insn(f"{pk} = v_sad_hi_u8 {hb}, {c_zero}, {lo}")
        for t in range(nt):
            nx = e.tmp(f"{pfx}n{t}_{r}_{qp}")
            e.insn(f"{nx} = v_dot2_f32_f16 {pk}, {xps[t][qp]}, {cur[t]}")
            cur[t] = nx
    return cur

def _load_and_compute_rows_N(e, qwp_s, ln16, k4, xps, accs_per_tok, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, p):
    nt = len(xps)
    if k4 == 12:
        qs = []
        for b in range(6):
            v = e.tmp(f"{p}q{b}")
            oa = f" {{offset = {b * 512}, slc = 1, dlc = 1}}" if b else " {slc = 1, dlc = 1}"
            e.insn(f"{v} = global_load_b128_saddr {ln16}, {qwp_s}{oa}")
            qs.append(v)
        wmap = {}
        for b in range(6):
            for j in range(4):
                w = e.tmp(f"{p}w{b}_{j}")
                e.insn(f"{w} = slice {qs[b]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                wmap[b * 4 + j] = w
        for r in range(16):
            row_in = [accs_per_tok[t][r] for t in range(nt)]
            row_out = _emit_row_N(e, wmap, r, 12, xps, row_in, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}r{r}_")
            for t in range(nt): accs_per_tok[t][r] = row_out[t]
    else:
        q7 = e.tmp(f"{p}q7")
        e.insn(f"{q7} = global_load_b128_saddr {ln16}, {qwp_s} {{offset = 3584, slc = 1, dlc = 1}}")
        q03 = []
        for b in range(4):
            v = e.tmp(f"{p}q{b}")
            oa = f" {{offset = {b * 512}, slc = 1, dlc = 1}}" if b else " {slc = 1, dlc = 1}"
            e.insn(f"{v} = global_load_b128_saddr {ln16}, {qwp_s}{oa}")
            q03.append(v)
        w31 = e.tmp(f"{p}w31")
        e.insn(f"{w31} = slice {q7}[3] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        wmap0 = {31: w31}
        for b in range(4):
            for j in range(4):
                w = e.tmp(f"{p}w{b}_{j}")
                e.insn(f"{w} = slice {q03[b]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                wmap0[b * 4 + j] = w
        for r in range(8):
            row_in = [accs_per_tok[t][r] for t in range(nt)]
            row_out = _emit_row_N(e, wmap0, r, 16, xps, row_in, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}r{r}_")
            for t in range(nt): accs_per_tok[t][r] = row_out[t]
        q46 = []
        for b in range(4, 7):
            v = e.tmp(f"{p}q{b}")
            e.insn(f"{v} = global_load_b128_saddr {ln16}, {qwp_s} {{offset = {b * 512}, slc = 1, dlc = 1}}")
            q46.append(v)
        wmap1 = {15: wmap0[15], 31: w31}
        for bi, b in enumerate(range(4, 7)):
            for j in range(4):
                w = e.tmp(f"{p}w{b}_{j}")
                e.insn(f"{w} = slice {q46[bi]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                wmap1[b * 4 + j] = w
        for j in range(3):
            w = e.tmp(f"{p}w7_{j}")
            e.insn(f"{w} = slice {q7}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            wmap1[28 + j] = w
        for r in range(8, 16):
            row_in = [accs_per_tok[t][r] for t in range(nt)]
            row_out = _emit_row_N(e, wmap1, r, 16, xps, row_in, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}r{r}_")
            for t in range(nt): accs_per_tok[t][r] = row_out[t]

def emit_k3p_dedup_multi(e, name, k4, max_nt, out_bf16=False):
    p = f"km{max_nt}_{k4}_"
    W = 2 * k4
    n_b128 = W >> 2
    stripe_b = n_b128 * 512

    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(")
    e.emit("    %tid: reg<amdgpu.vgpr>, %bx: reg<amdgpu.sgpr>, %by: reg<amdgpu.sgpr>,")
    e.emit("    %qw_pool: reg<amdgpu.sgpr x2>, %meta: reg<amdgpu.sgpr x2>, %x_f16: reg<amdgpu.sgpr x2>,")
    e.emit("    %grp_e: reg<amdgpu.sgpr x2>, %grp_off: reg<amdgpu.sgpr x2>, %grp_cnt: reg<amdgpu.sgpr x2>,")
    e.emit("    %sorted_sl: reg<amdgpu.sgpr x2>, %sorted_tk: reg<amdgpu.sgpr x2>, %num_grp: reg<amdgpu.sgpr x2>,")
    e.emit("    %scales: reg<amdgpu.sgpr x2>, %sv: reg<amdgpu.sgpr x2>, %out_f32: reg<amdgpu.sgpr x2>,")
    e.emit("    %M: reg<amdgpu.sgpr>, %N: reg<amdgpu.sgpr>, %x_per_slot: reg<amdgpu.sgpr>) asm {")
    e.insn("%lds = storage {byte_alignment = 16, byte_length = 16384} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    v0 = e.v_mov(0, f"{p}v0")
    ng_v = e.tmp(f"{p}ngv"); ng_s = e.tmp(f"{p}ngs"); g_ok = e.tmp(f"{p}gok")
    e.insn(f"{ng_v} = global_load_b32_saddr {v0}, %num_grp")
    e.insn(f"{ng_s} = v_readfirstlane_b32 {ng_v}")
    e.insn(f"{g_ok} = s_cmp_lt_u32 %by, {ng_s}")
    e.insn(f"low.cond_br {g_ok}, ^{p}run, ^{p}exit : reg<amdgpu.scc>")

    e.label(f"^{p}run")
    w_v = e.tmp(f"{p}wv"); w_s = e.tmp(f"{p}ws")
    lane = e.tmp(f"{p}ln"); m_loc = e.tmp(f"{p}ml"); n_loc = e.tmp(f"{p}nl")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")
    e.insn(f"{m_loc} = v_lshrrev_b32_src0_inline {lane}, 3")
    e.insn(f"{n_loc} = v_and_b32_src0_inline {lane}, 7")

    sc = {n: e.s_mov(n, f"{p}s{n}") for n in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 30, 255)}
    mg_l_s = e.tmp(f"{p}mgl"); sk_l_s = e.tmp(f"{p}skl")
    e.insn(f"{mg_l_s} = s_lshr_b32 {w_s}, {sc[2]}")
    e.insn(f"{sk_l_s} = s_and_b32 {w_s}, {sc[3]}")

    g_bo = e.tmp(f"{p}gbo"); g_bov = e.tmp(f"{p}gbov")
    e.insn(f"{g_bo} = s_lshl_b32 %by, {sc[2]}")
    e.insn(f"{g_bov} = v_mov_b32_copy {g_bo}")
    eid_v = e.tmp(f"{p}eidv"); off_v = e.tmp(f"{p}offv"); cnt_v = e.tmp(f"{p}cntv")
    eid_s = e.tmp(f"{p}eids"); off_s = e.tmp(f"{p}offs"); cnt_s = e.tmp(f"{p}cnts")
    e.insn(f"{eid_v} = global_load_b32_saddr {g_bov}, %grp_e")
    e.insn(f"{off_v} = global_load_b32_saddr {g_bov}, %grp_off")
    e.insn(f"{cnt_v} = global_load_b32_saddr {g_bov}, %grp_cnt")
    e.insn(f"{eid_s} = v_readfirstlane_b32 {eid_v}")
    e.insn(f"{off_s} = v_readfirstlane_b32 {off_v}")
    e.insn(f"{cnt_s} = v_readfirstlane_b32 {cnt_v}")

    m_bo = e.tmp(f"{p}mbo"); m_bov = e.tmp(f"{p}mbov")
    e.insn(f"{m_bo} = s_lshl_b32 {eid_s}, {sc[4]}")
    e.insn(f"{m_bov} = v_mov_b32_copy {m_bo}")
    wl_v = e.tmp(f"{p}wlv"); wh_v = e.tmp(f"{p}whv"); il_v = e.tmp(f"{p}ilv")
    e.insn(f"{wl_v} = global_load_b32_saddr {m_bov}, %meta")
    e.insn(f"{wh_v} = global_load_b32_saddr {m_bov}, %meta {{offset = 4}}")
    e.insn(f"{il_v} = global_load_b32_saddr {m_bov}, %meta {{offset = 8}}")
    wl_s = e.tmp(f"{p}wls"); wh_s = e.tmp(f"{p}whs"); il_s = e.tmp(f"{p}ils"); k4_s = e.tmp(f"{p}k4s")
    e.insn(f"{wl_s} = v_readfirstlane_b32 {wl_v}")
    e.insn(f"{wh_s} = v_readfirstlane_b32 {wh_v}")
    e.insn(f"{il_s} = v_readfirstlane_b32 {il_v}")
    e.insn(f"{k4_s} = s_and_b32 {il_s}, {sc[255]}")

    def _store_val_lds(val_v, c_idx_s, tag):
        s12_ = e.s_mov(12, f"{tag}s12"); s9_ = e.s_mov(9, f"{tag}s9"); s8_ = e.s_mov(8, f"{tag}s8")
        skb = e.tmp(f"{tag}skb"); cb = e.tmp(f"{tag}cb"); mb = e.tmp(f"{tag}mb")
        r0s = e.tmp(f"{tag}r0s"); r1s = e.tmp(f"{tag}r1s")
        e.insn(f"{skb} = s_lshl_b32 {sk_l_s}, {s12_}")
        e.insn(f"{cb} = s_lshl_b32 {c_idx_s}, {s9_}")
        e.insn(f"{mb} = s_lshl_b32 {mg_l_s}, {s8_}")
        e.insn(f"{r0s} = s_add_u32 {skb}, {cb}")
        e.insn(f"{r1s} = s_add_u32 {r0s}, {mb}")
        lw0 = e.tmp(f"{tag}lw0"); lw1 = e.tmp(f"{tag}lw1"); lw2 = e.tmp(f"{tag}lw2"); lad = e.tmp(f"{tag}lad")
        e.insn(f"{lw0} = v_mov_b32_copy {r1s}")
        e.insn(f"{lw1} = v_lshlrev_b32_src0_inline {m_loc}, 6")
        e.insn(f"{lw2} = v_add_u32 {lw0}, {lw1}")
        e.insn(f"{lad} = v_add_u32 %lds_base, {lw2}")
        is_n0 = e.tmp(f"{tag}in0")
        e.insn(f"{is_n0} = v_cmp_eq_i32 {n_loc}, {v0}")
        exs = e.tmp(f"{tag}exs"); exc = e.tmp(f"{tag}exc")
        e.insn(f"{exs}, {exc} = s_and_saveexec_b64 {is_n0}")
        for r in range(16):
            of = f" {{offset = {r * 4}}}" if r else ""
            e.insn(f"ds_write_b32 {lad}, {val_v}{of}")
        e.insn(f"s_mov_b64_exec {exs}")

    def _reduce_store_lds(accs, sx_val, c_idx_s, _unused_m1534, tag):
        c_m1534 = e.v_mov(0xC4BFC000, f"{tag}cm1534")
        s12_ = e.s_mov(12, f"{tag}s12"); s9_ = e.s_mov(9, f"{tag}s9"); s8_ = e.s_mov(8, f"{tag}s8")
        skb = e.tmp(f"{tag}skb"); cb = e.tmp(f"{tag}cb"); mb = e.tmp(f"{tag}mb")
        r0s = e.tmp(f"{tag}r0s"); r1s = e.tmp(f"{tag}r1s")
        e.insn(f"{skb} = s_lshl_b32 {sk_l_s}, {s12_}")
        e.insn(f"{cb} = s_lshl_b32 {c_idx_s}, {s9_}")
        e.insn(f"{mb} = s_lshl_b32 {mg_l_s}, {s8_}")
        e.insn(f"{r0s} = s_add_u32 {skb}, {cb}")
        e.insn(f"{r1s} = s_add_u32 {r0s}, {mb}")
        lw0 = e.tmp(f"{tag}lw0"); lw1 = e.tmp(f"{tag}lw1"); lw2 = e.tmp(f"{tag}lw2"); lad = e.tmp(f"{tag}lad")
        e.insn(f"{lw0} = v_mov_b32_copy {r1s}")
        e.insn(f"{lw1} = v_lshlrev_b32_src0_inline {m_loc}, 6")
        e.insn(f"{lw2} = v_add_u32 {lw0}, {lw1}")
        e.insn(f"{lad} = v_add_u32 %lds_base, {lw2}")
        red = []
        for r in range(16):
            ctr = e.tmp(f"{tag}ctr_{r}")
            e.insn(f"{ctr} = v_fma_f32 {c_m1534}, {sx_val}, {accs[r]}")
            cur = ctr
            for ctrl in (353, 354, 356):
                o = e.tmp(f"{tag}do_{r}_{ctrl}"); n = e.tmp(f"{tag}dn_{r}_{ctrl}")
                e.insn(f"{o} = v_mov_b32_dpp16 {cur} {{dpp_ctrl = {ctrl}}}")
                e.insn(f"{n} = v_add_f32 {cur}, {o}")
                cur = n
            red.append(cur)
        is_n0 = e.tmp(f"{tag}in0")
        e.insn(f"{is_n0} = v_cmp_eq_i32 {n_loc}, {v0}")
        exs = e.tmp(f"{tag}exs"); exc = e.tmp(f"{tag}exc")
        e.insn(f"{exs}, {exc} = s_and_saveexec_b64 {is_n0}")
        for g4 in range(4):
            pk4 = e.tmp(f"{tag}wpk{g4}")
            e.insn(f"{pk4} = concat({red[4*g4]}, {red[4*g4+1]}, {red[4*g4+2]}, {red[4*g4+3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            of = f" {{offset = {g4 * 16}}}" if g4 else ""
            e.insn(f"ds_write_b128 {lad}, {pk4}{of}")
        e.insn(f"s_mov_b64_exec {exs}")

    k4_ok = e.tmp(f"{p}k4ok")
    e.insn(f"{k4_ok} = s_cmp_eq_i32 {k4_s}, {e.s_mov(k4, f'{p}ck')}")
    e.insn(f"low.cond_br {k4_ok}, ^{p}valid, ^{p}nan_loop_go : reg<amdgpu.scc>")
    e.label(f"^{p}nan_loop_go")
    c_nan = e.v_mov(0x7FC00000, f"{p}cnan")
    e.insn(f"low.br ^{p}nl({sc[0]}: reg<amdgpu.sgpr>)")
    e.label(f"^{p}nl(%{p}nc: reg<amdgpu.sgpr>)")
    n_ok = e.tmp(f"{p}nok")
    e.insn(f"{n_ok} = s_cmp_lt_u32 %{p}nc, {cnt_s}")
    e.insn(f"low.cond_br {n_ok}, ^{p}nb, ^{p}ep_sync : reg<amdgpu.scc>")
    e.label(f"^{p}nb")
    _store_val_lds(c_nan, f"%{p}nc", f"{p}nds_")
    ncn = e.tmp(f"{p}ncn")
    e.insn(f"{ncn} = s_add_u32 %{p}nc, {sc[1]}")
    e.insn(f"low.br ^{p}nl({ncn}: reg<amdgpu.sgpr>)")

    e.label(f"^{p}valid")
    bo_lo = e.tmp(f"{p}bolo"); bo_h0 = e.tmp(f"{p}boh0"); bo_h1 = e.tmp(f"{p}boh1"); bo_hi = e.tmp(f"{p}bohi")
    e.insn(f"{bo_lo} = s_lshl_b32 {wl_s}, {sc[2]}")
    e.insn(f"{bo_h0} = s_lshr_b32 {wl_s}, {sc[30]}")
    e.insn(f"{bo_h1} = s_lshl_b32 {wh_s}, {sc[2]}")
    e.insn(f"{bo_hi} = s_or_b32 {bo_h0}, {bo_h1}")
    qw_exp = e.ptr_add_s_u64("%qw_pool", bo_lo, bo_hi)

    nt_s = e.tmp(f"{p}nts"); ng_cnt = e.tmp(f"{p}ngc"); ng_tmp = e.tmp(f"{p}ngt"); ng_ps = e.tmp(f"{p}ngps")
    ng_st = e.tmp(f"{p}ngst"); ng_e0 = e.tmp(f"{p}nge0"); ng_en = e.tmp(f"{p}ngen")
    e.insn(f"{nt_s} = s_lshr_b32 %N, {sc[4]}")
    e.insn(f"{ng_cnt} = s_lshr_b32 {nt_s}, {sc[3]}")
    e.insn(f"{ng_tmp} = s_add_u32 {ng_cnt}, {sc[3]}")
    e.insn(f"{ng_ps} = s_lshr_b32 {ng_tmp}, {sc[2]}")
    e.insn(f"{ng_st} = s_mul_i32 {sk_l_s}, {ng_ps}")
    e.insn(f"{ng_e0} = s_add_u32 {ng_st}, {ng_ps}")
    e.insn(f"{ng_en} = s_min_u32 {ng_e0}, {ng_cnt}")

    mg_bx = e.tmp(f"{p}mgbx"); mg_tot = e.tmp(f"{p}mgt")
    s_stb = e.s_mov(stripe_b, f"{p}sstb")
    mg_row_b = e.tmp(f"{p}mgrb"); mg_off_b = e.tmp(f"{p}mgob"); ng_off_b = e.tmp(f"{p}ngob"); qw_off = e.tmp(f"{p}qwo")
    e.insn(f"{mg_bx} = s_lshl_b32 %bx, {sc[1]}")
    e.insn(f"{mg_tot} = s_add_u32 {mg_bx}, {mg_l_s}")
    e.insn(f"{mg_row_b} = s_mul_i32 {ng_cnt}, {s_stb}")
    e.insn(f"{mg_off_b} = s_mul_i32 {mg_tot}, {mg_row_b}")
    e.insn(f"{ng_off_b} = s_mul_i32 {ng_st}, {s_stb}")
    e.insn(f"{qw_off} = s_add_u32 {mg_off_b}, {ng_off_b}")
    qw_mg = e.ptr_add_s_u64(qw_exp, qw_off)

    ln16 = e.tmp(f"{p}ln16"); x_off_init = e.tmp(f"{p}xoi")
    e.insn(f"{ln16} = v_lshlrev_b32_src0_inline {lane}, 4")
    e.insn(f"{x_off_init} = v_lshlrev_b32_src0_inline {n_loc}, 5")
    x_st_b_s = e.s_mov(256, f"{p}xstb")
    x_st_init = e.tmp(f"{p}xsi")
    e.insn(f"{x_st_init} = s_lshl_b32 {ng_st}, {sc[8]}")
    x_row_b = e.tmp(f"{p}xrb"); is_ps = e.tmp(f"{p}isps")
    e.insn(f"{x_row_b} = s_lshl_b32 %N, {sc[1]}")
    e.insn(f"{is_ps} = s_cmp_eq_i32 %x_per_slot, {sc[0]}")

    c_ga = e.v_mov(GEN_A, f"{p}cga"); c_gb = e.v_mov(GEN_B, f"{p}cgb")
    c_zero = e.v_mov(0, f"{p}cz"); c_bias = e.v_mov(0x64006400, f"{p}cb")
    c_m16 = e.v_mov(0xFFFF, f"{p}cm16"); c_sh16 = e.v_mov(16, f"{p}csh16")
    c_m1534 = c_zero; z_v = c_zero
    cnt_m1 = e.tmp(f"{p}cm1")
    e.insn(f"{cnt_m1} = s_sub_u32 {cnt_s}, {sc[1]}")

    def _load_x_ptr(c_idx_s, tag):
        idx = e.tmp(f"{tag}idx"); ib = e.tmp(f"{tag}ib"); iv = e.tmp(f"{tag}iv")
        e.insn(f"{idx} = s_add_u32 {off_s}, {c_idx_s}")
        e.insn(f"{ib} = s_lshl_b32 {idx}, {sc[2]}")
        e.insn(f"{iv} = v_mov_b32_copy {ib}")
        tv = e.tmp(f"{tag}tv"); sv_ = e.tmp(f"{tag}sv")
        e.insn(f"{tv} = global_load_b32_saddr {iv}, %sorted_tk")
        e.insn(f"{sv_} = global_load_b32_saddr {iv}, %sorted_sl")
        ts = e.tmp(f"{tag}ts"); ss_ = e.tmp(f"{tag}ss"); xid = e.tmp(f"{tag}xid")
        xto = e.tmp(f"{tag}xto"); xto2 = e.tmp(f"{tag}xto2")
        e.insn(f"{ts} = v_readfirstlane_b32 {tv}")
        e.insn(f"{ss_} = v_readfirstlane_b32 {sv_}")
        e.insn(f"{xid} = s_cselect_b32 {ts}, {ss_}, {is_ps}")
        e.insn(f"{xto} = s_mul_i32 {xid}, {x_row_b}")
        e.insn(f"{xto2} = s_add_u32 {xto}, {x_st_init}")
        return e.ptr_add_s_u64("%x_f16", xto2)

    has_ng = e.tmp(f"{p}hng")
    e.insn(f"{has_ng} = s_cmp_lt_u32 {ng_st}, {ng_en}")
    e.insn(f"low.cond_br {has_ng}, ^{p}outer_go, ^{p}zloop_go : reg<amdgpu.scc>")

    e.label(f"^{p}zloop_go")
    e.insn(f"low.br ^{p}zl({sc[0]}: reg<amdgpu.sgpr>)")
    e.label(f"^{p}zl(%{p}zc: reg<amdgpu.sgpr>)")
    z_ok = e.tmp(f"{p}zok")
    e.insn(f"{z_ok} = s_cmp_lt_u32 %{p}zc, {cnt_s}")
    e.insn(f"low.cond_br {z_ok}, ^{p}zb, ^{p}ep_sync : reg<amdgpu.scc>")
    e.label(f"^{p}zb")
    _store_val_lds(c_zero, f"%{p}zc", f"{p}zds_")
    zcn = e.tmp(f"{p}zcn")
    e.insn(f"{zcn} = s_add_u32 %{p}zc, {sc[1]}")
    e.insn(f"low.br ^{p}zl({zcn}: reg<amdgpu.sgpr>)")

    e.label(f"^{p}outer_go")
    e.insn(f"low.br ^{p}outer({sc[0]}: reg<amdgpu.sgpr>)")
    e.label(f"^{p}outer(%{p}ci: reg<amdgpu.sgpr>)")
    has_any = e.tmp(f"{p}hany")
    e.insn(f"{has_any} = s_cmp_lt_u32 %{p}ci, {cnt_s}")
    e.insn(f"low.cond_br {has_any}, ^{p}outer_go2, ^{p}ep_sync : reg<amdgpu.scc>")
    e.label(f"^{p}outer_go2")
    rem = e.tmp(f"{p}rem")
    e.insn(f"{rem} = s_sub_u32 {cnt_s}, %{p}ci")

    if max_nt >= 8:
        has_7 = e.tmp(f"{p}h7")
        e.insn(f"{has_7} = s_cmp_ge_u32 {rem}, {sc[7]}")
        e.insn(f"low.cond_br {has_7}, ^{p}p8_pre, ^{p}chk6 : reg<amdgpu.scc>")
        e.label(f"^{p}chk6")
    if max_nt >= 6:
        has_5 = e.tmp(f"{p}h5")
        e.insn(f"{has_5} = s_cmp_ge_u32 {rem}, {sc[5]}")
        e.insn(f"low.cond_br {has_5}, ^{p}p6_pre, ^{p}chk4 : reg<amdgpu.scc>")
        e.label(f"^{p}chk4")
    has_3 = e.tmp(f"{p}h3")
    e.insn(f"{has_3} = s_cmp_ge_u32 {rem}, {sc[3]}")
    e.insn(f"low.cond_br {has_3}, ^{p}p4_pre, ^{p}chk2 : reg<amdgpu.scc>")
    e.label(f"^{p}chk2")
    has_2 = e.tmp(f"{p}h2")
    e.insn(f"{has_2} = s_cmp_ge_u32 {rem}, {sc[2]}")
    e.insn(f"low.cond_br {has_2}, ^{p}pair_pre, ^{p}s1_pre : reg<amdgpu.scc>")

    def _emit_N_path(nt, lbl_pfx):
        e.label(f"^{p}{lbl_pfx}_pre")
        cis = [f"%{p}ci"]
        for t in range(1, nt):
            ct = e.tmp(f"{p}{lbl_pfx}ci{t}")
            e.insn(f"{ct} = s_add_u32 %{p}ci, {sc[t]}")
            if t == nt - 1:
                cc = e.tmp(f"{p}{lbl_pfx}cic{t}")
                e.insn(f"{cc} = s_min_u32 {ct}, {cnt_m1}")
                cis.append(cc)
            else:
                cis.append(ct)
        xp_inits = [_load_x_ptr(cis[t], f"{p}{lbl_pfx}x{t}") for t in range(nt)]
        p_in = [f"{ng_st}: reg<amdgpu.sgpr>", f"{qw_mg}: reg<amdgpu.sgpr x2>"] + [f"{xp}: reg<amdgpu.sgpr x2>" for xp in xp_inits] + [f"{z_v}: reg<amdgpu.vgpr>"] * (17 * nt)
        e.insn(f"low.br ^{p}{lbl_pfx}hdr({', '.join(p_in)})")
        p_ar = [f"%{p}{lbl_pfx}ng: reg<amdgpu.sgpr>", f"%{p}{lbl_pfx}qw: reg<amdgpu.sgpr x2>"] + [f"%{p}{lbl_pfx}x{t}: reg<amdgpu.sgpr x2>" for t in range(nt)]
        for t in range(nt):
            p_ar += [f"%{p}{lbl_pfx}a{t}_{r}: reg<amdgpu.vgpr>" for r in range(16)]
        p_ar += [f"%{p}{lbl_pfx}s{t}: reg<amdgpu.vgpr>" for t in range(nt)]
        e.label(f"^{p}{lbl_pfx}hdr({', '.join(p_ar)})")
        ng_n = e.tmp(f"{p}{lbl_pfx}ngn"); has_n = e.tmp(f"{p}{lbl_pfx}hn")
        e.insn(f"{ng_n} = s_add_u32 %{p}{lbl_pfx}ng, {sc[1]}")
        e.insn(f"{has_n} = s_cmp_lt_u32 {ng_n}, {ng_en}")
        qw_n = e.ptr_add_s_u64(f"%{p}{lbl_pfx}qw", s_stb)
        x_ns = [e.ptr_add_s_u64(f"%{p}{lbl_pfx}x{t}", x_st_b_s) for t in range(nt)]
        xps = []
        s_cs = []
        for t in range(nt):
            xva = e.tmp(f"{p}{lbl_pfx}x{t}a"); xvb = e.tmp(f"{p}{lbl_pfx}x{t}b")
            e.insn(f"{xva} = global_load_b128_saddr {x_off_init}, %{p}{lbl_pfx}x{t}")
            e.insn(f"{xvb} = global_load_b128_saddr {x_off_init}, %{p}{lbl_pfx}x{t} {{offset = 16}}")
            xp = [e.tmp(f"{p}{lbl_pfx}u{t}_{j}") for j in range(8)]
            for j in range(4):
                e.insn(f"{xp[j]} = slice {xva}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                e.insn(f"{xp[4+j]} = slice {xvb}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            xps.append(xp)
            s_cs.append(_sum_xp(e, xp, f"%{p}{lbl_pfx}s{t}", f"{p}{lbl_pfx}sx{t}_"))
        accs_t = [[f"%{p}{lbl_pfx}a{t}_{r}" for r in range(16)] for t in range(nt)]
        _load_and_compute_rows_N(e, f"%{p}{lbl_pfx}qw", ln16, k4, xps, accs_t, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}{lbl_pfx}_")
        e.insn(f"low.cond_br {has_n}, ^{p}{lbl_pfx}nxt, ^{p}{lbl_pfx}done : reg<amdgpu.scc>")
        e.label(f"^{p}{lbl_pfx}nxt")
        nx = [f"{ng_n}: reg<amdgpu.sgpr>", f"{qw_n}: reg<amdgpu.sgpr x2>"] + [f"{xn}: reg<amdgpu.sgpr x2>" for xn in x_ns]
        for t in range(nt):
            nx += [f"{v}: reg<amdgpu.vgpr>" for v in accs_t[t]]
        nx += [f"{v}: reg<amdgpu.vgpr>" for v in s_cs]
        e.insn(f"low.br ^{p}{lbl_pfx}hdr({', '.join(nx)})")
        e.label(f"^{p}{lbl_pfx}done")
        for t in range(nt - 1):
            _reduce_store_lds(accs_t[t], s_cs[t], cis[t], c_m1534, f"{p}rd{lbl_pfx}_{t}_")
        has_full = e.tmp(f"{p}{lbl_pfx}hf")
        e.insn(f"{has_full} = s_cmp_ge_u32 {rem}, {sc[nt]}")
        e.insn(f"low.cond_br {has_full}, ^{p}{lbl_pfx}stlast, ^{p}ep_sync : reg<amdgpu.scc>")
        e.label(f"^{p}{lbl_pfx}stlast")
        _reduce_store_lds(accs_t[nt - 1], s_cs[nt - 1], cis[nt - 1], c_m1534, f"{p}rd{lbl_pfx}_{nt-1}_")
        ci_nx = e.tmp(f"{p}{lbl_pfx}cinx")
        e.insn(f"{ci_nx} = s_add_u32 %{p}ci, {sc[nt]}")
        e.insn(f"low.br ^{p}outer({ci_nx}: reg<amdgpu.sgpr>)")

    if max_nt >= 8:
        _emit_N_path(8, "p8")
    if max_nt >= 6:
        _emit_N_path(6, "p6")
    _emit_N_path(4, "p4")

    # 2-token reuse path
    e.label(f"^{p}pair_pre")
    ci1 = e.tmp(f"{p}ci1")
    e.insn(f"{ci1} = s_add_u32 %{p}ci, {sc[1]}")
    xp0_i = _load_x_ptr(f"%{p}ci", f"{p}p2x0"); xp1_i = _load_x_ptr(ci1, f"{p}p2x1")
    p2_in = [f"{ng_st}: reg<amdgpu.sgpr>", f"{qw_mg}: reg<amdgpu.sgpr x2>", f"{xp0_i}: reg<amdgpu.sgpr x2>", f"{xp1_i}: reg<amdgpu.sgpr x2>"] + [f"{z_v}: reg<amdgpu.vgpr>"] * 34
    e.insn(f"low.br ^{p}p2hdr({', '.join(p2_in)})")
    p2_ar = [f"%{p}p2ng: reg<amdgpu.sgpr>", f"%{p}p2qw: reg<amdgpu.sgpr x2>", f"%{p}p2x0: reg<amdgpu.sgpr x2>", f"%{p}p2x1: reg<amdgpu.sgpr x2>"]
    p2_ar += [f"%{p}p2a{r}: reg<amdgpu.vgpr>" for r in range(16)] + [f"%{p}p2b{r}: reg<amdgpu.vgpr>" for r in range(16)]
    p2_ar += [f"%{p}p2sa: reg<amdgpu.vgpr>", f"%{p}p2sb: reg<amdgpu.vgpr>"]
    e.label(f"^{p}p2hdr({', '.join(p2_ar)})")
    ng2_n = e.tmp(f"{p}ng2n"); has2_n = e.tmp(f"{p}h2n")
    e.insn(f"{ng2_n} = s_add_u32 %{p}p2ng, {sc[1]}")
    e.insn(f"{has2_n} = s_cmp_lt_u32 {ng2_n}, {ng_en}")
    qw2_n = e.ptr_add_s_u64(f"%{p}p2qw", s_stb)
    x0_n = e.ptr_add_s_u64(f"%{p}p2x0", x_st_b_s); x1_n = e.ptr_add_s_u64(f"%{p}p2x1", x_st_b_s)
    xv0a = e.tmp(f"{p}x0a"); xv1a = e.tmp(f"{p}x1a"); xv0b = e.tmp(f"{p}x0b"); xv1b = e.tmp(f"{p}x1b")
    e.insn(f"{xv0a} = global_load_b128_saddr {x_off_init}, %{p}p2x0")
    e.insn(f"{xv1a} = global_load_b128_saddr {x_off_init}, %{p}p2x0 {{offset = 16}}")
    e.insn(f"{xv0b} = global_load_b128_saddr {x_off_init}, %{p}p2x1")
    e.insn(f"{xv1b} = global_load_b128_saddr {x_off_init}, %{p}p2x1 {{offset = 16}}")
    xp0 = [e.tmp(f"{p}u0_{j}") for j in range(8)]; xp1 = [e.tmp(f"{p}u1_{j}") for j in range(8)]
    for j in range(4):
        e.insn(f"{xp0[j]} = slice {xv0a}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{xp0[4+j]} = slice {xv1a}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{xp1[j]} = slice {xv0b}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{xp1[4+j]} = slice {xv1b}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
    sa_c = _sum_xp(e, xp0, f"%{p}p2sa", f"{p}sa_")
    sb_c = _sum_xp(e, xp1, f"%{p}p2sb", f"{p}sb_")
    aa = [f"%{p}p2a{r}" for r in range(16)]; bb = [f"%{p}p2b{r}" for r in range(16)]
    _load_and_compute_rows_2(e, f"%{p}p2qw", ln16, k4, xp0, xp1, aa, bb, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}2_")
    e.insn(f"low.cond_br {has2_n}, ^{p}p2nxt, ^{p}p2done : reg<amdgpu.scc>")
    e.label(f"^{p}p2nxt")
    nx2 = [f"{ng2_n}: reg<amdgpu.sgpr>", f"{qw2_n}: reg<amdgpu.sgpr x2>", f"{x0_n}: reg<amdgpu.sgpr x2>", f"{x1_n}: reg<amdgpu.sgpr x2>"]
    nx2 += [f"{v}: reg<amdgpu.vgpr>" for v in aa] + [f"{v}: reg<amdgpu.vgpr>" for v in bb] + [f"{sa_c}: reg<amdgpu.vgpr>", f"{sb_c}: reg<amdgpu.vgpr>"]
    e.insn(f"low.br ^{p}p2hdr({', '.join(nx2)})")
    e.label(f"^{p}p2done")
    _reduce_store_lds(aa, sa_c, f"%{p}ci", c_m1534, f"{p}rd2a_")
    _reduce_store_lds(bb, sb_c, ci1, c_m1534, f"{p}rd2b_")
    e.insn(f"low.br ^{p}ep_sync")

    # 1-token tail path
    e.label(f"^{p}s1_pre")
    xp_i = _load_x_ptr(f"%{p}ci", f"{p}s1x")
    p1_in = [f"{ng_st}: reg<amdgpu.sgpr>", f"{qw_mg}: reg<amdgpu.sgpr x2>", f"{xp_i}: reg<amdgpu.sgpr x2>"] + [f"{z_v}: reg<amdgpu.vgpr>"] * 17
    e.insn(f"low.br ^{p}p1hdr({', '.join(p1_in)})")
    p1_ar = [f"%{p}p1ng: reg<amdgpu.sgpr>", f"%{p}p1qw: reg<amdgpu.sgpr x2>", f"%{p}p1x: reg<amdgpu.sgpr x2>"]
    p1_ar += [f"%{p}p1a{r}: reg<amdgpu.vgpr>" for r in range(16)] + [f"%{p}p1sx: reg<amdgpu.vgpr>"]
    e.label(f"^{p}p1hdr({', '.join(p1_ar)})")
    ng1_n = e.tmp(f"{p}ng1n"); has1_n = e.tmp(f"{p}h1n")
    e.insn(f"{ng1_n} = s_add_u32 %{p}p1ng, {sc[1]}")
    e.insn(f"{has1_n} = s_cmp_lt_u32 {ng1_n}, {ng_en}")
    qw1_n = e.ptr_add_s_u64(f"%{p}p1qw", s_stb); x_n1 = e.ptr_add_s_u64(f"%{p}p1x", x_st_b_s)
    xv0 = e.tmp(f"{p}s1xv0"); xv1 = e.tmp(f"{p}s1xv1")
    e.insn(f"{xv0} = global_load_b128_saddr {x_off_init}, %{p}p1x")
    e.insn(f"{xv1} = global_load_b128_saddr {x_off_init}, %{p}p1x {{offset = 16}}")
    xp = [e.tmp(f"{p}s1u_{j}") for j in range(8)]
    for j in range(4):
        e.insn(f"{xp[j]} = slice {xv0}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{xp[4+j]} = slice {xv1}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
    sx1 = _sum_xp(e, xp, f"%{p}p1sx", f"{p}sx1_")
    accs1 = [f"%{p}p1a{r}" for r in range(16)]
    _load_and_compute_rows_1(e, f"%{p}p1qw", ln16, k4, xp, accs1, c_ga, c_gb, c_zero, c_bias, c_m16, c_sh16, f"{p}1_")
    e.insn(f"low.cond_br {has1_n}, ^{p}p1nxt, ^{p}p1done : reg<amdgpu.scc>")
    e.label(f"^{p}p1nxt")
    nx1 = [f"{ng1_n}: reg<amdgpu.sgpr>", f"{qw1_n}: reg<amdgpu.sgpr x2>", f"{x_n1}: reg<amdgpu.sgpr x2>"] + [f"{v}: reg<amdgpu.vgpr>" for v in accs1] + [f"{sx1}: reg<amdgpu.vgpr>"]
    e.insn(f"low.br ^{p}p1hdr({', '.join(nx1)})")
    e.label(f"^{p}p1done")
    _reduce_store_lds(accs1, sx1, f"%{p}ci", c_m1534, f"{p}rd1_")
    e.insn(f"low.br ^{p}ep_sync")

    e.label(f"^{p}ep_sync")
    e.insn("s_barrier")
    # Wave 22D: 8-wave parallel epilogue (wave w_s handles slot w_s < cnt_s) + ds_read_b128 + global_store_b128!
    is_ep = e.tmp(f"{p}isep")
    e.insn(f"{is_ep} = s_cmp_lt_u32 {w_s}, {cnt_s}")
    e.insn(f"low.cond_br {is_ep}, ^{p}ep_par, ^{p}exit : reg<amdgpu.scc>")

    e.label(f"^{p}ep_par")
    lx16 = e.tmp(f"{p}elx16"); lx8 = e.tmp(f"{p}elx8")
    ws_x512 = e.tmp(f"{p}ew512"); ws_x512v = e.tmp(f"{p}ew512v"); l_rd0 = e.tmp(f"{p}elrd0"); l_rd = e.tmp(f"{p}elrd")
    e.insn(f"{lx16} = v_lshlrev_b32_src0_inline {lane}, 4")
    e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {lane}, 3")
    e.insn(f"{ws_x512} = s_lshl_b32 {w_s}, {sc[9]}")
    e.insn(f"{ws_x512v} = v_mov_b32_copy {ws_x512}")
    e.insn(f"{l_rd0} = v_add_u32 %lds_base, {lx16}")
    e.insn(f"{l_rd} = v_add_u32 {l_rd0}, {ws_x512v}")

    # Issue 4x ds_read_b128 + scales + sv + sorted_sl up front to hide latency!
    q0 = e.tmp(f"{p}eq0"); q1 = e.tmp(f"{p}eq1"); q2 = e.tmp(f"{p}eq2"); q3 = e.tmp(f"{p}eq3")
    e.insn(f"{q0} = ds_read_b128 {l_rd}")
    e.insn(f"{q1} = ds_read_b128 {l_rd} {{offset = 4096}}")
    e.insn(f"{q2} = ds_read_b128 {l_rd} {{offset = 8192}}")
    e.insn(f"{q3} = ds_read_b128 {l_rd} {{offset = 12288}}")

    sc_rb = e.tmp(f"{p}scrb"); sc_of = e.tmp(f"{p}scof"); bx_x256 = e.tmp(f"{p}bx256")
    sc_s = e.tmp(f"{p}scs"); sc_v = e.tmp(f"{p}scv"); sc_ad = e.tmp(f"{p}scad")
    e.insn(f"{sc_rb} = s_lshl_b32 %M, {sc[1]}")
    e.insn(f"{sc_of} = s_mul_i32 {eid_s}, {sc_rb}")
    e.insn(f"{bx_x256} = s_lshl_b32 %bx, {sc[8]}")
    e.insn(f"{sc_s} = s_add_u32 {sc_of}, {bx_x256}")
    e.insn(f"{sc_v} = v_mov_b32_copy {sc_s}")
    e.insn(f"{sc_ad} = v_add_u32 {sc_v}, {lx8}")
    sc64 = e.tmp(f"{p}esc64"); sc0 = e.tmp(f"{p}esc0"); sc1 = e.tmp(f"{p}esc1")
    e.insn(f"{sc64} = global_load_b64_saddr {sc_ad}, %scales")
    e.insn(f"{sc0} = slice {sc64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{sc1} = slice {sc64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    sfs = [e.tmp(f"{p}esf{j}") for j in range(4)]
    e.insn(f"{sfs[0]} = v_cvt_f32_f16 {sc0}")
    e.insn(f"{sfs[1]} = v_cvt_f32_f16_input_high {sc0}")
    e.insn(f"{sfs[2]} = v_cvt_f32_f16 {sc1}")
    e.insn(f"{sfs[3]} = v_cvt_f32_f16_input_high {sc1}")

    sv_rb = e.tmp(f"{p}svrb"); sv_of = e.tmp(f"{p}svof"); bx_x16 = e.tmp(f"{p}bx16")
    sv_s = e.tmp(f"{p}svs"); sv_v = e.tmp(f"{p}svv")
    e.insn(f"{sv_rb} = s_lshr_b32 %M, {sc[3]}")
    e.insn(f"{sv_of} = s_mul_i32 {eid_s}, {sv_rb}")
    e.insn(f"{bx_x16} = s_lshl_b32 %bx, {sc[4]}")
    e.insn(f"{sv_s} = s_add_u32 {sv_of}, {bx_x16}")
    e.insn(f"{sv_v} = v_mov_b32_copy {sv_s}")
    lw_sv = e.tmp(f"{p}lwsv"); lwx4_sv = e.tmp(f"{p}lwx4sv"); sv_ad = e.tmp(f"{p}svad"); sv_u32 = e.tmp(f"{p}svu32")
    ln_sv = e.tmp(f"{p}lnsv"); sv_sh = e.tmp(f"{p}svsh"); sv4 = e.tmp(f"{p}sv4")
    e.insn(f"{lw_sv} = v_lshrrev_b32_src0_inline {lane}, 3")
    e.insn(f"{lwx4_sv} = v_lshlrev_b32_src0_inline {lw_sv}, 2")
    e.insn(f"{sv_ad} = v_add_u32 {sv_v}, {lwx4_sv}")
    e.insn(f"{sv_u32} = global_load_b32_saddr {sv_ad}, %sv")
    e.insn(f"{ln_sv} = v_and_b32_src0_inline {lane}, 7")
    e.insn(f"{sv_sh} = v_lshlrev_b32_src0_inline {ln_sv}, 2")
    e.insn(f"{sv4} = v_lshrrev_b32 {sv_sh}, {sv_u32}")
    sv_masks = []
    for j in range(4):
        src_sv = sv4 if j == 0 else e.tmp(f"{p}svs{j}")
        if j > 0: e.insn(f"{src_sv} = v_lshrrev_b32_src0_inline {sv4}, {j}")
        sb = e.tmp(f"{p}svb{j}"); sm = e.tmp(f"{p}svm{j}")
        e.insn(f"{sb} = v_and_b32_src0_inline {src_sv}, 1")
        e.insn(f"{sm} = v_lshlrev_b32_src0_inline {sb}, 31")
        sv_masks.append(sm)

    sl_oi = e.tmp(f"{p}sloi"); sl_ob = e.tmp(f"{p}slob"); sl_ov = e.tmp(f"{p}slov")
    sl_v = e.tmp(f"{p}slvo"); sl_s = e.tmp(f"{p}slso")
    e.insn(f"{sl_oi} = s_add_u32 {off_s}, {w_s}")
    e.insn(f"{sl_ob} = s_lshl_b32 {sl_oi}, {sc[2]}")
    e.insn(f"{sl_ov} = v_mov_b32_copy {sl_ob}")
    e.insn(f"{sl_v} = global_load_b32_saddr {sl_ov}, %sorted_sl")
    e.insn(f"{sl_s} = v_readfirstlane_b32 {sl_v}")

    ysc = []
    for j in range(4):
        y0 = e.tmp(f"{p}ey0_{j}"); y1 = e.tmp(f"{p}ey1_{j}")
        y2 = e.tmp(f"{p}ey2_{j}"); y3 = e.tmp(f"{p}ey3_{j}")
        s01 = e.tmp(f"{p}es01_{j}"); s23 = e.tmp(f"{p}es23_{j}"); ys = e.tmp(f"{p}eys_{j}")
        t = e.tmp(f"{p}eysc_{j}")
        e.insn(f"{y0} = slice {q0}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{y1} = slice {q1}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{y2} = slice {q2}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{y3} = slice {q3}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        e.insn(f"{s01} = v_add_f32 {y0}, {y1}")
        e.insn(f"{s23} = v_add_f32 {y2}, {y3}")
        e.insn(f"{ys} = v_add_f32 {s01}, {s23}")
        e.insn(f"{t} = v_mul_f32 {ys}, {sfs[j]}")
        ysc.append(t)
    hf = e.fwht128_wave4(ysc, lane)

    c_inv = e.v_mov(U32_CBSCALE_INV_SQRT128, f"{p}ecinv")
    out_rb = e.tmp(f"{p}orb"); blk_b = e.tmp(f"{p}obb")
    otb = e.tmp(f"{p}otb"); obs = e.tmp(f"{p}obs"); obv = e.tmp(f"{p}obv"); oad = e.tmp(f"{p}oad")
    if out_bf16:
        lx8 = e.tmp(f"{p}elx8")
        e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {lane}, 3")
        e.insn(f"{out_rb} = s_lshl_b32 %M, {sc[1]}")
        e.insn(f"{blk_b} = s_lshl_b32 %bx, {sc[8]}")
        e.insn(f"{otb} = s_mul_i32 {sl_s}, {out_rb}")
        e.insn(f"{obs} = s_add_u32 {otb}, {blk_b}")
        e.insn(f"{obv} = v_mov_b32_copy {obs}")
        e.insn(f"{oad} = v_add_u32 {obv}, {lx8}")
        c_7f = e.v_mov(0x7FFF, f"{p}ec7f")
        c_bs = e.v_mov(0x07060302, f"{p}ecbs")
        rs = []
        for j in range(4):
            ym = e.tmp(f"{p}eym_{j}"); yf = e.tmp(f"{p}eyf_{j}")
            rh = e.tmp(f"{p}erh_{j}"); ro = e.tmp(f"{p}ero_{j}")
            rs0 = e.tmp(f"{p}ers_{j}"); rr = e.tmp(f"{p}err_{j}")
            e.insn(f"{ym} = v_mul_f32 {hf[j]}, {c_inv}")
            e.insn(f"{yf} = v_xor_b32 {ym}, {sv_masks[j]}")
            e.insn(f"{rh} = v_lshrrev_b32_src0_inline {yf}, 16")
            e.insn(f"{ro} = v_and_b32_src0_inline {rh}, 1")
            e.insn(f"{rs0} = v_add_u32 {yf}, {c_7f}")
            e.insn(f"{rr} = v_add_u32 {rs0}, {ro}")
            rs.append(rr)
        pk0 = e.tmp(f"{p}epk0"); pk1 = e.tmp(f"{p}epk1"); opk2 = e.tmp(f"{p}opk2")
        e.insn(f"{pk0} = v_perm_b32 {rs[1]}, {rs[0]}, {c_bs}")
        e.insn(f"{pk1} = v_perm_b32 {rs[3]}, {rs[2]}, {c_bs}")
        e.insn(f"{opk2} = concat({pk0}, {pk1}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"global_store_b64_saddr {oad}, {opk2}, %out_f32")
    else:
        e.insn(f"{out_rb} = s_lshl_b32 %M, {sc[2]}")
        e.insn(f"{blk_b} = s_lshl_b32 %bx, {sc[9]}")
        e.insn(f"{otb} = s_mul_i32 {sl_s}, {out_rb}")
        e.insn(f"{obs} = s_add_u32 {otb}, {blk_b}")
        e.insn(f"{obv} = v_mov_b32_copy {obs}")
        e.insn(f"{oad} = v_add_u32 {obv}, {lx16}")
        yfs = []
        for j in range(4):
            ym = e.tmp(f"{p}eym_{j}"); yf = e.tmp(f"{p}eyf_{j}")
            e.insn(f"{ym} = v_mul_f32 {hf[j]}, {c_inv}")
            e.insn(f"{yf} = v_xor_b32 {ym}, {sv_masks[j]}")
            yfs.append(yf)
        opk4 = e.tmp(f"{p}opk4")
        e.insn(f"{opk4} = concat({yfs[0]}, {yfs[1]}, {yfs[2]}, {yfs[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"global_store_b128_saddr {oad}, {opk4}, %out_f32")
    e.insn(f"low.br ^{p}exit")

    e.label(f"^{p}exit")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index, %gz: index) {{')
    e.emit("  %one = index.constant 1 : index\n  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%qw_pool: buffer, %meta: buffer, %x_f16: buffer, %grp_e: buffer, %grp_off: buffer, %grp_cnt: buffer, %sorted_sl: buffer, %sorted_tk: buffer, %num_grp: buffer, %scales: buffer, %sv: buffer, %out_f32: buffer, %M: i32, %N: i32, %x_per_slot: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index\n  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32\n  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %by32, %qw_pool, %meta, %x_f16, %grp_e, %grp_off, %grp_cnt, %sorted_sl, %sorted_tk, %num_grp, %scales, %sv, %out_f32, %M, %N, %x_per_slot)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32)\n  kernel.return\n}\n")


def emit_k3p_dedup8_module(path):
    """Dedicated 8-token weight-reuse K3Plus dedup kernels (240 VGPRs, 6w/SIMD, 0 spills)."""
    e = Emitter()
    e.emit("// Generated by tools/kernelgen/gen_moe_k3p.py (8-tok reuse dedup for T>=3)")
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()
    emit_k3p_dedup_multi(e, "k3p_soa_moe_dedup8_k12", 12, 8, out_bf16=False)
    emit_k3p_dedup_multi(e, "k3p_soa_moe_dedup8_k16", 16, 8, out_bf16=False)
    emit_k3p_dedup_multi(e, "k3p_soa_moe_dedup8_bf16_k12", 12, 8, out_bf16=True)
    emit_k3p_dedup_multi(e, "k3p_soa_moe_dedup8_bf16_k16", 16, 8, out_bf16=True)
    with open(path, "w") as f:
        f.write(e.text())


def main():
    root = "kernels"
    os.makedirs(root, exist_ok=True)

    e = Emitter()
    e.emit("// Generated by tools/kernelgen/gen_moe_k3p.py (decode GEMV + dedup)")
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()
    emit_k3p_gemv(e, "k3p_soa_moe_gemv_k12", 12)
    emit_k3p_gemv(e, "k3p_soa_moe_gemv_k16", 16)
    emit_k3p_dedup(e, "k3p_soa_moe_dedup_k12", 12)
    emit_k3p_dedup(e, "k3p_soa_moe_dedup_k16", 16)
    p1 = os.path.join(root, "htr_w11_moe_k3p.loom")
    with open(p1, "w") as f:
        f.write(e.text())

    p2 = os.path.join(root, "htr_w11_moe_k3p_few.loom")
    emit_k3p_few_module(p2)

    p3 = os.path.join(root, "htr_w11_moe_k3p_f16.loom")
    emit_k3p_f16_module(p3)

    p4 = os.path.join(root, "htr_w11_moe_k3p_d8.loom")
    emit_k3p_dedup8_module(p4)

    for p in (p1, p2, p3, p4):
        print(f"Wrote {p} ({os.path.getsize(p)} bytes)")


if __name__ == "__main__":
    main()
