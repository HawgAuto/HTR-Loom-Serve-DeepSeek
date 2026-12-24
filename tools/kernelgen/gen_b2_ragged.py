#!/usr/bin/env python3
"""Attention kernels, batch 2: Ragged BatchSeqMeta[G] Prefill Kernels (gfx1151, Wave32, ZERO cos/sin tables!):
Matches @dspark-scheduler BatchSeqMeta (64 B, alignas(16)) from board #7:
  +0  i32 slot
  +4  i32 t_off
  +8  i32 Tg
  +12 i32 start_pos
  +16 i32 comp_len
  +20 i32 n_comp_sel
  +24 i32 tail_start
  +28 i32 tail_off
  +32 u64 win_off
  +40 u64 comp_off
  +48 u64 idx_k_off
  +56 u64 cidx_off

Exports:
  1. dsv41_kv_norm_rope_win_ragged_loom
  2. dsv41_q_rope_inplace_ragged_loom
  3. dsv41_woa_8group_packed_inv_rope_ragged_loom
  4. dsv41_sparse_attn_mqa_wmma_v2_ragged_loom
"""
import os
import math
import sys

from gen_dsv41_prefill_loom import (
    Emitter,
    f32_u32,
    _apply_sign_4,
    _fwht128_wave4,
    _wave_reduce_max_f32,
    _wave_reduce_sum_f32,
    _wave_reduce_sum_i32,
    _quant4_i8,
    _U32_C_ABS,
    _U32_C_EPS_RAW,
    _U32_C_127,
    _U32_C_M127,
    _U32_C_4_127_INV128,
    _U32_C_M127_625,
    _IU8_SEL_04,
    _IU8_SEL_5410,
)
from gen_b1 import emit_fp64_turns_cos_sin_pair


def emit_find_seq_meta(e: Emitter, tok_s, meta_ptr, G_s, use_tail_s, tag="fsm"):
    """O(1) wave-parallel lookup of BatchSeqMeta g in [0, G-1] (loops only if G > 32).
    Returns scalar ptr m_ptr (pointing to meta[g]), local_t_s, start_pos_s, n_comp_sel_s, tail_start_s.
    Safe for ALL waves (runs only on wave 0? No, every wave executes identically -> 1 L0-cached read, 0 LDS, 0 bar!).
    """
    s_0 = e.s_mov(0, f"{tag}s0"); s_6 = e.s_mov(6, f"{tag}s6"); s_32 = e.s_mov(32, f"{tag}s32")
    ln = e.tmp(f"{tag}ln")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")
    tok_v = e.v_mov_copy(tok_s, f"{tag}tv")
    G_v = e.v_mov_copy(G_s, f"{tag}Gv")
    c_zero = e.v_mov(0, f"{tag}zv")
    is_tail = e.tmp(f"{tag}ist"); is_tail_s = e.tmp(f"{tag}ists")
    if use_tail_s is not None:
        e.insn(f"{is_tail} = s_cmp_lg_i32 {use_tail_s}, {s_0}")
        e.insn(f"{is_tail_s} = s_cselect_b32 {e.s_mov(1, f'{tag}s1')}, {s_0}, {is_tail}")
        is_tail_v = e.tmp(f"{tag}istv")
        e.insn(f"{is_tail_v} = v_cmp_ne_i32 {e.v_mov_copy(is_tail_s, f'{tag}istc')}, {c_zero}")
    lx16 = e.tmp(f"{tag}x16"); lxa16 = e.tmp(f"{tag}xa16")
    e.insn(f"{lx16} = v_xor_b32 {ln}, {e.v_mov(16, f'{tag}v16')}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lx16}, 2")

    e.insn(f"low.br ^{tag}_l({s_0}: reg<amdgpu.sgpr>, {c_zero}: reg<amdgpu.vgpr>)")
    e.label(f"^{tag}_l(%gb: reg<amdgpu.sgpr>, %found_g: reg<amdgpu.vgpr>)")
    g_lt = e.tmp(f"{tag}glt")
    e.insn(f"{g_lt} = s_cmp_lt_u32 %gb, {G_s}")
    e.insn(f"low.cond_br {g_lt}, ^{tag}_b, ^{tag}_d : reg<amdgpu.scc>")
    e.label(f"^{tag}_b")
    gi = e.tmp(f"{tag}gi"); g_ok = e.tmp(f"{tag}gok"); g_sf = e.tmp(f"{tag}gsf"); g_bo = e.tmp(f"{tag}gbo")
    e.insn(f"{gi} = v_add_u32 {e.v_mov_copy('%gb', f'{tag}gbv')}, {ln}")
    e.insn(f"{g_ok} = v_cmp_lt_u32 {gi}, {G_v}")
    e.insn(f"{g_sf} = v_cndmask_b32 {c_zero}, {gi}, {g_ok}")
    e.insn(f"{g_bo} = v_lshlrev_b32_src0_inline {g_sf}, 6")  # * 64 B
    t_off = e.tmp(f"{tag}toff"); tg = e.tmp(f"{tag}tg")
    e.insn(f"{t_off} = global_load_b32_saddr {g_bo}, {meta_ptr} {{offset = 4}}")
    e.insn(f"{tg} = global_load_b32_saddr {g_bo}, {meta_ptr} {{offset = 8}}")
    if use_tail_s is not None:
        ts = e.tmp(f"{tag}ts"); to = e.tmp(f"{tag}to")
        e.insn(f"{ts} = global_load_b32_saddr {g_bo}, {meta_ptr} {{offset = 24}}")
        e.insn(f"{to} = global_load_b32_saddr {g_bo}, {meta_ptr} {{offset = 28}}")
        tlen = e.tmp(f"{tag}tlen"); eff_off = e.tmp(f"{tag}eoff"); eff_len = e.tmp(f"{tag}elen")
        e.insn(f"{tlen} = v_sub_nc_u32 {tg}, {ts}")
        e.insn(f"{eff_off} = v_cndmask_b32 {t_off}, {to}, {is_tail_v}")
        e.insn(f"{eff_len} = v_cndmask_b32 {tg}, {tlen}, {is_tail_v}")
    else:
        eff_off = t_off; eff_len = tg
    end_t = e.tmp(f"{tag}endt"); ge0 = e.tmp(f"{tag}ge0"); lt1 = e.tmp(f"{tag}lt1")
    h0 = e.tmp(f"{tag}h0"); h1 = e.tmp(f"{tag}h1"); g_sel = e.tmp(f"{tag}gsel"); fg_n = e.tmp(f"{tag}fgn")
    e.insn(f"{end_t} = v_add_u32 {eff_off}, {eff_len}")
    e.insn(f"{ge0} = v_cmp_ge_u32 {tok_v}, {eff_off}")
    e.insn(f"{lt1} = v_cmp_lt_u32 {tok_v}, {end_t}")
    # Combine hit = g_ok && ge0 && lt1 via sgpr mask
    h0_s = e.tmp(f"{tag}h0s"); h1_s = e.tmp(f"{tag}h1s"); h2_s = e.tmp(f"{tag}h2s")
    e.insn(f"{h0_s} = s_and_b64 {g_ok}, {ge0}")
    e.insn(f"{h1_s} = s_and_b64 {h0_s}, {lt1}")
    e.insn(f"{g_sel} = v_cndmask_b32 {c_zero}, {gi}, {h1_s}")
    e.insn(f"{fg_n} = v_max_u32 %found_g, {g_sel}")
    gb_n = e.tmp(f"{tag}gbn")
    e.insn(f"{gb_n} = s_add_u32 %gb, {s_32}")
    e.insn(f"low.br ^{tag}_l({gb_n}: reg<amdgpu.sgpr>, {fg_n}: reg<amdgpu.vgpr>)")

    e.label(f"^{tag}_d")
    cur = "%found_g"
    for ctrl in (353, 354, 356, 360):
        o = e.tmp(f"{tag}mo{ctrl}"); n = e.tmp(f"{tag}mn{ctrl}")
        e.insn(f"{o} = v_mov_b32_dpp16 {cur} {{dpp_ctrl = {ctrl}}}")
        e.insn(f"{n} = v_max_u32 {cur}, {o}")
        cur = n
    p = e.tmp(f"{tag}mp"); gm_v = e.tmp(f"{tag}gmv"); g_s = e.tmp(f"{tag}gs")
    e.insn(f"{p} = ds_bpermute_b32 {lxa16}, {cur}")
    e.insn(f"{gm_v} = v_max_u32 {cur}, {p}")
    e.insn(f"{g_s} = v_readfirstlane_b32 {gm_v}")

    m_off_s = e.tmp(f"{tag}mos")
    e.insn(f"{m_off_s} = s_lshl_b32 {g_s}, {s_6}")
    m_ptr = e.ptr_add_s_u64(meta_ptr, m_off_s)

    def load_m_s(off_b, nm):
        lv = e.tmp(f"{tag}lv_{nm}"); ls = e.tmp(f"{tag}ls_{nm}")
        of_s = f" {{offset = {off_b}}}" if off_b else ""
        e.insn(f"{lv} = global_load_b32_saddr {c_zero}, {m_ptr}{of_s}")
        e.insn(f"{ls} = v_readfirstlane_b32 {lv}")
        return ls

    t_off_s = load_m_s(4, "to")
    sp_s = load_m_s(12, "sp")
    ncs_s = load_m_s(20, "ncs")
    ts_s = load_m_s(24, "ts")
    if use_tail_s is not None:
        to_s = load_m_s(28, "tlo")
        base_tok_s = e.tmp(f"{tag}btok"); local_t_s = e.tmp(f"{tag}lt"); pos_s = e.tmp(f"{tag}pos")
        eff_sp_s = e.tmp(f"{tag}esp")
        e.insn(f"{base_tok_s} = s_cselect_b32 {to_s}, {t_off_s}, {is_tail}")
        e.insn(f"{local_t_s} = s_sub_u32 {tok_s}, {base_tok_s}")
        e.insn(f"{eff_sp_s} = s_add_u32 {sp_s}, {ts_s}")
        e.insn(f"{sp_s if False else tag+'sp_sel'} = s_cselect_b32 {eff_sp_s}, {sp_s}, {is_tail}") if False else None
        sp_eff = e.tmp(f"{tag}spe")
        e.insn(f"{sp_eff} = s_cselect_b32 {eff_sp_s}, {sp_s}, {is_tail}")
        e.insn(f"{pos_s} = s_add_u32 {sp_eff}, {local_t_s}")
        ts_eff = e.tmp(f"{tag}tse")
        e.insn(f"{ts_eff} = s_cselect_b32 {ts_s}, {s_0}, {is_tail}")
        sp_ret = sp_eff
    else:
        local_t_s = e.tmp(f"{tag}lt"); pos_s = e.tmp(f"{tag}pos")
        e.insn(f"{local_t_s} = s_sub_u32 {tok_s}, {t_off_s}")
        e.insn(f"{pos_s} = s_add_u32 {sp_s}, {local_t_s}")
        ts_eff = ts_s
        sp_ret = sp_s

    def load_m_u64_s(off_b, nm):
        lo = load_m_s(off_b, f"{nm}l")
        hi = load_m_s(off_b + 4, f"{nm}h")
        return lo, hi

    return g_s, m_ptr, local_t_s, pos_s, sp_ret, ncs_s, ts_eff, load_m_u64_s


def emit_kv_norm_rope_win_ragged_loom(e: Emitter):
    """dsv41_kv_norm_rope_win_ragged_loom:
    1 launch across ALL total_T tokens of ALL G sequences! Zero cos/sin table (256 B inv_freq_div_2pi_f64).
    Grid: (total_T, 1, 1), Block: (32, 1, 1), 0 LDS.
    Refs (5): kv_bf16, kv_norm, inv_freq_div_2pi_f64, win_kv_pool, meta_buf (BatchSeqMeta[G])
    Consts (4): G, win_size, write_ring, eps_bits
    """
    name = "dsv41_kv_norm_rope_win_ragged_loom"
    wname = f"w_{name}"
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %kv_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %kv_norm: reg<amdgpu.sgpr x2>,")
    e.emit("    %inv_freq: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %meta_buf: reg<amdgpu.sgpr x2>,")
    e.emit("    %G: reg<amdgpu.sgpr>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %write_ring: reg<amdgpu.sgpr>,")
    e.emit("    %eps_bits: reg<amdgpu.sgpr>) asm {")

    s_0 = e.s_mov(0, "krs0"); s_1 = e.s_mov(1, "krs1"); s_10 = e.s_mov(10, "krs10")
    g_s, m_ptr, local_t_s, pos_s, sp_s, ncs_s, ts_s, load_u64 = emit_find_seq_meta(
        e, "%bx", "%meta_buf", "%G", None, "krf"
    )
    win_lo, win_hi = load_u64(32, "wo")
    win_seq_ptr = e.ptr_add_s_u64("%win_kv", win_lo, win_hi)

    ln = e.tmp("krln")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")
    lx8 = e.tmp("krlx8"); c16_v = e.v_mov(16, "krc16")
    lxor16 = e.tmp("krx16"); lxa16 = e.tmp("kra16")
    e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {ln}, 3")
    e.insn(f"{lxor16} = v_xor_b32 {ln}, {c16_v}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lxor16}, 2")

    c_hi16 = e.v_mov(0xFFFF0000, "krhi16")
    c_7fff = e.v_mov(0x7FFF, "kr7fff")
    c_sel_bf = e.v_mov(0x07060302, "krselbf")
    c_inv512 = e.v_mov(f32_u32(1.0 / 512.0), "kri512")
    eps_v = e.v_mov_copy("%eps_bits", "krepsv")

    kv_off_s = e.tmp("kroffs")
    e.insn(f"{kv_off_s} = s_lshl_b32 %bx, {s_10}")
    kv_tok_ptr = e.ptr_add_s_u64("%kv_bf16", kv_off_s)

    xs = []; ss = e.v_mov(0, "krss0")
    for ch in range(4):
        xv = e.tmp(f"krx_{ch}")
        e.insn(f"{xv} = global_load_b64_saddr {lx8}, {kv_tok_ptr} {{offset = {ch * 256}}}")
        xl = e.tmp(f"krxl_{ch}"); xh = e.tmp(f"krxh_{ch}")
        e.insn(f"{xl} = slice {xv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{xh} = slice {xv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        for w_i, t in ((xl, "l"), (xh, "h")):
            f0 = e.bf16_to_f32_lo(w_i, f"krf0_{ch}{t}")
            f1 = e.bf16_to_f32_hi(w_i, c_hi16, f"krf1_{ch}{t}")
            s1 = e.tmp(f"krss1_{ch}{t}"); s2 = e.tmp(f"krss2_{ch}{t}")
            e.insn(f"{s1} = v_fma_f32 {f0}, {f0}, {ss}")
            e.insn(f"{s2} = v_fma_f32 {f1}, {f1}, {s1}")
            ss = s2; xs.extend([f0, f1])

    tot_ss = _wave_reduce_sum_f32(e, ss, lxa16)
    msq = e.tmp("krmsq"); ms_e = e.tmp("krmse"); inv_rms = e.tmp("krirms")
    e.insn(f"{msq} = v_mul_f32 {tot_ss}, {c_inv512}")
    e.insn(f"{ms_e} = v_add_f32 {msq}, {eps_v}")
    e.insn(f"{inv_rms} = v_rsq_f32 {ms_e}")

    pos_v = e.v_mov_copy(pos_s, "krposv")
    pos_f64 = e.tmp("krpf64")
    e.insn(f"{pos_f64} = v_cvt_f64_u32 {pos_v}")
    p_idx = e.tmp("krpidx"); p_i2 = e.tmp("krpi2"); is_hi16 = e.tmp("krhi")
    e.insn(f"{p_idx} = v_and_b32_src0_inline {ln}, 15")
    e.insn(f"{p_i2} = v_lshlrev_b32_src0_inline {p_idx}, 1")
    e.insn(f"{is_hi16} = v_cmp_ge_u32 {ln}, {c16_v}")
    c0_r, s0_r = emit_fp64_turns_cos_sin_pair(e, pos_f64, "%inv_freq", p_i2, 0, "krr0")
    c1_r, s1_r = emit_fp64_turns_cos_sin_pair(e, pos_f64, "%inv_freq", p_i2, 1, "krr1")

    ws_m1 = e.tmp("krwsm1"); rslot = e.tmp("krrsl"); w_off = e.tmp("krwoff")
    e.insn(f"{ws_m1} = s_sub_u32 %win_size, {s_1}")
    e.insn(f"{rslot} = s_and_b32 {pos_s}, {ws_m1}")
    e.insn(f"{w_off} = s_lshl_b32 {rslot}, {s_10}")
    win_tok_ptr = e.ptr_add_s_u64(win_seq_ptr, w_off)
    do_ring = e.tmp("krdr")
    e.insn(f"{do_ring} = s_cmp_lg_i32 %write_ring, {s_0}")

    pks = []
    for ch in range(4):
        wv = e.tmp(f"krw_{ch}")
        e.insn(f"{wv} = global_load_b64_saddr {lx8}, %kv_norm {{offset = {ch * 256}}}")
        wl = e.tmp(f"krwl_{ch}"); wh = e.tmp(f"krwh_{ch}")
        e.insn(f"{wl} = slice {wv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{wh} = slice {wv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        ws = [e.bf16_to_f32_lo(wl, f"krwf0_{ch}"), e.bf16_to_f32_hi(wl, c_hi16, f"krwf1_{ch}"),
              e.bf16_to_f32_lo(wh, f"krwf2_{ch}"), e.bf16_to_f32_hi(wh, c_hi16, f"krwf3_{ch}")]
        ns = []
        for j in range(4):
            t0 = e.tmp(f"krt0_{ch}_{j}"); nv = e.tmp(f"krnv_{ch}_{j}")
            e.insn(f"{t0} = v_mul_f32 {xs[ch * 4 + j]}, {inv_rms}")
            e.insn(f"{nv} = v_mul_f32 {t0}, {ws[j]}")
            ns.append(nv)
        if ch == 3:
            r_ns = []
            for pi, (cc, ss_r) in enumerate([(c0_r, s0_r), (c1_r, s1_r)]):
                x0, x1 = ns[2 * pi], ns[2 * pi + 1]
                p0 = e.tmp(f"krp0_{pi}"); p1 = e.tmp(f"krp1_{pi}"); p2 = e.tmp(f"krp2_{pi}")
                y0 = e.tmp(f"kry0_{pi}"); y1 = e.tmp(f"kry1_{pi}")
                m0 = e.tmp(f"krm0_{pi}"); m1 = e.tmp(f"krm1_{pi}")
                e.insn(f"{p0} = v_mul_f32 {x0}, {cc}")
                e.insn(f"{p1} = v_mul_f32 {x1}, {ss_r}")
                e.insn(f"{y0} = v_sub_f32 {p0}, {p1}")
                e.insn(f"{p2} = v_mul_f32 {x1}, {cc}")
                e.insn(f"{y1} = v_fma_f32 {x0}, {ss_r}, {p2}")
                e.insn(f"{m0} = v_cndmask_b32 {x0}, {y0}, {is_hi16}")
                e.insn(f"{m1} = v_cndmask_b32 {x1}, {y1}, {is_hi16}")
                r_ns.extend([m0, m1])
            ns = r_ns
        p01 = e.pack_bf16x2_rne(ns[0], ns[1], c_7fff, c_sel_bf)
        p23 = e.pack_bf16x2_rne(ns[2], ns[3], c_7fff, c_sel_bf)
        pk64 = e.tmp(f"krpk_{ch}")
        e.insn(f"{pk64} = concat({p01}, {p23}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"global_store_b64_saddr {lx8}, {pk64}, {kv_tok_ptr} {{offset = {ch * 256}}}")
        pks.append(pk64)

    e.insn(f"low.cond_br {do_ring}, ^kr_wring, ^kr_done : reg<amdgpu.scc>")
    e.label("^kr_wring")
    for ch in range(4):
        e.insn(f"global_store_b64_saddr {lx8}, {pks[ch]}, {win_tok_ptr} {{offset = {ch * 256}}}")
    e.insn("low.br ^kr_done")
    e.label("^kr_done")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index\n  %w32 = index.constant 32 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w32, %one, %one) : index")
    e.emit("} launch(%kv_bf16: buffer, %kv_norm: buffer, %inv_freq: buffer, %win_kv: buffer, %meta_buf: buffer, %G: i32, %win_size: i32, %write_ring: i32, %eps_bits: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %kv_bf16, %kv_norm, %inv_freq, %win_kv, %meta_buf, %G, %win_size, %write_ring, %eps_bits)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32)")
    e.emit("  kernel.return\n}\n")


def emit_q_rope_inplace_ragged_loom(e: Emitter):
    """dsv41_q_rope_inplace_ragged_loom:
    1 launch across ALL total_T tokens of ALL G sequences! Zero cos/sin table (256 B inv_freq_div_2pi_f64).
    Grid: ((H + 31) / 32, total_T, 1), Block: (256, 1, 1), 0 LDS.
    Refs (3): q_bf16, inv_freq_div_2pi_f64, meta_buf (BatchSeqMeta[G])
    Consts (5): G, H, HD, q_stride, inverse  (use_tail=0 default; use q_stride=H*HD or padded!)
    """
    name = "dsv41_q_rope_inplace_ragged_loom"
    wname = f"w_{name}"
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %inv_freq: reg<amdgpu.sgpr x2>,")
    e.emit("    %meta_buf: reg<amdgpu.sgpr x2>,")
    e.emit("    %G: reg<amdgpu.sgpr>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %HD: reg<amdgpu.sgpr>,")
    e.emit("    %q_stride: reg<amdgpu.sgpr>,")
    e.emit("    %inverse: reg<amdgpu.sgpr>,")
    e.emit("    %use_tail: reg<amdgpu.sgpr>) asm {")

    s_0 = e.s_mov(0, "qrs0"); s_1 = e.s_mov(1, "qrs1"); s_sgn = e.s_mov(0x80000000, "qrssgn")
    s_5 = e.s_mov(5, "qrs5"); s_16 = e.s_mov(16, "qrs16"); s_64 = e.s_mov(64, "qrs64")

    g_s, m_ptr, local_t_s, pos_s, sp_s, ncs_s, ts_s, load_u64 = emit_find_seq_meta(
        e, "%by", "%meta_buf", "%G", "%use_tail", "qrf"
    )
    hw_v = e.tmp("qrhwv"); l16 = e.tmp("qrl16"); p_off = e.tmp("qrpoff"); p_i2 = e.tmp("qrpi2")
    e.insn(f"{hw_v} = v_lshrrev_b32_src0_inline %tid, 4")
    e.insn(f"{l16} = v_and_b32_src0_inline %tid, 15")
    e.insn(f"{p_off} = v_lshlrev_b32_src0_inline {l16}, 3")
    e.insn(f"{p_i2} = v_lshlrev_b32_src0_inline {l16}, 1")

    pos_v = e.v_mov_copy(pos_s, "qrposv")
    pos_f64 = e.tmp("qrpf64")
    e.insn(f"{pos_f64} = v_cvt_f64_u32 {pos_v}")
    c0_r, s0_raw = emit_fp64_turns_cos_sin_pair(e, pos_f64, "%inv_freq", p_i2, 0, "qrr0")
    c1_r, s1_raw = emit_fp64_turns_cos_sin_pair(e, pos_f64, "%inv_freq", p_i2, 1, "qrr1")

    is_inv = e.tmp("qrinv"); sgn_s = e.tmp("qrsgns"); sgn_v = e.tmp("qrsgnv")
    s0_r = e.tmp("qrs0r"); s1_r = e.tmp("qrs1r")
    e.insn(f"{is_inv} = s_cmp_gt_u32 %inverse, {s_0}")
    e.insn(f"{sgn_s} = s_cselect_b32 {s_sgn}, {s_0}, {is_inv}")
    e.insn(f"{sgn_v} = v_mov_b32_copy {sgn_s}")
    e.insn(f"{s0_r} = v_xor_b32 {s0_raw}, {sgn_v}")
    e.insn(f"{s1_r} = v_xor_b32 {s1_raw}, {sgn_v}")

    c_hi16 = e.v_mov(0xFFFF0000, "qrhi16"); c_7fff = e.v_mov(0x7FFF, "qr7fff")
    c_sel_bf = e.v_mov(0x07060302, "qrselbf")
    hd_b = e.tmp("qrhdb"); q_tok_lo = e.tmp("qrtlo"); q_tok_hi = e.tmp("qrthi"); r_off_e = e.tmp("qrroe")
    e.insn(f"{hd_b} = s_lshl_b32 %HD, {s_1}")
    e.insn(f"{q_tok_lo} = s_mul_i32 %by, %q_stride")
    e.insn(f"{q_tok_hi} = s_mul_hi_u32 %by, %q_stride")
    qb_l, qb_h = e.s_mul_u64_u32(q_tok_lo, q_tok_hi, e.s_mov(2, "qrs2"), "qrb")
    q_tok_ptr = e.ptr_add_s_u64("%q_bf16", qb_l, qb_h)
    e.insn(f"{r_off_e} = s_sub_u32 %HD, {s_64}")
    r_off_b = e.tmp("qrrob"); e.insn(f"{r_off_b} = s_lshl_b32 {r_off_e}, {s_1}")
    q_r_ptr = e.ptr_add_s_u64(q_tok_ptr, r_off_b)

    h_base_s = e.tmp("qrhbs"); h_base_v = e.tmp("qrhbv"); h_v = e.tmp("qrhv")
    hd_b_v = e.v_mov_copy(hd_b, "qrhdbv")
    e.insn(f"{h_base_s} = s_lshl_b32 %bx, {s_5}")
    e.insn(f"{h_base_v} = v_mov_b32_copy {h_base_s}")
    e.insn(f"{h_v} = v_add_u32 {h_base_v}, {hw_v}")

    for it in range(2):
        h_it_s = h_base_s if it == 0 else e.tmp(f"qrhis_{it}")
        if it > 0:
            e.insn(f"{h_it_s} = s_add_u32 {h_base_s}, {s_16}")
        it_ok = e.tmp(f"qrok_{it}")
        e.insn(f"{it_ok} = s_cmp_lt_u32 {h_it_s}, %H")
        e.insn(f"low.cond_br {it_ok}, ^qrr_go_{it}, ^qrr_dn_{it} : reg<amdgpu.scc>")
        e.label(f"^qrr_go_{it}")
        hi_v = h_v if it == 0 else e.tmp(f"qrhvi_{it}")
        if it > 0:
            e.insn(f"{hi_v} = v_add_u32 {h_v}, {e.v_mov(16, f'qrv16_{it}')}")
        ho = e.tmp(f"qrho_{it}"); ad = e.tmp(f"qrad_{it}")
        e.insn(f"{ho} = v_mul_lo_u32 {hi_v}, {hd_b_v}")
        e.insn(f"{ad} = v_add_u32 {ho}, {p_off}")
        xv = e.tmp(f"qrxv_{it}"); e.insn(f"{xv} = global_load_b64_saddr {ad}, {q_r_ptr}")
        xl = e.tmp(f"qrxl_{it}"); xh = e.tmp(f"qrxhl_{it}")
        e.insn(f"{xl} = slice {xv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{xh} = slice {xv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        xs = [e.bf16_to_f32_lo(xl, f"qrx0_{it}"), e.bf16_to_f32_hi(xl, c_hi16, f"qrx1_{it}"),
              e.bf16_to_f32_lo(xh, f"qrx2_{it}"), e.bf16_to_f32_hi(xh, c_hi16, f"qrx3_{it}")]
        ys = []
        for pi, (cc, ss_r) in enumerate([(c0_r, s0_r), (c1_r, s1_r)]):
            x0, x1 = xs[2 * pi], xs[2 * pi + 1]
            p0 = e.tmp(f"qrp0_{it}_{pi}"); p1 = e.tmp(f"qrp1_{it}_{pi}"); p2 = e.tmp(f"qrp2_{it}_{pi}")
            y0 = e.tmp(f"qry0_{it}_{pi}"); y1 = e.tmp(f"qry1_{it}_{pi}")
            e.insn(f"{p0} = v_mul_f32 {x0}, {cc}")
            e.insn(f"{p1} = v_mul_f32 {x1}, {ss_r}")
            e.insn(f"{y0} = v_sub_f32 {p0}, {p1}")
            e.insn(f"{p2} = v_mul_f32 {x1}, {cc}")
            e.insn(f"{y1} = v_fma_f32 {x0}, {ss_r}, {p2}")
            ys.extend([y0, y1])
        pk01 = e.pack_bf16x2_rne(ys[0], ys[1], c_7fff, c_sel_bf)
        pk23 = e.pack_bf16x2_rne(ys[2], ys[3], c_7fff, c_sel_bf)
        pk64 = e.tmp(f"qrpk_{it}")
        e.insn(f"{pk64} = concat({pk01}, {pk23}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"global_store_b64_saddr {ad}, {pk64}, {q_r_ptr}")
        e.insn(f"low.br ^qrr_dn_{it}")
        e.label(f"^qrr_dn_{it}")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index\n  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%q_bf16: buffer, %inv_freq: buffer, %meta_buf: buffer, %G: i32, %H: i32, %HD: i32, %q_stride: i32, %inverse: i32, %use_tail: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index\n  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32\n  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %q_bf16, %inv_freq, %meta_buf, %G, %H, %HD, %q_stride, %inverse, %use_tail)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return\n}\n")


def emit_woa_8group_packed_inv_rope_ragged_loom(e: Emitter):
    """dsv41_woa_8group_packed_inv_rope_ragged_loom:
    Fused inverse-RoPE (FP64-turns, 256 B inv_freq!) + RHT-128 + INT8 pack across ALL total_T tokens x 8 groups!
    Fast zero-LDS-spill path for N_g == 4096 (8 waves x 4 blocks = 32 blocks, 2 barriers!).
    Grid: (1, total_T, 8), Block: (256, 1, 1), LDS: 32 B!
    """
    name = "dsv41_woa_8group_packed_inv_rope_ragged_loom"
    wname = f"w_{name}"
    LDS_BYTES = 32
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %tok: reg<amdgpu.sgpr>,")
    e.emit("    %grp: reg<amdgpu.sgpr>,")
    e.emit("    %x_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %su_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %ascale_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %abias_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %inv_freq: reg<amdgpu.sgpr x2>,")
    e.emit("    %meta_buf: reg<amdgpu.sgpr x2>,")
    e.emit("    %G: reg<amdgpu.sgpr>,")
    e.emit("    %N_g: reg<amdgpu.sgpr>,")
    e.emit("    %x_stride: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>,")
    e.emit("    %out_g_stride: reg<amdgpu.sgpr>,")
    e.emit("    %su_g_stride: reg<amdgpu.sgpr>,")
    e.emit("    %meta_g_stride: reg<amdgpu.sgpr>,")
    e.emit("    %use_tail: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    s0 = e.s_mov(0, "wrs0"); s1 = e.s_mov(1, "wrs1"); s2 = e.s_mov(2, "wrs2"); s3 = e.s_mov(3, "wrs3")
    s4 = e.s_mov(4, "wrs4"); s7 = e.s_mov(7, "wrs7"); s8 = e.s_mov(8, "wrs8")
    s_sgn = e.s_mov(0x80000000, "wrssgn")

    g_s, m_ptr, local_t_s, pos_s, sp_s, ncs_s, ts_s, load_u64 = emit_find_seq_meta(
        e, "%tok", "%meta_buf", "%G", "%use_tail", "wrf"
    )
    w_v = e.tmp("wrwv"); w_s = e.tmp("wrws"); ln = e.tmp("wrln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")

    ng_b = e.tmp("wrngb"); xg_off = e.tmp("wrxgo"); xr_b = e.tmp("wrxrb")
    xt_l = e.tmp("wrxtl"); xt_h = e.tmp("wrxth")
    e.insn(f"{ng_b} = s_lshl_b32 %N_g, {s1}")
    e.insn(f"{xg_off} = s_mul_i32 %grp, {ng_b}")
    e.insn(f"{xr_b} = s_lshl_b32 %x_stride, {s1}")
    e.insn(f"{xt_l} = s_mul_i32 %tok, {xr_b}")
    e.insn(f"{xt_h} = s_mul_hi_u32 %tok, {xr_b}")
    x_tp = e.ptr_add_s_u64("%x_base", xt_l, xt_h)
    x_gp = e.ptr_add_s_u64(x_tp, xg_off)

    og_l = e.tmp("wrogl"); og_h = e.tmp("wrogh"); ot_l = e.tmp("wrotl"); ot_h = e.tmp("wroth")
    e.insn(f"{og_l} = s_mul_i32 %grp, %out_g_stride")
    e.insn(f"{og_h} = s_mul_hi_u32 %grp, %out_g_stride")
    e.insn(f"{ot_l} = s_mul_i32 %tok, %out_stride")
    e.insn(f"{ot_h} = s_mul_hi_u32 %tok, %out_stride")
    o_gp = e.ptr_add_s_u64("%out_base", og_l, og_h)
    o_gtp = e.ptr_add_s_u64(o_gp, ot_l, ot_h)
    su_g = e.tmp("wrsug"); e.insn(f"{su_g} = s_mul_i32 %grp, %su_g_stride")

    lx8 = e.tmp("wrlx8"); lx4 = e.tmp("wrlx4"); lx16 = e.tmp("wrlx16"); lxa16 = e.tmp("wrlxa")
    e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {ln}, 3")
    e.insn(f"{lx4} = v_lshlrev_b32_src0_inline {ln}, 2")
    e.insn(f"{lx16} = v_xor_b32 {ln}, {e.v_mov(16, 'wrc16')}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lx16}, 2")
    wb4_s = e.tmp("wrw4s"); lds_w = e.tmp("wrlw")
    e.insn(f"{wb4_s} = s_lshl_b32 {w_s}, {s2}")
    e.insn(f"{lds_w} = v_add_u32 %lds_base, {e.v_mov_copy(wb4_s, 'wrw4v')}")

    c_hi16 = e.v_mov(0xFFFF0000, "wrhi16"); c_abs = e.v_mov(_U32_C_ABS, "wrabs")
    c_eps = e.v_mov(_U32_C_EPS_RAW, "wreps"); c_127 = e.v_mov(_U32_C_127, "wr127")
    c_m127 = e.v_mov(_U32_C_M127, "wrm127"); c_4_127 = e.v_mov(_U32_C_4_127_INV128, "wr4127")
    c_m127_625 = e.v_mov(_U32_C_M127_625, "wrm1276")
    sel_04 = e.v_mov(_IU8_SEL_04, "wrs04"); sel_5410 = e.v_mov(_IU8_SEL_5410, "wrs5410")
    v0 = e.v_mov(0, "wrv0"); lane_ge16 = e.tmp("wrlg16")
    e.insn(f"{lane_ge16} = v_cmp_gt_u32 {ln}, {e.v_mov(15, 'wrc15')}")

    # Compute inverse RoPE cos/sin on ALL waves (contiguous 4 blocks/wave => bi==3 is dims [384..511] of EVERY head!)
    l16 = e.tmp("wrl16"); p_i2 = e.tmp("wrpi2")
    e.insn(f"{l16} = v_and_b32_src0_inline {ln}, 15")
    e.insn(f"{p_i2} = v_lshlrev_b32_src0_inline {l16}, 1")
    pos_v = e.v_mov_copy(pos_s, "wrposv")
    pos_f64 = e.tmp("wrpf64"); e.insn(f"{pos_f64} = v_cvt_f64_u32 {pos_v}")
    c0_ld, s0_rw = emit_fp64_turns_cos_sin_pair(e, pos_f64, "%inv_freq", p_i2, 0, "wrr0")
    c1_ld, s1_rw = emit_fp64_turns_cos_sin_pair(e, pos_f64, "%inv_freq", p_i2, 1, "wrr1")
    sgn_v = e.v_mov_copy(s_sgn, "wrsgnv")
    s0_ld = e.tmp("wrs0l"); s1_ld = e.tmp("wrs1l")
    e.insn(f"{s0_ld} = v_xor_b32 {s0_rw}, {sgn_v}")
    e.insn(f"{s1_ld} = v_xor_b32 {s1_rw}, {sgn_v}")
    e.insn(f"low.br ^wr_disp({c0_ld}: reg<amdgpu.vgpr>, {c1_ld}: reg<amdgpu.vgpr>, {s0_ld}: reg<amdgpu.vgpr>, {s1_ld}: reg<amdgpu.vgpr>)")

    e.label("^wr_disp(%irc0: reg<amdgpu.vgpr>, %irc1: reg<amdgpu.vgpr>, %irs0: reg<amdgpu.vgpr>, %irs1: reg<amdgpu.vgpr>)")
    c_7fff = e.v_mov(0x7FFF, "wr7fff")
    # 4096 fast path (4 blocks/wave, 0 LDS spill, 2 barriers!)
    b0_s = e.tmp("wrb0s"); e.insn(f"{b0_s} = s_lshl_b32 {w_s}, {s2}")  # w * 4
    hfs = []; am = v0
    for bi in range(4):
        bs = b0_s if bi == 0 else e.tmp(f"wrbs_{bi}")
        if bi > 0:
            e.insn(f"{bs} = s_add_u32 {b0_s}, {e.s_mov(bi, f'wrbi_{bi}')}")
        x_bo = e.tmp(f"wrxbo_{bi}"); e.insn(f"{x_bo} = s_lshl_b32 {bs}, {s8}")
        xad = e.tmp(f"wrxad_{bi}"); e.insn(f"{xad} = v_add_u32 {e.v_mov_copy(x_bo, f'wrxbv_{bi}')}, {lx8}")
        xv = e.tmp(f"wrxv_{bi}"); e.insn(f"{xv} = global_load_b64_saddr {xad}, {x_gp} {{slc = 1, dlc = 1}}")
        xl = e.tmp(f"wrxl_{bi}"); xh = e.tmp(f"wrxh_{bi}")
        e.insn(f"{xl} = slice {xv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{xh} = slice {xv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        fs = [e.bf16_to_f32_lo(xl, f"wrf0_{bi}"), e.bf16_to_f32_hi(xl, c_hi16, f"wrf1_{bi}"),
              e.bf16_to_f32_lo(xh, f"wrf2_{bi}"), e.bf16_to_f32_hi(xh, c_hi16, f"wrf3_{bi}")]
        if bi == 3:
            # Inverse RoPE on lane >= 16 of block 3 (dims [448..511]) for EVERY head w_s=0..7!
            r_fs = []
            for pi, (cc, ss_r) in enumerate([("%irc0", "%irs0"), ("%irc1", "%irs1")]):
                x0, x1 = fs[2 * pi], fs[2 * pi + 1]
                p0 = e.tmp(f"wrp0_{pi}"); p1 = e.tmp(f"wrp1_{pi}"); p2 = e.tmp(f"wrp2_{pi}")
                y0 = e.tmp(f"wry0_{pi}"); y1 = e.tmp(f"wry1_{pi}")
                e.insn(f"{p0} = v_mul_f32 {x0}, {cc}")
                e.insn(f"{p1} = v_mul_f32 {x1}, {ss_r}")
                e.insn(f"{y0} = v_sub_f32 {p0}, {p1}")
                e.insn(f"{p2} = v_mul_f32 {x1}, {cc}")
                e.insn(f"{y1} = v_fma_f32 {x0}, {ss_r}, {p2}")
                # Match live htr_w11_woa8_inv_rope_rht128_bf16_to_i8 BF16-RNE roundtrip
                yb0 = e.f32_to_bf16_rne_u32(y0, c_7fff)
                yb1 = e.f32_to_bf16_rne_u32(y1, c_7fff)
                y0r = e.tmp(f"wry0r_{pi}"); y1r = e.tmp(f"wry1r_{pi}")
                e.insn(f"{y0r} = v_and_b32 {yb0}, {c_hi16}")
                e.insn(f"{y1r} = v_and_b32 {yb1}, {c_hi16}")
                m0 = e.tmp(f"wrm0_{pi}"); m1 = e.tmp(f"wrm1_{pi}")
                e.insn(f"{m0} = v_cndmask_b32 {x0}, {y0r}, {lane_ge16}")
                e.insn(f"{m1} = v_cndmask_b32 {x1}, {y1r}, {lane_ge16}")
                r_fs.extend([m0, m1])
            fs = r_fs
        su_b = e.tmp(f"wrsub_{bi}"); su_o = e.tmp(f"wrsuo_{bi}")
        e.insn(f"{su_b} = s_lshl_b32 {bs}, {s4}")
        e.insn(f"{su_o} = s_add_u32 {su_g}, {su_b}")
        sg = _apply_sign_4(e, fs, "%su_base", e.v_mov_copy(su_o, f"wrsuv_{bi}"), ln)
        hf = _fwht128_wave4(e, sg, ln)
        hfs.append((bs, hf))
        for j in range(4):
            af = e.tmp(f"wraf_{bi}_{j}"); amn = e.tmp(f"wram_{bi}_{j}")
            e.insn(f"{af} = v_and_b32 {hf[j]}, {c_abs}")
            e.insn(f"{amn} = v_max_f32 {am}, {af}")
            am = amn

    wmax = _wave_reduce_max_f32(e, am, lxa16)
    e.insn(f"ds_write_b32 {lds_w}, {wmax}")
    e.insn("s_barrier")
    rm = e.tmp("wrrm0"); e.insn(f"{rm} = ds_read_b32 %lds_base")
    for wi in range(1, 8):
        rv = e.tmp(f"wrrv_{wi}"); rn = e.tmp(f"wrrn_{wi}")
        e.insn(f"{rv} = ds_read_b32 %lds_base {{offset = {wi * 4}}}")
        e.insn(f"{rn} = v_max_f32 {rm}, {rv}")
        rm = rn
    am_c = e.tmp("wramc"); inv_am = e.tmp("wriam"); inv_s = e.tmp("wrins")
    e.insn(f"{am_c} = v_max_f32 {rm}, {c_eps}")
    e.insn(f"{inv_am} = v_rcp_f32 {am_c}")
    e.insn(f"{inv_s} = v_mul_f32 {c_127}, {inv_am}")

    sa = v0
    for bi, (bs, hf) in enumerate(hfs):
        pk, sa = _quant4_i8(e, hf, inv_s, c_127, c_m127, sel_04, sel_5410, sa)
        ob7 = e.tmp(f"wrob_{bi}"); oad = e.tmp(f"wroad_{bi}")
        e.insn(f"{ob7} = s_lshl_b32 {bs}, {s7}")
        e.insn(f"{oad} = v_add_u32 {e.v_mov_copy(ob7, f'wrobv_{bi}')}, {lx4}")
        e.insn(f"global_store_b32_saddr {oad}, {pk}, {o_gtp}")

    wsum = _wave_reduce_sum_i32(e, sa, lxa16)
    e.insn("s_barrier")
    e.insn(f"ds_write_b32 {lds_w}, {wsum}")
    e.insn("s_barrier")
    iw0 = e.tmp("wriw0"); e.insn(f"{iw0} = s_cmp_eq_i32 {w_s}, {s0}")
    e.insn(f"low.cond_br {iw0}, ^wr_st, ^wr_dn : reg<amdgpu.scc>")
    e.label("^wr_st")
    ts = e.tmp("wrts0"); e.insn(f"{ts} = ds_read_b32 %lds_base")
    for wi in range(1, 8):
        tv = e.tmp(f"wrtv_{wi}"); tn = e.tmp(f"wrtn_{wi}")
        e.insn(f"{tv} = ds_read_b32 %lds_base {{offset = {wi * 4}}}")
        e.insn(f"{tn} = v_add_u32 {ts}, {tv}")
        ts = tn
    ts_f = e.tmp("wrtsf"); ab_v = e.tmp("wrab"); as_v = e.tmp("wras")
    mg = e.tmp("wrmg"); mi = e.tmp("wrmi"); mb4 = e.tmp("wrmb4")
    e.insn(f"{ts_f} = v_cvt_f32_i32 {ts}")
    e.insn(f"{ab_v} = v_mul_f32 {ts_f}, {c_m127_625}")
    e.insn(f"{as_v} = v_mul_f32 {am_c}, {c_4_127}")
    e.insn(f"{mg} = s_mul_i32 %grp, %meta_g_stride")
    e.insn(f"{mi} = s_add_u32 {mg}, %tok")
    e.insn(f"{mb4} = s_lshl_b32 {mi}, {s2}")
    mb4v = e.v_mov_copy(mb4, "wrmb4v")
    e.insn(f"global_store_b32_saddr {mb4v}, {as_v}, %ascale_base")
    e.insn(f"global_store_b32_saddr {mb4v}, {ab_v}, %abias_base")
    e.insn("low.br ^wr_dn")
    e.label("^wr_dn")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index, %gz: index) {{')
    e.emit("  %one = index.constant 1 : index\n  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%x: buffer, %su: buffer, %out: buffer, %ascale: buffer, %abias: buffer, %inv_freq: buffer, %meta_buf: buffer, %G: i32, %N_g: i32, %x_stride: i32, %out_stride: i32, %out_g_stride: i32, %su_g_stride: i32, %meta_g_stride: i32, %use_tail: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %by = kernel.workgroup.id<y> : index\n  %bz = kernel.workgroup.id<z> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %by32 = index.cast %by : index to i32\n  %bz32 = index.cast %bz : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %by32, %bz32, %x, %su, %out, %ascale, %abias, %inv_freq, %meta_buf, %G, %N_g, %x_stride, %out_stride, %out_g_stride, %su_g_stride, %meta_g_stride, %use_tail)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return\n}\n")


def patch_mqa_v6_to_ragged():
    """Generate dsv41_sparse_attn_mqa_wmma_v2_ragged_loom by transforming emit_mqa_v6_bk32_pipe_loom
    with BatchSeqMeta[G] lookup, cids NT, s_setprio 1/0, and FP64-turns on-the-fly Q-RoPE (0 B cos/sin table!).
    """
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_dsv41_prefill_loom.py"), "r") as f:
        src = f.read()
    start = src.index("def emit_mqa_v6_bk32_pipe_loom(e: Emitter):")
    end = src.index("def emit_mqa_v6_bk32_bf16_loom(e: Emitter):")
    fn = src[start:end]

    fn = fn.replace("def emit_mqa_v6_bk32_pipe_loom(e: Emitter):", "def emit_mqa_v2_ragged_loom(e: Emitter):")
    fn = fn.replace('name = "dsv41_mqa_v6_bk32_pipe_loom"', 'name = "dsv41_sparse_attn_mqa_wmma_v2_ragged_loom"')

    # Replace cos_tab/sin_tab args with inv_freq + meta_buf + G + use_tail + ced_clamp
    old_sig = (
        '    e.emit("    %cos_tab: reg<amdgpu.sgpr x2>,")\n'
        '    e.emit("    %sin_tab: reg<amdgpu.sgpr x2>,")\n'
        '    e.emit("    %win_size: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %win_is_ring: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %win_base_pos: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %n_comp_sel: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %H: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %D: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %rope_dim: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %start_pos: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %scale_bits: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %out_stride: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %q_stride: reg<amdgpu.sgpr>) asm {")'
    )
    new_sig = (
        '    e.emit("    %inv_freq: reg<amdgpu.sgpr x2>,")\n'
        '    e.emit("    %meta_buf: reg<amdgpu.sgpr x2>,")\n'
        '    e.emit("    %G: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %win_size: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %win_is_ring: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %use_tail: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %ced_clamp: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %H: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %D: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %rope_dim: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %scale_bits: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %out_stride: reg<amdgpu.sgpr>,")\n'
        '    e.emit("    %q_stride: reg<amdgpu.sgpr>) asm {")'
    )
    assert old_sig in fn, "old_sig not found"
    fn = fn.replace(old_sig, new_sig)

    # Inject BatchSeqMeta lookup right after pos_s line
    old_pos = '    pos_s = e.tmp("mpos")\n    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")'
    new_pos = (
        '    g_s, m_ptr, local_t_s, pos_s, sp_s, ncs_s, ts_s, load_u64 = emit_find_seq_meta(\n'
        '        e, "%by", "%meta_buf", "%G", "%use_tail", "mqrf"\n'
        '    )\n'
        '    wl_o, wh_o = load_u64(32, "wo")\n'
        '    cl_o, ch_o = load_u64(40, "co")\n'
        '    cil_o, cih_o = load_u64(56, "cio")\n'
        '    win_kv_p = e.ptr_add_s_u64("%win_kv", wl_o, wh_o)\n'
        '    comp_kv_p = e.ptr_add_s_u64("%comp_kv", cl_o, ch_o)\n'
        '    cidx_base_p = e.ptr_add_s_u64("%comp_idxs", cil_o, cih_o)\n'
        '    is_cc = e.tmp("miscc"); wbp_s = e.tmp("mwbps")\n'
        '    e.insn(f"{is_cc} = s_cmp_lg_i32 %ced_clamp, {s_0}")\n'
        '    e.insn(f"{wbp_s} = s_cselect_b32 {sp_s}, {s_0}, {is_cc}")'
    )
    assert old_pos in fn, "old_pos not found"
    fn = fn.replace(old_pos, new_pos)

    old_launch = (
        '    e.emit("} launch(%out_bf16: buffer, %q_bf16: buffer, %win_kv: buffer, %comp_kv: buffer, %comp_idxs: buffer, %attn_sink: buffer, %cos_tab: buffer, %sin_tab: buffer, %win_size: i32, %win_is_ring: i32, %win_base_pos: i32, %n_comp_sel: i32, %H: i32, %D: i32, %rope_dim: i32, %start_pos: i32, %scale_bits: i32, %out_stride: i32, %q_stride: i32) {")\n'
        '    e.emit("  %tid = kernel.workitem.id<x> : index")\n'
        '    e.emit("  %bx = kernel.workgroup.id<x> : index")\n'
        '    e.emit("  %by = kernel.workgroup.id<y> : index")\n'
        '    e.emit("  %t32 = index.cast %tid : index to i32")\n'
        '    e.emit("  %bx32 = index.cast %bx : index to i32")\n'
        '    e.emit("  %by32 = index.cast %by : index to i32")\n'
        '    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")\n'
        '    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_bf16, %q_bf16, %win_kv, %comp_kv, %comp_idxs, %attn_sink, %cos_tab, %sin_tab, %win_size, %win_is_ring, %win_base_pos, %n_comp_sel, %H, %D, %rope_dim, %start_pos, %scale_bits, %out_stride, %q_stride)")\n'
        '    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)")'
    )
    new_launch = (
        '    e.emit("} launch(%out_bf16: buffer, %q_bf16: buffer, %win_kv: buffer, %comp_kv: buffer, %comp_idxs: buffer, %attn_sink: buffer, %inv_freq: buffer, %meta_buf: buffer, %G: i32, %win_size: i32, %win_is_ring: i32, %use_tail: i32, %ced_clamp: i32, %H: i32, %D: i32, %rope_dim: i32, %scale_bits: i32, %out_stride: i32, %q_stride: i32) {")\n'
        '    e.emit("  %tid = kernel.workitem.id<x> : index")\n'
        '    e.emit("  %bx = kernel.workgroup.id<x> : index")\n'
        '    e.emit("  %by = kernel.workgroup.id<y> : index")\n'
        '    e.emit("  %t32 = index.cast %tid : index to i32")\n'
        '    e.emit("  %bx32 = index.cast %bx : index to i32")\n'
        '    e.emit("  %by32 = index.cast %by : index to i32")\n'
        '    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")\n'
        '    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_bf16, %q_bf16, %win_kv, %comp_kv, %comp_idxs, %attn_sink, %inv_freq, %meta_buf, %G, %win_size, %win_is_ring, %use_tail, %ced_clamp, %H, %D, %rope_dim, %scale_bits, %out_stride, %q_stride)")\n'
        '    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)")'
    )
    assert old_launch in fn, "old_launch not found"
    fn = fn.replace(old_launch, new_launch)

    # Replace %win_kv / %comp_kv / %win_base_pos / %n_comp_sel references with per-seq values
    fn = fn.replace("'%win_base_pos'", "wbp_s")
    fn = fn.replace('"%win_base_pos"', "wbp_s")
    fn = fn.replace("'%n_comp_sel'", "ncs_s")
    fn = fn.replace('"%n_comp_sel"', "ncs_s")
    fn = fn.replace('%win_base_pos', '{wbp_s}')
    fn = fn.replace('%n_comp_sel', '{ncs_s}')
    fn = fn.replace('global_load_b128_saddr {w_go}, %win_kv', 'global_load_b128_saddr {w_go}, {win_kv_p}')
    fn = fn.replace('global_load_b64_saddr {c_pko}, %comp_kv', 'global_load_b64_saddr {c_pko}, {comp_kv_p}')
    fn = fn.replace('global_load_u8_saddr {c_sfo}, %comp_kv', 'global_load_u8_saddr {c_sfo}, {comp_kv_p}')
    # cids_tok_ptr uses local_t_s * ncs_s + cidx_base_p!
    old_ci = (
        '    ci_lo = e.tmp("mcilo"); ci_hi = e.tmp("mcihi")\n'
        '    e.insn(f"{ci_lo} = s_mul_i32 %by, {ncs_s}")\n'
        '    e.insn(f"{ci_hi} = s_mul_hi_u32 %by, {ncs_s}")\n'
        '    ci_bl, ci_bh = e.s_mul_u64_u32(ci_lo, ci_hi, s_4, "mcib")\n'
        '    cids_tok_ptr = e.ptr_add_s_u64("%comp_idxs", ci_bl, ci_bh)'
    )
    new_ci = (
        '    ci_lo = e.tmp("mcilo"); ci_hi = e.tmp("mcihi")\n'
        '    e.insn(f"{ci_lo} = s_mul_i32 {local_t_s}, {ncs_s}")\n'
        '    e.insn(f"{ci_hi} = s_mul_hi_u32 {local_t_s}, {ncs_s}")\n'
        '    ci_bl, ci_bh = e.s_mul_u64_u32(ci_lo, ci_hi, s_4, "mcib")\n'
        '    cids_tok_ptr = e.ptr_add_s_u64(cidx_base_p, ci_bl, ci_bh)'
    )
    assert old_ci in fn, "old_ci not found"
    fn = fn.replace(old_ci, new_ci)

    # Replace Q-RoPE table loads with FP64-turns on-the-fly RoPE (0 B cos/sin table!)
    old_rp = (
        '    rp_off = e.tmp("mrpo"); rp_hi = e.tmp("mrph")\n'
        '    e.insn(f"{rp_off} = s_mul_i32 {pos_s}, {e.s_mov(128, \'ms128r\')}")\n'
        '    e.insn(f"{rp_hi} = s_mul_hi_u32 {pos_s}, {e.s_mov(128, \'ms128rh\')}")\n'
        '    cos_p = e.ptr_add_s_u64("%cos_tab", rp_off, rp_hi)\n'
        '    sin_p = e.ptr_add_s_u64("%sin_tab", rp_off, rp_hi)'
    )
    new_rp = (
        '    pos_v_r = e.v_mov_copy(pos_s, "mposvr")\n'
        '    pos_f64_r = e.tmp("mpf64r")\n'
        '    e.insn(f"{pos_f64_r} = v_cvt_f64_u32 {pos_v_r}")'
    )
    assert old_rp in fn, "old_rp not found"
    fn = fn.replace(old_rp, new_rp)

    old_cs = (
        '            cs_r = e.tmp(f"mcsr_{di}_{k}"); sn_r = e.tmp(f"msnr_{di}_{k}")\n'
        '            bo = (p_base + k) * 4\n'
        '            bo_s = f" {{offset = {bo}}}" if bo else ""\n'
        '            e.insn(f"{cs_r} = global_load_b32_saddr {zv_r}, {cos_p}{bo_s}")\n'
        '            e.insn(f"{sn_r} = global_load_b32_saddr {zv_r}, {sin_p}{bo_s}")'
    )
    new_cs = (
        '            cs_r, sn_r = emit_fp64_turns_cos_sin_pair(e, pos_f64_r, "%inv_freq", zv_r, p_base + k, f"mcwr_{di}_{k}")'
    )
    assert old_cs in fn, "old_cs not found"
    fn = fn.replace(old_cs, new_cs)
    ns = dict(globals())
    exec(fn, ns)
    return ns["emit_mqa_v2_ragged_loom"]


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "kernels/dsv41_attn_b2_ragged.loom"
    e = Emitter()
    e.emit("// Attention Batch 2: Ragged BatchSeqMeta[G] Prefill Kernels (gfx1151, Wave32)")
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()
    emit_kv_norm_rope_win_ragged_loom(e)
    emit_q_rope_inplace_ragged_loom(e)
    emit_woa_8group_packed_inv_rope_ragged_loom(e)
    emit_mqa_v2_ragged_loom = patch_mqa_v6_to_ragged()
    emit_mqa_v2_ragged_loom(e)
    with open(out_path, "w") as f:
        f.write(e.text())
    print(f"Wrote {out_path} ({len(e.lines)} lines)")


if __name__ == "__main__":
    main()
