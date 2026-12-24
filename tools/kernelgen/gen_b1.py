#!/usr/bin/env python3
"""Attention kernels, batch 1 (gfx1151, Wave32):
  1. dsv41_rope_cw_check_loom                  (FP64 turn-reduction RoPE verifier @ pos 0..1M)
  2. dsv41_kv_norm_rope_win_cw_loom            (0 B cos/sin table! 256 B inv_freq_div_2pi_f64)
  3. dsv41_q_rope_inplace_cw_loom              (0 B cos/sin table! 256 B inv_freq_div_2pi_f64)
  4. dsv41_mhc_sink_pre_rmsnorm_msu2_i8_loom   (fused Sinkhorn-20 + pre_rmsnorm + opt x + 2x RHT128 i8)
  5. dsv41_mhc_sink_pre_rmsnorm_msu3_i8_loom   (fused Sinkhorn-20 + pre_rmsnorm + opt x + 3x RHT128 i8)
  6. dsv41_mhc_t1_sink_pre_rmsnorm_loom        (B=1 fused sk5-20 + pre_rmsnorm, 1 launch instead of 2)
  7. dsv41_mhc_sink_pre_rmsnorm_b_loom         (B=4..32 fused Sinkhorn-20(n_sk) + pre_rmsnorm, -80 launches/step)
  8. dsv41_build_idx_bmw_v2_loom               (Exact-BMW-CSA2 v2: 272 B/64-slot, 3.01x smaller pool!)
  9. dsv41_indexer_bmw_ub_v2_loom              (Exact-BMW-CSA2 v2 sound upper-bound scorer)
"""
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


def emit_fp64_turns_cos_sin(e: Emitter, pos_u32_v, inv_freq_div_2pi_ptr, pair_idx_v, tag="cw"):
    """Compute (cos, sin) for one (pos, pair_idx) using FP64 turn-reduction + gfx1151 v_cos_f32/v_sin_f32.
    inv_freq_div_2pi_ptr points to 32 x f64 (256 B total = 512 B for both schedules!).
    """
    p_off = e.tmp(f"{tag}_po")
    e.insn(f"{p_off} = v_lshlrev_b32_src0_inline {pair_idx_v}, 3")  # * 8 bytes (f64)
    freq = e.tmp(f"{tag}_frq")
    e.insn(f"{freq} = global_load_b64_saddr {p_off}, {inv_freq_div_2pi_ptr}")
    pos_f64 = e.tmp(f"{tag}_pf64")
    e.insn(f"{pos_f64} = v_cvt_f64_u32 {pos_u32_v}")
    turns = e.tmp(f"{tag}_trn")
    e.insn(f"{turns} = v_mul_f64 {pos_f64}, {freq}")
    rnd = e.tmp(f"{tag}_rnd")
    e.insn(f"{rnd} = v_rndne_f64 {turns}")
    frac64 = e.tmp(f"{tag}_f64")
    e.insn(f"{frac64} = v_sub_f64 {turns}, {rnd}")
    frac32 = e.tmp(f"{tag}_f32")
    e.insn(f"{frac32} = v_cvt_f32_f64 {frac64}")
    cs = e.tmp(f"{tag}_cs")
    sn = e.tmp(f"{tag}_sn")
    e.insn(f"{cs} = v_cos_f32 {frac32}")
    e.insn(f"{sn} = v_sin_f32 {frac32}")
    return cs, sn


def emit_fp64_turns_cos_sin_pair(e: Emitter, pos_f64, inv_freq_ptr, p_idx_base_v, k_off, tag="cwp"):
    """Load inv_freq_div_2pi_f64[p_idx_base + k_off] and compute (cos, sin)."""
    p_off = e.tmp(f"{tag}_po")
    e.insn(f"{p_off} = v_lshlrev_b32_src0_inline {p_idx_base_v}, 3")
    bo_s = f" {{offset = {k_off * 8}}}" if k_off else ""
    freq = e.tmp(f"{tag}_frq")
    e.insn(f"{freq} = global_load_b64_saddr {p_off}, {inv_freq_ptr}{bo_s}")
    turns = e.tmp(f"{tag}_trn")
    e.insn(f"{turns} = v_mul_f64 {pos_f64}, {freq}")
    rnd = e.tmp(f"{tag}_rnd")
    e.insn(f"{rnd} = v_rndne_f64 {turns}")
    frac64 = e.tmp(f"{tag}_f64")
    e.insn(f"{frac64} = v_sub_f64 {turns}, {rnd}")
    frac32 = e.tmp(f"{tag}_f32")
    e.insn(f"{frac32} = v_cvt_f32_f64 {frac64}")
    cs = e.tmp(f"{tag}_cs")
    sn = e.tmp(f"{tag}_sn")
    e.insn(f"{cs} = v_cos_f32 {frac32}")
    e.insn(f"{sn} = v_sin_f32 {frac32}")
    return cs, sn


def emit_rope_cw_check_loom(e: Emitter):
    """Evaluate FP64 turn-reduction RoPE cos/sin for N positions x 32 freq pairs on GPU.
    Grid: (N, 1, 1), Block: (32, 1, 1).
    Refs: out_cos[N*32], out_sin[N*32], pos_list[N] (u32), inv_freq_div_2pi_f64[32] (256 B).
    """
    name = "dsv41_rope_cw_check_loom"
    wname = f"w_{name}"
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %out_cos: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_sin: reg<amdgpu.sgpr x2>,")
    e.emit("    %pos_list: reg<amdgpu.sgpr x2>,")
    e.emit("    %inv_freq: reg<amdgpu.sgpr x2>) asm {")
    ln = e.tmp("cwc_ln")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")
    bx4 = e.tmp("cwc_bx4"); bx4v = e.tmp("cwc_bx4v")
    e.insn(f"{bx4} = s_lshl_b32 %bx, {e.s_mov(2, 'cwcs2')}")
    e.insn(f"{bx4v} = v_mov_b32_copy {bx4}")
    pos_v = e.tmp("cwc_pos")
    e.insn(f"{pos_v} = global_load_b32_saddr {bx4v}, %pos_list")
    cs, sn = emit_fp64_turns_cos_sin(e, pos_v, "%inv_freq", ln, "cwck")
    row_b = e.tmp("cwc_rb")
    e.insn(f"{row_b} = s_lshl_b32 %bx, {e.s_mov(7, 'cwcs7')}")  # 32 * 4 = 128 B
    cp = e.ptr_add_s_u64("%out_cos", row_b)
    sp = e.ptr_add_s_u64("%out_sin", row_b)
    lx4 = e.tmp("cwc_lx4")
    e.insn(f"{lx4} = v_lshlrev_b32_src0_inline {ln}, 2")
    e.insn(f"global_store_b32_saddr {lx4}, {cs}, {cp}")
    e.insn(f"global_store_b32_saddr {lx4}, {sn}, {sp}")
    e.insn("return")
    e.emit("}")
    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w32 = index.constant 32 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w32, %one, %one) : index")
    e.emit("} launch(%out_cos: buffer, %out_sin: buffer, %pos_list: buffer, %inv_freq: buffer) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %out_cos, %out_sin, %pos_list, %inv_freq)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_kv_norm_rope_win_cw_loom(e: Emitter):
    """Table-free dsv41_kv_norm_rope_win_cw_loom (256 B inv_freq_div_2pi_f64, 0 B cos/sin tables!).
    Grid: (T, 1, 1), Block: (32, 1, 1), 0 LDS.
    Refs (4): kv_bf16 (in/out), kv_norm, inv_freq_div_2pi_f64, win_kv_ring
    Consts (4): start_pos, win_size, write_ring, eps_bits
    """
    name = "dsv41_kv_norm_rope_win_cw_loom"
    wname = f"w_{name}"
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %kv_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %kv_norm: reg<amdgpu.sgpr x2>,")
    e.emit("    %inv_freq: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %write_ring: reg<amdgpu.sgpr>,")
    e.emit("    %eps_bits: reg<amdgpu.sgpr>) asm {")

    s_1 = e.s_mov(1, "kcs1")
    s_10 = e.s_mov(10, "kcs10")
    ln = e.tmp("kcln")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")
    lx8 = e.tmp("kclx8"); c16_v = e.v_mov(16, "kcc16")
    lxor16 = e.tmp("kcx16"); lxa16 = e.tmp("kca16")
    e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {ln}, 3")
    e.insn(f"{lxor16} = v_xor_b32 {ln}, {c16_v}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lxor16}, 2")

    c_hi16 = e.v_mov(0xFFFF0000, "kchi16")
    c_7fff = e.v_mov(0x7FFF, "kc7fff")
    c_sel_bf = e.v_mov(0x07060302, "kcselbf")
    c_inv512 = e.v_mov(f32_u32(1.0 / 512.0), "kci512")
    eps_v = e.v_mov_copy("%eps_bits", "kcepsv")

    kv_off_s = e.tmp("kcoffs")
    e.insn(f"{kv_off_s} = s_lshl_b32 %bx, {s_10}")
    kv_tok_ptr = e.ptr_add_s_u64("%kv_bf16", kv_off_s)

    xs = []
    ss = e.v_mov(0, "kcss0")
    for ch in range(4):
        xv = e.tmp(f"kcx_{ch}")
        e.insn(f"{xv} = global_load_b64_saddr {lx8}, {kv_tok_ptr} {{offset = {ch * 256}}}")
        xl = e.tmp(f"kcxl_{ch}"); xh = e.tmp(f"kcxh_{ch}")
        e.insn(f"{xl} = slice {xv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{xh} = slice {xv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        for w_i, t in ((xl, "l"), (xh, "h")):
            f0 = e.bf16_to_f32_lo(w_i, f"kcf0_{ch}{t}")
            f1 = e.bf16_to_f32_hi(w_i, c_hi16, f"kcf1_{ch}{t}")
            s1 = e.tmp(f"kcss1_{ch}{t}"); s2 = e.tmp(f"kcss2_{ch}{t}")
            e.insn(f"{s1} = v_fma_f32 {f0}, {f0}, {ss}")
            e.insn(f"{s2} = v_fma_f32 {f1}, {f1}, {s1}")
            ss = s2
            xs.extend([f0, f1])

    tot_ss = _wave_reduce_sum_f32(e, ss, lxa16)
    msq = e.tmp("kcmsq"); ms_e = e.tmp("kcmse"); inv_rms = e.tmp("kcirms")
    e.insn(f"{msq} = v_mul_f32 {tot_ss}, {c_inv512}")
    e.insn(f"{ms_e} = v_add_f32 {msq}, {eps_v}")
    e.insn(f"{inv_rms} = v_rsq_f32 {ms_e}")

    # On-the-fly FP64-turns RoPE for trailing 64 dims (lane >= 16, 2 pairs per lane: (l16*2)+0, (l16*2)+1)
    pos_s = e.tmp("kcpos")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %bx")
    pos_v = e.v_mov_copy(pos_s, "kcposv")
    pos_f64 = e.tmp("kcpf64")
    e.insn(f"{pos_f64} = v_cvt_f64_u32 {pos_v}")
    p_idx = e.tmp("kcpidx"); p_i2 = e.tmp("kcpi2"); is_hi16 = e.tmp("kchi")
    e.insn(f"{p_idx} = v_and_b32_src0_inline {ln}, 15")
    e.insn(f"{p_i2} = v_lshlrev_b32_src0_inline {p_idx}, 1")
    e.insn(f"{is_hi16} = v_cmp_ge_u32 {ln}, {c16_v}")
    c0_r, s0_r = emit_fp64_turns_cos_sin_pair(e, pos_f64, "%inv_freq", p_i2, 0, "kcr0")
    c1_r, s1_r = emit_fp64_turns_cos_sin_pair(e, pos_f64, "%inv_freq", p_i2, 1, "kcr1")

    ws_m1 = e.tmp("kcwsm1"); rslot = e.tmp("kcrsl"); w_off = e.tmp("kcwoff")
    e.insn(f"{ws_m1} = s_sub_u32 %win_size, {s_1}")
    e.insn(f"{rslot} = s_and_b32 {pos_s}, {ws_m1}")
    e.insn(f"{w_off} = s_lshl_b32 {rslot}, {s_10}")
    win_tok_ptr = e.ptr_add_s_u64("%win_kv", w_off)
    do_ring = e.tmp("kcdr")
    e.insn(f"{do_ring} = s_cmp_ge_u32 %bx, %write_ring")

    pks = []
    for ch in range(4):
        wv = e.tmp(f"kcw_{ch}")
        e.insn(f"{wv} = global_load_b64_saddr {lx8}, %kv_norm {{offset = {ch * 256}}}")
        wl = e.tmp(f"kcwl_{ch}"); wh = e.tmp(f"kcwh_{ch}")
        e.insn(f"{wl} = slice {wv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{wh} = slice {wv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        ws = [
            e.bf16_to_f32_lo(wl, f"kcwf0_{ch}"),
            e.bf16_to_f32_hi(wl, c_hi16, f"kcwf1_{ch}"),
            e.bf16_to_f32_lo(wh, f"kcwf2_{ch}"),
            e.bf16_to_f32_hi(wh, c_hi16, f"kcwf3_{ch}"),
        ]
        ns = []
        for j in range(4):
            t0 = e.tmp(f"kct0_{ch}_{j}"); nv = e.tmp(f"kcnv_{ch}_{j}")
            e.insn(f"{t0} = v_mul_f32 {xs[ch * 4 + j]}, {inv_rms}")
            e.insn(f"{nv} = v_mul_f32 {t0}, {ws[j]}")
            ns.append(nv)
        if ch == 3:
            r_ns = []
            for pi, (cc, ss_r) in enumerate([(c0_r, s0_r), (c1_r, s1_r)]):
                x0, x1 = ns[2 * pi], ns[2 * pi + 1]
                p0 = e.tmp(f"kcp0_{pi}"); p1 = e.tmp(f"kcp1_{pi}")
                y0 = e.tmp(f"kcy0_{pi}"); y1 = e.tmp(f"kcy1_{pi}")
                p2 = e.tmp(f"kcp2_{pi}")
                m0 = e.tmp(f"kcm0_{pi}"); m1 = e.tmp(f"kcm1_{pi}")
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
        pk64 = e.tmp(f"kcpk_{ch}")
        e.insn(f"{pk64} = concat({p01}, {p23}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"global_store_b64_saddr {lx8}, {pk64}, {kv_tok_ptr} {{offset = {ch * 256}}}")
        pks.append(pk64)

    e.insn(f"low.cond_br {do_ring}, ^kc_wring, ^kc_done : reg<amdgpu.scc>")
    e.label("^kc_wring")
    for ch in range(4):
        e.insn(f"global_store_b64_saddr {lx8}, {pks[ch]}, {win_tok_ptr} {{offset = {ch * 256}}}")
    e.insn("low.br ^kc_done")
    e.label("^kc_done")
    e.insn("return")
    e.emit("}")
    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w32 = index.constant 32 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w32, %one, %one) : index")
    e.emit("} launch(%kv_bf16: buffer, %kv_norm: buffer, %inv_freq: buffer, %win_kv: buffer, %start_pos: i32, %win_size: i32, %write_ring: i32, %eps_bits: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %kv_bf16, %kv_norm, %inv_freq, %win_kv, %start_pos, %win_size, %write_ring, %eps_bits)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_q_rope_inplace_cw_loom(e: Emitter):
    """Table-free dsv41_q_rope_inplace_cw_loom (256 B inv_freq_div_2pi_f64, 0 B cos/sin tables!).
    Grid: ((H + 31) / 32, T, 1), Block: (256, 1, 1).
    Refs (2): q_bf16, inv_freq_div_2pi_f64
    Consts (4): H, HD, start_pos, inverse
    """
    name = "dsv41_q_rope_inplace_cw_loom"
    wname = f"w_{name}"
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %inv_freq: reg<amdgpu.sgpr x2>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %HD: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %inverse: reg<amdgpu.sgpr>) asm {")

    s_0 = e.s_mov(0, "qcs0"); s_1 = e.s_mov(1, "qcs1")
    s_sgn = e.s_mov(0x80000000, "qcssgn"); s_5 = e.s_mov(5, "qcs5")
    s_16 = e.s_mov(16, "qcs16"); s_64 = e.s_mov(64, "qcs64")

    hw_v = e.tmp("qchwv"); l16 = e.tmp("qcl16"); p_off = e.tmp("qcpoff"); p_i2 = e.tmp("qcpi2")
    e.insn(f"{hw_v} = v_lshrrev_b32_src0_inline %tid, 4")
    e.insn(f"{l16} = v_and_b32_src0_inline %tid, 15")
    e.insn(f"{p_off} = v_lshlrev_b32_src0_inline {l16}, 3")
    e.insn(f"{p_i2} = v_lshlrev_b32_src0_inline {l16}, 1")

    pos_s = e.tmp("qcpos")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")
    pos_v = e.v_mov_copy(pos_s, "qcposv")
    pos_f64 = e.tmp("qcpf64")
    e.insn(f"{pos_f64} = v_cvt_f64_u32 {pos_v}")
    c0_r, s0_raw = emit_fp64_turns_cos_sin_pair(e, pos_f64, "%inv_freq", p_i2, 0, "qcr0")
    c1_r, s1_raw = emit_fp64_turns_cos_sin_pair(e, pos_f64, "%inv_freq", p_i2, 1, "qcr1")

    is_inv = e.tmp("qcinv"); sgn_s = e.tmp("qcsgns"); sgn_v = e.tmp("qcsgnv")
    s0_r = e.tmp("qcs0r"); s1_r = e.tmp("qcs1r")
    e.insn(f"{is_inv} = s_cmp_gt_u32 %inverse, {s_0}")
    e.insn(f"{sgn_s} = s_cselect_b32 {s_sgn}, {s_0}, {is_inv}")
    e.insn(f"{sgn_v} = v_mov_b32_copy {sgn_s}")
    e.insn(f"{s0_r} = v_xor_b32 {s0_raw}, {sgn_v}")
    e.insn(f"{s1_r} = v_xor_b32 {s1_raw}, {sgn_v}")

    c_hi16 = e.v_mov(0xFFFF0000, "qchi16")
    c_7fff = e.v_mov(0x7FFF, "qc7fff")
    c_sel_bf = e.v_mov(0x07060302, "qcselbf")

    hd_b = e.tmp("qchdb"); q_tok_e = e.tmp("qcqte"); r_off_e = e.tmp("qcroe")
    q_tok_lo = e.tmp("qctlo"); q_tok_hi = e.tmp("qcthi")
    e.insn(f"{hd_b} = s_lshl_b32 %HD, {s_1}")
    e.insn(f"{q_tok_e} = s_mul_i32 %by, %H")
    e.insn(f"{r_off_e} = s_sub_u32 %HD, {s_64}")
    e.insn(f"{q_tok_lo} = s_mul_i32 {q_tok_e}, {hd_b}")
    e.insn(f"{q_tok_hi} = s_mul_hi_u32 {q_tok_e}, {hd_b}")
    q_tok_ptr = e.ptr_add_s_u64("%q_bf16", q_tok_lo, q_tok_hi)
    r_off_b = e.tmp("qcrob")
    e.insn(f"{r_off_b} = s_lshl_b32 {r_off_e}, {s_1}")
    q_r_ptr = e.ptr_add_s_u64(q_tok_ptr, r_off_b)

    h_base_s = e.tmp("qchbs"); h_base_v = e.tmp("qchbv"); h_v = e.tmp("qchv")
    hd_b_v = e.v_mov_copy(hd_b, "qchdbv")
    e.insn(f"{h_base_s} = s_lshl_b32 %bx, {s_5}")
    e.insn(f"{h_base_v} = v_mov_b32_copy {h_base_s}")
    e.insn(f"{h_v} = v_add_u32 {h_base_v}, {hw_v}")

    for it in range(2):
        if it == 0:
            h_it_s = h_base_s
        else:
            h_it_s = e.tmp(f"qchis_{it}")
            e.insn(f"{h_it_s} = s_add_u32 {h_base_s}, {s_16}")
        it_ok = e.tmp(f"qcok_{it}")
        e.insn(f"{it_ok} = s_cmp_lt_u32 {h_it_s}, %H")
        e.insn(f"low.cond_br {it_ok}, ^qcp_go_{it}, ^qcp_dn_{it} : reg<amdgpu.scc>")
        e.label(f"^qcp_go_{it}")
        hi_v = h_v if it == 0 else e.tmp(f"qchvi_{it}")
        if it > 0:
            e.insn(f"{hi_v} = v_add_u32 {h_v}, {e.v_mov(16, f'qcv16_{it}')}")
        ho = e.tmp(f"qcho_{it}"); ad = e.tmp(f"qcad_{it}")
        e.insn(f"{ho} = v_mul_lo_u32 {hi_v}, {hd_b_v}")
        e.insn(f"{ad} = v_add_u32 {ho}, {p_off}")
        xv = e.tmp(f"qcxv_{it}")
        e.insn(f"{xv} = global_load_b64_saddr {ad}, {q_r_ptr}")
        xl = e.tmp(f"qcxl_{it}"); xh = e.tmp(f"qcxh_{it}")
        e.insn(f"{xl} = slice {xv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{xh} = slice {xv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        xs = [
            e.bf16_to_f32_lo(xl, f"qcx0_{it}"),
            e.bf16_to_f32_hi(xl, c_hi16, f"qcx1_{it}"),
            e.bf16_to_f32_lo(xh, f"qcx2_{it}"),
            e.bf16_to_f32_hi(xh, c_hi16, f"qcx3_{it}"),
        ]
        ys = []
        for pi, (cc, ss_r) in enumerate([(c0_r, s0_r), (c1_r, s1_r)]):
            x0, x1 = xs[2 * pi], xs[2 * pi + 1]
            p0 = e.tmp(f"qcp0_{it}_{pi}"); p1 = e.tmp(f"qcp1_{it}_{pi}")
            p2 = e.tmp(f"qcp2_{it}_{pi}"); y0 = e.tmp(f"qcy0_{it}_{pi}"); y1 = e.tmp(f"qcy1_{it}_{pi}")
            e.insn(f"{p0} = v_mul_f32 {x0}, {cc}")
            e.insn(f"{p1} = v_mul_f32 {x1}, {ss_r}")
            e.insn(f"{y0} = v_sub_f32 {p0}, {p1}")
            e.insn(f"{p2} = v_mul_f32 {x1}, {cc}")
            e.insn(f"{y1} = v_fma_f32 {x0}, {ss_r}, {p2}")
            ys.extend([y0, y1])
        pk01 = e.pack_bf16x2_rne(ys[0], ys[1], c_7fff, c_sel_bf)
        pk23 = e.pack_bf16x2_rne(ys[2], ys[3], c_7fff, c_sel_bf)
        pk64 = e.tmp(f"qcpk_{it}")
        e.insn(f"{pk64} = concat({pk01}, {pk23}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"global_store_b64_saddr {ad}, {pk64}, {q_r_ptr}")
        e.insn(f"low.br ^qcp_dn_{it}")
        e.label(f"^qcp_dn_{it}")

    e.insn("return")
    e.emit("}")
    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%q_bf16: buffer, %inv_freq: buffer, %H: i32, %HD: i32, %start_pos: i32, %inverse: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %q_bf16, %inv_freq, %H, %HD, %start_pos, %inverse)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def _emit_sinkhorn_wave0(e: Emitter, tok_s, n_sk_s, pre_out_ptr, post_out_ptr, comb_out_ptr,
                         part_mix_ptr, part_ss_ptr, hc_scale_ptr, hc_base_ptr,
                         D_s, rms_eps_s, hc_eps_s, n_iters_s, s_pre_lds_off, tag="sk"):
    """Wave 0 computes Sinkhorn-20 (it=1..n_iters-1, exact 20 iters!) for token tok_s.
    Stores pre_out[4], post_out[4], comb_out[16], AND writes pre_out[0..3] to LDS @ s_pre_lds_off.
    Supports dynamic n_sk_s (e.g. 8, 5, or 40).
    """
    s_0 = e.s_mov(0, f"{tag}_s0"); s_1 = e.s_mov(1, f"{tag}_s1"); s_2 = e.s_mov(2, f"{tag}_s2")
    s_4 = e.s_mov(4, f"{tag}_s4"); s_24 = e.s_mov(24, f"{tag}_s24")
    ln = e.tmp(f"{tag}_ln")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")
    c_zero = e.v_mov(0, f"{tag}_z")
    c_23 = e.v_mov(23, f"{tag}_23")
    c_1f = e.v_mov(f32_u32(1.0), f"{tag}_1f")
    c_2f = e.v_mov(f32_u32(2.0), f"{tag}_2f")

    def rcp_nr1(x, rt):
        r0 = e.tmp(f"{rt}r0"); t = e.tmp(f"{rt}t"); d = e.tmp(f"{rt}d"); r1 = e.tmp(f"{rt}r1")
        e.insn(f"{r0} = v_rcp_f32 {x}")
        e.insn(f"{t} = v_mul_f32 {x}, {r0}")
        e.insn(f"{d} = v_sub_f32 {c_2f}, {t}")
        e.insn(f"{r1} = v_mul_f32 {r0}, {d}")
        return r1

    # Reduce part_ss[tok * n_sk .. +n_sk-1] in lane 0..31 -> sum scalar broadcast
    ss_base_e = e.tmp(f"{tag}_ssbe")
    ss_bl = e.tmp(f"{tag}_ssbl"); ss_bh = e.tmp(f"{tag}_ssbh")
    e.insn(f"{ss_bl} = s_mul_i32 {tok_s}, {n_sk_s}")
    e.insn(f"{ss_bh} = s_mul_hi_u32 {tok_s}, {n_sk_s}")
    ss_b0l, ss_b0h = e.s_mul_u64_u32(ss_bl, ss_bh, s_4, f"{tag}_ssb")
    pss_tptr = e.ptr_add_s_u64(part_ss_ptr, ss_b0l, ss_b0h)
    n_sk_v = e.v_mov_copy(n_sk_s, f"{tag}_nskv")

    e.insn(f"low.br ^{tag}_ssl({ln}: reg<amdgpu.vgpr>, {c_zero}: reg<amdgpu.vgpr>)")
    e.label(f"^{tag}_ssl(%sk_i: reg<amdgpu.vgpr>, %sk_ss: reg<amdgpu.vgpr>)")
    sk_lt = e.tmp(f"{tag}_sklt")
    e.insn(f"{sk_lt} = v_cmp_lt_u32 %sk_i, {n_sk_v}")
    # Divergent-safe: use s_and_saveexec_b64? Even simpler: clamp index + cndmask!
    sk_any_lo = e.tmp(f"{tag}_skal"); sk_any = e.tmp(f"{tag}_ska")
    e.insn(f"{sk_any_lo} = slice {sk_lt}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{sk_any} = s_cmp_lg_i32 {sk_any_lo}, {s_0}")
    e.insn(f"low.cond_br {sk_any}, ^{tag}_ssb, ^{tag}_ssd : reg<amdgpu.scc>")
    e.label(f"^{tag}_ssb")
    sk_sf = e.tmp(f"{tag}_sksf"); sk_b4 = e.tmp(f"{tag}_skb4"); sk_lv = e.tmp(f"{tag}_sklv"); sk_mv = e.tmp(f"{tag}_skmv")
    sk_ad = e.tmp(f"{tag}_skad"); sk_in = e.tmp(f"{tag}_skin")
    e.insn(f"{sk_sf} = v_cndmask_b32 {c_zero}, %sk_i, {sk_lt}")
    e.insn(f"{sk_b4} = v_lshlrev_b32_src0_inline {sk_sf}, 2")
    e.insn(f"{sk_lv} = global_load_b32_saddr {sk_b4}, {pss_tptr}")
    e.insn(f"{sk_mv} = v_cndmask_b32 {c_zero}, {sk_lv}, {sk_lt}")
    e.insn(f"{sk_ad} = v_add_f32 %sk_ss, {sk_mv}")
    e.insn(f"{sk_in} = v_add_u32 %sk_i, {e.v_mov(32, f'{tag}_v32')}")
    e.insn(f"low.br ^{tag}_ssl({sk_in}: reg<amdgpu.vgpr>, {sk_ad}: reg<amdgpu.vgpr>)")
    e.label(f"^{tag}_ssd")
    lx16 = e.tmp(f"{tag}_lx16"); lxa16 = e.tmp(f"{tag}_lxa16")
    e.insn(f"{lx16} = v_xor_b32 {ln}, {e.v_mov(16, f'{tag}_v16')}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lx16}, 2")
    tot_ss = _wave_reduce_sum_f32(e, "%sk_ss", lxa16)

    # rstd = rsq(tot_ss / (4*D) + rms_eps)
    d4_s = e.tmp(f"{tag}_d4s"); d4_v = e.tmp(f"{tag}_d4v"); d4_f = e.tmp(f"{tag}_d4f")
    e.insn(f"{d4_s} = s_lshl_b32 {D_s}, {s_2}")
    e.insn(f"{d4_v} = v_mov_b32_copy {d4_s}")
    e.insn(f"{d4_f} = v_cvt_f32_u32 {d4_v}")
    inv_d4 = rcp_nr1(d4_f, f"{tag}_id4")
    rms_e = e.v_mov_copy(rms_eps_s, f"{tag}_re")
    hc_e = e.v_mov_copy(hc_eps_s, f"{tag}_he")
    msq = e.tmp(f"{tag}_msq"); rstd = e.tmp(f"{tag}_rstd")
    e.insn(f"{msq} = v_fma_f32 {tot_ss}, {inv_d4}, {rms_e}")
    e.insn(f"{rstd} = v_rsq_f32 {msq}")

    # Reduce part_mix[((tok*24 + ln_cl) * n_sk) + 0..n_sk-1]
    ln_cl = e.tmp(f"{tag}_lcl"); pm_row_b = e.tmp(f"{tag}_pmrb")
    e.insn(f"{ln_cl} = v_min_u32 {ln}, {c_23}")
    pm_t0 = e.tmp(f"{tag}_pmt0"); pm_t1l = e.tmp(f"{tag}_pmtl"); pm_t1h = e.tmp(f"{tag}_pmth")
    e.insn(f"{pm_t0} = s_mul_i32 {tok_s}, {s_24}")
    e.insn(f"{pm_t1l} = s_mul_i32 {pm_t0}, {n_sk_s}")
    e.insn(f"{pm_t1h} = s_mul_hi_u32 {pm_t0}, {n_sk_s}")
    pm_bl, pm_bh = e.s_mul_u64_u32(pm_t1l, pm_t1h, s_4, f"{tag}_pmb")
    pm_tptr = e.ptr_add_s_u64(part_mix_ptr, pm_bl, pm_bh)
    n_sk_b4_s = e.tmp(f"{tag}_nskb4s"); n_sk_b4_v = e.tmp(f"{tag}_nskb4v")
    e.insn(f"{n_sk_b4_s} = s_lshl_b32 {n_sk_s}, {s_2}")
    e.insn(f"{n_sk_b4_v} = v_mov_b32_copy {n_sk_b4_s}")
    e.insn(f"{pm_row_b} = v_mul_lo_u32 {ln_cl}, {n_sk_b4_v}")

    e.insn(f"low.br ^{tag}_mml({s_0}: reg<amdgpu.sgpr>, {c_zero}: reg<amdgpu.vgpr>)")
    e.label(f"^{tag}_mml(%mk: reg<amdgpu.sgpr>, %macc: reg<amdgpu.vgpr>)")
    mk_lt = e.tmp(f"{tag}_mklt")
    e.insn(f"{mk_lt} = s_cmp_lt_u32 %mk, {n_sk_s}")
    e.insn(f"low.cond_br {mk_lt}, ^{tag}_mmb, ^{tag}_mmd : reg<amdgpu.scc>")
    e.label(f"^{tag}_mmb")
    mk_b4 = e.tmp(f"{tag}_mkb4"); mk_b4v = e.tmp(f"{tag}_mkb4v"); mk_off = e.tmp(f"{tag}_mko")
    mv = e.tmp(f"{tag}_mv"); msum = e.tmp(f"{tag}_msum"); mk_n = e.tmp(f"{tag}_mkn")
    e.insn(f"{mk_b4} = s_lshl_b32 %mk, {s_2}")
    e.insn(f"{mk_b4v} = v_mov_b32_copy {mk_b4}")
    e.insn(f"{mk_off} = v_add_u32 {pm_row_b}, {mk_b4v}")
    e.insn(f"{mv} = global_load_b32_saddr {mk_off}, {pm_tptr}")
    e.insn(f"{msum} = v_add_f32 %macc, {mv}")
    e.insn(f"{mk_n} = s_add_u32 %mk, {s_1}")
    e.insn(f"low.br ^{tag}_mml({mk_n}: reg<amdgpu.sgpr>, {msum}: reg<amdgpu.vgpr>)")
    e.label(f"^{tag}_mmd")

    # hc_scale[0..2], hc_base[ln_cl]
    sc0 = e.tmp(f"{tag}_sc0"); sc1 = e.tmp(f"{tag}_sc1"); sc2 = e.tmp(f"{tag}_sc2"); hb = e.tmp(f"{tag}_hb")
    ln_cl_b4 = e.tmp(f"{tag}_lcb4")
    e.insn(f"{ln_cl_b4} = v_lshlrev_b32_src0_inline {ln_cl}, 2")
    e.insn(f"{sc0} = global_load_b32_saddr {c_zero}, {hc_scale_ptr}")
    e.insn(f"{sc1} = global_load_b32_saddr {c_zero}, {hc_scale_ptr} {{offset = 4}}")
    e.insn(f"{sc2} = global_load_b32_saddr {c_zero}, {hc_scale_ptr} {{offset = 8}}")
    e.insn(f"{hb} = global_load_b32_saddr {ln_cl_b4}, {hc_base_ptr}")

    is_ge4 = e.tmp(f"{tag}_ge4"); is_ge8 = e.tmp(f"{tag}_ge8")
    sc_01 = e.tmp(f"{tag}_sc01"); sc_v = e.tmp(f"{tag}_scv")
    e.insn(f"{is_ge4} = v_cmp_ge_u32 {ln_cl}, {e.v_mov(4, f'{tag}_v4')}")
    e.insn(f"{is_ge8} = v_cmp_ge_u32 {ln_cl}, {e.v_mov(8, f'{tag}_v8')}")
    e.insn(f"{sc_01} = v_cndmask_b32 {sc0}, {sc1}, {is_ge4}")
    e.insn(f"{sc_v} = v_cndmask_b32 {sc_01}, {sc2}, {is_ge8}")
    m_norm = e.tmp(f"{tag}_mn"); val = e.tmp(f"{tag}_val")
    e.insn(f"{m_norm} = v_mul_f32 %macc, {rstd}")
    e.insn(f"{val} = v_fma_f32 {m_norm}, {sc_v}, {hb}")

    c_neg_l2e = e.v_mov(f32_u32(-1.4426950408889634), f"{tag}_nl2e")
    c_l2e = e.v_mov(f32_u32(1.4426950408889634), f"{tag}_l2e")
    nv = e.tmp(f"{tag}_nv"); ex = e.tmp(f"{tag}_ex"); dn = e.tmp(f"{tag}_dn")
    e.insn(f"{nv} = v_mul_f32 {val}, {c_neg_l2e}")
    e.insn(f"{ex} = v_exp_f32 {nv}")
    e.insn(f"{dn} = v_add_f32 {c_1f}, {ex}")
    sig = rcp_nr1(dn, f"{tag}_sg")
    pre_v = e.tmp(f"{tag}_pre"); post_v = e.tmp(f"{tag}_pst")
    e.insn(f"{pre_v} = v_add_f32 {sig}, {hc_e}")
    e.insn(f"{post_v} = v_mul_f32 {sig}, {c_2f}")

    # Store pre[0..3], post[0..3] AND broadcast pre[0..3] into LDS @ s_pre_lds_off
    ln_m3 = e.tmp(f"{tag}_lm3"); p_src_pre = e.tmp(f"{tag}_pspr"); p_src_pst = e.tmp(f"{tag}_psps")
    pre_03 = e.tmp(f"{tag}_pr03"); pst_03 = e.tmp(f"{tag}_ps03"); ln_b4 = e.tmp(f"{tag}_lnb4")
    e.insn(f"{ln_m3} = v_and_b32_src0_inline {ln}, 3")
    e.insn(f"{ln_b4} = v_lshlrev_b32_src0_inline {ln}, 2")
    e.insn(f"{p_src_pre} = v_lshlrev_b32_src0_inline {ln_m3}, 2")
    e.insn(f"{p_src_pst} = v_add_u32 {p_src_pre}, {e.v_mov(16, f'{tag}_v16p')}")
    e.insn(f"{pre_03} = ds_bpermute_b32 {p_src_pre}, {pre_v}")
    e.insn(f"{pst_03} = ds_bpermute_b32 {p_src_pst}, {post_v}")

    t4_lo = e.tmp(f"{tag}_t4l"); t4_hi = e.tmp(f"{tag}_t4h")
    e.insn(f"{t4_lo} = s_mul_i32 {tok_s}, {e.s_mov(16, f'{tag}_s16t')}")
    e.insn(f"{t4_hi} = s_mul_hi_u32 {tok_s}, {e.s_mov(16, f'{tag}_s16th')}")
    pre_tp = e.ptr_add_s_u64(pre_out_ptr, t4_lo, t4_hi)
    pst_tp = e.ptr_add_s_u64(post_out_ptr, t4_lo, t4_hi)

    is_lt4 = e.tmp(f"{tag}_lt4"); ex4 = e.tmp(f"{tag}_ex4"); exc4 = e.tmp(f"{tag}_exc4")
    e.insn(f"{is_lt4} = v_cmp_lt_u32 {ln}, {e.v_mov(4, f'{tag}_v4l')}")
    e.insn(f"{ex4}, {exc4} = s_and_saveexec_b64 {is_lt4}")
    e.insn(f"global_store_b32_saddr {ln_b4}, {pre_03}, {pre_tp}")
    e.insn(f"global_store_b32_saddr {ln_b4}, {pst_03}, {pst_tp}")
    lds_pre_ad = e.tmp(f"{tag}_lpa")
    e.insn(f"{lds_pre_ad} = v_add_u32 %lds_base, {ln_b4}")
    e.insn(f"ds_write_b32 {lds_pre_ad}, {pre_03} {{offset = {s_pre_lds_off}}}")
    e.insn(f"s_mov_b64_exec {ex4}")

    # Pull val[8..23] into lanes 0..15 -> 4x4 DPP Sinkhorn-20 (it=0 + loop it=1..n_iters-1)
    l16 = e.tmp(f"{tag}_l16"); l16_p8 = e.tmp(f"{tag}_l16p8"); l16_bp = e.tmp(f"{tag}_l16bp"); c0 = e.tmp(f"{tag}_c0")
    e.insn(f"{l16} = v_and_b32_src0_inline {ln}, 15")
    e.insn(f"{l16_p8} = v_add_u32 {l16}, {e.v_mov(8, f'{tag}_v8c')}")
    e.insn(f"{l16_bp} = v_lshlrev_b32_src0_inline {l16_p8}, 2")
    e.insn(f"{c0} = ds_bpermute_b32 {l16_bp}, {val}")

    def dpp_row_max(v, dt):
        t0 = e.tmp(f"{dt}0"); m0 = e.tmp(f"{dt}m0"); t1 = e.tmp(f"{dt}1"); m1 = e.tmp(f"{dt}m1")
        e.insn(f"{t0} = v_mov_b32_dpp16 {v} {{dpp_ctrl = 353}}")
        e.insn(f"{m0} = v_max_f32 {v}, {t0}")
        e.insn(f"{t1} = v_mov_b32_dpp16 {m0} {{dpp_ctrl = 354}}")
        e.insn(f"{m1} = v_max_f32 {m0}, {t1}")
        return m1

    def dpp_row_sum(v, dt):
        t0 = e.tmp(f"{dt}0"); s0 = e.tmp(f"{dt}s0"); t1 = e.tmp(f"{dt}1"); s1 = e.tmp(f"{dt}s1")
        e.insn(f"{t0} = v_mov_b32_dpp16 {v} {{dpp_ctrl = 353}}")
        e.insn(f"{s0} = v_add_f32 {v}, {t0}")
        e.insn(f"{t1} = v_mov_b32_dpp16 {s0} {{dpp_ctrl = 354}}")
        e.insn(f"{s1} = v_add_f32 {s0}, {t1}")
        return s1

    def dpp_col_sum(v, dt):
        t0 = e.tmp(f"{dt}0"); s0 = e.tmp(f"{dt}s0"); t1 = e.tmp(f"{dt}1"); s1 = e.tmp(f"{dt}s1")
        e.insn(f"{t0} = v_mov_b32_dpp16 {v} {{dpp_ctrl = 356}}")
        e.insn(f"{s0} = v_add_f32 {v}, {t0}")
        e.insn(f"{t1} = v_mov_b32_dpp16 {s0} {{dpp_ctrl = 360}}")
        e.insn(f"{s1} = v_add_f32 {s0}, {t1}")
        return s1

    rm0 = dpp_row_max(c0, f"{tag}_rm")
    cd = e.tmp(f"{tag}_cd"); cdl = e.tmp(f"{tag}_cdl"); ce = e.tmp(f"{tag}_ce")
    e.insn(f"{cd} = v_sub_f32 {c0}, {rm0}")
    e.insn(f"{cdl} = v_mul_f32 {cd}, {c_l2e}")
    e.insn(f"{ce} = v_exp_f32 {cdl}")
    rs0 = dpp_row_sum(ce, f"{tag}_rs0")
    irs0 = rcp_nr1(rs0, f"{tag}_ir0")
    cr0 = e.tmp(f"{tag}_cr0")
    e.insn(f"{cr0} = v_fma_f32 {ce}, {irs0}, {hc_e}")
    cs0 = dpp_col_sum(cr0, f"{tag}_cs0")
    cs0e = e.tmp(f"{tag}_cs0e"); cc0 = e.tmp(f"{tag}_cc0")
    e.insn(f"{cs0e} = v_add_f32 {cs0}, {hc_e}")
    ics0 = rcp_nr1(cs0e, f"{tag}_ic0")
    e.insn(f"{cc0} = v_mul_f32 {cr0}, {ics0}")

    e.insn(f"low.br ^{tag}_it({s_1}: reg<amdgpu.sgpr>, {cc0}: reg<amdgpu.vgpr>)")
    e.label(f"^{tag}_it(%it_{tag}: reg<amdgpu.sgpr>, %cv_{tag}: reg<amdgpu.vgpr>)")
    it_go = e.tmp(f"{tag}_igo")
    e.insn(f"{it_go} = s_cmp_lt_i32 %it_{tag}, {n_iters_s}")
    e.insn(f"low.cond_br {it_go}, ^{tag}_ib, ^{tag}_id : reg<amdgpu.scc>")
    e.label(f"^{tag}_ib")
    rsi = dpp_row_sum(f"%cv_{tag}", f"{tag}_rsi")
    rsie = e.tmp(f"{tag}_rsie"); cri = e.tmp(f"{tag}_cri")
    e.insn(f"{rsie} = v_add_f32 {rsi}, {hc_e}")
    irsi = rcp_nr1(rsie, f"{tag}_iri")
    e.insn(f"{cri} = v_mul_f32 %cv_{tag}, {irsi}")
    csi = dpp_col_sum(cri, f"{tag}_csi")
    csie = e.tmp(f"{tag}_csie"); cci = e.tmp(f"{tag}_cci")
    e.insn(f"{csie} = v_add_f32 {csi}, {hc_e}")
    icsi = rcp_nr1(csie, f"{tag}_ici")
    e.insn(f"{cci} = v_mul_f32 {cri}, {icsi}")
    it_n = e.tmp(f"{tag}_itn")
    e.insn(f"{it_n} = s_add_u32 %it_{tag}, {s_1}")
    e.insn(f"low.br ^{tag}_it({it_n}: reg<amdgpu.sgpr>, {cci}: reg<amdgpu.vgpr>)")

    e.label(f"^{tag}_id")
    t16_lo = e.tmp(f"{tag}_t16l"); t16_hi = e.tmp(f"{tag}_t16h")
    e.insn(f"{t16_lo} = s_mul_i32 {tok_s}, {e.s_mov(64, f'{tag}_s64t')}")
    e.insn(f"{t16_hi} = s_mul_hi_u32 {tok_s}, {e.s_mov(64, f'{tag}_s64th')}")
    cmb_tp = e.ptr_add_s_u64(comb_out_ptr, t16_lo, t16_hi)
    is_lt16 = e.tmp(f"{tag}_lt16"); ex16 = e.tmp(f"{tag}_ex16"); exc16 = e.tmp(f"{tag}_exc16")
    e.insn(f"{is_lt16} = v_cmp_lt_u32 {ln}, {e.v_mov(16, f'{tag}_v16l')}")
    e.insn(f"{ex16}, {exc16} = s_and_saveexec_b64 {is_lt16}")
    e.insn(f"global_store_b32_saddr {ln_b4}, %cv_{tag}, {cmb_tp}")
    e.insn(f"s_mov_b64_exec {ex16}")


def emit_mhc_sink_pre_rmsnorm_b_loom(e: Emitter, name: str, t1_mode: bool = False):
    """Fused Sinkhorn-20 + mhc_pre_rmsnorm over cached/MALL-hot out_h.
    Grid: (T, 1, 1), Block: (256, 1, 1) [8 waves], LDS: 10,304 B (10.06 KiB -> 4 WGs/WGP!).
    t1_mode=True uses fixed n_sk=5, part_mix[24,5], part_ss[160] (for hc_fn_120 + mhc_post_t1).
    t1_mode=False uses dynamic n_sk param (8 for t32/t64 prefill, 40 for B=4..32).
    """
    wname = f"w_{name}"
    LDS_BYTES = 10304
    OFF_H = 0        # 5120 * 2 = 10240 B (BF16)
    OFF_PRE = 10240  # 4 * 4 = 16 B (F32)
    OFF_RED = 10256  # 8 * 4 = 32 B (F32)

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %pre_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %post_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %comb_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_mix: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_ss: reg<amdgpu.sgpr x2>,")
    e.emit("    %hc_scale: reg<amdgpu.sgpr x2>,")
    e.emit("    %hc_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_h: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_x: reg<amdgpu.sgpr x2>,")
    e.emit("    %norm_w: reg<amdgpu.sgpr x2>,")
    e.emit("    %D: reg<amdgpu.sgpr>,")
    e.emit("    %rms_eps_bits: reg<amdgpu.sgpr>,")
    e.emit("    %hc_eps_bits: reg<amdgpu.sgpr>,")
    e.emit("    %n_iters: reg<amdgpu.sgpr>" + (")" if t1_mode else ","))
    if not t1_mode:
        e.emit("    %n_sk: reg<amdgpu.sgpr>) asm {")
    else:
        e.emit(" asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    s_0 = e.s_mov(0, "msps0"); s_1 = e.s_mov(1, "msps1"); s_2 = e.s_mov(2, "msps2")
    s_3 = e.s_mov(3, "msps3"); s_8 = e.s_mov(8, "msps8")
    n_sk_s = e.s_mov(5, "mspsk5") if t1_mode else "%n_sk"

    w_v = e.tmp("mspwv"); w_s = e.tmp("mspws"); ln = e.tmp("mspln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")

    is_w0 = e.tmp("mspiw0")
    e.insn(f"{is_w0} = s_cmp_eq_i32 {w_s}, {s_0}")
    e.insn(f"low.cond_br {is_w0}, ^msp_sk, ^msp_wait : reg<amdgpu.scc>")
    e.label("^msp_sk")
    if t1_mode:
        # For T=1 hc_fn_120: part_ss has 160 floats (40*4), NOT 5! Reduce 160 directly in 1 wave!
        c_zero = e.v_mov(0, "t1z"); c_23 = e.v_mov(23, "t123")
        c_1f = e.v_mov(f32_u32(1.0), "t11f"); c_2f = e.v_mov(f32_u32(2.0), "t12f")
        ln_cl = e.tmp("t1lcl"); ln_20 = e.tmp("t1l20")
        e.insn(f"{ln_cl} = v_min_u32 {ln}, {c_23}")
        e.insn(f"{ln_20} = v_mul_lo_u32 {ln_cl}, {e.v_mov(20, 't1v20')}")
        m = []
        for k in range(5):
            mv = e.tmp(f"t1m{k}"); of = f" {{offset = {k * 4}}}" if k else ""
            e.insn(f"{mv} = global_load_b32_saddr {ln_20}, %part_mix{of}")
            m.append(mv)
        ln_b16 = e.tmp("t1lb16"); ln_b4 = e.tmp("t1lb4")
        e.insn(f"{ln_b16} = v_lshlrev_b32_src0_inline {ln}, 4")
        e.insn(f"{ln_b4} = v_lshlrev_b32_src0_inline {ln}, 2")
        ss4 = e.tmp("t1ss4"); ss4t = e.tmp("t1sst")
        e.insn(f"{ss4} = global_load_b128_saddr {ln_b16}, %part_ss")
        e.insn(f"{ss4t} = global_load_b32_saddr {ln_b4}, %part_ss {{offset = 512}}")
        sc0 = e.tmp("t1sc0"); sc1 = e.tmp("t1sc1"); sc2 = e.tmp("t1sc2"); hb = e.tmp("t1hb")
        ln_cl_b4 = e.tmp("t1lcb4")
        e.insn(f"{ln_cl_b4} = v_lshlrev_b32_src0_inline {ln_cl}, 2")
        e.insn(f"{sc0} = global_load_b32_saddr {c_zero}, %hc_scale")
        e.insn(f"{sc1} = global_load_b32_saddr {c_zero}, %hc_scale {{offset = 4}}")
        e.insn(f"{sc2} = global_load_b32_saddr {c_zero}, %hc_scale {{offset = 8}}")
        e.insn(f"{hb} = global_load_b32_saddr {ln_cl_b4}, %hc_base")
        ma01 = e.tmp("t1ma01"); ma23 = e.tmp("t1ma23"); ma03 = e.tmp("t1ma03"); macc = e.tmp("t1macc")
        e.insn(f"{ma01} = v_add_f32 {m[0]}, {m[1]}")
        e.insn(f"{ma23} = v_add_f32 {m[2]}, {m[3]}")
        e.insn(f"{ma03} = v_add_f32 {ma01}, {ma23}")
        e.insn(f"{macc} = v_add_f32 {ma03}, {m[4]}")
        sv = [e.tmp(f"t1sv{j}") for j in range(4)]
        for j in range(4):
            e.insn(f"{sv[j]} = slice {ss4}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        sa01 = e.tmp("t1sa01"); sa23 = e.tmp("t1sa23"); sa03 = e.tmp("t1sa03"); sp_acc = e.tmp("t1sp")
        e.insn(f"{sa01} = v_add_f32 {sv[0]}, {sv[1]}")
        e.insn(f"{sa23} = v_add_f32 {sv[2]}, {sv[3]}")
        e.insn(f"{sa03} = v_add_f32 {sa01}, {sa23}")
        e.insn(f"{sp_acc} = v_add_f32 {sa03}, {ss4t}")
        lx16 = e.tmp("t1lx16"); lxa16 = e.tmp("t1lxa16")
        e.insn(f"{lx16} = v_xor_b32 {ln}, {e.v_mov(16, 't1v16')}")
        e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lx16}, 2")
        tot_ss = _wave_reduce_sum_f32(e, sp_acc, lxa16)

        def rcp_nr1_t1(x, rt):
            r0 = e.tmp(f"{rt}r0"); t = e.tmp(f"{rt}t"); d = e.tmp(f"{rt}d"); r1 = e.tmp(f"{rt}r1")
            e.insn(f"{r0} = v_rcp_f32 {x}")
            e.insn(f"{t} = v_mul_f32 {x}, {r0}")
            e.insn(f"{d} = v_sub_f32 {c_2f}, {t}")
            e.insn(f"{r1} = v_mul_f32 {r0}, {d}")
            return r1

        d4_s = e.tmp("t1d4s"); d4_v = e.tmp("t1d4v"); d4_f = e.tmp("t1d4f")
        e.insn(f"{d4_s} = s_lshl_b32 %D, {s_2}")
        e.insn(f"{d4_v} = v_mov_b32_copy {d4_s}")
        e.insn(f"{d4_f} = v_cvt_f32_u32 {d4_v}")
        inv_d4 = rcp_nr1_t1(d4_f, "t1id4")
        rms_e = e.v_mov_copy("%rms_eps_bits", "t1re")
        hc_e = e.v_mov_copy("%hc_eps_bits", "t1he")
        msq = e.tmp("t1msq"); rstd = e.tmp("t1rstd")
        e.insn(f"{msq} = v_fma_f32 {tot_ss}, {inv_d4}, {rms_e}")
        e.insn(f"{rstd} = v_rsq_f32 {msq}")
        is_ge4 = e.tmp("t1ge4"); is_ge8 = e.tmp("t1ge8"); sc_01 = e.tmp("t1sc01"); sc_v = e.tmp("t1scv")
        e.insn(f"{is_ge4} = v_cmp_ge_u32 {ln_cl}, {e.v_mov(4, 't1v4')}")
        e.insn(f"{is_ge8} = v_cmp_ge_u32 {ln_cl}, {e.v_mov(8, 't1v8')}")
        e.insn(f"{sc_01} = v_cndmask_b32 {sc0}, {sc1}, {is_ge4}")
        e.insn(f"{sc_v} = v_cndmask_b32 {sc_01}, {sc2}, {is_ge8}")
        m_norm = e.tmp("t1mn"); val = e.tmp("t1val")
        e.insn(f"{m_norm} = v_mul_f32 {macc}, {rstd}")
        e.insn(f"{val} = v_fma_f32 {m_norm}, {sc_v}, {hb}")
        c_neg_l2e = e.v_mov(f32_u32(-1.4426950408889634), "t1nl2e")
        c_l2e = e.v_mov(f32_u32(1.4426950408889634), "t1l2e")
        nv = e.tmp("t1nv"); ex = e.tmp("t1ex"); dn = e.tmp("t1dn")
        e.insn(f"{nv} = v_mul_f32 {val}, {c_neg_l2e}")
        e.insn(f"{ex} = v_exp_f32 {nv}")
        e.insn(f"{dn} = v_add_f32 {c_1f}, {ex}")
        sig = rcp_nr1_t1(dn, "t1sg")
        pre_v = e.tmp("t1pre"); post_v = e.tmp("t1pst")
        e.insn(f"{pre_v} = v_add_f32 {sig}, {hc_e}")
        e.insn(f"{post_v} = v_mul_f32 {sig}, {c_2f}")
        ln_m3 = e.tmp("t1lm3"); p_src_pre = e.tmp("t1pspr"); p_src_pst = e.tmp("t1psps")
        pre_03 = e.tmp("t1pr03"); pst_03 = e.tmp("t1ps03")
        e.insn(f"{ln_m3} = v_and_b32_src0_inline {ln}, 3")
        e.insn(f"{p_src_pre} = v_lshlrev_b32_src0_inline {ln_m3}, 2")
        e.insn(f"{p_src_pst} = v_add_u32 {p_src_pre}, {e.v_mov(16, 't1v16p')}")
        e.insn(f"{pre_03} = ds_bpermute_b32 {p_src_pre}, {pre_v}")
        e.insn(f"{pst_03} = ds_bpermute_b32 {p_src_pst}, {post_v}")
        is_lt4 = e.tmp("t1lt4"); ex4 = e.tmp("t1ex4"); exc4 = e.tmp("t1exc4")
        e.insn(f"{is_lt4} = v_cmp_lt_u32 {ln}, {e.v_mov(4, 't1v4l')}")
        e.insn(f"{ex4}, {exc4} = s_and_saveexec_b64 {is_lt4}")
        e.insn(f"global_store_b32_saddr {ln_b4}, {pre_03}, %pre_out")
        e.insn(f"global_store_b32_saddr {ln_b4}, {pst_03}, %post_out")
        lpa = e.tmp("t1lpa")
        e.insn(f"{lpa} = v_add_u32 %lds_base, {ln_b4}")
        e.insn(f"ds_write_b32 {lpa}, {pre_03} {{offset = {OFF_PRE}}}")
        e.insn(f"s_mov_b64_exec {ex4}")
        l16 = e.tmp("t1l16"); l16_p8 = e.tmp("t1l16p8"); l16_bp = e.tmp("t1l16bp"); c0 = e.tmp("t1c0")
        e.insn(f"{l16} = v_and_b32_src0_inline {ln}, 15")
        e.insn(f"{l16_p8} = v_add_u32 {l16}, {e.v_mov(8, 't1v8c')}")
        e.insn(f"{l16_bp} = v_lshlrev_b32_src0_inline {l16_p8}, 2")
        e.insn(f"{c0} = ds_bpermute_b32 {l16_bp}, {val}")

        def dpp_rm(v, dt):
            t0 = e.tmp(f"{dt}0"); m0 = e.tmp(f"{dt}m0"); t1 = e.tmp(f"{dt}1"); m1 = e.tmp(f"{dt}m1")
            e.insn(f"{t0} = v_mov_b32_dpp16 {v} {{dpp_ctrl = 353}}")
            e.insn(f"{m0} = v_max_f32 {v}, {t0}")
            e.insn(f"{t1} = v_mov_b32_dpp16 {m0} {{dpp_ctrl = 354}}")
            e.insn(f"{m1} = v_max_f32 {m0}, {t1}")
            return m1
        def dpp_rs(v, dt):
            t0 = e.tmp(f"{dt}0"); s0 = e.tmp(f"{dt}s0"); t1 = e.tmp(f"{dt}1"); s1 = e.tmp(f"{dt}s1")
            e.insn(f"{t0} = v_mov_b32_dpp16 {v} {{dpp_ctrl = 353}}")
            e.insn(f"{s0} = v_add_f32 {v}, {t0}")
            e.insn(f"{t1} = v_mov_b32_dpp16 {s0} {{dpp_ctrl = 354}}")
            e.insn(f"{s1} = v_add_f32 {s0}, {t1}")
            return s1
        def dpp_cs(v, dt):
            t0 = e.tmp(f"{dt}0"); s0 = e.tmp(f"{dt}s0"); t1 = e.tmp(f"{dt}1"); s1 = e.tmp(f"{dt}s1")
            e.insn(f"{t0} = v_mov_b32_dpp16 {v} {{dpp_ctrl = 356}}")
            e.insn(f"{s0} = v_add_f32 {v}, {t0}")
            e.insn(f"{t1} = v_mov_b32_dpp16 {s0} {{dpp_ctrl = 360}}")
            e.insn(f"{s1} = v_add_f32 {s0}, {t1}")
            return s1

        rm0 = dpp_rm(c0, "t1rm")
        cd = e.tmp("t1cd"); cdl = e.tmp("t1cdl"); ce = e.tmp("t1ce")
        e.insn(f"{cd} = v_sub_f32 {c0}, {rm0}")
        e.insn(f"{cdl} = v_mul_f32 {cd}, {c_l2e}")
        e.insn(f"{ce} = v_exp_f32 {cdl}")
        rs0 = dpp_rs(ce, "t1rs0"); irs0 = rcp_nr1_t1(rs0, "t1ir0")
        cr0 = e.tmp("t1cr0"); e.insn(f"{cr0} = v_fma_f32 {ce}, {irs0}, {hc_e}")
        cs0 = dpp_cs(cr0, "t1cs0"); cs0e = e.tmp("t1cs0e"); cc0 = e.tmp("t1cc0")
        e.insn(f"{cs0e} = v_add_f32 {cs0}, {hc_e}")
        ics0 = rcp_nr1_t1(cs0e, "t1ic0")
        e.insn(f"{cc0} = v_mul_f32 {cr0}, {ics0}")
        e.insn(f"low.br ^t1_it({s_1}: reg<amdgpu.sgpr>, {cc0}: reg<amdgpu.vgpr>)")
        e.label("^t1_it(%t1it: reg<amdgpu.sgpr>, %t1cv: reg<amdgpu.vgpr>)")
        it_go = e.tmp("t1igo"); e.insn(f"{it_go} = s_cmp_lt_i32 %t1it, %n_iters")
        e.insn(f"low.cond_br {it_go}, ^t1_ib, ^t1_id : reg<amdgpu.scc>")
        e.label("^t1_ib")
        rsi = dpp_rs("%t1cv", "t1rsi"); rsie = e.tmp("t1rsie"); cri = e.tmp("t1cri")
        e.insn(f"{rsie} = v_add_f32 {rsi}, {hc_e}")
        irsi = rcp_nr1_t1(rsie, "t1iri")
        e.insn(f"{cri} = v_mul_f32 %t1cv, {irsi}")
        csi = dpp_cs(cri, "t1csi"); csie = e.tmp("t1csie"); cci = e.tmp("t1cci")
        e.insn(f"{csie} = v_add_f32 {csi}, {hc_e}")
        icsi = rcp_nr1_t1(csie, "t1ici")
        e.insn(f"{cci} = v_mul_f32 {cri}, {icsi}")
        it_n = e.tmp("t1itn"); e.insn(f"{it_n} = s_add_u32 %t1it, {s_1}")
        e.insn(f"low.br ^t1_it({it_n}: reg<amdgpu.sgpr>, {cci}: reg<amdgpu.vgpr>)")
        e.label("^t1_id")
        is_lt16 = e.tmp("t1lt16"); ex16 = e.tmp("t1ex16"); exc16 = e.tmp("t1exc16")
        e.insn(f"{is_lt16} = v_cmp_lt_u32 {ln}, {e.v_mov(16, 't1v16l')}")
        e.insn(f"{ex16}, {exc16} = s_and_saveexec_b64 {is_lt16}")
        e.insn(f"global_store_b32_saddr {ln_b4}, %t1cv, %comb_out")
        e.insn(f"s_mov_b64_exec {ex16}")
    else:
        _emit_sinkhorn_wave0(e, "%bx", n_sk_s, "%pre_out", "%post_out", "%comb_out",
                             "%part_mix", "%part_ss", "%hc_scale", "%hc_base",
                             "%D", "%rms_eps_bits", "%hc_eps_bits", "%n_iters", OFF_PRE, "msps")
    e.insn("low.br ^msp_wait")
    e.label("^msp_wait")
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # All 8 waves run pre_rmsnorm reading MALL-hot out_h[bx, 4, D]
    pm = []
    for k in range(4):
        pk = e.tmp(f"msppm{k}")
        e.insn(f"{pk} = ds_read_b32 %lds_base {{offset = {OFF_PRE + k * 4}}}")
        pm.append(pk)

    d_b2 = e.tmp("mspdb2"); d4_b2 = e.tmp("mspd4b2")
    e.insn(f"{d_b2} = s_lshl_b32 %D, {s_1}")
    e.insn(f"{d4_b2} = s_lshl_b32 %D, {s_3}")
    h_lo = e.tmp("msphlo"); h_hi = e.tmp("msphhi")
    e.insn(f"{h_lo} = s_mul_i32 %bx, {d4_b2}")
    e.insn(f"{h_hi} = s_mul_hi_u32 %bx, {d4_b2}")
    h_tok = e.ptr_add_s_u64("%out_h", h_lo, h_hi)
    h1_p = e.ptr_add_s_u64(h_tok, d_b2)
    h2_p = e.ptr_add_s_u64(h1_p, d_b2)
    h3_p = e.ptr_add_s_u64(h2_p, d_b2)
    x_lo = e.tmp("mspxlo"); x_hi = e.tmp("mspxhi")
    e.insn(f"{x_lo} = s_mul_i32 %bx, {d_b2}")
    e.insn(f"{x_hi} = s_mul_hi_u32 %bx, {d_b2}")
    x_tok = e.ptr_add_s_u64("%out_x", x_lo, x_hi)

    n4 = e.tmp("mspn4"); n4_v = e.tmp("mspn4v")
    e.insn(f"{n4} = s_lshr_b32 %D, {e.s_mov(2, 'msps2n')}")
    e.insn(f"{n4_v} = v_mov_b32_copy {n4}")
    c_zero_v = e.v_mov(0, "mspzv"); c_hi16 = e.v_mov(0xFFFF0000, "msphi16")
    c_7fff = e.v_mov(0x7FFF, "msp7fff"); c_sel_bf = e.v_mov(0x07060302, "mspsel")
    c_256 = e.v_mov(256, "msp256")
    tid_c = e.tmp("msptidc")
    e.insn(f"{tid_c} = v_mov_b32_copy %tid")
    e.insn(f"low.br ^msp_p1({tid_c}: reg<amdgpu.vgpr>, {c_zero_v}: reg<amdgpu.vgpr>)")
    e.label("^msp_p1(%p1i: reg<amdgpu.vgpr>, %p1ss: reg<amdgpu.vgpr>)")
    p1ok = e.tmp("mspp1ok"); p1al = e.tmp("mspp1al"); p1any = e.tmp("mspp1a")
    e.insn(f"{p1ok} = v_cmp_lt_u32 %p1i, {n4_v}")
    e.insn(f"{p1al} = slice {p1ok}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{p1any} = s_cmp_lg_i32 {p1al}, {s_0}")
    e.insn(f"low.cond_br {p1any}, ^msp_p1b, ^msp_p1d : reg<amdgpu.scc>")
    e.label("^msp_p1b")
    ex1, exc1 = e.tmp("mspex1"), e.tmp("mspexc1")
    e.insn(f"{ex1}, {exc1} = s_and_saveexec_b64 {p1ok}")
    bo8 = e.tmp("mspbo8")
    e.insn(f"{bo8} = v_lshlrev_b32_src0_inline %p1i, 3")
    qs = []
    for s, ptr in enumerate([h_tok, h1_p, h2_p, h3_p]):
        q = e.tmp(f"mspq{s}")
        e.insn(f"{q} = global_load_b64_saddr {bo8}, {ptr}")
        ql = e.tmp(f"mspql{s}"); qh = e.tmp(f"mspqh{s}")
        e.insn(f"{ql} = slice {q}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{qh} = slice {q}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        qs.append((
            e.bf16_to_f32_lo(ql, f"mspqf0_{s}"),
            e.bf16_to_f32_hi(ql, c_hi16, f"mspqf1_{s}"),
            e.bf16_to_f32_lo(qh, f"mspqf2_{s}"),
            e.bf16_to_f32_hi(qh, c_hi16, f"mspqf3_{s}"),
        ))
    pks = []; ss_a = "%p1ss"
    for k in range(4):
        v = e.tmp(f"mspv0_{k}")
        e.insn(f"{v} = v_mul_f32 {pm[0]}, {qs[0][k]}")
        for s in range(1, 4):
            vn = e.tmp(f"mspv{s}_{k}")
            e.insn(f"{vn} = v_fma_f32 {pm[s]}, {qs[s][k]}, {v}")
            v = vn
        rn = e.f32_to_bf16_rne_u32(v, c_7fff)
        vb = e.tmp(f"mspvb_{k}"); ssn = e.tmp(f"mspssn_{k}")
        e.insn(f"{vb} = v_and_b32 {rn}, {c_hi16}")
        e.insn(f"{ssn} = v_fma_f32 {vb}, {vb}, {ss_a}")
        ss_a = ssn
        pks.append(rn)
    pk01 = e.tmp("msppk01"); pk23 = e.tmp("msppk23"); pk64 = e.tmp("msppk64")
    e.insn(f"{pk01} = v_perm_b32 {pks[1]}, {pks[0]}, {c_sel_bf}")
    e.insn(f"{pk23} = v_perm_b32 {pks[3]}, {pks[2]}, {c_sel_bf}")
    e.insn(f"{pk64} = concat({pk01}, {pk23}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
    sad = e.tmp("mspsad")
    e.insn(f"{sad} = v_add_u32 %lds_base, {bo8}")
    e.insn(f"ds_write_b64 {sad}, {pk64} {{offset = {OFF_H}}}")
    ss_out = e.tmp("mspssout")
    e.insn(f"{ss_out} = v_cndmask_b32 %p1ss, {ss_a}, {p1ok}")
    e.insn(f"s_mov_b64_exec {ex1}")
    p1n = e.tmp("mspp1n")
    e.insn(f"{p1n} = v_add_u32 %p1i, {c_256}")
    e.insn(f"low.br ^msp_p1({p1n}: reg<amdgpu.vgpr>, {ss_out}: reg<amdgpu.vgpr>)")

    e.label("^msp_p1d")
    lx16 = e.tmp("msplx16"); lxa16 = e.tmp("msplxa16")
    e.insn(f"{lx16} = v_xor_b32 {ln}, {e.v_mov(16, 'mspv16')}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lx16}, 2")
    wss = _wave_reduce_sum_f32(e, "%p1ss", lxa16)
    wb4_s = e.tmp("mspwb4s"); wb4_v = e.tmp("mspwb4v"); lrw = e.tmp("msplrw")
    e.insn(f"{wb4_s} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{wb4_v} = v_mov_b32_copy {wb4_s}")
    e.insn(f"{lrw} = v_add_u32 %lds_base, {wb4_v}")
    e.insn(f"ds_write_b32 {lrw}, {wss} {{offset = {OFF_RED}}}")
    e.insn("s_barrier")
    tot = e.tmp("msptot0")
    e.insn(f"{tot} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
    for wi in range(1, 8):
        tv = e.tmp(f"msptv{wi}"); tn = e.tmp(f"msptn{wi}")
        e.insn(f"{tv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
        e.insn(f"{tn} = v_add_f32 {tot}, {tv}")
        tot = tn
    d_v = e.v_mov_copy("%D", "mspDv"); d_f = e.tmp("mspDf"); inv_d = e.tmp("mspid")
    e.insn(f"{d_f} = v_cvt_f32_u32 {d_v}")
    e.insn(f"{inv_d} = v_rcp_f32 {d_f}")
    msq = e.tmp("mspmsq"); rstd = e.tmp("msprstd")
    e.insn(f"{msq} = v_fma_f32 {tot}, {inv_d}, {e.v_mov_copy('%rms_eps_bits', 'mspreps')}")
    e.insn(f"{rstd} = v_rsq_f32 {msq}")

    e.insn(f"low.br ^msp_p2({tid_c}: reg<amdgpu.vgpr>)")
    e.label("^msp_p2(%p2i: reg<amdgpu.vgpr>)")
    p2ok = e.tmp("mspp2ok"); p2al = e.tmp("mspp2al"); p2any = e.tmp("mspp2a")
    e.insn(f"{p2ok} = v_cmp_lt_u32 %p2i, {n4_v}")
    e.insn(f"{p2al} = slice {p2ok}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{p2any} = s_cmp_lg_i32 {p2al}, {s_0}")
    e.insn(f"low.cond_br {p2any}, ^msp_p2b, ^msp_p2d : reg<amdgpu.scc>")
    e.label("^msp_p2b")
    ex2, exc2 = e.tmp("mspex2"), e.tmp("mspexc2")
    e.insn(f"{ex2}, {exc2} = s_and_saveexec_b64 {p2ok}")
    bo8_2 = e.tmp("mspbo82"); rad = e.tmp("msprad")
    e.insn(f"{bo8_2} = v_lshlrev_b32_src0_inline %p2i, 3")
    e.insn(f"{rad} = v_add_u32 %lds_base, {bo8_2}")
    sq = e.tmp("mspsq"); wq = e.tmp("mspwq")
    e.insn(f"{sq} = ds_read_b64 {rad} {{offset = {OFF_H}}}")
    e.insn(f"{wq} = global_load_b64_saddr {bo8_2}, %norm_w")
    sl = e.tmp("mspsl"); sh = e.tmp("mspsh"); wl = e.tmp("mspwl"); wh = e.tmp("mspwh")
    e.insn(f"{sl} = slice {sq}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{sh} = slice {sq}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{wl} = slice {wq}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{wh} = slice {wq}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    sfs = [e.bf16_to_f32_lo(sl, "msps0"), e.bf16_to_f32_hi(sl, c_hi16, "msps1"),
           e.bf16_to_f32_lo(sh, "msps2"), e.bf16_to_f32_hi(sh, c_hi16, "msps3")]
    wfs = [e.bf16_to_f32_lo(wl, "mspw0"), e.bf16_to_f32_hi(wl, c_hi16, "mspw1"),
           e.bf16_to_f32_lo(wh, "mspw2"), e.bf16_to_f32_hi(wh, c_hi16, "mspw3")]
    ofs = []
    for k in range(4):
        t0 = e.tmp(f"mspt0_{k}"); o = e.tmp(f"mspo_{k}")
        e.insn(f"{t0} = v_mul_f32 {sfs[k]}, {rstd}")
        e.insn(f"{o} = v_mul_f32 {t0}, {wfs[k]}")
        ofs.append(o)
    op01 = e.pack_bf16x2_rne(ofs[0], ofs[1], c_7fff, c_sel_bf)
    op23 = e.pack_bf16x2_rne(ofs[2], ofs[3], c_7fff, c_sel_bf)
    op64 = e.tmp("mspop64")
    e.insn(f"{op64} = concat({op01}, {op23}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
    e.insn(f"global_store_b64_saddr {bo8_2}, {op64}, {x_tok}")
    e.insn(f"s_mov_b64_exec {ex2}")
    p2n = e.tmp("mspp2n")
    e.insn(f"{p2n} = v_add_u32 %p2i, {c_256}")
    e.insn(f"low.br ^msp_p2({p2n}: reg<amdgpu.vgpr>)")
    e.label("^msp_p2d")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w256, %one, %one) : index")
    if t1_mode:
        e.emit("} launch(%pre_out: buffer, %post_out: buffer, %comb_out: buffer, %part_mix: buffer, %part_ss: buffer, %hc_scale: buffer, %hc_base: buffer, %out_h: buffer, %out_x: buffer, %norm_w: buffer, %D: i32, %rms_eps_bits: i32, %hc_eps_bits: i32, %n_iters: i32) {")
    else:
        e.emit("} launch(%pre_out: buffer, %post_out: buffer, %comb_out: buffer, %part_mix: buffer, %part_ss: buffer, %hc_scale: buffer, %hc_base: buffer, %out_h: buffer, %out_x: buffer, %norm_w: buffer, %D: i32, %rms_eps_bits: i32, %hc_eps_bits: i32, %n_iters: i32, %n_sk: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    if t1_mode:
        e.emit(f"  low.invoke @{wname}(%tv, %bx32, %pre_out, %post_out, %comb_out, %part_mix, %part_ss, %hc_scale, %hc_base, %out_h, %out_x, %norm_w, %D, %rms_eps_bits, %hc_eps_bits, %n_iters)")
        e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32)")
    else:
        e.emit(f"  low.invoke @{wname}(%tv, %bx32, %pre_out, %post_out, %comb_out, %part_mix, %part_ss, %hc_scale, %hc_base, %out_h, %out_x, %norm_w, %D, %rms_eps_bits, %hc_eps_bits, %n_iters, %n_sk)")
        e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_mhc_sink_pre_rmsnorm_msu_i8_loom(e: Emitter, k_su: int):
    """Fused Prefill Mega-Kernel: Sinkhorn-20 + pre_rmsnorm + optional b_x_ BF16 + K_SU x RHT-128 INT8!
    Reads MALL-hot out_h[T, 4, D] ONCE -> eliminates k_mhc_sinkhorn_finish + k_mhc_pre_rmsnorm + rht128_multi_su_{2,3}_i8!
    Grid: (tc, 1, 1), Block: (256, 1, 1) [8 waves], LDS: 30,848 B (30.13 KiB -> 2 WGs/CU!).
    Fixed D=5120 (n_blks=40, 5 blocks/wave), n_sk=8 (from t32/t64!).
    """
    name = f"dsv41_mhc_sink_pre_rmsnorm_msu{k_su}_i8_loom"
    wname = f"w_{name}"
    LDS_BYTES = 30848
    OFF_H = 0          # 5120 * 2 = 10,240 B (BF16 pre-mixed)
    OFF_FWHT = 10240   # 40 * 128 * 4 = 20,480 B (F32 RHT output)
    OFF_PRE = 30720    # 4 * 4 = 16 B (F32 pre_mix)
    OFF_RED = 30736    # 8 * 4 = 32 B (F32 wave reductions)

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %pre_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %post_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %comb_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_mix: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_ss: reg<amdgpu.sgpr x2>,")
    e.emit("    %hc_scale: reg<amdgpu.sgpr x2>,")
    e.emit("    %hc_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_h: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_x: reg<amdgpu.sgpr x2>,")
    e.emit("    %norm_w: reg<amdgpu.sgpr x2>,")
    for k in range(k_su):
        e.emit(f"    %su_{k}: reg<amdgpu.sgpr x2>,")
        e.emit(f"    %oi8_{k}: reg<amdgpu.sgpr x2>,")
        e.emit(f"    %asc_{k}: reg<amdgpu.sgpr x2>,")
        e.emit(f"    %abi_{k}: reg<amdgpu.sgpr x2>,")
    e.emit("    %emit_x: reg<amdgpu.sgpr>,")
    e.emit("    %rms_eps_bits: reg<amdgpu.sgpr>,")
    e.emit("    %hc_eps_bits: reg<amdgpu.sgpr>,")
    e.emit("    %n_iters: reg<amdgpu.sgpr>,")
    e.emit("    %n_sk: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    s_0 = e.s_mov(0, f"m{k_su}s0"); s_1 = e.s_mov(1, f"m{k_su}s1"); s_2 = e.s_mov(2, f"m{k_su}s2")
    s_4 = e.s_mov(4, f"m{k_su}s4"); s_7 = e.s_mov(7, f"m{k_su}s7"); s_8 = e.s_mov(8, f"m{k_su}s8")
    s_9 = e.s_mov(9, f"m{k_su}s9"); s_5120 = e.s_mov(5120, f"m{k_su}s5120")
    s_10240 = e.s_mov(10240, f"m{k_su}s10k"); s_40960 = e.s_mov(40960, f"m{k_su}s40k")

    w_v = e.tmp(f"m{k_su}wv"); w_s = e.tmp(f"m{k_su}ws"); ln = e.tmp(f"m{k_su}ln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")

    is_w0 = e.tmp(f"m{k_su}iw0")
    e.insn(f"{is_w0} = s_cmp_eq_i32 {w_s}, {s_0}")
    e.insn(f"low.cond_br {is_w0}, ^m{k_su}_sk, ^m{k_su}_wait : reg<amdgpu.scc>")
    e.label(f"^m{k_su}_sk")
    _emit_sinkhorn_wave0(e, "%bx", "%n_sk", "%pre_out", "%post_out", "%comb_out",
                         "%part_mix", "%part_ss", "%hc_scale", "%hc_base",
                         s_5120, "%rms_eps_bits", "%hc_eps_bits", "%n_iters", OFF_PRE, f"m{k_su}sk")
    e.insn(f"low.br ^m{k_su}_wait")
    e.label(f"^m{k_su}_wait")
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # Pre-mix 4 streams of out_h[bx, 4, 5120] -> s_h[5120] BF16 + sum-of-squares (5 iters/wave, exact!)
    pm = [e.tmp(f"m{k_su}pm{k}") for k in range(4)]
    for k in range(4):
        e.insn(f"{pm[k]} = ds_read_b32 %lds_base {{offset = {OFF_PRE + k * 4}}}")
    h_lo = e.tmp(f"m{k_su}hlo"); h_hi = e.tmp(f"m{k_su}hhi")
    e.insn(f"{h_lo} = s_mul_i32 %bx, {s_40960}")
    e.insn(f"{h_hi} = s_mul_hi_u32 %bx, {s_40960}")
    h_tok = e.ptr_add_s_u64("%out_h", h_lo, h_hi)
    h1_p = e.ptr_add_s_u64(h_tok, s_10240)
    h2_p = e.ptr_add_s_u64(h1_p, s_10240)
    h3_p = e.ptr_add_s_u64(h2_p, s_10240)

    c_zero = e.v_mov(0, f"m{k_su}zv"); c_hi16 = e.v_mov(0xFFFF0000, f"m{k_su}hi16")
    c_7fff = e.v_mov(0x7FFF, f"m{k_su}7fff"); c_sel_bf = e.v_mov(0x07060302, f"m{k_su}selbf")
    lx8 = e.tmp(f"m{k_su}lx8"); lx16 = e.tmp(f"m{k_su}lx16"); lx4 = e.tmp(f"m{k_su}lx4")
    e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {ln}, 3")
    e.insn(f"{lx16} = v_lshlrev_b32_src0_inline {ln}, 4")
    e.insn(f"{lx4} = v_lshlrev_b32_src0_inline {ln}, 2")
    lxor16 = e.tmp(f"m{k_su}x16"); lxa16 = e.tmp(f"m{k_su}xa16")
    e.insn(f"{lxor16} = v_xor_b32 {ln}, {e.v_mov(16, f'm{k_su}v16')}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lxor16}, 2")

    ss_acc = c_zero
    for it in range(5):
        b_s = e.tmp(f"m{k_su}b1_{it}")
        e.insn(f"{b_s} = s_add_u32 {w_s}, {e.s_mov(it * 8, f'm{k_su}i8_{it}')}")
        bo_s = e.tmp(f"m{k_su}bo1_{it}")
        e.insn(f"{bo_s} = s_lshl_b32 {b_s}, {s_8}")  # 128 * 2 = 256 B/block
        bo_v = e.tmp(f"m{k_su}bov1_{it}"); go = e.tmp(f"m{k_su}go1_{it}"); sad = e.tmp(f"m{k_su}sad1_{it}")
        e.insn(f"{bo_v} = v_mov_b32_copy {bo_s}")
        e.insn(f"{go} = v_add_u32 {bo_v}, {lx8}")
        e.insn(f"{sad} = v_add_u32 %lds_base, {go}")
        qs = []
        for s, ptr in enumerate([h_tok, h1_p, h2_p, h3_p]):
            q = e.tmp(f"m{k_su}q_{it}_{s}")
            e.insn(f"{q} = global_load_b64_saddr {go}, {ptr}")
            ql = e.tmp(f"m{k_su}ql_{it}_{s}"); qh = e.tmp(f"m{k_su}qh_{it}_{s}")
            e.insn(f"{ql} = slice {q}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
            e.insn(f"{qh} = slice {q}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
            qs.append((
                e.bf16_to_f32_lo(ql, f"m{k_su}f0_{it}_{s}"),
                e.bf16_to_f32_hi(ql, c_hi16, f"m{k_su}f1_{it}_{s}"),
                e.bf16_to_f32_lo(qh, f"m{k_su}f2_{it}_{s}"),
                e.bf16_to_f32_hi(qh, c_hi16, f"m{k_su}f3_{it}_{s}"),
            ))
        pks = []
        for j in range(4):
            v = e.tmp(f"m{k_su}v0_{it}_{j}")
            e.insn(f"{v} = v_mul_f32 {pm[0]}, {qs[0][j]}")
            for s in range(1, 4):
                vn = e.tmp(f"m{k_su}v{s}_{it}_{j}")
                e.insn(f"{vn} = v_fma_f32 {pm[s]}, {qs[s][j]}, {v}")
                v = vn
            rn = e.f32_to_bf16_rne_u32(v, c_7fff)
            vb = e.tmp(f"m{k_su}vb_{it}_{j}"); ssn = e.tmp(f"m{k_su}ssn_{it}_{j}")
            e.insn(f"{vb} = v_and_b32 {rn}, {c_hi16}")
            e.insn(f"{ssn} = v_fma_f32 {vb}, {vb}, {ss_acc}")
            ss_acc = ssn
            pks.append(rn)
        pk01 = e.tmp(f"m{k_su}p01_{it}"); pk23 = e.tmp(f"m{k_su}p23_{it}"); pk64 = e.tmp(f"m{k_su}p64_{it}")
        e.insn(f"{pk01} = v_perm_b32 {pks[1]}, {pks[0]}, {c_sel_bf}")
        e.insn(f"{pk23} = v_perm_b32 {pks[3]}, {pks[2]}, {c_sel_bf}")
        e.insn(f"{pk64} = concat({pk01}, {pk23}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"ds_write_b64 {sad}, {pk64} {{offset = {OFF_H}}}")

    wss = _wave_reduce_sum_f32(e, ss_acc, lxa16)
    wb4_s = e.tmp(f"m{k_su}wb4s"); wb4_v = e.tmp(f"m{k_su}wb4v"); lrw = e.tmp(f"m{k_su}lrw")
    e.insn(f"{wb4_s} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{wb4_v} = v_mov_b32_copy {wb4_s}")
    e.insn(f"{lrw} = v_add_u32 %lds_base, {wb4_v}")
    e.insn(f"ds_write_b32 {lrw}, {wss} {{offset = {OFF_RED}}}")
    e.insn("s_barrier")
    tot = e.tmp(f"m{k_su}tot0")
    e.insn(f"{tot} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
    for wi in range(1, 8):
        tv = e.tmp(f"m{k_su}tv{wi}"); tn = e.tmp(f"m{k_su}tn{wi}")
        e.insn(f"{tv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
        e.insn(f"{tn} = v_add_f32 {tot}, {tv}")
        tot = tn
    inv_d = e.v_mov(f32_u32(1.0 / 5120.0), f"m{k_su}id")
    msq = e.tmp(f"m{k_su}msq"); rstd = e.tmp(f"m{k_su}rstd")
    e.insn(f"{msq} = v_fma_f32 {tot}, {inv_d}, {e.v_mov_copy('%rms_eps_bits', f'm{k_su}reps')}")
    e.insn(f"{rstd} = v_rsq_f32 {msq}")

    # Pass 2: Normalize s_h * rstd * norm_w -> round to BF16 -> overwrite s_h (and opt store b_x_)!
    x_lo = e.tmp(f"m{k_su}xlo"); x_hi = e.tmp(f"m{k_su}xhi")
    e.insn(f"{x_lo} = s_mul_i32 %bx, {s_10240}")
    e.insn(f"{x_hi} = s_mul_hi_u32 %bx, {s_10240}")
    x_tok = e.ptr_add_s_u64("%out_x", x_lo, x_hi)
    do_x = e.tmp(f"m{k_su}dox")
    e.insn(f"{do_x} = s_cmp_lg_i32 %emit_x, {s_0}")

    for it in range(5):
        b_s = e.tmp(f"m{k_su}b2_{it}")
        e.insn(f"{b_s} = s_add_u32 {w_s}, {e.s_mov(it * 8, f'm{k_su}i8b_{it}')}")
        bo_s = e.tmp(f"m{k_su}bo2_{it}")
        e.insn(f"{bo_s} = s_lshl_b32 {b_s}, {s_8}")
        bo_v = e.tmp(f"m{k_su}bov2_{it}"); go = e.tmp(f"m{k_su}go2_{it}"); sad = e.tmp(f"m{k_su}sad2_{it}")
        e.insn(f"{bo_v} = v_mov_b32_copy {bo_s}")
        e.insn(f"{go} = v_add_u32 {bo_v}, {lx8}")
        e.insn(f"{sad} = v_add_u32 %lds_base, {go}")
        sq = e.tmp(f"m{k_su}sq_{it}"); wq = e.tmp(f"m{k_su}wq_{it}")
        e.insn(f"{sq} = ds_read_b64 {sad} {{offset = {OFF_H}}}")
        e.insn(f"{wq} = global_load_b64_saddr {go}, %norm_w")
        sl = e.tmp(f"m{k_su}sl_{it}"); sh = e.tmp(f"m{k_su}sh_{it}")
        wl = e.tmp(f"m{k_su}wl_{it}"); wh = e.tmp(f"m{k_su}wh_{it}")
        e.insn(f"{sl} = slice {sq}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{sh} = slice {sq}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{wl} = slice {wq}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{wh} = slice {wq}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        sfs = [e.bf16_to_f32_lo(sl, f"m{k_su}s0_{it}"), e.bf16_to_f32_hi(sl, c_hi16, f"m{k_su}s1_{it}"),
               e.bf16_to_f32_lo(sh, f"m{k_su}s2_{it}"), e.bf16_to_f32_hi(sh, c_hi16, f"m{k_su}s3_{it}")]
        wfs = [e.bf16_to_f32_lo(wl, f"m{k_su}w0_{it}"), e.bf16_to_f32_hi(wl, c_hi16, f"m{k_su}w1_{it}"),
               e.bf16_to_f32_lo(wh, f"m{k_su}w2_{it}"), e.bf16_to_f32_hi(wh, c_hi16, f"m{k_su}w3_{it}")]
        ofs = []
        for j in range(4):
            t0 = e.tmp(f"m{k_su}t0_{it}_{j}"); o = e.tmp(f"m{k_su}o_{it}_{j}")
            e.insn(f"{t0} = v_mul_f32 {sfs[j]}, {rstd}")
            e.insn(f"{o} = v_mul_f32 {t0}, {wfs[j]}")
            ofs.append(o)
        op01 = e.pack_bf16x2_rne(ofs[0], ofs[1], c_7fff, c_sel_bf)
        op23 = e.pack_bf16x2_rne(ofs[2], ofs[3], c_7fff, c_sel_bf)
        op64 = e.tmp(f"m{k_su}op64_{it}")
        e.insn(f"{op64} = concat({op01}, {op23}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"ds_write_b64 {sad}, {op64} {{offset = {OFF_H}}}")
        e.insn(f"low.cond_br {do_x}, ^m{k_su}_wx_{it}, ^m{k_su}_nx_{it} : reg<amdgpu.scc>")
        e.label(f"^m{k_su}_wx_{it}")
        e.insn(f"global_store_b64_saddr {go}, {op64}, {x_tok}")
        e.insn(f"low.br ^m{k_su}_nx_{it}")
        e.label(f"^m{k_su}_nx_{it}")

    e.insn("s_barrier")

    # Pass 3: For each su slot k=0..k_su-1 -> apply_sign_4 + FWHT-128 + global amax + INT8 quant + ascale/abias!
    c_abs = e.v_mov(_U32_C_ABS, f"m{k_su}abs")
    c_eps = e.v_mov(_U32_C_EPS_RAW, f"m{k_su}eps")
    c_127 = e.v_mov(_U32_C_127, f"m{k_su}127")
    c_m127 = e.v_mov(_U32_C_M127, f"m{k_su}m127")
    c_4_127 = e.v_mov(_U32_C_4_127_INV128, f"m{k_su}4127")
    c_m127_625 = e.v_mov(_U32_C_M127_625, f"m{k_su}m1276")
    sel_04 = e.v_mov(_IU8_SEL_04, f"m{k_su}s04")
    sel_5410 = e.v_mov(_IU8_SEL_5410, f"m{k_su}s5410")
    t_5k_lo = e.tmp(f"m{k_su}5kl"); t_5k_hi = e.tmp(f"m{k_su}5kh")
    e.insn(f"{t_5k_lo} = s_mul_i32 %bx, {s_5120}")
    e.insn(f"{t_5k_hi} = s_mul_hi_u32 %bx, {s_5120}")
    mb4_s = e.tmp(f"m{k_su}mb4s"); mb4_v = e.tmp(f"m{k_su}mb4v")
    e.insn(f"{mb4_s} = s_lshl_b32 %bx, {s_2}")
    e.insn(f"{mb4_v} = v_mov_b32_copy {mb4_s}")

    for k in range(k_su):
        if k > 0:
            e.insn("s_barrier")
        e.insn("low.schedule.phase")
        oi8_tok = e.ptr_add_s_u64(f"%oi8_{k}", t_5k_lo, t_5k_hi)
        am = c_zero
        for it in range(5):
            b_s = e.tmp(f"m{k_su}bf_{k}_{it}")
            e.insn(f"{b_s} = s_add_u32 {w_s}, {e.s_mov(it * 8, f'm{k_su}if_{k}_{it}')}")
            bo_s = e.tmp(f"m{k_su}bof_{k}_{it}"); bo_v = e.tmp(f"m{k_su}bovf_{k}_{it}")
            e.insn(f"{bo_s} = s_lshl_b32 {b_s}, {s_8}")
            e.insn(f"{bo_v} = v_mov_b32_copy {bo_s}")
            go = e.tmp(f"m{k_su}gof_{k}_{it}"); sad = e.tmp(f"m{k_su}sadf_{k}_{it}")
            e.insn(f"{go} = v_add_u32 {bo_v}, {lx8}")
            e.insn(f"{sad} = v_add_u32 %lds_base, {go}")
            sq = e.tmp(f"m{k_su}sqf_{k}_{it}")
            e.insn(f"{sq} = ds_read_b64 {sad} {{offset = {OFF_H}}}")
            sl = e.tmp(f"m{k_su}slf_{k}_{it}"); sh = e.tmp(f"m{k_su}shf_{k}_{it}")
            e.insn(f"{sl} = slice {sq}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
            e.insn(f"{sh} = slice {sq}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
            nfs = [e.bf16_to_f32_lo(sl, f"m{k_su}nf0_{k}_{it}"), e.bf16_to_f32_hi(sl, c_hi16, f"m{k_su}nf1_{k}_{it}"),
                   e.bf16_to_f32_lo(sh, f"m{k_su}nf2_{k}_{it}"), e.bf16_to_f32_hi(sh, c_hi16, f"m{k_su}nf3_{k}_{it}")]
            su_off_s = e.tmp(f"m{k_su}suos_{k}_{it}"); su_off_v = e.tmp(f"m{k_su}suov_{k}_{it}")
            e.insn(f"{su_off_s} = s_lshl_b32 {b_s}, {s_4}")
            e.insn(f"{su_off_v} = v_mov_b32_copy {su_off_s}")
            sg_f = _apply_sign_4(e, nfs, f"%su_{k}", su_off_v, ln)
            hf = _fwht128_wave4(e, sg_f, ln)
            lb9 = e.tmp(f"m{k_su}lb9_{k}_{it}"); lbv = e.tmp(f"m{k_su}lbv_{k}_{it}")
            lad0 = e.tmp(f"m{k_su}lad0_{k}_{it}"); lad = e.tmp(f"m{k_su}lad_{k}_{it}")
            e.insn(f"{lb9} = s_lshl_b32 {b_s}, {s_9}")
            e.insn(f"{lbv} = v_mov_b32_copy {lb9}")
            e.insn(f"{lad0} = v_add_u32 %lds_base, {lbv}")
            e.insn(f"{lad} = v_add_u32 {lad0}, {lx16}")
            h4 = e.tmp(f"m{k_su}h4_{k}_{it}")
            e.insn(f"{h4} = concat({hf[0]}, {hf[1]}, {hf[2]}, {hf[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            e.insn(f"ds_write_b128 {lad}, {h4} {{offset = {OFF_FWHT}}}")
            for j in range(4):
                af = e.tmp(f"m{k_su}af_{k}_{it}_{j}"); amn = e.tmp(f"m{k_su}amn_{k}_{it}_{j}")
                e.insn(f"{af} = v_and_b32 {hf[j]}, {c_abs}")
                e.insn(f"{amn} = v_max_f32 {am}, {af}")
                am = amn

        wmax = _wave_reduce_max_f32(e, am, lxa16)
        e.insn("s_barrier")
        e.insn(f"ds_write_b32 {lrw}, {wmax} {{offset = {OFF_RED}}}")
        e.insn("s_barrier")
        rm = e.tmp(f"m{k_su}rm0_{k}")
        e.insn(f"{rm} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
        for wi in range(1, 8):
            rv = e.tmp(f"m{k_su}rmv_{k}_{wi}"); rn = e.tmp(f"m{k_su}rmn_{k}_{wi}")
            e.insn(f"{rv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
            e.insn(f"{rn} = v_max_f32 {rm}, {rv}")
            rm = rn
        am_c = e.tmp(f"m{k_su}amc_{k}"); inv_am = e.tmp(f"m{k_su}iam_{k}"); inv_s = e.tmp(f"m{k_su}ins_{k}")
        e.insn(f"{am_c} = v_max_f32 {rm}, {c_eps}")
        e.insn(f"{inv_am} = v_rcp_f32 {am_c}")
        e.insn(f"{inv_s} = v_mul_f32 {c_127}, {inv_am}")

        sa = c_zero
        for it in range(5):
            b_s = e.tmp(f"m{k_su}bq_{k}_{it}")
            e.insn(f"{b_s} = s_add_u32 {w_s}, {e.s_mov(it * 8, f'm{k_su}iq_{k}_{it}')}")
            qlb9 = e.tmp(f"m{k_su}qlb9_{k}_{it}"); qlbv = e.tmp(f"m{k_su}qlbv_{k}_{it}")
            qlad0 = e.tmp(f"m{k_su}qlad0_{k}_{it}"); qlad = e.tmp(f"m{k_su}qlad_{k}_{it}")
            e.insn(f"{qlb9} = s_lshl_b32 {b_s}, {s_9}")
            e.insn(f"{qlbv} = v_mov_b32_copy {qlb9}")
            e.insn(f"{qlad0} = v_add_u32 %lds_base, {qlbv}")
            e.insn(f"{qlad} = v_add_u32 {qlad0}, {lx16}")
            hr4 = e.tmp(f"m{k_su}hr4_{k}_{it}")
            e.insn(f"{hr4} = ds_read_b128 {qlad} {{offset = {OFF_FWHT}}}")
            hv = [e.tmp(f"m{k_su}hv_{k}_{it}_{j}") for j in range(4)]
            for j in range(4):
                e.insn(f"{hv[j]} = slice {hr4}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            pk, sa = _quant4_i8(e, hv, inv_s, c_127, c_m127, sel_04, sel_5410, sa)
            ob7 = e.tmp(f"m{k_su}ob7_{k}_{it}"); obv = e.tmp(f"m{k_su}obv_{k}_{it}"); oad = e.tmp(f"m{k_su}oad_{k}_{it}")
            e.insn(f"{ob7} = s_lshl_b32 {b_s}, {s_7}")
            e.insn(f"{obv} = v_mov_b32_copy {ob7}")
            e.insn(f"{oad} = v_add_u32 {obv}, {lx4}")
            e.insn(f"global_store_b32_saddr {oad}, {pk}, {oi8_tok}")

        wsum = _wave_reduce_sum_i32(e, sa, lxa16)
        e.insn("s_barrier")
        e.insn(f"ds_write_b32 {lrw}, {wsum} {{offset = {OFF_RED}}}")
        e.insn("s_barrier")
        e.insn(f"low.cond_br {is_w0}, ^m{k_su}_st_{k}, ^m{k_su}_dn_{k} : reg<amdgpu.scc>")
        e.label(f"^m{k_su}_st_{k}")
        ts = e.tmp(f"m{k_su}ts0_{k}")
        e.insn(f"{ts} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
        for wi in range(1, 8):
            tv = e.tmp(f"m{k_su}tsv_{k}_{wi}"); tn = e.tmp(f"m{k_su}tsn_{k}_{wi}")
            e.insn(f"{tv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
            e.insn(f"{tn} = v_add_u32 {ts}, {tv}")
            ts = tn
        ts_f = e.tmp(f"m{k_su}tsf_{k}"); ab_v = e.tmp(f"m{k_su}abv_{k}"); as_v = e.tmp(f"m{k_su}asv_{k}")
        e.insn(f"{ts_f} = v_cvt_f32_i32 {ts}")
        e.insn(f"{ab_v} = v_mul_f32 {ts_f}, {c_m127_625}")
        e.insn(f"{as_v} = v_mul_f32 {am_c}, {c_4_127}")
        e.insn(f"global_store_b32_saddr {mb4_v}, {as_v}, %asc_{k}")
        e.insn(f"global_store_b32_saddr {mb4_v}, {ab_v}, %abi_{k}")
        e.insn(f"low.br ^m{k_su}_dn_{k}")
        e.label(f"^m{k_su}_dn_{k}")

    e.insn("return")
    e.emit("}")

    su_args = ", ".join(f"%su_{k}: buffer, %oi8_{k}: buffer, %asc_{k}: buffer, %abi_{k}: buffer" for k in range(k_su))
    su_refs = ", ".join(f"%su_{k}, %oi8_{k}, %asc_{k}, %abi_{k}" for k in range(k_su))
    su_types = ", ".join(["buffer"] * (4 * k_su))
    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit(f"}} launch(%pre_out: buffer, %post_out: buffer, %comb_out: buffer, %part_mix: buffer, %part_ss: buffer, %hc_scale: buffer, %hc_base: buffer, %out_h: buffer, %out_x: buffer, %norm_w: buffer, {su_args}, %emit_x: i32, %rms_eps_bits: i32, %hc_eps_bits: i32, %n_iters: i32, %n_sk: i32) {{")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %pre_out, %post_out, %comb_out, %part_mix, %part_ss, %hc_scale, %hc_base, %out_h, %out_x, %norm_w, {su_refs}, %emit_x, %rms_eps_bits, %hc_eps_bits, %n_iters, %n_sk)")
    e.emit(f"      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, {su_types}, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_build_idx_bmw_v2_loom(e: Emitter):
    """Exact-BMW-CSA2 v2 Builder (272 B/64-slot block = 3.01x smaller than 512 B @ cr=1/2!):
      [  0..127]: center_i8[128]  (round((lo+hi)*0.5 / sc_c))
      [128..255]: radius_u8[128]  (ceil(max(hi - c_q, c_q - lo) / sc_r))
      [256..259]: scale_c (f32)   (max|mid| / 127.0f * (1+1e-6f))
      [260..263]: scale_r (f32)   (max_rad / 255.0f * (1+1e-6f))
      [264..267]: valid_count (u32)
      [268..271]: reserved (u32)
    Decodes 68 B FP4 E2M1+E8M0 idx_k[slot0..slot1] (up to 64 slots/blk).
    Grid: (blk1 - blk0 + 1, 1, 1), Block: (128, 1, 1) [1 thread = 1 dim d in 0..127!].
    LDS: 1,032 B (s_mid[128] + s_rad[128] + s_red[4] = 1,040 B -> 8 WGs/WGP!).
    """
    name = "dsv41_build_idx_bmw_v2_loom"
    wname = f"w_{name}"
    LDS_BYTES = 1040
    OFF_MID = 0    # 128 * 4 = 512 B
    OFF_RAD = 512  # 128 * 4 = 512 B
    OFF_RED = 1024 # 4 * 4 = 16 B

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %bmw_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %idx_k: reg<amdgpu.sgpr x2>,")
    e.emit("    %blk0: reg<amdgpu.sgpr>,")
    e.emit("    %valid_slots: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    s_0 = e.s_mov(0, "bvs0"); s_1 = e.s_mov(1, "bvs1"); s_2 = e.s_mov(2, "bvs2")
    s_6 = e.s_mov(6, "bvs6"); s_64 = e.s_mov(64, "bvs64"); s_68 = e.s_mov(68, "bvs68")
    s_272 = e.s_mov(272, "bvs272")

    blk_s = e.tmp("bvblk"); slot0_s = e.tmp("bvs0t"); rem_s = e.tmp("bvrem"); cnt_pos = e.tmp("bvcntp"); cnt_cl = e.tmp("bvcntc")
    e.insn(f"{blk_s} = s_add_u32 %blk0, %bx")
    e.insn(f"{slot0_s} = s_lshl_b32 {blk_s}, {s_6}")
    e.insn(f"{rem_s} = s_sub_u32 %valid_slots, {slot0_s}")
    e.insn(f"{cnt_pos} = s_max_i32 {rem_s}, {s_0}")
    e.insn(f"{cnt_cl} = s_min_i32 {cnt_pos}, {s_64}")

    d = e.tmp("bvd"); w_v = e.tmp("bvwv"); w_s = e.tmp("bvws"); ln = e.tmp("bvln")
    c_127m = e.v_mov(127, "bv127m")
    e.insn(f"{d} = v_and_b32 %tid, {c_127m}")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")

    # E2M1 nibble lookup using v_perm_b32 (exact magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6 -> x2 = {0,1,2,3,4,6,8,12})
    c_lut_lo = e.v_mov(0x03020100, "bvlutlo")  # {0, 1, 2, 3} -> * 0.5
    c_lut_hi = e.v_mov(0x0C080604, "bvluthi")  # {4, 6, 8, 12} -> * 0.5
    c_0p5 = e.v_mov(f32_u32(0.5), "bv0p5")
    c_zero = e.v_mov(0, "bvz"); c_pinf = e.v_mov(f32_u32(1e30), "bvpi"); c_ninf = e.v_mov(f32_u32(-1e30), "bvni")
    c_127_s = e.v_mov(127, "bv127i")

    d_byte_off = e.tmp("bvdb"); d_sh = e.tmp("bvdsh"); sc_off = e.tmp("bvsco")
    e.insn(f"{d_byte_off} = v_lshrrev_b32_src0_inline {d}, 1")
    d_odd = e.tmp("bvdod"); e.insn(f"{d_odd} = v_and_b32_src0_inline {d}, 1")
    e.insn(f"{d_sh} = v_lshlrev_b32_src0_inline {d_odd}, 2")
    e.insn(f"{sc_off} = v_lshrrev_b32_src0_inline {d}, 5")  # 0..3 (32 dims per E8M0 scale!)

    s0_off = e.tmp("bvs0o")
    e.insn(f"{s0_off} = s_mul_i32 {slot0_s}, {s_68}")
    ik_base = e.ptr_add_s_u64("%idx_k", s0_off)

    e.insn(f"low.br ^bv_l({s_0}: reg<amdgpu.sgpr>, {c_pinf}: reg<amdgpu.vgpr>, {c_ninf}: reg<amdgpu.vgpr>)")
    e.label("^bv_l(%bi: reg<amdgpu.sgpr>, %lo: reg<amdgpu.vgpr>, %hi: reg<amdgpu.vgpr>)")
    ok = e.tmp("bvok")
    e.insn(f"{ok} = s_cmp_lt_i32 %bi, {cnt_cl}")
    e.insn(f"low.cond_br {ok}, ^bv_b, ^bv_d : reg<amdgpu.scc>")
    e.label("^bv_b")
    ro = e.tmp("bvro")
    e.insn(f"{ro} = s_mul_i32 %bi, {s_68}")
    rp = e.ptr_add_s_u64(ik_base, ro)
    pb = e.tmp("bvpb"); e8 = e.tmp("bve8")
    e.insn(f"{pb} = global_load_u8_saddr {d_byte_off}, {rp}")
    e.insn(f"{e8} = global_load_u8_saddr {sc_off}, {rp} {{offset = 64}}")
    nib = e.tmp("bvnib"); mag = e.tmp("bvmag"); sgn = e.tmp("bvsgn")
    e.insn(f"{nib} = v_lshrrev_b32 {d_sh}, {pb}")
    e.insn(f"{mag} = v_and_b32_src0_inline {nib}, 7")
    e.insn(f"{sgn} = v_and_b32_src0_inline {nib}, 8")
    m2 = e.tmp("bvm2"); m2f = e.tmp("bvm2f"); m_f = e.tmp("bvmf")
    e.insn(f"{m2} = v_perm_b32 {c_lut_hi}, {c_lut_lo}, {mag}")
    e.insn(f"{m2f} = v_cvt_f32_u32 {m2}")
    e.insn(f"{m_f} = v_mul_f32 {m2f}, {c_0p5}")
    # Apply sign bit (bit 3 -> bit 31)
    sgn31 = e.tmp("bvsg31"); ms_f = e.tmp("bvmsf")
    e.insn(f"{sgn31} = v_lshlrev_b32_src0_inline {sgn}, 28")
    e.insn(f"{ms_f} = v_xor_b32 {m_f}, {sgn31}")
    # E8M0 scale: e8 == 255 -> NaN/0, e8 == 0 -> 2^-127, else 2^(e8-127)
    is_nz = e.tmp("bvnz"); is_255 = e.tmp("bv255")
    e.insn(f"{is_nz} = v_cmp_ne_i32 {e8}, {c_zero}")
    e.insn(f"{is_255} = v_cmp_eq_i32 {e8}, {e.v_mov(255, 'bvv255')}")
    e_sh = e.tmp("bvesh"); sf_raw = e.tmp("bvsfrw"); sf_0 = e.tmp("bvsf0"); sf_f = e.tmp("bvsff")
    e.insn(f"{e_sh} = v_lshlrev_b32_src0_inline {e8}, 23")
    e.insn(f"{sf_raw} = v_cndmask_b32 {e.v_mov(0x00400000, 'bvsub')}, {e_sh}, {is_nz}")
    e.insn(f"{sf_f} = v_cndmask_b32 {sf_raw}, {c_zero}, {is_255}")
    val = e.tmp("bvval"); lo_n = e.tmp("bvlon"); hi_n = e.tmp("bvhin"); bi_n = e.tmp("bvbin")
    e.insn(f"{val} = v_mul_f32 {ms_f}, {sf_f}")
    e.insn(f"{lo_n} = v_min_f32 %lo, {val}")
    e.insn(f"{hi_n} = v_max_f32 %hi, {val}")
    e.insn(f"{bi_n} = s_add_u32 %bi, {s_1}")
    e.insn(f"low.br ^bv_l({bi_n}: reg<amdgpu.sgpr>, {lo_n}: reg<amdgpu.vgpr>, {hi_n}: reg<amdgpu.vgpr>)")

    e.label("^bv_d")
    has_any = e.tmp("bvha")
    e.insn(f"{has_any} = s_cmp_gt_i32 {cnt_cl}, {s_0}")
    has_any_v = e.tmp("bvhav"); lo_z = e.tmp("bvloz"); hi_z = e.tmp("bvhiz")
    e.insn(f"{has_any_v} = v_cmp_gt_u32 {e.v_mov_copy(cnt_cl, 'bvcntv')}, {c_zero}")
    e.insn(f"{lo_z} = v_cndmask_b32 {c_zero}, %lo, {has_any_v}")
    e.insn(f"{hi_z} = v_cndmask_b32 {c_zero}, %hi, {has_any_v}")

    mid = e.tmp("bvmid"); mid_s = e.tmp("bvmids"); rad0 = e.tmp("bvrad0"); rad1 = e.tmp("bvrad1"); rad = e.tmp("bvrad")
    e.insn(f"{mid_s} = v_add_f32 {lo_z}, {hi_z}")
    e.insn(f"{mid} = v_mul_f32 {mid_s}, {c_0p5}")
    e.insn(f"{rad0} = v_sub_f32 {hi_z}, {mid}")
    e.insn(f"{rad1} = v_sub_f32 {mid}, {lo_z}")
    e.insn(f"{rad} = v_max_f32 {rad0}, {rad1}")

    c_abs = e.v_mov(_U32_C_ABS, "bvabs")
    mid_abs = e.tmp("bvmab")
    e.insn(f"{mid_abs} = v_and_b32 {mid}, {c_abs}")

    lx16 = e.tmp("bvlx16"); lxa16 = e.tmp("bvlxa16")
    e.insn(f"{lx16} = v_xor_b32 {ln}, {e.v_mov(16, 'bvv16')}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lx16}, 2")
    wm_c = _wave_reduce_max_f32(e, mid_abs, lxa16)
    wb4_s = e.tmp("bvwb4s"); wb4_v = e.tmp("bvwb4v"); lrw = e.tmp("bvlrw")
    e.insn(f"{wb4_s} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{wb4_v} = v_mov_b32_copy {wb4_s}")
    e.insn(f"{lrw} = v_add_u32 %lds_base, {wb4_v}")
    e.insn(f"ds_write_b32 {lrw}, {wm_c} {{offset = {OFF_RED}}}")
    e.insn("s_barrier")
    mc = e.tmp("bvmc0"); e.insn(f"{mc} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
    for wi in range(1, 4):
        rv = e.tmp(f"bvmcv{wi}"); rn = e.tmp(f"bvmcn{wi}")
        e.insn(f"{rv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
        e.insn(f"{rn} = v_max_f32 {mc}, {rv}")
        mc = rn
    # Round scale_c UP by (1 + 1e-6) and clamp min 1e-12 so division is safe
    c_min_sc = e.v_mov(f32_u32(1e-12), "bvms")
    c_up = e.v_mov(f32_u32(1.0 + 1e-6), "bvup")
    c_i127 = e.v_mov(f32_u32(1.0 / 127.0), "bvi127")
    c_127f = e.v_mov(f32_u32(127.0), "bv127f")
    c_m127f = e.v_mov(f32_u32(-127.0), "bvm127f")
    sc_c0 = e.tmp("bvscc0"); sc_c1 = e.tmp("bvscc1"); sc_c = e.tmp("bvscc")
    e.insn(f"{sc_c0} = v_mul_f32 {mc}, {c_i127}")
    e.insn(f"{sc_c1} = v_mul_f32 {sc_c0}, {c_up}")
    e.insn(f"{sc_c} = v_max_f32 {sc_c1}, {c_min_sc}")
    inv_scc = e.tmp("bviscc"); e.insn(f"{inv_scc} = v_rcp_f32 {sc_c}")
    cq_f0 = e.tmp("bvcqf0"); cq_f1 = e.tmp("bvcqf1"); cq_f2 = e.tmp("bvcqf2"); cq_r = e.tmp("bvcqr")
    e.insn(f"{cq_f0} = v_mul_f32 {mid}, {inv_scc}")
    e.insn(f"{cq_f1} = v_min_f32 {cq_f0}, {c_127f}")
    e.insn(f"{cq_f2} = v_max_f32 {cq_f1}, {c_m127f}")
    e.insn(f"{cq_r} = v_rndne_f32 {cq_f2}")
    cq_i = e.tmp("bvcqi"); cq_dq = e.tmp("bvcqdq")
    e.insn(f"{cq_i} = v_cvt_i32_f32 {cq_r}")
    e.insn(f"{cq_dq} = v_mul_f32 {cq_r}, {sc_c}")

    # EXACT conservative radius around quantized center cq_dq: r_d = max(hi - cq_dq, cq_dq - lo, 0)!
    er_hi = e.tmp("bverh"); er_lo = e.tmp("bverl"); er0 = e.tmp("bver0"); er = e.tmp("bver")
    e.insn(f"{er_hi} = v_sub_f32 {hi_z}, {cq_dq}")
    e.insn(f"{er_lo} = v_sub_f32 {cq_dq}, {lo_z}")
    e.insn(f"{er0} = v_max_f32 {er_hi}, {er_lo}")
    e.insn(f"{er} = v_max_f32 {er0}, {c_zero}")

    wm_r = _wave_reduce_max_f32(e, er, lxa16)
    e.insn("s_barrier")
    e.insn(f"ds_write_b32 {lrw}, {wm_r} {{offset = {OFF_RED}}}")
    e.insn("s_barrier")
    mr = e.tmp("bvmr0"); e.insn(f"{mr} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
    for wi in range(1, 4):
        rv = e.tmp(f"bvmrv{wi}"); rn = e.tmp(f"bvmrn{wi}")
        e.insn(f"{rv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
        e.insn(f"{rn} = v_max_f32 {mr}, {rv}")
        mr = rn
    c_i255 = e.v_mov(f32_u32(1.0 / 255.0), "bvi255")
    c_255f = e.v_mov(f32_u32(255.0), "bv255f")
    sc_r0 = e.tmp("bvscr0"); sc_r1 = e.tmp("bvscr1"); sc_r = e.tmp("bvscr")
    e.insn(f"{sc_r0} = v_mul_f32 {mr}, {c_i255}")
    e.insn(f"{sc_r1} = v_mul_f32 {sc_r0}, {c_up}")
    e.insn(f"{sc_r} = v_max_f32 {sc_r1}, {c_min_sc}")
    inv_scr = e.tmp("bviscr"); e.insn(f"{inv_scr} = v_rcp_f32 {sc_r}")
    rq_f0 = e.tmp("bvrqf0"); rq_f1 = e.tmp("bvrqf1"); rq_cl = e.tmp("bvrqcl"); rq_u = e.tmp("bvrqu")
    e.insn(f"{rq_f0} = v_mul_f32 {er}, {inv_scr}")
    e.insn(f"{rq_f1} = v_ceil_f32 {rq_f0}")
    e.insn(f"{rq_cl} = v_min_f32 {rq_f1}, {c_255f}")
    e.insn(f"{rq_u} = v_cvt_u32_f32 {rq_cl}")

    out_off = e.tmp("bvouto")
    e.insn(f"{out_off} = s_mul_i32 {blk_s}, {s_272}")
    op = e.ptr_add_s_u64("%bmw_out", out_off)
    # Mask to low byte and store u8 for center[d] @ +0, radius[d] @ +128
    c_ff = e.v_mov(0xFF, "bvff")
    cq_b = e.tmp("bvcqb"); rq_b = e.tmp("bvrqb")
    e.insn(f"{cq_b} = v_and_b32 {cq_i}, {c_ff}")
    e.insn(f"{rq_b} = v_and_b32 {rq_u}, {c_ff}")
    e.insn(f"global_store_b8_saddr {d}, {cq_b}, {op}")
    e.insn(f"global_store_b8_saddr {d}, {rq_b}, {op} {{offset = 128}}")
    is_t0 = e.tmp("bvst0"); ext0 = e.tmp("bvex0"); exc0 = e.tmp("bvexc0")
    e.insn(f"{is_t0} = v_cmp_eq_i32 %tid, {c_zero}")
    e.insn(f"{ext0}, {exc0} = s_and_saveexec_b64 {is_t0}")
    e.insn(f"global_store_b32_saddr {c_zero}, {sc_c}, {op} {{offset = 256}}")
    e.insn(f"global_store_b32_saddr {c_zero}, {sc_r}, {op} {{offset = 260}}")
    e.insn(f"global_store_b32_saddr {c_zero}, {e.v_mov_copy(cnt_cl, 'bvcntst')}, {op} {{offset = 264}}")
    e.insn(f"global_store_b32_saddr {c_zero}, {c_zero}, {op} {{offset = 268}}")
    e.insn(f"s_mov_b64_exec {ext0}")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w128 = index.constant 128 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w128, %one, %one) : index")
    e.emit("} launch(%bmw_out: buffer, %idx_k: buffer, %blk0: i32, %valid_slots: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %bmw_out, %idx_k, %blk0, %valid_slots)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_indexer_bmw_ub_v2_loom(e: Emitter):
    """Exact-BMW-CSA2 v2 Sound Upper-Bound Scorer (reads 272 B/blk!):
      ub(q, b) = sum_{h=0..31} w[h] * ReLU(sc_c * dot(q_h, c_i8) + sc_r * dot(|q_h|, r_u8))
    Exact 0 false-negatives guarantee: ub(q, b) >= max_{k in blk b} sum_h w[h]*ReLU(q_h . k)!
    Grid: (n_blks, T, 1), Block: (128, 1, 1) [4 waves, 8 heads/wave -> 32 heads/WG!].
    LDS: 32 B.
    """
    name = "dsv41_indexer_bmw_ub_v2_loom"
    wname = f"w_{name}"
    LDS_BYTES = 32
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %ub_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %bmw: reg<amdgpu.sgpr x2>,")
    e.emit("    %weights: reg<amdgpu.sgpr x2>,")
    e.emit("    %n_blks: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    s_0 = e.s_mov(0, "ubs0"); s_1 = e.s_mov(1, "ubs1"); s_2 = e.s_mov(2, "ubs2")
    s_3 = e.s_mov(3, "ubs3"); s_4 = e.s_mov(4, "ubs4"); s_7 = e.s_mov(7, "ubs7"); s_8 = e.s_mov(8, "ubs8")
    s_272 = e.s_mov(272, "ubs272"); s_8192 = e.s_mov(8192, "ubs8192")

    w_v = e.tmp("ubwv"); w_s = e.tmp("ubws"); ln = e.tmp("ubln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")
    lx4 = e.tmp("ublx4"); lx8 = e.tmp("ublx8")
    e.insn(f"{lx4} = v_lshlrev_b32_src0_inline {ln}, 2")
    e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {ln}, 3")
    lx16 = e.tmp("ubx16"); lxa16 = e.tmp("ubxa16")
    e.insn(f"{lx16} = v_xor_b32 {ln}, {e.v_mov(16, 'ubv16')}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lx16}, 2")

    c_zero = e.v_mov(0, "ubz"); c_hi16 = e.v_mov(0xFFFF0000, "ubhi16")
    c_abs = e.v_mov(_U32_C_ABS, "ubabs"); c_24 = e.v_mov(24, "ub24")

    # Load 4x c_i8 and 4x r_u8 per lane from bmw[bx] (272 B/blk!) -> 128 dims!
    b_off = e.tmp("ubboff")
    e.insn(f"{b_off} = s_mul_i32 %bx, {s_272}")
    bp = e.ptr_add_s_u64("%bmw", b_off)
    c4_pk = e.tmp("ubc4p"); r4_pk = e.tmp("ubr4p")
    e.insn(f"{c4_pk} = global_load_b32_saddr {lx4}, {bp}")
    e.insn(f"{r4_pk} = global_load_b32_saddr {lx4}, {bp} {{offset = 128}}")
    sc_c = e.tmp("ubscc"); sc_r = e.tmp("ubscr")
    e.insn(f"{sc_c} = global_load_b32_saddr {c_zero}, {bp} {{offset = 256}}")
    e.insn(f"{sc_r} = global_load_b32_saddr {c_zero}, {bp} {{offset = 260}}")

    # Sign-extend 4 i8 center bytes, zero-extend 4 u8 radius bytes to f32
    c_255m = e.v_mov(255, "ub255m")
    cs_f = []; rs_f = []
    for j in range(4):
        sh_l = e.v_mov((3 - j) * 8, f"ubsl{j}")
        sl = e.tmp(f"ubcsl{j}"); sr = e.tmp(f"ubcsr{j}"); cf = e.tmp(f"ubcf{j}")
        e.insn(f"{sl} = v_lshlrev_b32 {sh_l}, {c4_pk}")
        e.insn(f"{sr} = v_ashrrev_i32 {c_24}, {sl}")
        e.insn(f"{cf} = v_cvt_f32_i32 {sr}")
        cs_f.append(cf)
        if j == 0:
            rb = e.tmp(f"ubrb{j}"); e.insn(f"{rb} = v_and_b32 {r4_pk}, {c_255m}")
        else:
            rt = e.tmp(f"ubrt{j}"); rb = e.tmp(f"ubrb{j}")
            e.insn(f"{rt} = v_lshrrev_b32_src0_inline {r4_pk}, {j * 8}")
            e.insn(f"{rb} = v_and_b32 {rt}, {c_255m}")
        rf = e.tmp(f"ubrf{j}"); e.insn(f"{rf} = v_cvt_f32_u32 {rb}")
        rs_f.append(rf)

    q_tlo = e.tmp("ubqtlo"); q_thi = e.tmp("ubqthi")
    e.insn(f"{q_tlo} = s_mul_i32 %by, {s_8192}")  # 32 * 128 * 2 = 8192 B
    e.insn(f"{q_thi} = s_mul_hi_u32 %by, {s_8192}")
    qt_ptr = e.ptr_add_s_u64("%q_bf16", q_tlo, q_thi)
    wt_off = e.tmp("ubwto"); e.insn(f"{wt_off} = s_lshl_b32 %by, {s_7}")  # 32 * 4 = 128 B
    wt_ptr = e.ptr_add_s_u64("%weights", wt_off)

    h0_s = e.tmp("ubh0"); e.insn(f"{h0_s} = s_lshl_b32 {w_s}, {s_3}")  # wave * 8 heads
    ub_acc = c_zero
    for hi in range(8):
        hs = e.tmp(f"ubhs_{hi}")
        e.insn(f"{hs} = s_add_u32 {h0_s}, {e.s_mov(hi, f'ubhi_{hi}')}")
        hb = e.tmp(f"ubhb_{hi}"); e.insn(f"{hb} = s_lshl_b32 {hs}, {s_8}")  # 128 * 2 = 256 B
        hp = e.ptr_add_s_u64(qt_ptr, hb)
        q64 = e.tmp(f"ubq64_{hi}"); e.insn(f"{q64} = global_load_b64_saddr {lx8}, {hp}")
        ql = e.tmp(f"ubql_{hi}"); qh = e.tmp(f"ubqh_{hi}")
        e.insn(f"{ql} = slice {q64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{qh} = slice {q64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        qf = [e.bf16_to_f32_lo(ql, f"ubq0_{hi}"), e.bf16_to_f32_hi(ql, c_hi16, f"ubq1_{hi}"),
              e.bf16_to_f32_lo(qh, f"ubq2_{hi}"), e.bf16_to_f32_hi(qh, c_hi16, f"ubq3_{hi}")]
        dc = c_zero; dr = c_zero
        for j in range(4):
            qa = e.tmp(f"ubqa_{hi}_{j}")
            e.insn(f"{qa} = v_and_b32 {qf[j]}, {c_abs}")
            dcn = e.tmp(f"ubdcn_{hi}_{j}"); drn = e.tmp(f"ubdrn_{hi}_{j}")
            e.insn(f"{dcn} = v_fma_f32 {qf[j]}, {cs_f[j]}, {dc}")
            e.insn(f"{drn} = v_fma_f32 {qa}, {rs_f[j]}, {dr}")
            dc = dcn; dr = drn
        dc_s = _wave_reduce_sum_f32(e, dc, lxa16)
        dr_s = _wave_reduce_sum_f32(e, dr, lxa16)
        # w[h] * ReLU(sc_c * dc_s + sc_r * dr_s)
        wb_s = e.tmp(f"ubwbs_{hi}"); e.insn(f"{wb_s} = s_lshl_b32 {hs}, {s_2}")
        w_v_h = e.tmp(f"ubwh_{hi}"); e.insn(f"{w_v_h} = global_load_b32_saddr {e.v_mov_copy(wb_s, f'ubwbv_{hi}')}, {wt_ptr}")
        sr_t = e.tmp(f"ubsrt_{hi}"); ub_t = e.tmp(f"ububt_{hi}"); rel = e.tmp(f"ubrel_{hi}")
        e.insn(f"{sr_t} = v_mul_f32 {sc_r}, {dr_s}")
        e.insn(f"{ub_t} = v_fma_f32 {sc_c}, {dc_s}, {sr_t}")
        e.insn(f"{rel} = v_max_f32 {ub_t}, {c_zero}")
        ub_n = e.tmp(f"ububn_{hi}"); e.insn(f"{ub_n} = v_fma_f32 {w_v_h}, {rel}, {ub_acc}")
        ub_acc = ub_n

    is_l0 = e.tmp("ubil0"); ex0 = e.tmp("ubex0"); exc0 = e.tmp("ubexc0")
    e.insn(f"{is_l0} = v_cmp_eq_i32 {ln}, {c_zero}")
    e.insn(f"{ex0}, {exc0} = s_and_saveexec_b64 {is_l0}")
    wb4_s = e.tmp("ubwb4s"); wb4_v = e.tmp("ubwb4v"); lrw = e.tmp("ublrw")
    e.insn(f"{wb4_s} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{wb4_v} = v_mov_b32_copy {wb4_s}")
    e.insn(f"{lrw} = v_add_u32 %lds_base, {wb4_v}")
    e.insn(f"ds_write_b32 {lrw}, {ub_acc}")
    e.insn(f"s_mov_b64_exec {ex0}")
    e.insn("s_barrier")
    is_t0 = e.tmp("ubit0"); ext0 = e.tmp("ubext0"); exct0 = e.tmp("ubexct0")
    e.insn(f"{is_t0} = v_cmp_eq_i32 %tid, {c_zero}")
    e.insn(f"{ext0}, {exct0} = s_and_saveexec_b64 {is_t0}")
    u0 = e.tmp("ubu0"); u1 = e.tmp("ubu1"); u2 = e.tmp("ubu2"); u3 = e.tmp("ubu3")
    e.insn(f"{u0} = ds_read_b32 %lds_base")
    e.insn(f"{u1} = ds_read_b32 %lds_base {{offset = 4}}")
    e.insn(f"{u2} = ds_read_b32 %lds_base {{offset = 8}}")
    e.insn(f"{u3} = ds_read_b32 %lds_base {{offset = 12}}")
    s01 = e.tmp("ubs01"); s23 = e.tmp("ubs23"); tot = e.tmp("ubtot")
    e.insn(f"{s01} = v_add_f32 {u0}, {u1}")
    e.insn(f"{s23} = v_add_f32 {u2}, {u3}")
    e.insn(f"{tot} = v_add_f32 {s01}, {s23}")
    ol = e.tmp("ubol"); oh = e.tmp("uboh")
    e.insn(f"{ol} = s_mul_i32 %by, %n_blks")
    e.insn(f"{oh} = s_mul_hi_u32 %by, %n_blks")
    obl, obh = e.s_mul_u64_u32(ol, oh, s_4, "ubob")
    out_tp = e.ptr_add_s_u64("%ub_out", obl, obh)
    bx4 = e.tmp("ubbx4"); e.insn(f"{bx4} = s_lshl_b32 %bx, {s_2}")
    e.insn(f"global_store_b32_saddr {e.v_mov_copy(bx4, 'ubbx4v')}, {tot}, {out_tp}")
    e.insn(f"s_mov_b64_exec {ext0}")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w128 = index.constant 128 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w128, %one, %one) : index")
    e.emit("} launch(%ub_out: buffer, %q_bf16: buffer, %bmw: buffer, %weights: buffer, %n_blks: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %ub_out, %q_bf16, %bmw, %weights, %n_blks)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "kernels/dsv41_attn_b1.loom"
    e = Emitter()
    e.emit("// Attention Batch 1: RoPE-CW, Fused mHC, Exact-BMW-CSA2 v2 (gfx1151, Wave32)")
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()
    emit_rope_cw_check_loom(e)
    emit_kv_norm_rope_win_cw_loom(e)
    emit_q_rope_inplace_cw_loom(e)
    emit_mhc_sink_pre_rmsnorm_b_loom(e, "dsv41_mhc_t1_sink_pre_rmsnorm_loom", t1_mode=True)
    emit_mhc_sink_pre_rmsnorm_b_loom(e, "dsv41_mhc_sink_pre_rmsnorm_b_loom", t1_mode=False)
    emit_mhc_sink_pre_rmsnorm_msu_i8_loom(e, k_su=2)
    emit_mhc_sink_pre_rmsnorm_msu_i8_loom(e, k_su=3)
    emit_build_idx_bmw_v2_loom(e)
    emit_indexer_bmw_ub_v2_loom(e)
    with open(out_path, "w") as f:
        f.write(e.text())
    print(f"Wrote {out_path} ({len(e.lines)} lines)")


if __name__ == "__main__":
    main()
