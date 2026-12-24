#!/usr/bin/env python3
"""Generate pure-Loom RDNA3.5 (gfx1151) htr_w11_gumbel_argmax_batch_f32 kernel.

Matches src/philox_gumbel.hpp (stateless Philox-4x32-10 -> Gumbel(0,1)) and
src/sampler.cpp::sample_gumbel_max_logits_f32 (Theorem 4 v2 exact early-skip).

ABI:
  Grid:  (B, 1, 1)
  Block: (256, 1, 1)  (8 wave32s, 1 WG per batch row b = %bx)
  Buffers:
    0: logits_f32  [B, stride_elems]  (FP32)
    1: params_buf  [B] x 32 B         {f32 inv_t, u32 seed_lo, u32 seed_hi, u32 pos, u32 branch_id, u32 flags, u32 pad0, u32 pad1}
    2: out_ids_i32 [B]                (int32, 4 B/row D2H)
  Push constants (8 B):
    { int32_t V; int32_t stride_elems; }
"""
import struct
import sys


def f32_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


# Exact Philox-4x32-10 & Gumbel constants (matching src/philox_gumbel.hpp)
PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
PHILOX_C3 = 0x5A3C96E1

U32_ZERO = 0
U32_NINF = 0xFF800000
U32_U_SCALE = f32_u32(2.3283064365386963e-10)
U32_U_BIAS = f32_u32(1.1641532182693481e-10)
U32_U_MIN = f32_u32(1e-7)
U32_U_MAX = f32_u32(0.9999999)
U32_NEG_LN2 = f32_u32(-0.6931471805599453)
U32_E_MIN = f32_u32(1e-30)
U32_MAX_GUMBEL = f32_u32(16.12)
U32_ONE_F32 = f32_u32(1.0)


class Emitter:
    def __init__(self):
        self.lines = []
        self._id = 0

    def tmp(self, prefix="t"):
        self._id += 1
        return f"%{prefix}_{self._id}"

    def emit(self, s=""):
        self.lines.append(s)

    def insn(self, s):
        self.lines.append(f"  {s}")

    def label(self, name):
        self.lines.append(f"{name}:")

    def text(self):
        return "\n".join(self.lines) + "\n"

    def v_mov(self, imm, prefix="c"):
        r = self.tmp(prefix)
        self.insn(f"{r} = v_mov_b32 {imm & 0xFFFFFFFF}")
        return r

    def v_mov_copy(self, src, prefix="vc"):
        r = self.tmp(prefix)
        self.insn(f"{r} = v_mov_b32_copy {src}")
        return r

    def s_mov(self, imm, prefix="s"):
        r = self.tmp(prefix)
        self.insn(f"{r} = s_mov_b32 {imm & 0xFFFFFFFF}")
        return r

    def ptr_add_s_u64(self, base_ptr, off_lo_s, off_hi_s=None):
        b_lo = self.tmp("plo")
        b_hi = self.tmp("phi")
        self.insn(f"{b_lo} = slice {base_ptr}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        self.insn(f"{b_hi} = slice {base_ptr}[1] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        if off_hi_s is None:
            off_hi_s = self.s_mov(0, "z")
        n_lo = self.tmp("nlo")
        c0 = self.tmp("cy0")
        n_hi = self.tmp("nhi")
        c1 = self.tmp("cy1")
        out = self.tmp("ptr")
        self.insn(f"{n_lo}, {c0} = s_add_co_u32 {b_lo}, {off_lo_s}")
        self.insn(f"{n_hi}, {c1} = s_addc_u32 {b_hi}, {off_hi_s}, {c0}")
        self.insn(f"{out} = concat({n_lo}, {n_hi}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
        return out


def emit_philox_gumbel(e, vocab_v, branch_v, pos_v, seed_lo_v, seed_hi_v, consts, tag="pg"):
    c0, c1, c2, c3 = vocab_v, branch_v, pos_v, consts["c3"]
    k0, k1 = seed_lo_v, seed_hi_v
    m0, m1, w0, w1 = consts["m0"], consts["m1"], consts["w0"], consts["w1"]
    for r in range(10):
        hi0 = e.tmp(f"{tag}h0_{r}"); lo0 = e.tmp(f"{tag}l0_{r}")
        hi1 = e.tmp(f"{tag}h1_{r}"); lo1 = e.tmp(f"{tag}l1_{r}")
        e.insn(f"{hi0} = v_mul_hi_u32 {m0}, {c0}")
        e.insn(f"{lo0} = v_mul_lo_u32 {m0}, {c0}")
        e.insn(f"{hi1} = v_mul_hi_u32 {m1}, {c2}")
        e.insn(f"{lo1} = v_mul_lo_u32 {m1}, {c2}")
        t0 = e.tmp(f"{tag}t0_{r}"); nc0 = e.tmp(f"{tag}n0_{r}")
        t2 = e.tmp(f"{tag}t2_{r}"); nc2 = e.tmp(f"{tag}n2_{r}")
        e.insn(f"{t0} = v_xor_b32 {hi1}, {c1}")
        e.insn(f"{nc0} = v_xor_b32 {t0}, {k0}")
        e.insn(f"{t2} = v_xor_b32 {hi0}, {c3}")
        e.insn(f"{nc2} = v_xor_b32 {t2}, {k1}")
        c0, c1, c2, c3 = nc0, lo1, nc2, lo0
        if r < 9:
            nk0 = e.tmp(f"{tag}k0_{r}"); nk1 = e.tmp(f"{tag}k1_{r}")
            e.insn(f"{nk0} = v_add_u32 {k0}, {w0}")
            e.insn(f"{nk1} = v_add_u32 {k1}, {w1}")
            k0, k1 = nk0, nk1
    # r = c0 -> exact Gumbel(0, 1) using hardware v_log_f32 * (-ln2)
    rf = e.tmp(f"{tag}rf"); u0 = e.tmp(f"{tag}u0"); u1 = e.tmp(f"{tag}u1")
    u2 = e.tmp(f"{tag}u2"); u3 = e.tmp(f"{tag}u3")
    lg1 = e.tmp(f"{tag}lg1"); nl0 = e.tmp(f"{tag}nl0"); nl1 = e.tmp(f"{tag}nl1")
    lg2 = e.tmp(f"{tag}lg2"); g = e.tmp(f"{tag}g")
    e.insn(f"{rf} = v_cvt_f32_u32 {c0}")
    e.insn(f"{u0} = v_mul_f32 {rf}, {consts['u_scale']}")
    e.insn(f"{u1} = v_add_f32 {u0}, {consts['u_bias']}")
    e.insn(f"{u2} = v_max_f32 {u1}, {consts['u_min']}")
    e.insn(f"{u3} = v_min_f32 {u2}, {consts['u_max']}")
    e.insn(f"{lg1} = v_log_f32 {u3}")
    e.insn(f"{nl0} = v_mul_f32 {lg1}, {consts['neg_ln2']}")
    e.insn(f"{nl1} = v_max_f32 {nl0}, {consts['e_min']}")
    e.insn(f"{lg2} = v_log_f32 {nl1}")
    e.insn(f"{g} = v_mul_f32 {lg2}, {consts['neg_ln2']}")
    return g


def emit_lds_reduce_argmax(e, lds_ad, as0, tag):
    """256-thread LDS tree reduction of (val[256] @ [0,1024), idx[256] @ [1024,2048)).
    Uses strict > with tie-break lowest index (exact NaN immunity since NaN > x is false)."""
    for stride in [128, 64, 32, 16, 8, 4, 2, 1]:
        e.insn("s_barrier")
        if stride >= 32:
            wlim = e.s_mov(stride // 32, f"{tag}wl{stride}")
            wact = e.tmp(f"{tag}wa{stride}")
            e.insn(f"{wact} = s_cmp_lt_u32 %w_s, {wlim}")
            e.insn(f"low.cond_br {wact}, ^{tag}_rdo_{stride}, ^{tag}_rdn_{stride} : reg<amdgpu.scc>")
            e.label(f"^{tag}_rdo_{stride}")
            mv = e.tmp(f"{tag}mv{stride}"); mi = e.tmp(f"{tag}mi{stride}")
            ov = e.tmp(f"{tag}ov{stride}"); oi = e.tmp(f"{tag}oi{stride}")
            gt = e.tmp(f"{tag}gt{stride}"); eq = e.tmp(f"{tag}eq{stride}"); ilt = e.tmp(f"{tag}il{stride}")
            tie = e.tmp(f"{tag}ti{stride}"); take = e.tmp(f"{tag}tk{stride}")
            nv = e.tmp(f"{tag}nv{stride}"); ni = e.tmp(f"{tag}ni{stride}")
            e.insn(f"{mv} = ds_read_b32 {lds_ad}")
            e.insn(f"{mi} = ds_read_b32 {lds_ad} {{offset = 1024}}")
            e.insn(f"{ov} = ds_read_b32 {lds_ad} {{offset = {stride * 4}}}")
            e.insn(f"{oi} = ds_read_b32 {lds_ad} {{offset = {1024 + stride * 4}}}")
            e.insn(f"{gt} = v_cmp_gt_f32 {ov}, {mv}")
            e.insn(f"{eq} = v_cmp_eq_f32 {ov}, {mv}")
            e.insn(f"{ilt} = v_cmp_lt_u32 {oi}, {mi}")
            e.insn(f"{tie} = s_and_b64 {eq}, {ilt}")
            e.insn(f"{take} = s_or_b64 {gt}, {tie}")
            e.insn(f"{nv} = v_cndmask_b32 {mv}, {ov}, {take}")
            e.insn(f"{ni} = v_cndmask_b32 {mi}, {oi}, {take}")
            e.insn(f"ds_write_b32 {lds_ad}, {nv}")
            e.insn(f"ds_write_b32 {lds_ad}, {ni} {{offset = 1024}}")
            e.insn(f"low.br ^{tag}_rdn_{stride}")
            e.label(f"^{tag}_rdn_{stride}")
        else:
            is_w0 = e.tmp(f"{tag}w0_{stride}")
            e.insn(f"{is_w0} = s_cmp_eq_i32 %w_s, {as0}")
            e.insn(f"low.cond_br {is_w0}, ^{tag}_rdo_{stride}, ^{tag}_rdn_{stride} : reg<amdgpu.scc>")
            e.label(f"^{tag}_rdo_{stride}")
            c_st = e.v_mov(stride, f"{tag}cst{stride}")
            mv = e.tmp(f"{tag}mv{stride}"); mi = e.tmp(f"{tag}mi{stride}")
            ov = e.tmp(f"{tag}ov{stride}"); oi = e.tmp(f"{tag}oi{stride}")
            gt = e.tmp(f"{tag}gt{stride}"); eq = e.tmp(f"{tag}eq{stride}"); ilt = e.tmp(f"{tag}il{stride}")
            tie = e.tmp(f"{tag}ti{stride}"); take0 = e.tmp(f"{tag}t0_{stride}")
            in_act = e.tmp(f"{tag}ia{stride}"); take = e.tmp(f"{tag}tk{stride}")
            nv = e.tmp(f"{tag}nv{stride}"); ni = e.tmp(f"{tag}ni{stride}")
            e.insn(f"{mv} = ds_read_b32 {lds_ad}")
            e.insn(f"{mi} = ds_read_b32 {lds_ad} {{offset = 1024}}")
            e.insn(f"{ov} = ds_read_b32 {lds_ad} {{offset = {stride * 4}}}")
            e.insn(f"{oi} = ds_read_b32 {lds_ad} {{offset = {1024 + stride * 4}}}")
            e.insn(f"{gt} = v_cmp_gt_f32 {ov}, {mv}")
            e.insn(f"{eq} = v_cmp_eq_f32 {ov}, {mv}")
            e.insn(f"{ilt} = v_cmp_lt_u32 {oi}, {mi}")
            e.insn(f"{tie} = s_and_b64 {eq}, {ilt}")
            e.insn(f"{take0} = s_or_b64 {gt}, {tie}")
            e.insn(f"{in_act} = v_cmp_lt_u32 %tid, {c_st}")
            e.insn(f"{take} = s_and_b64 {take0}, {in_act}")
            e.insn(f"{nv} = v_cndmask_b32 {mv}, {ov}, {take}")
            e.insn(f"{ni} = v_cndmask_b32 {mi}, {oi}, {take}")
            e.insn(f"ds_write_b32 {lds_ad}, {nv}")
            e.insn(f"ds_write_b32 {lds_ad}, {ni} {{offset = 1024}}")
            e.insn(f"low.br ^{tag}_rdn_{stride}")
            e.label(f"^{tag}_rdn_{stride}")


def generate(out_path):
    e = Emitter()
    e.emit("// Auto-generated by gen_gumbel_argmax_loom.py — HTR-W1.1 GPU Gumbel-Argmax (gfx1151)")
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()
    e.emit("low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_htr_w11_gumbel_argmax_batch_f32(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %logits_f32: reg<amdgpu.sgpr x2>,")
    e.emit("    %params_buf: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_ids_i32: reg<amdgpu.sgpr x2>,")
    e.emit("    %V: reg<amdgpu.sgpr>,")
    e.emit("    %stride_elems: reg<amdgpu.sgpr>) asm {")
    e.insn("%lds = storage {byte_alignment = 16, byte_length = 2048} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    e.insn("%w_v = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn("%w_s = v_readfirstlane_b32 %w_v")

    as0 = e.s_mov(0, "as0")
    as2 = e.s_mov(2, "as2")
    as5 = e.s_mov(5, "as5")
    as256 = e.s_mov(256, "as256")
    as1024 = e.s_mov(1024, "as1024")
    as4096 = e.s_mov(4096, "as4096")

    av0 = e.v_mov(U32_ZERO, "av0")
    av1 = e.v_mov(1, "av1")
    av_ninf = e.v_mov(U32_NINF, "avninf")
    av_onef = e.v_mov(U32_ONE_F32, "avonef")
    av_maxg = e.v_mov(U32_MAX_GUMBEL, "avmaxg")
    av_V = e.v_mov_copy("%V", "avV")
    av_tidb = e.tmp("avtidb")
    e.insn(f"{av_tidb} = v_lshlrev_b32_src0_inline %tid, 2")
    lds_ad = e.tmp("gldsa")
    e.insn(f"{lds_ad} = v_add_u32 %lds_base, {av_tidb}")

    # Load per-slot 32 B params uniformly via global_load_b32_saddr + readfirstlane
    poff_s = e.tmp("poffs"); poff_v = e.tmp("poffv")
    e.insn(f"{poff_s} = s_lshl_b32 %bx, {as5}")
    e.insn(f"{poff_v} = v_mov_b32_copy {poff_s}")
    p_invt_raw = e.tmp("pinvtr")
    p_slo_v = e.tmp("pslov"); p_shi_v = e.tmp("pshiv")
    p_pos_v = e.tmp("pposv"); p_br_v = e.tmp("pbrv")
    e.insn(f"{p_invt_raw} = global_load_b32_saddr {poff_v}, %params_buf")
    e.insn(f"{p_slo_v} = global_load_b32_saddr {poff_v}, %params_buf {{offset = 4}}")
    e.insn(f"{p_shi_v} = global_load_b32_saddr {poff_v}, %params_buf {{offset = 8}}")
    e.insn(f"{p_pos_v} = global_load_b32_saddr {poff_v}, %params_buf {{offset = 12}}")
    e.insn(f"{p_br_v} = global_load_b32_saddr {poff_v}, %params_buf {{offset = 16}}")

    # Determine greedy mode (inv_t <= 0.0f or NaN) -> inv_t_eff = 1.0f, is_gumbel_s = 0
    is_pos = e.tmp("gpos"); g_flag_v = e.tmp("gflgv"); g_flag_s = e.tmp("gflgs")
    inv_t_eff = e.tmp("ginvt")
    e.insn(f"{is_pos} = v_cmp_gt_f32 {p_invt_raw}, {av0}")
    e.insn(f"{g_flag_v} = v_cndmask_b32 {av0}, {av1}, {is_pos}")
    e.insn(f"{g_flag_s} = v_readfirstlane_b32 {g_flag_v}")
    e.insn(f"{inv_t_eff} = v_cndmask_b32 {av_onef}, {p_invt_raw}, {is_pos}")
    slo_s = e.tmp("pslos"); shi_s = e.tmp("pshis"); pos_s = e.tmp("pposs"); br_s = e.tmp("pbrs")
    e.insn(f"{slo_s} = v_readfirstlane_b32 {p_slo_v}")
    e.insn(f"{shi_s} = v_readfirstlane_b32 {p_shi_v}")
    e.insn(f"{pos_s} = v_readfirstlane_b32 {p_pos_v}")
    e.insn(f"{br_s} = v_readfirstlane_b32 {p_br_v}")
    slo_u = e.v_mov_copy(slo_s, "slou")
    shi_u = e.v_mov_copy(shi_s, "shiu")
    pos_u = e.v_mov_copy(pos_s, "posu")
    br_u = e.v_mov_copy(br_s, "bru")

    # 64-bit row pointer: logits_f32 + bx * stride_elems * 4
    row_b = e.tmp("growb"); rlo = e.tmp("grlo"); rhi = e.tmp("grhi")
    e.insn(f"{row_b} = s_lshl_b32 %stride_elems, {as2}")
    e.insn(f"{rlo} = s_mul_i32 %bx, {row_b}")
    e.insn(f"{rhi} = s_mul_hi_u32 %bx, {row_b}")
    row_ptr = e.ptr_add_s_u64("%logits_f32", rlo, rhi)

    # PASS 1: 4x unrolled coalesced scan for (max_z, max_idx), tie-break lowest
    e.insn(f"low.br ^p1_vec_hdr({as0}: reg<amdgpu.sgpr>, {as0}: reg<amdgpu.sgpr>, {av_ninf}: reg<amdgpu.vgpr>, {av0}: reg<amdgpu.vgpr>)")
    e.label("^p1_vec_hdr(%p1b: reg<amdgpu.sgpr>, %p1bb: reg<amdgpu.sgpr>, %p1bv: reg<amdgpu.vgpr>, %p1bi: reg<amdgpu.vgpr>)")
    p1_nx = e.tmp("p1nx"); p1_ok = e.tmp("p1ok")
    e.insn(f"{p1_nx} = s_add_u32 %p1b, {as1024}")
    e.insn(f"{p1_ok} = s_cmp_le_u32 {p1_nx}, %V")
    e.insn(f"low.cond_br {p1_ok}, ^p1_vec_body, ^p1_tail_ent : reg<amdgpu.scc>")

    e.label("^p1_vec_body")
    p1bbv = e.tmp("p1bbv"); p1ad = e.tmp("p1ad")
    e.insn(f"{p1bbv} = v_mov_b32_copy %p1bb")
    e.insn(f"{p1ad} = v_add_u32 {p1bbv}, {av_tidb}")
    vld = []
    for j in range(4):
        vr = e.tmp(f"p1v{j}")
        of = f" {{offset = {j * 1024}}}" if j else ""
        e.insn(f"{vr} = global_load_b32_saddr {p1ad}, {row_ptr}{of}")
        vld.append(vr)
    p1bv_s = e.tmp("p1bvs"); id0 = e.tmp("p1id0")
    e.insn(f"{p1bv_s} = v_mov_b32_copy %p1b")
    e.insn(f"{id0} = v_add_u32 {p1bv_s}, %tid")
    cv = "%p1bv"; ci = "%p1bi"
    for j in range(4):
        if j == 0:
            idx_j = id0
        else:
            idx_j = e.tmp(f"p1id{j}")
            cj = e.v_mov(j * 256, f"p1cj{j}")
            e.insn(f"{idx_j} = v_add_u32 {id0}, {cj}")
        vz = e.tmp(f"p1vz{j}")
        e.insn(f"{vz} = v_mul_f32 {vld[j]}, {inv_t_eff}")
        gt = e.tmp(f"p1gt{j}"); nv = e.tmp(f"p1nv{j}"); ni = e.tmp(f"p1ni{j}")
        e.insn(f"{gt} = v_cmp_gt_f32 {vz}, {cv}")
        e.insn(f"{nv} = v_cndmask_b32 {cv}, {vz}, {gt}")
        e.insn(f"{ni} = v_cndmask_b32 {ci}, {idx_j}, {gt}")
        cv = nv; ci = ni
    p1bb_n = e.tmp("p1bbn")
    e.insn(f"{p1bb_n} = s_add_u32 %p1bb, {as4096}")
    e.insn(f"low.br ^p1_vec_hdr({p1_nx}: reg<amdgpu.sgpr>, {p1bb_n}: reg<amdgpu.sgpr>, {cv}: reg<amdgpu.vgpr>, {ci}: reg<amdgpu.vgpr>)")

    e.label("^p1_tail_ent")
    e.insn(f"low.br ^p1_tail_hdr(%p1b: reg<amdgpu.sgpr>, %p1bv: reg<amdgpu.vgpr>, %p1bi: reg<amdgpu.vgpr>)")
    e.label("^p1_tail_hdr(%t1b: reg<amdgpu.sgpr>, %t1bv: reg<amdgpu.vgpr>, %t1bi: reg<amdgpu.vgpr>)")
    t1_ok = e.tmp("t1ok")
    e.insn(f"{t1_ok} = s_cmp_lt_u32 %t1b, %V")
    e.insn(f"low.cond_br {t1_ok}, ^p1_tail_body, ^p1_red_ent : reg<amdgpu.scc>")

    e.label("^p1_tail_body")
    t1bv_s = e.tmp("t1bvs"); tidx = e.tmp("t1idx"); tinb = e.tmp("t1inb")
    tsafe = e.tmp("t1sf"); tsafeb = e.tmp("t1sfb"); traw = e.tmp("t1raw")
    tz = e.tmp("t1z"); tval = e.tmp("t1val")
    tgt = e.tmp("t1gt"); tnv = e.tmp("t1nv"); tni = e.tmp("t1ni"); t1bn = e.tmp("t1bn")
    e.insn(f"{t1bv_s} = v_mov_b32_copy %t1b")
    e.insn(f"{tidx} = v_add_u32 {t1bv_s}, %tid")
    e.insn(f"{tinb} = v_cmp_lt_u32 {tidx}, {av_V}")
    e.insn(f"{tsafe} = v_cndmask_b32 {av0}, {tidx}, {tinb}")
    e.insn(f"{tsafeb} = v_lshlrev_b32_src0_inline {tsafe}, 2")
    e.insn(f"{traw} = global_load_b32_saddr {tsafeb}, {row_ptr}")
    e.insn(f"{tz} = v_mul_f32 {traw}, {inv_t_eff}")
    e.insn(f"{tval} = v_cndmask_b32 {av_ninf}, {tz}, {tinb}")
    e.insn(f"{tgt} = v_cmp_gt_f32 {tval}, %t1bv")
    e.insn(f"{tnv} = v_cndmask_b32 %t1bv, {tval}, {tgt}")
    e.insn(f"{tni} = v_cndmask_b32 %t1bi, {tidx}, {tgt}")
    e.insn(f"{t1bn} = s_add_u32 %t1b, {as256}")
    e.insn(f"low.br ^p1_tail_hdr({t1bn}: reg<amdgpu.sgpr>, {tnv}: reg<amdgpu.vgpr>, {tni}: reg<amdgpu.vgpr>)")

    e.label("^p1_red_ent")
    e.insn(f"ds_write_b32 {lds_ad}, %t1bv")
    e.insn(f"ds_write_b32 {lds_ad}, %t1bi {{offset = 1024}}")
    emit_lds_reduce_argmax(e, lds_ad, as0, "r1")

    # Branch: greedy (g_flag_s == 0) writes max_idx and exits immediately!
    is_greedy = e.tmp("isgrdy")
    e.insn(f"{is_greedy} = s_cmp_eq_i32 {g_flag_s}, {as0}")
    e.insn(f"low.cond_br {is_greedy}, ^grdy_store_chk, ^p2_init : reg<amdgpu.scc>")

    e.label("^grdy_store_chk")
    gw0 = e.tmp("gw0")
    e.insn(f"{gw0} = s_cmp_eq_i32 %w_s, {as0}")
    e.insn(f"low.cond_br {gw0}, ^grdy_store, ^exit : reg<amdgpu.scc>")
    e.label("^grdy_store")
    gidx0 = e.tmp("gidx0"); gob_s = e.tmp("gobs"); gob_v = e.tmp("gobv")
    e.insn(f"{gidx0} = ds_read_b32 %lds_base {{offset = 1024}}")
    e.insn(f"{gob_s} = s_lshl_b32 %bx, {as2}")
    e.insn(f"{gob_v} = v_mov_b32_copy {gob_s}")
    e.insn(f"global_store_b32_saddr {gob_v}, {gidx0}, %out_ids_i32")
    e.insn("low.br ^exit")

    # PASS 2: Theorem 4 v2 exact early-skip Gumbel-Max scan (MALL/GL2 hot!)
    e.label("^p2_init")
    consts = {
        "m0": e.v_mov(PHILOX_M0, "cm0"),
        "m1": e.v_mov(PHILOX_M1, "cm1"),
        "w0": e.v_mov(PHILOX_W0, "cw0"),
        "w1": e.v_mov(PHILOX_W1, "cw1"),
        "c3": e.v_mov(PHILOX_C3, "cc3"),
        "u_scale": e.v_mov(U32_U_SCALE, "cusc"),
        "u_bias": e.v_mov(U32_U_BIAS, "cubi"),
        "u_min": e.v_mov(U32_U_MIN, "cumn"),
        "u_max": e.v_mov(U32_U_MAX, "cumx"),
        "neg_ln2": e.v_mov(U32_NEG_LN2, "cnl2"),
        "e_min": e.v_mov(U32_E_MIN, "cemn"),
    }
    e.insn("s_barrier")
    p2_w0 = e.tmp("p2w0")
    e.insn(f"{p2_w0} = s_cmp_eq_i32 %w_s, {as0}")
    e.insn(f"low.cond_br {p2_w0}, ^p2_seed, ^p2_bcast : reg<amdgpu.scc>")
    e.label("^p2_seed")
    maxz_0 = e.tmp("maxz0"); maxi_0 = e.tmp("maxi0")
    e.insn(f"{maxz_0} = ds_read_b32 %lds_base")
    e.insn(f"{maxi_0} = ds_read_b32 %lds_base {{offset = 1024}}")
    g_init = emit_philox_gumbel(e, maxi_0, br_u, pos_u, slo_u, shi_u, consts, tag="gi")
    init_best_0 = e.tmp("ib0")
    e.insn(f"{init_best_0} = v_add_f32 {maxz_0}, {g_init}")
    lane0_m = e.tmp("l0m")
    e.insn(f"{lane0_m} = v_cmp_eq_i32 %tid, {av0}")
    old_ex_s, any_l0 = e.tmp("oex0"), e.tmp("anyl0")
    e.insn(f"{old_ex_s}, {any_l0} = s_and_saveexec_b64 {lane0_m}")
    e.insn(f"ds_write_b32 %lds_base, {init_best_0}")
    e.insn(f"s_mov_b64_exec {old_ex_s}")
    e.insn("low.br ^p2_bcast")

    e.label("^p2_bcast")
    e.insn("s_barrier")
    init_best_v = e.tmp("ibv"); max_idx_v = e.tmp("miv"); cutoff_v = e.tmp("cutv")
    e.insn(f"{init_best_v} = ds_read_b32 %lds_base")
    e.insn(f"{max_idx_v} = ds_read_b32 %lds_base {{offset = 1024}}")
    e.insn(f"{cutoff_v} = v_sub_f32 {init_best_v}, {av_maxg}")

    e.insn(f"low.br ^p2_vec_hdr({as0}: reg<amdgpu.sgpr>, {as0}: reg<amdgpu.sgpr>, {init_best_v}: reg<amdgpu.vgpr>, {max_idx_v}: reg<amdgpu.vgpr>)")
    e.label("^p2_vec_hdr(%p2b: reg<amdgpu.sgpr>, %p2bb: reg<amdgpu.sgpr>, %p2bv: reg<amdgpu.vgpr>, %p2bi: reg<amdgpu.vgpr>)")
    p2_nx = e.tmp("p2nx"); p2_ok = e.tmp("p2ok")
    e.insn(f"{p2_nx} = s_add_u32 %p2b, {as1024}")
    e.insn(f"{p2_ok} = s_cmp_le_u32 {p2_nx}, %V")
    e.insn(f"low.cond_br {p2_ok}, ^p2_vec_body, ^p2_tail_ent : reg<amdgpu.scc>")

    e.label("^p2_vec_body")
    p2bbv = e.tmp("p2bbv"); p2ad = e.tmp("p2ad")
    e.insn(f"{p2bbv} = v_mov_b32_copy %p2bb")
    e.insn(f"{p2ad} = v_add_u32 {p2bbv}, {av_tidb}")
    vld2 = []
    for j in range(4):
        vr = e.tmp(f"p2v{j}")
        of = f" {{offset = {j * 1024}}}" if j else ""
        e.insn(f"{vr} = global_load_b32_saddr {p2ad}, {row_ptr}{of}")
        vld2.append(vr)
    p2bv_s = e.tmp("p2bvs"); id2_0 = e.tmp("p2id0")
    e.insn(f"{p2bv_s} = v_mov_b32_copy %p2b")
    e.insn(f"{id2_0} = v_add_u32 {p2bv_s}, %tid")

    vz2, mgt, idx2 = [], [], []
    for j in range(4):
        if j == 0:
            ij = id2_0
        else:
            ij = e.tmp(f"p2id{j}")
            cj = e.v_mov(j * 256, f"p2cj{j}")
            e.insn(f"{ij} = v_add_u32 {id2_0}, {cj}")
        idx2.append(ij)
        vz = e.tmp(f"p2vz{j}")
        gt = e.tmp(f"p2gt{j}")
        e.insn(f"{vz} = v_mul_f32 {vld2[j]}, {inv_t_eff}")
        e.insn(f"{gt} = v_cmp_gt_f32 {vz}, {cutoff_v}")
        vz2.append(vz); mgt.append(gt)

    or01 = e.tmp("p2or01"); or23 = e.tmp("p2or23"); or_all = e.tmp("p2oral")
    e.insn(f"{or01} = s_or_b64 {mgt[0]}, {mgt[1]}")
    e.insn(f"{or23} = s_or_b64 {mgt[2]}, {mgt[3]}")
    e.insn(f"{or_all} = s_or_b64 {or01}, {or23}")
    oex_w, any_w = e.tmp("p2oexw"), e.tmp("p2anyw")
    e.insn(f"{oex_w}, {any_w} = s_and_saveexec_b64 {or_all}")
    e.insn(f"low.cond_br {any_w}, ^p2_hits, ^p2_miss : reg<amdgpu.scc>")

    e.label("^p2_miss")
    e.insn(f"s_mov_b64_exec {oex_w}")
    p2bb_nm = e.tmp("p2bbnm")
    e.insn(f"{p2bb_nm} = s_add_u32 %p2bb, {as4096}")
    e.insn(f"low.br ^p2_vec_hdr({p2_nx}: reg<amdgpu.sgpr>, {p2bb_nm}: reg<amdgpu.sgpr>, %p2bv: reg<amdgpu.vgpr>, %p2bi: reg<amdgpu.vgpr>)")

    e.label("^p2_hits")
    e.insn(f"s_mov_b64_exec {oex_w}")
    cv2 = "%p2bv"; ci2 = "%p2bi"
    for j in range(4):
        oex_j, any_j = e.tmp(f"p2oex{j}"), e.tmp(f"p2any{j}")
        e.insn(f"{oex_j}, {any_j} = s_and_saveexec_b64 {mgt[j]}")
        e.insn(f"low.cond_br {any_j}, ^p2_hj_{j}, ^p2_mj_{j} : reg<amdgpu.scc>")
        e.label(f"^p2_hj_{j}")
        gj = emit_philox_gumbel(e, idx2[j], br_u, pos_u, slo_u, shi_u, consts, tag=f"pj{j}")
        scj = e.tmp(f"p2sc{j}")
        e.insn(f"{scj} = v_add_f32 {vz2[j]}, {gj}")
        e.insn(f"s_mov_b64_exec {oex_j}")
        e.insn(f"low.br ^p2_mg_{j}({scj}: reg<amdgpu.vgpr>)")
        e.label(f"^p2_mj_{j}")
        e.insn(f"s_mov_b64_exec {oex_j}")
        e.insn(f"low.br ^p2_mg_{j}({av_ninf}: reg<amdgpu.vgpr>)")
        e.label(f"^p2_mg_{j}(%scmg_{j}: reg<amdgpu.vgpr>)")
        hgt = e.tmp(f"p2hgt{j}"); heq = e.tmp(f"p2heq{j}"); hilt = e.tmp(f"p2hil{j}")
        htie = e.tmp(f"p2hti{j}"); htk0 = e.tmp(f"p2ht0_{j}"); htk = e.tmp(f"p2htk{j}")
        nv2 = e.tmp(f"p2nv{j}"); ni2 = e.tmp(f"p2ni{j}")
        e.insn(f"{hgt} = v_cmp_gt_f32 %scmg_{j}, {cv2}")
        e.insn(f"{heq} = v_cmp_eq_f32 %scmg_{j}, {cv2}")
        e.insn(f"{hilt} = v_cmp_lt_u32 {idx2[j]}, {ci2}")
        e.insn(f"{htie} = s_and_b64 {heq}, {hilt}")
        e.insn(f"{htk0} = s_or_b64 {hgt}, {htie}")
        e.insn(f"{htk} = s_and_b64 {mgt[j]}, {htk0}")
        e.insn(f"{nv2} = v_cndmask_b32 {cv2}, %scmg_{j}, {htk}")
        e.insn(f"{ni2} = v_cndmask_b32 {ci2}, {idx2[j]}, {htk}")
        cv2 = nv2; ci2 = ni2
    p2bb_nh = e.tmp("p2bbnh")
    e.insn(f"{p2bb_nh} = s_add_u32 %p2bb, {as4096}")
    e.insn(f"low.br ^p2_vec_hdr({p2_nx}: reg<amdgpu.sgpr>, {p2bb_nh}: reg<amdgpu.sgpr>, {cv2}: reg<amdgpu.vgpr>, {ci2}: reg<amdgpu.vgpr>)")

    e.label("^p2_tail_ent")
    e.insn(f"low.br ^p2_tail_hdr(%p2b: reg<amdgpu.sgpr>, %p2bv: reg<amdgpu.vgpr>, %p2bi: reg<amdgpu.vgpr>)")
    e.label("^p2_tail_hdr(%t2b: reg<amdgpu.sgpr>, %t2bv: reg<amdgpu.vgpr>, %t2bi: reg<amdgpu.vgpr>)")
    t2_ok = e.tmp("t2ok")
    e.insn(f"{t2_ok} = s_cmp_lt_u32 %t2b, %V")
    e.insn(f"low.cond_br {t2_ok}, ^p2_tail_body, ^p2_red_ent : reg<amdgpu.scc>")

    e.label("^p2_tail_body")
    t2bvs = e.tmp("t2bvs"); t2idx = e.tmp("t2idx"); t2inb = e.tmp("t2inb")
    t2sf = e.tmp("t2sf"); t2sfb = e.tmp("t2sfb"); t2raw = e.tmp("t2raw")
    t2z = e.tmp("t2z"); t2val = e.tmp("t2val"); t2gt = e.tmp("t2gt")
    e.insn(f"{t2bvs} = v_mov_b32_copy %t2b")
    e.insn(f"{t2idx} = v_add_u32 {t2bvs}, %tid")
    e.insn(f"{t2inb} = v_cmp_lt_u32 {t2idx}, {av_V}")
    e.insn(f"{t2sf} = v_cndmask_b32 {av0}, {t2idx}, {t2inb}")
    e.insn(f"{t2sfb} = v_lshlrev_b32_src0_inline {t2sf}, 2")
    e.insn(f"{t2raw} = global_load_b32_saddr {t2sfb}, {row_ptr}")
    e.insn(f"{t2z} = v_mul_f32 {t2raw}, {inv_t_eff}")
    e.insn(f"{t2val} = v_cndmask_b32 {av_ninf}, {t2z}, {t2inb}")
    e.insn(f"{t2gt} = v_cmp_gt_f32 {t2val}, {cutoff_v}")
    oex_t, any_t = e.tmp("t2oex"), e.tmp("t2any")
    e.insn(f"{oex_t}, {any_t} = s_and_saveexec_b64 {t2gt}")
    e.insn(f"low.cond_br {any_t}, ^p2_thit, ^p2_tmiss : reg<amdgpu.scc>")
    e.label("^p2_thit")
    gt2 = emit_philox_gumbel(e, t2idx, br_u, pos_u, slo_u, shi_u, consts, tag="pt")
    sct = e.tmp("t2sc")
    e.insn(f"{sct} = v_add_f32 {t2val}, {gt2}")
    e.insn(f"s_mov_b64_exec {oex_t}")
    e.insn(f"low.br ^p2_tmg({sct}: reg<amdgpu.vgpr>)")
    e.label("^p2_tmiss")
    e.insn(f"s_mov_b64_exec {oex_t}")
    e.insn(f"low.br ^p2_tmg({av_ninf}: reg<amdgpu.vgpr>)")
    e.label("^p2_tmg(%t2scmg: reg<amdgpu.vgpr>)")
    thgt = e.tmp("t2hgt"); theq = e.tmp("t2heq"); thilt = e.tmp("t2hil")
    thtie = e.tmp("t2hti"); thtk0 = e.tmp("t2ht0"); thtk = e.tmp("t2htk")
    t2nv = e.tmp("t2nv"); t2ni = e.tmp("t2ni"); t2bn = e.tmp("t2bn")
    e.insn(f"{thgt} = v_cmp_gt_f32 %t2scmg, %t2bv")
    e.insn(f"{theq} = v_cmp_eq_f32 %t2scmg, %t2bv")
    e.insn(f"{thilt} = v_cmp_lt_u32 {t2idx}, %t2bi")
    e.insn(f"{thtie} = s_and_b64 {theq}, {thilt}")
    e.insn(f"{thtk0} = s_or_b64 {thgt}, {thtie}")
    e.insn(f"{thtk} = s_and_b64 {t2gt}, {thtk0}")
    e.insn(f"{t2nv} = v_cndmask_b32 %t2bv, %t2scmg, {thtk}")
    e.insn(f"{t2ni} = v_cndmask_b32 %t2bi, {t2idx}, {thtk}")
    e.insn(f"{t2bn} = s_add_u32 %t2b, {as256}")
    e.insn(f"low.br ^p2_tail_hdr({t2bn}: reg<amdgpu.sgpr>, {t2nv}: reg<amdgpu.vgpr>, {t2ni}: reg<amdgpu.vgpr>)")

    e.label("^p2_red_ent")
    e.insn(f"ds_write_b32 {lds_ad}, %t2bv")
    e.insn(f"ds_write_b32 {lds_ad}, %t2bi {{offset = 1024}}")
    emit_lds_reduce_argmax(e, lds_ad, as0, "r2")

    fw0 = e.tmp("fw0")
    e.insn(f"{fw0} = s_cmp_eq_i32 %w_s, {as0}")
    e.insn(f"low.cond_br {fw0}, ^fstore, ^exit : reg<amdgpu.scc>")
    e.label("^fstore")
    fidx0 = e.tmp("fidx0"); fob_s = e.tmp("fobs"); fob_v = e.tmp("fobv")
    e.insn(f"{fidx0} = ds_read_b32 %lds_base {{offset = 1024}}")
    e.insn(f"{fob_s} = s_lshl_b32 %bx, {as2}")
    e.insn(f"{fob_v} = v_mov_b32_copy {fob_s}")
    e.insn(f"global_store_b32_saddr {fob_v}, {fidx0}, %out_ids_i32")
    e.insn("low.br ^exit")

    e.label("^exit")
    e.insn("return")
    e.emit("}")
    e.emit()
    e.emit('kernel.def export("htr_w11_gumbel_argmax_batch_f32") @htr_w11_gumbel_argmax_batch_f32(%gx: index) {')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%logits_f32: buffer, %params_buf: buffer, %out_ids_i32: buffer, %V: i32, %stride_elems: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit("  low.invoke @w_htr_w11_gumbel_argmax_batch_f32(%tv, %bx32, %logits_f32, %params_buf, %out_ids_i32, %V, %stride_elems)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()

    with open(out_path, "w") as f:
        f.write(e.text())
    print(f"Wrote {out_path} ({len(e.lines)} lines)")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "kernels/htr_w11_gumbel_argmax.loom"
    generate(out)
