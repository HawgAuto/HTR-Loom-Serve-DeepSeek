#!/usr/bin/env python3
"""Generate Loom Low-IR kernels for DeepSeek-V4.1-Flash prefill (gfx1151, Wave32, vgpr <= 96):
  1. dsv41_mhc_post_mixes_prefill_loom_bf16  (exact drop-in ABI for k_mhc_post_mixes_prefill_nt_bf16)
  2. dsv41_mhc_post_mixes_prefill_loom_f32   (exact drop-in ABI for k_mhc_post_mixes_prefill_nt_f32)
  3. dsv41_sparse_attn_prefill_loom          (pure BF16 WMMA sparse attn, rope_dim=0, early -1 skip)
"""
import struct
import sys


def f32_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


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

    def s_mul_u64_u32(self, a_lo, a_hi, b, tag="m"):
        lo = self.tmp(f"{tag}lo")
        h0 = self.tmp(f"{tag}h0")
        h1 = self.tmp(f"{tag}h1")
        hi = self.tmp(f"{tag}hi")
        self.insn(f"{lo} = s_mul_i32 {a_lo}, {b}")
        self.insn(f"{h0} = s_mul_hi_u32 {a_lo}, {b}")
        self.insn(f"{h1} = s_mul_i32 {a_hi}, {b}")
        self.insn(f"{hi} = s_add_u32 {h0}, {h1}")
        return lo, hi

    def bf16_to_f32_lo(self, pk_u32, tag="bl"):
        r = self.tmp(tag)
        self.insn(f"{r} = v_lshlrev_b32_src0_inline {pk_u32}, 16")
        return r

    def bf16_to_f32_hi(self, pk_u32, c_ffff0000, tag="bh"):
        r = self.tmp(tag)
        self.insn(f"{r} = v_and_b32 {c_ffff0000}, {pk_u32}")
        return r

    def f32_to_bf16_rne_u32(self, a, c_7fff):
        al = self.tmp("al")
        ab = self.tmp("ab")
        a0 = self.tmp("a0")
        ar = self.tmp("ar")
        self.insn(f"{al} = v_lshrrev_b32_src0_inline {a}, 16")
        self.insn(f"{ab} = v_and_b32_src0_inline {al}, 1")
        self.insn(f"{a0} = v_add_u32 {a}, {c_7fff}")
        self.insn(f"{ar} = v_add_u32 {a0}, {ab}")
        return ar

    def pack_bf16x2_rne(self, a, b, c_7fff, sel_7632):
        ar = self.f32_to_bf16_rne_u32(a, c_7fff)
        br = self.f32_to_bf16_rne_u32(b, c_7fff)
        pk = self.tmp("pk")
        self.insn(f"{pk} = v_perm_b32 {br}, {ar}, {sel_7632}")
        return pk

    def zero_acc8(self, tag="zacc"):
        zs = [self.v_mov(0, f"{tag}e{i}") for i in range(8)]
        acc = self.tmp(tag)
        self.insn(
            f"{acc} = concat({', '.join(zs)}) : "
            f"({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>"
        )
        return acc

    def unpack_nvfp4_8_to_bf16x2(self, pk_w, h_hi, h_lo, l_hi, l_lo, sgn_mask, c_07, c_08, c_sel0, c_sel1, tag="u"):
        """Unpack 1x u32 (8 E2M1 nibbles) -> 4x u32 (8 BF16x2 packed) matching DeepStrix unpack_nvfp4_16_e4m3_v2."""
        od = self.tmp(f"{tag}od")
        n03 = self.tmp(f"{tag}n0")
        n47 = self.tmp(f"{tag}n4")
        self.insn(f"{od} = v_lshrrev_b32_src0_inline {pk_w}, 4")
        self.insn(f"{n03} = v_perm_b32 {od}, {pk_w}, {c_sel0}")
        self.insn(f"{n47} = v_perm_b32 {od}, {pk_w}, {c_sel1}")

        def do_quad(nq, qtag):
            m = self.tmp(f"{qtag}m")
            sb = self.tmp(f"{qtag}sb")
            sbs = self.tmp(f"{qtag}sbs")
            sg = self.tmp(f"{qtag}sg")
            hraw = self.tmp(f"{qtag}hr")
            hi = self.tmp(f"{qtag}hi")
            lo = self.tmp(f"{qtag}lo")
            p0 = self.tmp(f"{qtag}p0")
            p1 = self.tmp(f"{qtag}p1")
            self.insn(f"{m} = v_and_b32 {c_07}, {nq}")
            self.insn(f"{sb} = v_and_b32 {c_08}, {nq}")
            self.insn(f"{sbs} = v_lshlrev_b32_src0_inline {sb}, 4")
            self.insn(f"{sg} = v_and_b32 {sbs}, {sgn_mask}")
            self.insn(f"{hraw} = v_perm_b32 {h_hi}, {h_lo}, {m}")
            self.insn(f"{hi} = v_or_b32 {hraw}, {sg}")
            self.insn(f"{lo} = v_perm_b32 {l_hi}, {l_lo}, {m}")
            self.insn(f"{p0} = v_perm_b32 {hi}, {lo}, {c_sel0}")
            self.insn(f"{p1} = v_perm_b32 {hi}, {lo}, {c_sel1}")
            return p0, p1

        p0, p1 = do_quad(n03, f"{tag}q0")
        p2, p3 = do_quad(n47, f"{tag}q1")
        return [p0, p1, p2, p3]

    def build_nvfp4_e4m3_tables(self, sf_u8, c_7f, c_78, c_3c00, c_inv512, c_7fff, tag="nt"):
        """Compute exact E4M3FN scale -> 4 BF16 lookup words (h_hi, h_lo, l_hi, l_lo, sgn_mask)."""
        c_zero = self.v_mov(0, f"{tag}z")
        sf_body = self.tmp(f"{tag}b")
        sf_nsh = self.tmp(f"{tag}ns")
        sf_nrm = self.tmp(f"{tag}nm")
        sf_si = self.tmp(f"{tag}si")
        sf_sf = self.tmp(f"{tag}sf")
        sf_sub = self.tmp(f"{tag}sb")
        sf_enz = self.tmp(f"{tag}ez")
        sf_isn = self.tmp(f"{tag}iz")
        sf_f32 = self.tmp(f"{tag}f")
        self.insn(f"{sf_body} = v_and_b32 {c_7f}, {sf_u8}")
        self.insn(f"{sf_nsh} = v_lshlrev_b32_src0_inline {sf_body}, 20")
        self.insn(f"{sf_nrm} = v_add_u32 {c_3c00}, {sf_nsh}")
        self.insn(f"{sf_si} = v_and_b32_src0_inline {sf_body}, 7")
        self.insn(f"{sf_sf} = v_cvt_f32_u32 {sf_si}")
        self.insn(f"{sf_sub} = v_mul_f32 {c_inv512}, {sf_sf}")
        self.insn(f"{sf_enz} = v_and_b32 {c_78}, {sf_body}")
        self.insn(f"{sf_isn} = v_cmp_ne_i32 {sf_enz}, {c_zero}")
        self.insn(f"{sf_f32} = v_cndmask_b32 {sf_sub}, {sf_nrm}, {sf_isn}")

        # nz = (sf > 0.0f) ? 0xffff : 0 ; sgn_mask = (sf > 0.0f) ? 0x80808080 : 0
        sf_pos = self.tmp(f"{tag}pos")
        c_ffff = self.v_mov(0xFFFF, f"{tag}ff")
        c_8080 = self.v_mov(0x80808080, f"{tag}s8")
        nz = self.tmp(f"{tag}nz")
        sgn_mask = self.tmp(f"{tag}sm")
        self.insn(f"{sf_pos} = v_cmp_gt_f32 {sf_f32}, {c_zero}")
        self.insn(f"{nz} = v_cndmask_b32 {c_zero}, {c_ffff}, {sf_pos}")
        self.insn(f"{sgn_mask} = v_cndmask_b32 {c_zero}, {c_8080}, {sf_pos}")

        c_1p5 = self.v_mov(f32_u32(1.5), f"{tag}15")
        sf15 = self.tmp(f"{tag}f15")
        self.insn(f"{sf15} = v_mul_f32 {sf_f32}, {c_1p5}")
        u1r = self.f32_to_bf16_rne_u32(sf_f32, c_7fff)
        u15r = self.f32_to_bf16_rne_u32(sf15, c_7fff)
        u1s = self.tmp(f"{tag}u1s")
        u15s = self.tmp(f"{tag}u15s")
        u1 = self.tmp(f"{tag}u1")
        u15 = self.tmp(f"{tag}u15")
        self.insn(f"{u1s} = v_lshrrev_b32_src0_inline {u1r}, 16")
        self.insn(f"{u15s} = v_lshrrev_b32_src0_inline {u15r}, 16")
        self.insn(f"{u1} = v_and_b32 {u1s}, {nz}")
        self.insn(f"{u15} = v_and_b32 {u15s}, {nz}")

        c_80 = self.v_mov(0x0080, f"{tag}c80")
        c_100 = self.v_mov(0x0100, f"{tag}c100")

        def add_m(base, off_v, sub=False, mtag="m"):
            t = self.tmp(mtag)
            r = self.tmp(f"{mtag}n")
            if sub:
                self.insn(f"{t} = v_sub_nc_u32 {base}, {off_v}")
            else:
                self.insn(f"{t} = v_add_u32 {base}, {off_v}")
            self.insn(f"{r} = v_and_b32 {t}, {nz}")
            return r

        m1 = add_m(u1, c_80, sub=True, mtag=f"{tag}m1")
        m4 = add_m(u1, c_80, sub=False, mtag=f"{tag}m4")
        m5 = add_m(u15, c_80, sub=False, mtag=f"{tag}m5")
        m6 = add_m(u1, c_100, sub=False, mtag=f"{tag}m6")
        m7 = add_m(u15, c_100, sub=False, mtag=f"{tag}m7")

        c_hi_sel = self.v_mov(0x07050301, f"{tag}hsel")
        c_lo_sel = self.v_mov(0x06040200, f"{tag}lsel")

        def pack_pair(a, b, ptag):
            bs = self.tmp(f"{ptag}s")
            r = self.tmp(f"{ptag}p")
            self.insn(f"{bs} = v_lshlrev_b32_src0_inline {b}, 16")
            self.insn(f"{r} = v_or_b32 {a}, {bs}")
            return r

        lo01 = pack_pair(c_zero, m1, f"{tag}lo01")
        lo23 = pack_pair(u1, u15, f"{tag}lo23")
        hi01 = pack_pair(m4, m5, f"{tag}hi01")
        hi23 = pack_pair(m6, m7, f"{tag}hi23")

        h_lo = self.tmp(f"{tag}hlo")
        l_lo = self.tmp(f"{tag}llo")
        h_hi = self.tmp(f"{tag}hhi")
        l_hi = self.tmp(f"{tag}lhi")
        self.insn(f"{h_lo} = v_perm_b32 {lo23}, {lo01}, {c_hi_sel}")
        self.insn(f"{l_lo} = v_perm_b32 {lo23}, {lo01}, {c_lo_sel}")
        self.insn(f"{h_hi} = v_perm_b32 {hi23}, {hi01}, {c_hi_sel}")
        self.insn(f"{l_hi} = v_perm_b32 {hi23}, {hi01}, {c_lo_sel}")
        return h_hi, h_lo, l_hi, l_lo, sgn_mask


def emit_mhc_post_mixes_prefill(e: Emitter, sub_is_f32: bool):
    name = "dsv41_mhc_post_mixes_prefill_loom_f32" if sub_is_f32 else "dsv41_mhc_post_mixes_prefill_loom_bf16"
    wname = f"w_{name}"

    # LDS layout (11,520 B total = 11.25 KiB <= 16 KiB):
    #   offset     0.. 9215: s_x[4][16][72] BF16 (row stride = 144 B = 36 dw, 16B aligned, conflict-free!)
    #                        [aliased in epilogue with s_mix[2][4][16][16] F32 = 8,192 B at offset 0!]
    #   offset  9216.. 9471: s_post[16][4] F32   (256 B)
    #   offset  9472..10495: s_comb[16][16] F32  (1,024 B)
    #   offset 10496..11519: s_ss[16][16] F32    (1,024 B)
    LDS_BYTES = 11520
    OFF_POST = 9216
    OFF_COMB = 9472
    OFF_SS = 10496
    SX_STREAM_BYTES = 16 * 144  # 2304
    SX_ROW_BYTES = 144          # 72 BF16 = 36 dwords

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %out_h: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_mix: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_ss: reg<amdgpu.sgpr x2>,")
    e.emit("    %sub: reg<amdgpu.sgpr x2>,")
    e.emit("    %res: reg<amdgpu.sgpr x2>,")
    e.emit("    %cur_post: reg<amdgpu.sgpr x2>,")
    e.emit("    %cur_comb: reg<amdgpu.sgpr x2>,")
    e.emit("    %hc_fn: reg<amdgpu.sgpr x2>,")
    e.emit("    %T: reg<amdgpu.sgpr>,")
    e.emit("    %D: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    s_0 = e.s_mov(0, "s0")
    s_1 = e.s_mov(1, "s1")
    s_2 = e.s_mov(2, "s2")
    s_3 = e.s_mov(3, "s3")
    s_4 = e.s_mov(4, "s4")
    s_16 = e.s_mov(16, "s16")
    s_64 = e.s_mov(64, "s64")

    w_v = e.tmp("wv"); w_s = e.tmp("ws")
    lane = e.tmp("ln"); lane16 = e.tmp("l16"); l_half = e.tmp("lh")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")
    e.insn(f"{lane16} = v_and_b32_src0_inline %tid, 15")
    e.insn(f"{l_half} = v_lshrrev_b32_src0_inline {lane}, 4")

    n_grp_s = e.tmp("ng"); s_grp_s = e.tmp("sg")
    e.insn(f"{n_grp_s} = s_lshr_b32 {w_s}, {s_2}")
    e.insn(f"{s_grp_s} = s_and_b32 {w_s}, {s_3}")

    t0_s = e.tmp("t0")
    e.insn(f"{t0_s} = s_lshl_b32 %bx, {s_4}")
    sk_s = "%by"

    tr = e.tmp("tr"); tc = e.tmp("tc")
    e.insn(f"{tr} = v_lshrrev_b32_src0_inline %tid, 4")
    e.insn(f"{tc} = v_and_b32_src0_inline %tid, 15")

    c_zero_v = e.v_mov(0, "czv")
    T_v = e.v_mov_copy("%T", "Tv")
    t0_v = e.v_mov_copy(t0_s, "t0v")

    # Load s_post[16][4] (waves 0, 1: tid < 64)
    w_lt2 = e.tmp("wlt2")
    e.insn(f"{w_lt2} = s_cmp_lt_i32 {w_s}, {s_2}")
    e.insn(f"low.cond_br {w_lt2}, ^ld_post, ^ld_comb : reg<amdgpu.scc>")
    e.label("^ld_post")
    p_ti = e.tmp("pti"); p_gt = e.tmp("pgt"); p_ok = e.tmp("pok")
    p_safe_t = e.tmp("pst"); p_c = e.tmp("pc"); p_sh = e.tmp("psh")
    p_idx = e.tmp("pidx"); p_off = e.tmp("poff")
    p_val_g = e.tmp("pvg"); p_val = e.tmp("pv")
    e.insn(f"{p_ti} = v_lshrrev_b32_src0_inline %tid, 2")
    e.insn(f"{p_gt} = v_add_u32 {t0_v}, {p_ti}")
    e.insn(f"{p_ok} = v_cmp_lt_u32 {p_gt}, {T_v}")
    e.insn(f"{p_safe_t} = v_cndmask_b32 {c_zero_v}, {p_gt}, {p_ok}")
    e.insn(f"{p_c} = v_and_b32_src0_inline %tid, 3")
    e.insn(f"{p_sh} = v_lshlrev_b32_src0_inline {p_safe_t}, 2")
    e.insn(f"{p_idx} = v_add_u32 {p_sh}, {p_c}")
    e.insn(f"{p_off} = v_lshlrev_b32_src0_inline {p_idx}, 2")
    e.insn(f"{p_val_g} = global_load_b32_saddr {p_off}, %cur_post")
    e.insn(f"{p_val} = v_cndmask_b32 {c_zero_v}, {p_val_g}, {p_ok}")
    p_lds_off = e.tmp("plds"); p_lds_ad = e.tmp("pldsa")
    e.insn(f"{p_lds_off} = v_lshlrev_b32_src0_inline %tid, 2")
    e.insn(f"{p_lds_ad} = v_add_u32 %lds_base, {p_lds_off}")
    e.insn(f"ds_write_b32 {p_lds_ad}, {p_val} {{offset = {OFF_POST}}}")
    e.insn("low.br ^ld_comb")

    # Load s_comb[16][16] (all 256 threads)
    e.label("^ld_comb")
    gt_me = e.tmp("gtme"); t_valid = e.tmp("tvld"); t_safe = e.tmp("tsf")
    e.insn(f"{gt_me} = v_add_u32 {t0_v}, {tr}")
    e.insn(f"{t_valid} = v_cmp_lt_u32 {gt_me}, {T_v}")
    e.insn(f"{t_safe} = v_cndmask_b32 {c_zero_v}, {gt_me}, {t_valid}")
    c_sh = e.tmp("csh"); c_idx = e.tmp("cidx"); c_off = e.tmp("coff")
    c_val_g = e.tmp("cvg"); c_val = e.tmp("cv")
    e.insn(f"{c_sh} = v_lshlrev_b32_src0_inline {t_safe}, 4")
    e.insn(f"{c_idx} = v_add_u32 {c_sh}, {tc}")
    e.insn(f"{c_off} = v_lshlrev_b32_src0_inline {c_idx}, 2")
    e.insn(f"{c_val_g} = global_load_b32_saddr {c_off}, %cur_comb")
    e.insn(f"{c_val} = v_cndmask_b32 {c_zero_v}, {c_val_g}, {t_valid}")
    cm_lds_off = e.tmp("cmlo"); cm_lds_ad = e.tmp("cmla")
    e.insn(f"{cm_lds_off} = v_lshlrev_b32_src0_inline %tid, 2")
    e.insn(f"{cm_lds_ad} = v_add_u32 %lds_base, {cm_lds_off}")
    e.insn(f"ds_write_b32 {cm_lds_ad}, {c_val} {{offset = {OFF_COMB}}}")
    e.insn("s_barrier")

    # Loop bounds & strides
    d_chunk_s = e.tmp("dch"); d0_s = e.tmp("d0"); d1_s = e.tmp("d1")
    e.insn(f"{d_chunk_s} = s_lshr_b32 %D, {s_3}")
    e.insn(f"{d0_s} = s_mul_i32 {sk_s}, {d_chunk_s}")
    e.insn(f"{d1_s} = s_add_u32 {d0_s}, {d_chunk_s}")

    D_b_s = e.tmp("Db"); total_k_b_s = e.tmp("tkb")
    e.insn(f"{D_b_s} = s_lshl_b32 %D, {s_1}")
    e.insn(f"{total_k_b_s} = s_lshl_b32 %D, {s_3}")

    tk_t0_l = e.tmp("tktl"); tk_t0_h = e.tmp("tkth")
    e.insn(f"{tk_t0_l} = s_mul_i32 {t0_s}, {total_k_b_s}")
    e.insn(f"{tk_t0_h} = s_mul_hi_u32 {t0_s}, {total_k_b_s}")
    res_tile_ptr = e.ptr_add_s_u64("%res", tk_t0_l, tk_t0_h)
    out_tile_ptr = e.ptr_add_s_u64("%out_h", tk_t0_l, tk_t0_h)

    sub_elem_shift = s_2 if sub_is_f32 else s_1
    sub_row_b_s = e.tmp("subrb")
    e.insn(f"{sub_row_b_s} = s_lshl_b32 %D, {sub_elem_shift}")
    sb_t0_l = e.tmp("sbtl"); sb_t0_h = e.tmp("sbth")
    e.insn(f"{sb_t0_l} = s_mul_i32 {t0_s}, {sub_row_b_s}")
    e.insn(f"{sb_t0_h} = s_mul_hi_u32 {t0_s}, {sub_row_b_s}")
    sub_tile_ptr = e.ptr_add_s_u64("%sub", sb_t0_l, sb_t0_h)

    tk_b_v = e.v_mov_copy(total_k_b_s, "tkbv")
    sub_rb_v = e.v_mov_copy(sub_row_b_s, "srbv")
    D_b_v = e.v_mov_copy(D_b_s, "Dbv")
    tr_safe = e.tmp("trs")
    e.insn(f"{tr_safe} = v_cndmask_b32 {c_zero_v}, {tr}, {t_valid}")
    res_row_off = e.tmp("rro"); sub_row_off = e.tmp("sro")
    tc_x8 = e.tmp("tcx8")
    e.insn(f"{res_row_off} = v_mul_lo_u32 {tr_safe}, {tk_b_v}")
    e.insn(f"{sub_row_off} = v_mul_lo_u32 {tr_safe}, {sub_rb_v}")
    e.insn(f"{tc_x8} = v_lshlrev_b32_src0_inline {tc}, 3")
    if sub_is_f32:
        tc_sub_off = e.tmp("tcso")
        e.insn(f"{tc_sub_off} = v_lshlrev_b32_src0_inline {tc}, 4")
    else:
        tc_sub_off = tc_x8
    res_base_v = e.tmp("rbv"); sub_base_v = e.tmp("sbv")
    e.insn(f"{res_base_v} = v_add_u32 {res_row_off}, {tc_x8}")
    e.insn(f"{sub_base_v} = v_add_u32 {sub_row_off}, {tc_sub_off}")

    # hc_fn base pointer for (n_grp, s_grp, lane16)
    sg_db_s = e.tmp("sgdb")
    e.insn(f"{sg_db_s} = s_mul_i32 {s_grp_s}, {D_b_s}")
    hc_s_ptr = e.ptr_add_s_u64("%hc_fn", sg_db_s)
    ng16_s = e.tmp("ng16")
    e.insn(f"{ng16_s} = s_lshl_b32 {n_grp_s}, {s_4}")
    ng16_v = e.v_mov_copy(ng16_s, "ng16v")
    r_raw = e.tmp("rraw"); c_24_v = e.v_mov(24, "c24v")
    r_valid = e.tmp("rvld"); r_safe = e.tmp("rsf")
    e.insn(f"{r_raw} = v_add_u32 {ng16_v}, {lane16}")
    e.insn(f"{r_valid} = v_cmp_lt_u32 {r_raw}, {c_24_v}")
    e.insn(f"{r_safe} = v_cndmask_b32 {c_zero_v}, {r_raw}, {r_valid}")
    hc_lane_off = e.tmp("hclo")
    e.insn(f"{hc_lane_off} = v_mul_lo_u32 {r_safe}, {tk_b_v}")

    # s_x write & read addresses
    c_144_v = e.v_mov(SX_ROW_BYTES, "c144")
    tr_144 = e.tmp("tr144"); sx_wr_off = e.tmp("sxwo"); sx_wr_ad = e.tmp("sxwa")
    e.insn(f"{tr_144} = v_mul_lo_u32 {tr}, {c_144_v}")
    e.insn(f"{sx_wr_off} = v_add_u32 {tr_144}, {tc_x8}")
    e.insn(f"{sx_wr_ad} = v_add_u32 %lds_base, {sx_wr_off}")

    s_2304 = e.s_mov(SX_STREAM_BYTES, "s2304")
    sx_sg_s = e.tmp("sxsg")
    e.insn(f"{sx_sg_s} = s_mul_i32 {s_grp_s}, {s_2304}")
    sx_sg_v = e.v_mov_copy(sx_sg_s, "sxsgv")
    l16_144 = e.tmp("l16_144"); sx_rd_t = e.tmp("sxrt"); sx_rd_ad = e.tmp("sxra")
    e.insn(f"{l16_144} = v_mul_lo_u32 {lane16}, {c_144_v}")
    e.insn(f"{sx_rd_t} = v_add_u32 {sx_sg_v}, {l16_144}")
    e.insn(f"{sx_rd_ad} = v_add_u32 %lds_base, {sx_rd_t}")

    tr_x16 = e.tmp("trx16"); tr_x64 = e.tmp("trx64")
    post_rd_ad = e.tmp("prda"); comb_rd_ad = e.tmp("crda")
    e.insn(f"{tr_x16} = v_lshlrev_b32_src0_inline {tr}, 4")
    e.insn(f"{tr_x64} = v_lshlrev_b32_src0_inline {tr}, 6")
    e.insn(f"{post_rd_ad} = v_add_u32 %lds_base, {tr_x16}")
    e.insn(f"{comb_rd_ad} = v_add_u32 %lds_base, {tr_x64}")

    c_7fff = e.v_mov(0x7FFF, "c7fff")
    c_ffff0000 = e.v_mov(0xFFFF0000, "cf0000")
    sel_7632 = e.v_mov(0x07060302, "s7632")

    acc_init = e.zero_acc8("ai")
    ss_init = e.v_mov(0, "ssi")

    # Loop: for (d = d0; d < d1; d += 64)
    e.insn(f"low.br ^mhcl_hdr({d0_s}: reg<amdgpu.sgpr>, {ss_init}: reg<amdgpu.vgpr>, {acc_init}: reg<amdgpu.vgpr x8>)")
    e.label("^mhcl_hdr(%d_s: reg<amdgpu.sgpr>, %ss_cur: reg<amdgpu.vgpr>, %acc_cur: reg<amdgpu.vgpr x8>)")
    d_ok = e.tmp("dok")
    e.insn(f"{d_ok} = s_cmp_lt_i32 %d_s, {d1_s}")
    e.insn(f"low.cond_br {d_ok}, ^mhcl_body, ^mhcl_done : reg<amdgpu.scc>")

    e.label("^mhcl_body")
    d_b_s = e.tmp("dbs")
    e.insn(f"{d_b_s} = s_lshl_b32 %d_s, {s_1}")
    d_b_v = e.v_mov_copy(d_b_s, "dbv")

    w_x2_s = e.tmp("wx2"); w_t0_s = e.tmp("wt0"); wt0_ok = e.tmp("wt0ok")
    e.insn(f"{w_x2_s} = s_lshl_b32 {w_s}, {s_1}")
    e.insn(f"{w_t0_s} = s_add_u32 {t0_s}, {w_x2_s}")
    e.insn(f"{wt0_ok} = s_cmp_lt_i32 {w_t0_s}, %T")
    e.insn(f"low.cond_br {wt0_ok}, ^mhcl_post, ^mhcl_zsx : reg<amdgpu.scc>")

    e.label("^mhcl_zsx")
    z64 = e.tmp("z64")
    e.insn(f"{z64} = concat({c_zero_v}, {c_zero_v}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
    for s in range(4):
        e.insn(f"ds_write_b64 {sx_wr_ad}, {z64} {{offset = {s * SX_STREAM_BYTES}}}")
    e.insn("low.br ^mhcl_sync(%ss_cur: reg<amdgpu.vgpr>)")

    e.label("^mhcl_post")
    if sub_is_f32:
        d_sub_b_s = e.tmp("dsbs")
        e.insn(f"{d_sub_b_s} = s_lshl_b32 %d_s, {s_2}")
        d_sub_b_v = e.v_mov_copy(d_sub_b_s, "dsbv")
        sub_ad = e.tmp("subad"); sub_ld = e.tmp("subld")
        e.insn(f"{sub_ad} = v_add_u32 {sub_base_v}, {d_sub_b_v}")
        e.insn(f"{sub_ld} = global_load_b128_saddr {sub_ad}, {sub_tile_ptr} {{slc = 1, dlc = 1}}")
        sv = []
        for j in range(4):
            sj = e.tmp(f"sv{j}")
            e.insn(f"{sj} = slice {sub_ld}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            sv.append(sj)
    else:
        sub_ad = e.tmp("subad"); sub_ld = e.tmp("subld")
        e.insn(f"{sub_ad} = v_add_u32 {sub_base_v}, {d_b_v}")
        e.insn(f"{sub_ld} = global_load_b64_saddr {sub_ad}, {sub_tile_ptr} {{slc = 1, dlc = 1}}")
        s_lo = e.tmp("slo"); s_hi = e.tmp("shi")
        e.insn(f"{s_lo} = slice {sub_ld}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{s_hi} = slice {sub_ld}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        sv = [
            e.bf16_to_f32_lo(s_lo, "sv0"),
            e.bf16_to_f32_hi(s_lo, c_ffff0000, "sv1"),
            e.bf16_to_f32_lo(s_hi, "sv2"),
            e.bf16_to_f32_hi(s_hi, c_ffff0000, "sv3"),
        ]

    # Load ALL 4 streams of res BEFORE ANY store to out_h (100% safe for in-place out_h == res!)
    ra = []
    rb = []
    cur_ra = e.tmp("r0ad")
    e.insn(f"{cur_ra} = v_add_u32 {res_base_v}, {d_b_v}")
    for s in range(4):
        ra.append(cur_ra)
        rb_s = e.tmp(f"rb{s}")
        e.insn(f"{rb_s} = global_load_b64_saddr {cur_ra}, {res_tile_ptr} {{slc = 1, dlc = 1}}")
        rb.append(rb_s)
        if s < 3:
            nxt_ra = e.tmp(f"r{s+1}ad")
            e.insn(f"{nxt_ra} = v_add_u32 {cur_ra}, {D_b_v}")
            cur_ra = nxt_ra

    pv = e.tmp("pv4")
    e.insn(f"{pv} = ds_read_b128 {post_rd_ad} {{offset = {OFF_POST}}}")
    cv_rows = []
    for i in range(4):
        cr = e.tmp(f"cr{i}")
        e.insn(f"{cr} = ds_read_b128 {comb_rd_ad} {{offset = {OFF_COMB + i * 16}}}")
        cv_rows.append(cr)

    r_lo = []; r_hi = []
    for s in range(4):
        lo_s = e.tmp(f"r{s}l"); hi_s = e.tmp(f"r{s}h")
        e.insn(f"{lo_s} = slice {rb[s]}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{hi_s} = slice {rb[s]}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        r_lo.append(lo_s); r_hi.append(hi_s)

    wt0_ok = e.tmp("wt0ok")
    e.insn(f"{wt0_ok} = s_cmp_lt_i32 {w_t0_s}, %T")
    w_t1_s = e.tmp("wt1"); wt1_ok = e.tmp("wt1ok")
    e.insn(f"{w_t1_s} = s_add_u32 {w_t0_s}, {s_1}")
    e.insn(f"{wt1_ok} = s_cmp_lt_i32 {w_t1_s}, %T")

    ss_acc = "%ss_cur"
    out_pks = []
    for s in range(4):
        ps = e.tmp(f"p{s}")
        e.insn(f"{ps} = slice {pv}[{s}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        cs = []
        for i in range(4):
            ci = e.tmp(f"c{i}_{s}")
            e.insn(f"{ci} = slice {cv_rows[i]}[{s}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            cs.append(ci)
        hs = []
        for e_i in range(4):
            src_r = r_lo if e_i < 2 else r_hi
            is_hi = (e_i & 1) == 1
            t = e.tmp(f"hm{s}_{e_i}_p")
            e.insn(f"{t} = v_mul_f32 {ps}, {sv[e_i]}")
            for i in range(4):
                ri = (
                    e.bf16_to_f32_hi(src_r[i], c_ffff0000, f"rf{s}_{e_i}_{i}")
                    if is_hi
                    else e.bf16_to_f32_lo(src_r[i], f"rf{s}_{e_i}_{i}")
                )
                nt = e.tmp(f"hm{s}_{e_i}_{i}")
                e.insn(f"{nt} = v_fma_f32 {cs[i]}, {ri}, {t}")
                t = nt
            hs.append(t)
        pk_lo = e.pack_bf16x2_rne(hs[0], hs[1], c_7fff, sel_7632)
        pk_hi = e.pack_bf16x2_rne(hs[2], hs[3], c_7fff, sel_7632)
        pk_lo_m = e.tmp(f"pklm{s}"); pk_hi_m = e.tmp(f"pkhm{s}")
        e.insn(f"{pk_lo_m} = v_cndmask_b32 {c_zero_v}, {pk_lo}, {t_valid}")
        e.insn(f"{pk_hi_m} = v_cndmask_b32 {c_zero_v}, {pk_hi}, {t_valid}")
        pk64 = e.tmp(f"opk{s}")
        e.insn(f"{pk64} = concat({pk_lo_m}, {pk_hi_m}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"ds_write_b64 {sx_wr_ad}, {pk64} {{offset = {s * SX_STREAM_BYTES}}}")
        ss_1 = e.tmp(f"ss1_{s}"); ss_2 = e.tmp(f"ss2_{s}")
        e.insn(f"{ss_1} = v_dot2_f32_bf16 {pk_lo_m}, {pk_lo_m}, {ss_acc}")
        e.insn(f"{ss_2} = v_dot2_f32_bf16 {pk_hi_m}, {pk_hi_m}, {ss_1}")
        ss_acc = ss_2
        out_pks.append(pk64)

    e.insn(f"low.cond_br {wt1_ok}, ^mhcl_st_all, ^mhcl_chk_half : reg<amdgpu.scc>")
    e.label("^mhcl_chk_half")
    e.insn(f"low.cond_br {wt0_ok}, ^mhcl_st_half, ^mhcl_st_skip : reg<amdgpu.scc>")
    e.label("^mhcl_st_skip")
    e.insn(f"low.br ^mhcl_sync({ss_acc}: reg<amdgpu.vgpr>)")

    e.label("^mhcl_st_all")
    for s in range(4):
        e.insn(f"global_store_b64_saddr {ra[s]}, {out_pks[s]}, {out_tile_ptr} {{slc = 1, dlc = 1}}")
    e.insn(f"low.br ^mhcl_sync({ss_acc}: reg<amdgpu.vgpr>)")

    e.label("^mhcl_st_half")
    ex_lo = e.s_mov(0xFFFF, "exlo"); ex_hi = e.s_mov(0, "exhi")
    ex_m = e.tmp("exm"); ex_old = e.tmp("exold"); ex_scc = e.tmp("exscc")
    e.insn(f"{ex_m} = concat({ex_lo}, {ex_hi}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    e.insn(f"{ex_old}, {ex_scc} = s_and_saveexec_b64 {ex_m}")
    for s in range(4):
        e.insn(f"global_store_b64_saddr {ra[s]}, {out_pks[s]}, {out_tile_ptr} {{slc = 1, dlc = 1}}")
    e.insn(f"s_mov_b64_exec {ex_old}")
    e.insn(f"low.br ^mhcl_sync({ss_acc}: reg<amdgpu.vgpr>)")

    e.label("^mhcl_sync(%ss_nxt: reg<amdgpu.vgpr>)")
    e.insn("s_barrier")

    # WMMA phase: 4x v_wmma_f32_16x16x16_bf16 over the 64-col chunk
    hc_d_off = e.tmp("hcdo")
    e.insn(f"{hc_d_off} = v_add_u32 {hc_lane_off}, {d_b_v}")
    acc_w = "%acc_cur"
    for k_step in range(4):
        k_byte = k_step * 32
        x0 = e.tmp(f"xw0_{k_step}"); x1 = e.tmp(f"xw1_{k_step}")
        w0 = e.tmp(f"ww0_{k_step}"); w1 = e.tmp(f"ww1_{k_step}")
        e.insn(f"{x0} = ds_read_b128 {sx_rd_ad} {{offset = {k_byte}}}")
        e.insn(f"{x1} = ds_read_b128 {sx_rd_ad} {{offset = {k_byte + 16}}}")
        e.insn(f"{w0} = global_load_b128_saddr {hc_d_off}, {hc_s_ptr} {{offset = {k_byte}}}")
        e.insn(f"{w1} = global_load_b128_saddr {hc_d_off}, {hc_s_ptr} {{offset = {k_byte + 16}}}")
        xf = e.tmp(f"xf_{k_step}"); wf = e.tmp(f"wf_{k_step}")
        e.insn(f"{xf} = concat({x0}, {x1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        e.insn(f"{wf} = concat({w0}, {w1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        ac_in = e.tmp(f"aci_{k_step}"); ac_out = e.tmp(f"aco_{k_step}")
        e.insn(f"{ac_in} = copy {acc_w} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
        e.insn(f"{ac_out} = v_wmma_f32_16x16x16_bf16 {xf}, {wf}, {ac_in}")
        acc_w = ac_out

    e.insn("s_barrier")
    d_nxt = e.tmp("dnxt")
    e.insn(f"{d_nxt} = s_add_u32 %d_s, {s_64}")
    e.insn(f"low.br ^mhcl_hdr({d_nxt}: reg<amdgpu.sgpr>, %ss_nxt: reg<amdgpu.vgpr>, {acc_w}: reg<amdgpu.vgpr x8>)")

    # Epilogue
    e.label("^mhcl_done")
    ss_wr_off = e.tmp("sswo"); ss_wr_ad = e.tmp("sswa")
    e.insn(f"{ss_wr_off} = v_lshlrev_b32_src0_inline %tid, 2")
    e.insn(f"{ss_wr_ad} = v_add_u32 %lds_base, {ss_wr_off}")
    e.insn(f"ds_write_b32 {ss_wr_ad}, %ss_cur {{offset = {OFF_SS}}}")

    s_1024 = e.s_mov(1024, "s1024")
    mx_wb_s = e.tmp("mxwbs")
    e.insn(f"{mx_wb_s} = s_mul_i32 {w_s}, {s_1024}")
    mx_wb_v = e.v_mov_copy(mx_wb_s, "mxwbv")
    lh_64 = e.tmp("lh64"); l16_4 = e.tmp("l164")
    mx_w0 = e.tmp("mxw0"); mx_w1 = e.tmp("mxw1"); mx_wad = e.tmp("mxwad")
    e.insn(f"{lh_64} = v_lshlrev_b32_src0_inline {l_half}, 6")
    e.insn(f"{l16_4} = v_lshlrev_b32_src0_inline {lane16}, 2")
    e.insn(f"{mx_w0} = v_add_u32 {mx_wb_v}, {lh_64}")
    e.insn(f"{mx_w1} = v_add_u32 {mx_w0}, {l16_4}")
    e.insn(f"{mx_wad} = v_add_u32 %lds_base, {mx_w1}")
    for e_i in range(8):
        ae = e.tmp(f"mxe{e_i}")
        e.insn(f"{ae} = slice %acc_cur[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
        e.insn(f"ds_write_b32 {mx_wad}, {ae} {{offset = {e_i * 128}}}")
    e.insn("s_barrier")

    is_w0 = e.tmp("isw0")
    e.insn(f"{is_w0} = s_cmp_eq_i32 {w_s}, {s_0}")
    e.insn(f"low.cond_br {is_w0}, ^ep_ss, ^ep_mix_chk : reg<amdgpu.scc>")

    e.label("^ep_ss")
    ss_ln = e.tmp("ssln")
    ss_rd_off = e.tmp("ssro"); ss_rd_ad = e.tmp("ssra")
    e.insn(f"{ss_ln} = v_and_b32_src0_inline {lane}, 15")
    e.insn(f"{ss_rd_off} = v_lshlrev_b32_src0_inline {ss_ln}, 6")
    e.insn(f"{ss_rd_ad} = v_add_u32 %lds_base, {ss_rd_off}")
    ss_sum = c_zero_v
    for j in range(4):
        q = e.tmp(f"ssq{j}")
        e.insn(f"{q} = ds_read_b128 {ss_rd_ad} {{offset = {OFF_SS + j * 16}}}")
        for k in range(4):
            fk = e.tmp(f"ssf{j}_{k}"); ns = e.tmp(f"sss{j}_{k}")
            e.insn(f"{fk} = slice {q}[{k}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            e.insn(f"{ns} = v_add_f32 {ss_sum}, {fk}")
            ss_sum = ns
    pss_t0_l = e.tmp("psstl"); pss_t0_h = e.tmp("pssth")
    s_32 = e.s_mov(32, "s32")
    e.insn(f"{pss_t0_l} = s_mul_i32 {t0_s}, {s_32}")
    e.insn(f"{pss_t0_h} = s_mul_hi_u32 {t0_s}, {s_32}")
    sk_x4_s = e.tmp("skx4")
    e.insn(f"{sk_x4_s} = s_lshl_b32 {sk_s}, {s_2}")
    pss_base0 = e.ptr_add_s_u64("%part_ss", pss_t0_l, pss_t0_h)
    pss_ptr = e.ptr_add_s_u64(pss_base0, sk_x4_s)
    rem_s = e.tmp("rems"); rem_c = e.tmp("remc")
    e.insn(f"{rem_s} = s_sub_u32 %T, {t0_s}")
    e.insn(f"{rem_c} = s_min_i32 {rem_s}, {s_16}")
    m_sh = e.tmp("msh"); m_lo = e.tmp("mlo"); m_hi = e.s_mov(0, "mhi")
    e.insn(f"{m_sh} = s_lshl_b32 {s_1}, {rem_c}")
    e.insn(f"{m_lo} = s_sub_u32 {m_sh}, {s_1}")
    m_pair = e.tmp("mpair"); ex_ss = e.tmp("exss"); ex_ss_c = e.tmp("exssc")
    e.insn(f"{m_pair} = concat({m_lo}, {m_hi}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    e.insn(f"{ex_ss}, {ex_ss_c} = s_and_saveexec_b64 {m_pair}")
    pss_voff = e.tmp("pssvo")
    e.insn(f"{pss_voff} = v_lshlrev_b32_src0_inline {lane}, 5")
    e.insn(f"global_store_b32_saddr {pss_voff}, {ss_sum}, {pss_ptr}")
    e.insn(f"s_mov_b64_exec {ex_ss}")
    e.insn("low.br ^ep_mix_chk")

    e.label("^ep_mix_chk")
    is_sg0 = e.tmp("issg0")
    e.insn(f"{is_sg0} = s_cmp_eq_i32 {s_grp_s}, {s_0}")
    e.insn(f"low.cond_br {is_sg0}, ^ep_mix, ^ep_exit : reg<amdgpu.scc>")

    e.label("^ep_mix")
    s_4096 = e.s_mov(4096, "s4096")
    mx_ng_s = e.tmp("mxngs")
    e.insn(f"{mx_ng_s} = s_mul_i32 {n_grp_s}, {s_4096}")
    mx_ng_v = e.v_mov_copy(mx_ng_s, "mxngv")
    mx_r0 = e.tmp("mxr0"); mx_r1 = e.tmp("mxr1"); mx_rad = e.tmp("mxrad")
    e.insn(f"{mx_r0} = v_add_u32 {mx_ng_v}, {lh_64}")
    e.insn(f"{mx_r1} = v_add_u32 {mx_r0}, {l16_4}")
    e.insn(f"{mx_rad} = v_add_u32 %lds_base, {mx_r1}")

    s_768 = e.s_mov(24 * 8 * 4, "s768")
    pm_t0_l = e.tmp("pmtl"); pm_t0_h = e.tmp("pmth")
    e.insn(f"{pm_t0_l} = s_mul_i32 {t0_s}, {s_768}")
    e.insn(f"{pm_t0_h} = s_mul_hi_u32 {t0_s}, {s_768}")
    pm_sk_s = e.tmp("pmsks")
    e.insn(f"{pm_sk_s} = s_lshl_b32 {sk_s}, {s_2}")
    pm_b0 = e.ptr_add_s_u64("%part_mix", pm_t0_l, pm_t0_h)
    pm_ptr = e.ptr_add_s_u64(pm_b0, pm_sk_s)

    s_all = e.s_mov(0xFFFFFFFF, "sall")
    s_ng1m = e.s_mov(0x00FF00FF, "sng1m")
    is_ng0 = e.tmp("isng0"); rmask_s = e.tmp("rmsks")
    e.insn(f"{is_ng0} = s_cmp_eq_i32 {n_grp_s}, {s_0}")
    e.insn(f"{rmask_s} = s_cselect_b32 {s_all}, {s_ng1m}, {is_ng0}")

    s_512 = e.s_mov(512, "s512")
    pm_ng_s = e.tmp("pmngs")
    e.insn(f"{pm_ng_s} = s_mul_i32 {n_grp_s}, {s_512}")
    pm_ptr_ng = e.ptr_add_s_u64(pm_ptr, pm_ng_s)
    l16_32 = e.tmp("l1632")
    e.insn(f"{l16_32} = v_lshlrev_b32_src0_inline {lane16}, 5")

    s_lo16 = e.s_mov(0x0000FFFF, "slo16")
    s_hi16 = e.s_mov(0xFFFF0000, "shi16")
    s_zhi = e.s_mov(0, "szhi")

    for e_i in range(8):
        m0_s = e.s_mov(e_i * 2, f"m0s{e_i}")
        m1_s = e.s_mov(e_i * 2 + 1, f"m1s{e_i}")
        gt0_s = e.tmp(f"gt0_{e_i}"); gt1_s = e.tmp(f"gt1_{e_i}")
        ok0 = e.tmp(f"ok0_{e_i}"); ok1 = e.tmp(f"ok1_{e_i}")
        e.insn(f"{gt0_s} = s_add_u32 {t0_s}, {m0_s}")
        e.insn(f"{gt1_s} = s_add_u32 {t0_s}, {m1_s}")
        e.insn(f"{ok0} = s_cmp_lt_i32 {gt0_s}, %T")
        e.insn(f"{ok1} = s_cmp_lt_i32 {gt1_s}, %T")
        m0_bit = e.tmp(f"m0b{e_i}"); m1_bit = e.tmp(f"m1b{e_i}")
        e.insn(f"{m0_bit} = s_cselect_b32 {s_lo16}, {s_0}, {ok0}")
        e.insn(f"{m1_bit} = s_cselect_b32 {s_hi16}, {s_0}, {ok1}")
        tm_s = e.tmp(f"tms{e_i}"); fm_s = e.tmp(f"fms{e_i}"); any_ok = e.tmp(f"aok{e_i}")
        e.insn(f"{tm_s} = s_or_b32 {m0_bit}, {m1_bit}")
        e.insn(f"{fm_s} = s_and_b32 {tm_s}, {rmask_s}")
        e.insn(f"{any_ok} = s_cmp_lg_i32 {fm_s}, {s_0}")
        e.insn(f"low.cond_br {any_ok}, ^em_{e_i}_go, ^em_{e_i}_nxt : reg<amdgpu.scc>")
        e.label(f"^em_{e_i}_go")
        v0 = e.tmp(f"ms{e_i}_0"); v1 = e.tmp(f"ms{e_i}_1")
        v2 = e.tmp(f"ms{e_i}_2"); v3 = e.tmp(f"ms{e_i}_3")
        e.insn(f"{v0} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 0}}}")
        e.insn(f"{v1} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 1024}}}")
        e.insn(f"{v2} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 2048}}}")
        e.insn(f"{v3} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 3072}}}")
        a01 = e.tmp(f"ma01_{e_i}"); a23 = e.tmp(f"ma23_{e_i}"); asu = e.tmp(f"masu_{e_i}")
        e.insn(f"{a01} = v_add_f32 {v0}, {v1}")
        e.insn(f"{a23} = v_add_f32 {v2}, {v3}")
        e.insn(f"{asu} = v_add_f32 {a01}, {a23}")
        lh_768 = e.tmp(f"lh768_{e_i}")
        c_768_v = e.v_mov(768, f"c768_{e_i}")
        e.insn(f"{lh_768} = v_mul_lo_u32 {l_half}, {c_768_v}")
        pm_off0 = e.tmp(f"pmo0_{e_i}")
        e.insn(f"{pm_off0} = v_add_u32 {lh_768}, {l16_32}")
        c_eoff = e.v_mov(e_i * 2 * 768, f"ceoff_{e_i}")
        pm_off = e.tmp(f"pmo_{e_i}")
        e.insn(f"{pm_off} = v_add_u32 {pm_off0}, {c_eoff}")
        fpair = e.tmp(f"fp_{e_i}"); exm = e.tmp(f"exm_{e_i}"); exmc = e.tmp(f"exmc_{e_i}")
        e.insn(f"{fpair} = concat({fm_s}, {s_zhi}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
        e.insn(f"{exm}, {exmc} = s_and_saveexec_b64 {fpair}")
        e.insn(f"global_store_b32_saddr {pm_off}, {asu}, {pm_ptr_ng}")
        e.insn(f"s_mov_b64_exec {exm}")
        e.insn(f"low.br ^em_{e_i}_nxt")
        e.label(f"^em_{e_i}_nxt")

    e.insn("low.br ^ep_exit")
    e.label("^ep_exit")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%out_h: buffer, %part_mix: buffer, %part_ss: buffer, %sub: buffer, %res: buffer, %cur_post: buffer, %cur_comb: buffer, %hc_fn: buffer, %T: i32, %D: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_h, %part_mix, %part_ss, %sub, %res, %cur_post, %cur_comb, %hc_fn, %T, %D)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_sparse_attn_prefill(e: Emitter):
    """dsv41_sparse_attn_prefill_loom:
    Pure BF16 Wave32 WMMA prefill sparse attention for DeepSeek-V4.1-Flash (H=64, HD=512, rope_dim=0).
    Grid: (H/32, T, 1), Block: (512, 1, 1) -> 16 waves: 2 m_grp x 8 d_grp (32 heads/WG, D_w=64/wave).
    LDS: 23,488 B (22.94 KiB <= 28 KiB).
    Refs (6):   out_bf16, q_bf16, win_kv_bf16, comp_kv_u8, comp_idxs_i32, attn_sink_f32
    Consts (9): win_size, win_is_ring, win_base_pos, n_comp_sel, H, start_pos, scale_bits, out_stride, q_stride
    """
    name = "dsv41_sparse_attn_prefill_loom"
    wname = f"w_{name}"

    LDS_BYTES = 23488
    OFF_RAW = 16896
    OFF_P = 21504
    OFF_M = 23040
    OFF_L = 23168
    OFF_ALPHA = 23296
    OFF_CID = 23424
    K_ROW_STRIDE = 1040  # 520 BF16
    V_BLK_STRIDE = 1040  # (16*16 + 4) * 4 B
    EP_ROW_STRIDE = 1056 # 528 BF16
    P_ROW_STRIDE = 48    # 24 BF16

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %out_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_idxs: reg<amdgpu.sgpr x2>,")
    e.emit("    %attn_sink: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %win_is_ring: reg<amdgpu.sgpr>,")
    e.emit("    %win_base_pos: reg<amdgpu.sgpr>,")
    e.emit("    %n_comp_sel: reg<amdgpu.sgpr>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %scale_bits: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>,")
    e.emit("    %q_stride: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    s_0 = e.s_mov(0, "s0")
    s_1 = e.s_mov(1, "s1")
    s_2 = e.s_mov(2, "s2")
    s_3 = e.s_mov(3, "s3")
    s_4 = e.s_mov(4, "s4")
    s_5 = e.s_mov(5, "s5")
    s_7 = e.s_mov(7, "s7")
    s_15 = e.s_mov(15, "s15")
    s_16 = e.s_mov(16, "s16")
    s_1024 = e.s_mov(1024, "s1024")

    w_v = e.tmp("wv"); w_s = e.tmp("ws")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")

    m_grp_s = e.tmp("mg"); d_grp_s = e.tmp("dg")
    e.insn(f"{m_grp_s} = s_lshr_b32 {w_s}, {s_3}")
    e.insn(f"{d_grp_s} = s_and_b32 {w_s}, {s_7}")
    h0_s = e.tmp("h0"); mh0_s = e.tmp("mh0"); dw_s = e.tmp("dw")
    e.insn(f"{h0_s} = s_lshl_b32 %bx, {s_5}")
    e.insn(f"{mh0_s} = s_lshl_b32 {m_grp_s}, {s_4}")
    e.insn(f"{dw_s} = s_lshl_b32 {d_grp_s}, {s_7}")

    # Load Q[16x64] ONCE into q_reg[0..3] (32 VGPRs)
    qb_lo = e.tmp("qbl"); qb_hi = e.tmp("qbh")
    e.insn(f"{qb_lo} = s_mul_i32 %by, %q_stride")
    e.insn(f"{qb_hi} = s_mul_hi_u32 %by, %q_stride")
    qb_bl, qb_bh = e.s_mul_u64_u32(qb_lo, qb_hi, s_2, "qbb")
    q_tok_ptr = e.ptr_add_s_u64("%q_bf16", qb_bl, qb_bh)
    hm_s = e.tmp("hms"); hm_b_s = e.tmp("hmbs"); hm_bd_s = e.tmp("hmbds")
    e.insn(f"{hm_s} = s_add_u32 {h0_s}, {mh0_s}")
    e.insn(f"{hm_b_s} = s_lshl_b32 {hm_s}, {e.s_mov(10, 's10')}")
    e.insn(f"{hm_bd_s} = s_add_u32 {hm_b_s}, {dw_s}")
    q_wg_ptr = e.ptr_add_s_u64(q_tok_ptr, hm_bd_s)

    # Step 1A/1B/2/3/4/5/6 recompute lane/lane16/l_half locally from %tid to eliminate live-range fragmentation!
    def get_lane(tag="ln"):
        r = e.tmp(tag)
        e.insn(f"{r} = v_and_b32_src0_inline %tid, 31")
        return r

    def get_lane16(tag="l16"):
        r = e.tmp(tag)
        e.insn(f"{r} = v_and_b32_src0_inline %tid, 15")
        return r

    def get_lhalf(tag="lh"):
        t = e.tmp(f"{tag}t")
        r = e.tmp(tag)
        e.insn(f"{t} = v_lshrrev_b32_src0_inline %tid, 4")
        e.insn(f"{r} = v_and_b32_src0_inline {t}, 1")
        return r

    # Wait: keep lane16 ONLY for Q load in prologue
    l16_init = get_lane16("l16i")
    l16_x1024 = e.tmp("l16k")
    e.insn(f"{l16_x1024} = v_lshlrev_b32_src0_inline {l16_init}, 10")
    q_regs = []
    for di in range(4):
        q0 = e.tmp(f"q0_{di}"); q1 = e.tmp(f"q1_{di}"); qf = e.tmp(f"qf_{di}")
        e.insn(f"{q0} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32}, slc = 1, dlc = 1}}")
        e.insn(f"{q1} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32 + 16}, slc = 1, dlc = 1}}")
        e.insn(f"{qf} = concat({q0}, {q1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        q_regs.append(qf)

    # Init s_m[0..31] = attn_sink[h0 + lane] * log2e, s_l[0..31] = 1.0f (wave 0)
    is_w0 = e.tmp("isw0")
    e.insn(f"{is_w0} = s_cmp_eq_i32 {w_s}, {s_0}")
    e.insn(f"low.cond_br {is_w0}, ^init_sink, ^init_done : reg<amdgpu.scc>")
    e.label("^init_sink")
    ln_init = get_lane("lni")
    ln_x4 = e.tmp("lnx4")
    e.insn(f"{ln_x4} = v_lshlrev_b32_src0_inline {ln_init}, 2")
    h0_b_s = e.tmp("h0bs")
    e.insn(f"{h0_b_s} = s_lshl_b32 {h0_s}, {s_2}")
    sk_ptr = e.ptr_add_s_u64("%attn_sink", h0_b_s)
    sk_raw = e.tmp("skrw")
    e.insn(f"{sk_raw} = global_load_b32_saddr {ln_x4}, {sk_ptr}")
    c_l2e_i = e.v_mov(f32_u32(1.4426950408889634), "cl2ei")
    sk_l2e = e.tmp("skl2e")
    e.insn(f"{sk_l2e} = v_mul_f32 {sk_raw}, {c_l2e_i}")
    c_1f_i = e.v_mov(f32_u32(1.0), "c1fi")
    sl_ad = e.tmp("slad")
    e.insn(f"{sl_ad} = v_add_u32 %lds_base, {ln_x4}")
    e.insn(f"ds_write_b32 {sl_ad}, {sk_l2e} {{offset = {OFF_M}}}")
    e.insn(f"ds_write_b32 {sl_ad}, {c_1f_i} {{offset = {OFF_L}}}")
    e.insn("low.br ^init_done")
    e.label("^init_done")

    # Tile counts
    pos_s = e.tmp("pos")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")
    ws_m1_s = e.tmp("wsm1"); wb_raw_s = e.tmp("wbrw"); wbp_nn_s = e.tmp("wbpnn"); w_begin_s = e.tmp("wbeg")
    e.insn(f"{ws_m1_s} = s_sub_u32 %win_size, {s_1}")
    e.insn(f"{wb_raw_s} = s_sub_u32 {pos_s}, {ws_m1_s}")
    # DeepInfer #1 / §3.2.2 CED SWA visibility clamp: lo = max(pos - W + 1, win_base_pos, 0).
    e.insn(f"{wbp_nn_s} = s_max_i32 %win_base_pos, {s_0}")
    e.insn(f"{w_begin_s} = s_max_i32 {wb_raw_s}, {wbp_nn_s}")
    wt_raw_s = e.tmp("wtrw"); wt_p1_s = e.tmp("wtp1"); wt_nn_s = e.tmp("wtnn"); has_ws = e.tmp("hasw")
    w_total_s = e.tmp("wtot"); n_win_s = e.tmp("nwin")
    e.insn(f"{wt_raw_s} = s_sub_u32 {pos_s}, {w_begin_s}")
    e.insn(f"{wt_p1_s} = s_add_u32 {wt_raw_s}, {s_1}")
    e.insn(f"{wt_nn_s} = s_max_i32 {wt_p1_s}, {s_0}")
    e.insn(f"{has_ws} = s_cmp_gt_i32 %win_size, {s_0}")
    e.insn(f"{w_total_s} = s_cselect_b32 {wt_nn_s}, {s_0}, {has_ws}")
    wt_r15_s = e.tmp("wtr15")
    e.insn(f"{wt_r15_s} = s_add_u32 {w_total_s}, {s_15}")
    e.insn(f"{n_win_s} = s_lshr_b32 {wt_r15_s}, {s_4}")

    has_cs = e.tmp("hasc"); nc_r15_s = e.tmp("ncr15"); nc_t_raw = e.tmp("nctr"); n_comp_s = e.tmp("ncomp")
    e.insn(f"{has_cs} = s_cmp_gt_i32 %n_comp_sel, {s_0}")
    e.insn(f"{nc_r15_s} = s_add_u32 %n_comp_sel, {s_15}")
    e.insn(f"{nc_t_raw} = s_lshr_b32 {nc_r15_s}, {s_4}")
    e.insn(f"{n_comp_s} = s_cselect_b32 {nc_t_raw}, {s_0}, {has_cs}")
    total_tiles_s = e.tmp("ttot")
    e.insn(f"{total_tiles_s} = s_add_u32 {n_win_s}, {n_comp_s}")

    ci0_l = e.tmp("ci0l"); ci0_h = e.tmp("ci0h")
    e.insn(f"{ci0_l} = s_mul_i32 %by, %n_comp_sel")
    e.insn(f"{ci0_h} = s_mul_hi_u32 %by, %n_comp_sel")
    cil, cih = e.s_mul_u64_u32(ci0_l, ci0_h, s_4, "ci")
    cids_tok_ptr = e.ptr_add_s_u64("%comp_idxs", cil, cih)

    sc_v_tmp = e.v_mov_copy("%scale_bits", "scvt")
    sc_l2e_v = e.tmp("scl2ev")
    c_l2e = e.v_mov(f32_u32(1.4426950408889634), "cl2e")
    e.insn(f"{sc_l2e_v} = v_mul_f32 {sc_v_tmp}, {c_l2e}")
    scale_log2e_s = e.tmp("scl2es")
    e.insn(f"{scale_log2e_s} = v_readfirstlane_b32 {sc_l2e_v}")

    o_inits = [e.zero_acc8(f"oi{di}") for di in range(4)]

    kp_ld_s = e.tmp("kpld"); dh_ld_s = e.tmp("dhld")
    e.insn(f"{kp_ld_s} = s_lshr_b32 {w_s}, {s_1}")
    e.insn(f"{dh_ld_s} = s_and_b32 {w_s}, {s_1}")

    def emit_loader_coords(tag="lc"):
        l16_loc = get_lane16(f"{tag}l16")
        lh_loc = get_lhalf(f"{tag}lh")
        dh16_s = e.tmp(f"{tag}d16s")
        e.insn(f"{dh16_s} = s_lshl_b32 {dh_ld_s}, {s_4}")
        dh16_v = e.v_mov_copy(dh16_s, f"{tag}d16v")
        blk16 = e.tmp(f"{tag}b16")
        e.insn(f"{blk16} = v_or_b32 {dh16_v}, {l16_loc}")
        kp2_s = e.tmp(f"{tag}kp2s")
        e.insn(f"{kp2_s} = s_lshl_b32 {kp_ld_s}, {s_1}")
        kp2_v = e.v_mov_copy(kp2_s, f"{tag}kp2v")
        row_ld = e.tmp(f"{tag}rld")
        e.insn(f"{row_ld} = v_or_b32 {kp2_v}, {lh_loc}")
        return blk16, row_ld

    e.insn("s_barrier")

    # =========================================================================
    # Tile Loop
    # =========================================================================
    phi_init = [f"{s_0}: reg<amdgpu.sgpr>"] + [f"{o}: reg<amdgpu.vgpr x8>" for o in o_inits]
    phi_args = ["%tile_i: reg<amdgpu.sgpr>"] + [f"%o_acc{di}: reg<amdgpu.vgpr x8>" for di in range(4)]
    e.insn(f"low.br ^tl_hdr({', '.join(phi_init)})")
    e.label(f"^tl_hdr({', '.join(phi_args)})")
    t_more = e.tmp("tmore")
    e.insn(f"{t_more} = s_cmp_lt_i32 %tile_i, {total_tiles_s}")
    e.insn(f"low.cond_br {t_more}, ^tl_disp, ^tl_done : reg<amdgpu.scc>")

    e.label("^tl_disp")
    is_w = e.tmp("isw")
    e.insn(f"{is_w} = s_cmp_lt_i32 %tile_i, {n_win_s}")
    e.insn(f"low.cond_br {is_w}, ^tl_win_prep, ^tl_comp_chk : reg<amdgpu.scc>")

    # -------------------------------------------------------------------------
    # EARLY -1 TILE SKIP (ZERO LDS writes, ZERO s_barrier!)
    # -------------------------------------------------------------------------
    e.label("^tl_comp_chk")
    l16_chk = get_lane16("l16c")
    ct_idx = e.tmp("ctix"); cbase_s = e.tmp("cbas"); crem_s = e.tmp("crem"); ccnt_s = e.tmp("ccnt")
    e.insn(f"{ct_idx} = s_sub_u32 %tile_i, {n_win_s}")
    e.insn(f"{cbase_s} = s_lshl_b32 {ct_idx}, {s_4}")
    e.insn(f"{crem_s} = s_sub_u32 %n_comp_sel, {cbase_s}")
    e.insn(f"{ccnt_s} = s_min_i32 {crem_s}, {s_16}")
    ccnt_v = e.v_mov_copy(ccnt_s, "ccntv")
    cz_v = e.v_mov(0, "czvc")
    cm1_v = e.v_mov(0xFFFFFFFF, "cm1vc")
    cl_ok = e.tmp("clok"); cl_sf = e.tmp("clsf")
    e.insn(f"{cl_ok} = v_cmp_lt_u32 {l16_chk}, {ccnt_v}")
    e.insn(f"{cl_sf} = v_cndmask_b32 {cz_v}, {l16_chk}, {cl_ok}")
    cb4_s = e.tmp("cb4s")
    e.insn(f"{cb4_s} = s_lshl_b32 {cbase_s}, {s_2}")
    cb_ptr = e.ptr_add_s_u64(cids_tok_ptr, cb4_s)
    cl_b4 = e.tmp("clb4"); cid_r = e.tmp("cidr"); cid_m = e.tmp("cidm")
    e.insn(f"{cl_b4} = v_lshlrev_b32_src0_inline {cl_sf}, 2")
    e.insn(f"{cid_r} = global_load_b32_saddr {cl_b4}, {cb_ptr} {{slc = 1, dlc = 1}}")
    e.insn(f"{cid_m} = v_cndmask_b32 {cm1_v}, {cid_r}, {cl_ok}")
    # Half-wave max across lane16 (v_mov_b32_dpp16 + v_max_i32 -> ZERO LDS, ZERO barriers!)
    mx_cur = cid_m
    for step_i, ctrl in enumerate([353, 354, 356, 360]):
        mxd = e.tmp(f"cmxd{step_i}")
        mxn = e.tmp(f"cmx{step_i}")
        e.insn(f"{mxd} = v_mov_b32_dpp16 {mx_cur} {{dpp_ctrl = {ctrl}}}")
        e.insn(f"{mxn} = v_max_i32 {mx_cur}, {mxd}")
        mx_cur = mxn
    mx_s = e.tmp("cmxs"); any_c = e.tmp("anyc")
    e.insn(f"{mx_s} = v_readfirstlane_b32 {mx_cur}")
    e.insn(f"{any_c} = s_cmp_ge_i32 {mx_s}, {s_0}")
    e.insn(f"low.cond_br {any_c}, ^tl_comp_load, ^tl_skip : reg<amdgpu.scc>")

    e.label("^tl_skip")
    ti_sk = e.tmp("tisk")
    e.insn(f"{ti_sk} = s_add_u32 %tile_i, {s_1}")
    phi_sk = [f"{ti_sk}: reg<amdgpu.sgpr>"] + [f"%o_acc{di}: reg<amdgpu.vgpr x8>" for di in range(4)]
    e.insn(f"low.br ^tl_hdr({', '.join(phi_sk)})")

    # =========================================================================
    # Step 1A: Window tile -> s_k_row[16][520] + s_cid[16]
    # =========================================================================
    e.label("^tl_win_prep")
    wbase_s = e.tmp("wbas"); wrem_s = e.tmp("wrem"); wcnt_s = e.tmp("wcnt")
    e.insn(f"{wbase_s} = s_lshl_b32 %tile_i, {s_4}")
    e.insn(f"{wrem_s} = s_sub_u32 {w_total_s}, {wbase_s}")
    e.insn(f"{wcnt_s} = s_min_i32 {wrem_s}, {s_16}")
    dh0_w = e.tmp("dh0w")
    e.insn(f"{dh0_w} = s_cmp_eq_i32 {dh_ld_s}, {s_0}")
    blk16_w, row_ld_w = emit_loader_coords("lw")
    wcnt_v = e.v_mov_copy(wcnt_s, "wcntv")
    wrow_ok = e.tmp("wrok")
    e.insn(f"{wrow_ok} = v_cmp_lt_u32 {row_ld_w}, {wcnt_v}")
    c_1040_w = e.v_mov(K_ROW_STRIDE, "c1040w")
    kw_r = e.tmp("kwr"); kw_b = e.tmp("kwb"); kw_o = e.tmp("kwo"); kw_ad = e.tmp("kwad")
    e.insn(f"{kw_r} = v_mul_lo_u32 {row_ld_w}, {c_1040_w}")
    e.insn(f"{kw_b} = v_lshlrev_b32_src0_inline {blk16_w}, 5")
    e.insn(f"{kw_o} = v_add_u32 {kw_r}, {kw_b}")
    e.insn(f"{kw_ad} = v_add_u32 %lds_base, {kw_o}")

    e.insn(f"low.cond_br {dh0_w}, ^lw_cid, ^lw_ld : reg<amdgpu.scc>")
    e.label("^lw_cid")
    c_1_w = e.v_mov(1, "c1w"); c_m1_w = e.v_mov(0xFFFFFFFF, "cm1w")
    wc_val = e.tmp("wcv"); wc_off = e.tmp("wco"); wc_ad = e.tmp("wcad")
    e.insn(f"{wc_val} = v_cndmask_b32 {c_m1_w}, {c_1_w}, {wrow_ok}")
    e.insn(f"{wc_off} = v_lshlrev_b32_src0_inline {row_ld_w}, 2")
    e.insn(f"{wc_ad} = v_add_u32 %lds_base, {wc_off}")
    e.insn(f"ds_write_b32 {wc_ad}, {wc_val} {{offset = {OFF_CID}}}")
    e.insn("low.br ^lw_ld")

    e.label("^lw_ld")
    w_p0_b_s = e.tmp("wp0bs")
    e.insn(f"{w_p0_b_s} = s_add_u32 {w_begin_s}, {wbase_s}")
    w_p0_b_v = e.v_mov_copy(w_p0_b_s, "wp0bv")
    w_p0 = e.tmp("wp0"); w_ring_m = e.v_mov_copy(ws_m1_s, "wrmv")
    w_sl_ring = e.tmp("wslr"); w_sl_lin = e.tmp("wsll")
    w_bp_v = e.v_mov_copy("%win_base_pos", "wbpv")
    w_is_r = e.tmp("wisr"); w_sl0 = e.tmp("wsl0"); w_sl_sf = e.tmp("wslsf")
    e.insn(f"{w_p0} = v_add_u32 {w_p0_b_v}, {row_ld_w}")
    e.insn(f"{w_sl_ring} = v_and_b32 {w_p0}, {w_ring_m}")
    e.insn(f"{w_sl_lin} = v_sub_nc_u32 {w_p0}, {w_bp_v}")
    e.insn(f"{w_is_r} = v_cmp_ne_i32 {e.v_mov_copy('%win_is_ring', 'wirv')}, {e.v_mov(0, 'zwir')}")
    e.insn(f"{w_sl0} = v_cndmask_b32 {w_sl_lin}, {w_sl_ring}, {w_is_r}")
    e.insn(f"{w_sl_sf} = v_cndmask_b32 {e.v_mov(0, 'zws')}, {w_sl0}, {wrow_ok}")
    w_sl_b = e.tmp("wslb"); w_go = e.tmp("wgo")
    e.insn(f"{w_sl_b} = v_lshlrev_b32_src0_inline {w_sl_sf}, 10")
    e.insn(f"{w_go} = v_add_u32 {w_sl_b}, {kw_b}")
    z0 = e.v_mov(0, "zw0")

    def mask_b128(vec, pred, tag):
        els = []
        for i in range(4):
            ei = e.tmp(f"{tag}e{i}"); mi = e.tmp(f"{tag}m{i}")
            e.insn(f"{ei} = slice {vec}[{i}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            e.insn(f"{mi} = v_cndmask_b32 {z0}, {ei}, {pred}")
            els.append(mi)
        out = e.tmp(f"{tag}o")
        e.insn(f"{out} = concat({', '.join(els)}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        return out

    wg0 = e.tmp("wg0")
    e.insn(f"{wg0} = global_load_b128_saddr {w_go}, %win_kv")
    wm0 = mask_b128(wg0, wrow_ok, "wm0")
    e.insn(f"ds_write_b128 {kw_ad}, {wm0}")
    wg1 = e.tmp("wg1")
    e.insn(f"{wg1} = global_load_b128_saddr {w_go}, %win_kv {{offset = 16}}")
    wm1 = mask_b128(wg1, wrow_ok, "wm1")
    e.insn(f"ds_write_b128 {kw_ad}, {wm1} {{offset = 16}}")
    e.insn(f"low.br ^tl_qk_sync({s_1}: reg<amdgpu.sgpr>, {wbase_s}: reg<amdgpu.sgpr>, {wcnt_s}: reg<amdgpu.sgpr>)")

    # =========================================================================
    # Step 1B: Compressed NVFP4 tile -> stash raw to s_raw_comp + unpack to s_k_row
    # =========================================================================
    e.label("^tl_comp_load")
    blk16_c, row_ld_c = emit_loader_coords("lc")
    rc_ok = e.tmp("rcok"); rc_sf = e.tmp("rcsf"); rc_b4 = e.tmp("rcb4")
    e.insn(f"{rc_ok} = v_cmp_lt_u32 {row_ld_c}, {ccnt_v}")
    e.insn(f"{rc_sf} = v_cndmask_b32 {cz_v}, {row_ld_c}, {rc_ok}")
    e.insn(f"{rc_b4} = v_lshlrev_b32_src0_inline {rc_sf}, 2")
    cid_ld = e.tmp("cidl"); cid_eff = e.tmp("cide")
    e.insn(f"{cid_ld} = global_load_b32_saddr {rc_b4}, {cb_ptr} {{slc = 1, dlc = 1}}")
    e.insn(f"{cid_eff} = v_cndmask_b32 {cm1_v}, {cid_ld}, {rc_ok}")

    dh0_c = e.tmp("dh0c")
    e.insn(f"{dh0_c} = s_cmp_eq_i32 {dh_ld_s}, {s_0}")
    e.insn(f"low.cond_br {dh0_c}, ^lc_cid, ^lc_do : reg<amdgpu.scc>")
    e.label("^lc_cid")
    cc_off = e.tmp("cco"); cc_ad = e.tmp("ccad")
    e.insn(f"{cc_off} = v_lshlrev_b32_src0_inline {row_ld_c}, 2")
    e.insn(f"{cc_ad} = v_add_u32 %lds_base, {cc_off}")
    e.insn(f"ds_write_b32 {cc_ad}, {cid_eff} {{offset = {OFF_CID}}}")
    e.insn("low.br ^lc_do")

    e.label("^lc_do")
    cid_pos = e.tmp("cidp"); cid_sf = e.tmp("cidsf")
    e.insn(f"{cid_pos} = v_cmp_ge_i32 {cid_eff}, {cz_v}")
    e.insn(f"{cid_sf} = v_cndmask_b32 {cz_v}, {cid_eff}, {cid_pos}")
    c_288_v = e.v_mov(288, "c288v")
    sp_base_v = e.tmp("spbv")
    e.insn(f"{sp_base_v} = v_mul_lo_u32 {cid_sf}, {c_288_v}")
    blk_x8 = e.tmp("bx8")
    e.insn(f"{blk_x8} = v_lshlrev_b32_src0_inline {blk16_c}, 3")
    pk_off = e.tmp("pko"); sf_off = e.tmp("sfo")
    e.insn(f"{pk_off} = v_add_u32 {sp_base_v}, {blk_x8}")
    e.insn(f"{sf_off} = v_add_u32 {sp_base_v}, {blk16_c}")
    pk64_g = e.tmp("pk64g"); sf8_g = e.tmp("sf8g")
    e.insn(f"{pk64_g} = global_load_b64_saddr {pk_off}, %comp_kv")
    e.insn(f"{sf8_g} = global_load_u8_saddr {sf_off}, %comp_kv {{offset = 256}}")
    sf8 = e.tmp("sf8m")
    e.insn(f"{sf8} = v_cndmask_b32 {cz_v}, {sf8_g}, {cid_pos}")
    pk_lo_g = e.tmp("pklg"); pk_hi_g = e.tmp("pkhg")
    e.insn(f"{pk_lo_g} = slice {pk64_g}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{pk_hi_g} = slice {pk64_g}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    pk_lo_m = e.tmp("pklm"); pk_hi_m = e.tmp("pkhm")
    e.insn(f"{pk_lo_m} = v_cndmask_b32 {cz_v}, {pk_lo_g}, {cid_pos}")
    e.insn(f"{pk_hi_m} = v_cndmask_b32 {cz_v}, {pk_hi_g}, {cid_pos}")
    pk64_m = e.tmp("pk64m")
    e.insn(f"{pk64_m} = concat({pk_lo_m}, {pk_hi_m}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")

    # Stash raw NVFP4 bytes into s_raw_comp[row_ld_c]
    rc_r = e.tmp("rcr"); rc_pk_o = e.tmp("rcpo"); rc_sf_o = e.tmp("rcso")
    rc_pk_ad = e.tmp("rcpa"); rc_sf_ad = e.tmp("rcsa")
    e.insn(f"{rc_r} = v_mul_lo_u32 {row_ld_c}, {c_288_v}")
    e.insn(f"{rc_pk_o} = v_add_u32 {rc_r}, {blk_x8}")
    e.insn(f"{rc_sf_o} = v_add_u32 {rc_r}, {blk16_c}")
    e.insn(f"{rc_pk_ad} = v_add_u32 %lds_base, {rc_pk_o}")
    e.insn(f"{rc_sf_ad} = v_add_u32 %lds_base, {rc_sf_o}")
    e.insn(f"ds_write_b64 {rc_pk_ad}, {pk64_m} {{offset = {OFF_RAW}}}")
    e.insn(f"ds_write_b8 {rc_sf_ad}, {sf8} {{offset = {OFF_RAW + 256}}}")

    c_7f = e.v_mov(0x7F, "k7f"); c_78 = e.v_mov(0x78, "k78")
    c_3c00 = e.v_mov(0x3C000000, "k3c"); c_inv512 = e.v_mov(f32_u32(1.0 / 512.0), "ki512")
    c_7fff = e.v_mov(0x7FFF, "k7fff")
    c_07 = e.v_mov(0x07070707, "k07"); c_08 = e.v_mov(0x08080808, "k08")
    c_sel0 = e.v_mov(0x05010400, "ksl0"); c_sel1 = e.v_mov(0x07030602, "ksl1")

    h_hi, h_lo, l_hi, l_lo, sgn_m = e.build_nvfp4_e4m3_tables(
        sf8, c_7f, c_78, c_3c00, c_inv512, c_7fff, "ck"
    )
    c_1040_c = e.v_mov(K_ROW_STRIDE, "c1040c")
    kc_r = e.tmp("kcr"); kc_b = e.tmp("kcb"); kc_o = e.tmp("kco"); kc_ad = e.tmp("kcad")
    e.insn(f"{kc_r} = v_mul_lo_u32 {row_ld_c}, {c_1040_c}")
    e.insn(f"{kc_b} = v_lshlrev_b32_src0_inline {blk16_c}, 5")
    e.insn(f"{kc_o} = v_add_u32 {kc_r}, {kc_b}")
    e.insn(f"{kc_ad} = v_add_u32 %lds_base, {kc_o}")

    u0 = e.unpack_nvfp4_8_to_bf16x2(pk_lo_m, h_hi, h_lo, l_hi, l_lo, sgn_m, c_07, c_08, c_sel0, c_sel1, "ku0")
    ku0_v = e.tmp("ku0v")
    e.insn(f"{ku0_v} = concat({', '.join(u0)}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    e.insn(f"ds_write_b128 {kc_ad}, {ku0_v}")

    u1 = e.unpack_nvfp4_8_to_bf16x2(pk_hi_m, h_hi, h_lo, l_hi, l_lo, sgn_m, c_07, c_08, c_sel0, c_sel1, "ku1")
    ku1_v = e.tmp("ku1v")
    e.insn(f"{ku1_v} = concat({', '.join(u1)}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    e.insn(f"ds_write_b128 {kc_ad}, {ku1_v} {{offset = 16}}")

    e.insn(f"low.br ^tl_qk_sync({s_0}: reg<amdgpu.sgpr>, {cbase_s}: reg<amdgpu.sgpr>, {ccnt_s}: reg<amdgpu.sgpr>)")

    # =========================================================================
    # Step 2: QK^T (4x v_wmma_f32_16x16x16_bf16 from s_k_row)
    # =========================================================================
    e.label("^tl_qk_sync(%is_w_t: reg<amdgpu.sgpr>, %base_t: reg<amdgpu.sgpr>, %cnt_t: reg<amdgpu.sgpr>)")
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    l16_q = get_lane16("l16q")
    c_1040_q = e.v_mov(K_ROW_STRIDE, "c1040q")
    dw_v = e.v_mov_copy(dw_s, "dwvq")
    qk_r = e.tmp("qkr"); qk_o = e.tmp("qko"); qk_ad = e.tmp("qkad")
    e.insn(f"{qk_r} = v_mul_lo_u32 {l16_q}, {c_1040_q}")
    e.insn(f"{qk_o} = v_add_u32 {qk_r}, {dw_v}")
    e.insn(f"{qk_ad} = v_add_u32 %lds_base, {qk_o}")

    s_acc = e.zero_acc8("qks")
    for di in range(4):
        k0 = e.tmp(f"k0_{di}"); k1 = e.tmp(f"k1_{di}"); kf = e.tmp(f"kf_{di}")
        e.insn(f"{k0} = ds_read_b128 {qk_ad} {{offset = {di * 32}}}")
        e.insn(f"{k1} = ds_read_b128 {qk_ad} {{offset = {di * 32 + 16}}}")
        e.insn(f"{kf} = concat({k0}, {k1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        si = e.tmp(f"qksi_{di}"); so = e.tmp(f"qkso_{di}")
        e.insn(f"{si} = copy {s_acc} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
        e.insn(f"{so} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {kf}, {si}")
        s_acc = so

    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    l16_s = get_lane16("l16s")
    lh_s = get_lhalf("lhs")
    ss_wb_s = e.tmp("sswbs")
    e.insn(f"{ss_wb_s} = s_mul_i32 {w_s}, {s_1024}")
    ss_wb_v = e.v_mov_copy(ss_wb_s, "sswbv")
    lh_64 = e.tmp("lh64s"); l16_4 = e.tmp("l164s")
    sw0 = e.tmp("sw0"); sw1 = e.tmp("sw1"); sw_ad = e.tmp("swad")
    e.insn(f"{lh_64} = v_lshlrev_b32_src0_inline {lh_s}, 6")
    e.insn(f"{l16_4} = v_lshlrev_b32_src0_inline {l16_s}, 2")
    e.insn(f"{sw0} = v_add_u32 {ss_wb_v}, {lh_64}")
    e.insn(f"{sw1} = v_add_u32 {sw0}, {l16_4}")
    e.insn(f"{sw_ad} = v_add_u32 %lds_base, {sw1}")
    for e_i in range(8):
        se = e.tmp(f"se{e_i}")
        e.insn(f"{se} = slice {s_acc}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
        e.insn(f"ds_write_b32 {sw_ad}, {se} {{offset = {e_i * 128}}}")
    e.insn("s_barrier")

    # =========================================================================
    # Step 3: Online Softmax (sh = w*2 + l_half)
    # =========================================================================
    hl_s = e.tmp("hls"); hl_v = e.tmp("hlv")
    e.insn(f"{hl_s} = s_lshl_b32 {d_grp_s}, {s_1}")
    hl_s_v = e.v_mov_copy(hl_s, "hlsv")
    e.insn(f"{hl_v} = v_or_b32 {hl_s_v}, {lh_s}")
    mg_8192_s = e.tmp("mg8k")
    e.insn(f"{mg_8192_s} = s_lshl_b32 {m_grp_s}, {e.s_mov(13, 's13')}")
    mg_8192_v = e.v_mov_copy(mg_8192_s, "mg8kv")
    hl_64 = e.tmp("hl64")
    e.insn(f"{hl_64} = v_lshlrev_b32_src0_inline {hl_v}, 6")
    sr0 = e.tmp("sr0"); sr1 = e.tmp("sr1"); sr_ad = e.tmp("srad")
    e.insn(f"{sr0} = v_add_u32 {mg_8192_v}, {hl_64}")
    e.insn(f"{sr1} = v_add_u32 {sr0}, {l16_4}")
    e.insn(f"{sr_ad} = v_add_u32 %lds_base, {sr1}")

    cid_ad = e.tmp("cidad"); cid_k = e.tmp("cidk"); k_ok = e.tmp("kok")
    e.insn(f"{cid_ad} = v_add_u32 %lds_base, {l16_4}")
    e.insn(f"{cid_k} = ds_read_b32 {cid_ad} {{offset = {OFF_CID}}}")
    e.insn(f"{k_ok} = v_cmp_ge_i32 {cid_k}, {e.v_mov(0, 'zkok')}")

    s_sum = e.v_mov(0, "ssum0")
    for dg in range(8):
        sd = e.tmp(f"sd{dg}"); ns = e.tmp(f"ssn{dg}")
        e.insn(f"{sd} = ds_read_b32 {sr_ad} {{offset = {dg * 1024}}}")
        e.insn(f"{ns} = v_add_f32 {s_sum}, {sd}")
        s_sum = ns
    sc_l2e_v2 = e.v_mov_copy(scale_log2e_s, "scl2e2")
    sc_raw = e.tmp("scrw"); c_ninf = e.v_mov(f32_u32(-1e30), "cninf"); sc_v = e.tmp("scv")
    e.insn(f"{sc_raw} = v_mul_f32 {s_sum}, {sc_l2e_v2}")
    e.insn(f"{sc_v} = v_cndmask_b32 {c_ninf}, {sc_raw}, {k_ok}")

    tm1 = e.tmp("tm1"); tm2 = e.tmp("tm2"); tm3 = e.tmp("tm3"); tm4 = e.tmp("tm4")
    e.insn(f"{tm1} = v_max_f32_dpp16 {sc_v}, {sc_v} {{dpp_ctrl = 353}}")
    e.insn(f"{tm2} = v_max_f32_dpp16 {tm1}, {tm1} {{dpp_ctrl = 354}}")
    e.insn(f"{tm3} = v_max_f32_dpp16 {tm2}, {tm2} {{dpp_ctrl = 356}}")
    e.insn(f"{tm4} = v_max_f32_dpp16 {tm3}, {tm3} {{dpp_ctrl = 360}}")

    sh_s = e.tmp("shs")
    e.insn(f"{sh_s} = s_lshl_b32 {w_s}, {s_1}")
    sh_sv = e.v_mov_copy(sh_s, "shsv")
    sh_v = e.tmp("shv"); sh_off = e.tmp("shoff"); sh_ad = e.tmp("shad")
    e.insn(f"{sh_v} = v_or_b32 {sh_sv}, {lh_s}")
    e.insn(f"{sh_off} = v_lshlrev_b32_src0_inline {sh_v}, 2")
    e.insn(f"{sh_ad} = v_add_u32 %lds_base, {sh_off}")
    old_m = e.tmp("oldm"); old_l = e.tmp("oldl")
    e.insn(f"{old_m} = ds_read_b32 {sh_ad} {{offset = {OFF_M}}}")
    e.insn(f"{old_l} = ds_read_b32 {sh_ad} {{offset = {OFF_L}}}")

    new_m = e.tmp("newm")
    e.insn(f"{new_m} = v_max_f32 {old_m}, {tm4}")
    mdiff = e.tmp("mdiff"); alpha = e.tmp("alph")
    e.insn(f"{mdiff} = v_sub_f32 {old_m}, {new_m}")
    e.insn(f"{alpha} = v_exp_f32 {mdiff}")
    pdiff = e.tmp("pdiff"); p_exp = e.tmp("pexp"); p_v = e.tmp("pv")
    e.insn(f"{pdiff} = v_sub_f32 {sc_v}, {new_m}")
    e.insn(f"{p_exp} = v_exp_f32 {pdiff}")
    e.insn(f"{p_v} = v_cndmask_b32 {e.v_mov(0, 'zp')}, {p_exp}, {k_ok}")

    la1 = e.tmp("la1"); la2 = e.tmp("la2"); la3 = e.tmp("la3"); la4 = e.tmp("la4")
    e.insn(f"{la1} = v_add_f32_dpp16 {p_v}, {p_v} {{dpp_ctrl = 353}}")
    e.insn(f"{la2} = v_add_f32_dpp16 {la1}, {la1} {{dpp_ctrl = 354}}")
    e.insn(f"{la3} = v_add_f32_dpp16 {la2}, {la2} {{dpp_ctrl = 356}}")
    e.insn(f"{la4} = v_add_f32_dpp16 {la3}, {la3} {{dpp_ctrl = 360}}")

    c_7fff_p = e.v_mov(0x7FFF, "c7fp")
    p_rn = e.f32_to_bf16_rne_u32(p_v, c_7fff_p)
    p_bf16 = e.tmp("pbf16")
    e.insn(f"{p_bf16} = v_lshrrev_b32_src0_inline {p_rn}, 16")
    c_48_v = e.v_mov(P_ROW_STRIDE, "c48p")
    sp_r = e.tmp("spr"); l16_2 = e.tmp("l162"); sp_o = e.tmp("spo"); sp_ad = e.tmp("spad")
    e.insn(f"{sp_r} = v_mul_lo_u32 {sh_v}, {c_48_v}")
    e.insn(f"{l16_2} = v_lshlrev_b32_src0_inline {l16_s}, 1")
    e.insn(f"{sp_o} = v_add_u32 {sp_r}, {l16_2}")
    e.insn(f"{sp_ad} = v_add_u32 %lds_base, {sp_o}")
    e.insn(f"ds_write_b16 {sp_ad}, {p_bf16} {{offset = {OFF_P}}}")

    new_l = e.tmp("newl")
    e.insn(f"{new_l} = v_fma_f32 {old_l}, {alpha}, {la4}")
    s_00010001 = e.s_mov(0x00010001, "sm01")
    sm_pair = e.tmp("smpair"); ex_sm = e.tmp("exsm"); ex_smc = e.tmp("exsmc")
    e.insn(f"{sm_pair} = concat({s_00010001}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    e.insn(f"{ex_sm}, {ex_smc} = s_and_saveexec_b64 {sm_pair}")
    e.insn(f"ds_write_b32 {sh_ad}, {new_m} {{offset = {OFF_M}}}")
    e.insn(f"ds_write_b32 {sh_ad}, {new_l} {{offset = {OFF_L}}}")
    e.insn(f"ds_write_b32 {sh_ad}, {alpha} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {ex_sm}")

    e.insn("s_barrier")

    # =========================================================================
    # Step 4: Populate s_v_xor[16] (aliased at offset 0!)
    # =========================================================================
    is_w_v = e.tmp("iswv")
    e.insn(f"{is_w_v} = s_cmp_lg_i32 %is_w_t, {s_0}")
    blk16_v, row_ld_v = emit_loader_coords("lv")

    ln_v4 = get_lane("lnv4")
    lh_v4 = get_lhalf("lhv4")
    ln_x16 = e.tmp("lx16"); bp_ad = e.tmp("bpad")
    e.insn(f"{ln_x16} = v_xor_b32_src0_inline {ln_v4}, 16")
    e.insn(f"{bp_ad} = v_lshlrev_b32_src0_inline {ln_x16}, 2")

    db32 = e.tmp("db32"); c_1040_v = e.v_mov(V_BLK_STRIDE, "c1040v")
    db32_o = e.tmp("db32o"); db32_ad = e.tmp("db32ad")
    e.insn(f"{db32} = v_lshrrev_b32_src0_inline {blk16_v}, 1")
    e.insn(f"{db32_o} = v_mul_lo_u32 {db32}, {c_1040_v}")
    e.insn(f"{db32_ad} = v_add_u32 %lds_base, {db32_o}")
    b16_p1 = e.tmp("b16p1"); b16_s1 = e.tmp("b16s1")
    kp_h2 = e.tmp("kph2")
    e.insn(f"{kp_h2} = s_lshr_b32 {kp_ld_s}, {s_2}")
    kp_h2_v = e.v_mov_copy(kp_h2, "kph2v")
    e.insn(f"{b16_p1} = v_and_b32_src0_inline {blk16_v}, 1")
    e.insn(f"{b16_s1} = v_lshlrev_b32_src0_inline {b16_p1}, 1")
    log_c = e.tmp("logc")
    e.insn(f"{log_c} = v_or_b32 {b16_s1}, {kp_h2_v}")
    dw_ic_s = e.tmp("dwics")
    e.insn(f"{dw_ic_s} = s_and_b32 {kp_ld_s}, {s_3}")
    dw_ic_v = e.v_mov_copy(dw_ic_s, "dwicv")
    lh_v64 = e.tmp("lhv64")
    e.insn(f"{lh_v64} = v_lshlrev_b32_src0_inline {lh_v4}, 6")
    c_p0 = e.v_mov(0x05040100, "vp0s"); c_p1 = e.v_mov(0x07060302, "vp1s")
    lh_is0 = e.tmp("lhis0")
    e.insn(f"{lh_is0} = v_cmp_eq_i32 {lh_v4}, {e.v_mov(0, 'zlh0')}")

    def write_v_half(own4, half_k, tag="vh"):
        for j in range(4):
            oj = own4[j]
            rj = e.tmp(f"{tag}r{j}")
            e.insn(f"{rj} = ds_bpermute_b32 {bp_ad}, {oj}")
            aj = e.tmp(f"{tag}a{j}"); bj = e.tmp(f"{tag}b{j}")
            e.insn(f"{aj} = v_cndmask_b32 {rj}, {oj}, {lh_is0}")
            e.insn(f"{bj} = v_cndmask_b32 {oj}, {rj}, {lh_is0}")
            pk0 = e.tmp(f"{tag}p0_{j}"); pk1 = e.tmp(f"{tag}p1_{j}"); pkw = e.tmp(f"{tag}pw_{j}")
            e.insn(f"{pk0} = v_perm_b32 {bj}, {aj}, {c_p0}")
            e.insn(f"{pk1} = v_perm_b32 {bj}, {aj}, {c_p1}")
            e.insn(f"{pkw} = v_cndmask_b32 {pk1}, {pk0}, {lh_is0}")
            if j == 0:
                xj = log_c
            else:
                xj = e.tmp(f"{tag}x{j}")
                e.insn(f"{xj} = v_xor_b32_src0_inline {log_c}, {j}")
            xs = e.tmp(f"{tag}xs{j}"); pdw = e.tmp(f"{tag}pd{j}")
            pbo = e.tmp(f"{tag}pb{j}"); off0 = e.tmp(f"{tag}o0_{j}"); vad = e.tmp(f"{tag}ad{j}")
            e.insn(f"{xs} = v_lshlrev_b32_src0_inline {xj}, 2")
            e.insn(f"{pdw} = v_or_b32 {xs}, {dw_ic_v}")
            e.insn(f"{pbo} = v_lshlrev_b32_src0_inline {pdw}, 2")
            e.insn(f"{off0} = v_add_u32 {lh_v64}, {pbo}")
            e.insn(f"{vad} = v_add_u32 {db32_ad}, {off0}")
            e.insn(f"ds_write_b32 {vad}, {pkw} {{offset = {(half_k * 8 + j * 2) * 64}}}")

    e.insn(f"low.cond_br {is_w_v}, ^lv_win, ^lv_comp : reg<amdgpu.scc>")

    e.label("^lv_win")
    wv_cnt = e.v_mov_copy("%cnt_t", "wvcntv")
    wv_ok = e.tmp("wvok")
    e.insn(f"{wv_ok} = v_cmp_lt_u32 {row_ld_v}, {wv_cnt}")
    wv_p0_b = e.tmp("wvp0bs")
    e.insn(f"{wv_p0_b} = s_add_u32 {w_begin_s}, %base_t")
    wv_p0_bv = e.v_mov_copy(wv_p0_b, "wvp0bv")
    wv_rm = e.v_mov_copy(ws_m1_s, "wvrm")
    wv_p0 = e.tmp("wvp0"); wv_sr = e.tmp("wvsr"); wv_sl = e.tmp("wvsl")
    wv_bp = e.v_mov_copy("%win_base_pos", "wvbp")
    wv_ir = e.tmp("wvir"); wv_s0 = e.tmp("wvs0"); wv_sf = e.tmp("wvsf")
    e.insn(f"{wv_p0} = v_add_u32 {wv_p0_bv}, {row_ld_v}")
    e.insn(f"{wv_sr} = v_and_b32 {wv_p0}, {wv_rm}")
    e.insn(f"{wv_sl} = v_sub_nc_u32 {wv_p0}, {wv_bp}")
    e.insn(f"{wv_ir} = v_cmp_ne_i32 {e.v_mov_copy('%win_is_ring', 'wvirv')}, {e.v_mov(0, 'zwvir')}")
    e.insn(f"{wv_s0} = v_cndmask_b32 {wv_sl}, {wv_sr}, {wv_ir}")
    e.insn(f"{wv_sf} = v_cndmask_b32 {e.v_mov(0, 'zwvs')}, {wv_s0}, {wv_ok}")
    wv_sb = e.tmp("wvsb"); wv_bb = e.tmp("wvbb"); wv_go = e.tmp("wvgo")
    e.insn(f"{wv_sb} = v_lshlrev_b32_src0_inline {wv_sf}, 10")
    e.insn(f"{wv_bb} = v_lshlrev_b32_src0_inline {blk16_v}, 5")
    e.insn(f"{wv_go} = v_add_u32 {wv_sb}, {wv_bb}")
    zwv = e.v_mov(0, "zwvm")
    for hk in range(2):
        wvq = e.tmp(f"wvq{hk}")
        e.insn(f"{wvq} = global_load_b128_saddr {wv_go}, %win_kv {{offset = {hk * 16}}}")
        own_hk = []
        for j in range(4):
            ej = e.tmp(f"wve{hk}_{j}"); mj = e.tmp(f"wvm{hk}_{j}")
            e.insn(f"{ej} = slice {wvq}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            e.insn(f"{mj} = v_cndmask_b32 {zwv}, {ej}, {wv_ok}")
            own_hk.append(mj)
        write_v_half(own_hk, hk, f"wvh{hk}")
    e.insn("low.br ^lv_done")

    e.label("^lv_comp")
    c_288_vc = e.v_mov(288, "c288vc")
    rv_r = e.tmp("rvr"); rv_bx8 = e.tmp("rvbx8")
    rv_pko = e.tmp("rvpko"); rv_sfo = e.tmp("rvsfo")
    rv_pka = e.tmp("rvpka"); rv_sfa = e.tmp("rvsfa")
    e.insn(f"{rv_r} = v_mul_lo_u32 {row_ld_v}, {c_288_vc}")
    e.insn(f"{rv_bx8} = v_lshlrev_b32_src0_inline {blk16_v}, 3")
    e.insn(f"{rv_pko} = v_add_u32 {rv_r}, {rv_bx8}")
    e.insn(f"{rv_sfo} = v_add_u32 {rv_r}, {blk16_v}")
    e.insn(f"{rv_pka} = v_add_u32 %lds_base, {rv_pko}")
    e.insn(f"{rv_sfa} = v_add_u32 %lds_base, {rv_sfo}")
    rv_pk64 = e.tmp("rvpk64"); rv_sf8 = e.tmp("rvsf8")
    e.insn(f"{rv_pk64} = ds_read_b64 {rv_pka} {{offset = {OFF_RAW}}}")
    e.insn(f"{rv_sf8} = ds_read_u8 {rv_sfa} {{offset = {OFF_RAW + 256}}}")
    rv_pkl = e.tmp("rvpkl"); rv_pkh = e.tmp("rvpkh")
    e.insn(f"{rv_pkl} = slice {rv_pk64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{rv_pkh} = slice {rv_pk64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")

    vc_7f = e.v_mov(0x7F, "v7f"); vc_78 = e.v_mov(0x78, "v78")
    vc_3c00 = e.v_mov(0x3C000000, "v3c"); vc_inv512 = e.v_mov(f32_u32(1.0 / 512.0), "vi512")
    vc_7fff = e.v_mov(0x7FFF, "v7fff")
    vc_07 = e.v_mov(0x07070707, "v07"); vc_08 = e.v_mov(0x08080808, "v08")
    vh_hi, vh_lo, vl_hi, vl_lo, vsgn = e.build_nvfp4_e4m3_tables(
        rv_sf8, vc_7f, vc_78, vc_3c00, vc_inv512, vc_7fff, "cv"
    )
    vc_sel0 = e.v_mov(0x05010400, "vsel0"); vc_sel1 = e.v_mov(0x07030602, "vsel1")
    vu0 = e.unpack_nvfp4_8_to_bf16x2(rv_pkl, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07, vc_08, vc_sel0, vc_sel1, "vu0")
    write_v_half(vu0, 0, "cvh0")
    vu1 = e.unpack_nvfp4_8_to_bf16x2(rv_pkh, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07, vc_08, vc_sel0, vc_sel1, "vu1")
    write_v_half(vu1, 1, "cvh1")
    e.insn("low.br ^lv_done")

    e.label("^lv_done")
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # =========================================================================
    # Step 5: Rescale o_acc[0..3] + PV (4x v_wmma_f32_16x16x16_bf16)
    #   Rescale BEFORE loading pf/v, and use one di at a time (or alpha[0..7] -> di=0..3)
    #   to keep peak VGPRs <= 96 (16w/SIMD = 2x occupancy)!
    # =========================================================================
    lh_pv = get_lhalf("lhpv")
    mh0_v = e.v_mov_copy(mh0_s, "mh0va")
    al_lh = e.tmp("allh"); al_off = e.tmp("aloff"); al_ad = e.tmp("alad")
    e.insn(f"{al_lh} = v_add_u32 {mh0_v}, {lh_pv}")
    e.insn(f"{al_off} = v_lshlrev_b32_src0_inline {al_lh}, 2")
    e.insn(f"{al_ad} = v_add_u32 %lds_base, {al_off}")

    al_vs = []
    for e_i in range(8):
        ae = e.tmp(f"alv{e_i}")
        e.insn(f"{ae} = ds_read_b32 {al_ad} {{offset = {OFF_ALPHA + e_i * 8}}}")
        al_vs.append(ae)

    # Rescale o_acc[0..3] FIRST so al_vs[0..7] DIE before pf/v0/v1 load!
    o_new = []
    for di in range(4):
        els = []
        for e_i in range(8):
            oe = e.tmp(f"oe{di}_{e_i}")
            sc_o = e.tmp(f"os{di}_{e_i}")
            e.insn(f"{oe} = slice %o_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{sc_o} = v_mul_f32 {oe}, {al_vs[e_i]}")
            els.append(sc_o)
        oc = e.tmp(f"ocr{di}")
        e.insn(f"{oc} = concat({', '.join(els)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        o_new.append(oc)

    e.insn("low.schedule.phase")
    l16_pv = get_lane16("l16pv")
    c_48_pv = e.v_mov(P_ROW_STRIDE, "c48pv")
    pm_row = e.tmp("pmrow"); pm_o = e.tmp("pmo"); pm_ad = e.tmp("pmad")
    e.insn(f"{pm_row} = v_add_u32 {mh0_v}, {l16_pv}")
    e.insn(f"{pm_o} = v_mul_lo_u32 {pm_row}, {c_48_pv}")
    e.insn(f"{pm_ad} = v_add_u32 %lds_base, {pm_o}")
    pf0 = e.tmp("pf0"); pf1 = e.tmp("pf1"); pf = e.tmp("pf")
    e.insn(f"{pf0} = ds_read_b128 {pm_ad} {{offset = {OFF_P}}}")
    e.insn(f"{pf1} = ds_read_b128 {pm_ad} {{offset = {OFF_P + 16}}}")
    e.insn(f"{pf} = concat({pf0}, {pf1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")

    # Emit 1 di at a time with low.schedule.phase so va0/va1 and vf reuse the EXACT same 8+2 VGPRs!
    o_outs = []
    for di in range(4):
        e.insn("low.schedule.phase")
        l16_d = get_lane16(f"l16d_{di}")
        v_swz_s = e.tmp(f"vswzs_{di}"); v_swz = e.tmp(f"vswz_{di}"); l16_64 = e.tmp(f"l1664_{di}")
        e.insn(f"{v_swz_s} = v_lshrrev_b32_src0_inline {l16_d}, 1")
        e.insn(f"{v_swz} = v_and_b32_src0_inline {v_swz_s}, 3")
        e.insn(f"{l16_64} = v_lshlrev_b32_src0_inline {l16_d}, 6")
        dg2_s = e.tmp(f"dg2s_{di}")
        e.insn(f"{dg2_s} = s_lshl_b32 {d_grp_s}, {s_1}")
        if (di >> 1) == 0:
            db32_s = dg2_s
        else:
            db32_s = e.tmp(f"db32s_{di}")
            e.insn(f"{db32_s} = s_or_b32 {dg2_s}, {s_1}")
        db_off_s = e.tmp(f"dbo_{di}")
        e.insn(f"{db_off_s} = s_mul_i32 {db32_s}, {e.s_mov(V_BLK_STRIDE, f'svb{di}')}")
        db_off_v = e.v_mov_copy(db_off_s, f"dbov_{di}")
        vb0 = e.tmp(f"vb0_{di}"); vb1 = e.tmp(f"vb1_{di}")
        e.insn(f"{vb0} = v_add_u32 {db_off_v}, {l16_64}")
        e.insn(f"{vb1} = v_add_u32 %lds_base, {vb0}")
        half_c = (di & 1) << 1
        if half_c == 0:
            c0_x = v_swz
        else:
            c0_x = e.tmp(f"c0x_{di}")
            e.insn(f"{c0_x} = v_xor_b32_src0_inline {v_swz}, {half_c}")
        c1_x = e.tmp(f"c1x_{di}")
        e.insn(f"{c1_x} = v_xor_b32_src0_inline {v_swz}, {half_c | 1}")
        c0_b = e.tmp(f"c0b_{di}"); c1_b = e.tmp(f"c1b_{di}")
        va0 = e.tmp(f"va0_{di}"); va1 = e.tmp(f"va1_{di}")
        e.insn(f"{c0_b} = v_lshlrev_b32_src0_inline {c0_x}, 4")
        e.insn(f"{c1_b} = v_lshlrev_b32_src0_inline {c1_x}, 4")
        e.insn(f"{va0} = v_add_u32 {vb1}, {c0_b}")
        e.insn(f"{va1} = v_add_u32 {vb1}, {c1_b}")
        v0 = e.tmp(f"v0_{di}"); v1 = e.tmp(f"v1_{di}"); vf = e.tmp(f"vf_{di}")
        e.insn(f"{v0} = ds_read_b128 {va0}")
        e.insn(f"{v1} = ds_read_b128 {va1}")
        e.insn(f"{vf} = concat({v0}, {v1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        oi = e.tmp(f"pvi_{di}"); oo = e.tmp(f"pvo_{di}")
        e.insn(f"{oi} = copy {o_new[di]} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
        e.insn(f"{oo} = v_wmma_f32_16x16x16_bf16 {pf}, {vf}, {oi}")
        o_outs.append(oo)

    e.insn("s_barrier")
    ti_nx = e.tmp("tinx")
    e.insn(f"{ti_nx} = s_add_u32 %tile_i, {s_1}")
    phi_nx = [f"{ti_nx}: reg<amdgpu.sgpr>"] + [f"{o}: reg<amdgpu.vgpr x8>" for o in o_outs]
    e.insn(f"low.br ^tl_hdr({', '.join(phi_nx)})")

    # =========================================================================
    # Step 6: Epilogue (normalize by rcp(s_l), stage ep_u16, NT store BF16)
    # =========================================================================
    e.label("^tl_done")
    is_w0_ep = e.tmp("iw0ep")
    e.insn(f"{is_w0_ep} = s_cmp_eq_i32 {w_s}, {s_0}")
    e.insn(f"low.cond_br {is_w0_ep}, ^ep_invl, ^ep_stage_sync : reg<amdgpu.scc>")
    e.label("^ep_invl")
    ln_ep = get_lane("lnep")
    ln_x4_ep = e.tmp("lnx4ep")
    e.insn(f"{ln_x4_ep} = v_lshlrev_b32_src0_inline {ln_ep}, 2")
    el_ad = e.tmp("elad"); el_v = e.tmp("elv"); el_inv = e.tmp("elinv")
    e.insn(f"{el_ad} = v_add_u32 %lds_base, {ln_x4_ep}")
    e.insn(f"{el_v} = ds_read_b32 {el_ad} {{offset = {OFF_L}}}")
    e.insn(f"{el_inv} = v_rcp_f32 {el_v}")
    e.insn(f"ds_write_b32 {el_ad}, {el_inv} {{offset = {OFF_ALPHA}}}")
    e.insn("low.br ^ep_stage_sync")

    e.label("^ep_stage_sync")
    e.insn("s_barrier")

    l16_ep = get_lane16("l16ep")
    lh_ep = get_lhalf("lhep")
    c_1056 = e.v_mov(EP_ROW_STRIDE, "c1056")
    c_7fff_ep = e.v_mov(0x7FFF, "c7fep")
    mh0_ve = e.v_mov_copy(mh0_s, "mh0ve")
    ep_hl0 = e.tmp("ephl0"); ep_ao = e.tmp("epao"); ep_aa = e.tmp("epaa")
    e.insn(f"{ep_hl0} = v_add_u32 {mh0_ve}, {lh_ep}")
    e.insn(f"{ep_ao} = v_lshlrev_b32_src0_inline {ep_hl0}, 2")
    e.insn(f"{ep_aa} = v_add_u32 %lds_base, {ep_ao}")
    ep_dw_v = e.v_mov_copy(dw_s, "epdwv")
    ep_c0 = e.tmp("epc0"); ep_c1 = e.tmp("epc1"); ep_c2 = e.tmp("epc2")
    e.insn(f"{ep_c0} = v_lshlrev_b32_src0_inline {l16_ep}, 1")
    e.insn(f"{ep_c1} = v_add_u32 {ep_c0}, {ep_dw_v}")
    e.insn(f"{ep_c2} = v_add_u32 %lds_base, {ep_c1}")

    ob_lo = e.tmp("oblo"); ob_hi = e.tmp("obhi")
    e.insn(f"{ob_lo} = s_mul_i32 %by, %out_stride")
    e.insn(f"{ob_hi} = s_mul_hi_u32 %by, %out_stride")
    ob_bl, ob_bh = e.s_mul_u64_u32(ob_lo, ob_hi, s_2, "obb")
    out_tok_ptr = e.ptr_add_s_u64("%out_bf16", ob_bl, ob_bh)

    for hp in range(2):
        if hp > 0:
            e.insn("s_barrier")
        is_hp = e.tmp(f"ishp{hp}")
        hp_s = e.s_mov(hp, f"hps{hp}")
        e.insn(f"{is_hp} = s_cmp_eq_i32 {m_grp_s}, {hp_s}")
        e.insn(f"low.cond_br {is_hp}, ^ep_wr_{hp}, ^ep_rd_sync_{hp} : reg<amdgpu.scc>")
        e.label(f"^ep_wr_{hp}")
        h_in16_rb = e.tmp(f"h16r{hp}"); h_in16_b = e.tmp(f"h16b{hp}")
        e.insn(f"{h_in16_rb} = v_mul_lo_u32 {lh_ep}, {c_1056}")
        e.insn(f"{h_in16_b} = v_add_u32 {ep_c2}, {h_in16_rb}")
        for e_i in range(8):
            inv_e = e.tmp(f"inve{hp}_{e_i}")
            e.insn(f"{inv_e} = ds_read_b32 {ep_aa} {{offset = {OFF_ALPHA + e_i * 8}}}")
            for di in range(4):
                oe = e.tmp(f"foe{hp}_{e_i}_{di}")
                e.insn(f"{oe} = slice %o_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                sc_e = e.tmp(f"fsc{hp}_{e_i}_{di}")
                e.insn(f"{sc_e} = v_mul_f32 {oe}, {inv_e}")
                rn_e = e.f32_to_bf16_rne_u32(sc_e, c_7fff_ep)
                bf_e = e.tmp(f"fbf{hp}_{e_i}_{di}")
                e.insn(f"{bf_e} = v_lshrrev_b32_src0_inline {rn_e}, 16")
                e.insn(f"ds_write_b16 {h_in16_b}, {bf_e} {{offset = {e_i * 2 * EP_ROW_STRIDE + di * 32}}}")
        e.insn(f"low.br ^ep_rd_sync_{hp}")
        e.label(f"^ep_rd_sync_{hp}")
        e.insn("s_barrier")

        h_out_b_s = e.tmp(f"hobs{hp}")
        e.insn(f"{h_out_b_s} = s_add_u32 {h0_s}, {e.s_mov(hp * 16, f'hp16_{hp}')}")
        h_out_off_s = e.tmp(f"hoos{hp}")
        e.insn(f"{h_out_off_s} = s_lshl_b32 {h_out_b_s}, {e.s_mov(10, f's10_{hp}')}")
        dst_ptr = e.ptr_add_s_u64(out_tok_ptr, h_out_off_s)
        for k in range(2):
            if k == 0:
                idx = "%tid"
            else:
                idx = e.tmp(f"sidx{hp}_{k}")
                e.insn(f"{idx} = v_add_u32 %tid, {e.v_mov(512, f'c512_{hp}_{k}')}")
            hl = e.tmp(f"shl{hp}_{k}"); c8 = e.tmp(f"sc8{hp}_{k}")
            e.insn(f"{hl} = v_lshrrev_b32_src0_inline {idx}, 6")
            e.insn(f"{c8} = v_and_b32_src0_inline {idx}, 63")
            lrb = e.tmp(f"slrb{hp}_{k}"); c8b = e.tmp(f"sc8b{hp}_{k}")
            lrd_o = e.tmp(f"slro{hp}_{k}"); lrd_a = e.tmp(f"slra{hp}_{k}")
            e.insn(f"{lrb} = v_mul_lo_u32 {hl}, {c_1056}")
            e.insn(f"{c8b} = v_lshlrev_b32_src0_inline {c8}, 4")
            e.insn(f"{lrd_o} = v_add_u32 {lrb}, {c8b}")
            e.insn(f"{lrd_a} = v_add_u32 %lds_base, {lrd_o}")
            gv = e.tmp(f"sgv{hp}_{k}")
            e.insn(f"{gv} = ds_read_b128 {lrd_a}")
            go_o = e.tmp(f"sgoo{hp}_{k}")
            e.insn(f"{go_o} = v_lshlrev_b32_src0_inline {idx}, 4")
            e.insn(f"global_store_b128_saddr {go_o}, {gv}, {dst_ptr} {{slc = 1, dlc = 1}}")

    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w512 = index.constant 512 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w512, %one, %one) : index")
    e.emit("} launch(%out_bf16: buffer, %q_bf16: buffer, %win_kv: buffer, %comp_kv: buffer, %comp_idxs: buffer, %attn_sink: buffer, %win_size: i32, %win_is_ring: i32, %win_base_pos: i32, %n_comp_sel: i32, %H: i32, %start_pos: i32, %scale_bits: i32, %out_stride: i32, %q_stride: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_bf16, %q_bf16, %win_kv, %comp_kv, %comp_idxs, %attn_sink, %win_size, %win_is_ring, %win_base_pos, %n_comp_sel, %H, %start_pos, %scale_bits, %out_stride, %q_stride)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()




# ---- Shared RHT-128 / IU8 / Wave-Reduce Helpers (Steps 3 & 4) ----
import math as _math

_U32_C_ABS = 0x7FFFFFFF
_U32_C_EPS_RAW = f32_u32(1e-8 * _math.sqrt(128.0))
_U32_C_127 = f32_u32(127.0)
_U32_C_M127 = f32_u32(-127.0)
_U32_C_4_127_INV128 = f32_u32((4.0 / 127.0) / _math.sqrt(128.0))
_U32_C_M127_625 = f32_u32(-127.625)
_IU8_SEL_04 = 0x00000400
_IU8_SEL_5410 = 0x05040100


def _apply_sign_4(e: Emitter, vals, su_base, su_byte_off_v, lane):
    lw = e.tmp("lw"); lwx4 = e.tmp("lwx4"); ad = e.tmp("suad"); u32 = e.tmp("su32")
    ln = e.tmp("suln"); sh = e.tmp("sush"); su4 = e.tmp("su4")
    e.insn(f"{lw} = v_lshrrev_b32_src0_inline {lane}, 3")
    e.insn(f"{lwx4} = v_lshlrev_b32_src0_inline {lw}, 2")
    e.insn(f"{ad} = v_add_u32 {su_byte_off_v}, {lwx4}")
    e.insn(f"{u32} = global_load_b32_saddr {ad}, {su_base}")
    e.insn(f"{ln} = v_and_b32_src0_inline {lane}, 7")
    e.insn(f"{sh} = v_lshlrev_b32_src0_inline {ln}, 2")
    e.insn(f"{su4} = v_lshrrev_b32 {sh}, {u32}")
    out = []
    for j in range(4):
        if j == 0:
            src = su4
        else:
            src = e.tmp("sus")
            e.insn(f"{src} = v_lshrrev_b32_src0_inline {su4}, {j}")
        sb = e.tmp("sb"); sm = e.tmp("sm"); vf = e.tmp("vf")
        e.insn(f"{sb} = v_and_b32_src0_inline {src}, 1")
        e.insn(f"{sm} = v_lshlrev_b32_src0_inline {sb}, 31")
        e.insn(f"{vf} = v_xor_b32 {vals[j]}, {sm}")
        out.append(vf)
    return out


def _fwht128_wave4(e: Emitter, vals, lane):
    v0, v1, v2, v3 = vals
    a = e.tmp("fa"); b = e.tmp("fb"); c = e.tmp("fc"); d = e.tmp("fd")
    r0 = e.tmp("r0"); r1 = e.tmp("r1"); r2 = e.tmp("r2"); r3 = e.tmp("r3")
    e.insn(f"{a} = v_add_f32 {v0}, {v1}")
    e.insn(f"{b} = v_sub_f32 {v0}, {v1}")
    e.insn(f"{c} = v_add_f32 {v2}, {v3}")
    e.insn(f"{d} = v_sub_f32 {v2}, {v3}")
    e.insn(f"{r0} = v_add_f32 {a}, {c}")
    e.insn(f"{r1} = v_add_f32 {b}, {d}")
    e.insn(f"{r2} = v_sub_f32 {a}, {c}")
    e.insn(f"{r3} = v_sub_f32 {b}, {d}")
    cur = [r0, r1, r2, r3]
    for sh_bit, stride in enumerate([1, 2, 4, 8, 16]):
        cm = e.v_mov(stride, f"cm{stride}")
        xl = e.tmp("xl"); xa = e.tmp("xa")
        e.insn(f"{xl} = v_xor_b32 {lane}, {cm}")
        e.insn(f"{xa} = v_lshlrev_b32_src0_inline {xl}, 2")
        if sh_bit == 0:
            up = e.tmp("up")
            e.insn(f"{up} = v_and_b32_src0_inline {lane}, 1")
        else:
            us = e.tmp("us"); up = e.tmp("up")
            e.insn(f"{us} = v_lshrrev_b32_src0_inline {lane}, {sh_bit}")
            e.insn(f"{up} = v_and_b32_src0_inline {us}, 1")
        sg = e.tmp("sg")
        e.insn(f"{sg} = v_lshlrev_b32_src0_inline {up}, 31")
        nxt = []
        for j in range(4):
            o = e.tmp("fo"); vs = e.tmp("fvs"); n = e.tmp("fn")
            e.insn(f"{o} = ds_bpermute_b32 {xa}, {cur[j]}")
            e.insn(f"{vs} = v_xor_b32 {cur[j]}, {sg}")
            e.insn(f"{n} = v_add_f32 {o}, {vs}")
            nxt.append(n)
        cur = nxt
    return cur


def _wave_reduce_max_f32(e: Emitter, val, lx16):
    cur = val
    for ctrl in (353, 354, 356, 360):
        o = e.tmp("rmo"); n = e.tmp("rmn")
        e.insn(f"{o} = v_mov_b32_dpp16 {cur} {{dpp_ctrl = {ctrl}}}")
        e.insn(f"{n} = v_max_f32 {cur}, {o}")
        cur = n
    p = e.tmp("rmp"); out = e.tmp("rmf")
    e.insn(f"{p} = ds_bpermute_b32 {lx16}, {cur}")
    e.insn(f"{out} = v_max_f32 {cur}, {p}")
    return out


def _wave_reduce_sum_f32(e: Emitter, val, lx16):
    cur = val
    for ctrl in (353, 354, 356, 360):
        o = e.tmp("rso"); n = e.tmp("rsn")
        e.insn(f"{o} = v_mov_b32_dpp16 {cur} {{dpp_ctrl = {ctrl}}}")
        e.insn(f"{n} = v_add_f32 {cur}, {o}")
        cur = n
    p = e.tmp("rsp"); out = e.tmp("rsf")
    e.insn(f"{p} = ds_bpermute_b32 {lx16}, {cur}")
    e.insn(f"{out} = v_add_f32 {cur}, {p}")
    return out


def _wave_reduce_sum_i32(e: Emitter, val, lx16):
    cur = val
    for ctrl in (353, 354, 356, 360):
        o = e.tmp("wso"); n = e.tmp("wsn")
        e.insn(f"{o} = v_mov_b32_dpp16 {cur} {{dpp_ctrl = {ctrl}}}")
        e.insn(f"{n} = v_add_u32 {cur}, {o}")
        cur = n
    p = e.tmp("wsp"); out = e.tmp("wsf")
    e.insn(f"{p} = ds_bpermute_b32 {lx16}, {cur}")
    e.insn(f"{out} = v_add_u32 {cur}, {p}")
    return out


def _quant4_i8(e: Emitter, vals, inv_s, c_127, c_m127, sel_04, sel_5410, sum_acc):
    qi = []
    sa = sum_acc
    for j in range(4):
        sc = e.tmp(f"qsc{j}"); c0 = e.tmp(f"qc0_{j}"); c1 = e.tmp(f"qc1_{j}")
        rn = e.tmp(f"qrn{j}"); iv = e.tmp(f"qiv{j}"); sa_n = e.tmp(f"qsa{j}")
        e.insn(f"{sc} = v_mul_f32 {vals[j]}, {inv_s}")
        e.insn(f"{c0} = v_min_f32 {sc}, {c_127}")
        e.insn(f"{c1} = v_max_f32 {c0}, {c_m127}")
        e.insn(f"{rn} = v_rndne_f32 {c1}")
        e.insn(f"{iv} = v_cvt_i32_f32 {rn}")
        e.insn(f"{sa_n} = v_add_u32 {sa}, {iv}")
        qi.append(iv)
        sa = sa_n
    p01 = e.tmp("qp01"); p23 = e.tmp("qp23"); pk = e.tmp("qpk")
    e.insn(f"{p01} = v_perm_b32 {qi[1]}, {qi[0]}, {sel_04}")
    e.insn(f"{p23} = v_perm_b32 {qi[3]}, {qi[2]}, {sel_04}")
    e.insn(f"{pk} = v_perm_b32 {p23}, {p01}, {sel_5410}")
    return pk, sa


def _emit_woa8_i8_epilogue(e: Emitter, EP_ROW_STRIDE, OFF_ALPHA, OFF_L, get_lane, get_lane16, get_lhalf,
                           w_s, m_grp_s, dw_s, h0_s, mh0_s, s_0, s_1, s_2, s_3, s_4, s_5, s_7):
    OFF_RED = 16896  # dead OFF_RAW region (16 x 4 B = 64 B)
    l16_ep = get_lane16("l16ep")
    lh_ep = get_lhalf("lhep")
    c_1056 = e.v_mov(EP_ROW_STRIDE, "c1056")
    c_7fff_ep = e.v_mov(0x7FFF, "c7fep")
    c_ffff0000 = e.v_mov(0xFFFF0000, "cf0000e")
    mh0_ve = e.v_mov_copy(mh0_s, "mh0ve")
    ep_hl0 = e.tmp("ephl0"); ep_ao = e.tmp("epao"); ep_aa = e.tmp("epaa")
    e.insn(f"{ep_hl0} = v_add_u32 {mh0_ve}, {lh_ep}")
    e.insn(f"{ep_ao} = v_lshlrev_b32_src0_inline {ep_hl0}, 2")
    e.insn(f"{ep_aa} = v_add_u32 %lds_base, {ep_ao}")
    ep_dw_v = e.v_mov_copy(dw_s, "epdwv")
    ep_c0 = e.tmp("epc0"); ep_c1 = e.tmp("epc1"); ep_c2 = e.tmp("epc2")
    e.insn(f"{ep_c0} = v_lshlrev_b32_src0_inline {l16_ep}, 1")
    e.insn(f"{ep_c1} = v_add_u32 {ep_c0}, {ep_dw_v}")
    e.insn(f"{ep_c2} = v_add_u32 %lds_base, {ep_c1}")

    ln = get_lane("ewln")
    c16_v = e.v_mov(16, "ewc16")
    lxor16 = e.tmp("ewx16"); lxa16 = e.tmp("ewa16")
    e.insn(f"{lxor16} = v_xor_b32 {ln}, {c16_v}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lxor16}, 2")
    w_x4_s = e.tmp("eww4s"); w_x4_v = e.tmp("eww4v")
    e.insn(f"{w_x4_s} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{w_x4_v} = v_mov_b32_copy {w_x4_s}")
    lds_red_w = e.tmp("ewlrw")
    e.insn(f"{lds_red_w} = v_add_u32 %lds_base, {w_x4_v}")

    # Precompute RoPE table base for token (start_pos + by)
    pos_s = e.tmp("eppos"); r_row_s = e.tmp("eprrs")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")
    e.insn(f"{r_row_s} = s_lshl_b32 {pos_s}, {s_7}")  # 32 * 4 = 128 B/pos
    rcos_tok = e.ptr_add_s_u64("%rope_cos", r_row_s)
    rsin_tok = e.ptr_add_s_u64("%rope_sin", r_row_s)
    p_idx = e.tmp("eppidx"); p_off = e.tmp("eppoff")
    e.insn(f"{p_idx} = v_and_b32_src0_inline {ln}, 15")
    e.insn(f"{p_off} = v_lshlrev_b32_src0_inline {p_idx}, 3")  # 2 floats/lane = 8 B
    is_hi16 = e.tmp("ephi16")
    e.insn(f"{is_hi16} = v_cmp_ge_u32 {ln}, {c16_v}")

    dblk_s = e.tmp("ewdblk"); is_rope_blk = e.tmp("ewirpb")
    e.insn(f"{dblk_s} = s_and_b32 {w_s}, {s_3}")
    e.insn(f"{is_rope_blk} = s_cmp_eq_i32 {dblk_s}, {s_3}")

    g_base_s = e.tmp("ewgb")
    e.insn(f"{g_base_s} = s_lshl_b32 %bx, {s_2}")  # bx * 4 groups per WG
    s_16 = e.s_mov(16, "ews16")
    s_4352 = e.s_mov(4352, "ews4352")
    c_abs = e.v_mov(_U32_C_ABS, "ewabs")
    c_eps = e.v_mov(_U32_C_EPS_RAW, "eweps")
    c_127 = e.v_mov(_U32_C_127, "ew127")
    c_m127 = e.v_mov(_U32_C_M127, "ewm127")
    c_4_127 = e.v_mov(_U32_C_4_127_INV128, "ew4127")
    c_m127_625 = e.v_mov(_U32_C_M127_625, "ewm1276")
    sel_04 = e.v_mov(_IU8_SEL_04, "ews04")
    sel_5410 = e.v_mov(_IU8_SEL_5410, "ews5410")
    v0 = e.v_mov(0, "ewv0")
    lx4 = e.tmp("ewlx4")
    e.insn(f"{lx4} = v_lshlrev_b32_src0_inline {ln}, 2")
    ln_x8 = e.tmp("ewlx8")
    e.insn(f"{ln_x8} = v_lshlrev_b32_src0_inline {ln}, 3")

    # Unconditional 2x b64 load of exact FP64-precomputed cos/sin (masked for dblk==3 && lane>=16)
    c_pair = e.tmp("ewcp"); s_pair = e.tmp("ewsp")
    e.insn(f"{c_pair} = global_load_b64_saddr {p_off}, {rcos_tok}")
    e.insn(f"{s_pair} = global_load_b64_saddr {p_off}, {rsin_tok}")
    c0_r = e.tmp("ewc0r"); c1_r = e.tmp("ewc1r"); s0_r = e.tmp("ews0r"); s1_r = e.tmp("ews1r")
    e.insn(f"{c0_r} = slice {c_pair}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{c1_r} = slice {c_pair}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{s0_r} = slice {s_pair}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{s1_r} = slice {s_pair}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")

    for hp in range(2):
        if hp > 0:
            e.insn("s_barrier")
        is_hp = e.tmp(f"ishp{hp}")
        hp_s = e.s_mov(hp, f"hps{hp}")
        e.insn(f"{is_hp} = s_cmp_eq_i32 {m_grp_s}, {hp_s}")
        e.insn(f"low.cond_br {is_hp}, ^ep_wr_{hp}, ^ep_rd_sync_{hp} : reg<amdgpu.scc>")
        e.label(f"^ep_wr_{hp}")
        h_in16_rb = e.tmp(f"h16r{hp}"); h_in16_b = e.tmp(f"h16b{hp}")
        e.insn(f"{h_in16_rb} = v_mul_lo_u32 {lh_ep}, {c_1056}")
        e.insn(f"{h_in16_b} = v_add_u32 {ep_c2}, {h_in16_rb}")
        for e_i in range(8):
            inv_e = e.tmp(f"inve{hp}_{e_i}")
            e.insn(f"{inv_e} = ds_read_b32 {ep_aa} {{offset = {OFF_ALPHA + e_i * 8}}}")
            for di in range(4):
                oe = e.tmp(f"foe{hp}_{e_i}_{di}")
                e.insn(f"{oe} = slice %o_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                sc_e = e.tmp(f"fsc{hp}_{e_i}_{di}")
                e.insn(f"{sc_e} = v_mul_f32 {oe}, {inv_e}")
                rn_e = e.f32_to_bf16_rne_u32(sc_e, c_7fff_ep)
                bf_e = e.tmp(f"fbf{hp}_{e_i}_{di}")
                e.insn(f"{bf_e} = v_lshrrev_b32_src0_inline {rn_e}, 16")
                e.insn(f"ds_write_b16 {h_in16_b}, {bf_e} {{offset = {e_i * 2 * EP_ROW_STRIDE + di * 32}}}")
        e.insn(f"low.br ^ep_rd_sync_{hp}")
        e.label(f"^ep_rd_sync_{hp}")
        e.insn("s_barrier")

        for gl in range(2):
            if gl > 0:
                e.insn("s_barrier")
            g_off_s = e.s_mov(hp * 2 + gl, f"goff_{hp}_{gl}")
            g_s = e.tmp(f"gs_{hp}_{gl}")
            e.insn(f"{g_s} = s_add_u32 {g_base_s}, {g_off_s}")
            su_g = e.tmp(f"sug_{hp}_{gl}")
            e.insn(f"{su_g} = s_mul_i32 {g_s}, %su_g_stride")
            og_lo = e.tmp(f"ogl_{hp}_{gl}"); og_hi = e.tmp(f"ogh_{hp}_{gl}")
            e.insn(f"{og_lo} = s_mul_i32 {g_s}, %out_g_stride")
            e.insn(f"{og_hi} = s_mul_hi_u32 {g_s}, %out_g_stride")
            out_g_ptr = e.ptr_add_s_u64("%out_i8", og_lo, og_hi)
            ot_lo = e.tmp(f"otl_{hp}_{gl}"); ot_hi = e.tmp(f"oth_{hp}_{gl}")
            e.insn(f"{ot_lo} = s_mul_i32 %by, {s_4352}")
            e.insn(f"{ot_hi} = s_mul_hi_u32 %by, {s_4352}")
            out_gt_ptr = e.ptr_add_s_u64(out_g_ptr, ot_lo, ot_hi)

            hfs = []
            for bi in range(2):
                b_s = e.tmp(f"bs_{hp}_{gl}_{bi}")
                if bi == 0:
                    b_s = w_s
                else:
                    e.insn(f"{b_s} = s_add_u32 {w_s}, {s_16}")
                h_ing = e.tmp(f"hing_{hp}_{gl}_{bi}")
                e.insn(f"{h_ing} = s_lshr_b32 {b_s}, {s_2}")
                h_inhp = e.tmp(f"hihp_{hp}_{gl}_{bi}")
                if gl == 0:
                    h_inhp = h_ing
                else:
                    e.insn(f"{h_inhp} = s_add_u32 {h_ing}, {e.s_mov(8, f's8_{hp}_{gl}_{bi}')}")
                hr_b = e.tmp(f"hrb_{hp}_{gl}_{bi}")
                e.insn(f"{hr_b} = s_mul_i32 {h_inhp}, {e.s_mov(EP_ROW_STRIDE, f'ers_{hp}_{gl}_{bi}')}")
                db_b = e.tmp(f"dbb_{hp}_{gl}_{bi}")
                e.insn(f"{db_b} = s_lshl_b32 {dblk_s}, {e.s_mov(8, f's8d_{hp}_{gl}_{bi}')}") # dblk * 128 * 2 = dblk * 256
                hb_s = e.tmp(f"hbs_{hp}_{gl}_{bi}")
                e.insn(f"{hb_s} = s_add_u32 {hr_b}, {db_b}")
                hb_v = e.v_mov_copy(hb_s, f"hbv_{hp}_{gl}_{bi}")
                lad0 = e.tmp(f"l0_{hp}_{gl}_{bi}"); lad = e.tmp(f"la_{hp}_{gl}_{bi}")
                e.insn(f"{lad0} = v_add_u32 %lds_base, {hb_v}")
                e.insn(f"{lad} = v_add_u32 {lad0}, {ln_x8}")
                bv = e.tmp(f"bv_{hp}_{gl}_{bi}")
                e.insn(f"{bv} = ds_read_b64 {lad}")
                w0 = e.tmp(f"w0_{hp}_{gl}_{bi}"); w1 = e.tmp(f"w1_{hp}_{gl}_{bi}")
                e.insn(f"{w0} = slice {bv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
                e.insn(f"{w1} = slice {bv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
                fs = [
                    e.bf16_to_f32_lo(w0, f"f0_{hp}_{gl}_{bi}"),
                    e.bf16_to_f32_hi(w0, c_ffff0000, f"f1_{hp}_{gl}_{bi}"),
                    e.bf16_to_f32_lo(w1, f"f2_{hp}_{gl}_{bi}"),
                    e.bf16_to_f32_hi(w1, c_ffff0000, f"f3_{hp}_{gl}_{bi}"),
                ]
                # Apply inverse RoPE if dblk == 3 && lane >= 16:
                #   y0 = x0*c + x1*s;  y1 = x1*c - x0*s;
                r_fs = []
                for pi, (cc, ss) in enumerate([(c0_r, s0_r), (c1_r, s1_r)]):
                    x0, x1 = fs[2*pi], fs[2*pi + 1]
                    t0 = e.tmp(f"rt0_{hp}_{gl}_{bi}_{pi}"); t1 = e.tmp(f"rt1_{hp}_{gl}_{bi}_{pi}")
                    y0 = e.tmp(f"ry0_{hp}_{gl}_{bi}_{pi}"); y1 = e.tmp(f"ry1_{hp}_{gl}_{bi}_{pi}")
                    e.insn(f"{t0} = v_mul_f32 {x1}, {ss}")
                    e.insn(f"{y0} = v_fma_f32 {x0}, {cc}, {t0}")
                    e.insn(f"{t1} = v_mul_f32 {x1}, {cc}")
                    m1 = e.tmp(f"rm1_{hp}_{gl}_{bi}_{pi}")
                    e.insn(f"{m1} = v_mul_f32 {x0}, {ss}")
                    e.insn(f"{y1} = v_sub_f32 {t1}, {m1}")
                    m0_s = e.tmp(f"ms0_{hp}_{gl}_{bi}_{pi}"); m1_s = e.tmp(f"ms1_{hp}_{gl}_{bi}_{pi}")
                    e.insn(f"{m0_s} = v_cndmask_b32 {x0}, {y0}, {is_hi16}")
                    e.insn(f"{m1_s} = v_cndmask_b32 {x1}, {y1}, {is_hi16}")
                    r_fs.extend([m0_s, m1_s])
                # Scalar branch select between fs (dblk!=3) and r_fs (dblk==3) via sgpr->vgpr mask?
                # Even cleaner: zero-overhead s_cselect/branch into LDS? No, compute r_fs -> v_cndmask with wave-uniform!
                # Use a uniform branch: if is_rope_blk, use r_fs, else fs! Wait - easiest is sgpr->vcc via s_cmp:
                # Emit exact v_cndmask using uniform %is_rb_v? Wait: just use dblk==3 check as scalar branch on 4 values via v_mov_b32:
                # Even simpler: multiply s_eff = is_rope_blk ? ss : 0, c_eff = is_rope_blk ? cc : 1!
                # Wait: we already computed r_fs; redo compactly using dblk_mask below!
                su_off_s = e.tmp(f"suos_{hp}_{gl}_{bi}"); su_b_s = e.tmp(f"subs_{hp}_{gl}_{bi}")
                e.insn(f"{su_b_s} = s_lshl_b32 {b_s}, {s_4}")
                e.insn(f"{su_off_s} = s_add_u32 {su_g}, {su_b_s}")
                su_off_v = e.v_mov_copy(su_off_s, f"suov_{hp}_{gl}_{bi}")
                # Select rotated values if is_rope_blk using %rb_mask (s_cmp -> v_cndmask):
                rb_s = e.tmp(f"rbs_{hp}_{gl}_{bi}")
                e.insn(f"{rb_s} = s_cselect_b32 {e.s_mov(1, f's1rb_{hp}_{gl}_{bi}')}, {s_0}, {is_rope_blk}")
                rb_v = e.v_mov_copy(rb_s, f"rbv_{hp}_{gl}_{bi}")
                rb_cmp = e.tmp(f"rbc_{hp}_{gl}_{bi}")
                e.insn(f"{rb_cmp} = v_cmp_gt_u32 {rb_v}, {v0}")
                sel_fs = []
                for j in range(4):
                    sf_j = e.tmp(f"sfs_{hp}_{gl}_{bi}_{j}")
                    e.insn(f"{sf_j} = v_cndmask_b32 {fs[j]}, {r_fs[j]}, {rb_cmp}")
                    sel_fs.append(sf_j)
                sg_f = _apply_sign_4(e, sel_fs, "%su_base", su_off_v, ln)
                hf = _fwht128_wave4(e, sg_f, ln)
                hfs.append((b_s, hf))

            # Reduce amax across both blocks (hf0, hf1) and all 16 waves
            am = v0
            for _, hf in hfs:
                for j in range(4):
                    af = e.tmp(f"af_{hp}_{gl}_{j}"); amn = e.tmp(f"amn_{hp}_{gl}_{j}")
                    e.insn(f"{af} = v_and_b32 {hf[j]}, {c_abs}")
                    e.insn(f"{amn} = v_max_f32 {am}, {af}")
                    am = amn
            wmax = _wave_reduce_max_f32(e, am, lxa16)
            e.insn(f"ds_write_b32 {lds_red_w}, {wmax} {{offset = {OFF_RED}}}")
            e.insn("s_barrier")
            rm = e.tmp(f"rm0_{hp}_{gl}")
            e.insn(f"{rm} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
            for wi in range(1, 16):
                rv = e.tmp(f"rmv_{hp}_{gl}_{wi}"); rn = e.tmp(f"rmn_{hp}_{gl}_{wi}")
                e.insn(f"{rv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
                e.insn(f"{rn} = v_max_f32 {rm}, {rv}")
                rm = rn
            am_c = e.tmp(f"amc_{hp}_{gl}"); inv_am = e.tmp(f"iam_{hp}_{gl}"); inv_s = e.tmp(f"ins_{hp}_{gl}")
            e.insn(f"{am_c} = v_max_f32 {rm}, {c_eps}")
            e.insn(f"{inv_am} = v_rcp_f32 {am_c}")
            e.insn(f"{inv_s} = v_mul_f32 {c_127}, {inv_am}")

            sa = v0
            for bi, (b_s, hf) in enumerate(hfs):
                pk, sa = _quant4_i8(e, hf, inv_s, c_127, c_m127, sel_04, sel_5410, sa)
                ob_s = e.tmp(f"obs_{hp}_{gl}_{bi}"); ob_v = e.tmp(f"obv_{hp}_{gl}_{bi}"); oad = e.tmp(f"oad_{hp}_{gl}_{bi}")
                e.insn(f"{ob_s} = s_lshl_b32 {b_s}, {s_7}")
                e.insn(f"{ob_v} = v_mov_b32_copy {ob_s}")
                e.insn(f"{oad} = v_add_u32 {ob_v}, {lx4}")
                e.insn(f"global_store_b32_saddr {oad}, {pk}, {out_gt_ptr}")

            wsum = _wave_reduce_sum_i32(e, sa, lxa16)
            e.insn("s_barrier")
            e.insn(f"ds_write_b32 {lds_red_w}, {wsum} {{offset = {OFF_RED}}}")
            e.insn("s_barrier")
            is_w0_s = e.tmp(f"isw0s_{hp}_{gl}")
            e.insn(f"{is_w0_s} = s_cmp_eq_i32 {w_s}, {s_0}")
            e.insn(f"low.cond_br {is_w0_s}, ^ew_st_{hp}_{gl}, ^ew_dn_{hp}_{gl} : reg<amdgpu.scc>")
            e.label(f"^ew_st_{hp}_{gl}")
            ts = e.tmp(f"ts0_{hp}_{gl}")
            e.insn(f"{ts} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
            for wi in range(1, 16):
                tv = e.tmp(f"tsv_{hp}_{gl}_{wi}"); tn = e.tmp(f"tsn_{hp}_{gl}_{wi}")
                e.insn(f"{tv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
                e.insn(f"{tn} = v_add_u32 {ts}, {tv}")
                ts = tn
            ts_f = e.tmp(f"tsf_{hp}_{gl}"); abias_v = e.tmp(f"abi_{hp}_{gl}"); asc_v = e.tmp(f"asc_{hp}_{gl}")
            mg = e.tmp(f"mg_{hp}_{gl}"); mi = e.tmp(f"mi_{hp}_{gl}"); mb4_s = e.tmp(f"mb4s_{hp}_{gl}"); mb4_v = e.tmp(f"mb4v_{hp}_{gl}")
            e.insn(f"{ts_f} = v_cvt_f32_i32 {ts}")
            e.insn(f"{abias_v} = v_mul_f32 {ts_f}, {c_m127_625}")
            e.insn(f"{asc_v} = v_mul_f32 {am_c}, {c_4_127}")
            e.insn(f"{mg} = s_mul_i32 {g_s}, %T_tok")
            e.insn(f"{mi} = s_add_u32 {mg}, %by")
            e.insn(f"{mb4_s} = s_lshl_b32 {mi}, {s_2}")
            e.insn(f"{mb4_v} = v_mov_b32_copy {mb4_s}")
            e.insn(f"global_store_b32_saddr {mb4_v}, {asc_v}, %ascale_base")
            e.insn(f"global_store_b32_saddr {mb4_v}, {abias_v}, %abias_base")
            e.insn(f"low.br ^ew_dn_{hp}_{gl}")
            e.label(f"^ew_dn_{hp}_{gl}")


def emit_sparse_attn_woa8_i8_prefill(e: Emitter):
    """dsv41_sparse_attn_prefill_loom:
    Pure BF16 Wave32 WMMA prefill sparse attention for DeepSeek-V4.1-Flash (H=64, HD=512, rope_dim=0).
    Grid: (H/32, T, 1), Block: (512, 1, 1) -> 16 waves: 2 m_grp x 8 d_grp (32 heads/WG, D_w=64/wave).
    LDS: 23,488 B (22.94 KiB <= 28 KiB).
    Refs (6):   out_bf16, q_bf16, win_kv_bf16, comp_kv_u8, comp_idxs_i32, attn_sink_f32
    Consts (9): win_size, win_is_ring, win_base_pos, n_comp_sel, H, start_pos, scale_bits, out_stride, q_stride
    """
    name = "dsv41_sparse_attn_woa8_i8_prefill_loom"
    wname = f"w_{name}"

    LDS_BYTES = 23488
    OFF_RAW = 16896
    OFF_P = 21504
    OFF_M = 23040
    OFF_L = 23168
    OFF_ALPHA = 23296
    OFF_CID = 23424
    K_ROW_STRIDE = 1040  # 520 BF16
    V_BLK_STRIDE = 1040  # (16*16 + 4) * 4 B
    EP_ROW_STRIDE = 1056 # 528 BF16
    P_ROW_STRIDE = 48    # 24 BF16

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %out_i8: reg<amdgpu.sgpr x2>,")
    e.emit("    %su_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %rope_cos: reg<amdgpu.sgpr x2>,")
    e.emit("    %rope_sin: reg<amdgpu.sgpr x2>,")
    e.emit("    %ascale_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %abias_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_idxs: reg<amdgpu.sgpr x2>,")
    e.emit("    %attn_sink: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %win_is_ring: reg<amdgpu.sgpr>,")
    e.emit("    %win_base_pos: reg<amdgpu.sgpr>,")
    e.emit("    %n_comp_sel: reg<amdgpu.sgpr>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %scale_bits: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>,")
    e.emit("    %q_stride: reg<amdgpu.sgpr>,")
    e.emit("    %su_g_stride: reg<amdgpu.sgpr>,")
    e.emit("    %out_g_stride: reg<amdgpu.sgpr>,")
    e.emit("    %T_tok: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    s_0 = e.s_mov(0, "s0")
    s_1 = e.s_mov(1, "s1")
    s_2 = e.s_mov(2, "s2")
    s_3 = e.s_mov(3, "s3")
    s_4 = e.s_mov(4, "s4")
    s_5 = e.s_mov(5, "s5")
    s_7 = e.s_mov(7, "s7")
    s_15 = e.s_mov(15, "s15")
    s_16 = e.s_mov(16, "s16")
    s_1024 = e.s_mov(1024, "s1024")

    w_v = e.tmp("wv"); w_s = e.tmp("ws")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")

    m_grp_s = e.tmp("mg"); d_grp_s = e.tmp("dg")
    e.insn(f"{m_grp_s} = s_lshr_b32 {w_s}, {s_3}")
    e.insn(f"{d_grp_s} = s_and_b32 {w_s}, {s_7}")
    h0_s = e.tmp("h0"); mh0_s = e.tmp("mh0"); dw_s = e.tmp("dw")
    e.insn(f"{h0_s} = s_lshl_b32 %bx, {s_5}")
    e.insn(f"{mh0_s} = s_lshl_b32 {m_grp_s}, {s_4}")
    e.insn(f"{dw_s} = s_lshl_b32 {d_grp_s}, {s_7}")

    # Load Q[16x64] ONCE into q_reg[0..3] (32 VGPRs)
    qb_lo = e.tmp("qbl"); qb_hi = e.tmp("qbh")
    e.insn(f"{qb_lo} = s_mul_i32 %by, %q_stride")
    e.insn(f"{qb_hi} = s_mul_hi_u32 %by, %q_stride")
    qb_bl, qb_bh = e.s_mul_u64_u32(qb_lo, qb_hi, s_2, "qbb")
    q_tok_ptr = e.ptr_add_s_u64("%q_bf16", qb_bl, qb_bh)
    hm_s = e.tmp("hms"); hm_b_s = e.tmp("hmbs"); hm_bd_s = e.tmp("hmbds")
    e.insn(f"{hm_s} = s_add_u32 {h0_s}, {mh0_s}")
    e.insn(f"{hm_b_s} = s_lshl_b32 {hm_s}, {e.s_mov(10, 's10')}")
    e.insn(f"{hm_bd_s} = s_add_u32 {hm_b_s}, {dw_s}")
    q_wg_ptr = e.ptr_add_s_u64(q_tok_ptr, hm_bd_s)

    # Step 1A/1B/2/3/4/5/6 recompute lane/lane16/l_half locally from %tid to eliminate live-range fragmentation!
    def get_lane(tag="ln"):
        r = e.tmp(tag)
        e.insn(f"{r} = v_and_b32_src0_inline %tid, 31")
        return r

    def get_lane16(tag="l16"):
        r = e.tmp(tag)
        e.insn(f"{r} = v_and_b32_src0_inline %tid, 15")
        return r

    def get_lhalf(tag="lh"):
        t = e.tmp(f"{tag}t")
        r = e.tmp(tag)
        e.insn(f"{t} = v_lshrrev_b32_src0_inline %tid, 4")
        e.insn(f"{r} = v_and_b32_src0_inline {t}, 1")
        return r

    # Wait: keep lane16 ONLY for Q load in prologue
    l16_init = get_lane16("l16i")
    l16_x1024 = e.tmp("l16k")
    e.insn(f"{l16_x1024} = v_lshlrev_b32_src0_inline {l16_init}, 10")
    q_regs = []
    for di in range(4):
        q0 = e.tmp(f"q0_{di}"); q1 = e.tmp(f"q1_{di}"); qf = e.tmp(f"qf_{di}")
        e.insn(f"{q0} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32}, slc = 1, dlc = 1}}")
        e.insn(f"{q1} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32 + 16}, slc = 1, dlc = 1}}")
        e.insn(f"{qf} = concat({q0}, {q1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        q_regs.append(qf)

    # Init s_m[0..31] = attn_sink[h0 + lane] * log2e, s_l[0..31] = 1.0f (wave 0)
    is_w0 = e.tmp("isw0")
    e.insn(f"{is_w0} = s_cmp_eq_i32 {w_s}, {s_0}")
    e.insn(f"low.cond_br {is_w0}, ^init_sink, ^init_done : reg<amdgpu.scc>")
    e.label("^init_sink")
    ln_init = get_lane("lni")
    ln_x4 = e.tmp("lnx4")
    e.insn(f"{ln_x4} = v_lshlrev_b32_src0_inline {ln_init}, 2")
    h0_b_s = e.tmp("h0bs")
    e.insn(f"{h0_b_s} = s_lshl_b32 {h0_s}, {s_2}")
    sk_ptr = e.ptr_add_s_u64("%attn_sink", h0_b_s)
    sk_raw = e.tmp("skrw")
    e.insn(f"{sk_raw} = global_load_b32_saddr {ln_x4}, {sk_ptr}")
    c_l2e_i = e.v_mov(f32_u32(1.4426950408889634), "cl2ei")
    sk_l2e = e.tmp("skl2e")
    e.insn(f"{sk_l2e} = v_mul_f32 {sk_raw}, {c_l2e_i}")
    c_1f_i = e.v_mov(f32_u32(1.0), "c1fi")
    sl_ad = e.tmp("slad")
    e.insn(f"{sl_ad} = v_add_u32 %lds_base, {ln_x4}")
    e.insn(f"ds_write_b32 {sl_ad}, {sk_l2e} {{offset = {OFF_M}}}")
    e.insn(f"ds_write_b32 {sl_ad}, {c_1f_i} {{offset = {OFF_L}}}")
    e.insn("low.br ^init_done")
    e.label("^init_done")

    # Tile counts
    pos_s = e.tmp("pos")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")
    ws_m1_s = e.tmp("wsm1"); wb_raw_s = e.tmp("wbrw"); wbp_nn_s = e.tmp("wbpnn"); w_begin_s = e.tmp("wbeg")
    e.insn(f"{ws_m1_s} = s_sub_u32 %win_size, {s_1}")
    e.insn(f"{wb_raw_s} = s_sub_u32 {pos_s}, {ws_m1_s}")
    # DeepInfer #1 / §3.2.2 CED SWA visibility clamp: lo = max(pos - W + 1, win_base_pos, 0).
    e.insn(f"{wbp_nn_s} = s_max_i32 %win_base_pos, {s_0}")
    e.insn(f"{w_begin_s} = s_max_i32 {wb_raw_s}, {wbp_nn_s}")
    wt_raw_s = e.tmp("wtrw"); wt_p1_s = e.tmp("wtp1"); wt_nn_s = e.tmp("wtnn"); has_ws = e.tmp("hasw")
    w_total_s = e.tmp("wtot"); n_win_s = e.tmp("nwin")
    e.insn(f"{wt_raw_s} = s_sub_u32 {pos_s}, {w_begin_s}")
    e.insn(f"{wt_p1_s} = s_add_u32 {wt_raw_s}, {s_1}")
    e.insn(f"{wt_nn_s} = s_max_i32 {wt_p1_s}, {s_0}")
    e.insn(f"{has_ws} = s_cmp_gt_i32 %win_size, {s_0}")
    e.insn(f"{w_total_s} = s_cselect_b32 {wt_nn_s}, {s_0}, {has_ws}")
    wt_r15_s = e.tmp("wtr15")
    e.insn(f"{wt_r15_s} = s_add_u32 {w_total_s}, {s_15}")
    e.insn(f"{n_win_s} = s_lshr_b32 {wt_r15_s}, {s_4}")

    has_cs = e.tmp("hasc"); nc_r15_s = e.tmp("ncr15"); nc_t_raw = e.tmp("nctr"); n_comp_s = e.tmp("ncomp")
    e.insn(f"{has_cs} = s_cmp_gt_i32 %n_comp_sel, {s_0}")
    e.insn(f"{nc_r15_s} = s_add_u32 %n_comp_sel, {s_15}")
    e.insn(f"{nc_t_raw} = s_lshr_b32 {nc_r15_s}, {s_4}")
    e.insn(f"{n_comp_s} = s_cselect_b32 {nc_t_raw}, {s_0}, {has_cs}")
    total_tiles_s = e.tmp("ttot")
    e.insn(f"{total_tiles_s} = s_add_u32 {n_win_s}, {n_comp_s}")

    ci0_l = e.tmp("ci0l"); ci0_h = e.tmp("ci0h")
    e.insn(f"{ci0_l} = s_mul_i32 %by, %n_comp_sel")
    e.insn(f"{ci0_h} = s_mul_hi_u32 %by, %n_comp_sel")
    cil, cih = e.s_mul_u64_u32(ci0_l, ci0_h, s_4, "ci")
    cids_tok_ptr = e.ptr_add_s_u64("%comp_idxs", cil, cih)

    sc_v_tmp = e.v_mov_copy("%scale_bits", "scvt")
    sc_l2e_v = e.tmp("scl2ev")
    c_l2e = e.v_mov(f32_u32(1.4426950408889634), "cl2e")
    e.insn(f"{sc_l2e_v} = v_mul_f32 {sc_v_tmp}, {c_l2e}")
    scale_log2e_s = e.tmp("scl2es")
    e.insn(f"{scale_log2e_s} = v_readfirstlane_b32 {sc_l2e_v}")

    o_inits = [e.zero_acc8(f"oi{di}") for di in range(4)]

    kp_ld_s = e.tmp("kpld"); dh_ld_s = e.tmp("dhld")
    e.insn(f"{kp_ld_s} = s_lshr_b32 {w_s}, {s_1}")
    e.insn(f"{dh_ld_s} = s_and_b32 {w_s}, {s_1}")

    def emit_loader_coords(tag="lc"):
        l16_loc = get_lane16(f"{tag}l16")
        lh_loc = get_lhalf(f"{tag}lh")
        dh16_s = e.tmp(f"{tag}d16s")
        e.insn(f"{dh16_s} = s_lshl_b32 {dh_ld_s}, {s_4}")
        dh16_v = e.v_mov_copy(dh16_s, f"{tag}d16v")
        blk16 = e.tmp(f"{tag}b16")
        e.insn(f"{blk16} = v_or_b32 {dh16_v}, {l16_loc}")
        kp2_s = e.tmp(f"{tag}kp2s")
        e.insn(f"{kp2_s} = s_lshl_b32 {kp_ld_s}, {s_1}")
        kp2_v = e.v_mov_copy(kp2_s, f"{tag}kp2v")
        row_ld = e.tmp(f"{tag}rld")
        e.insn(f"{row_ld} = v_or_b32 {kp2_v}, {lh_loc}")
        return blk16, row_ld

    e.insn("s_barrier")

    # =========================================================================
    # Tile Loop
    # =========================================================================
    phi_init = [f"{s_0}: reg<amdgpu.sgpr>"] + [f"{o}: reg<amdgpu.vgpr x8>" for o in o_inits]
    phi_args = ["%tile_i: reg<amdgpu.sgpr>"] + [f"%o_acc{di}: reg<amdgpu.vgpr x8>" for di in range(4)]
    e.insn(f"low.br ^tl_hdr({', '.join(phi_init)})")
    e.label(f"^tl_hdr({', '.join(phi_args)})")
    t_more = e.tmp("tmore")
    e.insn(f"{t_more} = s_cmp_lt_i32 %tile_i, {total_tiles_s}")
    e.insn(f"low.cond_br {t_more}, ^tl_disp, ^tl_done : reg<amdgpu.scc>")

    e.label("^tl_disp")
    is_w = e.tmp("isw")
    e.insn(f"{is_w} = s_cmp_lt_i32 %tile_i, {n_win_s}")
    e.insn(f"low.cond_br {is_w}, ^tl_win_prep, ^tl_comp_chk : reg<amdgpu.scc>")

    # -------------------------------------------------------------------------
    # EARLY -1 TILE SKIP (ZERO LDS writes, ZERO s_barrier!)
    # -------------------------------------------------------------------------
    e.label("^tl_comp_chk")
    l16_chk = get_lane16("l16c")
    ct_idx = e.tmp("ctix"); cbase_s = e.tmp("cbas"); crem_s = e.tmp("crem"); ccnt_s = e.tmp("ccnt")
    e.insn(f"{ct_idx} = s_sub_u32 %tile_i, {n_win_s}")
    e.insn(f"{cbase_s} = s_lshl_b32 {ct_idx}, {s_4}")
    e.insn(f"{crem_s} = s_sub_u32 %n_comp_sel, {cbase_s}")
    e.insn(f"{ccnt_s} = s_min_i32 {crem_s}, {s_16}")
    ccnt_v = e.v_mov_copy(ccnt_s, "ccntv")
    cz_v = e.v_mov(0, "czvc")
    cm1_v = e.v_mov(0xFFFFFFFF, "cm1vc")
    cl_ok = e.tmp("clok"); cl_sf = e.tmp("clsf")
    e.insn(f"{cl_ok} = v_cmp_lt_u32 {l16_chk}, {ccnt_v}")
    e.insn(f"{cl_sf} = v_cndmask_b32 {cz_v}, {l16_chk}, {cl_ok}")
    cb4_s = e.tmp("cb4s")
    e.insn(f"{cb4_s} = s_lshl_b32 {cbase_s}, {s_2}")
    cb_ptr = e.ptr_add_s_u64(cids_tok_ptr, cb4_s)
    cl_b4 = e.tmp("clb4"); cid_r = e.tmp("cidr"); cid_m = e.tmp("cidm")
    e.insn(f"{cl_b4} = v_lshlrev_b32_src0_inline {cl_sf}, 2")
    e.insn(f"{cid_r} = global_load_b32_saddr {cl_b4}, {cb_ptr} {{slc = 1, dlc = 1}}")
    e.insn(f"{cid_m} = v_cndmask_b32 {cm1_v}, {cid_r}, {cl_ok}")
    # Half-wave max across lane16 (v_mov_b32_dpp16 + v_max_i32 -> ZERO LDS, ZERO barriers!)
    mx_cur = cid_m
    for step_i, ctrl in enumerate([353, 354, 356, 360]):
        mxd = e.tmp(f"cmxd{step_i}")
        mxn = e.tmp(f"cmx{step_i}")
        e.insn(f"{mxd} = v_mov_b32_dpp16 {mx_cur} {{dpp_ctrl = {ctrl}}}")
        e.insn(f"{mxn} = v_max_i32 {mx_cur}, {mxd}")
        mx_cur = mxn
    mx_s = e.tmp("cmxs"); any_c = e.tmp("anyc")
    e.insn(f"{mx_s} = v_readfirstlane_b32 {mx_cur}")
    e.insn(f"{any_c} = s_cmp_ge_i32 {mx_s}, {s_0}")
    e.insn(f"low.cond_br {any_c}, ^tl_comp_load, ^tl_skip : reg<amdgpu.scc>")

    e.label("^tl_skip")
    ti_sk = e.tmp("tisk")
    e.insn(f"{ti_sk} = s_add_u32 %tile_i, {s_1}")
    phi_sk = [f"{ti_sk}: reg<amdgpu.sgpr>"] + [f"%o_acc{di}: reg<amdgpu.vgpr x8>" for di in range(4)]
    e.insn(f"low.br ^tl_hdr({', '.join(phi_sk)})")

    # =========================================================================
    # Step 1A: Window tile -> s_k_row[16][520] + s_cid[16]
    # =========================================================================
    e.label("^tl_win_prep")
    wbase_s = e.tmp("wbas"); wrem_s = e.tmp("wrem"); wcnt_s = e.tmp("wcnt")
    e.insn(f"{wbase_s} = s_lshl_b32 %tile_i, {s_4}")
    e.insn(f"{wrem_s} = s_sub_u32 {w_total_s}, {wbase_s}")
    e.insn(f"{wcnt_s} = s_min_i32 {wrem_s}, {s_16}")
    dh0_w = e.tmp("dh0w")
    e.insn(f"{dh0_w} = s_cmp_eq_i32 {dh_ld_s}, {s_0}")
    blk16_w, row_ld_w = emit_loader_coords("lw")
    wcnt_v = e.v_mov_copy(wcnt_s, "wcntv")
    wrow_ok = e.tmp("wrok")
    e.insn(f"{wrow_ok} = v_cmp_lt_u32 {row_ld_w}, {wcnt_v}")
    c_1040_w = e.v_mov(K_ROW_STRIDE, "c1040w")
    kw_r = e.tmp("kwr"); kw_b = e.tmp("kwb"); kw_o = e.tmp("kwo"); kw_ad = e.tmp("kwad")
    e.insn(f"{kw_r} = v_mul_lo_u32 {row_ld_w}, {c_1040_w}")
    e.insn(f"{kw_b} = v_lshlrev_b32_src0_inline {blk16_w}, 5")
    e.insn(f"{kw_o} = v_add_u32 {kw_r}, {kw_b}")
    e.insn(f"{kw_ad} = v_add_u32 %lds_base, {kw_o}")

    e.insn(f"low.cond_br {dh0_w}, ^lw_cid, ^lw_ld : reg<amdgpu.scc>")
    e.label("^lw_cid")
    c_1_w = e.v_mov(1, "c1w"); c_m1_w = e.v_mov(0xFFFFFFFF, "cm1w")
    wc_val = e.tmp("wcv"); wc_off = e.tmp("wco"); wc_ad = e.tmp("wcad")
    e.insn(f"{wc_val} = v_cndmask_b32 {c_m1_w}, {c_1_w}, {wrow_ok}")
    e.insn(f"{wc_off} = v_lshlrev_b32_src0_inline {row_ld_w}, 2")
    e.insn(f"{wc_ad} = v_add_u32 %lds_base, {wc_off}")
    e.insn(f"ds_write_b32 {wc_ad}, {wc_val} {{offset = {OFF_CID}}}")
    e.insn("low.br ^lw_ld")

    e.label("^lw_ld")
    w_p0_b_s = e.tmp("wp0bs")
    e.insn(f"{w_p0_b_s} = s_add_u32 {w_begin_s}, {wbase_s}")
    w_p0_b_v = e.v_mov_copy(w_p0_b_s, "wp0bv")
    w_p0 = e.tmp("wp0"); w_ring_m = e.v_mov_copy(ws_m1_s, "wrmv")
    w_sl_ring = e.tmp("wslr"); w_sl_lin = e.tmp("wsll")
    w_bp_v = e.v_mov_copy("%win_base_pos", "wbpv")
    w_is_r = e.tmp("wisr"); w_sl0 = e.tmp("wsl0"); w_sl_sf = e.tmp("wslsf")
    e.insn(f"{w_p0} = v_add_u32 {w_p0_b_v}, {row_ld_w}")
    e.insn(f"{w_sl_ring} = v_and_b32 {w_p0}, {w_ring_m}")
    e.insn(f"{w_sl_lin} = v_sub_nc_u32 {w_p0}, {w_bp_v}")
    e.insn(f"{w_is_r} = v_cmp_ne_i32 {e.v_mov_copy('%win_is_ring', 'wirv')}, {e.v_mov(0, 'zwir')}")
    e.insn(f"{w_sl0} = v_cndmask_b32 {w_sl_lin}, {w_sl_ring}, {w_is_r}")
    e.insn(f"{w_sl_sf} = v_cndmask_b32 {e.v_mov(0, 'zws')}, {w_sl0}, {wrow_ok}")
    w_sl_b = e.tmp("wslb"); w_go = e.tmp("wgo")
    e.insn(f"{w_sl_b} = v_lshlrev_b32_src0_inline {w_sl_sf}, 10")
    e.insn(f"{w_go} = v_add_u32 {w_sl_b}, {kw_b}")
    z0 = e.v_mov(0, "zw0")

    def mask_b128(vec, pred, tag):
        els = []
        for i in range(4):
            ei = e.tmp(f"{tag}e{i}"); mi = e.tmp(f"{tag}m{i}")
            e.insn(f"{ei} = slice {vec}[{i}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            e.insn(f"{mi} = v_cndmask_b32 {z0}, {ei}, {pred}")
            els.append(mi)
        out = e.tmp(f"{tag}o")
        e.insn(f"{out} = concat({', '.join(els)}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        return out

    wg0 = e.tmp("wg0")
    e.insn(f"{wg0} = global_load_b128_saddr {w_go}, %win_kv")
    wm0 = mask_b128(wg0, wrow_ok, "wm0")
    e.insn(f"ds_write_b128 {kw_ad}, {wm0}")
    wg1 = e.tmp("wg1")
    e.insn(f"{wg1} = global_load_b128_saddr {w_go}, %win_kv {{offset = 16}}")
    wm1 = mask_b128(wg1, wrow_ok, "wm1")
    e.insn(f"ds_write_b128 {kw_ad}, {wm1} {{offset = 16}}")
    e.insn(f"low.br ^tl_qk_sync({s_1}: reg<amdgpu.sgpr>, {wbase_s}: reg<amdgpu.sgpr>, {wcnt_s}: reg<amdgpu.sgpr>)")

    # =========================================================================
    # Step 1B: Compressed NVFP4 tile -> stash raw to s_raw_comp + unpack to s_k_row
    # =========================================================================
    e.label("^tl_comp_load")
    blk16_c, row_ld_c = emit_loader_coords("lc")
    rc_ok = e.tmp("rcok"); rc_sf = e.tmp("rcsf"); rc_b4 = e.tmp("rcb4")
    e.insn(f"{rc_ok} = v_cmp_lt_u32 {row_ld_c}, {ccnt_v}")
    e.insn(f"{rc_sf} = v_cndmask_b32 {cz_v}, {row_ld_c}, {rc_ok}")
    e.insn(f"{rc_b4} = v_lshlrev_b32_src0_inline {rc_sf}, 2")
    cid_ld = e.tmp("cidl"); cid_eff = e.tmp("cide")
    e.insn(f"{cid_ld} = global_load_b32_saddr {rc_b4}, {cb_ptr} {{slc = 1, dlc = 1}}")
    e.insn(f"{cid_eff} = v_cndmask_b32 {cm1_v}, {cid_ld}, {rc_ok}")

    dh0_c = e.tmp("dh0c")
    e.insn(f"{dh0_c} = s_cmp_eq_i32 {dh_ld_s}, {s_0}")
    e.insn(f"low.cond_br {dh0_c}, ^lc_cid, ^lc_do : reg<amdgpu.scc>")
    e.label("^lc_cid")
    cc_off = e.tmp("cco"); cc_ad = e.tmp("ccad")
    e.insn(f"{cc_off} = v_lshlrev_b32_src0_inline {row_ld_c}, 2")
    e.insn(f"{cc_ad} = v_add_u32 %lds_base, {cc_off}")
    e.insn(f"ds_write_b32 {cc_ad}, {cid_eff} {{offset = {OFF_CID}}}")
    e.insn("low.br ^lc_do")

    e.label("^lc_do")
    cid_pos = e.tmp("cidp"); cid_sf = e.tmp("cidsf")
    e.insn(f"{cid_pos} = v_cmp_ge_i32 {cid_eff}, {cz_v}")
    e.insn(f"{cid_sf} = v_cndmask_b32 {cz_v}, {cid_eff}, {cid_pos}")
    c_288_v = e.v_mov(288, "c288v")
    sp_base_v = e.tmp("spbv")
    e.insn(f"{sp_base_v} = v_mul_lo_u32 {cid_sf}, {c_288_v}")
    blk_x8 = e.tmp("bx8")
    e.insn(f"{blk_x8} = v_lshlrev_b32_src0_inline {blk16_c}, 3")
    pk_off = e.tmp("pko"); sf_off = e.tmp("sfo")
    e.insn(f"{pk_off} = v_add_u32 {sp_base_v}, {blk_x8}")
    e.insn(f"{sf_off} = v_add_u32 {sp_base_v}, {blk16_c}")
    pk64_g = e.tmp("pk64g"); sf8_g = e.tmp("sf8g")
    e.insn(f"{pk64_g} = global_load_b64_saddr {pk_off}, %comp_kv")
    e.insn(f"{sf8_g} = global_load_u8_saddr {sf_off}, %comp_kv {{offset = 256}}")
    sf8 = e.tmp("sf8m")
    e.insn(f"{sf8} = v_cndmask_b32 {cz_v}, {sf8_g}, {cid_pos}")
    pk_lo_g = e.tmp("pklg"); pk_hi_g = e.tmp("pkhg")
    e.insn(f"{pk_lo_g} = slice {pk64_g}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{pk_hi_g} = slice {pk64_g}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    pk_lo_m = e.tmp("pklm"); pk_hi_m = e.tmp("pkhm")
    e.insn(f"{pk_lo_m} = v_cndmask_b32 {cz_v}, {pk_lo_g}, {cid_pos}")
    e.insn(f"{pk_hi_m} = v_cndmask_b32 {cz_v}, {pk_hi_g}, {cid_pos}")
    pk64_m = e.tmp("pk64m")
    e.insn(f"{pk64_m} = concat({pk_lo_m}, {pk_hi_m}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")

    # Stash raw NVFP4 bytes into s_raw_comp[row_ld_c]
    rc_r = e.tmp("rcr"); rc_pk_o = e.tmp("rcpo"); rc_sf_o = e.tmp("rcso")
    rc_pk_ad = e.tmp("rcpa"); rc_sf_ad = e.tmp("rcsa")
    e.insn(f"{rc_r} = v_mul_lo_u32 {row_ld_c}, {c_288_v}")
    e.insn(f"{rc_pk_o} = v_add_u32 {rc_r}, {blk_x8}")
    e.insn(f"{rc_sf_o} = v_add_u32 {rc_r}, {blk16_c}")
    e.insn(f"{rc_pk_ad} = v_add_u32 %lds_base, {rc_pk_o}")
    e.insn(f"{rc_sf_ad} = v_add_u32 %lds_base, {rc_sf_o}")
    e.insn(f"ds_write_b64 {rc_pk_ad}, {pk64_m} {{offset = {OFF_RAW}}}")
    e.insn(f"ds_write_b8 {rc_sf_ad}, {sf8} {{offset = {OFF_RAW + 256}}}")

    c_7f = e.v_mov(0x7F, "k7f"); c_78 = e.v_mov(0x78, "k78")
    c_3c00 = e.v_mov(0x3C000000, "k3c"); c_inv512 = e.v_mov(f32_u32(1.0 / 512.0), "ki512")
    c_7fff = e.v_mov(0x7FFF, "k7fff")
    c_07 = e.v_mov(0x07070707, "k07"); c_08 = e.v_mov(0x08080808, "k08")
    c_sel0 = e.v_mov(0x05010400, "ksl0"); c_sel1 = e.v_mov(0x07030602, "ksl1")

    h_hi, h_lo, l_hi, l_lo, sgn_m = e.build_nvfp4_e4m3_tables(
        sf8, c_7f, c_78, c_3c00, c_inv512, c_7fff, "ck"
    )
    c_1040_c = e.v_mov(K_ROW_STRIDE, "c1040c")
    kc_r = e.tmp("kcr"); kc_b = e.tmp("kcb"); kc_o = e.tmp("kco"); kc_ad = e.tmp("kcad")
    e.insn(f"{kc_r} = v_mul_lo_u32 {row_ld_c}, {c_1040_c}")
    e.insn(f"{kc_b} = v_lshlrev_b32_src0_inline {blk16_c}, 5")
    e.insn(f"{kc_o} = v_add_u32 {kc_r}, {kc_b}")
    e.insn(f"{kc_ad} = v_add_u32 %lds_base, {kc_o}")

    u0 = e.unpack_nvfp4_8_to_bf16x2(pk_lo_m, h_hi, h_lo, l_hi, l_lo, sgn_m, c_07, c_08, c_sel0, c_sel1, "ku0")
    ku0_v = e.tmp("ku0v")
    e.insn(f"{ku0_v} = concat({', '.join(u0)}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    e.insn(f"ds_write_b128 {kc_ad}, {ku0_v}")

    u1 = e.unpack_nvfp4_8_to_bf16x2(pk_hi_m, h_hi, h_lo, l_hi, l_lo, sgn_m, c_07, c_08, c_sel0, c_sel1, "ku1")
    ku1_v = e.tmp("ku1v")
    e.insn(f"{ku1_v} = concat({', '.join(u1)}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    e.insn(f"ds_write_b128 {kc_ad}, {ku1_v} {{offset = 16}}")

    e.insn(f"low.br ^tl_qk_sync({s_0}: reg<amdgpu.sgpr>, {cbase_s}: reg<amdgpu.sgpr>, {ccnt_s}: reg<amdgpu.sgpr>)")

    # =========================================================================
    # Step 2: QK^T (4x v_wmma_f32_16x16x16_bf16 from s_k_row)
    # =========================================================================
    e.label("^tl_qk_sync(%is_w_t: reg<amdgpu.sgpr>, %base_t: reg<amdgpu.sgpr>, %cnt_t: reg<amdgpu.sgpr>)")
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    l16_q = get_lane16("l16q")
    c_1040_q = e.v_mov(K_ROW_STRIDE, "c1040q")
    dw_v = e.v_mov_copy(dw_s, "dwvq")
    qk_r = e.tmp("qkr"); qk_o = e.tmp("qko"); qk_ad = e.tmp("qkad")
    e.insn(f"{qk_r} = v_mul_lo_u32 {l16_q}, {c_1040_q}")
    e.insn(f"{qk_o} = v_add_u32 {qk_r}, {dw_v}")
    e.insn(f"{qk_ad} = v_add_u32 %lds_base, {qk_o}")

    s_acc = e.zero_acc8("qks")
    for di in range(4):
        k0 = e.tmp(f"k0_{di}"); k1 = e.tmp(f"k1_{di}"); kf = e.tmp(f"kf_{di}")
        e.insn(f"{k0} = ds_read_b128 {qk_ad} {{offset = {di * 32}}}")
        e.insn(f"{k1} = ds_read_b128 {qk_ad} {{offset = {di * 32 + 16}}}")
        e.insn(f"{kf} = concat({k0}, {k1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        si = e.tmp(f"qksi_{di}"); so = e.tmp(f"qkso_{di}")
        e.insn(f"{si} = copy {s_acc} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
        e.insn(f"{so} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {kf}, {si}")
        s_acc = so

    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    l16_s = get_lane16("l16s")
    lh_s = get_lhalf("lhs")
    ss_wb_s = e.tmp("sswbs")
    e.insn(f"{ss_wb_s} = s_mul_i32 {w_s}, {s_1024}")
    ss_wb_v = e.v_mov_copy(ss_wb_s, "sswbv")
    lh_64 = e.tmp("lh64s"); l16_4 = e.tmp("l164s")
    sw0 = e.tmp("sw0"); sw1 = e.tmp("sw1"); sw_ad = e.tmp("swad")
    e.insn(f"{lh_64} = v_lshlrev_b32_src0_inline {lh_s}, 6")
    e.insn(f"{l16_4} = v_lshlrev_b32_src0_inline {l16_s}, 2")
    e.insn(f"{sw0} = v_add_u32 {ss_wb_v}, {lh_64}")
    e.insn(f"{sw1} = v_add_u32 {sw0}, {l16_4}")
    e.insn(f"{sw_ad} = v_add_u32 %lds_base, {sw1}")
    for e_i in range(8):
        se = e.tmp(f"se{e_i}")
        e.insn(f"{se} = slice {s_acc}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
        e.insn(f"ds_write_b32 {sw_ad}, {se} {{offset = {e_i * 128}}}")
    e.insn("s_barrier")

    # =========================================================================
    # Step 3: Online Softmax (sh = w*2 + l_half)
    # =========================================================================
    hl_s = e.tmp("hls"); hl_v = e.tmp("hlv")
    e.insn(f"{hl_s} = s_lshl_b32 {d_grp_s}, {s_1}")
    hl_s_v = e.v_mov_copy(hl_s, "hlsv")
    e.insn(f"{hl_v} = v_or_b32 {hl_s_v}, {lh_s}")
    mg_8192_s = e.tmp("mg8k")
    e.insn(f"{mg_8192_s} = s_lshl_b32 {m_grp_s}, {e.s_mov(13, 's13')}")
    mg_8192_v = e.v_mov_copy(mg_8192_s, "mg8kv")
    hl_64 = e.tmp("hl64")
    e.insn(f"{hl_64} = v_lshlrev_b32_src0_inline {hl_v}, 6")
    sr0 = e.tmp("sr0"); sr1 = e.tmp("sr1"); sr_ad = e.tmp("srad")
    e.insn(f"{sr0} = v_add_u32 {mg_8192_v}, {hl_64}")
    e.insn(f"{sr1} = v_add_u32 {sr0}, {l16_4}")
    e.insn(f"{sr_ad} = v_add_u32 %lds_base, {sr1}")

    cid_ad = e.tmp("cidad"); cid_k = e.tmp("cidk"); k_ok = e.tmp("kok")
    e.insn(f"{cid_ad} = v_add_u32 %lds_base, {l16_4}")
    e.insn(f"{cid_k} = ds_read_b32 {cid_ad} {{offset = {OFF_CID}}}")
    e.insn(f"{k_ok} = v_cmp_ge_i32 {cid_k}, {e.v_mov(0, 'zkok')}")

    s_sum = e.v_mov(0, "ssum0")
    for dg in range(8):
        sd = e.tmp(f"sd{dg}"); ns = e.tmp(f"ssn{dg}")
        e.insn(f"{sd} = ds_read_b32 {sr_ad} {{offset = {dg * 1024}}}")
        e.insn(f"{ns} = v_add_f32 {s_sum}, {sd}")
        s_sum = ns
    sc_l2e_v2 = e.v_mov_copy(scale_log2e_s, "scl2e2")
    sc_raw = e.tmp("scrw"); c_ninf = e.v_mov(f32_u32(-1e30), "cninf"); sc_v = e.tmp("scv")
    e.insn(f"{sc_raw} = v_mul_f32 {s_sum}, {sc_l2e_v2}")
    e.insn(f"{sc_v} = v_cndmask_b32 {c_ninf}, {sc_raw}, {k_ok}")

    tm1 = e.tmp("tm1"); tm2 = e.tmp("tm2"); tm3 = e.tmp("tm3"); tm4 = e.tmp("tm4")
    e.insn(f"{tm1} = v_max_f32_dpp16 {sc_v}, {sc_v} {{dpp_ctrl = 353}}")
    e.insn(f"{tm2} = v_max_f32_dpp16 {tm1}, {tm1} {{dpp_ctrl = 354}}")
    e.insn(f"{tm3} = v_max_f32_dpp16 {tm2}, {tm2} {{dpp_ctrl = 356}}")
    e.insn(f"{tm4} = v_max_f32_dpp16 {tm3}, {tm3} {{dpp_ctrl = 360}}")

    sh_s = e.tmp("shs")
    e.insn(f"{sh_s} = s_lshl_b32 {w_s}, {s_1}")
    sh_sv = e.v_mov_copy(sh_s, "shsv")
    sh_v = e.tmp("shv"); sh_off = e.tmp("shoff"); sh_ad = e.tmp("shad")
    e.insn(f"{sh_v} = v_or_b32 {sh_sv}, {lh_s}")
    e.insn(f"{sh_off} = v_lshlrev_b32_src0_inline {sh_v}, 2")
    e.insn(f"{sh_ad} = v_add_u32 %lds_base, {sh_off}")
    old_m = e.tmp("oldm"); old_l = e.tmp("oldl")
    e.insn(f"{old_m} = ds_read_b32 {sh_ad} {{offset = {OFF_M}}}")
    e.insn(f"{old_l} = ds_read_b32 {sh_ad} {{offset = {OFF_L}}}")

    new_m = e.tmp("newm")
    e.insn(f"{new_m} = v_max_f32 {old_m}, {tm4}")
    mdiff = e.tmp("mdiff"); alpha = e.tmp("alph")
    e.insn(f"{mdiff} = v_sub_f32 {old_m}, {new_m}")
    e.insn(f"{alpha} = v_exp_f32 {mdiff}")
    pdiff = e.tmp("pdiff"); p_exp = e.tmp("pexp"); p_v = e.tmp("pv")
    e.insn(f"{pdiff} = v_sub_f32 {sc_v}, {new_m}")
    e.insn(f"{p_exp} = v_exp_f32 {pdiff}")
    e.insn(f"{p_v} = v_cndmask_b32 {e.v_mov(0, 'zp')}, {p_exp}, {k_ok}")

    la1 = e.tmp("la1"); la2 = e.tmp("la2"); la3 = e.tmp("la3"); la4 = e.tmp("la4")
    e.insn(f"{la1} = v_add_f32_dpp16 {p_v}, {p_v} {{dpp_ctrl = 353}}")
    e.insn(f"{la2} = v_add_f32_dpp16 {la1}, {la1} {{dpp_ctrl = 354}}")
    e.insn(f"{la3} = v_add_f32_dpp16 {la2}, {la2} {{dpp_ctrl = 356}}")
    e.insn(f"{la4} = v_add_f32_dpp16 {la3}, {la3} {{dpp_ctrl = 360}}")

    c_7fff_p = e.v_mov(0x7FFF, "c7fp")
    p_rn = e.f32_to_bf16_rne_u32(p_v, c_7fff_p)
    p_bf16 = e.tmp("pbf16")
    e.insn(f"{p_bf16} = v_lshrrev_b32_src0_inline {p_rn}, 16")
    c_48_v = e.v_mov(P_ROW_STRIDE, "c48p")
    sp_r = e.tmp("spr"); l16_2 = e.tmp("l162"); sp_o = e.tmp("spo"); sp_ad = e.tmp("spad")
    e.insn(f"{sp_r} = v_mul_lo_u32 {sh_v}, {c_48_v}")
    e.insn(f"{l16_2} = v_lshlrev_b32_src0_inline {l16_s}, 1")
    e.insn(f"{sp_o} = v_add_u32 {sp_r}, {l16_2}")
    e.insn(f"{sp_ad} = v_add_u32 %lds_base, {sp_o}")
    e.insn(f"ds_write_b16 {sp_ad}, {p_bf16} {{offset = {OFF_P}}}")

    new_l = e.tmp("newl")
    e.insn(f"{new_l} = v_fma_f32 {old_l}, {alpha}, {la4}")
    s_00010001 = e.s_mov(0x00010001, "sm01")
    sm_pair = e.tmp("smpair"); ex_sm = e.tmp("exsm"); ex_smc = e.tmp("exsmc")
    e.insn(f"{sm_pair} = concat({s_00010001}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    e.insn(f"{ex_sm}, {ex_smc} = s_and_saveexec_b64 {sm_pair}")
    e.insn(f"ds_write_b32 {sh_ad}, {new_m} {{offset = {OFF_M}}}")
    e.insn(f"ds_write_b32 {sh_ad}, {new_l} {{offset = {OFF_L}}}")
    e.insn(f"ds_write_b32 {sh_ad}, {alpha} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {ex_sm}")

    e.insn("s_barrier")

    # =========================================================================
    # Step 4: Populate s_v_xor[16] (aliased at offset 0!)
    # =========================================================================
    is_w_v = e.tmp("iswv")
    e.insn(f"{is_w_v} = s_cmp_lg_i32 %is_w_t, {s_0}")
    blk16_v, row_ld_v = emit_loader_coords("lv")

    ln_v4 = get_lane("lnv4")
    lh_v4 = get_lhalf("lhv4")
    ln_x16 = e.tmp("lx16"); bp_ad = e.tmp("bpad")
    e.insn(f"{ln_x16} = v_xor_b32_src0_inline {ln_v4}, 16")
    e.insn(f"{bp_ad} = v_lshlrev_b32_src0_inline {ln_x16}, 2")

    db32 = e.tmp("db32"); c_1040_v = e.v_mov(V_BLK_STRIDE, "c1040v")
    db32_o = e.tmp("db32o"); db32_ad = e.tmp("db32ad")
    e.insn(f"{db32} = v_lshrrev_b32_src0_inline {blk16_v}, 1")
    e.insn(f"{db32_o} = v_mul_lo_u32 {db32}, {c_1040_v}")
    e.insn(f"{db32_ad} = v_add_u32 %lds_base, {db32_o}")
    b16_p1 = e.tmp("b16p1"); b16_s1 = e.tmp("b16s1")
    kp_h2 = e.tmp("kph2")
    e.insn(f"{kp_h2} = s_lshr_b32 {kp_ld_s}, {s_2}")
    kp_h2_v = e.v_mov_copy(kp_h2, "kph2v")
    e.insn(f"{b16_p1} = v_and_b32_src0_inline {blk16_v}, 1")
    e.insn(f"{b16_s1} = v_lshlrev_b32_src0_inline {b16_p1}, 1")
    log_c = e.tmp("logc")
    e.insn(f"{log_c} = v_or_b32 {b16_s1}, {kp_h2_v}")
    dw_ic_s = e.tmp("dwics")
    e.insn(f"{dw_ic_s} = s_and_b32 {kp_ld_s}, {s_3}")
    dw_ic_v = e.v_mov_copy(dw_ic_s, "dwicv")
    lh_v64 = e.tmp("lhv64")
    e.insn(f"{lh_v64} = v_lshlrev_b32_src0_inline {lh_v4}, 6")
    c_p0 = e.v_mov(0x05040100, "vp0s"); c_p1 = e.v_mov(0x07060302, "vp1s")
    lh_is0 = e.tmp("lhis0")
    e.insn(f"{lh_is0} = v_cmp_eq_i32 {lh_v4}, {e.v_mov(0, 'zlh0')}")

    def write_v_half(own4, half_k, tag="vh"):
        for j in range(4):
            oj = own4[j]
            rj = e.tmp(f"{tag}r{j}")
            e.insn(f"{rj} = ds_bpermute_b32 {bp_ad}, {oj}")
            aj = e.tmp(f"{tag}a{j}"); bj = e.tmp(f"{tag}b{j}")
            e.insn(f"{aj} = v_cndmask_b32 {rj}, {oj}, {lh_is0}")
            e.insn(f"{bj} = v_cndmask_b32 {oj}, {rj}, {lh_is0}")
            pk0 = e.tmp(f"{tag}p0_{j}"); pk1 = e.tmp(f"{tag}p1_{j}"); pkw = e.tmp(f"{tag}pw_{j}")
            e.insn(f"{pk0} = v_perm_b32 {bj}, {aj}, {c_p0}")
            e.insn(f"{pk1} = v_perm_b32 {bj}, {aj}, {c_p1}")
            e.insn(f"{pkw} = v_cndmask_b32 {pk1}, {pk0}, {lh_is0}")
            if j == 0:
                xj = log_c
            else:
                xj = e.tmp(f"{tag}x{j}")
                e.insn(f"{xj} = v_xor_b32_src0_inline {log_c}, {j}")
            xs = e.tmp(f"{tag}xs{j}"); pdw = e.tmp(f"{tag}pd{j}")
            pbo = e.tmp(f"{tag}pb{j}"); off0 = e.tmp(f"{tag}o0_{j}"); vad = e.tmp(f"{tag}ad{j}")
            e.insn(f"{xs} = v_lshlrev_b32_src0_inline {xj}, 2")
            e.insn(f"{pdw} = v_or_b32 {xs}, {dw_ic_v}")
            e.insn(f"{pbo} = v_lshlrev_b32_src0_inline {pdw}, 2")
            e.insn(f"{off0} = v_add_u32 {lh_v64}, {pbo}")
            e.insn(f"{vad} = v_add_u32 {db32_ad}, {off0}")
            e.insn(f"ds_write_b32 {vad}, {pkw} {{offset = {(half_k * 8 + j * 2) * 64}}}")

    e.insn(f"low.cond_br {is_w_v}, ^lv_win, ^lv_comp : reg<amdgpu.scc>")

    e.label("^lv_win")
    wv_cnt = e.v_mov_copy("%cnt_t", "wvcntv")
    wv_ok = e.tmp("wvok")
    e.insn(f"{wv_ok} = v_cmp_lt_u32 {row_ld_v}, {wv_cnt}")
    wv_p0_b = e.tmp("wvp0bs")
    e.insn(f"{wv_p0_b} = s_add_u32 {w_begin_s}, %base_t")
    wv_p0_bv = e.v_mov_copy(wv_p0_b, "wvp0bv")
    wv_rm = e.v_mov_copy(ws_m1_s, "wvrm")
    wv_p0 = e.tmp("wvp0"); wv_sr = e.tmp("wvsr"); wv_sl = e.tmp("wvsl")
    wv_bp = e.v_mov_copy("%win_base_pos", "wvbp")
    wv_ir = e.tmp("wvir"); wv_s0 = e.tmp("wvs0"); wv_sf = e.tmp("wvsf")
    e.insn(f"{wv_p0} = v_add_u32 {wv_p0_bv}, {row_ld_v}")
    e.insn(f"{wv_sr} = v_and_b32 {wv_p0}, {wv_rm}")
    e.insn(f"{wv_sl} = v_sub_nc_u32 {wv_p0}, {wv_bp}")
    e.insn(f"{wv_ir} = v_cmp_ne_i32 {e.v_mov_copy('%win_is_ring', 'wvirv')}, {e.v_mov(0, 'zwvir')}")
    e.insn(f"{wv_s0} = v_cndmask_b32 {wv_sl}, {wv_sr}, {wv_ir}")
    e.insn(f"{wv_sf} = v_cndmask_b32 {e.v_mov(0, 'zwvs')}, {wv_s0}, {wv_ok}")
    wv_sb = e.tmp("wvsb"); wv_bb = e.tmp("wvbb"); wv_go = e.tmp("wvgo")
    e.insn(f"{wv_sb} = v_lshlrev_b32_src0_inline {wv_sf}, 10")
    e.insn(f"{wv_bb} = v_lshlrev_b32_src0_inline {blk16_v}, 5")
    e.insn(f"{wv_go} = v_add_u32 {wv_sb}, {wv_bb}")
    zwv = e.v_mov(0, "zwvm")
    for hk in range(2):
        wvq = e.tmp(f"wvq{hk}")
        e.insn(f"{wvq} = global_load_b128_saddr {wv_go}, %win_kv {{offset = {hk * 16}}}")
        own_hk = []
        for j in range(4):
            ej = e.tmp(f"wve{hk}_{j}"); mj = e.tmp(f"wvm{hk}_{j}")
            e.insn(f"{ej} = slice {wvq}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            e.insn(f"{mj} = v_cndmask_b32 {zwv}, {ej}, {wv_ok}")
            own_hk.append(mj)
        write_v_half(own_hk, hk, f"wvh{hk}")
    e.insn("low.br ^lv_done")

    e.label("^lv_comp")
    c_288_vc = e.v_mov(288, "c288vc")
    rv_r = e.tmp("rvr"); rv_bx8 = e.tmp("rvbx8")
    rv_pko = e.tmp("rvpko"); rv_sfo = e.tmp("rvsfo")
    rv_pka = e.tmp("rvpka"); rv_sfa = e.tmp("rvsfa")
    e.insn(f"{rv_r} = v_mul_lo_u32 {row_ld_v}, {c_288_vc}")
    e.insn(f"{rv_bx8} = v_lshlrev_b32_src0_inline {blk16_v}, 3")
    e.insn(f"{rv_pko} = v_add_u32 {rv_r}, {rv_bx8}")
    e.insn(f"{rv_sfo} = v_add_u32 {rv_r}, {blk16_v}")
    e.insn(f"{rv_pka} = v_add_u32 %lds_base, {rv_pko}")
    e.insn(f"{rv_sfa} = v_add_u32 %lds_base, {rv_sfo}")
    rv_pk64 = e.tmp("rvpk64"); rv_sf8 = e.tmp("rvsf8")
    e.insn(f"{rv_pk64} = ds_read_b64 {rv_pka} {{offset = {OFF_RAW}}}")
    e.insn(f"{rv_sf8} = ds_read_u8 {rv_sfa} {{offset = {OFF_RAW + 256}}}")
    rv_pkl = e.tmp("rvpkl"); rv_pkh = e.tmp("rvpkh")
    e.insn(f"{rv_pkl} = slice {rv_pk64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{rv_pkh} = slice {rv_pk64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")

    vc_7f = e.v_mov(0x7F, "v7f"); vc_78 = e.v_mov(0x78, "v78")
    vc_3c00 = e.v_mov(0x3C000000, "v3c"); vc_inv512 = e.v_mov(f32_u32(1.0 / 512.0), "vi512")
    vc_7fff = e.v_mov(0x7FFF, "v7fff")
    vc_07 = e.v_mov(0x07070707, "v07"); vc_08 = e.v_mov(0x08080808, "v08")
    vh_hi, vh_lo, vl_hi, vl_lo, vsgn = e.build_nvfp4_e4m3_tables(
        rv_sf8, vc_7f, vc_78, vc_3c00, vc_inv512, vc_7fff, "cv"
    )
    vc_sel0 = e.v_mov(0x05010400, "vsel0"); vc_sel1 = e.v_mov(0x07030602, "vsel1")
    vu0 = e.unpack_nvfp4_8_to_bf16x2(rv_pkl, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07, vc_08, vc_sel0, vc_sel1, "vu0")
    write_v_half(vu0, 0, "cvh0")
    vu1 = e.unpack_nvfp4_8_to_bf16x2(rv_pkh, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07, vc_08, vc_sel0, vc_sel1, "vu1")
    write_v_half(vu1, 1, "cvh1")
    e.insn("low.br ^lv_done")

    e.label("^lv_done")
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # =========================================================================
    # Step 5: Rescale o_acc[0..3] + PV (4x v_wmma_f32_16x16x16_bf16)
    #   Rescale BEFORE loading pf/v, and use one di at a time (or alpha[0..7] -> di=0..3)
    #   to keep peak VGPRs <= 96 (16w/SIMD = 2x occupancy)!
    # =========================================================================
    lh_pv = get_lhalf("lhpv")
    mh0_v = e.v_mov_copy(mh0_s, "mh0va")
    al_lh = e.tmp("allh"); al_off = e.tmp("aloff"); al_ad = e.tmp("alad")
    e.insn(f"{al_lh} = v_add_u32 {mh0_v}, {lh_pv}")
    e.insn(f"{al_off} = v_lshlrev_b32_src0_inline {al_lh}, 2")
    e.insn(f"{al_ad} = v_add_u32 %lds_base, {al_off}")

    al_vs = []
    for e_i in range(8):
        ae = e.tmp(f"alv{e_i}")
        e.insn(f"{ae} = ds_read_b32 {al_ad} {{offset = {OFF_ALPHA + e_i * 8}}}")
        al_vs.append(ae)

    # Rescale o_acc[0..3] FIRST so al_vs[0..7] DIE before pf/v0/v1 load!
    o_new = []
    for di in range(4):
        els = []
        for e_i in range(8):
            oe = e.tmp(f"oe{di}_{e_i}")
            sc_o = e.tmp(f"os{di}_{e_i}")
            e.insn(f"{oe} = slice %o_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{sc_o} = v_mul_f32 {oe}, {al_vs[e_i]}")
            els.append(sc_o)
        oc = e.tmp(f"ocr{di}")
        e.insn(f"{oc} = concat({', '.join(els)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        o_new.append(oc)

    e.insn("low.schedule.phase")
    l16_pv = get_lane16("l16pv")
    c_48_pv = e.v_mov(P_ROW_STRIDE, "c48pv")
    pm_row = e.tmp("pmrow"); pm_o = e.tmp("pmo"); pm_ad = e.tmp("pmad")
    e.insn(f"{pm_row} = v_add_u32 {mh0_v}, {l16_pv}")
    e.insn(f"{pm_o} = v_mul_lo_u32 {pm_row}, {c_48_pv}")
    e.insn(f"{pm_ad} = v_add_u32 %lds_base, {pm_o}")
    pf0 = e.tmp("pf0"); pf1 = e.tmp("pf1"); pf = e.tmp("pf")
    e.insn(f"{pf0} = ds_read_b128 {pm_ad} {{offset = {OFF_P}}}")
    e.insn(f"{pf1} = ds_read_b128 {pm_ad} {{offset = {OFF_P + 16}}}")
    e.insn(f"{pf} = concat({pf0}, {pf1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")

    # Emit 1 di at a time with low.schedule.phase so va0/va1 and vf reuse the EXACT same 8+2 VGPRs!
    o_outs = []
    for di in range(4):
        e.insn("low.schedule.phase")
        l16_d = get_lane16(f"l16d_{di}")
        v_swz_s = e.tmp(f"vswzs_{di}"); v_swz = e.tmp(f"vswz_{di}"); l16_64 = e.tmp(f"l1664_{di}")
        e.insn(f"{v_swz_s} = v_lshrrev_b32_src0_inline {l16_d}, 1")
        e.insn(f"{v_swz} = v_and_b32_src0_inline {v_swz_s}, 3")
        e.insn(f"{l16_64} = v_lshlrev_b32_src0_inline {l16_d}, 6")
        dg2_s = e.tmp(f"dg2s_{di}")
        e.insn(f"{dg2_s} = s_lshl_b32 {d_grp_s}, {s_1}")
        if (di >> 1) == 0:
            db32_s = dg2_s
        else:
            db32_s = e.tmp(f"db32s_{di}")
            e.insn(f"{db32_s} = s_or_b32 {dg2_s}, {s_1}")
        db_off_s = e.tmp(f"dbo_{di}")
        e.insn(f"{db_off_s} = s_mul_i32 {db32_s}, {e.s_mov(V_BLK_STRIDE, f'svb{di}')}")
        db_off_v = e.v_mov_copy(db_off_s, f"dbov_{di}")
        vb0 = e.tmp(f"vb0_{di}"); vb1 = e.tmp(f"vb1_{di}")
        e.insn(f"{vb0} = v_add_u32 {db_off_v}, {l16_64}")
        e.insn(f"{vb1} = v_add_u32 %lds_base, {vb0}")
        half_c = (di & 1) << 1
        if half_c == 0:
            c0_x = v_swz
        else:
            c0_x = e.tmp(f"c0x_{di}")
            e.insn(f"{c0_x} = v_xor_b32_src0_inline {v_swz}, {half_c}")
        c1_x = e.tmp(f"c1x_{di}")
        e.insn(f"{c1_x} = v_xor_b32_src0_inline {v_swz}, {half_c | 1}")
        c0_b = e.tmp(f"c0b_{di}"); c1_b = e.tmp(f"c1b_{di}")
        va0 = e.tmp(f"va0_{di}"); va1 = e.tmp(f"va1_{di}")
        e.insn(f"{c0_b} = v_lshlrev_b32_src0_inline {c0_x}, 4")
        e.insn(f"{c1_b} = v_lshlrev_b32_src0_inline {c1_x}, 4")
        e.insn(f"{va0} = v_add_u32 {vb1}, {c0_b}")
        e.insn(f"{va1} = v_add_u32 {vb1}, {c1_b}")
        v0 = e.tmp(f"v0_{di}"); v1 = e.tmp(f"v1_{di}"); vf = e.tmp(f"vf_{di}")
        e.insn(f"{v0} = ds_read_b128 {va0}")
        e.insn(f"{v1} = ds_read_b128 {va1}")
        e.insn(f"{vf} = concat({v0}, {v1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        oi = e.tmp(f"pvi_{di}"); oo = e.tmp(f"pvo_{di}")
        e.insn(f"{oi} = copy {o_new[di]} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
        e.insn(f"{oo} = v_wmma_f32_16x16x16_bf16 {pf}, {vf}, {oi}")
        o_outs.append(oo)

    e.insn("s_barrier")
    ti_nx = e.tmp("tinx")
    e.insn(f"{ti_nx} = s_add_u32 %tile_i, {s_1}")
    phi_nx = [f"{ti_nx}: reg<amdgpu.sgpr>"] + [f"{o}: reg<amdgpu.vgpr x8>" for o in o_outs]
    e.insn(f"low.br ^tl_hdr({', '.join(phi_nx)})")

    # =========================================================================
    # Step 6: Epilogue (normalize by rcp(s_l), stage ep_u16, NT store BF16)
    # =========================================================================
    e.label("^tl_done")
    is_w0_ep = e.tmp("iw0ep")
    e.insn(f"{is_w0_ep} = s_cmp_eq_i32 {w_s}, {s_0}")
    e.insn(f"low.cond_br {is_w0_ep}, ^ep_invl, ^ep_stage_sync : reg<amdgpu.scc>")
    e.label("^ep_invl")
    ln_ep = get_lane("lnep")
    ln_x4_ep = e.tmp("lnx4ep")
    e.insn(f"{ln_x4_ep} = v_lshlrev_b32_src0_inline {ln_ep}, 2")
    el_ad = e.tmp("elad"); el_v = e.tmp("elv"); el_inv = e.tmp("elinv")
    e.insn(f"{el_ad} = v_add_u32 %lds_base, {ln_x4_ep}")
    e.insn(f"{el_v} = ds_read_b32 {el_ad} {{offset = {OFF_L}}}")
    e.insn(f"{el_inv} = v_rcp_f32 {el_v}")
    e.insn(f"ds_write_b32 {el_ad}, {el_inv} {{offset = {OFF_ALPHA}}}")
    e.insn("low.br ^ep_stage_sync")

    e.label("^ep_stage_sync")
    e.insn("s_barrier")

    _emit_woa8_i8_epilogue(e, EP_ROW_STRIDE, OFF_ALPHA, OFF_L, get_lane, get_lane16, get_lhalf,
                           w_s, m_grp_s, dw_s, h0_s, mh0_s, s_0, s_1, s_2, s_3, s_4, s_5, s_7)
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w512 = index.constant 512 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w512, %one, %one) : index")
    e.emit("} launch(%out_i8: buffer, %su_base: buffer, %rope_cos: buffer, %rope_sin: buffer, %ascale_base: buffer, %abias_base: buffer, %q_bf16: buffer, %win_kv: buffer, %comp_kv: buffer, %comp_idxs: buffer, %attn_sink: buffer, %win_size: i32, %win_is_ring: i32, %win_base_pos: i32, %n_comp_sel: i32, %H: i32, %start_pos: i32, %scale_bits: i32, %out_stride: i32, %q_stride: i32, %su_g_stride: i32, %out_g_stride: i32, %T_tok: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_i8, %su_base, %rope_cos, %rope_sin, %ascale_base, %abias_base, %q_bf16, %win_kv, %comp_kv, %comp_idxs, %attn_sink, %win_size, %win_is_ring, %win_base_pos, %n_comp_sel, %H, %start_pos, %scale_bits, %out_stride, %q_stride, %su_g_stride, %out_g_stride, %T_tok)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()




def emit_rmsnorm_rht128_bf16_to_i8(e: Emitter):
    """dsv41_rmsnorm_rht128_bf16_to_i8:
    Fused RMSNorm (in-place BF16 write-back for indexer!) + RHT-128 + INT8 quant.
    Grid: (1, T, 1), Block: (256, 1, 1) [8 waves], LDS: 5,184 B (N <= 1280, N % 128 == 0).
    Refs (6): x_bf16 (in/out), norm_w_bf16, su_base, out_i8, ascale_base, abias_base
    Consts (2): N, eps_bits
    """
    name = "dsv41_rmsnorm_rht128_bf16_to_i8"
    wname = f"w_{name}"
    LDS_BYTES = 5184
    OFF_RED = 5120

    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %x_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %norm_w: reg<amdgpu.sgpr x2>,")
    e.emit("    %su_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_i8: reg<amdgpu.sgpr x2>,")
    e.emit("    %ascale_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %abias_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %N: reg<amdgpu.sgpr>,")
    e.emit("    %eps_bits: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    s_1 = e.s_mov(1, "qrs1")
    s_2 = e.s_mov(2, "qrs2")
    s_4 = e.s_mov(4, "qrs4")
    s_7 = e.s_mov(7, "qrs7")
    s_8 = e.s_mov(8, "qrs8")
    s_9 = e.s_mov(9, "qrs9")
    s_0 = e.s_mov(0, "qrs0")

    w_v = e.tmp("qrwv"); w_s = e.tmp("qrws"); ln = e.tmp("qrln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")

    n_blks = e.tmp("qrnb")
    e.insn(f"{n_blks} = s_lshr_b32 %N, {s_7}")
    x_row_b = e.tmp("qrxrb"); xt_lo = e.tmp("qrxtl"); xt_hi = e.tmp("qrxth")
    e.insn(f"{x_row_b} = s_lshl_b32 %N, {s_1}")
    e.insn(f"{xt_lo} = s_mul_i32 %by, {x_row_b}")
    e.insn(f"{xt_hi} = s_mul_hi_u32 %by, {x_row_b}")
    x_tok_ptr = e.ptr_add_s_u64("%x_bf16", xt_lo, xt_hi)

    ot_lo = e.tmp("qrotl"); ot_hi = e.tmp("qroth")
    e.insn(f"{ot_lo} = s_mul_i32 %by, %N")
    e.insn(f"{ot_hi} = s_mul_hi_u32 %by, %N")
    out_tok_ptr = e.ptr_add_s_u64("%out_i8", ot_lo, ot_hi)

    lx4 = e.tmp("qrlx4"); lx8 = e.tmp("qrlx8"); lx16 = e.tmp("qrlx16")
    c16_v = e.v_mov(16, "qrc16"); lxor16 = e.tmp("qrx16"); lxa16 = e.tmp("qra16")
    e.insn(f"{lx4} = v_lshlrev_b32_src0_inline {ln}, 2")
    e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {ln}, 3")
    e.insn(f"{lx16} = v_lshlrev_b32_src0_inline {ln}, 4")
    e.insn(f"{lxor16} = v_xor_b32 {ln}, {c16_v}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lxor16}, 2")

    w_x4_s = e.tmp("qrw4s"); w_x4_v = e.tmp("qrw4v"); lds_red_w = e.tmp("qrlrw")
    e.insn(f"{w_x4_s} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{w_x4_v} = v_mov_b32_copy {w_x4_s}")
    e.insn(f"{lds_red_w} = v_add_u32 %lds_base, {w_x4_v}")

    c_hi16 = e.v_mov(0xFFFF0000, "qrhi16")
    c_7fff = e.v_mov(0x7FFF, "qr7fff")
    c_sel_bf = e.v_mov(0x07060302, "qrselbf")
    c_abs = e.v_mov(_U32_C_ABS, "qrabs")
    c_eps = e.v_mov(_U32_C_EPS_RAW, "qreps")
    c_127 = e.v_mov(_U32_C_127, "qr127")
    c_m127 = e.v_mov(_U32_C_M127, "qrm127")
    c_4_127 = e.v_mov(_U32_C_4_127_INV128, "qr4127")
    c_m127_625 = e.v_mov(_U32_C_M127_625, "qrm1276")
    sel_04 = e.v_mov(_IU8_SEL_04, "qrs04")
    sel_5410 = e.v_mov(_IU8_SEL_5410, "qrs5410")
    v0 = e.v_mov(0, "qrv0")

    # Pass 1: sum of squares over N elements
    e.insn(f"low.br ^qr_p1_l({w_s}: reg<amdgpu.sgpr>, {v0}: reg<amdgpu.vgpr>)")
    e.label("^qr_p1_l(%p1_b: reg<amdgpu.sgpr>, %p1_ss: reg<amdgpu.vgpr>)")
    p1_ok = e.tmp("qrp1ok")
    e.insn(f"{p1_ok} = s_cmp_lt_u32 %p1_b, {n_blks}")
    e.insn(f"low.cond_br {p1_ok}, ^qr_p1_b, ^qr_p1_d : reg<amdgpu.scc>")
    e.label("^qr_p1_b")
    bb8 = e.tmp("qrbb8"); bb8_v = e.tmp("qrbb8v"); xad = e.tmp("qrxad")
    e.insn(f"{bb8} = s_lshl_b32 %p1_b, {s_8}")
    e.insn(f"{bb8_v} = v_mov_b32_copy {bb8}")
    e.insn(f"{xad} = v_add_u32 {bb8_v}, {lx8}")
    xv64 = e.tmp("qrx64")
    e.insn(f"{xv64} = global_load_b64_saddr {xad}, {x_tok_ptr}")
    xlo = e.tmp("qrxlo"); xhi = e.tmp("qrxhi")
    e.insn(f"{xlo} = slice {xv64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{xhi} = slice {xv64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    ss = "%p1_ss"
    for w_i in (xlo, xhi):
        f0 = e.bf16_to_f32_lo(w_i, "qrf0")
        f1 = e.bf16_to_f32_hi(w_i, c_hi16, "qrf1")
        s1 = e.tmp("qrss1"); s2 = e.tmp("qrss2")
        e.insn(f"{s1} = v_fma_f32 {f0}, {f0}, {ss}")
        e.insn(f"{s2} = v_fma_f32 {f1}, {f1}, {s1}")
        ss = s2
    bn1 = e.tmp("qrbn1")
    e.insn(f"{bn1} = s_add_u32 %p1_b, {s_8}")
    e.insn(f"low.br ^qr_p1_l({bn1}: reg<amdgpu.sgpr>, {ss}: reg<amdgpu.vgpr>)")

    e.label("^qr_p1_d")
    wss = _wave_reduce_sum_f32(e, "%p1_ss", lxa16)
    e.insn(f"ds_write_b32 {lds_red_w}, {wss} {{offset = {OFF_RED}}}")
    e.insn("s_barrier")
    tot_ss = e.tmp("qrtss0")
    e.insn(f"{tot_ss} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
    for wi in range(1, 8):
        sv = e.tmp(f"qrssv{wi}"); sn = e.tmp(f"qrssn{wi}")
        e.insn(f"{sv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
        e.insn(f"{sn} = v_add_f32 {tot_ss}, {sv}")
        tot_ss = sn
    n_f = e.tmp("qrnf"); inv_n = e.tmp("qrinvn"); mean_sq = e.tmp("qrmsq")
    eps_v = e.v_mov_copy("%eps_bits", "qrepsv"); ms_e = e.tmp("qrmse"); inv_rms = e.tmp("qrirms")
    e.insn(f"{n_f} = v_cvt_f32_u32 {e.v_mov_copy('%N', 'qrnv')}")
    e.insn(f"{inv_n} = v_rcp_f32 {n_f}")
    e.insn(f"{mean_sq} = v_mul_f32 {tot_ss}, {inv_n}")
    e.insn(f"{ms_e} = v_add_f32 {mean_sq}, {eps_v}")
    e.insn(f"{inv_rms} = v_rsq_f32 {ms_e}")

    # Pass 2: normalize x * inv_rms * norm_w, write normalized BF16 back in-place,
    # apply sign(su) + FWHT-128, write F32x4 to LDS, track amax.
    e.insn(f"low.br ^qr_p2_l({w_s}: reg<amdgpu.sgpr>, {v0}: reg<amdgpu.vgpr>)")
    e.label("^qr_p2_l(%p2_b: reg<amdgpu.sgpr>, %p2_am: reg<amdgpu.vgpr>)")
    p2_ok = e.tmp("qrp2ok")
    e.insn(f"{p2_ok} = s_cmp_lt_u32 %p2_b, {n_blks}")
    e.insn(f"low.cond_br {p2_ok}, ^qr_p2_b, ^qr_p2_d : reg<amdgpu.scc>")
    e.label("^qr_p2_b")
    b2_8 = e.tmp("qrb28"); b2_8v = e.tmp("qrb28v"); xad2 = e.tmp("qrxad2")
    e.insn(f"{b2_8} = s_lshl_b32 %p2_b, {s_8}")
    e.insn(f"{b2_8v} = v_mov_b32_copy {b2_8}")
    e.insn(f"{xad2} = v_add_u32 {b2_8v}, {lx8}")
    xv2 = e.tmp("qrx2"); wv2 = e.tmp("qrw2")
    e.insn(f"{xv2} = global_load_b64_saddr {xad2}, {x_tok_ptr}")
    e.insn(f"{wv2} = global_load_b64_saddr {xad2}, %norm_w")
    xl2 = e.tmp("qrxl2"); xh2 = e.tmp("qrxh2"); wl2 = e.tmp("qrwl2"); wh2 = e.tmp("qrwh2")
    e.insn(f"{xl2} = slice {xv2}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{xh2} = slice {xv2}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{wl2} = slice {wv2}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{wh2} = slice {wv2}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    nfs = []
    for xw, ww, tag in ((xl2, wl2, "lo"), (xh2, wh2, "hi")):
        xf0 = e.bf16_to_f32_lo(xw, f"qrxf0{tag}")
        xf1 = e.bf16_to_f32_hi(xw, c_hi16, f"qrxf1{tag}")
        wf0 = e.bf16_to_f32_lo(ww, f"qrwf0{tag}")
        wf1 = e.bf16_to_f32_hi(ww, c_hi16, f"qrwf1{tag}")
        n0t = e.tmp(f"qrnt0{tag}"); n1t = e.tmp(f"qrnt1{tag}")
        n0 = e.tmp(f"qrnf0{tag}"); n1 = e.tmp(f"qrnf1{tag}")
        e.insn(f"{n0t} = v_mul_f32 {xf0}, {inv_rms}")
        e.insn(f"{n1t} = v_mul_f32 {xf1}, {inv_rms}")
        e.insn(f"{n0} = v_mul_f32 {n0t}, {wf0}")
        e.insn(f"{n1} = v_mul_f32 {n1t}, {wf1}")
        nfs.extend([n0, n1])
    pk_lo = e.pack_bf16x2_rne(nfs[0], nfs[1], c_7fff, c_sel_bf)
    pk_hi = e.pack_bf16x2_rne(nfs[2], nfs[3], c_7fff, c_sel_bf)
    pk_64 = e.tmp("qrpk64")
    e.insn(f"{pk_64} = concat({pk_lo}, {pk_hi}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
    e.insn(f"global_store_b64_saddr {xad2}, {pk_64}, {x_tok_ptr}")

    su_off_s = e.tmp("qrsuos"); su_off_v = e.tmp("qrsuov")
    e.insn(f"{su_off_s} = s_lshl_b32 %p2_b, {s_4}")
    e.insn(f"{su_off_v} = v_mov_b32_copy {su_off_s}")
    sg_f = _apply_sign_4(e, nfs, "%su_base", su_off_v, ln)
    hf = _fwht128_wave4(e, sg_f, ln)
    lb9 = e.tmp("qrlb9"); lbv = e.tmp("qrlbv"); lad0 = e.tmp("qrlad0"); lad = e.tmp("qrlad")
    e.insn(f"{lb9} = s_lshl_b32 %p2_b, {s_9}")
    e.insn(f"{lbv} = v_mov_b32_copy {lb9}")
    e.insn(f"{lad0} = v_add_u32 %lds_base, {lbv}")
    e.insn(f"{lad} = v_add_u32 {lad0}, {lx16}")
    h4 = e.tmp("qrh4")
    e.insn(f"{h4} = concat({hf[0]}, {hf[1]}, {hf[2]}, {hf[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    e.insn(f"ds_write_b128 {lad}, {h4}")
    am = "%p2_am"
    for j in range(4):
        af = e.tmp(f"qraf{j}"); amn = e.tmp(f"qram{j}")
        e.insn(f"{af} = v_and_b32 {hf[j]}, {c_abs}")
        e.insn(f"{amn} = v_max_f32 {am}, {af}")
        am = amn
    bn2 = e.tmp("qrbn2")
    e.insn(f"{bn2} = s_add_u32 %p2_b, {s_8}")
    e.insn(f"low.br ^qr_p2_l({bn2}: reg<amdgpu.sgpr>, {am}: reg<amdgpu.vgpr>)")

    e.label("^qr_p2_d")
    wmax = _wave_reduce_max_f32(e, "%p2_am", lxa16)
    e.insn("s_barrier")
    e.insn(f"ds_write_b32 {lds_red_w}, {wmax} {{offset = {OFF_RED}}}")
    e.insn("s_barrier")
    rm = e.tmp("qrrm0")
    e.insn(f"{rm} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
    for wi in range(1, 8):
        rv = e.tmp(f"qrrmv{wi}"); rn = e.tmp(f"qrrmn{wi}")
        e.insn(f"{rv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
        e.insn(f"{rn} = v_max_f32 {rm}, {rv}")
        rm = rn
    am_c = e.tmp("qramc"); inv_am = e.tmp("qriam"); inv_s = e.tmp("qrinvs")
    e.insn(f"{am_c} = v_max_f32 {rm}, {c_eps}")
    e.insn(f"{inv_am} = v_rcp_f32 {am_c}")
    e.insn(f"{inv_s} = v_mul_f32 {c_127}, {inv_am}")

    # Pass 3: quantize LDS blocks -> out_i8, reduce sum_i8, write ascale/abias
    e.insn(f"low.br ^qr_p3_l({w_s}: reg<amdgpu.sgpr>, {v0}: reg<amdgpu.vgpr>)")
    e.label("^qr_p3_l(%p3_b: reg<amdgpu.sgpr>, %p3_sa: reg<amdgpu.vgpr>)")
    p3_ok = e.tmp("qrp3ok")
    e.insn(f"{p3_ok} = s_cmp_lt_u32 %p3_b, {n_blks}")
    e.insn(f"low.cond_br {p3_ok}, ^qr_p3_b, ^qr_p3_d : reg<amdgpu.scc>")
    e.label("^qr_p3_b")
    qlb9 = e.tmp("qrqlb9"); qlbv = e.tmp("qrqlbv"); qlad0 = e.tmp("qrqlad0"); qlad = e.tmp("qrqlad")
    e.insn(f"{qlb9} = s_lshl_b32 %p3_b, {s_9}")
    e.insn(f"{qlbv} = v_mov_b32_copy {qlb9}")
    e.insn(f"{qlad0} = v_add_u32 %lds_base, {qlbv}")
    e.insn(f"{qlad} = v_add_u32 {qlad0}, {lx16}")
    hr4 = e.tmp("qrhr4")
    e.insn(f"{hr4} = ds_read_b128 {qlad}")
    hv = [e.tmp(f"qrhv{j}") for j in range(4)]
    for j in range(4):
        e.insn(f"{hv[j]} = slice {hr4}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
    pk, sa_n = _quant4_i8(e, hv, inv_s, c_127, c_m127, sel_04, sel_5410, "%p3_sa")
    ob7 = e.tmp("qrob7"); obv = e.tmp("qrobv"); oad = e.tmp("qroad")
    e.insn(f"{ob7} = s_lshl_b32 %p3_b, {s_7}")
    e.insn(f"{obv} = v_mov_b32_copy {ob7}")
    e.insn(f"{oad} = v_add_u32 {obv}, {lx4}")
    e.insn(f"global_store_b32_saddr {oad}, {pk}, {out_tok_ptr}")
    bn3 = e.tmp("qrbn3")
    e.insn(f"{bn3} = s_add_u32 %p3_b, {s_8}")
    e.insn(f"low.br ^qr_p3_l({bn3}: reg<amdgpu.sgpr>, {sa_n}: reg<amdgpu.vgpr>)")

    e.label("^qr_p3_d")
    wsum = _wave_reduce_sum_i32(e, "%p3_sa", lxa16)
    e.insn("s_barrier")
    e.insn(f"ds_write_b32 {lds_red_w}, {wsum} {{offset = {OFF_RED}}}")
    e.insn("s_barrier")
    is_w0 = e.tmp("qriw0")
    e.insn(f"{is_w0} = s_cmp_eq_i32 {w_s}, {s_0}")
    e.insn(f"low.cond_br {is_w0}, ^qr_st, ^qr_dn : reg<amdgpu.scc>")
    e.label("^qr_st")
    ts = e.tmp("qrts0")
    e.insn(f"{ts} = ds_read_b32 %lds_base {{offset = {OFF_RED}}}")
    for wi in range(1, 8):
        tv = e.tmp(f"qrtsv{wi}"); tn = e.tmp(f"qrtsn{wi}")
        e.insn(f"{tv} = ds_read_b32 %lds_base {{offset = {OFF_RED + wi * 4}}}")
        e.insn(f"{tn} = v_add_u32 {ts}, {tv}")
        ts = tn
    ts_f = e.tmp("qrtsf"); abias_v = e.tmp("qrabi"); asc_v = e.tmp("qrasc")
    mb4_s = e.tmp("qrmb4s"); mb4_v = e.tmp("qrmb4v")
    e.insn(f"{ts_f} = v_cvt_f32_i32 {ts}")
    e.insn(f"{abias_v} = v_mul_f32 {ts_f}, {c_m127_625}")
    e.insn(f"{asc_v} = v_mul_f32 {am_c}, {c_4_127}")
    e.insn(f"{mb4_s} = s_lshl_b32 %by, {s_2}")
    e.insn(f"{mb4_v} = v_mov_b32_copy {mb4_s}")
    e.insn(f"global_store_b32_saddr {mb4_v}, {asc_v}, %ascale_base")
    e.insn(f"global_store_b32_saddr {mb4_v}, {abias_v}, %abias_base")
    e.insn("low.br ^qr_dn")
    e.label("^qr_dn")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%one, %gy, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%x_bf16: buffer, %norm_w: buffer, %su_base: buffer, %out_i8: buffer, %ascale_base: buffer, %abias_base: buffer, %N: i32, %eps_bits: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %by32, %x_bf16, %norm_w, %su_base, %out_i8, %ascale_base, %abias_base, %N, %eps_bits)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_kv_norm_rope_win_loom(e: Emitter):
    """dsv41_kv_norm_rope_win_loom:
    Fused RMSNorm (HD=512) + forward trailing-64-dim RoPE + optional win_kv ring write.
    Grid: (T, 1, 1), Block: (32, 1, 1), 0 LDS.
    Refs (5): kv_bf16 (in/out), kv_norm, rope_cos, rope_sin, win_kv_ring
    Consts (4): start_pos, win_size, write_ring, eps_bits
    """
    name = "dsv41_kv_norm_rope_win_loom"
    wname = f"w_{name}"

    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %kv_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %kv_norm: reg<amdgpu.sgpr x2>,")
    e.emit("    %rope_cos: reg<amdgpu.sgpr x2>,")
    e.emit("    %rope_sin: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %write_ring: reg<amdgpu.sgpr>,")
    e.emit("    %eps_bits: reg<amdgpu.sgpr>) asm {")

    s_0 = e.s_mov(0, "kvs0")
    s_1 = e.s_mov(1, "kvs1")
    s_7 = e.s_mov(7, "kvs7")
    s_10 = e.s_mov(10, "kvs10")

    ln = e.tmp("kvln")
    e.insn(f"{ln} = v_and_b32_src0_inline %tid, 31")
    lx8 = e.tmp("kvlx8"); c16_v = e.v_mov(16, "kvc16")
    lxor16 = e.tmp("kvx16"); lxa16 = e.tmp("kva16")
    e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {ln}, 3")
    e.insn(f"{lxor16} = v_xor_b32 {ln}, {c16_v}")
    e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lxor16}, 2")

    c_hi16 = e.v_mov(0xFFFF0000, "kvhi16")
    c_7fff = e.v_mov(0x7FFF, "kv7fff")
    c_sel_bf = e.v_mov(0x07060302, "kvselbf")
    c_inv512 = e.v_mov(f32_u32(1.0 / 512.0), "kvi512")
    eps_v = e.v_mov_copy("%eps_bits", "kvepsv")

    kv_off_s = e.tmp("kvoffs")
    e.insn(f"{kv_off_s} = s_lshl_b32 %bx, {s_10}")  # 512 * 2 = 1024 B/tok
    kv_tok_ptr = e.ptr_add_s_u64("%kv_bf16", kv_off_s)

    # Load 4 chunks x 128 dims (16 BF16/lane) and accumulate sum of squares
    xs = []
    ss = e.v_mov(0, "kvss0")
    for ch in range(4):
        xv = e.tmp(f"kvx_{ch}")
        e.insn(f"{xv} = global_load_b64_saddr {lx8}, {kv_tok_ptr} {{offset = {ch * 256}}}")
        xl = e.tmp(f"kvxl_{ch}"); xh = e.tmp(f"kvxh_{ch}")
        e.insn(f"{xl} = slice {xv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{xh} = slice {xv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        for w_i, t in ((xl, "l"), (xh, "h")):
            f0 = e.bf16_to_f32_lo(w_i, f"kvf0_{ch}{t}")
            f1 = e.bf16_to_f32_hi(w_i, c_hi16, f"kvf1_{ch}{t}")
            s1 = e.tmp(f"kvss1_{ch}{t}"); s2 = e.tmp(f"kvss2_{ch}{t}")
            e.insn(f"{s1} = v_fma_f32 {f0}, {f0}, {ss}")
            e.insn(f"{s2} = v_fma_f32 {f1}, {f1}, {s1}")
            ss = s2
            xs.extend([f0, f1])

    tot_ss = _wave_reduce_sum_f32(e, ss, lxa16)
    msq = e.tmp("kvmsq"); ms_e = e.tmp("kvmse"); inv_rms = e.tmp("kvirms")
    e.insn(f"{msq} = v_mul_f32 {tot_ss}, {c_inv512}")
    e.insn(f"{ms_e} = v_add_f32 {msq}, {eps_v}")
    e.insn(f"{inv_rms} = v_rsq_f32 {ms_e}")

    # Load RoPE cos/sin for trailing 64 dims (ch==3, lane>=16)
    pos_s = e.tmp("kvpos"); r_row_s = e.tmp("kvrrs")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %bx")
    e.insn(f"{r_row_s} = s_lshl_b32 {pos_s}, {s_7}")  # 32 * 4 = 128 B
    rcos_tok = e.ptr_add_s_u64("%rope_cos", r_row_s)
    rsin_tok = e.ptr_add_s_u64("%rope_sin", r_row_s)
    p_idx = e.tmp("kvpidx"); p_off = e.tmp("kvpoff"); is_hi16 = e.tmp("kvhi")
    e.insn(f"{p_idx} = v_and_b32_src0_inline {ln}, 15")
    e.insn(f"{p_off} = v_lshlrev_b32_src0_inline {p_idx}, 3")
    e.insn(f"{is_hi16} = v_cmp_ge_u32 {ln}, {c16_v}")
    c_pair = e.tmp("kvcp"); s_pair = e.tmp("kvsp")
    e.insn(f"{c_pair} = global_load_b64_saddr {p_off}, {rcos_tok}")
    e.insn(f"{s_pair} = global_load_b64_saddr {p_off}, {rsin_tok}")
    c0_r = e.tmp("kvc0"); c1_r = e.tmp("kvc1"); s0_r = e.tmp("kvs0r"); s1_r = e.tmp("kvs1r")
    e.insn(f"{c0_r} = slice {c_pair}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{c1_r} = slice {c_pair}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{s0_r} = slice {s_pair}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{s1_r} = slice {s_pair}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")

    # Compute ring pointer (used if write_ring != 0)
    ws_m1 = e.tmp("kvwsm1"); rslot = e.tmp("kvrsl"); w_off = e.tmp("kvwoff")
    e.insn(f"{ws_m1} = s_sub_u32 %win_size, {s_1}")
    e.insn(f"{rslot} = s_and_b32 {pos_s}, {ws_m1}")
    e.insn(f"{w_off} = s_lshl_b32 {rslot}, {s_10}")
    win_tok_ptr = e.ptr_add_s_u64("%win_kv", w_off)

    do_ring = e.tmp("kvdr")
    e.insn(f"{do_ring} = s_cmp_ge_u32 %bx, %write_ring")

    pks = []
    for ch in range(4):
        wv = e.tmp(f"kvw_{ch}")
        e.insn(f"{wv} = global_load_b64_saddr {lx8}, %kv_norm {{offset = {ch * 256}}}")
        wl = e.tmp(f"kvwl_{ch}"); wh = e.tmp(f"kvwh_{ch}")
        e.insn(f"{wl} = slice {wv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{wh} = slice {wv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        ws = [
            e.bf16_to_f32_lo(wl, f"kvwf0_{ch}"),
            e.bf16_to_f32_hi(wl, c_hi16, f"kvwf1_{ch}"),
            e.bf16_to_f32_lo(wh, f"kvwf2_{ch}"),
            e.bf16_to_f32_hi(wh, c_hi16, f"kvwf3_{ch}"),
        ]
        ns = []
        for j in range(4):
            t0 = e.tmp(f"kvt0_{ch}_{j}"); nv = e.tmp(f"kvnv_{ch}_{j}")
            e.insn(f"{t0} = v_mul_f32 {xs[ch * 4 + j]}, {inv_rms}")
            e.insn(f"{nv} = v_mul_f32 {t0}, {ws[j]}")
            ns.append(nv)
        if ch == 3:
            # Forward RoPE on lane >= 16: y0 = x0*c - x1*s; y1 = x0*s + x1*c
            r_ns = []
            for pi, (cc, ss_r) in enumerate([(c0_r, s0_r), (c1_r, s1_r)]):
                x0, x1 = ns[2 * pi], ns[2 * pi + 1]
                p0 = e.tmp(f"kvp0_{pi}"); p1 = e.tmp(f"kvp1_{pi}")
                y0 = e.tmp(f"kvy0_{pi}"); y1 = e.tmp(f"kvy1_{pi}")
                m0 = e.tmp(f"kvm0_{pi}"); m1 = e.tmp(f"kvm1_{pi}")
                e.insn(f"{p0} = v_mul_f32 {x0}, {cc}")
                e.insn(f"{p1} = v_mul_f32 {x1}, {ss_r}")
                e.insn(f"{y0} = v_sub_f32 {p0}, {p1}")
                p2 = e.tmp(f"kvp2_{pi}")
                e.insn(f"{p2} = v_mul_f32 {x1}, {cc}")
                e.insn(f"{y1} = v_fma_f32 {x0}, {ss_r}, {p2}")
                e.insn(f"{m0} = v_cndmask_b32 {x0}, {y0}, {is_hi16}")
                e.insn(f"{m1} = v_cndmask_b32 {x1}, {y1}, {is_hi16}")
                r_ns.extend([m0, m1])
            ns = r_ns
        p01 = e.pack_bf16x2_rne(ns[0], ns[1], c_7fff, c_sel_bf)
        p23 = e.pack_bf16x2_rne(ns[2], ns[3], c_7fff, c_sel_bf)
        pk64 = e.tmp(f"kvpk_{ch}")
        e.insn(f"{pk64} = concat({p01}, {p23}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"global_store_b64_saddr {lx8}, {pk64}, {kv_tok_ptr} {{offset = {ch * 256}}}")
        pks.append(pk64)

    e.insn(f"low.cond_br {do_ring}, ^kv_wring, ^kv_done : reg<amdgpu.scc>")
    e.label("^kv_wring")
    for ch in range(4):
        e.insn(f"global_store_b64_saddr {lx8}, {pks[ch]}, {win_tok_ptr} {{offset = {ch * 256}}}")
    e.insn("low.br ^kv_done")
    e.label("^kv_done")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w32 = index.constant 32 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w32, %one, %one) : index")
    e.emit("} launch(%kv_bf16: buffer, %kv_norm: buffer, %rope_cos: buffer, %rope_sin: buffer, %win_kv: buffer, %start_pos: i32, %win_size: i32, %write_ring: i32, %eps_bits: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %kv_bf16, %kv_norm, %rope_cos, %rope_sin, %win_kv, %start_pos, %win_size, %write_ring, %eps_bits)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_q_rope_inplace_loom(e: Emitter):
    """dsv41_q_rope_inplace_loom:
    Vectorized b64 forward trailing-64-dim RoPE for Q [T, H, HD] (H even, HD >= 64).
    Grid: ((H + 31) / 32, T, 1), Block: (256, 1, 1) [8 waves, 16 lanes/head, 2 iters = 32 heads/WG].
    Refs (3): q_bf16, rope_cos, rope_sin
    Consts (3): H, HD, start_pos
    """
    name = "dsv41_q_rope_inplace_loom"
    wname = f"w_{name}"

    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %rope_cos: reg<amdgpu.sgpr x2>,")
    e.emit("    %rope_sin: reg<amdgpu.sgpr x2>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %HD: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %inverse: reg<amdgpu.sgpr>) asm {")

    s_0 = e.s_mov(0, "qrps0")
    s_1 = e.s_mov(1, "qrps1")
    s_sgn = e.s_mov(0x80000000, "qrpssgn")
    s_5 = e.s_mov(5, "qrps5")
    s_7 = e.s_mov(7, "qrps7")
    s_16 = e.s_mov(16, "qrps16")
    s_64 = e.s_mov(64, "qrps64")

    hw_v = e.tmp("qrphwv"); hw_s = e.tmp("qrphws")
    l16 = e.tmp("qrpl16"); p_off = e.tmp("qrppoff")
    e.insn(f"{hw_v} = v_lshrrev_b32_src0_inline %tid, 4")  # 0..15 half-wave idx (1 head/half-wave)
    e.insn(f"{l16} = v_and_b32_src0_inline %tid, 15")
    e.insn(f"{p_off} = v_lshlrev_b32_src0_inline {l16}, 3")  # 8 B/lane = 2 floats = 4 BF16

    pos_s = e.tmp("qrppos"); r_row_s = e.tmp("qrprrs")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")
    e.insn(f"{r_row_s} = s_lshl_b32 {pos_s}, {s_7}")  # 32 * 4 = 128 B
    rcos_tok = e.ptr_add_s_u64("%rope_cos", r_row_s)
    rsin_tok = e.ptr_add_s_u64("%rope_sin", r_row_s)
    c_pair = e.tmp("qrpcp"); s_pair = e.tmp("qrpsp")
    e.insn(f"{c_pair} = global_load_b64_saddr {p_off}, {rcos_tok}")
    e.insn(f"{s_pair} = global_load_b64_saddr {p_off}, {rsin_tok}")
    c0_r = e.tmp("qrpc0"); c1_r = e.tmp("qrpc1"); s0_raw = e.tmp("qrps0rw"); s1_raw = e.tmp("qrps1rw")
    e.insn(f"{c0_r} = slice {c_pair}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{c1_r} = slice {c_pair}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{s0_raw} = slice {s_pair}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{s1_raw} = slice {s_pair}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    is_inv = e.tmp("qrpinv"); sgn_s = e.tmp("qrpsgns"); sgn_v = e.tmp("qrpsgnv")
    s0_r = e.tmp("qrps0r"); s1_r = e.tmp("qrps1r")
    e.insn(f"{is_inv} = s_cmp_gt_u32 %inverse, {s_0}")
    e.insn(f"{sgn_s} = s_cselect_b32 {s_sgn}, {s_0}, {is_inv}")
    e.insn(f"{sgn_v} = v_mov_b32_copy {sgn_s}")
    e.insn(f"{s0_r} = v_xor_b32 {s0_raw}, {sgn_v}")
    e.insn(f"{s1_r} = v_xor_b32 {s1_raw}, {sgn_v}")

    c_hi16 = e.v_mov(0xFFFF0000, "qrphi16")
    c_7fff = e.v_mov(0x7FFF, "qrp7fff")
    c_sel_bf = e.v_mov(0x07060302, "qrpselbf")

    # Token base pointer at trailing 64 dims
    hd_b = e.tmp("qrphdb"); q_tok_e = e.tmp("qrpqte"); r_off_e = e.tmp("qrproe")
    q_tok_lo = e.tmp("qrptlo"); q_tok_hi = e.tmp("qrpthi")
    e.insn(f"{hd_b} = s_lshl_b32 %HD, {s_1}")
    e.insn(f"{q_tok_e} = s_mul_i32 %by, %H")
    e.insn(f"{r_off_e} = s_sub_u32 %HD, {s_64}")
    e.insn(f"{q_tok_lo} = s_mul_i32 {q_tok_e}, {hd_b}")
    e.insn(f"{q_tok_hi} = s_mul_hi_u32 {q_tok_e}, {hd_b}")
    q_tok_ptr = e.ptr_add_s_u64("%q_bf16", q_tok_lo, q_tok_hi)
    r_off_b = e.tmp("qrprob")
    e.insn(f"{r_off_b} = s_lshl_b32 {r_off_e}, {s_1}")
    q_r_ptr = e.ptr_add_s_u64(q_tok_ptr, r_off_b)

    h_base_s = e.tmp("qrphbs"); h_base_v = e.tmp("qrphbv"); h_v = e.tmp("qrphv")
    hd_b_v = e.v_mov_copy(hd_b, "qrphdbv")
    e.insn(f"{h_base_s} = s_lshl_b32 %bx, {s_5}")  # bx * 32
    e.insn(f"{h_base_v} = v_mov_b32_copy {h_base_s}")
    e.insn(f"{h_v} = v_add_u32 {h_base_v}, {hw_v}")

    for it in range(2):
        h_it_s = e.tmp(f"qrphis_{it}")
        if it == 0:
            h_it_s = h_base_s
        else:
            e.insn(f"{h_it_s} = s_add_u32 {h_base_s}, {s_16}")
        it_ok = e.tmp(f"qrpok_{it}")
        e.insn(f"{it_ok} = s_cmp_lt_u32 {h_it_s}, %H")
        e.insn(f"low.cond_br {it_ok}, ^qrp_go_{it}, ^qrp_dn_{it} : reg<amdgpu.scc>")
        e.label(f"^qrp_go_{it}")
        hi_v = h_v if it == 0 else e.tmp(f"qrphvi_{it}")
        if it > 0:
            e.insn(f"{hi_v} = v_add_u32 {h_v}, {e.v_mov(16, f'qrpv16_{it}')}")
        ho = e.tmp(f"qrpho_{it}"); ad = e.tmp(f"qrpad_{it}")
        e.insn(f"{ho} = v_mul_lo_u32 {hi_v}, {hd_b_v}")
        e.insn(f"{ad} = v_add_u32 {ho}, {p_off}")
        xv = e.tmp(f"qrpxv_{it}")
        e.insn(f"{xv} = global_load_b64_saddr {ad}, {q_r_ptr}")
        xl = e.tmp(f"qrpxl_{it}"); xh = e.tmp(f"qrpxh_{it}")
        e.insn(f"{xl} = slice {xv}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{xh} = slice {xv}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        xs = [
            e.bf16_to_f32_lo(xl, f"qrpx0_{it}"),
            e.bf16_to_f32_hi(xl, c_hi16, f"qrpx1_{it}"),
            e.bf16_to_f32_lo(xh, f"qrpx2_{it}"),
            e.bf16_to_f32_hi(xh, c_hi16, f"qrpx3_{it}"),
        ]
        ys = []
        for pi, (cc, ss_r) in enumerate([(c0_r, s0_r), (c1_r, s1_r)]):
            x0, x1 = xs[2 * pi], xs[2 * pi + 1]
            p0 = e.tmp(f"qrpp0_{it}_{pi}"); p1 = e.tmp(f"qrpp1_{it}_{pi}")
            p2 = e.tmp(f"qrpp2_{it}_{pi}")
            y0 = e.tmp(f"qrpy0_{it}_{pi}"); y1 = e.tmp(f"qrpy1_{it}_{pi}")
            e.insn(f"{p0} = v_mul_f32 {x0}, {cc}")
            e.insn(f"{p1} = v_mul_f32 {x1}, {ss_r}")
            e.insn(f"{y0} = v_sub_f32 {p0}, {p1}")
            e.insn(f"{p2} = v_mul_f32 {x1}, {cc}")
            e.insn(f"{y1} = v_fma_f32 {x0}, {ss_r}, {p2}")
            ys.extend([y0, y1])
        pk01 = e.pack_bf16x2_rne(ys[0], ys[1], c_7fff, c_sel_bf)
        pk23 = e.pack_bf16x2_rne(ys[2], ys[3], c_7fff, c_sel_bf)
        pk64 = e.tmp(f"qrppk_{it}")
        e.insn(f"{pk64} = concat({pk01}, {pk23}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"global_store_b64_saddr {ad}, {pk64}, {q_r_ptr}")
        e.insn(f"low.br ^qrp_dn_{it}")
        e.label(f"^qrp_dn_{it}")

    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%q_bf16: buffer, %rope_cos: buffer, %rope_sin: buffer, %H: i32, %HD: i32, %start_pos: i32, %inverse: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %q_bf16, %rope_cos, %rope_sin, %H, %HD, %start_pos, %inverse)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()




def emit_mhc_post_mixes_t64(e: Emitter, sub_is_f32: bool, fuse_comb6: bool = False, n_ts: int = 4):
    """dsv41_mhc_post_mixes_t64_loom_{bf16,f32}:
    T_tile=64 fused mhc_post + mhc_mixes_part (4x hc_fn reuse in L1D + cached b_h_ stores).
    Exact drop-in ABI for k_mhc_post_mixes_prefill_nt_{bf16,f32} (except Grid.x = (T+63)/64).
    Grid: ((T + 63) / 64, 8, 1), Block: (256, 1, 1) [Wave32, 8 waves], LDS: 15,360 B (15.0 KiB).
    Refs (8): out_h, part_mix, part_ss, sub, res, cur_post, cur_comb, hc_fn
    Consts (2): T, D (D % 512 == 0)
    Safe for in-place out_h == res and arbitrary T (including T % 64 != 0).
    """
    ttag = f"t{n_ts * 16}"
    if fuse_comb6:
        name = f"dsv41_mhc_post_comb6_mixes_{ttag}_loom_f32" if sub_is_f32 else f"dsv41_mhc_post_comb6_mixes_{ttag}_loom_bf16"
    else:
        name = f"dsv41_mhc_post_mixes_{ttag}_loom_f32" if sub_is_f32 else f"dsv41_mhc_post_mixes_{ttag}_loom_bf16"
    wname = f"w_{name}"

    LDS_BYTES = 17408 if fuse_comb6 else 15360
    OFF_POST = 9216
    OFF_COMB = 10240
    OFF_SS = 14336
    OFF_TW = 15360
    SX_STREAM_BYTES = 16 * 144  # 2304
    SX_ROW_BYTES = 144

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %out_h: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_mix: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_ss: reg<amdgpu.sgpr x2>,")
    e.emit("    %sub: reg<amdgpu.sgpr x2>,")
    e.emit("    %res: reg<amdgpu.sgpr x2>,")
    e.emit("    %cur_post: reg<amdgpu.sgpr x2>,")
    e.emit("    %cur_comb: reg<amdgpu.sgpr x2>,")
    e.emit("    %hc_fn: reg<amdgpu.sgpr x2>,")
    if fuse_comb6:
        e.emit("    %slot_out: reg<amdgpu.sgpr x2>,")
        e.emit("    %topk_wts: reg<amdgpu.sgpr x2>,")
    e.emit("    %T: reg<amdgpu.sgpr>,")
    e.emit("    %D: reg<amdgpu.sgpr>" + ("," if fuse_comb6 else ") asm {"))
    if fuse_comb6:
        e.emit("    %route_scale_bits: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    s_0 = e.s_mov(0, "t64s0")
    s_1 = e.s_mov(1, "t64s1")
    s_2 = e.s_mov(2, "t64s2")
    s_3 = e.s_mov(3, "t64s3")
    s_4 = e.s_mov(4, "t64s4")
    s_6 = e.s_mov({4: 6, 2: 5, 1: 4}[n_ts], "t64s6")
    s_16 = e.s_mov(16, "t64s16")
    s_32 = e.s_mov(32, "t64s32")
    s_64 = e.s_mov(64, "t64s64")
    s_512 = e.s_mov(512, "t64s512")
    s_768 = e.s_mov(24 * 8 * 4, "t64s768")
    s_1024 = e.s_mov(1024, "t64s1024")
    s_4096 = e.s_mov(4096, "t64s4096")

    w_v = e.tmp("t64wv"); w_s = e.tmp("t64ws")
    lane = e.tmp("t64ln"); lane16 = e.tmp("t64l16"); l_half = e.tmp("t64lh")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")
    e.insn(f"{lane16} = v_and_b32_src0_inline %tid, 15")
    e.insn(f"{l_half} = v_lshrrev_b32_src0_inline {lane}, 4")

    n_grp_s = e.tmp("t64ng"); s_grp_s = e.tmp("t64sg")
    e.insn(f"{n_grp_s} = s_lshr_b32 {w_s}, {s_2}")
    e.insn(f"{s_grp_s} = s_and_b32 {w_s}, {s_3}")

    t0_s = e.tmp("t64t0")
    e.insn(f"{t0_s} = s_lshl_b32 %bx, {s_6}")  # bx * 64
    sk_s = "%by"

    tr = e.tmp("t64tr"); tc = e.tmp("t64tc")
    e.insn(f"{tr} = v_lshrrev_b32_src0_inline %tid, 4")
    e.insn(f"{tc} = v_and_b32_src0_inline %tid, 15")

    c_zero_v = e.v_mov(0, "t64czv")
    T_v = e.v_mov_copy("%T", "t64Tv")
    t0_v = e.v_mov_copy(t0_s, "t64t0v")

    # Preload s_post[64][4] (256 threads x 1 F32 = 1024 B)
    p_ti = e.tmp("t64pti"); p_gt = e.tmp("t64pgt"); p_ok = e.tmp("t64pok")
    p_safe_t = e.tmp("t64pst"); p_c = e.tmp("t64pc"); p_sh = e.tmp("t64psh")
    p_idx = e.tmp("t64pidx"); p_off = e.tmp("t64poff")
    p_val_g = e.tmp("t64pvg"); p_val = e.tmp("t64pv")
    p_lds_off = e.tmp("t64plds"); p_lds_ad = e.tmp("t64pldsa")
    e.insn(f"{p_ti} = v_lshrrev_b32_src0_inline %tid, 2")
    e.insn(f"{p_gt} = v_add_u32 {t0_v}, {p_ti}")
    e.insn(f"{p_ok} = v_cmp_lt_u32 {p_gt}, {T_v}")
    e.insn(f"{p_safe_t} = v_cndmask_b32 {c_zero_v}, {p_gt}, {p_ok}")
    e.insn(f"{p_c} = v_and_b32_src0_inline %tid, 3")
    e.insn(f"{p_sh} = v_lshlrev_b32_src0_inline {p_safe_t}, 2")
    e.insn(f"{p_idx} = v_add_u32 {p_sh}, {p_c}")
    e.insn(f"{p_off} = v_lshlrev_b32_src0_inline {p_idx}, 2")
    e.insn(f"{p_val_g} = global_load_b32_saddr {p_off}, %cur_post")
    e.insn(f"{p_val} = v_cndmask_b32 {c_zero_v}, {p_val_g}, {p_ok}")
    e.insn(f"{p_lds_off} = v_lshlrev_b32_src0_inline %tid, 2")
    e.insn(f"{p_lds_ad} = v_add_u32 %lds_base, {p_lds_off}")
    e.insn(f"ds_write_b32 {p_lds_ad}, {p_val} {{offset = {OFF_POST}}}")

    # Preload s_comb[64][16] (4 sub-tiles x 256 F32)
    c_lds_off = e.tmp("t64clds"); c_lds_ad = e.tmp("t64cldsa")
    e.insn(f"{c_lds_off} = v_lshlrev_b32_src0_inline %tid, 2")
    e.insn(f"{c_lds_ad} = v_add_u32 %lds_base, {c_lds_off}")
    for ts in range(n_ts):
        ts_t_v = e.v_mov_copy(e.s_mov(ts * 16, f"t64ts_{ts}"), f"t64tsv_{ts}") if ts > 0 else c_zero_v
        gt_me = e.tmp(f"t64gt_{ts}"); t_vld = e.tmp(f"t64tv_{ts}"); t_sf = e.tmp(f"t64tsf_{ts}")
        c_sh = e.tmp(f"t64csh_{ts}"); c_idx = e.tmp(f"t64cid_{ts}"); c_off = e.tmp(f"t64cof_{ts}")
        c_vg = e.tmp(f"t64cvg_{ts}"); c_v = e.tmp(f"t64cv_{ts}")
        e.insn(f"{gt_me} = v_add_u32 {t0_v}, {tr}")
        if ts > 0:
            gt_m2 = e.tmp(f"t64gt2_{ts}")
            e.insn(f"{gt_m2} = v_add_u32 {gt_me}, {ts_t_v}")
            gt_me = gt_m2
        e.insn(f"{t_vld} = v_cmp_lt_u32 {gt_me}, {T_v}")
        e.insn(f"{t_sf} = v_cndmask_b32 {c_zero_v}, {gt_me}, {t_vld}")
        e.insn(f"{c_sh} = v_lshlrev_b32_src0_inline {t_sf}, 4")
        e.insn(f"{c_idx} = v_add_u32 {c_sh}, {tc}")
        e.insn(f"{c_off} = v_lshlrev_b32_src0_inline {c_idx}, 2")
        e.insn(f"{c_vg} = global_load_b32_saddr {c_off}, %cur_comb")
        e.insn(f"{c_v} = v_cndmask_b32 {c_zero_v}, {c_vg}, {t_vld}")
        e.insn(f"ds_write_b32 {c_lds_ad}, {c_v} {{offset = {OFF_COMB + ts * 1024}}}")

    if fuse_comb6:
        # Preload s_tw[64][8] (k=0..5 weighted by route_scale; 2 passes of 256 threads = 64*8 F32 = 2048 B)
        rs_v = e.v_mov_copy("%route_scale_bits", "t64rsv")
        c_6_v = e.v_mov(6, "t64c6v")
        c_32_v = e.v_mov(32, "t64c32v")
        tw_row0 = e.tmp("t64twr0"); tw_k = e.tmp("t64twk"); tw_k_ok = e.tmp("t64twkok")
        tw_lds_off = e.tmp("t64twlo"); tw_lds_ad = e.tmp("t64twla")
        e.insn(f"{tw_row0} = v_lshrrev_b32_src0_inline %tid, 3")
        e.insn(f"{tw_k} = v_and_b32_src0_inline %tid, 7")
        e.insn(f"{tw_k_ok} = v_cmp_lt_u32 {tw_k}, {c_6_v}")
        e.insn(f"{tw_lds_off} = v_lshlrev_b32_src0_inline %tid, 2")
        e.insn(f"{tw_lds_ad} = v_add_u32 %lds_base, {tw_lds_off}")
        for tp in range(2 if n_ts == 4 else 1):
            tw_r = tw_row0 if tp == 0 else e.tmp(f"t64twr_{tp}")
            if tp == 1:
                e.insn(f"{tw_r} = v_add_u32 {tw_row0}, {c_32_v}")
            tw_gt = e.tmp(f"t64twgt_{tp}"); tw_tok = e.tmp(f"t64twtok_{tp}"); tw_ok = e.tmp(f"t64twok_{tp}")
            tw_st = e.tmp(f"t64twst_{tp}"); tw_sk = e.tmp(f"t64twsk_{tp}")
            tw_t6 = e.tmp(f"t64twt6_{tp}"); tw_idx = e.tmp(f"t64twid_{tp}"); tw_bo = e.tmp(f"t64twbo_{tp}")
            tw_vg = e.tmp(f"t64twvg_{tp}"); tw_vs = e.tmp(f"t64twvs_{tp}"); tw_v = e.tmp(f"t64twv_{tp}")
            e.insn(f"{tw_gt} = v_add_u32 {t0_v}, {tw_r}")
            e.insn(f"{tw_tok} = v_cmp_lt_u32 {tw_gt}, {T_v}")
            e.insn(f"{tw_ok} = s_and_b64 {tw_tok}, {tw_k_ok}")
            e.insn(f"{tw_st} = v_cndmask_b32 {c_zero_v}, {tw_gt}, {tw_ok}")
            e.insn(f"{tw_sk} = v_cndmask_b32 {c_zero_v}, {tw_k}, {tw_ok}")
            e.insn(f"{tw_t6} = v_mul_lo_u32 {tw_st}, {c_6_v}")
            e.insn(f"{tw_idx} = v_add_u32 {tw_t6}, {tw_sk}")
            e.insn(f"{tw_bo} = v_lshlrev_b32_src0_inline {tw_idx}, 2")
            e.insn(f"{tw_vg} = global_load_b32_saddr {tw_bo}, %topk_wts")
            e.insn(f"{tw_vs} = v_mul_f32 {tw_vg}, {rs_v}")
            e.insn(f"{tw_v} = v_cndmask_b32 {c_zero_v}, {tw_vs}, {tw_ok}")
            e.insn(f"ds_write_b32 {tw_lds_ad}, {tw_v} {{offset = {OFF_TW + tp * 1024}}}")

    # D slice for this sk in 0..7
    d_chunk_s = e.tmp("t64dch"); d0_s = e.tmp("t64d0"); d1_s = e.tmp("t64d1")
    e.insn(f"{d_chunk_s} = s_lshr_b32 %D, {s_3}")
    e.insn(f"{d0_s} = s_mul_i32 {sk_s}, {d_chunk_s}")
    e.insn(f"{d1_s} = s_add_u32 {d0_s}, {d_chunk_s}")

    D_b_s = e.tmp("t64Db"); total_k_b_s = e.tmp("t64tkb")
    e.insn(f"{D_b_s} = s_lshl_b32 %D, {s_1}")
    e.insn(f"{total_k_b_s} = s_lshl_b32 %D, {s_3}")
    sub_elem_shift = s_2 if sub_is_f32 else s_1
    sub_row_b_s = e.tmp("t64srb")
    e.insn(f"{sub_row_b_s} = s_lshl_b32 %D, {sub_elem_shift}")

    tk_b_v = e.v_mov_copy(total_k_b_s, "t64tkbv")
    sub_rb_v = e.v_mov_copy(sub_row_b_s, "t64srbv")
    D_b_v = e.v_mov_copy(D_b_s, "t64Dbv")
    tc_x8 = e.tmp("t64tcx8")
    e.insn(f"{tc_x8} = v_lshlrev_b32_src0_inline {tc}, 3")
    if sub_is_f32:
        tc_sub_off = e.tmp("t64tcso")
        e.insn(f"{tc_sub_off} = v_lshlrev_b32_src0_inline {tc}, 4")
    else:
        tc_sub_off = tc_x8

    # hc_fn base pointer for (n_grp, s_grp, lane16)
    sg_db_s = e.tmp("t64sgdb")
    e.insn(f"{sg_db_s} = s_mul_i32 {s_grp_s}, {D_b_s}")
    hc_s_ptr = e.ptr_add_s_u64("%hc_fn", sg_db_s)
    ng16_s = e.tmp("t64ng16")
    e.insn(f"{ng16_s} = s_lshl_b32 {n_grp_s}, {s_4}")
    ng16_v = e.v_mov_copy(ng16_s, "t64ng16v")
    r_raw = e.tmp("t64rr"); c_24_v = e.v_mov(24, "t64c24")
    r_valid = e.tmp("t64rv"); r_safe = e.tmp("t64rsf")
    e.insn(f"{r_raw} = v_add_u32 {ng16_v}, {lane16}")
    e.insn(f"{r_valid} = v_cmp_lt_u32 {r_raw}, {c_24_v}")
    e.insn(f"{r_safe} = v_cndmask_b32 {c_zero_v}, {r_raw}, {r_valid}")
    hc_lane_off = e.tmp("t64hclo")
    e.insn(f"{hc_lane_off} = v_mul_lo_u32 {r_safe}, {tk_b_v}")

    # s_x write/read & post/comb read base addresses
    c_144_v = e.v_mov(SX_ROW_BYTES, "t64c144")
    tr_144 = e.tmp("t64tr144"); sx_wr_off = e.tmp("t64sxwo"); sx_wr_ad = e.tmp("t64sxwa")
    e.insn(f"{tr_144} = v_mul_lo_u32 {tr}, {c_144_v}")
    e.insn(f"{sx_wr_off} = v_add_u32 {tr_144}, {tc_x8}")
    e.insn(f"{sx_wr_ad} = v_add_u32 %lds_base, {sx_wr_off}")

    s_2304 = e.s_mov(SX_STREAM_BYTES, "t64s2304")
    sx_sg_s = e.tmp("t64sxsg")
    e.insn(f"{sx_sg_s} = s_mul_i32 {s_grp_s}, {s_2304}")
    sx_sg_v = e.v_mov_copy(sx_sg_s, "t64sxsgv")
    l16_144 = e.tmp("t64l144"); sx_rd_t = e.tmp("t64sxrt"); sx_rd_ad = e.tmp("t64sxra")
    e.insn(f"{l16_144} = v_mul_lo_u32 {lane16}, {c_144_v}")
    e.insn(f"{sx_rd_t} = v_add_u32 {sx_sg_v}, {l16_144}")
    e.insn(f"{sx_rd_ad} = v_add_u32 %lds_base, {sx_rd_t}")

    tr_x16 = e.tmp("t64trx16"); tr_x64 = e.tmp("t64trx64")
    post_rd_ad = e.tmp("t64prda"); comb_rd_ad = e.tmp("t64crda")
    e.insn(f"{tr_x16} = v_lshlrev_b32_src0_inline {tr}, 4")
    e.insn(f"{tr_x64} = v_lshlrev_b32_src0_inline {tr}, 6")
    e.insn(f"{post_rd_ad} = v_add_u32 %lds_base, {tr_x16}")
    e.insn(f"{comb_rd_ad} = v_add_u32 %lds_base, {tr_x64}")

    # c_7fff/c_ffff0000/sel_7632 materialized inside ^t64_p to cut VGPR pressure

    t0_sub_s = []
    res_tptr = []
    out_tptr = []
    sub_tptr = []
    for ts in range(n_ts):
        if ts == 0:
            ts_s = t0_s
        else:
            ts_s = e.tmp(f"t64t0s_{ts}")
            e.insn(f"{ts_s} = s_add_u32 {t0_s}, {e.s_mov(ts * 16, f't64o16_{ts}')}")
        t0_sub_s.append(ts_s)
        tl = e.tmp(f"t64tkl_{ts}"); th = e.tmp(f"t64tkh_{ts}")
        e.insn(f"{tl} = s_mul_i32 {ts_s}, {total_k_b_s}")
        e.insn(f"{th} = s_mul_hi_u32 {ts_s}, {total_k_b_s}")
        res_tptr.append(e.ptr_add_s_u64("%res", tl, th))
        out_tptr.append(e.ptr_add_s_u64("%out_h", tl, th))
        sl = e.tmp(f"t64sbl_{ts}"); sh = e.tmp(f"t64sbh_{ts}")
        e.insn(f"{sl} = s_mul_i32 {ts_s}, {sub_row_b_s}")
        e.insn(f"{sh} = s_mul_hi_u32 {ts_s}, {sub_row_b_s}")
        sub_tptr.append(e.ptr_add_s_u64("%sub", sl, sh))
        if fuse_comb6:
            if ts == 0:
                slot_row_b_s = e.tmp("t64slrbs")
                e.insn(f"{slot_row_b_s} = s_mul_i32 {D_b_s}, {e.s_mov(6, 't64s6c')}")
                slot_rb_v = e.v_mov_copy(slot_row_b_s, "t64slrbv")
                tw_r_off = e.tmp("t64twroff"); tw_rd_ad = e.tmp("t64twrda")
                e.insn(f"{tw_r_off} = v_lshlrev_b32_src0_inline {tr}, 5")
                e.insn(f"{tw_rd_ad} = v_add_u32 %lds_base, {tw_r_off}")
                slot_tptr = []
            sll = e.tmp(f"t64sll_{ts}"); slh = e.tmp(f"t64slh_{ts}")
            e.insn(f"{sll} = s_mul_i32 {ts_s}, {slot_row_b_s}")
            e.insn(f"{slh} = s_mul_hi_u32 {ts_s}, {slot_row_b_s}")
            slot_tptr.append(e.ptr_add_s_u64("%slot_out", sll, slh))

    e.insn("s_barrier")

    acc_inits = [e.zero_acc8(f"t64ai{ts}") for ts in range(n_ts)]
    ss_inits = [c_zero_v for _ in range(n_ts)]

    phi_hdr = [f"{d0_s}: reg<amdgpu.sgpr>"] +               [f"{ss_inits[ts]}: reg<amdgpu.vgpr>" for ts in range(n_ts)] +               [f"{acc_inits[ts]}: reg<amdgpu.vgpr x8>" for ts in range(n_ts)]
    e.insn(f"low.br ^t64_hdr({', '.join(phi_hdr)})")
    hdr_args = ["%d_s: reg<amdgpu.sgpr>"] +                [f"%ss{ts}: reg<amdgpu.vgpr>" for ts in range(n_ts)] +                [f"%acc{ts}: reg<amdgpu.vgpr x8>" for ts in range(n_ts)]
    e.label(f"^t64_hdr({', '.join(hdr_args)})")
    d_ok = e.tmp("t64dok")
    e.insn(f"{d_ok} = s_cmp_lt_i32 %d_s, {d1_s}")
    e.insn(f"low.cond_br {d_ok}, ^t64_body, ^t64_done : reg<amdgpu.scc>")

    e.label("^t64_body")
    d_b_s = e.tmp("t64dbs")
    e.insn(f"{d_b_s} = s_lshl_b32 %d_s, {s_1}")
    d_b_v = e.v_mov_copy(d_b_s, "t64dbv")
    hc_d_off = e.tmp("t64hcdo")
    e.insn(f"{hc_d_off} = v_add_u32 {hc_lane_off}, {d_b_v}")

    ss_nxts = []
    acc_nxts = []
    w_x2_s = e.tmp("t64wx2")
    e.insn(f"{w_x2_s} = s_lshl_b32 {w_s}, {s_1}")
    for ts in range(n_ts):
        ts_ok = e.tmp(f"t64tsok_{ts}")
        e.insn(f"{ts_ok} = s_cmp_lt_i32 {t0_sub_s[ts]}, %T")
        e.insn(f"low.cond_br {ts_ok}, ^t64_ts_{ts}, ^t64_ts_skip_{ts} : reg<amdgpu.scc>")

        e.label(f"^t64_ts_skip_{ts}")
        e.insn(f"low.br ^t64_ts_end_{ts}(%ss{ts}: reg<amdgpu.vgpr>, %acc{ts}: reg<amdgpu.vgpr x8>)")

        e.label(f"^t64_ts_{ts}")
        w_t0_s = e.tmp(f"t64wt0_{ts}"); wt0_ok = e.tmp(f"t64w0ok_{ts}")
        e.insn(f"{w_t0_s} = s_add_u32 {t0_sub_s[ts]}, {w_x2_s}")
        e.insn(f"{wt0_ok} = s_cmp_lt_i32 {w_t0_s}, %T")
        e.insn(f"low.cond_br {wt0_ok}, ^t64_p_{ts}, ^t64_z_{ts} : reg<amdgpu.scc>")

        e.label(f"^t64_z_{ts}")
        z64 = e.tmp(f"t64z64_{ts}")
        e.insn(f"{z64} = concat({c_zero_v}, {c_zero_v}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        for s in range(4):
            e.insn(f"ds_write_b64 {sx_wr_ad}, {z64} {{offset = {s * SX_STREAM_BYTES}}}")
        e.insn(f"low.br ^t64_sy_{ts}(%ss{ts}: reg<amdgpu.vgpr>)")

        e.label(f"^t64_p_{ts}")
        c_7fff = e.v_mov(0x7FFF, f"t64c7f_{ts}")
        c_ffff0000 = e.v_mov(0xFFFF0000, f"t64cf0_{ts}")
        sel_7632 = e.v_mov(0x07060302, f"t64s76_{ts}")
        t0s_v = e.v_mov_copy(t0_sub_s[ts], f"t64t0sv_{ts}")
        gt_me = e.tmp(f"t64pgt_{ts}"); t_vld = e.tmp(f"t64ptv_{ts}"); t_sf = e.tmp(f"t64ptsf_{ts}")
        e.insn(f"{gt_me} = v_add_u32 {t0s_v}, {tr}")
        e.insn(f"{t_vld} = v_cmp_lt_u32 {gt_me}, {T_v}")
        e.insn(f"{t_sf} = v_cndmask_b32 {c_zero_v}, {tr}, {t_vld}")
        res_ro = e.tmp(f"t64rro_{ts}"); sub_ro = e.tmp(f"t64sro_{ts}")
        res_bv = e.tmp(f"t64rbv_{ts}"); sub_bv = e.tmp(f"t64sbv_{ts}")
        e.insn(f"{res_ro} = v_mul_lo_u32 {t_sf}, {tk_b_v}")
        e.insn(f"{sub_ro} = v_mul_lo_u32 {t_sf}, {sub_rb_v}")
        e.insn(f"{res_bv} = v_add_u32 {res_ro}, {tc_x8}")
        e.insn(f"{sub_bv} = v_add_u32 {sub_ro}, {tc_sub_off}")

        if sub_is_f32:
            dsbs = e.tmp(f"t64dsb_{ts}"); dsbv = e.tmp(f"t64dsbv_{ts}")
            sub_ad = e.tmp(f"t64sad_{ts}"); sub_ld = e.tmp(f"t64sld_{ts}")
            e.insn(f"{dsbs} = s_lshl_b32 %d_s, {s_2}")
            e.insn(f"{dsbv} = v_mov_b32_copy {dsbs}")
            e.insn(f"{sub_ad} = v_add_u32 {sub_bv}, {dsbv}")
            e.insn(f"{sub_ld} = global_load_b128_saddr {sub_ad}, {sub_tptr[ts]} {{slc = 1, dlc = 1}}")
            sv = []
            for j in range(4):
                sj = e.tmp(f"t64sv_{ts}_{j}")
                e.insn(f"{sj} = slice {sub_ld}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                sv.append(sj)
            if fuse_comb6:
                sl_ro = e.tmp(f"t64slro_{ts}"); sl_bv0 = e.tmp(f"t64slbv0_{ts}"); sl_ad0 = e.tmp(f"t64slad0_{ts}")
                e.insn(f"{sl_ro} = v_mul_lo_u32 {t_sf}, {slot_rb_v}")
                e.insn(f"{sl_bv0} = v_add_u32 {sl_ro}, {tc_x8}")
                e.insn(f"{sl_ad0} = v_add_u32 {sl_bv0}, {d_b_v}")
                tw_q0 = e.tmp(f"t64twq0_{ts}"); tw_q1 = e.tmp(f"t64twq1_{ts}")
                e.insn(f"{tw_q0} = ds_read_b128 {tw_rd_ad} {{offset = {OFF_TW + ts * 512}}}")
                e.insn(f"{tw_q1} = ds_read_b64 {tw_rd_ad} {{offset = {OFF_TW + ts * 512 + 16}}}")
                tws = []
                for k in range(4):
                    tk = e.tmp(f"t64tw_{ts}_{k}")
                    e.insn(f"{tk} = slice {tw_q0}[{k}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                    tws.append(tk)
                for k in range(2):
                    tk = e.tmp(f"t64tw_{ts}_{4+k}")
                    e.insn(f"{tk} = slice {tw_q1}[{k}] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
                    tws.append(tk)
                cur_sad = sl_ad0
                for wave_k in (0, 3):
                    sl_lds = []
                    for kk in range(3):
                        k = wave_k + kk
                        sld = e.tmp(f"t64slld_{ts}_{k}")
                        e.insn(f"{sld} = global_load_b64_saddr {cur_sad}, {slot_tptr[ts]} {{slc = 1, dlc = 1}}")
                        sl_lds.append(sld)
                        if k < 5:
                            nsad = e.tmp(f"t64slad_{ts}_{k+1}")
                            e.insn(f"{nsad} = v_add_u32 {cur_sad}, {D_b_v}")
                            cur_sad = nsad
                    for kk in range(3):
                        k = wave_k + kk
                        slo = e.tmp(f"t64sllo_{ts}_{k}"); shi = e.tmp(f"t64slhi_{ts}_{k}")
                        e.insn(f"{slo} = slice {sl_lds[kk]}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
                        e.insn(f"{shi} = slice {sl_lds[kk]}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
                        sfs = [
                            e.bf16_to_f32_lo(slo, f"t64cf0_{ts}_{k}"),
                            e.bf16_to_f32_hi(slo, c_ffff0000, f"t64cf1_{ts}_{k}"),
                            e.bf16_to_f32_lo(shi, f"t64cf2_{ts}_{k}"),
                            e.bf16_to_f32_hi(shi, c_ffff0000, f"t64cf3_{ts}_{k}"),
                        ]
                        for j in range(4):
                            nv = e.tmp(f"t64cfa_{ts}_{k}_{j}")
                            e.insn(f"{nv} = v_fma_f32 {sfs[j]}, {tws[k]}, {sv[j]}")
                            sv[j] = nv
        else:
            sub_ad = e.tmp(f"t64sad_{ts}"); sub_ld = e.tmp(f"t64sld_{ts}")
            e.insn(f"{sub_ad} = v_add_u32 {sub_bv}, {d_b_v}")
            e.insn(f"{sub_ld} = global_load_b64_saddr {sub_ad}, {sub_tptr[ts]} {{slc = 1, dlc = 1}}")
            s_lo = e.tmp(f"t64sl_{ts}"); s_hi = e.tmp(f"t64sh_{ts}")
            e.insn(f"{s_lo} = slice {sub_ld}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
            e.insn(f"{s_hi} = slice {sub_ld}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
            sv = [
                e.bf16_to_f32_lo(s_lo, f"t64sv0_{ts}"),
                e.bf16_to_f32_hi(s_lo, c_ffff0000, f"t64sv1_{ts}"),
                e.bf16_to_f32_lo(s_hi, f"t64sv2_{ts}"),
                e.bf16_to_f32_hi(s_hi, c_ffff0000, f"t64sv3_{ts}"),
            ]
            if fuse_comb6:
                sl_ro = e.tmp(f"t64slro_{ts}"); sl_bv0 = e.tmp(f"t64slbv0_{ts}"); sl_ad0 = e.tmp(f"t64slad0_{ts}")
                e.insn(f"{sl_ro} = v_mul_lo_u32 {t_sf}, {slot_rb_v}")
                e.insn(f"{sl_bv0} = v_add_u32 {sl_ro}, {tc_x8}")
                e.insn(f"{sl_ad0} = v_add_u32 {sl_bv0}, {d_b_v}")
                tw_q0 = e.tmp(f"t64twq0_{ts}"); tw_q1 = e.tmp(f"t64twq1_{ts}")
                e.insn(f"{tw_q0} = ds_read_b128 {tw_rd_ad} {{offset = {OFF_TW + ts * 512}}}")
                e.insn(f"{tw_q1} = ds_read_b64 {tw_rd_ad} {{offset = {OFF_TW + ts * 512 + 16}}}")
                tws = []
                for k in range(4):
                    tk = e.tmp(f"t64tw_{ts}_{k}")
                    e.insn(f"{tk} = slice {tw_q0}[{k}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                    tws.append(tk)
                for k in range(2):
                    tk = e.tmp(f"t64tw_{ts}_{4+k}")
                    e.insn(f"{tk} = slice {tw_q1}[{k}] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
                    tws.append(tk)
                cur_sad = sl_ad0
                for wave_k in (0, 3):
                    sl_lds = []
                    for kk in range(3):
                        k = wave_k + kk
                        sld = e.tmp(f"t64slld_{ts}_{k}")
                        e.insn(f"{sld} = global_load_b64_saddr {cur_sad}, {slot_tptr[ts]} {{slc = 1, dlc = 1}}")
                        sl_lds.append(sld)
                        if k < 5:
                            nsad = e.tmp(f"t64slad_{ts}_{k+1}")
                            e.insn(f"{nsad} = v_add_u32 {cur_sad}, {D_b_v}")
                            cur_sad = nsad
                    for kk in range(3):
                        k = wave_k + kk
                        slo = e.tmp(f"t64sllo_{ts}_{k}"); shi = e.tmp(f"t64slhi_{ts}_{k}")
                        e.insn(f"{slo} = slice {sl_lds[kk]}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
                        e.insn(f"{shi} = slice {sl_lds[kk]}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
                        sfs = [
                            e.bf16_to_f32_lo(slo, f"t64cf0_{ts}_{k}"),
                            e.bf16_to_f32_hi(slo, c_ffff0000, f"t64cf1_{ts}_{k}"),
                            e.bf16_to_f32_lo(shi, f"t64cf2_{ts}_{k}"),
                            e.bf16_to_f32_hi(shi, c_ffff0000, f"t64cf3_{ts}_{k}"),
                        ]
                        for j in range(4):
                            nv = e.tmp(f"t64cfa_{ts}_{k}_{j}")
                            e.insn(f"{nv} = v_fma_f32 {sfs[j]}, {tws[k]}, {sv[j]}")
                            sv[j] = nv

        base_ra = e.tmp(f"t64bra_{ts}")
        e.insn(f"{base_ra} = v_add_u32 {res_bv}, {d_b_v}")
        r_lo = []; r_hi = []
        ld_ra = base_ra
        for s in range(4):
            rbs = e.tmp(f"t64rb_{ts}_{s}")
            e.insn(f"{rbs} = global_load_b64_saddr {ld_ra}, {res_tptr[ts]}")  # W6-L3: MALL-cached x_mhc (<=24 MiB @ T<=512)
            ls = e.tmp(f"t64rl_{ts}_{s}"); hs = e.tmp(f"t64rh_{ts}_{s}")
            e.insn(f"{ls} = slice {rbs}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
            e.insn(f"{hs} = slice {rbs}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
            r_lo.append(ls); r_hi.append(hs)
            if s < 3:
                nr = e.tmp(f"t64lra{s+1}_{ts}")
                e.insn(f"{nr} = v_add_u32 {ld_ra}, {D_b_v}")
                ld_ra = nr

        pv = e.tmp(f"t64pv4_{ts}")
        e.insn(f"{pv} = ds_read_b128 {post_rd_ad} {{offset = {OFF_POST + ts * 256}}}")
        w_t1_s = e.tmp(f"t64wt1_{ts}"); wt1_ok = e.tmp(f"t64w1ok_{ts}")
        e.insn(f"{w_t1_s} = s_add_u32 {w_t0_s}, {s_1}")
        e.insn(f"{wt1_ok} = s_cmp_lt_i32 {w_t1_s}, %T")

        ss_acc = f"%ss{ts}"
        out_pks = []
        for s in range(4):
            ps = e.tmp(f"t64ps_{ts}_{s}")
            e.insn(f"{ps} = slice {pv}[{s}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            hs_v = [e.tmp(f"t64h_{ts}_{s}_{ei}") for ei in range(4)]
            for ei in range(4):
                e.insn(f"{hs_v[ei]} = v_mul_f32 {ps}, {sv[ei]}")
            for i in range(4):
                cr = e.tmp(f"t64cr_{ts}_{s}_{i}")
                e.insn(f"{cr} = ds_read_b128 {comb_rd_ad} {{offset = {OFF_COMB + ts * 1024 + i * 16}}}")
                ci = e.tmp(f"t64ci_{ts}_{s}_{i}")
                e.insn(f"{ci} = slice {cr}[{s}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                new_hs = []
                for ei in range(4):
                    src_r = r_lo if ei < 2 else r_hi
                    ri = (
                        e.bf16_to_f32_hi(src_r[i], c_ffff0000, f"t64rf_{ts}_{s}_{i}_{ei}")
                        if (ei & 1) else e.bf16_to_f32_lo(src_r[i], f"t64rf_{ts}_{s}_{i}_{ei}")
                    )
                    nt = e.tmp(f"t64hn_{ts}_{s}_{i}_{ei}")
                    e.insn(f"{nt} = v_fma_f32 {ci}, {ri}, {hs_v[ei]}")
                    new_hs.append(nt)
                hs_v = new_hs
            pk_lo = e.pack_bf16x2_rne(hs_v[0], hs_v[1], c_7fff, sel_7632)
            pk_hi = e.pack_bf16x2_rne(hs_v[2], hs_v[3], c_7fff, sel_7632)
            pklm = e.tmp(f"t64plm_{ts}_{s}"); pkhm = e.tmp(f"t64phm_{ts}_{s}")
            e.insn(f"{pklm} = v_cndmask_b32 {c_zero_v}, {pk_lo}, {t_vld}")
            e.insn(f"{pkhm} = v_cndmask_b32 {c_zero_v}, {pk_hi}, {t_vld}")
            pk64 = e.tmp(f"t64opk_{ts}_{s}")
            e.insn(f"{pk64} = concat({pklm}, {pkhm}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
            e.insn(f"ds_write_b64 {sx_wr_ad}, {pk64} {{offset = {s * SX_STREAM_BYTES}}}")
            ss1 = e.tmp(f"t64ss1_{ts}_{s}"); ss2 = e.tmp(f"t64ss2_{ts}_{s}")
            e.insn(f"{ss1} = v_dot2_f32_bf16 {pklm}, {pklm}, {ss_acc}")
            e.insn(f"{ss2} = v_dot2_f32_bf16 {pkhm}, {pkhm}, {ss1}")
            ss_acc = ss2
            if s == 0:
                st_ra = base_ra
            else:
                st_db = e.tmp(f"t64stdb_{ts}_{s}")
                e.insn(f"{st_db} = s_mul_i32 {D_b_s}, {e.s_mov(s, f't64ss_{ts}_{s}')}")
                st_ra = e.tmp(f"t64stra_{ts}_{s}")
                e.insn(f"{st_ra} = v_add_u32 {base_ra}, {e.v_mov_copy(st_db, f't64stdv_{ts}_{s}')}")
            ex_lo0 = e.tmp(f"t64xl0_{ts}_{s}"); ex_lo = e.tmp(f"t64xl_{ts}_{s}"); ex_hi = e.s_mov(0, f"t64xh_{ts}_{s}")
            e.insn(f"{ex_lo0} = s_cselect_b32 {e.s_mov(0xFFFF, f't64m16_{ts}_{s}')}, {s_0}, {wt0_ok}")
            e.insn(f"{ex_lo} = s_cselect_b32 {e.s_mov(0xFFFFFFFF, f't64m32_{ts}_{s}')}, {ex_lo0}, {wt1_ok}")
            ex_m = e.tmp(f"t64xm_{ts}_{s}"); ex_old = e.tmp(f"t64xo_{ts}_{s}"); ex_scc = e.tmp(f"t64xs_{ts}_{s}")
            e.insn(f"{ex_m} = concat({ex_lo}, {ex_hi}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
            e.insn(f"{ex_old}, {ex_scc} = s_and_saveexec_b64 {ex_m}")
            e.insn(f"global_store_b64_saddr {st_ra}, {pk64}, {out_tptr[ts]}")
            e.insn(f"s_mov_b64_exec {ex_old}")
        e.insn(f"low.br ^t64_sy_{ts}({ss_acc}: reg<amdgpu.vgpr>)")

        e.label(f"^t64_sy_{ts}(%ssn_{ts}: reg<amdgpu.vgpr>)")
        e.insn("s_barrier")
        e.insn("low.schedule.phase")

        acc_w = f"%acc{ts}"
        for k_step in range(4):
            k_byte = k_step * 32
            x0 = e.tmp(f"t64xw0_{ts}_{k_step}"); x1 = e.tmp(f"t64xw1_{ts}_{k_step}")
            w0 = e.tmp(f"t64ww0_{ts}_{k_step}"); w1 = e.tmp(f"t64ww1_{ts}_{k_step}")
            e.insn(f"{x0} = ds_read_b128 {sx_rd_ad} {{offset = {k_byte}}}")
            e.insn(f"{x1} = ds_read_b128 {sx_rd_ad} {{offset = {k_byte + 16}}}")
            e.insn(f"{w0} = global_load_b128_saddr {hc_d_off}, {hc_s_ptr} {{offset = {k_byte}}}")
            e.insn(f"{w1} = global_load_b128_saddr {hc_d_off}, {hc_s_ptr} {{offset = {k_byte + 16}}}")
            xf = e.tmp(f"t64xf_{ts}_{k_step}"); wf = e.tmp(f"t64wf_{ts}_{k_step}")
            e.insn(f"{xf} = concat({x0}, {x1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            e.insn(f"{wf} = concat({w0}, {w1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            aci = e.tmp(f"t64aci_{ts}_{k_step}"); aco = e.tmp(f"t64aco_{ts}_{k_step}")
            e.insn(f"{aci} = copy {acc_w} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
            e.insn(f"{aco} = v_wmma_f32_16x16x16_bf16 {xf}, {wf}, {aci}")
            acc_w = aco
        e.insn("s_barrier")
        e.insn(f"low.br ^t64_ts_end_{ts}(%ssn_{ts}: reg<amdgpu.vgpr>, {acc_w}: reg<amdgpu.vgpr x8>)")

        e.label(f"^t64_ts_end_{ts}(%ss_o_{ts}: reg<amdgpu.vgpr>, %acc_o_{ts}: reg<amdgpu.vgpr x8>)")
        ss_nxts.append(f"%ss_o_{ts}")
        acc_nxts.append(f"%acc_o_{ts}")

    d_nxt = e.tmp("t64dnxt")
    e.insn(f"{d_nxt} = s_add_u32 %d_s, {s_64}")
    phi_nx = [f"{d_nxt}: reg<amdgpu.sgpr>"] +              [f"{ss_nxts[ts]}: reg<amdgpu.vgpr>" for ts in range(n_ts)] +              [f"{acc_nxts[ts]}: reg<amdgpu.vgpr x8>" for ts in range(n_ts)]
    e.insn(f"low.br ^t64_hdr({', '.join(phi_nx)})")

    e.label("^t64_done")
    ss_wr_off = e.tmp("t64sswo"); ss_wr_ad = e.tmp("t64sswa")
    e.insn(f"{ss_wr_off} = v_lshlrev_b32_src0_inline %tid, 2")
    e.insn(f"{ss_wr_ad} = v_add_u32 %lds_base, {ss_wr_off}")
    mx_wb_s = e.tmp("t64mxwbs"); mx_wb_v = e.tmp("t64mxwbv")
    lh_64 = e.tmp("t64lh64"); l16_4 = e.tmp("t64l164")
    mx_w0 = e.tmp("t64mxw0"); mx_w1 = e.tmp("t64mxw1"); mx_wad = e.tmp("t64mxwad")
    e.insn(f"{mx_wb_s} = s_mul_i32 {w_s}, {s_1024}")
    e.insn(f"{mx_wb_v} = v_mov_b32_copy {mx_wb_s}")
    e.insn(f"{lh_64} = v_lshlrev_b32_src0_inline {l_half}, 6")
    e.insn(f"{l16_4} = v_lshlrev_b32_src0_inline {lane16}, 2")
    e.insn(f"{mx_w0} = v_add_u32 {mx_wb_v}, {lh_64}")
    e.insn(f"{mx_w1} = v_add_u32 {mx_w0}, {l16_4}")
    e.insn(f"{mx_wad} = v_add_u32 %lds_base, {mx_w1}")
    mx_ng_s = e.tmp("t64mxngs"); mx_ng_v = e.tmp("t64mxngv")
    mx_r0 = e.tmp("t64mxr0"); mx_r1 = e.tmp("t64mxr1"); mx_rad = e.tmp("t64mxrad")
    e.insn(f"{mx_ng_s} = s_mul_i32 {n_grp_s}, {s_4096}")
    e.insn(f"{mx_ng_v} = v_mov_b32_copy {mx_ng_s}")
    e.insn(f"{mx_r0} = v_add_u32 {mx_ng_v}, {lh_64}")
    e.insn(f"{mx_r1} = v_add_u32 {mx_r0}, {l16_4}")
    e.insn(f"{mx_rad} = v_add_u32 %lds_base, {mx_r1}")

    s_all = e.s_mov(0xFFFFFFFF, "t64sall")
    s_ng1m = e.s_mov(0x00FF00FF, "t64sng1m")
    is_ng0 = e.tmp("t64isng0"); rmask_s = e.tmp("t64rmsks")
    e.insn(f"{is_ng0} = s_cmp_eq_i32 {n_grp_s}, {s_0}")
    e.insn(f"{rmask_s} = s_cselect_b32 {s_all}, {s_ng1m}, {is_ng0}")
    l16_32 = e.tmp("t64l1632")
    e.insn(f"{l16_32} = v_lshlrev_b32_src0_inline {lane16}, 5")
    s_lo16 = e.s_mov(0x0000FFFF, "t64slo16")
    s_hi16 = e.s_mov(0xFFFF0000, "t64shi16")
    s_zhi = e.s_mov(0, "t64szhi")
    pm_ng_s = e.tmp("t64pmngs")
    e.insn(f"{pm_ng_s} = s_mul_i32 {n_grp_s}, {s_512}")
    sk_x4_s = e.tmp("t64skx4")
    e.insn(f"{sk_x4_s} = s_lshl_b32 {sk_s}, {s_2}")

    is_w0 = e.tmp("t64isw0")
    e.insn(f"{is_w0} = s_cmp_eq_i32 {w_s}, {s_0}")
    is_sg0 = e.tmp("t64issg0")
    e.insn(f"{is_sg0} = s_cmp_eq_i32 {s_grp_s}, {s_0}")

    for ts in range(n_ts):
        if ts > 0:
            e.insn("s_barrier")
        ep_ok = e.tmp(f"t64epok_{ts}")
        e.insn(f"{ep_ok} = s_cmp_lt_i32 {t0_sub_s[ts]}, %T")
        e.insn(f"low.cond_br {ep_ok}, ^t64_ep_{ts}, ^t64_ep_end_{ts} : reg<amdgpu.scc>")
        e.label(f"^t64_ep_{ts}")
        e.insn(f"ds_write_b32 {ss_wr_ad}, %ss{ts} {{offset = {OFF_SS}}}")
        for e_i in range(8):
            ae = e.tmp(f"t64mxe_{ts}_{e_i}")
            e.insn(f"{ae} = slice %acc{ts}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"ds_write_b32 {mx_wad}, {ae} {{offset = {e_i * 128}}}")
        e.insn("s_barrier")

        e.insn(f"low.cond_br {is_w0}, ^t64_epss_{ts}, ^t64_epmc_{ts} : reg<amdgpu.scc>")
        e.label(f"^t64_epss_{ts}")
        ss_ln = e.tmp(f"t64ssln_{ts}"); ss_ro = e.tmp(f"t64ssro_{ts}"); ss_ra = e.tmp(f"t64ssra_{ts}")
        e.insn(f"{ss_ln} = v_and_b32_src0_inline {lane}, 15")
        e.insn(f"{ss_ro} = v_lshlrev_b32_src0_inline {ss_ln}, 6")
        e.insn(f"{ss_ra} = v_add_u32 %lds_base, {ss_ro}")
        ss_sum = c_zero_v
        for j in range(4):
            q = e.tmp(f"t64ssq_{ts}_{j}")
            e.insn(f"{q} = ds_read_b128 {ss_ra} {{offset = {OFF_SS + j * 16}}}")
            for k in range(4):
                fk = e.tmp(f"t64ssf_{ts}_{j}_{k}"); ns = e.tmp(f"t64sss_{ts}_{j}_{k}")
                e.insn(f"{fk} = slice {q}[{k}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                e.insn(f"{ns} = v_add_f32 {ss_sum}, {fk}")
                ss_sum = ns
        pssl = e.tmp(f"t64pssl_{ts}"); pssh = e.tmp(f"t64pssh_{ts}")
        e.insn(f"{pssl} = s_mul_i32 {t0_sub_s[ts]}, {s_32}")
        e.insn(f"{pssh} = s_mul_hi_u32 {t0_sub_s[ts]}, {s_32}")
        pssb0 = e.ptr_add_s_u64("%part_ss", pssl, pssh)
        pssp = e.ptr_add_s_u64(pssb0, sk_x4_s)
        rems = e.tmp(f"t64rems_{ts}"); remc = e.tmp(f"t64remc_{ts}")
        e.insn(f"{rems} = s_sub_u32 %T, {t0_sub_s[ts]}")
        e.insn(f"{remc} = s_min_i32 {rems}, {s_16}")
        msh = e.tmp(f"t64msh_{ts}"); mlo = e.tmp(f"t64mlo_{ts}")
        e.insn(f"{msh} = s_lshl_b32 {s_1}, {remc}")
        e.insn(f"{mlo} = s_sub_u32 {msh}, {s_1}")
        mp = e.tmp(f"t64mp_{ts}"); exs = e.tmp(f"t64exs_{ts}"); exsc = e.tmp(f"t64exsc_{ts}")
        e.insn(f"{mp} = concat({mlo}, {s_zhi}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
        e.insn(f"{exs}, {exsc} = s_and_saveexec_b64 {mp}")
        pssvo = e.tmp(f"t64pssvo_{ts}")
        e.insn(f"{pssvo} = v_lshlrev_b32_src0_inline {lane}, 5")
        e.insn(f"global_store_b32_saddr {pssvo}, {ss_sum}, {pssp}")
        e.insn(f"s_mov_b64_exec {exs}")
        e.insn(f"low.br ^t64_epmc_{ts}")

        e.label(f"^t64_epmc_{ts}")
        e.insn(f"low.cond_br {is_sg0}, ^t64_epm_{ts}, ^t64_ep_end_{ts} : reg<amdgpu.scc>")
        e.label(f"^t64_epm_{ts}")
        pml = e.tmp(f"t64pml_{ts}"); pmh = e.tmp(f"t64pmh_{ts}")
        e.insn(f"{pml} = s_mul_i32 {t0_sub_s[ts]}, {s_768}")
        e.insn(f"{pmh} = s_mul_hi_u32 {t0_sub_s[ts]}, {s_768}")
        pmb0 = e.ptr_add_s_u64("%part_mix", pml, pmh)
        pmp = e.ptr_add_s_u64(pmb0, sk_x4_s)
        pmpng = e.ptr_add_s_u64(pmp, pm_ng_s)
        for e_i in range(8):
            m0s = e.s_mov(e_i * 2, f"t64m0_{ts}_{e_i}"); m1s = e.s_mov(e_i * 2 + 1, f"t64m1_{ts}_{e_i}")
            gt0s = e.tmp(f"t64gt0_{ts}_{e_i}"); gt1s = e.tmp(f"t64gt1_{ts}_{e_i}")
            ok0 = e.tmp(f"t64ok0_{ts}_{e_i}"); ok1 = e.tmp(f"t64ok1_{ts}_{e_i}")
            e.insn(f"{gt0s} = s_add_u32 {t0_sub_s[ts]}, {m0s}")
            e.insn(f"{gt1s} = s_add_u32 {t0_sub_s[ts]}, {m1s}")
            e.insn(f"{ok0} = s_cmp_lt_i32 {gt0s}, %T")
            e.insn(f"{ok1} = s_cmp_lt_i32 {gt1s}, %T")
            m0b = e.tmp(f"t64m0b_{ts}_{e_i}"); m1b = e.tmp(f"t64m1b_{ts}_{e_i}")
            e.insn(f"{m0b} = s_cselect_b32 {s_lo16}, {s_0}, {ok0}")
            e.insn(f"{m1b} = s_cselect_b32 {s_hi16}, {s_0}, {ok1}")
            tms = e.tmp(f"t64tms_{ts}_{e_i}"); fms = e.tmp(f"t64fms_{ts}_{e_i}"); aok = e.tmp(f"t64aok_{ts}_{e_i}")
            e.insn(f"{tms} = s_or_b32 {m0b}, {m1b}")
            e.insn(f"{fms} = s_and_b32 {tms}, {rmask_s}")
            e.insn(f"{aok} = s_cmp_lg_i32 {fms}, {s_0}")
            e.insn(f"low.cond_br {aok}, ^t64_emg_{ts}_{e_i}, ^t64_emn_{ts}_{e_i} : reg<amdgpu.scc>")
            e.label(f"^t64_emg_{ts}_{e_i}")
            v0 = e.tmp(f"t64mv0_{ts}_{e_i}"); v1 = e.tmp(f"t64mv1_{ts}_{e_i}")
            v2 = e.tmp(f"t64mv2_{ts}_{e_i}"); v3 = e.tmp(f"t64mv3_{ts}_{e_i}")
            e.insn(f"{v0} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 0}}}")
            e.insn(f"{v1} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 1024}}}")
            e.insn(f"{v2} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 2048}}}")
            e.insn(f"{v3} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 3072}}}")
            a01 = e.tmp(f"t64a01_{ts}_{e_i}"); a23 = e.tmp(f"t64a23_{ts}_{e_i}"); asu = e.tmp(f"t64asu_{ts}_{e_i}")
            e.insn(f"{a01} = v_add_f32 {v0}, {v1}")
            e.insn(f"{a23} = v_add_f32 {v2}, {v3}")
            e.insn(f"{asu} = v_add_f32 {a01}, {a23}")
            lh768 = e.tmp(f"t64lh7_{ts}_{e_i}")
            e.insn(f"{lh768} = v_mul_lo_u32 {l_half}, {e.v_mov(768, f't64c768_{ts}_{e_i}')}")
            pmo0 = e.tmp(f"t64pmo0_{ts}_{e_i}"); pmo = e.tmp(f"t64pmo_{ts}_{e_i}")
            e.insn(f"{pmo0} = v_add_u32 {lh768}, {l16_32}")
            e.insn(f"{pmo} = v_add_u32 {pmo0}, {e.v_mov(e_i * 2 * 768, f't64ce_{ts}_{e_i}')}")
            fp = e.tmp(f"t64fp_{ts}_{e_i}"); exm = e.tmp(f"t64exm_{ts}_{e_i}"); exmc = e.tmp(f"t64exmc_{ts}_{e_i}")
            e.insn(f"{fp} = concat({fms}, {s_zhi}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
            e.insn(f"{exm}, {exmc} = s_and_saveexec_b64 {fp}")
            e.insn(f"global_store_b32_saddr {pmo}, {asu}, {pmpng}")
            e.insn(f"s_mov_b64_exec {exm}")
            e.insn(f"low.br ^t64_emn_{ts}_{e_i}")
            e.label(f"^t64_emn_{ts}_{e_i}")
        e.insn(f"low.br ^t64_ep_end_{ts}")
        e.label(f"^t64_ep_end_{ts}")

    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w256, %one, %one) : index")
    if fuse_comb6:
        e.emit("} launch(%out_h: buffer, %part_mix: buffer, %part_ss: buffer, %sub: buffer, %res: buffer, %cur_post: buffer, %cur_comb: buffer, %hc_fn: buffer, %slot_out: buffer, %topk_wts: buffer, %T: i32, %D: i32, %route_scale_bits: i32) {")
    else:
        e.emit("} launch(%out_h: buffer, %part_mix: buffer, %part_ss: buffer, %sub: buffer, %res: buffer, %cur_post: buffer, %cur_comb: buffer, %hc_fn: buffer, %T: i32, %D: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    if fuse_comb6:
        e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_h, %part_mix, %part_ss, %sub, %res, %cur_post, %cur_comb, %hc_fn, %slot_out, %topk_wts, %T, %D, %route_scale_bits)")
        e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32)")
    else:
        e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_h, %part_mix, %part_ss, %sub, %res, %cur_post, %cur_comb, %hc_fn, %T, %D)")
        e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_mhc_post_mixes_sk1(e: Emitter, sub_is_f32: bool):
    name = "dsv41_mhc_post_mixes_sk1_loom_f32" if sub_is_f32 else "dsv41_mhc_post_mixes_sk1_loom_bf16"
    wname = f"w_{name}"

    # LDS layout (11,520 B total = 11.25 KiB <= 16 KiB):
    #   offset     0.. 9215: s_x[4][16][72] BF16 (row stride = 144 B = 36 dw, 16B aligned, conflict-free!)
    #                        [aliased in epilogue with s_mix[2][4][16][16] F32 = 8,192 B at offset 0!]
    #   offset  9216.. 9471: s_post[16][4] F32   (256 B)
    #   offset  9472..10495: s_comb[16][16] F32  (1,024 B)
    #   offset 10496..11519: s_ss[16][16] F32    (1,024 B)
    LDS_BYTES = 11520
    OFF_POST = 9216
    OFF_COMB = 9472
    OFF_SS = 10496
    SX_STREAM_BYTES = 16 * 144  # 2304
    SX_ROW_BYTES = 144          # 72 BF16 = 36 dwords

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %out_h: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_mix: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_ss: reg<amdgpu.sgpr x2>,")
    e.emit("    %sub: reg<amdgpu.sgpr x2>,")
    e.emit("    %res: reg<amdgpu.sgpr x2>,")
    e.emit("    %cur_post: reg<amdgpu.sgpr x2>,")
    e.emit("    %cur_comb: reg<amdgpu.sgpr x2>,")
    e.emit("    %hc_fn: reg<amdgpu.sgpr x2>,")
    e.emit("    %T: reg<amdgpu.sgpr>,")
    e.emit("    %D: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    s_0 = e.s_mov(0, "s0")
    s_1 = e.s_mov(1, "s1")
    s_2 = e.s_mov(2, "s2")
    s_3 = e.s_mov(3, "s3")
    s_4 = e.s_mov(4, "s4")
    s_16 = e.s_mov(16, "s16")
    s_64 = e.s_mov(64, "s64")

    w_v = e.tmp("wv"); w_s = e.tmp("ws")
    lane = e.tmp("ln"); lane16 = e.tmp("l16"); l_half = e.tmp("lh")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")
    e.insn(f"{lane16} = v_and_b32_src0_inline %tid, 15")
    e.insn(f"{l_half} = v_lshrrev_b32_src0_inline {lane}, 4")

    n_grp_s = e.tmp("ng"); s_grp_s = e.tmp("sg")
    e.insn(f"{n_grp_s} = s_lshr_b32 {w_s}, {s_2}")
    e.insn(f"{s_grp_s} = s_and_b32 {w_s}, {s_3}")

    t0_s = e.tmp("t0")
    e.insn(f"{t0_s} = s_lshl_b32 %bx, {s_4}")
    sk_s = "%by"

    tr = e.tmp("tr"); tc = e.tmp("tc")
    e.insn(f"{tr} = v_lshrrev_b32_src0_inline %tid, 4")
    e.insn(f"{tc} = v_and_b32_src0_inline %tid, 15")

    c_zero_v = e.v_mov(0, "czv")
    T_v = e.v_mov_copy("%T", "Tv")
    t0_v = e.v_mov_copy(t0_s, "t0v")

    # Load s_post[16][4] (waves 0, 1: tid < 64)
    w_lt2 = e.tmp("wlt2")
    e.insn(f"{w_lt2} = s_cmp_lt_i32 {w_s}, {s_2}")
    e.insn(f"low.cond_br {w_lt2}, ^ld_post, ^ld_comb : reg<amdgpu.scc>")
    e.label("^ld_post")
    p_ti = e.tmp("pti"); p_gt = e.tmp("pgt"); p_ok = e.tmp("pok")
    p_safe_t = e.tmp("pst"); p_c = e.tmp("pc"); p_sh = e.tmp("psh")
    p_idx = e.tmp("pidx"); p_off = e.tmp("poff")
    p_val_g = e.tmp("pvg"); p_val = e.tmp("pv")
    e.insn(f"{p_ti} = v_lshrrev_b32_src0_inline %tid, 2")
    e.insn(f"{p_gt} = v_add_u32 {t0_v}, {p_ti}")
    e.insn(f"{p_ok} = v_cmp_lt_u32 {p_gt}, {T_v}")
    e.insn(f"{p_safe_t} = v_cndmask_b32 {c_zero_v}, {p_gt}, {p_ok}")
    e.insn(f"{p_c} = v_and_b32_src0_inline %tid, 3")
    e.insn(f"{p_sh} = v_lshlrev_b32_src0_inline {p_safe_t}, 2")
    e.insn(f"{p_idx} = v_add_u32 {p_sh}, {p_c}")
    e.insn(f"{p_off} = v_lshlrev_b32_src0_inline {p_idx}, 2")
    e.insn(f"{p_val_g} = global_load_b32_saddr {p_off}, %cur_post")
    e.insn(f"{p_val} = v_cndmask_b32 {c_zero_v}, {p_val_g}, {p_ok}")
    p_lds_off = e.tmp("plds"); p_lds_ad = e.tmp("pldsa")
    e.insn(f"{p_lds_off} = v_lshlrev_b32_src0_inline %tid, 2")
    e.insn(f"{p_lds_ad} = v_add_u32 %lds_base, {p_lds_off}")
    e.insn(f"ds_write_b32 {p_lds_ad}, {p_val} {{offset = {OFF_POST}}}")
    e.insn("low.br ^ld_comb")

    # Load s_comb[16][16] (all 256 threads)
    e.label("^ld_comb")
    gt_me = e.tmp("gtme"); t_valid = e.tmp("tvld"); t_safe = e.tmp("tsf")
    e.insn(f"{gt_me} = v_add_u32 {t0_v}, {tr}")
    e.insn(f"{t_valid} = v_cmp_lt_u32 {gt_me}, {T_v}")
    e.insn(f"{t_safe} = v_cndmask_b32 {c_zero_v}, {gt_me}, {t_valid}")
    c_sh = e.tmp("csh"); c_idx = e.tmp("cidx"); c_off = e.tmp("coff")
    c_val_g = e.tmp("cvg"); c_val = e.tmp("cv")
    e.insn(f"{c_sh} = v_lshlrev_b32_src0_inline {t_safe}, 4")
    e.insn(f"{c_idx} = v_add_u32 {c_sh}, {tc}")
    e.insn(f"{c_off} = v_lshlrev_b32_src0_inline {c_idx}, 2")
    e.insn(f"{c_val_g} = global_load_b32_saddr {c_off}, %cur_comb")
    e.insn(f"{c_val} = v_cndmask_b32 {c_zero_v}, {c_val_g}, {t_valid}")
    cm_lds_off = e.tmp("cmlo"); cm_lds_ad = e.tmp("cmla")
    e.insn(f"{cm_lds_off} = v_lshlrev_b32_src0_inline %tid, 2")
    e.insn(f"{cm_lds_ad} = v_add_u32 %lds_base, {cm_lds_off}")
    e.insn(f"ds_write_b32 {cm_lds_ad}, {c_val} {{offset = {OFF_COMB}}}")
    e.insn("s_barrier")

    # Single split: sk=0, d0=0, d1=%D
    d0_s = s_0
    d1_s = "%D" 

    D_b_s = e.tmp("Db"); total_k_b_s = e.tmp("tkb")
    e.insn(f"{D_b_s} = s_lshl_b32 %D, {s_1}")
    e.insn(f"{total_k_b_s} = s_lshl_b32 %D, {s_3}")

    tk_t0_l = e.tmp("tktl"); tk_t0_h = e.tmp("tkth")
    e.insn(f"{tk_t0_l} = s_mul_i32 {t0_s}, {total_k_b_s}")
    e.insn(f"{tk_t0_h} = s_mul_hi_u32 {t0_s}, {total_k_b_s}")
    res_tile_ptr = e.ptr_add_s_u64("%res", tk_t0_l, tk_t0_h)
    out_tile_ptr = e.ptr_add_s_u64("%out_h", tk_t0_l, tk_t0_h)

    sub_elem_shift = s_2 if sub_is_f32 else s_1
    sub_row_b_s = e.tmp("subrb")
    e.insn(f"{sub_row_b_s} = s_lshl_b32 %D, {sub_elem_shift}")
    sb_t0_l = e.tmp("sbtl"); sb_t0_h = e.tmp("sbth")
    e.insn(f"{sb_t0_l} = s_mul_i32 {t0_s}, {sub_row_b_s}")
    e.insn(f"{sb_t0_h} = s_mul_hi_u32 {t0_s}, {sub_row_b_s}")
    sub_tile_ptr = e.ptr_add_s_u64("%sub", sb_t0_l, sb_t0_h)

    tk_b_v = e.v_mov_copy(total_k_b_s, "tkbv")
    sub_rb_v = e.v_mov_copy(sub_row_b_s, "srbv")
    D_b_v = e.v_mov_copy(D_b_s, "Dbv")
    tr_safe = e.tmp("trs")
    e.insn(f"{tr_safe} = v_cndmask_b32 {c_zero_v}, {tr}, {t_valid}")
    res_row_off = e.tmp("rro"); sub_row_off = e.tmp("sro")
    tc_x8 = e.tmp("tcx8")
    e.insn(f"{res_row_off} = v_mul_lo_u32 {tr_safe}, {tk_b_v}")
    e.insn(f"{sub_row_off} = v_mul_lo_u32 {tr_safe}, {sub_rb_v}")
    e.insn(f"{tc_x8} = v_lshlrev_b32_src0_inline {tc}, 3")
    if sub_is_f32:
        tc_sub_off = e.tmp("tcso")
        e.insn(f"{tc_sub_off} = v_lshlrev_b32_src0_inline {tc}, 4")
    else:
        tc_sub_off = tc_x8
    res_base_v = e.tmp("rbv"); sub_base_v = e.tmp("sbv")
    e.insn(f"{res_base_v} = v_add_u32 {res_row_off}, {tc_x8}")
    e.insn(f"{sub_base_v} = v_add_u32 {sub_row_off}, {tc_sub_off}")

    # hc_fn base pointer for (n_grp, s_grp, lane16)
    sg_db_s = e.tmp("sgdb")
    e.insn(f"{sg_db_s} = s_mul_i32 {s_grp_s}, {D_b_s}")
    hc_s_ptr = e.ptr_add_s_u64("%hc_fn", sg_db_s)
    ng16_s = e.tmp("ng16")
    e.insn(f"{ng16_s} = s_lshl_b32 {n_grp_s}, {s_4}")
    ng16_v = e.v_mov_copy(ng16_s, "ng16v")
    r_raw = e.tmp("rraw"); c_24_v = e.v_mov(24, "c24v")
    r_valid = e.tmp("rvld"); r_safe = e.tmp("rsf")
    e.insn(f"{r_raw} = v_add_u32 {ng16_v}, {lane16}")
    e.insn(f"{r_valid} = v_cmp_lt_u32 {r_raw}, {c_24_v}")
    e.insn(f"{r_safe} = v_cndmask_b32 {c_zero_v}, {r_raw}, {r_valid}")
    hc_lane_off = e.tmp("hclo")
    e.insn(f"{hc_lane_off} = v_mul_lo_u32 {r_safe}, {tk_b_v}")

    # s_x write & read addresses
    c_144_v = e.v_mov(SX_ROW_BYTES, "c144")
    tr_144 = e.tmp("tr144"); sx_wr_off = e.tmp("sxwo"); sx_wr_ad = e.tmp("sxwa")
    e.insn(f"{tr_144} = v_mul_lo_u32 {tr}, {c_144_v}")
    e.insn(f"{sx_wr_off} = v_add_u32 {tr_144}, {tc_x8}")
    e.insn(f"{sx_wr_ad} = v_add_u32 %lds_base, {sx_wr_off}")

    s_2304 = e.s_mov(SX_STREAM_BYTES, "s2304")
    sx_sg_s = e.tmp("sxsg")
    e.insn(f"{sx_sg_s} = s_mul_i32 {s_grp_s}, {s_2304}")
    sx_sg_v = e.v_mov_copy(sx_sg_s, "sxsgv")
    l16_144 = e.tmp("l16_144"); sx_rd_t = e.tmp("sxrt"); sx_rd_ad = e.tmp("sxra")
    e.insn(f"{l16_144} = v_mul_lo_u32 {lane16}, {c_144_v}")
    e.insn(f"{sx_rd_t} = v_add_u32 {sx_sg_v}, {l16_144}")
    e.insn(f"{sx_rd_ad} = v_add_u32 %lds_base, {sx_rd_t}")

    tr_x16 = e.tmp("trx16"); tr_x64 = e.tmp("trx64")
    post_rd_ad = e.tmp("prda"); comb_rd_ad = e.tmp("crda")
    e.insn(f"{tr_x16} = v_lshlrev_b32_src0_inline {tr}, 4")
    e.insn(f"{tr_x64} = v_lshlrev_b32_src0_inline {tr}, 6")
    e.insn(f"{post_rd_ad} = v_add_u32 %lds_base, {tr_x16}")
    e.insn(f"{comb_rd_ad} = v_add_u32 %lds_base, {tr_x64}")

    c_7fff = e.v_mov(0x7FFF, "c7fff")
    c_ffff0000 = e.v_mov(0xFFFF0000, "cf0000")
    sel_7632 = e.v_mov(0x07060302, "s7632")

    acc_init = e.zero_acc8("ai")
    ss_init = e.v_mov(0, "ssi")

    # Loop: for (d = d0; d < d1; d += 64)
    e.insn(f"low.br ^mhcl_hdr({d0_s}: reg<amdgpu.sgpr>, {ss_init}: reg<amdgpu.vgpr>, {acc_init}: reg<amdgpu.vgpr x8>)")
    e.label("^mhcl_hdr(%d_s: reg<amdgpu.sgpr>, %ss_cur: reg<amdgpu.vgpr>, %acc_cur: reg<amdgpu.vgpr x8>)")
    d_ok = e.tmp("dok")
    e.insn(f"{d_ok} = s_cmp_lt_i32 %d_s, {d1_s}")
    e.insn(f"low.cond_br {d_ok}, ^mhcl_body, ^mhcl_done : reg<amdgpu.scc>")

    e.label("^mhcl_body")
    d_b_s = e.tmp("dbs")
    e.insn(f"{d_b_s} = s_lshl_b32 %d_s, {s_1}")
    d_b_v = e.v_mov_copy(d_b_s, "dbv")

    w_x2_s = e.tmp("wx2"); w_t0_s = e.tmp("wt0"); wt0_ok = e.tmp("wt0ok")
    e.insn(f"{w_x2_s} = s_lshl_b32 {w_s}, {s_1}")
    e.insn(f"{w_t0_s} = s_add_u32 {t0_s}, {w_x2_s}")
    e.insn(f"{wt0_ok} = s_cmp_lt_i32 {w_t0_s}, %T")
    e.insn(f"low.cond_br {wt0_ok}, ^mhcl_post, ^mhcl_zsx : reg<amdgpu.scc>")

    e.label("^mhcl_zsx")
    z64 = e.tmp("z64")
    e.insn(f"{z64} = concat({c_zero_v}, {c_zero_v}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
    for s in range(4):
        e.insn(f"ds_write_b64 {sx_wr_ad}, {z64} {{offset = {s * SX_STREAM_BYTES}}}")
    e.insn("low.br ^mhcl_sync(%ss_cur: reg<amdgpu.vgpr>)")

    e.label("^mhcl_post")
    if sub_is_f32:
        d_sub_b_s = e.tmp("dsbs")
        e.insn(f"{d_sub_b_s} = s_lshl_b32 %d_s, {s_2}")
        d_sub_b_v = e.v_mov_copy(d_sub_b_s, "dsbv")
        sub_ad = e.tmp("subad"); sub_ld = e.tmp("subld")
        e.insn(f"{sub_ad} = v_add_u32 {sub_base_v}, {d_sub_b_v}")
        e.insn(f"{sub_ld} = global_load_b128_saddr {sub_ad}, {sub_tile_ptr} {{slc = 1, dlc = 1}}")
        sv = []
        for j in range(4):
            sj = e.tmp(f"sv{j}")
            e.insn(f"{sj} = slice {sub_ld}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            sv.append(sj)
    else:
        sub_ad = e.tmp("subad"); sub_ld = e.tmp("subld")
        e.insn(f"{sub_ad} = v_add_u32 {sub_base_v}, {d_b_v}")
        e.insn(f"{sub_ld} = global_load_b64_saddr {sub_ad}, {sub_tile_ptr} {{slc = 1, dlc = 1}}")
        s_lo = e.tmp("slo"); s_hi = e.tmp("shi")
        e.insn(f"{s_lo} = slice {sub_ld}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{s_hi} = slice {sub_ld}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        sv = [
            e.bf16_to_f32_lo(s_lo, "sv0"),
            e.bf16_to_f32_hi(s_lo, c_ffff0000, "sv1"),
            e.bf16_to_f32_lo(s_hi, "sv2"),
            e.bf16_to_f32_hi(s_hi, c_ffff0000, "sv3"),
        ]

    # Load ALL 4 streams of res BEFORE ANY store to out_h (100% safe for in-place out_h == res!)
    ra = []
    rb = []
    cur_ra = e.tmp("r0ad")
    e.insn(f"{cur_ra} = v_add_u32 {res_base_v}, {d_b_v}")
    for s in range(4):
        ra.append(cur_ra)
        rb_s = e.tmp(f"rb{s}")
        e.insn(f"{rb_s} = global_load_b64_saddr {cur_ra}, {res_tile_ptr} {{slc = 1, dlc = 1}}")
        rb.append(rb_s)
        if s < 3:
            nxt_ra = e.tmp(f"r{s+1}ad")
            e.insn(f"{nxt_ra} = v_add_u32 {cur_ra}, {D_b_v}")
            cur_ra = nxt_ra

    pv = e.tmp("pv4")
    e.insn(f"{pv} = ds_read_b128 {post_rd_ad} {{offset = {OFF_POST}}}")
    cv_rows = []
    for i in range(4):
        cr = e.tmp(f"cr{i}")
        e.insn(f"{cr} = ds_read_b128 {comb_rd_ad} {{offset = {OFF_COMB + i * 16}}}")
        cv_rows.append(cr)

    r_lo = []; r_hi = []
    for s in range(4):
        lo_s = e.tmp(f"r{s}l"); hi_s = e.tmp(f"r{s}h")
        e.insn(f"{lo_s} = slice {rb[s]}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{hi_s} = slice {rb[s]}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        r_lo.append(lo_s); r_hi.append(hi_s)

    wt0_ok = e.tmp("wt0ok")
    e.insn(f"{wt0_ok} = s_cmp_lt_i32 {w_t0_s}, %T")
    w_t1_s = e.tmp("wt1"); wt1_ok = e.tmp("wt1ok")
    e.insn(f"{w_t1_s} = s_add_u32 {w_t0_s}, {s_1}")
    e.insn(f"{wt1_ok} = s_cmp_lt_i32 {w_t1_s}, %T")

    ss_acc = "%ss_cur"
    out_pks = []
    for s in range(4):
        ps = e.tmp(f"p{s}")
        e.insn(f"{ps} = slice {pv}[{s}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        cs = []
        for i in range(4):
            ci = e.tmp(f"c{i}_{s}")
            e.insn(f"{ci} = slice {cv_rows[i]}[{s}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            cs.append(ci)
        hs = []
        for e_i in range(4):
            src_r = r_lo if e_i < 2 else r_hi
            is_hi = (e_i & 1) == 1
            t = e.tmp(f"hm{s}_{e_i}_p")
            e.insn(f"{t} = v_mul_f32 {ps}, {sv[e_i]}")
            for i in range(4):
                ri = (
                    e.bf16_to_f32_hi(src_r[i], c_ffff0000, f"rf{s}_{e_i}_{i}")
                    if is_hi
                    else e.bf16_to_f32_lo(src_r[i], f"rf{s}_{e_i}_{i}")
                )
                nt = e.tmp(f"hm{s}_{e_i}_{i}")
                e.insn(f"{nt} = v_fma_f32 {cs[i]}, {ri}, {t}")
                t = nt
            hs.append(t)
        pk_lo = e.pack_bf16x2_rne(hs[0], hs[1], c_7fff, sel_7632)
        pk_hi = e.pack_bf16x2_rne(hs[2], hs[3], c_7fff, sel_7632)
        pk_lo_m = e.tmp(f"pklm{s}"); pk_hi_m = e.tmp(f"pkhm{s}")
        e.insn(f"{pk_lo_m} = v_cndmask_b32 {c_zero_v}, {pk_lo}, {t_valid}")
        e.insn(f"{pk_hi_m} = v_cndmask_b32 {c_zero_v}, {pk_hi}, {t_valid}")
        pk64 = e.tmp(f"opk{s}")
        e.insn(f"{pk64} = concat({pk_lo_m}, {pk_hi_m}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"ds_write_b64 {sx_wr_ad}, {pk64} {{offset = {s * SX_STREAM_BYTES}}}")
        ss_1 = e.tmp(f"ss1_{s}"); ss_2 = e.tmp(f"ss2_{s}")
        e.insn(f"{ss_1} = v_dot2_f32_bf16 {pk_lo_m}, {pk_lo_m}, {ss_acc}")
        e.insn(f"{ss_2} = v_dot2_f32_bf16 {pk_hi_m}, {pk_hi_m}, {ss_1}")
        ss_acc = ss_2
        out_pks.append(pk64)

    e.insn(f"low.cond_br {wt1_ok}, ^mhcl_st_all, ^mhcl_chk_half : reg<amdgpu.scc>")
    e.label("^mhcl_chk_half")
    e.insn(f"low.cond_br {wt0_ok}, ^mhcl_st_half, ^mhcl_st_skip : reg<amdgpu.scc>")
    e.label("^mhcl_st_skip")
    e.insn(f"low.br ^mhcl_sync({ss_acc}: reg<amdgpu.vgpr>)")

    e.label("^mhcl_st_all")
    for s in range(4):
        e.insn(f"global_store_b64_saddr {ra[s]}, {out_pks[s]}, {out_tile_ptr} {{slc = 1, dlc = 1}}")
    e.insn(f"low.br ^mhcl_sync({ss_acc}: reg<amdgpu.vgpr>)")

    e.label("^mhcl_st_half")
    ex_lo = e.s_mov(0xFFFF, "exlo"); ex_hi = e.s_mov(0, "exhi")
    ex_m = e.tmp("exm"); ex_old = e.tmp("exold"); ex_scc = e.tmp("exscc")
    e.insn(f"{ex_m} = concat({ex_lo}, {ex_hi}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    e.insn(f"{ex_old}, {ex_scc} = s_and_saveexec_b64 {ex_m}")
    for s in range(4):
        e.insn(f"global_store_b64_saddr {ra[s]}, {out_pks[s]}, {out_tile_ptr} {{slc = 1, dlc = 1}}")
    e.insn(f"s_mov_b64_exec {ex_old}")
    e.insn(f"low.br ^mhcl_sync({ss_acc}: reg<amdgpu.vgpr>)")

    e.label("^mhcl_sync(%ss_nxt: reg<amdgpu.vgpr>)")
    e.insn("s_barrier")

    # WMMA phase: 4x v_wmma_f32_16x16x16_bf16 over the 64-col chunk
    hc_d_off = e.tmp("hcdo")
    e.insn(f"{hc_d_off} = v_add_u32 {hc_lane_off}, {d_b_v}")
    acc_w = "%acc_cur"
    for k_step in range(4):
        k_byte = k_step * 32
        x0 = e.tmp(f"xw0_{k_step}"); x1 = e.tmp(f"xw1_{k_step}")
        w0 = e.tmp(f"ww0_{k_step}"); w1 = e.tmp(f"ww1_{k_step}")
        e.insn(f"{x0} = ds_read_b128 {sx_rd_ad} {{offset = {k_byte}}}")
        e.insn(f"{x1} = ds_read_b128 {sx_rd_ad} {{offset = {k_byte + 16}}}")
        e.insn(f"{w0} = global_load_b128_saddr {hc_d_off}, {hc_s_ptr} {{offset = {k_byte}}}")
        e.insn(f"{w1} = global_load_b128_saddr {hc_d_off}, {hc_s_ptr} {{offset = {k_byte + 16}}}")
        xf = e.tmp(f"xf_{k_step}"); wf = e.tmp(f"wf_{k_step}")
        e.insn(f"{xf} = concat({x0}, {x1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        e.insn(f"{wf} = concat({w0}, {w1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        ac_in = e.tmp(f"aci_{k_step}"); ac_out = e.tmp(f"aco_{k_step}")
        e.insn(f"{ac_in} = copy {acc_w} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
        e.insn(f"{ac_out} = v_wmma_f32_16x16x16_bf16 {xf}, {wf}, {ac_in}")
        acc_w = ac_out

    e.insn("s_barrier")
    d_nxt = e.tmp("dnxt")
    e.insn(f"{d_nxt} = s_add_u32 %d_s, {s_64}")
    e.insn(f"low.br ^mhcl_hdr({d_nxt}: reg<amdgpu.sgpr>, %ss_nxt: reg<amdgpu.vgpr>, {acc_w}: reg<amdgpu.vgpr x8>)")

    # Epilogue
    e.label("^mhcl_done")
    ss_wr_off = e.tmp("sswo"); ss_wr_ad = e.tmp("sswa")
    e.insn(f"{ss_wr_off} = v_lshlrev_b32_src0_inline %tid, 2")
    e.insn(f"{ss_wr_ad} = v_add_u32 %lds_base, {ss_wr_off}")
    e.insn(f"ds_write_b32 {ss_wr_ad}, %ss_cur {{offset = {OFF_SS}}}")

    s_1024 = e.s_mov(1024, "s1024")
    mx_wb_s = e.tmp("mxwbs")
    e.insn(f"{mx_wb_s} = s_mul_i32 {w_s}, {s_1024}")
    mx_wb_v = e.v_mov_copy(mx_wb_s, "mxwbv")
    lh_64 = e.tmp("lh64"); l16_4 = e.tmp("l164")
    mx_w0 = e.tmp("mxw0"); mx_w1 = e.tmp("mxw1"); mx_wad = e.tmp("mxwad")
    e.insn(f"{lh_64} = v_lshlrev_b32_src0_inline {l_half}, 6")
    e.insn(f"{l16_4} = v_lshlrev_b32_src0_inline {lane16}, 2")
    e.insn(f"{mx_w0} = v_add_u32 {mx_wb_v}, {lh_64}")
    e.insn(f"{mx_w1} = v_add_u32 {mx_w0}, {l16_4}")
    e.insn(f"{mx_wad} = v_add_u32 %lds_base, {mx_w1}")
    for e_i in range(8):
        ae = e.tmp(f"mxe{e_i}")
        e.insn(f"{ae} = slice %acc_cur[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
        e.insn(f"ds_write_b32 {mx_wad}, {ae} {{offset = {e_i * 128}}}")
    e.insn("s_barrier")

    is_w0 = e.tmp("isw0")
    e.insn(f"{is_w0} = s_cmp_eq_i32 {w_s}, {s_0}")
    e.insn(f"low.cond_br {is_w0}, ^ep_ss, ^ep_mix_chk : reg<amdgpu.scc>")

    e.label("^ep_ss")
    ss_ln = e.tmp("ssln")
    ss_rd_off = e.tmp("ssro"); ss_rd_ad = e.tmp("ssra")
    e.insn(f"{ss_ln} = v_and_b32_src0_inline {lane}, 15")
    e.insn(f"{ss_rd_off} = v_lshlrev_b32_src0_inline {ss_ln}, 6")
    e.insn(f"{ss_rd_ad} = v_add_u32 %lds_base, {ss_rd_off}")
    ss_sum = c_zero_v
    for j in range(4):
        q = e.tmp(f"ssq{j}")
        e.insn(f"{q} = ds_read_b128 {ss_rd_ad} {{offset = {OFF_SS + j * 16}}}")
        for k in range(4):
            fk = e.tmp(f"ssf{j}_{k}"); ns = e.tmp(f"sss{j}_{k}")
            e.insn(f"{fk} = slice {q}[{k}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            e.insn(f"{ns} = v_add_f32 {ss_sum}, {fk}")
            ss_sum = ns
    pss_t0_l = e.tmp("psstl"); pss_t0_h = e.tmp("pssth")
    s_32 = e.s_mov(32, "s32")
    e.insn(f"{pss_t0_l} = s_mul_i32 {t0_s}, {s_32}")
    e.insn(f"{pss_t0_h} = s_mul_hi_u32 {t0_s}, {s_32}")
    pss_ptr = e.ptr_add_s_u64("%part_ss", pss_t0_l, pss_t0_h)
    rem_s = e.tmp("rems"); rem_c = e.tmp("remc")
    e.insn(f"{rem_s} = s_sub_u32 %T, {t0_s}")
    e.insn(f"{rem_c} = s_min_i32 {rem_s}, {s_16}")
    m_sh = e.tmp("msh"); m_lo = e.tmp("mlo"); m_hi = e.s_mov(0, "mhi")
    e.insn(f"{m_sh} = s_lshl_b32 {s_1}, {rem_c}")
    e.insn(f"{m_lo} = s_sub_u32 {m_sh}, {s_1}")
    m_pair = e.tmp("mpair"); ex_ss = e.tmp("exss"); ex_ss_c = e.tmp("exssc")
    e.insn(f"{m_pair} = concat({m_lo}, {m_hi}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    e.insn(f"{ex_ss}, {ex_ss_c} = s_and_saveexec_b64 {m_pair}")
    pss_voff = e.tmp("pssvo"); pss_p0 = e.tmp("pssp0"); z4_ss = e.tmp("z4ss")
    e.insn(f"{pss_voff} = v_lshlrev_b32_src0_inline {lane}, 5")
    e.insn(f"{pss_p0} = concat({ss_sum}, {c_zero_v}, {c_zero_v}, {c_zero_v}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    e.insn(f"{z4_ss} = concat({c_zero_v}, {c_zero_v}, {c_zero_v}, {c_zero_v}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    e.insn(f"global_store_b128_saddr {pss_voff}, {pss_p0}, {pss_ptr}")
    e.insn(f"global_store_b128_saddr {pss_voff}, {z4_ss}, {pss_ptr} {{offset = 16}}")
    e.insn(f"s_mov_b64_exec {ex_ss}")
    e.insn("low.br ^ep_mix_chk")

    e.label("^ep_mix_chk")
    is_sg0 = e.tmp("issg0")
    e.insn(f"{is_sg0} = s_cmp_eq_i32 {s_grp_s}, {s_0}")
    e.insn(f"low.cond_br {is_sg0}, ^ep_mix, ^ep_exit : reg<amdgpu.scc>")

    e.label("^ep_mix")
    s_4096 = e.s_mov(4096, "s4096")
    mx_ng_s = e.tmp("mxngs")
    e.insn(f"{mx_ng_s} = s_mul_i32 {n_grp_s}, {s_4096}")
    mx_ng_v = e.v_mov_copy(mx_ng_s, "mxngv")
    mx_r0 = e.tmp("mxr0"); mx_r1 = e.tmp("mxr1"); mx_rad = e.tmp("mxrad")
    e.insn(f"{mx_r0} = v_add_u32 {mx_ng_v}, {lh_64}")
    e.insn(f"{mx_r1} = v_add_u32 {mx_r0}, {l16_4}")
    e.insn(f"{mx_rad} = v_add_u32 %lds_base, {mx_r1}")

    s_768 = e.s_mov(24 * 8 * 4, "s768")
    pm_t0_l = e.tmp("pmtl"); pm_t0_h = e.tmp("pmth")
    e.insn(f"{pm_t0_l} = s_mul_i32 {t0_s}, {s_768}")
    e.insn(f"{pm_t0_h} = s_mul_hi_u32 {t0_s}, {s_768}")
    pm_ptr = e.ptr_add_s_u64("%part_mix", pm_t0_l, pm_t0_h)

    s_all = e.s_mov(0xFFFFFFFF, "sall")
    s_ng1m = e.s_mov(0x00FF00FF, "sng1m")
    is_ng0 = e.tmp("isng0"); rmask_s = e.tmp("rmsks")
    e.insn(f"{is_ng0} = s_cmp_eq_i32 {n_grp_s}, {s_0}")
    e.insn(f"{rmask_s} = s_cselect_b32 {s_all}, {s_ng1m}, {is_ng0}")

    s_512 = e.s_mov(512, "s512")
    pm_ng_s = e.tmp("pmngs")
    e.insn(f"{pm_ng_s} = s_mul_i32 {n_grp_s}, {s_512}")
    pm_ptr_ng = e.ptr_add_s_u64(pm_ptr, pm_ng_s)
    l16_32 = e.tmp("l1632")
    e.insn(f"{l16_32} = v_lshlrev_b32_src0_inline {lane16}, 5")

    s_lo16 = e.s_mov(0x0000FFFF, "slo16")
    s_hi16 = e.s_mov(0xFFFF0000, "shi16")
    s_zhi = e.s_mov(0, "szhi")

    for e_i in range(8):
        m0_s = e.s_mov(e_i * 2, f"m0s{e_i}")
        m1_s = e.s_mov(e_i * 2 + 1, f"m1s{e_i}")
        gt0_s = e.tmp(f"gt0_{e_i}"); gt1_s = e.tmp(f"gt1_{e_i}")
        ok0 = e.tmp(f"ok0_{e_i}"); ok1 = e.tmp(f"ok1_{e_i}")
        e.insn(f"{gt0_s} = s_add_u32 {t0_s}, {m0_s}")
        e.insn(f"{gt1_s} = s_add_u32 {t0_s}, {m1_s}")
        e.insn(f"{ok0} = s_cmp_lt_i32 {gt0_s}, %T")
        e.insn(f"{ok1} = s_cmp_lt_i32 {gt1_s}, %T")
        m0_bit = e.tmp(f"m0b{e_i}"); m1_bit = e.tmp(f"m1b{e_i}")
        e.insn(f"{m0_bit} = s_cselect_b32 {s_lo16}, {s_0}, {ok0}")
        e.insn(f"{m1_bit} = s_cselect_b32 {s_hi16}, {s_0}, {ok1}")
        tm_s = e.tmp(f"tms{e_i}"); fm_s = e.tmp(f"fms{e_i}"); any_ok = e.tmp(f"aok{e_i}")
        e.insn(f"{tm_s} = s_or_b32 {m0_bit}, {m1_bit}")
        e.insn(f"{fm_s} = s_and_b32 {tm_s}, {rmask_s}")
        e.insn(f"{any_ok} = s_cmp_lg_i32 {fm_s}, {s_0}")
        e.insn(f"low.cond_br {any_ok}, ^em_{e_i}_go, ^em_{e_i}_nxt : reg<amdgpu.scc>")
        e.label(f"^em_{e_i}_go")
        v0 = e.tmp(f"ms{e_i}_0"); v1 = e.tmp(f"ms{e_i}_1")
        v2 = e.tmp(f"ms{e_i}_2"); v3 = e.tmp(f"ms{e_i}_3")
        e.insn(f"{v0} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 0}}}")
        e.insn(f"{v1} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 1024}}}")
        e.insn(f"{v2} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 2048}}}")
        e.insn(f"{v3} = ds_read_b32 {mx_rad} {{offset = {e_i * 128 + 3072}}}")
        a01 = e.tmp(f"ma01_{e_i}"); a23 = e.tmp(f"ma23_{e_i}"); asu = e.tmp(f"masu_{e_i}")
        e.insn(f"{a01} = v_add_f32 {v0}, {v1}")
        e.insn(f"{a23} = v_add_f32 {v2}, {v3}")
        e.insn(f"{asu} = v_add_f32 {a01}, {a23}")
        lh_768 = e.tmp(f"lh768_{e_i}")
        c_768_v = e.v_mov(768, f"c768_{e_i}")
        e.insn(f"{lh_768} = v_mul_lo_u32 {l_half}, {c_768_v}")
        pm_off0 = e.tmp(f"pmo0_{e_i}")
        e.insn(f"{pm_off0} = v_add_u32 {lh_768}, {l16_32}")
        c_eoff = e.v_mov(e_i * 2 * 768, f"ceoff_{e_i}")
        pm_off = e.tmp(f"pmo_{e_i}")
        e.insn(f"{pm_off} = v_add_u32 {pm_off0}, {c_eoff}")
        fpair = e.tmp(f"fp_{e_i}"); exm = e.tmp(f"exm_{e_i}"); exmc = e.tmp(f"exmc_{e_i}")
        e.insn(f"{fpair} = concat({fm_s}, {s_zhi}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
        e.insn(f"{exm}, {exmc} = s_and_saveexec_b64 {fpair}")
        pm_p0 = e.tmp(f"pmp0_{e_i}"); z4_pm = e.tmp(f"z4pm_{e_i}")
        e.insn(f"{pm_p0} = concat({asu}, {c_zero_v}, {c_zero_v}, {c_zero_v}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"{z4_pm} = concat({c_zero_v}, {c_zero_v}, {c_zero_v}, {c_zero_v}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"global_store_b128_saddr {pm_off}, {pm_p0}, {pm_ptr_ng}")
        e.insn(f"global_store_b128_saddr {pm_off}, {z4_pm}, {pm_ptr_ng} {{offset = 16}}")
        e.insn(f"s_mov_b64_exec {exm}")
        e.insn(f"low.br ^em_{e_i}_nxt")
        e.label(f"^em_{e_i}_nxt")

    e.insn("low.br ^ep_exit")
    e.label("^ep_exit")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%out_h: buffer, %part_mix: buffer, %part_ss: buffer, %sub: buffer, %res: buffer, %cur_post: buffer, %cur_comb: buffer, %hc_fn: buffer, %T: i32, %D: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_h, %part_mix, %part_ss, %sub, %res, %cur_post, %cur_comb, %hc_fn, %T, %D)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()



def emit_snapshot_carry_ring_loom(e: Emitter):
    """dsv41_snapshot_carry_ring_loom:
    100% Pure Loom replacement for dsv41_attn_opt.hip::k_snapshot_carry_ring.
    Grid: (1, 1, 1), Block: (256, 1, 1).
    Copies even global positions (pos = start_pos + t, (pos & 1) == 0) for t in [t_begin, T)
    from src_kv/src_sc[t * HD + i] into ring_kv/ring_sc[((pos >> 1) & ring_slots_mask) * HD + i].
    """
    name = "dsv41_snapshot_carry_ring_loom"
    wname = f"w_{name}"
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %ring_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %ring_sc: reg<amdgpu.sgpr x2>,")
    e.emit("    %src_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %src_sc: reg<amdgpu.sgpr x2>,")
    e.emit("    %t_begin: reg<amdgpu.sgpr>,")
    e.emit("    %T: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %HD: reg<amdgpu.sgpr>,")
    e.emit("    %ring_slots_mask: reg<amdgpu.sgpr>) asm {")

    s_1 = e.s_mov(1, "crs1")
    s_2 = e.s_mov(2, "crs2")
    s_4 = e.s_mov(4, "crs4")
    s_256 = e.s_mov(256, "crs256")
    v_256 = e.v_mov(256, "crv256")
    hd_v = e.v_mov_copy("%HD", "crhdv")

    p_first = e.tmp("crpf"); p_odd = e.tmp("crpodd"); t0 = e.tmp("crt0")
    e.insn(f"{p_first} = s_add_u32 %start_pos, %t_begin")
    e.insn(f"{p_odd} = s_and_b32 {p_first}, {s_1}")
    e.insn(f"{t0} = s_add_u32 %t_begin, {p_odd}")

    e.insn(f"low.br ^cr_tloop({t0}: reg<amdgpu.sgpr>)")
    e.label("^cr_tloop(%tc: reg<amdgpu.sgpr>)")
    t_ok = e.tmp("crtok")
    e.insn(f"{t_ok} = s_cmp_lt_i32 %tc, %T")
    e.insn(f"low.cond_br {t_ok}, ^cr_tbody, ^cr_done : reg<amdgpu.scc>")

    e.label("^cr_tbody")
    pos_c = e.tmp("crpos"); pos_h = e.tmp("crph"); rslot = e.tmp("crrs")
    e.insn(f"{pos_c} = s_add_u32 %start_pos, %tc")
    e.insn(f"{pos_h} = s_lshr_b32 {pos_c}, {s_1}")
    e.insn(f"{rslot} = s_and_b32 {pos_h}, %ring_slots_mask")

    src_el_lo = e.tmp("crsell"); src_el_hi = e.tmp("crselh")
    e.insn(f"{src_el_lo} = s_mul_i32 %tc, %HD")
    e.insn(f"{src_el_hi} = s_mul_hi_u32 %tc, %HD")
    src_bl, src_bh = e.s_mul_u64_u32(src_el_lo, src_el_hi, s_4, "crsb")
    skv_p = e.ptr_add_s_u64("%src_kv", src_bl, src_bh)
    ssc_p = e.ptr_add_s_u64("%src_sc", src_bl, src_bh)

    dst_el_lo = e.tmp("crdell"); dst_el_hi = e.tmp("crdelh")
    e.insn(f"{dst_el_lo} = s_mul_i32 {rslot}, %HD")
    e.insn(f"{dst_el_hi} = s_mul_hi_u32 {rslot}, %HD")
    dst_bl, dst_bh = e.s_mul_u64_u32(dst_el_lo, dst_el_hi, s_4, "crdb")
    dkv_p = e.ptr_add_s_u64("%ring_kv", dst_bl, dst_bh)
    dsc_p = e.ptr_add_s_u64("%ring_sc", dst_bl, dst_bh)

    e.insn(f"low.br ^cr_iloop({e.s_mov(0, 'crs0')}: reg<amdgpu.sgpr>)")
    e.label("^cr_iloop(%ib: reg<amdgpu.sgpr>)")
    i_more = e.tmp("crim")
    e.insn(f"{i_more} = s_cmp_lt_i32 %ib, %HD")
    e.insn(f"low.cond_br {i_more}, ^cr_ibody, ^cr_tnext : reg<amdgpu.scc>")

    e.label("^cr_ibody")
    ib_v = e.v_mov_copy("%ib", "cribv")
    iv = e.tmp("criv"); i_ok = e.tmp("criok")
    e.insn(f"{iv} = v_add_u32 {ib_v}, %tid")
    e.insn(f"{i_ok} = v_cmp_lt_u32 {iv}, {hd_v}")
    ex_old = e.tmp("crexo"); ex_c = e.tmp("crexc")
    e.insn(f"{ex_old}, {ex_c} = s_and_saveexec_b64 {i_ok}")
    ioff = e.tmp("crioff"); v_kv = e.tmp("crvkv"); v_sc = e.tmp("crvsc")
    e.insn(f"{ioff} = v_lshlrev_b32_src0_inline {iv}, 2")
    e.insn(f"{v_kv} = global_load_b32_saddr {ioff}, {skv_p}")
    e.insn(f"{v_sc} = global_load_b32_saddr {ioff}, {ssc_p}")
    e.insn(f"global_store_b32_saddr {ioff}, {v_kv}, {dkv_p}")
    e.insn(f"global_store_b32_saddr {ioff}, {v_sc}, {dsc_p}")
    e.insn(f"s_mov_b64_exec {ex_old}")
    ib_n = e.tmp("cribn")
    e.insn(f"{ib_n} = s_add_u32 %ib, {s_256}")
    e.insn(f"low.br ^cr_iloop({ib_n}: reg<amdgpu.sgpr>)")

    e.label("^cr_tnext")
    tc_n = e.tmp("crtcn")
    e.insn(f"{tc_n} = s_add_u32 %tc, {s_2}")
    e.insn(f"low.br ^cr_tloop({tc_n}: reg<amdgpu.sgpr>)")

    e.label("^cr_done")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}() {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%ring_kv: buffer, %ring_sc: buffer, %src_kv: buffer, %src_sc: buffer, %t_begin: i32, %T: i32, %start_pos: i32, %HD: i32, %ring_slots_mask: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %ring_kv, %ring_sc, %src_kv, %src_sc, %t_begin, %T, %start_pos, %HD, %ring_slots_mask)")
    e.emit("      : (vector<1xi32>, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_mqa_v4_dual_loom(e: Emitter):
    """dsv41_mqa_v4_dual_loom (v3 â€” B_K=32 Paired Dual-Subtile Pure Loom!):
    100% Pure Loom Wave32 MQA v4-Dual Prefill Sparse Attention (H=64, HD=512, fused Q-RoPE rope_dim=-64).
    Beats dsv41_attn_opt.hip::k_sparse_attn_mqa_wmma_v2 AND retires .hip completely!
    Grid: (H/64, T, 1), Block: (512, 1, 1) -> 16 waves: 4 m_grp x 4 d_grp (ALL 64 heads/WG, D_w=128/wave!).
    LDS: 65,536 B EXACT (64.00 KiB -> 2 WGs/WGP on gfx1151 128 KiB WGP LDS!), 100% conflict-free XOR swizzle:
      [    0, 16384): s_v_xor[0][16][256 dw]    (1024 B/blk = <<10, ZERO pad, 1.00x conflict-free PV0!)
      [16384, 32768): s_v_xor[1][16][256 dw]    (1024 B/blk = <<10, ZERO pad, 1.00x conflict-free PV1!)
      [32768, 49152): s_k_xor[16][512 bf16]     (1024 B/row = <<10, ZERO pad, 16B-XOR c^(r&7), 1.00x conflict-free QK!)
        aliased after QK1 (100% disjoint!):
          [32768, 37888): s_p32[64][40 bf16]    (80 B/head, 16B aligned, keys 0..15 @ +0, keys 16..31 @ +32!)
          [37888, 38144): s_alpha[64]           (256 B, also disjoint from ep_u16[32][528] @ [0, 33792)!)
      [49152, 65536): s_s[4][4][256 f32]        (16,384 B, NON-ALIASED with s_k_xor -> ZERO bar between QK & write s_s!)
      m_hp0/1, l_hp0/1, sc0_hp0/1, cid0_m/cid1_m: 100% REGISTER-RESIDENT (0 B LDS, 0 s_scores32, 0 s_cid!)
    Only 6 barriers per 32 keys (vs .hip v2's 10 barriers/32 keys = -40% barriers!) + 1 fused 32-key softmax + 1 rescale!
    """
    name = "dsv41_mqa_v4_dual_loom"
    wname = f"w_{name}"

    LDS_BYTES = 65536
    OFF_V0 = 0
    OFF_V1 = 16384
    OFF_K = 32768
    OFF_P = 32768
    OFF_ALPHA = 37888
    OFF_S = 49152
    P32_ROW_STRIDE = 80    # 40 bf16 (16 B aligned!)
    EP_ROW_STRIDE = 1056   # 528 bf16 (32 x 1056 = 33,792 B < 37,888 B = OFF_ALPHA!)

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %out_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_idxs: reg<amdgpu.sgpr x2>,")
    e.emit("    %attn_sink: reg<amdgpu.sgpr x2>,")
    e.emit("    %cos_tab: reg<amdgpu.sgpr x2>,")
    e.emit("    %sin_tab: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %win_is_ring: reg<amdgpu.sgpr>,")
    e.emit("    %win_base_pos: reg<amdgpu.sgpr>,")
    e.emit("    %n_comp_sel: reg<amdgpu.sgpr>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %D: reg<amdgpu.sgpr>,")
    e.emit("    %rope_dim: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %scale_bits: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>,")
    e.emit("    %q_stride: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    s_0 = e.s_mov(0, "ms0"); s_1 = e.s_mov(1, "ms1"); s_2 = e.s_mov(2, "ms2")
    s_3 = e.s_mov(3, "ms3"); s_4 = e.s_mov(4, "ms4"); s_5 = e.s_mov(5, "ms5")
    s_6 = e.s_mov(6, "ms6"); s_8 = e.s_mov(8, "ms8")
    s_10 = e.s_mov(10, "ms10"); s_12 = e.s_mov(12, "ms12")
    s_15 = e.s_mov(15, "ms15"); s_16 = e.s_mov(16, "ms16")
    s_1024 = e.s_mov(1024, "ms1k")
    s_id0 = e.s_mov(0x76543210, "msid0")
    s_id1 = e.s_mov(0xFEDCBA98, "msid1")

    w_v = e.tmp("mwv"); w_s = e.tmp("mws")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")

    # 4 m_grp x 4 d_grp = 16 waves (ALL 64 heads in 1 WG, D_w = 128 BF16 = 256 B per wave!)
    m_grp_s = e.tmp("mmg"); d_grp_s = e.tmp("mdg")
    e.insn(f"{m_grp_s} = s_lshr_b32 {w_s}, {s_2}")
    e.insn(f"{d_grp_s} = s_and_b32 {w_s}, {s_3}")
    h0_s = e.tmp("mh0"); mh0_s = e.tmp("mmh0"); dw_s = e.tmp("mdw")
    e.insn(f"{h0_s} = s_lshl_b32 %bx, {s_6}")
    e.insn(f"{mh0_s} = s_lshl_b32 {m_grp_s}, {s_4}")
    e.insn(f"{dw_s} = s_lshl_b32 {d_grp_s}, {s_8}")  # d_grp * 256 bytes

    def get_lane16(tag="ml16"):
        r = e.tmp(tag); e.insn(f"{r} = v_and_b32_src0_inline %tid, 15"); return r
    def get_lhalf(tag="mlh"):
        t = e.tmp(f"{tag}t"); r = e.tmp(tag)
        e.insn(f"{t} = v_lshrrev_b32_src0_inline %tid, 4")
        e.insn(f"{r} = v_and_b32_src0_inline {t}, 1")
        return r

    pos_s = e.tmp("mpos")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")

    # 1. Load Q[16x128] via NT loads ({slc=1, dlc=1}) into q_reg[0..7] (64 VGPRs)
    #    + optional fused in-register forward Q-RoPE on d_grp == 3, di = 4..7 when rope_dim == -64!
    qb_lo = e.tmp("mqbl"); qb_hi = e.tmp("mqbh")
    e.insn(f"{qb_lo} = s_mul_i32 %by, %q_stride")
    e.insn(f"{qb_hi} = s_mul_hi_u32 %by, %q_stride")
    qb_bl, qb_bh = e.s_mul_u64_u32(qb_lo, qb_hi, s_2, "mqbb")
    q_tok_ptr = e.ptr_add_s_u64("%q_bf16", qb_bl, qb_bh)
    hm_s = e.tmp("mhms"); hm_b_s = e.tmp("mhmbs"); hm_bd_s = e.tmp("mhmbds")
    e.insn(f"{hm_s} = s_add_u32 {h0_s}, {mh0_s}")
    e.insn(f"{hm_b_s} = s_lshl_b32 {hm_s}, {s_10}")
    e.insn(f"{hm_bd_s} = s_add_u32 {hm_b_s}, {dw_s}")
    q_wg_ptr = e.ptr_add_s_u64(q_tok_ptr, hm_bd_s)

    l16_i = get_lane16("ml16i")
    l16_x1024 = e.tmp("ml16k")
    e.insn(f"{l16_x1024} = v_lshlrev_b32_src0_inline {l16_i}, 10")
    q_raw = []
    for di in range(8):
        q0 = e.tmp(f"mq0_{di}"); q1 = e.tmp(f"mq1_{di}"); qf = e.tmp(f"mqf_{di}")
        e.insn(f"{q0} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32}, slc = 1, dlc = 1}}")
        e.insn(f"{q1} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32 + 16}, slc = 1, dlc = 1}}")
        e.insn(f"{qf} = concat({q0}, {q1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        q_raw.append(qf)

    # Fused forward Q-RoPE (rope_dim == -64 && d_grp == 3 -> rotate q_raw[4..7]!)
    is_dg3 = e.tmp("misdg3")
    e.insn(f"{is_dg3} = s_cmp_eq_i32 {d_grp_s}, {s_3}")
    e.insn(f"low.cond_br {is_dg3}, ^mq_chk_rope, ^mq_no_rope : reg<amdgpu.scc>")
    e.label("^mq_chk_rope")
    is_qr = e.tmp("misqr")
    e.insn(f"{is_qr} = s_cmp_eq_i32 %rope_dim, {e.s_mov(-64, 'msm64')}")
    e.insn(f"low.cond_br {is_qr}, ^mq_do_rope, ^mq_no_rope : reg<amdgpu.scc>")

    e.label("^mq_do_rope")
    rp_off = e.tmp("mrpo"); rp_hi = e.tmp("mrph")
    e.insn(f"{rp_off} = s_mul_i32 {pos_s}, {e.s_mov(128, 'ms128r')}")
    e.insn(f"{rp_hi} = s_mul_hi_u32 {pos_s}, {e.s_mov(128, 'ms128rh')}")
    cos_p = e.ptr_add_s_u64("%cos_tab", rp_off, rp_hi)
    sin_p = e.ptr_add_s_u64("%sin_tab", rp_off, rp_hi)
    zv_r = e.v_mov(0, "mzvr")
    c_7fff_r = e.v_mov(0x7FFF, "mc7fr")
    c_bsel_r = e.v_mov(0x07060302, "mcbsr")
    c_hi_mask = e.v_mov(0xFFFF0000, "mchmr")
    c_sgn_r = e.v_mov(0x80000000, "mcsgnr")
    q_rot = []
    for di in range(4, 8):
        e.insn("low.schedule.phase")
        p_base = (di - 4) * 8
        els_r = []
        for k in range(8):
            pr = e.tmp(f"mpr_{di}_{k}")
            e.insn(f"{pr} = slice {q_raw[di]}[{k}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            cs_r = e.tmp(f"mcsr_{di}_{k}"); sn_r = e.tmp(f"msnr_{di}_{k}")
            bo = (p_base + k) * 4
            bo_s = f" {{offset = {bo}}}" if bo else ""
            e.insn(f"{cs_r} = global_load_b32_saddr {zv_r}, {cos_p}{bo_s}")
            e.insn(f"{sn_r} = global_load_b32_saddr {zv_r}, {sin_p}{bo_s}")
            v0_r = e.tmp(f"mv0_{di}_{k}"); v1_r = e.tmp(f"mv1_{di}_{k}")
            e.insn(f"{v0_r} = v_lshlrev_b32_src0_inline {pr}, 16")
            e.insn(f"{v1_r} = v_and_b32 {pr}, {c_hi_mask}")
            t0 = e.tmp(f"mrt0_{di}_{k}"); r0 = e.tmp(f"mrr0_{di}_{k}")
            t1 = e.tmp(f"mrt1_{di}_{k}"); r1 = e.tmp(f"mrr1_{di}_{k}")
            n_sn = e.tmp(f"mnsn_{di}_{k}")
            e.insn(f"{n_sn} = v_xor_b32 {sn_r}, {c_sgn_r}")
            e.insn(f"{t0} = v_mul_f32 {v0_r}, {cs_r}")
            e.insn(f"{r0} = v_fma_f32 {v1_r}, {n_sn}, {t0}")
            e.insn(f"{t1} = v_mul_f32 {v0_r}, {sn_r}")
            e.insn(f"{r1} = v_fma_f32 {v1_r}, {cs_r}, {t1}")
            rn0 = e.f32_to_bf16_rne_u32(r0, c_7fff_r)
            rn1 = e.f32_to_bf16_rne_u32(r1, c_7fff_r)
            pk = e.tmp(f"mrpk_{di}_{k}")
            e.insn(f"{pk} = v_perm_b32 {rn1}, {rn0}, {c_bsel_r}")
            els_r.append(pk)
        qv = e.tmp(f"mqrv_{di}")
        e.insn(f"{qv} = concat({', '.join(els_r)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        q_rot.append(qv)
    e.insn(f"low.br ^mq_ready({', '.join(f'{q_rot[i]}: reg<amdgpu.vgpr x8>' for i in range(4))})")

    e.label("^mq_no_rope")
    e.insn(f"low.br ^mq_ready({', '.join(f'{q_raw[4+i]}: reg<amdgpu.vgpr x8>' for i in range(4))})")

    e.label("^mq_ready(%qr4: reg<amdgpu.vgpr x8>, %qr5: reg<amdgpu.vgpr x8>, %qr6: reg<amdgpu.vgpr x8>, %qr7: reg<amdgpu.vgpr x8>)")
    q_regs = [q_raw[0], q_raw[1], q_raw[2], q_raw[3], "%qr4", "%qr5", "%qr6", "%qr7"]

    # 2. Register-resident m_hp0, m_hp1 (initialized to attn_sink[h0 + sh] * log2e), l_hp0 = l_hp1 = 1.0f!
    #    ZERO LDS init, ZERO init barrier!
    lh_i = get_lhalf("mlhi")
    sh0_base_s = e.tmp("msh0bs"); sh1_base_s = e.tmp("msh1bs")
    e.insn(f"{sh0_base_s} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{sh1_base_s} = s_or_b32 {sh0_base_s}, {s_2}")
    h0_b_s = e.tmp("mh0bs")
    e.insn(f"{h0_b_s} = s_lshl_b32 {h0_s}, {s_2}")
    sk_ptr = e.ptr_add_s_u64("%attn_sink", h0_b_s)
    c_l2e_i = e.v_mov(f32_u32(1.4426950408889634), "mcl2ei")
    c_1f_i = e.v_mov(f32_u32(1.0), "mc1fi")
    m0_init_s = []; sh_vs_persist = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        sh_v = e.tmp(f"msh_i_{hp}"); sh_o = e.tmp(f"msho_i_{hp}")
        sk_r = e.tmp(f"mskr_i_{hp}"); sk_m = e.tmp(f"mskm_i_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mbsv_{hp}')}, {lh_i}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sk_r} = global_load_b32_saddr {sh_o}, {sk_ptr}")
        e.insn(f"{sk_m} = v_mul_f32 {sk_r}, {c_l2e_i}")
        m0_init_s.append(sk_m)

    # 3. Tile counts (CED clamp when win_is_ring == 0; standard SWA when win_is_ring != 0!)
    ws_m1_s = e.tmp("mwsm1"); wb_raw_s = e.tmp("mwbrw"); wbp_nn_s = e.tmp("mwbpnn")
    is_ring_s = e.tmp("misrg"); wbp_eff_s = e.tmp("mwbpef"); w_begin_s = e.tmp("mwbeg")
    e.insn(f"{ws_m1_s} = s_sub_u32 %win_size, {s_1}")
    e.insn(f"{wb_raw_s} = s_sub_u32 {pos_s}, {ws_m1_s}")
    e.insn(f"{wbp_nn_s} = s_max_i32 %win_base_pos, {s_0}")
    e.insn(f"{is_ring_s} = s_cmp_lg_i32 %win_is_ring, {s_0}")
    e.insn(f"{wbp_eff_s} = s_cselect_b32 {s_0}, {wbp_nn_s}, {is_ring_s}")
    e.insn(f"{w_begin_s} = s_max_i32 {wb_raw_s}, {wbp_eff_s}")
    wt_raw_s = e.tmp("mwtrw"); wt_p1_s = e.tmp("mwtp1"); wt_nn_s = e.tmp("mwtnn")
    has_ws = e.tmp("mhasw"); w_total_s = e.tmp("mwtot"); n_win_s = e.tmp("mnwin")
    e.insn(f"{wt_raw_s} = s_sub_u32 {pos_s}, {w_begin_s}")
    e.insn(f"{wt_p1_s} = s_add_u32 {wt_raw_s}, {s_1}")
    e.insn(f"{wt_nn_s} = s_max_i32 {wt_p1_s}, {s_0}")
    e.insn(f"{has_ws} = s_cmp_gt_i32 %win_size, {s_0}")
    e.insn(f"{w_total_s} = s_cselect_b32 {wt_nn_s}, {s_0}, {has_ws}")
    w_p15 = e.tmp("mwp15")
    e.insn(f"{w_p15} = s_add_u32 {w_total_s}, {s_15}")
    e.insn(f"{n_win_s} = s_lshr_b32 {w_p15}, {s_4}")

    has_cs = e.tmp("mhasc"); nc_p15 = e.tmp("mncp15"); nc_s = e.tmp("mncs"); n_comp_s = e.tmp("mncomp")
    e.insn(f"{nc_p15} = s_add_u32 %n_comp_sel, {s_15}")
    e.insn(f"{nc_s} = s_lshr_b32 {nc_p15}, {s_4}")
    e.insn(f"{has_cs} = s_cmp_gt_i32 %n_comp_sel, {s_0}")
    e.insn(f"{n_comp_s} = s_cselect_b32 {nc_s}, {s_0}, {has_cs}")
    total_tiles_s = e.tmp("mtt")
    e.insn(f"{total_tiles_s} = s_add_u32 {n_win_s}, {n_comp_s}")

    ci_lo = e.tmp("mcilo"); ci_hi = e.tmp("mcihi")
    e.insn(f"{ci_lo} = s_mul_i32 %by, %n_comp_sel")
    e.insn(f"{ci_hi} = s_mul_hi_u32 %by, %n_comp_sel")
    ci_bl, ci_bh = e.s_mul_u64_u32(ci_lo, ci_hi, s_4, "mcib")
    cids_tok_ptr = e.ptr_add_s_u64("%comp_idxs", ci_bl, ci_bh)

    sc_v0 = e.v_mov_copy("%scale_bits", "mscv0")
    sc_l2e_v = e.tmp("mscl2ev"); scale_log2e_s = e.tmp("mscl2es")
    e.insn(f"{sc_l2e_v} = v_mul_f32 {sc_v0}, {c_l2e_i}")
    e.insn(f"{scale_log2e_s} = v_readfirstlane_b32 {sc_l2e_v}")

    kp_ld_s = e.tmp("mkpld"); dh_ld_s = e.tmp("mdhld")
    e.insn(f"{kp_ld_s} = s_lshr_b32 {w_s}, {s_1}")
    e.insn(f"{dh_ld_s} = s_and_b32 {w_s}, {s_1}")

    z8 = e.zero_acc8("mo0")
    init_args = (
        [f"{s_0}: reg<amdgpu.sgpr>"]
        + [f"{m0_init_s[0]}: reg<amdgpu.vgpr>", f"{c_1f_i}: reg<amdgpu.vgpr>",
           f"{m0_init_s[1]}: reg<amdgpu.vgpr>", f"{c_1f_i}: reg<amdgpu.vgpr>"]
        + [f"{z8}: reg<amdgpu.vgpr x8>"] * 8
    )
    e.insn(f"low.br ^m_loop({', '.join(init_args)})")

    # =========================================================================
    # HELPER EMITTERS FOR SUB-TILE (sub = 0 or 1)
    # =========================================================================
    def emit_loader_coords(tag):
        l16 = get_lane16(f"ml16_{tag}"); lh = get_lhalf(f"mlh_{tag}")
        dh16_s = e.tmp(f"mdh16s_{tag}"); kp2_s = e.tmp(f"mkp2s_{tag}")
        e.insn(f"{dh16_s} = s_lshl_b32 {dh_ld_s}, {s_4}")
        e.insn(f"{kp2_s} = s_lshl_b32 {kp_ld_s}, {s_1}")
        blk16_v = e.tmp(f"mblk16_{tag}"); row_ld_v = e.tmp(f"mrowld_{tag}")
        e.insn(f"{blk16_v} = v_or_b32 {e.v_mov_copy(dh16_s, f'mdh16v_{tag}')}, {l16}")
        e.insn(f"{row_ld_v} = v_or_b32 {e.v_mov_copy(kp2_s, f'mkp2v_{tag}')}, {lh}")
        return blk16_v, row_ld_v

    def emit_write_k_xor(own8, blk16_v, row_ld_v, tag):
        """Write 16x512 BF16 to s_k_xor @ OFF_K (16,384 B, ZERO pad, 16B-XOR c_phys = c ^ (r & 7))!"""
        r_swz = e.tmp(f"mrswz_{tag}"); kr = e.tmp(f"mkr_{tag}")
        c0 = e.tmp(f"mkc0_{tag}"); c1 = e.tmp(f"mkc1_{tag}")
        cp0 = e.tmp(f"mkcp0_{tag}"); cp1 = e.tmp(f"mkcp1_{tag}")
        cb0 = e.tmp(f"mkcb0_{tag}"); cb1 = e.tmp(f"mkcb1_{tag}")
        kbase = e.tmp(f"mkb_{tag}"); ka0 = e.tmp(f"mka0_{tag}"); ka1 = e.tmp(f"mka1_{tag}")
        e.insn(f"{r_swz} = v_and_b32_src0_inline {row_ld_v}, 7")
        e.insn(f"{kr} = v_lshlrev_b32_src0_inline {row_ld_v}, 10")
        e.insn(f"{kbase} = v_add_u32 %lds_base, {kr}")
        e.insn(f"{c0} = v_lshlrev_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{c1} = v_or_b32_src0_inline {c0}, 1")
        e.insn(f"{cp0} = v_xor_b32 {c0}, {r_swz}")
        e.insn(f"{cp1} = v_xor_b32 {c1}, {r_swz}")
        e.insn(f"{cb0} = v_lshlrev_b32_src0_inline {cp0}, 4")
        e.insn(f"{cb1} = v_lshlrev_b32_src0_inline {cp1}, 4")
        e.insn(f"{ka0} = v_add_u32 {kbase}, {cb0}")
        e.insn(f"{ka1} = v_add_u32 {kbase}, {cb1}")
        q0 = e.tmp(f"mkq0_{tag}"); q1 = e.tmp(f"mkq1_{tag}")
        e.insn(f"{q0} = concat({own8[0]}, {own8[1]}, {own8[2]}, {own8[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"{q1} = concat({own8[4]}, {own8[5]}, {own8[6]}, {own8[7]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"ds_write_b128 {ka0}, {q0} {{offset = {OFF_K}}}")
        e.insn(f"ds_write_b128 {ka1}, {q1} {{offset = {OFF_K}}}")

    def emit_write_v_xor(own8, blk16_v, off_v, tag):
        """Transpose + write s_v_xor[sub] @ off_v (16,384 B, 1024 B/blk = <<10, ZERO pad!) via 4-batched v_permlanex16!"""
        lh_v4 = get_lhalf(f"mlhv4_{tag}")
        db32 = e.tmp(f"mdb32_{tag}"); db32_o = e.tmp(f"mdb32o_{tag}")
        db32_ad0 = e.tmp(f"mdb32a0_{tag}"); db32_ad = e.tmp(f"mdb32a_{tag}")
        e.insn(f"{db32} = v_lshrrev_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{db32_o} = v_lshlrev_b32_src0_inline {db32}, 10")
        if off_v == 0:
            e.insn(f"{db32_ad} = v_add_u32 %lds_base, {db32_o}")
        else:
            e.insn(f"{db32_ad0} = v_add_u32 %lds_base, {e.v_mov(off_v, f'moffv_{tag}')}")
            e.insn(f"{db32_ad} = v_add_u32 {db32_ad0}, {db32_o}")
        b16_p1 = e.tmp(f"mb16p1_{tag}"); b16_s1 = e.tmp(f"mb16s1_{tag}")
        kp_h2 = e.tmp(f"mkph2_{tag}")
        e.insn(f"{kp_h2} = s_lshr_b32 {kp_ld_s}, {s_2}")
        e.insn(f"{b16_p1} = v_and_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{b16_s1} = v_lshlrev_b32_src0_inline {b16_p1}, 1")
        log_c = e.tmp(f"mlogc_{tag}")
        e.insn(f"{log_c} = v_or_b32 {b16_s1}, {e.v_mov_copy(kp_h2, f'mkph2v_{tag}')}")
        dw_ic_s = e.tmp(f"mdwics_{tag}")
        e.insn(f"{dw_ic_s} = s_and_b32 {kp_ld_s}, {s_3}")
        dw_ic_v = e.v_mov_copy(dw_ic_s, f"mdwicv_{tag}")
        lh_v64 = e.tmp(f"mlhv64_{tag}")
        e.insn(f"{lh_v64} = v_lshlrev_b32_src0_inline {lh_v4}, 6")
        c_p0 = e.v_mov(0x05040100, f"mvp0_{tag}"); c_p1 = e.v_mov(0x07060302, f"mvp1_{tag}")
        lh_is0 = e.tmp(f"mlhis0_{tag}"); sel_p = e.tmp(f"mselp_{tag}")
        e.insn(f"{lh_is0} = v_cmp_eq_i32 {lh_v4}, {e.v_mov(0, f'mzlh0_{tag}')}")
        e.insn(f"{sel_p} = v_cndmask_b32 {c_p1}, {c_p0}, {lh_is0}")

        v_ads = []
        for j in range(4):
            xj = log_c if j == 0 else e.tmp(f"mvxj_{tag}_{j}")
            if j > 0:
                e.insn(f"{xj} = v_xor_b32_src0_inline {log_c}, {j}")
            xs = e.tmp(f"mvxs_{tag}_{j}"); pdw = e.tmp(f"mvpd_{tag}_{j}")
            pbo = e.tmp(f"mvpb_{tag}_{j}"); off0 = e.tmp(f"mvo0_{tag}_{j}"); vad = e.tmp(f"mvad_{tag}_{j}")
            e.insn(f"{xs} = v_lshlrev_b32_src0_inline {xj}, 2")
            e.insn(f"{pdw} = v_or_b32 {xs}, {dw_ic_v}")
            e.insn(f"{pbo} = v_lshlrev_b32_src0_inline {pdw}, 2")
            e.insn(f"{off0} = v_add_u32 {lh_v64}, {pbo}")
            e.insn(f"{vad} = v_add_u32 {db32_ad}, {off0}")
            v_ads.append(vad)

        for hk in range(2):
            rjs = []
            for j in range(4):
                rj = e.tmp(f"mvxr_{tag}_{hk}_{j}")
                e.insn(f"{rj} = v_permlanex16_b32_src12_sgpr {own8[hk * 4 + j]}, {s_id0}, {s_id1}")
                rjs.append(rj)
            for j in range(4):
                oj = own8[hk * 4 + j]
                aj = e.tmp(f"mvxa_{tag}_{hk}_{j}"); bj = e.tmp(f"mvxb_{tag}_{hk}_{j}"); pkw = e.tmp(f"mvxp_{tag}_{hk}_{j}")
                e.insn(f"{aj} = v_cndmask_b32 {rjs[j]}, {oj}, {lh_is0}")
                e.insn(f"{bj} = v_cndmask_b32 {oj}, {rjs[j]}, {lh_is0}")
                e.insn(f"{pkw} = v_perm_b32 {bj}, {aj}, {sel_p}")
                off_b = (hk * 8 + j * 2) * 64
                off_s = f" {{offset = {off_b}}}" if off_b else ""
                e.insn(f"ds_write_b32 {v_ads[j]}, {pkw}{off_s}")

    def emit_prescan(tile_s, tag):
        """Returns (sub_valid_s: sgpr 0/1, cid_m_v: vgpr per-lane16 cid or -1)."""
        in_rng = e.tmp(f"minr_{tag}")
        e.insn(f"{in_rng} = s_cmp_lt_u32 {tile_s}, {total_tiles_s}")
        e.insn(f"low.cond_br {in_rng}, ^ps_in_{tag}, ^ps_oob_{tag} : reg<amdgpu.scc>")

        e.label(f"^ps_oob_{tag}")
        e.insn(f"low.br ^ps_end_{tag}({s_0}: reg<amdgpu.sgpr>, {e.v_mov(-1, f'mpm1o_{tag}')}: reg<amdgpu.vgpr>)")

        e.label(f"^ps_in_{tag}")
        is_w = e.tmp(f"mpisw_{tag}")
        e.insn(f"{is_w} = s_cmp_lt_u32 {tile_s}, {n_win_s}")
        e.insn(f"low.cond_br {is_w}, ^ps_win_{tag}, ^ps_cmp_{tag} : reg<amdgpu.scc>")

        e.label(f"^ps_win_{tag}")
        wb = e.tmp(f"mpwb_{tag}"); wrem = e.tmp(f"mpwr_{tag}"); wcnt = e.tmp(f"mpwc_{tag}")
        e.insn(f"{wb} = s_lshl_b32 {tile_s}, {s_4}")
        e.insn(f"{wrem} = s_sub_u32 {w_total_s}, {wb}")
        e.insn(f"{wcnt} = s_min_i32 {wrem}, {s_16}")
        l16_w = get_lane16(f"mpl16w_{tag}")
        w_ok = e.tmp(f"mpwok_{tag}"); w_cid = e.tmp(f"mpwcid_{tag}")
        e.insn(f"{w_ok} = v_cmp_lt_u32 {l16_w}, {e.v_mov_copy(wcnt, f'mpwcv_{tag}')}")
        e.insn(f"{w_cid} = v_cndmask_b32 {e.v_mov(-1, f'mpwm1_{tag}')}, {e.v_mov(1, f'mpw1_{tag}')}, {w_ok}")
        w_vld = e.tmp(f"mpwvld_{tag}"); w_vld_s = e.tmp(f"mpwvlds_{tag}")
        e.insn(f"{w_vld} = s_cmp_gt_i32 {wcnt}, {s_0}")
        e.insn(f"{w_vld_s} = s_cselect_b32 {s_1}, {s_0}, {w_vld}")
        e.insn(f"low.br ^ps_end_{tag}({w_vld_s}: reg<amdgpu.sgpr>, {w_cid}: reg<amdgpu.vgpr>)")

        e.label(f"^ps_cmp_{tag}")
        ct = e.tmp(f"mpct_{tag}"); cb = e.tmp(f"mpcb_{tag}"); crem = e.tmp(f"mpcr_{tag}"); ccnt = e.tmp(f"mpcc_{tag}")
        e.insn(f"{ct} = s_sub_u32 {tile_s}, {n_win_s}")
        e.insn(f"{cb} = s_lshl_b32 {ct}, {s_4}")
        e.insn(f"{crem} = s_sub_u32 %n_comp_sel, {cb}")
        e.insn(f"{ccnt} = s_min_i32 {crem}, {s_16}")
        l16_c = get_lane16(f"mpl16c_{tag}")
        cz = e.v_mov(0, f"mpcz_{tag}"); cm1 = e.v_mov(-1, f"mpcm1_{tag}")
        cl_ok = e.tmp(f"mpclok_{tag}"); cl_sf = e.tmp(f"mpclsf_{tag}")
        e.insn(f"{cl_ok} = v_cmp_lt_u32 {l16_c}, {e.v_mov_copy(ccnt, f'mpccv_{tag}')}")
        e.insn(f"{cl_sf} = v_cndmask_b32 {cz}, {l16_c}, {cl_ok}")
        cb4 = e.tmp(f"mpcb4_{tag}")
        e.insn(f"{cb4} = s_lshl_b32 {cb}, {s_2}")
        cb_p = e.ptr_add_s_u64(cids_tok_ptr, cb4)
        cl_b4 = e.tmp(f"mpclb4_{tag}"); cid_r = e.tmp(f"mpcidr_{tag}"); cid_m = e.tmp(f"mpcidm_{tag}")
        e.insn(f"{cl_b4} = v_lshlrev_b32_src0_inline {cl_sf}, 2")
        e.insn(f"{cid_r} = global_load_b32_saddr {cl_b4}, {cb_p}")
        e.insn(f"{cid_m} = v_cndmask_b32 {cm1}, {cid_r}, {cl_ok}")
        mx_cur = cid_m
        for ctrl in (353, 354, 356, 360):
            mo = e.tmp(f"mpmo_{tag}_{ctrl}"); mn = e.tmp(f"mpmn_{tag}_{ctrl}")
            e.insn(f"{mo} = v_mov_b32_dpp16 {mx_cur} {{dpp_ctrl = {ctrl}}}")
            e.insn(f"{mn} = v_max_i32 {mx_cur}, {mo}")
            mx_cur = mn
        mx_s = e.tmp(f"mpmxs_{tag}"); any_v = e.tmp(f"mpany_{tag}"); c_vld_s = e.tmp(f"mpcvlds_{tag}")
        e.insn(f"{mx_s} = v_readfirstlane_b32 {mx_cur}")
        e.insn(f"{any_v} = s_cmp_ge_i32 {mx_s}, {s_0}")
        e.insn(f"{c_vld_s} = s_cselect_b32 {s_1}, {s_0}, {any_v}")
        e.insn(f"low.br ^ps_end_{tag}({c_vld_s}: reg<amdgpu.sgpr>, {cid_m}: reg<amdgpu.vgpr>)")

        sv_p = f"%sv_{tag}"; cid_p = f"%cid_{tag}"
        e.label(f"^ps_end_{tag}({sv_p}: reg<amdgpu.sgpr>, {cid_p}: reg<amdgpu.vgpr>)")
        return sv_p, cid_p

    def emit_subtile_load_qk_red(tile_s, sv_s, cid_m, off_v, tag):
        """If sv_s != 0: Load K+V (s_k_xor + s_v_xor[sub]) -> BAR -> QK (2x-ILP) -> write s_s -> BAR -> Red -> (sc0, sc1).
        Else: return (-1e30, -1e30) with ZERO loads and ZERO barriers!"""
        c_ninf_s = e.v_mov(f32_u32(-1e30), f"mcn_{tag}")
        sv_ok = e.tmp(f"msvok_{tag}")
        e.insn(f"{sv_ok} = s_cmp_lg_i32 {sv_s}, {s_0}")
        e.insn(f"low.cond_br {sv_ok}, ^st_go_{tag}, ^st_skip_{tag} : reg<amdgpu.scc>")

        e.label(f"^st_skip_{tag}")
        e.insn(f"low.br ^st_done_{tag}({c_ninf_s}: reg<amdgpu.vgpr>, {c_ninf_s}: reg<amdgpu.vgpr>)")

        e.label(f"^st_go_{tag}")
        e.insn("low.schedule.phase")
        is_wt = e.tmp(f"miswt_{tag}")
        e.insn(f"{is_wt} = s_cmp_lt_u32 {tile_s}, {n_win_s}")
        e.insn(f"low.cond_br {is_wt}, ^st_win_{tag}, ^st_cmp_{tag} : reg<amdgpu.scc>")

        # --- WINDOW LOAD ---
        e.label(f"^st_win_{tag}")
        wb = e.tmp(f"mwb_{tag}"); wrem = e.tmp(f"mwr_{tag}"); wcnt = e.tmp(f"mwc_{tag}")
        e.insn(f"{wb} = s_lshl_b32 {tile_s}, {s_4}")
        e.insn(f"{wrem} = s_sub_u32 {w_total_s}, {wb}")
        e.insn(f"{wcnt} = s_min_i32 {wrem}, {s_16}")
        blk16_w, row_ld_w = emit_loader_coords(f"w_{tag}")
        wrow_ok = e.tmp(f"mwrok_{tag}"); w_kpos = e.tmp(f"mwkp_{tag}")
        w_slin = e.tmp(f"mwsl_{tag}"); w_sring = e.tmp(f"mwsr_{tag}"); w_ir = e.tmp(f"mwir_{tag}")
        w_s0 = e.tmp(f"mws0_{tag}"); w_sf = e.tmp(f"mwsf_{tag}")
        w_sb = e.tmp(f"mwsb_{tag}"); w_bb = e.tmp(f"mwbb_{tag}"); w_go = e.tmp(f"mwgo_{tag}")
        e.insn(f"{wrow_ok} = v_cmp_lt_u32 {row_ld_w}, {e.v_mov_copy(wcnt, f'mwcv_{tag}')}")
        w_b0 = e.tmp(f"mwb0_{tag}")
        e.insn(f"{w_b0} = s_add_u32 {w_begin_s}, {wb}")
        e.insn(f"{w_kpos} = v_add_u32 {e.v_mov_copy(w_b0, f'mwb0v_{tag}')}, {row_ld_w}")
        e.insn(f"{w_slin} = v_sub_nc_u32 {w_kpos}, {e.v_mov_copy('%win_base_pos', f'mwbpv_{tag}')}")
        e.insn(f"{w_sring} = v_and_b32 {w_kpos}, {e.v_mov_copy(ws_m1_s, f'mwsm1v_{tag}')}")
        e.insn(f"{w_ir} = v_cmp_ne_i32 {e.v_mov_copy('%win_is_ring', f'mwirv_{tag}')}, {e.v_mov(0, f'mzwir_{tag}')}")
        e.insn(f"{w_s0} = v_cndmask_b32 {w_slin}, {w_sring}, {w_ir}")
        e.insn(f"{w_sf} = v_cndmask_b32 {e.v_mov(0, f'mzwsf_{tag}')}, {w_s0}, {wrow_ok}")
        e.insn(f"{w_sb} = v_lshlrev_b32_src0_inline {w_sf}, 10")
        e.insn(f"{w_bb} = v_lshlrev_b32_src0_inline {blk16_w}, 5")
        e.insn(f"{w_go} = v_add_u32 {w_sb}, {w_bb}")
        wg0 = e.tmp(f"mwg0_{tag}"); wg1 = e.tmp(f"mwg1_{tag}")
        e.insn(f"{wg0} = global_load_b128_saddr {w_go}, %win_kv")
        e.insn(f"{wg1} = global_load_b128_saddr {w_go}, %win_kv {{offset = 16}}")
        zw = e.v_mov(0, f"mzw_{tag}")
        own_w = []
        for vec, vt in ((wg0, "0"), (wg1, "1")):
            for j in range(4):
                ej = e.tmp(f"mwe_{tag}_{vt}_{j}"); mj = e.tmp(f"mwm_{tag}_{vt}_{j}")
                e.insn(f"{ej} = slice {vec}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                e.insn(f"{mj} = v_cndmask_b32 {zw}, {ej}, {wrow_ok}")
                own_w.append(mj)
        emit_write_k_xor(own_w, blk16_w, row_ld_w, f"w_{tag}")
        emit_write_v_xor(own_w, blk16_w, off_v, f"w_{tag}")
        e.insn(f"low.br ^st_qk_{tag}")

        # --- COMP NVFP4 LOAD ---
        e.label(f"^st_cmp_{tag}")
        blk16_c, row_ld_c = emit_loader_coords(f"c_{tag}")
        cz_c = e.v_mov(0, f"mczc_{tag}")
        cr_b4 = e.tmp(f"mcrb4_{tag}"); cr_cm = e.tmp(f"mcrcm_{tag}")
        cr_vld = e.tmp(f"mcrvld_{tag}"); cr_sf = e.tmp(f"mcrsf_{tag}")
        e.insn(f"{cr_b4} = v_lshlrev_b32_src0_inline {row_ld_c}, 2")
        e.insn(f"{cr_cm} = ds_bpermute_b32 {cr_b4}, {cid_m}")
        e.insn(f"{cr_vld} = v_cmp_ge_i32 {cr_cm}, {cz_c}")
        e.insn(f"{cr_sf} = v_cndmask_b32 {cz_c}, {cr_cm}, {cr_vld}")
        c_288 = e.v_mov(288, f"mc288_{tag}")
        c_rb = e.tmp(f"mcrb_{tag}"); c_bx8 = e.tmp(f"mcbx8_{tag}")
        c_pko = e.tmp(f"mcpko_{tag}"); c_sfo = e.tmp(f"mcsfo_{tag}")
        e.insn(f"{c_rb} = v_mul_lo_u32 {cr_sf}, {c_288}")
        e.insn(f"{c_bx8} = v_lshlrev_b32_src0_inline {blk16_c}, 3")
        e.insn(f"{c_pko} = v_add_u32 {c_rb}, {c_bx8}")
        e.insn(f"{c_sfo} = v_add_u32 {c_rb}, {blk16_c}")
        pk64 = e.tmp(f"mpk64_{tag}"); sf8r = e.tmp(f"msf8r_{tag}"); sf8 = e.tmp(f"msf8_{tag}")
        e.insn(f"{pk64} = global_load_b64_saddr {c_pko}, %comp_kv")
        e.insn(f"{sf8r} = global_load_u8_saddr {c_sfo}, %comp_kv {{offset = 256}}")
        e.insn(f"{sf8} = v_cndmask_b32 {cz_c}, {sf8r}, {cr_vld}")
        pk_lo = e.tmp(f"mpklo_{tag}"); pk_hi = e.tmp(f"mpkhi_{tag}")
        e.insn(f"{pk_lo} = slice {pk64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{pk_hi} = slice {pk64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")

        vc_7f = e.v_mov(0x7F, f"mv7f_{tag}"); vc_78 = e.v_mov(0x78, f"mv78_{tag}")
        vc_3c = e.v_mov(0x3C000000, f"mv3c_{tag}"); vc_i512 = e.v_mov(f32_u32(1.0 / 512.0), f"mvi512_{tag}")
        vc_7fff = e.v_mov(0x7FFF, f"mv7fff_{tag}")
        vc_07 = e.v_mov(0x07070707, f"mv07_{tag}"); vc_08 = e.v_mov(0x08080808, f"mv08_{tag}")
        vh_hi, vh_lo, vl_hi, vl_lo, vsgn = e.build_nvfp4_e4m3_tables(
            sf8, vc_7f, vc_78, vc_3c, vc_i512, vc_7fff, f"mcv_{tag}"
        )
        vc_s0 = e.v_mov(0x05010400, f"mvs0_{tag}"); vc_s1 = e.v_mov(0x07030602, f"mvs1_{tag}")
        cu0 = e.unpack_nvfp4_8_to_bf16x2(pk_lo, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07, vc_08, vc_s0, vc_s1, f"mcu0_{tag}")
        cu1 = e.unpack_nvfp4_8_to_bf16x2(pk_hi, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07, vc_08, vc_s0, vc_s1, f"mcu1_{tag}")
        own_c = []
        for x in cu0 + cu1:
            xm = e.tmp(f"mcxm_{tag}")
            e.insn(f"{xm} = v_cndmask_b32 {cz_c}, {x}, {cr_vld}")
            own_c.append(xm)
        emit_write_k_xor(own_c, blk16_c, row_ld_c, f"c_{tag}")
        emit_write_v_xor(own_c, blk16_c, off_v, f"c_{tag}")
        e.insn(f"low.br ^st_qk_{tag}")

        # --- BARRIER: publishes s_k_xor & s_v_xor[sub] ---
        e.label(f"^st_qk_{tag}")
        e.insn("s_barrier")
        e.insn("low.schedule.phase")

        # QK^T WMMA reading s_k_xor @ OFF_K (16B-XOR swizzled, 1.00x bank-conflict-free!)
        # r_base = %lds_base + (l16 << 10) + dw (d_grp * 256)
        # For p=0..3: di=p uses {offset=OFF_K}, di=p+4 uses {offset=OFF_K+128}!
        l16_qk = get_lane16(f"ml16qk_{tag}")
        r_swz_q = e.tmp(f"mrswzq_{tag}"); l16_1k = e.tmp(f"ml161k_{tag}")
        rb0 = e.tmp(f"mrb0_{tag}"); r_base = e.tmp(f"mrb_{tag}")
        e.insn(f"{r_swz_q} = v_and_b32_src0_inline {l16_qk}, 7")
        e.insn(f"{l16_1k} = v_lshlrev_b32_src0_inline {l16_qk}, 10")
        e.insn(f"{rb0} = v_add_u32 %lds_base, {l16_1k}")
        e.insn(f"{r_base} = v_add_u32 {rb0}, {e.v_mov_copy(dw_s, f'mdwv_{tag}')}")
        ka_pairs = []
        for p in range(4):
            cx0 = r_swz_q if p == 0 else e.tmp(f"mqcx0_{tag}_{p}")
            if p > 0:
                e.insn(f"{cx0} = v_xor_b32_src0_inline {r_swz_q}, {p * 2}")
            cx1 = e.tmp(f"mqcx1_{tag}_{p}")
            e.insn(f"{cx1} = v_xor_b32_src0_inline {r_swz_q}, {p * 2 + 1}")
            cb0 = e.tmp(f"mqcb0_{tag}_{p}"); cb1 = e.tmp(f"mqcb1_{tag}_{p}")
            a0 = e.tmp(f"mqa0_{tag}_{p}"); a1 = e.tmp(f"mqa1_{tag}_{p}")
            e.insn(f"{cb0} = v_lshlrev_b32_src0_inline {cx0}, 4")
            e.insn(f"{cb1} = v_lshlrev_b32_src0_inline {cx1}, 4")
            e.insn(f"{a0} = v_add_u32 {r_base}, {cb0}")
            e.insn(f"{a1} = v_add_u32 {r_base}, {cb1}")
            ka_pairs.append((a0, a1))

        s_ev = e.zero_acc8(f"mqkev_{tag}")
        s_od = e.zero_acc8(f"mqkod_{tag}")
        e.insn("s_setprio {priority = 1}")
        for di in range(8):
            a0, a1 = ka_pairs[di & 3]
            off_k = OFF_K + (128 if di >= 4 else 0)
            k0 = e.tmp(f"mk0_{tag}_{di}"); k1 = e.tmp(f"mk1_{tag}_{di}"); kf = e.tmp(f"mkf_{tag}_{di}")
            e.insn(f"{k0} = ds_read_b128 {a0} {{offset = {off_k}}}")
            e.insn(f"{k1} = ds_read_b128 {a1} {{offset = {off_k}}}")
            e.insn(f"{kf} = concat({k0}, {k1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            si = e.tmp(f"mqksi_{tag}_{di}"); so = e.tmp(f"mqkso_{tag}_{di}")
            if (di & 1) == 0:
                e.insn(f"{si} = copy {s_ev} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
                e.insn(f"{so} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {kf}, {si}")
                s_ev = so
            else:
                e.insn(f"{si} = copy {s_od} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
                e.insn(f"{so} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {kf}, {si}")
                s_od = so
        e.insn("s_setprio {priority = 0}")

        # Write s_s @ OFF_S (NON-ALIASED with s_k_xor -> ZERO barrier!)
        l16_s = get_lane16(f"ml16s_{tag}"); lh_s = get_lhalf(f"mlhs_{tag}")
        ss_wb_s = e.tmp(f"msswbs_{tag}")
        e.insn(f"{ss_wb_s} = s_mul_i32 {w_s}, {s_1024}")
        lh_64 = e.tmp(f"mlh64_{tag}"); l16_4 = e.tmp(f"ml164_{tag}")
        sw0 = e.tmp(f"msw0_{tag}"); sw1 = e.tmp(f"msw1_{tag}")
        sw2 = e.tmp(f"msw2_{tag}"); sw_ad = e.tmp(f"mswad_{tag}")
        e.insn(f"{lh_64} = v_lshlrev_b32_src0_inline {lh_s}, 6")
        e.insn(f"{l16_4} = v_lshlrev_b32_src0_inline {l16_s}, 2")
        e.insn(f"{sw0} = v_add_u32 {e.v_mov_copy(ss_wb_s, f'msswbv_{tag}')}, {lh_64}")
        e.insn(f"{sw1} = v_add_u32 {sw0}, {l16_4}")
        e.insn(f"{sw2} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'moffs_{tag}')}")
        e.insn(f"{sw_ad} = v_add_u32 {sw2}, {sw1}")
        for e_i in range(8):
            se0 = e.tmp(f"mse0_{tag}_{e_i}"); se1 = e.tmp(f"mse1_{tag}_{e_i}"); se = e.tmp(f"mse_{tag}_{e_i}")
            e.insn(f"{se0} = slice {s_ev}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se1} = slice {s_od}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se} = v_add_f32 {se0}, {se1}")
            off_s = f" {{offset = {e_i * 128}}}" if e_i else ""
            e.insn(f"ds_write_b32 {sw_ad}, {se}{off_s}")

        # --- BARRIER: publishes s_s AND finishes all QK reads of s_k_xor! ---
        e.insn("s_barrier")
        e.insn("low.schedule.phase")

        # Reduce 4 d_grp partials into registers (sc_hp0, sc_hp1) -> ZERO s_scores32 LDS!
        k_ok = e.tmp(f"mkok_{tag}")
        e.insn(f"{k_ok} = v_cmp_ge_i32 {cid_m}, {e.v_mov(0, f'mzkok_{tag}')}")
        mg_4k_s = e.tmp(f"mmg4k_{tag}")
        e.insn(f"{mg_4k_s} = s_lshl_b32 {m_grp_s}, {s_12}")
        sr_b0 = e.tmp(f"msrb0_{tag}"); sr_base = e.tmp(f"msrb_{tag}")
        e.insn(f"{sr_b0} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'moffs2_{tag}')}")
        e.insn(f"{sr_base} = v_add_u32 {sr_b0}, {e.v_mov_copy(mg_4k_s, f'mmg4kv_{tag}')}")
        sc_l2e_v2 = e.v_mov_copy(scale_log2e_s, f"mscl2e_{tag}")

        sr_ads = []
        for hp in range(2):
            hl_s = e.tmp(f"mhls_{tag}_{hp}"); hl_v = e.tmp(f"mhlv_{tag}_{hp}")
            e.insn(f"{hl_s} = s_lshl_b32 {d_grp_s}, {s_2}")
            if hp == 1:
                hl_hp = e.tmp(f"mhlhp_{tag}_{hp}")
                e.insn(f"{hl_hp} = s_or_b32 {hl_s}, {s_2}")
                hl_sv = e.v_mov_copy(hl_hp, f"mhlsv_{tag}_{hp}")
            else:
                hl_sv = e.v_mov_copy(hl_s, f"mhlsv_{tag}_{hp}")
            e.insn(f"{hl_v} = v_or_b32 {hl_sv}, {lh_s}")
            hl_64 = e.tmp(f"mhl64_{tag}_{hp}"); sr0 = e.tmp(f"msr0_{tag}_{hp}"); sr_ad = e.tmp(f"msrad_{tag}_{hp}")
            e.insn(f"{hl_64} = v_lshlrev_b32_src0_inline {hl_v}, 6")
            e.insn(f"{sr0} = v_add_u32 {sr_base}, {hl_64}")
            e.insn(f"{sr_ad} = v_add_u32 {sr0}, {l16_4}")
            sr_ads.append(sr_ad)

        # Burst all 8 ds_read_b32 up front -> auto s_clause!
        sds = []
        for hp in range(2):
            s0 = e.tmp(f"msd0_{tag}_{hp}"); s1 = e.tmp(f"msd1_{tag}_{hp}")
            s2 = e.tmp(f"msd2_{tag}_{hp}"); s3 = e.tmp(f"msd3_{tag}_{hp}")
            e.insn(f"{s0} = ds_read_b32 {sr_ads[hp]}")
            e.insn(f"{s1} = ds_read_b32 {sr_ads[hp]} {{offset = 1024}}")
            e.insn(f"{s2} = ds_read_b32 {sr_ads[hp]} {{offset = 2048}}")
            e.insn(f"{s3} = ds_read_b32 {sr_ads[hp]} {{offset = 3072}}")
            sds.append((s0, s1, s2, s3))

        sc_out = []
        for hp in range(2):
            s0, s1, s2, s3 = sds[hp]
            sa01 = e.tmp(f"msa01_{tag}_{hp}"); sa23 = e.tmp(f"msa23_{tag}_{hp}"); ssum = e.tmp(f"mssum_{tag}_{hp}")
            e.insn(f"{sa01} = v_add_f32 {s0}, {s1}")
            e.insn(f"{sa23} = v_add_f32 {s2}, {s3}")
            e.insn(f"{ssum} = v_add_f32 {sa01}, {sa23}")
            scrw = e.tmp(f"mscrw_{tag}_{hp}"); scv = e.tmp(f"mscv_{tag}_{hp}")
            e.insn(f"{scrw} = v_mul_f32 {ssum}, {sc_l2e_v2}")
            e.insn(f"{scv} = v_cndmask_b32 {c_ninf_s}, {scrw}, {k_ok}")
            sc_out.append(scv)
        e.insn(f"low.br ^st_done_{tag}({sc_out[0]}: reg<amdgpu.vgpr>, {sc_out[1]}: reg<amdgpu.vgpr>)")

        sc0_p = f"%sc_{tag}_0"; sc1_p = f"%sc_{tag}_1"
        e.label(f"^st_done_{tag}({sc0_p}: reg<amdgpu.vgpr>, {sc1_p}: reg<amdgpu.vgpr>)")
        return sc0_p, sc1_p

    # =========================================================================
    # MAIN PAIRED TILE LOOP (B_K = 32 keys/iter, 6 barriers/32 keys!)
    # =========================================================================
    loop_params = (
        ["%tile_p: reg<amdgpu.sgpr>",
         "%m_hp0: reg<amdgpu.vgpr>", "%l_hp0: reg<amdgpu.vgpr>",
         "%m_hp1: reg<amdgpu.vgpr>", "%l_hp1: reg<amdgpu.vgpr>"]
        + [f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.label(f"^m_loop({', '.join(loop_params)})")
    more_t = e.tmp("mmoret")
    e.insn(f"{more_t} = s_cmp_lt_u32 %tile_p, {total_tiles_s}")
    e.insn(f"low.cond_br {more_t}, ^m_body, ^m_epilogue : reg<amdgpu.scc>")

    e.label("^m_body")
    tile1_s = e.tmp("mtile1")
    e.insn(f"{tile1_s} = s_add_u32 %tile_p, {s_1}")

    # Pre-scan BOTH sub-tiles (0 barriers, 0 LDS!)
    sv0_s, cid0_m = emit_prescan("%tile_p", "s0")
    sv1_s, cid1_m = emit_prescan(tile1_s, "s1")
    any_pair_s = e.tmp("manyp"); has_pair = e.tmp("mhasp")
    e.insn(f"{any_pair_s} = s_or_b32 {sv0_s}, {sv1_s}")
    e.insn(f"{has_pair} = s_cmp_lg_i32 {any_pair_s}, {s_0}")
    e.insn(f"low.cond_br {has_pair}, ^m_run_pair, ^m_skip : reg<amdgpu.scc>")

    e.label("^m_run_pair")
    # Sub-tile 0: Load K+V0 -> BAR#1 -> QK0 -> write s_s -> BAR#2 -> Red0 -> (sc0_hp0, sc0_hp1)
    sc0_hp0, sc0_hp1 = emit_subtile_load_qk_red("%tile_p", sv0_s, cid0_m, OFF_V0, "t0")
    # Sub-tile 1: Load K+V1 (s_k_xor already dead after BAR#2!) -> BAR#3 -> QK1 -> write s_s -> BAR#4 -> Red1 -> (sc1_hp0, sc1_hp1)
    sc1_hp0, sc1_hp1 = emit_subtile_load_qk_red(tile1_s, sv1_s, cid1_m, OFF_V1, "t1")

    # =========================================================================
    # FUSED 32-KEY DUAL-HEAD REGISTER SOFTMAX (ZERO s_m/s_l/s_scores32 LDS!)
    #   Writes s_p32 @ OFF_P (32768) & s_alpha @ OFF_ALPHA (37888) â€” s_k_xor is DEAD!
    # =========================================================================
    e.insn("low.schedule.phase")
    l16_sm = get_lane16("ml16sm"); lh_sm = get_lhalf("mlhsm")
    c_zp = e.v_mov(0, "mzp")
    c_7fff_p = e.v_mov(0x7FFF, "mc7fp")
    c_80_v = e.v_mov(P32_ROW_STRIDE, "mc80p")
    l16_2 = e.tmp("ml162")
    e.insn(f"{l16_2} = v_lshlrev_b32_src0_inline {l16_sm}, 1")
    s_00010001 = e.s_mov(0x00010001, "msm01")
    sm_pair = e.tmp("msmpair")
    e.insn(f"{sm_pair} = concat({s_00010001}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")

    k0_ok_sm = e.tmp("mk0oksm"); k1_ok_sm = e.tmp("mk1oksm")
    e.insn(f"{k0_ok_sm} = v_cmp_ge_i32 {cid0_m}, {c_zp}")
    e.insn(f"{k1_ok_sm} = v_cmp_ge_i32 {cid1_m}, {c_zp}")

    sc0s = [sc0_hp0, sc0_hp1]
    sc1s = [sc1_hp0, sc1_hp1]
    old_ms = ["%m_hp0", "%m_hp1"]
    old_ls = ["%l_hp0", "%l_hp1"]

    # Step A: Interleaved max(sc0, sc1) + 16-lane DPP max reduction for hp=0 & hp=1
    tm4s = []
    for hp in range(2):
        tm0 = e.tmp(f"mtm0_{hp}")
        tm1 = e.tmp(f"mtm1_{hp}"); tm2 = e.tmp(f"mtm2_{hp}"); tm3 = e.tmp(f"mtm3_{hp}"); tm4 = e.tmp(f"mtm4_{hp}")
        e.insn(f"{tm0} = v_max_f32 {sc0s[hp]}, {sc1s[hp]}")
        e.insn(f"{tm1} = v_max_f32_dpp16 {tm0}, {tm0} {{dpp_ctrl = 353}}")
        e.insn(f"{tm2} = v_max_f32_dpp16 {tm1}, {tm1} {{dpp_ctrl = 354}}")
        e.insn(f"{tm3} = v_max_f32_dpp16 {tm2}, {tm2} {{dpp_ctrl = 356}}")
        e.insn(f"{tm4} = v_max_f32_dpp16 {tm3}, {tm3} {{dpp_ctrl = 360}}")
        tm4s.append(tm4)

    new_ms = []; mdiffs = []; p0diffs = []; p1diffs = []
    for hp in range(2):
        nm = e.tmp(f"mnewm_{hp}"); md = e.tmp(f"mmdiff_{hp}")
        pd0 = e.tmp(f"mp0d_{hp}"); pd1 = e.tmp(f"mp1d_{hp}")
        e.insn(f"{nm} = v_max_f32 {old_ms[hp]}, {tm4s[hp]}")
        e.insn(f"{md} = v_sub_f32 {old_ms[hp]}, {nm}")
        e.insn(f"{pd0} = v_sub_f32 {sc0s[hp]}, {nm}")
        e.insn(f"{pd1} = v_sub_f32 {sc1s[hp]}, {nm}")
        new_ms.append(nm); mdiffs.append(md); p0diffs.append(pd0); p1diffs.append(pd1)

    alphas = []; p0_vs = []; p1_vs = []
    for hp in range(2):
        al = e.tmp(f"malph_{hp}"); pe0 = e.tmp(f"mp0e_{hp}"); pe1 = e.tmp(f"mp1e_{hp}")
        pv0 = e.tmp(f"mp0v_{hp}"); pv1 = e.tmp(f"mp1v_{hp}")
        e.insn(f"{al} = v_exp_f32 {mdiffs[hp]}")
        e.insn(f"{pe0} = v_exp_f32 {p0diffs[hp]}")
        e.insn(f"{pe1} = v_exp_f32 {p1diffs[hp]}")
        e.insn(f"{pv0} = v_cndmask_b32 {c_zp}, {pe0}, {k0_ok_sm}")
        e.insn(f"{pv1} = v_cndmask_b32 {c_zp}, {pe1}, {k1_ok_sm}")
        alphas.append(al); p0_vs.append(pv0); p1_vs.append(pv1)

    new_ls = []; sh_ads = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        ps01 = e.tmp(f"mps01_{hp}")
        la1 = e.tmp(f"mla1_{hp}"); la2 = e.tmp(f"mla2_{hp}"); la3 = e.tmp(f"mla3_{hp}"); la4 = e.tmp(f"mla4_{hp}")
        e.insn(f"{ps01} = v_add_f32 {p0_vs[hp]}, {p1_vs[hp]}")
        e.insn(f"{la1} = v_add_f32_dpp16 {ps01}, {ps01} {{dpp_ctrl = 353}}")
        e.insn(f"{la2} = v_add_f32_dpp16 {la1}, {la1} {{dpp_ctrl = 354}}")
        e.insn(f"{la3} = v_add_f32_dpp16 {la2}, {la2} {{dpp_ctrl = 356}}")
        e.insn(f"{la4} = v_add_f32_dpp16 {la3}, {la3} {{dpp_ctrl = 360}}")
        nl = e.tmp(f"mnewl_{hp}")
        e.insn(f"{nl} = v_fma_f32 {old_ls[hp]}, {alphas[hp]}, {la4}")
        new_ls.append(nl)

        sh_v = e.tmp(f"mshsm_{hp}"); sh_o = e.tmp(f"mshsmo_{hp}"); sh_ad = e.tmp(f"mshsma_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mshsmbs_{hp}')}, {lh_sm}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sh_ad} = v_add_u32 %lds_base, {sh_o}")
        sh_ads.append(sh_ad)

        p0_rn = e.f32_to_bf16_rne_u32(p0_vs[hp], c_7fff_p)
        p1_rn = e.f32_to_bf16_rne_u32(p1_vs[hp], c_7fff_p)
        p0_bf = e.tmp(f"mp0bf_{hp}"); p1_bf = e.tmp(f"mp1bf_{hp}")
        e.insn(f"{p0_bf} = v_lshrrev_b32_src0_inline {p0_rn}, 16")
        e.insn(f"{p1_bf} = v_lshrrev_b32_src0_inline {p1_rn}, 16")
        sp_r = e.tmp(f"mspr_{hp}"); sp_o = e.tmp(f"mspo_{hp}"); sp_ad = e.tmp(f"mspad_{hp}")
        e.insn(f"{sp_r} = v_mul_lo_u32 {sh_v}, {c_80_v}")
        e.insn(f"{sp_o} = v_add_u32 {sp_r}, {l16_2}")
        e.insn(f"{sp_ad} = v_add_u32 %lds_base, {sp_o}")
        e.insn(f"ds_write_b16 {sp_ad}, {p0_bf} {{offset = {OFF_P}}}")
        e.insn(f"ds_write_b16 {sp_ad}, {p1_bf} {{offset = {OFF_P + 32}}}")

    # Only s_alpha[64] needs LDS publish (m_hp & l_hp stay in VGPRs!)
    ex_sm = e.tmp("mexsm_b"); ex_smc = e.tmp("mexsmc_b")
    e.insn(f"{ex_sm}, {ex_smc} = s_and_saveexec_b64 {sm_pair}")
    e.insn(f"ds_write_b32 {sh_ads[0]}, {alphas[0]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {sh_ads[1]}, {alphas[1]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {ex_sm}")

    # =========================================================================
    # BARRIER #5: Publishes s_p32 & s_alpha!
    # =========================================================================
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # =========================================================================
    # STAGE 3: SINGLE Rescale + Back-to-Back PV0 + PV1!
    # =========================================================================
    lh_pv = get_lhalf("mlhpv")
    mh0_v = e.v_mov_copy(mh0_s, "mmh0va")
    al_lh = e.tmp("mallh"); al_off = e.tmp("maloff"); al_ad = e.tmp("malad")
    e.insn(f"{al_lh} = v_add_u32 {mh0_v}, {lh_pv}")
    e.insn(f"{al_off} = v_lshlrev_b32_src0_inline {al_lh}, 2")
    e.insn(f"{al_ad} = v_add_u32 %lds_base, {al_off}")
    al_vs = []
    for e_i in range(8):
        ae = e.tmp(f"malv{e_i}")
        e.insn(f"{ae} = ds_read_b32 {al_ad} {{offset = {OFF_ALPHA + e_i * 8}}}")
        al_vs.append(ae)

    c_1f_al = e.v_mov(0x3F800000, "mc1fal")
    al_diff = e.tmp("mald0")
    e.insn(f"{al_diff} = v_xor_b32 {al_vs[0]}, {c_1f_al}")
    for e_i in range(1, 8):
        dx = e.tmp(f"maldx{e_i}"); do = e.tmp(f"maldo{e_i}")
        e.insn(f"{dx} = v_xor_b32 {al_vs[e_i]}, {c_1f_al}")
        e.insn(f"{do} = v_or_b32 {al_diff}, {dx}")
        al_diff = do
    need_rs_m = e.tmp("mnrsm"); need_rs_lo = e.tmp("mnrslo"); need_rs_s = e.tmp("mnrss")
    e.insn(f"{need_rs_m} = v_cmp_ne_i32 {al_diff}, {e.v_mov(0, 'mznrs')}")
    e.insn(f"{need_rs_lo} = slice {need_rs_m}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{need_rs_s} = s_cmp_lg_i32 {need_rs_lo}, {s_0}")
    e.insn(f"low.cond_br {need_rs_s}, ^m_do_rs, ^m_skip_rs : reg<amdgpu.scc>")

    e.label("^m_do_rs")
    o_rs = []
    for di in range(8):
        e.insn("low.schedule.phase")
        els = []
        for e_i in range(8):
            oe = e.tmp(f"moe{di}_{e_i}"); sc_o = e.tmp(f"mos{di}_{e_i}")
            e.insn(f"{oe} = slice %o_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{sc_o} = v_mul_f32 {oe}, {al_vs[e_i]}")
            els.append(sc_o)
        oc = e.tmp(f"mocr{di}")
        e.insn(f"{oc} = concat({', '.join(els)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        o_rs.append(oc)
    e.insn(f"low.br ^m_pv_go({', '.join(f'{o_rs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

    e.label("^m_skip_rs")
    e.insn(f"low.br ^m_pv_go({', '.join(f'%o_acc{i}: reg<amdgpu.vgpr x8>' for i in range(8))})")

    e.label("^m_pv_go(" + ", ".join(f"%o_r{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    # Shared PV address setup (reused for BOTH PV0 @ OFF_V0=0 and PV1 @ OFF_V1=16384!)
    e.insn("low.schedule.phase")
    l16_pv = get_lane16("ml16pv")
    c_80_pv = e.v_mov(P32_ROW_STRIDE, "mc80pv")
    pm_row = e.tmp("mpmrow"); pm_o = e.tmp("mpmo"); pm_ad = e.tmp("mpmad")
    e.insn(f"{pm_row} = v_add_u32 {mh0_v}, {l16_pv}")
    e.insn(f"{pm_o} = v_mul_lo_u32 {pm_row}, {c_80_pv}")
    e.insn(f"{pm_ad} = v_add_u32 %lds_base, {pm_o}")

    v_swz_s = e.tmp("mvswzs"); v_swz = e.tmp("mvswz"); l16_64 = e.tmp("ml1664")
    e.insn(f"{v_swz_s} = v_lshrrev_b32_src0_inline {l16_pv}, 1")
    e.insn(f"{v_swz} = v_and_b32_src0_inline {v_swz_s}, 3")
    e.insn(f"{l16_64} = v_lshlrev_b32_src0_inline {l16_pv}, 6")
    dg_bo_s = e.tmp("mdgbos")
    # d_grp * 4 * 1024 = d_grp << 12!
    e.insn(f"{dg_bo_s} = s_lshl_b32 {d_grp_s}, {s_12}")
    vb_0 = e.tmp("mvb0"); vb_base = e.tmp("mvbb")
    e.insn(f"{vb_0} = v_add_u32 %lds_base, {e.v_mov_copy(dg_bo_s, 'mdgbov')}")
    e.insn(f"{vb_base} = v_add_u32 {vb_0}, {l16_64}")
    va_cols = []
    for k in range(4):
        cx = v_swz if k == 0 else e.tmp(f"mvcx{k}")
        if k > 0:
            e.insn(f"{cx} = v_xor_b32_src0_inline {v_swz}, {k}")
        cb = e.tmp(f"mvcb{k}"); va = e.tmp(f"mvca{k}")
        e.insn(f"{cb} = v_lshlrev_b32_src0_inline {cx}, 4")
        e.insn(f"{va} = v_add_u32 {vb_base}, {cb}")
        va_cols.append(va)

    def emit_pv_pass(o_in, sv_s, p_off, v_base_off, tag):
        sv_ok = e.tmp(f"mpvok_{tag}")
        e.insn(f"{sv_ok} = s_cmp_lg_i32 {sv_s}, {s_0}")
        e.insn(f"low.cond_br {sv_ok}, ^mpv_do_{tag}, ^mpv_sk_{tag} : reg<amdgpu.scc>")

        e.label(f"^mpv_do_{tag}")
        e.insn("low.schedule.phase")
        pf0 = e.tmp(f"mpf0_{tag}"); pf1 = e.tmp(f"mpf1_{tag}"); pf = e.tmp(f"mpf_{tag}")
        e.insn(f"{pf0} = ds_read_b128 {pm_ad} {{offset = {p_off}}}")
        e.insn(f"{pf1} = ds_read_b128 {pm_ad} {{offset = {p_off + 16}}}")
        e.insn(f"{pf} = concat({pf0}, {pf1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        o_outs = []
        e.insn("s_setprio {priority = 1}")
        for di in range(8):
            blk_off = v_base_off + (di >> 1) * 1024
            blk_s = f" {{offset = {blk_off}}}" if blk_off else ""
            c_idx = (di & 1) << 1
            v0 = e.tmp(f"mv0_{tag}_{di}"); v1 = e.tmp(f"mv1_{tag}_{di}"); vf = e.tmp(f"mvf_{tag}_{di}")
            e.insn(f"{v0} = ds_read_b128 {va_cols[c_idx]}{blk_s}")
            e.insn(f"{v1} = ds_read_b128 {va_cols[c_idx + 1]}{blk_s}")
            e.insn(f"{vf} = concat({v0}, {v1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            oi = e.tmp(f"moi_{tag}_{di}"); oo = e.tmp(f"moo_{tag}_{di}")
            e.insn(f"{oi} = copy {o_in[di]} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
            e.insn(f"{oo} = v_wmma_f32_16x16x16_bf16 {pf}, {vf}, {oi}")
            o_outs.append(oo)
        e.insn("s_setprio {priority = 0}")
        e.insn(f"low.br ^mpv_dn_{tag}({', '.join(f'{o_outs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

        e.label(f"^mpv_sk_{tag}")
        e.insn(f"low.br ^mpv_dn_{tag}({', '.join(f'{o_in[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

        o_res = [f"%opv_{tag}_{i}" for i in range(8)]
        e.label(f"^mpv_dn_{tag}(" + ", ".join(f"{o_res[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
        return o_res

    o_after0 = emit_pv_pass([f"%o_r{i}" for i in range(8)], sv0_s, OFF_P, OFF_V0, "pv0")
    o_after1 = emit_pv_pass(o_after0, sv1_s, OFF_P + 32, OFF_V1, "pv1")

    # =========================================================================
    # BARRIER #6: Protects s_v_xor[0..1] & s_p32 before next pair's Load0!
    # =========================================================================
    e.insn("s_barrier")

    tn_s = e.tmp("mtns")
    e.insn(f"{tn_s} = s_add_u32 %tile_p, {s_2}")
    next_args = (
        [f"{tn_s}: reg<amdgpu.sgpr>",
         f"{new_ms[0]}: reg<amdgpu.vgpr>", f"{new_ls[0]}: reg<amdgpu.vgpr>",
         f"{new_ms[1]}: reg<amdgpu.vgpr>", f"{new_ls[1]}: reg<amdgpu.vgpr>"]
        + [f"{o_after1[i]}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.insn(f"low.br ^m_loop({', '.join(next_args)})")

    e.label("^m_skip")
    ts_s = e.tmp("mtss")
    e.insn(f"{ts_s} = s_add_u32 %tile_p, {s_2}")
    skip_args = (
        [f"{ts_s}: reg<amdgpu.sgpr>",
         "%m_hp0: reg<amdgpu.vgpr>", "%l_hp0: reg<amdgpu.vgpr>",
         "%m_hp1: reg<amdgpu.vgpr>", "%l_hp1: reg<amdgpu.vgpr>"]
        + [f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.insn(f"low.br ^m_loop({', '.join(skip_args)})")

    # =========================================================================
    # EPILOGUE: Publish inv_l from register l_hp0/1 -> s_alpha[64] @ OFF_ALPHA (37888),
    #   then 2 passes x 32 heads in ep_u16[32][528] @ [0, 33792) (disjoint from s_alpha!)
    # =========================================================================
    e.label("^m_epilogue")
    lh_ep = get_lhalf("mlhep")
    s_00010001_e = e.s_mov(0x00010001, "msme01")
    ep_pair = e.tmp("meppair")
    e.insn(f"{ep_pair} = concat({s_00010001_e}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    inv0 = e.tmp("minv0"); inv1 = e.tmp("minv1")
    e.insn(f"{inv0} = v_rcp_f32 %l_hp0")
    e.insn(f"{inv1} = v_rcp_f32 %l_hp1")
    ep_sh_ads = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        sh_v = e.tmp(f"mshep_{hp}"); sh_o = e.tmp(f"mshepo_{hp}"); sh_ad = e.tmp(f"mshepa_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mshepbs_{hp}')}, {lh_ep}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sh_ad} = v_add_u32 %lds_base, {sh_o}")
        ep_sh_ads.append(sh_ad)
    ex_ep = e.tmp("mexep"); ex_epc = e.tmp("mexepc")
    e.insn(f"{ex_ep}, {ex_epc} = s_and_saveexec_b64 {ep_pair}")
    e.insn(f"ds_write_b32 {ep_sh_ads[0]}, {inv0} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {ep_sh_ads[1]}, {inv1} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {ex_ep}")
    e.insn("s_barrier")

    l16_ep = get_lane16("ml16ep")
    c_1056 = e.v_mov(EP_ROW_STRIDE, "mc1056")
    c_7fff_ep = e.v_mov(0x7FFF, "mc7fep")
    mh0_ve = e.v_mov_copy(mh0_s, "mmh0ve")
    ep_hl0 = e.tmp("mephl0"); ep_ao = e.tmp("mepao"); ep_aa = e.tmp("mepaa")
    e.insn(f"{ep_hl0} = v_add_u32 {mh0_ve}, {lh_ep}")
    e.insn(f"{ep_ao} = v_lshlrev_b32_src0_inline {ep_hl0}, 2")
    e.insn(f"{ep_aa} = v_add_u32 %lds_base, {ep_ao}")

    mg_lo1 = e.tmp("mmglo1"); mg_16r = e.tmp("mmg16r")
    e.insn(f"{mg_lo1} = s_and_b32 {m_grp_s}, {s_1}")
    e.insn(f"{mg_16r} = s_mul_i32 {mg_lo1}, {e.s_mov(16 * EP_ROW_STRIDE, 'ms16ep')}")
    ep_dw_v = e.v_mov_copy(dw_s, "mepdwv")
    ep_c0 = e.tmp("mepc0"); ep_c1 = e.tmp("mepc1"); ep_c2 = e.tmp("mepc2")
    ep_c3 = e.tmp("mepc3"); h_in16_rb = e.tmp("mh16r"); h_in16_b = e.tmp("mh16b")
    e.insn(f"{ep_c0} = v_lshlrev_b32_src0_inline {l16_ep}, 1")
    e.insn(f"{ep_c1} = v_add_u32 {ep_c0}, {ep_dw_v}")
    e.insn(f"{ep_c2} = v_add_u32 {ep_c1}, {e.v_mov_copy(mg_16r, 'mmg16rv')}")
    e.insn(f"{ep_c3} = v_add_u32 %lds_base, {ep_c2}")
    e.insn(f"{h_in16_rb} = v_mul_lo_u32 {lh_ep}, {c_1056}")
    e.insn(f"{h_in16_b} = v_add_u32 {ep_c3}, {h_in16_rb}")

    ob_lo = e.tmp("moblo"); ob_hi = e.tmp("mobhi")
    e.insn(f"{ob_lo} = s_mul_i32 %by, %out_stride")
    e.insn(f"{ob_hi} = s_mul_hi_u32 %by, %out_stride")
    ob_bl, ob_bh = e.s_mul_u64_u32(ob_lo, ob_hi, s_2, "mobb")
    out_tok_ptr = e.ptr_add_s_u64("%out_bf16", ob_bl, ob_bh)

    mg_hi1 = e.tmp("mmghi1")
    e.insn(f"{mg_hi1} = s_lshr_b32 {m_grp_s}, {s_1}")

    for hp in range(2):
        if hp > 0:
            e.insn("s_barrier")
        is_hp = e.tmp(f"mishp{hp}")
        e.insn(f"{is_hp} = s_cmp_eq_i32 {mg_hi1}, {s_0 if hp == 0 else s_1}")
        e.insn(f"low.cond_br {is_hp}, ^mep_wr_{hp}, ^mep_rd_{hp} : reg<amdgpu.scc>")
        e.label(f"^mep_wr_{hp}")
        for e_i in range(8):
            inv_e = e.tmp(f"minve{hp}_{e_i}")
            e.insn(f"{inv_e} = ds_read_b32 {ep_aa} {{offset = {OFF_ALPHA + e_i * 8}}}")
            for di in range(8):
                oe = e.tmp(f"mfoe{hp}_{e_i}_{di}"); sc_e = e.tmp(f"mfsc{hp}_{e_i}_{di}")
                e.insn(f"{oe} = slice %o_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                e.insn(f"{sc_e} = v_mul_f32 {oe}, {inv_e}")
                rn_e = e.f32_to_bf16_rne_u32(sc_e, c_7fff_ep)
                bf_e = e.tmp(f"mfbf{hp}_{e_i}_{di}")
                e.insn(f"{bf_e} = v_lshrrev_b32_src0_inline {rn_e}, 16")
                off_w = e_i * 2 * EP_ROW_STRIDE + di * 32
                off_ws = f" {{offset = {off_w}}}" if off_w else ""
                e.insn(f"ds_write_b16 {h_in16_b}, {bf_e}{off_ws}")
        e.insn(f"low.br ^mep_rd_{hp}")
        e.label(f"^mep_rd_{hp}")
        e.insn("s_barrier")

        h_out_b_s = h0_s if hp == 0 else e.tmp(f"mhobs{hp}")
        if hp == 1:
            e.insn(f"{h_out_b_s} = s_add_u32 {h0_s}, {e.s_mov(32, 'ms32ep')}")
        h_out_off_s = e.tmp(f"mhoos{hp}")
        e.insn(f"{h_out_off_s} = s_lshl_b32 {h_out_b_s}, {s_10}")
        dst_ptr = e.ptr_add_s_u64(out_tok_ptr, h_out_off_s)
        for k in range(4):
            idx = "%tid" if k == 0 else e.tmp(f"msidx{hp}_{k}")
            if k > 0:
                e.insn(f"{idx} = v_add_u32 %tid, {e.v_mov(k * 512, f'mc512_{hp}_{k}')}")
            hl = e.tmp(f"mshl{hp}_{k}"); c8 = e.tmp(f"msc8{hp}_{k}")
            e.insn(f"{hl} = v_lshrrev_b32_src0_inline {idx}, 6")
            e.insn(f"{c8} = v_and_b32_src0_inline {idx}, 63")
            lrb = e.tmp(f"mslrb{hp}_{k}"); c8b = e.tmp(f"msc8b{hp}_{k}")
            lrd_o = e.tmp(f"mslro{hp}_{k}"); lrd_a = e.tmp(f"mslra{hp}_{k}")
            e.insn(f"{lrb} = v_mul_lo_u32 {hl}, {c_1056}")
            e.insn(f"{c8b} = v_lshlrev_b32_src0_inline {c8}, 4")
            e.insn(f"{lrd_o} = v_add_u32 {lrb}, {c8b}")
            e.insn(f"{lrd_a} = v_add_u32 %lds_base, {lrd_o}")
            gv = e.tmp(f"msgv{hp}_{k}")
            e.insn(f"{gv} = ds_read_b128 {lrd_a}")
            go_o = e.tmp(f"msgoo{hp}_{k}")
            e.insn(f"{go_o} = v_lshlrev_b32_src0_inline {idx}, 4")
            e.insn(f"global_store_b128_saddr {go_o}, {gv}, {dst_ptr} {{slc = 1, dlc = 1}}")

    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w512 = index.constant 512 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w512, %one, %one) : index")
    e.emit("} launch(%out_bf16: buffer, %q_bf16: buffer, %win_kv: buffer, %comp_kv: buffer, %comp_idxs: buffer, %attn_sink: buffer, %cos_tab: buffer, %sin_tab: buffer, %win_size: i32, %win_is_ring: i32, %win_base_pos: i32, %n_comp_sel: i32, %H: i32, %D: i32, %rope_dim: i32, %start_pos: i32, %scale_bits: i32, %out_stride: i32, %q_stride: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_bf16, %q_bf16, %win_kv, %comp_kv, %comp_idxs, %attn_sink, %cos_tab, %sin_tab, %win_size, %win_is_ring, %win_base_pos, %n_comp_sel, %H, %D, %rope_dim, %start_pos, %scale_bits, %out_stride, %q_stride)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_mqa_v5_bk16_loom(e: Emitter):
    """dsv41_mqa_v4_dual_loom (v3 â€” B_K=32 Paired Dual-Subtile Pure Loom!):
    100% Pure Loom Wave32 MQA v4-Dual Prefill Sparse Attention (H=64, HD=512, fused Q-RoPE rope_dim=-64).
    Beats dsv41_attn_opt.hip::k_sparse_attn_mqa_wmma_v2 AND retires .hip completely!
    Grid: (H/64, T, 1), Block: (512, 1, 1) -> 16 waves: 4 m_grp x 4 d_grp (ALL 64 heads/WG, D_w=128/wave!).
    LDS: 65,536 B EXACT (64.00 KiB -> 2 WGs/WGP on gfx1151 128 KiB WGP LDS!), 100% conflict-free XOR swizzle:
      [    0, 16384): s_v_xor[0][16][256 dw]    (1024 B/blk = <<10, ZERO pad, 1.00x conflict-free PV0!)
      [16384, 32768): s_v_xor[1][16][256 dw]    (1024 B/blk = <<10, ZERO pad, 1.00x conflict-free PV1!)
      [32768, 49152): s_k_xor[16][512 bf16]     (1024 B/row = <<10, ZERO pad, 16B-XOR c^(r&7), 1.00x conflict-free QK!)
        aliased after QK1 (100% disjoint!):
          [32768, 37888): s_p32[64][40 bf16]    (80 B/head, 16B aligned, keys 0..15 @ +0, keys 16..31 @ +32!)
          [37888, 38144): s_alpha[64]           (256 B, also disjoint from ep_u16[32][528] @ [0, 33792)!)
      [49152, 65536): s_s[4][4][256 f32]        (16,384 B, NON-ALIASED with s_k_xor -> ZERO bar between QK & write s_s!)
      m_hp0/1, l_hp0/1, sc0_hp0/1, cid0_m/cid1_m: 100% REGISTER-RESIDENT (0 B LDS, 0 s_scores32, 0 s_cid!)
    Only 6 barriers per 32 keys (vs .hip v2's 10 barriers/32 keys = -40% barriers!) + 1 fused 32-key softmax + 1 rescale!
    """
    name = "dsv41_mqa_v5_bk16_loom"
    wname = f"w_{name}"

    LDS_BYTES = 52736
    OFF_K = 0
    OFF_V0 = 16384
    OFF_S = 33024
    OFF_P = 49408
    OFF_ALPHA = 52480
    V_BLK_STRIDE = 1040    # 260 dw (+4 dw pad -> 4.00x WR floor, 1.00x PV_RD!)
    P32_ROW_STRIDE = 48    # 24 bf16 (16 B aligned, 1.00x PV_RD!)
    EP_ROW_STRIDE = 1056   # 528 bf16 (32 x 1056 = 33,792 B < 52,480 B = OFF_ALPHA!)

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %out_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_idxs: reg<amdgpu.sgpr x2>,")
    e.emit("    %attn_sink: reg<amdgpu.sgpr x2>,")
    e.emit("    %cos_tab: reg<amdgpu.sgpr x2>,")
    e.emit("    %sin_tab: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %win_is_ring: reg<amdgpu.sgpr>,")
    e.emit("    %win_base_pos: reg<amdgpu.sgpr>,")
    e.emit("    %n_comp_sel: reg<amdgpu.sgpr>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %D: reg<amdgpu.sgpr>,")
    e.emit("    %rope_dim: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %scale_bits: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>,")
    e.emit("    %q_stride: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    s_0 = e.s_mov(0, "ms0"); s_1 = e.s_mov(1, "ms1"); s_2 = e.s_mov(2, "ms2")
    s_3 = e.s_mov(3, "ms3"); s_4 = e.s_mov(4, "ms4"); s_5 = e.s_mov(5, "ms5")
    s_6 = e.s_mov(6, "ms6"); s_8 = e.s_mov(8, "ms8")
    s_10 = e.s_mov(10, "ms10"); s_12 = e.s_mov(12, "ms12")
    s_15 = e.s_mov(15, "ms15"); s_16 = e.s_mov(16, "ms16")
    s_1024 = e.s_mov(1024, "ms1k")
    s_4160 = e.s_mov(4 * V_BLK_STRIDE, "ms4160")
    s_id0 = e.s_mov(0x76543210, "msid0")
    s_id1 = e.s_mov(0xFEDCBA98, "msid1")

    w_v = e.tmp("mwv"); w_s = e.tmp("mws")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")

    # 4 m_grp x 4 d_grp = 16 waves (ALL 64 heads in 1 WG, D_w = 128 BF16 = 256 B per wave!)
    m_grp_s = e.tmp("mmg"); d_grp_s = e.tmp("mdg")
    e.insn(f"{m_grp_s} = s_lshr_b32 {w_s}, {s_2}")
    e.insn(f"{d_grp_s} = s_and_b32 {w_s}, {s_3}")
    h0_s = e.tmp("mh0"); mh0_s = e.tmp("mmh0"); dw_s = e.tmp("mdw")
    e.insn(f"{h0_s} = s_lshl_b32 %bx, {s_6}")
    e.insn(f"{mh0_s} = s_lshl_b32 {m_grp_s}, {s_4}")
    e.insn(f"{dw_s} = s_lshl_b32 {d_grp_s}, {s_8}")  # d_grp * 256 bytes

    def get_lane16(tag="ml16"):
        r = e.tmp(tag); e.insn(f"{r} = v_and_b32_src0_inline %tid, 15"); return r
    def get_lhalf(tag="mlh"):
        t = e.tmp(f"{tag}t"); r = e.tmp(tag)
        e.insn(f"{t} = v_lshrrev_b32_src0_inline %tid, 4")
        e.insn(f"{r} = v_and_b32_src0_inline {t}, 1")
        return r

    pos_s = e.tmp("mpos")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")

    # 1. Load Q[16x128] via NT loads ({slc=1, dlc=1}) into q_reg[0..7] (64 VGPRs)
    #    + optional fused in-register forward Q-RoPE on d_grp == 3, di = 4..7 when rope_dim == -64!
    qb_lo = e.tmp("mqbl"); qb_hi = e.tmp("mqbh")
    e.insn(f"{qb_lo} = s_mul_i32 %by, %q_stride")
    e.insn(f"{qb_hi} = s_mul_hi_u32 %by, %q_stride")
    qb_bl, qb_bh = e.s_mul_u64_u32(qb_lo, qb_hi, s_2, "mqbb")
    q_tok_ptr = e.ptr_add_s_u64("%q_bf16", qb_bl, qb_bh)
    hm_s = e.tmp("mhms"); hm_b_s = e.tmp("mhmbs"); hm_bd_s = e.tmp("mhmbds")
    e.insn(f"{hm_s} = s_add_u32 {h0_s}, {mh0_s}")
    e.insn(f"{hm_b_s} = s_lshl_b32 {hm_s}, {s_10}")
    e.insn(f"{hm_bd_s} = s_add_u32 {hm_b_s}, {dw_s}")
    q_wg_ptr = e.ptr_add_s_u64(q_tok_ptr, hm_bd_s)

    l16_i = get_lane16("ml16i")
    l16_x1024 = e.tmp("ml16k")
    e.insn(f"{l16_x1024} = v_lshlrev_b32_src0_inline {l16_i}, 10")
    q_raw = []
    for di in range(8):
        q0 = e.tmp(f"mq0_{di}"); q1 = e.tmp(f"mq1_{di}"); qf = e.tmp(f"mqf_{di}")
        e.insn(f"{q0} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32}, slc = 1, dlc = 1}}")
        e.insn(f"{q1} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32 + 16}, slc = 1, dlc = 1}}")
        e.insn(f"{qf} = concat({q0}, {q1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        q_raw.append(qf)

    # Fused forward Q-RoPE (rope_dim == -64 && d_grp == 3 -> rotate q_raw[4..7]!)
    is_dg3 = e.tmp("misdg3")
    e.insn(f"{is_dg3} = s_cmp_eq_i32 {d_grp_s}, {s_3}")
    e.insn(f"low.cond_br {is_dg3}, ^mq_chk_rope, ^mq_no_rope : reg<amdgpu.scc>")
    e.label("^mq_chk_rope")
    is_qr = e.tmp("misqr")
    e.insn(f"{is_qr} = s_cmp_eq_i32 %rope_dim, {e.s_mov(-64, 'msm64')}")
    e.insn(f"low.cond_br {is_qr}, ^mq_do_rope, ^mq_no_rope : reg<amdgpu.scc>")

    e.label("^mq_do_rope")
    rp_off = e.tmp("mrpo"); rp_hi = e.tmp("mrph")
    e.insn(f"{rp_off} = s_mul_i32 {pos_s}, {e.s_mov(128, 'ms128r')}")
    e.insn(f"{rp_hi} = s_mul_hi_u32 {pos_s}, {e.s_mov(128, 'ms128rh')}")
    cos_p = e.ptr_add_s_u64("%cos_tab", rp_off, rp_hi)
    sin_p = e.ptr_add_s_u64("%sin_tab", rp_off, rp_hi)
    zv_r = e.v_mov(0, "mzvr")
    c_7fff_r = e.v_mov(0x7FFF, "mc7fr")
    c_bsel_r = e.v_mov(0x07060302, "mcbsr")
    c_hi_mask = e.v_mov(0xFFFF0000, "mchmr")
    c_sgn_r = e.v_mov(0x80000000, "mcsgnr")
    q_rot = []
    for di in range(4, 8):
        e.insn("low.schedule.phase")
        p_base = (di - 4) * 8
        els_r = []
        for k in range(8):
            pr = e.tmp(f"mpr_{di}_{k}")
            e.insn(f"{pr} = slice {q_raw[di]}[{k}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            cs_r = e.tmp(f"mcsr_{di}_{k}"); sn_r = e.tmp(f"msnr_{di}_{k}")
            bo = (p_base + k) * 4
            bo_s = f" {{offset = {bo}}}" if bo else ""
            e.insn(f"{cs_r} = global_load_b32_saddr {zv_r}, {cos_p}{bo_s}")
            e.insn(f"{sn_r} = global_load_b32_saddr {zv_r}, {sin_p}{bo_s}")
            v0_r = e.tmp(f"mv0_{di}_{k}"); v1_r = e.tmp(f"mv1_{di}_{k}")
            e.insn(f"{v0_r} = v_lshlrev_b32_src0_inline {pr}, 16")
            e.insn(f"{v1_r} = v_and_b32 {pr}, {c_hi_mask}")
            t0 = e.tmp(f"mrt0_{di}_{k}"); r0 = e.tmp(f"mrr0_{di}_{k}")
            t1 = e.tmp(f"mrt1_{di}_{k}"); r1 = e.tmp(f"mrr1_{di}_{k}")
            n_sn = e.tmp(f"mnsn_{di}_{k}")
            e.insn(f"{n_sn} = v_xor_b32 {sn_r}, {c_sgn_r}")
            e.insn(f"{t0} = v_mul_f32 {v0_r}, {cs_r}")
            e.insn(f"{r0} = v_fma_f32 {v1_r}, {n_sn}, {t0}")
            e.insn(f"{t1} = v_mul_f32 {v0_r}, {sn_r}")
            e.insn(f"{r1} = v_fma_f32 {v1_r}, {cs_r}, {t1}")
            rn0 = e.f32_to_bf16_rne_u32(r0, c_7fff_r)
            rn1 = e.f32_to_bf16_rne_u32(r1, c_7fff_r)
            pk = e.tmp(f"mrpk_{di}_{k}")
            e.insn(f"{pk} = v_perm_b32 {rn1}, {rn0}, {c_bsel_r}")
            els_r.append(pk)
        qv = e.tmp(f"mqrv_{di}")
        e.insn(f"{qv} = concat({', '.join(els_r)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        q_rot.append(qv)
    e.insn(f"low.br ^mq_ready({', '.join(f'{q_rot[i]}: reg<amdgpu.vgpr x8>' for i in range(4))})")

    e.label("^mq_no_rope")
    e.insn(f"low.br ^mq_ready({', '.join(f'{q_raw[4+i]}: reg<amdgpu.vgpr x8>' for i in range(4))})")

    e.label("^mq_ready(%qr4: reg<amdgpu.vgpr x8>, %qr5: reg<amdgpu.vgpr x8>, %qr6: reg<amdgpu.vgpr x8>, %qr7: reg<amdgpu.vgpr x8>)")
    q_regs = [q_raw[0], q_raw[1], q_raw[2], q_raw[3], "%qr4", "%qr5", "%qr6", "%qr7"]

    # 2. Register-resident m_hp0, m_hp1 (initialized to attn_sink[h0 + sh] * log2e), l_hp0 = l_hp1 = 1.0f!
    #    ZERO LDS init, ZERO init barrier!
    lh_i = get_lhalf("mlhi")
    sh0_base_s = e.tmp("msh0bs"); sh1_base_s = e.tmp("msh1bs")
    e.insn(f"{sh0_base_s} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{sh1_base_s} = s_or_b32 {sh0_base_s}, {s_2}")
    h0_b_s = e.tmp("mh0bs")
    e.insn(f"{h0_b_s} = s_lshl_b32 {h0_s}, {s_2}")
    sk_ptr = e.ptr_add_s_u64("%attn_sink", h0_b_s)
    c_l2e_i = e.v_mov(f32_u32(1.4426950408889634), "mcl2ei")
    c_1f_i = e.v_mov(f32_u32(1.0), "mc1fi")
    m0_init_s = []; sh_vs_persist = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        sh_v = e.tmp(f"msh_i_{hp}"); sh_o = e.tmp(f"msho_i_{hp}")
        sk_r = e.tmp(f"mskr_i_{hp}"); sk_m = e.tmp(f"mskm_i_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mbsv_{hp}')}, {lh_i}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sk_r} = global_load_b32_saddr {sh_o}, {sk_ptr}")
        e.insn(f"{sk_m} = v_mul_f32 {sk_r}, {c_l2e_i}")
        m0_init_s.append(sk_m)

    # 3. Tile counts (CED clamp when win_is_ring == 0; standard SWA when win_is_ring != 0!)
    ws_m1_s = e.tmp("mwsm1"); wb_raw_s = e.tmp("mwbrw"); wbp_nn_s = e.tmp("mwbpnn")
    is_ring_s = e.tmp("misrg"); wbp_eff_s = e.tmp("mwbpef"); w_begin_s = e.tmp("mwbeg")
    e.insn(f"{ws_m1_s} = s_sub_u32 %win_size, {s_1}")
    e.insn(f"{wb_raw_s} = s_sub_u32 {pos_s}, {ws_m1_s}")
    e.insn(f"{wbp_nn_s} = s_max_i32 %win_base_pos, {s_0}")
    e.insn(f"{is_ring_s} = s_cmp_lg_i32 %win_is_ring, {s_0}")
    e.insn(f"{wbp_eff_s} = s_cselect_b32 {s_0}, {wbp_nn_s}, {is_ring_s}")
    e.insn(f"{w_begin_s} = s_max_i32 {wb_raw_s}, {wbp_eff_s}")
    wt_raw_s = e.tmp("mwtrw"); wt_p1_s = e.tmp("mwtp1"); wt_nn_s = e.tmp("mwtnn")
    has_ws = e.tmp("mhasw"); w_total_s = e.tmp("mwtot"); n_win_s = e.tmp("mnwin")
    e.insn(f"{wt_raw_s} = s_sub_u32 {pos_s}, {w_begin_s}")
    e.insn(f"{wt_p1_s} = s_add_u32 {wt_raw_s}, {s_1}")
    e.insn(f"{wt_nn_s} = s_max_i32 {wt_p1_s}, {s_0}")
    e.insn(f"{has_ws} = s_cmp_gt_i32 %win_size, {s_0}")
    e.insn(f"{w_total_s} = s_cselect_b32 {wt_nn_s}, {s_0}, {has_ws}")
    w_p15 = e.tmp("mwp15")
    e.insn(f"{w_p15} = s_add_u32 {w_total_s}, {s_15}")
    e.insn(f"{n_win_s} = s_lshr_b32 {w_p15}, {s_4}")

    has_cs = e.tmp("mhasc"); nc_p15 = e.tmp("mncp15"); nc_s = e.tmp("mncs"); n_comp_s = e.tmp("mncomp")
    e.insn(f"{nc_p15} = s_add_u32 %n_comp_sel, {s_15}")
    e.insn(f"{nc_s} = s_lshr_b32 {nc_p15}, {s_4}")
    e.insn(f"{has_cs} = s_cmp_gt_i32 %n_comp_sel, {s_0}")
    e.insn(f"{n_comp_s} = s_cselect_b32 {nc_s}, {s_0}, {has_cs}")
    total_tiles_s = e.tmp("mtt")
    e.insn(f"{total_tiles_s} = s_add_u32 {n_win_s}, {n_comp_s}")

    ci_lo = e.tmp("mcilo"); ci_hi = e.tmp("mcihi")
    e.insn(f"{ci_lo} = s_mul_i32 %by, %n_comp_sel")
    e.insn(f"{ci_hi} = s_mul_hi_u32 %by, %n_comp_sel")
    ci_bl, ci_bh = e.s_mul_u64_u32(ci_lo, ci_hi, s_4, "mcib")
    cids_tok_ptr = e.ptr_add_s_u64("%comp_idxs", ci_bl, ci_bh)

    sc_v0 = e.v_mov_copy("%scale_bits", "mscv0")
    sc_l2e_v = e.tmp("mscl2ev"); scale_log2e_s = e.tmp("mscl2es")
    e.insn(f"{sc_l2e_v} = v_mul_f32 {sc_v0}, {c_l2e_i}")
    e.insn(f"{scale_log2e_s} = v_readfirstlane_b32 {sc_l2e_v}")

    kp_ld_s = e.tmp("mkpld"); dh_ld_s = e.tmp("mdhld")
    e.insn(f"{kp_ld_s} = s_lshr_b32 {w_s}, {s_1}")
    e.insn(f"{dh_ld_s} = s_and_b32 {w_s}, {s_1}")

    c_1040_v = e.v_mov(V_BLK_STRIDE, "mc1040h")
    c_n9_v = e.v_mov((~9) & 0xFFFFFFFF, "mcn9h")
    vc_7f_h = e.v_mov(0x7F, "mv7fh"); vc_78_h = e.v_mov(0x78, "mv78h")
    vc_3c_h = e.v_mov(0x3C000000, "mv3ch"); vc_i512_h = e.v_mov(f32_u32(1.0 / 512.0), "mvi512h")
    vc_7fff_h = e.v_mov(0x7FFF, "mv7fffh")
    vc_07_h = e.v_mov(0x07070707, "mv07h"); vc_08_h = e.v_mov(0x08080808, "mv08h")
    vc_s0_h = e.v_mov(0x05010400, "mvs0h"); vc_s1_h = e.v_mov(0x07030602, "mvs1h")
    c_288_h = e.v_mov(288, "mc288h")
    z8 = e.zero_acc8("mo0")
    init_args = (
        [f"{s_0}: reg<amdgpu.sgpr>"]
        + [f"{m0_init_s[0]}: reg<amdgpu.vgpr>", f"{c_1f_i}: reg<amdgpu.vgpr>",
           f"{m0_init_s[1]}: reg<amdgpu.vgpr>", f"{c_1f_i}: reg<amdgpu.vgpr>"]
        + [f"{z8}: reg<amdgpu.vgpr x8>"] * 8
    )
    e.insn(f"low.br ^m_loop({', '.join(init_args)})")

    # =========================================================================
    # HELPER EMITTERS FOR SUB-TILE (sub = 0 or 1)
    # =========================================================================
    def emit_loader_coords(tag):
        l16 = get_lane16(f"ml16_{tag}"); lh = get_lhalf(f"mlh_{tag}")
        dh16_s = e.tmp(f"mdh16s_{tag}"); kp2_s = e.tmp(f"mkp2s_{tag}")
        e.insn(f"{dh16_s} = s_lshl_b32 {dh_ld_s}, {s_4}")
        e.insn(f"{kp2_s} = s_lshl_b32 {kp_ld_s}, {s_1}")
        blk16_v = e.tmp(f"mblk16_{tag}"); row_ld_v = e.tmp(f"mrowld_{tag}")
        e.insn(f"{blk16_v} = v_or_b32 {e.v_mov_copy(dh16_s, f'mdh16v_{tag}')}, {l16}")
        e.insn(f"{row_ld_v} = v_or_b32 {e.v_mov_copy(kp2_s, f'mkp2v_{tag}')}, {lh}")
        return blk16_v, row_ld_v

    def emit_write_k_xor(own8, blk16_v, row_ld_v, tag):
        """Write 16x512 BF16 to s_k_xor @ OFF_K (16,384 B, ZERO pad, 16B-XOR c_phys = c ^ (r & 7))!"""
        r_swz = e.tmp(f"mrswz_{tag}"); kr = e.tmp(f"mkr_{tag}")
        c0 = e.tmp(f"mkc0_{tag}"); c1 = e.tmp(f"mkc1_{tag}")
        cp0 = e.tmp(f"mkcp0_{tag}"); cp1 = e.tmp(f"mkcp1_{tag}")
        cb0 = e.tmp(f"mkcb0_{tag}"); cb1 = e.tmp(f"mkcb1_{tag}")
        kbase = e.tmp(f"mkb_{tag}"); ka0 = e.tmp(f"mka0_{tag}"); ka1 = e.tmp(f"mka1_{tag}")
        e.insn(f"{r_swz} = v_and_b32_src0_inline {row_ld_v}, 7")
        e.insn(f"{kr} = v_lshlrev_b32_src0_inline {row_ld_v}, 10")
        e.insn(f"{kbase} = v_add_u32 %lds_base, {kr}")
        c0_m = e.tmp(f"mkc0m_{tag}"); c0_b3 = e.tmp(f"mkc0b3_{tag}"); b3_s = e.tmp(f"mkb3s_{tag}")
        c0_sw = e.tmp(f"mkc0sw_{tag}"); c1_sw = e.tmp(f"mkc1sw_{tag}")
        e.insn(f"{c0} = v_lshlrev_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{c0_m} = v_and_b32 {c0}, {c_n9_v}")
        e.insn(f"{c0_b3} = v_and_b32_src0_inline {c0}, 8")
        e.insn(f"{b3_s} = v_lshrrev_b32_src0_inline {c0_b3}, 3")
        e.insn(f"{c0_sw} = v_or_b32 {c0_m}, {b3_s}")
        e.insn(f"{c1_sw} = v_or_b32_src0_inline {c0_sw}, 8")
        e.insn(f"{cp0} = v_xor_b32 {c0_sw}, {r_swz}")
        e.insn(f"{cp1} = v_xor_b32 {c1_sw}, {r_swz}")
        e.insn(f"{cb0} = v_lshlrev_b32_src0_inline {cp0}, 4")
        e.insn(f"{cb1} = v_lshlrev_b32_src0_inline {cp1}, 4")
        e.insn(f"{ka0} = v_add_u32 {kbase}, {cb0}")
        e.insn(f"{ka1} = v_add_u32 {kbase}, {cb1}")
        q0 = e.tmp(f"mkq0_{tag}"); q1 = e.tmp(f"mkq1_{tag}")
        e.insn(f"{q0} = concat({own8[0]}, {own8[1]}, {own8[2]}, {own8[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"{q1} = concat({own8[4]}, {own8[5]}, {own8[6]}, {own8[7]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"ds_write_b128 {ka0}, {q0} {{offset = {OFF_K}}}")
        e.insn(f"ds_write_b128 {ka1}, {q1} {{offset = {OFF_K}}}")

    def emit_write_v_xor(own8, blk16_v, off_v, tag):
        """Transpose + write s_v_xor[sub] @ off_v (16,384 B, 1024 B/blk = <<10, ZERO pad!) via 4-batched v_permlanex16!"""
        lh_v4 = get_lhalf(f"mlhv4_{tag}")
        db32 = e.tmp(f"mdb32_{tag}"); db32_o = e.tmp(f"mdb32o_{tag}")
        db32_ad0 = e.tmp(f"mdb32a0_{tag}"); db32_ad = e.tmp(f"mdb32a_{tag}")
        e.insn(f"{db32} = v_lshrrev_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{db32_o} = v_mul_lo_u32 {db32}, {c_1040_v}")
        if off_v == 0:
            e.insn(f"{db32_ad} = v_add_u32 %lds_base, {db32_o}")
        else:
            e.insn(f"{db32_ad0} = v_add_u32 %lds_base, {e.v_mov(off_v, f'moffv_{tag}')}")
            e.insn(f"{db32_ad} = v_add_u32 {db32_ad0}, {db32_o}")
        b16_p1 = e.tmp(f"mb16p1_{tag}"); b16_s1 = e.tmp(f"mb16s1_{tag}")
        kp_h2 = e.tmp(f"mkph2_{tag}")
        e.insn(f"{kp_h2} = s_lshr_b32 {kp_ld_s}, {s_2}")
        e.insn(f"{b16_p1} = v_and_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{b16_s1} = v_lshlrev_b32_src0_inline {b16_p1}, 1")
        log_c = e.tmp(f"mlogc_{tag}")
        e.insn(f"{log_c} = v_or_b32 {b16_s1}, {e.v_mov_copy(kp_h2, f'mkph2v_{tag}')}")
        dw_ic_s = e.tmp(f"mdwics_{tag}")
        e.insn(f"{dw_ic_s} = s_and_b32 {kp_ld_s}, {s_3}")
        dw_ic_v = e.v_mov_copy(dw_ic_s, f"mdwicv_{tag}")
        lh_v64 = e.tmp(f"mlhv64_{tag}")
        e.insn(f"{lh_v64} = v_lshlrev_b32_src0_inline {lh_v4}, 6")
        c_p0 = e.v_mov(0x05040100, f"mvp0_{tag}"); c_p1 = e.v_mov(0x07060302, f"mvp1_{tag}")
        lh_is0 = e.tmp(f"mlhis0_{tag}"); sel_p = e.tmp(f"mselp_{tag}")
        e.insn(f"{lh_is0} = v_cmp_eq_i32 {lh_v4}, {e.v_mov(0, f'mzlh0_{tag}')}")
        e.insn(f"{sel_p} = v_cndmask_b32 {c_p1}, {c_p0}, {lh_is0}")

        v_ads = []
        for j in range(4):
            xj = log_c if j == 0 else e.tmp(f"mvxj_{tag}_{j}")
            if j > 0:
                e.insn(f"{xj} = v_xor_b32_src0_inline {log_c}, {j}")
            xs = e.tmp(f"mvxs_{tag}_{j}"); pdw = e.tmp(f"mvpd_{tag}_{j}")
            pbo = e.tmp(f"mvpb_{tag}_{j}"); off0 = e.tmp(f"mvo0_{tag}_{j}"); vad = e.tmp(f"mvad_{tag}_{j}")
            e.insn(f"{xs} = v_lshlrev_b32_src0_inline {xj}, 2")
            e.insn(f"{pdw} = v_or_b32 {xs}, {dw_ic_v}")
            e.insn(f"{pbo} = v_lshlrev_b32_src0_inline {pdw}, 2")
            e.insn(f"{off0} = v_add_u32 {lh_v64}, {pbo}")
            e.insn(f"{vad} = v_add_u32 {db32_ad}, {off0}")
            v_ads.append(vad)

        for hk in range(2):
            rjs = []
            for j in range(4):
                rj = e.tmp(f"mvxr_{tag}_{hk}_{j}")
                e.insn(f"{rj} = v_permlanex16_b32_src12_sgpr {own8[hk * 4 + j]}, {s_id0}, {s_id1}")
                rjs.append(rj)
            for j in range(4):
                oj = own8[hk * 4 + j]
                aj = e.tmp(f"mvxa_{tag}_{hk}_{j}"); bj = e.tmp(f"mvxb_{tag}_{hk}_{j}"); pkw = e.tmp(f"mvxp_{tag}_{hk}_{j}")
                e.insn(f"{aj} = v_cndmask_b32 {rjs[j]}, {oj}, {lh_is0}")
                e.insn(f"{bj} = v_cndmask_b32 {oj}, {rjs[j]}, {lh_is0}")
                e.insn(f"{pkw} = v_perm_b32 {bj}, {aj}, {sel_p}")
                off_b = (hk * 8 + j * 2) * 64
                off_s = f" {{offset = {off_b}}}" if off_b else ""
                e.insn(f"ds_write_b32 {v_ads[j]}, {pkw}{off_s}")

    def emit_prescan(tile_s, tag):
        """Returns (sub_valid_s: sgpr 0/1, cid_m_v: vgpr per-lane16 cid or -1)."""
        in_rng = e.tmp(f"minr_{tag}")
        e.insn(f"{in_rng} = s_cmp_lt_u32 {tile_s}, {total_tiles_s}")
        e.insn(f"low.cond_br {in_rng}, ^ps_in_{tag}, ^ps_oob_{tag} : reg<amdgpu.scc>")

        e.label(f"^ps_oob_{tag}")
        e.insn(f"low.br ^ps_end_{tag}({s_0}: reg<amdgpu.sgpr>, {e.v_mov(-1, f'mpm1o_{tag}')}: reg<amdgpu.vgpr>)")

        e.label(f"^ps_in_{tag}")
        is_w = e.tmp(f"mpisw_{tag}")
        e.insn(f"{is_w} = s_cmp_lt_u32 {tile_s}, {n_win_s}")
        e.insn(f"low.cond_br {is_w}, ^ps_win_{tag}, ^ps_cmp_{tag} : reg<amdgpu.scc>")

        e.label(f"^ps_win_{tag}")
        wb = e.tmp(f"mpwb_{tag}"); wrem = e.tmp(f"mpwr_{tag}"); wcnt = e.tmp(f"mpwc_{tag}")
        e.insn(f"{wb} = s_lshl_b32 {tile_s}, {s_4}")
        e.insn(f"{wrem} = s_sub_u32 {w_total_s}, {wb}")
        e.insn(f"{wcnt} = s_min_i32 {wrem}, {s_16}")
        l16_w = get_lane16(f"mpl16w_{tag}")
        w_ok = e.tmp(f"mpwok_{tag}"); w_cid = e.tmp(f"mpwcid_{tag}")
        e.insn(f"{w_ok} = v_cmp_lt_u32 {l16_w}, {e.v_mov_copy(wcnt, f'mpwcv_{tag}')}")
        e.insn(f"{w_cid} = v_cndmask_b32 {e.v_mov(-1, f'mpwm1_{tag}')}, {e.v_mov(1, f'mpw1_{tag}')}, {w_ok}")
        w_vld = e.tmp(f"mpwvld_{tag}"); w_vld_s = e.tmp(f"mpwvlds_{tag}")
        e.insn(f"{w_vld} = s_cmp_gt_i32 {wcnt}, {s_0}")
        e.insn(f"{w_vld_s} = s_cselect_b32 {s_1}, {s_0}, {w_vld}")
        e.insn(f"low.br ^ps_end_{tag}({w_vld_s}: reg<amdgpu.sgpr>, {w_cid}: reg<amdgpu.vgpr>)")

        e.label(f"^ps_cmp_{tag}")
        ct = e.tmp(f"mpct_{tag}"); cb = e.tmp(f"mpcb_{tag}"); crem = e.tmp(f"mpcr_{tag}"); ccnt = e.tmp(f"mpcc_{tag}")
        e.insn(f"{ct} = s_sub_u32 {tile_s}, {n_win_s}")
        e.insn(f"{cb} = s_lshl_b32 {ct}, {s_4}")
        e.insn(f"{crem} = s_sub_u32 %n_comp_sel, {cb}")
        e.insn(f"{ccnt} = s_min_i32 {crem}, {s_16}")
        l16_c = get_lane16(f"mpl16c_{tag}")
        cz = e.v_mov(0, f"mpcz_{tag}"); cm1 = e.v_mov(-1, f"mpcm1_{tag}")
        cl_ok = e.tmp(f"mpclok_{tag}"); cl_sf = e.tmp(f"mpclsf_{tag}")
        e.insn(f"{cl_ok} = v_cmp_lt_u32 {l16_c}, {e.v_mov_copy(ccnt, f'mpccv_{tag}')}")
        e.insn(f"{cl_sf} = v_cndmask_b32 {cz}, {l16_c}, {cl_ok}")
        cb4 = e.tmp(f"mpcb4_{tag}")
        e.insn(f"{cb4} = s_lshl_b32 {cb}, {s_2}")
        cb_p = e.ptr_add_s_u64(cids_tok_ptr, cb4)
        cl_b4 = e.tmp(f"mpclb4_{tag}"); cid_r = e.tmp(f"mpcidr_{tag}"); cid_m = e.tmp(f"mpcidm_{tag}")
        e.insn(f"{cl_b4} = v_lshlrev_b32_src0_inline {cl_sf}, 2")
        e.insn(f"{cid_r} = global_load_b32_saddr {cl_b4}, {cb_p}")
        e.insn(f"{cid_m} = v_cndmask_b32 {cm1}, {cid_r}, {cl_ok}")
        any_vm = e.tmp(f"mpavm_{tag}"); any_lo = e.tmp(f"mpalo_{tag}")
        any_v = e.tmp(f"mpany_{tag}"); c_vld_s = e.tmp(f"mpcvlds_{tag}")
        e.insn(f"{any_vm} = v_cmp_ge_i32 {cid_m}, {cz}")
        e.insn(f"{any_lo} = slice {any_vm}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{any_v} = s_cmp_lg_i32 {any_lo}, {s_0}")
        e.insn(f"{c_vld_s} = s_cselect_b32 {s_1}, {s_0}, {any_v}")
        e.insn(f"low.br ^ps_end_{tag}({c_vld_s}: reg<amdgpu.sgpr>, {cid_m}: reg<amdgpu.vgpr>)")

        sv_p = f"%sv_{tag}"; cid_p = f"%cid_{tag}"
        e.label(f"^ps_end_{tag}({sv_p}: reg<amdgpu.sgpr>, {cid_p}: reg<amdgpu.vgpr>)")
        return sv_p, cid_p

    def emit_subtile_load_qk_red(tile_s, sv_s, cid_m, off_v, tag):
        """If sv_s != 0: Load K+V (s_k_xor + s_v_xor[sub]) -> BAR -> QK (2x-ILP) -> write s_s -> BAR -> Red -> (sc0, sc1).
        Else: return (-1e30, -1e30) with ZERO loads and ZERO barriers!"""
        c_ninf_s = e.v_mov(f32_u32(-1e30), f"mcn_{tag}")
        sv_ok = e.tmp(f"msvok_{tag}")
        e.insn(f"{sv_ok} = s_cmp_lg_i32 {sv_s}, {s_0}")
        e.insn(f"low.cond_br {sv_ok}, ^st_go_{tag}, ^st_skip_{tag} : reg<amdgpu.scc>")

        e.label(f"^st_skip_{tag}")
        e.insn(f"low.br ^st_done_{tag}({c_ninf_s}: reg<amdgpu.vgpr>, {c_ninf_s}: reg<amdgpu.vgpr>)")

        e.label(f"^st_go_{tag}")
        e.insn("low.schedule.phase")
        is_wt = e.tmp(f"miswt_{tag}")
        e.insn(f"{is_wt} = s_cmp_lt_u32 {tile_s}, {n_win_s}")
        e.insn(f"low.cond_br {is_wt}, ^st_win_{tag}, ^st_cmp_{tag} : reg<amdgpu.scc>")

        # --- WINDOW LOAD ---
        e.label(f"^st_win_{tag}")
        wb = e.tmp(f"mwb_{tag}"); wrem = e.tmp(f"mwr_{tag}"); wcnt = e.tmp(f"mwc_{tag}")
        e.insn(f"{wb} = s_lshl_b32 {tile_s}, {s_4}")
        e.insn(f"{wrem} = s_sub_u32 {w_total_s}, {wb}")
        e.insn(f"{wcnt} = s_min_i32 {wrem}, {s_16}")
        blk16_w, row_ld_w = emit_loader_coords(f"w_{tag}")
        wrow_ok = e.tmp(f"mwrok_{tag}"); w_kpos = e.tmp(f"mwkp_{tag}")
        w_slin = e.tmp(f"mwsl_{tag}"); w_sring = e.tmp(f"mwsr_{tag}"); w_ir = e.tmp(f"mwir_{tag}")
        w_s0 = e.tmp(f"mws0_{tag}"); w_sf = e.tmp(f"mwsf_{tag}")
        w_sb = e.tmp(f"mwsb_{tag}"); w_bb = e.tmp(f"mwbb_{tag}"); w_go = e.tmp(f"mwgo_{tag}")
        e.insn(f"{wrow_ok} = v_cmp_lt_u32 {row_ld_w}, {e.v_mov_copy(wcnt, f'mwcv_{tag}')}")
        w_b0 = e.tmp(f"mwb0_{tag}")
        e.insn(f"{w_b0} = s_add_u32 {w_begin_s}, {wb}")
        e.insn(f"{w_kpos} = v_add_u32 {e.v_mov_copy(w_b0, f'mwb0v_{tag}')}, {row_ld_w}")
        e.insn(f"{w_slin} = v_sub_nc_u32 {w_kpos}, {e.v_mov_copy('%win_base_pos', f'mwbpv_{tag}')}")
        e.insn(f"{w_sring} = v_and_b32 {w_kpos}, {e.v_mov_copy(ws_m1_s, f'mwsm1v_{tag}')}")
        e.insn(f"{w_ir} = v_cmp_ne_i32 {e.v_mov_copy('%win_is_ring', f'mwirv_{tag}')}, {e.v_mov(0, f'mzwir_{tag}')}")
        e.insn(f"{w_s0} = v_cndmask_b32 {w_slin}, {w_sring}, {w_ir}")
        e.insn(f"{w_sf} = v_cndmask_b32 {e.v_mov(0, f'mzwsf_{tag}')}, {w_s0}, {wrow_ok}")
        e.insn(f"{w_sb} = v_lshlrev_b32_src0_inline {w_sf}, 10")
        e.insn(f"{w_bb} = v_lshlrev_b32_src0_inline {blk16_w}, 5")
        e.insn(f"{w_go} = v_add_u32 {w_sb}, {w_bb}")
        wg0 = e.tmp(f"mwg0_{tag}"); wg1 = e.tmp(f"mwg1_{tag}")
        e.insn(f"{wg0} = global_load_b128_saddr {w_go}, %win_kv")
        e.insn(f"{wg1} = global_load_b128_saddr {w_go}, %win_kv {{offset = 16}}")
        zw = e.v_mov(0, f"mzw_{tag}")
        own_w = []
        for vec, vt in ((wg0, "0"), (wg1, "1")):
            for j in range(4):
                ej = e.tmp(f"mwe_{tag}_{vt}_{j}"); mj = e.tmp(f"mwm_{tag}_{vt}_{j}")
                e.insn(f"{ej} = slice {vec}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                e.insn(f"{mj} = v_cndmask_b32 {zw}, {ej}, {wrow_ok}")
                own_w.append(mj)
        emit_write_k_xor(own_w, blk16_w, row_ld_w, f"w_{tag}")
        emit_write_v_xor(own_w, blk16_w, off_v, f"w_{tag}")
        e.insn(f"low.br ^st_qk_{tag}")

        # --- COMP NVFP4 LOAD ---
        e.label(f"^st_cmp_{tag}")
        blk16_c, row_ld_c = emit_loader_coords(f"c_{tag}")
        cz_c = e.v_mov(0, f"mczc_{tag}")
        cr_b4 = e.tmp(f"mcrb4_{tag}"); cr_cm = e.tmp(f"mcrcm_{tag}")
        cr_vld = e.tmp(f"mcrvld_{tag}"); cr_sf = e.tmp(f"mcrsf_{tag}")
        e.insn(f"{cr_b4} = v_lshlrev_b32_src0_inline {row_ld_c}, 2")
        e.insn(f"{cr_cm} = ds_bpermute_b32 {cr_b4}, {cid_m}")
        e.insn(f"{cr_vld} = v_cmp_ge_i32 {cr_cm}, {cz_c}")
        e.insn(f"{cr_sf} = v_cndmask_b32 {cz_c}, {cr_cm}, {cr_vld}")
        c_rb = e.tmp(f"mcrb_{tag}"); c_bx8 = e.tmp(f"mcbx8_{tag}")
        c_pko = e.tmp(f"mcpko_{tag}"); c_sfo = e.tmp(f"mcsfo_{tag}")
        e.insn(f"{c_rb} = v_mul_lo_u32 {cr_sf}, {c_288_h}")
        e.insn(f"{c_bx8} = v_lshlrev_b32_src0_inline {blk16_c}, 3")
        e.insn(f"{c_pko} = v_add_u32 {c_rb}, {c_bx8}")
        e.insn(f"{c_sfo} = v_add_u32 {c_rb}, {blk16_c}")
        pk64 = e.tmp(f"mpk64_{tag}"); sf8r = e.tmp(f"msf8r_{tag}"); sf8 = e.tmp(f"msf8_{tag}")
        e.insn(f"{pk64} = global_load_b64_saddr {c_pko}, %comp_kv")
        e.insn(f"{sf8r} = global_load_u8_saddr {c_sfo}, %comp_kv {{offset = 256}}")
        e.insn(f"{sf8} = v_cndmask_b32 {cz_c}, {sf8r}, {cr_vld}")
        pk_lo = e.tmp(f"mpklo_{tag}"); pk_hi = e.tmp(f"mpkhi_{tag}")
        e.insn(f"{pk_lo} = slice {pk64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{pk_hi} = slice {pk64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")

        vh_hi, vh_lo, vl_hi, vl_lo, vsgn = e.build_nvfp4_e4m3_tables(
            sf8, vc_7f_h, vc_78_h, vc_3c_h, vc_i512_h, vc_7fff_h, f"mcv_{tag}"
        )
        cu0 = e.unpack_nvfp4_8_to_bf16x2(pk_lo, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07_h, vc_08_h, vc_s0_h, vc_s1_h, f"mcu0_{tag}")
        cu1 = e.unpack_nvfp4_8_to_bf16x2(pk_hi, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07_h, vc_08_h, vc_s0_h, vc_s1_h, f"mcu1_{tag}")
        own_c = cu0 + cu1  # sf8==0 already zeroes all 5 LUT tables!
        emit_write_k_xor(own_c, blk16_c, row_ld_c, f"c_{tag}")
        emit_write_v_xor(own_c, blk16_c, off_v, f"c_{tag}")
        e.insn(f"low.br ^st_qk_{tag}")

        # --- BARRIER: publishes s_k_xor & s_v_xor[sub] ---
        e.label(f"^st_qk_{tag}")
        e.insn("s_barrier")
        e.insn("low.schedule.phase")

        # QK^T WMMA reading s_k_xor @ OFF_K (16B-XOR swizzled, 1.00x bank-conflict-free!)
        # r_base = %lds_base + (l16 << 10) + dw (d_grp * 256)
        # For p=0..3: di=p uses {offset=OFF_K}, di=p+4 uses {offset=OFF_K+128}!
        l16_qk = get_lane16(f"ml16qk_{tag}")
        r_swz_q = e.tmp(f"mrswzq_{tag}"); l16_1k = e.tmp(f"ml161k_{tag}")
        rb0 = e.tmp(f"mrb0_{tag}"); r_base = e.tmp(f"mrb_{tag}")
        e.insn(f"{r_swz_q} = v_and_b32_src0_inline {l16_qk}, 7")
        e.insn(f"{l16_1k} = v_lshlrev_b32_src0_inline {l16_qk}, 10")
        e.insn(f"{rb0} = v_add_u32 %lds_base, {l16_1k}")
        e.insn(f"{r_base} = v_add_u32 {rb0}, {e.v_mov_copy(dw_s, f'mdwv_{tag}')}")
        ka_pairs = []
        for p in range(4):
            cx0 = r_swz_q if p == 0 else e.tmp(f"mqcx0_{tag}_{p}")
            if p > 0:
                e.insn(f"{cx0} = v_xor_b32_src0_inline {r_swz_q}, {p * 2}")
            cx1 = e.tmp(f"mqcx1_{tag}_{p}")
            e.insn(f"{cx1} = v_xor_b32_src0_inline {r_swz_q}, {p * 2 + 1}")
            cb0 = e.tmp(f"mqcb0_{tag}_{p}"); cb1 = e.tmp(f"mqcb1_{tag}_{p}")
            a0 = e.tmp(f"mqa0_{tag}_{p}"); a1 = e.tmp(f"mqa1_{tag}_{p}")
            e.insn(f"{cb0} = v_lshlrev_b32_src0_inline {cx0}, 4")
            e.insn(f"{cb1} = v_lshlrev_b32_src0_inline {cx1}, 4")
            e.insn(f"{a0} = v_add_u32 {r_base}, {cb0}")
            e.insn(f"{a1} = v_add_u32 {r_base}, {cb1}")
            ka_pairs.append((a0, a1))

        def _issue_k(d_i):
            aa = ka_pairs[d_i & 3][1 if d_i >= 4 else 0]
            kk0 = e.tmp(f"mk0_{tag}_{d_i}"); kk1 = e.tmp(f"mk1_{tag}_{d_i}")
            e.insn(f"{kk0} = ds_read_b128 {aa} {{offset = {OFF_K}}}")
            e.insn(f"{kk1} = ds_read_b128 {aa} {{offset = {OFF_K + 128}}}")
            return kk0, kk1
        s_ev = e.zero_acc8(f"mqkev_{tag}")
        s_od = e.zero_acc8(f"mqkod_{tag}")
        k_cur = _issue_k(0)
        for di in range(8):
            if di + 1 < 8:
                k_nxt = _issue_k(di + 1)
            kf = e.tmp(f"mkf_{tag}_{di}")
            e.insn(f"{kf} = concat({k_cur[0]}, {k_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            si = e.tmp(f"mqksi_{tag}_{di}"); so = e.tmp(f"mqkso_{tag}_{di}")
            if (di & 1) == 0:
                e.insn(f"{si} = copy {s_ev} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
                e.insn(f"{so} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {kf}, {si}")
                s_ev = so
            else:
                e.insn(f"{si} = copy {s_od} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
                e.insn(f"{so} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {kf}, {si}")
                s_od = so
            if di + 1 < 8:
                k_cur = k_nxt

        # Write s_s @ OFF_S (NON-ALIASED with s_k_xor -> ZERO barrier!)
        l16_s = get_lane16(f"ml16s_{tag}"); lh_s = get_lhalf(f"mlhs_{tag}")
        ss_wb_s = e.tmp(f"msswbs_{tag}")
        e.insn(f"{ss_wb_s} = s_mul_i32 {w_s}, {s_1024}")
        lh_64 = e.tmp(f"mlh64_{tag}"); l16_4 = e.tmp(f"ml164_{tag}")
        sw0 = e.tmp(f"msw0_{tag}"); sw1 = e.tmp(f"msw1_{tag}")
        sw2 = e.tmp(f"msw2_{tag}"); sw_ad = e.tmp(f"mswad_{tag}")
        e.insn(f"{lh_64} = v_lshlrev_b32_src0_inline {lh_s}, 6")
        e.insn(f"{l16_4} = v_lshlrev_b32_src0_inline {l16_s}, 2")
        e.insn(f"{sw0} = v_add_u32 {e.v_mov_copy(ss_wb_s, f'msswbv_{tag}')}, {lh_64}")
        e.insn(f"{sw1} = v_add_u32 {sw0}, {l16_4}")
        e.insn(f"{sw2} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'moffs_{tag}')}")
        e.insn(f"{sw_ad} = v_add_u32 {sw2}, {sw1}")
        for e_i in range(8):
            se0 = e.tmp(f"mse0_{tag}_{e_i}"); se1 = e.tmp(f"mse1_{tag}_{e_i}"); se = e.tmp(f"mse_{tag}_{e_i}")
            e.insn(f"{se0} = slice {s_ev}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se1} = slice {s_od}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se} = v_add_f32 {se0}, {se1}")
            off_s = f" {{offset = {e_i * 128}}}" if e_i else ""
            e.insn(f"ds_write_b32 {sw_ad}, {se}{off_s}")

        # --- BARRIER: publishes s_s AND finishes all QK reads of s_k_xor! ---
        e.insn("s_barrier")
        e.insn("low.schedule.phase")

        # Reduce 4 d_grp partials into registers (sc_hp0, sc_hp1) -> ZERO s_scores32 LDS!
        k_ok = e.tmp(f"mkok_{tag}")
        e.insn(f"{k_ok} = v_cmp_ge_i32 {cid_m}, {e.v_mov(0, f'mzkok_{tag}')}")
        mg_4k_s = e.tmp(f"mmg4k_{tag}")
        e.insn(f"{mg_4k_s} = s_lshl_b32 {m_grp_s}, {s_12}")
        sr_b0 = e.tmp(f"msrb0_{tag}"); sr_base = e.tmp(f"msrb_{tag}")
        e.insn(f"{sr_b0} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'moffs2_{tag}')}")
        e.insn(f"{sr_base} = v_add_u32 {sr_b0}, {e.v_mov_copy(mg_4k_s, f'mmg4kv_{tag}')}")
        sc_l2e_v2 = e.v_mov_copy(scale_log2e_s, f"mscl2e_{tag}")

        sr_ads = []
        for hp in range(2):
            hl_s = e.tmp(f"mhls_{tag}_{hp}"); hl_v = e.tmp(f"mhlv_{tag}_{hp}")
            e.insn(f"{hl_s} = s_lshl_b32 {d_grp_s}, {s_2}")
            if hp == 1:
                hl_hp = e.tmp(f"mhlhp_{tag}_{hp}")
                e.insn(f"{hl_hp} = s_or_b32 {hl_s}, {s_2}")
                hl_sv = e.v_mov_copy(hl_hp, f"mhlsv_{tag}_{hp}")
            else:
                hl_sv = e.v_mov_copy(hl_s, f"mhlsv_{tag}_{hp}")
            e.insn(f"{hl_v} = v_or_b32 {hl_sv}, {lh_s}")
            hl_64 = e.tmp(f"mhl64_{tag}_{hp}"); sr0 = e.tmp(f"msr0_{tag}_{hp}"); sr_ad = e.tmp(f"msrad_{tag}_{hp}")
            e.insn(f"{hl_64} = v_lshlrev_b32_src0_inline {hl_v}, 6")
            e.insn(f"{sr0} = v_add_u32 {sr_base}, {hl_64}")
            e.insn(f"{sr_ad} = v_add_u32 {sr0}, {l16_4}")
            sr_ads.append(sr_ad)

        # Burst all 8 ds_read_b32 up front -> auto s_clause!
        sds = []
        for hp in range(2):
            s0 = e.tmp(f"msd0_{tag}_{hp}"); s1 = e.tmp(f"msd1_{tag}_{hp}")
            s2 = e.tmp(f"msd2_{tag}_{hp}"); s3 = e.tmp(f"msd3_{tag}_{hp}")
            e.insn(f"{s0} = ds_read_b32 {sr_ads[hp]}")
            e.insn(f"{s1} = ds_read_b32 {sr_ads[hp]} {{offset = 1024}}")
            e.insn(f"{s2} = ds_read_b32 {sr_ads[hp]} {{offset = 2048}}")
            e.insn(f"{s3} = ds_read_b32 {sr_ads[hp]} {{offset = 3072}}")
            sds.append((s0, s1, s2, s3))

        sc_out = []
        for hp in range(2):
            s0, s1, s2, s3 = sds[hp]
            sa01 = e.tmp(f"msa01_{tag}_{hp}"); sa23 = e.tmp(f"msa23_{tag}_{hp}"); ssum = e.tmp(f"mssum_{tag}_{hp}")
            e.insn(f"{sa01} = v_add_f32 {s0}, {s1}")
            e.insn(f"{sa23} = v_add_f32 {s2}, {s3}")
            e.insn(f"{ssum} = v_add_f32 {sa01}, {sa23}")
            scrw = e.tmp(f"mscrw_{tag}_{hp}"); scv = e.tmp(f"mscv_{tag}_{hp}")
            e.insn(f"{scrw} = v_mul_f32 {ssum}, {sc_l2e_v2}")
            e.insn(f"{scv} = v_cndmask_b32 {c_ninf_s}, {scrw}, {k_ok}")
            sc_out.append(scv)
        e.insn(f"low.br ^st_done_{tag}({sc_out[0]}: reg<amdgpu.vgpr>, {sc_out[1]}: reg<amdgpu.vgpr>)")

        sc0_p = f"%sc_{tag}_0"; sc1_p = f"%sc_{tag}_1"
        e.label(f"^st_done_{tag}({sc0_p}: reg<amdgpu.vgpr>, {sc1_p}: reg<amdgpu.vgpr>)")
        return sc0_p, sc1_p

    # =========================================================================
    # MAIN PAIRED TILE LOOP (B_K = 32 keys/iter, 6 barriers/32 keys!)
    # =========================================================================
    loop_params = (
        ["%tile_p: reg<amdgpu.sgpr>",
         "%m_hp0: reg<amdgpu.vgpr>", "%l_hp0: reg<amdgpu.vgpr>",
         "%m_hp1: reg<amdgpu.vgpr>", "%l_hp1: reg<amdgpu.vgpr>"]
        + [f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.label(f"^m_loop({', '.join(loop_params)})")
    more_t = e.tmp("mmoret")
    e.insn(f"{more_t} = s_cmp_lt_u32 %tile_p, {n_win_s}")
    e.insn(f"low.cond_br {more_t}, ^m_body, ^c_entry : reg<amdgpu.scc>")

    e.label("^m_body")
    sv0_s, cid0_m = emit_prescan("%tile_p", "s0")
    has_pair = e.tmp("mhasp")
    e.insn(f"{has_pair} = s_cmp_lg_i32 {sv0_s}, {s_0}")
    e.insn(f"low.cond_br {has_pair}, ^m_run_pair, ^m_skip : reg<amdgpu.scc>")

    e.label("^m_run_pair")
    # Single B_K=16 tile: Load K+V -> BAR#1 -> QK -> write s_s -> BAR#2 -> Red -> (sc0_hp0, sc0_hp1)
    sc0_hp0, sc0_hp1 = emit_subtile_load_qk_red("%tile_p", sv0_s, cid0_m, OFF_V0, "t0")

    # =========================================================================
    # FUSED 32-KEY DUAL-HEAD REGISTER SOFTMAX (ZERO s_m/s_l/s_scores32 LDS!)
    #   Writes s_p32 @ OFF_P (32768) & s_alpha @ OFF_ALPHA (37888) â€” s_k_xor is DEAD!
    # =========================================================================
    e.insn("low.schedule.phase")
    l16_sm = get_lane16("ml16sm"); lh_sm = get_lhalf("mlhsm")
    c_zp = e.v_mov(0, "mzp")
    c_7fff_p = e.v_mov(0x7FFF, "mc7fp")
    c_80_v = e.v_mov(P32_ROW_STRIDE, "mc80p")
    l16_2 = e.tmp("ml162")
    e.insn(f"{l16_2} = v_lshlrev_b32_src0_inline {l16_sm}, 1")
    s_00010001 = e.s_mov(0x00010001, "msm01")
    sm_pair = e.tmp("msmpair")
    e.insn(f"{sm_pair} = concat({s_00010001}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")

    k0_ok_sm = e.tmp("mk0oksm")
    e.insn(f"{k0_ok_sm} = v_cmp_ge_i32 {cid0_m}, {c_zp}")

    sc0s = [sc0_hp0, sc0_hp1]
    old_ms = ["%m_hp0", "%m_hp1"]
    old_ls = ["%l_hp0", "%l_hp1"]

    tm4s = []
    for hp in range(2):
        tm1 = e.tmp(f"mtm1_{hp}"); tm2 = e.tmp(f"mtm2_{hp}"); tm3 = e.tmp(f"mtm3_{hp}"); tm4 = e.tmp(f"mtm4_{hp}")
        e.insn(f"{tm1} = v_max_f32_dpp16 {sc0s[hp]}, {sc0s[hp]} {{dpp_ctrl = 353}}")
        e.insn(f"{tm2} = v_max_f32_dpp16 {tm1}, {tm1} {{dpp_ctrl = 354}}")
        e.insn(f"{tm3} = v_max_f32_dpp16 {tm2}, {tm2} {{dpp_ctrl = 356}}")
        e.insn(f"{tm4} = v_max_f32_dpp16 {tm3}, {tm3} {{dpp_ctrl = 360}}")
        tm4s.append(tm4)

    new_ms = []; mdiffs = []; p0diffs = []
    for hp in range(2):
        nm = e.tmp(f"mnewm_{hp}"); md = e.tmp(f"mmdiff_{hp}"); pd0 = e.tmp(f"mp0d_{hp}")
        e.insn(f"{nm} = v_max_f32 {old_ms[hp]}, {tm4s[hp]}")
        e.insn(f"{md} = v_sub_f32 {old_ms[hp]}, {nm}")
        e.insn(f"{pd0} = v_sub_f32 {sc0s[hp]}, {nm}")
        new_ms.append(nm); mdiffs.append(md); p0diffs.append(pd0)

    alphas = []; p0_vs = []
    for hp in range(2):
        al = e.tmp(f"malph_{hp}"); pe0 = e.tmp(f"mp0e_{hp}"); pv0 = e.tmp(f"mp0v_{hp}")
        e.insn(f"{al} = v_exp_f32 {mdiffs[hp]}")
        e.insn(f"{pe0} = v_exp_f32 {p0diffs[hp]}")
        e.insn(f"{pv0} = v_cndmask_b32 {c_zp}, {pe0}, {k0_ok_sm}")
        alphas.append(al); p0_vs.append(pv0)

    new_ls = []; sh_ads = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        la1 = e.tmp(f"mla1_{hp}"); la2 = e.tmp(f"mla2_{hp}"); la3 = e.tmp(f"mla3_{hp}"); la4 = e.tmp(f"mla4_{hp}")
        e.insn(f"{la1} = v_add_f32_dpp16 {p0_vs[hp]}, {p0_vs[hp]} {{dpp_ctrl = 353}}")
        e.insn(f"{la2} = v_add_f32_dpp16 {la1}, {la1} {{dpp_ctrl = 354}}")
        e.insn(f"{la3} = v_add_f32_dpp16 {la2}, {la2} {{dpp_ctrl = 356}}")
        e.insn(f"{la4} = v_add_f32_dpp16 {la3}, {la3} {{dpp_ctrl = 360}}")
        nl = e.tmp(f"mnewl_{hp}")
        e.insn(f"{nl} = v_fma_f32 {old_ls[hp]}, {alphas[hp]}, {la4}")
        new_ls.append(nl)

        sh_v = e.tmp(f"mshsm_{hp}"); sh_o = e.tmp(f"mshsmo_{hp}"); sh_ad = e.tmp(f"mshsma_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mshsmbs_{hp}')}, {lh_sm}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sh_ad} = v_add_u32 %lds_base, {sh_o}")
        sh_ads.append(sh_ad)

        p0_rn = e.f32_to_bf16_rne_u32(p0_vs[hp], c_7fff_p)
        p0_bf = e.tmp(f"mp0bf_{hp}")
        e.insn(f"{p0_bf} = v_lshrrev_b32_src0_inline {p0_rn}, 16")
        sp_r = e.tmp(f"mspr_{hp}"); sp_o = e.tmp(f"mspo_{hp}"); sp_ad = e.tmp(f"mspad_{hp}")
        e.insn(f"{sp_r} = v_mul_lo_u32 {sh_v}, {c_80_v}")
        e.insn(f"{sp_o} = v_add_u32 {sp_r}, {l16_2}")
        e.insn(f"{sp_ad} = v_add_u32 %lds_base, {sp_o}")
        e.insn(f"ds_write_b16 {sp_ad}, {p0_bf} {{offset = {OFF_P}}}")

    # Only s_alpha[64] needs LDS publish (m_hp & l_hp stay in VGPRs!)
    ex_sm = e.tmp("mexsm_b"); ex_smc = e.tmp("mexsmc_b")
    e.insn(f"{ex_sm}, {ex_smc} = s_and_saveexec_b64 {sm_pair}")
    e.insn(f"ds_write_b32 {sh_ads[0]}, {alphas[0]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {sh_ads[1]}, {alphas[1]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {ex_sm}")

    # =========================================================================
    # BARRIER #5: Publishes s_p32 & s_alpha!
    # =========================================================================
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # =========================================================================
    # STAGE 3: SINGLE Rescale + Back-to-Back PV0 + PV1!
    # =========================================================================
    lh_pv = get_lhalf("mlhpv")
    mh0_v = e.v_mov_copy(mh0_s, "mmh0va")
    al_lh = e.tmp("mallh"); al_off = e.tmp("maloff"); al_ad = e.tmp("malad")
    e.insn(f"{al_lh} = v_add_u32 {mh0_v}, {lh_pv}")
    e.insn(f"{al_off} = v_lshlrev_b32_src0_inline {al_lh}, 2")
    e.insn(f"{al_ad} = v_add_u32 %lds_base, {al_off}")
    al_vs = []
    for e_i in range(8):
        ae = e.tmp(f"malv{e_i}")
        e.insn(f"{ae} = ds_read_b32 {al_ad} {{offset = {OFF_ALPHA + e_i * 8}}}")
        al_vs.append(ae)

    c_1f_al = e.v_mov(0x3F800000, "mc1fal")
    al_diff = e.tmp("mald0")
    e.insn(f"{al_diff} = v_xor_b32 {al_vs[0]}, {c_1f_al}")
    for e_i in range(1, 8):
        dx = e.tmp(f"maldx{e_i}"); do = e.tmp(f"maldo{e_i}")
        e.insn(f"{dx} = v_xor_b32 {al_vs[e_i]}, {c_1f_al}")
        e.insn(f"{do} = v_or_b32 {al_diff}, {dx}")
        al_diff = do
    need_rs_m = e.tmp("mnrsm"); need_rs_lo = e.tmp("mnrslo"); need_rs_s = e.tmp("mnrss")
    e.insn(f"{need_rs_m} = v_cmp_ne_i32 {al_diff}, {e.v_mov(0, 'mznrs')}")
    e.insn(f"{need_rs_lo} = slice {need_rs_m}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{need_rs_s} = s_cmp_lg_i32 {need_rs_lo}, {s_0}")
    e.insn(f"low.cond_br {need_rs_s}, ^m_do_rs, ^m_skip_rs : reg<amdgpu.scc>")

    e.label("^m_do_rs")
    o_rs = []
    for di in range(8):
        e.insn("low.schedule.phase")
        els = []
        for e_i in range(8):
            oe = e.tmp(f"moe{di}_{e_i}"); sc_o = e.tmp(f"mos{di}_{e_i}")
            e.insn(f"{oe} = slice %o_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{sc_o} = v_mul_f32 {oe}, {al_vs[e_i]}")
            els.append(sc_o)
        oc = e.tmp(f"mocr{di}")
        e.insn(f"{oc} = concat({', '.join(els)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        o_rs.append(oc)
    e.insn(f"low.br ^m_pv_go({', '.join(f'{o_rs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

    e.label("^m_skip_rs")
    e.insn(f"low.br ^m_pv_go({', '.join(f'%o_acc{i}: reg<amdgpu.vgpr x8>' for i in range(8))})")

    e.label("^m_pv_go(" + ", ".join(f"%o_r{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    # Shared PV address setup (reused for BOTH PV0 @ OFF_V0=0 and PV1 @ OFF_V1=16384!)
    e.insn("low.schedule.phase")
    l16_pv = get_lane16("ml16pv")
    c_80_pv = e.v_mov(P32_ROW_STRIDE, "mc80pv")
    pm_row = e.tmp("mpmrow"); pm_o = e.tmp("mpmo"); pm_ad = e.tmp("mpmad")
    e.insn(f"{pm_row} = v_add_u32 {mh0_v}, {l16_pv}")
    e.insn(f"{pm_o} = v_mul_lo_u32 {pm_row}, {c_80_pv}")
    e.insn(f"{pm_ad} = v_add_u32 %lds_base, {pm_o}")

    v_swz_s = e.tmp("mvswzs"); v_swz = e.tmp("mvswz"); l16_64 = e.tmp("ml1664")
    e.insn(f"{v_swz_s} = v_lshrrev_b32_src0_inline {l16_pv}, 1")
    e.insn(f"{v_swz} = v_and_b32_src0_inline {v_swz_s}, 3")
    e.insn(f"{l16_64} = v_lshlrev_b32_src0_inline {l16_pv}, 6")
    dg_bo_s = e.tmp("mdgbos")
    # d_grp * 4 * 1024 = d_grp << 12!
    e.insn(f"{dg_bo_s} = s_mul_i32 {d_grp_s}, {s_4160}")
    vb_0 = e.tmp("mvb0"); vb_base = e.tmp("mvbb")
    e.insn(f"{vb_0} = v_add_u32 %lds_base, {e.v_mov_copy(dg_bo_s, 'mdgbov')}")
    e.insn(f"{vb_base} = v_add_u32 {vb_0}, {l16_64}")
    va_cols = []
    for k in range(4):
        cx = v_swz if k == 0 else e.tmp(f"mvcx{k}")
        if k > 0:
            e.insn(f"{cx} = v_xor_b32_src0_inline {v_swz}, {k}")
        cb = e.tmp(f"mvcb{k}"); va = e.tmp(f"mvca{k}")
        e.insn(f"{cb} = v_lshlrev_b32_src0_inline {cx}, 4")
        e.insn(f"{va} = v_add_u32 {vb_base}, {cb}")
        va_cols.append(va)

    def emit_pv_pass(o_in, sv_s, p_off, v_base_off, tag):
        sv_ok = e.tmp(f"mpvok_{tag}")
        e.insn(f"{sv_ok} = s_cmp_lg_i32 {sv_s}, {s_0}")
        e.insn(f"low.cond_br {sv_ok}, ^mpv_do_{tag}, ^mpv_sk_{tag} : reg<amdgpu.scc>")

        e.label(f"^mpv_do_{tag}")
        e.insn("low.schedule.phase")
        pf0 = e.tmp(f"mpf0_{tag}"); pf1 = e.tmp(f"mpf1_{tag}"); pf = e.tmp(f"mpf_{tag}")
        e.insn(f"{pf0} = ds_read_b128 {pm_ad} {{offset = {p_off}}}")
        e.insn(f"{pf1} = ds_read_b128 {pm_ad} {{offset = {p_off + 16}}}")
        e.insn(f"{pf} = concat({pf0}, {pf1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        def _issue_v(d_i):
            bo = v_base_off + (d_i >> 1) * V_BLK_STRIDE
            bs_ = f" {{offset = {bo}}}" if bo else ""
            ci_ = (d_i & 1) << 1
            vv0 = e.tmp(f"mv0_{tag}_{d_i}"); vv1 = e.tmp(f"mv1_{tag}_{d_i}")
            e.insn(f"{vv0} = ds_read_b128 {va_cols[ci_]}{bs_}")
            e.insn(f"{vv1} = ds_read_b128 {va_cols[ci_ + 1]}{bs_}")
            return vv0, vv1
        o_outs = []
        v_cur = _issue_v(0)
        for di in range(8):
            if di + 1 < 8:
                v_nxt = _issue_v(di + 1)
            vf = e.tmp(f"mvf_{tag}_{di}")
            e.insn(f"{vf} = concat({v_cur[0]}, {v_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            oi = e.tmp(f"moi_{tag}_{di}"); oo = e.tmp(f"moo_{tag}_{di}")
            e.insn(f"{oi} = copy {o_in[di]} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
            e.insn(f"{oo} = v_wmma_f32_16x16x16_bf16 {pf}, {vf}, {oi}")
            o_outs.append(oo)
            if di + 1 < 8:
                v_cur = v_nxt
        e.insn(f"low.br ^mpv_dn_{tag}({', '.join(f'{o_outs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

        e.label(f"^mpv_sk_{tag}")
        e.insn(f"low.br ^mpv_dn_{tag}({', '.join(f'{o_in[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

        o_res = [f"%opv_{tag}_{i}" for i in range(8)]
        e.label(f"^mpv_dn_{tag}(" + ", ".join(f"{o_res[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
        return o_res

    o_after1 = emit_pv_pass([f"%o_r{i}" for i in range(8)], sv0_s, OFF_P, OFF_V0, "pv0")

    # =========================================================================
    # BARRIER #6: Protects s_v_xor[0..1] & s_p32 before next pair's Load0!
    # =========================================================================
    e.insn("s_barrier")

    tn_s = e.tmp("mtns")
    e.insn(f"{tn_s} = s_add_u32 %tile_p, {s_1}")
    next_args = (
        [f"{tn_s}: reg<amdgpu.sgpr>",
         f"{new_ms[0]}: reg<amdgpu.vgpr>", f"{new_ls[0]}: reg<amdgpu.vgpr>",
         f"{new_ms[1]}: reg<amdgpu.vgpr>", f"{new_ls[1]}: reg<amdgpu.vgpr>"]
        + [f"{o_after1[i]}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.insn(f"low.br ^m_loop({', '.join(next_args)})")

    e.label("^m_skip")
    ts_s = e.tmp("mtss")
    e.insn(f"{ts_s} = s_add_u32 %tile_p, {s_1}")
    skip_args = (
        [f"{ts_s}: reg<amdgpu.sgpr>",
         "%m_hp0: reg<amdgpu.vgpr>", "%l_hp0: reg<amdgpu.vgpr>",
         "%m_hp1: reg<amdgpu.vgpr>", "%l_hp1: reg<amdgpu.vgpr>"]
        + [f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.insn(f"low.br ^m_loop({', '.join(skip_args)})")

    # =========================================================================
    # PHASE 2: TRUE ZERO-VMCNT(0) SOFTWARE-PIPELINED COMPRESSED NVFP4 LOOP!
    #   Processes tile_c in [0, n_comp_s) -> ZERO win/comp branches, ZERO slice/concat
    #   before the next iteration, ONLY +3 VGPRs (pk64: x2, sf8r: x1)!
    # =========================================================================
    def _c_prescan(ct_s, tag):
        """Returns (c_vld_s: sgpr 0/1, cid_m: vgpr) for comp tile index ct_s in [0, n_comp_s)."""
        cb = e.tmp(f"cpcb_{tag}"); crem = e.tmp(f"cpcr_{tag}"); ccnt = e.tmp(f"cpcc_{tag}")
        e.insn(f"{cb} = s_lshl_b32 {ct_s}, {s_4}")
        e.insn(f"{crem} = s_sub_u32 %n_comp_sel, {cb}")
        e.insn(f"{ccnt} = s_min_i32 {crem}, {s_16}")
        l16_c = get_lane16(f"cpl16_{tag}")
        cz = e.v_mov(0, f"cpcz_{tag}"); cm1 = e.v_mov(-1, f"cpcm1_{tag}")
        cl_ok = e.tmp(f"cpclok_{tag}"); cl_sf = e.tmp(f"cpclsf_{tag}")
        e.insn(f"{cl_ok} = v_cmp_lt_u32 {l16_c}, {e.v_mov_copy(ccnt, f'cpccv_{tag}')}")
        e.insn(f"{cl_sf} = v_cndmask_b32 {cz}, {l16_c}, {cl_ok}")
        cb4 = e.tmp(f"cpcb4_{tag}")
        e.insn(f"{cb4} = s_lshl_b32 {cb}, {s_2}")
        cb_p = e.ptr_add_s_u64(cids_tok_ptr, cb4)
        cl_b4 = e.tmp(f"cpclb4_{tag}"); cid_r = e.tmp(f"cpcidr_{tag}"); cid_m = e.tmp(f"cpcidm_{tag}")
        e.insn(f"{cl_b4} = v_lshlrev_b32_src0_inline {cl_sf}, 2")
        e.insn(f"{cid_r} = global_load_b32_saddr {cl_b4}, {cb_p}")
        e.insn(f"{cid_m} = v_cndmask_b32 {cm1}, {cid_r}, {cl_ok}")
        any_vm = e.tmp(f"cpavm_{tag}"); any_lo = e.tmp(f"cpalo_{tag}")
        any_v = e.tmp(f"cpany_{tag}"); c_vld_s = e.tmp(f"cpcvld_{tag}")
        e.insn(f"{any_vm} = v_cmp_ge_i32 {cid_m}, {cz}")
        e.insn(f"{any_lo} = slice {any_vm}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{any_v} = s_cmp_lg_i32 {any_lo}, {s_0}")
        e.insn(f"{c_vld_s} = s_cselect_b32 {s_1}, {s_0}, {any_v}")
        return c_vld_s, cid_m

    def _c_issue_load(cid_m, blk16_c, row_ld_c, tag):
        """Issue ONLY global_load_b64 + global_load_u8 (NO slice, NO concat, NO v_mov!)."""
        cz_c = e.v_mov(0, f"clcz_{tag}")
        cr_b4 = e.tmp(f"clrb4_{tag}"); cr_cm = e.tmp(f"clrcm_{tag}")
        cr_vld = e.tmp(f"clrvld_{tag}"); cr_sf = e.tmp(f"clrsf_{tag}")
        e.insn(f"{cr_b4} = v_lshlrev_b32_src0_inline {row_ld_c}, 2")
        e.insn(f"{cr_cm} = ds_bpermute_b32 {cr_b4}, {cid_m}")
        e.insn(f"{cr_vld} = v_cmp_ge_i32 {cr_cm}, {cz_c}")
        e.insn(f"{cr_sf} = v_cndmask_b32 {cz_c}, {cr_cm}, {cr_vld}")
        c_rb = e.tmp(f"clrb_{tag}"); c_bx8 = e.tmp(f"clbx8_{tag}")
        c_pko = e.tmp(f"clpko_{tag}"); c_sfo = e.tmp(f"clsfo_{tag}")
        e.insn(f"{c_rb} = v_mul_lo_u32 {cr_sf}, {c_288_h}")
        e.insn(f"{c_bx8} = v_lshlrev_b32_src0_inline {blk16_c}, 3")
        e.insn(f"{c_pko} = v_add_u32 {c_rb}, {c_bx8}")
        e.insn(f"{c_sfo} = v_add_u32 {c_rb}, {blk16_c}")
        pk64 = e.tmp(f"clpk64_{tag}"); sf8r = e.tmp(f"clsf8r_{tag}")
        e.insn(f"{pk64} = global_load_b64_saddr {c_pko}, %comp_kv")
        e.insn(f"{sf8r} = global_load_u8_saddr {c_sfo}, %comp_kv {{offset = 256}}")
        c_mi = e.tmp(f"clmi_{tag}")
        e.insn(f"{c_mi} = v_cndmask_b32 {cz_c}, {e.v_mov(1, f'cl1_{tag}')}, {cr_vld}")
        return pk64, sf8r, c_mi

    e.label("^c_entry")
    has_any_c = e.tmp("chasanyc")
    e.insn(f"{has_any_c} = s_cmp_gt_u32 {n_comp_s}, {s_0}")
    e.insn(f"low.cond_br {has_any_c}, ^c_prolog, ^c_zero_ep : reg<amdgpu.scc>")

    e.label("^c_zero_ep")
    e.insn("low.br ^m_ep_join(%l_hp0: reg<amdgpu.vgpr>, %l_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    e.label("^c_prolog")
    cblk16, crowld = emit_loader_coords("cp")
    csv0, ccid0 = _c_prescan(s_0, "p0")
    cpk0, csf0, crm0 = _c_issue_load(ccid0, cblk16, crowld, "p0")
    e.insn("low.br ^c_loop("
           f"{s_0}: reg<amdgpu.sgpr>, {csv0}: reg<amdgpu.sgpr>, {ccid0}: reg<amdgpu.vgpr>, "
           f"{cpk0}: reg<amdgpu.vgpr x2>, {csf0}: reg<amdgpu.vgpr>, {crm0}: reg<amdgpu.vgpr>, "
           "%m_hp0: reg<amdgpu.vgpr>, %l_hp0: reg<amdgpu.vgpr>, "
           "%m_hp1: reg<amdgpu.vgpr>, %l_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    c_lp = (
        ["%ct_p: reg<amdgpu.sgpr>", "%csv_c: reg<amdgpu.sgpr>", "%ccid_c: reg<amdgpu.vgpr>",
         "%cpk_c: reg<amdgpu.vgpr x2>", "%csf_c: reg<amdgpu.vgpr>", "%crm_c: reg<amdgpu.vgpr>",
         "%cm_hp0: reg<amdgpu.vgpr>", "%cl_hp0: reg<amdgpu.vgpr>",
         "%cm_hp1: reg<amdgpu.vgpr>", "%cl_hp1: reg<amdgpu.vgpr>"]
        + [f"%co_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.label(f"^c_loop({', '.join(c_lp)})")
    ctn_s = e.tmp("cctns")
    e.insn(f"{ctn_s} = s_add_u32 %ct_p, {s_1}")
    chas_nxt = e.tmp("cchasn")
    e.insn(f"{chas_nxt} = s_cmp_lt_u32 {ctn_s}, {n_comp_s}")
    c_go = e.tmp("ccgo")
    e.insn(f"{c_go} = s_cmp_lg_i32 %csv_c, {s_0}")
    e.insn(f"low.cond_br {c_go}, ^c_run, ^c_skip : reg<amdgpu.scc>")

    e.label("^c_run")
    # 1. Start prescan for ct_p+1 BEFORE unpacking %cpk_c -> overlaps cid_r with unpack + ds_write!
    e.insn(f"low.cond_br {chas_nxt}, ^c_psn, ^c_ps0 : reg<amdgpu.scc>")
    e.label("^c_psn")
    csv_n1, ccid_n1 = _c_prescan(ctn_s, "n1")
    e.insn(f"low.br ^c_psj({csv_n1}: reg<amdgpu.sgpr>, {ccid_n1}: reg<amdgpu.vgpr>)")
    e.label("^c_ps0")
    e.insn(f"low.br ^c_psj({s_0}: reg<amdgpu.sgpr>, {e.v_mov(-1, 'cpnm1')}: reg<amdgpu.vgpr>)")
    e.label("^c_psj(%csv_n: reg<amdgpu.sgpr>, %ccid_n: reg<amdgpu.vgpr>)")

    # 2. Unpack %cpk_c / %csf_c (now returning from DRAM!) & write s_k_xor + s_v_xor
    cz_u = e.v_mov(0, "cucu0")
    cvld_u = e.tmp("cucvld")
    e.insn(f"{cvld_u} = v_cmp_ne_i32 %crm_c, {cz_u}")
    csf_m = e.tmp("cucsfm")
    e.insn(f"{csf_m} = v_cndmask_b32 {cz_u}, %csf_c, {cvld_u}")
    cpk_lo = e.tmp("cupklo"); cpk_hi = e.tmp("cupkhi")
    e.insn(f"{cpk_lo} = slice %cpk_c[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{cpk_hi} = slice %cpk_c[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    cvh_hi, cvh_lo, cvl_hi, cvl_lo, cvsgn = e.build_nvfp4_e4m3_tables(
        csf_m, vc_7f_h, vc_78_h, vc_3c_h, vc_i512_h, vc_7fff_h, "cucv")
    ccu0 = e.unpack_nvfp4_8_to_bf16x2(cpk_lo, cvh_hi, cvh_lo, cvl_hi, cvl_lo, cvsgn, vc_07_h, vc_08_h, vc_s0_h, vc_s1_h, "cucu0p")
    ccu1 = e.unpack_nvfp4_8_to_bf16x2(cpk_hi, cvh_hi, cvh_lo, cvl_hi, cvl_lo, cvsgn, vc_07_h, vc_08_h, vc_s0_h, vc_s1_h, "cucu1p")
    cown = ccu0 + ccu1
    emit_write_k_xor(cown, cblk16, crowld, "cp_w")
    emit_write_v_xor(cown, cblk16, OFF_V0, "cp_w")

    # 3. BAR#1: publishes s_k_xor & s_v_xor!
    e.insn("s_barrier")

    # 4. Issue DRAM load for ct_p+1 RIGHT NOW (ONLY global_load_b64 + global_load_u8, NO slice/concat!)
    #    100% overlapped with QK (8 WMMA) + BAR#2 + Red + Softmax + BAR#3 + PV (8 WMMA) + BAR#4!
    e.insn("low.schedule.phase")
    cblk_n, crow_n = cblk16, crowld
    cz_ld = e.v_mov(0, "cln0")
    crb4_n = e.tmp("clnrb4"); crcm_n = e.tmp("clnrcm"); crv_n = e.tmp("clnrv"); crsf_n = e.tmp("clnrsf")
    e.insn(f"{crb4_n} = v_lshlrev_b32_src0_inline {crow_n}, 2")
    e.insn(f"{crcm_n} = ds_bpermute_b32 {crb4_n}, %ccid_n")
    e.insn(f"{crv_n} = v_cmp_ge_i32 {crcm_n}, {cz_ld}")
    e.insn(f"{crsf_n} = v_cndmask_b32 {cz_ld}, {crcm_n}, {crv_n}")
    crb_n = e.tmp("clnrb"); cbx8_n = e.tmp("clnbx8"); cpko_n = e.tmp("clnpko"); csfo_n = e.tmp("clnsfo")
    e.insn(f"{crb_n} = v_mul_lo_u32 {crsf_n}, {c_288_h}")
    e.insn(f"{cbx8_n} = v_lshlrev_b32_src0_inline {cblk_n}, 3")
    e.insn(f"{cpko_n} = v_add_u32 {crb_n}, {cbx8_n}")
    e.insn(f"{csfo_n} = v_add_u32 {crb_n}, {cblk_n}")
    cpk_n = e.tmp("clnpk64"); csf_n = e.tmp("clnsf8r"); crm_n = e.tmp("clnrm")
    e.insn(f"{cpk_n} = global_load_b64_saddr {cpko_n}, %comp_kv")
    e.insn(f"{csf_n} = global_load_u8_saddr {csfo_n}, %comp_kv {{offset = 256}}")
    e.insn(f"{crm_n} = v_cndmask_b32 {cz_ld}, {e.v_mov(1, 'cln1')}, {crv_n}")

    # 5. QK^T (8 WMMA) -> s_s -> BAR#2 -> reduce
    c_ninf_c = e.v_mov(f32_u32(-1e30), "ccninf")
    e.insn("low.schedule.phase")
    cl16_qk = get_lane16("cl16qk")
    crswz_q = e.tmp("crswzq"); cl16_1k = e.tmp("cl161k"); crb0 = e.tmp("crb0q"); crbase = e.tmp("crbq")
    e.insn(f"{crswz_q} = v_and_b32_src0_inline {cl16_qk}, 7")
    e.insn(f"{cl16_1k} = v_lshlrev_b32_src0_inline {cl16_qk}, 10")
    e.insn(f"{crb0} = v_add_u32 %lds_base, {cl16_1k}")
    e.insn(f"{crbase} = v_add_u32 {crb0}, {e.v_mov_copy(dw_s, 'cdwvq')}")
    cka = []
    for p_ in range(4):
        cx0 = crswz_q if p_ == 0 else e.tmp(f"cqcx0_{p_}")
        if p_ > 0: e.insn(f"{cx0} = v_xor_b32_src0_inline {crswz_q}, {p_ * 2}")
        cx1 = e.tmp(f"cqcx1_{p_}")
        e.insn(f"{cx1} = v_xor_b32_src0_inline {crswz_q}, {p_ * 2 + 1}")
        cb0_ = e.tmp(f"cqcb0_{p_}"); cb1_ = e.tmp(f"cqcb1_{p_}")
        a0_ = e.tmp(f"cqa0_{p_}"); a1_ = e.tmp(f"cqa1_{p_}")
        e.insn(f"{cb0_} = v_lshlrev_b32_src0_inline {cx0}, 4")
        e.insn(f"{cb1_} = v_lshlrev_b32_src0_inline {cx1}, 4")
        e.insn(f"{a0_} = v_add_u32 {crbase}, {cb0_}")
        e.insn(f"{a1_} = v_add_u32 {crbase}, {cb1_}")
        cka.append((a0_, a1_))
    def _c_ik(d_i):
        aa = cka[d_i & 3][1 if d_i >= 4 else 0]
        kk0 = e.tmp(f"ck0_{d_i}"); kk1 = e.tmp(f"ck1_{d_i}")
        e.insn(f"{kk0} = ds_read_b128 {aa} {{offset = {OFF_K}}}")
        e.insn(f"{kk1} = ds_read_b128 {aa} {{offset = {OFF_K + 128}}}")
        return kk0, kk1
    cs_ev = e.zero_acc8("cqkev"); cs_od = e.zero_acc8("cqkod")
    ck_cur = _c_ik(0)
    for di in range(8):
        if di + 1 < 8: ck_nxt = _c_ik(di + 1)
        ckf = e.tmp(f"ckf_{di}")
        e.insn(f"{ckf} = concat({ck_cur[0]}, {ck_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        csi = e.tmp(f"cqksi_{di}"); cso = e.tmp(f"cqkso_{di}")
        if (di & 1) == 0:
            e.insn(f"{csi} = copy {cs_ev} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
            e.insn(f"{cso} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {ckf}, {csi}")
            cs_ev = cso
        else:
            e.insn(f"{csi} = copy {cs_od} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
            e.insn(f"{cso} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {ckf}, {csi}")
            cs_od = cso
        if di + 1 < 8: ck_cur = ck_nxt
    cl16_s = get_lane16("cl16s"); clh_s = get_lhalf("clhs")
    css_wb = e.tmp("csswbs"); e.insn(f"{css_wb} = s_mul_i32 {w_s}, {s_1024}")
    clh64 = e.tmp("clh64"); cl164 = e.tmp("cl164"); csw0 = e.tmp("csw0"); csw1 = e.tmp("csw1"); csw2 = e.tmp("csw2"); cswad = e.tmp("cswad")
    e.insn(f"{clh64} = v_lshlrev_b32_src0_inline {clh_s}, 6")
    e.insn(f"{cl164} = v_lshlrev_b32_src0_inline {cl16_s}, 2")
    e.insn(f"{csw0} = v_add_u32 {e.v_mov_copy(css_wb, 'csswbv')}, {clh64}")
    e.insn(f"{csw1} = v_add_u32 {csw0}, {cl164}")
    e.insn(f"{csw2} = v_add_u32 %lds_base, {e.v_mov(OFF_S, 'coffs')}")
    e.insn(f"{cswad} = v_add_u32 {csw2}, {csw1}")
    for e_i in range(8):
        se0 = e.tmp(f"cse0_{e_i}"); se1 = e.tmp(f"cse1_{e_i}"); se = e.tmp(f"cse_{e_i}")
        e.insn(f"{se0} = slice {cs_ev}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
        e.insn(f"{se1} = slice {cs_od}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
        e.insn(f"{se} = v_add_f32 {se0}, {se1}")
        e.insn(f"ds_write_b32 {cswad}, {se}" + (f" {{offset = {e_i * 128}}}" if e_i else ""))
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    ck_ok = e.tmp("ckok"); e.insn(f"{ck_ok} = v_cmp_ge_i32 %ccid_c, {e.v_mov(0, 'czkok')}")
    cmg4k = e.tmp("cmg4k"); e.insn(f"{cmg4k} = s_lshl_b32 {m_grp_s}, {s_12}")
    csrb0 = e.tmp("csrb0"); csrb = e.tmp("csrb")
    e.insn(f"{csrb0} = v_add_u32 %lds_base, {e.v_mov(OFF_S, 'coffs2')}")
    e.insn(f"{csrb} = v_add_u32 {csrb0}, {e.v_mov_copy(cmg4k, 'cmg4kv')}")
    csc_l2e = e.v_mov_copy(scale_log2e_s, "cscl2e")
    csra = []
    for hp in range(2):
        hls = e.tmp(f"chls_{hp}"); e.insn(f"{hls} = s_lshl_b32 {d_grp_s}, {s_2}")
        if hp == 1:
            hlh = e.tmp(f"chlh_{hp}"); e.insn(f"{hlh} = s_or_b32 {hls}, {s_2}"); hlsv = e.v_mov_copy(hlh, f"chlsv_{hp}")
        else:
            hlsv = e.v_mov_copy(hls, f"chlsv_{hp}")
        hlv = e.tmp(f"chlv_{hp}"); e.insn(f"{hlv} = v_or_b32 {hlsv}, {clh_s}")
        hl64 = e.tmp(f"chl64_{hp}"); sr0 = e.tmp(f"csr0_{hp}"); srad = e.tmp(f"csrad_{hp}")
        e.insn(f"{hl64} = v_lshlrev_b32_src0_inline {hlv}, 6")
        e.insn(f"{sr0} = v_add_u32 {csrb}, {hl64}")
        e.insn(f"{srad} = v_add_u32 {sr0}, {cl164}")
        csra.append(srad)
    csds = []
    for hp in range(2):
        a0_ = e.tmp(f"csd0_{hp}"); a1_ = e.tmp(f"csd1_{hp}"); a2_ = e.tmp(f"csd2_{hp}"); a3_ = e.tmp(f"csd3_{hp}")
        e.insn(f"{a0_} = ds_read_b32 {csra[hp]}")
        e.insn(f"{a1_} = ds_read_b32 {csra[hp]} {{offset = 1024}}")
        e.insn(f"{a2_} = ds_read_b32 {csra[hp]} {{offset = 2048}}")
        e.insn(f"{a3_} = ds_read_b32 {csra[hp]} {{offset = 3072}}")
        csds.append((a0_, a1_, a2_, a3_))
    csc = []
    for hp in range(2):
        a0_, a1_, a2_, a3_ = csds[hp]
        s01 = e.tmp(f"cs01_{hp}"); s23 = e.tmp(f"cs23_{hp}"); ssum = e.tmp(f"cssm_{hp}")
        scrw = e.tmp(f"cscrw_{hp}"); scv = e.tmp(f"cscv_{hp}")
        e.insn(f"{s01} = v_add_f32 {a0_}, {a1_}")
        e.insn(f"{s23} = v_add_f32 {a2_}, {a3_}")
        e.insn(f"{ssum} = v_add_f32 {s01}, {s23}")
        e.insn(f"{scrw} = v_mul_f32 {ssum}, {csc_l2e}")
        e.insn(f"{scv} = v_cndmask_b32 {c_ninf_c}, {scrw}, {ck_ok}")
        csc.append(scv)

    # 6. Softmax
    e.insn("low.schedule.phase")
    cl16_sm = get_lane16("cl16sm"); clh_sm = get_lhalf("clhsm")
    cc_zp = e.v_mov(0, "cczp"); cc_7f = e.v_mov(0x7FFF, "cc7f"); cc_80 = e.v_mov(P32_ROW_STRIDE, "cc80")
    cl16_2 = e.tmp("cl162"); e.insn(f"{cl16_2} = v_lshlrev_b32_src0_inline {cl16_sm}, 1")
    cs_01 = e.s_mov(0x00010001, "ccs01"); csm_p = e.tmp("ccsmp")
    e.insn(f"{csm_p} = concat({cs_01}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    ctm4 = []
    for hp in range(2):
        t1 = e.tmp(f"ct1_{hp}"); t2 = e.tmp(f"ct2_{hp}"); t3 = e.tmp(f"ct3_{hp}"); t4 = e.tmp(f"ct4_{hp}")
        e.insn(f"{t1} = v_max_f32_dpp16 {csc[hp]}, {csc[hp]} {{dpp_ctrl = 353}}")
        e.insn(f"{t2} = v_max_f32_dpp16 {t1}, {t1} {{dpp_ctrl = 354}}")
        e.insn(f"{t3} = v_max_f32_dpp16 {t2}, {t2} {{dpp_ctrl = 356}}")
        e.insn(f"{t4} = v_max_f32_dpp16 {t3}, {t3} {{dpp_ctrl = 360}}")
        ctm4.append(t4)
    cnm = []; calp = []; cp0v = []; cnl = []; csh_ads = []
    old_cms = ["%cm_hp0", "%cm_hp1"]; old_cls = ["%cl_hp0", "%cl_hp1"]
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        nm = e.tmp(f"cnm_{hp}"); md = e.tmp(f"cmd_{hp}"); pd = e.tmp(f"cpd_{hp}")
        e.insn(f"{nm} = v_max_f32 {old_cms[hp]}, {ctm4[hp]}")
        e.insn(f"{md} = v_sub_f32 {old_cms[hp]}, {nm}")
        e.insn(f"{pd} = v_sub_f32 {csc[hp]}, {nm}")
        al = e.tmp(f"cal_{hp}"); pe = e.tmp(f"cpe_{hp}"); pv = e.tmp(f"cpv_{hp}")
        e.insn(f"{al} = v_exp_f32 {md}")
        e.insn(f"{pe} = v_exp_f32 {pd}")
        e.insn(f"{pv} = v_cndmask_b32 {cc_zp}, {pe}, {ck_ok}")
        cnm.append(nm); calp.append(al); cp0v.append(pv)
        l1 = e.tmp(f"cl1_{hp}"); l2 = e.tmp(f"cl2_{hp}"); l3 = e.tmp(f"cl3_{hp}"); l4 = e.tmp(f"cl4_{hp}"); nl = e.tmp(f"cnl_{hp}")
        e.insn(f"{l1} = v_add_f32_dpp16 {pv}, {pv} {{dpp_ctrl = 353}}")
        e.insn(f"{l2} = v_add_f32_dpp16 {l1}, {l1} {{dpp_ctrl = 354}}")
        e.insn(f"{l3} = v_add_f32_dpp16 {l2}, {l2} {{dpp_ctrl = 356}}")
        e.insn(f"{l4} = v_add_f32_dpp16 {l3}, {l3} {{dpp_ctrl = 360}}")
        e.insn(f"{nl} = v_fma_f32 {old_cls[hp]}, {al}, {l4}")
        cnl.append(nl)
        shv = e.tmp(f"cshv_{hp}"); sho = e.tmp(f"csho_{hp}"); shad = e.tmp(f"cshad_{hp}")
        e.insn(f"{shv} = v_or_b32 {e.v_mov_copy(bs, f'cshbs_{hp}')}, {clh_sm}")
        e.insn(f"{sho} = v_lshlrev_b32_src0_inline {shv}, 2")
        e.insn(f"{shad} = v_add_u32 %lds_base, {sho}")
        csh_ads.append(shad)
        prn = e.f32_to_bf16_rne_u32(pv, cc_7f)
        pbf = e.tmp(f"cpbf_{hp}"); e.insn(f"{pbf} = v_lshrrev_b32_src0_inline {prn}, 16")
        spr = e.tmp(f"cspr_{hp}"); spo = e.tmp(f"cspo_{hp}"); spad = e.tmp(f"cspad_{hp}")
        e.insn(f"{spr} = v_mul_lo_u32 {shv}, {cc_80}")
        e.insn(f"{spo} = v_add_u32 {spr}, {cl16_2}")
        e.insn(f"{spad} = v_add_u32 %lds_base, {spo}")
        e.insn(f"ds_write_b16 {spad}, {pbf} {{offset = {OFF_P}}}")
    cex = e.tmp("ccex"); cexc = e.tmp("ccexc")
    e.insn(f"{cex}, {cexc} = s_and_saveexec_b64 {csm_p}")
    e.insn(f"ds_write_b32 {csh_ads[0]}, {calp[0]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {csh_ads[1]}, {calp[1]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {cex}")
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # 7. Rescale + PV (8 WMMA)
    clh_pv = get_lhalf("clhpv"); cmh0_v = e.v_mov_copy(mh0_s, "cmh0va")
    cal_lh = e.tmp("callh"); cal_off = e.tmp("caloff"); cal_ad = e.tmp("calad")
    e.insn(f"{cal_lh} = v_add_u32 {cmh0_v}, {clh_pv}")
    e.insn(f"{cal_off} = v_lshlrev_b32_src0_inline {cal_lh}, 2")
    e.insn(f"{cal_ad} = v_add_u32 %lds_base, {cal_off}")
    cal_vs = [e.tmp(f"calv{i}") for i in range(8)]
    for i in range(8):
        e.insn(f"{cal_vs[i]} = ds_read_b32 {cal_ad} {{offset = {OFF_ALPHA + i * 8}}}")
    cc_1fa = e.v_mov(0x3F800000, "cc1fa")
    cald = e.tmp("cald0"); e.insn(f"{cald} = v_xor_b32 {cal_vs[0]}, {cc_1fa}")
    for i in range(1, 8):
        dx = e.tmp(f"cdx{i}"); do = e.tmp(f"cdo{i}")
        e.insn(f"{dx} = v_xor_b32 {cal_vs[i]}, {cc_1fa}")
        e.insn(f"{do} = v_or_b32 {cald}, {dx}")
        cald = do
    cnrm = e.tmp("cnrm"); cnrl = e.tmp("cnrl"); cnrs = e.tmp("cnrs")
    e.insn(f"{cnrm} = v_cmp_ne_i32 {cald}, {e.v_mov(0, 'cznrs')}")
    e.insn(f"{cnrl} = slice {cnrm}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{cnrs} = s_cmp_lg_i32 {cnrl}, {s_0}")
    e.insn(f"low.cond_br {cnrs}, ^c_dors, ^c_skrs : reg<amdgpu.scc>")
    e.label("^c_dors")
    co_rs = []
    for di in range(8):
        els = []
        for i in range(8):
            oe = e.tmp(f"coe{di}_{i}"); so = e.tmp(f"cos{di}_{i}")
            e.insn(f"{oe} = slice %co_acc{di}[{i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{so} = v_mul_f32 {oe}, {cal_vs[i]}")
            els.append(so)
        oc = e.tmp(f"cocr{di}")
        e.insn(f"{oc} = concat({', '.join(els)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        co_rs.append(oc)
    e.insn(f"low.br ^c_pvgo({', '.join(f'{co_rs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")
    e.label("^c_skrs")
    e.insn(f"low.br ^c_pvgo({', '.join(f'%co_acc{i}: reg<amdgpu.vgpr x8>' for i in range(8))})")
    e.label("^c_pvgo(" + ", ".join(f"%co_r{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    cl16_pv = get_lane16("cl16pv"); cc_80pv = e.v_mov(P32_ROW_STRIDE, "cc80pv")
    cpm_r = e.tmp("cpmr"); cpm_o = e.tmp("cpmo"); cpm_ad = e.tmp("cpmad")
    e.insn(f"{cpm_r} = v_add_u32 {cmh0_v}, {cl16_pv}")
    e.insn(f"{cpm_o} = v_mul_lo_u32 {cpm_r}, {cc_80pv}")
    e.insn(f"{cpm_ad} = v_add_u32 %lds_base, {cpm_o}")
    cvss = e.tmp("cvss"); cvsz = e.tmp("cvsz"); cl16_64 = e.tmp("cl1664")
    e.insn(f"{cvss} = v_lshrrev_b32_src0_inline {cl16_pv}, 1")
    e.insn(f"{cvsz} = v_and_b32_src0_inline {cvss}, 3")
    e.insn(f"{cl16_64} = v_lshlrev_b32_src0_inline {cl16_pv}, 6")
    cdgbo = e.tmp("cdgbo"); cvb0 = e.tmp("cvb0"); cvbb = e.tmp("cvbb")
    e.insn(f"{cdgbo} = s_mul_i32 {d_grp_s}, {s_4160}")
    e.insn(f"{cvb0} = v_add_u32 %lds_base, {e.v_mov_copy(cdgbo, 'cdgbov')}")
    e.insn(f"{cvbb} = v_add_u32 {cvb0}, {cl16_64}")
    cva = []
    for k in range(4):
        cx = cvsz if k == 0 else e.tmp(f"cvcx{k}")
        if k > 0: e.insn(f"{cx} = v_xor_b32_src0_inline {cvsz}, {k}")
        cb = e.tmp(f"cvcb{k}"); va = e.tmp(f"cvca{k}")
        e.insn(f"{cb} = v_lshlrev_b32_src0_inline {cx}, 4")
        e.insn(f"{va} = v_add_u32 {cvbb}, {cb}")
        cva.append(va)
    cpf0 = e.tmp("cpf0"); cpf1 = e.tmp("cpf1"); cpf = e.tmp("cpf")
    e.insn(f"{cpf0} = ds_read_b128 {cpm_ad} {{offset = {OFF_P}}}")
    e.insn(f"{cpf1} = ds_read_b128 {cpm_ad} {{offset = {OFF_P + 16}}}")
    e.insn(f"{cpf} = concat({cpf0}, {cpf1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
    def _c_iv(d_i):
        bo = OFF_V0 + (d_i >> 1) * V_BLK_STRIDE
        ci_ = (d_i & 1) << 1
        vv0 = e.tmp(f"cv0_{d_i}"); vv1 = e.tmp(f"cv1_{d_i}")
        e.insn(f"{vv0} = ds_read_b128 {cva[ci_]} {{offset = {bo}}}")
        e.insn(f"{vv1} = ds_read_b128 {cva[ci_ + 1]} {{offset = {bo}}}")
        return vv0, vv1
    co_aft = []
    cv_cur = _c_iv(0)
    for di in range(8):
        if di + 1 < 8: cv_nxt = _c_iv(di + 1)
        cvf = e.tmp(f"cvf_{di}")
        e.insn(f"{cvf} = concat({cv_cur[0]}, {cv_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        coi = e.tmp(f"coi_{di}"); coo = e.tmp(f"coo_{di}")
        e.insn(f"{coi} = copy %co_r{di} : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr x8>")
        e.insn(f"{coo} = v_wmma_f32_16x16x16_bf16 {cpf}, {cvf}, {coi}")
        co_aft.append(coo)
        if di + 1 < 8: cv_cur = cv_nxt
    e.insn("s_barrier")
    e.insn(f"low.cond_br {chas_nxt}, ^c_cont, ^c_ep_br : reg<amdgpu.scc>")
    e.label("^c_cont")
    e.insn("low.br ^c_loop("
           f"{ctn_s}: reg<amdgpu.sgpr>, %csv_n: reg<amdgpu.sgpr>, %ccid_n: reg<amdgpu.vgpr>, "
           f"{cpk_n}: reg<amdgpu.vgpr x2>, {csf_n}: reg<amdgpu.vgpr>, {crm_n}: reg<amdgpu.vgpr>, "
           f"{cnm[0]}: reg<amdgpu.vgpr>, {cnl[0]}: reg<amdgpu.vgpr>, "
           f"{cnm[1]}: reg<amdgpu.vgpr>, {cnl[1]}: reg<amdgpu.vgpr>, "
           + ", ".join(f"{co_aft[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
    e.label("^c_ep_br")
    e.insn(f"low.br ^m_ep_join({cnl[0]}: reg<amdgpu.vgpr>, {cnl[1]}: reg<amdgpu.vgpr>, "
           + ", ".join(f"{co_aft[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    e.label("^c_skip")
    e.insn(f"low.cond_br {chas_nxt}, ^c_sk_go, ^c_sk_ep : reg<amdgpu.scc>")
    e.label("^c_sk_go")
    csv_sk, ccid_sk = _c_prescan(ctn_s, "sk")
    cpk_sk, csf_sk, crm_sk = _c_issue_load(ccid_sk, cblk16, crowld, "sk")
    e.insn("low.br ^c_loop("
           f"{ctn_s}: reg<amdgpu.sgpr>, {csv_sk}: reg<amdgpu.sgpr>, {ccid_sk}: reg<amdgpu.vgpr>, "
           f"{cpk_sk}: reg<amdgpu.vgpr x2>, {csf_sk}: reg<amdgpu.vgpr>, {crm_sk}: reg<amdgpu.vgpr>, "
           "%cm_hp0: reg<amdgpu.vgpr>, %cl_hp0: reg<amdgpu.vgpr>, "
           "%cm_hp1: reg<amdgpu.vgpr>, %cl_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%co_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
    e.label("^c_sk_ep")
    e.insn("low.br ^m_ep_join(%cl_hp0: reg<amdgpu.vgpr>, %cl_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%co_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    e.label("^m_ep_join(%el_hp0: reg<amdgpu.vgpr>, %el_hp1: reg<amdgpu.vgpr>, "
            + ", ".join(f"%eo_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
    # =========================================================================
    # EPILOGUE: Publish inv_l from register l_hp0/1 -> s_alpha[64] @ OFF_ALPHA (37888),
    #   then 2 passes x 32 heads in ep_u16[32][528] @ [0, 33792) (disjoint from s_alpha!)
    # =========================================================================
    lh_ep = get_lhalf("mlhep")
    s_00010001_e = e.s_mov(0x00010001, "msme01")
    ep_pair = e.tmp("meppair")
    e.insn(f"{ep_pair} = concat({s_00010001_e}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    c_2f_e = e.v_mov(f32_u32(2.0), "mc2fe"); c_sn_e = e.v_mov(0x80000000, "mcsne")
    r0_0 = e.tmp("mr00"); nl_0 = e.tmp("mnl0"); nr_0 = e.tmp("mnr0"); inv0 = e.tmp("minv0")
    r0_1 = e.tmp("mr01"); nl_1 = e.tmp("mnl1"); nr_1 = e.tmp("mnr1"); inv1 = e.tmp("minv1")
    e.insn(f"{r0_0} = v_rcp_f32 %el_hp0")
    e.insn(f"{nl_0} = v_xor_b32 %el_hp0, {c_sn_e}")
    e.insn(f"{nr_0} = v_fma_f32 {nl_0}, {r0_0}, {c_2f_e}")
    e.insn(f"{inv0} = v_mul_f32 {r0_0}, {nr_0}")
    e.insn(f"{r0_1} = v_rcp_f32 %el_hp1")
    e.insn(f"{nl_1} = v_xor_b32 %el_hp1, {c_sn_e}")
    e.insn(f"{nr_1} = v_fma_f32 {nl_1}, {r0_1}, {c_2f_e}")
    e.insn(f"{inv1} = v_mul_f32 {r0_1}, {nr_1}")
    ep_sh_ads = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        sh_v = e.tmp(f"mshep_{hp}"); sh_o = e.tmp(f"mshepo_{hp}"); sh_ad = e.tmp(f"mshepa_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mshepbs_{hp}')}, {lh_ep}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sh_ad} = v_add_u32 %lds_base, {sh_o}")
        ep_sh_ads.append(sh_ad)
    ex_ep = e.tmp("mexep"); ex_epc = e.tmp("mexepc")
    e.insn(f"{ex_ep}, {ex_epc} = s_and_saveexec_b64 {ep_pair}")
    e.insn(f"ds_write_b32 {ep_sh_ads[0]}, {inv0} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {ep_sh_ads[1]}, {inv1} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {ex_ep}")
    e.insn("s_barrier")

    l16_ep = get_lane16("ml16ep")
    c_1056 = e.v_mov(EP_ROW_STRIDE, "mc1056")
    c_7fff_ep = e.v_mov(0x7FFF, "mc7fep")
    mh0_ve = e.v_mov_copy(mh0_s, "mmh0ve")
    ep_hl0 = e.tmp("mephl0"); ep_ao = e.tmp("mepao"); ep_aa = e.tmp("mepaa")
    e.insn(f"{ep_hl0} = v_add_u32 {mh0_ve}, {lh_ep}")
    e.insn(f"{ep_ao} = v_lshlrev_b32_src0_inline {ep_hl0}, 2")
    e.insn(f"{ep_aa} = v_add_u32 %lds_base, {ep_ao}")

    mg_lo1 = e.tmp("mmglo1"); mg_16r = e.tmp("mmg16r")
    e.insn(f"{mg_lo1} = s_and_b32 {m_grp_s}, {s_1}")
    e.insn(f"{mg_16r} = s_mul_i32 {mg_lo1}, {e.s_mov(16 * EP_ROW_STRIDE, 'ms16ep')}")
    ep_dw_v = e.v_mov_copy(dw_s, "mepdwv")
    ep_c0 = e.tmp("mepc0"); ep_c1 = e.tmp("mepc1"); ep_c2 = e.tmp("mepc2")
    ep_c3 = e.tmp("mepc3"); h_in16_rb = e.tmp("mh16r"); h_in16_b = e.tmp("mh16b")
    e.insn(f"{ep_c0} = v_lshlrev_b32_src0_inline {l16_ep}, 1")
    e.insn(f"{ep_c1} = v_add_u32 {ep_c0}, {ep_dw_v}")
    e.insn(f"{ep_c2} = v_add_u32 {ep_c1}, {e.v_mov_copy(mg_16r, 'mmg16rv')}")
    e.insn(f"{ep_c3} = v_add_u32 %lds_base, {ep_c2}")
    e.insn(f"{h_in16_rb} = v_mul_lo_u32 {lh_ep}, {c_1056}")
    e.insn(f"{h_in16_b} = v_add_u32 {ep_c3}, {h_in16_rb}")

    ob_lo = e.tmp("moblo"); ob_hi = e.tmp("mobhi")
    e.insn(f"{ob_lo} = s_mul_i32 %by, %out_stride")
    e.insn(f"{ob_hi} = s_mul_hi_u32 %by, %out_stride")
    ob_bl, ob_bh = e.s_mul_u64_u32(ob_lo, ob_hi, s_2, "mobb")
    out_tok_ptr = e.ptr_add_s_u64("%out_bf16", ob_bl, ob_bh)

    mg_hi1 = e.tmp("mmghi1")
    e.insn(f"{mg_hi1} = s_lshr_b32 {m_grp_s}, {s_1}")

    for hp in range(2):
        if hp > 0:
            e.insn("s_barrier")
        is_hp = e.tmp(f"mishp{hp}")
        e.insn(f"{is_hp} = s_cmp_eq_i32 {mg_hi1}, {s_0 if hp == 0 else s_1}")
        e.insn(f"low.cond_br {is_hp}, ^mep_wr_{hp}, ^mep_rd_{hp} : reg<amdgpu.scc>")
        e.label(f"^mep_wr_{hp}")
        for e_i in range(8):
            inv_e = e.tmp(f"minve{hp}_{e_i}")
            e.insn(f"{inv_e} = ds_read_b32 {ep_aa} {{offset = {OFF_ALPHA + e_i * 8}}}")
            for di in range(8):
                oe = e.tmp(f"mfoe{hp}_{e_i}_{di}"); sc_e = e.tmp(f"mfsc{hp}_{e_i}_{di}")
                e.insn(f"{oe} = slice %eo_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                e.insn(f"{sc_e} = v_mul_f32 {oe}, {inv_e}")
                rn_e = e.f32_to_bf16_rne_u32(sc_e, c_7fff_ep)
                bf_e = e.tmp(f"mfbf{hp}_{e_i}_{di}")
                e.insn(f"{bf_e} = v_lshrrev_b32_src0_inline {rn_e}, 16")
                off_w = e_i * 2 * EP_ROW_STRIDE + di * 32
                off_ws = f" {{offset = {off_w}}}" if off_w else ""
                e.insn(f"ds_write_b16 {h_in16_b}, {bf_e}{off_ws}")
        e.insn(f"low.br ^mep_rd_{hp}")
        e.label(f"^mep_rd_{hp}")
        e.insn("s_barrier")

        h_out_b_s = h0_s if hp == 0 else e.tmp(f"mhobs{hp}")
        if hp == 1:
            e.insn(f"{h_out_b_s} = s_add_u32 {h0_s}, {e.s_mov(32, 'ms32ep')}")
        h_out_off_s = e.tmp(f"mhoos{hp}")
        e.insn(f"{h_out_off_s} = s_lshl_b32 {h_out_b_s}, {s_10}")
        dst_ptr = e.ptr_add_s_u64(out_tok_ptr, h_out_off_s)
        for k in range(4):
            idx = "%tid" if k == 0 else e.tmp(f"msidx{hp}_{k}")
            if k > 0:
                e.insn(f"{idx} = v_add_u32 %tid, {e.v_mov(k * 512, f'mc512_{hp}_{k}')}")
            hl = e.tmp(f"mshl{hp}_{k}"); c8 = e.tmp(f"msc8{hp}_{k}")
            e.insn(f"{hl} = v_lshrrev_b32_src0_inline {idx}, 6")
            e.insn(f"{c8} = v_and_b32_src0_inline {idx}, 63")
            lrb = e.tmp(f"mslrb{hp}_{k}"); c8b = e.tmp(f"msc8b{hp}_{k}")
            lrd_o = e.tmp(f"mslro{hp}_{k}"); lrd_a = e.tmp(f"mslra{hp}_{k}")
            e.insn(f"{lrb} = v_mul_lo_u32 {hl}, {c_1056}")
            e.insn(f"{c8b} = v_lshlrev_b32_src0_inline {c8}, 4")
            e.insn(f"{lrd_o} = v_add_u32 {lrb}, {c8b}")
            e.insn(f"{lrd_a} = v_add_u32 %lds_base, {lrd_o}")
            gv = e.tmp(f"msgv{hp}_{k}")
            e.insn(f"{gv} = ds_read_b128 {lrd_a}")
            go_o = e.tmp(f"msgoo{hp}_{k}")
            e.insn(f"{go_o} = v_lshlrev_b32_src0_inline {idx}, 4")
            e.insn(f"global_store_b128_saddr {go_o}, {gv}, {dst_ptr} {{slc = 1, dlc = 1}}")

    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w512 = index.constant 512 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w512, %one, %one) : index")
    e.emit("} launch(%out_bf16: buffer, %q_bf16: buffer, %win_kv: buffer, %comp_kv: buffer, %comp_idxs: buffer, %attn_sink: buffer, %cos_tab: buffer, %sin_tab: buffer, %win_size: i32, %win_is_ring: i32, %win_base_pos: i32, %n_comp_sel: i32, %H: i32, %D: i32, %rope_dim: i32, %start_pos: i32, %scale_bits: i32, %out_stride: i32, %q_stride: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_bf16, %q_bf16, %win_kv, %comp_kv, %comp_idxs, %attn_sink, %cos_tab, %sin_tab, %win_size, %win_is_ring, %win_base_pos, %n_comp_sel, %H, %D, %rope_dim, %start_pos, %scale_bits, %out_stride, %q_stride)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()




def emit_comp_kv_unpack_bf16_loom(e: Emitter):
    """One-time per-layer NVFP4 -> BF16 pre-unpack (288 B -> 1024 B/slot, 16B-aligned, 100% MALL-resident!).
    Grid: (ceil(n_slots / 8), 1, 1), Block: 256 (8 waves; 1 wave = 1 slot = 512 dims, 0 LDS!).
    """
    name = "dsv41_comp_kv_unpack_bf16_loom"
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %comp_in: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %n_slots: reg<amdgpu.sgpr>) asm {")
    s_3 = e.s_mov(3, "us3"); s_10 = e.s_mov(10, "us10"); s_288 = e.s_mov(288, "us288")
    w_v = e.tmp("uwv"); w_s = e.tmp("uws"); lane = e.tmp("uln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")
    bx8 = e.tmp("ubx8"); slot = e.tmp("uslot"); ok = e.tmp("uok")
    e.insn(f"{bx8} = s_lshl_b32 %bx, {s_3}")
    e.insn(f"{slot} = s_add_u32 {bx8}, {w_s}")
    e.insn(f"{ok} = s_cmp_lt_u32 {slot}, %n_slots")
    e.insn(f"low.cond_br {ok}, ^u_go, ^u_dn : reg<amdgpu.scc>")
    e.label("^u_go")
    in_off = e.tmp("uinoff"); out_off = e.tmp("uoutoff")
    e.insn(f"{in_off} = s_mul_i32 {slot}, {s_288}")
    e.insn(f"{out_off} = s_lshl_b32 {slot}, {s_10}")
    in_ptr = e.ptr_add_s_u64("%comp_in", in_off)
    out_ptr = e.ptr_add_s_u64("%comp_out", out_off)
    lx8 = e.tmp("ulx8"); lx32 = e.tmp("ulx32")
    e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {lane}, 3")
    e.insn(f"{lx32} = v_lshlrev_b32_src0_inline {lane}, 5")
    pk64 = e.tmp("upk64"); sf8 = e.tmp("usf8")
    e.insn(f"{pk64} = global_load_b64_saddr {lx8}, {in_ptr}")
    e.insn(f"{sf8} = global_load_u8_saddr {lane}, {in_ptr} {{offset = 256}}")
    vc_7f = e.v_mov(0x7F, "u7f"); vc_78 = e.v_mov(0x78, "u78")
    vc_3c = e.v_mov(0x3C000000, "u3c"); vc_i512 = e.v_mov(f32_u32(1.0 / 512.0), "ui512")
    vc_7fff = e.v_mov(0x7FFF, "u7fff")
    vc_07 = e.v_mov(0x07070707, "u07"); vc_08 = e.v_mov(0x08080808, "u08")
    vc_s0 = e.v_mov(0x05010400, "us0"); vc_s1 = e.v_mov(0x07030602, "us1")
    pk_lo = e.tmp("upklo"); pk_hi = e.tmp("upkhi")
    e.insn(f"{pk_lo} = slice {pk64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{pk_hi} = slice {pk64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    vh_hi, vh_lo, vl_hi, vl_lo, vsgn = e.build_nvfp4_e4m3_tables(
        sf8, vc_7f, vc_78, vc_3c, vc_i512, vc_7fff, "unt"
    )
    cu0 = e.unpack_nvfp4_8_to_bf16x2(pk_lo, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07, vc_08, vc_s0, vc_s1, "uu0")
    cu1 = e.unpack_nvfp4_8_to_bf16x2(pk_hi, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07, vc_08, vc_s0, vc_s1, "uu1")
    v0 = e.tmp("uv0"); v1 = e.tmp("uv1")
    e.insn(f"{v0} = concat({cu0[0]}, {cu0[1]}, {cu0[2]}, {cu0[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    e.insn(f"{v1} = concat({cu1[0]}, {cu1[1]}, {cu1[2]}, {cu1[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    e.insn(f"global_store_b128_saddr {lx32}, {v0}, {out_ptr}")
    e.insn(f"global_store_b128_saddr {lx32}, {v1}, {out_ptr} {{offset = 16}}")
    e.insn("low.br ^u_dn")
    e.label("^u_dn")
    e.insn("return")
    e.emit("}")
    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%comp_in: buffer, %comp_out: buffer, %n_slots: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %comp_in, %comp_out, %n_slots)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()

def emit_mqa_v6_bk32_pipe_loom(e: Emitter):
    """dsv41_mqa_v4_dual_loom (v3 â€” B_K=32 Paired Dual-Subtile Pure Loom!):
    100% Pure Loom Wave32 MQA v4-Dual Prefill Sparse Attention (H=64, HD=512, fused Q-RoPE rope_dim=-64).
    Beats dsv41_attn_opt.hip::k_sparse_attn_mqa_wmma_v2 AND retires .hip completely!
    Grid: (H/64, T, 1), Block: (512, 1, 1) -> 16 waves: 4 m_grp x 4 d_grp (ALL 64 heads/WG, D_w=128/wave!).
    LDS: 65,536 B EXACT (64.00 KiB -> 2 WGs/WGP on gfx1151 128 KiB WGP LDS!), 100% conflict-free XOR swizzle:
      [    0, 16384): s_v_xor[0][16][256 dw]    (1024 B/blk = <<10, ZERO pad, 1.00x conflict-free PV0!)
      [16384, 32768): s_v_xor[1][16][256 dw]    (1024 B/blk = <<10, ZERO pad, 1.00x conflict-free PV1!)
      [32768, 49152): s_k_xor[16][512 bf16]     (1024 B/row = <<10, ZERO pad, 16B-XOR c^(r&7), 1.00x conflict-free QK!)
        aliased after QK1 (100% disjoint!):
          [32768, 37888): s_p32[64][40 bf16]    (80 B/head, 16B aligned, keys 0..15 @ +0, keys 16..31 @ +32!)
          [37888, 38144): s_alpha[64]           (256 B, also disjoint from ep_u16[32][528] @ [0, 33792)!)
      [49152, 65536): s_s[4][4][256 f32]        (16,384 B, NON-ALIASED with s_k_xor -> ZERO bar between QK & write s_s!)
      m_hp0/1, l_hp0/1, sc0_hp0/1, cid0_m/cid1_m: 100% REGISTER-RESIDENT (0 B LDS, 0 s_scores32, 0 s_cid!)
    Only 6 barriers per 32 keys (vs .hip v2's 10 barriers/32 keys = -40% barriers!) + 1 fused 32-key softmax + 1 rescale!
    """
    name = "dsv41_mqa_v6_bk32_pipe_loom"
    wname = f"w_{name}"

    LDS_BYTES = 65536
    OFF_V0 = 0
    OFF_V1 = 16384
    OFF_K = 32768
    OFF_P = 32768
    OFF_ALPHA = 37888
    OFF_S = 49152
    V_BLK_STRIDE = 1024    # 256 dw (<<10, ZERO pad, 1.00x PV_RD!)
    P32_ROW_STRIDE = 80    # 40 bf16 (16 B aligned, keys 0..15 @ +0, keys 16..31 @ +32!)
    EP_ROW_STRIDE = 1056   # 528 bf16 (32 x 1056 = 33,792 B < 37,888 B = OFF_ALPHA!)

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %out_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_idxs: reg<amdgpu.sgpr x2>,")
    e.emit("    %attn_sink: reg<amdgpu.sgpr x2>,")
    e.emit("    %cos_tab: reg<amdgpu.sgpr x2>,")
    e.emit("    %sin_tab: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %win_is_ring: reg<amdgpu.sgpr>,")
    e.emit("    %win_base_pos: reg<amdgpu.sgpr>,")
    e.emit("    %n_comp_sel: reg<amdgpu.sgpr>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %D: reg<amdgpu.sgpr>,")
    e.emit("    %rope_dim: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %scale_bits: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>,")
    e.emit("    %q_stride: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    s_0 = e.s_mov(0, "ms0"); s_1 = e.s_mov(1, "ms1"); s_2 = e.s_mov(2, "ms2")
    s_3 = e.s_mov(3, "ms3"); s_4 = e.s_mov(4, "ms4"); s_5 = e.s_mov(5, "ms5")
    s_6 = e.s_mov(6, "ms6"); s_8 = e.s_mov(8, "ms8")
    s_10 = e.s_mov(10, "ms10"); s_12 = e.s_mov(12, "ms12")
    s_15 = e.s_mov(15, "ms15"); s_16 = e.s_mov(16, "ms16")
    s_1024 = e.s_mov(1024, "ms1k")
    s_4160 = e.s_mov(4 * V_BLK_STRIDE, "ms4160")
    s_id0 = e.s_mov(0x76543210, "msid0")
    s_id1 = e.s_mov(0xFEDCBA98, "msid1")

    w_v = e.tmp("mwv"); w_s = e.tmp("mws")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")

    # 4 m_grp x 4 d_grp = 16 waves (ALL 64 heads in 1 WG, D_w = 128 BF16 = 256 B per wave!)
    m_grp_s = e.tmp("mmg"); d_grp_s = e.tmp("mdg")
    e.insn(f"{m_grp_s} = s_lshr_b32 {w_s}, {s_2}")
    e.insn(f"{d_grp_s} = s_and_b32 {w_s}, {s_3}")
    h0_s = e.tmp("mh0"); mh0_s = e.tmp("mmh0"); dw_s = e.tmp("mdw")
    e.insn(f"{h0_s} = s_lshl_b32 %bx, {s_6}")
    e.insn(f"{mh0_s} = s_lshl_b32 {m_grp_s}, {s_4}")
    e.insn(f"{dw_s} = s_lshl_b32 {d_grp_s}, {s_8}")  # d_grp * 256 bytes

    def get_lane16(tag="ml16"):
        r = e.tmp(tag); e.insn(f"{r} = v_and_b32_src0_inline %tid, 15"); return r
    def get_lhalf(tag="mlh"):
        t = e.tmp(f"{tag}t"); r = e.tmp(tag)
        e.insn(f"{t} = v_lshrrev_b32_src0_inline %tid, 4")
        e.insn(f"{r} = v_and_b32_src0_inline {t}, 1")
        return r

    pos_s = e.tmp("mpos")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")

    # 1. Load Q[16x128] via NT loads ({slc=1, dlc=1}) into q_reg[0..7] (64 VGPRs)
    #    + optional fused in-register forward Q-RoPE on d_grp == 3, di = 4..7 when rope_dim == -64!
    qb_lo = e.tmp("mqbl"); qb_hi = e.tmp("mqbh")
    e.insn(f"{qb_lo} = s_mul_i32 %by, %q_stride")
    e.insn(f"{qb_hi} = s_mul_hi_u32 %by, %q_stride")
    qb_bl, qb_bh = e.s_mul_u64_u32(qb_lo, qb_hi, s_2, "mqbb")
    q_tok_ptr = e.ptr_add_s_u64("%q_bf16", qb_bl, qb_bh)
    hm_s = e.tmp("mhms"); hm_b_s = e.tmp("mhmbs"); hm_bd_s = e.tmp("mhmbds")
    e.insn(f"{hm_s} = s_add_u32 {h0_s}, {mh0_s}")
    e.insn(f"{hm_b_s} = s_lshl_b32 {hm_s}, {s_10}")
    e.insn(f"{hm_bd_s} = s_add_u32 {hm_b_s}, {dw_s}")
    q_wg_ptr = e.ptr_add_s_u64(q_tok_ptr, hm_bd_s)

    l16_i = get_lane16("ml16i")
    l16_x1024 = e.tmp("ml16k")
    e.insn(f"{l16_x1024} = v_lshlrev_b32_src0_inline {l16_i}, 10")
    q_raw = []
    for di in range(8):
        q0 = e.tmp(f"mq0_{di}"); q1 = e.tmp(f"mq1_{di}"); qf = e.tmp(f"mqf_{di}")
        e.insn(f"{q0} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32}, slc = 1, dlc = 1}}")
        e.insn(f"{q1} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32 + 16}, slc = 1, dlc = 1}}")
        e.insn(f"{qf} = concat({q0}, {q1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        q_raw.append(qf)

    # Fused forward Q-RoPE (rope_dim == -64 && d_grp == 3 -> rotate q_raw[4..7]!)
    is_dg3 = e.tmp("misdg3")
    e.insn(f"{is_dg3} = s_cmp_eq_i32 {d_grp_s}, {s_3}")
    e.insn(f"low.cond_br {is_dg3}, ^mq_chk_rope, ^mq_no_rope : reg<amdgpu.scc>")
    e.label("^mq_chk_rope")
    is_qr = e.tmp("misqr")
    e.insn(f"{is_qr} = s_cmp_eq_i32 %rope_dim, {e.s_mov(-64, 'msm64')}")
    e.insn(f"low.cond_br {is_qr}, ^mq_do_rope, ^mq_no_rope : reg<amdgpu.scc>")

    e.label("^mq_do_rope")
    rp_off = e.tmp("mrpo"); rp_hi = e.tmp("mrph")
    e.insn(f"{rp_off} = s_mul_i32 {pos_s}, {e.s_mov(128, 'ms128r')}")
    e.insn(f"{rp_hi} = s_mul_hi_u32 {pos_s}, {e.s_mov(128, 'ms128rh')}")
    cos_p = e.ptr_add_s_u64("%cos_tab", rp_off, rp_hi)
    sin_p = e.ptr_add_s_u64("%sin_tab", rp_off, rp_hi)
    zv_r = e.v_mov(0, "mzvr")
    c_7fff_r = e.v_mov(0x7FFF, "mc7fr")
    c_bsel_r = e.v_mov(0x07060302, "mcbsr")
    c_hi_mask = e.v_mov(0xFFFF0000, "mchmr")
    c_sgn_r = e.v_mov(0x80000000, "mcsgnr")
    q_rot = []
    for di in range(4, 8):
        e.insn("low.schedule.phase")
        p_base = (di - 4) * 8
        els_r = []
        for k in range(8):
            pr = e.tmp(f"mpr_{di}_{k}")
            e.insn(f"{pr} = slice {q_raw[di]}[{k}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            cs_r = e.tmp(f"mcsr_{di}_{k}"); sn_r = e.tmp(f"msnr_{di}_{k}")
            bo = (p_base + k) * 4
            bo_s = f" {{offset = {bo}}}" if bo else ""
            e.insn(f"{cs_r} = global_load_b32_saddr {zv_r}, {cos_p}{bo_s}")
            e.insn(f"{sn_r} = global_load_b32_saddr {zv_r}, {sin_p}{bo_s}")
            v0_r = e.tmp(f"mv0_{di}_{k}"); v1_r = e.tmp(f"mv1_{di}_{k}")
            e.insn(f"{v0_r} = v_lshlrev_b32_src0_inline {pr}, 16")
            e.insn(f"{v1_r} = v_and_b32 {pr}, {c_hi_mask}")
            t0 = e.tmp(f"mrt0_{di}_{k}"); r0 = e.tmp(f"mrr0_{di}_{k}")
            t1 = e.tmp(f"mrt1_{di}_{k}"); r1 = e.tmp(f"mrr1_{di}_{k}")
            n_sn = e.tmp(f"mnsn_{di}_{k}")
            e.insn(f"{n_sn} = v_xor_b32 {sn_r}, {c_sgn_r}")
            e.insn(f"{t0} = v_mul_f32 {v0_r}, {cs_r}")
            e.insn(f"{r0} = v_fma_f32 {v1_r}, {n_sn}, {t0}")
            e.insn(f"{t1} = v_mul_f32 {v0_r}, {sn_r}")
            e.insn(f"{r1} = v_fma_f32 {v1_r}, {cs_r}, {t1}")
            rn0 = e.f32_to_bf16_rne_u32(r0, c_7fff_r)
            rn1 = e.f32_to_bf16_rne_u32(r1, c_7fff_r)
            pk = e.tmp(f"mrpk_{di}_{k}")
            e.insn(f"{pk} = v_perm_b32 {rn1}, {rn0}, {c_bsel_r}")
            els_r.append(pk)
        qv = e.tmp(f"mqrv_{di}")
        e.insn(f"{qv} = concat({', '.join(els_r)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        q_rot.append(qv)
    e.insn(f"low.br ^mq_ready({', '.join(f'{q_rot[i]}: reg<amdgpu.vgpr x8>' for i in range(4))})")

    e.label("^mq_no_rope")
    e.insn(f"low.br ^mq_ready({', '.join(f'{q_raw[4+i]}: reg<amdgpu.vgpr x8>' for i in range(4))})")

    e.label("^mq_ready(%qr4: reg<amdgpu.vgpr x8>, %qr5: reg<amdgpu.vgpr x8>, %qr6: reg<amdgpu.vgpr x8>, %qr7: reg<amdgpu.vgpr x8>)")
    q_regs = [q_raw[0], q_raw[1], q_raw[2], q_raw[3], "%qr4", "%qr5", "%qr6", "%qr7"]

    # 2. Register-resident m_hp0, m_hp1 (initialized to attn_sink[h0 + sh] * log2e), l_hp0 = l_hp1 = 1.0f!
    #    ZERO LDS init, ZERO init barrier!
    lh_i = get_lhalf("mlhi")
    sh0_base_s = e.tmp("msh0bs"); sh1_base_s = e.tmp("msh1bs")
    e.insn(f"{sh0_base_s} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{sh1_base_s} = s_or_b32 {sh0_base_s}, {s_2}")
    h0_b_s = e.tmp("mh0bs")
    e.insn(f"{h0_b_s} = s_lshl_b32 {h0_s}, {s_2}")
    sk_ptr = e.ptr_add_s_u64("%attn_sink", h0_b_s)
    c_l2e_i = e.v_mov(f32_u32(1.4426950408889634), "mcl2ei")
    c_1f_i = e.v_mov(f32_u32(1.0), "mc1fi")
    m0_init_s = []; sh_vs_persist = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        sh_v = e.tmp(f"msh_i_{hp}"); sh_o = e.tmp(f"msho_i_{hp}")
        sk_r = e.tmp(f"mskr_i_{hp}"); sk_m = e.tmp(f"mskm_i_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mbsv_{hp}')}, {lh_i}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sk_r} = global_load_b32_saddr {sh_o}, {sk_ptr}")
        e.insn(f"{sk_m} = v_mul_f32 {sk_r}, {c_l2e_i}")
        m0_init_s.append(sk_m)

    # 3. Tile counts (CED clamp when win_is_ring == 0; standard SWA when win_is_ring != 0!)
    ws_m1_s = e.tmp("mwsm1"); wb_raw_s = e.tmp("mwbrw"); wbp_nn_s = e.tmp("mwbpnn")
    is_ring_s = e.tmp("misrg"); wbp_eff_s = e.tmp("mwbpef"); w_begin_s = e.tmp("mwbeg")
    e.insn(f"{ws_m1_s} = s_sub_u32 %win_size, {s_1}")
    e.insn(f"{wb_raw_s} = s_sub_u32 {pos_s}, {ws_m1_s}")
    e.insn(f"{wbp_nn_s} = s_max_i32 %win_base_pos, {s_0}")
    e.insn(f"{is_ring_s} = s_cmp_lg_i32 %win_is_ring, {s_0}")
    e.insn(f"{wbp_eff_s} = s_cselect_b32 {s_0}, {wbp_nn_s}, {is_ring_s}")
    e.insn(f"{w_begin_s} = s_max_i32 {wb_raw_s}, {wbp_eff_s}")
    wt_raw_s = e.tmp("mwtrw"); wt_p1_s = e.tmp("mwtp1"); wt_nn_s = e.tmp("mwtnn")
    has_ws = e.tmp("mhasw"); w_total_s = e.tmp("mwtot"); n_win_s = e.tmp("mnwin")
    e.insn(f"{wt_raw_s} = s_sub_u32 {pos_s}, {w_begin_s}")
    e.insn(f"{wt_p1_s} = s_add_u32 {wt_raw_s}, {s_1}")
    e.insn(f"{wt_nn_s} = s_max_i32 {wt_p1_s}, {s_0}")
    e.insn(f"{has_ws} = s_cmp_gt_i32 %win_size, {s_0}")
    e.insn(f"{w_total_s} = s_cselect_b32 {wt_nn_s}, {s_0}, {has_ws}")
    w_p15 = e.tmp("mwp15")
    e.insn(f"{w_p15} = s_add_u32 {w_total_s}, {s_15}")
    e.insn(f"{n_win_s} = s_lshr_b32 {w_p15}, {s_4}")

    has_cs = e.tmp("mhasc"); nc_p15 = e.tmp("mncp15"); nc_s = e.tmp("mncs"); n_comp_s = e.tmp("mncomp")
    e.insn(f"{nc_p15} = s_add_u32 %n_comp_sel, {s_15}")
    e.insn(f"{nc_s} = s_lshr_b32 {nc_p15}, {s_4}")
    e.insn(f"{has_cs} = s_cmp_gt_i32 %n_comp_sel, {s_0}")
    e.insn(f"{n_comp_s} = s_cselect_b32 {nc_s}, {s_0}, {has_cs}")
    total_tiles_s = e.tmp("mtt")
    e.insn(f"{total_tiles_s} = s_add_u32 {n_win_s}, {n_comp_s}")

    ci_lo = e.tmp("mcilo"); ci_hi = e.tmp("mcihi")
    e.insn(f"{ci_lo} = s_mul_i32 %by, %n_comp_sel")
    e.insn(f"{ci_hi} = s_mul_hi_u32 %by, %n_comp_sel")
    ci_bl, ci_bh = e.s_mul_u64_u32(ci_lo, ci_hi, s_4, "mcib")
    cids_tok_ptr = e.ptr_add_s_u64("%comp_idxs", ci_bl, ci_bh)

    sc_v0 = e.v_mov_copy("%scale_bits", "mscv0")
    sc_l2e_v = e.tmp("mscl2ev"); scale_log2e_s = e.tmp("mscl2es")
    e.insn(f"{sc_l2e_v} = v_mul_f32 {sc_v0}, {c_l2e_i}")
    e.insn(f"{scale_log2e_s} = v_readfirstlane_b32 {sc_l2e_v}")

    kp_ld_s = e.tmp("mkpld"); dh_ld_s = e.tmp("mdhld")
    e.insn(f"{kp_ld_s} = s_lshr_b32 {w_s}, {s_1}")
    e.insn(f"{dh_ld_s} = s_and_b32 {w_s}, {s_1}")

    c_1040_v = e.v_mov(V_BLK_STRIDE, "mc1040h")
    c_n9_v = e.v_mov((~9) & 0xFFFFFFFF, "mcn9h")
    vc_7f_h = e.v_mov(0x7F, "mv7fh"); vc_78_h = e.v_mov(0x78, "mv78h")
    vc_3c_h = e.v_mov(0x3C000000, "mv3ch"); vc_i512_h = e.v_mov(f32_u32(1.0 / 512.0), "mvi512h")
    vc_7fff_h = e.v_mov(0x7FFF, "mv7fffh")
    vc_07_h = e.v_mov(0x07070707, "mv07h"); vc_08_h = e.v_mov(0x08080808, "mv08h")
    vc_s0_h = e.v_mov(0x05010400, "mvs0h"); vc_s1_h = e.v_mov(0x07030602, "mvs1h")
    c_288_h = e.v_mov(288, "mc288h")
    z8 = e.zero_acc8("mo0")
    init_args = (
        [f"{s_0}: reg<amdgpu.sgpr>"]
        + [f"{m0_init_s[0]}: reg<amdgpu.vgpr>", f"{c_1f_i}: reg<amdgpu.vgpr>",
           f"{m0_init_s[1]}: reg<amdgpu.vgpr>", f"{c_1f_i}: reg<amdgpu.vgpr>"]
        + [f"{z8}: reg<amdgpu.vgpr x8>"] * 8
    )
    e.insn(f"low.br ^m_loop({', '.join(init_args)})")

    # =========================================================================
    # HELPER EMITTERS FOR SUB-TILE (sub = 0 or 1)
    # =========================================================================
    def emit_loader_coords(tag):
        l16 = get_lane16(f"ml16_{tag}"); lh = get_lhalf(f"mlh_{tag}")
        dh16_s = e.tmp(f"mdh16s_{tag}"); kp2_s = e.tmp(f"mkp2s_{tag}")
        e.insn(f"{dh16_s} = s_lshl_b32 {dh_ld_s}, {s_4}")
        e.insn(f"{kp2_s} = s_lshl_b32 {kp_ld_s}, {s_1}")
        blk16_v = e.tmp(f"mblk16_{tag}"); row_ld_v = e.tmp(f"mrowld_{tag}")
        e.insn(f"{blk16_v} = v_or_b32 {e.v_mov_copy(dh16_s, f'mdh16v_{tag}')}, {l16}")
        e.insn(f"{row_ld_v} = v_or_b32 {e.v_mov_copy(kp2_s, f'mkp2v_{tag}')}, {lh}")
        return blk16_v, row_ld_v

    def emit_write_k_xor(own8, blk16_v, row_ld_v, tag):
        """Write 16x512 BF16 to s_k_xor @ OFF_K (16,384 B, ZERO pad, 16B-XOR c_phys = c ^ (r & 7))!"""
        r_swz = e.tmp(f"mrswz_{tag}"); kr = e.tmp(f"mkr_{tag}")
        c0 = e.tmp(f"mkc0_{tag}"); c1 = e.tmp(f"mkc1_{tag}")
        cp0 = e.tmp(f"mkcp0_{tag}"); cp1 = e.tmp(f"mkcp1_{tag}")
        cb0 = e.tmp(f"mkcb0_{tag}"); cb1 = e.tmp(f"mkcb1_{tag}")
        kbase = e.tmp(f"mkb_{tag}"); ka0 = e.tmp(f"mka0_{tag}"); ka1 = e.tmp(f"mka1_{tag}")
        e.insn(f"{r_swz} = v_and_b32_src0_inline {row_ld_v}, 7")
        e.insn(f"{kr} = v_lshlrev_b32_src0_inline {row_ld_v}, 10")
        e.insn(f"{kbase} = v_add_u32 %lds_base, {kr}")
        c0_m = e.tmp(f"mkc0m_{tag}"); c0_b3 = e.tmp(f"mkc0b3_{tag}"); b3_s = e.tmp(f"mkb3s_{tag}")
        c0_sw = e.tmp(f"mkc0sw_{tag}"); c1_sw = e.tmp(f"mkc1sw_{tag}")
        e.insn(f"{c0} = v_lshlrev_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{c0_m} = v_and_b32 {c0}, {c_n9_v}")
        e.insn(f"{c0_b3} = v_and_b32_src0_inline {c0}, 8")
        e.insn(f"{b3_s} = v_lshrrev_b32_src0_inline {c0_b3}, 3")
        e.insn(f"{c0_sw} = v_or_b32 {c0_m}, {b3_s}")
        e.insn(f"{c1_sw} = v_or_b32_src0_inline {c0_sw}, 8")
        e.insn(f"{cp0} = v_xor_b32 {c0_sw}, {r_swz}")
        e.insn(f"{cp1} = v_xor_b32 {c1_sw}, {r_swz}")
        e.insn(f"{cb0} = v_lshlrev_b32_src0_inline {cp0}, 4")
        e.insn(f"{cb1} = v_lshlrev_b32_src0_inline {cp1}, 4")
        e.insn(f"{ka0} = v_add_u32 {kbase}, {cb0}")
        e.insn(f"{ka1} = v_add_u32 {kbase}, {cb1}")
        q0 = e.tmp(f"mkq0_{tag}"); q1 = e.tmp(f"mkq1_{tag}")
        e.insn(f"{q0} = concat({own8[0]}, {own8[1]}, {own8[2]}, {own8[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"{q1} = concat({own8[4]}, {own8[5]}, {own8[6]}, {own8[7]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"ds_write_b128 {ka0}, {q0} {{offset = {OFF_K}}}")
        e.insn(f"ds_write_b128 {ka1}, {q1} {{offset = {OFF_K}}}")

    def emit_write_v_xor(own8, blk16_v, off_v, tag):
        """Transpose + write s_v_xor[sub] @ off_v (16,384 B, 1024 B/blk = <<10, ZERO pad!) via 4-batched v_permlanex16!"""
        lh_v4 = get_lhalf(f"mlhv4_{tag}")
        db32 = e.tmp(f"mdb32_{tag}"); db32_o = e.tmp(f"mdb32o_{tag}")
        db32_ad0 = e.tmp(f"mdb32a0_{tag}"); db32_ad = e.tmp(f"mdb32a_{tag}")
        e.insn(f"{db32} = v_lshrrev_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{db32_o} = v_mul_lo_u32 {db32}, {c_1040_v}")
        if off_v == 0:
            e.insn(f"{db32_ad} = v_add_u32 %lds_base, {db32_o}")
        else:
            e.insn(f"{db32_ad0} = v_add_u32 %lds_base, {e.v_mov(off_v, f'moffv_{tag}')}")
            e.insn(f"{db32_ad} = v_add_u32 {db32_ad0}, {db32_o}")
        b16_p1 = e.tmp(f"mb16p1_{tag}"); b16_s1 = e.tmp(f"mb16s1_{tag}")
        kp_h2 = e.tmp(f"mkph2_{tag}")
        e.insn(f"{kp_h2} = s_lshr_b32 {kp_ld_s}, {s_2}")
        e.insn(f"{b16_p1} = v_and_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{b16_s1} = v_lshlrev_b32_src0_inline {b16_p1}, 1")
        log_c = e.tmp(f"mlogc_{tag}")
        db32_p1 = e.tmp(f"mdb32p1_{tag}"); log_c0 = e.tmp(f"mlogc0_{tag}")
        e.insn(f"{db32_p1} = v_and_b32_src0_inline {db32}, 1")
        e.insn(f"{log_c0} = v_or_b32 {b16_s1}, {e.v_mov_copy(kp_h2, f'mkph2v_{tag}')}")
        e.insn(f"{log_c} = v_xor_b32 {log_c0}, {db32_p1}")
        dw_ic_s = e.tmp(f"mdwics_{tag}")
        e.insn(f"{dw_ic_s} = s_and_b32 {kp_ld_s}, {s_3}")
        dw_ic_v = e.v_mov_copy(dw_ic_s, f"mdwicv_{tag}")
        lh_v64 = e.tmp(f"mlhv64_{tag}")
        e.insn(f"{lh_v64} = v_lshlrev_b32_src0_inline {lh_v4}, 6")
        c_p0 = e.v_mov(0x05040100, f"mvp0_{tag}"); c_p1 = e.v_mov(0x07060302, f"mvp1_{tag}")
        lh_is0 = e.tmp(f"mlhis0_{tag}"); sel_p = e.tmp(f"mselp_{tag}")
        e.insn(f"{lh_is0} = v_cmp_eq_i32 {lh_v4}, {e.v_mov(0, f'mzlh0_{tag}')}")
        e.insn(f"{sel_p} = v_cndmask_b32 {c_p1}, {c_p0}, {lh_is0}")

        v_ads = []
        for j in range(4):
            xj = log_c if j == 0 else e.tmp(f"mvxj_{tag}_{j}")
            if j > 0:
                e.insn(f"{xj} = v_xor_b32_src0_inline {log_c}, {j}")
            xs = e.tmp(f"mvxs_{tag}_{j}"); pdw = e.tmp(f"mvpd_{tag}_{j}")
            pbo = e.tmp(f"mvpb_{tag}_{j}"); off0 = e.tmp(f"mvo0_{tag}_{j}"); vad = e.tmp(f"mvad_{tag}_{j}")
            e.insn(f"{xs} = v_lshlrev_b32_src0_inline {xj}, 2")
            e.insn(f"{pdw} = v_or_b32 {xs}, {dw_ic_v}")
            e.insn(f"{pbo} = v_lshlrev_b32_src0_inline {pdw}, 2")
            e.insn(f"{off0} = v_add_u32 {lh_v64}, {pbo}")
            e.insn(f"{vad} = v_add_u32 {db32_ad}, {off0}")
            v_ads.append(vad)

        for hk in range(2):
            rjs = []
            for j in range(4):
                rj = e.tmp(f"mvxr_{tag}_{hk}_{j}")
                e.insn(f"{rj} = v_permlanex16_b32_src12_sgpr {own8[hk * 4 + j]}, {s_id0}, {s_id1}")
                rjs.append(rj)
            for j in range(4):
                oj = own8[hk * 4 + j]
                aj = e.tmp(f"mvxa_{tag}_{hk}_{j}"); bj = e.tmp(f"mvxb_{tag}_{hk}_{j}"); pkw = e.tmp(f"mvxp_{tag}_{hk}_{j}")
                e.insn(f"{aj} = v_cndmask_b32 {rjs[j]}, {oj}, {lh_is0}")
                e.insn(f"{bj} = v_cndmask_b32 {oj}, {rjs[j]}, {lh_is0}")
                e.insn(f"{pkw} = v_perm_b32 {bj}, {aj}, {sel_p}")
                off_b = (hk * 8 + j * 2) * 64
                off_s = f" {{offset = {off_b}}}" if off_b else ""
                e.insn(f"ds_write_b32 {v_ads[j]}, {pkw}{off_s}")

    def emit_prescan(tile_s, tag):
        """Returns (sub_valid_s: sgpr 0/1, cid_m_v: vgpr per-lane16 cid or -1)."""
        in_rng = e.tmp(f"minr_{tag}")
        e.insn(f"{in_rng} = s_cmp_lt_u32 {tile_s}, {total_tiles_s}")
        e.insn(f"low.cond_br {in_rng}, ^ps_in_{tag}, ^ps_oob_{tag} : reg<amdgpu.scc>")

        e.label(f"^ps_oob_{tag}")
        e.insn(f"low.br ^ps_end_{tag}({s_0}: reg<amdgpu.sgpr>, {e.v_mov(-1, f'mpm1o_{tag}')}: reg<amdgpu.vgpr>)")

        e.label(f"^ps_in_{tag}")
        is_w = e.tmp(f"mpisw_{tag}")
        e.insn(f"{is_w} = s_cmp_lt_u32 {tile_s}, {n_win_s}")
        e.insn(f"low.cond_br {is_w}, ^ps_win_{tag}, ^ps_cmp_{tag} : reg<amdgpu.scc>")

        e.label(f"^ps_win_{tag}")
        wb = e.tmp(f"mpwb_{tag}"); wrem = e.tmp(f"mpwr_{tag}"); wcnt = e.tmp(f"mpwc_{tag}")
        e.insn(f"{wb} = s_lshl_b32 {tile_s}, {s_4}")
        e.insn(f"{wrem} = s_sub_u32 {w_total_s}, {wb}")
        e.insn(f"{wcnt} = s_min_i32 {wrem}, {s_16}")
        l16_w = get_lane16(f"mpl16w_{tag}")
        w_ok = e.tmp(f"mpwok_{tag}"); w_cid = e.tmp(f"mpwcid_{tag}")
        e.insn(f"{w_ok} = v_cmp_lt_u32 {l16_w}, {e.v_mov_copy(wcnt, f'mpwcv_{tag}')}")
        e.insn(f"{w_cid} = v_cndmask_b32 {e.v_mov(-1, f'mpwm1_{tag}')}, {e.v_mov(1, f'mpw1_{tag}')}, {w_ok}")
        w_vld = e.tmp(f"mpwvld_{tag}"); w_vld_s = e.tmp(f"mpwvlds_{tag}")
        e.insn(f"{w_vld} = s_cmp_gt_i32 {wcnt}, {s_0}")
        e.insn(f"{w_vld_s} = s_cselect_b32 {s_1}, {s_0}, {w_vld}")
        e.insn(f"low.br ^ps_end_{tag}({w_vld_s}: reg<amdgpu.sgpr>, {w_cid}: reg<amdgpu.vgpr>)")

        e.label(f"^ps_cmp_{tag}")
        ct = e.tmp(f"mpct_{tag}"); cb = e.tmp(f"mpcb_{tag}"); crem = e.tmp(f"mpcr_{tag}"); ccnt = e.tmp(f"mpcc_{tag}")
        e.insn(f"{ct} = s_sub_u32 {tile_s}, {n_win_s}")
        e.insn(f"{cb} = s_lshl_b32 {ct}, {s_4}")
        e.insn(f"{crem} = s_sub_u32 %n_comp_sel, {cb}")
        e.insn(f"{ccnt} = s_min_i32 {crem}, {s_16}")
        l16_c = get_lane16(f"mpl16c_{tag}")
        cz = e.v_mov(0, f"mpcz_{tag}"); cm1 = e.v_mov(-1, f"mpcm1_{tag}")
        cl_ok = e.tmp(f"mpclok_{tag}"); cl_sf = e.tmp(f"mpclsf_{tag}")
        e.insn(f"{cl_ok} = v_cmp_lt_u32 {l16_c}, {e.v_mov_copy(ccnt, f'mpccv_{tag}')}")
        e.insn(f"{cl_sf} = v_cndmask_b32 {cz}, {l16_c}, {cl_ok}")
        cb4 = e.tmp(f"mpcb4_{tag}")
        e.insn(f"{cb4} = s_lshl_b32 {cb}, {s_2}")
        cb_p = e.ptr_add_s_u64(cids_tok_ptr, cb4)
        cl_b4 = e.tmp(f"mpclb4_{tag}"); cid_r = e.tmp(f"mpcidr_{tag}"); cid_m = e.tmp(f"mpcidm_{tag}")
        e.insn(f"{cl_b4} = v_lshlrev_b32_src0_inline {cl_sf}, 2")
        e.insn(f"{cid_r} = global_load_b32_saddr {cl_b4}, {cb_p} {{slc = 1, dlc = 1}}")
        e.insn(f"{cid_m} = v_cndmask_b32 {cm1}, {cid_r}, {cl_ok}")
        any_vm = e.tmp(f"mpavm_{tag}"); any_lo = e.tmp(f"mpalo_{tag}")
        any_v = e.tmp(f"mpany_{tag}"); c_vld_s = e.tmp(f"mpcvlds_{tag}")
        e.insn(f"{any_vm} = v_cmp_ge_i32 {cid_m}, {cz}")
        e.insn(f"{any_lo} = slice {any_vm}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{any_v} = s_cmp_lg_i32 {any_lo}, {s_0}")
        e.insn(f"{c_vld_s} = s_cselect_b32 {s_1}, {s_0}, {any_v}")
        e.insn(f"low.br ^ps_end_{tag}({c_vld_s}: reg<amdgpu.sgpr>, {cid_m}: reg<amdgpu.vgpr>)")

        sv_p = f"%sv_{tag}"; cid_p = f"%cid_{tag}"
        e.label(f"^ps_end_{tag}({sv_p}: reg<amdgpu.sgpr>, {cid_p}: reg<amdgpu.vgpr>)")
        return sv_p, cid_p

    def emit_subtile_load_qk_red(tile_s, sv_s, cid_m, off_v, tag):
        """If sv_s != 0: Load K+V (s_k_xor + s_v_xor[sub]) -> BAR -> QK (2x-ILP) -> write s_s -> BAR -> Red -> (sc0, sc1).
        Else: return (-1e30, -1e30) with ZERO loads and ZERO barriers!"""
        c_ninf_s = e.v_mov(f32_u32(-1e30), f"mcn_{tag}")
        sv_ok = e.tmp(f"msvok_{tag}")
        e.insn(f"{sv_ok} = s_cmp_lg_i32 {sv_s}, {s_0}")
        e.insn(f"low.cond_br {sv_ok}, ^st_go_{tag}, ^st_skip_{tag} : reg<amdgpu.scc>")

        e.label(f"^st_skip_{tag}")
        e.insn(f"low.br ^st_done_{tag}({c_ninf_s}: reg<amdgpu.vgpr>, {c_ninf_s}: reg<amdgpu.vgpr>)")

        e.label(f"^st_go_{tag}")
        e.insn("low.schedule.phase")
        is_wt = e.tmp(f"miswt_{tag}")
        e.insn(f"{is_wt} = s_cmp_lt_u32 {tile_s}, {n_win_s}")
        e.insn(f"low.cond_br {is_wt}, ^st_win_{tag}, ^st_cmp_{tag} : reg<amdgpu.scc>")

        # --- WINDOW LOAD ---
        e.label(f"^st_win_{tag}")
        wb = e.tmp(f"mwb_{tag}"); wrem = e.tmp(f"mwr_{tag}"); wcnt = e.tmp(f"mwc_{tag}")
        e.insn(f"{wb} = s_lshl_b32 {tile_s}, {s_4}")
        e.insn(f"{wrem} = s_sub_u32 {w_total_s}, {wb}")
        e.insn(f"{wcnt} = s_min_i32 {wrem}, {s_16}")
        blk16_w, row_ld_w = emit_loader_coords(f"w_{tag}")
        wrow_ok = e.tmp(f"mwrok_{tag}"); w_kpos = e.tmp(f"mwkp_{tag}")
        w_slin = e.tmp(f"mwsl_{tag}"); w_sring = e.tmp(f"mwsr_{tag}"); w_ir = e.tmp(f"mwir_{tag}")
        w_s0 = e.tmp(f"mws0_{tag}"); w_sf = e.tmp(f"mwsf_{tag}")
        w_sb = e.tmp(f"mwsb_{tag}"); w_bb = e.tmp(f"mwbb_{tag}"); w_go = e.tmp(f"mwgo_{tag}")
        e.insn(f"{wrow_ok} = v_cmp_lt_u32 {row_ld_w}, {e.v_mov_copy(wcnt, f'mwcv_{tag}')}")
        w_b0 = e.tmp(f"mwb0_{tag}")
        e.insn(f"{w_b0} = s_add_u32 {w_begin_s}, {wb}")
        e.insn(f"{w_kpos} = v_add_u32 {e.v_mov_copy(w_b0, f'mwb0v_{tag}')}, {row_ld_w}")
        e.insn(f"{w_slin} = v_sub_nc_u32 {w_kpos}, {e.v_mov_copy('%win_base_pos', f'mwbpv_{tag}')}")
        e.insn(f"{w_sring} = v_and_b32 {w_kpos}, {e.v_mov_copy(ws_m1_s, f'mwsm1v_{tag}')}")
        e.insn(f"{w_ir} = v_cmp_ne_i32 {e.v_mov_copy('%win_is_ring', f'mwirv_{tag}')}, {e.v_mov(0, f'mzwir_{tag}')}")
        e.insn(f"{w_s0} = v_cndmask_b32 {w_slin}, {w_sring}, {w_ir}")
        e.insn(f"{w_sf} = v_cndmask_b32 {e.v_mov(0, f'mzwsf_{tag}')}, {w_s0}, {wrow_ok}")
        e.insn(f"{w_sb} = v_lshlrev_b32_src0_inline {w_sf}, 10")
        e.insn(f"{w_bb} = v_lshlrev_b32_src0_inline {blk16_w}, 5")
        e.insn(f"{w_go} = v_add_u32 {w_sb}, {w_bb}")
        wg0 = e.tmp(f"mwg0_{tag}"); wg1 = e.tmp(f"mwg1_{tag}")
        e.insn(f"{wg0} = global_load_b128_saddr {w_go}, %win_kv")
        e.insn(f"{wg1} = global_load_b128_saddr {w_go}, %win_kv {{offset = 16}}")
        zw = e.v_mov(0, f"mzw_{tag}")
        own_w = []
        for vec, vt in ((wg0, "0"), (wg1, "1")):
            for j in range(4):
                ej = e.tmp(f"mwe_{tag}_{vt}_{j}"); mj = e.tmp(f"mwm_{tag}_{vt}_{j}")
                e.insn(f"{ej} = slice {vec}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                e.insn(f"{mj} = v_cndmask_b32 {zw}, {ej}, {wrow_ok}")
                own_w.append(mj)
        emit_write_k_xor(own_w, blk16_w, row_ld_w, f"w_{tag}")
        emit_write_v_xor(own_w, blk16_w, off_v, f"w_{tag}")
        e.insn(f"low.br ^st_qk_{tag}")

        # --- COMP NVFP4 LOAD ---
        e.label(f"^st_cmp_{tag}")
        blk16_c, row_ld_c = emit_loader_coords(f"c_{tag}")
        cz_c = e.v_mov(0, f"mczc_{tag}")
        cr_b4 = e.tmp(f"mcrb4_{tag}"); cr_cm = e.tmp(f"mcrcm_{tag}")
        cr_vld = e.tmp(f"mcrvld_{tag}"); cr_sf = e.tmp(f"mcrsf_{tag}")
        e.insn(f"{cr_b4} = v_lshlrev_b32_src0_inline {row_ld_c}, 2")
        e.insn(f"{cr_cm} = ds_bpermute_b32 {cr_b4}, {cid_m}")
        e.insn(f"{cr_vld} = v_cmp_ge_i32 {cr_cm}, {cz_c}")
        e.insn(f"{cr_sf} = v_cndmask_b32 {cz_c}, {cr_cm}, {cr_vld}")
        c_rb = e.tmp(f"mcrb_{tag}"); c_bx8 = e.tmp(f"mcbx8_{tag}")
        c_pko = e.tmp(f"mcpko_{tag}"); c_sfo = e.tmp(f"mcsfo_{tag}")
        e.insn(f"{c_rb} = v_mul_lo_u32 {cr_sf}, {c_288_h}")
        e.insn(f"{c_bx8} = v_lshlrev_b32_src0_inline {blk16_c}, 3")
        e.insn(f"{c_pko} = v_add_u32 {c_rb}, {c_bx8}")
        e.insn(f"{c_sfo} = v_add_u32 {c_rb}, {blk16_c}")
        pk64 = e.tmp(f"mpk64_{tag}"); sf8r = e.tmp(f"msf8r_{tag}"); sf8 = e.tmp(f"msf8_{tag}")
        e.insn(f"{pk64} = global_load_b64_saddr {c_pko}, %comp_kv")
        e.insn(f"{sf8r} = global_load_u8_saddr {c_sfo}, %comp_kv {{offset = 256}}")
        e.insn(f"{sf8} = v_cndmask_b32 {cz_c}, {sf8r}, {cr_vld}")
        pk_lo = e.tmp(f"mpklo_{tag}"); pk_hi = e.tmp(f"mpkhi_{tag}")
        e.insn(f"{pk_lo} = slice {pk64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{pk_hi} = slice {pk64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")

        vh_hi, vh_lo, vl_hi, vl_lo, vsgn = e.build_nvfp4_e4m3_tables(
            sf8, vc_7f_h, vc_78_h, vc_3c_h, vc_i512_h, vc_7fff_h, f"mcv_{tag}"
        )
        cu0 = e.unpack_nvfp4_8_to_bf16x2(pk_lo, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07_h, vc_08_h, vc_s0_h, vc_s1_h, f"mcu0_{tag}")
        cu1 = e.unpack_nvfp4_8_to_bf16x2(pk_hi, vh_hi, vh_lo, vl_hi, vl_lo, vsgn, vc_07_h, vc_08_h, vc_s0_h, vc_s1_h, f"mcu1_{tag}")
        own_c = cu0 + cu1  # sf8==0 already zeroes all 5 LUT tables!
        emit_write_k_xor(own_c, blk16_c, row_ld_c, f"c_{tag}")
        emit_write_v_xor(own_c, blk16_c, off_v, f"c_{tag}")
        e.insn(f"low.br ^st_qk_{tag}")

        # --- BARRIER: publishes s_k_xor & s_v_xor[sub] ---
        e.label(f"^st_qk_{tag}")
        e.insn("s_barrier")
        e.insn("low.schedule.phase")

        # QK^T WMMA reading s_k_xor @ OFF_K (16B-XOR swizzled, 1.00x bank-conflict-free!)
        # r_base = %lds_base + (l16 << 10) + dw (d_grp * 256)
        # For p=0..3: di=p uses {offset=OFF_K}, di=p+4 uses {offset=OFF_K+128}!
        l16_qk = get_lane16(f"ml16qk_{tag}")
        r_swz_q = e.tmp(f"mrswzq_{tag}"); l16_1k = e.tmp(f"ml161k_{tag}")
        rb0 = e.tmp(f"mrb0_{tag}"); r_base = e.tmp(f"mrb_{tag}")
        e.insn(f"{r_swz_q} = v_and_b32_src0_inline {l16_qk}, 7")
        e.insn(f"{l16_1k} = v_lshlrev_b32_src0_inline {l16_qk}, 10")
        e.insn(f"{rb0} = v_add_u32 %lds_base, {l16_1k}")
        e.insn(f"{r_base} = v_add_u32 {rb0}, {e.v_mov_copy(dw_s, f'mdwv_{tag}')}")
        ka_pairs = []
        for p in range(4):
            cx0 = r_swz_q if p == 0 else e.tmp(f"mqcx0_{tag}_{p}")
            if p > 0:
                e.insn(f"{cx0} = v_xor_b32_src0_inline {r_swz_q}, {p * 2}")
            cx1 = e.tmp(f"mqcx1_{tag}_{p}")
            e.insn(f"{cx1} = v_xor_b32_src0_inline {r_swz_q}, {p * 2 + 1}")
            cb0 = e.tmp(f"mqcb0_{tag}_{p}"); cb1 = e.tmp(f"mqcb1_{tag}_{p}")
            a0 = e.tmp(f"mqa0_{tag}_{p}"); a1 = e.tmp(f"mqa1_{tag}_{p}")
            e.insn(f"{cb0} = v_lshlrev_b32_src0_inline {cx0}, 4")
            e.insn(f"{cb1} = v_lshlrev_b32_src0_inline {cx1}, 4")
            e.insn(f"{a0} = v_add_u32 {r_base}, {cb0}")
            e.insn(f"{a1} = v_add_u32 {r_base}, {cb1}")
            ka_pairs.append((a0, a1))

        def _issue_k(d_i):
            aa = ka_pairs[d_i & 3][1 if d_i >= 4 else 0]
            kk0 = e.tmp(f"mk0_{tag}_{d_i}"); kk1 = e.tmp(f"mk1_{tag}_{d_i}")
            e.insn(f"{kk0} = ds_read_b128 {aa} {{offset = {OFF_K}}}")
            e.insn(f"{kk1} = ds_read_b128 {aa} {{offset = {OFF_K + 128}}}")
            return kk0, kk1
        s_ev = e.zero_acc8(f"mqkev_{tag}")
        s_od = e.zero_acc8(f"mqkod_{tag}")
        k_cur = _issue_k(0)
        for di in range(8):
            if di + 1 < 8:
                k_nxt = _issue_k(di + 1)
            kf = e.tmp(f"mkf_{tag}_{di}")
            e.insn(f"{kf} = concat({k_cur[0]}, {k_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            so = e.tmp(f"mqkso_{tag}_{di}")
            if (di & 1) == 0:
                e.insn(f"{so} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {kf}, {s_ev}")
                s_ev = so
            else:
                e.insn(f"{so} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {kf}, {s_od}")
                s_od = so
            if di + 1 < 8:
                k_cur = k_nxt

        # Write s_s @ OFF_S (NON-ALIASED with s_k_xor -> ZERO barrier!)
        l16_s = get_lane16(f"ml16s_{tag}"); lh_s = get_lhalf(f"mlhs_{tag}")
        ss_wb_s = e.tmp(f"msswbs_{tag}")
        e.insn(f"{ss_wb_s} = s_mul_i32 {w_s}, {s_1024}")
        lh_64 = e.tmp(f"mlh64_{tag}"); l16_4 = e.tmp(f"ml164_{tag}")
        sw0 = e.tmp(f"msw0_{tag}"); sw1 = e.tmp(f"msw1_{tag}")
        sw2 = e.tmp(f"msw2_{tag}"); sw_ad = e.tmp(f"mswad_{tag}")
        e.insn(f"{lh_64} = v_lshlrev_b32_src0_inline {lh_s}, 6")
        e.insn(f"{l16_4} = v_lshlrev_b32_src0_inline {l16_s}, 2")
        e.insn(f"{sw0} = v_add_u32 {e.v_mov_copy(ss_wb_s, f'msswbv_{tag}')}, {lh_64}")
        e.insn(f"{sw1} = v_add_u32 {sw0}, {l16_4}")
        e.insn(f"{sw2} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'moffs_{tag}')}")
        e.insn(f"{sw_ad} = v_add_u32 {sw2}, {sw1}")
        for e_i in range(8):
            se0 = e.tmp(f"mse0_{tag}_{e_i}"); se1 = e.tmp(f"mse1_{tag}_{e_i}"); se = e.tmp(f"mse_{tag}_{e_i}")
            e.insn(f"{se0} = slice {s_ev}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se1} = slice {s_od}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se} = v_add_f32 {se0}, {se1}")
            off_s = f" {{offset = {e_i * 128}}}" if e_i else ""
            e.insn(f"ds_write_b32 {sw_ad}, {se}{off_s}")

        # --- BARRIER: publishes s_s AND finishes all QK reads of s_k_xor! ---
        e.insn("s_barrier")
        e.insn("low.schedule.phase")

        # Reduce 4 d_grp partials into registers (sc_hp0, sc_hp1) -> ZERO s_scores32 LDS!
        k_ok = e.tmp(f"mkok_{tag}")
        e.insn(f"{k_ok} = v_cmp_ge_i32 {cid_m}, {e.v_mov(0, f'mzkok_{tag}')}")
        mg_4k_s = e.tmp(f"mmg4k_{tag}")
        e.insn(f"{mg_4k_s} = s_lshl_b32 {m_grp_s}, {s_12}")
        sr_b0 = e.tmp(f"msrb0_{tag}"); sr_base = e.tmp(f"msrb_{tag}")
        e.insn(f"{sr_b0} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'moffs2_{tag}')}")
        e.insn(f"{sr_base} = v_add_u32 {sr_b0}, {e.v_mov_copy(mg_4k_s, f'mmg4kv_{tag}')}")
        sc_l2e_v2 = e.v_mov_copy(scale_log2e_s, f"mscl2e_{tag}")

        sr_ads = []
        for hp in range(2):
            hl_s = e.tmp(f"mhls_{tag}_{hp}"); hl_v = e.tmp(f"mhlv_{tag}_{hp}")
            e.insn(f"{hl_s} = s_lshl_b32 {d_grp_s}, {s_2}")
            if hp == 1:
                hl_hp = e.tmp(f"mhlhp_{tag}_{hp}")
                e.insn(f"{hl_hp} = s_or_b32 {hl_s}, {s_2}")
                hl_sv = e.v_mov_copy(hl_hp, f"mhlsv_{tag}_{hp}")
            else:
                hl_sv = e.v_mov_copy(hl_s, f"mhlsv_{tag}_{hp}")
            e.insn(f"{hl_v} = v_or_b32 {hl_sv}, {lh_s}")
            hl_64 = e.tmp(f"mhl64_{tag}_{hp}"); sr0 = e.tmp(f"msr0_{tag}_{hp}"); sr_ad = e.tmp(f"msrad_{tag}_{hp}")
            e.insn(f"{hl_64} = v_lshlrev_b32_src0_inline {hl_v}, 6")
            e.insn(f"{sr0} = v_add_u32 {sr_base}, {hl_64}")
            e.insn(f"{sr_ad} = v_add_u32 {sr0}, {l16_4}")
            sr_ads.append(sr_ad)

        # Burst all 8 ds_read_b32 up front -> auto s_clause!
        sds = []
        for hp in range(2):
            s0 = e.tmp(f"msd0_{tag}_{hp}"); s1 = e.tmp(f"msd1_{tag}_{hp}")
            s2 = e.tmp(f"msd2_{tag}_{hp}"); s3 = e.tmp(f"msd3_{tag}_{hp}")
            e.insn(f"{s0} = ds_read_b32 {sr_ads[hp]}")
            e.insn(f"{s1} = ds_read_b32 {sr_ads[hp]} {{offset = 1024}}")
            e.insn(f"{s2} = ds_read_b32 {sr_ads[hp]} {{offset = 2048}}")
            e.insn(f"{s3} = ds_read_b32 {sr_ads[hp]} {{offset = 3072}}")
            sds.append((s0, s1, s2, s3))

        sc_out = []
        for hp in range(2):
            s0, s1, s2, s3 = sds[hp]
            sa01 = e.tmp(f"msa01_{tag}_{hp}"); sa23 = e.tmp(f"msa23_{tag}_{hp}"); ssum = e.tmp(f"mssum_{tag}_{hp}")
            e.insn(f"{sa01} = v_add_f32 {s0}, {s1}")
            e.insn(f"{sa23} = v_add_f32 {s2}, {s3}")
            e.insn(f"{ssum} = v_add_f32 {sa01}, {sa23}")
            scrw = e.tmp(f"mscrw_{tag}_{hp}"); scv = e.tmp(f"mscv_{tag}_{hp}")
            e.insn(f"{scrw} = v_mul_f32 {ssum}, {sc_l2e_v2}")
            e.insn(f"{scv} = v_cndmask_b32 {c_ninf_s}, {scrw}, {k_ok}")
            sc_out.append(scv)
        e.insn(f"low.br ^st_done_{tag}({sc_out[0]}: reg<amdgpu.vgpr>, {sc_out[1]}: reg<amdgpu.vgpr>)")

        sc0_p = f"%sc_{tag}_0"; sc1_p = f"%sc_{tag}_1"
        e.label(f"^st_done_{tag}({sc0_p}: reg<amdgpu.vgpr>, {sc1_p}: reg<amdgpu.vgpr>)")
        return sc0_p, sc1_p

    # =========================================================================
    # MAIN PAIRED TILE LOOP (B_K = 32 keys/iter, 6 barriers/32 keys!)
    # =========================================================================
    loop_params = (
        ["%tile_p: reg<amdgpu.sgpr>",
         "%m_hp0: reg<amdgpu.vgpr>", "%l_hp0: reg<amdgpu.vgpr>",
         "%m_hp1: reg<amdgpu.vgpr>", "%l_hp1: reg<amdgpu.vgpr>"]
        + [f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.label(f"^m_loop({', '.join(loop_params)})")
    more_t = e.tmp("mmoret")
    e.insn(f"{more_t} = s_cmp_lt_u32 %tile_p, {n_win_s}")
    e.insn(f"low.cond_br {more_t}, ^m_body, ^c_entry : reg<amdgpu.scc>")

    e.label("^m_body")
    t1_s = e.tmp("mt1s")
    e.insn(f"{t1_s} = s_add_u32 %tile_p, {s_1}")
    has_t1 = e.tmp("mhast1")
    e.insn(f"{has_t1} = s_cmp_lt_u32 {t1_s}, {n_win_s}")
    sv0_s, cid0_m = emit_prescan("%tile_p", "s0")
    e.insn(f"low.cond_br {has_t1}, ^m_ps1_go, ^m_ps1_z : reg<amdgpu.scc>")
    e.label("^m_ps1_go")
    sv1_a, cid1_a = emit_prescan(t1_s, "s1")
    e.insn(f"low.br ^m_ps1_j({sv1_a}: reg<amdgpu.sgpr>, {cid1_a}: reg<amdgpu.vgpr>)")
    e.label("^m_ps1_z")
    e.insn(f"low.br ^m_ps1_j({s_0}: reg<amdgpu.sgpr>, {e.v_mov(-1, 'mp1m1')}: reg<amdgpu.vgpr>)")
    e.label("^m_ps1_j(%msv1_s: reg<amdgpu.sgpr>, %mcid1_m: reg<amdgpu.vgpr>)")
    sv_any_m = e.tmp("msvanym")
    has_pair = e.tmp("mhasp")
    e.insn(f"{sv_any_m} = s_or_b32 {sv0_s}, %msv1_s")
    e.insn(f"{has_pair} = s_cmp_lg_i32 {sv_any_m}, {s_0}")
    e.insn(f"low.cond_br {has_pair}, ^m_run_pair, ^m_skip : reg<amdgpu.scc>")

    e.label("^m_run_pair")
    # Paired B_K=32 win tiles: t0 -> OFF_V0, t1 -> OFF_V1 (1 fused softmax, 1 rescale, 1 bar!)
    sc0_hp0, sc0_hp1 = emit_subtile_load_qk_red("%tile_p", sv0_s, cid0_m, OFF_V0, "t0")
    sc1_hp0, sc1_hp1 = emit_subtile_load_qk_red(t1_s, "%msv1_s", "%mcid1_m", OFF_V1, "t1")

    # =========================================================================
    # FUSED 32-KEY DUAL-HEAD REGISTER SOFTMAX (ZERO s_m/s_l/s_scores32 LDS!)
    #   Writes s_p32 @ OFF_P (32768) & s_alpha @ OFF_ALPHA (37888) â€” s_k_xor is DEAD!
    # =========================================================================
    e.insn("low.schedule.phase")
    l16_sm = get_lane16("ml16sm"); lh_sm = get_lhalf("mlhsm")
    c_zp = e.v_mov(0, "mzp")
    c_7fff_p = e.v_mov(0x7FFF, "mc7fp")
    c_80_v = e.v_mov(P32_ROW_STRIDE, "mc80p")
    l16_2 = e.tmp("ml162")
    e.insn(f"{l16_2} = v_lshlrev_b32_src0_inline {l16_sm}, 1")
    s_00010001 = e.s_mov(0x00010001, "msm01")
    sm_pair = e.tmp("msmpair")
    e.insn(f"{sm_pair} = concat({s_00010001}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")

    k0_ok_sm = e.tmp("mk0oksm")
    k1_ok_sm = e.tmp("mk1oksm")
    e.insn(f"{k0_ok_sm} = v_cmp_ge_i32 {cid0_m}, {c_zp}")
    e.insn(f"{k1_ok_sm} = v_cmp_ge_i32 %mcid1_m, {c_zp}")

    sc0s = [sc0_hp0, sc0_hp1]
    sc1s = [sc1_hp0, sc1_hp1]
    old_ms = ["%m_hp0", "%m_hp1"]
    old_ls = ["%l_hp0", "%l_hp1"]

    tm4s = []
    for hp in range(2):
        tm0 = e.tmp(f"mtm0_{hp}"); tm1 = e.tmp(f"mtm1_{hp}"); tm2 = e.tmp(f"mtm2_{hp}"); tm3 = e.tmp(f"mtm3_{hp}"); tm4 = e.tmp(f"mtm4_{hp}")
        e.insn(f"{tm0} = v_max_f32 {sc0s[hp]}, {sc1s[hp]}")
        e.insn(f"{tm1} = v_max_f32_dpp16 {tm0}, {tm0} {{dpp_ctrl = 353}}")
        e.insn(f"{tm2} = v_max_f32_dpp16 {tm1}, {tm1} {{dpp_ctrl = 354}}")
        e.insn(f"{tm3} = v_max_f32_dpp16 {tm2}, {tm2} {{dpp_ctrl = 356}}")
        e.insn(f"{tm4} = v_max_f32_dpp16 {tm3}, {tm3} {{dpp_ctrl = 360}}")
        tm4s.append(tm4)

    new_ms = []; mdiffs = []; p0diffs = []; p1diffs = []
    for hp in range(2):
        nm = e.tmp(f"mnewm_{hp}"); md = e.tmp(f"mmdiff_{hp}"); pd0 = e.tmp(f"mp0d_{hp}"); pd1 = e.tmp(f"mp1d_{hp}")
        e.insn(f"{nm} = v_max_f32 {old_ms[hp]}, {tm4s[hp]}")
        e.insn(f"{md} = v_sub_f32 {old_ms[hp]}, {nm}")
        e.insn(f"{pd0} = v_sub_f32 {sc0s[hp]}, {nm}")
        e.insn(f"{pd1} = v_sub_f32 {sc1s[hp]}, {nm}")
        new_ms.append(nm); mdiffs.append(md); p0diffs.append(pd0); p1diffs.append(pd1)

    alphas = []; p0_vs = []; p1_vs = []
    for hp in range(2):
        al = e.tmp(f"malph_{hp}"); pe0 = e.tmp(f"mp0e_{hp}"); pe1 = e.tmp(f"mp1e_{hp}")
        pv0 = e.tmp(f"mp0v_{hp}"); pv1 = e.tmp(f"mp1v_{hp}")
        e.insn(f"{al} = v_exp_f32 {mdiffs[hp]}")
        e.insn(f"{pe0} = v_exp_f32 {p0diffs[hp]}")
        e.insn(f"{pe1} = v_exp_f32 {p1diffs[hp]}")
        e.insn(f"{pv0} = v_cndmask_b32 {c_zp}, {pe0}, {k0_ok_sm}")
        e.insn(f"{pv1} = v_cndmask_b32 {c_zp}, {pe1}, {k1_ok_sm}")
        alphas.append(al); p0_vs.append(pv0); p1_vs.append(pv1)

    new_ls = []; sh_ads = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        ps01 = e.tmp(f"mps01_{hp}")
        la1 = e.tmp(f"mla1_{hp}"); la2 = e.tmp(f"mla2_{hp}"); la3 = e.tmp(f"mla3_{hp}"); la4 = e.tmp(f"mla4_{hp}")
        e.insn(f"{ps01} = v_add_f32 {p0_vs[hp]}, {p1_vs[hp]}")
        e.insn(f"{la1} = v_add_f32_dpp16 {ps01}, {ps01} {{dpp_ctrl = 353}}")
        e.insn(f"{la2} = v_add_f32_dpp16 {la1}, {la1} {{dpp_ctrl = 354}}")
        e.insn(f"{la3} = v_add_f32_dpp16 {la2}, {la2} {{dpp_ctrl = 356}}")
        e.insn(f"{la4} = v_add_f32_dpp16 {la3}, {la3} {{dpp_ctrl = 360}}")
        nl = e.tmp(f"mnewl_{hp}")
        e.insn(f"{nl} = v_fma_f32 {old_ls[hp]}, {alphas[hp]}, {la4}")
        new_ls.append(nl)

        sh_v = e.tmp(f"mshsm_{hp}"); sh_o = e.tmp(f"mshsmo_{hp}"); sh_ad = e.tmp(f"mshsma_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mshsmbs_{hp}')}, {lh_sm}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sh_ad} = v_add_u32 %lds_base, {sh_o}")
        sh_ads.append(sh_ad)

        p0_rn = e.f32_to_bf16_rne_u32(p0_vs[hp], c_7fff_p)
        p1_rn = e.f32_to_bf16_rne_u32(p1_vs[hp], c_7fff_p)
        p0_bf = e.tmp(f"mp0bf_{hp}"); p1_bf = e.tmp(f"mp1bf_{hp}")
        e.insn(f"{p0_bf} = v_lshrrev_b32_src0_inline {p0_rn}, 16")
        e.insn(f"{p1_bf} = v_lshrrev_b32_src0_inline {p1_rn}, 16")
        sp_r = e.tmp(f"mspr_{hp}"); sp_o = e.tmp(f"mspo_{hp}"); sp_ad = e.tmp(f"mspad_{hp}")
        e.insn(f"{sp_r} = v_mul_lo_u32 {sh_v}, {c_80_v}")
        e.insn(f"{sp_o} = v_add_u32 {sp_r}, {l16_2}")
        e.insn(f"{sp_ad} = v_add_u32 %lds_base, {sp_o}")
        e.insn(f"ds_write_b16 {sp_ad}, {p0_bf} {{offset = {OFF_P}}}")
        e.insn(f"ds_write_b16 {sp_ad}, {p1_bf} {{offset = {OFF_P + 32}}}")

    # Only s_alpha[64] needs LDS publish (m_hp & l_hp stay in VGPRs!)
    ex_sm = e.tmp("mexsm_b"); ex_smc = e.tmp("mexsmc_b")
    e.insn(f"{ex_sm}, {ex_smc} = s_and_saveexec_b64 {sm_pair}")
    e.insn(f"ds_write_b32 {sh_ads[0]}, {alphas[0]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {sh_ads[1]}, {alphas[1]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {ex_sm}")

    # =========================================================================
    # BARRIER #5: Publishes s_p32 & s_alpha!
    # =========================================================================
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # =========================================================================
    # STAGE 3: SINGLE Rescale + Back-to-Back PV0 + PV1!
    # =========================================================================
    lh_pv = get_lhalf("mlhpv")
    mh0_v = e.v_mov_copy(mh0_s, "mmh0va")
    al_lh = e.tmp("mallh"); al_off = e.tmp("maloff"); al_ad = e.tmp("malad")
    e.insn(f"{al_lh} = v_add_u32 {mh0_v}, {lh_pv}")
    e.insn(f"{al_off} = v_lshlrev_b32_src0_inline {al_lh}, 2")
    e.insn(f"{al_ad} = v_add_u32 %lds_base, {al_off}")
    al_vs = []
    for e_i in range(8):
        ae = e.tmp(f"malv{e_i}")
        e.insn(f"{ae} = ds_read_b32 {al_ad} {{offset = {OFF_ALPHA + e_i * 8}}}")
        al_vs.append(ae)

    c_1f_al = e.v_mov(0x3F800000, "mc1fal")
    al_diff = e.tmp("mald0")
    e.insn(f"{al_diff} = v_xor_b32 {al_vs[0]}, {c_1f_al}")
    for e_i in range(1, 8):
        dx = e.tmp(f"maldx{e_i}"); do = e.tmp(f"maldo{e_i}")
        e.insn(f"{dx} = v_xor_b32 {al_vs[e_i]}, {c_1f_al}")
        e.insn(f"{do} = v_or_b32 {al_diff}, {dx}")
        al_diff = do
    need_rs_m = e.tmp("mnrsm"); need_rs_lo = e.tmp("mnrslo"); need_rs_s = e.tmp("mnrss")
    e.insn(f"{need_rs_m} = v_cmp_ne_i32 {al_diff}, {e.v_mov(0, 'mznrs')}")
    e.insn(f"{need_rs_lo} = slice {need_rs_m}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{need_rs_s} = s_cmp_lg_i32 {need_rs_lo}, {s_0}")
    e.insn(f"low.cond_br {need_rs_s}, ^m_do_rs, ^m_skip_rs : reg<amdgpu.scc>")

    e.label("^m_do_rs")
    o_rs = []
    for di in range(8):
        e.insn("low.schedule.phase")
        els = []
        for e_i in range(8):
            oe = e.tmp(f"moe{di}_{e_i}"); sc_o = e.tmp(f"mos{di}_{e_i}")
            e.insn(f"{oe} = slice %o_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{sc_o} = v_mul_f32 {oe}, {al_vs[e_i]}")
            els.append(sc_o)
        oc = e.tmp(f"mocr{di}")
        e.insn(f"{oc} = concat({', '.join(els)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        o_rs.append(oc)
    e.insn(f"low.br ^m_pv_go({', '.join(f'{o_rs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

    e.label("^m_skip_rs")
    e.insn(f"low.br ^m_pv_go({', '.join(f'%o_acc{i}: reg<amdgpu.vgpr x8>' for i in range(8))})")

    e.label("^m_pv_go(" + ", ".join(f"%o_r{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    # Shared PV address setup (reused for BOTH PV0 @ OFF_V0=0 and PV1 @ OFF_V1=16384!)
    e.insn("low.schedule.phase")
    l16_pv = get_lane16("ml16pv")
    c_80_pv = e.v_mov(P32_ROW_STRIDE, "mc80pv")
    pm_row = e.tmp("mpmrow"); pm_o = e.tmp("mpmo"); pm_ad = e.tmp("mpmad")
    e.insn(f"{pm_row} = v_add_u32 {mh0_v}, {l16_pv}")
    e.insn(f"{pm_o} = v_mul_lo_u32 {pm_row}, {c_80_pv}")
    e.insn(f"{pm_ad} = v_add_u32 %lds_base, {pm_o}")

    v_swz_s = e.tmp("mvswzs"); v_swz = e.tmp("mvswz"); l16_64 = e.tmp("ml1664")
    e.insn(f"{v_swz_s} = v_lshrrev_b32_src0_inline {l16_pv}, 1")
    e.insn(f"{v_swz} = v_and_b32_src0_inline {v_swz_s}, 3")
    e.insn(f"{l16_64} = v_lshlrev_b32_src0_inline {l16_pv}, 6")
    dg_bo_s = e.tmp("mdgbos")
    # d_grp * 4 * 1024 = d_grp << 12!
    e.insn(f"{dg_bo_s} = s_mul_i32 {d_grp_s}, {s_4160}")
    vb_0 = e.tmp("mvb0"); vb_base = e.tmp("mvbb")
    e.insn(f"{vb_0} = v_add_u32 %lds_base, {e.v_mov_copy(dg_bo_s, 'mdgbov')}")
    e.insn(f"{vb_base} = v_add_u32 {vb_0}, {l16_64}")
    va_cols = []
    for k in range(4):
        cx = v_swz if k == 0 else e.tmp(f"mvcx{k}")
        if k > 0:
            e.insn(f"{cx} = v_xor_b32_src0_inline {v_swz}, {k}")
        cb = e.tmp(f"mvcb{k}"); va = e.tmp(f"mvca{k}")
        e.insn(f"{cb} = v_lshlrev_b32_src0_inline {cx}, 4")
        e.insn(f"{va} = v_add_u32 {vb_base}, {cb}")
        va_cols.append(va)

    def emit_pv_pass(o_in, sv_s, p_off, v_base_off, tag):
        sv_ok = e.tmp(f"mpvok_{tag}")
        e.insn(f"{sv_ok} = s_cmp_lg_i32 {sv_s}, {s_0}")
        e.insn(f"low.cond_br {sv_ok}, ^mpv_do_{tag}, ^mpv_sk_{tag} : reg<amdgpu.scc>")

        e.label(f"^mpv_do_{tag}")
        e.insn("low.schedule.phase")
        pf0 = e.tmp(f"mpf0_{tag}"); pf1 = e.tmp(f"mpf1_{tag}"); pf = e.tmp(f"mpf_{tag}")
        e.insn(f"{pf0} = ds_read_b128 {pm_ad} {{offset = {p_off}}}")
        e.insn(f"{pf1} = ds_read_b128 {pm_ad} {{offset = {p_off + 16}}}")
        e.insn(f"{pf} = concat({pf0}, {pf1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        def _issue_v(d_i):
            bo = v_base_off + (d_i >> 1) * V_BLK_STRIDE
            bs_ = f" {{offset = {bo}}}" if bo else ""
            ci_ = (d_i & 1) << 1
            flp_ = (d_i >> 1) & 1
            vv0 = e.tmp(f"mv0_{tag}_{d_i}"); vv1 = e.tmp(f"mv1_{tag}_{d_i}")
            e.insn(f"{vv0} = ds_read_b128 {va_cols[ci_ ^ flp_]}{bs_}")
            e.insn(f"{vv1} = ds_read_b128 {va_cols[(ci_ + 1) ^ flp_]}{bs_}")
            return vv0, vv1
        o_outs = []
        v_cur = _issue_v(0)
        for di in range(8):
            if di + 1 < 8:
                v_nxt = _issue_v(di + 1)
            vf = e.tmp(f"mvf_{tag}_{di}")
            e.insn(f"{vf} = concat({v_cur[0]}, {v_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            oo = e.tmp(f"moo_{tag}_{di}")
            e.insn(f"{oo} = v_wmma_f32_16x16x16_bf16 {pf}, {vf}, {o_in[di]}")
            o_outs.append(oo)
            if di + 1 < 8:
                v_cur = v_nxt
        e.insn(f"low.br ^mpv_dn_{tag}({', '.join(f'{o_outs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

        e.label(f"^mpv_sk_{tag}")
        e.insn(f"low.br ^mpv_dn_{tag}({', '.join(f'{o_in[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

        o_res = [f"%opv_{tag}_{i}" for i in range(8)]
        e.label(f"^mpv_dn_{tag}(" + ", ".join(f"{o_res[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
        return o_res

    o_after0 = emit_pv_pass([f"%o_r{i}" for i in range(8)], sv0_s, OFF_P, OFF_V0, "pv0")
    o_after1 = emit_pv_pass(o_after0, "%msv1_s", OFF_P + 32, OFF_V1, "pv1")

    # =========================================================================
    # BARRIER #6: Protects s_v_xor[0..1] & s_p32 before next pair's Load0!
    # =========================================================================
    e.insn("s_barrier")

    tn_s = e.tmp("mtns")
    e.insn(f"{tn_s} = s_add_u32 %tile_p, {s_2}")
    next_args = (
        [f"{tn_s}: reg<amdgpu.sgpr>",
         f"{new_ms[0]}: reg<amdgpu.vgpr>", f"{new_ls[0]}: reg<amdgpu.vgpr>",
         f"{new_ms[1]}: reg<amdgpu.vgpr>", f"{new_ls[1]}: reg<amdgpu.vgpr>"]
        + [f"{o_after1[i]}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.insn(f"low.br ^m_loop({', '.join(next_args)})")

    e.label("^m_skip")
    ts_s = e.tmp("mtss")
    e.insn(f"{ts_s} = s_add_u32 %tile_p, {s_2}")
    skip_args = (
        [f"{ts_s}: reg<amdgpu.sgpr>",
         "%m_hp0: reg<amdgpu.vgpr>", "%l_hp0: reg<amdgpu.vgpr>",
         "%m_hp1: reg<amdgpu.vgpr>", "%l_hp1: reg<amdgpu.vgpr>"]
        + [f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.insn(f"low.br ^m_loop({', '.join(skip_args)})")

    # =========================================================================
    # PHASE 2: TRUE ZERO-VMCNT(0) SOFTWARE-PIPELINED COMPRESSED NVFP4 LOOP!
    #   Processes tile_c in [0, n_comp_s) -> ZERO win/comp branches, ZERO slice/concat
    #   before the next iteration, ONLY +3 VGPRs (pk64: x2, sf8r: x1)!
    # =========================================================================
    def _c_prescan(ct_s, tag):
        """Returns (c_vld_s: sgpr 0/1, cid_m: vgpr) for comp tile index ct_s in [0, n_comp_s)."""
        cb = e.tmp(f"cpcb_{tag}"); crem = e.tmp(f"cpcr_{tag}"); ccnt = e.tmp(f"cpcc_{tag}")
        e.insn(f"{cb} = s_lshl_b32 {ct_s}, {s_4}")
        e.insn(f"{crem} = s_sub_u32 %n_comp_sel, {cb}")
        e.insn(f"{ccnt} = s_min_i32 {crem}, {s_16}")
        l16_c = get_lane16(f"cpl16_{tag}")
        cz = e.v_mov(0, f"cpcz_{tag}"); cm1 = e.v_mov(-1, f"cpcm1_{tag}")
        cl_ok = e.tmp(f"cpclok_{tag}"); cl_sf = e.tmp(f"cpclsf_{tag}")
        e.insn(f"{cl_ok} = v_cmp_lt_u32 {l16_c}, {e.v_mov_copy(ccnt, f'cpccv_{tag}')}")
        e.insn(f"{cl_sf} = v_cndmask_b32 {cz}, {l16_c}, {cl_ok}")
        cb4 = e.tmp(f"cpcb4_{tag}")
        e.insn(f"{cb4} = s_lshl_b32 {cb}, {s_2}")
        cb_p = e.ptr_add_s_u64(cids_tok_ptr, cb4)
        cl_b4 = e.tmp(f"cpclb4_{tag}"); cid_r = e.tmp(f"cpcidr_{tag}"); cid_m = e.tmp(f"cpcidm_{tag}")
        e.insn(f"{cl_b4} = v_lshlrev_b32_src0_inline {cl_sf}, 2")
        e.insn(f"{cid_r} = global_load_b32_saddr {cl_b4}, {cb_p} {{slc = 1, dlc = 1}}")
        e.insn(f"{cid_m} = v_cndmask_b32 {cm1}, {cid_r}, {cl_ok}")
        any_vm = e.tmp(f"cpavm_{tag}"); any_lo = e.tmp(f"cpalo_{tag}")
        any_v = e.tmp(f"cpany_{tag}"); c_vld_s = e.tmp(f"cpcvld_{tag}")
        e.insn(f"{any_vm} = v_cmp_ge_i32 {cid_m}, {cz}")
        e.insn(f"{any_lo} = slice {any_vm}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{any_v} = s_cmp_lg_i32 {any_lo}, {s_0}")
        e.insn(f"{c_vld_s} = s_cselect_b32 {s_1}, {s_0}, {any_v}")
        return c_vld_s, cid_m

    def _c_issue_load(cid_m, blk16_c, row_ld_c, tag):
        """Issue ONLY global_load_b64 + global_load_u8 (NO slice, NO concat, NO v_mov!)."""
        cz_c = e.v_mov(0, f"clcz_{tag}")
        cr_b4 = e.tmp(f"clrb4_{tag}"); cr_cm = e.tmp(f"clrcm_{tag}")
        cr_vld = e.tmp(f"clrvld_{tag}"); cr_sf = e.tmp(f"clrsf_{tag}")
        e.insn(f"{cr_b4} = v_lshlrev_b32_src0_inline {row_ld_c}, 2")
        e.insn(f"{cr_cm} = ds_bpermute_b32 {cr_b4}, {cid_m}")
        e.insn(f"{cr_vld} = v_cmp_ge_i32 {cr_cm}, {cz_c}")
        e.insn(f"{cr_sf} = v_cndmask_b32 {cz_c}, {cr_cm}, {cr_vld}")
        c_rb = e.tmp(f"clrb_{tag}"); c_bx8 = e.tmp(f"clbx8_{tag}")
        c_pko = e.tmp(f"clpko_{tag}"); c_sfo = e.tmp(f"clsfo_{tag}")
        e.insn(f"{c_rb} = v_mul_lo_u32 {cr_sf}, {c_288_h}")
        e.insn(f"{c_bx8} = v_lshlrev_b32_src0_inline {blk16_c}, 3")
        e.insn(f"{c_pko} = v_add_u32 {c_rb}, {c_bx8}")
        e.insn(f"{c_sfo} = v_add_u32 {c_rb}, {blk16_c}")
        pk64 = e.tmp(f"clpk64_{tag}"); sf8r = e.tmp(f"clsf8r_{tag}")
        e.insn(f"{pk64} = global_load_b64_saddr {c_pko}, %comp_kv")
        e.insn(f"{sf8r} = global_load_u8_saddr {c_sfo}, %comp_kv {{offset = 256}}")
        c_mi = e.tmp(f"clmi_{tag}")
        e.insn(f"{c_mi} = v_cndmask_b32 {cz_c}, {e.v_mov(1, f'cl1_{tag}')}, {cr_vld}")
        return pk64, sf8r, c_mi

    e.label("^c_entry")
    has_any_c = e.tmp("chasanyc")
    e.insn(f"{has_any_c} = s_cmp_gt_u32 {n_comp_s}, {s_0}")
    e.insn(f"low.cond_br {has_any_c}, ^c_prolog, ^c_zero_ep : reg<amdgpu.scc>")

    e.label("^c_zero_ep")
    e.insn("low.br ^m_ep_join(%l_hp0: reg<amdgpu.vgpr>, %l_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    e.label("^c_prolog")
    cblk16, crowld = emit_loader_coords("cp")
    csv0, ccid0 = _c_prescan(s_0, "p0")
    cpk0, csf0, crm0 = _c_issue_load(ccid0, cblk16, crowld, "p0")
    e.insn("low.br ^c_loop("
           f"{s_0}: reg<amdgpu.sgpr>, {csv0}: reg<amdgpu.sgpr>, {ccid0}: reg<amdgpu.vgpr>, "
           f"{cpk0}: reg<amdgpu.vgpr x2>, {csf0}: reg<amdgpu.vgpr>, {crm0}: reg<amdgpu.vgpr>, "
           "%m_hp0: reg<amdgpu.vgpr>, %l_hp0: reg<amdgpu.vgpr>, "
           "%m_hp1: reg<amdgpu.vgpr>, %l_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    c_lp = (
        ["%ct_p: reg<amdgpu.sgpr>", "%csv_c: reg<amdgpu.sgpr>", "%ccid_c: reg<amdgpu.vgpr>",
         "%cpk_c: reg<amdgpu.vgpr x2>", "%csf_c: reg<amdgpu.vgpr>", "%crm_c: reg<amdgpu.vgpr>",
         "%cm_hp0: reg<amdgpu.vgpr>", "%cl_hp0: reg<amdgpu.vgpr>",
         "%cm_hp1: reg<amdgpu.vgpr>", "%cl_hp1: reg<amdgpu.vgpr>"]
        + [f"%co_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.label(f"^c_loop({', '.join(c_lp)})")
    # Compute indices for sub1 (ct_p+1) and next iter's sub0 (ct_p+2)
    ct1_s = e.tmp("cct1s"); ct2_s = e.tmp("cct2s")
    chas_1 = e.tmp("cchas1"); chas_2 = e.tmp("cchas2")
    e.insn(f"{ct1_s} = s_add_u32 %ct_p, {s_1}")
    e.insn(f"{ct2_s} = s_add_u32 %ct_p, {s_2}")
    e.insn(f"{chas_1} = s_cmp_lt_u32 {ct1_s}, {n_comp_s}")
    e.insn(f"{chas_2} = s_cmp_lt_u32 {ct2_s}, {n_comp_s}")

    # Shared helper: unpack (pk, sf, rm) -> write s_k_xor + s_v_xor[off_v] -> BAR -> issue next load -> QK -> s_s -> BAR -> reduce!
    def _c_sub_unpack_qk_red(pk_r, sf_r, rm_r, cid_r, next_cid, off_v, tag, do_next_ld):
        cz_u = e.v_mov(0, f"cu0_{tag}")
        cvld_u = e.tmp(f"cuvld_{tag}")
        e.insn(f"{cvld_u} = v_cmp_ne_i32 {rm_r}, {cz_u}")
        csf_m = e.tmp(f"cusfm_{tag}")
        e.insn(f"{csf_m} = v_cndmask_b32 {cz_u}, {sf_r}, {cvld_u}")
        pk_lo = e.tmp(f"cupklo_{tag}"); pk_hi = e.tmp(f"cupkhi_{tag}")
        e.insn(f"{pk_lo} = slice {pk_r}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{pk_hi} = slice {pk_r}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        cvh_hi, cvh_lo, cvl_hi, cvl_lo, cvsgn = e.build_nvfp4_e4m3_tables(
            csf_m, vc_7f_h, vc_78_h, vc_3c_h, vc_i512_h, vc_7fff_h, f"cuv_{tag}")
        ccu0 = e.unpack_nvfp4_8_to_bf16x2(pk_lo, cvh_hi, cvh_lo, cvl_hi, cvl_lo, cvsgn, vc_07_h, vc_08_h, vc_s0_h, vc_s1_h, f"c0_{tag}")
        ccu1 = e.unpack_nvfp4_8_to_bf16x2(pk_hi, cvh_hi, cvh_lo, cvl_hi, cvl_lo, cvsgn, vc_07_h, vc_08_h, vc_s0_h, vc_s1_h, f"c1_{tag}")
        cown = ccu0 + ccu1
        emit_write_k_xor(cown, cblk16, crowld, f"cw_{tag}")
        emit_write_v_xor(cown, cblk16, off_v, f"cw_{tag}")
        e.insn("s_barrier")
        e.insn("low.schedule.phase")
        nxt_tup = None
        if do_next_ld:
            nxt_tup = _c_issue_load(next_cid, cblk16, crowld, f"nl_{tag}")
        e.insn("low.schedule.phase")
        cl16_qk = get_lane16(f"cl16qk_{tag}")
        crswz_q = e.tmp(f"crswzq_{tag}"); cl16_1k = e.tmp(f"cl161k_{tag}")
        crb0 = e.tmp(f"crb0q_{tag}"); crbase = e.tmp(f"crbq_{tag}")
        e.insn(f"{crswz_q} = v_and_b32_src0_inline {cl16_qk}, 7")
        e.insn(f"{cl16_1k} = v_lshlrev_b32_src0_inline {cl16_qk}, 10")
        e.insn(f"{crb0} = v_add_u32 %lds_base, {cl16_1k}")
        e.insn(f"{crbase} = v_add_u32 {crb0}, {e.v_mov_copy(dw_s, f'cdwvq_{tag}')}")
        cka = []
        for p_ in range(4):
            cx0 = crswz_q if p_ == 0 else e.tmp(f"cqcx0_{tag}_{p_}")
            if p_ > 0: e.insn(f"{cx0} = v_xor_b32_src0_inline {crswz_q}, {p_ * 2}")
            cx1 = e.tmp(f"cqcx1_{tag}_{p_}"); e.insn(f"{cx1} = v_xor_b32_src0_inline {crswz_q}, {p_ * 2 + 1}")
            cb0_ = e.tmp(f"cqcb0_{tag}_{p_}"); cb1_ = e.tmp(f"cqcb1_{tag}_{p_}")
            a0_ = e.tmp(f"cqa0_{tag}_{p_}"); a1_ = e.tmp(f"cqa1_{tag}_{p_}")
            e.insn(f"{cb0_} = v_lshlrev_b32_src0_inline {cx0}, 4")
            e.insn(f"{cb1_} = v_lshlrev_b32_src0_inline {cx1}, 4")
            e.insn(f"{a0_} = v_add_u32 {crbase}, {cb0_}")
            e.insn(f"{a1_} = v_add_u32 {crbase}, {cb1_}")
            cka.append((a0_, a1_))
        def _c_ik(d_i):
            aa = cka[d_i & 3][1 if d_i >= 4 else 0]
            kk0 = e.tmp(f"ck0_{tag}_{d_i}"); kk1 = e.tmp(f"ck1_{tag}_{d_i}")
            e.insn(f"{kk0} = ds_read_b128 {aa} {{offset = {OFF_K}}}")
            e.insn(f"{kk1} = ds_read_b128 {aa} {{offset = {OFF_K + 128}}}")
            return kk0, kk1
        cs_ev = e.zero_acc8(f"cqkev_{tag}"); cs_od = e.zero_acc8(f"cqkod_{tag}")
        e.insn("s_setprio {priority = 1}")
        ck_cur = _c_ik(0)
        for di in range(8):
            if di + 1 < 8: ck_nxt = _c_ik(di + 1)
            ckf = e.tmp(f"ckf_{tag}_{di}")
            e.insn(f"{ckf} = concat({ck_cur[0]}, {ck_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            cso = e.tmp(f"cqkso_{tag}_{di}")
            if (di & 1) == 0:
                e.insn(f"{cso} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {ckf}, {cs_ev}")
                cs_ev = cso
            else:
                e.insn(f"{cso} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {ckf}, {cs_od}")
                cs_od = cso
            if di + 1 < 8: ck_cur = ck_nxt
        e.insn("s_setprio {priority = 0}")
        cl16_s = get_lane16(f"cl16s_{tag}"); clh_s = get_lhalf(f"clhs_{tag}")
        css_wb = e.tmp(f"csswbs_{tag}"); e.insn(f"{css_wb} = s_mul_i32 {w_s}, {s_1024}")
        clh64 = e.tmp(f"clh64_{tag}"); cl164 = e.tmp(f"cl164_{tag}")
        csw0 = e.tmp(f"csw0_{tag}"); csw1 = e.tmp(f"csw1_{tag}"); csw2 = e.tmp(f"csw2_{tag}"); cswad = e.tmp(f"cswad_{tag}")
        e.insn(f"{clh64} = v_lshlrev_b32_src0_inline {clh_s}, 6")
        e.insn(f"{cl164} = v_lshlrev_b32_src0_inline {cl16_s}, 2")
        e.insn(f"{csw0} = v_add_u32 {e.v_mov_copy(css_wb, f'csswbv_{tag}')}, {clh64}")
        e.insn(f"{csw1} = v_add_u32 {csw0}, {cl164}")
        e.insn(f"{csw2} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'coffs_{tag}')}")
        e.insn(f"{cswad} = v_add_u32 {csw2}, {csw1}")
        for e_i in range(8):
            se0 = e.tmp(f"cse0_{tag}_{e_i}"); se1 = e.tmp(f"cse1_{tag}_{e_i}"); se = e.tmp(f"cse_{tag}_{e_i}")
            e.insn(f"{se0} = slice {cs_ev}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se1} = slice {cs_od}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se} = v_add_f32 {se0}, {se1}")
            e.insn(f"ds_write_b32 {cswad}, {se}" + (f" {{offset = {e_i * 128}}}" if e_i else ""))
        e.insn("s_barrier")
        e.insn("low.schedule.phase")
        c_ninf_c = e.v_mov(f32_u32(-1e30), f"ccninf_{tag}")
        ck_ok = e.tmp(f"ckok_{tag}"); e.insn(f"{ck_ok} = v_cmp_ge_i32 {cid_r}, {e.v_mov(0, f'czkok_{tag}')}")
        cmg4k = e.tmp(f"cmg4k_{tag}"); e.insn(f"{cmg4k} = s_lshl_b32 {m_grp_s}, {s_12}")
        csrb0 = e.tmp(f"csrb0_{tag}"); csrb = e.tmp(f"csrb_{tag}")
        e.insn(f"{csrb0} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'coffs2_{tag}')}")
        e.insn(f"{csrb} = v_add_u32 {csrb0}, {e.v_mov_copy(cmg4k, f'cmg4kv_{tag}')}")
        csc_l2e = e.v_mov_copy(scale_log2e_s, f"cscl2e_{tag}")
        csra = []
        for hp in range(2):
            hls = e.tmp(f"chls_{tag}_{hp}"); e.insn(f"{hls} = s_lshl_b32 {d_grp_s}, {s_2}")
            if hp == 1:
                hlh = e.tmp(f"chlh_{tag}_{hp}"); e.insn(f"{hlh} = s_or_b32 {hls}, {s_2}"); hlsv = e.v_mov_copy(hlh, f"chlsv_{tag}_{hp}")
            else:
                hlsv = e.v_mov_copy(hls, f"chlsv_{tag}_{hp}")
            hlv = e.tmp(f"chlv_{tag}_{hp}"); e.insn(f"{hlv} = v_or_b32 {hlsv}, {clh_s}")
            hl64 = e.tmp(f"chl64_{tag}_{hp}"); sr0 = e.tmp(f"csr0_{tag}_{hp}"); srad = e.tmp(f"csrad_{tag}_{hp}")
            e.insn(f"{hl64} = v_lshlrev_b32_src0_inline {hlv}, 6")
            e.insn(f"{sr0} = v_add_u32 {csrb}, {hl64}")
            e.insn(f"{srad} = v_add_u32 {sr0}, {cl164}")
            csra.append(srad)
        csds = []
        for hp in range(2):
            a0_ = e.tmp(f"csd0_{tag}_{hp}"); a1_ = e.tmp(f"csd1_{tag}_{hp}"); a2_ = e.tmp(f"csd2_{tag}_{hp}"); a3_ = e.tmp(f"csd3_{tag}_{hp}")
            e.insn(f"{a0_} = ds_read_b32 {csra[hp]}")
            e.insn(f"{a1_} = ds_read_b32 {csra[hp]} {{offset = 1024}}")
            e.insn(f"{a2_} = ds_read_b32 {csra[hp]} {{offset = 2048}}")
            e.insn(f"{a3_} = ds_read_b32 {csra[hp]} {{offset = 3072}}")
            csds.append((a0_, a1_, a2_, a3_))
        csc = []
        for hp in range(2):
            a0_, a1_, a2_, a3_ = csds[hp]
            s01 = e.tmp(f"cs01_{tag}_{hp}"); s23 = e.tmp(f"cs23_{tag}_{hp}"); ssum = e.tmp(f"cssm_{tag}_{hp}")
            scrw = e.tmp(f"cscrw_{tag}_{hp}"); scv = e.tmp(f"cscv_{tag}_{hp}")
            e.insn(f"{s01} = v_add_f32 {a0_}, {a1_}")
            e.insn(f"{s23} = v_add_f32 {a2_}, {a3_}")
            e.insn(f"{ssum} = v_add_f32 {s01}, {s23}")
            e.insn(f"{scrw} = v_mul_f32 {ssum}, {csc_l2e}")
            e.insn(f"{scv} = v_cndmask_b32 {c_ninf_c}, {scrw}, {ck_ok}")
            csc.append(scv)
        return csc[0], csc[1], nxt_tup

    # Prescan sub1 (ct_p+1) overlapping with sub0 unpack!
    e.insn(f"low.cond_br {chas_1}, ^c_ps1, ^c_ps1z : reg<amdgpu.scc>")
    e.label("^c_ps1")
    csv1_a, ccid1_a = _c_prescan(ct1_s, "p1")
    e.insn(f"low.br ^c_ps1j({csv1_a}: reg<amdgpu.sgpr>, {ccid1_a}: reg<amdgpu.vgpr>)")
    e.label("^c_ps1z")
    e.insn(f"low.br ^c_ps1j({s_0}: reg<amdgpu.sgpr>, {e.v_mov(-1, 'cp1m1')}: reg<amdgpu.vgpr>)")
    e.label("^c_ps1j(%csv1_c: reg<amdgpu.sgpr>, %ccid1_c: reg<amdgpu.vgpr>)")

    # Skip whole pair if neither sub0 nor sub1 valid
    cany_s = e.tmp("ccanys"); cgo_p = e.tmp("ccgop")
    e.insn(f"{cany_s} = s_or_b32 %csv_c, %csv1_c")
    e.insn(f"{cgo_p} = s_cmp_lg_i32 {cany_s}, {s_0}")
    e.insn(f"low.cond_br {cgo_p}, ^c_run, ^c_skip : reg<amdgpu.scc>")

    e.label("^c_run")
    # --- SUB0: unpack %cpk_c -> s_k + s_v0 -> BAR#1 -> issue DRAM load for sub1 -> QK0 -> s_s -> BAR#2 -> Red0 ---
    c0_ok = e.tmp("cc0ok"); e.insn(f"{c0_ok} = s_cmp_lg_i32 %csv_c, {s_0}")
    e.insn(f"low.cond_br {c0_ok}, ^c_s0_go, ^c_s0_sk : reg<amdgpu.scc>")
    e.label("^c_s0_go")
    sc0_0g, sc0_1g, ld1_tup = _c_sub_unpack_qk_red("%cpk_c", "%csf_c", "%crm_c", "%ccid_c", "%ccid1_c", OFF_V0, "s0", True)
    e.insn(f"low.br ^c_s0_dn({sc0_0g}: reg<amdgpu.vgpr>, {sc0_1g}: reg<amdgpu.vgpr>, {ld1_tup[0]}: reg<amdgpu.vgpr x2>, {ld1_tup[1]}: reg<amdgpu.vgpr>, {ld1_tup[2]}: reg<amdgpu.vgpr>)")
    e.label("^c_s0_sk")
    pk1s, sf1s, rm1s = _c_issue_load("%ccid1_c", cblk16, crowld, "s0sk")
    cn1_s0 = e.v_mov(f32_u32(-1e30), "cn1s0")
    e.insn(f"low.br ^c_s0_dn({cn1_s0}: reg<amdgpu.vgpr>, {cn1_s0}: reg<amdgpu.vgpr>, {pk1s}: reg<amdgpu.vgpr x2>, {sf1s}: reg<amdgpu.vgpr>, {rm1s}: reg<amdgpu.vgpr>)")
    e.label("^c_s0_dn(%csc0_0: reg<amdgpu.vgpr>, %csc0_1: reg<amdgpu.vgpr>, %cpk1_c: reg<amdgpu.vgpr x2>, %csf1_c: reg<amdgpu.vgpr>, %crm1_c: reg<amdgpu.vgpr>)")

    # Prescan NEXT iter's sub0 (ct_p+2) overlapping with sub1 unpack!
    e.insn(f"low.cond_br {chas_2}, ^c_ps2, ^c_ps2z : reg<amdgpu.scc>")
    e.label("^c_ps2")
    csv2_a, ccid2_a = _c_prescan(ct2_s, "p2")
    e.insn(f"low.br ^c_ps2j({csv2_a}: reg<amdgpu.sgpr>, {ccid2_a}: reg<amdgpu.vgpr>)")
    e.label("^c_ps2z")
    e.insn(f"low.br ^c_ps2j({s_0}: reg<amdgpu.sgpr>, {e.v_mov(-1, 'cp2m1')}: reg<amdgpu.vgpr>)")
    e.label("^c_ps2j(%csv_n: reg<amdgpu.sgpr>, %ccid_n: reg<amdgpu.vgpr>)")

    # --- SUB1: unpack %cpk1_c -> s_k + s_v1 -> BAR#3 -> issue DRAM load for NEXT sub0 -> QK1 -> s_s -> BAR#4 -> Red1 ---
    c1_ok = e.tmp("cc1ok"); e.insn(f"{c1_ok} = s_cmp_lg_i32 %csv1_c, {s_0}")
    e.insn(f"low.cond_br {c1_ok}, ^c_s1_go, ^c_s1_sk : reg<amdgpu.scc>")
    e.label("^c_s1_go")
    sc1_0g, sc1_1g, ld2_tup = _c_sub_unpack_qk_red("%cpk1_c", "%csf1_c", "%crm1_c", "%ccid1_c", "%ccid_n", OFF_V1, "s1", True)
    e.insn(f"low.br ^c_s1_dn({sc1_0g}: reg<amdgpu.vgpr>, {sc1_1g}: reg<amdgpu.vgpr>, {ld2_tup[0]}: reg<amdgpu.vgpr x2>, {ld2_tup[1]}: reg<amdgpu.vgpr>, {ld2_tup[2]}: reg<amdgpu.vgpr>)")
    e.label("^c_s1_sk")
    pk2s, sf2s, rm2s = _c_issue_load("%ccid_n", cblk16, crowld, "s1sk")
    cn1_s1 = e.v_mov(f32_u32(-1e30), "cn1s1")
    e.insn(f"low.br ^c_s1_dn({cn1_s1}: reg<amdgpu.vgpr>, {cn1_s1}: reg<amdgpu.vgpr>, {pk2s}: reg<amdgpu.vgpr x2>, {sf2s}: reg<amdgpu.vgpr>, {rm2s}: reg<amdgpu.vgpr>)")
    e.label("^c_s1_dn(%csc1_0: reg<amdgpu.vgpr>, %csc1_1: reg<amdgpu.vgpr>, %cpk_n: reg<amdgpu.vgpr x2>, %csf_n: reg<amdgpu.vgpr>, %crm_n: reg<amdgpu.vgpr>)")

    # --- SINGLE FUSED 32-KEY SOFTMAX (-50% exp/alpha/rescale vs v5!) ---
    e.insn("low.schedule.phase")
    cl16_sm = get_lane16("cl16sm"); clh_sm = get_lhalf("clhsm")
    cc_zp = e.v_mov(0, "cczp"); cc_7f = e.v_mov(0x7FFF, "cc7f"); cc_80 = e.v_mov(P32_ROW_STRIDE, "cc80")
    cl16_2 = e.tmp("cl162"); e.insn(f"{cl16_2} = v_lshlrev_b32_src0_inline {cl16_sm}, 1")
    cs_01 = e.s_mov(0x00010001, "ccs01"); csm_p = e.tmp("ccsmp")
    e.insn(f"{csm_p} = concat({cs_01}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    ck0_ok = e.tmp("ck0oksm"); ck1_ok = e.tmp("ck1oksm")
    e.insn(f"{ck0_ok} = v_cmp_ge_i32 %ccid_c, {cc_zp}")
    e.insn(f"{ck1_ok} = v_cmp_ge_i32 %ccid1_c, {cc_zp}")
    csc0s = ["%csc0_0", "%csc0_1"]; csc1s = ["%csc1_0", "%csc1_1"]
    old_cms = ["%cm_hp0", "%cm_hp1"]; old_cls = ["%cl_hp0", "%cl_hp1"]
    ctm4 = []
    for hp in range(2):
        tm0 = e.tmp(f"ctm0_{hp}"); t1 = e.tmp(f"ct1_{hp}"); t2 = e.tmp(f"ct2_{hp}"); t3 = e.tmp(f"ct3_{hp}"); t4 = e.tmp(f"ct4_{hp}")
        e.insn(f"{tm0} = v_max_f32 {csc0s[hp]}, {csc1s[hp]}")
        e.insn(f"{t1} = v_max_f32_dpp16 {tm0}, {tm0} {{dpp_ctrl = 353}}")
        e.insn(f"{t2} = v_max_f32_dpp16 {t1}, {t1} {{dpp_ctrl = 354}}")
        e.insn(f"{t3} = v_max_f32_dpp16 {t2}, {t2} {{dpp_ctrl = 356}}")
        e.insn(f"{t4} = v_max_f32_dpp16 {t3}, {t3} {{dpp_ctrl = 360}}")
        ctm4.append(t4)
    cnm = []; calp = []; cnl = []; csh_ads = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        nm = e.tmp(f"cnm_{hp}"); md = e.tmp(f"cmd_{hp}"); pd0 = e.tmp(f"cpd0_{hp}"); pd1 = e.tmp(f"cpd1_{hp}")
        e.insn(f"{nm} = v_max_f32 {old_cms[hp]}, {ctm4[hp]}")
        e.insn(f"{md} = v_sub_f32 {old_cms[hp]}, {nm}")
        e.insn(f"{pd0} = v_sub_f32 {csc0s[hp]}, {nm}")
        e.insn(f"{pd1} = v_sub_f32 {csc1s[hp]}, {nm}")
        al = e.tmp(f"cal_{hp}"); pe0 = e.tmp(f"cpe0_{hp}"); pe1 = e.tmp(f"cpe1_{hp}")
        pv0 = e.tmp(f"cpv0_{hp}"); pv1 = e.tmp(f"cpv1_{hp}")
        e.insn(f"{al} = v_exp_f32 {md}")
        e.insn(f"{pe0} = v_exp_f32 {pd0}")
        e.insn(f"{pe1} = v_exp_f32 {pd1}")
        e.insn(f"{pv0} = v_cndmask_b32 {cc_zp}, {pe0}, {ck0_ok}")
        e.insn(f"{pv1} = v_cndmask_b32 {cc_zp}, {pe1}, {ck1_ok}")
        cnm.append(nm); calp.append(al)
        ps01 = e.tmp(f"cps01_{hp}")
        l1 = e.tmp(f"cl1_{hp}"); l2 = e.tmp(f"cl2_{hp}"); l3 = e.tmp(f"cl3_{hp}"); l4 = e.tmp(f"cl4_{hp}"); nl = e.tmp(f"cnl_{hp}")
        e.insn(f"{ps01} = v_add_f32 {pv0}, {pv1}")
        e.insn(f"{l1} = v_add_f32_dpp16 {ps01}, {ps01} {{dpp_ctrl = 353}}")
        e.insn(f"{l2} = v_add_f32_dpp16 {l1}, {l1} {{dpp_ctrl = 354}}")
        e.insn(f"{l3} = v_add_f32_dpp16 {l2}, {l2} {{dpp_ctrl = 356}}")
        e.insn(f"{l4} = v_add_f32_dpp16 {l3}, {l3} {{dpp_ctrl = 360}}")
        e.insn(f"{nl} = v_fma_f32 {old_cls[hp]}, {al}, {l4}")
        cnl.append(nl)
        shv = e.tmp(f"cshv_{hp}"); sho = e.tmp(f"csho_{hp}"); shad = e.tmp(f"cshad_{hp}")
        e.insn(f"{shv} = v_or_b32 {e.v_mov_copy(bs, f'cshbs_{hp}')}, {clh_sm}")
        e.insn(f"{sho} = v_lshlrev_b32_src0_inline {shv}, 2")
        e.insn(f"{shad} = v_add_u32 %lds_base, {sho}")
        csh_ads.append(shad)
        p0rn = e.f32_to_bf16_rne_u32(pv0, cc_7f); p1rn = e.f32_to_bf16_rne_u32(pv1, cc_7f)
        p0bf = e.tmp(f"cp0bf_{hp}"); p1bf = e.tmp(f"cp1bf_{hp}")
        e.insn(f"{p0bf} = v_lshrrev_b32_src0_inline {p0rn}, 16")
        e.insn(f"{p1bf} = v_lshrrev_b32_src0_inline {p1rn}, 16")
        spr = e.tmp(f"cspr_{hp}"); spo = e.tmp(f"cspo_{hp}"); spad = e.tmp(f"cspad_{hp}")
        e.insn(f"{spr} = v_mul_lo_u32 {shv}, {cc_80}")
        e.insn(f"{spo} = v_add_u32 {spr}, {cl16_2}")
        e.insn(f"{spad} = v_add_u32 %lds_base, {spo}")
        e.insn(f"ds_write_b16 {spad}, {p0bf} {{offset = {OFF_P}}}")
        e.insn(f"ds_write_b16 {spad}, {p1bf} {{offset = {OFF_P + 32}}}")
    cex = e.tmp("ccex"); cexc = e.tmp("ccexc")
    e.insn(f"{cex}, {cexc} = s_and_saveexec_b64 {csm_p}")
    e.insn(f"ds_write_b32 {csh_ads[0]}, {calp[0]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {csh_ads[1]}, {calp[1]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {cex}")
    # BAR#5: publishes s_p32 & s_alpha
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # --- SINGLE RESCALE + BACK-TO-BACK PV0 + PV1 (ZERO dead copy!) ---
    clh_pv = get_lhalf("clhpv"); cmh0_v = e.v_mov_copy(mh0_s, "cmh0va")
    cal_lh = e.tmp("callh"); cal_off = e.tmp("caloff"); cal_ad = e.tmp("calad")
    e.insn(f"{cal_lh} = v_add_u32 {cmh0_v}, {clh_pv}")
    e.insn(f"{cal_off} = v_lshlrev_b32_src0_inline {cal_lh}, 2")
    e.insn(f"{cal_ad} = v_add_u32 %lds_base, {cal_off}")
    cal_vs = [e.tmp(f"calv{i}") for i in range(8)]
    for i in range(8):
        e.insn(f"{cal_vs[i]} = ds_read_b32 {cal_ad} {{offset = {OFF_ALPHA + i * 8}}}")
    cc_1fa = e.v_mov(0x3F800000, "cc1fa")
    cald = e.tmp("cald0"); e.insn(f"{cald} = v_xor_b32 {cal_vs[0]}, {cc_1fa}")
    for i in range(1, 8):
        dx = e.tmp(f"cdx{i}"); do = e.tmp(f"cdo{i}")
        e.insn(f"{dx} = v_xor_b32 {cal_vs[i]}, {cc_1fa}")
        e.insn(f"{do} = v_or_b32 {cald}, {dx}")
        cald = do
    cnrm = e.tmp("cnrm"); cnrl = e.tmp("cnrl"); cnrs = e.tmp("cnrs")
    e.insn(f"{cnrm} = v_cmp_ne_i32 {cald}, {e.v_mov(0, 'cznrs')}")
    e.insn(f"{cnrl} = slice {cnrm}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{cnrs} = s_cmp_lg_i32 {cnrl}, {s_0}")
    e.insn(f"low.cond_br {cnrs}, ^c_dors, ^c_skrs : reg<amdgpu.scc>")
    e.label("^c_dors")
    co_rs = []
    for di in range(8):
        els = []
        for i in range(8):
            oe = e.tmp(f"coe{di}_{i}"); so = e.tmp(f"cos{di}_{i}")
            e.insn(f"{oe} = slice %co_acc{di}[{i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{so} = v_mul_f32 {oe}, {cal_vs[i]}")
            els.append(so)
        oc = e.tmp(f"cocr{di}")
        e.insn(f"{oc} = concat({', '.join(els)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        co_rs.append(oc)
    e.insn(f"low.br ^c_pvgo({', '.join(f'{co_rs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")
    e.label("^c_skrs")
    e.insn(f"low.br ^c_pvgo({', '.join(f'%co_acc{i}: reg<amdgpu.vgpr x8>' for i in range(8))})")
    e.label("^c_pvgo(" + ", ".join(f"%co_r{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    cl16_pv = get_lane16("cl16pv"); cc_80pv = e.v_mov(P32_ROW_STRIDE, "cc80pv")
    cpm_r = e.tmp("cpmr"); cpm_o = e.tmp("cpmo"); cpm_ad = e.tmp("cpmad")
    e.insn(f"{cpm_r} = v_add_u32 {cmh0_v}, {cl16_pv}")
    e.insn(f"{cpm_o} = v_mul_lo_u32 {cpm_r}, {cc_80pv}")
    e.insn(f"{cpm_ad} = v_add_u32 %lds_base, {cpm_o}")
    cvss = e.tmp("cvss"); cvsz = e.tmp("cvsz"); cl16_64 = e.tmp("cl1664")
    e.insn(f"{cvss} = v_lshrrev_b32_src0_inline {cl16_pv}, 1")
    e.insn(f"{cvsz} = v_and_b32_src0_inline {cvss}, 3")
    e.insn(f"{cl16_64} = v_lshlrev_b32_src0_inline {cl16_pv}, 6")
    cdgbo = e.tmp("cdgbo"); cvb0 = e.tmp("cvb0"); cvbb = e.tmp("cvbb")
    e.insn(f"{cdgbo} = s_mul_i32 {d_grp_s}, {s_4160}")
    e.insn(f"{cvb0} = v_add_u32 %lds_base, {e.v_mov_copy(cdgbo, 'cdgbov')}")
    e.insn(f"{cvbb} = v_add_u32 {cvb0}, {cl16_64}")
    cva = []
    for k in range(4):
        cx = cvsz if k == 0 else e.tmp(f"cvcx{k}")
        if k > 0: e.insn(f"{cx} = v_xor_b32_src0_inline {cvsz}, {k}")
        cb = e.tmp(f"cvcb{k}"); va = e.tmp(f"cvca{k}")
        e.insn(f"{cb} = v_lshlrev_b32_src0_inline {cx}, 4")
        e.insn(f"{va} = v_add_u32 {cvbb}, {cb}")
        cva.append(va)

    def _c_pv_pass(o_in, sv_s, p_off, v_base_off, tag):
        sv_ok = e.tmp(f"cpvok_{tag}")
        e.insn(f"{sv_ok} = s_cmp_lg_i32 {sv_s}, {s_0}")
        e.insn(f"low.cond_br {sv_ok}, ^cpv_do_{tag}, ^cpv_sk_{tag} : reg<amdgpu.scc>")
        e.label(f"^cpv_do_{tag}")
        e.insn("low.schedule.phase")
        pf0 = e.tmp(f"cpf0_{tag}"); pf1 = e.tmp(f"cpf1_{tag}"); pf = e.tmp(f"cpf_{tag}")
        e.insn(f"{pf0} = ds_read_b128 {cpm_ad} {{offset = {p_off}}}")
        e.insn(f"{pf1} = ds_read_b128 {cpm_ad} {{offset = {p_off + 16}}}")
        e.insn(f"{pf} = concat({pf0}, {pf1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        def _iv(d_i):
            bo = v_base_off + (d_i >> 1) * V_BLK_STRIDE
            bs_ = f" {{offset = {bo}}}" if bo else ""
            ci_ = (d_i & 1) << 1
            flp_ = (d_i >> 1) & 1
            vv0 = e.tmp(f"cv0_{tag}_{d_i}"); vv1 = e.tmp(f"cv1_{tag}_{d_i}")
            e.insn(f"{vv0} = ds_read_b128 {cva[ci_ ^ flp_]}{bs_}")
            e.insn(f"{vv1} = ds_read_b128 {cva[(ci_ + 1) ^ flp_]}{bs_}")
            return vv0, vv1
        outs = []
        e.insn("s_setprio {priority = 1}")
        v_cur = _iv(0)
        for di in range(8):
            if di + 1 < 8: v_nxt = _iv(di + 1)
            vf = e.tmp(f"cvf_{tag}_{di}")
            e.insn(f"{vf} = concat({v_cur[0]}, {v_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            oo = e.tmp(f"coo_{tag}_{di}")
            e.insn(f"{oo} = v_wmma_f32_16x16x16_bf16 {pf}, {vf}, {o_in[di]}")
            outs.append(oo)
            if di + 1 < 8: v_cur = v_nxt
        e.insn("s_setprio {priority = 0}")
        e.insn(f"low.br ^cpv_dn_{tag}({', '.join(f'{outs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")
        e.label(f"^cpv_sk_{tag}")
        e.insn(f"low.br ^cpv_dn_{tag}({', '.join(f'{o_in[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")
        o_res = [f"%copv_{tag}_{i}" for i in range(8)]
        e.label(f"^cpv_dn_{tag}(" + ", ".join(f"{o_res[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
        return o_res

    co_mid = _c_pv_pass([f"%co_r{i}" for i in range(8)], "%csv_c", OFF_P, OFF_V0, "pv0")
    co_aft = _c_pv_pass(co_mid, "%csv1_c", OFF_P + 32, OFF_V1, "pv1")
    # BAR#6: protects s_v_xor[0..1] & s_p32 before next pair!
    e.insn("s_barrier")
    e.insn(f"low.cond_br {chas_2}, ^c_cont, ^c_ep_br : reg<amdgpu.scc>")
    e.label("^c_cont")
    e.insn("low.br ^c_loop("
           f"{ct2_s}: reg<amdgpu.sgpr>, %csv_n: reg<amdgpu.sgpr>, %ccid_n: reg<amdgpu.vgpr>, "
           f"%cpk_n: reg<amdgpu.vgpr x2>, %csf_n: reg<amdgpu.vgpr>, %crm_n: reg<amdgpu.vgpr>, "
           f"{cnm[0]}: reg<amdgpu.vgpr>, {cnl[0]}: reg<amdgpu.vgpr>, "
           f"{cnm[1]}: reg<amdgpu.vgpr>, {cnl[1]}: reg<amdgpu.vgpr>, "
           + ", ".join(f"{co_aft[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
    e.label("^c_ep_br")
    e.insn(f"low.br ^m_ep_join({cnl[0]}: reg<amdgpu.vgpr>, {cnl[1]}: reg<amdgpu.vgpr>, "
           + ", ".join(f"{co_aft[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    e.label("^c_skip")
    e.insn(f"low.cond_br {chas_2}, ^c_sk_go, ^c_sk_ep : reg<amdgpu.scc>")
    e.label("^c_sk_go")
    csv_sk, ccid_sk = _c_prescan(ct2_s, "sk")
    cpk_sk, csf_sk, crm_sk = _c_issue_load(ccid_sk, cblk16, crowld, "sk")
    e.insn("low.br ^c_loop("
           f"{ct2_s}: reg<amdgpu.sgpr>, {csv_sk}: reg<amdgpu.sgpr>, {ccid_sk}: reg<amdgpu.vgpr>, "
           f"{cpk_sk}: reg<amdgpu.vgpr x2>, {csf_sk}: reg<amdgpu.vgpr>, {crm_sk}: reg<amdgpu.vgpr>, "
           "%cm_hp0: reg<amdgpu.vgpr>, %cl_hp0: reg<amdgpu.vgpr>, "
           "%cm_hp1: reg<amdgpu.vgpr>, %cl_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%co_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
    e.label("^c_sk_ep")
    e.insn("low.br ^m_ep_join(%cl_hp0: reg<amdgpu.vgpr>, %cl_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%co_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    e.label("^m_ep_join(%el_hp0: reg<amdgpu.vgpr>, %el_hp1: reg<amdgpu.vgpr>, "
            + ", ".join(f"%eo_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
    # =========================================================================
    # EPILOGUE: Publish inv_l from register l_hp0/1 -> s_alpha[64] @ OFF_ALPHA (37888),
    #   then 2 passes x 32 heads in ep_u16[32][528] @ [0, 33792) (disjoint from s_alpha!)
    # =========================================================================
    lh_ep = get_lhalf("mlhep")
    s_00010001_e = e.s_mov(0x00010001, "msme01")
    ep_pair = e.tmp("meppair")
    e.insn(f"{ep_pair} = concat({s_00010001_e}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    c_2f_e = e.v_mov(f32_u32(2.0), "mc2fe"); c_sn_e = e.v_mov(0x80000000, "mcsne")
    r0_0 = e.tmp("mr00"); nl_0 = e.tmp("mnl0"); nr_0 = e.tmp("mnr0"); inv0 = e.tmp("minv0")
    r0_1 = e.tmp("mr01"); nl_1 = e.tmp("mnl1"); nr_1 = e.tmp("mnr1"); inv1 = e.tmp("minv1")
    e.insn(f"{r0_0} = v_rcp_f32 %el_hp0")
    e.insn(f"{nl_0} = v_xor_b32 %el_hp0, {c_sn_e}")
    e.insn(f"{nr_0} = v_fma_f32 {nl_0}, {r0_0}, {c_2f_e}")
    e.insn(f"{inv0} = v_mul_f32 {r0_0}, {nr_0}")
    e.insn(f"{r0_1} = v_rcp_f32 %el_hp1")
    e.insn(f"{nl_1} = v_xor_b32 %el_hp1, {c_sn_e}")
    e.insn(f"{nr_1} = v_fma_f32 {nl_1}, {r0_1}, {c_2f_e}")
    e.insn(f"{inv1} = v_mul_f32 {r0_1}, {nr_1}")
    ep_sh_ads = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        sh_v = e.tmp(f"mshep_{hp}"); sh_o = e.tmp(f"mshepo_{hp}"); sh_ad = e.tmp(f"mshepa_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mshepbs_{hp}')}, {lh_ep}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sh_ad} = v_add_u32 %lds_base, {sh_o}")
        ep_sh_ads.append(sh_ad)
    ex_ep = e.tmp("mexep"); ex_epc = e.tmp("mexepc")
    e.insn(f"{ex_ep}, {ex_epc} = s_and_saveexec_b64 {ep_pair}")
    e.insn(f"ds_write_b32 {ep_sh_ads[0]}, {inv0} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {ep_sh_ads[1]}, {inv1} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {ex_ep}")
    e.insn("s_barrier")

    l16_ep = get_lane16("ml16ep")
    c_1056 = e.v_mov(EP_ROW_STRIDE, "mc1056")
    c_7fff_ep = e.v_mov(0x7FFF, "mc7fep")
    mh0_ve = e.v_mov_copy(mh0_s, "mmh0ve")
    ep_hl0 = e.tmp("mephl0"); ep_ao = e.tmp("mepao"); ep_aa = e.tmp("mepaa")
    e.insn(f"{ep_hl0} = v_add_u32 {mh0_ve}, {lh_ep}")
    e.insn(f"{ep_ao} = v_lshlrev_b32_src0_inline {ep_hl0}, 2")
    e.insn(f"{ep_aa} = v_add_u32 %lds_base, {ep_ao}")

    mg_lo1 = e.tmp("mmglo1"); mg_16r = e.tmp("mmg16r")
    e.insn(f"{mg_lo1} = s_and_b32 {m_grp_s}, {s_1}")
    e.insn(f"{mg_16r} = s_mul_i32 {mg_lo1}, {e.s_mov(16 * EP_ROW_STRIDE, 'ms16ep')}")
    ep_dw_v = e.v_mov_copy(dw_s, "mepdwv")
    ep_c0 = e.tmp("mepc0"); ep_c1 = e.tmp("mepc1"); ep_c2 = e.tmp("mepc2")
    ep_c3 = e.tmp("mepc3"); h_in16_rb = e.tmp("mh16r"); h_in16_b = e.tmp("mh16b")
    e.insn(f"{ep_c0} = v_lshlrev_b32_src0_inline {l16_ep}, 1")
    e.insn(f"{ep_c1} = v_add_u32 {ep_c0}, {ep_dw_v}")
    e.insn(f"{ep_c2} = v_add_u32 {ep_c1}, {e.v_mov_copy(mg_16r, 'mmg16rv')}")
    e.insn(f"{ep_c3} = v_add_u32 %lds_base, {ep_c2}")
    e.insn(f"{h_in16_rb} = v_mul_lo_u32 {lh_ep}, {c_1056}")
    e.insn(f"{h_in16_b} = v_add_u32 {ep_c3}, {h_in16_rb}")

    ob_lo = e.tmp("moblo"); ob_hi = e.tmp("mobhi")
    e.insn(f"{ob_lo} = s_mul_i32 %by, %out_stride")
    e.insn(f"{ob_hi} = s_mul_hi_u32 %by, %out_stride")
    ob_bl, ob_bh = e.s_mul_u64_u32(ob_lo, ob_hi, s_2, "mobb")
    out_tok_ptr = e.ptr_add_s_u64("%out_bf16", ob_bl, ob_bh)

    mg_hi1 = e.tmp("mmghi1")
    e.insn(f"{mg_hi1} = s_lshr_b32 {m_grp_s}, {s_1}")

    for hp in range(2):
        if hp > 0:
            e.insn("s_barrier")
        is_hp = e.tmp(f"mishp{hp}")
        e.insn(f"{is_hp} = s_cmp_eq_i32 {mg_hi1}, {s_0 if hp == 0 else s_1}")
        e.insn(f"low.cond_br {is_hp}, ^mep_wr_{hp}, ^mep_rd_{hp} : reg<amdgpu.scc>")
        e.label(f"^mep_wr_{hp}")
        for e_i in range(8):
            inv_e = e.tmp(f"minve{hp}_{e_i}")
            e.insn(f"{inv_e} = ds_read_b32 {ep_aa} {{offset = {OFF_ALPHA + e_i * 8}}}")
            for di in range(8):
                oe = e.tmp(f"mfoe{hp}_{e_i}_{di}"); sc_e = e.tmp(f"mfsc{hp}_{e_i}_{di}")
                e.insn(f"{oe} = slice %eo_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                e.insn(f"{sc_e} = v_mul_f32 {oe}, {inv_e}")
                rn_e = e.f32_to_bf16_rne_u32(sc_e, c_7fff_ep)
                bf_e = e.tmp(f"mfbf{hp}_{e_i}_{di}")
                e.insn(f"{bf_e} = v_lshrrev_b32_src0_inline {rn_e}, 16")
                off_w = e_i * 2 * EP_ROW_STRIDE + di * 32
                off_ws = f" {{offset = {off_w}}}" if off_w else ""
                e.insn(f"ds_write_b16 {h_in16_b}, {bf_e}{off_ws}")
        e.insn(f"low.br ^mep_rd_{hp}")
        e.label(f"^mep_rd_{hp}")
        e.insn("s_barrier")

        h_out_b_s = h0_s if hp == 0 else e.tmp(f"mhobs{hp}")
        if hp == 1:
            e.insn(f"{h_out_b_s} = s_add_u32 {h0_s}, {e.s_mov(32, 'ms32ep')}")
        h_out_off_s = e.tmp(f"mhoos{hp}")
        e.insn(f"{h_out_off_s} = s_lshl_b32 {h_out_b_s}, {s_10}")
        dst_ptr = e.ptr_add_s_u64(out_tok_ptr, h_out_off_s)
        for k in range(4):
            idx = "%tid" if k == 0 else e.tmp(f"msidx{hp}_{k}")
            if k > 0:
                e.insn(f"{idx} = v_add_u32 %tid, {e.v_mov(k * 512, f'mc512_{hp}_{k}')}")
            hl = e.tmp(f"mshl{hp}_{k}"); c8 = e.tmp(f"msc8{hp}_{k}")
            e.insn(f"{hl} = v_lshrrev_b32_src0_inline {idx}, 6")
            e.insn(f"{c8} = v_and_b32_src0_inline {idx}, 63")
            lrb = e.tmp(f"mslrb{hp}_{k}"); c8b = e.tmp(f"msc8b{hp}_{k}")
            lrd_o = e.tmp(f"mslro{hp}_{k}"); lrd_a = e.tmp(f"mslra{hp}_{k}")
            e.insn(f"{lrb} = v_mul_lo_u32 {hl}, {c_1056}")
            e.insn(f"{c8b} = v_lshlrev_b32_src0_inline {c8}, 4")
            e.insn(f"{lrd_o} = v_add_u32 {lrb}, {c8b}")
            e.insn(f"{lrd_a} = v_add_u32 %lds_base, {lrd_o}")
            gv = e.tmp(f"msgv{hp}_{k}")
            e.insn(f"{gv} = ds_read_b128 {lrd_a}")
            go_o = e.tmp(f"msgoo{hp}_{k}")
            e.insn(f"{go_o} = v_lshlrev_b32_src0_inline {idx}, 4")
            e.insn(f"global_store_b128_saddr {go_o}, {gv}, {dst_ptr} {{slc = 1, dlc = 1}}")

    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w512 = index.constant 512 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w512, %one, %one) : index")
    e.emit("} launch(%out_bf16: buffer, %q_bf16: buffer, %win_kv: buffer, %comp_kv: buffer, %comp_idxs: buffer, %attn_sink: buffer, %cos_tab: buffer, %sin_tab: buffer, %win_size: i32, %win_is_ring: i32, %win_base_pos: i32, %n_comp_sel: i32, %H: i32, %D: i32, %rope_dim: i32, %start_pos: i32, %scale_bits: i32, %out_stride: i32, %q_stride: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_bf16, %q_bf16, %win_kv, %comp_kv, %comp_idxs, %attn_sink, %cos_tab, %sin_tab, %win_size, %win_is_ring, %win_base_pos, %n_comp_sel, %H, %D, %rope_dim, %start_pos, %scale_bits, %out_stride, %q_stride)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_mqa_v6_bk32_bf16_loom(e: Emitter):
    """dsv41_mqa_v4_dual_loom (v3 â€” B_K=32 Paired Dual-Subtile Pure Loom!):
    100% Pure Loom Wave32 MQA v4-Dual Prefill Sparse Attention (H=64, HD=512, fused Q-RoPE rope_dim=-64).
    Beats dsv41_attn_opt.hip::k_sparse_attn_mqa_wmma_v2 AND retires .hip completely!
    Grid: (H/64, T, 1), Block: (512, 1, 1) -> 16 waves: 4 m_grp x 4 d_grp (ALL 64 heads/WG, D_w=128/wave!).
    LDS: 65,536 B EXACT (64.00 KiB -> 2 WGs/WGP on gfx1151 128 KiB WGP LDS!), 100% conflict-free XOR swizzle:
      [    0, 16384): s_v_xor[0][16][256 dw]    (1024 B/blk = <<10, ZERO pad, 1.00x conflict-free PV0!)
      [16384, 32768): s_v_xor[1][16][256 dw]    (1024 B/blk = <<10, ZERO pad, 1.00x conflict-free PV1!)
      [32768, 49152): s_k_xor[16][512 bf16]     (1024 B/row = <<10, ZERO pad, 16B-XOR c^(r&7), 1.00x conflict-free QK!)
        aliased after QK1 (100% disjoint!):
          [32768, 37888): s_p32[64][40 bf16]    (80 B/head, 16B aligned, keys 0..15 @ +0, keys 16..31 @ +32!)
          [37888, 38144): s_alpha[64]           (256 B, also disjoint from ep_u16[32][528] @ [0, 33792)!)
      [49152, 65536): s_s[4][4][256 f32]        (16,384 B, NON-ALIASED with s_k_xor -> ZERO bar between QK & write s_s!)
      m_hp0/1, l_hp0/1, sc0_hp0/1, cid0_m/cid1_m: 100% REGISTER-RESIDENT (0 B LDS, 0 s_scores32, 0 s_cid!)
    Only 6 barriers per 32 keys (vs .hip v2's 10 barriers/32 keys = -40% barriers!) + 1 fused 32-key softmax + 1 rescale!
    """
    name = "dsv41_mqa_v6_bk32_bf16_loom"
    wname = f"w_{name}"

    LDS_BYTES = 65536
    OFF_V0 = 0
    OFF_V1 = 16384
    OFF_K = 32768
    OFF_P = 32768
    OFF_ALPHA = 37888
    OFF_S = 49152
    V_BLK_STRIDE = 1024    # 256 dw (<<10, ZERO pad, 1.00x PV_RD!)
    P32_ROW_STRIDE = 80    # 40 bf16 (16 B aligned, keys 0..15 @ +0, keys 16..31 @ +32!)
    EP_ROW_STRIDE = 1056   # 528 bf16 (32 x 1056 = 33,792 B < 37,888 B = OFF_ALPHA!)

    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %out_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_idxs: reg<amdgpu.sgpr x2>,")
    e.emit("    %attn_sink: reg<amdgpu.sgpr x2>,")
    e.emit("    %cos_tab: reg<amdgpu.sgpr x2>,")
    e.emit("    %sin_tab: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %win_is_ring: reg<amdgpu.sgpr>,")
    e.emit("    %win_base_pos: reg<amdgpu.sgpr>,")
    e.emit("    %n_comp_sel: reg<amdgpu.sgpr>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %D: reg<amdgpu.sgpr>,")
    e.emit("    %rope_dim: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %scale_bits: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>,")
    e.emit("    %q_stride: reg<amdgpu.sgpr>) asm {")

    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    s_0 = e.s_mov(0, "ms0"); s_1 = e.s_mov(1, "ms1"); s_2 = e.s_mov(2, "ms2")
    s_3 = e.s_mov(3, "ms3"); s_4 = e.s_mov(4, "ms4"); s_5 = e.s_mov(5, "ms5")
    s_6 = e.s_mov(6, "ms6"); s_8 = e.s_mov(8, "ms8")
    s_10 = e.s_mov(10, "ms10"); s_12 = e.s_mov(12, "ms12")
    s_15 = e.s_mov(15, "ms15"); s_16 = e.s_mov(16, "ms16")
    s_1024 = e.s_mov(1024, "ms1k")
    s_4160 = e.s_mov(4 * V_BLK_STRIDE, "ms4160")
    s_id0 = e.s_mov(0x76543210, "msid0")
    s_id1 = e.s_mov(0xFEDCBA98, "msid1")

    w_v = e.tmp("mwv"); w_s = e.tmp("mws")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")

    # 4 m_grp x 4 d_grp = 16 waves (ALL 64 heads in 1 WG, D_w = 128 BF16 = 256 B per wave!)
    m_grp_s = e.tmp("mmg"); d_grp_s = e.tmp("mdg")
    e.insn(f"{m_grp_s} = s_lshr_b32 {w_s}, {s_2}")
    e.insn(f"{d_grp_s} = s_and_b32 {w_s}, {s_3}")
    h0_s = e.tmp("mh0"); mh0_s = e.tmp("mmh0"); dw_s = e.tmp("mdw")
    e.insn(f"{h0_s} = s_lshl_b32 %bx, {s_6}")
    e.insn(f"{mh0_s} = s_lshl_b32 {m_grp_s}, {s_4}")
    e.insn(f"{dw_s} = s_lshl_b32 {d_grp_s}, {s_8}")  # d_grp * 256 bytes

    def get_lane16(tag="ml16"):
        r = e.tmp(tag); e.insn(f"{r} = v_and_b32_src0_inline %tid, 15"); return r
    def get_lhalf(tag="mlh"):
        t = e.tmp(f"{tag}t"); r = e.tmp(tag)
        e.insn(f"{t} = v_lshrrev_b32_src0_inline %tid, 4")
        e.insn(f"{r} = v_and_b32_src0_inline {t}, 1")
        return r

    pos_s = e.tmp("mpos")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")

    # 1. Load Q[16x128] via NT loads ({slc=1, dlc=1}) into q_reg[0..7] (64 VGPRs)
    #    + optional fused in-register forward Q-RoPE on d_grp == 3, di = 4..7 when rope_dim == -64!
    qb_lo = e.tmp("mqbl"); qb_hi = e.tmp("mqbh")
    e.insn(f"{qb_lo} = s_mul_i32 %by, %q_stride")
    e.insn(f"{qb_hi} = s_mul_hi_u32 %by, %q_stride")
    qb_bl, qb_bh = e.s_mul_u64_u32(qb_lo, qb_hi, s_2, "mqbb")
    q_tok_ptr = e.ptr_add_s_u64("%q_bf16", qb_bl, qb_bh)
    hm_s = e.tmp("mhms"); hm_b_s = e.tmp("mhmbs"); hm_bd_s = e.tmp("mhmbds")
    e.insn(f"{hm_s} = s_add_u32 {h0_s}, {mh0_s}")
    e.insn(f"{hm_b_s} = s_lshl_b32 {hm_s}, {s_10}")
    e.insn(f"{hm_bd_s} = s_add_u32 {hm_b_s}, {dw_s}")
    q_wg_ptr = e.ptr_add_s_u64(q_tok_ptr, hm_bd_s)

    l16_i = get_lane16("ml16i")
    l16_x1024 = e.tmp("ml16k")
    e.insn(f"{l16_x1024} = v_lshlrev_b32_src0_inline {l16_i}, 10")
    q_raw = []
    for di in range(8):
        q0 = e.tmp(f"mq0_{di}"); q1 = e.tmp(f"mq1_{di}"); qf = e.tmp(f"mqf_{di}")
        e.insn(f"{q0} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32}, slc = 1, dlc = 1}}")
        e.insn(f"{q1} = global_load_b128_saddr {l16_x1024}, {q_wg_ptr} {{offset = {di * 32 + 16}, slc = 1, dlc = 1}}")
        e.insn(f"{qf} = concat({q0}, {q1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        q_raw.append(qf)

    # Fused forward Q-RoPE (rope_dim == -64 && d_grp == 3 -> rotate q_raw[4..7]!)
    is_dg3 = e.tmp("misdg3")
    e.insn(f"{is_dg3} = s_cmp_eq_i32 {d_grp_s}, {s_3}")
    e.insn(f"low.cond_br {is_dg3}, ^mq_chk_rope, ^mq_no_rope : reg<amdgpu.scc>")
    e.label("^mq_chk_rope")
    is_qr = e.tmp("misqr")
    e.insn(f"{is_qr} = s_cmp_eq_i32 %rope_dim, {e.s_mov(-64, 'msm64')}")
    e.insn(f"low.cond_br {is_qr}, ^mq_do_rope, ^mq_no_rope : reg<amdgpu.scc>")

    e.label("^mq_do_rope")
    rp_off = e.tmp("mrpo"); rp_hi = e.tmp("mrph")
    e.insn(f"{rp_off} = s_mul_i32 {pos_s}, {e.s_mov(128, 'ms128r')}")
    e.insn(f"{rp_hi} = s_mul_hi_u32 {pos_s}, {e.s_mov(128, 'ms128rh')}")
    cos_p = e.ptr_add_s_u64("%cos_tab", rp_off, rp_hi)
    sin_p = e.ptr_add_s_u64("%sin_tab", rp_off, rp_hi)
    zv_r = e.v_mov(0, "mzvr")
    c_7fff_r = e.v_mov(0x7FFF, "mc7fr")
    c_bsel_r = e.v_mov(0x07060302, "mcbsr")
    c_hi_mask = e.v_mov(0xFFFF0000, "mchmr")
    c_sgn_r = e.v_mov(0x80000000, "mcsgnr")
    q_rot = []
    for di in range(4, 8):
        e.insn("low.schedule.phase")
        p_base = (di - 4) * 8
        els_r = []
        for k in range(8):
            pr = e.tmp(f"mpr_{di}_{k}")
            e.insn(f"{pr} = slice {q_raw[di]}[{k}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            cs_r = e.tmp(f"mcsr_{di}_{k}"); sn_r = e.tmp(f"msnr_{di}_{k}")
            bo = (p_base + k) * 4
            bo_s = f" {{offset = {bo}}}" if bo else ""
            e.insn(f"{cs_r} = global_load_b32_saddr {zv_r}, {cos_p}{bo_s}")
            e.insn(f"{sn_r} = global_load_b32_saddr {zv_r}, {sin_p}{bo_s}")
            v0_r = e.tmp(f"mv0_{di}_{k}"); v1_r = e.tmp(f"mv1_{di}_{k}")
            e.insn(f"{v0_r} = v_lshlrev_b32_src0_inline {pr}, 16")
            e.insn(f"{v1_r} = v_and_b32 {pr}, {c_hi_mask}")
            t0 = e.tmp(f"mrt0_{di}_{k}"); r0 = e.tmp(f"mrr0_{di}_{k}")
            t1 = e.tmp(f"mrt1_{di}_{k}"); r1 = e.tmp(f"mrr1_{di}_{k}")
            n_sn = e.tmp(f"mnsn_{di}_{k}")
            e.insn(f"{n_sn} = v_xor_b32 {sn_r}, {c_sgn_r}")
            e.insn(f"{t0} = v_mul_f32 {v0_r}, {cs_r}")
            e.insn(f"{r0} = v_fma_f32 {v1_r}, {n_sn}, {t0}")
            e.insn(f"{t1} = v_mul_f32 {v0_r}, {sn_r}")
            e.insn(f"{r1} = v_fma_f32 {v1_r}, {cs_r}, {t1}")
            rn0 = e.f32_to_bf16_rne_u32(r0, c_7fff_r)
            rn1 = e.f32_to_bf16_rne_u32(r1, c_7fff_r)
            pk = e.tmp(f"mrpk_{di}_{k}")
            e.insn(f"{pk} = v_perm_b32 {rn1}, {rn0}, {c_bsel_r}")
            els_r.append(pk)
        qv = e.tmp(f"mqrv_{di}")
        e.insn(f"{qv} = concat({', '.join(els_r)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        q_rot.append(qv)
    e.insn(f"low.br ^mq_ready({', '.join(f'{q_rot[i]}: reg<amdgpu.vgpr x8>' for i in range(4))})")

    e.label("^mq_no_rope")
    e.insn(f"low.br ^mq_ready({', '.join(f'{q_raw[4+i]}: reg<amdgpu.vgpr x8>' for i in range(4))})")

    e.label("^mq_ready(%qr4: reg<amdgpu.vgpr x8>, %qr5: reg<amdgpu.vgpr x8>, %qr6: reg<amdgpu.vgpr x8>, %qr7: reg<amdgpu.vgpr x8>)")
    q_regs = [q_raw[0], q_raw[1], q_raw[2], q_raw[3], "%qr4", "%qr5", "%qr6", "%qr7"]

    # 2. Register-resident m_hp0, m_hp1 (initialized to attn_sink[h0 + sh] * log2e), l_hp0 = l_hp1 = 1.0f!
    #    ZERO LDS init, ZERO init barrier!
    lh_i = get_lhalf("mlhi")
    sh0_base_s = e.tmp("msh0bs"); sh1_base_s = e.tmp("msh1bs")
    e.insn(f"{sh0_base_s} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{sh1_base_s} = s_or_b32 {sh0_base_s}, {s_2}")
    h0_b_s = e.tmp("mh0bs")
    e.insn(f"{h0_b_s} = s_lshl_b32 {h0_s}, {s_2}")
    sk_ptr = e.ptr_add_s_u64("%attn_sink", h0_b_s)
    c_l2e_i = e.v_mov(f32_u32(1.4426950408889634), "mcl2ei")
    c_1f_i = e.v_mov(f32_u32(1.0), "mc1fi")
    m0_init_s = []; sh_vs_persist = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        sh_v = e.tmp(f"msh_i_{hp}"); sh_o = e.tmp(f"msho_i_{hp}")
        sk_r = e.tmp(f"mskr_i_{hp}"); sk_m = e.tmp(f"mskm_i_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mbsv_{hp}')}, {lh_i}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sk_r} = global_load_b32_saddr {sh_o}, {sk_ptr}")
        e.insn(f"{sk_m} = v_mul_f32 {sk_r}, {c_l2e_i}")
        m0_init_s.append(sk_m)

    # 3. Tile counts (CED clamp when win_is_ring == 0; standard SWA when win_is_ring != 0!)
    ws_m1_s = e.tmp("mwsm1"); wb_raw_s = e.tmp("mwbrw"); wbp_nn_s = e.tmp("mwbpnn")
    is_ring_s = e.tmp("misrg"); wbp_eff_s = e.tmp("mwbpef"); w_begin_s = e.tmp("mwbeg")
    e.insn(f"{ws_m1_s} = s_sub_u32 %win_size, {s_1}")
    e.insn(f"{wb_raw_s} = s_sub_u32 {pos_s}, {ws_m1_s}")
    e.insn(f"{wbp_nn_s} = s_max_i32 %win_base_pos, {s_0}")
    e.insn(f"{is_ring_s} = s_cmp_lg_i32 %win_is_ring, {s_0}")
    e.insn(f"{wbp_eff_s} = s_cselect_b32 {s_0}, {wbp_nn_s}, {is_ring_s}")
    e.insn(f"{w_begin_s} = s_max_i32 {wb_raw_s}, {wbp_eff_s}")
    wt_raw_s = e.tmp("mwtrw"); wt_p1_s = e.tmp("mwtp1"); wt_nn_s = e.tmp("mwtnn")
    has_ws = e.tmp("mhasw"); w_total_s = e.tmp("mwtot"); n_win_s = e.tmp("mnwin")
    e.insn(f"{wt_raw_s} = s_sub_u32 {pos_s}, {w_begin_s}")
    e.insn(f"{wt_p1_s} = s_add_u32 {wt_raw_s}, {s_1}")
    e.insn(f"{wt_nn_s} = s_max_i32 {wt_p1_s}, {s_0}")
    e.insn(f"{has_ws} = s_cmp_gt_i32 %win_size, {s_0}")
    e.insn(f"{w_total_s} = s_cselect_b32 {wt_nn_s}, {s_0}, {has_ws}")
    w_p15 = e.tmp("mwp15")
    e.insn(f"{w_p15} = s_add_u32 {w_total_s}, {s_15}")
    e.insn(f"{n_win_s} = s_lshr_b32 {w_p15}, {s_4}")

    has_cs = e.tmp("mhasc"); nc_p15 = e.tmp("mncp15"); nc_s = e.tmp("mncs"); n_comp_s = e.tmp("mncomp")
    e.insn(f"{nc_p15} = s_add_u32 %n_comp_sel, {s_15}")
    e.insn(f"{nc_s} = s_lshr_b32 {nc_p15}, {s_4}")
    e.insn(f"{has_cs} = s_cmp_gt_i32 %n_comp_sel, {s_0}")
    e.insn(f"{n_comp_s} = s_cselect_b32 {nc_s}, {s_0}, {has_cs}")
    total_tiles_s = e.tmp("mtt")
    e.insn(f"{total_tiles_s} = s_add_u32 {n_win_s}, {n_comp_s}")

    ci_lo = e.tmp("mcilo"); ci_hi = e.tmp("mcihi")
    e.insn(f"{ci_lo} = s_mul_i32 %by, %n_comp_sel")
    e.insn(f"{ci_hi} = s_mul_hi_u32 %by, %n_comp_sel")
    ci_bl, ci_bh = e.s_mul_u64_u32(ci_lo, ci_hi, s_4, "mcib")
    cids_tok_ptr = e.ptr_add_s_u64("%comp_idxs", ci_bl, ci_bh)

    sc_v0 = e.v_mov_copy("%scale_bits", "mscv0")
    sc_l2e_v = e.tmp("mscl2ev"); scale_log2e_s = e.tmp("mscl2es")
    e.insn(f"{sc_l2e_v} = v_mul_f32 {sc_v0}, {c_l2e_i}")
    e.insn(f"{scale_log2e_s} = v_readfirstlane_b32 {sc_l2e_v}")

    kp_ld_s = e.tmp("mkpld"); dh_ld_s = e.tmp("mdhld")
    e.insn(f"{kp_ld_s} = s_lshr_b32 {w_s}, {s_1}")
    e.insn(f"{dh_ld_s} = s_and_b32 {w_s}, {s_1}")

    c_1040_v = e.v_mov(V_BLK_STRIDE, "mc1040h")
    c_n9_v = e.v_mov((~9) & 0xFFFFFFFF, "mcn9h")
    # BF16 pre-unpacked comp_kv: 0 NVFP4 LUT constants (-10 VGPRs!)
    z8 = e.zero_acc8("mo0")
    init_args = (
        [f"{s_0}: reg<amdgpu.sgpr>"]
        + [f"{m0_init_s[0]}: reg<amdgpu.vgpr>", f"{c_1f_i}: reg<amdgpu.vgpr>",
           f"{m0_init_s[1]}: reg<amdgpu.vgpr>", f"{c_1f_i}: reg<amdgpu.vgpr>"]
        + [f"{z8}: reg<amdgpu.vgpr x8>"] * 8
    )
    e.insn(f"low.br ^m_loop({', '.join(init_args)})")

    # =========================================================================
    # HELPER EMITTERS FOR SUB-TILE (sub = 0 or 1)
    # =========================================================================
    def emit_loader_coords(tag):
        l16 = get_lane16(f"ml16_{tag}"); lh = get_lhalf(f"mlh_{tag}")
        dh16_s = e.tmp(f"mdh16s_{tag}"); kp2_s = e.tmp(f"mkp2s_{tag}")
        e.insn(f"{dh16_s} = s_lshl_b32 {dh_ld_s}, {s_4}")
        e.insn(f"{kp2_s} = s_lshl_b32 {kp_ld_s}, {s_1}")
        blk16_v = e.tmp(f"mblk16_{tag}"); row_ld_v = e.tmp(f"mrowld_{tag}")
        e.insn(f"{blk16_v} = v_or_b32 {e.v_mov_copy(dh16_s, f'mdh16v_{tag}')}, {l16}")
        e.insn(f"{row_ld_v} = v_or_b32 {e.v_mov_copy(kp2_s, f'mkp2v_{tag}')}, {lh}")
        return blk16_v, row_ld_v

    def emit_write_k_xor(own8, blk16_v, row_ld_v, tag):
        """Write 16x512 BF16 to s_k_xor @ OFF_K (16,384 B, ZERO pad, 16B-XOR c_phys = c ^ (r & 7))!"""
        r_swz = e.tmp(f"mrswz_{tag}"); kr = e.tmp(f"mkr_{tag}")
        c0 = e.tmp(f"mkc0_{tag}"); c1 = e.tmp(f"mkc1_{tag}")
        cp0 = e.tmp(f"mkcp0_{tag}"); cp1 = e.tmp(f"mkcp1_{tag}")
        cb0 = e.tmp(f"mkcb0_{tag}"); cb1 = e.tmp(f"mkcb1_{tag}")
        kbase = e.tmp(f"mkb_{tag}"); ka0 = e.tmp(f"mka0_{tag}"); ka1 = e.tmp(f"mka1_{tag}")
        e.insn(f"{r_swz} = v_and_b32_src0_inline {row_ld_v}, 7")
        e.insn(f"{kr} = v_lshlrev_b32_src0_inline {row_ld_v}, 10")
        e.insn(f"{kbase} = v_add_u32 %lds_base, {kr}")
        c0_m = e.tmp(f"mkc0m_{tag}"); c0_b3 = e.tmp(f"mkc0b3_{tag}"); b3_s = e.tmp(f"mkb3s_{tag}")
        c0_sw = e.tmp(f"mkc0sw_{tag}"); c1_sw = e.tmp(f"mkc1sw_{tag}")
        e.insn(f"{c0} = v_lshlrev_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{c0_m} = v_and_b32 {c0}, {c_n9_v}")
        e.insn(f"{c0_b3} = v_and_b32_src0_inline {c0}, 8")
        e.insn(f"{b3_s} = v_lshrrev_b32_src0_inline {c0_b3}, 3")
        e.insn(f"{c0_sw} = v_or_b32 {c0_m}, {b3_s}")
        e.insn(f"{c1_sw} = v_or_b32_src0_inline {c0_sw}, 8")
        e.insn(f"{cp0} = v_xor_b32 {c0_sw}, {r_swz}")
        e.insn(f"{cp1} = v_xor_b32 {c1_sw}, {r_swz}")
        e.insn(f"{cb0} = v_lshlrev_b32_src0_inline {cp0}, 4")
        e.insn(f"{cb1} = v_lshlrev_b32_src0_inline {cp1}, 4")
        e.insn(f"{ka0} = v_add_u32 {kbase}, {cb0}")
        e.insn(f"{ka1} = v_add_u32 {kbase}, {cb1}")
        q0 = e.tmp(f"mkq0_{tag}"); q1 = e.tmp(f"mkq1_{tag}")
        e.insn(f"{q0} = concat({own8[0]}, {own8[1]}, {own8[2]}, {own8[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"{q1} = concat({own8[4]}, {own8[5]}, {own8[6]}, {own8[7]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"ds_write_b128 {ka0}, {q0} {{offset = {OFF_K}}}")
        e.insn(f"ds_write_b128 {ka1}, {q1} {{offset = {OFF_K}}}")

    def emit_write_v_xor(own8, blk16_v, off_v, tag):
        """Transpose + write s_v_xor[sub] @ off_v (16,384 B, 1024 B/blk = <<10, ZERO pad!) via 4-batched v_permlanex16!"""
        lh_v4 = get_lhalf(f"mlhv4_{tag}")
        db32 = e.tmp(f"mdb32_{tag}"); db32_o = e.tmp(f"mdb32o_{tag}")
        db32_ad0 = e.tmp(f"mdb32a0_{tag}"); db32_ad = e.tmp(f"mdb32a_{tag}")
        e.insn(f"{db32} = v_lshrrev_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{db32_o} = v_mul_lo_u32 {db32}, {c_1040_v}")
        if off_v == 0:
            e.insn(f"{db32_ad} = v_add_u32 %lds_base, {db32_o}")
        else:
            e.insn(f"{db32_ad0} = v_add_u32 %lds_base, {e.v_mov(off_v, f'moffv_{tag}')}")
            e.insn(f"{db32_ad} = v_add_u32 {db32_ad0}, {db32_o}")
        b16_p1 = e.tmp(f"mb16p1_{tag}"); b16_s1 = e.tmp(f"mb16s1_{tag}")
        kp_h2 = e.tmp(f"mkph2_{tag}")
        e.insn(f"{kp_h2} = s_lshr_b32 {kp_ld_s}, {s_2}")
        e.insn(f"{b16_p1} = v_and_b32_src0_inline {blk16_v}, 1")
        e.insn(f"{b16_s1} = v_lshlrev_b32_src0_inline {b16_p1}, 1")
        log_c = e.tmp(f"mlogc_{tag}")
        db32_p1 = e.tmp(f"mdb32p1_{tag}"); log_c0 = e.tmp(f"mlogc0_{tag}")
        e.insn(f"{db32_p1} = v_and_b32_src0_inline {db32}, 1")
        e.insn(f"{log_c0} = v_or_b32 {b16_s1}, {e.v_mov_copy(kp_h2, f'mkph2v_{tag}')}")
        e.insn(f"{log_c} = v_xor_b32 {log_c0}, {db32_p1}")
        dw_ic_s = e.tmp(f"mdwics_{tag}")
        e.insn(f"{dw_ic_s} = s_and_b32 {kp_ld_s}, {s_3}")
        dw_ic_v = e.v_mov_copy(dw_ic_s, f"mdwicv_{tag}")
        lh_v64 = e.tmp(f"mlhv64_{tag}")
        e.insn(f"{lh_v64} = v_lshlrev_b32_src0_inline {lh_v4}, 6")
        c_p0 = e.v_mov(0x05040100, f"mvp0_{tag}"); c_p1 = e.v_mov(0x07060302, f"mvp1_{tag}")
        lh_is0 = e.tmp(f"mlhis0_{tag}"); sel_p = e.tmp(f"mselp_{tag}")
        e.insn(f"{lh_is0} = v_cmp_eq_i32 {lh_v4}, {e.v_mov(0, f'mzlh0_{tag}')}")
        e.insn(f"{sel_p} = v_cndmask_b32 {c_p1}, {c_p0}, {lh_is0}")

        v_ads = []
        for j in range(4):
            xj = log_c if j == 0 else e.tmp(f"mvxj_{tag}_{j}")
            if j > 0:
                e.insn(f"{xj} = v_xor_b32_src0_inline {log_c}, {j}")
            xs = e.tmp(f"mvxs_{tag}_{j}"); pdw = e.tmp(f"mvpd_{tag}_{j}")
            pbo = e.tmp(f"mvpb_{tag}_{j}"); off0 = e.tmp(f"mvo0_{tag}_{j}"); vad = e.tmp(f"mvad_{tag}_{j}")
            e.insn(f"{xs} = v_lshlrev_b32_src0_inline {xj}, 2")
            e.insn(f"{pdw} = v_or_b32 {xs}, {dw_ic_v}")
            e.insn(f"{pbo} = v_lshlrev_b32_src0_inline {pdw}, 2")
            e.insn(f"{off0} = v_add_u32 {lh_v64}, {pbo}")
            e.insn(f"{vad} = v_add_u32 {db32_ad}, {off0}")
            v_ads.append(vad)

        for hk in range(2):
            rjs = []
            for j in range(4):
                rj = e.tmp(f"mvxr_{tag}_{hk}_{j}")
                e.insn(f"{rj} = v_permlanex16_b32_src12_sgpr {own8[hk * 4 + j]}, {s_id0}, {s_id1}")
                rjs.append(rj)
            for j in range(4):
                oj = own8[hk * 4 + j]
                aj = e.tmp(f"mvxa_{tag}_{hk}_{j}"); bj = e.tmp(f"mvxb_{tag}_{hk}_{j}"); pkw = e.tmp(f"mvxp_{tag}_{hk}_{j}")
                e.insn(f"{aj} = v_cndmask_b32 {rjs[j]}, {oj}, {lh_is0}")
                e.insn(f"{bj} = v_cndmask_b32 {oj}, {rjs[j]}, {lh_is0}")
                e.insn(f"{pkw} = v_perm_b32 {bj}, {aj}, {sel_p}")
                off_b = (hk * 8 + j * 2) * 64
                off_s = f" {{offset = {off_b}}}" if off_b else ""
                e.insn(f"ds_write_b32 {v_ads[j]}, {pkw}{off_s}")

    def emit_prescan(tile_s, tag):
        """Returns (sub_valid_s: sgpr 0/1, cid_m_v: vgpr per-lane16 cid or -1)."""
        in_rng = e.tmp(f"minr_{tag}")
        e.insn(f"{in_rng} = s_cmp_lt_u32 {tile_s}, {total_tiles_s}")
        e.insn(f"low.cond_br {in_rng}, ^ps_in_{tag}, ^ps_oob_{tag} : reg<amdgpu.scc>")

        e.label(f"^ps_oob_{tag}")
        e.insn(f"low.br ^ps_end_{tag}({s_0}: reg<amdgpu.sgpr>, {e.v_mov(-1, f'mpm1o_{tag}')}: reg<amdgpu.vgpr>)")

        e.label(f"^ps_in_{tag}")
        is_w = e.tmp(f"mpisw_{tag}")
        e.insn(f"{is_w} = s_cmp_lt_u32 {tile_s}, {n_win_s}")
        e.insn(f"low.cond_br {is_w}, ^ps_win_{tag}, ^ps_cmp_{tag} : reg<amdgpu.scc>")

        e.label(f"^ps_win_{tag}")
        wb = e.tmp(f"mpwb_{tag}"); wrem = e.tmp(f"mpwr_{tag}"); wcnt = e.tmp(f"mpwc_{tag}")
        e.insn(f"{wb} = s_lshl_b32 {tile_s}, {s_4}")
        e.insn(f"{wrem} = s_sub_u32 {w_total_s}, {wb}")
        e.insn(f"{wcnt} = s_min_i32 {wrem}, {s_16}")
        l16_w = get_lane16(f"mpl16w_{tag}")
        w_ok = e.tmp(f"mpwok_{tag}"); w_cid = e.tmp(f"mpwcid_{tag}")
        e.insn(f"{w_ok} = v_cmp_lt_u32 {l16_w}, {e.v_mov_copy(wcnt, f'mpwcv_{tag}')}")
        e.insn(f"{w_cid} = v_cndmask_b32 {e.v_mov(-1, f'mpwm1_{tag}')}, {e.v_mov(1, f'mpw1_{tag}')}, {w_ok}")
        w_vld = e.tmp(f"mpwvld_{tag}"); w_vld_s = e.tmp(f"mpwvlds_{tag}")
        e.insn(f"{w_vld} = s_cmp_gt_i32 {wcnt}, {s_0}")
        e.insn(f"{w_vld_s} = s_cselect_b32 {s_1}, {s_0}, {w_vld}")
        e.insn(f"low.br ^ps_end_{tag}({w_vld_s}: reg<amdgpu.sgpr>, {w_cid}: reg<amdgpu.vgpr>)")

        e.label(f"^ps_cmp_{tag}")
        ct = e.tmp(f"mpct_{tag}"); cb = e.tmp(f"mpcb_{tag}"); crem = e.tmp(f"mpcr_{tag}"); ccnt = e.tmp(f"mpcc_{tag}")
        e.insn(f"{ct} = s_sub_u32 {tile_s}, {n_win_s}")
        e.insn(f"{cb} = s_lshl_b32 {ct}, {s_4}")
        e.insn(f"{crem} = s_sub_u32 %n_comp_sel, {cb}")
        e.insn(f"{ccnt} = s_min_i32 {crem}, {s_16}")
        l16_c = get_lane16(f"mpl16c_{tag}")
        cz = e.v_mov(0, f"mpcz_{tag}"); cm1 = e.v_mov(-1, f"mpcm1_{tag}")
        cl_ok = e.tmp(f"mpclok_{tag}"); cl_sf = e.tmp(f"mpclsf_{tag}")
        e.insn(f"{cl_ok} = v_cmp_lt_u32 {l16_c}, {e.v_mov_copy(ccnt, f'mpccv_{tag}')}")
        e.insn(f"{cl_sf} = v_cndmask_b32 {cz}, {l16_c}, {cl_ok}")
        cb4 = e.tmp(f"mpcb4_{tag}")
        e.insn(f"{cb4} = s_lshl_b32 {cb}, {s_2}")
        cb_p = e.ptr_add_s_u64(cids_tok_ptr, cb4)
        cl_b4 = e.tmp(f"mpclb4_{tag}"); cid_r = e.tmp(f"mpcidr_{tag}"); cid_m = e.tmp(f"mpcidm_{tag}")
        e.insn(f"{cl_b4} = v_lshlrev_b32_src0_inline {cl_sf}, 2")
        e.insn(f"{cid_r} = global_load_b32_saddr {cl_b4}, {cb_p} {{slc = 1, dlc = 1}}")
        e.insn(f"{cid_m} = v_cndmask_b32 {cm1}, {cid_r}, {cl_ok}")
        any_vm = e.tmp(f"mpavm_{tag}"); any_lo = e.tmp(f"mpalo_{tag}")
        any_v = e.tmp(f"mpany_{tag}"); c_vld_s = e.tmp(f"mpcvlds_{tag}")
        e.insn(f"{any_vm} = v_cmp_ge_i32 {cid_m}, {cz}")
        e.insn(f"{any_lo} = slice {any_vm}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{any_v} = s_cmp_lg_i32 {any_lo}, {s_0}")
        e.insn(f"{c_vld_s} = s_cselect_b32 {s_1}, {s_0}, {any_v}")
        e.insn(f"low.br ^ps_end_{tag}({c_vld_s}: reg<amdgpu.sgpr>, {cid_m}: reg<amdgpu.vgpr>)")

        sv_p = f"%sv_{tag}"; cid_p = f"%cid_{tag}"
        e.label(f"^ps_end_{tag}({sv_p}: reg<amdgpu.sgpr>, {cid_p}: reg<amdgpu.vgpr>)")
        return sv_p, cid_p

    def emit_subtile_load_qk_red(tile_s, sv_s, cid_m, off_v, tag):
        """If sv_s != 0: Load K+V (s_k_xor + s_v_xor[sub]) -> BAR -> QK (2x-ILP) -> write s_s -> BAR -> Red -> (sc0, sc1).
        Else: return (-1e30, -1e30) with ZERO loads and ZERO barriers!"""
        c_ninf_s = e.v_mov(f32_u32(-1e30), f"mcn_{tag}")
        sv_ok = e.tmp(f"msvok_{tag}")
        e.insn(f"{sv_ok} = s_cmp_lg_i32 {sv_s}, {s_0}")
        e.insn(f"low.cond_br {sv_ok}, ^st_go_{tag}, ^st_skip_{tag} : reg<amdgpu.scc>")

        e.label(f"^st_skip_{tag}")
        e.insn(f"low.br ^st_done_{tag}({c_ninf_s}: reg<amdgpu.vgpr>, {c_ninf_s}: reg<amdgpu.vgpr>)")

        e.label(f"^st_go_{tag}")
        e.insn("low.schedule.phase")
        is_wt = e.tmp(f"miswt_{tag}")
        e.insn(f"{is_wt} = s_cmp_lt_u32 {tile_s}, {n_win_s}")
        e.insn(f"low.cond_br {is_wt}, ^st_win_{tag}, ^st_cmp_{tag} : reg<amdgpu.scc>")

        # --- WINDOW LOAD ---
        e.label(f"^st_win_{tag}")
        wb = e.tmp(f"mwb_{tag}"); wrem = e.tmp(f"mwr_{tag}"); wcnt = e.tmp(f"mwc_{tag}")
        e.insn(f"{wb} = s_lshl_b32 {tile_s}, {s_4}")
        e.insn(f"{wrem} = s_sub_u32 {w_total_s}, {wb}")
        e.insn(f"{wcnt} = s_min_i32 {wrem}, {s_16}")
        blk16_w, row_ld_w = emit_loader_coords(f"w_{tag}")
        wrow_ok = e.tmp(f"mwrok_{tag}"); w_kpos = e.tmp(f"mwkp_{tag}")
        w_slin = e.tmp(f"mwsl_{tag}"); w_sring = e.tmp(f"mwsr_{tag}"); w_ir = e.tmp(f"mwir_{tag}")
        w_s0 = e.tmp(f"mws0_{tag}"); w_sf = e.tmp(f"mwsf_{tag}")
        w_sb = e.tmp(f"mwsb_{tag}"); w_bb = e.tmp(f"mwbb_{tag}"); w_go = e.tmp(f"mwgo_{tag}")
        e.insn(f"{wrow_ok} = v_cmp_lt_u32 {row_ld_w}, {e.v_mov_copy(wcnt, f'mwcv_{tag}')}")
        w_b0 = e.tmp(f"mwb0_{tag}")
        e.insn(f"{w_b0} = s_add_u32 {w_begin_s}, {wb}")
        e.insn(f"{w_kpos} = v_add_u32 {e.v_mov_copy(w_b0, f'mwb0v_{tag}')}, {row_ld_w}")
        e.insn(f"{w_slin} = v_sub_nc_u32 {w_kpos}, {e.v_mov_copy('%win_base_pos', f'mwbpv_{tag}')}")
        e.insn(f"{w_sring} = v_and_b32 {w_kpos}, {e.v_mov_copy(ws_m1_s, f'mwsm1v_{tag}')}")
        e.insn(f"{w_ir} = v_cmp_ne_i32 {e.v_mov_copy('%win_is_ring', f'mwirv_{tag}')}, {e.v_mov(0, f'mzwir_{tag}')}")
        e.insn(f"{w_s0} = v_cndmask_b32 {w_slin}, {w_sring}, {w_ir}")
        e.insn(f"{w_sf} = v_cndmask_b32 {e.v_mov(0, f'mzwsf_{tag}')}, {w_s0}, {wrow_ok}")
        e.insn(f"{w_sb} = v_lshlrev_b32_src0_inline {w_sf}, 10")
        e.insn(f"{w_bb} = v_lshlrev_b32_src0_inline {blk16_w}, 5")
        e.insn(f"{w_go} = v_add_u32 {w_sb}, {w_bb}")
        wg0 = e.tmp(f"mwg0_{tag}"); wg1 = e.tmp(f"mwg1_{tag}")
        e.insn(f"{wg0} = global_load_b128_saddr {w_go}, %win_kv")
        e.insn(f"{wg1} = global_load_b128_saddr {w_go}, %win_kv {{offset = 16}}")
        zw = e.v_mov(0, f"mzw_{tag}")
        own_w = []
        for vec, vt in ((wg0, "0"), (wg1, "1")):
            for j in range(4):
                ej = e.tmp(f"mwe_{tag}_{vt}_{j}"); mj = e.tmp(f"mwm_{tag}_{vt}_{j}")
                e.insn(f"{ej} = slice {vec}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                e.insn(f"{mj} = v_cndmask_b32 {zw}, {ej}, {wrow_ok}")
                own_w.append(mj)
        emit_write_k_xor(own_w, blk16_w, row_ld_w, f"w_{tag}")
        emit_write_v_xor(own_w, blk16_w, off_v, f"w_{tag}")
        e.insn(f"low.br ^st_qk_{tag}")

        # --- COMP NVFP4 LOAD ---
        e.label(f"^st_cmp_{tag}")
        blk16_c, row_ld_c = emit_loader_coords(f"c_{tag}")
        cz_c = e.v_mov(0, f"mczc_{tag}")
        cr_b4 = e.tmp(f"mcrb4_{tag}"); cr_cm = e.tmp(f"mcrcm_{tag}")
        cr_vld = e.tmp(f"mcrvld_{tag}"); cr_sf = e.tmp(f"mcrsf_{tag}")
        e.insn(f"{cr_b4} = v_lshlrev_b32_src0_inline {row_ld_c}, 2")
        e.insn(f"{cr_cm} = ds_bpermute_b32 {cr_b4}, {cid_m}")
        e.insn(f"{cr_vld} = v_cmp_ge_i32 {cr_cm}, {cz_c}")
        e.insn(f"{cr_sf} = v_cndmask_b32 {cz_c}, {cr_cm}, {cr_vld}")
        c_rb = e.tmp(f"mcrb_{tag}"); c_bx32 = e.tmp(f"mcbx32_{tag}"); c_go = e.tmp(f"mcgo_{tag}")
        e.insn(f"{c_rb} = v_lshlrev_b32_src0_inline {cr_sf}, 10")
        e.insn(f"{c_bx32} = v_lshlrev_b32_src0_inline {blk16_c}, 5")
        e.insn(f"{c_go} = v_add_u32 {c_rb}, {c_bx32}")
        cg0 = e.tmp(f"mcg0_{tag}"); cg1 = e.tmp(f"mcg1_{tag}")
        e.insn(f"{cg0} = global_load_b128_saddr {c_go}, %comp_kv")
        e.insn(f"{cg1} = global_load_b128_saddr {c_go}, %comp_kv {{offset = 16}}")
        own_c = []
        for vec, vt in ((cg0, "0"), (cg1, "1")):
            for j in range(4):
                ej = e.tmp(f"mce_{tag}_{vt}_{j}"); mj = e.tmp(f"mcm_{tag}_{vt}_{j}")
                e.insn(f"{ej} = slice {vec}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                e.insn(f"{mj} = v_cndmask_b32 {cz_c}, {ej}, {cr_vld}")
                own_c.append(mj)
        emit_write_k_xor(own_c, blk16_c, row_ld_c, f"c_{tag}")
        emit_write_v_xor(own_c, blk16_c, off_v, f"c_{tag}")
        e.insn(f"low.br ^st_qk_{tag}")

        # --- BARRIER: publishes s_k_xor & s_v_xor[sub] ---
        e.label(f"^st_qk_{tag}")
        e.insn("s_barrier")
        e.insn("low.schedule.phase")

        # QK^T WMMA reading s_k_xor @ OFF_K (16B-XOR swizzled, 1.00x bank-conflict-free!)
        # r_base = %lds_base + (l16 << 10) + dw (d_grp * 256)
        # For p=0..3: di=p uses {offset=OFF_K}, di=p+4 uses {offset=OFF_K+128}!
        l16_qk = get_lane16(f"ml16qk_{tag}")
        r_swz_q = e.tmp(f"mrswzq_{tag}"); l16_1k = e.tmp(f"ml161k_{tag}")
        rb0 = e.tmp(f"mrb0_{tag}"); r_base = e.tmp(f"mrb_{tag}")
        e.insn(f"{r_swz_q} = v_and_b32_src0_inline {l16_qk}, 7")
        e.insn(f"{l16_1k} = v_lshlrev_b32_src0_inline {l16_qk}, 10")
        e.insn(f"{rb0} = v_add_u32 %lds_base, {l16_1k}")
        e.insn(f"{r_base} = v_add_u32 {rb0}, {e.v_mov_copy(dw_s, f'mdwv_{tag}')}")
        ka_pairs = []
        for p in range(4):
            cx0 = r_swz_q if p == 0 else e.tmp(f"mqcx0_{tag}_{p}")
            if p > 0:
                e.insn(f"{cx0} = v_xor_b32_src0_inline {r_swz_q}, {p * 2}")
            cx1 = e.tmp(f"mqcx1_{tag}_{p}")
            e.insn(f"{cx1} = v_xor_b32_src0_inline {r_swz_q}, {p * 2 + 1}")
            cb0 = e.tmp(f"mqcb0_{tag}_{p}"); cb1 = e.tmp(f"mqcb1_{tag}_{p}")
            a0 = e.tmp(f"mqa0_{tag}_{p}"); a1 = e.tmp(f"mqa1_{tag}_{p}")
            e.insn(f"{cb0} = v_lshlrev_b32_src0_inline {cx0}, 4")
            e.insn(f"{cb1} = v_lshlrev_b32_src0_inline {cx1}, 4")
            e.insn(f"{a0} = v_add_u32 {r_base}, {cb0}")
            e.insn(f"{a1} = v_add_u32 {r_base}, {cb1}")
            ka_pairs.append((a0, a1))

        def _issue_k(d_i):
            aa = ka_pairs[d_i & 3][1 if d_i >= 4 else 0]
            kk0 = e.tmp(f"mk0_{tag}_{d_i}"); kk1 = e.tmp(f"mk1_{tag}_{d_i}")
            e.insn(f"{kk0} = ds_read_b128 {aa} {{offset = {OFF_K}}}")
            e.insn(f"{kk1} = ds_read_b128 {aa} {{offset = {OFF_K + 128}}}")
            return kk0, kk1
        s_ev = e.zero_acc8(f"mqkev_{tag}")
        s_od = e.zero_acc8(f"mqkod_{tag}")
        k_cur = _issue_k(0)
        for di in range(8):
            if di + 1 < 8:
                k_nxt = _issue_k(di + 1)
            kf = e.tmp(f"mkf_{tag}_{di}")
            e.insn(f"{kf} = concat({k_cur[0]}, {k_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            so = e.tmp(f"mqkso_{tag}_{di}")
            if (di & 1) == 0:
                e.insn(f"{so} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {kf}, {s_ev}")
                s_ev = so
            else:
                e.insn(f"{so} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {kf}, {s_od}")
                s_od = so
            if di + 1 < 8:
                k_cur = k_nxt

        # Write s_s @ OFF_S (NON-ALIASED with s_k_xor -> ZERO barrier!)
        l16_s = get_lane16(f"ml16s_{tag}"); lh_s = get_lhalf(f"mlhs_{tag}")
        ss_wb_s = e.tmp(f"msswbs_{tag}")
        e.insn(f"{ss_wb_s} = s_mul_i32 {w_s}, {s_1024}")
        lh_64 = e.tmp(f"mlh64_{tag}"); l16_4 = e.tmp(f"ml164_{tag}")
        sw0 = e.tmp(f"msw0_{tag}"); sw1 = e.tmp(f"msw1_{tag}")
        sw2 = e.tmp(f"msw2_{tag}"); sw_ad = e.tmp(f"mswad_{tag}")
        e.insn(f"{lh_64} = v_lshlrev_b32_src0_inline {lh_s}, 6")
        e.insn(f"{l16_4} = v_lshlrev_b32_src0_inline {l16_s}, 2")
        e.insn(f"{sw0} = v_add_u32 {e.v_mov_copy(ss_wb_s, f'msswbv_{tag}')}, {lh_64}")
        e.insn(f"{sw1} = v_add_u32 {sw0}, {l16_4}")
        e.insn(f"{sw2} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'moffs_{tag}')}")
        e.insn(f"{sw_ad} = v_add_u32 {sw2}, {sw1}")
        for e_i in range(8):
            se0 = e.tmp(f"mse0_{tag}_{e_i}"); se1 = e.tmp(f"mse1_{tag}_{e_i}"); se = e.tmp(f"mse_{tag}_{e_i}")
            e.insn(f"{se0} = slice {s_ev}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se1} = slice {s_od}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se} = v_add_f32 {se0}, {se1}")
            off_s = f" {{offset = {e_i * 128}}}" if e_i else ""
            e.insn(f"ds_write_b32 {sw_ad}, {se}{off_s}")

        # --- BARRIER: publishes s_s AND finishes all QK reads of s_k_xor! ---
        e.insn("s_barrier")
        e.insn("low.schedule.phase")

        # Reduce 4 d_grp partials into registers (sc_hp0, sc_hp1) -> ZERO s_scores32 LDS!
        k_ok = e.tmp(f"mkok_{tag}")
        e.insn(f"{k_ok} = v_cmp_ge_i32 {cid_m}, {e.v_mov(0, f'mzkok_{tag}')}")
        mg_4k_s = e.tmp(f"mmg4k_{tag}")
        e.insn(f"{mg_4k_s} = s_lshl_b32 {m_grp_s}, {s_12}")
        sr_b0 = e.tmp(f"msrb0_{tag}"); sr_base = e.tmp(f"msrb_{tag}")
        e.insn(f"{sr_b0} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'moffs2_{tag}')}")
        e.insn(f"{sr_base} = v_add_u32 {sr_b0}, {e.v_mov_copy(mg_4k_s, f'mmg4kv_{tag}')}")
        sc_l2e_v2 = e.v_mov_copy(scale_log2e_s, f"mscl2e_{tag}")

        sr_ads = []
        for hp in range(2):
            hl_s = e.tmp(f"mhls_{tag}_{hp}"); hl_v = e.tmp(f"mhlv_{tag}_{hp}")
            e.insn(f"{hl_s} = s_lshl_b32 {d_grp_s}, {s_2}")
            if hp == 1:
                hl_hp = e.tmp(f"mhlhp_{tag}_{hp}")
                e.insn(f"{hl_hp} = s_or_b32 {hl_s}, {s_2}")
                hl_sv = e.v_mov_copy(hl_hp, f"mhlsv_{tag}_{hp}")
            else:
                hl_sv = e.v_mov_copy(hl_s, f"mhlsv_{tag}_{hp}")
            e.insn(f"{hl_v} = v_or_b32 {hl_sv}, {lh_s}")
            hl_64 = e.tmp(f"mhl64_{tag}_{hp}"); sr0 = e.tmp(f"msr0_{tag}_{hp}"); sr_ad = e.tmp(f"msrad_{tag}_{hp}")
            e.insn(f"{hl_64} = v_lshlrev_b32_src0_inline {hl_v}, 6")
            e.insn(f"{sr0} = v_add_u32 {sr_base}, {hl_64}")
            e.insn(f"{sr_ad} = v_add_u32 {sr0}, {l16_4}")
            sr_ads.append(sr_ad)

        # Burst all 8 ds_read_b32 up front -> auto s_clause!
        sds = []
        for hp in range(2):
            s0 = e.tmp(f"msd0_{tag}_{hp}"); s1 = e.tmp(f"msd1_{tag}_{hp}")
            s2 = e.tmp(f"msd2_{tag}_{hp}"); s3 = e.tmp(f"msd3_{tag}_{hp}")
            e.insn(f"{s0} = ds_read_b32 {sr_ads[hp]}")
            e.insn(f"{s1} = ds_read_b32 {sr_ads[hp]} {{offset = 1024}}")
            e.insn(f"{s2} = ds_read_b32 {sr_ads[hp]} {{offset = 2048}}")
            e.insn(f"{s3} = ds_read_b32 {sr_ads[hp]} {{offset = 3072}}")
            sds.append((s0, s1, s2, s3))

        sc_out = []
        for hp in range(2):
            s0, s1, s2, s3 = sds[hp]
            sa01 = e.tmp(f"msa01_{tag}_{hp}"); sa23 = e.tmp(f"msa23_{tag}_{hp}"); ssum = e.tmp(f"mssum_{tag}_{hp}")
            e.insn(f"{sa01} = v_add_f32 {s0}, {s1}")
            e.insn(f"{sa23} = v_add_f32 {s2}, {s3}")
            e.insn(f"{ssum} = v_add_f32 {sa01}, {sa23}")
            scrw = e.tmp(f"mscrw_{tag}_{hp}"); scv = e.tmp(f"mscv_{tag}_{hp}")
            e.insn(f"{scrw} = v_mul_f32 {ssum}, {sc_l2e_v2}")
            e.insn(f"{scv} = v_cndmask_b32 {c_ninf_s}, {scrw}, {k_ok}")
            sc_out.append(scv)
        e.insn(f"low.br ^st_done_{tag}({sc_out[0]}: reg<amdgpu.vgpr>, {sc_out[1]}: reg<amdgpu.vgpr>)")

        sc0_p = f"%sc_{tag}_0"; sc1_p = f"%sc_{tag}_1"
        e.label(f"^st_done_{tag}({sc0_p}: reg<amdgpu.vgpr>, {sc1_p}: reg<amdgpu.vgpr>)")
        return sc0_p, sc1_p

    # =========================================================================
    # MAIN PAIRED TILE LOOP (B_K = 32 keys/iter, 6 barriers/32 keys!)
    # =========================================================================
    loop_params = (
        ["%tile_p: reg<amdgpu.sgpr>",
         "%m_hp0: reg<amdgpu.vgpr>", "%l_hp0: reg<amdgpu.vgpr>",
         "%m_hp1: reg<amdgpu.vgpr>", "%l_hp1: reg<amdgpu.vgpr>"]
        + [f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.label(f"^m_loop({', '.join(loop_params)})")
    more_t = e.tmp("mmoret")
    e.insn(f"{more_t} = s_cmp_lt_u32 %tile_p, {n_win_s}")
    e.insn(f"low.cond_br {more_t}, ^m_body, ^c_entry : reg<amdgpu.scc>")

    e.label("^m_body")
    sv0_s, cid0_m = emit_prescan("%tile_p", "s0")
    has_pair = e.tmp("mhasp")
    e.insn(f"{has_pair} = s_cmp_lg_i32 {sv0_s}, {s_0}")
    e.insn(f"low.cond_br {has_pair}, ^m_run_pair, ^m_skip : reg<amdgpu.scc>")

    e.label("^m_run_pair")
    # Single B_K=16 tile: Load K+V -> BAR#1 -> QK -> write s_s -> BAR#2 -> Red -> (sc0_hp0, sc0_hp1)
    sc0_hp0, sc0_hp1 = emit_subtile_load_qk_red("%tile_p", sv0_s, cid0_m, OFF_V0, "t0")

    # =========================================================================
    # FUSED 32-KEY DUAL-HEAD REGISTER SOFTMAX (ZERO s_m/s_l/s_scores32 LDS!)
    #   Writes s_p32 @ OFF_P (32768) & s_alpha @ OFF_ALPHA (37888) â€” s_k_xor is DEAD!
    # =========================================================================
    e.insn("low.schedule.phase")
    l16_sm = get_lane16("ml16sm"); lh_sm = get_lhalf("mlhsm")
    c_zp = e.v_mov(0, "mzp")
    c_7fff_p = e.v_mov(0x7FFF, "mc7fp")
    c_80_v = e.v_mov(P32_ROW_STRIDE, "mc80p")
    l16_2 = e.tmp("ml162")
    e.insn(f"{l16_2} = v_lshlrev_b32_src0_inline {l16_sm}, 1")
    s_00010001 = e.s_mov(0x00010001, "msm01")
    sm_pair = e.tmp("msmpair")
    e.insn(f"{sm_pair} = concat({s_00010001}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")

    k0_ok_sm = e.tmp("mk0oksm")
    e.insn(f"{k0_ok_sm} = v_cmp_ge_i32 {cid0_m}, {c_zp}")

    sc0s = [sc0_hp0, sc0_hp1]
    old_ms = ["%m_hp0", "%m_hp1"]
    old_ls = ["%l_hp0", "%l_hp1"]

    tm4s = []
    for hp in range(2):
        tm1 = e.tmp(f"mtm1_{hp}"); tm2 = e.tmp(f"mtm2_{hp}"); tm3 = e.tmp(f"mtm3_{hp}"); tm4 = e.tmp(f"mtm4_{hp}")
        e.insn(f"{tm1} = v_max_f32_dpp16 {sc0s[hp]}, {sc0s[hp]} {{dpp_ctrl = 353}}")
        e.insn(f"{tm2} = v_max_f32_dpp16 {tm1}, {tm1} {{dpp_ctrl = 354}}")
        e.insn(f"{tm3} = v_max_f32_dpp16 {tm2}, {tm2} {{dpp_ctrl = 356}}")
        e.insn(f"{tm4} = v_max_f32_dpp16 {tm3}, {tm3} {{dpp_ctrl = 360}}")
        tm4s.append(tm4)

    new_ms = []; mdiffs = []; p0diffs = []
    for hp in range(2):
        nm = e.tmp(f"mnewm_{hp}"); md = e.tmp(f"mmdiff_{hp}"); pd0 = e.tmp(f"mp0d_{hp}")
        e.insn(f"{nm} = v_max_f32 {old_ms[hp]}, {tm4s[hp]}")
        e.insn(f"{md} = v_sub_f32 {old_ms[hp]}, {nm}")
        e.insn(f"{pd0} = v_sub_f32 {sc0s[hp]}, {nm}")
        new_ms.append(nm); mdiffs.append(md); p0diffs.append(pd0)

    alphas = []; p0_vs = []
    for hp in range(2):
        al = e.tmp(f"malph_{hp}"); pe0 = e.tmp(f"mp0e_{hp}"); pv0 = e.tmp(f"mp0v_{hp}")
        e.insn(f"{al} = v_exp_f32 {mdiffs[hp]}")
        e.insn(f"{pe0} = v_exp_f32 {p0diffs[hp]}")
        e.insn(f"{pv0} = v_cndmask_b32 {c_zp}, {pe0}, {k0_ok_sm}")
        alphas.append(al); p0_vs.append(pv0)

    new_ls = []; sh_ads = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        la1 = e.tmp(f"mla1_{hp}"); la2 = e.tmp(f"mla2_{hp}"); la3 = e.tmp(f"mla3_{hp}"); la4 = e.tmp(f"mla4_{hp}")
        e.insn(f"{la1} = v_add_f32_dpp16 {p0_vs[hp]}, {p0_vs[hp]} {{dpp_ctrl = 353}}")
        e.insn(f"{la2} = v_add_f32_dpp16 {la1}, {la1} {{dpp_ctrl = 354}}")
        e.insn(f"{la3} = v_add_f32_dpp16 {la2}, {la2} {{dpp_ctrl = 356}}")
        e.insn(f"{la4} = v_add_f32_dpp16 {la3}, {la3} {{dpp_ctrl = 360}}")
        nl = e.tmp(f"mnewl_{hp}")
        e.insn(f"{nl} = v_fma_f32 {old_ls[hp]}, {alphas[hp]}, {la4}")
        new_ls.append(nl)

        sh_v = e.tmp(f"mshsm_{hp}"); sh_o = e.tmp(f"mshsmo_{hp}"); sh_ad = e.tmp(f"mshsma_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mshsmbs_{hp}')}, {lh_sm}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sh_ad} = v_add_u32 %lds_base, {sh_o}")
        sh_ads.append(sh_ad)

        p0_rn = e.f32_to_bf16_rne_u32(p0_vs[hp], c_7fff_p)
        p0_bf = e.tmp(f"mp0bf_{hp}")
        e.insn(f"{p0_bf} = v_lshrrev_b32_src0_inline {p0_rn}, 16")
        sp_r = e.tmp(f"mspr_{hp}"); sp_o = e.tmp(f"mspo_{hp}"); sp_ad = e.tmp(f"mspad_{hp}")
        e.insn(f"{sp_r} = v_mul_lo_u32 {sh_v}, {c_80_v}")
        e.insn(f"{sp_o} = v_add_u32 {sp_r}, {l16_2}")
        e.insn(f"{sp_ad} = v_add_u32 %lds_base, {sp_o}")
        e.insn(f"ds_write_b16 {sp_ad}, {p0_bf} {{offset = {OFF_P}}}")

    # Only s_alpha[64] needs LDS publish (m_hp & l_hp stay in VGPRs!)
    ex_sm = e.tmp("mexsm_b"); ex_smc = e.tmp("mexsmc_b")
    e.insn(f"{ex_sm}, {ex_smc} = s_and_saveexec_b64 {sm_pair}")
    e.insn(f"ds_write_b32 {sh_ads[0]}, {alphas[0]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {sh_ads[1]}, {alphas[1]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {ex_sm}")

    # =========================================================================
    # BARRIER #5: Publishes s_p32 & s_alpha!
    # =========================================================================
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # =========================================================================
    # STAGE 3: SINGLE Rescale + Back-to-Back PV0 + PV1!
    # =========================================================================
    lh_pv = get_lhalf("mlhpv")
    mh0_v = e.v_mov_copy(mh0_s, "mmh0va")
    al_lh = e.tmp("mallh"); al_off = e.tmp("maloff"); al_ad = e.tmp("malad")
    e.insn(f"{al_lh} = v_add_u32 {mh0_v}, {lh_pv}")
    e.insn(f"{al_off} = v_lshlrev_b32_src0_inline {al_lh}, 2")
    e.insn(f"{al_ad} = v_add_u32 %lds_base, {al_off}")
    al_vs = []
    for e_i in range(8):
        ae = e.tmp(f"malv{e_i}")
        e.insn(f"{ae} = ds_read_b32 {al_ad} {{offset = {OFF_ALPHA + e_i * 8}}}")
        al_vs.append(ae)

    c_1f_al = e.v_mov(0x3F800000, "mc1fal")
    al_diff = e.tmp("mald0")
    e.insn(f"{al_diff} = v_xor_b32 {al_vs[0]}, {c_1f_al}")
    for e_i in range(1, 8):
        dx = e.tmp(f"maldx{e_i}"); do = e.tmp(f"maldo{e_i}")
        e.insn(f"{dx} = v_xor_b32 {al_vs[e_i]}, {c_1f_al}")
        e.insn(f"{do} = v_or_b32 {al_diff}, {dx}")
        al_diff = do
    need_rs_m = e.tmp("mnrsm"); need_rs_lo = e.tmp("mnrslo"); need_rs_s = e.tmp("mnrss")
    e.insn(f"{need_rs_m} = v_cmp_ne_i32 {al_diff}, {e.v_mov(0, 'mznrs')}")
    e.insn(f"{need_rs_lo} = slice {need_rs_m}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{need_rs_s} = s_cmp_lg_i32 {need_rs_lo}, {s_0}")
    e.insn(f"low.cond_br {need_rs_s}, ^m_do_rs, ^m_skip_rs : reg<amdgpu.scc>")

    e.label("^m_do_rs")
    o_rs = []
    for di in range(8):
        e.insn("low.schedule.phase")
        els = []
        for e_i in range(8):
            oe = e.tmp(f"moe{di}_{e_i}"); sc_o = e.tmp(f"mos{di}_{e_i}")
            e.insn(f"{oe} = slice %o_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{sc_o} = v_mul_f32 {oe}, {al_vs[e_i]}")
            els.append(sc_o)
        oc = e.tmp(f"mocr{di}")
        e.insn(f"{oc} = concat({', '.join(els)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        o_rs.append(oc)
    e.insn(f"low.br ^m_pv_go({', '.join(f'{o_rs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

    e.label("^m_skip_rs")
    e.insn(f"low.br ^m_pv_go({', '.join(f'%o_acc{i}: reg<amdgpu.vgpr x8>' for i in range(8))})")

    e.label("^m_pv_go(" + ", ".join(f"%o_r{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    # Shared PV address setup (reused for BOTH PV0 @ OFF_V0=0 and PV1 @ OFF_V1=16384!)
    e.insn("low.schedule.phase")
    l16_pv = get_lane16("ml16pv")
    c_80_pv = e.v_mov(P32_ROW_STRIDE, "mc80pv")
    pm_row = e.tmp("mpmrow"); pm_o = e.tmp("mpmo"); pm_ad = e.tmp("mpmad")
    e.insn(f"{pm_row} = v_add_u32 {mh0_v}, {l16_pv}")
    e.insn(f"{pm_o} = v_mul_lo_u32 {pm_row}, {c_80_pv}")
    e.insn(f"{pm_ad} = v_add_u32 %lds_base, {pm_o}")

    v_swz_s = e.tmp("mvswzs"); v_swz = e.tmp("mvswz"); l16_64 = e.tmp("ml1664")
    e.insn(f"{v_swz_s} = v_lshrrev_b32_src0_inline {l16_pv}, 1")
    e.insn(f"{v_swz} = v_and_b32_src0_inline {v_swz_s}, 3")
    e.insn(f"{l16_64} = v_lshlrev_b32_src0_inline {l16_pv}, 6")
    dg_bo_s = e.tmp("mdgbos")
    # d_grp * 4 * 1024 = d_grp << 12!
    e.insn(f"{dg_bo_s} = s_mul_i32 {d_grp_s}, {s_4160}")
    vb_0 = e.tmp("mvb0"); vb_base = e.tmp("mvbb")
    e.insn(f"{vb_0} = v_add_u32 %lds_base, {e.v_mov_copy(dg_bo_s, 'mdgbov')}")
    e.insn(f"{vb_base} = v_add_u32 {vb_0}, {l16_64}")
    va_cols = []
    for k in range(4):
        cx = v_swz if k == 0 else e.tmp(f"mvcx{k}")
        if k > 0:
            e.insn(f"{cx} = v_xor_b32_src0_inline {v_swz}, {k}")
        cb = e.tmp(f"mvcb{k}"); va = e.tmp(f"mvca{k}")
        e.insn(f"{cb} = v_lshlrev_b32_src0_inline {cx}, 4")
        e.insn(f"{va} = v_add_u32 {vb_base}, {cb}")
        va_cols.append(va)

    def emit_pv_pass(o_in, sv_s, p_off, v_base_off, tag):
        sv_ok = e.tmp(f"mpvok_{tag}")
        e.insn(f"{sv_ok} = s_cmp_lg_i32 {sv_s}, {s_0}")
        e.insn(f"low.cond_br {sv_ok}, ^mpv_do_{tag}, ^mpv_sk_{tag} : reg<amdgpu.scc>")

        e.label(f"^mpv_do_{tag}")
        e.insn("low.schedule.phase")
        pf0 = e.tmp(f"mpf0_{tag}"); pf1 = e.tmp(f"mpf1_{tag}"); pf = e.tmp(f"mpf_{tag}")
        e.insn(f"{pf0} = ds_read_b128 {pm_ad} {{offset = {p_off}}}")
        e.insn(f"{pf1} = ds_read_b128 {pm_ad} {{offset = {p_off + 16}}}")
        e.insn(f"{pf} = concat({pf0}, {pf1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        def _issue_v(d_i):
            bo = v_base_off + (d_i >> 1) * V_BLK_STRIDE
            bs_ = f" {{offset = {bo}}}" if bo else ""
            ci_ = (d_i & 1) << 1
            flp_ = (d_i >> 1) & 1
            vv0 = e.tmp(f"mv0_{tag}_{d_i}"); vv1 = e.tmp(f"mv1_{tag}_{d_i}")
            e.insn(f"{vv0} = ds_read_b128 {va_cols[ci_ ^ flp_]}{bs_}")
            e.insn(f"{vv1} = ds_read_b128 {va_cols[(ci_ + 1) ^ flp_]}{bs_}")
            return vv0, vv1
        o_outs = []
        v_cur = _issue_v(0)
        for di in range(8):
            if di + 1 < 8:
                v_nxt = _issue_v(di + 1)
            vf = e.tmp(f"mvf_{tag}_{di}")
            e.insn(f"{vf} = concat({v_cur[0]}, {v_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            oo = e.tmp(f"moo_{tag}_{di}")
            e.insn(f"{oo} = v_wmma_f32_16x16x16_bf16 {pf}, {vf}, {o_in[di]}")
            o_outs.append(oo)
            if di + 1 < 8:
                v_cur = v_nxt
        e.insn(f"low.br ^mpv_dn_{tag}({', '.join(f'{o_outs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

        e.label(f"^mpv_sk_{tag}")
        e.insn(f"low.br ^mpv_dn_{tag}({', '.join(f'{o_in[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")

        o_res = [f"%opv_{tag}_{i}" for i in range(8)]
        e.label(f"^mpv_dn_{tag}(" + ", ".join(f"{o_res[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
        return o_res

    o_after1 = emit_pv_pass([f"%o_r{i}" for i in range(8)], sv0_s, OFF_P, OFF_V0, "pv0")

    # =========================================================================
    # BARRIER #6: Protects s_v_xor[0..1] & s_p32 before next pair's Load0!
    # =========================================================================
    e.insn("s_barrier")

    tn_s = e.tmp("mtns")
    e.insn(f"{tn_s} = s_add_u32 %tile_p, {s_1}")
    next_args = (
        [f"{tn_s}: reg<amdgpu.sgpr>",
         f"{new_ms[0]}: reg<amdgpu.vgpr>", f"{new_ls[0]}: reg<amdgpu.vgpr>",
         f"{new_ms[1]}: reg<amdgpu.vgpr>", f"{new_ls[1]}: reg<amdgpu.vgpr>"]
        + [f"{o_after1[i]}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.insn(f"low.br ^m_loop({', '.join(next_args)})")

    e.label("^m_skip")
    ts_s = e.tmp("mtss")
    e.insn(f"{ts_s} = s_add_u32 %tile_p, {s_1}")
    skip_args = (
        [f"{ts_s}: reg<amdgpu.sgpr>",
         "%m_hp0: reg<amdgpu.vgpr>", "%l_hp0: reg<amdgpu.vgpr>",
         "%m_hp1: reg<amdgpu.vgpr>", "%l_hp1: reg<amdgpu.vgpr>"]
        + [f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.insn(f"low.br ^m_loop({', '.join(skip_args)})")

    # =========================================================================
    # PHASE 2: TRUE ZERO-VMCNT(0) SOFTWARE-PIPELINED COMPRESSED NVFP4 LOOP!
    #   Processes tile_c in [0, n_comp_s) -> ZERO win/comp branches, ZERO slice/concat
    #   before the next iteration, ONLY +3 VGPRs (pk64: x2, sf8r: x1)!
    # =========================================================================
    def _c_prescan(ct_s, tag):
        """Returns (c_vld_s: sgpr 0/1, cid_m: vgpr) for comp tile index ct_s in [0, n_comp_s)."""
        cb = e.tmp(f"cpcb_{tag}"); crem = e.tmp(f"cpcr_{tag}"); ccnt = e.tmp(f"cpcc_{tag}")
        e.insn(f"{cb} = s_lshl_b32 {ct_s}, {s_4}")
        e.insn(f"{crem} = s_sub_u32 %n_comp_sel, {cb}")
        e.insn(f"{ccnt} = s_min_i32 {crem}, {s_16}")
        l16_c = get_lane16(f"cpl16_{tag}")
        cz = e.v_mov(0, f"cpcz_{tag}"); cm1 = e.v_mov(-1, f"cpcm1_{tag}")
        cl_ok = e.tmp(f"cpclok_{tag}"); cl_sf = e.tmp(f"cpclsf_{tag}")
        e.insn(f"{cl_ok} = v_cmp_lt_u32 {l16_c}, {e.v_mov_copy(ccnt, f'cpccv_{tag}')}")
        e.insn(f"{cl_sf} = v_cndmask_b32 {cz}, {l16_c}, {cl_ok}")
        cb4 = e.tmp(f"cpcb4_{tag}")
        e.insn(f"{cb4} = s_lshl_b32 {cb}, {s_2}")
        cb_p = e.ptr_add_s_u64(cids_tok_ptr, cb4)
        cl_b4 = e.tmp(f"cpclb4_{tag}"); cid_r = e.tmp(f"cpcidr_{tag}"); cid_m = e.tmp(f"cpcidm_{tag}")
        e.insn(f"{cl_b4} = v_lshlrev_b32_src0_inline {cl_sf}, 2")
        e.insn(f"{cid_r} = global_load_b32_saddr {cl_b4}, {cb_p} {{slc = 1, dlc = 1}}")
        e.insn(f"{cid_m} = v_cndmask_b32 {cm1}, {cid_r}, {cl_ok}")
        any_vm = e.tmp(f"cpavm_{tag}"); any_lo = e.tmp(f"cpalo_{tag}")
        any_v = e.tmp(f"cpany_{tag}"); c_vld_s = e.tmp(f"cpcvld_{tag}")
        e.insn(f"{any_vm} = v_cmp_ge_i32 {cid_m}, {cz}")
        e.insn(f"{any_lo} = slice {any_vm}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{any_v} = s_cmp_lg_i32 {any_lo}, {s_0}")
        e.insn(f"{c_vld_s} = s_cselect_b32 {s_1}, {s_0}, {any_v}")
        return c_vld_s, cid_m

    def _c_issue_load(cid_m, blk16_c, row_ld_c, tag):
        """Compute MALL-resident BF16 offset (1 VGPR instead of 8!) + mask; loads fire inside _c_sub_unpack_qk_red."""
        cz_c = e.v_mov(0, f"clcz_{tag}")
        cr_b4 = e.tmp(f"clrb4_{tag}"); cr_cm = e.tmp(f"clrcm_{tag}")
        cr_vld = e.tmp(f"clrvld_{tag}"); cr_sf = e.tmp(f"clrsf_{tag}")
        e.insn(f"{cr_b4} = v_lshlrev_b32_src0_inline {row_ld_c}, 2")
        e.insn(f"{cr_cm} = ds_bpermute_b32 {cr_b4}, {cid_m}")
        e.insn(f"{cr_vld} = v_cmp_ge_i32 {cr_cm}, {cz_c}")
        e.insn(f"{cr_sf} = v_cndmask_b32 {cz_c}, {cr_cm}, {cr_vld}")
        c_rb = e.tmp(f"clrb_{tag}"); c_bx32 = e.tmp(f"clbx32_{tag}"); c_go = e.tmp(f"clgo_{tag}")
        e.insn(f"{c_rb} = v_lshlrev_b32_src0_inline {cr_sf}, 10")
        e.insn(f"{c_bx32} = v_lshlrev_b32_src0_inline {blk16_c}, 5")
        e.insn(f"{c_go} = v_add_u32 {c_rb}, {c_bx32}")
        c_mi = e.tmp(f"clmi_{tag}")
        e.insn(f"{c_mi} = v_cndmask_b32 {cz_c}, {e.v_mov(1, f'cl1_{tag}')}, {cr_vld}")
        return c_go, cz_c, c_mi

    e.label("^c_entry")
    has_any_c = e.tmp("chasanyc")
    e.insn(f"{has_any_c} = s_cmp_gt_u32 {n_comp_s}, {s_0}")
    e.insn(f"low.cond_br {has_any_c}, ^c_prolog, ^c_zero_ep : reg<amdgpu.scc>")

    e.label("^c_zero_ep")
    e.insn("low.br ^m_ep_join(%l_hp0: reg<amdgpu.vgpr>, %l_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    e.label("^c_prolog")
    cblk16, crowld = emit_loader_coords("cp")
    csv0, ccid0 = _c_prescan(s_0, "p0")
    cpk0, csf0, crm0 = _c_issue_load(ccid0, cblk16, crowld, "p0")
    e.insn("low.br ^c_loop("
           f"{s_0}: reg<amdgpu.sgpr>, {csv0}: reg<amdgpu.sgpr>, {ccid0}: reg<amdgpu.vgpr>, "
           f"{cpk0}: reg<amdgpu.vgpr>, {csf0}: reg<amdgpu.vgpr>, {crm0}: reg<amdgpu.vgpr>, "
           "%m_hp0: reg<amdgpu.vgpr>, %l_hp0: reg<amdgpu.vgpr>, "
           "%m_hp1: reg<amdgpu.vgpr>, %l_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%o_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    c_lp = (
        ["%ct_p: reg<amdgpu.sgpr>", "%csv_c: reg<amdgpu.sgpr>", "%ccid_c: reg<amdgpu.vgpr>",
         "%cpk_c: reg<amdgpu.vgpr>", "%csf_c: reg<amdgpu.vgpr>", "%crm_c: reg<amdgpu.vgpr>",
         "%cm_hp0: reg<amdgpu.vgpr>", "%cl_hp0: reg<amdgpu.vgpr>",
         "%cm_hp1: reg<amdgpu.vgpr>", "%cl_hp1: reg<amdgpu.vgpr>"]
        + [f"%co_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
    )
    e.label(f"^c_loop({', '.join(c_lp)})")
    # Compute indices for sub1 (ct_p+1) and next iter's sub0 (ct_p+2)
    ct1_s = e.tmp("cct1s"); ct2_s = e.tmp("cct2s")
    chas_1 = e.tmp("cchas1"); chas_2 = e.tmp("cchas2")
    e.insn(f"{ct1_s} = s_add_u32 %ct_p, {s_1}")
    e.insn(f"{ct2_s} = s_add_u32 %ct_p, {s_2}")
    e.insn(f"{chas_1} = s_cmp_lt_u32 {ct1_s}, {n_comp_s}")
    e.insn(f"{chas_2} = s_cmp_lt_u32 {ct2_s}, {n_comp_s}")

    # Shared helper: unpack (pk, sf, rm) -> write s_k_xor + s_v_xor[off_v] -> BAR -> issue next load -> QK -> s_s -> BAR -> reduce!
    def _c_sub_unpack_qk_red(pk_r, sf_r, rm_r, cid_r, next_cid, off_v, tag, do_next_ld):
        cz_u = e.v_mov(0, f"cu0_{tag}")
        cvld_u = e.tmp(f"cuvld_{tag}")
        e.insn(f"{cvld_u} = v_cmp_ne_i32 {rm_r}, {cz_u}")
        cg0_u = e.tmp(f"cug0_{tag}"); cg1_u = e.tmp(f"cug1_{tag}")
        e.insn(f"{cg0_u} = global_load_b128_saddr {pk_r}, %comp_kv")
        e.insn(f"{cg1_u} = global_load_b128_saddr {pk_r}, %comp_kv {{offset = 16}}")
        cown = []
        for vec, vt in ((cg0_u, "0"), (cg1_u, "1")):
            for j in range(4):
                ej = e.tmp(f"cue_{tag}_{vt}_{j}"); mj = e.tmp(f"cum_{tag}_{vt}_{j}")
                e.insn(f"{ej} = slice {vec}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
                e.insn(f"{mj} = v_cndmask_b32 {cz_u}, {ej}, {cvld_u}")
                cown.append(mj)
        emit_write_k_xor(cown, cblk16, crowld, f"cw_{tag}")
        emit_write_v_xor(cown, cblk16, off_v, f"cw_{tag}")
        e.insn("s_barrier")
        e.insn("low.schedule.phase")
        nxt_tup = None
        if do_next_ld:
            nxt_tup = _c_issue_load(next_cid, cblk16, crowld, f"nl_{tag}")
        e.insn("low.schedule.phase")
        cl16_qk = get_lane16(f"cl16qk_{tag}")
        crswz_q = e.tmp(f"crswzq_{tag}"); cl16_1k = e.tmp(f"cl161k_{tag}")
        crb0 = e.tmp(f"crb0q_{tag}"); crbase = e.tmp(f"crbq_{tag}")
        e.insn(f"{crswz_q} = v_and_b32_src0_inline {cl16_qk}, 7")
        e.insn(f"{cl16_1k} = v_lshlrev_b32_src0_inline {cl16_qk}, 10")
        e.insn(f"{crb0} = v_add_u32 %lds_base, {cl16_1k}")
        e.insn(f"{crbase} = v_add_u32 {crb0}, {e.v_mov_copy(dw_s, f'cdwvq_{tag}')}")
        cka = []
        for p_ in range(4):
            cx0 = crswz_q if p_ == 0 else e.tmp(f"cqcx0_{tag}_{p_}")
            if p_ > 0: e.insn(f"{cx0} = v_xor_b32_src0_inline {crswz_q}, {p_ * 2}")
            cx1 = e.tmp(f"cqcx1_{tag}_{p_}"); e.insn(f"{cx1} = v_xor_b32_src0_inline {crswz_q}, {p_ * 2 + 1}")
            cb0_ = e.tmp(f"cqcb0_{tag}_{p_}"); cb1_ = e.tmp(f"cqcb1_{tag}_{p_}")
            a0_ = e.tmp(f"cqa0_{tag}_{p_}"); a1_ = e.tmp(f"cqa1_{tag}_{p_}")
            e.insn(f"{cb0_} = v_lshlrev_b32_src0_inline {cx0}, 4")
            e.insn(f"{cb1_} = v_lshlrev_b32_src0_inline {cx1}, 4")
            e.insn(f"{a0_} = v_add_u32 {crbase}, {cb0_}")
            e.insn(f"{a1_} = v_add_u32 {crbase}, {cb1_}")
            cka.append((a0_, a1_))
        def _c_ik(d_i):
            aa = cka[d_i & 3][1 if d_i >= 4 else 0]
            kk0 = e.tmp(f"ck0_{tag}_{d_i}"); kk1 = e.tmp(f"ck1_{tag}_{d_i}")
            e.insn(f"{kk0} = ds_read_b128 {aa} {{offset = {OFF_K}}}")
            e.insn(f"{kk1} = ds_read_b128 {aa} {{offset = {OFF_K + 128}}}")
            return kk0, kk1
        cs_ev = e.zero_acc8(f"cqkev_{tag}"); cs_od = e.zero_acc8(f"cqkod_{tag}")
        ck_cur = _c_ik(0)
        for di in range(8):
            if di + 1 < 8: ck_nxt = _c_ik(di + 1)
            ckf = e.tmp(f"ckf_{tag}_{di}")
            e.insn(f"{ckf} = concat({ck_cur[0]}, {ck_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            cso = e.tmp(f"cqkso_{tag}_{di}")
            if (di & 1) == 0:
                e.insn(f"{cso} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {ckf}, {cs_ev}")
                cs_ev = cso
            else:
                e.insn(f"{cso} = v_wmma_f32_16x16x16_bf16 {q_regs[di]}, {ckf}, {cs_od}")
                cs_od = cso
            if di + 1 < 8: ck_cur = ck_nxt
        cl16_s = get_lane16(f"cl16s_{tag}"); clh_s = get_lhalf(f"clhs_{tag}")
        css_wb = e.tmp(f"csswbs_{tag}"); e.insn(f"{css_wb} = s_mul_i32 {w_s}, {s_1024}")
        clh64 = e.tmp(f"clh64_{tag}"); cl164 = e.tmp(f"cl164_{tag}")
        csw0 = e.tmp(f"csw0_{tag}"); csw1 = e.tmp(f"csw1_{tag}"); csw2 = e.tmp(f"csw2_{tag}"); cswad = e.tmp(f"cswad_{tag}")
        e.insn(f"{clh64} = v_lshlrev_b32_src0_inline {clh_s}, 6")
        e.insn(f"{cl164} = v_lshlrev_b32_src0_inline {cl16_s}, 2")
        e.insn(f"{csw0} = v_add_u32 {e.v_mov_copy(css_wb, f'csswbv_{tag}')}, {clh64}")
        e.insn(f"{csw1} = v_add_u32 {csw0}, {cl164}")
        e.insn(f"{csw2} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'coffs_{tag}')}")
        e.insn(f"{cswad} = v_add_u32 {csw2}, {csw1}")
        for e_i in range(8):
            se0 = e.tmp(f"cse0_{tag}_{e_i}"); se1 = e.tmp(f"cse1_{tag}_{e_i}"); se = e.tmp(f"cse_{tag}_{e_i}")
            e.insn(f"{se0} = slice {cs_ev}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se1} = slice {cs_od}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{se} = v_add_f32 {se0}, {se1}")
            e.insn(f"ds_write_b32 {cswad}, {se}" + (f" {{offset = {e_i * 128}}}" if e_i else ""))
        e.insn("s_barrier")
        e.insn("low.schedule.phase")
        c_ninf_c = e.v_mov(f32_u32(-1e30), f"ccninf_{tag}")
        ck_ok = e.tmp(f"ckok_{tag}"); e.insn(f"{ck_ok} = v_cmp_ge_i32 {cid_r}, {e.v_mov(0, f'czkok_{tag}')}")
        cmg4k = e.tmp(f"cmg4k_{tag}"); e.insn(f"{cmg4k} = s_lshl_b32 {m_grp_s}, {s_12}")
        csrb0 = e.tmp(f"csrb0_{tag}"); csrb = e.tmp(f"csrb_{tag}")
        e.insn(f"{csrb0} = v_add_u32 %lds_base, {e.v_mov(OFF_S, f'coffs2_{tag}')}")
        e.insn(f"{csrb} = v_add_u32 {csrb0}, {e.v_mov_copy(cmg4k, f'cmg4kv_{tag}')}")
        csc_l2e = e.v_mov_copy(scale_log2e_s, f"cscl2e_{tag}")
        csra = []
        for hp in range(2):
            hls = e.tmp(f"chls_{tag}_{hp}"); e.insn(f"{hls} = s_lshl_b32 {d_grp_s}, {s_2}")
            if hp == 1:
                hlh = e.tmp(f"chlh_{tag}_{hp}"); e.insn(f"{hlh} = s_or_b32 {hls}, {s_2}"); hlsv = e.v_mov_copy(hlh, f"chlsv_{tag}_{hp}")
            else:
                hlsv = e.v_mov_copy(hls, f"chlsv_{tag}_{hp}")
            hlv = e.tmp(f"chlv_{tag}_{hp}"); e.insn(f"{hlv} = v_or_b32 {hlsv}, {clh_s}")
            hl64 = e.tmp(f"chl64_{tag}_{hp}"); sr0 = e.tmp(f"csr0_{tag}_{hp}"); srad = e.tmp(f"csrad_{tag}_{hp}")
            e.insn(f"{hl64} = v_lshlrev_b32_src0_inline {hlv}, 6")
            e.insn(f"{sr0} = v_add_u32 {csrb}, {hl64}")
            e.insn(f"{srad} = v_add_u32 {sr0}, {cl164}")
            csra.append(srad)
        csds = []
        for hp in range(2):
            a0_ = e.tmp(f"csd0_{tag}_{hp}"); a1_ = e.tmp(f"csd1_{tag}_{hp}"); a2_ = e.tmp(f"csd2_{tag}_{hp}"); a3_ = e.tmp(f"csd3_{tag}_{hp}")
            e.insn(f"{a0_} = ds_read_b32 {csra[hp]}")
            e.insn(f"{a1_} = ds_read_b32 {csra[hp]} {{offset = 1024}}")
            e.insn(f"{a2_} = ds_read_b32 {csra[hp]} {{offset = 2048}}")
            e.insn(f"{a3_} = ds_read_b32 {csra[hp]} {{offset = 3072}}")
            csds.append((a0_, a1_, a2_, a3_))
        csc = []
        for hp in range(2):
            a0_, a1_, a2_, a3_ = csds[hp]
            s01 = e.tmp(f"cs01_{tag}_{hp}"); s23 = e.tmp(f"cs23_{tag}_{hp}"); ssum = e.tmp(f"cssm_{tag}_{hp}")
            scrw = e.tmp(f"cscrw_{tag}_{hp}"); scv = e.tmp(f"cscv_{tag}_{hp}")
            e.insn(f"{s01} = v_add_f32 {a0_}, {a1_}")
            e.insn(f"{s23} = v_add_f32 {a2_}, {a3_}")
            e.insn(f"{ssum} = v_add_f32 {s01}, {s23}")
            e.insn(f"{scrw} = v_mul_f32 {ssum}, {csc_l2e}")
            e.insn(f"{scv} = v_cndmask_b32 {c_ninf_c}, {scrw}, {ck_ok}")
            csc.append(scv)
        return csc[0], csc[1], nxt_tup

    # Prescan sub1 (ct_p+1) overlapping with sub0 unpack!
    e.insn(f"low.cond_br {chas_1}, ^c_ps1, ^c_ps1z : reg<amdgpu.scc>")
    e.label("^c_ps1")
    csv1_a, ccid1_a = _c_prescan(ct1_s, "p1")
    e.insn(f"low.br ^c_ps1j({csv1_a}: reg<amdgpu.sgpr>, {ccid1_a}: reg<amdgpu.vgpr>)")
    e.label("^c_ps1z")
    e.insn(f"low.br ^c_ps1j({s_0}: reg<amdgpu.sgpr>, {e.v_mov(-1, 'cp1m1')}: reg<amdgpu.vgpr>)")
    e.label("^c_ps1j(%csv1_c: reg<amdgpu.sgpr>, %ccid1_c: reg<amdgpu.vgpr>)")

    # Skip whole pair if neither sub0 nor sub1 valid
    cany_s = e.tmp("ccanys"); cgo_p = e.tmp("ccgop")
    e.insn(f"{cany_s} = s_or_b32 %csv_c, %csv1_c")
    e.insn(f"{cgo_p} = s_cmp_lg_i32 {cany_s}, {s_0}")
    e.insn(f"low.cond_br {cgo_p}, ^c_run, ^c_skip : reg<amdgpu.scc>")

    e.label("^c_run")
    # --- SUB0: unpack %cpk_c -> s_k + s_v0 -> BAR#1 -> issue DRAM load for sub1 -> QK0 -> s_s -> BAR#2 -> Red0 ---
    c0_ok = e.tmp("cc0ok"); e.insn(f"{c0_ok} = s_cmp_lg_i32 %csv_c, {s_0}")
    e.insn(f"low.cond_br {c0_ok}, ^c_s0_go, ^c_s0_sk : reg<amdgpu.scc>")
    e.label("^c_s0_go")
    sc0_0g, sc0_1g, ld1_tup = _c_sub_unpack_qk_red("%cpk_c", "%csf_c", "%crm_c", "%ccid_c", "%ccid1_c", OFF_V0, "s0", True)
    e.insn(f"low.br ^c_s0_dn({sc0_0g}: reg<amdgpu.vgpr>, {sc0_1g}: reg<amdgpu.vgpr>, {ld1_tup[0]}: reg<amdgpu.vgpr>, {ld1_tup[1]}: reg<amdgpu.vgpr>, {ld1_tup[2]}: reg<amdgpu.vgpr>)")
    e.label("^c_s0_sk")
    pk1s, sf1s, rm1s = _c_issue_load("%ccid1_c", cblk16, crowld, "s0sk")
    cn1_s0 = e.v_mov(f32_u32(-1e30), "cn1s0")
    e.insn(f"low.br ^c_s0_dn({cn1_s0}: reg<amdgpu.vgpr>, {cn1_s0}: reg<amdgpu.vgpr>, {pk1s}: reg<amdgpu.vgpr>, {sf1s}: reg<amdgpu.vgpr>, {rm1s}: reg<amdgpu.vgpr>)")
    e.label("^c_s0_dn(%csc0_0: reg<amdgpu.vgpr>, %csc0_1: reg<amdgpu.vgpr>, %cpk1_c: reg<amdgpu.vgpr>, %csf1_c: reg<amdgpu.vgpr>, %crm1_c: reg<amdgpu.vgpr>)")

    # Prescan NEXT iter's sub0 (ct_p+2) overlapping with sub1 unpack!
    e.insn(f"low.cond_br {chas_2}, ^c_ps2, ^c_ps2z : reg<amdgpu.scc>")
    e.label("^c_ps2")
    csv2_a, ccid2_a = _c_prescan(ct2_s, "p2")
    e.insn(f"low.br ^c_ps2j({csv2_a}: reg<amdgpu.sgpr>, {ccid2_a}: reg<amdgpu.vgpr>)")
    e.label("^c_ps2z")
    e.insn(f"low.br ^c_ps2j({s_0}: reg<amdgpu.sgpr>, {e.v_mov(-1, 'cp2m1')}: reg<amdgpu.vgpr>)")
    e.label("^c_ps2j(%csv_n: reg<amdgpu.sgpr>, %ccid_n: reg<amdgpu.vgpr>)")

    # --- SUB1: unpack %cpk1_c -> s_k + s_v1 -> BAR#3 -> issue DRAM load for NEXT sub0 -> QK1 -> s_s -> BAR#4 -> Red1 ---
    c1_ok = e.tmp("cc1ok"); e.insn(f"{c1_ok} = s_cmp_lg_i32 %csv1_c, {s_0}")
    e.insn(f"low.cond_br {c1_ok}, ^c_s1_go, ^c_s1_sk : reg<amdgpu.scc>")
    e.label("^c_s1_go")
    sc1_0g, sc1_1g, ld2_tup = _c_sub_unpack_qk_red("%cpk1_c", "%csf1_c", "%crm1_c", "%ccid1_c", "%ccid_n", OFF_V1, "s1", True)
    e.insn(f"low.br ^c_s1_dn({sc1_0g}: reg<amdgpu.vgpr>, {sc1_1g}: reg<amdgpu.vgpr>, {ld2_tup[0]}: reg<amdgpu.vgpr>, {ld2_tup[1]}: reg<amdgpu.vgpr>, {ld2_tup[2]}: reg<amdgpu.vgpr>)")
    e.label("^c_s1_sk")
    pk2s, sf2s, rm2s = _c_issue_load("%ccid_n", cblk16, crowld, "s1sk")
    cn1_s1 = e.v_mov(f32_u32(-1e30), "cn1s1")
    e.insn(f"low.br ^c_s1_dn({cn1_s1}: reg<amdgpu.vgpr>, {cn1_s1}: reg<amdgpu.vgpr>, {pk2s}: reg<amdgpu.vgpr>, {sf2s}: reg<amdgpu.vgpr>, {rm2s}: reg<amdgpu.vgpr>)")
    e.label("^c_s1_dn(%csc1_0: reg<amdgpu.vgpr>, %csc1_1: reg<amdgpu.vgpr>, %cpk_n: reg<amdgpu.vgpr>, %csf_n: reg<amdgpu.vgpr>, %crm_n: reg<amdgpu.vgpr>)")

    # --- SINGLE FUSED 32-KEY SOFTMAX (-50% exp/alpha/rescale vs v5!) ---
    e.insn("low.schedule.phase")
    cl16_sm = get_lane16("cl16sm"); clh_sm = get_lhalf("clhsm")
    cc_zp = e.v_mov(0, "cczp"); cc_7f = e.v_mov(0x7FFF, "cc7f"); cc_80 = e.v_mov(P32_ROW_STRIDE, "cc80")
    cl16_2 = e.tmp("cl162"); e.insn(f"{cl16_2} = v_lshlrev_b32_src0_inline {cl16_sm}, 1")
    cs_01 = e.s_mov(0x00010001, "ccs01"); csm_p = e.tmp("ccsmp")
    e.insn(f"{csm_p} = concat({cs_01}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    ck0_ok = e.tmp("ck0oksm"); ck1_ok = e.tmp("ck1oksm")
    e.insn(f"{ck0_ok} = v_cmp_ge_i32 %ccid_c, {cc_zp}")
    e.insn(f"{ck1_ok} = v_cmp_ge_i32 %ccid1_c, {cc_zp}")
    csc0s = ["%csc0_0", "%csc0_1"]; csc1s = ["%csc1_0", "%csc1_1"]
    old_cms = ["%cm_hp0", "%cm_hp1"]; old_cls = ["%cl_hp0", "%cl_hp1"]
    ctm4 = []
    for hp in range(2):
        tm0 = e.tmp(f"ctm0_{hp}"); t1 = e.tmp(f"ct1_{hp}"); t2 = e.tmp(f"ct2_{hp}"); t3 = e.tmp(f"ct3_{hp}"); t4 = e.tmp(f"ct4_{hp}")
        e.insn(f"{tm0} = v_max_f32 {csc0s[hp]}, {csc1s[hp]}")
        e.insn(f"{t1} = v_max_f32_dpp16 {tm0}, {tm0} {{dpp_ctrl = 353}}")
        e.insn(f"{t2} = v_max_f32_dpp16 {t1}, {t1} {{dpp_ctrl = 354}}")
        e.insn(f"{t3} = v_max_f32_dpp16 {t2}, {t2} {{dpp_ctrl = 356}}")
        e.insn(f"{t4} = v_max_f32_dpp16 {t3}, {t3} {{dpp_ctrl = 360}}")
        ctm4.append(t4)
    cnm = []; calp = []; cnl = []; csh_ads = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        nm = e.tmp(f"cnm_{hp}"); md = e.tmp(f"cmd_{hp}"); pd0 = e.tmp(f"cpd0_{hp}"); pd1 = e.tmp(f"cpd1_{hp}")
        e.insn(f"{nm} = v_max_f32 {old_cms[hp]}, {ctm4[hp]}")
        e.insn(f"{md} = v_sub_f32 {old_cms[hp]}, {nm}")
        e.insn(f"{pd0} = v_sub_f32 {csc0s[hp]}, {nm}")
        e.insn(f"{pd1} = v_sub_f32 {csc1s[hp]}, {nm}")
        al = e.tmp(f"cal_{hp}"); pe0 = e.tmp(f"cpe0_{hp}"); pe1 = e.tmp(f"cpe1_{hp}")
        pv0 = e.tmp(f"cpv0_{hp}"); pv1 = e.tmp(f"cpv1_{hp}")
        e.insn(f"{al} = v_exp_f32 {md}")
        e.insn(f"{pe0} = v_exp_f32 {pd0}")
        e.insn(f"{pe1} = v_exp_f32 {pd1}")
        e.insn(f"{pv0} = v_cndmask_b32 {cc_zp}, {pe0}, {ck0_ok}")
        e.insn(f"{pv1} = v_cndmask_b32 {cc_zp}, {pe1}, {ck1_ok}")
        cnm.append(nm); calp.append(al)
        ps01 = e.tmp(f"cps01_{hp}")
        l1 = e.tmp(f"cl1_{hp}"); l2 = e.tmp(f"cl2_{hp}"); l3 = e.tmp(f"cl3_{hp}"); l4 = e.tmp(f"cl4_{hp}"); nl = e.tmp(f"cnl_{hp}")
        e.insn(f"{ps01} = v_add_f32 {pv0}, {pv1}")
        e.insn(f"{l1} = v_add_f32_dpp16 {ps01}, {ps01} {{dpp_ctrl = 353}}")
        e.insn(f"{l2} = v_add_f32_dpp16 {l1}, {l1} {{dpp_ctrl = 354}}")
        e.insn(f"{l3} = v_add_f32_dpp16 {l2}, {l2} {{dpp_ctrl = 356}}")
        e.insn(f"{l4} = v_add_f32_dpp16 {l3}, {l3} {{dpp_ctrl = 360}}")
        e.insn(f"{nl} = v_fma_f32 {old_cls[hp]}, {al}, {l4}")
        cnl.append(nl)
        shv = e.tmp(f"cshv_{hp}"); sho = e.tmp(f"csho_{hp}"); shad = e.tmp(f"cshad_{hp}")
        e.insn(f"{shv} = v_or_b32 {e.v_mov_copy(bs, f'cshbs_{hp}')}, {clh_sm}")
        e.insn(f"{sho} = v_lshlrev_b32_src0_inline {shv}, 2")
        e.insn(f"{shad} = v_add_u32 %lds_base, {sho}")
        csh_ads.append(shad)
        p0rn = e.f32_to_bf16_rne_u32(pv0, cc_7f); p1rn = e.f32_to_bf16_rne_u32(pv1, cc_7f)
        p0bf = e.tmp(f"cp0bf_{hp}"); p1bf = e.tmp(f"cp1bf_{hp}")
        e.insn(f"{p0bf} = v_lshrrev_b32_src0_inline {p0rn}, 16")
        e.insn(f"{p1bf} = v_lshrrev_b32_src0_inline {p1rn}, 16")
        spr = e.tmp(f"cspr_{hp}"); spo = e.tmp(f"cspo_{hp}"); spad = e.tmp(f"cspad_{hp}")
        e.insn(f"{spr} = v_mul_lo_u32 {shv}, {cc_80}")
        e.insn(f"{spo} = v_add_u32 {spr}, {cl16_2}")
        e.insn(f"{spad} = v_add_u32 %lds_base, {spo}")
        e.insn(f"ds_write_b16 {spad}, {p0bf} {{offset = {OFF_P}}}")
        e.insn(f"ds_write_b16 {spad}, {p1bf} {{offset = {OFF_P + 32}}}")
    cex = e.tmp("ccex"); cexc = e.tmp("ccexc")
    e.insn(f"{cex}, {cexc} = s_and_saveexec_b64 {csm_p}")
    e.insn(f"ds_write_b32 {csh_ads[0]}, {calp[0]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {csh_ads[1]}, {calp[1]} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {cex}")
    # BAR#5: publishes s_p32 & s_alpha
    e.insn("s_barrier")
    e.insn("low.schedule.phase")

    # --- SINGLE RESCALE + BACK-TO-BACK PV0 + PV1 (ZERO dead copy!) ---
    clh_pv = get_lhalf("clhpv"); cmh0_v = e.v_mov_copy(mh0_s, "cmh0va")
    cal_lh = e.tmp("callh"); cal_off = e.tmp("caloff"); cal_ad = e.tmp("calad")
    e.insn(f"{cal_lh} = v_add_u32 {cmh0_v}, {clh_pv}")
    e.insn(f"{cal_off} = v_lshlrev_b32_src0_inline {cal_lh}, 2")
    e.insn(f"{cal_ad} = v_add_u32 %lds_base, {cal_off}")
    cal_vs = [e.tmp(f"calv{i}") for i in range(8)]
    for i in range(8):
        e.insn(f"{cal_vs[i]} = ds_read_b32 {cal_ad} {{offset = {OFF_ALPHA + i * 8}}}")
    cc_1fa = e.v_mov(0x3F800000, "cc1fa")
    cald = e.tmp("cald0"); e.insn(f"{cald} = v_xor_b32 {cal_vs[0]}, {cc_1fa}")
    for i in range(1, 8):
        dx = e.tmp(f"cdx{i}"); do = e.tmp(f"cdo{i}")
        e.insn(f"{dx} = v_xor_b32 {cal_vs[i]}, {cc_1fa}")
        e.insn(f"{do} = v_or_b32 {cald}, {dx}")
        cald = do
    cnrm = e.tmp("cnrm"); cnrl = e.tmp("cnrl"); cnrs = e.tmp("cnrs")
    e.insn(f"{cnrm} = v_cmp_ne_i32 {cald}, {e.v_mov(0, 'cznrs')}")
    e.insn(f"{cnrl} = slice {cnrm}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{cnrs} = s_cmp_lg_i32 {cnrl}, {s_0}")
    e.insn(f"low.cond_br {cnrs}, ^c_dors, ^c_skrs : reg<amdgpu.scc>")
    e.label("^c_dors")
    co_rs = []
    for di in range(8):
        els = []
        for i in range(8):
            oe = e.tmp(f"coe{di}_{i}"); so = e.tmp(f"cos{di}_{i}")
            e.insn(f"{oe} = slice %co_acc{di}[{i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{so} = v_mul_f32 {oe}, {cal_vs[i]}")
            els.append(so)
        oc = e.tmp(f"cocr{di}")
        e.insn(f"{oc} = concat({', '.join(els)}) : ({', '.join(['reg<amdgpu.vgpr>']*8)}) -> reg<amdgpu.vgpr x8>")
        co_rs.append(oc)
    e.insn(f"low.br ^c_pvgo({', '.join(f'{co_rs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")
    e.label("^c_skrs")
    e.insn(f"low.br ^c_pvgo({', '.join(f'%co_acc{i}: reg<amdgpu.vgpr x8>' for i in range(8))})")
    e.label("^c_pvgo(" + ", ".join(f"%co_r{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    cl16_pv = get_lane16("cl16pv"); cc_80pv = e.v_mov(P32_ROW_STRIDE, "cc80pv")
    cpm_r = e.tmp("cpmr"); cpm_o = e.tmp("cpmo"); cpm_ad = e.tmp("cpmad")
    e.insn(f"{cpm_r} = v_add_u32 {cmh0_v}, {cl16_pv}")
    e.insn(f"{cpm_o} = v_mul_lo_u32 {cpm_r}, {cc_80pv}")
    e.insn(f"{cpm_ad} = v_add_u32 %lds_base, {cpm_o}")
    cvss = e.tmp("cvss"); cvsz = e.tmp("cvsz"); cl16_64 = e.tmp("cl1664")
    e.insn(f"{cvss} = v_lshrrev_b32_src0_inline {cl16_pv}, 1")
    e.insn(f"{cvsz} = v_and_b32_src0_inline {cvss}, 3")
    e.insn(f"{cl16_64} = v_lshlrev_b32_src0_inline {cl16_pv}, 6")
    cdgbo = e.tmp("cdgbo"); cvb0 = e.tmp("cvb0"); cvbb = e.tmp("cvbb")
    e.insn(f"{cdgbo} = s_mul_i32 {d_grp_s}, {s_4160}")
    e.insn(f"{cvb0} = v_add_u32 %lds_base, {e.v_mov_copy(cdgbo, 'cdgbov')}")
    e.insn(f"{cvbb} = v_add_u32 {cvb0}, {cl16_64}")
    cva = []
    for k in range(4):
        cx = cvsz if k == 0 else e.tmp(f"cvcx{k}")
        if k > 0: e.insn(f"{cx} = v_xor_b32_src0_inline {cvsz}, {k}")
        cb = e.tmp(f"cvcb{k}"); va = e.tmp(f"cvca{k}")
        e.insn(f"{cb} = v_lshlrev_b32_src0_inline {cx}, 4")
        e.insn(f"{va} = v_add_u32 {cvbb}, {cb}")
        cva.append(va)

    def _c_pv_pass(o_in, sv_s, p_off, v_base_off, tag):
        sv_ok = e.tmp(f"cpvok_{tag}")
        e.insn(f"{sv_ok} = s_cmp_lg_i32 {sv_s}, {s_0}")
        e.insn(f"low.cond_br {sv_ok}, ^cpv_do_{tag}, ^cpv_sk_{tag} : reg<amdgpu.scc>")
        e.label(f"^cpv_do_{tag}")
        e.insn("low.schedule.phase")
        pf0 = e.tmp(f"cpf0_{tag}"); pf1 = e.tmp(f"cpf1_{tag}"); pf = e.tmp(f"cpf_{tag}")
        e.insn(f"{pf0} = ds_read_b128 {cpm_ad} {{offset = {p_off}}}")
        e.insn(f"{pf1} = ds_read_b128 {cpm_ad} {{offset = {p_off + 16}}}")
        e.insn(f"{pf} = concat({pf0}, {pf1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
        def _iv(d_i):
            bo = v_base_off + (d_i >> 1) * V_BLK_STRIDE
            bs_ = f" {{offset = {bo}}}" if bo else ""
            ci_ = (d_i & 1) << 1
            flp_ = (d_i >> 1) & 1
            vv0 = e.tmp(f"cv0_{tag}_{d_i}"); vv1 = e.tmp(f"cv1_{tag}_{d_i}")
            e.insn(f"{vv0} = ds_read_b128 {cva[ci_ ^ flp_]}{bs_}")
            e.insn(f"{vv1} = ds_read_b128 {cva[(ci_ + 1) ^ flp_]}{bs_}")
            return vv0, vv1
        outs = []
        v_cur = _iv(0)
        for di in range(8):
            if di + 1 < 8: v_nxt = _iv(di + 1)
            vf = e.tmp(f"cvf_{tag}_{di}")
            e.insn(f"{vf} = concat({v_cur[0]}, {v_cur[1]}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            oo = e.tmp(f"coo_{tag}_{di}")
            e.insn(f"{oo} = v_wmma_f32_16x16x16_bf16 {pf}, {vf}, {o_in[di]}")
            outs.append(oo)
            if di + 1 < 8: v_cur = v_nxt
        e.insn(f"low.br ^cpv_dn_{tag}({', '.join(f'{outs[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")
        e.label(f"^cpv_sk_{tag}")
        e.insn(f"low.br ^cpv_dn_{tag}({', '.join(f'{o_in[i]}: reg<amdgpu.vgpr x8>' for i in range(8))})")
        o_res = [f"%copv_{tag}_{i}" for i in range(8)]
        e.label(f"^cpv_dn_{tag}(" + ", ".join(f"{o_res[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
        return o_res

    co_mid = _c_pv_pass([f"%co_r{i}" for i in range(8)], "%csv_c", OFF_P, OFF_V0, "pv0")
    co_aft = _c_pv_pass(co_mid, "%csv1_c", OFF_P + 32, OFF_V1, "pv1")
    # BAR#6: protects s_v_xor[0..1] & s_p32 before next pair!
    e.insn("s_barrier")
    e.insn(f"low.cond_br {chas_2}, ^c_cont, ^c_ep_br : reg<amdgpu.scc>")
    e.label("^c_cont")
    e.insn("low.br ^c_loop("
           f"{ct2_s}: reg<amdgpu.sgpr>, %csv_n: reg<amdgpu.sgpr>, %ccid_n: reg<amdgpu.vgpr>, "
           f"%cpk_n: reg<amdgpu.vgpr>, %csf_n: reg<amdgpu.vgpr>, %crm_n: reg<amdgpu.vgpr>, "
           f"{cnm[0]}: reg<amdgpu.vgpr>, {cnl[0]}: reg<amdgpu.vgpr>, "
           f"{cnm[1]}: reg<amdgpu.vgpr>, {cnl[1]}: reg<amdgpu.vgpr>, "
           + ", ".join(f"{co_aft[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
    e.label("^c_ep_br")
    e.insn(f"low.br ^m_ep_join({cnl[0]}: reg<amdgpu.vgpr>, {cnl[1]}: reg<amdgpu.vgpr>, "
           + ", ".join(f"{co_aft[i]}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    e.label("^c_skip")
    e.insn(f"low.cond_br {chas_2}, ^c_sk_go, ^c_sk_ep : reg<amdgpu.scc>")
    e.label("^c_sk_go")
    csv_sk, ccid_sk = _c_prescan(ct2_s, "sk")
    cpk_sk, csf_sk, crm_sk = _c_issue_load(ccid_sk, cblk16, crowld, "sk")
    e.insn("low.br ^c_loop("
           f"{ct2_s}: reg<amdgpu.sgpr>, {csv_sk}: reg<amdgpu.sgpr>, {ccid_sk}: reg<amdgpu.vgpr>, "
           f"{cpk_sk}: reg<amdgpu.vgpr>, {csf_sk}: reg<amdgpu.vgpr>, {crm_sk}: reg<amdgpu.vgpr>, "
           "%cm_hp0: reg<amdgpu.vgpr>, %cl_hp0: reg<amdgpu.vgpr>, "
           "%cm_hp1: reg<amdgpu.vgpr>, %cl_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%co_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
    e.label("^c_sk_ep")
    e.insn("low.br ^m_ep_join(%cl_hp0: reg<amdgpu.vgpr>, %cl_hp1: reg<amdgpu.vgpr>, "
           + ", ".join(f"%co_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")

    e.label("^m_ep_join(%el_hp0: reg<amdgpu.vgpr>, %el_hp1: reg<amdgpu.vgpr>, "
            + ", ".join(f"%eo_acc{i}: reg<amdgpu.vgpr x8>" for i in range(8)) + ")")
    # =========================================================================
    # EPILOGUE: Publish inv_l from register l_hp0/1 -> s_alpha[64] @ OFF_ALPHA (37888),
    #   then 2 passes x 32 heads in ep_u16[32][528] @ [0, 33792) (disjoint from s_alpha!)
    # =========================================================================
    lh_ep = get_lhalf("mlhep")
    s_00010001_e = e.s_mov(0x00010001, "msme01")
    ep_pair = e.tmp("meppair")
    e.insn(f"{ep_pair} = concat({s_00010001_e}, {s_0}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
    c_2f_e = e.v_mov(f32_u32(2.0), "mc2fe"); c_sn_e = e.v_mov(0x80000000, "mcsne")
    r0_0 = e.tmp("mr00"); nl_0 = e.tmp("mnl0"); nr_0 = e.tmp("mnr0"); inv0 = e.tmp("minv0")
    r0_1 = e.tmp("mr01"); nl_1 = e.tmp("mnl1"); nr_1 = e.tmp("mnr1"); inv1 = e.tmp("minv1")
    e.insn(f"{r0_0} = v_rcp_f32 %el_hp0")
    e.insn(f"{nl_0} = v_xor_b32 %el_hp0, {c_sn_e}")
    e.insn(f"{nr_0} = v_fma_f32 {nl_0}, {r0_0}, {c_2f_e}")
    e.insn(f"{inv0} = v_mul_f32 {r0_0}, {nr_0}")
    e.insn(f"{r0_1} = v_rcp_f32 %el_hp1")
    e.insn(f"{nl_1} = v_xor_b32 %el_hp1, {c_sn_e}")
    e.insn(f"{nr_1} = v_fma_f32 {nl_1}, {r0_1}, {c_2f_e}")
    e.insn(f"{inv1} = v_mul_f32 {r0_1}, {nr_1}")
    ep_sh_ads = []
    for hp, bs in ((0, sh0_base_s), (1, sh1_base_s)):
        sh_v = e.tmp(f"mshep_{hp}"); sh_o = e.tmp(f"mshepo_{hp}"); sh_ad = e.tmp(f"mshepa_{hp}")
        e.insn(f"{sh_v} = v_or_b32 {e.v_mov_copy(bs, f'mshepbs_{hp}')}, {lh_ep}")
        e.insn(f"{sh_o} = v_lshlrev_b32_src0_inline {sh_v}, 2")
        e.insn(f"{sh_ad} = v_add_u32 %lds_base, {sh_o}")
        ep_sh_ads.append(sh_ad)
    ex_ep = e.tmp("mexep"); ex_epc = e.tmp("mexepc")
    e.insn(f"{ex_ep}, {ex_epc} = s_and_saveexec_b64 {ep_pair}")
    e.insn(f"ds_write_b32 {ep_sh_ads[0]}, {inv0} {{offset = {OFF_ALPHA}}}")
    e.insn(f"ds_write_b32 {ep_sh_ads[1]}, {inv1} {{offset = {OFF_ALPHA}}}")
    e.insn(f"s_mov_b64_exec {ex_ep}")
    e.insn("s_barrier")

    l16_ep = get_lane16("ml16ep")
    c_1056 = e.v_mov(EP_ROW_STRIDE, "mc1056")
    c_7fff_ep = e.v_mov(0x7FFF, "mc7fep")
    mh0_ve = e.v_mov_copy(mh0_s, "mmh0ve")
    ep_hl0 = e.tmp("mephl0"); ep_ao = e.tmp("mepao"); ep_aa = e.tmp("mepaa")
    e.insn(f"{ep_hl0} = v_add_u32 {mh0_ve}, {lh_ep}")
    e.insn(f"{ep_ao} = v_lshlrev_b32_src0_inline {ep_hl0}, 2")
    e.insn(f"{ep_aa} = v_add_u32 %lds_base, {ep_ao}")

    mg_lo1 = e.tmp("mmglo1"); mg_16r = e.tmp("mmg16r")
    e.insn(f"{mg_lo1} = s_and_b32 {m_grp_s}, {s_1}")
    e.insn(f"{mg_16r} = s_mul_i32 {mg_lo1}, {e.s_mov(16 * EP_ROW_STRIDE, 'ms16ep')}")
    ep_dw_v = e.v_mov_copy(dw_s, "mepdwv")
    ep_c0 = e.tmp("mepc0"); ep_c1 = e.tmp("mepc1"); ep_c2 = e.tmp("mepc2")
    ep_c3 = e.tmp("mepc3"); h_in16_rb = e.tmp("mh16r"); h_in16_b = e.tmp("mh16b")
    e.insn(f"{ep_c0} = v_lshlrev_b32_src0_inline {l16_ep}, 1")
    e.insn(f"{ep_c1} = v_add_u32 {ep_c0}, {ep_dw_v}")
    e.insn(f"{ep_c2} = v_add_u32 {ep_c1}, {e.v_mov_copy(mg_16r, 'mmg16rv')}")
    e.insn(f"{ep_c3} = v_add_u32 %lds_base, {ep_c2}")
    e.insn(f"{h_in16_rb} = v_mul_lo_u32 {lh_ep}, {c_1056}")
    e.insn(f"{h_in16_b} = v_add_u32 {ep_c3}, {h_in16_rb}")

    ob_lo = e.tmp("moblo"); ob_hi = e.tmp("mobhi")
    e.insn(f"{ob_lo} = s_mul_i32 %by, %out_stride")
    e.insn(f"{ob_hi} = s_mul_hi_u32 %by, %out_stride")
    ob_bl, ob_bh = e.s_mul_u64_u32(ob_lo, ob_hi, s_2, "mobb")
    out_tok_ptr = e.ptr_add_s_u64("%out_bf16", ob_bl, ob_bh)

    mg_hi1 = e.tmp("mmghi1")
    e.insn(f"{mg_hi1} = s_lshr_b32 {m_grp_s}, {s_1}")

    for hp in range(2):
        if hp > 0:
            e.insn("s_barrier")
        is_hp = e.tmp(f"mishp{hp}")
        e.insn(f"{is_hp} = s_cmp_eq_i32 {mg_hi1}, {s_0 if hp == 0 else s_1}")
        e.insn(f"low.cond_br {is_hp}, ^mep_wr_{hp}, ^mep_rd_{hp} : reg<amdgpu.scc>")
        e.label(f"^mep_wr_{hp}")
        for e_i in range(8):
            inv_e = e.tmp(f"minve{hp}_{e_i}")
            e.insn(f"{inv_e} = ds_read_b32 {ep_aa} {{offset = {OFF_ALPHA + e_i * 8}}}")
            for di in range(8):
                oe = e.tmp(f"mfoe{hp}_{e_i}_{di}"); sc_e = e.tmp(f"mfsc{hp}_{e_i}_{di}")
                e.insn(f"{oe} = slice %eo_acc{di}[{e_i}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                e.insn(f"{sc_e} = v_mul_f32 {oe}, {inv_e}")
                rn_e = e.f32_to_bf16_rne_u32(sc_e, c_7fff_ep)
                bf_e = e.tmp(f"mfbf{hp}_{e_i}_{di}")
                e.insn(f"{bf_e} = v_lshrrev_b32_src0_inline {rn_e}, 16")
                off_w = e_i * 2 * EP_ROW_STRIDE + di * 32
                off_ws = f" {{offset = {off_w}}}" if off_w else ""
                e.insn(f"ds_write_b16 {h_in16_b}, {bf_e}{off_ws}")
        e.insn(f"low.br ^mep_rd_{hp}")
        e.label(f"^mep_rd_{hp}")
        e.insn("s_barrier")

        h_out_b_s = h0_s if hp == 0 else e.tmp(f"mhobs{hp}")
        if hp == 1:
            e.insn(f"{h_out_b_s} = s_add_u32 {h0_s}, {e.s_mov(32, 'ms32ep')}")
        h_out_off_s = e.tmp(f"mhoos{hp}")
        e.insn(f"{h_out_off_s} = s_lshl_b32 {h_out_b_s}, {s_10}")
        dst_ptr = e.ptr_add_s_u64(out_tok_ptr, h_out_off_s)
        for k in range(4):
            idx = "%tid" if k == 0 else e.tmp(f"msidx{hp}_{k}")
            if k > 0:
                e.insn(f"{idx} = v_add_u32 %tid, {e.v_mov(k * 512, f'mc512_{hp}_{k}')}")
            hl = e.tmp(f"mshl{hp}_{k}"); c8 = e.tmp(f"msc8{hp}_{k}")
            e.insn(f"{hl} = v_lshrrev_b32_src0_inline {idx}, 6")
            e.insn(f"{c8} = v_and_b32_src0_inline {idx}, 63")
            lrb = e.tmp(f"mslrb{hp}_{k}"); c8b = e.tmp(f"msc8b{hp}_{k}")
            lrd_o = e.tmp(f"mslro{hp}_{k}"); lrd_a = e.tmp(f"mslra{hp}_{k}")
            e.insn(f"{lrb} = v_mul_lo_u32 {hl}, {c_1056}")
            e.insn(f"{c8b} = v_lshlrev_b32_src0_inline {c8}, 4")
            e.insn(f"{lrd_o} = v_add_u32 {lrb}, {c8b}")
            e.insn(f"{lrd_a} = v_add_u32 %lds_base, {lrd_o}")
            gv = e.tmp(f"msgv{hp}_{k}")
            e.insn(f"{gv} = ds_read_b128 {lrd_a}")
            go_o = e.tmp(f"msgoo{hp}_{k}")
            e.insn(f"{go_o} = v_lshlrev_b32_src0_inline {idx}, 4")
            e.insn(f"global_store_b128_saddr {go_o}, {gv}, {dst_ptr} {{slc = 1, dlc = 1}}")

    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w512 = index.constant 512 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w512, %one, %one) : index")
    e.emit("} launch(%out_bf16: buffer, %q_bf16: buffer, %win_kv: buffer, %comp_kv: buffer, %comp_idxs: buffer, %attn_sink: buffer, %cos_tab: buffer, %sin_tab: buffer, %win_size: i32, %win_is_ring: i32, %win_base_pos: i32, %n_comp_sel: i32, %H: i32, %D: i32, %rope_dim: i32, %start_pos: i32, %scale_bits: i32, %out_stride: i32, %q_stride: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_bf16, %q_bf16, %win_kv, %comp_kv, %comp_idxs, %attn_sink, %cos_tab, %sin_tab, %win_size, %win_is_ring, %win_base_pos, %n_comp_sel, %H, %D, %rope_dim, %start_pos, %scale_bits, %out_stride, %q_stride)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def emit_sparse_attn_decode_loom(e: Emitter):
    """Pure-Loom Zero-LDS Zero-Barrier 4H/wave Shared-KV Decode Attention with Split-K.
    Eliminates 64x redundant NVFP4 KV loads in k_sparse_attn (1H/wave -> 4H/wave, 16H/WG L0/GL1 shared).
    Grid: (H/16, T, SK), Block: (128, 1, 1) = 4 Wave32s, 0 B LDS, 0 barriers, 0 v_div_ops!
    part_buf layout (when SK > 1): [T, SK, H, 520] f32 (2080 B/entry: 512 f32 o + m @ 2048 + l @ 2052).
    """
    name = "dsv41_sparse_attn_decode_loom"
    wname = f"w_{name}"
    e.emit("")
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %bz: reg<amdgpu.sgpr>,")
    e.emit("    %out_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_idxs: reg<amdgpu.sgpr x2>,")
    e.emit("    %attn_sink: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_buf: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %win_is_ring: reg<amdgpu.sgpr>,")
    e.emit("    %win_base_pos: reg<amdgpu.sgpr>,")
    e.emit("    %n_comp_sel: reg<amdgpu.sgpr>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %scale_bits: reg<amdgpu.sgpr>,")
    e.emit("    %sk_shift: reg<amdgpu.sgpr>,")
    e.emit("    %q_stride: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>) asm {")

    s_0 = e.s_mov(0, "ds0"); s_1 = e.s_mov(1, "ds1"); s_2 = e.s_mov(2, "ds2")
    s_4 = e.s_mov(4, "ds4"); s_10 = e.s_mov(10, "ds10"); s_288 = e.s_mov(288, "ds288")
    s_2080 = e.s_mov(2080, "ds2080")

    w_v = e.tmp("dwv"); w_s = e.tmp("dws"); lane = e.tmp("dln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")

    # Wave owns 4 Q heads: h_base = bx*16 + w_s*4
    bx16 = e.tmp("dbx16"); w4 = e.tmp("dw4"); h_base = e.tmp("dhb")
    e.insn(f"{bx16} = s_lshl_b32 %bx, {s_4}")
    e.insn(f"{w4} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{h_base} = s_add_u32 {bx16}, {w4}")

    # Q pointer for (tok=by, head=h_base): byte off = (by * q_stride + h_base * 512) * 2
    q_to = e.tmp("dqto"); q_ho = e.tmp("dqho"); q_el = e.tmp("dqel")
    q_lo = e.tmp("dqlo"); q_hi = e.tmp("dqhi")
    e.insn(f"{q_to} = s_mul_i32 %by, %q_stride")
    e.insn(f"{q_ho} = s_lshl_b32 {h_base}, {e.s_mov(9, 'ds9')}")
    e.insn(f"{q_el} = s_add_u32 {q_to}, {q_ho}")
    e.insn(f"{q_lo} = s_lshl_b32 {q_el}, {s_1}")
    e.insn(f"{q_hi} = s_lshr_b32 {q_el}, {e.s_mov(31, 'ds31')}")
    q_w_ptr = e.ptr_add_s_u64("%q_bf16", q_lo, q_hi)

    # Load Q[4 heads][8 u32 = 16 BF16 dims/lane]: 8x global_load_b128 (s_clause!)
    ln32 = e.tmp("dln32")
    e.insn(f"{ln32} = v_lshlrev_b32_src0_inline {lane}, 5")
    q_vecs = []
    for hi in range(4):
        qa = e.tmp(f"dqa{hi}"); qb = e.tmp(f"dqb{hi}")
        off_a = hi * 1024
        off_b = hi * 1024 + 16
        oa_s = f" {{offset = {off_a}}}" if off_a else ""
        e.insn(f"{qa} = global_load_b128_saddr {ln32}, {q_w_ptr}{oa_s}")
        e.insn(f"{qb} = global_load_b128_saddr {ln32}, {q_w_ptr} {{offset = {off_b}}}")
        q_vecs.append((qa, qb))
    q_regs = []
    for hi in range(4):
        qa, qb = q_vecs[hi]
        hr = []
        for j in range(4):
            r = e.tmp(f"dq_{hi}_{j}")
            e.insn(f"{r} = slice {qa}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            hr.append(r)
        for j in range(4):
            r = e.tmp(f"dq_{hi}_{j+4}")
            e.insn(f"{r} = slice {qb}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            hr.append(r)
        q_regs.append(hr)

    # Precompute scale * LOG2E (f32 in VGPR)
    c_l2e = e.v_mov(f32_u32(1.4426950408889634), "dl2e")
    sc_v = e.v_mov_copy("%scale_bits", "dscv")
    sc_l2e = e.tmp("dscl2e")
    e.insn(f"{sc_l2e} = v_mul_f32 {sc_v}, {c_l2e}")

    # Precompute bpermute addr for lane ^ 16
    c16 = e.v_mov(16, "dc16")
    pl16 = e.tmp("dpl16"); pa16 = e.tmp("dpa16")
    e.insn(f"{pl16} = v_xor_b32 {lane}, {c16}")
    e.insn(f"{pa16} = v_lshlrev_b32_src0_inline {pl16}, 2")

    # Compute window range [w_begin, w_begin + w_total) matching dsv41_sparse_attn_prefill_loom!
    pos_s = e.tmp("dpos"); pos1_s = e.tmp("dpos1"); ws_m1_s = e.tmp("dwsm1")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")
    e.insn(f"{pos1_s} = s_add_u32 {pos_s}, {s_1}")
    e.insn(f"{ws_m1_s} = s_sub_u32 %win_size, {s_1}")
    wb_ring0 = e.tmp("dwbr0"); wb_ring = e.tmp("dwbr")
    e.insn(f"{wb_ring0} = s_sub_u32 {pos1_s}, %win_size")
    e.insn(f"{wb_ring} = s_max_i32 {wb_ring0}, {s_0}")
    wb_lin0 = e.tmp("dwbl0"); wb_lin = e.tmp("dwbl")
    e.insn(f"{wb_lin0} = s_max_i32 %win_base_pos, {s_0}")
    e.insn(f"{wb_lin} = s_max_i32 {wb_ring}, {wb_lin0}")
    is_ring = e.tmp("disr")
    e.insn(f"{is_ring} = s_cmp_lg_i32 %win_is_ring, {s_0}")
    w_begin_s = e.tmp("dwbeg"); w_tot0 = e.tmp("dwtot0"); w_total_s = e.tmp("dwtot")
    e.insn(f"{w_begin_s} = s_cselect_b32 {wb_ring}, {wb_lin}, {is_ring}")
    e.insn(f"{w_tot0} = s_sub_u32 {pos1_s}, {w_begin_s}")
    e.insn(f"{w_total_s} = s_max_i32 {w_tot0}, {s_0}")

    # Split-K bounds (SK = 1 << sk_shift; ZERO v_div!)
    sk_s = e.tmp("dsks"); sk_m1 = e.tmp("dskm1")
    e.insn(f"{sk_s} = s_lshl_b32 {s_1}, %sk_shift")
    e.insn(f"{sk_m1} = s_sub_u32 {sk_s}, {s_1}")

    w_ch0 = e.tmp("dwch0"); w_ch = e.tmp("dwch"); w_s0 = e.tmp("dws0"); w_s_s = e.tmp("dwss"); w_e0 = e.tmp("dwe0"); w_e_s = e.tmp("dwes")
    e.insn(f"{w_ch0} = s_add_u32 {w_total_s}, {sk_m1}")
    e.insn(f"{w_ch} = s_lshr_b32 {w_ch0}, %sk_shift")
    e.insn(f"{w_s0} = s_mul_i32 %bz, {w_ch}")
    e.insn(f"{w_s_s} = s_min_u32 {w_s0}, {w_total_s}")
    e.insn(f"{w_e0} = s_add_u32 {w_s_s}, {w_ch}")
    e.insn(f"{w_e_s} = s_min_u32 {w_e0}, {w_total_s}")

    c_ch0 = e.tmp("dcch0"); c_ch = e.tmp("dcch"); c_s0 = e.tmp("dcs0"); c_s_s = e.tmp("dcss"); c_e0 = e.tmp("dce0"); c_e_s = e.tmp("dces")
    e.insn(f"{c_ch0} = s_add_u32 %n_comp_sel, {sk_m1}")
    e.insn(f"{c_ch} = s_lshr_b32 {c_ch0}, %sk_shift")
    e.insn(f"{c_s0} = s_mul_i32 %bz, {c_ch}")
    e.insn(f"{c_s_s} = s_min_u32 {c_s0}, %n_comp_sel")
    e.insn(f"{c_e0} = s_add_u32 {c_s_s}, {c_ch}")
    e.insn(f"{c_e_s} = s_min_u32 {c_e0}, %n_comp_sel")

    # comp_idxs pointer for token by: comp_idxs + by * n_comp_sel * 4
    ci_tok = e.tmp("dcitok"); ci_b = e.tmp("dcib")
    e.insn(f"{ci_tok} = s_mul_i32 %by, %n_comp_sel")
    e.insn(f"{ci_b} = s_lshl_b32 {ci_tok}, {s_2}")
    cids_tok_ptr = e.ptr_add_s_u64("%comp_idxs", ci_b)

    # Constants
    c_ninf = e.v_mov(f32_u32(-1e30), "dninf")
    c_zero = e.v_mov(0, "dzv")
    c_hi_msk = e.v_mov(0xFFFF0000, "dhimsk")

    # Helper: update (m[4], l[4], o[4][16]) with 8 packed BF16x2 KV words in kv_w[0..7]
    def emit_kv_update(kv_w, m_in, l_in, o_in, tag):
        # 1. 4-head dot product via back-to-back v_dot2_f32_bf16 -> VOPD v_dual_dot2acc_f32_bf16!
        d = [e.v_mov(0, f"{tag}d0_{hi}") for hi in range(4)]
        for j in range(8):
            dn0 = e.tmp(f"{tag}d0_{j}"); dn1 = e.tmp(f"{tag}d1_{j}")
            dn2 = e.tmp(f"{tag}d2_{j}"); dn3 = e.tmp(f"{tag}d3_{j}")
            e.insn(f"{dn0} = v_dot2_f32_bf16 {q_regs[0][j]}, {kv_w[j]}, {d[0]}")
            e.insn(f"{dn1} = v_dot2_f32_bf16 {q_regs[1][j]}, {kv_w[j]}, {d[1]}")
            e.insn(f"{dn2} = v_dot2_f32_bf16 {q_regs[2][j]}, {kv_w[j]}, {d[2]}")
            e.insn(f"{dn3} = v_dot2_f32_bf16 {q_regs[3][j]}, {kv_w[j]}, {d[3]}")
            d = [dn0, dn1, dn2, dn3]
        # 2. Wave32 5-op DPP + bpermute reduction (interleaved across 4 heads!)
        for ctrl in (353, 354, 356, 360):
            nxt_d = []
            for hi in range(4):
                o = e.tmp(f"{tag}do{ctrl}_{hi}"); n = e.tmp(f"{tag}dn{ctrl}_{hi}")
                e.insn(f"{o} = v_mov_b32_dpp16 {d[hi]} {{dpp_ctrl = {ctrl}}}")
                e.insn(f"{n} = v_add_f32 {d[hi]}, {o}")
                nxt_d.append(n)
            d = nxt_d
        sc_f = []
        for hi in range(4):
            bp = e.tmp(f"{tag}bp_{hi}"); sm = e.tmp(f"{tag}sm_{hi}"); sc = e.tmp(f"{tag}sc_{hi}")
            e.insn(f"{bp} = ds_bpermute_b32 {pa16}, {d[hi]}")
            e.insn(f"{sm} = v_add_f32 {d[hi]}, {bp}")
            e.insn(f"{sc} = v_mul_f32 {sm}, {sc_l2e}")
            sc_f.append(sc)
        # 3. Online softmax (m, l, alpha, p) in log2 domain
        m_out = []; l_out = []; al_v = []; p_v = []
        for hi in range(4):
            mn = e.tmp(f"{tag}mn_{hi}"); dm = e.tmp(f"{tag}dm_{hi}"); ds = e.tmp(f"{tag}ds_{hi}")
            al = e.tmp(f"{tag}al_{hi}"); pv = e.tmp(f"{tag}pv_{hi}"); ln = e.tmp(f"{tag}ln_{hi}")
            e.insn(f"{mn} = v_max_f32 {m_in[hi]}, {sc_f[hi]}")
            e.insn(f"{dm} = v_sub_f32 {m_in[hi]}, {mn}")
            e.insn(f"{ds} = v_sub_f32 {sc_f[hi]}, {mn}")
            e.insn(f"{al} = v_exp_f32 {dm}")
            e.insn(f"{pv} = v_exp_f32 {ds}")
            e.insn(f"{ln} = v_fma_f32 {l_in[hi]}, {al}, {pv}")
            m_out.append(mn); l_out.append(ln); al_v.append(al); p_v.append(pv)
        # 4. Unpack kv_w[0..7] -> 16 FP32 values ONCE, shared across all 4 heads!
        kf = []
        for j in range(8):
            k0 = e.tmp(f"{tag}kf_{2*j}"); k1 = e.tmp(f"{tag}kf_{2*j+1}")
            e.insn(f"{k0} = v_lshlrev_b32_src0_inline {kv_w[j]}, 16")
            e.insn(f"{k1} = v_and_b32 {kv_w[j]}, {c_hi_msk}")
            kf.append(k0); kf.append(k1)
        # 5. Update o[4][16] (16 dims x 4 heads)
        o_out = []
        for hi in range(4):
            ho = []
            for di in range(16):
                os0 = e.tmp(f"{tag}os_{hi}_{di}"); on = e.tmp(f"{tag}on_{hi}_{di}")
                e.insn(f"{os0} = v_mul_f32 {o_in[hi][di]}, {al_v[hi]}")
                e.insn(f"{on} = v_fma_f32 {p_v[hi]}, {kf[di]}, {os0}")
                ho.append(on)
            o_out.append(ho)
        return m_out, l_out, o_out

    def pack_state_args(m_l, l_l, o_l):
        res = []
        for hi in range(4): res.append(f"{m_l[hi]}: reg<amdgpu.vgpr>")
        for hi in range(4): res.append(f"{l_l[hi]}: reg<amdgpu.vgpr>")
        for hi in range(4):
            for di in range(16): res.append(f"{o_l[hi][di]}: reg<amdgpu.vgpr>")
        return res

    def make_state_names(pfx):
        ms = [f"%{pfx}_m{hi}" for hi in range(4)]
        ls = [f"%{pfx}_l{hi}" for hi in range(4)]
        os = [[f"%{pfx}_o{hi}_{di}" for di in range(16)] for hi in range(4)]
        return ms, ls, os

    m0 = [c_ninf] * 4
    l0 = [c_zero] * 4
    o0 = [[c_zero] * 16 for _ in range(4)]

    # =========================================================================
    # Loop 1: Window BF16 keys w in [w_s_s, w_e_s)
    # =========================================================================
    e.insn(f"low.br ^dw_lp({w_s_s}: reg<amdgpu.sgpr>, {', '.join(pack_state_args(m0, l0, o0))})")
    wm, wl, wo = make_state_names("dw")
    e.label(f"^dw_lp(%wi: reg<amdgpu.sgpr>, {', '.join(pack_state_args(wm, wl, wo))})")
    w_go = e.tmp("dwgo")
    e.insn(f"{w_go} = s_cmp_lt_u32 %wi, {w_e_s}")
    e.insn(f"low.cond_br {w_go}, ^dw_bd, ^dw_dn : reg<amdgpu.scc>")

    e.label("^dw_bd")
    wp = e.tmp("dwp"); wsl_r = e.tmp("dwslr"); wsl_l = e.tmp("dwsll"); wsl = e.tmp("dwsl"); wbo = e.tmp("dwbo")
    e.insn(f"{wp} = s_add_u32 {w_begin_s}, %wi")
    e.insn(f"{wsl_r} = s_and_b32 {wp}, {ws_m1_s}")
    e.insn(f"{wsl_l} = s_sub_u32 {wp}, %win_base_pos")
    e.insn(f"{wsl} = s_cselect_b32 {wsl_r}, {wsl_l}, {is_ring}")
    e.insn(f"{wbo} = s_lshl_b32 {wsl}, {s_10}")
    w_ptr = e.ptr_add_s_u64("%win_kv", wbo)
    wkv0 = e.tmp("dwkv0"); wkv1 = e.tmp("dwkv1")
    e.insn(f"{wkv0} = global_load_b128_saddr {ln32}, {w_ptr}")
    e.insn(f"{wkv1} = global_load_b128_saddr {ln32}, {w_ptr} {{offset = 16}}")
    w_words = []
    for j in range(4):
        rw = e.tmp(f"dww{j}")
        e.insn(f"{rw} = slice {wkv0}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        w_words.append(rw)
    for j in range(4):
        rw = e.tmp(f"dww{j+4}")
        e.insn(f"{rw} = slice {wkv1}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        w_words.append(rw)
    wm_n, wl_n, wo_n = emit_kv_update(w_words, wm, wl, wo, "wu")
    wi_n = e.tmp("dwin")
    e.insn(f"{wi_n} = s_add_u32 %wi, {s_1}")
    e.insn(f"low.br ^dw_lp({wi_n}: reg<amdgpu.sgpr>, {', '.join(pack_state_args(wm_n, wl_n, wo_n))})")

    # =========================================================================
    # Loop 2: Compressed NVFP4 keys c in [c_s_s, c_e_s)
    # =========================================================================
    e.label("^dw_dn")
    ln8 = e.tmp("dln8")
    e.insn(f"{ln8} = v_lshlrev_b32_src0_inline {lane}, 3")
    # NVFP4 unpack constants (hoisted once outside loop!)
    c_7f = e.v_mov(0x7F, "dc7f"); c_3c00 = e.v_mov(0x3C000000, "dc3c")
    c_inv512 = e.v_mov(f32_u32(1.0 / 512.0), "dci512"); c_78 = e.v_mov(0x78, "dc78")
    c_7fff = e.v_mov(0x7FFF, "dc7fff"); c_07 = e.v_mov(0x07070707, "dc07")
    c_08 = e.v_mov(0x08080808, "dc08"); c_sel0 = e.v_mov(0x05010400, "dcs0")
    c_sel1 = e.v_mov(0x07030602, "dcs1")

    e.insn(f"low.br ^dc_lp({c_s_s}: reg<amdgpu.sgpr>, {', '.join(pack_state_args(wm, wl, wo))})")
    cm, cl, co = make_state_names("dc")
    e.label(f"^dc_lp(%ci: reg<amdgpu.sgpr>, {', '.join(pack_state_args(cm, cl, co))})")
    c_go = e.tmp("dcgo")
    e.insn(f"{c_go} = s_cmp_lt_u32 %ci, {c_e_s}")
    e.insn(f"low.cond_br {c_go}, ^dc_chk, ^dc_dn : reg<amdgpu.scc>")

    e.label("^dc_chk")
    ci_b4 = e.tmp("dcib4"); ci_bv = e.tmp("dcibv"); cid_v = e.tmp("dcidv"); cid_s = e.tmp("dcids"); cid_ok = e.tmp("dcidok")
    e.insn(f"{ci_b4} = s_lshl_b32 %ci, {s_2}")
    e.insn(f"{ci_bv} = v_mov_b32_copy {ci_b4}")
    e.insn(f"{cid_v} = global_load_b32_saddr {ci_bv}, {cids_tok_ptr}")
    e.insn(f"{cid_s} = v_readfirstlane_b32 {cid_v}")
    e.insn(f"{cid_ok} = s_cmp_ge_i32 {cid_s}, {s_0}")
    e.insn(f"low.cond_br {cid_ok}, ^dc_bd, ^dc_sk : reg<amdgpu.scc>")

    e.label("^dc_sk")
    ci_n_sk = e.tmp("dcinsk")
    e.insn(f"{ci_n_sk} = s_add_u32 %ci, {s_1}")
    e.insn(f"low.br ^dc_lp({ci_n_sk}: reg<amdgpu.sgpr>, {', '.join(pack_state_args(cm, cl, co))})")

    e.label("^dc_bd")
    # 64-bit byte offset = cid_s * 288
    c_lo = e.tmp("dclo"); c_hi = e.tmp("dchi")
    e.insn(f"{c_lo} = s_mul_i32 {cid_s}, {s_288}")
    e.insn(f"{c_hi} = s_mul_hi_u32 {cid_s}, {s_288}")
    ckv_ptr = e.ptr_add_s_u64("%comp_kv", c_lo, c_hi)
    pk64 = e.tmp("dpk64"); pk_lo = e.tmp("dpklo"); pk_hi = e.tmp("dpkhi"); sf8 = e.tmp("dsf8")
    e.insn(f"{pk64} = global_load_b64_saddr {ln8}, {ckv_ptr}")
    e.insn(f"{sf8} = global_load_u8_saddr {lane}, {ckv_ptr} {{offset = 256}}")
    e.insn(f"{pk_lo} = slice {pk64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{pk_hi} = slice {pk64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    h_hi, h_lo, l_hi, l_lo, sgn_m = e.build_nvfp4_e4m3_tables(sf8, c_7f, c_78, c_3c00, c_inv512, c_7fff, "dlu")
    u0 = e.unpack_nvfp4_8_to_bf16x2(pk_lo, h_hi, h_lo, l_hi, l_lo, sgn_m, c_07, c_08, c_sel0, c_sel1, "du0")
    u1 = e.unpack_nvfp4_8_to_bf16x2(pk_hi, h_hi, h_lo, l_hi, l_lo, sgn_m, c_07, c_08, c_sel0, c_sel1, "du1")
    c_words = u0 + u1
    cm_n, cl_n, co_n = emit_kv_update(c_words, cm, cl, co, "cu")
    ci_n = e.tmp("dcin")
    e.insn(f"{ci_n} = s_add_u32 %ci, {s_1}")
    e.insn(f"low.br ^dc_lp({ci_n}: reg<amdgpu.sgpr>, {', '.join(pack_state_args(cm_n, cl_n, co_n))})")

    # =========================================================================
    # Epilogue: SK == 1 (direct normalized BF16 output) vs SK > 1 (part_buf store)
    # =========================================================================
    e.label("^dc_dn")
    is_sk1 = e.tmp("disk1")
    e.insn(f"{is_sk1} = s_cmp_eq_i32 %sk_shift, {s_0}")
    e.insn(f"low.cond_br {is_sk1}, ^dep_sk1, ^dep_skn : reg<amdgpu.scc>")

    # SK == 1: fold attn_sink[h], normalize, pack BF16x2 RNE, store to out_bf16!
    e.label("^dep_sk1")
    o_to = e.tmp("doto"); o_ho = e.tmp("doho"); o_el = e.tmp("doel")
    o_lo = e.tmp("dolo"); o_hi = e.tmp("dohi")
    e.insn(f"{o_to} = s_mul_i32 %by, %out_stride")
    e.insn(f"{o_ho} = s_lshl_b32 {h_base}, {e.s_mov(9, 'ds9o')}")
    e.insn(f"{o_el} = s_add_u32 {o_to}, {o_ho}")
    e.insn(f"{o_lo} = s_lshl_b32 {o_el}, {s_1}")
    e.insn(f"{o_hi} = s_lshr_b32 {o_el}, {e.s_mov(31, 'ds31o')}")
    out_w_ptr = e.ptr_add_s_u64("%out_bf16", o_lo, o_hi)
    sk_hb = e.tmp("dskhb")
    e.insn(f"{sk_hb} = s_lshl_b32 {h_base}, {s_2}")
    sk_ptr = e.ptr_add_s_u64("%attn_sink", sk_hb)
    c_perm_bf = e.v_mov(0x07060302, "dpbf")
    for hi in range(4):
        sk_raw = e.tmp(f"dskr{hi}"); sk_v = e.tmp(f"dskv{hi}")
        off_sk = f" {{offset = {hi * 4}}}" if hi else ""
        e.insn(f"{sk_raw} = global_load_b32_saddr {c_zero}, {sk_ptr}{off_sk}")
        e.insn(f"{sk_v} = v_mul_f32 {sk_raw}, {c_l2e}")
        mf = e.tmp(f"dmf{hi}"); em = e.tmp(f"dem{hi}"); es = e.tmp(f"des{hi}")
        wm_s = e.tmp(f"dwms{hi}"); ws_s = e.tmp(f"dwss{hi}"); lf = e.tmp(f"dlf{hi}")
        invl = e.tmp(f"dinvl{hi}"); scl = e.tmp(f"dscl{hi}")
        e.insn(f"{mf} = v_max_f32 {cm[hi]}, {sk_v}")
        e.insn(f"{em} = v_sub_f32 {cm[hi]}, {mf}")
        e.insn(f"{es} = v_sub_f32 {sk_v}, {mf}")
        e.insn(f"{wm_s} = v_exp_f32 {em}")
        e.insn(f"{ws_s} = v_exp_f32 {es}")
        e.insn(f"{lf} = v_fma_f32 {cl[hi]}, {wm_s}, {ws_s}")
        e.insn(f"{invl} = v_rcp_f32 {lf}")
        e.insn(f"{scl} = v_mul_f32 {wm_s}, {invl}")
        pks = []
        for j in range(8):
            f0 = e.tmp(f"df0_{hi}_{j}"); f1 = e.tmp(f"df1_{hi}_{j}")
            e.insn(f"{f0} = v_mul_f32 {co[hi][2*j]}, {scl}")
            e.insn(f"{f1} = v_mul_f32 {co[hi][2*j+1]}, {scl}")
            b0 = e.f32_to_bf16_rne_u32(f0, c_7fff)
            b1 = e.f32_to_bf16_rne_u32(f1, c_7fff)
            pk = e.tmp(f"dpk_{hi}_{j}")
            e.insn(f"{pk} = v_perm_b32 {b1}, {b0}, {c_perm_bf}")
            pks.append(pk)
        ov0 = e.tmp(f"dov0_{hi}"); ov1 = e.tmp(f"dov1_{hi}")
        e.insn(f"{ov0} = concat({pks[0]}, {pks[1]}, {pks[2]}, {pks[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"{ov1} = concat({pks[4]}, {pks[5]}, {pks[6]}, {pks[7]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        off_o0 = hi * 1024; off_o1 = hi * 1024 + 16
        oo0_s = f" {{offset = {off_o0}}}" if off_o0 else ""
        e.insn(f"global_store_b128_saddr {ln32}, {ov0}, {out_w_ptr}{oo0_s}")
        e.insn(f"global_store_b128_saddr {ln32}, {ov1}, {out_w_ptr} {{offset = {off_o1}}}")
    e.insn("return")

    # SK > 1: store part_o[16 f32] + m + l to part_buf[((by*SK + bz)*H + h_base + hi) * 2080]
    e.label("^dep_skn")
    p_ts = e.tmp("dpts"); p_ts2 = e.tmp("dpts2"); p_idx = e.tmp("dpidx"); p_idx2 = e.tmp("dpidx2")
    p_lo = e.tmp("dplo"); p_hi = e.tmp("dphi")
    e.insn(f"{p_ts} = s_lshl_b32 %by, %sk_shift")
    e.insn(f"{p_ts2} = s_add_u32 {p_ts}, %bz")
    e.insn(f"{p_idx} = s_mul_i32 {p_ts2}, %H")
    e.insn(f"{p_idx2} = s_add_u32 {p_idx}, {h_base}")
    e.insn(f"{p_lo} = s_mul_i32 {p_idx2}, {s_2080}")
    e.insn(f"{p_hi} = s_mul_hi_u32 {p_idx2}, {s_2080}")
    p_w_ptr = e.ptr_add_s_u64("%part_buf", p_lo, p_hi)
    ln64 = e.tmp("dln64")
    e.insn(f"{ln64} = v_lshlrev_b32_src0_inline {lane}, 6")
    for hi in range(4):
        p_h_ptr = p_w_ptr if hi == 0 else e.ptr_add_s_u64(p_w_ptr, e.s_mov(hi * 2080, f"dp2080_{hi}"))
        for q in range(4):
            pv4 = e.tmp(f"dpv4_{hi}_{q}")
            e.insn(f"{pv4} = concat({co[hi][4*q]}, {co[hi][4*q+1]}, {co[hi][4*q+2]}, {co[hi][4*q+3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            qo = f" {{offset = {q * 16}}}" if q else ""
            e.insn(f"global_store_b128_saddr {ln64}, {pv4}, {p_h_ptr}{qo}")
    # Lane 0 stores m and l for all 4 heads (all lanes hold identical m, l -> harmless redundant or branchless lane==0)
    is_l0 = e.tmp("disl0")
    e.insn(f"{is_l0} = v_cmp_eq_i32 {lane}, {c_zero}")
    # All 32 lanes hold identical m[hi], l[hi] -> single non-divergent store at offset 2048/2052 via lane0 offset 0?
    # Even cleaner: lane 0..3 stores m[hi] & l[hi] OR just branch on lane0 (wait: in Loom low, v_exec or lane0 store;
    # since all 32 lanes have IDENTICAL m[hi] & l[hi], writing to the same 4B address with identical data is 100% deterministic,
    # OR write m[hi] to offset 2048 + lane*0? Better: write b64 {m, l} at offset 2048 on all lanes? No, let's use lane-indexed
    # offset (lane & 3) -> lanes 0..3 write hi=0..3? Wait: 4 heads have DIFFERENT m[0..3]! All 32 lanes hold identical m[hi],
    # so writing m[hi] at offset 2048 + hi*2080 from all 32 lanes writes the EXACT SAME 32-bit value (zero race!),
    # or even cleaner: write m[hi] at 2048, l[hi] at 2052 using p_h_ptr!)
    ex_ml = e.tmp("dexml"); exc_ml = e.tmp("dexmlc")
    e.insn(f"{ex_ml}, {exc_ml} = s_and_saveexec_b64 {is_l0}")
    for hi in range(4):
        p_h_ptr = p_w_ptr if hi == 0 else e.ptr_add_s_u64(p_w_ptr, e.s_mov(hi * 2080, f"dp2080m_{hi}"))
        ml2 = e.tmp(f"dml2_{hi}")
        e.insn(f"{ml2} = concat({cm[hi]}, {cl[hi]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"global_store_b64_saddr {c_zero}, {ml2}, {p_h_ptr} {{offset = 2048}}")
    e.insn(f"s_mov_b64_exec {ex_ml}")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index, %gz: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w128 = index.constant 128 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%w128, %one, %one) : index")
    e.emit("} launch(%out_bf16: buffer, %q_bf16: buffer, %win_kv: buffer, %comp_kv: buffer, %comp_idxs: buffer, %attn_sink: buffer, %part_buf: buffer, %win_size: i32, %win_is_ring: i32, %win_base_pos: i32, %n_comp_sel: i32, %H: i32, %start_pos: i32, %scale_bits: i32, %sk_shift: i32, %q_stride: i32, %out_stride: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %bz = kernel.workgroup.id<z> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %bz32 = index.cast %bz : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %bz32, %out_bf16, %q_bf16, %win_kv, %comp_kv, %comp_idxs, %attn_sink, %part_buf, %win_size, %win_is_ring, %win_base_pos, %n_comp_sel, %H, %start_pos, %scale_bits, %sk_shift, %q_stride, %out_stride)")
    e.emit("      : (vector<1xi32>, i32, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")


def emit_sparse_attn_decode_2h_loom(e: Emitter):
    """Pure-Loom Zero-LDS Zero-Barrier 4H/wave Shared-KV Decode Attention with Split-K.
    Eliminates 64x redundant NVFP4 KV loads in k_sparse_attn (1H/wave -> 4H/wave, 16H/WG L0/GL1 shared).
    Grid: (H/16, T, SK), Block: (128, 1, 1) = 4 Wave32s, 0 B LDS, 0 barriers, 0 v_div_ops!
    part_buf layout (when SK > 1): [T, SK, H, 520] f32 (2080 B/entry: 512 f32 o + m @ 2048 + l @ 2052).
    """
    name = "dsv41_sparse_attn_decode_2h_loom"
    wname = f"w_{name}"
    e.emit("")
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %bz: reg<amdgpu.sgpr>,")
    e.emit("    %out_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %q_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_kv: reg<amdgpu.sgpr x2>,")
    e.emit("    %comp_idxs: reg<amdgpu.sgpr x2>,")
    e.emit("    %attn_sink: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_buf: reg<amdgpu.sgpr x2>,")
    e.emit("    %win_size: reg<amdgpu.sgpr>,")
    e.emit("    %win_is_ring: reg<amdgpu.sgpr>,")
    e.emit("    %win_base_pos: reg<amdgpu.sgpr>,")
    e.emit("    %n_comp_sel: reg<amdgpu.sgpr>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %scale_bits: reg<amdgpu.sgpr>,")
    e.emit("    %sk_shift: reg<amdgpu.sgpr>,")
    e.emit("    %q_stride: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>) asm {")

    s_0 = e.s_mov(0, "ds0"); s_1 = e.s_mov(1, "ds1"); s_2 = e.s_mov(2, "ds2")
    s_4 = e.s_mov(4, "ds4"); s_10 = e.s_mov(10, "ds10"); s_288 = e.s_mov(288, "ds288")
    s_2080 = e.s_mov(2080, "ds2080")

    w_v = e.tmp("dwv"); w_s = e.tmp("dws"); lane = e.tmp("dln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")

    # Wave owns 4 Q heads: h_base = bx*16 + w_s*4
    bx8 = e.tmp("dbx8"); w2 = e.tmp("dw2"); h_base = e.tmp("dhb")
    e.insn(f"{bx8} = s_lshl_b32 %bx, {e.s_mov(3, 'ds3_2h')}")
    e.insn(f"{w2} = s_lshl_b32 {w_s}, {s_1}")
    e.insn(f"{h_base} = s_add_u32 {bx8}, {w2}")

    # Q pointer for (tok=by, head=h_base): byte off = (by * q_stride + h_base * 512) * 2
    q_to = e.tmp("dqto"); q_ho = e.tmp("dqho"); q_el = e.tmp("dqel")
    q_lo = e.tmp("dqlo"); q_hi = e.tmp("dqhi")
    e.insn(f"{q_to} = s_mul_i32 %by, %q_stride")
    e.insn(f"{q_ho} = s_lshl_b32 {h_base}, {e.s_mov(9, 'ds9')}")
    e.insn(f"{q_el} = s_add_u32 {q_to}, {q_ho}")
    e.insn(f"{q_lo} = s_lshl_b32 {q_el}, {s_1}")
    e.insn(f"{q_hi} = s_lshr_b32 {q_el}, {e.s_mov(31, 'ds31')}")
    q_w_ptr = e.ptr_add_s_u64("%q_bf16", q_lo, q_hi)

    # Load Q[4 heads][8 u32 = 16 BF16 dims/lane]: 8x global_load_b128 (s_clause!)
    ln32 = e.tmp("dln32")
    e.insn(f"{ln32} = v_lshlrev_b32_src0_inline {lane}, 5")
    q_vecs = []
    for hi in range(2):
        qa = e.tmp(f"dqa{hi}"); qb = e.tmp(f"dqb{hi}")
        off_a = hi * 1024
        off_b = hi * 1024 + 16
        oa_s = f" {{offset = {off_a}}}" if off_a else ""
        e.insn(f"{qa} = global_load_b128_saddr {ln32}, {q_w_ptr}{oa_s}")
        e.insn(f"{qb} = global_load_b128_saddr {ln32}, {q_w_ptr} {{offset = {off_b}}}")
        q_vecs.append((qa, qb))
    q_regs = []
    for hi in range(2):
        qa, qb = q_vecs[hi]
        hr = []
        for j in range(4):
            r = e.tmp(f"dq_{hi}_{j}")
            e.insn(f"{r} = slice {qa}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            hr.append(r)
        for j in range(4):
            r = e.tmp(f"dq_{hi}_{j+4}")
            e.insn(f"{r} = slice {qb}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            hr.append(r)
        q_regs.append(hr)

    # Precompute scale * LOG2E (f32 in VGPR)
    c_l2e = e.v_mov(f32_u32(1.4426950408889634), "dl2e")
    sc_v = e.v_mov_copy("%scale_bits", "dscv")
    sc_l2e = e.tmp("dscl2e")
    e.insn(f"{sc_l2e} = v_mul_f32 {sc_v}, {c_l2e}")

    # Precompute bpermute addr for lane ^ 16
    c16 = e.v_mov(16, "dc16")
    pl16 = e.tmp("dpl16"); pa16 = e.tmp("dpa16")
    e.insn(f"{pl16} = v_xor_b32 {lane}, {c16}")
    e.insn(f"{pa16} = v_lshlrev_b32_src0_inline {pl16}, 2")

    # Compute window range [w_begin, w_begin + w_total) matching dsv41_sparse_attn_prefill_loom!
    pos_s = e.tmp("dpos"); pos1_s = e.tmp("dpos1"); ws_m1_s = e.tmp("dwsm1")
    e.insn(f"{pos_s} = s_add_u32 %start_pos, %by")
    e.insn(f"{pos1_s} = s_add_u32 {pos_s}, {s_1}")
    e.insn(f"{ws_m1_s} = s_sub_u32 %win_size, {s_1}")
    wb_ring0 = e.tmp("dwbr0"); wb_ring = e.tmp("dwbr")
    e.insn(f"{wb_ring0} = s_sub_u32 {pos1_s}, %win_size")
    e.insn(f"{wb_ring} = s_max_i32 {wb_ring0}, {s_0}")
    wb_lin0 = e.tmp("dwbl0"); wb_lin = e.tmp("dwbl")
    e.insn(f"{wb_lin0} = s_max_i32 %win_base_pos, {s_0}")
    e.insn(f"{wb_lin} = s_max_i32 {wb_ring}, {wb_lin0}")
    is_ring = e.tmp("disr")
    e.insn(f"{is_ring} = s_cmp_lg_i32 %win_is_ring, {s_0}")
    w_begin_s = e.tmp("dwbeg"); w_tot0 = e.tmp("dwtot0"); w_total_s = e.tmp("dwtot")
    e.insn(f"{w_begin_s} = s_cselect_b32 {wb_ring}, {wb_lin}, {is_ring}")
    e.insn(f"{w_tot0} = s_sub_u32 {pos1_s}, {w_begin_s}")
    e.insn(f"{w_total_s} = s_max_i32 {w_tot0}, {s_0}")

    # Split-K bounds (SK = 1 << sk_shift; ZERO v_div!)
    sk_s = e.tmp("dsks"); sk_m1 = e.tmp("dskm1")
    e.insn(f"{sk_s} = s_lshl_b32 {s_1}, %sk_shift")
    e.insn(f"{sk_m1} = s_sub_u32 {sk_s}, {s_1}")

    w_ch0 = e.tmp("dwch0"); w_ch = e.tmp("dwch"); w_s0 = e.tmp("dws0"); w_s_s = e.tmp("dwss"); w_e0 = e.tmp("dwe0"); w_e_s = e.tmp("dwes")
    e.insn(f"{w_ch0} = s_add_u32 {w_total_s}, {sk_m1}")
    e.insn(f"{w_ch} = s_lshr_b32 {w_ch0}, %sk_shift")
    e.insn(f"{w_s0} = s_mul_i32 %bz, {w_ch}")
    e.insn(f"{w_s_s} = s_min_u32 {w_s0}, {w_total_s}")
    e.insn(f"{w_e0} = s_add_u32 {w_s_s}, {w_ch}")
    e.insn(f"{w_e_s} = s_min_u32 {w_e0}, {w_total_s}")

    c_ch0 = e.tmp("dcch0"); c_ch = e.tmp("dcch"); c_s0 = e.tmp("dcs0"); c_s_s = e.tmp("dcss"); c_e0 = e.tmp("dce0"); c_e_s = e.tmp("dces")
    e.insn(f"{c_ch0} = s_add_u32 %n_comp_sel, {sk_m1}")
    e.insn(f"{c_ch} = s_lshr_b32 {c_ch0}, %sk_shift")
    e.insn(f"{c_s0} = s_mul_i32 %bz, {c_ch}")
    e.insn(f"{c_s_s} = s_min_u32 {c_s0}, %n_comp_sel")
    e.insn(f"{c_e0} = s_add_u32 {c_s_s}, {c_ch}")
    e.insn(f"{c_e_s} = s_min_u32 {c_e0}, %n_comp_sel")

    # comp_idxs pointer for token by: comp_idxs + by * n_comp_sel * 4
    ci_tok = e.tmp("dcitok"); ci_b = e.tmp("dcib")
    e.insn(f"{ci_tok} = s_mul_i32 %by, %n_comp_sel")
    e.insn(f"{ci_b} = s_lshl_b32 {ci_tok}, {s_2}")
    cids_tok_ptr = e.ptr_add_s_u64("%comp_idxs", ci_b)

    # Constants
    c_ninf = e.v_mov(f32_u32(-1e30), "dninf")
    c_zero = e.v_mov(0, "dzv")
    c_hi_msk = e.v_mov(0xFFFF0000, "dhimsk")

    # Helper: update (m[4], l[4], o[4][16]) with 8 packed BF16x2 KV words in kv_w[0..7]
    def emit_kv_update(kv_w, m_in, l_in, o_in, tag):
        # 1. 4-head dot product via back-to-back v_dot2_f32_bf16 -> VOPD v_dual_dot2acc_f32_bf16!
        d = [e.v_mov(0, f"{tag}d0_{hi}") for hi in range(2)]
        for j in range(8):
            dn0 = e.tmp(f"{tag}d0_{j}"); dn1 = e.tmp(f"{tag}d1_{j}")
            e.insn(f"{dn0} = v_dot2_f32_bf16 {q_regs[0][j]}, {kv_w[j]}, {d[0]}")
            e.insn(f"{dn1} = v_dot2_f32_bf16 {q_regs[1][j]}, {kv_w[j]}, {d[1]}")
            d = [dn0, dn1]
        # 2. Wave32 5-op DPP + bpermute reduction (interleaved across 4 heads!)
        for ctrl in (353, 354, 356, 360):
            nxt_d = []
            for hi in range(2):
                o = e.tmp(f"{tag}do{ctrl}_{hi}"); n = e.tmp(f"{tag}dn{ctrl}_{hi}")
                e.insn(f"{o} = v_mov_b32_dpp16 {d[hi]} {{dpp_ctrl = {ctrl}}}")
                e.insn(f"{n} = v_add_f32 {d[hi]}, {o}")
                nxt_d.append(n)
            d = nxt_d
        sc_f = []
        for hi in range(2):
            bp = e.tmp(f"{tag}bp_{hi}"); sm = e.tmp(f"{tag}sm_{hi}"); sc = e.tmp(f"{tag}sc_{hi}")
            e.insn(f"{bp} = ds_bpermute_b32 {pa16}, {d[hi]}")
            e.insn(f"{sm} = v_add_f32 {d[hi]}, {bp}")
            e.insn(f"{sc} = v_mul_f32 {sm}, {sc_l2e}")
            sc_f.append(sc)
        # 3. Online softmax (m, l, alpha, p) in log2 domain
        m_out = []; l_out = []; al_v = []; p_v = []
        for hi in range(2):
            mn = e.tmp(f"{tag}mn_{hi}"); dm = e.tmp(f"{tag}dm_{hi}"); ds = e.tmp(f"{tag}ds_{hi}")
            al = e.tmp(f"{tag}al_{hi}"); pv = e.tmp(f"{tag}pv_{hi}"); ln = e.tmp(f"{tag}ln_{hi}")
            e.insn(f"{mn} = v_max_f32 {m_in[hi]}, {sc_f[hi]}")
            e.insn(f"{dm} = v_sub_f32 {m_in[hi]}, {mn}")
            e.insn(f"{ds} = v_sub_f32 {sc_f[hi]}, {mn}")
            e.insn(f"{al} = v_exp_f32 {dm}")
            e.insn(f"{pv} = v_exp_f32 {ds}")
            e.insn(f"{ln} = v_fma_f32 {l_in[hi]}, {al}, {pv}")
            m_out.append(mn); l_out.append(ln); al_v.append(al); p_v.append(pv)
        # 4. Unpack kv_w[0..7] -> 16 FP32 values ONCE, shared across all 4 heads!
        kf = []
        for j in range(8):
            k0 = e.tmp(f"{tag}kf_{2*j}"); k1 = e.tmp(f"{tag}kf_{2*j+1}")
            e.insn(f"{k0} = v_lshlrev_b32_src0_inline {kv_w[j]}, 16")
            e.insn(f"{k1} = v_and_b32 {kv_w[j]}, {c_hi_msk}")
            kf.append(k0); kf.append(k1)
        # 5. Update o[4][16] (16 dims x 4 heads)
        o_out = []
        for hi in range(2):
            ho = []
            for di in range(16):
                os0 = e.tmp(f"{tag}os_{hi}_{di}"); on = e.tmp(f"{tag}on_{hi}_{di}")
                e.insn(f"{os0} = v_mul_f32 {o_in[hi][di]}, {al_v[hi]}")
                e.insn(f"{on} = v_fma_f32 {p_v[hi]}, {kf[di]}, {os0}")
                ho.append(on)
            o_out.append(ho)
        return m_out, l_out, o_out

    def pack_state_args(m_l, l_l, o_l):
        res = []
        for hi in range(2): res.append(f"{m_l[hi]}: reg<amdgpu.vgpr>")
        for hi in range(2): res.append(f"{l_l[hi]}: reg<amdgpu.vgpr>")
        for hi in range(2):
            for di in range(16): res.append(f"{o_l[hi][di]}: reg<amdgpu.vgpr>")
        return res

    def make_state_names(pfx):
        ms = [f"%{pfx}_m{hi}" for hi in range(4)]
        ls = [f"%{pfx}_l{hi}" for hi in range(4)]
        os = [[f"%{pfx}_o{hi}_{di}" for di in range(16)] for hi in range(4)]
        return ms, ls, os

    m0 = [c_ninf] * 2
    l0 = [c_zero] * 2
    o0 = [[c_zero] * 16 for _ in range(2)]

    # =========================================================================
    # Loop 1: Window BF16 keys w in [w_s_s, w_e_s)
    # =========================================================================
    e.insn(f"low.br ^dw_lp({w_s_s}: reg<amdgpu.sgpr>, {', '.join(pack_state_args(m0, l0, o0))})")
    wm, wl, wo = make_state_names("dw")
    e.label(f"^dw_lp(%wi: reg<amdgpu.sgpr>, {', '.join(pack_state_args(wm, wl, wo))})")
    w_go = e.tmp("dwgo")
    e.insn(f"{w_go} = s_cmp_lt_u32 %wi, {w_e_s}")
    e.insn(f"low.cond_br {w_go}, ^dw_bd, ^dw_dn : reg<amdgpu.scc>")

    e.label("^dw_bd")
    wp = e.tmp("dwp"); wsl_r = e.tmp("dwslr"); wsl_l = e.tmp("dwsll"); wsl = e.tmp("dwsl"); wbo = e.tmp("dwbo")
    e.insn(f"{wp} = s_add_u32 {w_begin_s}, %wi")
    e.insn(f"{wsl_r} = s_and_b32 {wp}, {ws_m1_s}")
    e.insn(f"{wsl_l} = s_sub_u32 {wp}, %win_base_pos")
    e.insn(f"{wsl} = s_cselect_b32 {wsl_r}, {wsl_l}, {is_ring}")
    e.insn(f"{wbo} = s_lshl_b32 {wsl}, {s_10}")
    w_ptr = e.ptr_add_s_u64("%win_kv", wbo)
    wkv0 = e.tmp("dwkv0"); wkv1 = e.tmp("dwkv1")
    e.insn(f"{wkv0} = global_load_b128_saddr {ln32}, {w_ptr}")
    e.insn(f"{wkv1} = global_load_b128_saddr {ln32}, {w_ptr} {{offset = 16}}")
    w_words = []
    for j in range(4):
        rw = e.tmp(f"dww{j}")
        e.insn(f"{rw} = slice {wkv0}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        w_words.append(rw)
    for j in range(4):
        rw = e.tmp(f"dww{j+4}")
        e.insn(f"{rw} = slice {wkv1}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        w_words.append(rw)
    wm_n, wl_n, wo_n = emit_kv_update(w_words, wm, wl, wo, "wu")
    wi_n = e.tmp("dwin")
    e.insn(f"{wi_n} = s_add_u32 %wi, {s_1}")
    e.insn(f"low.br ^dw_lp({wi_n}: reg<amdgpu.sgpr>, {', '.join(pack_state_args(wm_n, wl_n, wo_n))})")

    # =========================================================================
    # Loop 2: Compressed NVFP4 keys c in [c_s_s, c_e_s)
    # =========================================================================
    e.label("^dw_dn")
    ln8 = e.tmp("dln8")
    e.insn(f"{ln8} = v_lshlrev_b32_src0_inline {lane}, 3")
    # NVFP4 unpack constants (hoisted once outside loop!)
    c_7f = e.v_mov(0x7F, "dc7f"); c_3c00 = e.v_mov(0x3C000000, "dc3c")
    c_inv512 = e.v_mov(f32_u32(1.0 / 512.0), "dci512"); c_78 = e.v_mov(0x78, "dc78")
    c_7fff = e.v_mov(0x7FFF, "dc7fff"); c_07 = e.v_mov(0x07070707, "dc07")
    c_08 = e.v_mov(0x08080808, "dc08"); c_sel0 = e.v_mov(0x05010400, "dcs0")
    c_sel1 = e.v_mov(0x07030602, "dcs1")

    e.insn(f"low.br ^dc_lp({c_s_s}: reg<amdgpu.sgpr>, {', '.join(pack_state_args(wm, wl, wo))})")
    cm, cl, co = make_state_names("dc")
    e.label(f"^dc_lp(%ci: reg<amdgpu.sgpr>, {', '.join(pack_state_args(cm, cl, co))})")
    c_go = e.tmp("dcgo")
    e.insn(f"{c_go} = s_cmp_lt_u32 %ci, {c_e_s}")
    e.insn(f"low.cond_br {c_go}, ^dc_chk, ^dc_dn : reg<amdgpu.scc>")

    e.label("^dc_chk")
    ci_b4 = e.tmp("dcib4"); ci_bv = e.tmp("dcibv"); cid_v = e.tmp("dcidv"); cid_s = e.tmp("dcids"); cid_ok = e.tmp("dcidok")
    e.insn(f"{ci_b4} = s_lshl_b32 %ci, {s_2}")
    e.insn(f"{ci_bv} = v_mov_b32_copy {ci_b4}")
    e.insn(f"{cid_v} = global_load_b32_saddr {ci_bv}, {cids_tok_ptr}")
    e.insn(f"{cid_s} = v_readfirstlane_b32 {cid_v}")
    e.insn(f"{cid_ok} = s_cmp_ge_i32 {cid_s}, {s_0}")
    e.insn(f"low.cond_br {cid_ok}, ^dc_bd, ^dc_sk : reg<amdgpu.scc>")

    e.label("^dc_sk")
    ci_n_sk = e.tmp("dcinsk")
    e.insn(f"{ci_n_sk} = s_add_u32 %ci, {s_1}")
    e.insn(f"low.br ^dc_lp({ci_n_sk}: reg<amdgpu.sgpr>, {', '.join(pack_state_args(cm, cl, co))})")

    e.label("^dc_bd")
    # 64-bit byte offset = cid_s * 288
    c_lo = e.tmp("dclo"); c_hi = e.tmp("dchi")
    e.insn(f"{c_lo} = s_mul_i32 {cid_s}, {s_288}")
    e.insn(f"{c_hi} = s_mul_hi_u32 {cid_s}, {s_288}")
    ckv_ptr = e.ptr_add_s_u64("%comp_kv", c_lo, c_hi)
    pk64 = e.tmp("dpk64"); pk_lo = e.tmp("dpklo"); pk_hi = e.tmp("dpkhi"); sf8 = e.tmp("dsf8")
    e.insn(f"{pk64} = global_load_b64_saddr {ln8}, {ckv_ptr}")
    e.insn(f"{sf8} = global_load_u8_saddr {lane}, {ckv_ptr} {{offset = 256}}")
    e.insn(f"{pk_lo} = slice {pk64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{pk_hi} = slice {pk64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    h_hi, h_lo, l_hi, l_lo, sgn_m = e.build_nvfp4_e4m3_tables(sf8, c_7f, c_78, c_3c00, c_inv512, c_7fff, "dlu")
    u0 = e.unpack_nvfp4_8_to_bf16x2(pk_lo, h_hi, h_lo, l_hi, l_lo, sgn_m, c_07, c_08, c_sel0, c_sel1, "du0")
    u1 = e.unpack_nvfp4_8_to_bf16x2(pk_hi, h_hi, h_lo, l_hi, l_lo, sgn_m, c_07, c_08, c_sel0, c_sel1, "du1")
    c_words = u0 + u1
    cm_n, cl_n, co_n = emit_kv_update(c_words, cm, cl, co, "cu")
    ci_n = e.tmp("dcin")
    e.insn(f"{ci_n} = s_add_u32 %ci, {s_1}")
    e.insn(f"low.br ^dc_lp({ci_n}: reg<amdgpu.sgpr>, {', '.join(pack_state_args(cm_n, cl_n, co_n))})")

    # =========================================================================
    # Epilogue: SK == 1 (direct normalized BF16 output) vs SK > 1 (part_buf store)
    # =========================================================================
    e.label("^dc_dn")
    is_sk1 = e.tmp("disk1")
    e.insn(f"{is_sk1} = s_cmp_eq_i32 %sk_shift, {s_0}")
    e.insn(f"low.cond_br {is_sk1}, ^dep_sk1, ^dep_skn : reg<amdgpu.scc>")

    # SK == 1: fold attn_sink[h], normalize, pack BF16x2 RNE, store to out_bf16!
    e.label("^dep_sk1")
    o_to = e.tmp("doto"); o_ho = e.tmp("doho"); o_el = e.tmp("doel")
    o_lo = e.tmp("dolo"); o_hi = e.tmp("dohi")
    e.insn(f"{o_to} = s_mul_i32 %by, %out_stride")
    e.insn(f"{o_ho} = s_lshl_b32 {h_base}, {e.s_mov(9, 'ds9o')}")
    e.insn(f"{o_el} = s_add_u32 {o_to}, {o_ho}")
    e.insn(f"{o_lo} = s_lshl_b32 {o_el}, {s_1}")
    e.insn(f"{o_hi} = s_lshr_b32 {o_el}, {e.s_mov(31, 'ds31o')}")
    out_w_ptr = e.ptr_add_s_u64("%out_bf16", o_lo, o_hi)
    sk_hb = e.tmp("dskhb")
    e.insn(f"{sk_hb} = s_lshl_b32 {h_base}, {s_2}")
    sk_ptr = e.ptr_add_s_u64("%attn_sink", sk_hb)
    c_perm_bf = e.v_mov(0x07060302, "dpbf")
    for hi in range(2):
        sk_raw = e.tmp(f"dskr{hi}"); sk_v = e.tmp(f"dskv{hi}")
        off_sk = f" {{offset = {hi * 4}}}" if hi else ""
        e.insn(f"{sk_raw} = global_load_b32_saddr {c_zero}, {sk_ptr}{off_sk}")
        e.insn(f"{sk_v} = v_mul_f32 {sk_raw}, {c_l2e}")
        mf = e.tmp(f"dmf{hi}"); em = e.tmp(f"dem{hi}"); es = e.tmp(f"des{hi}")
        wm_s = e.tmp(f"dwms{hi}"); ws_s = e.tmp(f"dwss{hi}"); lf = e.tmp(f"dlf{hi}")
        invl = e.tmp(f"dinvl{hi}"); scl = e.tmp(f"dscl{hi}")
        e.insn(f"{mf} = v_max_f32 {cm[hi]}, {sk_v}")
        e.insn(f"{em} = v_sub_f32 {cm[hi]}, {mf}")
        e.insn(f"{es} = v_sub_f32 {sk_v}, {mf}")
        e.insn(f"{wm_s} = v_exp_f32 {em}")
        e.insn(f"{ws_s} = v_exp_f32 {es}")
        e.insn(f"{lf} = v_fma_f32 {cl[hi]}, {wm_s}, {ws_s}")
        e.insn(f"{invl} = v_rcp_f32 {lf}")
        e.insn(f"{scl} = v_mul_f32 {wm_s}, {invl}")
        pks = []
        for j in range(8):
            f0 = e.tmp(f"df0_{hi}_{j}"); f1 = e.tmp(f"df1_{hi}_{j}")
            e.insn(f"{f0} = v_mul_f32 {co[hi][2*j]}, {scl}")
            e.insn(f"{f1} = v_mul_f32 {co[hi][2*j+1]}, {scl}")
            b0 = e.f32_to_bf16_rne_u32(f0, c_7fff)
            b1 = e.f32_to_bf16_rne_u32(f1, c_7fff)
            pk = e.tmp(f"dpk_{hi}_{j}")
            e.insn(f"{pk} = v_perm_b32 {b1}, {b0}, {c_perm_bf}")
            pks.append(pk)
        ov0 = e.tmp(f"dov0_{hi}"); ov1 = e.tmp(f"dov1_{hi}")
        e.insn(f"{ov0} = concat({pks[0]}, {pks[1]}, {pks[2]}, {pks[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"{ov1} = concat({pks[4]}, {pks[5]}, {pks[6]}, {pks[7]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        off_o0 = hi * 1024; off_o1 = hi * 1024 + 16
        oo0_s = f" {{offset = {off_o0}}}" if off_o0 else ""
        e.insn(f"global_store_b128_saddr {ln32}, {ov0}, {out_w_ptr}{oo0_s}")
        e.insn(f"global_store_b128_saddr {ln32}, {ov1}, {out_w_ptr} {{offset = {off_o1}}}")
    e.insn("return")

    # SK > 1: store part_o[16 f32] + m + l to part_buf[((by*SK + bz)*H + h_base + hi) * 2080]
    e.label("^dep_skn")
    p_ts = e.tmp("dpts"); p_ts2 = e.tmp("dpts2"); p_idx = e.tmp("dpidx"); p_idx2 = e.tmp("dpidx2")
    p_lo = e.tmp("dplo"); p_hi = e.tmp("dphi")
    e.insn(f"{p_ts} = s_lshl_b32 %by, %sk_shift")
    e.insn(f"{p_ts2} = s_add_u32 {p_ts}, %bz")
    e.insn(f"{p_idx} = s_mul_i32 {p_ts2}, %H")
    e.insn(f"{p_idx2} = s_add_u32 {p_idx}, {h_base}")
    e.insn(f"{p_lo} = s_mul_i32 {p_idx2}, {s_2080}")
    e.insn(f"{p_hi} = s_mul_hi_u32 {p_idx2}, {s_2080}")
    p_w_ptr = e.ptr_add_s_u64("%part_buf", p_lo, p_hi)
    ln64 = e.tmp("dln64")
    e.insn(f"{ln64} = v_lshlrev_b32_src0_inline {lane}, 6")
    for hi in range(2):
        p_h_ptr = p_w_ptr if hi == 0 else e.ptr_add_s_u64(p_w_ptr, e.s_mov(hi * 2080, f"dp2080_{hi}"))
        for q in range(4):
            pv4 = e.tmp(f"dpv4_{hi}_{q}")
            e.insn(f"{pv4} = concat({co[hi][4*q]}, {co[hi][4*q+1]}, {co[hi][4*q+2]}, {co[hi][4*q+3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            qo = f" {{offset = {q * 16}}}" if q else ""
            e.insn(f"global_store_b128_saddr {ln64}, {pv4}, {p_h_ptr}{qo}")
    # Lane 0 stores m and l for all 4 heads (all lanes hold identical m, l -> harmless redundant or branchless lane==0)
    is_l0 = e.tmp("disl0")
    e.insn(f"{is_l0} = v_cmp_eq_i32 {lane}, {c_zero}")
    # All 32 lanes hold identical m[hi], l[hi] -> single non-divergent store at offset 2048/2052 via lane0 offset 0?
    # Even cleaner: lane 0..3 stores m[hi] & l[hi] OR just branch on lane0 (wait: in Loom low, v_exec or lane0 store;
    # since all 32 lanes have IDENTICAL m[hi] & l[hi], writing to the same 4B address with identical data is 100% deterministic,
    # OR write m[hi] to offset 2048 + lane*0? Better: write b64 {m, l} at offset 2048 on all lanes? No, let's use lane-indexed
    # offset (lane & 3) -> lanes 0..3 write hi=0..3? Wait: 4 heads have DIFFERENT m[0..3]! All 32 lanes hold identical m[hi],
    # so writing m[hi] at offset 2048 + hi*2080 from all 32 lanes writes the EXACT SAME 32-bit value (zero race!),
    # or even cleaner: write m[hi] at 2048, l[hi] at 2052 using p_h_ptr!)
    ex_ml = e.tmp("dexml"); exc_ml = e.tmp("dexmlc")
    e.insn(f"{ex_ml}, {exc_ml} = s_and_saveexec_b64 {is_l0}")
    for hi in range(2):
        p_h_ptr = p_w_ptr if hi == 0 else e.ptr_add_s_u64(p_w_ptr, e.s_mov(hi * 2080, f"dp2080m_{hi}"))
        ml2 = e.tmp(f"dml2_{hi}")
        e.insn(f"{ml2} = concat({cm[hi]}, {cl[hi]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"global_store_b64_saddr {c_zero}, {ml2}, {p_h_ptr} {{offset = 2048}}")
    e.insn(f"s_mov_b64_exec {ex_ml}")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index, %gz: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w128 = index.constant 128 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%w128, %one, %one) : index")
    e.emit("} launch(%out_bf16: buffer, %q_bf16: buffer, %win_kv: buffer, %comp_kv: buffer, %comp_idxs: buffer, %attn_sink: buffer, %part_buf: buffer, %win_size: i32, %win_is_ring: i32, %win_base_pos: i32, %n_comp_sel: i32, %H: i32, %start_pos: i32, %scale_bits: i32, %sk_shift: i32, %q_stride: i32, %out_stride: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %bz = kernel.workgroup.id<z> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %bz32 = index.cast %bz : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %bz32, %out_bf16, %q_bf16, %win_kv, %comp_kv, %comp_idxs, %attn_sink, %part_buf, %win_size, %win_is_ring, %win_base_pos, %n_comp_sel, %H, %start_pos, %scale_bits, %sk_shift, %q_stride, %out_stride)")
    e.emit("      : (vector<1xi32>, i32, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")



def emit_sparse_attn_splitk_reduce_loom(e: Emitter):
    """Pure-Loom Zero-LDS Zero-Barrier Split-K Combine for dsv41_sparse_attn_decode_loom.
    Grid: (H, T, 1), Block: (32, 1, 1) = 1 Wave32 per (head, tok), lane owns 16 dims!
    """
    name = "dsv41_sparse_attn_splitk_reduce_loom"
    wname = f"w_{name}"
    e.emit("")
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %out_bf16: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_buf: reg<amdgpu.sgpr x2>,")
    e.emit("    %attn_sink: reg<amdgpu.sgpr x2>,")
    e.emit("    %H: reg<amdgpu.sgpr>,")
    e.emit("    %SK: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>) asm {")

    s_0 = e.s_mov(0, "rs0"); s_1 = e.s_mov(1, "rs1"); s_2 = e.s_mov(2, "rs2")
    s_2080 = e.s_mov(2080, "rs2080")
    c_zero = e.v_mov(0, "rzv"); c_l2e = e.v_mov(f32_u32(1.4426950408889634), "rl2e")
    c_7fff = e.v_mov(0x7FFF, "r7fff"); c_perm_bf = e.v_mov(0x07060302, "rpbf")
    lane = e.tmp("rln"); ln64 = e.tmp("rln64"); ln32 = e.tmp("rln32")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")
    e.insn(f"{ln64} = v_lshlrev_b32_src0_inline {lane}, 6")
    e.insn(f"{ln32} = v_lshlrev_b32_src0_inline {lane}, 5")

    # Load attn_sink[bx] * LOG2E
    sk_o = e.tmp("rsko"); sk_ov = e.tmp("rskov"); sk_raw = e.tmp("rskr"); sk_l2e = e.tmp("rskl")
    e.insn(f"{sk_o} = s_lshl_b32 %bx, {s_2}")
    e.insn(f"{sk_ov} = v_mov_b32_copy {sk_o}")
    e.insn(f"{sk_raw} = global_load_b32_saddr {sk_ov}, %attn_sink")
    e.insn(f"{sk_l2e} = v_mul_f32 {sk_raw}, {c_l2e}")

    # Base pointer for (by, s=0, h=bx): ((by * SK) * H + bx) * 2080; stride per split = H * 2080
    b_t0 = e.tmp("rbt0"); b_t1 = e.tmp("rbt1"); b_t2 = e.tmp("rbt2")
    b_lo = e.tmp("rblo"); b_hi = e.tmp("rbhi"); s_step = e.tmp("rstep")
    e.insn(f"{b_t0} = s_mul_i32 %by, %SK")
    e.insn(f"{b_t1} = s_mul_i32 {b_t0}, %H")
    e.insn(f"{b_t2} = s_add_u32 {b_t1}, %bx")
    e.insn(f"{b_lo} = s_mul_i32 {b_t2}, {s_2080}")
    e.insn(f"{b_hi} = s_mul_hi_u32 {b_t2}, {s_2080}")
    e.insn(f"{s_step} = s_mul_i32 %H, {s_2080}")
    p_base = e.ptr_add_s_u64("%part_buf", b_lo, b_hi)

    # Pass 1: find m_glob = max(sk_l2e, max_{l_s > 0} m_s)
    e.insn(f"low.br ^r1_lp({s_0}: reg<amdgpu.sgpr>, {p_base}: reg<amdgpu.sgpr x2>, {sk_l2e}: reg<amdgpu.vgpr>)")
    e.label("^r1_lp(%r1i: reg<amdgpu.sgpr>, %r1p: reg<amdgpu.sgpr x2>, %r1m: reg<amdgpu.vgpr>)")
    r1_go = e.tmp("r1go")
    e.insn(f"{r1_go} = s_cmp_lt_u32 %r1i, %SK")
    e.insn(f"low.cond_br {r1_go}, ^r1_bd, ^r1_dn : reg<amdgpu.scc>")
    e.label("^r1_bd")
    ml1 = e.tmp("rml1"); ms1 = e.tmp("rms1"); ls1 = e.tmp("rls1"); has1 = e.tmp("rhas1")
    mn1_raw = e.tmp("rmn1r"); mn1 = e.tmp("rmn1"); r1in = e.tmp("r1in")
    e.insn(f"{ml1} = global_load_b64_saddr {c_zero}, %r1p {{offset = 2048}}")
    e.insn(f"{ms1} = slice {ml1}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{ls1} = slice {ml1}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{has1} = v_cmp_gt_f32 {ls1}, {c_zero}")
    e.insn(f"{mn1_raw} = v_max_f32 %r1m, {ms1}")
    e.insn(f"{mn1} = v_cndmask_b32 %r1m, {mn1_raw}, {has1}")
    r1pn = e.ptr_add_s_u64("%r1p", s_step)
    e.insn(f"{r1in} = s_add_u32 %r1i, {s_1}")
    e.insn(f"low.br ^r1_lp({r1in}: reg<amdgpu.sgpr>, {r1pn}: reg<amdgpu.sgpr x2>, {mn1}: reg<amdgpu.vgpr>)")

    # Pass 2: accumulate l_tot and o_glob[0..15]
    e.label("^r1_dn")
    ds_sk = e.tmp("rdssk"); l_init = e.tmp("rlinit")
    e.insn(f"{ds_sk} = v_sub_f32 {sk_l2e}, %r1m")
    e.insn(f"{l_init} = v_exp_f32 {ds_sk}")
    o_z = [c_zero] * 16
    p2_init = [f"{s_0}: reg<amdgpu.sgpr>", f"{p_base}: reg<amdgpu.sgpr x2>", f"{l_init}: reg<amdgpu.vgpr>"] + [f"{v}: reg<amdgpu.vgpr>" for v in o_z]
    e.insn(f"low.br ^r2_lp({', '.join(p2_init)})")
    ro = [f"%r2o{di}" for di in range(16)]
    p2_args = ["%r2i: reg<amdgpu.sgpr>", "%r2p: reg<amdgpu.sgpr x2>", "%r2l: reg<amdgpu.vgpr>"] + [f"{v}: reg<amdgpu.vgpr>" for v in ro]
    e.label(f"^r2_lp({', '.join(p2_args)})")
    r2_go = e.tmp("r2go")
    e.insn(f"{r2_go} = s_cmp_lt_u32 %r2i, %SK")
    e.insn(f"low.cond_br {r2_go}, ^r2_bd, ^r2_dn : reg<amdgpu.scc>")
    e.label("^r2_bd")
    ml2 = e.tmp("rml2"); ms2 = e.tmp("rms2"); ls2 = e.tmp("rls2"); has2 = e.tmp("rhas2")
    dm2 = e.tmp("rdm2"); ws2_raw = e.tmp("rws2r"); ws2 = e.tmp("rws2"); l2n = e.tmp("rl2n")
    e.insn(f"{ml2} = global_load_b64_saddr {c_zero}, %r2p {{offset = 2048}}")
    e.insn(f"{ms2} = slice {ml2}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{ls2} = slice {ml2}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{has2} = v_cmp_gt_f32 {ls2}, {c_zero}")
    e.insn(f"{dm2} = v_sub_f32 {ms2}, %r1m")
    e.insn(f"{ws2_raw} = v_exp_f32 {dm2}")
    e.insn(f"{ws2} = v_cndmask_b32 {c_zero}, {ws2_raw}, {has2}")
    e.insn(f"{l2n} = v_fma_f32 {ls2}, {ws2}, %r2l")
    pvs = []
    for q in range(4):
        pv = e.tmp(f"rpv{q}")
        qo = f" {{offset = {q * 16}}}" if q else ""
        e.insn(f"{pv} = global_load_b128_saddr {ln64}, %r2p{qo}")
        pvs.append(pv)
    ro_n = []
    for q in range(4):
        for j in range(4):
            di = 4 * q + j
            el = e.tmp(f"rel{di}"); on = e.tmp(f"ron{di}")
            e.insn(f"{el} = slice {pvs[q]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            e.insn(f"{on} = v_fma_f32 {el}, {ws2}, {ro[di]}")
            ro_n.append(on)
    r2pn = e.ptr_add_s_u64("%r2p", s_step)
    r2in = e.tmp("r2in")
    e.insn(f"{r2in} = s_add_u32 %r2i, {s_1}")
    p2_nxt = [f"{r2in}: reg<amdgpu.sgpr>", f"{r2pn}: reg<amdgpu.sgpr x2>", f"{l2n}: reg<amdgpu.vgpr>"] + [f"{v}: reg<amdgpu.vgpr>" for v in ro_n]
    e.insn(f"low.br ^r2_lp({', '.join(p2_nxt)})")

    e.label("^r2_dn")
    invl = e.tmp("rinvl")
    e.insn(f"{invl} = v_rcp_f32 %r2l")
    pks = []
    for j in range(8):
        f0 = e.tmp(f"rf0_{j}"); f1 = e.tmp(f"rf1_{j}")
        e.insn(f"{f0} = v_mul_f32 {ro[2*j]}, {invl}")
        e.insn(f"{f1} = v_mul_f32 {ro[2*j+1]}, {invl}")
        b0 = e.f32_to_bf16_rne_u32(f0, c_7fff)
        b1 = e.f32_to_bf16_rne_u32(f1, c_7fff)
        pk = e.tmp(f"rpk_{j}")
        e.insn(f"{pk} = v_perm_b32 {b1}, {b0}, {c_perm_bf}")
        pks.append(pk)
    ov0 = e.tmp("rov0"); ov1 = e.tmp("rov1")
    e.insn(f"{ov0} = concat({pks[0]}, {pks[1]}, {pks[2]}, {pks[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    e.insn(f"{ov1} = concat({pks[4]}, {pks[5]}, {pks[6]}, {pks[7]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
    o_to = e.tmp("roto"); o_ho = e.tmp("roho"); o_el = e.tmp("roel"); o_lo = e.tmp("rolo"); o_hi = e.tmp("rohi")
    e.insn(f"{o_to} = s_mul_i32 %by, %out_stride")
    e.insn(f"{o_ho} = s_lshl_b32 %bx, {e.s_mov(9, 'rs9o')}")
    e.insn(f"{o_el} = s_add_u32 {o_to}, {o_ho}")
    e.insn(f"{o_lo} = s_lshl_b32 {o_el}, {s_1}")
    e.insn(f"{o_hi} = s_lshr_b32 {o_el}, {e.s_mov(31, 'rs31o')}")
    out_ptr = e.ptr_add_s_u64("%out_bf16", o_lo, o_hi)
    e.insn(f"global_store_b128_saddr {ln32}, {ov0}, {out_ptr}")
    e.insn(f"global_store_b128_saddr {ln32}, {ov1}, {out_ptr} {{offset = 16}}")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w32 = index.constant 32 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w32, %one, %one) : index")
    e.emit("} launch(%out_bf16: buffer, %part_buf: buffer, %attn_sink: buffer, %H: i32, %SK: i32, %out_stride: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %out_bf16, %part_buf, %attn_sink, %H, %SK, %out_stride)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")



def emit_mhc_post_rmsnorm_t1_loom(e: Emitter, sub_is_f32: bool):
    """Pure-Loom T=1 mHC Post (hot 40 KiB out_h, cached nt=0!) + partial sum-of-squares ss_part[40].
    Grid: (40, 1, 1), Block: (128, 1, 1) = 4 waves (1 wave/stream!), 0 B LDS, 0 barriers!
    Each WG owns 128 cols (col0 = bx*128): lane l loads/stores 4 contiguous BF16s (b64).
    """
    sfx = "f32" if sub_is_f32 else "bf16"
    name = f"dsv41_mhc_post_t1_loom_{sfx}"
    wname = f"w_{name}"
    e.emit("")
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %out_h: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_ss: reg<amdgpu.sgpr x2>,")
    e.emit("    %sub: reg<amdgpu.sgpr x2>,")
    e.emit("    %res: reg<amdgpu.sgpr x2>,")
    e.emit("    %cur_post: reg<amdgpu.sgpr x2>,")
    e.emit("    %cur_comb: reg<amdgpu.sgpr x2>,")
    e.emit("    %D: reg<amdgpu.sgpr>) asm {")

    s_0 = e.s_mov(0, "p0s0"); s_1 = e.s_mov(1, "p0s1"); s_2 = e.s_mov(2, "p0s2")
    s_3 = e.s_mov(3, "p0s3"); s_7 = e.s_mov(7, "p0s7")
    w_v = e.tmp("p0wv"); w_s = e.tmp("p0ws"); lane = e.tmp("p0ln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")

    # col0 = bx * 128; lane owns 4 contiguous elems (8 B in BF16, 16 B in F32)
    col0_s = e.tmp("p0c0"); col0_b2 = e.tmp("p0c0b2"); d_b2 = e.tmp("p0db2")
    e.insn(f"{col0_s} = s_lshl_b32 %bx, {s_7}")
    e.insn(f"{col0_b2} = s_lshl_b32 {col0_s}, {s_1}")
    e.insn(f"{d_b2} = s_lshl_b32 %D, {s_1}")
    ln_b8 = e.tmp("p0ln8"); ln_b16 = e.tmp("p0ln16")
    e.insn(f"{ln_b8} = v_lshlrev_b32_src0_inline {lane}, 3")
    e.insn(f"{ln_b16} = v_lshlrev_b32_src0_inline {lane}, 4")

    c_zero = e.v_mov(0, "p0zv"); c_7fff = e.v_mov(0x7FFF, "p07fff")
    c_hi16 = e.v_mov(0xFFFF0000, "p0hi16"); c_pbf = e.v_mov(0x07060302, "p0pbf")

    # Wave w_s computes output stream k = w_s! Load post[w_s] and comb[0..3, w_s].
    ws_b4 = e.tmp("p0wsb4"); ws_b4v = e.tmp("p0wsb4v"); pk_s = e.tmp("p0pks")
    e.insn(f"{ws_b4} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{ws_b4v} = v_mov_b32_copy {ws_b4}")
    e.insn(f"{pk_s} = global_load_b32_saddr {ws_b4v}, %cur_post")
    cb = []
    for j in range(4):
        cv = e.tmp(f"p0cb{j}")
        of = f" {{offset = {j * 16}}}" if j else ""
        e.insn(f"{cv} = global_load_b32_saddr {ws_b4v}, %cur_comb{of}")
        cb.append(cv)

    # Load sub[col0 + lane*4 .. +3]
    sub_f = []
    if sub_is_f32:
        c0_b4 = e.tmp("p0c0b4"); e.insn(f"{c0_b4} = s_lshl_b32 {col0_s}, {s_2}")
        sp = e.ptr_add_s_u64("%sub", c0_b4)
        sv4 = e.tmp("p0sv4"); e.insn(f"{sv4} = global_load_b128_saddr {ln_b16}, {sp}")
        for q in range(4):
            sq = e.tmp(f"p0sf{q}"); e.insn(f"{sq} = slice {sv4}[{q}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            sub_f.append(sq)
    else:
        sp = e.ptr_add_s_u64("%sub", col0_b2)
        sv2 = e.tmp("p0sv2"); e.insn(f"{sv2} = global_load_b64_saddr {ln_b8}, {sp}")
        s0 = e.tmp("p0sw0"); s1 = e.tmp("p0sw1")
        e.insn(f"{s0} = slice {sv2}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{s1} = slice {sv2}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        for sw in (s0, s1):
            a = e.tmp("p0sfa"); b = e.tmp("p0sfb")
            e.insn(f"{a} = v_lshlrev_b32_src0_inline {sw}, 16")
            e.insn(f"{b} = v_and_b32 {sw}, {c_hi16}")
            sub_f.extend([a, b])

    # Load res[0..3][col0 + lane*4 .. +3] (4x b64!)
    rp = e.ptr_add_s_u64("%res", col0_b2)
    res_f = []
    for j in range(4):
        if j > 0:
            rp = e.ptr_add_s_u64(rp, d_b2)
        rv2 = e.tmp(f"p0rv{j}")
        e.insn(f"{rv2} = global_load_b64_saddr {ln_b8}, {rp}")
        w0 = e.tmp(f"p0rw0_{j}"); w1 = e.tmp(f"p0rw1_{j}")
        e.insn(f"{w0} = slice {rv2}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        e.insn(f"{w1} = slice {rv2}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        rj = []
        for rw in (w0, w1):
            a = e.tmp(f"p0rfa_{j}"); b = e.tmp(f"p0rfb_{j}")
            e.insn(f"{a} = v_lshlrev_b32_src0_inline {rw}, 16")
            e.insn(f"{b} = v_and_b32 {rw}, {c_hi16}")
            rj.extend([a, b])
        res_f.append(rj)

    # Compute 4 output elems for stream w_s, pack BF16x4, store cached (nt=0!) to out_h!
    h_rne = []
    ss_acc = c_zero
    for q in range(4):
        hq = e.tmp(f"p0hq0_{q}")
        e.insn(f"{hq} = v_mul_f32 {pk_s}, {sub_f[q]}")
        for j in range(4):
            hn = e.tmp(f"p0hq_{q}_{j}")
            e.insn(f"{hn} = v_fma_f32 {cb[j]}, {res_f[j][q]}, {hq}")
            hq = hn
        hr = e.f32_to_bf16_rne_u32(hq, c_7fff)
        h_bf = e.tmp(f"p0hbf_{q}"); ssn = e.tmp(f"p0ssn_{q}")
        e.insn(f"{h_bf} = v_and_b32 {hr}, {c_hi16}")
        e.insn(f"{ssn} = v_fma_f32 {h_bf}, {h_bf}, {ss_acc}")
        ss_acc = ssn
        h_rne.append(hr)

    op0 = e.tmp("p0op0"); op1 = e.tmp("p0op1"); op64 = e.tmp("p0op64")
    e.insn(f"{op0} = v_perm_b32 {h_rne[1]}, {h_rne[0]}, {c_pbf}")
    e.insn(f"{op1} = v_perm_b32 {h_rne[3]}, {h_rne[2]}, {c_pbf}")
    e.insn(f"{op64} = concat({op0}, {op1}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
    ws_row_s = e.tmp("p0wsr"); out_b0 = e.tmp("p0ob0")
    e.insn(f"{ws_row_s} = s_mul_i32 {w_s}, {d_b2}")
    e.insn(f"{out_b0} = s_add_u32 {ws_row_s}, {col0_b2}")
    out_p = e.ptr_add_s_u64("%out_h", out_b0)
    e.emit("  // The four waves of this workgroup read every channel of %res and each")
    e.emit("  // overwrites one, in place. All reads must finish before any write.")
    e.insn("s_barrier")
    e.insn(f"global_store_b64_saddr {ln_b8}, {op64}, {out_p}")

    # Wave32 reduction of ss_acc -> part_ss[w_s * 40 + bx] (160 floats, 0 LDS, 0 barriers!)
    pl16 = e.tmp("p0pl16"); pa16 = e.tmp("p0pa16")
    e.insn(f"{pl16} = v_xor_b32 {lane}, {e.v_mov(16, 'p0c16')}")
    e.insn(f"{pa16} = v_lshlrev_b32_src0_inline {pl16}, 2")
    cur = ss_acc
    for ctrl in (353, 354, 356, 360):
        o = e.tmp(f"p0o{ctrl}"); n = e.tmp(f"p0n{ctrl}")
        e.insn(f"{o} = v_mov_b32_dpp16 {cur} {{dpp_ctrl = {ctrl}}}")
        e.insn(f"{n} = v_add_f32 {cur}, {o}")
        cur = n
    bp = e.tmp("p0bp"); tot = e.tmp("p0tot")
    e.insn(f"{bp} = ds_bpermute_b32 {pa16}, {cur}")
    e.insn(f"{tot} = v_add_f32 {cur}, {bp}")
    # Only lane 0 writes part_ss[bx*4 + w_s] via exec mask (0 branch, s_and_saveexec_b64!)
    is_l0 = e.tmp("p0il0"); ex0 = e.tmp("p0ex0"); exc0 = e.tmp("p0exc0")
    e.insn(f"{is_l0} = v_cmp_eq_i32 {lane}, {c_zero}")
    e.insn(f"{ex0}, {exc0} = s_and_saveexec_b64 {is_l0}")
    pss_i0 = e.tmp("p0pi0"); pss_i = e.tmp("p0pi"); pss_b = e.tmp("p0pb"); pss_v = e.tmp("p0pv")
    e.insn(f"{pss_i0} = s_lshl_b32 %bx, {s_2}")
    e.insn(f"{pss_i} = s_add_u32 {pss_i0}, {w_s}")
    e.insn(f"{pss_b} = s_lshl_b32 {pss_i}, {s_2}")
    e.insn(f"{pss_v} = v_mov_b32_copy {pss_b}")
    e.insn(f"global_store_b32_saddr {pss_v}, {tot}, %part_ss")
    e.insn(f"s_mov_b64_exec {ex0}")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index\n  %w128 = index.constant 128 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w128, %one, %one) : index")
    e.emit("} launch(%out_h: buffer, %part_ss: buffer, %sub: buffer, %res: buffer, %cur_post: buffer, %cur_comb: buffer, %D: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %out_h, %part_ss, %sub, %res, %cur_post, %cur_comb, %D)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, buffer, buffer, i32)")
    e.emit("  kernel.return\n}")


def emit_hc_fn_120_loom(e: Emitter):
    """Pure-Loom 8/8-Channel-Balanced hc_fn [24, 20480] BF16 Projection!
    Grid: (5, 24, 1) = 120 WGs (3.0 WGs/CU), Block: (128, 1, 1) = 4 waves (1 wave/stream!).
    D = 5120 BF16 = 5 x 1024 BF16 (2048 B = exact 8 x 256 B LPDDR5X channels INSIDE EVERY WAVE!).
    Each lane issues 4x contiguous global_load_b128 {slc=1, dlc=1} (s_clause 3!).
    Outputs part_mix[24 * 5] = 120 floats (480 B total â€” 32x smaller than 160-split!).
    """
    name = "dsv41_hc_fn_120_loom"
    wname = f"w_{name}"
    e.emit("")
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %by: reg<amdgpu.sgpr>,")
    e.emit("    %part_mix: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_h: reg<amdgpu.sgpr x2>,")
    e.emit("    %hc_fn: reg<amdgpu.sgpr x2>,")
    e.emit("    %D: reg<amdgpu.sgpr>) asm {")
    e.insn("%lds = storage {byte_alignment = 16, byte_length = 16} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    s_0 = e.s_mov(0, "h1s0"); s_1 = e.s_mov(1, "h1s1"); s_2 = e.s_mov(2, "h1s2")
    s_3 = e.s_mov(3, "h1s3"); s_5 = e.s_mov(5, "h1s5"); s_11 = e.s_mov(11, "h1s11")
    w_v = e.tmp("h1wv"); w_s = e.tmp("h1ws"); lane = e.tmp("h1ln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")

    # Wave w_s owns stream s=w_s, row r=by, col_chunk bx (2048 B = 4 x 512 B contiguous!)
    d_b2 = e.tmp("h1db2"); fn_rs = e.tmp("h1rs"); row_o = e.tmp("h1ro"); st_o = e.tmp("h1so"); bx_o = e.tmp("h1bo")
    e.insn(f"{d_b2} = s_lshl_b32 %D, {s_1}")
    e.insn(f"{fn_rs} = s_lshl_b32 %D, {s_3}")
    e.insn(f"{row_o} = s_mul_i32 %by, {fn_rs}")
    e.insn(f"{st_o} = s_mul_i32 {w_s}, {d_b2}")
    e.insn(f"{bx_o} = s_lshl_b32 %bx, {s_11}")
    fn_b0 = e.tmp("h1fb0"); fn_b1 = e.tmp("h1fb1"); h_b0 = e.tmp("h1hb0")
    e.insn(f"{fn_b0} = s_add_u32 {row_o}, {st_o}")
    e.insn(f"{fn_b1} = s_add_u32 {fn_b0}, {bx_o}")
    e.insn(f"{h_b0} = s_add_u32 {st_o}, {bx_o}")
    fn_p = e.ptr_add_s_u64("%hc_fn", fn_b1)
    h_p = e.ptr_add_s_u64("%out_h", h_b0)
    ln16 = e.tmp("h1ln16")
    e.insn(f"{ln16} = v_lshlrev_b32_src0_inline {lane}, 4")

    # Issue ALL 4x b128 hc_fn {slc=1, dlc=1} + 4x b128 out_h (cached!) -> s_clause 3!
    ws = []
    for k in range(4):
        of = f" {{offset = {k * 512}, slc = 1, dlc = 1}}" if k else " {slc = 1, dlc = 1}"
        wv = e.tmp(f"h1w{k}"); e.insn(f"{wv} = global_load_b128_saddr {ln16}, {fn_p}{of}")
        ws.append(wv)
    hs = []
    for k in range(4):
        of = f" {{offset = {k * 512}}}" if k else ""
        hv = e.tmp(f"h1h{k}"); e.insn(f"{hv} = global_load_b128_saddr {ln16}, {h_p}{of}")
        hs.append(hv)

    acc = e.v_mov(0, "h1acc")
    for k in range(4):
        for j in range(4):
            h_j = e.tmp(f"h1hj_{k}_{j}"); w_j = e.tmp(f"h1wj_{k}_{j}"); an = e.tmp(f"h1an_{k}_{j}")
            e.insn(f"{h_j} = slice {hs[k]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            e.insn(f"{w_j} = slice {ws[k]}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            e.insn(f"{an} = v_dot2_f32_bf16 {h_j}, {w_j}, {acc}")
            acc = an

    pl16 = e.tmp("h1pl16"); pa16 = e.tmp("h1pa16")
    e.insn(f"{pl16} = v_xor_b32 {lane}, {e.v_mov(16, 'h1c16')}")
    e.insn(f"{pa16} = v_lshlrev_b32_src0_inline {pl16}, 2")
    cur = acc
    for ctrl in (353, 354, 356, 360):
        o = e.tmp(f"h1o{ctrl}"); n = e.tmp(f"h1n{ctrl}")
        e.insn(f"{o} = v_mov_b32_dpp16 {cur} {{dpp_ctrl = {ctrl}}}")
        e.insn(f"{n} = v_add_f32 {cur}, {o}")
        cur = n
    bp = e.tmp("h1bp"); tot = e.tmp("h1tot")
    e.insn(f"{bp} = ds_bpermute_b32 {pa16}, {cur}")
    e.insn(f"{tot} = v_add_f32 {cur}, {bp}")
    ws_l4 = e.tmp("h1wl4"); ws_l4v = e.tmp("h1wl4v"); l_ad = e.tmp("h1lad")
    e.insn(f"{ws_l4} = s_lshl_b32 {w_s}, {s_2}")
    e.insn(f"{ws_l4v} = v_mov_b32_copy {ws_l4}")
    e.insn(f"{l_ad} = v_add_u32 %lds_base, {ws_l4v}")
    e.insn(f"ds_write_b32 {l_ad}, {tot}")
    e.insn("s_barrier")
    is_w0 = e.tmp("h1iw0")
    e.insn(f"{is_w0} = s_cmp_eq_i32 {w_s}, {s_0}")
    e.insn(f"low.cond_br {is_w0}, ^h1_st, ^h1_dn : reg<amdgpu.scc>")
    e.label("^h1_st")
    s0 = e.tmp("h1ls0"); s1 = e.tmp("h1ls1"); s2 = e.tmp("h1ls2"); s3 = e.tmp("h1ls3")
    e.insn(f"{s0} = ds_read_b32 %lds_base")
    e.insn(f"{s1} = ds_read_b32 %lds_base {{offset = 4}}")
    e.insn(f"{s2} = ds_read_b32 %lds_base {{offset = 8}}")
    e.insn(f"{s3} = ds_read_b32 %lds_base {{offset = 12}}")
    a01 = e.tmp("h1a01"); a23 = e.tmp("h1a23"); at = e.tmp("h1at")
    e.insn(f"{a01} = v_add_f32 {s0}, {s1}")
    e.insn(f"{a23} = v_add_f32 {s2}, {s3}")
    e.insn(f"{at} = v_add_f32 {a01}, {a23}")
    # Only lane 0 of wave 0 writes part_mix[by * 5 + bx] (120 floats = 480 B total!)
    is_l0 = e.tmp("h1il0"); ex1 = e.tmp("h1ex1"); exc1 = e.tmp("h1exc1")
    e.insn(f"{is_l0} = v_cmp_eq_i32 {lane}, {e.v_mov(0, 'h1zv')}")
    e.insn(f"{ex1}, {exc1} = s_and_saveexec_b64 {is_l0}")
    p_i0 = e.tmp("h1pi0"); p_i = e.tmp("h1pi"); p_b = e.tmp("h1pb"); p_v = e.tmp("h1pv")
    e.insn(f"{p_i0} = s_mul_i32 %by, {s_5}")
    e.insn(f"{p_i} = s_add_u32 {p_i0}, %bx")
    e.insn(f"{p_b} = s_lshl_b32 {p_i}, {s_2}")
    e.insn(f"{p_v} = v_mov_b32_copy {p_b}")
    e.insn(f"global_store_b32_saddr {p_v}, {at}, %part_mix")
    e.insn(f"s_mov_b64_exec {ex1}")
    e.insn("low.br ^h1_dn")
    e.label("^h1_dn")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index\n  %w128 = index.constant 128 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w128, %one, %one) : index")
    e.emit("} launch(%part_mix: buffer, %out_h: buffer, %hc_fn: buffer, %D: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index\n  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32\n  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %bx32, %by32, %part_mix, %out_h, %hc_fn, %D)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, i32)")
    e.emit("  kernel.return\n}")



def emit_mhc_sinkhorn_finish_5_loom(e: Emitter):
    """Pure-Loom Zero-LDS Zero-Barrier T=1 Sinkhorn-20 Finish for mhc_post_t1 + hc_fn_120.
    - Grid: (1, 1, 1), Block: (32, 1, 1) (1 Wave32, 0 B LDS, 0 barriers!).
    - Lanes 0..23 reduce part_mix[lane * 5 + 0..4] (5 floats/row = 120 floats total).
    - All 32 lanes reduce part_ss[0..159] via 1x b128 + 1x b32 + DPP/bpermute!
    - 1-step Newton-Raphson on v_rcp_f32 eliminates 1-ULP drift across 20 Sinkhorn iters.
    - Masked exec stores on lane < 4 (pre/post) and lane < 16 (comb).
    """
    name = "dsv41_mhc_sinkhorn_finish_5_loom"
    wname = f"w_{name}"
    e.emit("")
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @{wname}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %pre_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %post_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %comb_out: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_mix: reg<amdgpu.sgpr x2>,")
    e.emit("    %part_ss: reg<amdgpu.sgpr x2>,")
    e.emit("    %hc_scale: reg<amdgpu.sgpr x2>,")
    e.emit("    %hc_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %D: reg<amdgpu.sgpr>,")
    e.emit("    %rms_eps_bits: reg<amdgpu.sgpr>,")
    e.emit("    %hc_eps_bits: reg<amdgpu.sgpr>,")
    e.emit("    %n_iters: reg<amdgpu.sgpr>) asm {")

    s_1 = e.s_mov(1, "s5_1")
    lane = e.tmp("s5ln")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")
    c_zero = e.v_mov(0, "s5zv")
    c_23 = e.v_mov(23, "s523")
    c_1f = e.v_mov(f32_u32(1.0), "s5_1f")
    c_2f = e.v_mov(f32_u32(2.0), "s5_2f")

    # 1) Reduce part_mix[ln_cl * 5 + 0..4] (5 floats/row)
    ln_cl = e.tmp("s5lcl"); ln_20 = e.tmp("s5l20")
    e.insn(f"{ln_cl} = v_min_u32 {lane}, {c_23}")
    e.insn(f"{ln_20} = v_mul_lo_u32 {ln_cl}, {e.v_mov(20, 's520')}")
    m = []
    for k in range(5):
        mv = e.tmp(f"s5m{k}")
        of = f" {{offset = {k * 4}}}" if k else ""
        e.insn(f"{mv} = global_load_b32_saddr {ln_20}, %part_mix{of}")
        m.append(mv)

    # 2) Reduce part_ss[0..159] across all 32 lanes (1x b128 + 1x b32!)
    ln_b16 = e.tmp("s5lb16"); ln_b4 = e.tmp("s5lb4")
    e.insn(f"{ln_b16} = v_lshlrev_b32_src0_inline {lane}, 4")
    e.insn(f"{ln_b4} = v_lshlrev_b32_src0_inline {lane}, 2")
    ss4 = e.tmp("s5ss4"); ss4_tail = e.tmp("s5sst")
    e.insn(f"{ss4} = global_load_b128_saddr {ln_b16}, %part_ss")
    e.insn(f"{ss4_tail} = global_load_b32_saddr {ln_b4}, %part_ss {{offset = 512}}")

    # 3) Also prefetch hc_scale[0..2] and hc_base[ln_cl] while memory loads are in flight!
    sc0 = e.tmp("s5sc0"); sc1 = e.tmp("s5sc1"); sc2 = e.tmp("s5sc2"); hb = e.tmp("s5hb")
    ln_cl_b4 = e.tmp("s5lcb4")
    e.insn(f"{ln_cl_b4} = v_lshlrev_b32_src0_inline {ln_cl}, 2")
    e.insn(f"{sc0} = global_load_b32_saddr {c_zero}, %hc_scale")
    e.insn(f"{sc1} = global_load_b32_saddr {c_zero}, %hc_scale {{offset = 4}}")
    e.insn(f"{sc2} = global_load_b32_saddr {c_zero}, %hc_scale {{offset = 8}}")
    e.insn(f"{hb} = global_load_b32_saddr {ln_cl_b4}, %hc_base")

    # Sum part_mix[0..4]
    ma01 = e.tmp("s5ma01"); ma23 = e.tmp("s5ma23"); ma03 = e.tmp("s5ma03"); macc = e.tmp("s5macc")
    e.insn(f"{ma01} = v_add_f32 {m[0]}, {m[1]}")
    e.insn(f"{ma23} = v_add_f32 {m[2]}, {m[3]}")
    e.insn(f"{ma03} = v_add_f32 {ma01}, {ma23}")
    e.insn(f"{macc} = v_add_f32 {ma03}, {m[4]}")

    # Sum part_ss[0..159]
    sv = [e.tmp(f"s5sv{j}") for j in range(4)]
    for j in range(4):
        e.insn(f"{sv[j]} = slice {ss4}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
    sa01 = e.tmp("s5sa01"); sa23 = e.tmp("s5sa23"); sa03 = e.tmp("s5sa03"); sp_acc = e.tmp("s5sp")
    e.insn(f"{sa01} = v_add_f32 {sv[0]}, {sv[1]}")
    e.insn(f"{sa23} = v_add_f32 {sv[2]}, {sv[3]}")
    e.insn(f"{sa03} = v_add_f32 {sa01}, {sa23}")
    e.insn(f"{sp_acc} = v_add_f32 {sa03}, {ss4_tail}")

    pl16 = e.tmp("s5pl16"); pa16 = e.tmp("s5pa16")
    e.insn(f"{pl16} = v_xor_b32 {lane}, {e.v_mov(16, 's5c16')}")
    e.insn(f"{pa16} = v_lshlrev_b32_src0_inline {pl16}, 2")
    cur_s = sp_acc
    for ctrl in (353, 354, 356, 360):
        so = e.tmp(f"s5so{ctrl}"); sn = e.tmp(f"s5sn{ctrl}")
        e.insn(f"{so} = v_mov_b32_dpp16 {cur_s} {{dpp_ctrl = {ctrl}}}")
        e.insn(f"{sn} = v_add_f32 {cur_s}, {so}")
        cur_s = sn
    sbp = e.tmp("s5sbp"); sacc = e.tmp("s5sacc")
    e.insn(f"{sbp} = ds_bpermute_b32 {pa16}, {cur_s}")
    e.insn(f"{sacc} = v_add_f32 {cur_s}, {sbp}")

    def rcp_nr1(x, tag):
        r0 = e.tmp(f"{tag}r0"); t = e.tmp(f"{tag}t"); d = e.tmp(f"{tag}d"); r1 = e.tmp(f"{tag}r1")
        e.insn(f"{r0} = v_rcp_f32 {x}")
        e.insn(f"{t} = v_mul_f32 {x}, {r0}")
        e.insn(f"{d} = v_sub_f32 {c_2f}, {t}")
        e.insn(f"{r1} = v_mul_f32 {r0}, {d}")
        return r1

    # rstd = rsq(sacc / (4*D) + rms_eps)
    d4_s = e.tmp("s5d4s"); d4_v = e.tmp("s5d4v"); d4_f = e.tmp("s5d4f")
    e.insn(f"{d4_s} = s_lshl_b32 %D, {e.s_mov(2, 's5s2d')}")
    e.insn(f"{d4_v} = v_mov_b32_copy {d4_s}")
    e.insn(f"{d4_f} = v_cvt_f32_u32 {d4_v}")
    inv_d4 = rcp_nr1(d4_f, "s5id4")
    rms_e = e.v_mov_copy("%rms_eps_bits", "s5re")
    hc_e = e.v_mov_copy("%hc_eps_bits", "s5he")
    msq = e.tmp("s5msq"); rstd = e.tmp("s5rstd")
    e.insn(f"{msq} = v_fma_f32 {sacc}, {inv_d4}, {rms_e}")
    e.insn(f"{rstd} = v_rsq_f32 {msq}")

    is_ge4 = e.tmp("s5ge4"); is_ge8 = e.tmp("s5ge8"); sc_01 = e.tmp("s5sc01"); sc_v = e.tmp("s5scv")
    e.insn(f"{is_ge4} = v_cmp_ge_u32 {ln_cl}, {e.v_mov(4, 's54v')}")
    e.insn(f"{is_ge8} = v_cmp_ge_u32 {ln_cl}, {e.v_mov(8, 's58v')}")
    e.insn(f"{sc_01} = v_cndmask_b32 {sc0}, {sc1}, {is_ge4}")
    e.insn(f"{sc_v} = v_cndmask_b32 {sc_01}, {sc2}, {is_ge8}")
    m_norm = e.tmp("s5mn"); val = e.tmp("s5val")
    e.insn(f"{m_norm} = v_mul_f32 {macc}, {rstd}")
    e.insn(f"{val} = v_fma_f32 {m_norm}, {sc_v}, {hb}")

    c_neg_l2e = e.v_mov(f32_u32(-1.4426950408889634), "s5nl2e")
    c_l2e = e.v_mov(f32_u32(1.4426950408889634), "s5l2e")
    nv = e.tmp("s5nv"); ex = e.tmp("s5ex"); dn = e.tmp("s5dn")
    e.insn(f"{nv} = v_mul_f32 {val}, {c_neg_l2e}")
    e.insn(f"{ex} = v_exp_f32 {nv}")
    e.insn(f"{dn} = v_add_f32 {c_1f}, {ex}")
    sig = rcp_nr1(dn, "s5sg")
    pre_v = e.tmp("s5pre"); post_v = e.tmp("s5pst")
    e.insn(f"{pre_v} = v_add_f32 {sig}, {hc_e}")
    e.insn(f"{post_v} = v_mul_f32 {sig}, {c_2f}")

    # Masked store lane < 4 -> pre_out[0..3], post_out[0..3] (pulled from lane 4..7)
    ln_m3 = e.tmp("s5lm3"); p_src_pre = e.tmp("s5pspr"); p_src_pst = e.tmp("s5psps")
    pre_03 = e.tmp("s5pr03"); pst_03 = e.tmp("s5ps03")
    e.insn(f"{ln_m3} = v_and_b32_src0_inline {lane}, 3")
    e.insn(f"{p_src_pre} = v_lshlrev_b32_src0_inline {ln_m3}, 2")
    e.insn(f"{p_src_pst} = v_add_u32 {p_src_pre}, {e.v_mov(16, 's516v')}")
    e.insn(f"{pre_03} = ds_bpermute_b32 {p_src_pre}, {pre_v}")
    e.insn(f"{pst_03} = ds_bpermute_b32 {p_src_pst}, {post_v}")
    is_lt4 = e.tmp("s5lt4"); ex4 = e.tmp("s5ex4"); exc4 = e.tmp("s5exc4")
    e.insn(f"{is_lt4} = v_cmp_lt_u32 {lane}, {e.v_mov(4, 's54vl')}")
    e.insn(f"{ex4}, {exc4} = s_and_saveexec_b64 {is_lt4}")
    e.insn(f"global_store_b32_saddr {ln_b4}, {pre_03}, %pre_out")
    e.insn(f"global_store_b32_saddr {ln_b4}, {pst_03}, %post_out")
    e.insn(f"s_mov_b64_exec {ex4}")

    # Pull val[8..23] into lanes 0..15 -> 4x4 DPP Sinkhorn-20!
    l16 = e.tmp("s5l16"); l16_p8 = e.tmp("s5l16p8"); l16_bp = e.tmp("s5l16bp"); c0 = e.tmp("s5c0")
    e.insn(f"{l16} = v_and_b32_src0_inline {lane}, 15")
    e.insn(f"{l16_p8} = v_add_u32 {l16}, {e.v_mov(8, 's58c')}")
    e.insn(f"{l16_bp} = v_lshlrev_b32_src0_inline {l16_p8}, 2")
    e.insn(f"{c0} = ds_bpermute_b32 {l16_bp}, {val}")

    def dpp_row_max(v, tag):
        t0 = e.tmp(f"{tag}0"); m0 = e.tmp(f"{tag}m0"); t1 = e.tmp(f"{tag}1"); m1 = e.tmp(f"{tag}m1")
        e.insn(f"{t0} = v_mov_b32_dpp16 {v} {{dpp_ctrl = 353}}")
        e.insn(f"{m0} = v_max_f32 {v}, {t0}")
        e.insn(f"{t1} = v_mov_b32_dpp16 {m0} {{dpp_ctrl = 354}}")
        e.insn(f"{m1} = v_max_f32 {m0}, {t1}")
        return m1

    def dpp_row_sum(v, tag):
        t0 = e.tmp(f"{tag}0"); s0 = e.tmp(f"{tag}s0"); t1 = e.tmp(f"{tag}1"); s1 = e.tmp(f"{tag}s1")
        e.insn(f"{t0} = v_mov_b32_dpp16 {v} {{dpp_ctrl = 353}}")
        e.insn(f"{s0} = v_add_f32 {v}, {t0}")
        e.insn(f"{t1} = v_mov_b32_dpp16 {s0} {{dpp_ctrl = 354}}")
        e.insn(f"{s1} = v_add_f32 {s0}, {t1}")
        return s1

    def dpp_col_sum(v, tag):
        t0 = e.tmp(f"{tag}0"); s0 = e.tmp(f"{tag}s0"); t1 = e.tmp(f"{tag}1"); s1 = e.tmp(f"{tag}s1")
        e.insn(f"{t0} = v_mov_b32_dpp16 {v} {{dpp_ctrl = 356}}")
        e.insn(f"{s0} = v_add_f32 {v}, {t0}")
        e.insn(f"{t1} = v_mov_b32_dpp16 {s0} {{dpp_ctrl = 360}}")
        e.insn(f"{s1} = v_add_f32 {s0}, {t1}")
        return s1

    # Iter 0: row-max -> exp -> row-norm + hc_eps -> col-norm
    rm0 = dpp_row_max(c0, "s5rm")
    cd = e.tmp("s5cd"); cdl = e.tmp("s5cdl"); ce = e.tmp("s5ce")
    e.insn(f"{cd} = v_sub_f32 {c0}, {rm0}")
    e.insn(f"{cdl} = v_mul_f32 {cd}, {c_l2e}")
    e.insn(f"{ce} = v_exp_f32 {cdl}")
    rs0 = dpp_row_sum(ce, "s5rs0")
    irs0 = rcp_nr1(rs0, "s5ir0")
    cr0 = e.tmp("s5cr0")
    e.insn(f"{cr0} = v_fma_f32 {ce}, {irs0}, {hc_e}")
    cs0 = dpp_col_sum(cr0, "s5cs0")
    cs0e = e.tmp("s5cs0e"); cc0 = e.tmp("s5cc0")
    e.insn(f"{cs0e} = v_add_f32 {cs0}, {hc_e}")
    ics0 = rcp_nr1(cs0e, "s5ic0")
    e.insn(f"{cc0} = v_mul_f32 {cr0}, {ics0}")

    # Iters 1 .. n_iters-1
    e.insn(f"low.br ^s5_it({s_1}: reg<amdgpu.sgpr>, {cc0}: reg<amdgpu.vgpr>)")
    e.label("^s5_it(%it: reg<amdgpu.sgpr>, %cv: reg<amdgpu.vgpr>)")
    it_go = e.tmp("s5igo")
    e.insn(f"{it_go} = s_cmp_lt_i32 %it, %n_iters")
    e.insn(f"low.cond_br {it_go}, ^s5_ib, ^s5_id : reg<amdgpu.scc>")
    e.label("^s5_ib")
    rsi = dpp_row_sum("%cv", "s5rsi")
    rsie = e.tmp("s5rsie"); cri = e.tmp("s5cri")
    e.insn(f"{rsie} = v_add_f32 {rsi}, {hc_e}")
    irsi = rcp_nr1(rsie, "s5iri")
    e.insn(f"{cri} = v_mul_f32 %cv, {irsi}")
    csi = dpp_col_sum(cri, "s5csi")
    csie = e.tmp("s5csie"); cci = e.tmp("s5cci")
    e.insn(f"{csie} = v_add_f32 {csi}, {hc_e}")
    icsi = rcp_nr1(csie, "s5ici")
    e.insn(f"{cci} = v_mul_f32 {cri}, {icsi}")
    it_n = e.tmp("s5itn")
    e.insn(f"{it_n} = s_add_u32 %it, {s_1}")
    e.insn(f"low.br ^s5_it({it_n}: reg<amdgpu.sgpr>, {cci}: reg<amdgpu.vgpr>)")

    # Masked store lane < 16 -> comb_out[0..15]
    e.label("^s5_id")
    is_lt16 = e.tmp("s5lt16"); ex16 = e.tmp("s5ex16"); exc16 = e.tmp("s5exc16")
    e.insn(f"{is_lt16} = v_cmp_lt_u32 {lane}, {e.v_mov(16, 's516vl')}")
    e.insn(f"{ex16}, {exc16} = s_and_saveexec_b64 {is_lt16}")
    e.insn(f"global_store_b32_saddr {ln_b4}, %cv, %comb_out")
    e.insn(f"s_mov_b64_exec {ex16}")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w32 = index.constant 32 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w32, %one, %one) : index")
    e.emit("} launch(%pre_out: buffer, %post_out: buffer, %comb_out: buffer, %part_mix: buffer, %part_ss: buffer, %hc_scale: buffer, %hc_base: buffer, %D: i32, %rms_eps_bits: i32, %hc_eps_bits: i32, %n_iters: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @{wname}(%tv, %pre_out, %post_out, %comb_out, %part_mix, %part_ss, %hc_scale, %hc_base, %D, %rms_eps_bits, %hc_eps_bits, %n_iters)")
    e.emit("      : (vector<1xi32>, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "kernels/dsv41_prefill.loom"
    e = Emitter()
    e.emit("// Auto-generated by scratch/gen_dsv41_prefill_loom.py (gfx1151, Wave32, vgpr <= 96)")
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()
    emit_mhc_post_mixes_prefill(e, sub_is_f32=False)
    emit_mhc_post_mixes_prefill(e, sub_is_f32=True)
    emit_sparse_attn_prefill(e)
    emit_mqa_v4_dual_loom(e)
    emit_mqa_v5_bk16_loom(e)
    emit_mqa_v6_bk32_pipe_loom(e)
    emit_comp_kv_unpack_bf16_loom(e)
    emit_mqa_v6_bk32_bf16_loom(e)
    emit_snapshot_carry_ring_loom(e)
    emit_sparse_attn_decode_loom(e)
    emit_sparse_attn_decode_2h_loom(e)
    emit_sparse_attn_splitk_reduce_loom(e)
    emit_mhc_post_rmsnorm_t1_loom(e, False)
    emit_mhc_post_rmsnorm_t1_loom(e, True)
    emit_hc_fn_120_loom(e)
    emit_mhc_sinkhorn_finish_5_loom(e)
    emit_sparse_attn_woa8_i8_prefill(e)
    emit_rmsnorm_rht128_bf16_to_i8(e)
    emit_kv_norm_rope_win_loom(e)
    emit_q_rope_inplace_loom(e)
    emit_mhc_post_mixes_t64(e, sub_is_f32=False)
    emit_mhc_post_mixes_t64(e, sub_is_f32=True)
    emit_mhc_post_mixes_t64(e, sub_is_f32=True, fuse_comb6=True)
    emit_mhc_post_mixes_t64(e, sub_is_f32=False, fuse_comb6=True)
    emit_mhc_post_mixes_t64(e, sub_is_f32=False, n_ts=2)
    emit_mhc_post_mixes_t64(e, sub_is_f32=True, n_ts=2)
    emit_mhc_post_mixes_t64(e, sub_is_f32=False, fuse_comb6=True, n_ts=2)
    emit_mhc_post_mixes_t64(e, sub_is_f32=False, n_ts=1)
    emit_mhc_post_mixes_t64(e, sub_is_f32=True, n_ts=1)
    emit_mhc_post_mixes_t64(e, sub_is_f32=False, fuse_comb6=True, n_ts=1)
    emit_mhc_post_mixes_sk1(e, sub_is_f32=False)
    emit_mhc_post_mixes_sk1(e, sub_is_f32=True)
    with open(out_path, "w") as f:
        f.write(e.text())
    print(f"Wrote {out_path} ({len(e.lines)} lines)")


if __name__ == "__main__":
    main()
