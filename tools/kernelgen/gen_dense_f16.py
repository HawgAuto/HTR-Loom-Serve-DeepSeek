"""FP16 dense prefill kernels: 256 output rows x up to 256 tokens per workgroup. Writes kernels/htr_w11_dense_f16.loom."""
from gen_htr_w11_loom import *


def emit_woa8_inv_rope(e):
    """Attention output: inverse rotary, input signs and RHT-128 for the 8 grouped matrices. BF16 in, FP16 out."""
    def I(nm, op):
        v = e.tmp("wr" + nm); e.insn(f"{v} = {op}"); return v
    e.emit("low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_htr_w11_f16_woa8_inv_rope_rht128(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx: reg<amdgpu.sgpr>,")
    e.emit("    %tok: reg<amdgpu.sgpr>,")
    e.emit("    %grp: reg<amdgpu.sgpr>,")
    e.emit("    %x_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %su_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %N_g: reg<amdgpu.sgpr>,")
    e.emit("    %x_stride: reg<amdgpu.sgpr>,")
    e.emit("    %out_stride: reg<amdgpu.sgpr>,")
    e.emit("    %out_g_stride: reg<amdgpu.sgpr>,")
    e.emit("    %su_g_stride: reg<amdgpu.sgpr>,")
    e.emit("    %start_pos: reg<amdgpu.sgpr>,")
    e.emit("    %rope_cos: reg<amdgpu.sgpr x2>,")
    e.emit("    %rope_sin: reg<amdgpu.sgpr x2>) asm {")
    e.insn("%w_v = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn("%w_s = v_readfirstlane_b32 %w_v")
    e.insn("%lane = v_and_b32_src0_inline %tid, 31")
    s1 = e.s_mov(1, "ws1"); s3 = e.s_mov(3, "ws3"); s4 = e.s_mov(4, "ws4")
    s7 = e.s_mov(7, "ws7"); s8 = e.s_mov(8, "ws8")
    wg_blk = e.tmp("wwgblk"); blk = e.tmp("wblk"); n_blks = e.tmp("wnblks"); b_ok = e.tmp("wbok")
    e.insn(f"{wg_blk} = s_lshl_b32 %bx, {s3}")
    e.insn(f"{blk} = s_add_u32 {wg_blk}, %w_s")
    e.insn(f"{n_blks} = s_lshr_b32 %N_g, {s7}")
    e.insn(f"{b_ok} = s_cmp_lt_u32 {blk}, {n_blks}")
    e.insn(f"low.cond_br {b_ok}, ^wr_run, ^wr_exit : reg<amdgpu.scc>")
    e.label("^wr_run")
    ng_b = e.tmp("wngb"); g_off = e.tmp("wgoff")
    e.insn(f"{ng_b} = s_lshl_b32 %N_g, {s1}")
    e.insn(f"{g_off} = s_mul_i32 %grp, {ng_b}")
    og_b = e.tmp("wogb"); og_off = e.tmp("wogoff")
    e.insn(f"{og_b} = s_lshl_b32 %out_g_stride, {s1}")
    e.insn(f"{og_off} = s_mul_i32 %grp, {og_b}")
    xr_b = e.tmp("wxrb"); xt_b = e.tmp("wxtb"); blk_b = e.tmp("wblkb")
    x_b0 = e.tmp("wxb0"); x_b_s = e.tmp("wxbs"); x_b_v = e.tmp("wxbv")
    or_b = e.tmp("worb"); ot_b = e.tmp("wotb")
    o_b0 = e.tmp("wob0"); o_b_s = e.tmp("wobs"); o_b_v = e.tmp("wobv")
    l_x8 = e.tmp("wlx8"); x_ad = e.tmp("wxad"); o_ad = e.tmp("woad")
    e.insn(f"{xr_b} = s_lshl_b32 %x_stride, {s1}")
    e.insn(f"{xt_b} = s_mul_i32 %tok, {xr_b}")
    e.insn(f"{blk_b} = s_lshl_b32 {blk}, {s8}")
    e.insn(f"{x_b0} = s_add_u32 {xt_b}, {g_off}")
    e.insn(f"{x_b_s} = s_add_u32 {x_b0}, {blk_b}")
    e.insn(f"{x_b_v} = v_mov_b32_copy {x_b_s}")
    e.insn(f"{or_b} = s_lshl_b32 %out_stride, {s1}")
    e.insn(f"{ot_b} = s_mul_i32 %tok, {or_b}")
    e.insn(f"{o_b0} = s_add_u32 {ot_b}, {og_off}")
    e.insn(f"{o_b_s} = s_add_u32 {o_b0}, {blk_b}")
    e.insn(f"{o_b_v} = v_mov_b32_copy {o_b_s}")
    e.insn(f"{l_x8} = v_lshlrev_b32_src0_inline %lane, 3")
    e.insn(f"{x_ad} = v_add_u32 {x_b_v}, {l_x8}")
    e.insn(f"{o_ad} = v_add_u32 {o_b_v}, {l_x8}")
    x64 = e.tmp("wx64"); x_lo = e.tmp("wxlo"); x_hi = e.tmp("wxhi")
    e.insn(f"{x64} = global_load_b64_saddr {x_ad}, %x_base")
    e.insn(f"{x_lo} = slice {x64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    e.insn(f"{x_hi} = slice {x64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
    c_hi16 = e.v_mov(U32_HI16, "whi16")
    f = [e.tmp(f"wf{i}") for i in range(4)]
    e.insn(f"{f[0]} = v_lshlrev_b32_src0_inline {x_lo}, 16")
    e.insn(f"{f[1]} = v_and_b32 {x_lo}, {c_hi16}")
    e.insn(f"{f[2]} = v_lshlrev_b32_src0_inline {x_hi}, 16")
    e.insn(f"{f[3]} = v_and_b32 {x_hi}, {c_hi16}")
    # inverse rotary on dims 448..511 of each 512-wide head: every 4th block, lanes 16..31, 2 pairs per lane
    e.insn(f"low.cond_br {I('isr', f's_cmp_eq_i32 ' + I('bm', f's_and_b32 {blk}, {s3}') + f', {s3}')}, ^wr_rot, ^wr_plain : reg<amdgpu.scc>")
    e.label("^wr_rot")
    row = I("rrow", f"s_lshl_b32 {I('pos', 's_add_u32 %start_pos, %tok')}, {s7}")
    p_off = I("poff", f"v_lshlrev_b32_src0_inline {I('l15', 'v_and_b32_src0_inline %lane, 15')}, 3")
    cs, sn = (I(n, f"global_load_b64_saddr {p_off}, {e.ptr_add_s_u64(t, row)}") for n, t in (("rc", "%rope_cos"), ("rs", "%rope_sin")))
    hi = I("hi", f"v_cmp_gt_u32 %lane, {e.v_mov(15, 'wc15')}")
    g = []
    for q in range(2):
        c = I(f"c{q}", f"slice {cs}[{q}] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        d = I(f"s{q}", f"slice {sn}[{q}] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
        x0, x1 = f[2 * q], f[2 * q + 1]
        y0 = I(f"y0{q}", f"v_fma_f32 {x1}, {d}, {I(f'p0{q}', f'v_mul_f32 {x0}, {c}')}")
        y1 = I(f"y1{q}", f"v_sub_f32 {I(f'p1{q}', f'v_mul_f32 {x1}, {c}')}, {I(f'p2{q}', f'v_mul_f32 {x0}, {d}')}")
        g += [I(f"g0{q}", f"v_cndmask_b32 {x0}, {y0}, {hi}"), I(f"g1{q}", f"v_cndmask_b32 {x1}, {y1}, {hi}")]
    e.insn(f"low.br ^wr_go({', '.join(f'{v}: reg<amdgpu.vgpr>' for v in g)})")
    e.label("^wr_plain")
    e.insn(f"low.br ^wr_go({', '.join(f'{v}: reg<amdgpu.vgpr>' for v in f)})")
    f = [f"%wrj{j}" for j in range(4)]
    e.label(f"^wr_go({', '.join(f'{v}: reg<amdgpu.vgpr>' for v in f)})")
    su_g = e.tmp("wsug"); su_blk = e.tmp("wsublk"); su_b_s = e.tmp("wsubs"); su_b_v = e.tmp("wsubv")
    e.insn(f"{su_g} = s_mul_i32 %grp, %su_g_stride")
    e.insn(f"{su_blk} = s_lshl_b32 {blk}, {s4}")
    e.insn(f"{su_b_s} = s_add_u32 {su_g}, {su_blk}")
    e.insn(f"{su_b_v} = v_mov_b32_copy {su_b_s}")
    sf = e.apply_sign_4(f, "%su_base", su_b_v, "%lane")
    hf = e.fwht128_wave4(sf, "%lane")
    c_inv = e.v_mov(U32_INV_SQRT128, "winv")
    ys = []
    for j in range(4):
        y = e.tmp(f"wy{j}")
        e.insn(f"{y} = v_mul_f32 {hf[j]}, {c_inv}")
        ys.append(y)
    sel = e.v_mov(SEL_F16_PK, "wsf16")
    pk0 = e.pack_f16x2_rne(ys[0], ys[1], sel)
    pk1 = e.pack_f16x2_rne(ys[2], ys[3], sel)
    opk = e.tmp("wopk")
    e.insn(f"{opk} = concat({pk0}, {pk1}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
    e.insn(f"global_store_b64_saddr {o_ad}, {opk}, %out_base")
    e.insn("low.br ^wr_exit")
    e.label("^wr_exit")
    e.insn("return")
    e.emit("}")
    e.emit('kernel.def export("htr_w11_f16_woa8_inv_rope_rht128") @htr_w11_f16_woa8_inv_rope_rht128(%gx: index, %gy: index, %gz: index) {')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%x: buffer, %su: buffer, %out: buffer, %rope_cos: buffer, %rope_sin: buffer, %N_g: i32, %x_stride: i32, %out_stride: i32, %out_g_stride: i32, %su_g_stride: i32, %start_pos: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %bz = kernel.workgroup.id<z> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %bz32 = index.cast %bz : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit("  low.invoke @w_htr_w11_f16_woa8_inv_rope_rht128(%tv, %bx32, %by32, %bz32, %x, %su, %out, %N_g, %x_stride, %out_stride, %out_g_stride, %su_g_stride, %start_pos, %rope_cos, %rope_sin)")
    e.emit("      : (vector<1xi32>, i32, i32, i32, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, buffer, buffer)")
    e.emit("  kernel.return")
    e.emit("}")
    e.emit()


def main(path):
    e = Emitter()
    e.emit("// Generated by tools/kernelgen/gen_dense_f16.py")
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()

    def emit_dense(k4, soa, f32=False, groups=False, hi=256):
        """One dense matrix (or the 8 grouped attention-output matrices), k4 = 16 or 20, packed or original weight layout.
        16 waves: 2 blocks of 128 rows x 8 tiles of 16 rows. LDS: weights 16 KiB at 0, two activation buffers after it."""
        name = "htr_w11_f16_" + ("woa8" if groups else "dense") + f"_t{hi}_{'soa_' if soa else ''}k{k4}" + ("_f32" if f32 else "")
        p = f"d{hi}_{k4}{'s' if soa else 'a'}{'f' if f32 else 'b'}{'g' if groups else ''}"
        buf_size = max(hi, 64) * 80; NX = max(1, hi // 64); NC = hi // 16
        W = 2 * k4; tile_b = W * 4
        ptrs = ["qw", "x", "scales", "sv", "out"]
        ints = ["T", "M", "N", "x_stride", "out_stride"] + (["qw_g", "sc_g", "sv_g"] if groups else [])
        e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(")
        regs = ["%tid: reg<amdgpu.vgpr>"] + [f"%{n}: reg<amdgpu.sgpr>" for n in ["bx_t", "by_t", "bz"]]
        regs += [f"%{n}_in: reg<amdgpu.sgpr x2>" for n in ptrs] + [f"%{n}: reg<amdgpu.sgpr>" for n in ints]
        e.emit(",\n".join("    " + r for r in regs) + ") asm {")
        e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {16384 + 2 * buf_size}}} : low.storage<workgroup>")
        e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
        def I(nm, op):
            v = e.tmp(f"{p}{nm}"); e.insn(f"{v} = {op}"); return v
        def V(x, nm): return I(nm, f"v_mov_b32_copy {x}")
        qv0 = e.v_mov(0, f"{p}v0")
        qs0, qs1, qs2, qs3, qs4, qs5, qs7, qs8, qs9, qs10 = (e.s_mov(n, f"{p}s{n}") for n in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10))
        # two neighbouring token blocks share each weight block, so the second one finds the weights in cache
        t0_s = I("t0", f"s_lshl_b32 {I('tb', f's_or_b32 ' + I('tb0', f's_lshl_b32 %by_t, {qs1}') + ', ' + I('tb1', f's_and_b32 %bx_t, {qs1}'))}, {e.s_mov(hi.bit_length() - 1, f'{p}shb')}")
        bx0 = I("bx0", f"s_lshr_b32 %bx_t, {qs1}")
        e.insn(f"low.cond_br {I('run', f's_cmp_lt_u32 {t0_s}, %T')}, ^{p}_run, ^{p}_exit : reg<amdgpu.scc>")
        e.label(f"^{p}_run")
        e.insn("%w_v = v_lshrrev_b32_src0_inline %tid, 5")
        e.insn("%w_f = v_readfirstlane_b32 %w_v")
        e.insn("%lane = v_and_b32_src0_inline %tid, 31")
        e.insn("%r = v_and_b32_src0_inline %lane, 15")
        e.insn("%half = v_lshrrev_b32_src0_inline %lane, 4")
        s_bufsz = e.s_mov(buf_size, f"{p}sbsz")
        e.insn(f"%w_s = s_and_b32 %w_f, {qs7}")
        blk_s = I("blk", f"s_lshr_b32 %w_f, {qs3}")
        e.insn(f"%bx = s_add_u32 {I('bx2', f's_lshl_b32 {bx0}, {qs1}')}, {blk_s}")
        rem_s = I("rem", f"s_sub_u32 %T, {t0_s}")
        cnt_s = I("cnt", f"s_min_u32 {rem_s}, {e.s_mov(hi, f'{p}shi')}")
        if groups:
            qw = e.ptr_add_s_u64("%qw_in", I("qgo", "s_mul_i32 %bz, %qw_g"))
            scales = e.ptr_add_s_u64("%scales_in", I("sgo", "s_mul_i32 %bz, %sc_g"))
            sv = e.ptr_add_s_u64("%sv_in", I("vgo", "s_mul_i32 %bz, %sv_g"))
            x = e.ptr_add_s_u64("%x_in", I("xgo", f"s_mul_i32 {I('xge', 's_mul_i32 %bz, %T')}, {I('xgb', f's_lshl_b32 %x_stride, {qs1}')}"))
            out = e.ptr_add_s_u64("%out_in", I("ogo", f"s_lshl_b32 {I('oge', 's_mul_i32 %bz, %M')}, {qs1}"))
        else:
            qw, x, scales, sv, out = (f"%{n}_in" for n in ptrs)

        # activations: 64 tokens x 32 columns per load step and quarter, 80-byte rows in LDS
        cm1_v = V(I("cm1", f"s_sub_u32 {cnt_s}, {qs1}"), "cm1v"); t0_v = V(t0_s, "t0v")
        c16_v = e.v_mov(16, f"{p}c16"); c80_v = e.v_mov(80, f"{p}c80"); cbuf_v = e.v_mov(16384, f"{p}cbuf")
        x_tok = I("xtok", "v_lshrrev_b32_src0_inline %tid, 3")
        x_colb = I("xcolb", f"v_lshlrev_b32_src0_inline {I('xcol', 'v_and_b32_src0_inline %tid, 7')}, 3")
        x_wr = I("xwr", f"v_add_u32 {I('xwr1', f'v_add_u32 %lds_base, ' + I('xwr0', f'v_add_u32 ' + I('xwt', f'v_mul_lo_u32 {x_tok}, {c80_v}') + f', {x_colb}'))}, {cbuf_v}")
        x_lds_rd_b = I("xrd", f"v_add_u32 {I('xrd1', f'v_add_u32 %lds_base, ' + I('xrd0', f'v_mul_lo_u32 %r, {c80_v}'))}, {cbuf_v}")
        x_rb_v = V(I("xrb", f"s_lshl_b32 %x_stride, {qs1}"), "xrbv")
        xcoop = []
        for q in range(NX):   # rows past the last token repeat it and are never stored
            tq = I(f"tq{q}", f"v_add_u32 {x_tok}, {e.v_mov(64 * q, f'{p}cx{q}')}") if q else x_tok
            row = I(f"xr{q}", f"v_add_u32 {t0_v}, {I(f'tc{q}', f'v_min_u32 {tq}, {cm1_v}')}")
            xcoop.append(I(f"xc{q}", f"v_add_u32 {I(f'xm{q}', f'v_mul_lo_u32 {row}, {x_rb_v}')}, {x_colb}"))

        nt_s = I("nt", f"s_lshr_b32 %N, {qs4}")
        w_mt = I("wmt", f"s_add_u32 {I('wgmt', f's_lshl_b32 %bx, {qs3}')}, %w_s")

        # Wave-private XOR-swizzled LDS (16 B aligned, 8192 B, ZERO ds_bpermute_b32!)
        rsh2 = e.tmp(f"{p}rsh2"); rsw0 = e.tmp(f"{p}rsw0"); swb = e.tmp(f"{p}swb"); swb1 = e.tmp(f"{p}swb1")
        wx1024s = e.tmp(f"{p}wx1024s"); wx1024v = e.tmp(f"{p}wx1024v")
        rx32 = e.tmp(f"{p}rx32"); hx512 = e.tmp(f"{p}hx512")
        rdr0 = e.tmp(f"{p}rdr0"); rdr1 = e.tmp(f"{p}rdr1")
        rdc0 = e.tmp(f"{p}rdc0"); rdc1 = e.tmp(f"{p}rdc1")
        wrc0 = e.tmp(f"{p}wrc0"); wrc1 = e.tmp(f"{p}wrc1")
        e.insn(f"{rsh2} = v_lshrrev_b32_src0_inline %r, 2")
        e.insn(f"{rsw0} = v_and_b32_src0_inline {rsh2}, 1")
        e.insn(f"{swb} = v_lshlrev_b32_src0_inline {rsw0}, 4")
        e.insn(f"{swb1} = v_xor_b32 {swb}, {c16_v}")
        e.insn(f"{wx1024s} = s_lshl_b32 %w_f, {qs10}")
        e.insn(f"{wx1024v} = v_mov_b32_copy {wx1024s}")
        e.insn(f"{rx32} = v_lshlrev_b32_src0_inline %r, 5")
        e.insn(f"{hx512} = v_lshlrev_b32_src0_inline %half, 9")
        e.insn(f"{rdr0} = v_add_u32 %lds_base, {wx1024v}")
        e.insn(f"{rdr1} = v_add_u32 {rdr0}, {rx32}")
        e.insn(f"{rdc0} = v_add_u32 {rdr1}, {swb}")
        e.insn(f"{rdc1} = v_add_u32 {rdr1}, {swb1}")
        e.insn(f"{wrc0} = v_add_u32 {rdc0}, {hx512}")
        e.insn(f"{wrc1} = v_add_u32 {rdc1}, {hx512}")

        c_gen_a = e.v_mov(GEN_A, f"{p}ga"); c_gen_b = e.v_mov(GEN_B, f"{p}gb")
        c_bias = e.v_mov(SAD_BIAS, f"{p}bias"); c_m1534_s = e.s_mov(M1534_F16X2, f"{p}m1534")
        c_mask16 = e.v_mov(0xFFFF, f"{p}m16"); c_32 = e.v_mov(32, f"{p}c32")
        z2 = e.tmp(f"{p}z2")
        e.insn(f"{z2} = concat({qv0}, {qv0}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        z8 = e.tmp(f"{p}z8")
        e.insn(f"{z8} = concat({qv0}, {qv0}, {qv0}, {qv0}, {qv0}, {qv0}, {qv0}, {qv0}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>")

        # weights: every per-lane address is fixed; only the scalar base moves from step to step
        if soa:
            st_b = tile_b * 32   # 8 tile columns x 4 tile rows
            qw_row = e.soa_mg_base(e, qw, w_mt, nt_s, W, f"{p}smg")
            tile_v = I("tilev", "v_lshlrev_b32_src0_inline %half, 4")
        else:
            row_b = I("rowb", f"s_mul_i32 {nt_s}, {e.s_mov(tile_b, f'{p}stb')}")
            qw_row = e.ptr_add_s_u64(qw, I("rlo", f"s_mul_i32 {w_mt}, {row_b}"), I("rhi", f"s_mul_hi_u32 {w_mt}, {row_b}"))
            tile_v = I("tilev", f"v_mul_lo_u32 %half, {e.v_mov(tile_b, f'{p}tbv')}")
        def word_addr(g, nm):
            if not soa: return I(nm, f"v_add_u32 {tile_v}, {I(nm + 'b', f'v_lshlrev_b32_src0_inline {g}, 2')}")
            hi_b = I(nm + "h", f"v_lshlrev_b32_src0_inline {I(nm + 'q', f'v_lshrrev_b32_src0_inline {g}, 2')}, 9")
            lo_b = I(nm + "l", f"v_lshlrev_b32_src0_inline {I(nm + 'w', f'v_and_b32_src0_inline {g}, 3')}, 2")
            return I(nm, f"v_add_u32 {tile_v}, {I(nm + 's', f'v_add_u32 {hi_b}, {lo_b}')}")
        r2 = I("r2", "v_lshlrev_b32_src0_inline %r, 1")
        if k4 == 16:     # 2 words per row
            w_ads = [word_addr(r2, "wa0")]; boff = qv0; n_load = 2
        else:            # 2.5 words per row
            rh = I("rh", "v_lshrrev_b32_src0_inline %r, 1"); ro = I("ro", "v_and_b32_src0_inline %r, 1")
            g0 = I("g0", f"v_add_u32 {r2}, {rh}")
            w_ads = [word_addr(I(f"gg{j}", f"v_add_u32 {g0}, {e.v_mov(j, f'{p}j{j}')}") if j else g0, f"wa{j}") for j in range(3)]
            boff = I("boff", f"v_lshlrev_b32_src0_inline {ro}, 4"); n_load = 3
        def load_w(kg, tag):
            if kg is None: base = qw_row
            elif soa:
                off = I(f"wo{tag}", f"s_add_u32 {I(f'wn{tag}', f's_mul_i32 ' + I(f'ng{tag}', f's_lshr_b32 {kg}, {qs3}') + ', ' + e.s_mov(st_b, f'{p}sst{tag}'))}, "
                                    f"{I(f'wl{tag}', f's_lshl_b32 ' + I(f'nl{tag}', f's_and_b32 {kg}, {qs7}') + f', {qs4}')}")
                base = e.ptr_add_s_u64(qw_row, off)
            else: base = e.ptr_add_s_u64(qw_row, I(f"wo{tag}", f"s_mul_i32 {kg}, {e.s_mov(tile_b, f'{p}sst{tag}')}"))
            if k4 == 16:
                v = I(f"w64{tag}", f"global_load_b64_saddr {w_ads[0]}, {base} {{dlc = 1}}")
                return [I(f"w{j}{tag}", f"slice {v}[{j}] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>") for j in range(2)]
            return [I(f"w{j}{tag}", f"global_load_b32_saddr {a}, {base} {{dlc = 1}}") for j, a in enumerate(w_ads)]
        last_kg = I("lkg", f"s_sub_u32 {nt_s}, {qs2}")

        def emit_loop(c_mode):
            n_ch = c_mode // 16; n_x = (n_ch + 3) // 4
            lp = f"{p}_{c_mode}"
            def issue_x(kg, tag):
                k = V(I(f"xks{c_mode}{tag}", f"s_lshl_b32 {kg}, {qs5}"), f"xkv{c_mode}{tag}") if kg else None
                return [I(f"xg{c_mode}{q}{tag}", f"global_load_b64_saddr {I(f'xa{c_mode}{q}{tag}', f'v_add_u32 {xcoop[q]}, {k}') if k else xcoop[q]}, {x}") for q in range(n_x)]
            def store_x(xgs, buf, tag):
                a = I(f"xw{c_mode}{tag}", f"v_add_u32 {x_wr}, {V(buf, f'bw{c_mode}{tag}')}") if buf else x_wr
                for q in range(n_x): e.insn(f"ds_write_b64 {a}, {xgs[q]}" + (f" {{offset = {5120 * q}}}" if q else ""))
            def args(names, kind): return [f"{n}: reg<amdgpu.{kind}>" for n in names]
            e.label(f"^{lp}_ent")
            xgs = issue_x(None, "p"); rw = load_w(None, f"p{c_mode}"); store_x(xgs, None, "p")
            e.insn(f"low.br ^{lp}_l({', '.join(args([qs0, qs0], 'sgpr') + args([z8] * n_ch, 'vgpr x8') + args(rw, 'vgpr'))})")
            rw_a = [f"%{lp}_rw{j}" for j in range(n_load)]; ac_a = [f"%{lp}_ac{c}" for c in range(n_ch)]
            e.label(f"^{lp}_l({', '.join(args([f'%{lp}_kg', f'%{lp}_bs'], 'sgpr') + args(ac_a, 'vgpr x8') + args(rw_a, 'vgpr'))})")
            e.insn(f"low.cond_br {I(f'hn{c_mode}', f's_cmp_lt_u32 %{lp}_kg, {last_kg}')}, ^{lp}_pf, ^{lp}_np : reg<amdgpu.scc>")
            e.label(f"^{lp}_pf")
            kg_n = I(f"kgn{c_mode}", f"s_add_u32 %{lp}_kg, {qs2}")
            rw_n = load_w(kg_n, f"n{c_mode}"); xg_n = issue_x(kg_n, "n")
            e.insn(f"low.br ^{lp}_b({', '.join(args([kg_n], 'sgpr') + args(rw_n, 'vgpr') + args(xg_n, 'vgpr x2'))})")
            e.label(f"^{lp}_np")
            e.insn(f"low.br ^{lp}_b({', '.join(args([f'%{lp}_kg'], 'sgpr') + args([qv0] * n_load, 'vgpr') + args([z2] * n_x, 'vgpr x2'))})")
            rw_b = [f"%{lp}_rwb{j}" for j in range(n_load)]; xg_b = [f"%{lp}_xgb{j}" for j in range(n_x)]
            e.label(f"^{lp}_b({', '.join(args([f'%{lp}_kgb'], 'sgpr') + args(rw_b, 'vgpr') + args(xg_b, 'vgpr x2'))})")
            sts = e.finish_row_states_k4(rw_a, boff, k4, c_mask16, qv0, c_32)
            wfs = e.emit_rdna24_decode_wf8(sts, c_gen_a, c_gen_b, qv0, c_bias, c_m1534_s)
            wf_lo4 = e.tmp(f"{lp}wfl4"); wf_hi4 = e.tmp(f"{lp}wfh4")
            e.insn(f"{wf_lo4} = concat({wfs[0]}, {wfs[1]}, {wfs[2]}, {wfs[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            e.insn(f"{wf_hi4} = concat({wfs[4]}, {wfs[5]}, {wfs[6]}, {wfs[7]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            e.insn(f"ds_write_b128 {wrc0}, {wf_lo4}")
            e.insn(f"ds_write_b128 {wrc1}, {wf_hi4}")
            e.insn("s_barrier")

            br_v = e.tmp(f"{lp}brv"); xr_p = e.tmp(f"{lp}xrp")
            e.insn(f"{br_v} = v_mov_b32_copy %{lp}_bs")
            e.insn(f"{xr_p} = v_add_u32 {x_lds_rd_b}, {br_v}")

            # K-half 0 (k=0..15)
            a0l = e.tmp(f"{lp}a0l"); a0h = e.tmp(f"{lp}a0h"); a0f = e.tmp(f"{lp}a0f")
            e.insn(f"{a0l} = ds_read_b128 {rdc0}")
            e.insn(f"{a0h} = ds_read_b128 {rdc1}")
            e.insn(f"{a0f} = concat({a0l}, {a0h}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            ac_m = []
            for c in range(n_ch):
                coff = c * 1280
                xb0 = e.tmp(f"{lp}xb0_{c}_0"); xb1 = e.tmp(f"{lp}xb0_{c}_1")
                bf = e.tmp(f"{lp}bf0_{c}"); ao = e.tmp(f"{lp}ao0_{c}")
                e.insn(f"{xb0} = ds_read_b128 {xr_p} {{offset = {coff}}}")
                e.insn(f"{xb1} = ds_read_b128 {xr_p} {{offset = {coff + 16}}}")
                e.insn(f"{bf} = concat({xb0}, {xb1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
                e.insn(f"{ao} = v_wmma_f32_16x16x16_f16 {a0f}, {bf}, {ac_a[c]}")
                ac_m.append(ao)

            # K-half 1 (k=16..31)
            a1l = e.tmp(f"{lp}a1l"); a1h = e.tmp(f"{lp}a1h"); a1f = e.tmp(f"{lp}a1f")
            e.insn(f"{a1l} = ds_read_b128 {rdc0} {{offset = 512}}")
            e.insn(f"{a1h} = ds_read_b128 {rdc1} {{offset = 512}}")
            e.insn(f"{a1f} = concat({a1l}, {a1h}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
            ac_o = []
            for c in range(n_ch):
                coff = c * 1280 + 32
                xb0 = e.tmp(f"{lp}xb1_{c}_0"); xb1 = e.tmp(f"{lp}xb1_{c}_1")
                bf = e.tmp(f"{lp}bf1_{c}"); ao = e.tmp(f"{lp}ao1_{c}")
                e.insn(f"{xb0} = ds_read_b128 {xr_p} {{offset = {coff}}}")
                e.insn(f"{xb1} = ds_read_b128 {xr_p} {{offset = {coff + 16}}}")
                e.insn(f"{bf} = concat({xb0}, {xb1}) : (reg<amdgpu.vgpr x4>, reg<amdgpu.vgpr x4>) -> reg<amdgpu.vgpr x8>")
                e.insn(f"{ao} = v_wmma_f32_16x16x16_f16 {a1f}, {bf}, {ac_m[c]}")
                ac_o.append(ao)

            e.insn(f"low.cond_br {I(f'hnb{c_mode}', f's_cmp_lt_u32 %{lp}_kg, {last_kg}')}, ^{lp}_st, ^{lp}_dn : reg<amdgpu.scc>")
            e.label(f"^{lp}_st")
            buf_wr = I(f"bwr{c_mode}", f"s_sub_u32 {s_bufsz}, %{lp}_bs"); store_x(xg_b, buf_wr, "s")
            e.insn(f"low.br ^{lp}_l({', '.join(args([f'%{lp}_kgb', buf_wr], 'sgpr') + args(ac_o, 'vgpr x8') + args(rw_b, 'vgpr'))})")
            e.label(f"^{lp}_dn")
            ep = ", ".join(args([ac_o[c] if c < n_ch else z8 for c in range(NC)], "vgpr x8") + args([e.s_mov(n_ch, f"{lp}nch")], "sgpr"))
            e.insn(f"low.br ^{p}_ep_ent({ep})")

        modes = {32: (16, 32), 64: (16, 32, 48, 64), 128: (64, 96, 128), 256: (64, 128, 256)}[hi]
        for m in modes[:-1]:
            e.insn(f"low.cond_br {I(f'fit{m}', f's_cmp_lt_u32 {cnt_s}, ' + e.s_mov(m + 1, f'{p}lim{m}'))}, ^{p}_{m}_ent, ^{p}_gt{m} : reg<amdgpu.scc>")
            e.label(f"^{p}_gt{m}")
        e.insn(f"low.br ^{p}_{modes[-1]}_ent")
        for m in modes: emit_loop(m)

        # ---- Final stage: 16 tokens per pass ----
        e.label(f"^{p}_ep_ent(" + ", ".join(f"%{p}_ea{c}: reg<amdgpu.vgpr x8>" for c in range(NC)) + f", %{p}_ench: reg<amdgpu.sgpr>)")
        c_516 = e.v_mov(516, f"{p}c516"); s_516 = e.s_mov(516, f"{p}s516")
        # write address: row = output row within the 128-block, column = token
        m_hb = I("mhb", f"v_lshlrev_b32_src0_inline {I('mh', f'v_add_u32 ' + V(I('wx16', f's_lshl_b32 %w_s, {qs4}'), 'wx16v') + ', %half')}, 2")
        ep_b = I("epb", f"v_add_u32 %lds_base, {V(I('epo', f's_mul_i32 {blk_s}, ' + e.s_mov(8256, f'{p}s8256')), 'epv')}")
        lwr = I("lwr", f"v_add_u32 {I('lwr0', f'v_add_u32 {ep_b}, ' + I('rx516', f'v_mul_lo_u32 %r, {c_516}'))}, {m_hb}")
        lx8 = I("lx8", "v_lshlrev_b32_src0_inline %lane, 3"); lx16 = I("lx16", "v_lshlrev_b32_src0_inline %lane, 4")
        rd_base, rd_w = ep_b, "%w_s"
        lrd = I("lrd", f"v_add_u32 {I('lrd0', f'v_add_u32 {rd_base}, ' + V(I('wtrd', f's_mul_i32 {rd_w}, {s_516}'), 'wtrdv'))}, {lx16}")

        ebx = "%bx"; halves = 1
        lwx4 = I("lwx4", f"v_lshlrev_b32_src0_inline {I('lw3', 'v_lshrrev_b32_src0_inline %lane, 3')}, 2")
        sgsh = I("sgsh", f"v_lshlrev_b32_src0_inline {I('ln7', 'v_and_b32_src0_inline %lane, 7')}, 2")
        def sign_load(base_s, buf, nm):
            return I(nm + "w", f"global_load_b32_saddr {I(nm + 'a', 'v_add_u32 ' + V(base_s, nm + 'b') + f', {lwx4}')}, {buf}")
        def sign_masks(w, nm):
            q = I(nm + "q", f"v_lshrrev_b32 {sgsh}, {w}")
            return [I(f"{nm}m{j}", f"v_lshlrev_b32_src0_inline {I(f'{nm}n{j}', f'v_lshrrev_b32_src0_inline {q}, {j}') if j else q}, 31") for j in range(4)]
        bx256 = I("bx256", f"s_lshl_b32 {ebx}, {qs8}"); bx16 = I("bx16", f"s_lshl_b32 {ebx}, {qs4}")
        sc_s = bx256
        sv_s = bx16
        raw = []
        for h in range(halves):
            ad = I(f"scad{h}", f"v_add_u32 {V(sc_s, f'scv{h}')}, {lx8}")
            raw.append((I(f"sc0_{h}", f"global_load_b32_saddr {ad}, {scales}"), I(f"sc1_{h}", f"global_load_b32_saddr {ad}, {scales} {{offset = 4}}"),
                        sign_load(sv_s, sv, f"sv{h}")))
        tper = 8
        c_inv = e.v_mov(U32_CBSCALE_INV_SQRT128, f"{p}cinv")
        sfs, cis = [], []
        for h, (s0, s1, svw) in enumerate(raw):
            sfs.append([I(f"sf{h}{j}", f"v_cvt_f32_f16{'_input_high' if j & 1 else ''} {(s0, s1)[j >> 1]}") for j in range(4)])
            cis.append([I(f"ci{h}{j}", f"v_xor_b32 {c_inv}, {m}") for j, m in enumerate(sign_masks(svw, f"sv{h}"))])   # output sign folded into the scale
        c_7f = e.v_mov(U32_7FFF, f"{p}c7f"); c_bs = e.v_mov(SEL_BF16_PK, f"{p}cbs")
        out_rb = I("orb", f"s_lshl_b32 %out_stride, {qs2 if f32 else qs1}")   # bytes per output row
        obx = I("obx", f"s_lshl_b32 %bx, {qs9 if f32 else qs8}")
        e.insn(f"low.br ^{p}_ep_l2({qs0}: reg<amdgpu.sgpr>)")

        e.label(f"^{p}_ep_l2(%{p}_eci: reg<amdgpu.sgpr>)")
        e.insn("s_barrier")
        def pick(lo_c, hi_c):
            if hi_c - lo_c == 1:
                for j in range(8):
                    ev = e.tmp(f"{p}ev{lo_c}_{j}")
                    e.insn(f"{ev} = slice %{p}_ea{lo_c}[{j}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                    e.insn(f"ds_write_b32 {lwr}, {ev}" + (f" {{offset = {j * 8}}}" if j else ""))
                e.insn(f"low.br ^{p}_ep_wr"); return
            mid = (lo_c + hi_c) // 2; t = f"{lo_c}_{hi_c}"
            e.insn(f"low.cond_br {I('pk' + t, f's_cmp_lt_u32 %{p}_eci, ' + e.s_mov(mid, f'{p}pks{t}'))}, ^{p}_pl{t}, ^{p}_ph{t} : reg<amdgpu.scc>")
            e.label(f"^{p}_pl{t}"); pick(lo_c, mid)
            e.label(f"^{p}_ph{t}"); pick(mid, hi_c)
        pick(0, NC)
        e.label(f"^{p}_ep_wr")
        tok_base_s = I("etb", f"s_lshl_b32 %{p}_eci, {qs4}")
        e.insn("s_barrier")
        for batch in range(16 // tper):
            cg = I(f"cg{batch}", f"s_add_u32 {I(f'cg0{batch}', f's_add_u32 {tok_base_s}, ' + e.s_mov(batch * 8, f'{p}bof{batch}'))}, {rd_w}")
            b_do = f"^{p}ep_do_{batch}"; b_nx = f"^{p}ep_nx_{batch}"
            e.insn(f"low.cond_br {I(f'cok{batch}', f's_cmp_lt_u32 {cg}, {cnt_s}')}, {b_do}, {b_nx} : reg<amdgpu.scc>")
            e.label(b_do)
            yr = [[I(f"yr{batch}{h}{j}", f"ds_read_b32 {lrd} {{offset = {batch * 8 * 516 + h * 8256 + j * 4}}}") for j in range(4)] for h in range(halves)]
            sl_so = I(f"slso{batch}", f"s_add_u32 {t0_s}, {cg}")
            oad = I(f"oad{batch}", f"v_add_u32 {V(I(f'obs{batch}', f's_add_u32 ' + I(f'otb{batch}', f's_mul_i32 {sl_so}, {out_rb}') + f', {obx}'), f'obv{batch}')}, {lx16 if f32 else lx8}")
            def rne(y, nm):
                o = I(nm + "o", f"v_and_b32_src0_inline {I(nm + 'h', f'v_lshrrev_b32_src0_inline {y}, 16')}, 1")
                return I(nm + "r", f"v_add_u32 {I(nm + 's', f'v_add_u32 {y}, {c_7f}')}, {o}")
            ys = []
            for h in range(halves):
                hf = e.fwht128_wave4([I(f"ysc{batch}{h}{j}", f"v_mul_f32 {yr[h][j]}, {sfs[h][j]}") for j in range(4)], "%lane")
                ys.append([I(f"yf{batch}{h}{j}", f"v_mul_f32 {hf[j]}, {cis[h][j]}") for j in range(4)])
            if f32:
                y4 = I(f"y4_{batch}", f"concat({ys[0][0]}, {ys[0][1]}, {ys[0][2]}, {ys[0][3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
                e.insn(f"global_store_b128_saddr {oad}, {y4}, {out}")
            else:
                rs = [rne(y, f"r{batch}{j}") for j, y in enumerate(ys[0])]
                pk0 = I(f"pk{batch}0", f"v_perm_b32 {rs[1]}, {rs[0]}, {c_bs}")
                pk1 = I(f"pk{batch}1", f"v_perm_b32 {rs[3]}, {rs[2]}, {c_bs}")
                pk64 = I(f"pk64_{batch}", f"concat({pk0}, {pk1}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
                e.insn(f"global_store_b64_saddr {oad}, {pk64}, {out}")
            e.insn(f"low.br {b_nx}")
            e.label(b_nx)
        ci_n = I("ecin", f"s_add_u32 %{p}_eci, {qs1}")
        e.insn(f"low.cond_br {I('emore', f's_cmp_lt_u32 {ci_n}, %{p}_ench')}, ^{p}_ep_next, ^{p}_ep_done : reg<amdgpu.scc>")
        e.label(f"^{p}_ep_next")
        e.insn(f"low.br ^{p}_ep_l2({ci_n}: reg<amdgpu.sgpr>)")
        e.label(f"^{p}_ep_done")
        e.insn(f"low.br ^{p}_exit")

        e.label(f"^{p}_exit")
        e.insn("return")
        e.emit("}")
        sig = [f"%{n}: buffer" for n in ptrs] + [f"%{n}: i32" for n in ints]
        e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index, %gz: index) {{')
        e.emit("  %one = index.constant 1 : index\n  %w512 = index.constant 512 : index")
        e.emit("  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%w512, %one, %one) : index")
        e.emit(f"}} launch({', '.join(sig)}) {{\n  %tid = kernel.workitem.id<x> : index")
        for d in "xyz": e.emit(f"  %b{d} = kernel.workgroup.id<{d}> : index\n  %b{d}32 = index.cast %b{d} : index to i32")
        e.emit("  %t32 = index.cast %tid : index to i32\n  %tv = vector.splat %t32 : vector<1xi32>")
        e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %by32, %bz32, {', '.join('%' + n for n in ptrs + ints)})")
        e.emit(f"      : (vector<1xi32>, i32, i32, i32, {', '.join(['buffer'] * len(ptrs) + ['i32'] * len(ints))})")
        e.emit("  kernel.return\n}\n")

    for hi in (256, 128, 64, 32):
        for f32 in (False, True):
            emit_dense(20, soa=False, f32=f32, hi=hi)
            emit_dense(20, soa=True, f32=f32, hi=hi)
            emit_dense(16, soa=True, f32=f32, hi=hi)
        emit_dense(16, soa=True, groups=True, hi=hi)
    emit_woa8_inv_rope(e)

    with open(path, "w") as f:
        f.write(e.text())


if __name__ == "__main__":
    main("kernels/htr_w11_dense_f16.loom")
