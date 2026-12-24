import sys, os
import gen_htr_w11_loom as g

def compute_boff(e, r_v, k4, tag):
    if k4 == 8: return e.v_mov(0, f"{tag}bof8")
    if k4 == 4:
        bs = e.tmp(f"{tag}bs4"); bf = e.tmp(f"{tag}bof4")
        e.insn(f"{bs} = v_lshlrev_b32_src0_inline {r_v}, 4")
        e.insn(f"{bf} = v_and_b32_src0_inline {bs}, 31")
        return bf
    if k4 == 5:
        r2 = e.tmp(f"{tag}r2_5"); r5 = e.tmp(f"{tag}r5_5"); bs = e.tmp(f"{tag}bs5")
        c12 = e.v_mov(12, f"{tag}c12_5"); bd = e.tmp(f"{tag}bd5"); bf = e.tmp(f"{tag}bof5")
        e.insn(f"{r2} = v_lshlrev_b32_src0_inline {r_v}, 2")
        e.insn(f"{r5} = v_add_u32 {r2}, {r_v}")
        e.insn(f"{bs} = v_lshlrev_b32_src0_inline {r5}, 2")
        e.insn(f"{bd} = v_sub_nc_u32 {c12}, {bs}")
        e.insn(f"{bf} = v_and_b32_src0_inline {bd}, 31")
        return bf
    if k4 == 6:
        c1 = e.v_mov(1, f"{tag}c1_6"); t = e.tmp(f"{tag}t6")
        tp1 = e.tmp(f"{tag}tp1_6"); tm = e.tmp(f"{tag}tm6"); bf = e.tmp(f"{tag}bof6")
        e.insn(f"{t} = v_and_b32_src0_inline {r_v}, 3")
        e.insn(f"{tp1} = v_add_u32 {t}, {c1}")
        e.insn(f"{tm} = v_and_b32_src0_inline {tp1}, 3")
        e.insn(f"{bf} = v_lshlrev_b32_src0_inline {tm}, 3")
        return bf
    if k4 == 10:
        c_s0 = e.v_mov(0x07060504, f"{tag}cs0_10"); c_st = e.v_mov(0x01010101, f"{tag}cst_10")
        t = e.tmp(f"{tag}t10"); tm = e.tmp(f"{tag}tm10"); bf = e.tmp(f"{tag}bof10")
        e.insn(f"{t} = v_and_b32_src0_inline {r_v}, 3")
        e.insn(f"{tm} = v_mul_lo_u32 {t}, {c_st}")
        e.insn(f"{bf} = v_sub_nc_u32 {c_s0}, {tm}")
        return bf
    raise ValueError(k4)

def load_sv_masks(e, p, buf_name, base_s, lane_v, tag):
    bv = e.tmp(f"{p}sbv{tag}"); lw = e.tmp(f"{p}lw{tag}"); lx4 = e.tmp(f"{p}lx4{tag}")
    ad = e.tmp(f"{p}sad{tag}"); u32 = e.tmp(f"{p}su{tag}"); l8 = e.tmp(f"{p}l8{tag}")
    sh = e.tmp(f"{p}sh{tag}"); v4 = e.tmp(f"{p}v4{tag}")
    e.insn(f"{bv} = v_mov_b32_copy {base_s}")
    e.insn(f"{lw} = v_lshrrev_b32_src0_inline {lane_v}, 3")
    e.insn(f"{lx4} = v_lshlrev_b32_src0_inline {lw}, 2")
    e.insn(f"{ad} = v_add_u32 {bv}, {lx4}")
    e.insn(f"{u32} = global_load_b32_saddr {ad}, {buf_name}")
    e.insn(f"{l8} = v_and_b32_src0_inline {lane_v}, 7")
    e.insn(f"{sh} = v_lshlrev_b32_src0_inline {l8}, 2")
    e.insn(f"{v4} = v_lshrrev_b32 {sh}, {u32}")
    ms = []
    for j in range(4):
        ss = v4 if j == 0 else e.tmp(f"{p}ss{tag}_{j}")
        if j > 0: e.insn(f"{ss} = v_lshrrev_b32_src0_inline {v4}, {j}")
        sb = e.tmp(f"{p}sb{tag}_{j}"); sm = e.tmp(f"{p}sm{tag}_{j}")
        e.insn(f"{sb} = v_and_b32_src0_inline {ss}, 1")
        e.insn(f"{sm} = v_lshlrev_b32_src0_inline {sb}, 31")
        ms.append(sm)
    return ms

def emit_moe_fused_w13w2_small_m(e, name, pfx, m_cap):
    """Single-pass fused W13 + SwiGLU + RHT128 + Per-128 INT8 (LDS XOR) + W2 -> BF16 out (Mode A).
    m_cap = 8  -> LDS = 36,608 B (35.75 KiB, 3 WGs/WGP, 12 w/SIMD)
    m_cap = 16 -> LDS = 56,832 B (55.50 KiB, 2 WGs/WGP,  8 w/SIMD)
    Grid: (max_tier_grp, 1, 1), Block: 512 (16 waves = wn in {0,1} x wm in {0..7}).
    Zero mid_bf16 / mid_i8 DRAM traffic! Preserves {neg_lo=1, neg_hi=1} (#W3-1).
    """
    HOT_MOE_K4 = [4, 5, 6, 8, 10]
    p = pfx
    NB_MID = 18  # 2304 / 128
    OFF_MID = 0
    OFF_SC = NB_MID * m_cap * 128
    OFF_BI = OFF_SC + NB_MID * m_cap * 4
    OFF_U = (OFF_BI + NB_MID * m_cap * 4 + 15) & ~15
    W_BYTES = 16384  # 16 waves x 4 kt x 256 B
    X_BYTES = m_cap * 80
    U_SIZE = max(W_BYTES + X_BYTES, 16512)
    LDS_BYTES = OFF_U + U_SIZE
    assert LDS_BYTES <= 65536, f"LDS overflow: {LDS_BYTES}"

    e.emit(f"// {name} (blk=512, m_cap={m_cap}, LDS={LDS_BYTES} B, OFF_U={OFF_U}, XOR-swizzled mid_i8)")
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(")
    args = [
        "%tid: reg<amdgpu.vgpr>", "%by: reg<amdgpu.sgpr>",
        "%w13_qw: reg<amdgpu.sgpr x2>", "%w13_meta: reg<amdgpu.sgpr x2>",
        "%x_i8: reg<amdgpu.sgpr x2>", "%w13_as: reg<amdgpu.sgpr x2>", "%w13_ab: reg<amdgpu.sgpr x2>",
        "%w13_scales: reg<amdgpu.sgpr x2>", "%w13_sv: reg<amdgpu.sgpr x2>",
        "%w2_qw: reg<amdgpu.sgpr x2>", "%w2_meta: reg<amdgpu.sgpr x2>",
        "%w2_su: reg<amdgpu.sgpr x2>", "%w2_scales: reg<amdgpu.sgpr x2>", "%w2_sv: reg<amdgpu.sgpr x2>",
        "%grp_e: reg<amdgpu.sgpr x2>", "%grp_off: reg<amdgpu.sgpr x2>", "%grp_cnt: reg<amdgpu.sgpr x2>",
        "%sorted_sl: reg<amdgpu.sgpr x2>", "%sorted_tk: reg<amdgpu.sgpr x2>", "%num_grp: reg<amdgpu.sgpr x2>",
        "%out_bf16: reg<amdgpu.sgpr x2>",
        "%N2: reg<amdgpu.sgpr>", "%M2: reg<amdgpu.sgpr>", "%N_in: reg<amdgpu.sgpr>", "%limit_bits: reg<amdgpu.sgpr>",
    ]
    for i, a in enumerate(args):
        e.emit(f"    {a}{'' if i == len(args)-1 else ','}")
    e.emit(") asm {")
    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    qv0 = e.v_mov(0, f"{p}v0")
    ng_v = e.tmp(f"{p}ngv"); ng_s = e.tmp(f"{p}ngs"); g_ok = e.tmp(f"{p}gok")
    e.insn(f"{ng_v} = global_load_b32_saddr {qv0}, %num_grp")
    e.insn(f"{ng_s} = v_readfirstlane_b32 {ng_v}")
    e.insn(f"{g_ok} = s_cmp_lt_u32 %by, {ng_s}")
    e.insn(f"low.cond_br {g_ok}, ^{p}_run, ^{p}_exit : reg<amdgpu.scc>")

    e.label(f"^{p}_run")
    e.insn("%w_v = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn("%w_s = v_readfirstlane_b32 %w_v")
    e.insn("%lane = v_and_b32_src0_inline %tid, 31")
    e.insn("%r = v_and_b32_src0_inline %lane, 15")
    e.insn("%half = v_lshrrev_b32_src0_inline %lane, 4")
    qs = {k: e.s_mov(k, f"{p}s{k}") for k in (0, 1, 2, 3, 4, 5, 7, 8, 10, 13, 30)}

    g_bo = e.tmp(f"{p}gbo"); g_bov = e.tmp(f"{p}gbov")
    e.insn(f"{g_bo} = s_lshl_b32 %by, {qs[2]}")
    e.insn(f"{g_bov} = v_mov_b32_copy {g_bo}")
    eid_v = e.tmp(f"{p}eidv"); off_v = e.tmp(f"{p}offv"); cnt_v = e.tmp(f"{p}cntv")
    eid_s = e.tmp(f"{p}eids"); off_s = e.tmp(f"{p}offs"); cnt_s = e.tmp(f"{p}cnts")
    e.insn(f"{eid_v} = global_load_b32_saddr {g_bov}, %grp_e")
    e.insn(f"{off_v} = global_load_b32_saddr {g_bov}, %grp_off")
    e.insn(f"{cnt_v} = global_load_b32_saddr {g_bov}, %grp_cnt")
    e.insn(f"{eid_s} = v_readfirstlane_b32 {eid_v}")
    e.insn(f"{off_s} = v_readfirstlane_b32 {off_v}")
    e.insn(f"{cnt_s} = v_readfirstlane_b32 {cnt_v}")

    # Wave split: wn = w>>3 (0/1), wm = w&7 (0..7)
    wn_s = e.tmp(f"{p}wns"); wm_s = e.tmp(f"{p}wms")
    e.insn(f"{wn_s} = s_lshr_b32 %w_s, {qs[3]}")
    e.insn(f"{wm_s} = s_and_b32 %w_s, {qs[7]}")

    def load_meta(meta_buf, tag):
        m_bo = e.tmp(f"{p}mbo{tag}"); m_bov = e.tmp(f"{p}mbov{tag}")
        e.insn(f"{m_bo} = s_lshl_b32 {eid_s}, {qs[4]}")
        e.insn(f"{m_bov} = v_mov_b32_copy {m_bo}")
        wl = e.tmp(f"{p}wl{tag}"); wh = e.tmp(f"{p}wh{tag}"); il = e.tmp(f"{p}il{tag}")
        wls = e.tmp(f"{p}wls{tag}"); whs = e.tmp(f"{p}whs{tag}"); ils = e.tmp(f"{p}ils{tag}"); k4s = e.tmp(f"{p}k4s{tag}")
        e.insn(f"{wl} = global_load_b32_saddr {m_bov}, {meta_buf}")
        e.insn(f"{wh} = global_load_b32_saddr {m_bov}, {meta_buf} {{offset = 4}}")
        e.insn(f"{il} = global_load_b32_saddr {m_bov}, {meta_buf} {{offset = 8}}")
        e.insn(f"{wls} = v_readfirstlane_b32 {wl}"); e.insn(f"{whs} = v_readfirstlane_b32 {wh}")
        e.insn(f"{ils} = v_readfirstlane_b32 {il}")
        e.insn(f"{k4s} = s_and_b32 {ils}, {e.s_mov(0xFF, f'{p}ff{tag}')}")
        bl = e.tmp(f"{p}bl{tag}"); bh0 = e.tmp(f"{p}bh0{tag}"); bh1 = e.tmp(f"{p}bh1{tag}"); bh = e.tmp(f"{p}bh{tag}")
        e.insn(f"{bl} = s_lshl_b32 {wls}, {qs[2]}")
        e.insn(f"{bh0} = s_lshr_b32 {wls}, {qs[30]}")
        e.insn(f"{bh1} = s_lshl_b32 {whs}, {qs[2]}")
        e.insn(f"{bh} = s_or_b32 {bh0}, {bh1}")
        return bl, bh, k4s

    b13_lo, b13_hi, k4_13 = load_meta("%w13_meta", "13")
    b2_lo, b2_hi, k4_2 = load_meta("%w2_meta", "2")
    w13_exp_ptr = e.ptr_add_s_u64("%w13_qw", b13_lo, b13_hi)
    w2_exp_ptr = e.ptr_add_s_u64("%w2_qw", b2_lo, b2_hi)

    cm1_s = e.tmp(f"{p}cm1"); cm1_v = e.tmp(f"{p}cm1v"); off_sv = e.tmp(f"{p}offsv")
    e.insn(f"{cm1_s} = s_sub_u32 {cnt_s}, {qs[1]}")
    e.insn(f"{cm1_v} = v_mov_b32_copy {cm1_s}")
    e.insn(f"{off_sv} = v_mov_b32_copy {off_s}")

    # Cooperative X_i8 address for m_cap tokens (m_cap * 4 threads active: m8 -> 32 thr = w0, m16 -> 64 thr = w0..1)
    t_loc = e.tmp(f"{p}tloc"); k_vec = e.tmp(f"{p}kvec"); k_b16 = e.tmp(f"{p}kb16")
    t_cl = e.tmp(f"{p}tcl"); oi_x = e.tmp(f"{p}oix"); ob_x = e.tmp(f"{p}obx")
    tk_x = e.tmp(f"{p}tkx"); nin_v = e.v_mov_copy("%N_in", f"{p}ninv"); xr_x = e.tmp(f"{p}xrx"); xcoop = e.tmp(f"{p}xc")
    e.insn(f"{t_loc} = v_lshrrev_b32_src0_inline %tid, 2")
    e.insn(f"{k_vec} = v_and_b32_src0_inline %tid, 3")
    e.insn(f"{k_b16} = v_lshlrev_b32_src0_inline {k_vec}, 4")
    e.insn(f"{t_cl} = v_min_u32 {t_loc}, {cm1_v}")
    e.insn(f"{oi_x} = v_add_u32 {off_sv}, {t_cl}")
    e.insn(f"{ob_x} = v_lshlrev_b32_src0_inline {oi_x}, 2")
    e.insn(f"{tk_x} = global_load_b32_saddr {ob_x}, %sorted_tk")
    e.insn(f"{xr_x} = v_mul_lo_u32 {tk_x}, {nin_v}")
    e.insn(f"{xcoop} = v_add_u32 {xr_x}, {k_b16}")

    # Union LDS bases (W: OFF_U + w_s*1024, X: OFF_U + 16384 + t_loc*80 + k_vec*16)
    s_offu = e.s_mov(OFF_U, f"{p}soffu"); c_offu = e.v_mov(OFF_U, f"{p}coffu")
    c_offux = e.v_mov(OFF_U + W_BYTES, f"{p}coffux"); c_80 = e.v_mov(80, f"{p}c80")
    w1k_s = e.tmp(f"{p}w1ks"); w1k_v = e.tmp(f"{p}w1kv"); rx16 = e.tmp(f"{p}rx16"); hx256 = e.tmp(f"{p}hx256")
    u_base = e.tmp(f"{p}ub"); rdw_a = e.tmp(f"{p}rdwa"); rdw_l = e.tmp(f"{p}rdwl"); wrw_l = e.tmp(f"{p}wrwl")
    e.insn(f"{u_base} = v_add_u32 %lds_base, {c_offu}")
    e.insn(f"{w1k_s} = s_lshl_b32 %w_s, {qs[10]}"); e.insn(f"{w1k_v} = v_mov_b32_copy {w1k_s}")
    e.insn(f"{rx16} = v_lshlrev_b32_src0_inline %r, 4"); e.insn(f"{hx256} = v_lshlrev_b32_src0_inline %half, 8")
    e.insn(f"{rdw_a} = v_add_u32 {u_base}, {w1k_v}"); e.insn(f"{rdw_l} = v_add_u32 {rdw_a}, {rx16}")
    e.insn(f"{wrw_l} = v_add_u32 {rdw_l}, {hx256}")
    ux_base = e.tmp(f"{p}uxb"); xw0 = e.tmp(f"{p}xw0"); xw1 = e.tmp(f"{p}xw1"); xwr_l = e.tmp(f"{p}xwr")
    xrd0 = e.tmp(f"{p}xrd0"); xrd_l = e.tmp(f"{p}xrdl")
    e.insn(f"{ux_base} = v_add_u32 %lds_base, {c_offux}")
    e.insn(f"{xw0} = v_mul_lo_u32 {t_loc}, {c_80}"); e.insn(f"{xw1} = v_add_u32 {xw0}, {k_b16}")
    e.insn(f"{xwr_l} = v_add_u32 {ux_base}, {xw1}")
    e.insn(f"{xrd0} = v_mul_lo_u32 %r, {c_80}"); e.insn(f"{xrd_l} = v_add_u32 {ux_base}, {xrd0}")

    # Epilogue staging inside UNION (wn*8256 + half*516 + (wm*16+r)*4)
    s_516 = e.s_mov(516, f"{p}s516"); s_8256 = e.s_mov(8256, f"{p}s8256"); c_516 = e.v_mov(516, f"{p}c516")
    ewn_s = e.tmp(f"{p}ewns"); ewn_v = e.tmp(f"{p}ewnv"); ewm_s = e.tmp(f"{p}ewms"); ewm_v = e.tmp(f"{p}ewmv")
    emh = e.tmp(f"{p}emh"); emhb = e.tmp(f"{p}emhb"); eh516 = e.tmp(f"{p}eh516")
    elw0 = e.tmp(f"{p}elw0"); elw1 = e.tmp(f"{p}elw1"); elwr = e.tmp(f"{p}elwr")
    e.insn(f"{ewn_s} = s_mul_i32 {wn_s}, {s_8256}"); e.insn(f"{ewn_v} = v_mov_b32_copy {ewn_s}")
    e.insn(f"{ewm_s} = s_lshl_b32 {wm_s}, {qs[4]}"); e.insn(f"{ewm_v} = v_mov_b32_copy {ewm_s}")
    e.insn(f"{emh} = v_add_u32 {ewm_v}, %r"); e.insn(f"{emhb} = v_lshlrev_b32_src0_inline {emh}, 2")
    e.insn(f"{eh516} = v_mul_lo_u32 %half, {c_516}")
    e.insn(f"{elw0} = v_add_u32 {u_base}, {ewn_v}"); e.insn(f"{elw1} = v_add_u32 {elw0}, {eh516}")
    e.insn(f"{elwr} = v_add_u32 {elw1}, {emhb}")
    # Epilogue read: wave w_s reads token w_s (for Phase 1 w_s < cnt)
    ewrd_s = e.tmp(f"{p}ewrds"); ewrd_v = e.tmp(f"{p}ewrdv"); lx16_e = e.tmp(f"{p}lx16e")
    elrd0 = e.tmp(f"{p}elrd0"); elrd = e.tmp(f"{p}elrd")
    e.insn(f"{ewrd_s} = s_mul_i32 %w_s, {s_516}"); e.insn(f"{ewrd_v} = v_mov_b32_copy {ewrd_s}")
    e.insn(f"{lx16_e} = v_lshlrev_b32_src0_inline %lane, 4")
    e.insn(f"{elrd0} = v_add_u32 {u_base}, {ewrd_v}"); e.insn(f"{elrd} = v_add_u32 {elrd0}, {lx16_e}")

    # Precompute Phase-1 mid_i8 XOR write base: ((lane>>2) ^ (w_s&7)) * 16 + (lane&3)*4 + w_s*128
    mid_q_ch = e.tmp(f"{p}mqch"); mid_w7 = e.tmp(f"{p}mw7"); mid_w7v = e.tmp(f"{p}mw7v")
    mid_cx = e.tmp(f"{p}mcx"); mid_cxb = e.tmp(f"{p}mcxb"); mid_b4 = e.tmp(f"{p}mb4")
    mid_b4b = e.tmp(f"{p}mb4b"); mid_w128s = e.tmp(f"{p}mw128s"); mid_w128v = e.tmp(f"{p}mw128v")
    mid_wr0 = e.tmp(f"{p}mwr0"); mid_wr1 = e.tmp(f"{p}mwr1"); mid_wr_base = e.tmp(f"{p}mwrb")
    e.insn(f"{mid_q_ch} = v_lshrrev_b32_src0_inline %lane, 2")
    e.insn(f"{mid_w7} = s_and_b32 %w_s, {qs[7]}"); e.insn(f"{mid_w7v} = v_mov_b32_copy {mid_w7}")
    e.insn(f"{mid_cx} = v_xor_b32 {mid_q_ch}, {mid_w7v}")
    e.insn(f"{mid_cxb} = v_lshlrev_b32_src0_inline {mid_cx}, 4")
    e.insn(f"{mid_b4} = v_and_b32_src0_inline %lane, 3"); e.insn(f"{mid_b4b} = v_lshlrev_b32_src0_inline {mid_b4}, 2")
    e.insn(f"{mid_w128s} = s_lshl_b32 %w_s, {qs[7]}"); e.insn(f"{mid_w128v} = v_mov_b32_copy {mid_w128s}")
    e.insn(f"{mid_wr0} = v_add_u32 %lds_base, {mid_w128v}")
    e.insn(f"{mid_wr1} = v_add_u32 {mid_wr0}, {mid_cxb}")
    e.insn(f"{mid_wr_base} = v_add_u32 {mid_wr1}, {mid_b4b}")

    # Phase-2 mid_i8 XOR read base for token %r: r*128 + ((kt ^ (r&7)) * 16)
    r7 = e.tmp(f"{p}r7"); r128 = e.tmp(f"{p}r128"); mid_rd_row = e.tmp(f"{p}mrdr")
    e.insn(f"{r7} = v_and_b32_src0_inline %r, 7")
    e.insn(f"{r128} = v_lshlrev_b32_src0_inline %r, 7")
    e.insn(f"{mid_rd_row} = v_add_u32 %lds_base, {r128}")

    nt_in = e.tmp(f"{p}ntin"); e.insn(f"{nt_in} = s_lshr_b32 %N_in, {qs[4]}")
    nt_w2 = e.tmp(f"{p}ntw2"); e.insn(f"{nt_w2} = s_lshr_b32 %N2, {qs[4]}")
    nb_mid_s = e.tmp(f"{p}nbm"); e.insn(f"{nb_mid_s} = s_lshr_b32 %N2, {qs[7]}")
    nb_m2_s = e.tmp(f"{p}nbm2"); e.insn(f"{nb_m2_s} = s_lshr_b32 %M2, {qs[8]}")  # M2/256 = 20
    is_xld = e.tmp(f"{p}ixld"); e.insn(f"{is_xld} = s_cmp_lt_u32 %w_s, {e.s_mov(m_cap // 8, f'{p}sxlw')}")
    is_tact = e.tmp(f"{p}itact"); e.insn(f"{is_tact} = s_cmp_lt_u32 %w_s, {cnt_s}")
    c16_q = e.v_mov(16, f"{p}c16q"); lxor16 = e.tmp(f"{p}lxo16"); lxa16 = e.tmp(f"{p}lxa16")
    e.insn(f"{lxor16} = v_xor_b32 %lane, {c16_q}"); e.insn(f"{lxa16} = v_lshlrev_b32_src0_inline {lxor16}, 2")

    # Reusable ascale/abias loads for Phase 1 token rows (m_cap=8 -> j=0..3, m_cap=16 -> j=0..7)
    n_j = m_cap // 2
    p1_asc = []; p1_abi = []
    for j in range(n_j):
        tl = e.tmp(f"{p}p1tl_{j}"); tcc = e.tmp(f"{p}p1tcc_{j}"); oi_ = e.tmp(f"{p}p1oi_{j}"); ob_ = e.tmp(f"{p}p1ob_{j}")
        tk = e.tmp(f"{p}p1tk_{j}"); mb = e.tmp(f"{p}p1mb_{j}"); asc = e.tmp(f"{p}p1as_{j}"); abi = e.tmp(f"{p}p1ab_{j}")
        e.insn(f"{tl} = v_add_u32 %half, {e.v_mov(2*j, f'{p}p12j_{j}')}")
        e.insn(f"{tcc} = v_min_u32 {tl}, {cm1_v}")
        e.insn(f"{oi_} = v_add_u32 {off_sv}, {tcc}")
        e.insn(f"{ob_} = v_lshlrev_b32_src0_inline {oi_}, 2")
        e.insn(f"{tk} = global_load_b32_saddr {ob_}, %sorted_tk")
        e.insn(f"{mb} = v_lshlrev_b32_src0_inline {tk}, 2")
        e.insn(f"{asc} = global_load_b32_saddr {mb}, %w13_as")
        e.insn(f"{abi} = global_load_b32_saddr {mb}, %w13_ab")
        p1_asc.append(asc); p1_abi.append(abi)

    # Helper: run 1 K64 step inside a single-k4 loop (W13 Phase 1)
    # ===================== PHASE 1: b = 0..17 -> mid_i8[b] + mid_sc[b] + mid_bi[b] in LDS =====================
    s_b_mid_str = e.s_mov(m_cap * 128, f"{p}smstr")
    s_b_sc_str = e.s_mov(m_cap * 4, f"{p}sscstr")
    s_off_sc = e.s_mov(OFF_SC, f"{p}soffsc"); s_off_bi = e.s_mov(OFF_BI, f"{p}soffbi")

    def emit_phase1_for_k4(k4):
        lp = f"{p}p1k{k4}"
        W = 2 * k4; mask_l = 7 if (W & 3) == 0 else 15
        boff = compute_boff(e, "%r", k4, f"{lp}bof_")
        e.insn(f"low.br ^{lp}_bl({qs[0]}: reg<amdgpu.sgpr>)")
        e.label(f"^{lp}_bl(%{lp}b: reg<amdgpu.sgpr>)")
        bok = e.tmp(f"{lp}bok"); e.insn(f"{bok} = s_cmp_lt_u32 %{lp}b, {nb_mid_s}")
        e.insn(f"low.cond_br {bok}, ^{lp}_bb, ^{lp}_bd : reg<amdgpu.scc>")
        e.label(f"^{lp}_bb")
        # w_mt = (wn*nb_mid + b)*8 + wm
        wnb = e.tmp(f"{lp}wnb"); ebx = e.tmp(f"{lp}ebx"); wgmt = e.tmp(f"{lp}wgmt"); wmt = e.tmp(f"{lp}wmt")
        e.insn(f"{wnb} = s_mul_i32 {wn_s}, {nb_mid_s}")
        e.insn(f"{ebx} = s_add_u32 {wnb}, %{lp}b")
        e.insn(f"{wgmt} = s_lshl_b32 {ebx}, {qs[3]}")
        e.insn(f"{wmt} = s_add_u32 {wgmt}, {wm_s}")
        qpk = e.soa_mg_base(e, w13_exp_ptr, wmt, nt_in, W, f"{lp}smg")
        zv_p = e.v_mov(0, f"{lp}zvp"); z8 = e.tmp(f"{lp}z8")
        e.insn(f"{z8} = concat({zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>")
        e.insn(f"low.br ^{lp}_kl({qs[0]}: reg<amdgpu.sgpr>, {xcoop}: reg<amdgpu.vgpr>, {z8}: reg<amdgpu.vgpr x8>)")
        e.label(f"^{lp}_kl(%{lp}kg: reg<amdgpu.sgpr>, %{lp}xa: reg<amdgpu.vgpr>, %{lp}ac: reg<amdgpu.vgpr x8>)")
        kok = e.tmp(f"{lp}kok"); e.insn(f"{kok} = s_cmp_lt_u32 %{lp}kg, {nt_in}")
        e.insn(f"low.cond_br {kok}, ^{lp}_kb, ^{lp}_kd : reg<amdgpu.scc>")
        e.label(f"^{lp}_kb")
        e.insn("low.schedule.phase")
        lo_s = e.tmp(f"{lp}lo"); lo_v = e.tmp(f"{lp}lov"); ks0 = e.tmp(f"{lp}ks0"); ks1 = e.tmp(f"{lp}ks1"); h2 = e.tmp(f"{lp}h2")
        e.insn(f"{lo_s} = s_and_b32 %{lp}kg, {e.s_mov(mask_l, f'{lp}km')}")
        e.insn(f"{lo_v} = v_mov_b32_copy {lo_s}")
        e.insn(f"{ks0} = v_or_b32 %half, {lo_v}")
        e.insn(f"{h2} = v_or_b32 %half, {e.v_mov(2, f'{lp}c2')}")
        e.insn(f"{ks1} = v_or_b32 {h2}, {lo_v}")
        rw0 = e.load_soa_row_states_k4_words(qpk, ks0, "%r", k4, f"{lp}sr0_", nt=True, kg_s=f"%{lp}kg")
        rw1 = e.load_soa_row_states_k4_words(qpk, ks1, "%r", k4, f"{lp}sr1_", nt=True, kg_s=f"%{lp}kg")
        rw0 = rw0[0] if isinstance(rw0, tuple) else rw0
        rw1 = rw1[0] if isinstance(rw1, tuple) else rw1
        e.insn(f"low.cond_br {is_xld}, ^{lp}_xl, ^{lp}_xd : reg<amdgpu.scc>")
        e.label(f"^{lp}_xl")
        xv = e.tmp(f"{lp}xv"); e.insn(f"{xv} = global_load_b128_saddr %{lp}xa, %x_i8")
        e.insn(f"ds_write_b128 {xwr_l}, {xv}")
        e.insn(f"low.br ^{lp}_xd")
        e.label(f"^{lp}_xd")
        e.insn("low.schedule.phase")
        zv = e.v_mov(0, f"{lp}zv"); ga = e.v_mov(g.GEN_A, f"{lp}ga"); gb = e.v_mov(g.GEN_B, f"{lp}gb")
        bu8 = e.v_mov(g.IU8_SAD_BIAS, f"{lp}bu8"); s6420 = e.v_mov(g.IU8_SEL_6420, f"{lp}s6420")
        m16 = e.v_mov(0xFFFF, f"{lp}m16"); c32 = e.v_mov(32, f"{lp}c32")
        st0 = e.finish_row_states_k4(rw0, boff, k4, m16, zv, c32)
        u0 = e.emit_rdna24_decode_u8x16(st0, ga, gb, zv, bu8, s6420)
        q0 = e.tmp(f"{lp}q0"); e.insn(f"{q0} = concat({u0[0]}, {u0[1]}, {u0[2]}, {u0[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"ds_write_b128 {wrw_l}, {q0}")
        if k4 == 10: e.insn("low.schedule.phase")
        st1 = e.finish_row_states_k4(rw1, boff, k4, m16, zv, c32)
        u1 = e.emit_rdna24_decode_u8x16(st1, ga, gb, zv, bu8, s6420)
        q1 = e.tmp(f"{lp}q1"); e.insn(f"{q1} = concat({u1[0]}, {u1[1]}, {u1[2]}, {u1[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
        e.insn(f"ds_write_b128 {wrw_l}, {q1} {{offset = 512}}")
        e.insn("s_barrier")
        e.insn("low.schedule.phase")
        ac_c = f"%{lp}ac"
        for kt_i in range(4):
            bf = e.tmp(f"{lp}bf_{kt_i}"); af = e.tmp(f"{lp}af_{kt_i}"); ao = e.tmp(f"{lp}ao_{kt_i}")
            wof = f" {{offset = {kt_i * 256}}}" if kt_i else ""
            xof = f" {{offset = {kt_i * 16}}}" if kt_i else ""
            e.insn(f"{bf} = ds_read_b128 {rdw_l}{wof}")
            e.insn(f"{af} = ds_read_b128 {xrd_l}{xof}")
            e.insn(f"{ao} = v_wmma_i32_16x16x16_iu8 {af}, {bf}, {ac_c} {{neg_lo = 1, neg_hi = 1}}")
            ac_c = ao
        e.insn("s_barrier")
        kgn = e.tmp(f"{lp}kgn"); xan = e.tmp(f"{lp}xan")
        e.insn(f"{kgn} = s_add_u32 %{lp}kg, {qs[4]}"); e.insn(f"{xan} = v_add_u32 %{lp}xa, {e.v_mov(64, f'{lp}c64')}")
        e.insn(f"low.br ^{lp}_kl({kgn}: reg<amdgpu.sgpr>, {xan}: reg<amdgpu.vgpr>, {ac_c}: reg<amdgpu.vgpr x8>)")

        # Epilogue of block b: scale + write UNION -> FWHT128 -> sv -> SwiGLU -> w2.su -> FWHT128 -> per-128 i8 -> XOR LDS!
        e.label(f"^{lp}_kd")
        e.insn("low.schedule.phase")
        sc_rb = e.tmp(f"{lp}scrb"); sc_eo = e.tmp(f"{lp}sceo"); bx256 = e.tmp(f"{lp}bx256"); wm32 = e.tmp(f"{lp}wm32")
        sc_b0 = e.tmp(f"{lp}scb0"); sc_b1 = e.tmp(f"{lp}scb1"); sc_bv = e.tmp(f"{lp}scbv")
        r_sh1 = e.tmp(f"{lp}rsh1"); r_b4 = e.tmp(f"{lp}rb4"); sc_ad = e.tmp(f"{lp}scad")
        e.insn(f"{sc_rb} = s_lshl_b32 %N2, {qs[2]}"); e.insn(f"{sc_eo} = s_mul_i32 {eid_s}, {sc_rb}")
        e.insn(f"{bx256} = s_lshl_b32 {ebx}, {qs[8]}"); e.insn(f"{wm32} = s_lshl_b32 {wm_s}, {qs[5]}")
        e.insn(f"{sc_b0} = s_add_u32 {sc_eo}, {bx256}"); e.insn(f"{sc_b1} = s_add_u32 {sc_b0}, {wm32}")
        e.insn(f"{sc_bv} = v_mov_b32_copy {sc_b1}")
        e.insn(f"{r_sh1} = v_lshrrev_b32_src0_inline %r, 1"); e.insn(f"{r_b4} = v_lshlrev_b32_src0_inline {r_sh1}, 2")
        e.insn(f"{sc_ad} = v_add_u32 {sc_bv}, {r_b4}")
        sc_u = e.tmp(f"{lp}scu"); sc_lo = e.tmp(f"{lp}sclo"); sc_hi = e.tmp(f"{lp}schi")
        r_odd = e.tmp(f"{lp}rodd"); is_odd = e.tmp(f"{lp}iodd"); sc_m = e.tmp(f"{lp}scm")
        e.insn(f"{sc_u} = global_load_b32_saddr {sc_ad}, %w13_scales")
        e.insn(f"{sc_lo} = v_cvt_f32_f16 {sc_u}"); e.insn(f"{sc_hi} = v_cvt_f32_f16_input_high {sc_u}")
        e.insn(f"{r_odd} = v_and_b32_src0_inline %r, 1"); e.insn(f"{is_odd} = v_cmp_ne_i32 {r_odd}, {qv0}")
        e.insn(f"{sc_m} = v_cndmask_b32 {sc_lo}, {sc_hi}, {is_odd}")
        for j in range(n_j):
            ev = e.tmp(f"{lp}ev_{j}"); fv = e.tmp(f"{lp}fv_{j}"); dv = e.tmp(f"{lp}dv_{j}")
            s1v = e.tmp(f"{lp}s1v_{j}"); ov = e.tmp(f"{lp}ov_{j}")
            e.insn(f"{ev} = slice %{lp}ac[{j}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{fv} = v_cvt_f32_i32 {ev}"); e.insn(f"{dv} = v_add_f32 {fv}, {p1_abi[j]}")
            e.insn(f"{s1v} = v_mul_f32 {dv}, {p1_asc[j]}"); e.insn(f"{ov} = v_mul_f32 {s1v}, {sc_m}")
            of = f" {{offset = {j * 1032}}}" if j else ""
            e.insn(f"ds_write_b32 {elwr}, {ov}{of}")
        e.insn("s_barrier")
        e.insn(f"low.cond_br {is_tact}, ^{lp}_ed, ^{lp}_ex : reg<amdgpu.scc>")
        e.label(f"^{lp}_ed")
        yr1_v = e.tmp(f"{lp}yr1v"); e.insn(f"{yr1_v} = ds_read_b128 {elrd}")
        yr1 = [e.tmp(f"{lp}yr1_{j}") for j in range(4)]
        for j in range(4): e.insn(f"{yr1[j]} = slice {yr1_v}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        hf1 = e.fwht128_wave4(yr1, "%lane")
        sv_rb = e.tmp(f"{lp}svrb"); sv_eo = e.tmp(f"{lp}sveo"); bx16 = e.tmp(f"{lp}bx16")
        bx3 = e.tmp(f"{lp}bx3"); bx3_16 = e.tmp(f"{lp}bx316"); sv1_b0 = e.tmp(f"{lp}sv1b0"); sv3_b0 = e.tmp(f"{lp}sv3b0")
        e.insn(f"{sv_rb} = s_lshr_b32 %N2, {qs[2]}"); e.insn(f"{sv_eo} = s_mul_i32 {eid_s}, {sv_rb}")
        e.insn(f"{bx16} = s_lshl_b32 %{lp}b, {qs[4]}"); e.insn(f"{bx3} = s_add_u32 %{lp}b, {nb_mid_s}")
        e.insn(f"{bx3_16} = s_lshl_b32 {bx3}, {qs[4]}")
        e.insn(f"{sv1_b0} = s_add_u32 {sv_eo}, {bx16}"); e.insn(f"{sv3_b0} = s_add_u32 {sv_eo}, {bx3_16}")
        sm1 = load_sv_masks(e, lp, "%w13_sv", sv1_b0, "%lane", "1")
        c_inv = e.v_mov(g.U32_CBSCALE_INV_SQRT128, f"{lp}cinv")
        g_vals = []
        for j in range(4):
            sc1 = e.tmp(f"{lp}sc1_{j}"); gv = e.tmp(f"{lp}gv_{j}")
            e.insn(f"{sc1} = v_mul_f32 {hf1[j]}, {c_inv}"); e.insn(f"{gv} = v_xor_b32 {sc1}, {sm1[j]}")
            g_vals.append(gv)
        yr3_v = e.tmp(f"{lp}yr3v"); e.insn(f"{yr3_v} = ds_read_b128 {elrd} {{offset = 8256}}")
        yr3 = [e.tmp(f"{lp}yr3_{j}") for j in range(4)]
        for j in range(4): e.insn(f"{yr3[j]} = slice {yr3_v}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        hf3 = e.fwht128_wave4(yr3, "%lane")
        sm3 = load_sv_masks(e, lp, "%w13_sv", sv3_b0, "%lane", "3")
        c_lim = e.v_mov_copy("%limit_bits", f"{lp}clim")
        c_nlim = e.tmp(f"{lp}cnlim"); e.insn(f"{c_nlim} = v_xor_b32 {c_lim}, {e.v_mov(0x80000000, f'{lp}csgn')}")
        c_1f = e.v_mov(g.f32_u32(1.0), f"{lp}c1f"); c_nlog2e = e.v_mov(g.U32_NEG_LOG2E, f"{lp}nl2e")
        mid_vals = []
        for j in range(4):
            sc3 = e.tmp(f"{lp}sc3_{j}"); uv = e.tmp(f"{lp}uv_{j}"); gc = e.tmp(f"{lp}gc_{j}")
            uc0 = e.tmp(f"{lp}uc0_{j}"); uc = e.tmp(f"{lp}uc_{j}"); exb = e.tmp(f"{lp}exb_{j}")
            exv = e.tmp(f"{lp}exv_{j}"); den = e.tmp(f"{lp}den_{j}"); rcp = e.tmp(f"{lp}rcp_{j}")
            gl = e.tmp(f"{lp}gl_{j}"); mv = e.tmp(f"{lp}mv_{j}")
            e.insn(f"{sc3} = v_mul_f32 {hf3[j]}, {c_inv}"); e.insn(f"{uv} = v_xor_b32 {sc3}, {sm3[j]}")
            e.insn(f"{gc} = v_min_f32 {g_vals[j]}, {c_lim}")
            e.insn(f"{uc0} = v_max_f32 {uv}, {c_nlim}"); e.insn(f"{uc} = v_min_f32 {uc0}, {c_lim}")
            e.insn(f"{exb} = v_mul_f32 {gc}, {c_nlog2e}"); e.insn(f"{exv} = v_exp_f32 {exb}")
            e.insn(f"{den} = v_add_f32 {c_1f}, {exv}"); e.insn(f"{rcp} = v_rcp_f32 {den}")
            e.insn(f"{gl} = v_mul_f32 {gc}, {rcp}"); e.insn(f"{mv} = v_mul_f32 {gl}, {uc}")
            mid_vals.append(mv)
        su_rb = e.tmp(f"{lp}surb"); su_eo = e.tmp(f"{lp}sueo"); su_b0 = e.tmp(f"{lp}sub0")
        e.insn(f"{su_rb} = s_lshr_b32 %N2, {qs[3]}"); e.insn(f"{su_eo} = s_mul_i32 {eid_s}, {su_rb}")
        e.insn(f"{su_b0} = s_add_u32 {su_eo}, {bx16}")
        sum_ms = load_sv_masks(e, lp, "%w2_su", su_b0, "%lane", "su")
        xm = []
        for j in range(4):
            xv_m = e.tmp(f"{lp}xm_{j}"); e.insn(f"{xv_m} = v_xor_b32 {mid_vals[j]}, {sum_ms[j]}"); xm.append(xv_m)
        hf = e.fwht128_wave4(xm, "%lane")
        # In-register per-128 INT8 quant -> XOR-swizzled LDS mid_i8[b][w_s] + mid_sc[b][w_s] + mid_bi[b][w_s]!
        c_abs = e.v_mov(g.U32_C_ABS, f"{lp}qabs"); c_eps = e.v_mov(g.U32_C_EPS_RAW, f"{lp}qeps")
        c_127 = e.v_mov(g.U32_C_127, f"{lp}q127"); c_m127 = e.v_mov(g.U32_C_M127, f"{lp}qm127")
        c_4_127 = e.v_mov(g.U32_C_4_127_INV128, f"{lp}q4127"); c_m127_625 = e.v_mov(g.U32_C_M127_625, f"{lp}qm1276")
        sel_04 = e.v_mov(g.IU8_SEL_04, f"{lp}qs04"); sel_5410 = e.v_mov(g.IU8_SEL_5410, f"{lp}qs5410")
        am = qv0
        for j in range(4):
            af_q = e.tmp(f"{lp}qaf_{j}"); amn = e.tmp(f"{lp}qam_{j}")
            e.insn(f"{af_q} = v_and_b32 {hf[j]}, {c_abs}"); e.insn(f"{amn} = v_max_f32 {am}, {af_q}")
            am = amn
        wmax = e.emit_wave_reduce_max_f32(am, lxa16)
        am_c = e.tmp(f"{lp}qamc"); inv_am = e.tmp(f"{lp}qinvam"); inv_s = e.tmp(f"{lp}qinvs")
        e.insn(f"{am_c} = v_max_f32 {wmax}, {c_eps}"); e.insn(f"{inv_am} = v_rcp_f32 {am_c}")
        e.insn(f"{inv_s} = v_mul_f32 {c_127}, {inv_am}")
        pk0, sa = e.emit_quant4_i8(hf, inv_s, c_127, c_m127, sel_04, sel_5410, qv0)
        b_m_s = e.tmp(f"{lp}bms"); b_m_v = e.tmp(f"{lp}bmv"); mwr = e.tmp(f"{lp}mwr")
        e.insn(f"{b_m_s} = s_mul_i32 %{lp}b, {s_b_mid_str}"); e.insn(f"{b_m_v} = v_mov_b32_copy {b_m_s}")
        e.insn(f"{mwr} = v_add_u32 {mid_wr_base}, {b_m_v}")
        e.insn(f"ds_write_b32 {mwr}, {pk0}")
        wsum = e.emit_wave_reduce_sum_i32(sa, lxa16)
        ts_f = e.tmp(f"{lp}qtsf"); abi_v = e.tmp(f"{lp}qabi"); asc_v = e.tmp(f"{lp}qasc")
        e.insn(f"{ts_f} = v_cvt_f32_i32 {wsum}")
        e.insn(f"{abi_v} = v_mul_f32 {ts_f}, {c_m127_625}")
        e.insn(f"{asc_v} = v_mul_f32 {am_c}, {c_4_127}")
        bs_s = e.tmp(f"{lp}bss"); w4_s = e.tmp(f"{lp}w4s"); bsw_s = e.tmp(f"{lp}bsws")
        sc_as = e.tmp(f"{lp}scas"); bi_as = e.tmp(f"{lp}bias")
        sc_av = e.tmp(f"{lp}scav"); bi_av = e.tmp(f"{lp}biav")
        sc_ad = e.tmp(f"{lp}scad"); bi_ad = e.tmp(f"{lp}biad")
        e.insn(f"{bs_s} = s_mul_i32 %{lp}b, {s_b_sc_str}"); e.insn(f"{w4_s} = s_lshl_b32 %w_s, {qs[2]}")
        e.insn(f"{bsw_s} = s_add_u32 {bs_s}, {w4_s}")
        e.insn(f"{sc_as} = s_add_u32 {s_off_sc}, {bsw_s}"); e.insn(f"{bi_as} = s_add_u32 {s_off_bi}, {bsw_s}")
        e.insn(f"{sc_av} = v_mov_b32_copy {sc_as}"); e.insn(f"{bi_av} = v_mov_b32_copy {bi_as}")
        e.insn(f"{sc_ad} = v_add_u32 %lds_base, {sc_av}"); e.insn(f"{bi_ad} = v_add_u32 %lds_base, {bi_av}")
        e.insn(f"ds_write_b32 {sc_ad}, {asc_v}")
        e.insn(f"ds_write_b32 {bi_ad}, {abi_v}")
        e.insn(f"low.br ^{lp}_ex")
        e.label(f"^{lp}_ex")
        e.insn("s_barrier")
        bn = e.tmp(f"{lp}bn"); e.insn(f"{bn} = s_add_u32 %{lp}b, {qs[1]}")
        e.insn(f"low.br ^{lp}_bl({bn}: reg<amdgpu.sgpr>)")
        e.label(f"^{lp}_bd")
        e.insn(f"low.br ^{p}_p2")

    for k4 in HOT_MOE_K4:
        ik = e.tmp(f"{p}p1ik{k4}")
        e.insn(f"{ik} = s_cmp_eq_i32 {k4_13}, {e.s_mov(k4, f'{p}p1sk{k4}')}")
        e.insn(f"low.cond_br {ik}, ^{p}p1_k{k4}, ^{p}p1_nx{k4} : reg<amdgpu.scc>")
        e.label(f"^{p}p1_k{k4}")
        emit_phase1_for_k4(k4)
        e.label(f"^{p}p1_nx{k4}")
    e.insn(f"low.br ^{p}_exit")

    # ===================== PHASE 2: W2 reading XOR-swizzled mid_i8 directly from LDS! =====================
    e.label(f"^{p}_p2")
    e.insn("s_barrier")

    def emit_phase2_for_k4(k4):
        lp = f"{p}p2k{k4}"
        W = 2 * k4; mask_l = 7 if (W & 3) == 0 else 15
        boff = compute_boff(e, "%r", k4, f"{lp}bof_")
        e.insn(f"low.br ^{lp}_ml({qs[0]}: reg<amdgpu.sgpr>)")
        e.label(f"^{lp}_ml(%{lp}mb: reg<amdgpu.sgpr>)")
        mok = e.tmp(f"{lp}mok"); e.insn(f"{mok} = s_cmp_lt_u32 %{lp}mb, {nb_m2_s}")
        e.insn(f"low.cond_br {mok}, ^{lp}_mb, ^{lp}_md : reg<amdgpu.scc>")
        e.label(f"^{lp}_mb")
        # 2 blocks of 128 output rows per iter: ebx = mb*2 + wn
        mb2 = e.tmp(f"{lp}mb2"); ebx = e.tmp(f"{lp}ebx"); wgmt = e.tmp(f"{lp}wgmt"); wmt = e.tmp(f"{lp}wmt")
        e.insn(f"{mb2} = s_lshl_b32 %{lp}mb, {qs[1]}"); e.insn(f"{ebx} = s_add_u32 {mb2}, {wn_s}")
        e.insn(f"{wgmt} = s_lshl_b32 {ebx}, {qs[3]}"); e.insn(f"{wmt} = s_add_u32 {wgmt}, {wm_s}")
        qpk = e.soa_mg_base(e, w2_exp_ptr, wmt, nt_w2, W, f"{lp}smg")
        zv_f = e.v_mov(0, f"{lp}zvf"); fz8 = e.tmp(f"{lp}fz8")
        e.insn(f"{fz8} = concat({zv_f}, {zv_f}, {zv_f}, {zv_f}, {zv_f}, {zv_f}, {zv_f}, {zv_f}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>")
        e.insn(f"low.br ^{lp}_kb({qs[0]}: reg<amdgpu.sgpr>, {fz8}: reg<amdgpu.vgpr x8>)")
        e.label(f"^{lp}_kb(%{lp}kb: reg<amdgpu.sgpr>, %{lp}af: reg<amdgpu.vgpr x8>)")
        kbok = e.tmp(f"{lp}kbok"); e.insn(f"{kbok} = s_cmp_lt_u32 %{lp}kb, {nb_mid_s}")
        e.insn(f"low.cond_br {kbok}, ^{lp}_kbb, ^{lp}_kbd : reg<amdgpu.scc>")
        e.label(f"^{lp}_kbb")
        # 2 K64 steps per 128-K group kb (g0: kt=0..3, g1: kt=4..7)
        zv_i = e.v_mov(0, f"{lp}zvi"); ai = e.tmp(f"{lp}zi8")
        e.insn(f"{ai} = concat({zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>")
        bm_s = e.tmp(f"{lp}bms"); bm_v = e.tmp(f"{lp}bmv"); mrd_b = e.tmp(f"{lp}mrdb")
        e.insn(f"{bm_s} = s_mul_i32 %{lp}kb, {s_b_mid_str}"); e.insn(f"{bm_v} = v_mov_b32_copy {bm_s}")
        e.insn(f"{mrd_b} = v_add_u32 {mid_rd_row}, {bm_v}")
        kg_base = e.tmp(f"{lp}kgb"); e.insn(f"{kg_base} = s_lshl_b32 %{lp}kb, {qs[3]}")
        ac_i = ai
        for s_i in range(2):
            e.insn("low.schedule.phase")
            kg_s = kg_base if s_i == 0 else e.tmp(f"{lp}kg1")
            if s_i == 1: e.insn(f"{kg_s} = s_add_u32 {kg_base}, {qs[4]}")
            lo_s = e.tmp(f"{lp}lo_{s_i}"); lo_v = e.tmp(f"{lp}lov_{s_i}")
            ks0 = e.tmp(f"{lp}ks0_{s_i}"); ks1 = e.tmp(f"{lp}ks1_{s_i}"); h2 = e.tmp(f"{lp}h2_{s_i}")
            e.insn(f"{lo_s} = s_and_b32 {kg_s}, {e.s_mov(mask_l, f'{lp}km_{s_i}')}")
            e.insn(f"{lo_v} = v_mov_b32_copy {lo_s}")
            e.insn(f"{ks0} = v_or_b32 %half, {lo_v}")
            e.insn(f"{h2} = v_or_b32 %half, {e.v_mov(2, f'{lp}c2_{s_i}')}")
            e.insn(f"{ks1} = v_or_b32 {h2}, {lo_v}")
            rw0 = e.load_soa_row_states_k4_words(qpk, ks0, "%r", k4, f"{lp}sr0_{s_i}_", nt=True, kg_s=kg_s)
            rw1 = e.load_soa_row_states_k4_words(qpk, ks1, "%r", k4, f"{lp}sr1_{s_i}_", nt=True, kg_s=kg_s)
            rw0 = rw0[0] if isinstance(rw0, tuple) else rw0
            rw1 = rw1[0] if isinstance(rw1, tuple) else rw1
            e.insn("low.schedule.phase")
            zv = e.v_mov(0, f"{lp}zv_{s_i}"); ga = e.v_mov(g.GEN_A, f"{lp}ga_{s_i}"); gb = e.v_mov(g.GEN_B, f"{lp}gb_{s_i}")
            bu8 = e.v_mov(g.IU8_SAD_BIAS, f"{lp}bu8_{s_i}"); s6420 = e.v_mov(g.IU8_SEL_6420, f"{lp}s6420_{s_i}")
            m16 = e.v_mov(0xFFFF, f"{lp}m16_{s_i}"); c32 = e.v_mov(32, f"{lp}c32_{s_i}")
            st0 = e.finish_row_states_k4(rw0, boff, k4, m16, zv, c32)
            u0 = e.emit_rdna24_decode_u8x16(st0, ga, gb, zv, bu8, s6420)
            q0 = e.tmp(f"{lp}q0_{s_i}"); e.insn(f"{q0} = concat({u0[0]}, {u0[1]}, {u0[2]}, {u0[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            e.insn(f"ds_write_b128 {wrw_l}, {q0}")
            if k4 == 10: e.insn("low.schedule.phase")
            st1 = e.finish_row_states_k4(rw1, boff, k4, m16, zv, c32)
            u1 = e.emit_rdna24_decode_u8x16(st1, ga, gb, zv, bu8, s6420)
            q1 = e.tmp(f"{lp}q1_{s_i}"); e.insn(f"{q1} = concat({u1[0]}, {u1[1]}, {u1[2]}, {u1[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            e.insn(f"ds_write_b128 {wrw_l}, {q1} {{offset = 512}}")
            e.insn("s_barrier")
            e.insn("low.schedule.phase")
            for kt_i in range(4):
                chk = s_i * 4 + kt_i
                bf = e.tmp(f"{lp}bf_{s_i}_{kt_i}"); af_r = e.tmp(f"{lp}afr_{s_i}_{kt_i}"); ao = e.tmp(f"{lp}ao_{s_i}_{kt_i}")
                wof = f" {{offset = {kt_i * 256}}}" if kt_i else ""
                e.insn(f"{bf} = ds_read_b128 {rdw_l}{wof}")
                # XOR-swizzled mid_i8 read: (chk ^ (r&7)) * 16
                cx = e.tmp(f"{lp}cx_{s_i}_{kt_i}"); cxb = e.tmp(f"{lp}cxb_{s_i}_{kt_i}"); xad = e.tmp(f"{lp}xad_{s_i}_{kt_i}")
                e.insn(f"{cx} = v_xor_b32 {r7}, {e.v_mov(chk, f'{lp}chk_{s_i}_{kt_i}')}")
                e.insn(f"{cxb} = v_lshlrev_b32_src0_inline {cx}, 4")
                e.insn(f"{xad} = v_add_u32 {mrd_b}, {cxb}")
                e.insn(f"{af_r} = ds_read_b128 {xad}")
                e.insn(f"{ao} = v_wmma_i32_16x16x16_iu8 {af_r}, {bf}, {ac_i} {{neg_lo = 1, neg_hi = 1}}")
                ac_i = ao
            e.insn("s_barrier")

        # Fold kb into f32 acc using LDS mid_sc[kb][tok] & mid_bi[kb][tok] (ZERO DRAM!)
        e.insn("low.schedule.phase")
        bs_s = e.tmp(f"{lp}fbss"); sc_bs = e.tmp(f"{lp}fscbs"); bi_bs = e.tmp(f"{lp}fbibs")
        sc_bv = e.tmp(f"{lp}fscbv"); bi_bv = e.tmp(f"{lp}fbibv")
        sc_ba = e.tmp(f"{lp}fscba"); bi_ba = e.tmp(f"{lp}fbiba")
        e.insn(f"{bs_s} = s_mul_i32 %{lp}kb, {s_b_sc_str}")
        e.insn(f"{sc_bs} = s_add_u32 {s_off_sc}, {bs_s}"); e.insn(f"{bi_bs} = s_add_u32 {s_off_bi}, {bs_s}")
        e.insn(f"{sc_bv} = v_mov_b32_copy {sc_bs}"); e.insn(f"{bi_bv} = v_mov_b32_copy {bi_bs}")
        e.insn(f"{sc_ba} = v_add_u32 %lds_base, {sc_bv}"); e.insn(f"{bi_ba} = v_add_u32 %lds_base, {bi_bv}")
        f_els = []
        for j in range(8):
            if j < n_j:
                tl = e.tmp(f"{lp}ftl_{j}"); tlb = e.tmp(f"{lp}ftlb_{j}")
                sa_ = e.tmp(f"{lp}fsa_{j}"); ba_ = e.tmp(f"{lp}fba_{j}")
                sc = e.tmp(f"{lp}fsc_{j}"); bi = e.tmp(f"{lp}fbi_{j}")
                iv = e.tmp(f"{lp}fiv_{j}"); fv = e.tmp(f"{lp}ffv_{j}"); dv = e.tmp(f"{lp}fdv_{j}")
                sv_ = e.tmp(f"{lp}fsv_{j}"); pf = e.tmp(f"{lp}fpf_{j}"); nf = e.tmp(f"{lp}fnf_{j}")
                e.insn(f"{tl} = v_add_u32 %half, {e.v_mov(2*j, f'{lp}f2j_{j}')}")
                e.insn(f"{tlb} = v_lshlrev_b32_src0_inline {tl}, 2")
                e.insn(f"{sa_} = v_add_u32 {sc_ba}, {tlb}"); e.insn(f"{ba_} = v_add_u32 {bi_ba}, {tlb}")
                e.insn(f"{sc} = ds_read_b32 {sa_}"); e.insn(f"{bi} = ds_read_b32 {ba_}")
                e.insn(f"{iv} = slice {ac_i}[{j}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                e.insn(f"{fv} = v_cvt_f32_i32 {iv}"); e.insn(f"{dv} = v_add_f32 {fv}, {bi}")
                e.insn(f"{sv_} = v_mul_f32 {dv}, {sc}")
                e.insn(f"{pf} = slice %{lp}af[{j}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                e.insn(f"{nf} = v_add_f32 {pf}, {sv_}")
                f_els.append(nf)
            else:
                pf = e.tmp(f"{lp}fpf_{j}"); e.insn(f"{pf} = slice %{lp}af[{j}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                f_els.append(pf)
        af_n = e.tmp(f"{lp}afn")
        e.insn(f"{af_n} = concat({', '.join(f_els)}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>")
        kbn = e.tmp(f"{lp}kbn"); e.insn(f"{kbn} = s_add_u32 %{lp}kb, {qs[1]}")
        e.insn(f"low.br ^{lp}_kb({kbn}: reg<amdgpu.sgpr>, {af_n}: reg<amdgpu.vgpr x8>)")

        # Epilogue of output block pair (mb*2, mb*2+1): w2_scales -> UNION -> FWHT128 -> w2_sv -> BF16 b64!
        e.label(f"^{lp}_kbd")
        e.insn("low.schedule.phase")
        sc_rb = e.tmp(f"{lp}w2srb"); sc_eo = e.tmp(f"{lp}w2seo"); bx256 = e.tmp(f"{lp}w2b256"); wm32 = e.tmp(f"{lp}w2wm32")
        sc_b0 = e.tmp(f"{lp}w2sb0"); sc_b1 = e.tmp(f"{lp}w2sb1"); sc_bv = e.tmp(f"{lp}w2sbv")
        r_sh1 = e.tmp(f"{lp}w2rs1"); r_b4 = e.tmp(f"{lp}w2rb4"); sc_ad = e.tmp(f"{lp}w2sad")
        e.insn(f"{sc_rb} = s_lshl_b32 %M2, {qs[1]}"); e.insn(f"{sc_eo} = s_mul_i32 {eid_s}, {sc_rb}")
        e.insn(f"{bx256} = s_lshl_b32 {ebx}, {qs[8]}"); e.insn(f"{wm32} = s_lshl_b32 {wm_s}, {qs[5]}")
        e.insn(f"{sc_b0} = s_add_u32 {sc_eo}, {bx256}"); e.insn(f"{sc_b1} = s_add_u32 {sc_b0}, {wm32}")
        e.insn(f"{sc_bv} = v_mov_b32_copy {sc_b1}")
        e.insn(f"{r_sh1} = v_lshrrev_b32_src0_inline %r, 1"); e.insn(f"{r_b4} = v_lshlrev_b32_src0_inline {r_sh1}, 2")
        e.insn(f"{sc_ad} = v_add_u32 {sc_bv}, {r_b4}")
        sc_u = e.tmp(f"{lp}w2su"); sc_lo = e.tmp(f"{lp}w2slo"); sc_hi = e.tmp(f"{lp}w2shi")
        r_odd = e.tmp(f"{lp}w2ro"); is_odd = e.tmp(f"{lp}w2io"); sc_m = e.tmp(f"{lp}w2sm")
        e.insn(f"{sc_u} = global_load_b32_saddr {sc_ad}, %w2_scales")
        e.insn(f"{sc_lo} = v_cvt_f32_f16 {sc_u}"); e.insn(f"{sc_hi} = v_cvt_f32_f16_input_high {sc_u}")
        e.insn(f"{r_odd} = v_and_b32_src0_inline %r, 1"); e.insn(f"{is_odd} = v_cmp_ne_i32 {r_odd}, {qv0}")
        e.insn(f"{sc_m} = v_cndmask_b32 {sc_lo}, {sc_hi}, {is_odd}")
        for j in range(n_j):
            fv = e.tmp(f"{lp}ofv_{j}"); ov = e.tmp(f"{lp}oov_{j}")
            e.insn(f"{fv} = slice %{lp}af[{j}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{ov} = v_mul_f32 {fv}, {sc_m}")
            of = f" {{offset = {j * 1032}}}" if j else ""
            e.insn(f"ds_write_b32 {elwr}, {ov}{of}")
        e.insn("s_barrier")
        # 2 halves (mb*2 on waves 0..7, mb*2+1 on waves 8..15), each loops batch = 0..(m_cap/8 - 1)
        out_rb = e.tmp(f"{lp}orb"); lx8_e = e.tmp(f"{lp}lx8e")
        e.insn(f"{out_rb} = s_lshl_b32 %M2, {qs[1]}"); e.insn(f"{lx8_e} = v_lshlrev_b32_src0_inline %lane, 3")
        c_inv = e.v_mov(g.U32_CBSCALE_INV_SQRT128, f"{lp}ocinv")
        c_7fff = e.v_mov(g.U32_7FFF, f"{lp}o7fff"); c_bsel = e.v_mov(g.SEL_BF16_PK, f"{lp}obsel")
        ebx_o = e.tmp(f"{lp}ebxo"); blk_b = e.tmp(f"{lp}blkb")
        e.insn(f"{ebx_o} = s_add_u32 {mb2}, {wn_s}"); e.insn(f"{blk_b} = s_lshl_b32 {ebx_o}, {qs[8]}")
        sv_rb = e.tmp(f"{lp}osvrb"); sv_eo = e.tmp(f"{lp}osveo"); bx16 = e.tmp(f"{lp}obx16"); sv_b0 = e.tmp(f"{lp}osvb0")
        e.insn(f"{sv_rb} = s_lshr_b32 %M2, {qs[2]}"); e.insn(f"{sv_eo} = s_mul_i32 {eid_s}, {sv_rb}")
        e.insn(f"{bx16} = s_lshl_b32 {ebx_o}, {qs[4]}"); e.insn(f"{sv_b0} = s_add_u32 {sv_eo}, {bx16}")
        sv_ms = load_sv_masks(e, lp, "%w2_sv", sv_b0, "%lane", "o")
        rd_eo_s = e.tmp(f"{lp}rdeos"); rd_eo_v = e.tmp(f"{lp}rdeov")
        wm516_s = e.tmp(f"{lp}wm516s"); wm516_v = e.tmp(f"{lp}wm516v")
        or0 = e.tmp(f"{lp}ord0"); or1 = e.tmp(f"{lp}ord1"); ord_b = e.tmp(f"{lp}ordb")
        e.insn(f"{rd_eo_s} = s_mul_i32 {wn_s}, {s_8256}"); e.insn(f"{rd_eo_v} = v_mov_b32_copy {rd_eo_s}")
        e.insn(f"{wm516_s} = s_mul_i32 {wm_s}, {s_516}"); e.insn(f"{wm516_v} = v_mov_b32_copy {wm516_s}")
        e.insn(f"{or0} = v_add_u32 {u_base}, {rd_eo_v}"); e.insn(f"{or1} = v_add_u32 {or0}, {wm516_v}")
        e.insn(f"{ord_b} = v_add_u32 {or1}, {lx16_e}")
        for bi in range(m_cap // 8):
            cg = wm_s if bi == 0 else e.tmp(f"{lp}ocg_{bi}")
            if bi > 0: e.insn(f"{cg} = s_add_u32 {wm_s}, {qs[8]}")
            cok = e.tmp(f"{lp}ocok_{bi}"); e.insn(f"{cok} = s_cmp_lt_u32 {cg}, {cnt_s}")
            e.insn(f"low.cond_br {cok}, ^{lp}_eo{bi}, ^{lp}_ex{bi} : reg<amdgpu.scc>")
            e.label(f"^{lp}_eo{bi}")
            yv = e.tmp(f"{lp}oyv_{bi}"); bo = f" {{offset = {8 * 516}}}" if bi else ""
            e.insn(f"{yv} = ds_read_b128 {ord_b}{bo}")
            yr = [e.tmp(f"{lp}oyr_{bi}_{j}") for j in range(4)]
            for j in range(4): e.insn(f"{yr[j]} = slice {yv}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
            hf = e.fwht128_wave4(yr, "%lane")
            yvs = []
            for j in range(4):
                ym = e.tmp(f"{lp}oym_{bi}_{j}"); yx = e.tmp(f"{lp}oyx_{bi}_{j}")
                e.insn(f"{ym} = v_mul_f32 {hf[j]}, {c_inv}"); e.insn(f"{yx} = v_xor_b32 {ym}, {sv_ms[j]}")
                yvs.append(yx)
            sl_oi = e.tmp(f"{lp}osloi_{bi}"); sl_ob = e.tmp(f"{lp}oslob_{bi}"); sl_ov = e.tmp(f"{lp}oslov_{bi}")
            dsl = e.tmp(f"{lp}odsl_{bi}"); dss = e.tmp(f"{lp}odss_{bi}")
            e.insn(f"{sl_oi} = s_add_u32 {off_s}, {cg}"); e.insn(f"{sl_ob} = s_lshl_b32 {sl_oi}, {qs[2]}")
            e.insn(f"{sl_ov} = v_mov_b32_copy {sl_ob}")
            e.insn(f"{dsl} = global_load_b32_saddr {sl_ov}, %sorted_sl")
            e.insn(f"{dss} = v_readfirstlane_b32 {dsl}")
            o_row = e.tmp(f"{lp}oor_{bi}"); o_bs = e.tmp(f"{lp}oobs_{bi}"); o_bv = e.tmp(f"{lp}oobv_{bi}"); o_ad = e.tmp(f"{lp}ooad_{bi}")
            e.insn(f"{o_row} = s_mul_i32 {dss}, {out_rb}"); e.insn(f"{o_bs} = s_add_u32 {o_row}, {blk_b}")
            e.insn(f"{o_bv} = v_mov_b32_copy {o_bs}"); e.insn(f"{o_ad} = v_add_u32 {o_bv}, {lx8_e}")
            pks = []
            for pi in range(2):
                a = yvs[2*pi]; b = yvs[2*pi+1]
                al = e.tmp(f"{lp}oal_{bi}_{pi}"); ab = e.tmp(f"{lp}oab_{bi}_{pi}"); a0 = e.tmp(f"{lp}oa0_{bi}_{pi}"); ar = e.tmp(f"{lp}oar_{bi}_{pi}")
                bl = e.tmp(f"{lp}obl_{bi}_{pi}"); bb = e.tmp(f"{lp}obb_{bi}_{pi}"); b0 = e.tmp(f"{lp}ob0_{bi}_{pi}"); br = e.tmp(f"{lp}obr_{bi}_{pi}")
                pk = e.tmp(f"{lp}opk_{bi}_{pi}")
                e.insn(f"{al} = v_lshrrev_b32_src0_inline {a}, 16"); e.insn(f"{ab} = v_and_b32_src0_inline {al}, 1")
                e.insn(f"{a0} = v_add_u32 {a}, {c_7fff}"); e.insn(f"{ar} = v_add_u32 {a0}, {ab}")
                e.insn(f"{bl} = v_lshrrev_b32_src0_inline {b}, 16"); e.insn(f"{bb} = v_and_b32_src0_inline {bl}, 1")
                e.insn(f"{b0} = v_add_u32 {b}, {c_7fff}"); e.insn(f"{br} = v_add_u32 {b0}, {bb}")
                e.insn(f"{pk} = v_perm_b32 {br}, {ar}, {c_bsel}")
                pks.append(pk)
            pk64 = e.tmp(f"{lp}opk64_{bi}")
            e.insn(f"{pk64} = concat({pks[0]}, {pks[1]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
            e.insn(f"global_store_b64_saddr {o_ad}, {pk64}, %out_bf16 {{slc = 1, dlc = 1}}")
            e.insn(f"low.br ^{lp}_ex{bi}")
            e.label(f"^{lp}_ex{bi}")
        e.insn("s_barrier")
        mbn = e.tmp(f"{lp}mbn"); e.insn(f"{mbn} = s_add_u32 %{lp}mb, {qs[1]}")
        e.insn(f"low.br ^{lp}_ml({mbn}: reg<amdgpu.sgpr>)")
        e.label(f"^{lp}_md")
        e.insn(f"low.br ^{p}_exit")

    for k4 in HOT_MOE_K4:
        ik = e.tmp(f"{p}p2ik{k4}")
        e.insn(f"{ik} = s_cmp_eq_i32 {k4_2}, {e.s_mov(k4, f'{p}p2sk{k4}')}")
        e.insn(f"low.cond_br {ik}, ^{p}p2_k{k4}, ^{p}p2_nx{k4} : reg<amdgpu.scc>")
        e.label(f"^{p}p2_k{k4}")
        emit_phase2_for_k4(k4)
        e.label(f"^{p}p2_nx{k4}")
    e.insn(f"low.br ^{p}_exit")

    e.label(f"^{p}_exit")
    e.insn("return")
    e.emit("}")
    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w512 = index.constant 512 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w512, %one, %one) : index")
    e.emit("} launch(%w13_qw: buffer, %w13_meta: buffer, %x_i8: buffer, %w13_as: buffer, %w13_ab: buffer, %w13_scales: buffer, %w13_sv: buffer, %w2_qw: buffer, %w2_meta: buffer, %w2_su: buffer, %w2_scales: buffer, %w2_sv: buffer, %grp_e: buffer, %grp_off: buffer, %grp_cnt: buffer, %sorted_sl: buffer, %sorted_tk: buffer, %num_grp: buffer, %out_bf16: buffer, %N2: i32, %M2: i32, %N_in: i32, %limit_bits: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{name}(%tv, %by32, %w13_qw, %w13_meta, %x_i8, %w13_as, %w13_ab, %w13_scales, %w13_sv, %w2_qw, %w2_meta, %w2_su, %w2_scales, %w2_sv, %grp_e, %grp_off, %grp_cnt, %sorted_sl, %sorted_tk, %num_grp, %out_bf16, %N2, %M2, %N_in, %limit_bits)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")

def emit_plan_split_4tier(e, fn_name="htr_w11_moe_plan_split_4tier"):
    """Parallel 512-thread (16-wave) deterministic 4-tier compact worklist splitter!
    0 atomics, 2 barriers, ~2 us in-graph. Partitions [0..num_grp) into:
      tier 0: cnt <= thr0          (1..8   -> fused_w13w2_m8)
      tier 1: thr0 < cnt <= thr1   (9..16  -> fused_w13w2_m16)
      tier 2: thr1 < cnt <= thr2   (17..48 -> m3_32x128)
      tier 3: cnt > thr2           (>=49   -> c64/c128/c256_w32)
    Also emits t_num_grp[0..3] (4 x i32).
    """
    p = "s4t"
    LDS_BYTES = 32 * 4 * 4  # 4 tiers x 16 waves x 4 B = 256 B
    e.emit(f"// Parallel deterministic 4-tier compact worklist splitter (blk=512, 2 bar, 0 atomics)")
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{fn_name}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %grp_e: reg<amdgpu.sgpr x2>, %grp_off: reg<amdgpu.sgpr x2>, %grp_cnt: reg<amdgpu.sgpr x2>, %num_grp: reg<amdgpu.sgpr x2>,")
    e.emit("    %t_grp_e: reg<amdgpu.sgpr x2>, %t_grp_off: reg<amdgpu.sgpr x2>, %t_grp_cnt: reg<amdgpu.sgpr x2>, %t_num_grp: reg<amdgpu.sgpr x2>,")
    e.emit("    %tier_cap: reg<amdgpu.sgpr>, %thr0: reg<amdgpu.sgpr>, %thr1: reg<amdgpu.sgpr>, %thr2: reg<amdgpu.sgpr>) asm {")
    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {LDS_BYTES}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    e.insn("%w_v = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn("%w_s = v_readfirstlane_b32 %w_v")
    e.insn("%ln = v_and_b32_src0_inline %tid, 31")
    s0 = e.s_mov(0, f"{p}s0"); s1 = e.s_mov(1, f"{p}s1"); s2 = e.s_mov(2, f"{p}s2"); s16 = e.s_mov(16, f"{p}s16")
    qv0 = e.v_mov(0, f"{p}v0")
    ng_v = e.tmp(f"{p}ngv"); ng_s = e.tmp(f"{p}ngs")
    e.insn(f"{ng_v} = global_load_b32_saddr {qv0}, %num_grp")
    e.insn(f"{ng_s} = v_readfirstlane_b32 {ng_v}")
    # Contiguous wave partition: chunk = ceil(ng_s / 16) rounded up to multiple of 32
    # Wave w owns [w*chunk, min((w+1)*chunk, ng_s)). (For ng_s <= 512: chunk = 32, 1 step/wave!)
    ng15 = e.tmp(f"{p}ng15"); rawc = e.tmp(f"{p}rawc"); c31 = e.tmp(f"{p}c31"); chunk = e.tmp(f"{p}chk")
    s15 = e.s_mov(15, f"{p}s15"); s31 = e.s_mov(31, f"{p}s31"); s_n31 = e.s_mov(0xFFFFFFE0, f"{p}sn31")
    e.insn(f"{ng15} = s_add_u32 {ng_s}, {s15}"); e.insn(f"{rawc} = s_lshr_b32 {ng15}, {e.s_mov(4, f'{p}s4')}")
    e.insn(f"{c31} = s_add_u32 {rawc}, {s31}"); e.insn(f"{chunk} = s_and_b32 {c31}, {s_n31}")
    w_lo = e.tmp(f"{p}wlo"); w_hi0 = e.tmp(f"{p}whi0"); w_hi = e.tmp(f"{p}whi")
    e.insn(f"{w_lo} = s_mul_i32 %w_s, {chunk}"); e.insn(f"{w_hi0} = s_add_u32 {w_lo}, {chunk}")
    e.insn(f"{w_hi} = s_min_u32 {w_hi0}, {ng_s}")
    ng_v2 = e.tmp(f"{p}ngv2"); e.insn(f"{ng_v2} = v_mov_b32_copy {ng_s}")
    th0v = e.v_mov_copy("%thr0", f"{p}t0v"); th1v = e.v_mov_copy("%thr1", f"{p}t1v"); th2v = e.v_mov_copy("%thr2", f"{p}t2v")

    # Pass 1: count per-wave hits in each of the 4 tiers (wave-private, zero atomics!)
    e.insn(f"low.br ^{p}_c1({w_lo}: reg<amdgpu.sgpr>, {s0}: reg<amdgpu.sgpr>, {s0}: reg<amdgpu.sgpr>, {s0}: reg<amdgpu.sgpr>, {s0}: reg<amdgpu.sgpr>)")
    e.label(f"^{p}_c1(%{p}b: reg<amdgpu.sgpr>, %{p}c0: reg<amdgpu.sgpr>, %{p}c1: reg<amdgpu.sgpr>, %{p}c2: reg<amdgpu.sgpr>, %{p}c3: reg<amdgpu.sgpr>)")
    ok = e.tmp(f"{p}ok1"); e.insn(f"{ok} = s_cmp_lt_u32 %{p}b, {w_hi}")
    e.insn(f"low.cond_br {ok}, ^{p}_c1b, ^{p}_c1d : reg<amdgpu.scc>")
    e.label(f"^{p}_c1b")
    bv = e.tmp(f"{p}bv1"); idx = e.tmp(f"{p}idx1"); inr = e.tmp(f"{p}inr1"); ib = e.tmp(f"{p}ib1")
    cv = e.tmp(f"{p}cv1")
    e.insn(f"{bv} = v_mov_b32_copy %{p}b"); e.insn(f"{idx} = v_add_u32 {bv}, %ln")
    inr_64 = e.tmp(f"{p}inr_64"); e.insn(f"{inr_64} = v_cmp_lt_u32 {idx}, {ng_v2}"); e.insn(f"{inr} = slice {inr_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    v1_c1 = e.v_mov(1, f"{p}v1c1"); nm1_1 = e.tmp(f"{p}nm1_1"); idxc1 = e.tmp(f"{p}idxc1")
    e.insn(f"{nm1_1} = v_sub_nc_u32 {ng_v2}, {v1_c1}")
    e.insn(f"{idxc1} = v_min_u32 {idx}, {nm1_1}")
    e.insn(f"{ib} = v_lshlrev_b32_src0_inline {idxc1}, 2")
    e.insn(f"{cv} = global_load_b32_saddr {ib}, %grp_cnt")
    # Ballot each tier using v_cmp + v_bcnt_u32_b32 (100% deterministic!)
    def _cnt_mask(cond_expr, prev_s, tag):
        m64 = e.tmp(f"{p}m64_{tag}"); m = e.tmp(f"{p}m_{tag}"); mb = e.tmp(f"{p}mb_{tag}"); bc = e.tmp(f"{p}bc_{tag}"); nx = e.tmp(f"{p}nx_{tag}")
        e.insn(f"{m64} = {cond_expr}")
        e.insn(f"{m} = slice {m64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{mb} = s_and_b32 {m}, {inr}")
        e.insn(f"{bc} = s_bcnt1_i32_b32 {mb}")
        e.insn(f"{nx} = s_add_u32 {prev_s}, {bc}")
        return nx
    n0 = _cnt_mask(f"v_cmp_le_u32 {cv}, {th0v}", f"%{p}c0", "t0")
    le1 = e.tmp(f"{p}le1"); gt0 = e.tmp(f"{p}gt0"); m1_raw = e.tmp(f"{p}m1r")
    gt0_64 = e.tmp(f"{p}gt0_64"); e.insn(f"{gt0_64} = v_cmp_gt_u32 {cv}, {th0v}"); e.insn(f"{gt0} = slice {gt0_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>"); le1_64 = e.tmp(f"{p}le1_64"); e.insn(f"{le1_64} = v_cmp_le_u32 {cv}, {th1v}"); e.insn(f"{le1} = slice {le1_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{m1_raw} = s_and_b32 {gt0}, {le1}"); m1 = e.tmp(f"{p}m1"); e.insn(f"{m1} = s_and_b32 {m1_raw}, {inr}")
    bc1 = e.tmp(f"{p}bc1"); n1 = e.tmp(f"{p}n1"); e.insn(f"{bc1} = s_bcnt1_i32_b32 {m1}"); e.insn(f"{n1} = s_add_u32 %{p}c1, {bc1}")
    le2 = e.tmp(f"{p}le2"); gt1 = e.tmp(f"{p}gt1"); m2_raw = e.tmp(f"{p}m2r")
    gt1_64 = e.tmp(f"{p}gt1_64"); e.insn(f"{gt1_64} = v_cmp_gt_u32 {cv}, {th1v}"); e.insn(f"{gt1} = slice {gt1_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>"); le2_64 = e.tmp(f"{p}le2_64"); e.insn(f"{le2_64} = v_cmp_le_u32 {cv}, {th2v}"); e.insn(f"{le2} = slice {le2_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    e.insn(f"{m2_raw} = s_and_b32 {gt1}, {le2}"); m2 = e.tmp(f"{p}m2"); e.insn(f"{m2} = s_and_b32 {m2_raw}, {inr}")
    bc2 = e.tmp(f"{p}bc2"); n2 = e.tmp(f"{p}n2"); e.insn(f"{bc2} = s_bcnt1_i32_b32 {m2}"); e.insn(f"{n2} = s_add_u32 %{p}c2, {bc2}")
    n3 = _cnt_mask(f"v_cmp_gt_u32 {cv}, {th2v}", f"%{p}c3", "t3")
    bn1 = e.tmp(f"{p}bn1"); e.insn(f"{bn1} = s_add_u32 %{p}b, {e.s_mov(32, f'{p}s32')}")
    e.insn(f"low.br ^{p}_c1({bn1}: reg<amdgpu.sgpr>, {n0}: reg<amdgpu.sgpr>, {n1}: reg<amdgpu.sgpr>, {n2}: reg<amdgpu.sgpr>, {n3}: reg<amdgpu.sgpr>)")

    e.label(f"^{p}_c1d")
    # Write wave counts to LDS[t * 64 + w_s * 4]
    ws4 = e.tmp(f"{p}ws4"); ws4v = e.tmp(f"{p}ws4v"); lwa = e.tmp(f"{p}lwa")
    e.insn(f"{ws4} = s_lshl_b32 %w_s, {s2}"); e.insn(f"{ws4v} = v_mov_b32_copy {ws4}")
    e.insn(f"{lwa} = v_add_u32 %lds_base, {ws4v}")
    for ti in range(4):
        vc = e.tmp(f"{p}vc{ti}"); e.insn(f"{vc} = v_mov_b32_copy %{p}c{ti}")
        of = f" {{offset = {ti * 128}}}" if ti else ""
        e.insn(f"ds_write_b32 {lwa}, {vc}{of}")
    e.insn("s_barrier")

    # Wave 0 (lanes 0..15) does exact exclusive prefix sum across 16 waves for all 4 tiers!
    t_bases = []
    for ti in range(4):
        # Compute wave prefix sum directly via 16 LDS reads (all 16 waves read their own prefix in 0 extra barriers!)
        acc = s0
        for wi in range(16):
            # Only add if wi < w_s -> even simpler, lane reads in wave 0 and writes back!
            pass
    is_w0 = e.tmp(f"{p}iw0"); e.insn(f"{is_w0} = s_cmp_eq_i32 %w_s, {s0}")
    e.insn(f"low.cond_br {is_w0}, ^{p}_ps, ^{p}_psd : reg<amdgpu.scc>")
    e.label(f"^{p}_ps")
    is_l16 = e.tmp(f"{p}il16"); l16v = e.v_mov(16, f"{p}c16v")
    is_l16_64 = e.tmp(f"{p}is_l16_64"); e.insn(f"{is_l16_64} = v_cmp_lt_u32 %ln, {l16v}"); e.insn(f"{is_l16} = slice {is_l16_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    l4 = e.tmp(f"{p}l4"); lra = e.tmp(f"{p}lra")
    e.insn(f"{l4} = v_lshlrev_b32_src0_inline %ln, 2"); e.insn(f"{lra} = v_add_u32 %lds_base, {l4}")
    for ti in range(4):
        of = f" {{offset = {ti * 128}}}" if ti else ""
        h = e.tmp(f"{p}psh_{ti}"); e.insn(f"{h} = ds_read_b32 {lra}{of}")
        # Exclusive scan over 16 lanes using 4-step inclusive shift + subtract self (Wait: bpermute!)
        tot = qv0
        inc = h
        for sh_d in (1, 2, 4, 8):
            ge = e.tmp(f"{p}ge_{ti}_{sh_d}"); src_l = e.tmp(f"{p}sl_{ti}_{sh_d}"); src_b = e.tmp(f"{p}sb_{ti}_{sh_d}")
            pv = e.tmp(f"{p}pv_{ti}_{sh_d}"); nv = e.tmp(f"{p}nv_{ti}_{sh_d}")
            e.insn(f"{ge} = v_cmp_ge_u32 %ln, {e.v_mov(sh_d, f'{p}shv_{ti}_{sh_d}')}")
            e.insn(f"{src_l} = v_sub_nc_u32 %ln, {e.v_mov(sh_d, f'{p}shv2_{ti}_{sh_d}')}")
            e.insn(f"{src_b} = v_lshlrev_b32_src0_inline {src_l}, 2")
            e.insn(f"{pv} = ds_bpermute_b32 {src_b}, {inc}")
            e.insn(f"{nv} = v_cndmask_b32 {qv0}, {pv}, {ge}")
            ad = e.tmp(f"{p}ad_{ti}_{sh_d}"); e.insn(f"{ad} = v_add_u32 {inc}, {nv}")
            inc = ad
        excl = e.tmp(f"{p}ex_{ti}"); e.insn(f"{excl} = v_sub_nc_u32 {inc}, {h}")
        e.insn(f"ds_write_b32 {lra}, {excl}{of}")
        # Store total (lane 15) to t_num_grp[ti]
        tot_v = e.tmp(f"{p}tot_{ti}")
        e.insn(f"{tot_v} = ds_bpermute_b32 {e.v_mov(60, f'{p}c60_{ti}')}, {inc}")
        tof = f" {{offset = {ti * 4}}}" if ti else ""
        e.insn(f"global_store_b32_saddr {qv0}, {tot_v}, %t_num_grp{tof}")
    e.insn(f"low.br ^{p}_psd")
    e.label(f"^{p}_psd")
    e.insn("s_barrier")

    # Pass 2: each wave deterministically scatters its exact same [w_lo, w_hi) using its prefix base!
    b_init = []
    for ti in range(4):
        of = f" {{offset = {ti * 128}}}" if ti else ""
        bv_ = e.tmp(f"{p}pbv_{ti}"); bs_ = e.tmp(f"{p}pbs_{ti}")
        e.insn(f"{bv_} = ds_read_b32 {lwa}{of}"); e.insn(f"{bs_} = v_readfirstlane_b32 {bv_}")
        b_init.append(bs_)
    cap_b = e.tmp(f"{p}capb"); e.insn(f"{cap_b} = s_lshl_b32 %tier_cap, {s2}")
    t_off_s = [s0]
    for ti in range(1, 4):
        to = e.tmp(f"{p}toffs_{ti}"); e.insn(f"{to} = s_add_u32 {t_off_s[-1]}, {cap_b}")
        t_off_s.append(to)

    e.insn(f"low.br ^{p}_c2({w_lo}: reg<amdgpu.sgpr>, {b_init[0]}: reg<amdgpu.sgpr>, {b_init[1]}: reg<amdgpu.sgpr>, {b_init[2]}: reg<amdgpu.sgpr>, {b_init[3]}: reg<amdgpu.sgpr>)")
    e.label(f"^{p}_c2(%{p}b2: reg<amdgpu.sgpr>, %{p}o0: reg<amdgpu.sgpr>, %{p}o1: reg<amdgpu.sgpr>, %{p}o2: reg<amdgpu.sgpr>, %{p}o3: reg<amdgpu.sgpr>)")
    ok2 = e.tmp(f"{p}ok2"); e.insn(f"{ok2} = s_cmp_lt_u32 %{p}b2, {w_hi}")
    e.insn(f"low.cond_br {ok2}, ^{p}_c2b, ^{p}_done : reg<amdgpu.scc>")
    e.label(f"^{p}_c2b")
    bv2 = e.tmp(f"{p}bv2"); idx2 = e.tmp(f"{p}idx2"); inr2 = e.tmp(f"{p}inr2"); ib2 = e.tmp(f"{p}ib2")
    ev2 = e.tmp(f"{p}ev2"); ov2 = e.tmp(f"{p}ov2"); cv2 = e.tmp(f"{p}cv2")
    e.insn(f"{bv2} = v_mov_b32_copy %{p}b2"); e.insn(f"{idx2} = v_add_u32 {bv2}, %ln")
    inr2_64 = e.tmp(f"{p}inr2_64"); e.insn(f"{inr2_64} = v_cmp_lt_u32 {idx2}, {ng_v2}"); e.insn(f"{inr2} = slice {inr2_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>"); v1_c2 = e.v_mov(1, f"{p}v1c2"); nm1_2 = e.tmp(f"{p}nm1_2"); idxc2 = e.tmp(f"{p}idxc2"); e.insn(f"{nm1_2} = v_sub_nc_u32 {ng_v2}, {v1_c2}"); e.insn(f"{idxc2} = v_min_u32 {idx2}, {nm1_2}"); e.insn(f"{ib2} = v_lshlrev_b32_src0_inline {idxc2}, 2")
    e.insn(f"{ev2} = global_load_b32_saddr {ib2}, %grp_e")
    e.insn(f"{ov2} = global_load_b32_saddr {ib2}, %grp_off")
    e.insn(f"{cv2} = global_load_b32_saddr {ib2}, %grp_cnt")
    s_le0 = e.tmp(f"{p}sle0"); s_gt0 = e.tmp(f"{p}sgt0"); s_le1 = e.tmp(f"{p}sle1")
    s_gt1 = e.tmp(f"{p}sgt1"); s_le2 = e.tmp(f"{p}sle2"); s_gt2 = e.tmp(f"{p}sgt2")
    s_le0_64 = e.tmp(f"{p}s_le0_64"); e.insn(f"{s_le0_64} = v_cmp_le_u32 {cv2}, {th0v}"); e.insn(f"{s_le0} = slice {s_le0_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>"); s_gt0_64 = e.tmp(f"{p}s_gt0_64"); e.insn(f"{s_gt0_64} = v_cmp_gt_u32 {cv2}, {th0v}"); e.insn(f"{s_gt0} = slice {s_gt0_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    s_le1_64 = e.tmp(f"{p}s_le1_64"); e.insn(f"{s_le1_64} = v_cmp_le_u32 {cv2}, {th1v}"); e.insn(f"{s_le1} = slice {s_le1_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>"); s_gt1_64 = e.tmp(f"{p}s_gt1_64"); e.insn(f"{s_gt1_64} = v_cmp_gt_u32 {cv2}, {th1v}"); e.insn(f"{s_gt1} = slice {s_gt1_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    s_le2_64 = e.tmp(f"{p}s_le2_64"); e.insn(f"{s_le2_64} = v_cmp_le_u32 {cv2}, {th2v}"); e.insn(f"{s_le2} = slice {s_le2_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>"); s_gt2_64 = e.tmp(f"{p}s_gt2_64"); e.insn(f"{s_gt2_64} = v_cmp_gt_u32 {cv2}, {th2v}"); e.insn(f"{s_gt2} = slice {s_gt2_64}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
    sm1r = e.tmp(f"{p}sm1r"); e.insn(f"{sm1r} = s_and_b32 {s_gt0}, {s_le1}")
    sm2r = e.tmp(f"{p}sm2r"); e.insn(f"{sm2r} = s_and_b32 {s_gt1}, {s_le2}")
    masks_raw = [s_le0, sm1r, sm2r, s_gt2]
    next_os = []
    # Serial per-lane write inside wave only for matching lanes via uniform mask loop (v_ff1_u32_b32)!
    for ti in range(4):
        mm = e.tmp(f"{p}smm_{ti}"); e.insn(f"{mm} = s_and_b32 {masks_raw[ti]}, {inr2}")
        e.insn(f"low.br ^{p}_sc{ti}({mm}: reg<amdgpu.sgpr>, %{p}o{ti}: reg<amdgpu.sgpr>)")
        e.label(f"^{p}_sc{ti}(%{p}rm{ti}: reg<amdgpu.sgpr>, %{p}ro{ti}: reg<amdgpu.sgpr>)")
        nz = e.tmp(f"{p}nz_{ti}"); e.insn(f"{nz} = s_cmp_lg_i32 %{p}rm{ti}, {s0}")
        e.insn(f"low.cond_br {nz}, ^{p}_sw{ti}, ^{p}_sd{ti} : reg<amdgpu.scc>")
        e.label(f"^{p}_sw{ti}")
        neg = e.tmp(f"{p}neg_{ti}"); lsb = e.tmp(f"{p}lsb_{ti}"); bel = e.tmp(f"{p}bel_{ti}")
        fl = e.tmp(f"{p}fl_{ti}"); flb = e.tmp(f"{p}flb_{ti}")
        e.insn(f"{neg} = s_sub_u32 {s0}, %{p}rm{ti}")
        e.insn(f"{lsb} = s_and_b32 %{p}rm{ti}, {neg}")
        e.insn(f"{bel} = s_sub_u32 {lsb}, {s1}")
        e.insn(f"{fl} = s_bcnt1_i32_b32 {bel}")
        flbs = e.tmp(f"{p}flbs_{ti}"); e.insn(f"{flbs} = s_lshl_b32 {fl}, {s2}"); e.insn(f"{flb} = v_mov_b32_copy {flbs}")
        ev_s = e.tmp(f"{p}evs_{ti}"); ov_s = e.tmp(f"{p}ovs_{ti}"); cv_s = e.tmp(f"{p}cvs_{ti}")
        # Read lane fl's (e, off, cnt) via ds_bpermute_b32!
        e.insn(f"{ev_s} = ds_bpermute_b32 {flb}, {ev2}")
        e.insn(f"{ov_s} = ds_bpermute_b32 {flb}, {ov2}")
        e.insn(f"{cv_s} = ds_bpermute_b32 {flb}, {cv2}")
        ob_s = e.tmp(f"{p}obs_{ti}"); dst_s = e.tmp(f"{p}dsts_{ti}"); dst_v = e.tmp(f"{p}dstv_{ti}")
        e.insn(f"{ob_s} = s_lshl_b32 %{p}ro{ti}, {s2}"); e.insn(f"{dst_s} = s_add_u32 {t_off_s[ti]}, {ob_s}")
        e.insn(f"{dst_v} = v_mov_b32_copy {dst_s}")
        e.insn(f"global_store_b32_saddr {dst_v}, {ev_s}, %t_grp_e")
        e.insn(f"global_store_b32_saddr {dst_v}, {ov_s}, %t_grp_off")
        e.insn(f"global_store_b32_saddr {dst_v}, {cv_s}, %t_grp_cnt")
        nrm = e.tmp(f"{p}nrm_{ti}"); nro = e.tmp(f"{p}nro_{ti}")
        e.insn(f"{nrm} = s_xor_b32 %{p}rm{ti}, {lsb}")
        e.insn(f"{nro} = s_add_u32 %{p}ro{ti}, {s1}")
        e.insn(f"low.br ^{p}_sc{ti}({nrm}: reg<amdgpu.sgpr>, {nro}: reg<amdgpu.sgpr>)")
        e.label(f"^{p}_sd{ti}")
        next_os.append(f"%{p}ro{ti}")
    bn2 = e.tmp(f"{p}bn2"); e.insn(f"{bn2} = s_add_u32 %{p}b2, {e.s_mov(32, f'{p}s32b')}")
    e.insn(f"low.br ^{p}_c2({bn2}: reg<amdgpu.sgpr>, {', '.join(f'{o}: reg<amdgpu.sgpr>' for o in next_os)})")

    e.label(f"^{p}_done")
    e.insn("return")
    e.emit("}")
    e.emit(f'kernel.def export("{fn_name}") @{fn_name}() {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w512 = index.constant 512 : index")
    e.emit("  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%w512, %one, %one) : index")
    e.emit("} launch(%grp_e: buffer, %grp_off: buffer, %grp_cnt: buffer, %num_grp: buffer, %t_grp_e: buffer, %t_grp_off: buffer, %t_grp_cnt: buffer, %t_num_grp: buffer, %tier_cap: i32, %thr0: i32, %thr1: i32, %thr2: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{fn_name}(%tv, %grp_e, %grp_off, %grp_cnt, %num_grp, %t_grp_e, %t_grp_off, %t_grp_cnt, %t_num_grp, %tier_cap, %thr0, %thr1, %thr2)")
    e.emit("      : (vector<1xi32>, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")

if __name__ == "__main__":
    e = g.Emitter()
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()
    emit_plan_split_4tier(e, "htr_w11_moe_plan_split_4tier")
    with open("kernels/plan_split_4tier.loom", "w") as f:
        f.write(e.text())
