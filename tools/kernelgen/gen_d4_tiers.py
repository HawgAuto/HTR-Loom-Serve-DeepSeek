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
    if k4 == 7:
        r4 = e.tmp(f"{tag}r4_7"); p4 = e.tmp(f"{tag}p4_7")
        c4 = e.v_mov(4, f"{tag}c4_7"); bf = e.tmp(f"{tag}bof7")
        e.insn(f"{r4} = v_lshlrev_b32_src0_inline {r_v}, 2")
        e.insn(f"{p4} = v_add_u32 {r4}, {c4}")
        e.insn(f"{bf} = v_and_b32_src0_inline {p4}, 31")
        return bf
    if k4 == 10:
        c_s0 = e.v_mov(0x07060504, f"{tag}cs0_10"); c_st = e.v_mov(0x01010101, f"{tag}cst_10")
        t = e.tmp(f"{tag}t10"); tm = e.tmp(f"{tag}tm10"); bf = e.tmp(f"{tag}bof10")
        e.insn(f"{t} = v_and_b32_src0_inline {r_v}, 3")
        e.insn(f"{tm} = v_mul_lo_u32 {t}, {c_st}")
        e.insn(f"{bf} = v_sub_nc_u32 {c_s0}, {tm}")
        return bf
    if k4 == 12:
        odd = e.tmp(f"{tag}odd12"); bf = e.tmp(f"{tag}bof12")
        e.insn(f"{odd} = v_and_b32_src0_inline {r_v}, 1")
        e.insn(f"{bf} = v_lshlrev_b32_src0_inline {odd}, 4")
        return bf
    raise ValueError(k4)

def emit_moe_t16_or_m3_iu8(e, name, pfx, max_ch):
    """Pure-Loom grouped IU8 WMMA kernel for compact MoE buckets:
      max_ch = 1 -> htr_w11_moe_t16_soa_iu8         (M_e in [1..16], super_g [5..16], LDS=9,472 B)
      max_ch = 3 -> htr_w11_moe_m3_32x128_soa_iu8   (M_e in [1..48], prefill [9..48], LDS=12,032 B)
    Grid: (M/128, max_tier_grp, 1), Block: 256 (8 waves = 8 x 16 = 128 output rows!).
    Exact same ABI as htr_w11_moe_qraw_wmma_iu8_soa_kswitch (drop-in replacement!).
    """
    HOT_MOE_K4 = [4, 5, 6, 7, 8, 10, 12]
    p = pfx
    w_bytes = 8192                 # 8 waves x 4 kt x 256 B
    x_buf_size = 1280 * max_ch     # max_ch x 16 tokens x 80 B (16 B aligned!)
    # Ensure epilogue LDS (max 16 tokens x 516 B = 8,256 B) fits inside lds_bytes!
    lds_bytes = max(w_bytes + x_buf_size, 8256)
    lds_bytes = (lds_bytes + 15) & ~15

    e.emit(f"// {name} (blk=256, max_ch={max_ch}, LDS={lds_bytes})")
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(")
    args = [
        "%tid: reg<amdgpu.vgpr>", "%bx: reg<amdgpu.sgpr>", "%by: reg<amdgpu.sgpr>",
        "%qw_pool: reg<amdgpu.sgpr x2>", "%meta: reg<amdgpu.sgpr x2>", "%x_i8: reg<amdgpu.sgpr x2>",
        "%ascale: reg<amdgpu.sgpr x2>", "%abias: reg<amdgpu.sgpr x2>",
        "%grp_e: reg<amdgpu.sgpr x2>", "%grp_off: reg<amdgpu.sgpr x2>", "%grp_cnt: reg<amdgpu.sgpr x2>",
        "%sorted_sl: reg<amdgpu.sgpr x2>", "%sorted_tk: reg<amdgpu.sgpr x2>", "%num_grp: reg<amdgpu.sgpr x2>",
        "%scales: reg<amdgpu.sgpr x2>", "%sv: reg<amdgpu.sgpr x2>", "%out: reg<amdgpu.sgpr x2>",
        "%M: reg<amdgpu.sgpr>", "%N: reg<amdgpu.sgpr>", "%x_per_slot: reg<amdgpu.sgpr>",
    ]
    for i, a in enumerate(args):
        e.emit(f"    {a}{'' if i == len(args)-1 else ','}")
    e.emit(") asm {")
    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {lds_bytes}}} : low.storage<workgroup>")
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
    qs = {k: e.s_mov(k, f"{p}s{k}") for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 30, 32)}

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

    # Load meta[eid]
    m_bo = e.tmp(f"{p}mbo"); m_bov = e.tmp(f"{p}mbov")
    e.insn(f"{m_bo} = s_lshl_b32 {eid_s}, {qs[4]}")
    e.insn(f"{m_bov} = v_mov_b32_copy {m_bo}")
    wl_v = e.tmp(f"{p}wlv"); wh_v = e.tmp(f"{p}whv"); il_v = e.tmp(f"{p}ilv")
    wl_s = e.tmp(f"{p}wls"); wh_s = e.tmp(f"{p}whs"); il_s = e.tmp(f"{p}ils"); k4_s = e.tmp(f"{p}k4s")
    e.insn(f"{wl_v} = global_load_b32_saddr {m_bov}, %meta")
    e.insn(f"{wh_v} = global_load_b32_saddr {m_bov}, %meta {{offset = 4}}")
    e.insn(f"{il_v} = global_load_b32_saddr {m_bov}, %meta {{offset = 8}}")
    e.insn(f"{wl_s} = v_readfirstlane_b32 {wl_v}")
    e.insn(f"{wh_s} = v_readfirstlane_b32 {wh_v}")
    e.insn(f"{il_s} = v_readfirstlane_b32 {il_v}")
    e.insn(f"{k4_s} = s_and_b32 {il_s}, {e.s_mov(0xFF, f'{p}sff')}")
    bo_lo = e.tmp(f"{p}bolo"); bo_h0 = e.tmp(f"{p}boh0"); bo_h1 = e.tmp(f"{p}boh1"); bo_hi = e.tmp(f"{p}bohi")
    e.insn(f"{bo_lo} = s_lshl_b32 {wl_s}, {qs[2]}")
    e.insn(f"{bo_h0} = s_lshr_b32 {wl_s}, {qs[30]}")
    e.insn(f"{bo_h1} = s_lshl_b32 {wh_s}, {qs[2]}")
    e.insn(f"{bo_hi} = s_or_b32 {bo_h0}, {bo_h1}")
    qw_exp_ptr = e.ptr_add_s_u64("%qw_pool", bo_lo, bo_hi)

    # Precompute X global addresses for up to max_ch x 16 tokens (256 threads = 64 tok x 4 kv!)
    # For max_ch=1 (16 tok): threads 0..63 load 16 tok x 4 kv = 1 load; threads 64..255 skip X load!
    # For max_ch=3 (48 tok): threads 0..191 load 48 tok x 4 kv = 1 load; threads 192..255 skip!
    cm1_s = e.tmp(f"{p}cm1"); cm1_v = e.tmp(f"{p}cm1v"); off_sv = e.tmp(f"{p}offsv")
    e.insn(f"{cm1_s} = s_sub_u32 {cnt_s}, {qs[1]}")
    e.insn(f"{cm1_v} = v_mov_b32_copy {cm1_s}")
    e.insn(f"{off_sv} = v_mov_b32_copy {off_s}")
    t_loc = e.tmp(f"{p}tloc"); k_vec = e.tmp(f"{p}kvec"); k_b16 = e.tmp(f"{p}kb16")
    t_cl = e.tmp(f"{p}tcl"); oi = e.tmp(f"{p}oi"); ob = e.tmp(f"{p}ob")
    e.insn(f"{t_loc} = v_lshrrev_b32_src0_inline %tid, 2")
    e.insn(f"{k_vec} = v_and_b32_src0_inline %tid, 3")
    e.insn(f"{k_b16} = v_lshlrev_b32_src0_inline {k_vec}, 4")
    e.insn(f"{t_cl} = v_min_u32 {t_loc}, {cm1_v}")
    e.insn(f"{oi} = v_add_u32 {off_sv}, {t_cl}")
    e.insn(f"{ob} = v_lshlrev_b32_src0_inline {oi}, 2")
    tk_v = e.tmp(f"{p}tkv"); n_v = e.v_mov_copy("%N", f"{p}nv"); xr = e.tmp(f"{p}xr"); xcoop = e.tmp(f"{p}xc")
    e.insn(f"{tk_v} = global_load_b32_saddr {ob}, %sorted_tk")
    e.insn(f"{xr} = v_mul_lo_u32 {tk_v}, {n_v}")
    e.insn(f"{xcoop} = v_add_u32 {xr}, {k_b16}")

    # X LDS offsets (stride 80 B per token, starting at 8192)
    c_80 = e.v_mov(80, f"{p}c80"); c_8k = e.v_mov(w_bytes, f"{p}c8k")
    xw0 = e.tmp(f"{p}xw0"); xw1 = e.tmp(f"{p}xw1"); xw2 = e.tmp(f"{p}xw2"); xwr_l = e.tmp(f"{p}xwr")
    e.insn(f"{xw0} = v_mul_lo_u32 {t_loc}, {c_80}")
    e.insn(f"{xw1} = v_add_u32 {xw0}, {k_b16}")
    e.insn(f"{xw2} = v_add_u32 %lds_base, {c_8k}")
    e.insn(f"{xwr_l} = v_add_u32 {xw2}, {xw1}")
    # X read offset: 8192 + r*80 (+ wt*1280 + kt*16)
    xrd0 = e.tmp(f"{p}xrd0"); xrd_l = e.tmp(f"{p}xrdl")
    e.insn(f"{xrd0} = v_mul_lo_u32 %r, {c_80}")
    e.insn(f"{xrd_l} = v_add_u32 {xw2}, {xrd0}")

    # W LDS offsets: wave w owns rows [bx*128 + w*16 .. +15], half in {0,1} decodes ksub {half, half+2}!
    # Write: w*1024 + (half*256) + r*16 (+512 for ksub+2)
    # Read:  w*1024 + kt*256 + r*16
    w1k_s = e.tmp(f"{p}w1ks"); w1k_v = e.tmp(f"{p}w1kv"); rx16 = e.tmp(f"{p}rx16"); hx256 = e.tmp(f"{p}hx256")
    rdw_a = e.tmp(f"{p}rdwa"); rdw_l = e.tmp(f"{p}rdwl"); wrw_l = e.tmp(f"{p}wrwl")
    e.insn(f"{w1k_s} = s_lshl_b32 %w_s, {qs[10]}")
    e.insn(f"{w1k_v} = v_mov_b32_copy {w1k_s}")
    e.insn(f"{rx16} = v_lshlrev_b32_src0_inline %r, 4")
    e.insn(f"{hx256} = v_lshlrev_b32_src0_inline %half, 8")
    e.insn(f"{rdw_a} = v_add_u32 %lds_base, {w1k_v}")
    e.insn(f"{rdw_l} = v_add_u32 {rdw_a}, {rx16}")
    e.insn(f"{wrw_l} = v_add_u32 {rdw_l}, {hx256}")

    # Uniform check: active X-loading waves (t16: w<2, m3: w<6)
    is_xld = e.tmp(f"{p}ixld")
    e.insn(f"{is_xld} = s_cmp_lt_u32 %w_s, {e.s_mov(2 * max_ch, f'{p}sxlw')}")

    nt_s = e.tmp(f"{p}nt"); wg_mt = e.tmp(f"{p}wgmt"); w_mt = e.tmp(f"{p}wmt")
    e.insn(f"{nt_s} = s_lshr_b32 %N, {qs[4]}")
    e.insn(f"{wg_mt} = s_lshl_b32 %bx, {qs[3]}")
    e.insn(f"{w_mt} = s_add_u32 {wg_mt}, %w_s")

    def emit_k4_loop(k4, n_ch, qw_ptr_k, lkg):
        lp = f"{p}_{n_ch}_{k4}"
        zv_p = e.v_mov(0, f"{lp}zvp")
        z8s = []
        for zi in range(n_ch):
            z8 = e.tmp(f"{lp}z8_{zi}")
            e.insn(f"{z8} = concat({zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>")
            z8s.append(z8)
        boff0 = compute_boff(e, "%r", k4, f"{lp}bf_")

        def issue_rw_pair(kg_s, tag):
            W_l = 2 * k4; mask_l = 7 if (W_l & 3) == 0 else 15
            lo_s = e.tmp(f"{lp}klo_{tag}"); lo_v = e.tmp(f"{lp}klv_{tag}")
            ks0 = e.tmp(f"{lp}ks0_{tag}"); ks1 = e.tmp(f"{lp}ks1_{tag}"); h2 = e.tmp(f"{lp}h2_{tag}")
            e.insn(f"{lo_s} = s_and_b32 {kg_s}, {e.s_mov(mask_l, f'{lp}km_{tag}')}")
            e.insn(f"{lo_v} = v_mov_b32_copy {lo_s}")
            e.insn(f"{ks0} = v_or_b32 %half, {lo_v}")
            e.insn(f"{h2} = v_or_b32 %half, {e.v_mov(2, f'{lp}c2_{tag}')}")
            e.insn(f"{ks1} = v_or_b32 {h2}, {lo_v}")
            rw0 = e.load_soa_row_states_k4_words(qw_ptr_k, ks0, "%r", k4, f"{lp}sr0_{tag}_", nt=True, kg_s=kg_s)
            rw1 = e.load_soa_row_states_k4_words(qw_ptr_k, ks1, "%r", k4, f"{lp}sr1_{tag}_", nt=True, kg_s=kg_s)
            return (rw0[0] if isinstance(rw0, tuple) else rw0), (rw1[0] if isinstance(rw1, tuple) else rw1)

        def emit_body(kg_s, xa_v, accs_in, tag):
            e.insn("low.schedule.phase")
            rw0, rw1 = issue_rw_pair(kg_s, tag)
            e.insn(f"low.cond_br {is_xld}, ^{lp}_xl_{tag}, ^{lp}_xd_{tag} : reg<amdgpu.scc>")
            e.label(f"^{lp}_xl_{tag}")
            xv = e.tmp(f"{lp}xv_{tag}")
            e.insn(f"{xv} = global_load_b128_saddr {xa_v}, %x_i8")
            e.insn(f"ds_write_b128 {xwr_l}, {xv}")
            e.insn(f"low.br ^{lp}_xd_{tag}")
            e.label(f"^{lp}_xd_{tag}")
            e.insn("low.schedule.phase")
            zv = e.v_mov(0, f"{lp}zv_{tag}"); ga = e.v_mov(g.GEN_A, f"{lp}ga_{tag}")
            gb = e.v_mov(g.GEN_B, f"{lp}gb_{tag}"); bu8 = e.v_mov(g.IU8_SAD_BIAS, f"{lp}bu8_{tag}")
            s6420 = e.v_mov(g.IU8_SEL_6420, f"{lp}s6420_{tag}")
            m16 = e.v_mov(0xFFFF, f"{lp}m16_{tag}"); c32 = e.v_mov(32, f"{lp}c32_{tag}")
            sts0 = e.finish_row_states_k4(rw0, boff0, k4, m16, zv, c32)
            u0 = e.emit_rdna24_decode_u8x16(sts0, ga, gb, zv, bu8, s6420)
            q0 = e.tmp(f"{lp}q0_{tag}")
            e.insn(f"{q0} = concat({u0[0]}, {u0[1]}, {u0[2]}, {u0[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            e.insn(f"ds_write_b128 {wrw_l}, {q0}")
            if k4 in (10, 12): e.insn("low.schedule.phase")
            sts1 = e.finish_row_states_k4(rw1, boff0, k4, m16, zv, c32)
            u1 = e.emit_rdna24_decode_u8x16(sts1, ga, gb, zv, bu8, s6420)
            q1 = e.tmp(f"{lp}q1_{tag}")
            e.insn(f"{q1} = concat({u1[0]}, {u1[1]}, {u1[2]}, {u1[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            e.insn(f"ds_write_b128 {wrw_l}, {q1} {{offset = 512}}")
            e.insn("s_barrier")
            e.insn("low.schedule.phase")
            acs = list(accs_in)
            for kt_i in range(4):
                bf = e.tmp(f"{lp}bf_{tag}_{kt_i}")
                wof = f" {{offset = {kt_i * 256}}}" if kt_i else ""
                e.insn(f"{bf} = ds_read_b128 {rdw_l}{wof}")
                for wt_i in range(n_ch):
                    af = e.tmp(f"{lp}af_{tag}_{kt_i}_{wt_i}")
                    xof = wt_i * 1280 + kt_i * 16
                    xofs = f" {{offset = {xof}}}" if xof else ""
                    e.insn(f"{af} = ds_read_b128 {xrd_l}{xofs}")
                    ao = e.tmp(f"{lp}ao_{tag}_{kt_i}_{wt_i}")
                    e.insn(f"{ao} = v_wmma_i32_16x16x16_iu8 {af}, {bf}, {acs[wt_i]} {{neg_lo = 1, neg_hi = 1}}")
                    acs[wt_i] = ao
            e.insn("s_barrier")
            return acs

        p_in = [f"{qs[0]}: reg<amdgpu.sgpr>", f"{xcoop}: reg<amdgpu.vgpr>"] + [f"{z8s[i]}: reg<amdgpu.vgpr x8>" for i in range(n_ch)]
        e.insn(f"low.br ^{lp}_l({', '.join(p_in)})")
        p_ar = [f"%{lp}kg: reg<amdgpu.sgpr>", f"%{lp}xa: reg<amdgpu.vgpr>"] + [f"%{lp}a{i}: reg<amdgpu.vgpr x8>" for i in range(n_ch)]
        e.label(f"^{lp}_l({', '.join(p_ar)})")
        kl = e.tmp(f"{lp}kl"); e.insn(f"{kl} = s_cmp_lt_u32 %{lp}kg, {nt_s}")
        e.insn(f"low.cond_br {kl}, ^{lp}_b, ^{lp}_d : reg<amdgpu.scc>")
        e.label(f"^{lp}_b")
        ac_n = emit_body(f"%{lp}kg", f"%{lp}xa", [f"%{lp}a{i}" for i in range(n_ch)], "m")
        kgn = e.tmp(f"{lp}kgn"); xan = e.tmp(f"{lp}xan")
        e.insn(f"{kgn} = s_add_u32 %{lp}kg, {qs[4]}")
        e.insn(f"{xan} = v_add_u32 %{lp}xa, {e.v_mov(64, f'{lp}c64')}")
        pn = [f"{kgn}: reg<amdgpu.sgpr>", f"{xan}: reg<amdgpu.vgpr>"] + [f"{ac_n[i]}: reg<amdgpu.vgpr x8>" for i in range(n_ch)]
        e.insn(f"low.br ^{lp}_l({', '.join(pn)})")
        e.label(f"^{lp}_d")
        ep_in = [f"%{lp}a{i}: reg<amdgpu.vgpr x8>" for i in range(n_ch)]
        for _ in range(max_ch - n_ch):
            zd = e.tmp(f"{lp}zd_{_}")
            e.insn(f"{zd} = concat({zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>")
            ep_in.append(f"{zd}: reg<amdgpu.vgpr x8>")
        ep_in.append(f"{e.s_mov(n_ch, f'{lp}nch')}: reg<amdgpu.sgpr>")
        e.insn(f"low.br ^{p}_ep({', '.join(ep_in)})")

    for k4 in HOT_MOE_K4:
        is_k = e.tmp(f"{p}isk{k4}")
        e.insn(f"{is_k} = s_cmp_eq_i32 {k4_s}, {e.s_mov(k4, f'{p}sk{k4}')}")
        e.insn(f"low.cond_br {is_k}, ^{p}_k{k4}, ^{p}_nx{k4} : reg<amdgpu.scc>")
        e.label(f"^{p}_k{k4}")
        W = 2 * k4
        qp_k = e.soa_mg_base(e, qw_exp_ptr, w_mt, nt_s, W, f"{p}smg{k4}")
        lkg = e.tmp(f"{p}lkg{k4}")
        e.insn(f"{lkg} = s_sub_u32 {nt_s}, {qs[4]}")
        if max_ch == 1:
            emit_k4_loop(k4, 1, qp_k, lkg)
        else:
            gt16 = e.tmp(f"{p}g16_{k4}"); gt32 = e.tmp(f"{p}g32_{k4}")
            e.insn(f"{gt32} = s_cmp_gt_u32 {cnt_s}, {qs[32]}")
            e.insn(f"low.cond_br {gt32}, ^{p}_k{k4}_3, ^{p}_k{k4}_l32 : reg<amdgpu.scc>")
            e.label(f"^{p}_k{k4}_3"); emit_k4_loop(k4, 3, qp_k, lkg)
            e.label(f"^{p}_k{k4}_l32")
            e.insn(f"{gt16} = s_cmp_gt_u32 {cnt_s}, {qs[16]}")
            e.insn(f"low.cond_br {gt16}, ^{p}_k{k4}_2, ^{p}_k{k4}_1 : reg<amdgpu.scc>")
            e.label(f"^{p}_k{k4}_2"); emit_k4_loop(k4, 2, qp_k, lkg)
            e.label(f"^{p}_k{k4}_1"); emit_k4_loop(k4, 1, qp_k, lkg)
        e.label(f"^{p}_nx{k4}")
    e.insn(f"low.br ^{p}_exit")

    # Epilogue: for each ch in 0..n_ch-1, write 16 tokens x 128 cols to LDS (8256 B) -> FWHT-128 + sv + b64 NT!
    ep_args = ", ".join(f"%{p}_ea{i}: reg<amdgpu.vgpr x8>" for i in range(max_ch)) + f", %{p}_ench: reg<amdgpu.sgpr>"
    e.label(f"^{p}_ep({ep_args})")
    e.insn("low.schedule.phase")
    sc_rb = e.tmp(f"{p}scrb"); sc_eo = e.tmp(f"{p}sceo"); bx256 = e.tmp(f"{p}bx256"); wm32 = e.tmp(f"{p}wm32")
    sc_b0 = e.tmp(f"{p}scb0"); sc_b1 = e.tmp(f"{p}scb1"); sc_bv = e.tmp(f"{p}scbv")
    r_sh1 = e.tmp(f"{p}rsh1"); r_b4 = e.tmp(f"{p}rb4"); sc_ad = e.tmp(f"{p}scad")
    e.insn(f"{sc_rb} = s_lshl_b32 %M, {qs[1]}")
    e.insn(f"{sc_eo} = s_mul_i32 {eid_s}, {sc_rb}")
    e.insn(f"{bx256} = s_lshl_b32 %bx, {qs[8]}")
    e.insn(f"{wm32} = s_lshl_b32 %w_s, {qs[5]}")
    e.insn(f"{sc_b0} = s_add_u32 {sc_eo}, {bx256}")
    e.insn(f"{sc_b1} = s_add_u32 {sc_b0}, {wm32}")
    e.insn(f"{sc_bv} = v_mov_b32_copy {sc_b1}")
    e.insn(f"{r_sh1} = v_lshrrev_b32_src0_inline %r, 1")
    e.insn(f"{r_b4} = v_lshlrev_b32_src0_inline {r_sh1}, 2")
    e.insn(f"{sc_ad} = v_add_u32 {sc_bv}, {r_b4}")
    sc_u = e.tmp(f"{p}scu"); sc_lo = e.tmp(f"{p}sclo"); sc_hi = e.tmp(f"{p}schi")
    r_odd = e.tmp(f"{p}rodd"); is_odd = e.tmp(f"{p}iodd"); sc_m = e.tmp(f"{p}scm")
    e.insn(f"{sc_u} = global_load_b32_saddr {sc_ad}, %scales")
    e.insn(f"{sc_lo} = v_cvt_f32_f16 {sc_u}")
    e.insn(f"{sc_hi} = v_cvt_f32_f16_input_high {sc_u}")
    e.insn(f"{r_odd} = v_and_b32_src0_inline %r, 1")
    e.insn(f"{is_odd} = v_cmp_ne_i32 {r_odd}, {qv0}")
    e.insn(f"{sc_m} = v_cndmask_b32 {sc_lo}, {sc_hi}, {is_odd}")

    sv_rb = e.tmp(f"{p}svrb"); sv_eo = e.tmp(f"{p}sveo"); bx16 = e.tmp(f"{p}bx16"); sv_b0 = e.tmp(f"{p}svb0")
    sv_bv = e.tmp(f"{p}svbv"); lw_sv = e.tmp(f"{p}lwsv"); lwx4 = e.tmp(f"{p}lwx4")
    sad = e.tmp(f"{p}sad"); su32 = e.tmp(f"{p}su32"); lnsv = e.tmp(f"{p}lnsv"); svsh = e.tmp(f"{p}svsh"); sv4 = e.tmp(f"{p}sv4")
    e.insn(f"{sv_rb} = s_lshr_b32 %M, {qs[2]}")
    e.insn(f"{sv_eo} = s_mul_i32 {eid_s}, {sv_rb}")
    e.insn(f"{bx16} = s_lshl_b32 %bx, {qs[4]}")
    e.insn(f"{sv_b0} = s_add_u32 {sv_eo}, {bx16}")
    e.insn(f"{sv_bv} = v_mov_b32_copy {sv_b0}")
    e.insn(f"{lw_sv} = v_lshrrev_b32_src0_inline %lane, 3")
    e.insn(f"{lwx4} = v_lshlrev_b32_src0_inline {lw_sv}, 2")
    e.insn(f"{sad} = v_add_u32 {sv_bv}, {lwx4}")
    e.insn(f"{su32} = global_load_b32_saddr {sad}, %sv")
    e.insn(f"{lnsv} = v_and_b32_src0_inline %lane, 7")
    e.insn(f"{svsh} = v_lshlrev_b32_src0_inline {lnsv}, 2")
    e.insn(f"{sv4} = v_lshrrev_b32 {svsh}, {su32}")
    sv_ms = []
    for j in range(4):
        ss = sv4 if j == 0 else e.tmp(f"{p}svs_{j}")
        if j > 0: e.insn(f"{ss} = v_lshrrev_b32_src0_inline {sv4}, {j}")
        sb = e.tmp(f"{p}svb_{j}"); sm = e.tmp(f"{p}svm_{j}")
        e.insn(f"{sb} = v_and_b32_src0_inline {ss}, 1")
        e.insn(f"{sm} = v_lshlrev_b32_src0_inline {sb}, 31")
        sv_ms.append(sm)

    s_516 = e.s_mov(516, f"{p}s516"); c_516 = e.v_mov(516, f"{p}c516")
    w16s = e.tmp(f"{p}ew16s"); w16v = e.tmp(f"{p}ew16v"); mh = e.tmp(f"{p}emh"); mhb = e.tmp(f"{p}emhb")
    h516 = e.tmp(f"{p}eh516"); lwr0 = e.tmp(f"{p}elwr0"); lwr = e.tmp(f"{p}elwr")
    e.insn(f"{w16s} = s_lshl_b32 %w_s, {qs[4]}"); e.insn(f"{w16v} = v_mov_b32_copy {w16s}")
    e.insn(f"{mh} = v_add_u32 {w16v}, %r"); e.insn(f"{mhb} = v_lshlrev_b32_src0_inline {mh}, 2")
    e.insn(f"{h516} = v_mul_lo_u32 %half, {c_516}")
    e.insn(f"{lwr0} = v_add_u32 %lds_base, {h516}"); e.insn(f"{lwr} = v_add_u32 {lwr0}, {mhb}")
    w516_s = e.tmp(f"{p}ew516s"); w516_v = e.tmp(f"{p}ew516v"); lx16_e = e.tmp(f"{p}elx16")
    lrd0 = e.tmp(f"{p}elrd0"); lrd = e.tmp(f"{p}elrd")
    e.insn(f"{w516_s} = s_mul_i32 %w_s, {s_516}"); e.insn(f"{w516_v} = v_mov_b32_copy {w516_s}")
    e.insn(f"{lx16_e} = v_lshlrev_b32_src0_inline %lane, 4")
    e.insn(f"{lrd0} = v_add_u32 %lds_base, {w516_v}"); e.insn(f"{lrd} = v_add_u32 {lrd0}, {lx16_e}")

    c_inv = e.v_mov(g.U32_CBSCALE_INV_SQRT128, f"{p}cinv")
    c_7fff = e.v_mov(g.U32_7FFF, f"{p}c7fff"); c_bsel = e.v_mov(g.SEL_BF16_PK, f"{p}cbsel")
    out_rb = e.tmp(f"{p}eorb"); blk_b = e.tmp(f"{p}eblb"); lx8_e = e.tmp(f"{p}elx8")
    e.insn(f"{out_rb} = s_lshl_b32 %M, {qs[1]}"); e.insn(f"{blk_b} = s_lshl_b32 %bx, {qs[8]}")
    e.insn(f"{lx8_e} = v_lshlrev_b32_src0_inline %lane, 3")

    e.insn(f"low.br ^{p}_epl({qs[0]}: reg<amdgpu.sgpr>, {', '.join(f'%{p}_ea{i}: reg<amdgpu.vgpr x8>' for i in range(max_ch))})")
    e.label(f"^{p}_epl(%{p}_eci: reg<amdgpu.sgpr>, {', '.join(f'%{p}_ec{i}: reg<amdgpu.vgpr x8>' for i in range(max_ch))})")
    eok = e.tmp(f"{p}eok"); e.insn(f"{eok} = s_cmp_lt_u32 %{p}_eci, %{p}_ench")
    e.insn(f"low.cond_br {eok}, ^{p}_epb, ^{p}_exit : reg<amdgpu.scc>")
    e.label(f"^{p}_epb")
    tb0_s = e.tmp(f"{p}tb0s"); tb0_v = e.tmp(f"{p}tb0v")
    e.insn(f"{tb0_s} = s_lshl_b32 %{p}_eci, {qs[4]}"); e.insn(f"{tb0_v} = v_mov_b32_copy {tb0_s}")
    for j in range(8):
        tl = e.tmp(f"{p}etl_{j}"); tcv = e.tmp(f"{p}etcv_{j}"); tcc = e.tmp(f"{p}etcc_{j}")
        oi_e = e.tmp(f"{p}eoi_{j}"); ob_e = e.tmp(f"{p}eob_{j}"); etk = e.tmp(f"{p}etk_{j}")
        mb = e.tmp(f"{p}emb_{j}"); asc = e.tmp(f"{p}easc_{j}"); abi = e.tmp(f"{p}eabi_{j}")
        ev = e.tmp(f"{p}eev_{j}"); fv = e.tmp(f"{p}efv_{j}"); dv = e.tmp(f"{p}edv_{j}")
        s1v = e.tmp(f"{p}es1v_{j}"); ov = e.tmp(f"{p}eov_{j}")
        e.insn(f"{tl} = v_add_u32 %half, {e.v_mov(2*j, f'{p}e2j_{j}')}")
        e.insn(f"{tcv} = v_add_u32 {tb0_v}, {tl}")
        e.insn(f"{tcc} = v_min_u32 {tcv}, {cm1_v}")
        e.insn(f"{oi_e} = v_add_u32 {off_sv}, {tcc}")
        e.insn(f"{ob_e} = v_lshlrev_b32_src0_inline {oi_e}, 2")
        e.insn(f"{etk} = global_load_b32_saddr {ob_e}, %sorted_tk")
        e.insn(f"{mb} = v_lshlrev_b32_src0_inline {etk}, 2")
        e.insn(f"{asc} = global_load_b32_saddr {mb}, %ascale")
        e.insn(f"{abi} = global_load_b32_saddr {mb}, %abias")
        e.insn(f"{ev} = slice %{p}_ec0[{j}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
        e.insn(f"{fv} = v_cvt_f32_i32 {ev}"); e.insn(f"{dv} = v_add_f32 {fv}, {abi}")
        e.insn(f"{s1v} = v_mul_f32 {dv}, {asc}"); e.insn(f"{ov} = v_mul_f32 {s1v}, {sc_m}")
        of = f" {{offset = {j * 1032}}}" if j else ""
        e.insn(f"ds_write_b32 {lwr}, {ov}{of}")
    e.insn("s_barrier")
    # 8 waves process 2 tokens each (batch=0 -> token w_s, batch=1 -> token w_s+8)!
    for bi in range(2):
        bnx = f"^{p}_ebx{bi}"
        cg = e.tmp(f"{p}cg_{bi}"); cok = e.tmp(f"{p}cok_{bi}")
        e.insn(f"{cg} = s_add_u32 {tb0_s}, %w_s")
        if bi == 1:
            cg2 = e.tmp(f"{p}cg2_{bi}"); e.insn(f"{cg2} = s_add_u32 {cg}, {qs[8]}"); cg = cg2
        e.insn(f"{cok} = s_cmp_lt_u32 {cg}, {cnt_s}")
        e.insn(f"low.cond_br {cok}, ^{p}_edo{bi}, {bnx} : reg<amdgpu.scc>")
        e.label(f"^{p}_edo{bi}")
        yv = e.tmp(f"{p}yv_{bi}"); bo = f" {{offset = {8 * 516}}}" if bi else ""
        e.insn(f"{yv} = ds_read_b128 {lrd}{bo}")
        yr = [e.tmp(f"{p}yr_{bi}_{j}") for j in range(4)]
        for j in range(4): e.insn(f"{yr[j]} = slice {yv}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        hf = e.fwht128_wave4(yr, "%lane")
        yvs = []
        for j in range(4):
            ym = e.tmp(f"{p}ym_{bi}_{j}"); yx = e.tmp(f"{p}yx_{bi}_{j}")
            e.insn(f"{ym} = v_mul_f32 {hf[j]}, {c_inv}")
            e.insn(f"{yx} = v_xor_b32 {ym}, {sv_ms[j]}")
            yvs.append(yx)
        sl_oi = e.tmp(f"{p}sloi_{bi}"); sl_ob = e.tmp(f"{p}slob_{bi}"); sl_ov = e.tmp(f"{p}slov_{bi}")
        dst_sl = e.tmp(f"{p}dsl_{bi}"); dst_s = e.tmp(f"{p}dss_{bi}")
        e.insn(f"{sl_oi} = s_add_u32 {off_s}, {cg}")
        e.insn(f"{sl_ob} = s_lshl_b32 {sl_oi}, {qs[2]}")
        e.insn(f"{sl_ov} = v_mov_b32_copy {sl_ob}")
        e.insn(f"{dst_sl} = global_load_b32_saddr {sl_ov}, %sorted_sl")
        e.insn(f"{dst_s} = v_readfirstlane_b32 {dst_sl}")
        o_row = e.tmp(f"{p}or_{bi}"); o_bs = e.tmp(f"{p}obs_{bi}"); o_bv = e.tmp(f"{p}obv_{bi}"); o_ad = e.tmp(f"{p}oad_{bi}")
        e.insn(f"{o_row} = s_mul_i32 {dst_s}, {out_rb}")
        e.insn(f"{o_bs} = s_add_u32 {o_row}, {blk_b}")
        e.insn(f"{o_bv} = v_mov_b32_copy {o_bs}")
        e.insn(f"{o_ad} = v_add_u32 {o_bv}, {lx8_e}")
        pks = []
        for pi in range(2):
            a = yvs[2*pi]; b = yvs[2*pi+1]
            al = e.tmp(f"{p}al_{bi}_{pi}"); ab = e.tmp(f"{p}ab_{bi}_{pi}"); a0 = e.tmp(f"{p}a0_{bi}_{pi}"); ar = e.tmp(f"{p}ar_{bi}_{pi}")
            bl = e.tmp(f"{p}bl_{bi}_{pi}"); bb = e.tmp(f"{p}bb_{bi}_{pi}"); b0 = e.tmp(f"{p}b0_{bi}_{pi}"); br = e.tmp(f"{p}br_{bi}_{pi}")
            pk = e.tmp(f"{p}pk_{bi}_{pi}")
            e.insn(f"{al} = v_lshrrev_b32_src0_inline {a}, 16"); e.insn(f"{ab} = v_and_b32_src0_inline {al}, 1")
            e.insn(f"{a0} = v_add_u32 {a}, {c_7fff}"); e.insn(f"{ar} = v_add_u32 {a0}, {ab}")
            e.insn(f"{bl} = v_lshrrev_b32_src0_inline {b}, 16"); e.insn(f"{bb} = v_and_b32_src0_inline {bl}, 1")
            e.insn(f"{b0} = v_add_u32 {b}, {c_7fff}"); e.insn(f"{br} = v_add_u32 {b0}, {bb}")
            e.insn(f"{pk} = v_perm_b32 {br}, {ar}, {c_bsel}")
            pks.append(pk)
        pk64 = e.tmp(f"{p}pk64_{bi}")
        e.insn(f"{pk64} = concat({pks[0]}, {pks[1]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
        e.insn(f"global_store_b64_saddr {o_ad}, {pk64}, %out {{slc = 1, dlc = 1}}")
        e.insn(f"low.br {bnx}")
        e.label(bnx)
    e.insn("s_barrier")
    eci_n = e.tmp(f"{p}ecin"); zv_n = e.v_mov(0, f"{p}zvn"); z8_n = e.tmp(f"{p}z8n")
    e.insn(f"{z8_n} = concat({zv_n}, {zv_n}, {zv_n}, {zv_n}, {zv_n}, {zv_n}, {zv_n}, {zv_n}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>")
    e.insn(f"{eci_n} = s_add_u32 %{p}_eci, {qs[1]}")
    nxt = [f"{eci_n}: reg<amdgpu.sgpr>"] + [f"%{p}_ec{i}: reg<amdgpu.vgpr x8>" for i in range(1, max_ch)] + [f"{z8_n}: reg<amdgpu.vgpr x8>"]
    e.insn(f"low.br ^{p}_epl({', '.join(nxt)})")

    e.label(f"^{p}_exit")
    e.insn("return")
    e.emit("}")
    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%qw_pool: buffer, %meta: buffer, %x_i8: buffer, %ascale: buffer, %abias: buffer, %grp_e: buffer, %grp_off: buffer, %grp_cnt: buffer, %sorted_sl: buffer, %sorted_tk: buffer, %num_grp: buffer, %scales: buffer, %sv: buffer, %out: buffer, %M: i32, %N: i32, %x_per_slot: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %bx32 = index.cast %bx : index to i32")
    e.emit("  %by32 = index.cast %by : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %by32, %qw_pool, %meta, %x_i8, %ascale, %abias, %grp_e, %grp_off, %grp_cnt, %sorted_sl, %sorted_tk, %num_grp, %scales, %sv, %out, %M, %N, %x_per_slot)")
    e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")

def emit_plan_gpu_3tier_splitter(e, fn_name="htr_w11_moe_plan_split_3tier"):
    """1-WG Wave0 deterministic splitter (runs right after htr_w11_moe_plan_gpu, ~2-4 us!).
    Partitions [0..num_grp) into 3 compact indirect tier worklists for HrxGraph-safe dispatch:
      tier 0: cnt <= thr0          (prefill: <=8 GEMV,  decode: 1..4 dedup)
      tier 1: thr0 < cnt <= thr1   (prefill: 9..48 M3,  decode: 5..16 t16_soa_iu8)
      tier 2: cnt > thr1           (prefill: >=49 c128, decode: >=17 c64)
    Outputs into single flat buffer per array at stride %tier_cap (elements, i.e. 4 B each):
      t_grp_e  [3 * tier_cap]
      t_grp_off[3 * tier_cap]
      t_grp_cnt[3 * tier_cap]
      t_num_grp[3]
    Zero host sync, 100% HrxGraph-safe, bit-reproducible!
    """
    p = "s3t"
    e.emit(f"// Deterministic 3-tier worklist splitter (zero host sync, HrxGraph-safe)")
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{fn_name}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %grp_e: reg<amdgpu.sgpr x2>, %grp_off: reg<amdgpu.sgpr x2>, %grp_cnt: reg<amdgpu.sgpr x2>, %num_grp: reg<amdgpu.sgpr x2>,")
    e.emit("    %t_grp_e: reg<amdgpu.sgpr x2>, %t_grp_off: reg<amdgpu.sgpr x2>, %t_grp_cnt: reg<amdgpu.sgpr x2>, %t_num_grp: reg<amdgpu.sgpr x2>,")
    e.emit("    %tier_cap: reg<amdgpu.sgpr>, %thr0: reg<amdgpu.sgpr>, %thr1: reg<amdgpu.sgpr>) asm {")
    qv0 = e.v_mov(0, f"{p}v0"); s0 = e.s_mov(0, f"{p}s0"); s1 = e.s_mov(1, f"{p}s1"); s2 = e.s_mov(2, f"{p}s2")
    ng_v = e.tmp(f"{p}ngv"); ng_s = e.tmp(f"{p}ngs")
    e.insn(f"{ng_v} = global_load_b32_saddr {qv0}, %num_grp")
    e.insn(f"{ng_s} = v_readfirstlane_b32 {ng_v}")
    cap_b = e.tmp(f"{p}capb"); cap2_b = e.tmp(f"{p}cap2b")
    e.insn(f"{cap_b} = s_lshl_b32 %tier_cap, {s2}")
    e.insn(f"{cap2_b} = s_lshl_b32 {cap_b}, {s1}")
    e.insn(f"low.br ^{p}_lp({s0}: reg<amdgpu.sgpr>, {s0}: reg<amdgpu.sgpr>, {s0}: reg<amdgpu.sgpr>, {s0}: reg<amdgpu.sgpr>)")
    e.label(f"^{p}_lp(%{p}i: reg<amdgpu.sgpr>, %{p}n0: reg<amdgpu.sgpr>, %{p}n1: reg<amdgpu.sgpr>, %{p}n2: reg<amdgpu.sgpr>)")
    ok = e.tmp(f"{p}ok"); e.insn(f"{ok} = s_cmp_lt_u32 %{p}i, {ng_s}")
    e.insn(f"low.cond_br {ok}, ^{p}_b, ^{p}_dn : reg<amdgpu.scc>")
    e.label(f"^{p}_b")
    ibo = e.tmp(f"{p}ibo"); ibov = e.tmp(f"{p}ibov")
    ev = e.tmp(f"{p}ev"); ov = e.tmp(f"{p}ov"); cv = e.tmp(f"{p}cv")
    es = e.tmp(f"{p}es"); os_ = e.tmp(f"{p}os"); cs = e.tmp(f"{p}cs")
    e.insn(f"{ibo} = s_lshl_b32 %{p}i, {s2}"); e.insn(f"{ibov} = v_mov_b32_copy {ibo}")
    e.insn(f"{ev} = global_load_b32_saddr {ibov}, %grp_e")
    e.insn(f"{ov} = global_load_b32_saddr {ibov}, %grp_off")
    e.insn(f"{cv} = global_load_b32_saddr {ibov}, %grp_cnt")
    e.insn(f"{es} = v_readfirstlane_b32 {ev}")
    e.insn(f"{os_} = v_readfirstlane_b32 {ov}")
    e.insn(f"{cs} = v_readfirstlane_b32 {cv}")
    in_n = e.tmp(f"{p}in"); e.insn(f"{in_n} = s_add_u32 %{p}i, {s1}")
    is_t0 = e.tmp(f"{p}it0"); is_t1 = e.tmp(f"{p}it1")
    e.insn(f"{is_t0} = s_cmp_le_u32 {cs}, %thr0")
    e.insn(f"low.cond_br {is_t0}, ^{p}_w0, ^{p}_c1 : reg<amdgpu.scc>")

    for tname, base_s, cnt_cur, next_lbl in (("w0", s0, f"%{p}n0", "0"), ("w1", cap_b, f"%{p}n1", "1"), ("w2", cap2_b, f"%{p}n2", "2")):
        if tname == "w1":
            e.label(f"^{p}_c1")
            e.insn(f"{is_t1} = s_cmp_le_u32 {cs}, %thr1")
            e.insn(f"low.cond_br {is_t1}, ^{p}_w1, ^{p}_w2 : reg<amdgpu.scc>")
        e.label(f"^{p}_{tname}")
        nb = e.tmp(f"{p}nb_{tname}"); ob_s = e.tmp(f"{p}obs_{tname}"); ob_v = e.tmp(f"{p}obv_{tname}")
        ev_w = e.tmp(f"{p}evw_{tname}"); ov_w = e.tmp(f"{p}ovw_{tname}"); cv_w = e.tmp(f"{p}cvw_{tname}")
        nn = e.tmp(f"{p}nn_{tname}")
        e.insn(f"{nb} = s_lshl_b32 {cnt_cur}, {s2}")
        e.insn(f"{ob_s} = s_add_u32 {base_s}, {nb}")
        e.insn(f"{ob_v} = v_mov_b32_copy {ob_s}")
        e.insn(f"{ev_w} = v_mov_b32_copy {es}")
        e.insn(f"{ov_w} = v_mov_b32_copy {os_}")
        e.insn(f"{cv_w} = v_mov_b32_copy {cs}")
        e.insn(f"global_store_b32_saddr {ob_v}, {ev_w}, %t_grp_e")
        e.insn(f"global_store_b32_saddr {ob_v}, {ov_w}, %t_grp_off")
        e.insn(f"global_store_b32_saddr {ob_v}, {cv_w}, %t_grp_cnt")
        e.insn(f"{nn} = s_add_u32 {cnt_cur}, {s1}")
        outs = [nn if k == next_lbl else f"%{p}n{k}" for k in ("0", "1", "2")]
        e.insn(f"low.br ^{p}_lp({in_n}: reg<amdgpu.sgpr>, {outs[0]}: reg<amdgpu.sgpr>, {outs[1]}: reg<amdgpu.sgpr>, {outs[2]}: reg<amdgpu.sgpr>)")

    e.label(f"^{p}_dn")
    v_n0 = e.tmp(f"{p}vn0"); v_n1 = e.tmp(f"{p}vn1"); v_n2 = e.tmp(f"{p}vn2")
    e.insn(f"{v_n0} = v_mov_b32_copy %{p}n0")
    e.insn(f"{v_n1} = v_mov_b32_copy %{p}n1")
    e.insn(f"{v_n2} = v_mov_b32_copy %{p}n2")
    e.insn(f"global_store_b32_saddr {qv0}, {v_n0}, %t_num_grp")
    e.insn(f"global_store_b32_saddr {qv0}, {v_n1}, %t_num_grp {{offset = 4}}")
    e.insn(f"global_store_b32_saddr {qv0}, {v_n2}, %t_num_grp {{offset = 8}}")
    e.insn("return")
    e.emit("}")
    e.emit(f'kernel.def export("{fn_name}") @{fn_name}() {{')
    e.emit("  %one = index.constant 1 : index")
    e.emit("  %w32 = index.constant 32 : index")
    e.emit("  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%w32, %one, %one) : index")
    e.emit("} launch(%grp_e: buffer, %grp_off: buffer, %grp_cnt: buffer, %num_grp: buffer, %t_grp_e: buffer, %t_grp_off: buffer, %t_grp_cnt: buffer, %t_num_grp: buffer, %tier_cap: i32, %thr0: i32, %thr1: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{fn_name}(%tv, %grp_e, %grp_off, %grp_cnt, %num_grp, %t_grp_e, %t_grp_off, %t_grp_cnt, %t_num_grp, %tier_cap, %thr0, %thr1)")
    e.emit("      : (vector<1xi32>, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32)")
    e.emit("  kernel.return")
    e.emit("}")
