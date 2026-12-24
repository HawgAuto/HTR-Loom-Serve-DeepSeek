import sys
import gen_htr_w11_loom as g

def emit_f2_wqa_wkv_t64_soa_k20(e, split_k=True):
    """F2 Prefill Fusion: wq_a (1280x5120, 10 M-tiles) + wkv (512x5120, 4 M-tiles) in 1 launch!
    grid = (14, ceil(T/64), SK), block = 256, LDS = 12,416 B (5 WGs/CU!).
    Separate x_q/x_k/asc_q/abi_q/asc_k/abi_k pointers -> works with EXISTING weights today (0 re-quant),
    AND when x_q == x_k (unified wkv.su = wq_a.su), gets 100% shared-X MALL/GL1 reuse!
    When split_k=True, writes separate out_pq [tok*SK*M_q + bz_sk*M_q + m] and out_pk [tok*SK*M_k + bz_sk*M_k + m],
    NO {slc=1, dlc=1} on partial stores -> compatible directly with existing htr_w11_sk_finalize!
    T=128 sk=8 -> 224 WGs (7.34 MB MALL); T=512 sk=4 -> 448 WGs (14.68 MB MALL); T=1024 sk=2 -> 448 WGs (14.68 MB MALL).
    """
    p = "f2ts_" if split_k else "f2td_"
    name = "htr_w11_f2_wqa_wkv_t64_soa_k20" + ("_sk" if split_k else "")
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(")
    e.emit("    %tid: reg<amdgpu.vgpr>, %bx_m: reg<amdgpu.sgpr>, %by_t: reg<amdgpu.sgpr>,")
    if split_k:
        e.emit("    %bz_sk: reg<amdgpu.sgpr>,")
    e.emit("    %qw_q: reg<amdgpu.sgpr x2>, %x_q: reg<amdgpu.sgpr x2>, %asc_q: reg<amdgpu.sgpr x2>, %abi_q: reg<amdgpu.sgpr x2>, %out_q: reg<amdgpu.sgpr x2>,")
    e.emit("    %qw_k: reg<amdgpu.sgpr x2>, %x_k: reg<amdgpu.sgpr x2>, %asc_k: reg<amdgpu.sgpr x2>, %abi_k: reg<amdgpu.sgpr x2>, %out_k: reg<amdgpu.sgpr x2>,")
    e.emit("    %T: reg<amdgpu.sgpr>, %M_q: reg<amdgpu.sgpr>, %M_k: reg<amdgpu.sgpr>, %N: reg<amdgpu.sgpr>, %SK_pack: reg<amdgpu.sgpr>) asm {")

    e.insn("%lds = storage {byte_alignment = 16, byte_length = 12416} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    e.insn("%w_v = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn("%w_s = v_readfirstlane_b32 %w_v")
    s0 = e.s_mov(0, f"{p}s0"); s1 = e.s_mov(1, f"{p}s1"); s2 = e.s_mov(2, f"{p}s2")
    s3 = e.s_mov(3, f"{p}s3"); s4 = e.s_mov(4, f"{p}s4"); s6 = e.s_mov(6, f"{p}s6")
    s7 = e.s_mov(7, f"{p}s7"); s8 = e.s_mov(8, f"{p}s8"); s9 = e.s_mov(9, f"{p}s9")

    mq_blk = e.tmp(f"{p}mqb"); is_q = e.tmp(f"{p}isq"); bx_k = e.tmp(f"{p}bxk"); bx_loc = e.tmp(f"{p}bxl")
    e.insn(f"{mq_blk} = s_lshr_b32 %M_q, {s7}")
    e.insn(f"{bx_k} = s_sub_u32 %bx_m, {mq_blk}")
    e.insn(f"{is_q} = s_cmp_lt_u32 %bx_m, {mq_blk}")
    e.insn(f"{bx_loc} = s_cselect_b32 %bx_m, {bx_k}, {is_q}")
    M_sel = e.tmp(f"{p}msel")
    e.insn(f"{M_sel} = s_cselect_b32 %M_q, %M_k, {is_q}")

    def sel_p(a, b, tag):
        la = e.tmp(f"{p}{tag}la"); ha = e.tmp(f"{p}{tag}ha"); lb = e.tmp(f"{p}{tag}lb"); hb = e.tmp(f"{p}{tag}hb")
        l = e.tmp(f"{p}{tag}l"); h = e.tmp(f"{p}{tag}h"); o = e.tmp(f"{p}{tag}")
        e.insn(f"{la} = slice {a}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{ha} = slice {a}[1] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{lb} = slice {b}[0] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{hb} = slice {b}[1] : reg<amdgpu.sgpr x2> -> reg<amdgpu.sgpr>")
        e.insn(f"{l} = s_cselect_b32 {la}, {lb}, {is_q}")
        e.insn(f"{h} = s_cselect_b32 {ha}, {hb}, {is_q}")
        e.insn(f"{o} = concat({l}, {h}) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>")
        return o

    qw_b = sel_p("%qw_q", "%qw_k", "pqw")
    x_b = sel_p("%x_q", "%x_k", "px")
    asc_b = sel_p("%asc_q", "%asc_k", "pasc")
    abi_b = sel_p("%abi_q", "%abi_k", "pabi")
    out_b = sel_p("%out_q", "%out_k", "pout")

    nt_s = e.tmp(f"{p}nt"); mt_s = e.tmp(f"{p}mt"); mt_w = e.tmp(f"{p}mtw")
    e.insn(f"{nt_s} = s_lshr_b32 %N, {s4}")
    e.insn(f"{mt_s} = s_lshl_b32 {bx_loc}, {s3}")
    e.insn(f"{mt_w} = s_add_u32 {mt_s}, %w_s")

    sk_val = e.tmp(f"{p}skv"); k64_ps = e.tmp(f"{p}kps")
    kg_s0 = e.tmp(f"{p}kgs0"); kg_e0 = e.tmp(f"{p}kge0")
    kg_st = e.tmp(f"{p}kgst"); kg_e4 = e.tmp(f"{p}kge4"); kg_en = e.tmp(f"{p}kgen")
    e.insn(f"{sk_val} = s_and_b32 %SK_pack, {e.s_mov(0xFFFF, f'{p}sm16')}")
    e.insn(f"{k64_ps} = s_lshr_b32 %SK_pack, {e.s_mov(16, f'{p}s16')}")
    e.insn(f"{kg_s0} = s_mul_i32 %bz_sk, {k64_ps}")
    e.insn(f"{kg_e0} = s_add_u32 {kg_s0}, {k64_ps}")
    e.insn(f"{kg_st} = s_lshl_b32 {kg_s0}, {s2}")
    e.insn(f"{kg_e4} = s_lshl_b32 {kg_e0}, {s2}")
    e.insn(f"{kg_en} = s_min_u32 {kg_e4}, {nt_s}")
    has_k = e.tmp(f"{p}hask")
    e.insn(f"{has_k} = s_cmp_lt_u32 {kg_st}, {kg_en}")
    e.insn(f"low.cond_br {has_k}, ^{p}go, ^{p}empty : reg<amdgpu.scc>")
    e.label(f"^{p}empty"); e.insn("return")
    e.label(f"^{p}go")

    s_5120 = e.s_mov(5120, f"{p}s5120")
    mg_s = e.tmp(f"{p}mgs"); ml_s = e.tmp(f"{p}mls"); ng_cnt = e.tmp(f"{p}ngcnt")
    mg_rb = e.tmp(f"{p}mgrb"); olo = e.tmp(f"{p}olo"); ohi = e.tmp(f"{p}ohi"); ml_b = e.tmp(f"{p}mlb")
    e.insn(f"{mg_s} = s_lshr_b32 {mt_w}, {s2}")
    e.insn(f"{ml_s} = s_and_b32 {mt_w}, {s3}")
    e.insn(f"{ng_cnt} = s_lshr_b32 {nt_s}, {s3}")
    e.insn(f"{mg_rb} = s_mul_i32 {ng_cnt}, {s_5120}")
    e.insn(f"{olo} = s_mul_i32 {mg_s}, {mg_rb}")
    e.insn(f"{ohi} = s_mul_hi_u32 {mg_s}, {mg_rb}")
    e.insn(f"{ml_b} = s_lshl_b32 {ml_s}, {s7}")
    qw_mg0 = e.ptr_add_s_u64(qw_b, olo, ohi)
    qw_row_ptr = e.ptr_add_s_u64(qw_mg0, ml_b)

    def calc_qwp(kg_s, tag):
        ngn = e.tmp(f"{p}ngn_{tag}"); sub4 = e.tmp(f"{p}sub4_{tag}"); sub4b = e.tmp(f"{p}sub4b_{tag}")
        ngb = e.tmp(f"{p}ngb_{tag}"); ofn = e.tmp(f"{p}ofn_{tag}")
        e.insn(f"{ngn} = s_lshr_b32 {kg_s}, {s3}")
        e.insn(f"{sub4} = s_and_b32 {kg_s}, {s4}")
        e.insn(f"{sub4b} = s_lshl_b32 {sub4}, {s4}")
        e.insn(f"{ngb} = s_mul_i32 {ngn}, {s_5120}")
        e.insn(f"{ofn} = s_add_u32 {ngb}, {sub4b}")
        return e.ptr_add_s_u64(qw_row_ptr, ofn)

    twg_s = e.tmp(f"{p}twgs"); twg_v = e.tmp(f"{p}twgv"); tm1_s = e.tmp(f"{p}tm1s"); tm1_v = e.tmp(f"{p}tm1v")
    e.insn(f"{twg_s} = s_lshl_b32 %by_t, {s6}")
    e.insn(f"{twg_v} = v_mov_b32_copy {twg_s}")
    e.insn(f"{tm1_s} = s_sub_u32 %T, {s1}")
    e.insn(f"{tm1_v} = v_mov_b32_copy {tm1_s}")
    t_loc = e.tmp(f"{p}tloc"); k_vec = e.tmp(f"{p}kvec"); k_b16 = e.tmp(f"{p}kb16")
    t_g = e.tmp(f"{p}tg"); t_c = e.tmp(f"{p}tc"); xstr_v = e.tmp(f"{p}xstrv")
    xr = e.tmp(f"{p}xr"); xk_init_s = e.tmp(f"{p}xkis"); xk_init_v = e.tmp(f"{p}xkiv")
    x_gb = e.tmp(f"{p}xgb"); x_gb_st = e.tmp(f"{p}xgbs")
    e.insn(f"{t_loc} = v_lshrrev_b32_src0_inline %tid, 2")
    e.insn(f"{k_vec} = v_and_b32_src0_inline %tid, 3")
    e.insn(f"{k_b16} = v_lshlrev_b32_src0_inline {k_vec}, 4")
    e.insn(f"{t_g} = v_add_u32 {twg_v}, {t_loc}")
    e.insn(f"{t_c} = v_min_u32 {t_g}, {tm1_v}")
    e.insn(f"{xstr_v} = v_mov_b32_copy %N")
    e.insn(f"{xr} = v_mul_lo_u32 {t_c}, {xstr_v}")
    e.insn(f"{xk_init_s} = s_lshl_b32 {kg_st}, {s4}")
    e.insn(f"{xk_init_v} = v_mov_b32_copy {xk_init_s}")
    e.insn(f"{x_gb} = v_add_u32 {xr}, {k_b16}")
    e.insn(f"{x_gb_st} = v_add_u32 {x_gb}, {xk_init_v}")

    ln_h = e.tmp(f"{p}lnh"); r_h = e.tmp(f"{p}rh"); hf_h = e.tmp(f"{p}hfh")
    e.insn(f"{ln_h} = v_and_b32_src0_inline %tid, 31")
    e.insn(f"{r_h} = v_and_b32_src0_inline {ln_h}, 15")
    e.insn(f"{hf_h} = v_lshrrev_b32_src0_inline {ln_h}, 4")

    w_m256s = e.tmp(f"{p}wm256s"); w_m256v = e.tmp(f"{p}wm256v"); rx16 = e.tmp(f"{p}rx16")
    rdw0 = e.tmp(f"{p}rdw0"); rdw = e.tmp(f"{p}rdw"); hfk2k = e.tmp(f"{p}hfk2k"); wrw = e.tmp(f"{p}wrw")
    e.insn(f"{w_m256s} = s_lshl_b32 %w_s, {s8}")
    e.insn(f"{w_m256v} = v_mov_b32_copy {w_m256s}")
    e.insn(f"{rx16} = v_lshlrev_b32_src0_inline {r_h}, 4")
    e.insn(f"{rdw0} = v_add_u32 %lds_base, {w_m256v}")
    e.insn(f"{rdw} = v_add_u32 {rdw0}, {rx16}")
    e.insn(f"{hfk2k} = v_lshlrev_b32_src0_inline {hf_h}, 11")
    e.insn(f"{wrw} = v_add_u32 {rdw}, {hfk2k}")

    c1056 = e.v_mov(1056, f"{p}c1056"); c8k = e.v_mov(8192, f"{p}c8k")
    xwb = e.tmp(f"{p}xwb"); xwt = e.tmp(f"{p}xwt"); xw0 = e.tmp(f"{p}xw0"); xw1 = e.tmp(f"{p}xw1"); wrx = e.tmp(f"{p}wrx"); rdx = e.tmp(f"{p}rdx")
    e.insn(f"{xwb} = v_mul_lo_u32 {k_vec}, {c1056}")
    e.insn(f"{xwt} = v_lshlrev_b32_src0_inline {t_loc}, 4")
    e.insn(f"{xw0} = v_add_u32 %lds_base, {c8k}")
    e.insn(f"{xw1} = v_add_u32 {xw0}, {xwb}")
    e.insn(f"{wrx} = v_add_u32 {xw1}, {xwt}")
    e.insn(f"{rdx} = v_add_u32 {xw0}, {rx16}")

    ro_h = e.tmp(f"{p}roh"); boff_h = e.tmp(f"{p}boffh")
    e.insn(f"{ro_h} = v_and_b32_src0_inline {r_h}, 1")
    e.insn(f"{boff_h} = v_lshlrev_b32_src0_inline {ro_h}, 4")

    tb = e.tmp(f"{p}tb"); pr = e.tmp(f"{p}pr"); od = e.tmp(f"{p}od")
    p4 = e.tmp(f"{p}p4"); p5 = e.tmp(f"{p}p5"); o2 = e.tmp(f"{p}o2"); w0 = e.tmp(f"{p}w0")
    e.insn(f"{tb} = v_lshlrev_b32_src0_inline {hf_h}, 4")
    e.insn(f"{pr} = v_lshrrev_b32_src0_inline {r_h}, 1"); e.insn(f"{od} = v_and_b32_src0_inline {r_h}, 1")
    e.insn(f"{p4} = v_lshlrev_b32_src0_inline {pr}, 2"); e.insn(f"{p5} = v_add_u32 {p4}, {pr}")
    e.insn(f"{o2} = v_lshlrev_b32_src0_inline {od}, 1"); e.insn(f"{w0} = v_add_u32 {p5}, {o2}")
    ads0 = []
    for j in range(3):
        gv = w0 if j == 0 else e.tmp(f"{p}sg{j}")
        if j > 0: e.insn(f"{gv} = v_add_u32 {w0}, {e.v_mov(j, f'{p}sj{j}')}")
        gb = e.tmp(f"{p}sgb{j}"); gc = e.tmp(f"{p}sgc{j}")
        gbs = e.tmp(f"{p}sgbs{j}"); gcs = e.tmp(f"{p}sgcs{j}")
        go = e.tmp(f"{p}sgo{j}"); ad = e.tmp(f"{p}sad{j}")
        e.insn(f"{gb} = v_lshrrev_b32_src0_inline {gv}, 2"); e.insn(f"{gc} = v_and_b32_src0_inline {gv}, 3")
        e.insn(f"{gbs} = v_lshlrev_b32_src0_inline {gb}, 9"); e.insn(f"{gcs} = v_lshlrev_b32_src0_inline {gc}, 2")
        e.insn(f"{go} = v_add_u32 {gbs}, {gcs}"); e.insn(f"{ad} = v_add_u32 {tb}, {go}")
        ads0.append(ad)

    def issue_w_pair(ptr, tag):
        out = []
        for hi in range(2):
            off_s = " {offset = 32}" if hi else ""
            for j in range(3):
                lv = e.tmp(f"{p}lv{j}_{tag}_{hi}")
                e.insn(f"{lv} = global_load_b32_saddr {ads0[j]}, {ptr}{off_s}")
                out.append(lv)
        return out

    def decode_store_w_and_x(tag, rw_all, xv_in):
        e.insn("low.schedule.phase")
        e.insn(f"ds_write_b128 {wrx}, {xv_in}")
        zv = e.v_mov(0, f"{p}zv_{tag}"); ga = e.v_mov(g.GEN_A, f"{p}ga_{tag}"); gb = e.v_mov(g.GEN_B, f"{p}gb_{tag}")
        bu8 = e.v_mov(g.IU8_SAD_BIAS, f"{p}bu8_{tag}"); s6420 = e.v_mov(g.IU8_SEL_6420, f"{p}s6420_{tag}")
        m16 = e.v_mov(0xFFFF, f"{p}m16_{tag}"); c32 = e.v_mov(32, f"{p}c32_{tag}")
        for hi in range(2):
            sts = e.finish_row_states_k4(rw_all[hi*3:(hi+1)*3], boff_h, 20, m16, zv, c32)
            qu = e.emit_rdna24_decode_u8x16(sts, ga, gb, zv, bu8, s6420)
            q4 = e.tmp(f"{p}q4_{tag}_{hi}")
            e.insn(f"{q4} = concat({qu[0]}, {qu[1]}, {qu[2]}, {qu[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            bof = " {offset = 4096}" if hi else ""
            e.insn(f"ds_write_b128 {wrw}, {q4}{bof}")
        e.insn("s_barrier")

    def emit_wmma(tag, accs_in, kg_cur, xg_cur, do_pf):
        e.insn("low.schedule.phase")
        rw_n = xg_n = xv_n = None
        if do_pf:
            c64_l = e.v_mov(64, f"{p}c64_{tag}")
            kgn_p = e.tmp(f"{p}kgnp_{tag}")
            e.insn(f"{kgn_p} = s_add_u32 {kg_cur}, {s4}")
            qwp_n = calc_qwp(kgn_p, f"pf_{tag}")
            xg_n = e.tmp(f"{p}xgn_{tag}")
            e.insn(f"{xg_n} = v_add_u32 {xg_cur}, {c64_l}")
            rw_n = issue_w_pair(qwp_n, f"pf_{tag}")
            xv_n = e.tmp(f"{p}xvn_{tag}")
            e.insn(f"{xv_n} = global_load_b128_saddr {xg_n}, {x_b}")
        accs = list(accs_in)
        for kt in range(4):
            bf = e.tmp(f"{p}bf_{tag}_{kt}")
            bof = f" {{offset = {kt * 2048}}}" if kt else ""
            e.insn(f"{bf} = ds_read_b128 {rdw}{bof}")
            for wt in range(4):
                af = e.tmp(f"{p}af_{tag}_{kt}_{wt}"); ao = e.tmp(f"{p}ao_{tag}_{kt}_{wt}")
                xof = kt * 1056 + wt * 256
                e.insn(f"{af} = ds_read_b128 {rdx}" + (f" {{offset = {xof}}}" if xof else ""))
                e.insn(f"{ao} = v_wmma_i32_16x16x16_iu8 {af}, {bf}, {accs[wt]} {{neg_lo = 1, neg_hi = 1}}")
                accs[wt] = ao
            e.insn("low.schedule.phase")
        e.insn("s_barrier")
        return accs, xg_n, rw_n, xv_n

    zv_i = e.v_mov(0, f"{p}zvi")
    z8 = e.tmp(f"{p}z8")
    e.insn(f"{z8} = concat({zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>")
    rw_init = issue_w_pair(calc_qwp(kg_st, "init"), "init")
    xv_init = e.tmp(f"{p}xvi")
    e.insn(f"{xv_init} = global_load_b128_saddr {x_gb_st}, {x_b}")
    last_kg = e.tmp(f"{p}lkg"); e.insn(f"{last_kg} = s_sub_u32 {kg_en}, {s4}")
    phi_init = [f"{kg_st}: reg<amdgpu.sgpr>", f"{x_gb_st}: reg<amdgpu.vgpr>"] + [f"{z8}: reg<amdgpu.vgpr x8>"] * 4 + [f"{xv_init}: reg<amdgpu.vgpr x4>"] + [f"{r}: reg<amdgpu.vgpr>" for r in rw_init]
    e.insn(f"low.br ^{p}l({', '.join(phi_init)})")
    rw_args = [f"%{p}rw{j}" for j in range(6)]
    phi_args = [f"%{p}kg: reg<amdgpu.sgpr>", f"%{p}xg: reg<amdgpu.vgpr>"] + [f"%{p}a{i}: reg<amdgpu.vgpr x8>" for i in range(4)] + [f"%{p}xv: reg<amdgpu.vgpr x4>"] + [f"{a}: reg<amdgpu.vgpr>" for a in rw_args]
    e.label(f"^{p}l({', '.join(phi_args)})")
    is_mid = e.tmp(f"{p}mid"); e.insn(f"{is_mid} = s_cmp_lt_u32 %{p}kg, {last_kg}")
    e.insn(f"low.cond_br {is_mid}, ^{p}b, ^{p}t : reg<amdgpu.scc>")
    e.label(f"^{p}b")
    decode_store_w_and_x("m", rw_args, f"%{p}xv")
    accs_m, xg_n, rw_n, xv_n = emit_wmma("m", [f"%{p}a{i}" for i in range(4)], f"%{p}kg", f"%{p}xg", True)
    kg_n = e.tmp(f"{p}kgn"); e.insn(f"{kg_n} = s_add_u32 %{p}kg, {s4}")
    phi_nxt = [f"{kg_n}: reg<amdgpu.sgpr>", f"{xg_n}: reg<amdgpu.vgpr>"] + [f"{accs_m[i]}: reg<amdgpu.vgpr x8>" for i in range(4)] + [f"{xv_n}: reg<amdgpu.vgpr x4>"] + [f"{r}: reg<amdgpu.vgpr>" for r in rw_n]
    e.insn(f"low.br ^{p}l({', '.join(phi_nxt)})")
    e.label(f"^{p}t")
    decode_store_w_and_x("t", rw_args, f"%{p}xv")
    accs_t, _, _, _ = emit_wmma("t", [f"%{p}a{i}" for i in range(4)], f"%{p}kg", f"%{p}xg", False)

    zva = e.v_mov(0, f"{p}zva")
    bz_v = e.v_mov_copy("%bz_sk", f"{p}bzv")
    is_sk0 = e.tmp(f"{p}issk0")
    e.insn(f"{is_sk0} = v_cmp_eq_i32 {bz_v}, {zva}")
    m_b4 = e.tmp(f"{p}mb4"); sk_mb4 = e.tmp(f"{p}skmb4"); sk_off = e.tmp(f"{p}skoff")
    m_col_b = e.tmp(f"{p}mcolb"); m_h_off = e.tmp(f"{p}mhoff")
    e.insn(f"{m_b4} = s_lshl_b32 {M_sel}, {s2}")
    e.insn(f"{sk_mb4} = s_mul_i32 {sk_val}, {m_b4}")
    e.insn(f"{sk_off} = s_mul_i32 %bz_sk, {m_b4}")
    e.insn(f"{m_col_b} = s_lshl_b32 {bx_loc}, {s9}")
    e.insn(f"{m_h_off} = s_lshl_b32 %w_s, {s6}")
    m_bs1 = e.tmp(f"{p}mbs1"); m_bs2 = e.tmp(f"{p}mbs2"); m_bv = e.tmp(f"{p}mbv")
    rx4 = e.tmp(f"{p}rx4"); p_ad = e.tmp(f"{p}pad")
    e.insn(f"{m_bs1} = s_add_u32 {m_col_b}, {m_h_off}")
    e.insn(f"{m_bs2} = s_add_u32 {m_bs1}, {sk_off}")
    e.insn(f"{m_bv} = v_mov_b32_copy {m_bs2}")
    e.insn(f"{rx4} = v_lshlrev_b32_src0_inline {r_h}, 2")
    e.insn(f"{p_ad} = v_add_u32 {m_bv}, {rx4}")
    t_lim_v = e.v_mov_copy("%T", f"{p}tlimv")
    skm_v = e.v_mov_copy(sk_mb4, f"{p}skmv")
    for wt in range(4):
        twt_s = e.tmp(f"{p}twts_{wt}"); twt_v = e.tmp(f"{p}twtv_{wt}")
        e.insn(f"{twt_s} = s_add_u32 {twg_s}, {e.s_mov(wt * 16, f'{p}wto_{wt}')}")
        e.insn(f"{twt_v} = v_mov_b32_copy {twt_s}")
        for j in range(8):
            tl = e.tmp(f"{p}etl_{wt}_{j}"); tcv = e.tmp(f"{p}etcv_{wt}_{j}"); tcvc = e.tmp(f"{p}etcc_{wt}_{j}"); tad = e.tmp(f"{p}etad_{wt}_{j}")
            e.insn(f"{tl} = v_add_u32 {hf_h}, {e.v_mov(2 * j, f'{p}e2j_{wt}_{j}')}")
            e.insn(f"{tcv} = v_add_u32 {twt_v}, {tl}")
            in_b = e.tmp(f"{p}inb_{wt}_{j}")
            e.insn(f"{in_b} = v_cmp_lt_i32 {tcv}, {t_lim_v}")
            e.insn(f"{tcvc} = v_min_u32 {tcv}, {tm1_v}")
            e.insn(f"{tad} = v_lshlrev_b32_src0_inline {tcvc}, 2")
            asc = e.tmp(f"{p}asc_{wt}_{j}"); abi = e.tmp(f"{p}abi_{wt}_{j}")
            e.insn(f"{asc} = global_load_b32_saddr {tad}, {asc_b}")
            e.insn(f"{abi} = global_load_b32_saddr {tad}, {abi_b}")
            ev = e.tmp(f"{p}ev_{wt}_{j}"); fv = e.tmp(f"{p}fv_{wt}_{j}")
            abi_e = e.tmp(f"{p}abie_{wt}_{j}"); dv = e.tmp(f"{p}dv_{wt}_{j}"); ov = e.tmp(f"{p}ov_{wt}_{j}")
            e.insn(f"{ev} = slice {accs_t[wt]}[{j}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
            e.insn(f"{fv} = v_cvt_f32_i32 {ev}")
            e.insn(f"{abi_e} = v_cndmask_b32 {zva}, {abi}, {is_sk0}")
            e.insn(f"{dv} = v_add_f32 {fv}, {abi_e}")
            e.insn(f"{ov} = v_mul_f32 {dv}, {asc}")
            tr = e.tmp(f"{p}tr_{wt}_{j}"); oad = e.tmp(f"{p}oad_{wt}_{j}")
            e.insn(f"{tr} = v_mul_lo_u32 {tcvc}, {skm_v}")
            e.insn(f"{oad} = v_add_u32 {p_ad}, {tr}")
            ex_s = e.tmp(f"{p}exs_{wt}_{j}"); ex_c = e.tmp(f"{p}exc_{wt}_{j}")
            e.insn(f"{ex_s}, {ex_c} = s_and_saveexec_b64 {in_b}")
            # NO {slc = 1, dlc = 1} -> stays in 32 MiB MALL for sk_finalize!
            e.insn(f"global_store_b32_saddr {oad}, {ov}, {out_b}")
            e.insn(f"s_mov_b64_exec {ex_s}")
    e.insn("return"); e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index, %gz: index) {{')
    e.emit("  %one = index.constant 1 : index\n  %w256 = index.constant 256 : index")
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%w256, %one, %one) : index")
    e.emit("} launch(%qw_q: buffer, %x_q: buffer, %asc_q: buffer, %abi_q: buffer, %out_q: buffer, %qw_k: buffer, %x_k: buffer, %asc_k: buffer, %abi_k: buffer, %out_k: buffer, %T: i32, %M_q: i32, %M_k: i32, %N: i32, %SK_pack: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index\n  %by = kernel.workgroup.id<y> : index\n  %bz = kernel.workgroup.id<z> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32\n  %by32 = index.cast %by : index to i32\n  %bz32 = index.cast %bz : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %by32, %bz32, %qw_q, %x_q, %asc_q, %abi_q, %out_q, %qw_k, %x_k, %asc_k, %abi_k, %out_k, %T, %M_q, %M_k, %N, %SK_pack)")
    e.emit("      : (vector<1xi32>, i32, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32)")
    e.emit("  kernel.return\n}\n")

if __name__ == "__main__":
    e = g.Emitter()
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    emit_f2_wqa_wkv_t64_soa_k20(e, split_k=True)
    open("kernels/f2_w6.loom", "w").write(e.text())
    print("wrote f2_w6.loom", len(e.text()))
