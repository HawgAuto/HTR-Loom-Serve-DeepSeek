import sys
import gen_htr_w11_loom as g

def emit_qraw_wmma_t64_iu8_soa_k4(e, k4, split_k=False):
    """Low-M / T<=128 / wkv T<=512 Saturation Kernel:
    M_TILE=128, T_TILE=64, K_STEP=64, Block=256 (8 waves = 1 wave-group of 8 M-tiles x 4 T-tiles=64).
    LDS = 12,416 B (<= 16 KiB -> 5 WGs/CU, 2x more WGs than t128!):
      [0, 8192):      W_u8 (128x64 uint8, 4 kt x 8 mt x 256 B)
      [8192, 12416):  X_i8 (64x64 int8, Vec-Major 1056 B: kv*1056 + tl*16 = 4,224 B, 1.00x g8 WR/RD)
    When split_k=True: launches grid=(M/128, ceil(T/64), SK) and writes FP32 pre-scale/pre-FWHT
    partials [tok * SK * M + bz_sk * M + m] -> finalized by existing htr_w11_sk_finalize!
    """
    assert k4 in (16, 20)
    W = 2 * k4
    p = f"t64s_{k4}_{'sk' if split_k else 'd'}_"
    name = f"htr_w11_qraw_wmma_t64_iu8_soa_k{k4}" + ("_sk" if split_k else "")
    e.emit(f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(")
    e.emit("    %tid: reg<amdgpu.vgpr>,")
    e.emit("    %bx_m: reg<amdgpu.sgpr>,")
    e.emit("    %by_t: reg<amdgpu.sgpr>,")
    if split_k:
        e.emit("    %bz_sk: reg<amdgpu.sgpr>,")
    e.emit("    %qw_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %x_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %ascale_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %abias_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %scales_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %sv_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %out_base: reg<amdgpu.sgpr x2>,")
    e.emit("    %T: reg<amdgpu.sgpr>,")
    e.emit("    %M: reg<amdgpu.sgpr>,")
    e.emit("    %N: reg<amdgpu.sgpr>,")
    if split_k:
        e.emit("    %SK_pack: reg<amdgpu.sgpr>) asm {")
    else:
        e.emit("    %out_stride: reg<amdgpu.sgpr>,")
        e.emit("    %out_bf16: reg<amdgpu.sgpr>) asm {")

    e.insn("%lds = storage {byte_alignment = 16, byte_length = 12416} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    e.insn("%w_v = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn("%w_s = v_readfirstlane_b32 %w_v")
    s0 = e.s_mov(0, f"{p}s0"); s1 = e.s_mov(1, f"{p}s1"); s2 = e.s_mov(2, f"{p}s2")
    s3 = e.s_mov(3, f"{p}s3"); s4 = e.s_mov(4, f"{p}s4"); s5 = e.s_mov(5, f"{p}s5")
    s6 = e.s_mov(6, f"{p}s6"); s7 = e.s_mov(7, f"{p}s7"); s8 = e.s_mov(8, f"{p}s8"); s9 = e.s_mov(9, f"{p}s9")

    nt_s = e.tmp(f"{p}nt"); mt_s = e.tmp(f"{p}mt"); mt_w = e.tmp(f"{p}mtw")
    e.insn(f"{nt_s} = s_lshr_b32 %N, {s4}")
    e.insn(f"{mt_s} = s_lshl_b32 %bx_m, {s3}")
    e.insn(f"{mt_w} = s_add_u32 {mt_s}, %w_s")

    if split_k:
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
    else:
        kg_st = s0; kg_en = nt_s; sk_val = None

    s_5120 = e.s_mov(4096 if k4 == 16 else 5120, f"{p}s5120")
    mg_s = e.tmp(f"{p}mgs"); ml_s = e.tmp(f"{p}mls"); ng_cnt = e.tmp(f"{p}ngcnt")
    mg_rb = e.tmp(f"{p}mgrb"); olo = e.tmp(f"{p}olo"); ohi = e.tmp(f"{p}ohi"); ml_b = e.tmp(f"{p}mlb")
    e.insn(f"{mg_s} = s_lshr_b32 {mt_w}, {s2}")
    e.insn(f"{ml_s} = s_and_b32 {mt_w}, {s3}")
    e.insn(f"{ng_cnt} = s_lshr_b32 {nt_s}, {s3}")
    e.insn(f"{mg_rb} = s_mul_i32 {ng_cnt}, {s_5120}")
    e.insn(f"{olo} = s_mul_i32 {mg_s}, {mg_rb}")
    e.insn(f"{ohi} = s_mul_hi_u32 {mg_s}, {mg_rb}")
    e.insn(f"{ml_b} = s_lshl_b32 {ml_s}, {s7}")
    qw_mg0 = e.ptr_add_s_u64("%qw_base", olo, ohi)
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

    qwp_init = calc_qwp(kg_st, "init")

    twg_s = e.tmp(f"{p}twgs"); twg_v = e.tmp(f"{p}twgv"); tm1_s = e.tmp(f"{p}tm1s"); tm1_v = e.tmp(f"{p}tm1v")
    e.insn(f"{twg_s} = s_lshl_b32 %by_t, {s6}")
    e.insn(f"{twg_v} = v_mov_b32_copy {twg_s}")
    e.insn(f"{tm1_s} = s_sub_u32 %T, {s1}")
    e.insn(f"{tm1_v} = v_mov_b32_copy {tm1_s}")
    t_loc = e.tmp(f"{p}tloc"); k_vec = e.tmp(f"{p}kvec"); k_b16 = e.tmp(f"{p}kb16")
    t_g = e.tmp(f"{p}tg"); t_c = e.tmp(f"{p}tc"); xstr_v = e.tmp(f"{p}xstrv")
    xr = e.tmp(f"{p}xr"); xk_init_s = e.tmp(f"{p}xkis"); xk_init_v = e.tmp(f"{p}xkiv"); x_gb = e.tmp(f"{p}xgb"); x_gb_st = e.tmp(f"{p}xgbs")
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

    if k4 == 20:
        ro_h = e.tmp(f"{p}roh"); boff_h = e.tmp(f"{p}boffh")
        e.insn(f"{ro_h} = v_and_b32_src0_inline {r_h}, 1")
        e.insn(f"{boff_h} = v_lshlrev_b32_src0_inline {ro_h}, 4")
    else:
        boff_h = e.v_mov(0, f"{p}boff0")

    def soa_ads_for(kt_v, tag):
        if k4 == 16:
            tb = e.tmp(f"{p}tb_{tag}"); rh = e.tmp(f"{p}rh_{tag}"); ro = e.tmp(f"{p}ro_{tag}")
            rhi = e.tmp(f"{p}rhi_{tag}"); roi = e.tmp(f"{p}roi_{tag}"); rbo = e.tmp(f"{p}rbo_{tag}"); ad = e.tmp(f"{p}ad_{tag}")
            e.insn(f"{tb} = v_lshlrev_b32_src0_inline {kt_v}, 4")
            e.insn(f"{rh} = v_lshrrev_b32_src0_inline {r_h}, 1")
            e.insn(f"{ro} = v_and_b32_src0_inline {r_h}, 1")
            e.insn(f"{rhi} = v_lshlrev_b32_src0_inline {rh}, 9")
            e.insn(f"{roi} = v_lshlrev_b32_src0_inline {ro}, 3")
            e.insn(f"{rbo} = v_add_u32 {rhi}, {roi}")
            e.insn(f"{ad} = v_add_u32 {tb}, {rbo}")
            return [ad]
        tb = e.tmp(f"{p}tb_{tag}"); pr = e.tmp(f"{p}pr_{tag}"); od = e.tmp(f"{p}od_{tag}")
        p4 = e.tmp(f"{p}p4_{tag}"); p5 = e.tmp(f"{p}p5_{tag}"); o2 = e.tmp(f"{p}o2_{tag}"); w0 = e.tmp(f"{p}w0_{tag}")
        e.insn(f"{tb} = v_lshlrev_b32_src0_inline {kt_v}, 4")
        e.insn(f"{pr} = v_lshrrev_b32_src0_inline {r_h}, 1")
        e.insn(f"{od} = v_and_b32_src0_inline {r_h}, 1")
        e.insn(f"{p4} = v_lshlrev_b32_src0_inline {pr}, 2")
        e.insn(f"{p5} = v_add_u32 {p4}, {pr}")
        e.insn(f"{o2} = v_lshlrev_b32_src0_inline {od}, 1")
        e.insn(f"{w0} = v_add_u32 {p5}, {o2}")
        ads = []
        for j in range(3):
            gv = w0 if j == 0 else e.tmp(f"{p}sg{j}_{tag}")
            if j > 0: e.insn(f"{gv} = v_add_u32 {w0}, {e.v_mov(j, f'{p}sj{j}_{tag}')}")
            gb = e.tmp(f"{p}sgb{j}_{tag}"); gc = e.tmp(f"{p}sgc{j}_{tag}")
            gbs = e.tmp(f"{p}sgbs{j}_{tag}"); gcs = e.tmp(f"{p}sgcs{j}_{tag}")
            go = e.tmp(f"{p}sgo{j}_{tag}"); ad = e.tmp(f"{p}sad{j}_{tag}")
            e.insn(f"{gb} = v_lshrrev_b32_src0_inline {gv}, 2")
            e.insn(f"{gc} = v_and_b32_src0_inline {gv}, 3")
            e.insn(f"{gbs} = v_lshlrev_b32_src0_inline {gb}, 9")
            e.insn(f"{gcs} = v_lshlrev_b32_src0_inline {gc}, 2")
            e.insn(f"{go} = v_add_u32 {gbs}, {gcs}")
            e.insn(f"{ad} = v_add_u32 {tb}, {go}")
            ads.append(ad)
        return ads

    ads0 = soa_ads_for(hf_h, "h0")
    def issue_w_pair(ptr, tag):
        out = []
        for hi in range(2):
            off_s = " {offset = 32}" if hi else ""
            if k4 == 16:
                v64 = e.tmp(f"{p}w64_{tag}_{hi}"); w0 = e.tmp(f"{p}w0_{tag}_{hi}"); w1 = e.tmp(f"{p}w1_{tag}_{hi}")
                e.insn(f"{v64} = global_load_b64_saddr {ads0[0]}, {ptr}{off_s}")
                e.insn(f"{w0} = slice {v64}[0] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
                e.insn(f"{w1} = slice {v64}[1] : reg<amdgpu.vgpr x2> -> reg<amdgpu.vgpr>")
                out += [w0, w1]
            else:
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
        nl = len(rw_all) // 2
        for hi in range(2):
            sts = e.finish_row_states_k4(rw_all[hi*nl:(hi+1)*nl], boff_h, k4, m16, zv, c32)
            qu = e.emit_rdna24_decode_u8x16(sts, ga, gb, zv, bu8, s6420)
            q4 = e.tmp(f"{p}q4_{tag}_{hi}")
            e.insn(f"{q4} = concat({qu[0]}, {qu[1]}, {qu[2]}, {qu[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
            bof = " {offset = 4096}" if hi else ""
            e.insn(f"ds_write_b128 {wrw}, {q4}{bof}")
        e.insn("s_barrier")

    def emit_wmma(tag, accs_in, qwp_cur, kg_cur, xg_cur, do_pf):
        e.insn("low.schedule.phase")
        rw_n = qwp_n = xg_n = xv_n = None
        if do_pf:
            c64_l = e.v_mov(64, f"{p}c64_{tag}")
            kgn_p = e.tmp(f"{p}kgnp_{tag}")
            e.insn(f"{kgn_p} = s_add_u32 {kg_cur}, {s4}")
            qwp_n = calc_qwp(kgn_p, f"pf_{tag}")
            xg_n = e.tmp(f"{p}xgn_{tag}")
            e.insn(f"{xg_n} = v_add_u32 {xg_cur}, {c64_l}")
            rw_n = issue_w_pair(qwp_n, f"pf_{tag}")
            xv_n = e.tmp(f"{p}xvn_{tag}")
            e.insn(f"{xv_n} = global_load_b128_saddr {xg_n}, %x_base")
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
        return accs, qwp_n, xg_n, rw_n, xv_n

    zv_i = e.v_mov(0, f"{p}zvi")
    z8 = e.tmp(f"{p}z8")
    e.insn(f"{z8} = concat({zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}, {zv_i}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>")
    rw_init = issue_w_pair(qwp_init, "init")
    n_load = len(rw_init)
    xv_init = e.tmp(f"{p}xvi")
    e.insn(f"{xv_init} = global_load_b128_saddr {x_gb_st}, %x_base")
    last_kg = e.tmp(f"{p}lkg")
    e.insn(f"{last_kg} = s_sub_u32 {kg_en}, {s4}")

    phi_init = [f"{kg_st}: reg<amdgpu.sgpr>", f"{qwp_init}: reg<amdgpu.sgpr x2>", f"{x_gb_st}: reg<amdgpu.vgpr>"]
    phi_init += [f"{z8}: reg<amdgpu.vgpr x8>"] * 4 + [f"{xv_init}: reg<amdgpu.vgpr x4>"]
    phi_init += [f"{r}: reg<amdgpu.vgpr>" for r in rw_init]
    e.insn(f"low.br ^{p}l({', '.join(phi_init)})")

    rw_args = [f"%{p}rw{j}" for j in range(n_load)]
    phi_args = [f"%{p}kg: reg<amdgpu.sgpr>", f"%{p}qwp: reg<amdgpu.sgpr x2>", f"%{p}xg: reg<amdgpu.vgpr>"]
    phi_args += [f"%{p}a{i}: reg<amdgpu.vgpr x8>" for i in range(4)] + [f"%{p}xv: reg<amdgpu.vgpr x4>"]
    phi_args += [f"{a}: reg<amdgpu.vgpr>" for a in rw_args]
    e.label(f"^{p}l({', '.join(phi_args)})")
    is_mid = e.tmp(f"{p}mid")
    e.insn(f"{is_mid} = s_cmp_lt_u32 %{p}kg, {last_kg}")
    e.insn(f"low.cond_br {is_mid}, ^{p}b, ^{p}t : reg<amdgpu.scc>")

    e.label(f"^{p}b")
    decode_store_w_and_x("m", rw_args, f"%{p}xv")
    accs_m, qwp_n, xg_n, rw_n, xv_n = emit_wmma("m", [f"%{p}a{i}" for i in range(4)], f"%{p}qwp", f"%{p}kg", f"%{p}xg", True)
    kg_n = e.tmp(f"{p}kgn"); e.insn(f"{kg_n} = s_add_u32 %{p}kg, {s4}")
    phi_nxt = [f"{kg_n}: reg<amdgpu.sgpr>", f"{qwp_n}: reg<amdgpu.sgpr x2>", f"{xg_n}: reg<amdgpu.vgpr>"]
    phi_nxt += [f"{accs_m[i]}: reg<amdgpu.vgpr x8>" for i in range(4)] + [f"{xv_n}: reg<amdgpu.vgpr x4>"]
    phi_nxt += [f"{r}: reg<amdgpu.vgpr>" for r in rw_n]
    e.insn(f"low.br ^{p}l({', '.join(phi_nxt)})")

    e.label(f"^{p}t")
    decode_store_w_and_x("t", rw_args, f"%{p}xv")
    accs_t, _, _, _, _ = emit_wmma("t", [f"%{p}a{i}" for i in range(4)], f"%{p}qwp", f"%{p}kg", f"%{p}xg", False)

    zva = e.v_mov(0, f"{p}zva")
    if split_k:
        bz_v = e.v_mov_copy("%bz_sk", f"{p}bzv")
        is_sk0 = e.tmp(f"{p}issk0")
        e.insn(f"{is_sk0} = v_cmp_eq_i32 {bz_v}, {zva}")
        m_b4 = e.tmp(f"{p}mb4"); sk_mb4 = e.tmp(f"{p}skmb4"); sk_off = e.tmp(f"{p}skoff")
        m_col_b = e.tmp(f"{p}mcolb"); m_h_off = e.tmp(f"{p}mhoff")
        e.insn(f"{m_b4} = s_lshl_b32 %M, {s2}")
        e.insn(f"{sk_mb4} = s_mul_i32 {sk_val}, {m_b4}")
        e.insn(f"{sk_off} = s_mul_i32 %bz_sk, {m_b4}")
        e.insn(f"{m_col_b} = s_lshl_b32 %bx_m, {s9}")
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
                e.insn(f"{asc} = global_load_b32_saddr {tad}, %ascale_base")
                e.insn(f"{abi} = global_load_b32_saddr {tad}, %abias_base")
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
                e.insn(f"global_store_b32_saddr {oad}, {ov}, %out_base")
                e.insn(f"s_mov_b64_exec {ex_s}")
    else:
        r_sh1 = e.tmp(f"{p}rsh1"); r_b4 = e.tmp(f"{p}rb4"); by_256 = e.tmp(f"{p}by256")
        wg_m_32 = e.tmp(f"{p}wm32"); sc_b0 = e.tmp(f"{p}scb0"); sc_bv = e.tmp(f"{p}scbv"); sc_ad = e.tmp(f"{p}scad")
        e.insn(f"{r_sh1} = v_lshrrev_b32_src0_inline {r_h}, 1")
        e.insn(f"{r_b4} = v_lshlrev_b32_src0_inline {r_sh1}, 2")
        e.insn(f"{by_256} = s_lshl_b32 %bx_m, {s8}")
        e.insn(f"{wg_m_32} = s_lshl_b32 %w_s, {s5}")
        e.insn(f"{sc_b0} = s_add_u32 {by_256}, {wg_m_32}")
        e.insn(f"{sc_bv} = v_mov_b32_copy {sc_b0}")
        e.insn(f"{sc_ad} = v_add_u32 {sc_bv}, {r_b4}")
        sc_u32 = e.tmp(f"{p}scu"); sc_lo = e.tmp(f"{p}sclo"); sc_hi = e.tmp(f"{p}schi")
        r_odd = e.tmp(f"{p}rodd"); is_odd = e.tmp(f"{p}isodd"); sc_m = e.tmp(f"{p}scm")
        e.insn(f"{sc_u32} = global_load_b32_saddr {sc_ad}, %scales_base")
        e.insn(f"{sc_lo} = v_cvt_f32_f16 {sc_u32}")
        e.insn(f"{sc_hi} = v_cvt_f32_f16_input_high {sc_u32}")
        e.insn(f"{r_odd} = v_and_b32_src0_inline {r_h}, 1")
        e.insn(f"{is_odd} = v_cmp_ne_i32 {r_odd}, {zva}")
        e.insn(f"{sc_m} = v_cndmask_b32 {sc_lo}, {sc_hi}, {is_odd}")
        c_516 = e.v_mov(516, f"{p}c516"); s_516 = e.s_mov(516, f"{p}s516")
        w_x16_s = e.tmp(f"{p}ewx16s"); w_x16_v = e.tmp(f"{p}ewx16v"); m_h = e.tmp(f"{p}emh"); m_hb = e.tmp(f"{p}emhb")
        h_x516 = e.tmp(f"{p}eh516"); lwr0 = e.tmp(f"{p}elwr0"); lwr = e.tmp(f"{p}elwr")
        e.insn(f"{w_x16_s} = s_lshl_b32 %w_s, {s4}")
        e.insn(f"{w_x16_v} = v_mov_b32_copy {w_x16_s}")
        e.insn(f"{m_h} = v_add_u32 {w_x16_v}, {r_h}")
        e.insn(f"{m_hb} = v_lshlrev_b32_src0_inline {m_h}, 2")
        e.insn(f"{h_x516} = v_mul_lo_u32 {hf_h}, {c_516}")
        e.insn(f"{lwr0} = v_add_u32 %lds_base, {h_x516}")
        e.insn(f"{lwr} = v_add_u32 {lwr0}, {m_hb}")
        wt_rd_s = e.tmp(f"{p}ewtrds"); wt_rd_v = e.tmp(f"{p}ewtrdv"); lrd0 = e.tmp(f"{p}elrd0"); lrd = e.tmp(f"{p}elrd")
        lx16 = e.tmp(f"{p}elx16"); lx8 = e.tmp(f"{p}elx8")
        e.insn(f"{wt_rd_s} = s_mul_i32 %w_s, {s_516}")
        e.insn(f"{wt_rd_v} = v_mov_b32_copy {wt_rd_s}")
        e.insn(f"{lx16} = v_lshlrev_b32_src0_inline {ln_h}, 4")
        e.insn(f"{lx8} = v_lshlrev_b32_src0_inline {ln_h}, 3")
        e.insn(f"{lrd0} = v_add_u32 %lds_base, {wt_rd_v}")
        e.insn(f"{lrd} = v_add_u32 {lrd0}, {lx16}")
        bx_x16 = e.tmp(f"{p}bx16"); sv_v = e.tmp(f"{p}svv")
        lw_sv = e.tmp(f"{p}lwsv"); lwx4_sv = e.tmp(f"{p}lwx4sv"); sv_ad = e.tmp(f"{p}svad"); sv_u32 = e.tmp(f"{p}svu32")
        ln_sv = e.tmp(f"{p}lnsv"); sv_sh = e.tmp(f"{p}svsh"); sv4 = e.tmp(f"{p}sv4")
        e.insn(f"{bx_x16} = s_lshl_b32 %bx_m, {s4}")
        e.insn(f"{sv_v} = v_mov_b32_copy {bx_x16}")
        e.insn(f"{lw_sv} = v_lshrrev_b32_src0_inline {ln_h}, 3")
        e.insn(f"{lwx4_sv} = v_lshlrev_b32_src0_inline {lw_sv}, 2")
        e.insn(f"{sv_ad} = v_add_u32 {sv_v}, {lwx4_sv}")
        e.insn(f"{sv_u32} = global_load_b32_saddr {sv_ad}, %sv_base")
        e.insn(f"{ln_sv} = v_and_b32_src0_inline {ln_h}, 7")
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
        c_inv = e.v_mov(g.U32_CBSCALE_INV_SQRT128, f"{p}cinv")
        c7f = e.v_mov(g.U32_7FFF, f"{p}c7f"); sel_bf = e.v_mov(g.SEL_BF16_PK, f"{p}selbf")
        out_rb_bf16 = e.tmp(f"{p}orbb"); out_col_bf16 = e.tmp(f"{p}ocb")
        out_rb_f32 = e.tmp(f"{p}orbf"); out_col_f32 = e.tmp(f"{p}ocf"); is_f32 = e.tmp(f"{p}isf32")
        e.insn(f"{out_rb_bf16} = s_lshl_b32 %out_stride, {s1}")
        e.insn(f"{out_col_bf16} = s_lshl_b32 %bx_m, {s8}")
        e.insn(f"{out_rb_f32} = s_lshl_b32 %out_stride, {s2}")
        e.insn(f"{out_col_f32} = s_lshl_b32 %bx_m, {s9}")
        e.insn(f"{is_f32} = s_cmp_eq_i32 %out_bf16, {s0}")
        for wt in range(4):
            twt_s = e.tmp(f"{p}twts_{wt}"); twt_v = e.tmp(f"{p}twtv_{wt}")
            e.insn(f"{twt_s} = s_add_u32 {twg_s}, {e.s_mov(wt * 16, f'{p}wto_{wt}')}")
            e.insn(f"{twt_v} = v_mov_b32_copy {twt_s}")
            for j in range(8):
                tl = e.tmp(f"{p}etl_{wt}_{j}"); tcv = e.tmp(f"{p}etcv_{wt}_{j}"); tcvc = e.tmp(f"{p}etcc_{wt}_{j}"); tad = e.tmp(f"{p}etad_{wt}_{j}")
                e.insn(f"{tl} = v_add_u32 {hf_h}, {e.v_mov(2 * j, f'{p}e2j_{wt}_{j}')}")
                e.insn(f"{tcv} = v_add_u32 {twt_v}, {tl}")
                e.insn(f"{tcvc} = v_min_u32 {tcv}, {tm1_v}")
                e.insn(f"{tad} = v_lshlrev_b32_src0_inline {tcvc}, 2")
                asc = e.tmp(f"{p}asc_{wt}_{j}"); abi = e.tmp(f"{p}abi_{wt}_{j}")
                e.insn(f"{asc} = global_load_b32_saddr {tad}, %ascale_base")
                e.insn(f"{abi} = global_load_b32_saddr {tad}, %abias_base")
                ev = e.tmp(f"{p}ev_{wt}_{j}"); fv = e.tmp(f"{p}fv_{wt}_{j}")
                dv = e.tmp(f"{p}dv_{wt}_{j}"); s1v = e.tmp(f"{p}s1v_{wt}_{j}"); ov = e.tmp(f"{p}ov_{wt}_{j}")
                e.insn(f"{ev} = slice {accs_t[wt]}[{j}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
                e.insn(f"{fv} = v_cvt_f32_i32 {ev}")
                e.insn(f"{dv} = v_add_f32 {fv}, {abi}")
                e.insn(f"{s1v} = v_mul_f32 {dv}, {asc}")
                e.insn(f"{ov} = v_mul_f32 {s1v}, {sc_m}")
                of = f" {{offset = {j * 1032}}}" if j else ""
                e.insn(f"ds_write_b32 {lwr}, {ov}{of}")
            e.insn("s_barrier")
            for batch in range(2):
                tg0 = e.tmp(f"{p}tg0_{wt}_{batch}"); tg = e.tmp(f"{p}tg_{wt}_{batch}"); t_ok = e.tmp(f"{p}tok_{wt}_{batch}")
                e.insn(f"{tg0} = s_add_u32 {twt_s}, {e.s_mov(batch * 8, f'{p}bof_{wt}_{batch}')}")
                e.insn(f"{tg} = s_add_u32 {tg0}, %w_s")
                e.insn(f"{t_ok} = s_cmp_lt_u32 {tg}, %T")
                b_do = f"^{p}epd_{wt}_{batch}"; b_sk = f"^{p}eps_{wt}_{batch}"
                e.insn(f"low.cond_br {t_ok}, {b_do}, {b_sk} : reg<amdgpu.scc>")
                e.label(b_do)
                boff_e = batch * 8 * 516
                yr = [e.tmp(f"{p}yr_{wt}_{batch}_{j}") for j in range(4)]
                for j in range(4): e.insn(f"{yr[j]} = ds_read_b32 {lrd} {{offset = {boff_e + j * 4}}}")
                hf = e.fwht128_wave4(yr, ln_h)
                yf = []
                for j in range(4):
                    ym = e.tmp(f"{p}ym_{wt}_{batch}_{j}"); yv = e.tmp(f"{p}yv_{wt}_{batch}_{j}")
                    e.insn(f"{ym} = v_mul_f32 {hf[j]}, {c_inv}")
                    e.insn(f"{yv} = v_xor_b32 {ym}, {sv_masks[j]}")
                    yf.append(yv)
                b_f32 = f"^{p}epf_{wt}_{batch}"; b_bf = f"^{p}epb_{wt}_{batch}"
                e.insn(f"low.cond_br {is_f32}, {b_f32}, {b_bf} : reg<amdgpu.scc>")
                e.label(b_f32)
                otbf = e.tmp(f"{p}otbf_{wt}_{batch}"); obsf = e.tmp(f"{p}obsf_{wt}_{batch}")
                obvf = e.tmp(f"{p}obvf_{wt}_{batch}"); oadf = e.tmp(f"{p}oadf_{wt}_{batch}")
                e.insn(f"{otbf} = s_mul_i32 {tg}, {out_rb_f32}")
                e.insn(f"{obsf} = s_add_u32 {otbf}, {out_col_f32}")
                e.insn(f"{obvf} = v_mov_b32_copy {obsf}")
                e.insn(f"{oadf} = v_add_u32 {obvf}, {lx16}")
                yf4 = e.tmp(f"{p}yf4_{wt}_{batch}")
                e.insn(f"{yf4} = concat({yf[0]}, {yf[1]}, {yf[2]}, {yf[3]}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>")
                e.insn(f"global_store_b128_saddr {oadf}, {yf4}, %out_base {{slc = 1, dlc = 1}}")
                e.insn(f"low.br {b_sk}")
                e.label(b_bf)
                otbb = e.tmp(f"{p}otbb_{wt}_{batch}"); obsbb = e.tmp(f"{p}obsb_{wt}_{batch}")
                obvbb = e.tmp(f"{p}obvb_{wt}_{batch}"); oadbb = e.tmp(f"{p}oadb_{wt}_{batch}")
                e.insn(f"{otbb} = s_mul_i32 {tg}, {out_rb_bf16}")
                e.insn(f"{obsbb} = s_add_u32 {otbb}, {out_col_bf16}")
                e.insn(f"{obvbb} = v_mov_b32_copy {obsbb}")
                e.insn(f"{oadbb} = v_add_u32 {obvbb}, {lx8}")
                pk0 = e.pack_bf16x2_rne(yf[0], yf[1], c7f, sel_bf)
                pk1 = e.pack_bf16x2_rne(yf[2], yf[3], c7f, sel_bf)
                pk64 = e.tmp(f"{p}pk64_{wt}_{batch}")
                e.insn(f"{pk64} = concat({pk0}, {pk1}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>")
                e.insn(f"global_store_b64_saddr {oadbb}, {pk64}, %out_base {{slc = 1, dlc = 1}}")
                e.insn(f"low.br {b_sk}")
                e.label(b_sk)
            e.insn("s_barrier")
    e.insn("return")
    e.emit("}")

    if split_k:
        e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index, %gz: index) {{')
        e.emit("  %one = index.constant 1 : index\n  %w256 = index.constant 256 : index")
        e.emit("  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%w256, %one, %one) : index")
        e.emit("} launch(%qw: buffer, %x: buffer, %asc: buffer, %abi: buffer, %sc: buffer, %sv: buffer, %out: buffer, %T: i32, %M: i32, %N: i32, %SK_pack: i32) {")
        e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index\n  %by = kernel.workgroup.id<y> : index\n  %bz = kernel.workgroup.id<z> : index")
        e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32\n  %by32 = index.cast %by : index to i32\n  %bz32 = index.cast %bz : index to i32")
        e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
        e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %by32, %bz32, %qw, %x, %asc, %abi, %sc, %sv, %out, %T, %M, %N, %SK_pack)")
        e.emit("      : (vector<1xi32>, i32, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32)")
        e.emit("  kernel.return\n}\n")
    else:
        e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
        e.emit("  %one = index.constant 1 : index\n  %w256 = index.constant 256 : index")
        e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w256, %one, %one) : index")
        e.emit("} launch(%qw: buffer, %x: buffer, %asc: buffer, %abi: buffer, %sc: buffer, %sv: buffer, %out: buffer, %T: i32, %M: i32, %N: i32, %out_stride: i32, %out_bf16: i32) {")
        e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index\n  %by = kernel.workgroup.id<y> : index")
        e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32\n  %by32 = index.cast %by : index to i32")
        e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
        e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %by32, %qw, %x, %asc, %abi, %sc, %sv, %out, %T, %M, %N, %out_stride, %out_bf16)")
        e.emit("      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32)")
        e.emit("  kernel.return\n}\n")

if __name__ == "__main__":
    e = g.Emitter()
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    emit_qraw_wmma_t64_iu8_soa_k4(e, 16, split_k=False)
    emit_qraw_wmma_t64_iu8_soa_k4(e, 20, split_k=False)
    emit_qraw_wmma_t64_iu8_soa_k4(e, 16, split_k=True)
    emit_qraw_wmma_t64_iu8_soa_k4(e, 20, split_k=True)
    open("kernels/t64_soa.loom", "w").write(e.text())
    print("wrote t64_soa.loom", len(e.text()))
