import sys
import gen_htr_w11_loom as g

# 1) Pure-Loom packed router_topk (4 tokens/WG, block=128 = 4 Wave32s, E=384, K<=8)
#    Caches gate_bias[E=384] (1,536 B) in LDS shared across all 4 tokens/WG.
#    Exact sigmoid(x) = 1 / (1 + exp(-x)) via v_mul(-log2e) + v_exp_f32 + v_add(1) + v_rcp_f32
#    (matches DSV4.1 router_topk with group-free bias-added top-K selection + normalize + route_scale).
def emit_router_topk_packed(e, toks_per_wg=4, E_max=512):
    p = f"rtp{toks_per_wg}_"
    name = f"htr_w11_router_topk_packed_t{toks_per_wg}"
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(")
    e.emit("    %tid: reg<amdgpu.vgpr>, %bx: reg<amdgpu.sgpr>,")
    e.emit("    %topk_idx: reg<amdgpu.sgpr x2>, %topk_w: reg<amdgpu.sgpr x2>,")
    e.emit("    %logits: reg<amdgpu.sgpr x2>, %bias: reg<amdgpu.sgpr x2>,")
    e.emit("    %T: reg<amdgpu.sgpr>, %E: reg<amdgpu.sgpr>, %K: reg<amdgpu.sgpr>, %route_scale_bits: reg<amdgpu.sgpr>) asm {")
    # LDS: bias[E_max] float = 2048 B
    e.insn(f"%lds = storage {{byte_alignment = 16, byte_length = {E_max * 4}}} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")
    s0 = e.s_mov(0, f"{p}s0"); s1 = e.s_mov(1, f"{p}s1"); s2 = e.s_mov(2, f"{p}s2")
    s32 = e.s_mov(32, f"{p}s32"); s128 = e.s_mov(128, f"{p}s128"); s_tpw = e.s_mov(toks_per_wg, f"{p}stpw")
    w_v = e.tmp(f"{p}wv"); w_s = e.tmp(f"{p}ws"); lane = e.tmp(f"{p}ln")
    e.insn(f"{w_v} = v_lshrrev_b32_src0_inline %tid, 5")
    e.insn(f"{w_s} = v_readfirstlane_b32 {w_v}")
    e.insn(f"{lane} = v_and_b32_src0_inline %tid, 31")
    n_threads = toks_per_wg * 32

    # Cooperative load of gate_bias[0..E-1] into LDS (unrolled, stride=n_threads)
    e_v = e.v_mov_copy("%E", f"{p}ev")
    for bi_it in range((E_max + n_threads - 1) // n_threads):
        off_it = bi_it * n_threads
        bidx = "%tid" if off_it == 0 else e.tmp(f"{p}bidx_{bi_it}")
        if off_it > 0:
            e.insn(f"{bidx} = v_add_u32 %tid, {e.v_mov(off_it, f'{p}bof_{bi_it}')}")
        b_ok = e.tmp(f"{p}bok_{bi_it}")
        e.insn(f"{b_ok} = v_cmp_lt_i32 {bidx}, {e_v}")
        ex0 = e.tmp(f"{p}ex0_{bi_it}"); exc0 = e.tmp(f"{p}exc0_{bi_it}")
        e.insn(f"{ex0}, {exc0} = s_and_saveexec_b64 {b_ok}")
        bad = e.tmp(f"{p}bad_{bi_it}"); bv = e.tmp(f"{p}bv_{bi_it}"); lba = e.tmp(f"{p}lba0_{bi_it}")
        e.insn(f"{bad} = v_lshlrev_b32_src0_inline {bidx}, 2")
        e.insn(f"{bv} = global_load_b32_saddr {bad}, %bias")
        e.insn(f"{lba} = v_add_u32 %lds_base, {bad}")
        e.insn(f"ds_write_b32 {lba}, {bv}")
        e.insn(f"s_mov_b64_exec {ex0}")
    e.insn("s_barrier")

    # Each wave owns 1 token: tok = bx * toks_per_wg + w_s
    t_b0 = e.tmp(f"{p}tb0"); tok = e.tmp(f"{p}tok"); t_ok = e.tmp(f"{p}tokok")
    e.insn(f"{t_b0} = s_mul_i32 %bx, {s_tpw}")
    e.insn(f"{tok} = s_add_u32 {t_b0}, {w_s}")
    e.insn(f"{t_ok} = s_cmp_lt_u32 {tok}, %T")
    e.insn(f"low.cond_br {t_ok}, ^{p}go, ^{p}ex : reg<amdgpu.scc>")
    e.label(f"^{p}go")

    # Compute logits row pointer
    e_b4 = e.tmp(f"{p}eb4"); row_lo = e.tmp(f"{p}rlo"); row_hi = e.tmp(f"{p}rhi")
    e.insn(f"{e_b4} = s_lshl_b32 %E, {s2}")
    e.insn(f"{row_lo} = s_mul_i32 {tok}, {e_b4}")
    e.insn(f"{row_hi} = s_mul_hi_u32 {tok}, {e_b4}")
    lrow = e.ptr_add_s_u64("%logits", row_lo, row_hi)

    # Preload up to E=384 = 12 values/lane (32*12=384) into VGPRs — 1 pass, zero reload!
    c_nlog2e = e.v_mov(0xBFB8AA3B, f"{p}nl2e"); c_one = e.v_mov(0x3F800000, f"{p}one")
    c_ninf = e.v_mov(0xFF800000, f"{p}ninf"); zv = e.v_mov(0, f"{p}zv")
    scores = []; biased = []; ids = []
    for c in range(12):
        idx_c = e.tmp(f"{p}ic_{c}"); in_e = e.tmp(f"{p}ine_{c}")
        e.insn(f"{idx_c} = v_add_u32 {lane}, {e.v_mov(c * 32, f'{p}c32_{c}')}")
        e.insn(f"{in_e} = v_cmp_lt_i32 {idx_c}, {e_v}")
        ex1 = e.tmp(f"{p}ex1_{c}"); exc1 = e.tmp(f"{p}exc1_{c}")
        lx = e.tmp(f"{p}lx_{c}"); lad = e.tmp(f"{p}lad_{c}")
        lv = e.tmp(f"{p}lv_{c}"); bval = e.tmp(f"{p}bval_{c}")
        e.insn(f"{lad} = v_lshlrev_b32_src0_inline {idx_c}, 2")
        e.insn(f"{ex1}, {exc1} = s_and_saveexec_b64 {in_e}")
        e.insn(f"{lv} = global_load_b32_saddr {lad}, {lrow}")
        l_ba = e.tmp(f"{p}lba_{c}"); e.insn(f"{l_ba} = v_add_u32 %lds_base, {lad}")
        e.insn(f"{bval} = ds_read_b32 {l_ba}")
        e.insn(f"s_mov_b64_exec {ex1}")
        lv_m = e.tmp(f"{p}lvm_{c}")
        e.insn(f"{lv_m} = v_cndmask_b32 {c_ninf}, {lv}, {in_e}")
        # Sigmoid
        t1 = e.tmp(f"{p}t1_{c}"); t2 = e.tmp(f"{p}t2_{c}"); t3 = e.tmp(f"{p}t3_{c}"); sg = e.tmp(f"{p}sg_{c}")
        e.insn(f"{t1} = v_mul_f32 {lv_m}, {c_nlog2e}")
        e.insn(f"{t2} = v_exp_f32 {t1}")
        e.insn(f"{t3} = v_add_f32 {t2}, {c_one}")
        e.insn(f"{sg} = v_rcp_f32 {t3}")
        bs = e.tmp(f"{p}bs_{c}")
        e.insn(f"{bs} = v_add_f32 {sg}, {bval}")
        bs_m = e.tmp(f"{p}bsm_{c}")
        e.insn(f"{bs_m} = v_cndmask_b32 {c_ninf}, {bs}, {in_e}")
        scores.append(sg); biased.append(bs_m); ids.append(idx_c)

    # K=6 sequential argmax passes with wave DPP reduction (exact leftmost tie-break!)
    sel_ids = []; sel_w = []
    w_sum = e.v_mov(0, f"{p}wsum0")
    cur_biased = list(biased)
    for k in range(6):
        # Thread-local max over 12 slots
        bm = cur_biased[0]; bi = ids[0]; bw = scores[0]
        for c in range(1, 12):
            gt = e.tmp(f"{p}gt_{k}_{c}")
            e.insn(f"{gt} = v_cmp_gt_f32 {cur_biased[c]}, {bm}")
            nbm = e.tmp(f"{p}nbm_{k}_{c}"); nbi = e.tmp(f"{p}nbi_{k}_{c}"); nbw = e.tmp(f"{p}nbw_{k}_{c}")
            e.insn(f"{nbm} = v_cndmask_b32 {bm}, {cur_biased[c]}, {gt}")
            e.insn(f"{nbi} = v_cndmask_b32 {bi}, {ids[c]}, {gt}")
            e.insn(f"{nbw} = v_cndmask_b32 {bw}, {scores[c]}, {gt}")
            bm, bi, bw = nbm, nbi, nbw
        # Wave32 max reduction via DPP + readlane (lowest lane wins on tie)
        for ctrl in (353, 354, 356, 360):  # row_xmask: 1,2,4,8
            om = e.tmp(f"{p}om_{k}_{ctrl}"); oi = e.tmp(f"{p}oi_{k}_{ctrl}"); ow = e.tmp(f"{p}ow_{k}_{ctrl}")
            e.insn(f"{om} = v_mov_b32_dpp16 {bm} {{dpp_ctrl = {ctrl}}}")
            e.insn(f"{oi} = v_mov_b32_dpp16 {bi} {{dpp_ctrl = {ctrl}}}")
            e.insn(f"{ow} = v_mov_b32_dpp16 {bw} {{dpp_ctrl = {ctrl}}}")
            gt = e.tmp(f"{p}wg_{k}_{ctrl}"); eq = e.tmp(f"{p}we_{k}_{ctrl}"); lt = e.tmp(f"{p}wl_{k}_{ctrl}")
            e.insn(f"{gt} = v_cmp_gt_f32 {om}, {bm}")
            e.insn(f"{eq} = v_cmp_eq_f32 {om}, {bm}")
            e.insn(f"{lt} = v_cmp_lt_i32 {oi}, {bi}")
            tl = e.tmp(f"{p}wtl_{k}_{ctrl}"); tk = e.tmp(f"{p}wtk_{k}_{ctrl}")
            e.insn(f"{tl} = s_and_b64 {eq}, {lt}")
            e.insn(f"{tk} = s_or_b64 {gt}, {tl}")
            nbm = e.tmp(f"{p}wbm_{k}_{ctrl}"); nbi = e.tmp(f"{p}wbi_{k}_{ctrl}"); nbw = e.tmp(f"{p}wbw_{k}_{ctrl}")
            e.insn(f"{nbm} = v_cndmask_b32 {bm}, {om}, {tk}")
            e.insn(f"{nbi} = v_cndmask_b32 {bi}, {oi}, {tk}")
            e.insn(f"{nbw} = v_cndmask_b32 {bw}, {ow}, {tk}")
            bm, bi, bw = nbm, nbi, nbw
        # Cross-half-wave (16 lanes) via permlanex16
        om = e.tmp(f"{p}pxm_{k}"); oi = e.tmp(f"{p}pxi_{k}"); ow = e.tmp(f"{p}pxw_{k}")
        e.insn(f"{om} = v_permlanex16_b32_src12_inline {bm}, 0, 0")
        e.insn(f"{oi} = v_permlanex16_b32_src12_inline {bi}, 0, 0")
        e.insn(f"{ow} = v_permlanex16_b32_src12_inline {bw}, 0, 0")
        gt = e.tmp(f"{p}pg_{k}"); eq = e.tmp(f"{p}pe_{k}"); lt = e.tmp(f"{p}pl_{k}")
        e.insn(f"{gt} = v_cmp_gt_f32 {om}, {bm}")
        e.insn(f"{eq} = v_cmp_eq_f32 {om}, {bm}")
        e.insn(f"{lt} = v_cmp_lt_i32 {oi}, {bi}")
        tl = e.tmp(f"{p}ptl_{k}"); tk = e.tmp(f"{p}ptk_{k}")
        e.insn(f"{tl} = s_and_b64 {eq}, {lt}")
        e.insn(f"{tk} = s_or_b64 {gt}, {tl}")
        win_i = e.tmp(f"{p}wi_{k}"); win_w = e.tmp(f"{p}ww_{k}")
        e.insn(f"{win_i} = v_cndmask_b32 {bi}, {oi}, {tk}")
        e.insn(f"{win_w} = v_cndmask_b32 {bw}, {ow}, {tk}")
        sel_ids.append(win_i); sel_w.append(win_w)
        nws = e.tmp(f"{p}nws_{k}"); e.insn(f"{nws} = v_add_f32 {w_sum}, {win_w}"); w_sum = nws
        # Mask out winner for next pass
        for c in range(12):
            is_win = e.tmp(f"{p}isw_{k}_{c}"); nb = e.tmp(f"{p}nbb_{k}_{c}")
            e.insn(f"{is_win} = v_cmp_eq_i32 {ids[c]}, {win_i}")
            e.insn(f"{nb} = v_cndmask_b32 {cur_biased[c]}, {c_ninf}, {is_win}")
            cur_biased[c] = nb

    # Normalize & store (lane 0 writes K=6 ints + K=6 floats)
    is_l0 = e.tmp(f"{p}isl0"); e.insn(f"{is_l0} = v_cmp_eq_i32 {lane}, {zv}")
    c_eps = e.v_mov(0x2F800000, f"{p}eps")  # ~1e-10
    den = e.tmp(f"{p}den"); inv = e.tmp(f"{p}inv"); rs_v = e.v_mov_copy("%route_scale_bits", f"{p}rsv"); sc = e.tmp(f"{p}sc")
    e.insn(f"{den} = v_max_f32 {w_sum}, {c_eps}")
    e.insn(f"{inv} = v_rcp_f32 {den}")
    e.insn(f"{sc} = v_mul_f32 {inv}, {rs_v}")
    k_b4 = e.tmp(f"{p}kb4"); t_kb = e.tmp(f"{p}tkb"); t_kbv = e.tmp(f"{p}tkbv")
    e.insn(f"{k_b4} = s_lshl_b32 %K, {s2}")
    e.insn(f"{t_kb} = s_mul_i32 {tok}, {k_b4}")
    e.insn(f"{t_kbv} = v_mov_b32_copy {t_kb}")
    ex2 = e.tmp(f"{p}ex2"); exc2 = e.tmp(f"{p}exc2")
    e.insn(f"{ex2}, {exc2} = s_and_saveexec_b64 {is_l0}")
    for k in range(6):
        wf = e.tmp(f"{p}wf_{k}"); e.insn(f"{wf} = v_mul_f32 {sel_w[k]}, {sc}")
        of = f" {{offset = {k * 4}}}" if k else ""
        e.insn(f"global_store_b32_saddr {t_kbv}, {sel_ids[k]}, %topk_idx{of}")
        e.insn(f"global_store_b32_saddr {t_kbv}, {wf}, %topk_w{of}")
    e.insn(f"s_mov_b64_exec {ex2}")
    e.insn(f"low.br ^{p}ex")
    e.label(f"^{p}ex")
    e.insn("return")
    e.emit("}")

    e.emit(f'kernel.def export("{name}") @{name}(%gx: index) {{')
    e.emit(f"  %one = index.constant 1 : index\n  %w{n_threads} = index.constant {n_threads} : index")
    e.emit(f"  kernel.launch.config workgroups(%gx, %one, %one) workgroup_size(%w{n_threads}, %one, %one) : index")
    e.emit("} launch(%topk_idx: buffer, %topk_w: buffer, %logits: buffer, %bias: buffer, %T: i32, %E: i32, %K: i32, %route_scale_bits: i32) {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32")
    e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %topk_idx, %topk_w, %logits, %bias, %T, %E, %K, %route_scale_bits)")
    e.emit("      : (vector<1xi32>, i32, buffer, buffer, buffer, buffer, i32, i32, i32, i32)")
    e.emit("  kernel.return\n}\n")

if __name__ == "__main__":
    e = g.Emitter()
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    emit_router_topk_packed(e, toks_per_wg=4)
    emit_router_topk_packed(e, toks_per_wg=8)
    open("kernels/router_topk_packed.loom", "w").write(e.text())
    print("wrote router_topk_packed.loom", len(e.text()))
