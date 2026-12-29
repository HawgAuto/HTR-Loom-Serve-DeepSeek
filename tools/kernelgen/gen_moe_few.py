"""FP16 MoE prefill kernels for experts with few tokens. Writes kernels/htr_w11_moe_few.loom.

The 16-token matrix instruction wastes most of its work on small groups, so these use dot products. Each lane owns 8
output rows and walks the columns in order. That is the matrix kernels' summation order, so a token's result does not
depend on how many other tokens share its expert.

One wave per workgroup covers 256 rows. It reads weights a stripe (8 or 16 tile columns) at a time as whole memory lines,
one stripe ahead, and hands them to the lanes through LDS."""
from gen_htr_w11_loom import *

K_SCHED = {4: [1, 1, 1, 1], 5: [1, 1, 1, 2], 6: [1, 2, 1, 2], 7: [1, 2, 2, 2], 8: [2, 2, 2, 2], 10: [2, 3, 2, 3], 12: [3, 3, 3, 3], 16: [4, 4, 4, 4]}
FEW_K4 = (4, 5, 6, 8, 10)   # the matrix kernels keep the other rates at every group size
FEW_MAX = 6                 # most tokens per group
FEW_N = (1, 2, 3, 4, 6)     # one loop per token count, rounded up
X_LDS = 10240               # activations follow the largest weight stripe


def emit_few(e, name, fused):
    """fused: 128 rows of w1 (lanes 0-15) and of w3 (lanes 16-31), then SwiGLU and the rotation for w2, FP16 out.
    Otherwise 256 rows of w2, BF16 out. Skips groups of more than FEW_MAX tokens."""
    p = "fq" if fused else "fo"
    ptrs = ["qw_pool", "meta", "x", "grp_e", "grp_off", "grp_cnt", "sorted_sl", "sorted_tk", "num_grp", "scales", "sv", "out"]
    sig = [(n, "sgpr x2") for n in ptrs] + [(n, "sgpr") for n in ("M", "N", "x_per_slot")]
    if fused: sig += [("w2_su", "sgpr x2"), ("limit_bits", "sgpr")]
    regs = ["%tid: reg<amdgpu.vgpr>", "%bx: reg<amdgpu.sgpr>", "%by: reg<amdgpu.sgpr>"] + [f"%{n}: reg<amdgpu.{t}>" for n, t in sig]
    e.emit(f"low.func.def target<amdgpu.rdna3_5.core>(@htr_gfx1151) @w_{name}(\n    " + ",\n    ".join(regs) + ") asm {")
    e.insn("%lds = storage {byte_alignment = 16, byte_length = " + str(X_LDS + FEW_MAX * 512) + "} : low.storage<workgroup>")
    e.insn("%lds_base = storage_address %lds : low.storage<workgroup> -> reg<amdgpu.vgpr>")

    def I(nm, op):
        v = e.tmp(p + nm); e.insn(f"{v} = {op}"); return v
    def V(x, nm): return I(nm, f"v_mov_b32_copy {x}")
    def S(n): return sc[n]
    def br(cond, a, b): e.insn(f"low.cond_br {cond}, ^{p}_{a}, ^{p}_{b} : reg<amdgpu.scc>")
    def args(names, kind): return [f"{n}: reg<amdgpu.{kind}>" for n in names]
    v0 = e.v_mov(0, p + "v0")
    br(I("gok", f"s_cmp_lt_u32 %by, {I('ngs', 'v_readfirstlane_b32 ' + I('ngv', f'global_load_b32_saddr {v0}, %num_grp'))}"), "run", "exit")
    e.label(f"^{p}_run")
    sc = {n: e.s_mov(n, f"{p}s{n}") for n in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 30, 255)}
    gb = V(I("gbo", f"s_lshl_b32 %by, {S(2)}"), "gbv")
    eid, off, cnt = (I(n + "s", f"v_readfirstlane_b32 {v}") for n, v in [(n, I(n + "v", f"global_load_b32_saddr {gb}, %grp_{n}")) for n in ("e", "off", "cnt")])
    br(I("small", f"s_cmp_lt_u32 {cnt}, {e.s_mov(FEW_MAX + 1, p + 'slim')}"), "go", "exit")
    e.label(f"^{p}_go")
    mb = V(I("mbo", f"s_lshl_b32 {eid}, {S(4)}"), "mbv")
    wl, wh, il = (I(f"ms{j}", f"v_readfirstlane_b32 {v}") for j, v in enumerate(
        [I(f"mv{j}", f"global_load_b32_saddr {mb}, %meta" + (f" {{offset = {4 * j}}}" if j else "")) for j in range(3)]))
    k4_s = I("k4", f"s_and_b32 {il}, {S(255)}")
    qw = e.ptr_add_s_u64("%qw_pool", I("blo", f"s_lshl_b32 {wl}, {S(2)}"),
                         I("bhi", f"s_or_b32 {I('bh0', f's_lshr_b32 {wl}, {S(30)}')}, {I('bh1', f's_lshl_b32 {wh}, {S(2)}')}"))
    nt = I("nt", f"s_lshr_b32 %N, {S(4)}")
    lane = I("lane", "v_and_b32_src0_inline %tid, 31")
    # the wave's four 64-row weight blocks
    if fused:
        g0 = I("g0", f"s_lshl_b32 %bx, {S(1)}"); g2 = I("g2", f"s_add_u32 {g0}, {I('mh', f's_lshr_b32 %M, {S(7)}')}")
        mgs = [g0, I("g1", f"s_add_u32 {g0}, {S(1)}"), g2, I("g3", f"s_add_u32 {g2}, {S(1)}")]
    else:
        g0 = I("g0", f"s_lshl_b32 %bx, {S(2)}"); mgs = [g0] + [I(f"g{j}", f"s_add_u32 {g0}, {S(j)}") for j in (1, 2, 3)]
    ln16 = I("ln16", f"v_lshlrev_b32_src0_inline {lane}, 4"); ln8 = I("ln8", f"v_lshlrev_b32_src0_inline {lane}, 3")
    nl = I("nl", f"v_and_b32_src0_inline {lane}, 7"); ml = I("ml", f"v_lshrrev_b32_src0_inline {lane}, 3")
    # LDS weights: [16-byte chunk][tile column][tile row ^ 4 * (column & 3)], which keeps reads and writes free of bank conflicts
    wr0 = I("wr0", f"v_add_u32 %lds_base, {I('nl8', f'v_lshlrev_b32_src0_inline {nl}, 8')}")
    sw = I("sw", f"v_lshlrev_b32_src0_inline {I('nl3', f'v_and_b32_src0_inline {nl}, 3')}, 6"); ml16 = I("ml16", f"v_lshlrev_b32_src0_inline {ml}, 4")
    wr = [I(f"wr{j}", f"v_add_u32 {wr0}, {I(f'wx{j}', f'v_xor_b32 ' + I(f'wy{j}', f'v_add_u32 {ml16}, ' + e.v_mov(64 * j, f'{p}c64{j}')) + f', {sw}')}") for j in range(4)]
    tr16 = I("tr16", f"v_lshlrev_b32_src0_inline {I('tr', f'v_lshrrev_b32_src0_inline {lane}, 1')}, 4")
    odd = I("odd", f"v_cmp_eq_i32 {I('hr', f'v_and_b32_src0_inline {lane}, 1')}, {e.v_mov(1, p + 'c1')}")   # lanes with rows 8-15 of a tile
    # token rows (past the last one: repeat it, never stored)
    slots, xptr = [], []
    use_tok = I("ut", f"s_cmp_eq_i32 %x_per_slot, {S(0)}")
    xrb = I("xrb", f"s_lshl_b32 %N, {S(1)}"); last = I("last", f"s_sub_u32 {cnt}, {S(1)}")
    raw = []
    for t in range(FEW_MAX):
        i = I(f"ti{t}", f"s_add_u32 {off}, {I(f'tm{t}', f's_min_u32 {e.s_mov(t, f"{p}t{t}")}, {last}') if t else S(0)}")
        a = V(I(f"tb{t}", f"s_lshl_b32 {i}, {S(2)}"), f"tbv{t}")
        raw.append((I(f"tkv{t}", f"global_load_b32_saddr {a}, %sorted_tk"), I(f"slv{t}", f"global_load_b32_saddr {a}, %sorted_sl")))
    for t, (tk, sl) in enumerate(raw):
        sl_s = I(f"sls{t}", f"v_readfirstlane_b32 {sl}"); tk_s = I(f"tks{t}", f"v_readfirstlane_b32 {tk}")
        slots.append(sl_s)
        xi = I(f"xi{t}", f"s_cselect_b32 {tk_s}, {sl_s}, {use_tok}")
        xptr.append(e.ptr_add_s_u64("%x", I(f"xo{t}", f"s_mul_i32 {xi}, {xrb}"), I(f"xoh{t}", f"s_mul_hi_u32 {xi}, {xrb}")))
    c_ga = e.v_mov(GEN_A, p + "ga"); c_gb = e.v_mov(GEN_B, p + "gb"); c_bias = e.v_mov(SAD_BIAS, p + "bias")
    m1534 = e.s_mov(M1534_F16X2, p + "m1534"); c_m16 = e.v_mov(0xFFFF, p + "m16"); c_sh16 = e.v_mov(16, p + "sh16")

    def extract(words, r, k4, cache):
        """The 16 trellis states of row r from the tile's 2 * k4 words."""
        W = 2 * k4; cum = 0; out = []
        for c in range(16):
            cum += K_SCHED[k4][c & 3]
            s = (r * 4 * k4 + cum - 16) % (64 * k4); w, o = s >> 5, s & 31
            if o == 16: out.append(I("st", f"v_and_b32 {words[w]}, {c_m16}"))
            elif o == 0: out.append(I("st", f"v_lshrrev_b32_src0_inline {words[w]}, 16"))
            elif o < 16: out.append(I("st", f"v_bfe_u32_offset_width_inline {words[w]} {{offset = {16 - o}, width = 16}}"))
            else:
                if w not in cache: cache[w] = I("al", f"v_alignbit_b32 {words[w]}, {words[(w + 1) % W]}, {c_sh16}")
                out.append(I("st", f"v_bfe_u32_offset_width_inline {cache[w]} {{offset = {32 - o}, width = 16}}"))
        return out

    def loop(k4, n):
        W = 2 * k4; Pk = 1 if W % 4 == 0 else 2; nb = W * Pk >> 2
        lp = f"{p}_{k4}_{n}"; tag = f"{k4}_{n}"; xw = f"vgpr x{2 * Pk}"
        ns, qmg = geo[k4]
        def load(s, tg):   # activations first: they come from cache, so the slow weight loads never hold them up
            xo = V(I(f"xo{tg}{tag}", f"s_lshl_b32 {s}, {S(8) if Pk == 1 else S(9)}"), f"xov{tg}{tag}") if s else None
            la = ln8 if Pk == 1 else ln16
            xa = I(f"xa{tg}{tag}", f"v_add_u32 {la}, {xo}") if s else la
            x = [I(f"xl{tg}{tag}", f"global_load_b{64 * Pk}_saddr {xa}, {xptr[t]}") for t in range(n)]
            so = I(f"so{tg}{tag}", f"s_mul_i32 {s}, {e.s_mov(nb * 512, f'{p}stripe{tg}{tag}')}") if s else None
            w = []
            for q in qmg:
                q = e.ptr_add_s_u64(q, so) if s else q
                w += [I(f"w{tg}{tag}", f"global_load_b128_saddr {ln16}, {q} {{" + (f"offset = {512 * j}, " if j else "") + "slc = 1, dlc = 1}") for j in range(nb)]
            return x, w
        x, w = load(None, "p")
        z = args([v0] * (8 * n), "vgpr")
        e.insn(f"low.br ^{lp}_s({', '.join(args([S(0)], 'sgpr') + z + args(x, xw) + args(w, 'vgpr x4'))})")
        flat = lambda a: [v for row in a for v in row]
        acc = [[f"%{lp}_a{t}_{r}" for r in range(8)] for t in range(n)]
        xc = [f"%{lp}_x{t}" for t in range(n)]; wc = [f"%{lp}_w{j}" for j in range(4 * nb)]
        e.label(f"^{lp}_s({', '.join(args([f'%{lp}_s'], 'sgpr') + args(flat(acc), 'vgpr') + args(xc, xw) + args(wc, 'vgpr x4'))})")
        for t in range(n): e.insn(f"ds_write_b{64 * Pk} {xwr[Pk]}, {xc[t]} {{offset = {X_LDS + 512 * t}}}")
        for j in range(4):
            for q in range(nb): e.insn(f"ds_write_b128 {wr[j]}, {wc[j * nb + q]}" + (f" {{offset = {2048 * q}}}" if q else ""))
        s_n = I("sn" + tag, f"s_add_u32 %{lp}_s, {S(1)}")
        e.insn(f"low.cond_br {I('more' + tag, f's_cmp_lt_u32 {s_n}, {ns}')}, ^{lp}_pf, ^{lp}_np : reg<amdgpu.scc>")
        e.label(f"^{lp}_pf"); xn, wn = load(s_n, "n")
        e.insn(f"low.br ^{lp}_g({', '.join(args(xn, xw) + args(wn, 'vgpr x4'))})")
        e.label(f"^{lp}_np"); e.insn(f"low.br ^{lp}_g({', '.join(args(xc, xw) + args(wc, 'vgpr x4'))})")
        xn = [f"%{lp}_xn{t}" for t in range(n)]; wn = [f"%{lp}_wn{j}" for j in range(4 * nb)]
        e.label(f"^{lp}_g({', '.join(args(xn, xw) + args(wn, 'vgpr x4'))})")
        e.insn("s_barrier")
        e.insn(f"low.br ^{lp}_l({', '.join(args([S(0)], 'sgpr') + args(flat(acc), 'vgpr'))})")
        ai = [[f"%{lp}_b{t}_{r}" for r in range(8)] for t in range(n)]
        e.label(f"^{lp}_l({', '.join(args([f'%{lp}_c'], 'sgpr') + args(flat(ai), 'vgpr'))})")   # one tile column (two when Pk = 2)
        c = f"%{lp}_c"
        rd = I("rd" + tag, f"v_add_u32 {I('rx' + tag, f'v_xor_b32 {tr16}, ' + V(I('rs' + tag, f's_lshl_b32 ' + I('rc' + tag, f's_and_b32 {c}, {S(3)}') + f', {S(6)}'), 'rsv' + tag))}, "
                             f"{I('ra' + tag, f'v_add_u32 %lds_base, ' + V(I('rb' + tag, f's_lshl_b32 {c}, {S(8)}'), 'rbv' + tag))}")
        xr = I("xr" + tag, f"v_add_u32 %lds_base, {V(I('xs' + tag, f's_lshl_b32 {c}, {S(5) if Pk == 1 else S(6)}'), 'xsv' + tag)}")
        cur = [list(a) for a in ai]
        k_words = {}
        def word(i):
            if i >> 2 not in k_words: k_words[i >> 2] = I("wq", f"ds_read_b128 {rd}" + (f" {{offset = {2048 * (i >> 2)}}}" if i >> 2 else ""))
            return I("wd", f"slice {k_words[i >> 2]}[{i & 3}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
        for pl in range(Pk):
            xs = []
            for t in range(n):
                h = [I("xq", f"ds_read_b128 {xr} {{offset = {X_LDS + 512 * t + 32 * pl + 16 * j}}}") for j in range(2)]
                xs.append([I("xd", f"slice {h[q >> 2]}[{q & 3}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>") for q in range(8)])
            # rows 8-15 hold the same bit layout k4 words further on, so every lane decodes "rows 0-7" of its own half
            tw = [word(pl * W + i) for i in range(W)]
            hw = [I("hw", f"v_cndmask_b32 {tw[i]}, {tw[i + k4]}, {odd}") for i in range(k4)] + [None] * (k4 - 1) + [I("hp", f"v_cndmask_b32 {tw[W - 1]}, {tw[k4 - 1]}, {odd}")]
            for r0 in range(0, 8, 2):
                cache = {}; st = [extract(hw, r0 + d, k4, cache) for d in range(2)]
                for q in range(8):
                    ha = [I("ha", f"v_mad_u32_u24 {st[d][2 * q]}, {c_ga}, {c_gb}") for d in range(2)]
                    hb = [I("hb", f"v_mad_u32_u24 {st[d][2 * q + 1]}, {c_ga}, {c_gb}") for d in range(2)]
                    lo = [I("lo", f"v_sad_u8 {ha[d]}, {v0}, {c_bias}") for d in range(2)]
                    pk = [I("pk", f"v_sad_hi_u8 {hb[d]}, {v0}, {lo[d]}") for d in range(2)]
                    wf = [I("wf", f"v_pk_add_f16 {pk[d]}, {m1534}") for d in range(2)]
                    for t in range(n):
                        for d in range(2):
                            cur[t][r0 + d] = I("ac", f"v_dot2_f32_f16 {wf[d]}, {xs[t][q]}, {cur[t][r0 + d]}")
        c_n = I("cn" + tag, f"s_add_u32 {c}, {S(1)}")
        e.insn(f"low.cond_br {I('cm' + tag, f's_cmp_lt_u32 {c_n}, {S(8)}')}, ^{lp}_ln, ^{lp}_ld : reg<amdgpu.scc>")
        e.label(f"^{lp}_ln"); e.insn(f"low.br ^{lp}_l({', '.join(args([c_n], 'sgpr') + args(flat(cur), 'vgpr'))})")
        e.label(f"^{lp}_ld"); e.insn("s_barrier")
        e.insn(f"low.cond_br {I('mr' + tag, f's_cmp_lt_u32 {s_n}, {ns}')}, ^{lp}_n, ^{lp}_d : reg<amdgpu.scc>")
        e.label(f"^{lp}_n"); e.insn(f"low.br ^{lp}_s({', '.join(args([s_n], 'sgpr') + args(flat(cur), 'vgpr') + args(xn, xw) + args(wn, 'vgpr x4'))})")
        e.label(f"^{lp}_d"); e.insn(f"low.br ^{p}_ep({', '.join(args(flat(cur) + [v0] * (8 * (FEW_MAX - n)), 'vgpr'))})")

    xwr = {1: I("xw1", f"v_add_u32 %lds_base, {ln8}"), 2: I("xw2", f"v_add_u32 %lds_base, {ln16}")}
    geo = {}
    ks = FEW_K4
    for j, k4 in enumerate(ks):
        nxt = f"chk{ks[j + 1]}" if j + 1 < len(ks) else "exit"
        br(I(f"eq{k4}", f"s_cmp_eq_i32 {k4_s}, {e.s_mov(k4, f'{p}ck{k4}')}"), f"case{k4}", nxt)
        e.label(f"^{p}_case{k4}")
        W = 2 * k4; Pk = 1 if W % 4 == 0 else 2
        ns = I(f"ns{k4}", f"s_lshr_b32 {nt}, {S(3) if Pk == 1 else S(4)}")
        mg_b = I(f"mgb{k4}", f"s_mul_i32 {ns}, {e.s_mov((W * Pk >> 2) * 512, f'{p}stb{k4}')}")
        geo[k4] = ns, [e.ptr_add_s_u64(qw, I(f"q{k4}lo", f"s_mul_i32 {g}, {mg_b}"), I(f"q{k4}hi", f"s_mul_hi_u32 {g}, {mg_b}")) for g in mgs]
        for n in FEW_N[:-1]:
            br(I(f"n{k4}{n}", f"s_cmp_lt_u32 {cnt}, {e.s_mov(n + 1, f'{p}nl{k4}{n}')}"), f"k{k4}n{n}", f"k{k4}g{n}")
            e.label(f"^{p}_k{k4}n{n}"); loop(k4, n)
            e.label(f"^{p}_k{k4}g{n}")
        loop(k4, FEW_N[-1])
        if j + 1 < len(ks): e.label(f"^{p}_{nxt}")

    # ---- one token at a time: lay its 256 sums out in LDS, scale and rotate each block of 128 rows, store ----
    ac = [f"%{p}_e{i}" for i in range(8 * FEW_MAX)]
    e.label(f"^{p}_ep({', '.join(args(ac, 'vgpr'))})")
    lw = I("lw", f"v_add_u32 %lds_base, {I('l32', f'v_lshlrev_b32_src0_inline {lane}, 5')}")
    lr = I("lr", f"v_add_u32 %lds_base, {I('l16', f'v_lshlrev_b32_src0_inline {lane}, 4')}"); lx8 = I("lx8", f"v_lshlrev_b32_src0_inline {lane}, 3")
    lwx4 = I("lwx4", f"v_lshlrev_b32_src0_inline {I('lw3', f'v_lshrrev_b32_src0_inline {lane}, 3')}, 2")
    sgsh = I("sgsh", f"v_lshlrev_b32_src0_inline {I('ln7', f'v_and_b32_src0_inline {lane}, 7')}, 2")
    def signs(w, nm):
        r = I(nm + "q", f"v_lshrrev_b32 {sgsh}, {w}")
        return [I(nm + "m", f"v_lshlrev_b32_src0_inline {I(nm + 'n', f'v_lshrrev_b32_src0_inline {r}, {j}') if j else r}, 31") for j in range(4)]
    blk0 = "%bx" if fused else I("blk0", f"s_lshl_b32 %bx, {S(1)}")
    sc_e = I("sce", f"s_mul_i32 {eid}, {I('scrb', f's_lshl_b32 %M, {S(1)}')}"); sv_e = I("sve", f"s_mul_i32 {eid}, {I('svrb', f's_lshr_b32 %M, {S(3)}')}")
    if fused:
        su_e = I("sue", f"s_mul_i32 {eid}, {I('surb', f's_lshr_b32 %M, {S(4)}')}"); mb2 = I("mb2", f"s_lshr_b32 %M, {S(8)}")
    pre = []
    for h in range(2):
        blk = I("bk", f"s_add_u32 {blk0}, {(mb2 if fused else S(1)) if h else S(0)}")
        ad = I("scad", f"v_add_u32 {V(I('scs', f's_add_u32 {sc_e}, ' + I('b256', f's_lshl_b32 {blk}, {S(8)}')), 'scv')}, {lx8}")
        sd = I("svad", f"v_add_u32 {V(I('svs', f's_add_u32 {sv_e}, ' + I('b16', f's_lshl_b32 {blk}, {S(4)}')), 'svv')}, {lwx4}")
        pre.append((I("sc0", f"global_load_b32_saddr {ad}, %scales"), I("sc1", f"global_load_b32_saddr {ad}, %scales {{offset = 4}}"), I("svw", f"global_load_b32_saddr {sd}, %sv")))
    if fused:
        suw = [I("suw", f"global_load_b32_saddr {I('suad', f'v_add_u32 ' + V(I('sus', f's_add_u32 {su_e}, ' + I('su16', f's_lshl_b32 ' + I('sub', f's_add_u32 {blk0}, {S(h)}') + f', {S(4)}')), 'suv') + f', {lwx4}')}, %w2_su") for h in range(1)]
    c_inv = e.v_mov(U32_CBSCALE_INV_SQRT128, p + "cinv"); c_7f = e.v_mov(U32_7FFF, p + "c7f"); c_bs = e.v_mov(SEL_BF16_PK, p + "cbs")
    if fused:
        lim = V("%limit_bits", "lim"); nlim = I("nlim", f"v_xor_b32 {lim}, {e.v_mov(0x80000000, p + 'sgn')}")
        c_nl = e.v_mov(U32_NEG_LOG2E, p + "nl2"); c_one = e.v_mov(U32_ONE, p + "one"); c_i2 = e.v_mov(U32_INV_SQRT128, p + "i2"); sel16 = e.v_mov(SEL_F16_PK, p + "sel")
    fac = []
    for s0, s1, svw in pre:
        sm = signs(svw, "sv")
        fac.append([(I("sf", f"v_cvt_f32_f16{'_input_high' if j & 1 else ''} {(s0, s1)[j >> 1]}"), I("ci", f"v_xor_b32 {c_inv}, {sm[j]}")) for j in range(4)])
    sus = [signs(x, "su") for x in suw] if fused else None
    out_rb = "%M" if fused else I("orb", f"s_lshl_b32 %M, {S(1)}")
    x4 = "(reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>"
    for t in range(FEW_MAX):
        if t:
            br(I(f"tk{t}", f"s_cmp_lt_u32 {e.s_mov(t, f'{p}et{t}')}, {cnt}"), f"tok{t}", "exit"); e.label(f"^{p}_tok{t}")
        e.insn("s_barrier")
        for q in range(2):
            e.insn(f"ds_write_b128 {lw}, {I('cv', f'concat(' + ', '.join(ac[8 * t + 4 * q:8 * t + 4 * q + 4]) + f') : {x4}')}" + (f" {{offset = {16 * q}}}" if q else ""))
        e.insn("s_barrier")
        ys = []
        for h in range(2):
            y4 = I("y4", f"ds_read_b128 {lr}" + (f" {{offset = {512 * h}}}" if h else ""))
            y = [I("ys", f"v_mul_f32 {I('y', f'slice {y4}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>')}, {fac[h][j][0]}") for j in range(4)]
            hf = e.fwht128_wave4(y, lane)
            ys.append([I("yf", f"v_mul_f32 {hf[j]}, {fac[h][j][1]}") for j in range(4)])
        row = I("orow", f"s_mul_i32 {slots[t]}, {out_rb}")
        for h in range(1 if fused else 2):
            if fused:
                hs = []
                for j in range(4):
                    gc = I("gc", f"v_min_f32 {ys[h][j]}, {lim}")
                    uc = I("uc", f"v_min_f32 {I('u0', f'v_max_f32 {ys[1][j]}, {nlim}')}, {lim}")
                    ex = I("ex", f"v_exp_f32 {I('arg', f'v_mul_f32 {gc}, {c_nl}')}")
                    silu = I("silu", f"v_mul_f32 {gc}, {I('sig', 'v_rcp_f32 ' + I('den', f'v_add_f32 {ex}, {c_one}'))}")
                    hs.append(I("hs", f"v_xor_b32 {I('hv', f'v_mul_f32 {silu}, {uc}')}, {sus[h][j]}"))
                hf = e.fwht128_wave4(hs, lane)
                z = [I("z", f"v_mul_f32 {hf[j]}, {c_i2}") for j in range(4)]
                pks = [e.pack_f16x2_rne(z[0], z[1], sel16), e.pack_f16x2_rne(z[2], z[3], sel16)]
            else:
                pks = [e.pack_bf16x2_rne(ys[h][2 * j], ys[h][2 * j + 1], c_7f, c_bs) for j in range(2)]
            oad = I("oad", f"v_add_u32 {V(I('os', f's_add_u32 {row}, ' + I('ob', f's_lshl_b32 ' + I('obk', f's_add_u32 {blk0}, {S(h)}') + f', {S(8)}')), 'ov')}, {lx8}")
            for j in range(2): e.insn(f"global_store_b32_saddr {oad}, {pks[j]}, %out" + (" {offset = 4}" if j else ""))
    e.insn(f"low.br ^{p}_exit")
    e.label(f"^{p}_exit")
    e.insn("return")
    e.emit("}")
    e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{\n  %one = index.constant 1 : index\n  %tpw = index.constant 32 : index')
    e.emit("  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%tpw, %one, %one) : index")
    e.emit("} launch(" + ", ".join(f"%{n}: {'buffer' if t.endswith('x2') else 'i32'}" for n, t in sig) + ") {")
    e.emit("  %tid = kernel.workitem.id<x> : index\n  %bx = kernel.workgroup.id<x> : index\n  %by = kernel.workgroup.id<y> : index")
    e.emit("  %t32 = index.cast %tid : index to i32\n  %bx32 = index.cast %bx : index to i32\n  %by32 = index.cast %by : index to i32\n  %tv = vector.splat %t32 : vector<1xi32>")
    e.emit(f"  low.invoke @w_{name}(%tv, %bx32, %by32, {', '.join('%' + n for n, _ in sig)})")
    e.emit(f"      : (vector<1xi32>, i32, i32, {', '.join('buffer' if t.endswith('x2') else 'i32' for _, t in sig)})\n  kernel.return\n}}\n")


def main(path):
    e = Emitter()
    e.emit("// Generated by tools/kernelgen/gen_moe_few.py")
    e.emit("amdgpu.target<gfx1151> @htr_gfx1151 {subgroup_size = 32}")
    e.emit()
    emit_few(e, "htr_w11_moe_f16_fused_few_soa_kswitch", True)
    emit_few(e, "htr_w11_moe_f16_few_soa_kswitch", False)
    with open(path, "w") as f:
        f.write(e.text())


if __name__ == "__main__":
    main("kernels/htr_w11_moe_few.loom")
