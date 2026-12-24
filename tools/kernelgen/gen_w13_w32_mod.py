import sys

import gen_htr_w11_loom as g

GEN_A = g.GEN_A
GEN_B = g.GEN_B
IU8_SAD_BIAS = g.IU8_SAD_BIAS
IU8_SEL_6420 = g.IU8_SEL_6420
U32_7FFF = g.U32_7FFF
SEL_BF16_PK = g.SEL_BF16_PK


def emit_w13_c256_w32_soa(
    e, name="htr_w11_moe_w1w3_swiglu_rht128_iu8_c256_w32_soa_kswitch"
):
  HOT_MOE_K4 = [4, 5, 6, 7, 8, 10]
  lds_bytes = 32896
  p = "mw32"
  e.emit(
      "// Auto-generated w1w3_c256_w32_soa (block=1024, 32 waves, 8 accs/wave <="
      " 96V!)"
  )
  e.emit()
  e.emit(
      f"low.func.def schedule(phased) target<amdgpu.rdna3_5.core>(@htr_gfx1151)"
      f" @w_{name}("
  )
  args = [
      "%tid: reg<amdgpu.vgpr>",
      "%bx: reg<amdgpu.sgpr>",
      "%by: reg<amdgpu.sgpr>",
      "%qw_pool: reg<amdgpu.sgpr x2>",
      "%meta: reg<amdgpu.sgpr x2>",
      "%x_i8: reg<amdgpu.sgpr x2>",
      "%ascale: reg<amdgpu.sgpr x2>",
      "%abias: reg<amdgpu.sgpr x2>",
      "%grp_e: reg<amdgpu.sgpr x2>",
      "%grp_off: reg<amdgpu.sgpr x2>",
      "%grp_cnt: reg<amdgpu.sgpr x2>",
      "%sorted_sl: reg<amdgpu.sgpr x2>",
      "%sorted_tk: reg<amdgpu.sgpr x2>",
      "%num_grp: reg<amdgpu.sgpr x2>",
      "%scales: reg<amdgpu.sgpr x2>",
      "%sv: reg<amdgpu.sgpr x2>",
      "%w2_su: reg<amdgpu.sgpr x2>",
      "%h_bf16: reg<amdgpu.sgpr x2>",
      "%N2: reg<amdgpu.sgpr>",
      "%N: reg<amdgpu.sgpr>",
      "%limit_bits: reg<amdgpu.sgpr>",
  ]
  for i, arg in enumerate(args):
    e.emit(f"    {arg}{'' if i == len(args) - 1 else ','}")
  e.emit(") asm {")
  e.insn(
      f"%lds = storage {{byte_alignment = 16, byte_length = {lds_bytes}}} :"
      " low.storage<workgroup>"
  )
  e.insn(
      "%lds_base = storage_address %lds : low.storage<workgroup> ->"
      " reg<amdgpu.vgpr>"
  )
  qv0 = e.v_mov(0, f"{p}v0")
  ng_v = e.tmp(f"{p}ngv")
  ng_s = e.tmp(f"{p}ngs")
  g_ok = e.tmp(f"{p}gok")
  e.insn(f"{ng_v} = global_load_b32_saddr {qv0}, %num_grp")
  e.insn(f"{ng_s} = v_readfirstlane_b32 {ng_v}")
  e.insn(f"{g_ok} = s_cmp_lt_u32 %by, {ng_s}")
  e.insn(f"low.cond_br {g_ok}, ^{p}_run, ^{p}_exit : reg<amdgpu.scc>")

  e.label(f"^{p}_run")
  e.insn("%w_v = v_lshrrev_b32_src0_inline %tid, 5")
  e.insn("%w_s = v_readfirstlane_b32 %w_v")

  qs0 = e.s_mov(0, f"{p}s0")
  qs1 = e.s_mov(1, f"{p}s1")
  qs2 = e.s_mov(2, f"{p}s2")
  qs3 = e.s_mov(3, f"{p}s3")
  qs4 = e.s_mov(4, f"{p}s4")
  qs5 = e.s_mov(5, f"{p}s5")
  qs7 = e.s_mov(7, f"{p}s7")
  qs8 = e.s_mov(8, f"{p}s8")
  qs9 = e.s_mov(9, f"{p}s9")
  qs10 = e.s_mov(10, f"{p}s10")
  qs13 = e.s_mov(13, f"{p}s13")
  qs30 = e.s_mov(30, f"{p}s30")

  g_bo = e.tmp(f"{p}gbo")
  g_bov = e.tmp(f"{p}gbov")
  e.insn(f"{g_bo} = s_lshl_b32 %by, {qs2}")
  e.insn(f"{g_bov} = v_mov_b32_copy {g_bo}")
  eid_v = e.tmp(f"{p}eidv")
  off_v = e.tmp(f"{p}offv")
  cnt_v = e.tmp(f"{p}cntv")
  eid_s = e.tmp(f"{p}eids")
  off_s = e.tmp(f"{p}offs")
  cnt_s = e.tmp(f"{p}cnts")
  e.insn(f"{eid_v} = global_load_b32_saddr {g_bov}, %grp_e")
  e.insn(f"{off_v} = global_load_b32_saddr {g_bov}, %grp_off")
  e.insn(f"{cnt_v} = global_load_b32_saddr {g_bov}, %grp_cnt")
  e.insn(f"{eid_s} = v_readfirstlane_b32 {eid_v}")
  e.insn(f"{off_s} = v_readfirstlane_b32 {off_v}")
  e.insn(f"{cnt_s} = v_readfirstlane_b32 {cnt_v}")

  is_gt128 = e.tmp(f"{p}gt128")
  e.insn(f"{is_gt128} = s_cmp_gt_u32 {cnt_s}, {e.s_mov(128, f'{p}s128g')}")
  e.insn(f"low.cond_br {is_gt128}, ^{p}_go256, ^{p}_exit : reg<amdgpu.scc>")
  e.label(f"^{p}_go256")

  # 32 waves: wn_s = w_s >> 4 (0=W1, 1=W3), wm_t = (w_s >> 3) & 1 (0=X_lo, 1=X_hi), wm_m = w_s & 7 (0..7)
  wn_s = e.tmp(f"{p}wns")
  wt_sh = e.tmp(f"{p}wtsh")
  wm_t = e.tmp(f"{p}wmt_t")
  wm_m = e.tmp(f"{p}wmm")
  nb_half_s = e.tmp(f"{p}nbhs")
  wn_nb_s = e.tmp(f"{p}wnnbs")
  eff_bx_s = e.tmp(f"{p}ebxs")
  e.insn(f"{wn_s} = s_lshr_b32 %w_s, {qs4}")
  e.insn(f"{wt_sh} = s_lshr_b32 %w_s, {qs3}")
  e.insn(f"{wm_t} = s_and_b32 {wt_sh}, {qs1}")
  e.insn(f"{wm_m} = s_and_b32 %w_s, {qs7}")
  e.insn(f"{nb_half_s} = s_lshr_b32 %N2, {qs7}")
  e.insn(f"{wn_nb_s} = s_mul_i32 {wn_s}, {nb_half_s}")
  e.insn(f"{eff_bx_s} = s_add_u32 %bx, {wn_nb_s}")

  m_bo = e.tmp(f"{p}mbo")
  m_bov = e.tmp(f"{p}mbov")
  e.insn(f"{m_bo} = s_lshl_b32 {eid_s}, {qs4}")
  e.insn(f"{m_bov} = v_mov_b32_copy {m_bo}")
  wl_v = e.tmp(f"{p}wlv")
  wh_v = e.tmp(f"{p}whv")
  il_v = e.tmp(f"{p}ilv")
  wl_s = e.tmp(f"{p}wls")
  wh_s = e.tmp(f"{p}whs")
  il_s = e.tmp(f"{p}ils")
  k4_s = e.tmp(f"{p}k4s")
  e.insn(f"{wl_v} = global_load_b32_saddr {m_bov}, %meta")
  e.insn(f"{wh_v} = global_load_b32_saddr {m_bov}, %meta {{offset = 4}}")
  e.insn(f"{il_v} = global_load_b32_saddr {m_bov}, %meta {{offset = 8}}")
  e.insn(f"{wl_s} = v_readfirstlane_b32 {wl_v}")
  e.insn(f"{wh_s} = v_readfirstlane_b32 {wh_v}")
  e.insn(f"{il_s} = v_readfirstlane_b32 {il_v}")
  e.insn(f"{k4_s} = s_and_b32 {il_s}, {e.s_mov(0xFF, f'{p}sff')}")
  bo_lo = e.tmp(f"{p}bolo")
  bo_h0 = e.tmp(f"{p}boh0")
  bo_h1 = e.tmp(f"{p}boh1")
  bo_hi = e.tmp(f"{p}bohi")
  e.insn(f"{bo_lo} = s_lshl_b32 {wl_s}, {qs2}")
  e.insn(f"{bo_h0} = s_lshr_b32 {wl_s}, {qs30}")
  e.insn(f"{bo_h1} = s_lshl_b32 {wh_s}, {qs2}")
  e.insn(f"{bo_hi} = s_or_b32 {bo_h0}, {bo_h1}")
  qw_exp_ptr = e.ptr_add_s_u64("%qw_pool", bo_lo, bo_hi)

  # Cooperative X_i8 address: 1024 threads -> 256 tokens x 4 b128 (1 load/thread!)
  cm1_s = e.tmp(f"{p}cm1")
  cm1_v = e.tmp(f"{p}cm1v")
  off_sv = e.tmp(f"{p}offsv")
  e.insn(f"{cm1_s} = s_sub_u32 {cnt_s}, {qs1}")
  e.insn(f"{cm1_v} = v_mov_b32_copy {cm1_s}")
  e.insn(f"{off_sv} = v_mov_b32_copy {off_s}")
  t_loc = e.tmp(f"{p}tloc")
  k_vec = e.tmp(f"{p}kvec")
  k_b16 = e.tmp(f"{p}kb16")
  t_cl = e.tmp(f"{p}tcl")
  x_oi = e.tmp(f"{p}xoi")
  x_ob = e.tmp(f"{p}xob")
  e.insn(f"{t_loc} = v_lshrrev_b32_src0_inline %tid, 2")
  e.insn(f"{k_vec} = v_and_b32_src0_inline %tid, 3")
  e.insn(f"{k_b16} = v_lshlrev_b32_src0_inline {k_vec}, 4")
  e.insn(f"{t_cl} = v_min_u32 {t_loc}, {cm1_v}")
  e.insn(f"{x_oi} = v_add_u32 {off_sv}, {t_cl}")
  e.insn(f"{x_ob} = v_lshlrev_b32_src0_inline {x_oi}, 2")
  tk_v = e.tmp(f"{p}tkv")
  n_v = e.v_mov_copy("%N", f"{p}nv")
  xr = e.tmp(f"{p}xr")
  xcoop = e.tmp(f"{p}xc")
  e.insn(f"{tk_v} = global_load_b32_saddr {x_ob}, %sorted_tk")
  e.insn(f"{xr} = v_mul_lo_u32 {tk_v}, {n_v}")
  e.insn(f"{xcoop} = v_add_u32 {xr}, {k_b16}")

  # Precomputed LDS addresses (ALL HOISTED out of K-loop!)
  r_l = e.tmp(f"{p}rl")
  h_l = e.tmp(f"{p}hl")
  h_lm = e.tmp(f"{p}hlm")
  e.insn(f"{r_l} = v_and_b32_src0_inline %tid, 15")
  e.insn(f"{h_l} = v_lshrrev_b32_src0_inline %tid, 4")
  e.insn(f"{h_lm} = v_and_b32_src0_inline {h_l}, 1")

  # Weight write: wn*8192 + wm_m*1024 + wm_t*512 + h_lm*256 + r_l*16
  wn8k = e.tmp(f"{p}wn8k")
  wm1k = e.tmp(f"{p}wm1k")
  wt512 = e.tmp(f"{p}wt512")
  wr_s0 = e.tmp(f"{p}wrs0")
  wr_s = e.tmp(f"{p}wrs")
  wr_sv = e.tmp(f"{p}wrsv")
  rx16 = e.tmp(f"{p}rx16")
  hx256 = e.tmp(f"{p}hx256")
  wr_a = e.tmp(f"{p}wra")
  wr_b = e.tmp(f"{p}wrb")
  wrwl = e.tmp(f"{p}wrwl")
  e.insn(f"{wn8k} = s_lshl_b32 {wn_s}, {qs13}")
  e.insn(f"{wm1k} = s_lshl_b32 {wm_m}, {qs10}")
  e.insn(f"{wt512} = s_lshl_b32 {wm_t}, {qs9}")
  e.insn(f"{wr_s0} = s_add_u32 {wn8k}, {wm1k}")
  e.insn(f"{wr_s} = s_add_u32 {wr_s0}, {wt512}")
  e.insn(f"{wr_sv} = v_mov_b32_copy {wr_s}")
  e.insn(f"{rx16} = v_lshlrev_b32_src0_inline {r_l}, 4")
  e.insn(f"{hx256} = v_lshlrev_b32_src0_inline {h_lm}, 8")
  e.insn(f"{wr_a} = v_add_u32 %lds_base, {wr_sv}")
  e.insn(f"{wr_b} = v_add_u32 {wr_a}, {rx16}")
  e.insn(f"{wrwl} = v_add_u32 {wr_b}, {hx256}")

  # Weight read: wn*8192 + wm_m*1024 + r_l*16 (+ kt*256)
  rdw_sv = e.tmp(f"{p}rdwsv")
  rdw_a = e.tmp(f"{p}rdwa")
  rdw_l = e.tmp(f"{p}rdwl")
  e.insn(f"{rdw_sv} = v_mov_b32_copy {wr_s0}")
  e.insn(f"{rdw_a} = v_add_u32 %lds_base, {rdw_sv}")
  e.insn(f"{rdw_l} = v_add_u32 {rdw_a}, {rx16}")

  # X write: Vec-Major 4128 B! 16384 + k_vec*4128 + t_loc*16 (1.00x g8 WR, kills mul(80)!)
  c4128 = e.v_mov(4128, f"{p}c4128")
  c16k = e.v_mov(16384, f"{p}c16k")
  xw_h = e.tmp(f"{p}xwh")
  xw_r = e.tmp(f"{p}xwr")
  xw_0 = e.tmp(f"{p}xw0")
  xw_2 = e.tmp(f"{p}xw2")
  xwrl = e.tmp(f"{p}xwrl")
  e.insn(f"{xw_h} = v_mul_lo_u32 {k_vec}, {c4128}")
  e.insn(f"{xw_r} = v_lshlrev_b32_src0_inline {t_loc}, 4")
  e.insn(f"{xw_0} = v_add_u32 {xw_h}, {xw_r}")
  e.insn(f"{xw_2} = v_add_u32 %lds_base, {c16k}")
  e.insn(f"{xwrl} = v_add_u32 {xw_2}, {xw_0}")

  # X read: 16384 + wm_t*2048 + r_l*16 (+ kt*4128 + wt*256)
  s_2048 = e.s_mov(2048, f"{p}s2048")
  s_16384 = e.s_mov(16384, f"{p}s16384")
  xrd_s0 = e.tmp(f"{p}xrds0")
  xrd_s = e.tmp(f"{p}xrds")
  xrd_sv = e.tmp(f"{p}xrdsv")
  xrd_a = e.tmp(f"{p}xrda")
  xrd_l = e.tmp(f"{p}xrdl")
  e.insn(f"{xrd_s0} = s_mul_i32 {wm_t}, {s_2048}")
  e.insn(f"{xrd_s} = s_add_u32 {xrd_s0}, {s_16384}")
  e.insn(f"{xrd_sv} = v_mov_b32_copy {xrd_s}")
  e.insn(f"{xrd_a} = v_add_u32 %lds_base, {xrd_sv}")
  e.insn(f"{xrd_l} = v_add_u32 {xrd_a}, {rx16}")

  # Thread's ksub_v in {0,1,2,3} = (wm_t << 1) | h_lm
  wt2_s = e.tmp(f"{p}wt2s")
  wt2_v = e.tmp(f"{p}wt2v")
  ksub_v = e.tmp(f"{p}ksubv")
  e.insn(f"{wt2_s} = s_lshl_b32 {wm_t}, {qs1}")
  e.insn(f"{wt2_v} = v_mov_b32_copy {wt2_s}")
  e.insn(f"{ksub_v} = v_or_b32 {wt2_v}, {h_lm}")

  nt_s = e.tmp(f"{p}nt")
  wg_mt = e.tmp(f"{p}wgmt")
  w_mt = e.tmp(f"{p}wmt")
  e.insn(f"{nt_s} = s_lshr_b32 %N, {qs4}")
  e.insn(f"{wg_mt} = s_lshl_b32 {eff_bx_s}, {qs3}")
  e.insn(f"{w_mt} = s_add_u32 {wg_mt}, {wm_m}")

  def compute_boff(r_v, k4, tag):
    if k4 == 8:
      return e.v_mov(0, f"{tag}bof8")
    if k4 == 4:
      bs = e.tmp(f"{tag}bs4")
      bf = e.tmp(f"{tag}bof4")
      e.insn(f"{bs} = v_lshlrev_b32_src0_inline {r_v}, 4")
      e.insn(f"{bf} = v_and_b32_src0_inline {bs}, 31")
      return bf
    if k4 == 5:
      r2 = e.tmp(f"{tag}r2_5")
      r5 = e.tmp(f"{tag}r5_5")
      bs = e.tmp(f"{tag}bs5")
      c12 = e.v_mov(12, f"{tag}c12_5")
      bd = e.tmp(f"{tag}bd5")
      bf = e.tmp(f"{tag}bof5")
      e.insn(f"{r2} = v_lshlrev_b32_src0_inline {r_v}, 2")
      e.insn(f"{r5} = v_add_u32 {r2}, {r_v}")
      e.insn(f"{bs} = v_lshlrev_b32_src0_inline {r5}, 2")
      e.insn(f"{bd} = v_sub_nc_u32 {c12}, {bs}")
      e.insn(f"{bf} = v_and_b32_src0_inline {bd}, 31")
      return bf
    if k4 == 6:
      c1 = e.v_mov(1, f"{tag}c1_6")
      t = e.tmp(f"{tag}t6")
      tp1 = e.tmp(f"{tag}tp1_6")
      tm = e.tmp(f"{tag}tm6")
      bf = e.tmp(f"{tag}bof6")
      e.insn(f"{t} = v_and_b32_src0_inline {r_v}, 3")
      e.insn(f"{tp1} = v_add_u32 {t}, {c1}")
      e.insn(f"{tm} = v_and_b32_src0_inline {tp1}, 3")
      e.insn(f"{bf} = v_lshlrev_b32_src0_inline {tm}, 3")
      return bf
    if k4 == 7:
      r4 = e.tmp(f"{tag}r4_7")
      p4 = e.tmp(f"{tag}p4_7")
      c4 = e.v_mov(4, f"{tag}c4_7")
      bf = e.tmp(f"{tag}bof7")
      e.insn(f"{r4} = v_lshlrev_b32_src0_inline {r_v}, 2")
      e.insn(f"{p4} = v_add_u32 {r4}, {c4}")
      e.insn(f"{bf} = v_and_b32_src0_inline {p4}, 31")
      return bf
    if k4 == 10:
      c_s0 = e.v_mov(0x07060504, f"{tag}cs0_10")
      c_st = e.v_mov(0x01010101, f"{tag}cst_10")
      t = e.tmp(f"{tag}t10")
      tm = e.tmp(f"{tag}tm10")
      bf = e.tmp(f"{tag}bof10")
      e.insn(f"{t} = v_and_b32_src0_inline {r_v}, 3")
      e.insn(f"{tm} = v_mul_lo_u32 {t}, {c_st}")
      e.insn(f"{bf} = v_sub_nc_u32 {c_s0}, {tm}")
      return bf
    raise ValueError(k4)

  def emit_w32_loop(k4, qw_ptr_k, lkg):
    lp = f"{p}_{k4}"
    n_load = 1 if k4 == 8 else 2
    zv_p = e.v_mov(0, f"{lp}zvp")
    z8 = e.tmp(f"{lp}z8")
    e.insn(
        f"{z8} = concat({zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p}, {zv_p},"
        f" {zv_p}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>,"
        " reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>,"
        " reg<amdgpu.vgpr>, reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>"
    )
    boff0 = None if k4 == 10 else compute_boff(r_l, k4, f"{lp}bf_")

    def issue_rw(kg_s, tag):
      W_l = 2 * k4
      mask_l = 7 if (W_l & 3) == 0 else 15
      lo_s = e.tmp(f"{lp}klo_{tag}")
      lo_v = e.tmp(f"{lp}klv_{tag}")
      ks_f = e.tmp(f"{lp}ksf_{tag}")
      e.insn(f"{lo_s} = s_and_b32 {kg_s}, {e.s_mov(mask_l, f'{lp}km_{tag}')}")
      e.insn(f"{lo_v} = v_mov_b32_copy {lo_s}")
      e.insn(f"{ks_f} = v_or_b32 {ksub_v}, {lo_v}")
      rw = e.load_soa_row_states_k4_words(
          qw_ptr_k, ks_f, r_l, k4, f"{lp}sr_{tag}_", nt=True, kg_s=kg_s
      )
      return rw[0] if isinstance(rw, tuple) else rw

    def emit_body(tag, rw_in, xv_in, accs_in, pf_next):
      e.insn("low.schedule.phase")
      e.insn(f"ds_write_b128 {xwrl}, {xv_in}")
      zv = e.v_mov(0, f"{lp}zv_{tag}")
      ga = e.v_mov(GEN_A, f"{lp}ga_{tag}")
      gb = e.v_mov(GEN_B, f"{lp}gb_{tag}")
      bu8 = e.v_mov(IU8_SAD_BIAS, f"{lp}bu8_{tag}")
      s6420 = e.v_mov(IU8_SEL_6420, f"{lp}s6420_{tag}")
      m16 = e.v_mov(0xFFFF, f"{lp}m16_{tag}")
      c32 = e.v_mov(32, f"{lp}c32_{tag}")
      boff_cur = compute_boff(r_l, k4, f"{lp}bfc_{tag}_") if boff0 is None else boff0
      sts = e.finish_row_states_k4(rw_in, boff_cur, k4, m16, zv, c32)
      if k4 == 10: e.insn("low.schedule.phase")
      u0 = e.emit_rdna24_decode_u8x16(sts, ga, gb, zv, bu8, s6420)
      q0 = e.tmp(f"{lp}q0_{tag}")
      e.insn(
          f"{q0} = concat({u0[0]}, {u0[1]}, {u0[2]}, {u0[3]}) :"
          " (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>,"
          " reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x4>"
      )
      e.insn(f"ds_write_b128 {wrwl}, {q0}")
      e.insn("s_barrier")

      rw_n = xv_n = xa_n = None
      accs = list(accs_in)

      def _ld_bf(kt_i):
        br = e.tmp(f"{lp}bf_{tag}_{kt_i}")
        wof_s = f" {{offset = {kt_i * 256}}}" if kt_i else ""
        e.insn(f"{br} = ds_read_b128 {rdw_l}{wof_s}")
        return br

      def _ld_af(kt_i, wt_i):
        ar = e.tmp(f"{lp}af_{tag}_{kt_i}_{wt_i}")
        xof = kt_i * 4128 + wt_i * 256
        xof_s = f" {{offset = {xof}}}" if xof else ""
        e.insn(f"{ar} = ds_read_b128 {xrd_l}{xof_s}")
        return ar

      # Wave 5 Opt A: TOP-HOIST rw_n + xv_n + 4x W-reuse (482->362 ds_ld) + uniform cnt>thr guards!
      if pf_next:
        e.insn("low.schedule.phase")
        kgn = e.tmp(f"{lp}kgn_{tag}")
        e.insn(f"{kgn} = s_add_u32 %{lp}kg, {qs4}")
        rw_n = issue_rw(kgn, f"pf_{tag}")
        xa_n = e.tmp(f"{lp}xan_{tag}")
        e.insn(f"{xa_n} = v_add_u32 %{lp}xa, {e.v_mov(64, f'{lp}c64_{tag}')}")
        xv_n = e.tmp(f"{lp}xvn_{tag}")
        e.insn(f"{xv_n} = global_load_b128_saddr {xa_n}, %x_i8")
      is_lo_w = e.tmp(f"{lp}ilow_{tag}")
      e.insn(f"{is_lo_w} = s_cmp_eq_i32 {wm_t}, {qs0}")
      s_160 = e.s_mov(160, f"{lp}st160_{tag}")
      s_192 = e.s_mov(192, f"{lp}st192_{tag}")
      s_224 = e.s_mov(224, f"{lp}st224_{tag}")
      for kt_i in range(4):
        e.insn("low.schedule.phase")
        bf_cur = _ld_bf(kt_i)
        af0 = _ld_af(kt_i, 0)
        af1 = _ld_af(kt_i, 1)
        ao0 = e.tmp(f"{lp}ao_{tag}_{kt_i}_0")
        e.insn(f"{ao0} = v_wmma_i32_16x16x16_iu8 {af0}, {bf_cur}, {accs[0]} {{neg_lo = 1, neg_hi = 1}}")
        accs[0] = ao0
        ao1 = e.tmp(f"{lp}ao_{tag}_{kt_i}_1")
        e.insn(f"{ao1} = v_wmma_i32_16x16x16_iu8 {af1}, {bf_cur}, {accs[1]} {{neg_lo = 1, neg_hi = 1}}")
        accs[1] = ao1
        for idx_c, (thr_s, wts) in enumerate(((s_160, [2, 3]), (s_192, [4, 5]), (s_224, [6, 7]))):
          gt_t = e.tmp(f"{lp}gt_{tag}_{kt_i}_{idx_c}")
          e.insn(f"low.cond_br {is_lo_w}, ^{lp}_k{kt_i}g{idx_c}_{tag}, ^{lp}_k{kt_i}t{idx_c}_{tag} : reg<amdgpu.scc>")
          e.label(f"^{lp}_k{kt_i}t{idx_c}_{tag}")
          e.insn(f"{gt_t} = s_cmp_gt_u32 {cnt_s}, {thr_s}")
          e.insn(f"low.cond_br {gt_t}, ^{lp}_k{kt_i}g{idx_c}_{tag}, ^{lp}_k{kt_i}s{idx_c}_{tag} : reg<amdgpu.scc>")
          e.label(f"^{lp}_k{kt_i}g{idx_c}_{tag}")
          ac_g0 = _ld_af(kt_i, wts[0])
          ac_g1 = _ld_af(kt_i, wts[1])
          ao_g0 = e.tmp(f"{lp}aog_{tag}_{kt_i}_{wts[0]}")
          ao_g1 = e.tmp(f"{lp}aog_{tag}_{kt_i}_{wts[1]}")
          e.insn(f"{ao_g0} = v_wmma_i32_16x16x16_iu8 {ac_g0}, {bf_cur}, {accs[wts[0]]} {{neg_lo = 1, neg_hi = 1}}")
          e.insn(f"{ao_g1} = v_wmma_i32_16x16x16_iu8 {ac_g1}, {bf_cur}, {accs[wts[1]]} {{neg_lo = 1, neg_hi = 1}}")
          e.insn(f"low.br ^{lp}_k{kt_i}e{idx_c}_{tag}({ao_g0}: reg<amdgpu.vgpr x8>, {ao_g1}: reg<amdgpu.vgpr x8>)")
          e.label(f"^{lp}_k{kt_i}s{idx_c}_{tag}")
          e.insn(f"low.br ^{lp}_k{kt_i}e{idx_c}_{tag}({accs[wts[0]]}: reg<amdgpu.vgpr x8>, {accs[wts[1]]}: reg<amdgpu.vgpr x8>)")
          e.label(f"^{lp}_k{kt_i}e{idx_c}_{tag}(%{lp}ke{kt_i}w{wts[0]}_{tag}: reg<amdgpu.vgpr x8>, %{lp}ke{kt_i}w{wts[1]}_{tag}: reg<amdgpu.vgpr x8>)")
          accs[wts[0]] = f"%{lp}ke{kt_i}w{wts[0]}_{tag}"
          accs[wts[1]] = f"%{lp}ke{kt_i}w{wts[1]}_{tag}"
      e.insn("low.schedule.phase")
      e.insn("s_barrier")
      return accs, xa_n, rw_n, xv_n

    rw_i = issue_rw(qs0, "init")
    xv_i = e.tmp(f"{lp}xvi")
    e.insn(f"{xv_i} = global_load_b128_saddr {xcoop}, %x_i8")
    p_in = (
        [f"{qs0}: reg<amdgpu.sgpr>", f"{xcoop}: reg<amdgpu.vgpr>"]
        + [f"{z8}: reg<amdgpu.vgpr x8>"] * 8
        + [f"{r}: reg<amdgpu.vgpr>" for r in rw_i]
        + [f"{xv_i}: reg<amdgpu.vgpr x4>"]
    )
    e.insn(f"low.br ^{lp}_l({', '.join(p_in)})")

    p_ar = (
        [f"%{lp}kg: reg<amdgpu.sgpr>", f"%{lp}xa: reg<amdgpu.vgpr>"]
        + [f"%{lp}a{i}: reg<amdgpu.vgpr x8>" for i in range(8)]
        + [f"%{lp}r{i}: reg<amdgpu.vgpr>" for i in range(n_load)]
        + [f"%{lp}xv: reg<amdgpu.vgpr x4>"]
    )
    e.label(f"^{lp}_l({', '.join(p_ar)})")
    is_last = e.tmp(f"{lp}ilast")
    e.insn(f"{is_last} = s_cmp_eq_i32 %{lp}kg, {lkg}")
    e.insn(f"low.cond_br {is_last}, ^{lp}_t, ^{lp}_m : reg<amdgpu.scc>")
    rw_a = [f"%{lp}r{i}" for i in range(n_load)]

    e.label(f"^{lp}_m")
    acM, xaM, rwM, xvM = emit_body(
        "m", rw_a, f"%{lp}xv", [f"%{lp}a{i}" for i in range(8)], True
    )
    kgM = e.tmp(f"{lp}kgM")
    e.insn(f"{kgM} = s_add_u32 %{lp}kg, {qs4}")
    pnM = (
        [f"{kgM}: reg<amdgpu.sgpr>", f"{xaM}: reg<amdgpu.vgpr>"]
        + [f"{acM[i]}: reg<amdgpu.vgpr x8>" for i in range(8)]
        + [f"{r}: reg<amdgpu.vgpr>" for r in rwM]
        + [f"{xvM}: reg<amdgpu.vgpr x4>"]
    )
    e.insn(f"low.br ^{lp}_l({', '.join(pnM)})")

    e.label(f"^{lp}_t")
    acT, _, _, _ = emit_body(
        "t", rw_a, f"%{lp}xv", [f"%{lp}a{i}" for i in range(8)], False
    )
    ep_in = [f"{acT[i]}: reg<amdgpu.vgpr x8>" for i in range(8)]
    e.insn(f"low.br ^{p}_ep({', '.join(ep_in)})")

  for k4 in HOT_MOE_K4:
    is_k = e.tmp(f"{p}isk{k4}")
    e.insn(f"{is_k} = s_cmp_eq_i32 {k4_s}, {e.s_mov(k4, f'{p}sk{k4}')}")
    e.insn(f"low.cond_br {is_k}, ^{p}_k{k4}, ^{p}_nx{k4} : reg<amdgpu.scc>")
    e.label(f"^{p}_k{k4}")
    W = 2 * k4
    qp_k = e.soa_mg_base(e, qw_exp_ptr, w_mt, nt_s, W, f"{p}smg{k4}")
    lkg = e.tmp(f"{p}lkg{k4}")
    e.insn(f"{lkg} = s_sub_u32 {nt_s}, {qs4}")
    emit_w32_loop(k4, qp_k, lkg)
    e.label(f"^{p}_nx{k4}")
  e.insn(f"low.br ^{p}_exit")

  # Epilogue: 8 iterations (ALL 32 waves active!)
  ep_args = ", ".join(f"%{p}_ea{i}: reg<amdgpu.vgpr x8>" for i in range(8))
  e.label(f"^{p}_ep({ep_args})")
  e.insn(
      f"low.br ^{p}_epl({qs0}: reg<amdgpu.sgpr>,"
      f" {', '.join(f'%{p}_ea{i}: reg<amdgpu.vgpr x8>' for i in range(8))})"
  )

  e.label(
      f"^{p}_epl(%{p}_eci: reg<amdgpu.sgpr>,"
      f" {', '.join(f'%{p}_ec{i}: reg<amdgpu.vgpr x8>' for i in range(8))})"
  )
  eok = e.tmp(f"{p}eok")
  e.insn(f"{eok} = s_cmp_lt_u32 %{p}_eci, {e.s_mov(8, f'{p}s8e')}")
  e.insn(f"low.cond_br {eok}, ^{p}_epb, ^{p}_exit : reg<amdgpu.scc>")
  e.label(f"^{p}_epb")

  e.insn("low.schedule.phase")
  qv0_a = e.v_mov(0, f"{p}v0a")
  ln_a = e.tmp(f"{p}lna")
  r_a = e.tmp(f"{p}ra")
  hf_a = e.tmp(f"{p}hfa")
  e.insn(f"{ln_a} = v_and_b32_src0_inline %tid, 31")
  e.insn(f"{r_a} = v_and_b32_src0_inline {ln_a}, 15")
  e.insn(f"{hf_a} = v_lshrrev_b32_src0_inline {ln_a}, 4")

  sc_rb = e.tmp(f"{p}scrb")
  sc_eo = e.tmp(f"{p}sceo")
  bx256 = e.tmp(f"{p}bx256")
  wm32 = e.tmp(f"{p}wm32")
  sc_b0 = e.tmp(f"{p}scb0")
  sc_b1 = e.tmp(f"{p}scb1")
  sc_bv = e.tmp(f"{p}scbv")
  r_sh1 = e.tmp(f"{p}rsh1")
  r_b4 = e.tmp(f"{p}rb4")
  sc_ad = e.tmp(f"{p}scad")
  e.insn(f"{sc_rb} = s_lshl_b32 %N2, {qs2}")
  e.insn(f"{sc_eo} = s_mul_i32 {eid_s}, {sc_rb}")
  e.insn(f"{bx256} = s_lshl_b32 {eff_bx_s}, {qs8}")
  e.insn(f"{wm32} = s_lshl_b32 {wm_m}, {qs5}")
  e.insn(f"{sc_b0} = s_add_u32 {sc_eo}, {bx256}")
  e.insn(f"{sc_b1} = s_add_u32 {sc_b0}, {wm32}")
  e.insn(f"{sc_bv} = v_mov_b32_copy {sc_b1}")
  e.insn(f"{r_sh1} = v_lshrrev_b32_src0_inline {r_a}, 1")
  e.insn(f"{r_b4} = v_lshlrev_b32_src0_inline {r_sh1}, 2")
  e.insn(f"{sc_ad} = v_add_u32 {sc_bv}, {r_b4}")
  sc_u = e.tmp(f"{p}scu")
  sc_lo = e.tmp(f"{p}sclo")
  sc_hi = e.tmp(f"{p}schi")
  r_odd = e.tmp(f"{p}rodd")
  is_odd = e.tmp(f"{p}iodd")
  sc_m = e.tmp(f"{p}scm")
  e.insn(f"{sc_u} = global_load_b32_saddr {sc_ad}, %scales")
  e.insn(f"{sc_lo} = v_cvt_f32_f16 {sc_u}")
  e.insn(f"{sc_hi} = v_cvt_f32_f16_input_high {sc_u}")
  e.insn(f"{r_odd} = v_and_b32_src0_inline {r_a}, 1")
  e.insn(f"{is_odd} = v_cmp_ne_i32 {r_odd}, {qv0_a}")
  e.insn(f"{sc_m} = v_cndmask_b32 {sc_lo}, {sc_hi}, {is_odd}")

  s_516 = e.s_mov(516, f"{p}s516")
  s_8256 = e.s_mov(8256, f"{p}s8256")
  s_16512 = e.s_mov(16512, f"{p}s16512")
  c_516 = e.v_mov(516, f"{p}c516")
  w16s = e.tmp(f"{p}ew16s")
  w16v = e.tmp(f"{p}ew16v")
  mh = e.tmp(f"{p}emh")
  mhb = e.tmp(f"{p}emhb")
  h516 = e.tmp(f"{p}eh516")
  wn8k_e = e.tmp(f"{p}ewn8k")
  wt16k_e = e.tmp(f"{p}ewt16k")
  lb_e = e.tmp(f"{p}elbs")
  lb_ev = e.tmp(f"{p}elbv")
  lwr0 = e.tmp(f"{p}elwr0")
  lwr1 = e.tmp(f"{p}elwr1")
  lwr = e.tmp(f"{p}elwr")
  e.insn(f"{w16s} = s_lshl_b32 {wm_m}, {qs4}")
  e.insn(f"{w16v} = v_mov_b32_copy {w16s}")
  e.insn(f"{mh} = v_add_u32 {w16v}, {r_a}")
  e.insn(f"{mhb} = v_lshlrev_b32_src0_inline {mh}, 2")
  e.insn(f"{h516} = v_mul_lo_u32 {hf_a}, {c_516}")
  e.insn(f"{wn8k_e} = s_mul_i32 {wn_s}, {s_8256}")
  e.insn(f"{wt16k_e} = s_mul_i32 {wm_t}, {s_16512}")
  e.insn(f"{lb_e} = s_add_u32 {wn8k_e}, {wt16k_e}")
  e.insn(f"{lb_ev} = v_mov_b32_copy {lb_e}")
  e.insn(f"{lwr0} = v_add_u32 %lds_base, {lb_ev}")
  e.insn(f"{lwr1} = v_add_u32 {lwr0}, {h516}")
  e.insn(f"{lwr} = v_add_u32 {lwr1}, {mhb}")

  cm1_va = e.tmp(f"{p}cm1va")
  off_sva = e.tmp(f"{p}offsva")
  wt128_s = e.tmp(f"{p}wt128s")
  tb0_s = e.tmp(f"{p}tb0s")
  tbase_s = e.tmp(f"{p}tbs")
  tbase_v = e.tmp(f"{p}tbv")
  e.insn(f"{cm1_va} = v_mov_b32_copy {cm1_s}")
  e.insn(f"{off_sva} = v_mov_b32_copy {off_s}")
  e.insn(f"{wt128_s} = s_lshl_b32 {wm_t}, {qs7}")
  e.insn(f"{tb0_s} = s_lshl_b32 %{p}_eci, {qs4}")
  e.insn(f"{tbase_s} = s_add_u32 {tb0_s}, {wt128_s}")
  e.insn(f"{tbase_v} = v_mov_b32_copy {tbase_s}")
  for j in range(8):
    tl = e.tmp(f"{p}etl_{j}")
    tcv = e.tmp(f"{p}etcv_{j}")
    tcc = e.tmp(f"{p}etcc_{j}")
    oi = e.tmp(f"{p}eoi_{j}")
    ob = e.tmp(f"{p}eob_{j}")
    etk = e.tmp(f"{p}etk_{j}")
    mb = e.tmp(f"{p}emb_{j}")
    asc = e.tmp(f"{p}easc_{j}")
    abi = e.tmp(f"{p}eabi_{j}")
    ev = e.tmp(f"{p}eev_{j}")
    fv = e.tmp(f"{p}efv_{j}")
    dv = e.tmp(f"{p}edv_{j}")
    s1v = e.tmp(f"{p}es1v_{j}")
    ov = e.tmp(f"{p}eov_{j}")
    e.insn(f"{tl} = v_add_u32 {hf_a}, {e.v_mov(2 * j, f'{p}e2j_{j}')}")
    e.insn(f"{tcv} = v_add_u32 {tbase_v}, {tl}")
    e.insn(f"{tcc} = v_min_u32 {tcv}, {cm1_va}")
    e.insn(f"{oi} = v_add_u32 {off_sva}, {tcc}")
    e.insn(f"{ob} = v_lshlrev_b32_src0_inline {oi}, 2")
    e.insn(f"{etk} = global_load_b32_saddr {ob}, %sorted_tk")
    e.insn(f"{mb} = v_lshlrev_b32_src0_inline {etk}, 2")
    e.insn(f"{asc} = global_load_b32_saddr {mb}, %ascale")
    e.insn(f"{abi} = global_load_b32_saddr {mb}, %abias")
    e.insn(f"{ev} = slice %{p}_ec0[{j}] : reg<amdgpu.vgpr x8> -> reg<amdgpu.vgpr>")
    e.insn(f"{fv} = v_cvt_f32_i32 {ev}")
    e.insn(f"{dv} = v_add_f32 {fv}, {abi}")
    e.insn(f"{s1v} = v_mul_f32 {dv}, {asc}")
    e.insn(f"{ov} = v_mul_f32 {s1v}, {sc_m}")
    of = f" {{offset = {j * 1032}}}" if j else ""
    e.insn(f"ds_write_b32 {lwr}, {ov}{of}")
  e.insn("s_barrier")

  e.insn("low.schedule.phase")
  wt_e = e.tmp(f"{p}ewte")
  tok_sub = e.tmp(f"{p}etsub")
  wt_e128 = e.tmp(f"{p}ewte128")
  tbe_s = e.tmp(f"{p}etbes")
  cg = e.tmp(f"{p}cg")
  cok = e.tmp(f"{p}cok")
  e.insn(f"{wt_e} = s_lshr_b32 %w_s, {qs4}")
  e.insn(f"{tok_sub} = s_and_b32 %w_s, {e.s_mov(15, f'{p}s15e')}")
  e.insn(f"{wt_e128} = s_lshl_b32 {wt_e}, {qs7}")
  e.insn(f"{tbe_s} = s_add_u32 {tb0_s}, {wt_e128}")
  e.insn(f"{cg} = s_add_u32 {tbe_s}, {tok_sub}")
  e.insn(f"{cok} = s_cmp_lt_u32 {cg}, {cnt_s}")
  e.insn(f"low.cond_br {cok}, ^{p}_edo, ^{p}_enx : reg<amdgpu.scc>")
  e.label(f"^{p}_edo")

  ln_b = e.tmp(f"{p}lnb")
  e.insn(f"{ln_b} = v_and_b32_src0_inline %tid, 31")
  wte_b = e.tmp(f"{p}ewteb")
  wtrd_0 = e.tmp(f"{p}ewtrd0")
  wtrd_s = e.tmp(f"{p}ewtrds")
  wtrd_v = e.tmp(f"{p}ewtrdv")
  lx16_ep = e.tmp(f"{p}elx16")
  lrd0 = e.tmp(f"{p}elrd0")
  lrd = e.tmp(f"{p}elrd")
  e.insn(f"{wte_b} = s_mul_i32 {wt_e}, {s_16512}")
  e.insn(f"{wtrd_0} = s_mul_i32 {tok_sub}, {s_516}")
  e.insn(f"{wtrd_s} = s_add_u32 {wte_b}, {wtrd_0}")
  e.insn(f"{wtrd_v} = v_mov_b32_copy {wtrd_s}")
  e.insn(f"{lx16_ep} = v_lshlrev_b32_src0_inline {ln_b}, 4")
  e.insn(f"{lrd0} = v_add_u32 %lds_base, {wtrd_v}")
  e.insn(f"{lrd} = v_add_u32 {lrd0}, {lx16_ep}")

  def load_sv_masks_local(sv_base_s, tag):
    sbv = e.tmp(f"{p}sbv{tag}")
    lw_sv = e.tmp(f"{p}lwsv{tag}")
    lwx4 = e.tmp(f"{p}lwx4{tag}")
    sad = e.tmp(f"{p}sad{tag}")
    su32 = e.tmp(f"{p}su32{tag}")
    lnsv = e.tmp(f"{p}lnsv{tag}")
    svsh = e.tmp(f"{p}svsh{tag}")
    sv4 = e.tmp(f"{p}sv4{tag}")
    e.insn(f"{sbv} = v_mov_b32_copy {sv_base_s}")
    e.insn(f"{lw_sv} = v_lshrrev_b32_src0_inline {ln_b}, 3")
    e.insn(f"{lwx4} = v_lshlrev_b32_src0_inline {lw_sv}, 2")
    e.insn(f"{sad} = v_add_u32 {sbv}, {lwx4}")
    e.insn(f"{su32} = global_load_b32_saddr {sad}, %sv")
    e.insn(f"{lnsv} = v_and_b32_src0_inline {ln_b}, 7")
    e.insn(f"{svsh} = v_lshlrev_b32_src0_inline {lnsv}, 2")
    e.insn(f"{sv4} = v_lshrrev_b32 {svsh}, {su32}")
    ms = []
    for j in range(4):
      ssrc = sv4 if j == 0 else e.tmp(f"{p}svs{tag}_{j}")
      if j > 0:
        e.insn(f"{ssrc} = v_lshrrev_b32_src0_inline {sv4}, {j}")
      sb = e.tmp(f"{p}svb{tag}_{j}")
      sm = e.tmp(f"{p}svm{tag}_{j}")
      e.insn(f"{sb} = v_and_b32_src0_inline {ssrc}, 1")
      e.insn(f"{sm} = v_lshlrev_b32_src0_inline {sb}, 31")
      ms.append(sm)
    return ms

  sv_rb = e.tmp(f"{p}svrb")
  sv_eo = e.tmp(f"{p}sveo")
  bx16 = e.tmp(f"{p}bx16")
  bx3_s = e.tmp(f"{p}bx3s")
  bx3_16 = e.tmp(f"{p}bx3_16")
  sv1_b0 = e.tmp(f"{p}sv1b0")
  sv3_b0 = e.tmp(f"{p}sv3b0")
  e.insn(f"{sv_rb} = s_lshr_b32 %N2, {qs2}")
  e.insn(f"{sv_eo} = s_mul_i32 {eid_s}, {sv_rb}")
  e.insn(f"{bx16} = s_lshl_b32 %bx, {qs4}")
  e.insn(f"{bx3_s} = s_add_u32 %bx, {nb_half_s}")
  e.insn(f"{bx3_16} = s_lshl_b32 {bx3_s}, {qs4}")
  e.insn(f"{sv1_b0} = s_add_u32 {sv_eo}, {bx16}")
  e.insn(f"{sv3_b0} = s_add_u32 {sv_eo}, {bx3_16}")

  yr1_v = e.tmp(f"{p}yr1_v")
  e.insn(f"{yr1_v} = ds_read_b128 {lrd}")
  yr1 = [e.tmp(f"{p}yr1_{j}") for j in range(4)]
  for j in range(4):
    e.insn(f"{yr1[j]} = slice {yr1_v}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
  hf1 = e.fwht128_wave4(yr1, ln_b)
  sm1 = load_sv_masks_local(sv1_b0, "1")
  c_inv = e.v_mov(g.U32_CBSCALE_INV_SQRT128, f"{p}cinv")
  g_vals = []
  for j in range(4):
    sc1 = e.tmp(f"{p}sc1_{j}")
    sv1 = e.tmp(f"{p}gsv1_{j}")
    e.insn(f"{sc1} = v_mul_f32 {hf1[j]}, {c_inv}")
    e.insn(f"{sv1} = v_xor_b32 {sc1}, {sm1[j]}")
    g_vals.append(sv1)

  e.insn("low.schedule.phase")
  yr3_v = e.tmp(f"{p}yr3_v")
  e.insn(f"{yr3_v} = ds_read_b128 {lrd} {{offset = 8256}}")
  yr3 = [e.tmp(f"{p}yr3_{j}") for j in range(4)]
  for j in range(4):
    e.insn(f"{yr3[j]} = slice {yr3_v}[{j}] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>")
  hf3 = e.fwht128_wave4(yr3, ln_b)
  sm3 = load_sv_masks_local(sv3_b0, "3")
  e.insn("low.schedule.phase")
  c_lim = e.v_mov_copy("%limit_bits", f"{p}clim")
  c_nlim = e.tmp(f"{p}cnlim")
  e.insn(f"{c_nlim} = v_xor_b32 {c_lim}, {e.v_mov(0x80000000, f'{p}csgn')}")
  c_1f = e.v_mov(g.f32_u32(1.0), f"{p}c1f")
  c_nlog2e = e.v_mov(g.U32_NEG_LOG2E, f"{p}nl2e")
  mid_vals = []
  for j in range(4):
    sc3 = e.tmp(f"{p}sc3_{j}")
    u_val = e.tmp(f"{p}uval_{j}")
    g_cl = e.tmp(f"{p}gcl_{j}")
    u_cl0 = e.tmp(f"{p}ucl0_{j}")
    u_cl = e.tmp(f"{p}ucl_{j}")
    ex_a = e.tmp(f"{p}exa_{j}")
    ex_b = e.tmp(f"{p}exb_{j}")
    ex_v = e.tmp(f"{p}exv_{j}")
    den = e.tmp(f"{p}den_{j}")
    rcp = e.tmp(f"{p}rcp_{j}")
    gl = e.tmp(f"{p}gl_{j}")
    up1 = e.tmp(f"{p}up1_{j}")
    mv = e.tmp(f"{p}mv_{j}")
    e.insn(f"{sc3} = v_mul_f32 {hf3[j]}, {c_inv}")
    e.insn(f"{u_val} = v_xor_b32 {sc3}, {sm3[j]}")
    e.insn(f"{g_cl} = v_min_f32 {g_vals[j]}, {c_lim}")
    e.insn(f"{u_cl0} = v_max_f32 {u_val}, {c_nlim}")
    e.insn(f"{u_cl} = v_min_f32 {u_cl0}, {c_lim}")
    e.insn(f"{ex_b} = v_mul_f32 {g_cl}, {c_nlog2e}")
    e.insn(f"{ex_v} = v_exp_f32 {ex_b}")
    e.insn(f"{den} = v_add_f32 {c_1f}, {ex_v}")
    e.insn(f"{rcp} = v_rcp_f32 {den}")
    e.insn(f"{gl} = v_mul_f32 {g_cl}, {rcp}")
    e.insn(f"{mv} = v_mul_f32 {gl}, {u_cl}")
    mid_vals.append(mv)

  e.insn("low.schedule.phase")
  su_bv = e.tmp(f"{p}subv")
  su_lw = e.tmp(f"{p}sulw")
  su_lwx4 = e.tmp(f"{p}sulwx4")
  su_ad = e.tmp(f"{p}suad")
  su_u32 = e.tmp(f"{p}suu32")
  su_ln = e.tmp(f"{p}suln")
  su_sh = e.tmp(f"{p}sush")
  su_4 = e.tmp(f"{p}su4")
  su_rb = e.tmp(f"{p}surb"); su_eo = e.tmp(f"{p}sueo"); su_b0 = e.tmp(f"{p}sub0")
  e.insn(f"{su_rb} = s_lshr_b32 %N2, {qs3}")
  e.insn(f"{su_eo} = s_mul_i32 {eid_s}, {su_rb}")
  e.insn(f"{su_b0} = s_add_u32 {su_eo}, {bx16}")
  e.insn(f"{su_bv} = v_mov_b32_copy {su_b0}")
  e.insn(f"{su_lw} = v_lshrrev_b32_src0_inline {ln_b}, 3")
  e.insn(f"{su_lwx4} = v_lshlrev_b32_src0_inline {su_lw}, 2")
  e.insn(f"{su_ad} = v_add_u32 {su_bv}, {su_lwx4}")
  e.insn(f"{su_u32} = global_load_b32_saddr {su_ad}, %w2_su")
  e.insn(f"{su_ln} = v_and_b32_src0_inline {ln_b}, 7")
  e.insn(f"{su_sh} = v_lshlrev_b32_src0_inline {su_ln}, 2")
  e.insn(f"{su_4} = v_lshrrev_b32 {su_sh}, {su_u32}")
  xm = []
  for j in range(4):
    ssrc = su_4 if j == 0 else e.tmp(f"{p}sus_{j}")
    if j > 0:
      e.insn(f"{ssrc} = v_lshrrev_b32_src0_inline {su_4}, {j}")
    sb = e.tmp(f"{p}sub_{j}")
    sm = e.tmp(f"{p}sum_{j}")
    xv = e.tmp(f"{p}xsv_{j}")
    e.insn(f"{sb} = v_and_b32_src0_inline {ssrc}, 1")
    e.insn(f"{sm} = v_lshlrev_b32_src0_inline {sb}, 31")
    e.insn(f"{xv} = v_xor_b32 {mid_vals[j]}, {sm}")
    xm.append(xv)
  hf_f = e.fwht128_wave4(xm, ln_b)
  hf = []
  for j in range(4):
    fv = e.tmp(f"{p}hff_{j}")
    fv = hf_f[j]
    hf.append(fv)

  out_rb = e.tmp(f"{p}eorb")
  blk_b = e.tmp(f"{p}eblb")
  e.insn(f"{out_rb} = s_lshl_b32 %N2, {qs1}")
  e.insn(f"{blk_b} = s_lshl_b32 %bx, {qs8}")
  sl_oi = e.tmp(f"{p}sloi")
  sl_ob = e.tmp(f"{p}slob")
  sl_ov = e.tmp(f"{p}slov")
  dst_sl = e.tmp(f"{p}dstsl")
  dst_s = e.tmp(f"{p}dsts")
  e.insn(f"{sl_oi} = s_add_u32 {off_s}, {cg}")
  e.insn(f"{sl_ob} = s_lshl_b32 {sl_oi}, {qs2}")
  e.insn(f"{sl_ov} = v_mov_b32_copy {sl_ob}")
  e.insn(f"{dst_sl} = global_load_b32_saddr {sl_ov}, %sorted_sl")
  e.insn(f"{dst_s} = v_readfirstlane_b32 {dst_sl}")
  o_row = e.tmp(f"{p}eor")
  o_bs = e.tmp(f"{p}eobs")
  o_bv = e.tmp(f"{p}eobv")
  lx8_ep = e.tmp(f"{p}elx8")
  o_ad = e.tmp(f"{p}eoad")
  e.insn(f"{o_row} = s_mul_i32 {dst_s}, {out_rb}")
  e.insn(f"{o_bs} = s_add_u32 {o_row}, {blk_b}")
  e.insn(f"{o_bv} = v_mov_b32_copy {o_bs}")
  e.insn(f"{lx8_ep} = v_lshlrev_b32_src0_inline {ln_b}, 3")
  e.insn(f"{o_ad} = v_add_u32 {o_bv}, {lx8_ep}")

  c_7fff_ep = e.v_mov(U32_7FFF, f"{p}c7fff")
  c_bsel_ep = e.v_mov(SEL_BF16_PK, f"{p}cbsel")
  pks_b = []
  for pi in range(2):
    a = hf[2 * pi]
    b = hf[2 * pi + 1]
    al = e.tmp(f"{p}eal_{pi}")
    ab = e.tmp(f"{p}eab_{pi}")
    a0 = e.tmp(f"{p}ea0_{pi}")
    ar = e.tmp(f"{p}ear_{pi}")
    bl = e.tmp(f"{p}ebl_{pi}")
    bb = e.tmp(f"{p}ebb_{pi}")
    b0 = e.tmp(f"{p}eb0_{pi}")
    br = e.tmp(f"{p}ebr_{pi}")
    pk = e.tmp(f"{p}epk_{pi}")
    e.insn(f"{al} = v_lshrrev_b32_src0_inline {a}, 16")
    e.insn(f"{ab} = v_and_b32_src0_inline {al}, 1")
    e.insn(f"{a0} = v_add_u32 {a}, {c_7fff_ep}")
    e.insn(f"{ar} = v_add_u32 {a0}, {ab}")
    e.insn(f"{bl} = v_lshrrev_b32_src0_inline {b}, 16")
    e.insn(f"{bb} = v_and_b32_src0_inline {bl}, 1")
    e.insn(f"{b0} = v_add_u32 {b}, {c_7fff_ep}")
    e.insn(f"{br} = v_add_u32 {b0}, {bb}")
    e.insn(f"{pk} = v_perm_b32 {br}, {ar}, {c_bsel_ep}")
    pks_b.append(pk)
  pk64_e = e.tmp(f"{p}epk64")
  e.insn(
      f"{pk64_e} = concat({pks_b[0]}, {pks_b[1]}) : (reg<amdgpu.vgpr>,"
      " reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x2>"
  )
  e.insn(
      f"global_store_b64_saddr {o_ad}, {pk64_e}, %h_bf16"
  )
  e.insn(f"low.br ^{p}_enx")
  e.label(f"^{p}_enx")
  e.insn("s_barrier")
  eci_n = e.tmp(f"{p}ecin")
  zv_n = e.v_mov(0, f"{p}zvn")
  z8_n = e.tmp(f"{p}z8n")
  e.insn(
      f"{z8_n} = concat({zv_n}, {zv_n}, {zv_n}, {zv_n}, {zv_n}, {zv_n}, {zv_n},"
      f" {zv_n}) : (reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>,"
      " reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>, reg<amdgpu.vgpr>,"
      " reg<amdgpu.vgpr>) -> reg<amdgpu.vgpr x8>"
  )
  e.insn(f"{eci_n} = s_add_u32 %{p}_eci, {qs1}")
  nxt_args = (
      [f"{eci_n}: reg<amdgpu.sgpr>"]
      + [f"%{p}_ec{i}: reg<amdgpu.vgpr x8>" for i in range(1, 8)]
      + [f"{z8_n}: reg<amdgpu.vgpr x8>"]
  )
  e.insn(f"low.br ^{p}_epl({', '.join(nxt_args)})")

  e.label(f"^{p}_exit")
  e.insn("return")
  e.emit("}")
  e.emit(f'kernel.def export("{name}") @{name}(%gx: index, %gy: index) {{')
  e.emit("  %one = index.constant 1 : index")
  e.emit("  %w1024 = index.constant 1024 : index")
  e.emit(
      "  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%w1024,"
      " %one, %one) : index"
  )
  e.emit(
      "} launch(%qw_pool: buffer, %meta: buffer, %x_i8: buffer, %ascale:"
      " buffer, %abias: buffer, %grp_e: buffer, %grp_off: buffer, %grp_cnt:"
      " buffer, %sorted_sl: buffer, %sorted_tk: buffer, %num_grp: buffer,"
      " %scales: buffer, %sv: buffer, %w2_su: buffer, %h_bf16: buffer, %N2:"
      " i32, %N: i32, %limit_bits: i32) {"
  )
  e.emit("  %tid = kernel.workitem.id<x> : index")
  e.emit("  %bx = kernel.workgroup.id<x> : index")
  e.emit("  %by = kernel.workgroup.id<y> : index")
  e.emit("  %t32 = index.cast %tid : index to i32")
  e.emit("  %bx32 = index.cast %bx : index to i32")
  e.emit("  %by32 = index.cast %by : index to i32")
  e.emit("  %tv = vector.splat %t32 : vector<1xi32>")
  e.emit(
      f"  low.invoke @w_{name}(%tv, %bx32, %by32, %qw_pool, %meta, %x_i8,"
      " %ascale, %abias, %grp_e, %grp_off, %grp_cnt, %sorted_sl, %sorted_tk,"
      " %num_grp, %scales, %sv, %w2_su, %h_bf16, %N2, %N, %limit_bits)"
  )
  e.emit(
      "      : (vector<1xi32>, i32, i32, buffer, buffer, buffer, buffer,"
      " buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer,"
      " buffer, buffer, i32, i32, i32)"
  )
  e.emit("  kernel.return")
  e.emit("}")


