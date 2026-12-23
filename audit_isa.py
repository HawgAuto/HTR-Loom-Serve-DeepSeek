import shutil, subprocess, re, sys, tempfile, os

bin_path = sys.argv[1] if len(sys.argv) > 1 else "./build/dsv41_ops.hsaco"
strict = ("--strict" in sys.argv[2:])
dump_pat = next((a for a in sys.argv[2:] if a != "--strict"), None)


def _find_llvm_tool(name):
    candidates = []
    if os.environ.get("LLVM_BIN"):
        candidates.append(os.path.join(os.environ["LLVM_BIN"], name))
    if os.environ.get("ROCM_PATH"):
        candidates.append(os.path.join(os.environ["ROCM_PATH"], "lib", "llvm", "bin", name))
        candidates.append(os.path.join(os.environ["ROCM_PATH"], "llvm", "bin", name))
    p = shutil.which(name)
    if p:
        candidates.append(p)
    candidates.extend([
        f"/opt/rocm/core-10.0/lib/llvm/bin/{name}",
        f"/opt/rocm/lib/llvm/bin/{name}",
        f"/opt/rocm/llvm/bin/{name}",
    ])
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


objdump = _find_llvm_tool("llvm-objdump")
readelf = _find_llvm_tool("llvm-readelf")
nm_bin = _find_llvm_tool("llvm-nm")
if not objdump or not readelf:
    print(f"[audit_isa] skipping {bin_path} (llvm-objdump/llvm-readelf not found in PATH or ROCM_PATH)")
    sys.exit(0)

# Extract embedded AMDGPU ELF(s) (magic \x7fELF, e_machine == 224 = 0xe0 at offset 18)
with open(bin_path, "rb") as f:
    data = f.read()

offs = []
idx = 0
while True:
    i = data.find(b"\x7fELF", idx)
    if i < 0:
        break
    if i + 20 < len(data) and data[i + 18] == 0xE0 and data[i + 19] == 0x00:
        offs.append(i)
    idx = i + 4


def get(b, pat):
    m = re.search(pat, b)
    return m.group(1) if m else "?"


# Hot MoE kernels with hard RDNA 3.5 VGPR occupancy cliffs (16w/SIMD <= 96, 8w/SIMD <= 192)
HOT_V96_EXACT = {
    "htr_w11_moe_qraw_wmma_iu8_soa_kswitch",
    "htr_w11_moe_qraw_wmma_iu8_c128_soa_kswitch",
    "htr_w11_moe_qraw_wmma_iu8_c256_soa_kswitch",
    "htr_w11_moe_w1w3_swiglu_rht128_iu8_soa_kswitch",
    "htr_w11_moe_w1w3_swiglu_rht128_iu8_c128_soa_kswitch",
    "htr_w11_moe_w1w3_swiglu_rht128_iu8_c256_w32_soa_kswitch",
    "htr_w11_moe_t16_soa_iu8",
    "htr_w11_moe_m3_32x128_soa_iu8",
    "htr_w11_soa_moe_gemv_kswitch",
}
HOT_V192_EXACT = {
    "htr_w11_soa_moe_dedup_kswitch",
}

print(f"Found {len(offs)} AMDGPU device ELFs in {bin_path}")
tot_k = bad_w = bad_sp = bad_priv = bad_scr = bad_div = bad_neg = bad_v96 = bad_v192 = 0
for ei, off in enumerate(offs):
    nxt = data.find(b"__CLANG_OFFLOAD_BUNDLE__", off + 4)
    chunk = data[off:nxt] if nxt > 0 else data[off:]
    with tempfile.NamedTemporaryFile(prefix=f"dev_elf_{ei}_", suffix=".hsaco", delete=False) as tf:
        tf.write(chunk)
        tmp = tf.name
    try:
        note = subprocess.check_output([readelf, "-n", tmp], text=True, errors="ignore")
        out = subprocess.check_output([objdump, "-d", "--mcpu=gfx1151", tmp], text=True, errors="ignore")
        sym_sizes = {}
        if nm_bin:
            nm_out = subprocess.check_output([nm_bin, "-S", tmp], text=True, errors="ignore")
            for ln in nm_out.splitlines():
                ps = ln.split()
                if len(ps) >= 4:
                    try:
                        sym_sizes[ps[3]] = int(ps[1], 16)
                    except ValueError:
                        pass
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    bad_scr += out.count("scratch_")
    bad_div += out.count("v_div_")
    cur_k = ""
    for line in out.splitlines():
        if line.endswith(">:"):
            cur_k = line
        else:
            if dump_pat == "--summary" and ("scratch_" in line or "v_div_" in line):
                print(f"BAD_OP {cur_k[:68]} -> {line.strip()[:56]}")
            # Guardrail: every v_wmma_i32_16x16x16_iu8 must carry neg_lo:[1,0,0] neg_hi:[1,0,0]
            if "v_wmma_i32_16x16x16_iu8" in line:
                if "neg_lo:[1,0,0]" not in line or "neg_hi:[1,0,0]" not in line:
                    bad_neg += 1
                    print(f"BAD_WMMA_IU8_NEG {cur_k[:64]} -> {line.strip()}")

    ksec = note.split("amdhsa.kernels:")[1] if "amdhsa.kernels:" in note else note
    for b in re.split(r"\n  - ", ksec)[1:]:
        nm = get(b, r"\.name:\s*(\S+)")
        if nm == "?":
            continue
        tot_k += 1
        vg = get(b, r"\.vgpr_count:\s*(\d+)")
        sg = get(b, r"\.sgpr_count:\s*(\d+)")
        vs = get(b, r"\.vgpr_spill_count:\s*(\d+)")
        ss = get(b, r"\.sgpr_spill_count:\s*(\d+)")
        ld = get(b, r"\.group_segment_fixed_size:\s*(\d+)")
        pr = get(b, r"\.private_segment_fixed_size:\s*(\d+)")
        wf = get(b, r"\.wavefront_size:\s*(\d+)")
        vg_i = int(vg) if vg.isdigit() else 0
        if wf != "32":
            bad_w += 1
            print(f"BAD_W64: {nm} w={wf}")
        if (vs.isdigit() and int(vs) > 0) or (ss.isdigit() and int(ss) > 0):
            bad_sp += 1
            print(f"BAD_SPILL: {nm} vsp={vs} ssp={ss}")
        if pr.isdigit() and int(pr) > 0:
            bad_priv += 1
            print(f"BAD_PRIV: {nm} priv={pr}")
        if nm in HOT_V96_EXACT and vg_i > 96:
            bad_v96 += 1
            print(f"BAD_VGPR_CLIFF_96: {nm} vgpr={vg_i} (>96)")
        if nm in HOT_V192_EXACT and vg_i > 192:
            bad_v192 += 1
            print(f"BAD_VGPR_CLIFF_192: {nm} vgpr={vg_i} (>192)")
        if dump_pat != "--summary" and (
            nm in HOT_V96_EXACT or nm in HOT_V192_EXACT or "w1w3_swiglu_rht128_iu8_c256_soa" in nm
        ):
            kb = sym_sizes.get(nm, 0) / 1024.0
            print(f"META {nm[:60]:60s} vgpr={vg:>3s} sgpr={sg:>3s} lds={ld:>5s} text={kb:6.1f}KiB w={wf}")

    if dump_pat and dump_pat != "--summary":
        in_fn = False
        for line in out.splitlines():
            if line.endswith(">:"):
                in_fn = dump_pat in line
                if in_fn:
                    print("\n=== " + line + " ===")
            elif in_fn:
                print(line)

print(
    f"AUDIT_SUMMARY: kernels={tot_k} w64={bad_w} spills={bad_sp} priv={bad_priv} "
    f"scratch_ops={bad_scr} v_div_ops={bad_div} neg_bad={bad_neg} bad_v96={bad_v96} bad_v192={bad_v192}"
)
if bad_w or bad_sp or bad_neg or bad_v96 or bad_v192 or (strict and (bad_priv or bad_scr or bad_div)):
    sys.exit(1)
