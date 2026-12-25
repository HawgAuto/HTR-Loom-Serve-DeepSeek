#!/usr/bin/env python3
"""Regenerate the generated Loom kernels.

    python3 tools/kernelgen/generate.py           # rewrite kernels/*.loom
    python3 tools/kernelgen/generate.py --check   # compare only; exit 1 on any difference

Change a generated kernel here, never in kernels/ by hand: the next run would drop the edit.
--check ignores comments and whitespace. Needs only the Python standard library.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent.parent / "kernels"

GENERATORS = {
    "gen_b1.py": ["dsv41_attn_b1"],
    "gen_b2_ragged.py": ["dsv41_attn_b2_ragged"],
    "gen_dspark_fast_loom.py": ["dsv41_dspark_fast"],
    "gen_dsv41_fullbox_sh_loom.py": ["dsv41_fullbox_sh"],
    "gen_dsv41_prefill_loom.py": ["dsv41_prefill"],
    "gen_moe_f16.py": ["htr_w11_moe_f16"],
    "gen_moe_few.py": ["htr_w11_moe_few"],
    "gen_dense_f16.py": ["htr_w11_dense_f16"],
    "gen_gumbel_argmax_loom.py": ["htr_w11_gumbel_argmax"],
    "gen_htr_w11_loom.py": ["htr_w11_rht128", "htr_w11_dense", "htr_w11_moe"],
    "gen_router_topk_packed.py": ["router_topk_packed"],
    "gen_t64_soa.py": ["t64_soa"],
    "gen_w6_moe.py": ["plan_split_4tier"],
}

# Written or tuned by hand; edit these directly.
HAND_WRITTEN = {
    "b1_fusions_w6", "b1_ring4_stream", "dsv41_idx_loom",
    "dsv41_mqa_short_t1k", "dsv41_w6_graph_utils",
}


def code_lines(text):
    lines = (re.sub(r"\s+", " ", line.split("//")[0]).strip() for line in text.splitlines())
    return [line for line in lines if line]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with kernels/ without writing")
    args = ap.parse_args()

    known = {k for ks in GENERATORS.values() for k in ks} | HAND_WRITTEN
    unlisted = sorted(p.stem for p in KERNELS.glob("*.loom") if p.stem not in known)
    if unlisted:
        sys.exit(f"not listed in generate.py: {', '.join(unlisted)}")

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "kernels").mkdir()

        def run(script):
            return script, subprocess.run([sys.executable, str(HERE / script)], cwd=tmp, capture_output=True, text=True)

        with ThreadPoolExecutor() as pool:
            for script, r in pool.map(run, GENERATORS):
                if r.returncode:
                    sys.exit(f"{script} failed:\n{r.stderr}")

        changed = []
        for names in GENERATORS.values():
            for name in names:
                new = (Path(tmp) / "kernels" / f"{name}.loom").read_text()
                dst = KERNELS / f"{name}.loom"
                if not dst.exists() or code_lines(dst.read_text()) != code_lines(new):
                    changed.append(name)
                if not args.check:
                    dst.write_text(new)
    total = sum(map(len, GENERATORS.values()))
    print(f"{total - len(changed)} of {total} generated kernels match" + (f"; different: {', '.join(changed)}" if changed else ""))
    return 1 if args.check and changed else 0


if __name__ == "__main__":
    sys.exit(main())
