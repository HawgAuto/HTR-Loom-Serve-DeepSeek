#!/usr/bin/env python3
"""Render the 2 README charts (light + dark SVG) comparing 1.55, 1.65, and 3.125 bpw. Stdlib only.

Data: DeepSeek-V4.1-Flash-1214 on one Strix Halo host (GMKtec EVO-X2, gfx1151,
128 GB LPDDR5X-8000, default clocks), version 0.0.7, Engram on.
3.125 bpw bars are measured on 1x Gen4 NVMe (PNY CS2340); dual-NVMe / faster Gen4
drives lift 3.125 bpw decode substantially (see docs/BENCHMARKS.md).
Every number here also appears, with its test conditions, in docs/BENCHMARKS.md.

Usage: python3 assets/charts.py   (writes next to this file)
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent
FONT = "ui-sans-serif,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {
    "light": dict(
        fg="#1f2328", mut="#59636e", grid="#d8dee4",
        a="#d9480f", b="#8c959f", c="#0f766e", base="#1f2328",
    ),
    "dark": dict(
        fg="#f0f3f6", mut="#9198a1", grid="#30363d",
        a="#ff7a3d", b="#6e7681", c="#2dd4bf", base="#f0f3f6",
    ),
}

# (workload, mode, 1.55 bpw, 1.65 bpw, 3.125 bpw 1x NVMe):
# live HTTP, end-to-end tok/s (prefill included), 1M ctx, Engram on, DSpark-5, v0.0.7
WORKLOADS = [
    ("Python code", "greedy", 55.89, 57.20, 13.03),
    ("Python code", "temperature 1.0", 53.86, 53.34, 16.98),
    ("8-prompt suite", "greedy", 47.95, 46.23, 10.55),
    ("8-prompt suite", "temperature 1.0", 44.26, 44.82, 10.96),
    ("Technical explanation", "greedy", 42.13, 44.04, 12.45),
    ("Reasoning", "temperature 0.6", 38.11, 40.99, 9.51),
    ("Creative prose", "temperature 0.7", 29.79, 28.43, 8.64),
]
NO_DRAFT = (28.50, 27.79, 25.50)  # 1.55, 1.65, 3.125 all-hit T=1 ceiling

# (sequences, 1.55 bpw, 1.65 bpw, 3.125 bpw all-hit T=1 or None): v0.0.7
BATCH = [
    (1, 28.50, 27.79, 25.50),
    (4, 73.32, 72.38, None),
    (8, 104.04, 101.82, None),
    (16, 142.46, 138.51, None),
    (32, 177.03, 169.81, None),
]

# (label, 1.55 bpw, 1.65 bpw, 3.125 bpw 1x NVMe): 1M ctx real-text prefill, Engram on, v0.0.7
PREFILL = [
    ("512", 721.4, 712.0, 616.5),
    ("1K", 996.7, 986.3, 886.7),
    ("2K", 1196.3, 1185.8, 1097.4),
    ("4K", 1385.4, 1375.7, 1226.8),
    ("8K", 1414.3, 1409.5, 1364.9),
    ("16K", 1468.0, 1461.8, 1160.4),
]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, fill, size=13, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>')


def bar(x, y, w, h, fill):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2.5" fill="{fill}"/>'


def svg(w, h, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}" role="img"><title>{esc(title)}</title>\n' + "\n".join(body) + "\n</svg>\n")


def legend(t, x, y):
    return [
        bar(x, y - 9, 10, 10, t["a"]), text(x + 16, y, "1.55 bpw", t["mut"], 12),
        bar(x + 84, y - 9, 10, 10, t["b"]), text(x + 100, y, "1.65 bpw", t["mut"], 12),
        bar(x + 168, y - 9, 10, 10, t["c"]), text(x + 184, y, "3.125 bpw (1× NVMe)", t["mut"], 12),
    ]


def workloads(t):
    w, x0, x1, top, row = 880, 200, 822, 86, 60
    k = (x1 - x0) / 62.0
    yb = top + row * len(WORKLOADS)
    nd = (NO_DRAFT[0] + NO_DRAFT[1]) / 2.0
    xb = x0 + nd * k
    o = [
        text(0, 20, "Single-request speed by workload (v0.0.7)", t["fg"], 17, weight=600),
        text(0, 42, "End-to-end tokens/s over HTTP, 1M context, Engram on, DSpark-5 (3.125 bpw on 1× Gen4 NVMe)", t["mut"]),
        *legend(t, 0, 65),
    ]
    for i, (name, mode, v155, v165, v3125) in enumerate(WORKLOADS):
        y = top + i * row
        o += [
            text(x0 - 14, y + 21, name, t["fg"], 14, "end", 500),
            text(x0 - 14, y + 37, mode, t["mut"], 11.5, "end"),
        ]
        for v, dy, c in ((v155, 0, "a"), (v165, 17, "b"), (v3125, 34, "c")):
            tx = (xb if 0 <= nd - v < 5 else x0 + v * k) + 8
            o += [
                bar(x0, y + dy, v * k, 15, t[c]),
                text(tx, y + dy + 12, f"{v:.1f}", t["fg"], 12.5, weight=600),
            ]
    o += [
        f'<line x1="{xb:.1f}" x2="{xb:.1f}" y1="{top - 6}" y2="{yb - 6}" stroke="{t["base"]}" stroke-width="1.5" stroke-dasharray="4 4" opacity=".75"/>',
        text(xb, yb + 14, f"no drafting: {NO_DRAFT[0]:.1f} / {NO_DRAFT[1]:.1f} (3.125 all-hit: {NO_DRAFT[2]:.1f})", t["mut"], 12, "middle"),
    ]
    return svg(w, yb + 30, "Single-request speed by workload (v0.0.7)", o)


def scaling(t):
    w, h, y0, ytop = 880, 342, 280, 98
    o = [
        text(0, 20, "Batched decode (v0.0.7)", t["fg"], 17, weight=600),
        text(0, 42, "Aggregate tokens/s, Engram on", t["mut"]),
        text(366, 20, "Prefill (v0.0.7)", t["fg"], 17, weight=600),
        text(366, 42, "Tokens/s by prompt length, 1M ctx, Engram on (3.125 bpw: 1,446 at 24.7K)", t["mut"]),
        *legend(t, 0, 65),
    ]

    # Left: Batched decode (x=0..336)
    k_b = (y0 - ytop) / 192.0
    xs_b = [4, 76, 142, 208, 274]
    for idx, (n, v155, v165, v3125) in enumerate(BATCH):
        x = xs_b[idx]
        if v3125 is not None:
            bw = 19
            vals = ((v155, 0, "a"), (v165, bw + 2, "b"), (v3125, 2 * (bw + 2), "c"))
            cx = x + 1.5 * bw + 2
        else:
            bw = 25
            vals = ((v155, 0, "a"), (v165, bw + 2, "b"))
            cx = x + bw + 1
        for v, dx, c in vals:
            bh = v * k_b
            o += [
                bar(x + dx, y0 - bh, bw, bh, t[c]),
                text(x + dx + bw / 2, y0 - bh - 6, f"{v:.0f}", t["fg"], 10.5, "middle", 600),
            ]
        o.append(text(cx, y0 + 20, f"{n}", t["mut"], 12.5, "middle"))
    o += [
        f'<line x1="0" x2="334" y1="{y0}" y2="{y0}" stroke="{t["grid"]}"/>',
        text(167, y0 + 40, "concurrent sequences (3.125: 1-seq all-hit)", t["mut"], 11.5, "middle"),
        text(167, y0 + 55, "steady-state GPU argmax at 16 & 32", t["mut"], 11, "middle"),
    ]

    # Right: Prefill 3-way (6 groups x 3 bars across x=366..880)
    k_p = (y0 - ytop) / 1620.0
    xs_p, step_p, bw_p = 372, 85, 23
    for i, (lbl, v155, v165, v3125) in enumerate(PREFILL):
        x = xs_p + i * step_p
        for v, dx, lx, c in (
            (v155, 0, -2.5, "a"),
            (v165, bw_p + 2, 0.0, "b"),
            (v3125, 2 * (bw_p + 2), 2.5, "c"),
        ):
            bh = v * k_p
            lab = f"{v / 1000:.2f}k" if v >= 1000 else f"{v:.0f}"
            o += [
                bar(x + dx, y0 - bh, bw_p, bh, t[c]),
                text(x + dx + bw_p / 2 + lx, y0 - bh - 6, lab, t["fg"], 9.5, "middle", 600),
            ]
        o.append(text(x + 1.5 * bw_p + 2, y0 + 20, lbl, t["mut"], 12.5, "middle"))
    o += [
        f'<line x1="366" x2="880" y1="{y0}" y2="{y0}" stroke="{t["grid"]}"/>',
        text(623, y0 + 40, "prompt tokens (1× Gen4 NVMe for 3.125 bpw)", t["mut"], 11.5, "middle"),
    ]
    return svg(w, h, "Batched decode and prefill throughput (v0.0.7)", o)


if __name__ == "__main__":
    for theme, t in THEMES.items():
        (OUT / f"workloads-{theme}.svg").write_text(workloads(t), encoding="utf-8")
        (OUT / f"scaling-{theme}.svg").write_text(scaling(t), encoding="utf-8")
