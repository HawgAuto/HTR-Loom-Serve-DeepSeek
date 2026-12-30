#!/usr/bin/env python3
"""Render the README charts (light + dark SVG). Stdlib only.

Data: DeepSeek-V4.1-Flash-1214 on one Strix Halo host (GMKtec EVO-X2, gfx1151,
128 GB LPDDR5X-8000, default clocks), version 0.0.7, Engram on.
Every number here also appears, with its test conditions, in docs/BENCHMARKS.md.

Usage: python3 assets/charts.py   (writes next to this file)
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent
FONT = "ui-sans-serif,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {
    "light": dict(
        fg="#1f2328", mut="#59636e", grid="#d8dee4",
        a="#d9480f", b="#8c959f", base="#1f2328",
        c="#0f766e", c_hi="#5eead4", c_cold="#94a3b8",
    ),
    "dark": dict(
        fg="#f0f3f6", mut="#9198a1", grid="#30363d",
        a="#ff7a3d", b="#6e7681", base="#f0f3f6",
        c="#2dd4bf", c_hi="#115e59", c_cold="#475569",
    ),
}

# (workload, mode, 1.55 bpw, 1.65 bpw): live HTTP, end-to-end tok/s (prefill included), 1M ctx, v0.0.7
WORKLOADS = [
    ("Python code", "greedy", 55.89, 57.20),
    ("Python code", "temperature 1.0", 53.86, 53.34),
    ("8-prompt suite", "greedy", 47.95, 46.23),
    ("8-prompt suite", "temperature 1.0", 44.26, 44.82),
    ("Technical explanation", "greedy", 42.13, 44.04),
    ("Reasoning", "temperature 0.6", 38.11, 40.99),
    ("Creative prose", "temperature 0.7", 29.79, 28.43),
]
NO_DRAFT = (28.50, 27.79)

# (sequences, 1.55 bpw, 1.65 bpw): test_dsv41_batch_graph v0.0.7 (steady-state at B=16, 32)
BATCH = [
    (1, 28.50, 27.79),
    (4, 73.32, 72.38),
    (8, 104.04, 101.82),
    (16, 142.46, 138.51),
    (32, 177.03, 169.81),
]

# (label, 1.55 bpw, 1.65 bpw): 1M ctx real-text prefill, Engram on, v0.0.7
PREFILL = [
    ("512", 721.4, 712.0),
    ("1K", 996.7, 986.3),
    ("2K", 1196.3, 1185.8),
    ("4K", 1385.4, 1375.7),
    ("8K", 1414.3, 1409.5),
    ("16K", 1468.0, 1461.8),
]

# 3.125 bpw (K3Plus) SSD-streamed decode (100-103 GiB UMA cache, 2x Gen4 NVMe, DSpark-5, v0.0.7)
# (workload, subtitle, avg_tps, peak_tps_or_None)
K3P_DECODE = [
    ("Settled C++20 coding", "12-turn, 96.2% hit", 29.5, 35.35),
    ("Settled C++20 reasoning", "<think> on, 96.2% hit", 26.6, 29.30),
    ("Unseen C++20", "single turn, 96.1% hit", 24.0, None),
    ("Unseen Python", "single turn, 96.0% hit", 21.4, None),
    ("Unseen prose", "single turn", 14.9, None),
]
K3P_ALL_HIT_T1 = 25.50

# 3.125 bpw Layer-First Super-Block prefill (1M ctx, 2x Gen4 NVMe, v0.0.7)
# (label, sublabel, tps, is_cold)
K3P_PREFILL = [
    ("4K", "warm", 1268.0, False),
    ("7K", "warm", 1083.4, False),
    ("16K", "warm", 1296.2, False),
    ("24.7K", "cold", 1100.1, True),
    ("24.7K", "warm", 1489.3, False),
]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, fill, size=13, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>')


def bar(x, y, w, h, fill):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="3" fill="{fill}"/>'


def svg(w, h, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}" role="img"><title>{esc(title)}</title>\n' + "\n".join(body) + "\n</svg>\n")


def legend_155_165(t, x, y):
    return [
        bar(x, y - 9, 10, 10, t["a"]), text(x + 16, y, "1.55 bpw", t["mut"], 12),
        bar(x + 84, y - 9, 10, 10, t["b"]), text(x + 100, y, "1.65 bpw", t["mut"], 12),
    ]


def workloads(t):
    w, x0, x1, top, row = 880, 200, 815, 88, 48
    k = (x1 - x0) / 62.0
    yb = top + row * len(WORKLOADS)
    nd = sum(NO_DRAFT) / 2.0
    xb = x0 + nd * k
    o = [
        text(0, 20, "Single-request speed by workload (v0.0.7)", t["fg"], 17, weight=600),
        text(0, 42, "End-to-end tokens/s over HTTP, 1M context, Engram on, DSpark-5", t["mut"]),
        *legend_155_165(t, 0, 65),
    ]
    for i, (name, mode, v155, v165) in enumerate(WORKLOADS):
        y = top + i * row
        o += [
            text(x0 - 14, y + 16, name, t["fg"], 14, "end", 500),
            text(x0 - 14, y + 32, mode, t["mut"], 11.5, "end"),
        ]
        for v, dy, c in ((v155, 1, "a"), (v165, 20, "b")):
            tx = (xb if 0 <= nd - v < 5 else x0 + v * k) + 8
            o += [
                bar(x0, y + dy, v * k, 17, t[c]),
                text(tx, y + dy + 13.5, f"{v:.1f}", t["fg"], 13, weight=600),
            ]
    o += [
        f'<line x1="{xb:.1f}" x2="{xb:.1f}" y1="{top - 6}" y2="{yb}" stroke="{t["base"]}" stroke-width="1.5" stroke-dasharray="4 4" opacity=".75"/>',
        text(xb, yb + 18, f"no drafting: {NO_DRAFT[0]:.1f} and {NO_DRAFT[1]:.1f}", t["mut"], 12, "middle"),
    ]
    return svg(w, yb + 34, "Single-request speed by workload (v0.0.7)", o)


def scaling(t):
    w, h, y0, ytop = 880, 330, 274, 96
    o = [
        text(0, 20, "Batched decode (v0.0.7)", t["fg"], 17, weight=600),
        text(0, 42, "Aggregate tokens/s by concurrent sequences, Engram on", t["mut"]),
        text(452, 20, "Prefill (v0.0.7)", t["fg"], 17, weight=600),
        text(452, 42, "Tokens/s by prompt length, 1M ctx, Engram on", t["mut"]),
        *legend_155_165(t, 0, 65),
    ]
    # Left: Batched decode (5 groups across x=0..412)
    k_b = (y0 - ytop) / 192.0
    xs_b, step_b, bw_b = 6, 82, 33
    for i, (n, v155, v165) in enumerate(BATCH):
        x = xs_b + i * step_b
        for v, dx, c in ((v155, 0, "a"), (v165, bw_b + 2, "b")):
            bh = v * k_b
            o += [
                bar(x + dx, y0 - bh, bw_b, bh, t[c]),
                text(x + dx + bw_b / 2, y0 - bh - 7, f"{v:.0f}", t["fg"], 11.5, "middle", 600),
            ]
        o.append(text(x + bw_b + 1, y0 + 20, f"{n}", t["mut"], 12.5, "middle"))
    o += [
        f'<line x1="0" x2="412" y1="{y0}" y2="{y0}" stroke="{t["grid"]}"/>',
        text(206, y0 + 42, "concurrent sequences (steady-state at 16, 32)", t["mut"], 12, "middle"),
    ]

    # Right: Prefill (6 groups across x=448..880)
    k_p = (y0 - ytop) / 1600.0
    xs_p, step_p, bw_p = 454, 71, 26
    for i, (lbl, v155, v165) in enumerate(PREFILL):
        x = xs_p + i * step_p
        for v, dx, lx, c in ((v155, 0, -2.0, "a"), (v165, bw_p + 3, 2.0, "b")):
            bh = v * k_p
            o += [
                bar(x + dx, y0 - bh, bw_p, bh, t[c]),
                text(x + dx + bw_p / 2 + lx, y0 - bh - 7, f"{v:,.0f}", t["fg"], 10.0, "middle", 600),
            ]
        o.append(text(x + bw_p + 1.5, y0 + 20, lbl, t["mut"], 12.5, "middle"))
    o += [
        f'<line x1="452" x2="880" y1="{y0}" y2="{y0}" stroke="{t["grid"]}"/>',
        text(666, y0 + 42, "prompt tokens", t["mut"], 12, "middle"),
    ]
    return svg(w, h, "Batched decode and prefill throughput (v0.0.7)", o)


def streaming_3125(t):
    w, h = 880, 362
    o = [
        text(0, 20, "3.125 bpw SSD-streamed decode (v0.0.7)", t["fg"], 17, weight=600),
        text(0, 42, "Tokens/s, 100–103 GiB UMA cache, 2× Gen4 NVMe, DSpark-5", t["mut"]),
        bar(0, 56, 10, 10, t["c"]), text(16, 65, "Average", t["mut"], 12),
        bar(82, 56, 10, 10, t["c_hi"]), text(98, 65, "Peak turn", t["mut"], 12),
        text(496, 20, "3.125 bpw Layer-First prefill", t["fg"], 17, weight=600),
        text(496, 42, "Tokens/s at 1M ctx, 2× Gen4 NVMe", t["mut"]),
        bar(496, 56, 10, 10, t["c"]), text(512, 65, "Warm cache", t["mut"], 12),
        bar(600, 56, 10, 10, t["c_cold"]), text(616, 65, "Cold NVMe", t["mut"], 12),
    ]

    # Left: Horizontal bars for 3.125 bpw decode (x=176..436 -> 260px for 40 tok/s)
    x0, top, row = 176, 90, 46
    k_d = 215.0 / 38.0
    yb = top + row * len(K3P_DECODE)
    xb = x0 + K3P_ALL_HIT_T1 * k_d
    for i, (name, sub, avg, pk) in enumerate(K3P_DECODE):
        y = top + i * row
        o += [
            text(x0 - 12, y + 14, name, t["fg"], 13, "end", 500),
            text(x0 - 12, y + 29, sub, t["mut"], 11, "end"),
        ]
        if pk is not None:
            o.append(bar(x0, y + 6, pk * k_d, 20, t["c_hi"]))
            o.append(bar(x0, y + 6, avg * k_d, 20, t["c"]))
            o.append(text(x0 + pk * k_d + 7, y + 20.5, f"{avg:.1f} / {pk:.1f}", t["fg"], 12, weight=600))
        else:
            o.append(bar(x0, y + 6, avg * k_d, 20, t["c"]))
            tx = (xb + 6) if 0 <= K3P_ALL_HIT_T1 - avg < 4.5 else (x0 + avg * k_d + 7)
            o.append(text(tx, y + 20.5, f"{avg:.1f}", t["fg"], 12, weight=600))
    o += [
        f'<line x1="{xb:.1f}" x2="{xb:.1f}" y1="{top - 4}" y2="{yb - 6}" stroke="{t["base"]}" stroke-width="1.5" stroke-dasharray="4 4" opacity=".75"/>',
        text(xb, yb + 12, f"all-hit T=1 ceiling: {K3P_ALL_HIT_T1:.1f}", t["mut"], 11.5, "middle"),
    ]

    # Right: Vertical bars for 3.125 bpw Layer-First prefill (x=496..876)
    y0, ytop = 294, 104
    k_p = (y0 - ytop) / 1600.0
    xs_p, step_p, bw_p = 508, 74, 48
    for i, (lbl, sub, val, is_cold) in enumerate(K3P_PREFILL):
        x = xs_p + i * step_p
        bh = val * k_p
        fill = t["c_cold"] if is_cold else t["c"]
        o += [
            bar(x, y0 - bh, bw_p, bh, fill),
            text(x + bw_p / 2, y0 - bh - 7, f"{val:,.0f}", t["fg"], 12, "middle", 600),
            text(x + bw_p / 2, y0 + 18, lbl, t["fg"], 12, "middle", 500),
            text(x + bw_p / 2, y0 + 33, sub, t["mut"], 11, "middle"),
        ]
    o += [
        f'<line x1="496" x2="876" y1="{y0}" y2="{y0}" stroke="{t["grid"]}"/>',
        text(686, y0 + 52, "prompt tokens (Layer-First Super-Block)", t["mut"], 12, "middle"),
    ]
    return svg(w, h, "3.125 bpw SSD-streamed decode and Layer-First prefill (v0.0.7)", o)


if __name__ == "__main__":
    for theme, t in THEMES.items():
        (OUT / f"workloads-{theme}.svg").write_text(workloads(t), encoding="utf-8")
        (OUT / f"scaling-{theme}.svg").write_text(scaling(t), encoding="utf-8")
        (OUT / f"streaming-3125-{theme}.svg").write_text(streaming_3125(t), encoding="utf-8")
