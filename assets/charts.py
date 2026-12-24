#!/usr/bin/env python3
"""Render the README charts (light + dark SVG). Stdlib only.

Data: DeepSeek-V4.1-Flash-1214 on one Strix Halo host at commit f5534b5, Engram on.
Every number here also appears, with its test conditions, in docs/BENCHMARKS.md.

Usage: python3 assets/charts.py   (writes next to this file)
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent
FONT = "ui-sans-serif,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {
    "light": dict(fg="#1f2328", mut="#59636e", grid="#d8dee4", a="#d9480f", b="#a8b0ba", base="#1f2328"),
    "dark": dict(fg="#f0f3f6", mut="#9198a1", grid="#30363d", a="#ff7a3d", b="#59626e", base="#f0f3f6"),
}

# 1.65 bpw, live HTTP, end-to-end tok/s (prefill included), 1 request at a time
WORKLOADS = [
    ("Python code", "greedy", 52.27),
    ("8-prompt suite", "greedy", 39.84),
    ("8-prompt suite", "temperature 1.0", 37.53),
    ("Technical explanation", "greedy", 36.98),
    ("Python code", "temperature 1.0", 34.52),
    ("Reasoning", "temperature 0.6", 33.77),
    ("Creative prose", "temperature 0.7", 25.33),
]
NO_DRAFT = 26.97

BATCH = [(1, 27.85, 26.97), (4, 68.94, 67.92), (8, 98.69, 96.44), (16, 137.15, 133.77), (32, 163.32, 159.89)]
PREFILL = [(512, 608.2), (1024, 781.3), (2048, 1048.7), (4096, 1160.6)]


def text(x, y, s, fill, size=13, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def bar(x, y, w, h, fill):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="3" fill="{fill}"/>'


def svg(w, h, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}" role="img"><title>{title}</title>\n' + "\n".join(body) + "\n</svg>\n")


def workloads(t):
    w, x0, x1, top, row = 880, 262, 810, 74, 37
    k = (x1 - x0) / 55
    h = top + row * len(WORKLOADS) + 34
    xb = x0 + NO_DRAFT * k
    o = [text(0, 20, "Single-request speed by workload", t["fg"], 17, weight=600),
         text(0, 42, "End-to-end tokens/s over HTTP, 1.65 bpw checkpoint, 1M context", t["mut"])]
    for i, (name, mode, v) in enumerate(WORKLOADS):
        y = top + i * row
        o += [text(x0 - 14, y + 11, name, t["fg"], 14, "end", 500), text(x0 - 14, y + 26, mode, t["mut"], 11.5, "end"),
              bar(x0, y + 2, v * k, 22, t["a"] if v >= NO_DRAFT else t["b"]),
              # A label just short of the reference line moves past it, so the dashes never cross the digits.
              text((xb if 0 <= NO_DRAFT - v < 5 else x0 + v * k) + 9, y + 18, f"{v:.1f}", t["fg"], 14, weight=600)]
    yb = top + row * len(WORKLOADS)
    o += [f'<line x1="{xb:.1f}" x2="{xb:.1f}" y1="{top - 6}" y2="{yb}" stroke="{t["base"]}" stroke-width="1.5" stroke-dasharray="4 4" opacity=".75"/>',
          text(xb, yb + 17, f"no drafting: {NO_DRAFT:.1f}", t["mut"], 12, "middle")]
    return svg(w, h, "Single-request speed by workload", o)


def scaling(t):
    w, h, y0, ytop = 880, 322, 270, 92
    o = [text(0, 20, "Batched decode", t["fg"], 17, weight=600), text(0, 42, "Aggregate tokens/s by concurrent sequences", t["mut"]),
         text(480, 20, "Prefill", t["fg"], 17, weight=600), text(480, 42, "Tokens/s by prompt length, 1.65 bpw", t["mut"]),
         bar(0, 56, 10, 10, t["a"]), text(16, 65, "1.55 bpw", t["mut"], 12), bar(84, 56, 10, 10, t["b"]), text(100, 65, "1.65 bpw", t["mut"], 12)]
    ky = (y0 - ytop) / 170
    for i, (b, v155, v165) in enumerate(BATCH):
        x = 6 + i * 80
        o += [bar(x, y0 - v155 * ky, 30, v155 * ky, t["a"]), bar(x + 33, y0 - v165 * ky, 30, v165 * ky, t["b"]),
              text(x + 15, y0 - v155 * ky - 7, f"{v155:.0f}", t["fg"], 13, "middle", 600), text(x + 31.5, y0 + 20, str(b), t["mut"], 13, "middle")]
    kp = (y0 - ytop) / 1210
    for i, (n, v) in enumerate(PREFILL):
        x = 486 + i * 98
        o += [bar(x, y0 - v * kp, 64, v * kp, t["a"]), text(x + 32, y0 - v * kp - 7, f"{v:,.0f}", t["fg"], 13, "middle", 600),
              text(x + 32, y0 + 20, f"{n:,}", t["mut"], 13, "middle")]
    for xa, xb, label in ((0, 400, "sequences"), (480, 850, "prompt tokens")):
        o += [f'<line x1="{xa}" x2="{xb}" y1="{y0}" y2="{y0}" stroke="{t["grid"]}"/>', text((xa + xb) / 2, y0 + 42, label, t["mut"], 12, "middle")]
    return svg(w, h, "Batched decode and prefill throughput", o)


if __name__ == "__main__":
    for theme, t in THEMES.items():
        (OUT / f"workloads-{theme}.svg").write_text(workloads(t), encoding="utf-8")
        (OUT / f"scaling-{theme}.svg").write_text(scaling(t), encoding="utf-8")
