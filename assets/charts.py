#!/usr/bin/env python3
"""Render the README charts (light + dark SVG). Stdlib only.

Data: DeepSeek-V4.1-Flash-1214 on one Strix Halo host, version 0.0.6, Engram on.
Each number is the best round: 4 rounds for 1.55 bpw, 3 for 1.65 bpw.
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

# (workload, mode, 1.55 bpw, 1.65 bpw): live HTTP, end-to-end tok/s (prefill included), 1 request at a time
WORKLOADS = [
    ("Python code", "greedy", 53.15, 52.73),
    ("Python code", "temperature 1.0", 48.10, 52.75),
    ("8-prompt suite", "greedy", 43.84, 41.98),
    ("8-prompt suite", "temperature 1.0", 41.57, 40.25),
    ("Technical explanation", "greedy", 40.92, 44.46),
    ("Reasoning", "temperature 0.6", 38.50, 35.81),
    ("Creative prose", "temperature 0.7", 27.12, 25.70),
]
NO_DRAFT = (27.85, 27.34)

# (sequences or prompt tokens, 1.55 bpw, 1.65 bpw)
BATCH = [(1, 27.85, 27.34), (4, 67.76, 66.61), (8, 97.63, 95.52), (16, 130.75, 126.92), (32, 162.14, 151.89)]
PREFILL = [(512, 662.8, 619.4), (1024, 878.0, 858.0), (2048, 1077.2, 1070.8), (4096, 1223.0, 1181.4)]


def text(x, y, s, fill, size=13, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def bar(x, y, w, h, fill):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="3" fill="{fill}"/>'


def svg(w, h, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}" role="img"><title>{title}</title>\n' + "\n".join(body) + "\n</svg>\n")


def legend(t, x, y):
    return [bar(x, y - 9, 10, 10, t["a"]), text(x + 16, y, "1.55 bpw", t["mut"], 12),
            bar(x + 84, y - 9, 10, 10, t["b"]), text(x + 100, y, "1.65 bpw", t["mut"], 12)]


def workloads(t):
    w, x0, x1, top, row = 880, 200, 810, 88, 48
    k = (x1 - x0) / 58
    yb = top + row * len(WORKLOADS)
    nd = sum(NO_DRAFT) / 2
    xb = x0 + nd * k
    o = [text(0, 20, "Single-request speed by workload", t["fg"], 17, weight=600),
         text(0, 42, "End-to-end tokens/s over HTTP, 1M context, best round", t["mut"]), *legend(t, 0, 65)]
    for i, (name, mode, v155, v165) in enumerate(WORKLOADS):
        y = top + i * row
        o += [text(x0 - 14, y + 16, name, t["fg"], 14, "end", 500), text(x0 - 14, y + 32, mode, t["mut"], 11.5, "end")]
        for v, dy, c in ((v155, 1, "a"), (v165, 20, "b")):
            # A label just short of the reference line moves past it, so the dashes never cross the digits.
            o += [bar(x0, y + dy, v * k, 17, t[c]), text((xb if 0 <= nd - v < 5 else x0 + v * k) + 8, y + dy + 13.5, f"{v:.1f}", t["fg"], 13, weight=600)]
    o += [f'<line x1="{xb:.1f}" x2="{xb:.1f}" y1="{top - 6}" y2="{yb}" stroke="{t["base"]}" stroke-width="1.5" stroke-dasharray="4 4" opacity=".75"/>',
          text(xb, yb + 17, f"no drafting: {NO_DRAFT[0]:.1f} and {NO_DRAFT[1]:.1f}", t["mut"], 12, "middle")]
    return svg(w, yb + 34, "Single-request speed by workload", o)


def scaling(t):
    w, h, y0, ytop = 880, 322, 270, 92
    o = [text(0, 20, "Batched decode", t["fg"], 17, weight=600), text(0, 42, "Aggregate tokens/s by concurrent sequences, best round", t["mut"]),
         text(480, 20, "Prefill", t["fg"], 17, weight=600), text(480, 42, "Tokens/s by prompt length, best round", t["mut"]), *legend(t, 0, 65)]
    for data, xs, step, bw, top, label, xa, xz in ((BATCH, 4, 80, 34, 170, "sequences", 0, 400), (PREFILL, 482, 98, 42, 1290, "prompt tokens", 480, 868)):
        k = (y0 - ytop) / top
        for i, (n, v155, v165) in enumerate(data):
            x = xs + i * step
            for v, dx, c in ((v155, 0, "a"), (v165, bw + 2, "b")):
                o += [bar(x + dx, y0 - v * k, bw, v * k, t[c]), text(x + dx + bw / 2, y0 - v * k - 7, f"{v:,.0f}", t["fg"], 12, "middle", 600)]
            o.append(text(x + bw + 1, y0 + 20, f"{n:,}", t["mut"], 13, "middle"))
        o += [f'<line x1="{xa}" x2="{xz}" y1="{y0}" y2="{y0}" stroke="{t["grid"]}"/>', text((xa + xz) / 2, y0 + 42, label, t["mut"], 12, "middle")]
    return svg(w, h, "Batched decode and prefill throughput", o)


if __name__ == "__main__":
    for theme, t in THEMES.items():
        (OUT / f"workloads-{theme}.svg").write_text(workloads(t), encoding="utf-8")
        (OUT / f"scaling-{theme}.svg").write_text(scaling(t), encoding="utf-8")
