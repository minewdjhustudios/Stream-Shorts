"""
Excitement timeline: ONE self-contained HTML page per stream showing every evidence channel across the whole stream, with the
pre-rank windows, the shortlisted candidates, the final clips and (optionally) YOUR known funny moments marked on it.
Open it after a test run to SEE whether the system looked in the right places - no guessing from log lines.

    logs\timeline_<stream>.html
"""
import os
import sys
import html
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings

_COLORS = {"voice": "#ff7043", "text": "#ab47bc", "face": "#26c6da", "screen": "#9ccc65", "audience": "#ffd54f"}


def _fmt(t):
    t = int(t)
    return f"{t // 3600}:{(t % 3600) // 60:02d}:{t % 60:02d}"


def parse_ts(s):
    """'12:34' / '1:02:03' / '754' -> seconds."""
    parts = [float(p) for p in str(s).strip().split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def write_timeline(sig, out_path, prerank=(), shortlist=(), final=(), known=(), title="Stream"):
    import signals as sg
    fam = sg.family_units(sig)
    n = int(sig["duration"])
    W, rowh, left = 1400, 46, 70
    names = list(fam.keys())
    H = 60 + rowh * (len(names) + 1) + 70
    sx = (W - left - 20) / max(1, n)
    step = max(1, n // 1200)

    def poly(arr, y0, color):
        pts = []
        for i in range(0, min(n, len(arr)), step):
            v = float(np.max(arr[i:i + step]))
            pts.append(f"{left + i * sx:.1f},{y0 + rowh - 6 - v * (rowh - 12):.1f}")
        return f'<polyline fill="none" stroke="{color}" stroke-width="1" points="{" ".join(pts)}"/>'

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#161616;font:11px sans-serif">']
    for r, k in enumerate(names):
        y0 = 40 + r * rowh
        svg.append(f'<text x="6" y="{y0 + rowh / 2:.0f}" fill="#ccc">{html.escape(k)}</text>')
        svg.append(f'<line x1="{left}" x2="{W - 20}" y1="{y0 + rowh - 6 - sg.FIRE * (rowh - 12):.0f}" y2="{y0 + rowh - 6 - sg.FIRE * (rowh - 12):.0f}" stroke="#333" stroke-dasharray="3"/>')
        svg.append(poly(fam[k], y0, _COLORS.get(k, "#fff")))
    yc = 40 + len(names) * rowh
    fm = sg._fired_matrix(fam, n)
    conv = np.sum(list(fm.values()), axis=0) / max(1, len(fm)) if fm else np.zeros(n)
    svg.append(f'<text x="6" y="{yc + rowh / 2:.0f}" fill="#fff">converge</text>')
    svg.append(poly(conv, yc, "#ffffff"))
    ym = yc + rowh + 8

    def marks(items, color, label, dy):
        for a, b, *_ in items:
            svg.append(f'<rect x="{left + a * sx:.1f}" y="{ym + dy}" width="{max(2, (b - a) * sx):.1f}" height="8" fill="{color}"><title>{label} {_fmt(a)}-{_fmt(b)}</title></rect>')
    marks(prerank, "#2e7d32", "pre-rank window", 0)
    marks([(c["start"], c["end"]) for c in shortlist], "#1976d2", "shortlisted", 11)
    marks([(c["start"], c["end"]) for c in final], "#fff", "FINAL", 22)
    for t in known:
        svg.append(f'<line x1="{left + t * sx:.1f}" x2="{left + t * sx:.1f}" y1="30" y2="{ym + 32}" stroke="#ff1744" stroke-width="2"><title>known moment {_fmt(t)}</title></line>')
    for m in range(0, n, 600):
        svg.append(f'<text x="{left + m * sx:.0f}" y="24" fill="#888">{_fmt(m)}</text>')
    svg.append(f'<text x="{left}" y="{H - 8}" fill="#aaa">green = pre-rank windows | blue = shortlisted | white = final clips | red line = your known moments | '
               f'chat: {"used" if sig.get("chat_reliable") else "NOT used (" + sig.get("chat_why", "none") + ")"}</text></svg>')
    page = f"<!doctype html><meta charset=utf-8><title>{html.escape(title)}</title><body style='background:#111;color:#eee;font-family:sans-serif'>" \
           f"<h2>{html.escape(title)} - evidence timeline</h2>{''.join(svg)}"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)
    return out_path
