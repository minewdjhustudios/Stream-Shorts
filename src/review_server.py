r"""
One-click review page  [overhaul section 15 - the review gate].

    python src\review_server.py            opens http://127.0.0.1:8765  (Ctrl+C to stop)
    python src\review_server.py --list     print the queue and approval state
    python src\review_server.py --approve-all

Shows each queued clip with a contact sheet (start / middle / end frames), the title, the TikTok caption, the transcript, the
slot, and every review flag (low-confidence words, fallback title, vision-QC doubts ...). Approve / Reject writes the
"approved" flag in config\upload_queue.json; tiktok_poster.py posts only approved items. Local only (127.0.0.1).
"""
import os
import sys
import json
import html
import subprocess
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import read_json, write_json, stream_duration

PORT = 8765


def _contact_sheet(video):
    os.makedirs(settings.REVIEW_DIR, exist_ok=True)
    out = os.path.join(settings.REVIEW_DIR, os.path.splitext(os.path.basename(video))[0] + "_sheet.jpg")
    if os.path.exists(out):
        return out
    dur = stream_duration(video, "video") or 10
    parts = []
    for i, t in enumerate((0.5, dur / 2, max(0.0, dur - 0.6))):
        fp = os.path.join(settings.REVIEW_DIR, f"_f{i}.png")
        subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1",
                        "-vf", "scale=270:480", fp], capture_output=True)
        parts.append(fp)
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y"]
    for p in parts:
        cmd += ["-i", p]
    cmd += ["-filter_complex", "hstack=inputs=3", out]
    subprocess.run(cmd, capture_output=True)
    return out if os.path.exists(out) else None


def _transcript(video):
    side = os.path.splitext(video)[0] + ".json"
    d = read_json(side, {}) if os.path.exists(side) else {}
    return d.get("transcript", "")


def _page():
    queue = read_json(settings.UPLOAD_QUEUE_FILE, [])
    cards = []
    for i, it in enumerate(queue):
        if it.get("posted") or it.get("expired"):
            continue
        state = "APPROVED" if it.get("approved") else ("REJECTED" if it.get("rejected_in_review") else "waiting")
        sheet = _contact_sheet(it["path"]) if os.path.exists(it["path"]) else None
        img = f'<img src="/file?p={html.escape(sheet)}" style="max-width:100%">' if sheet else "(no preview)"
        flags = "".join(f"<li>{html.escape(str(r))}</li>" for r in it.get("review_reasons") or [])
        cards.append(f"""<div class="card"><h3>{html.escape(it.get('title',''))} <small>[{state}] {html.escape(it['publish_at'])}</small></h3>
        {img}<p><b>TikTok caption:</b> {html.escape(it.get('caption',''))}</p>
        <p><b>Transcript:</b> {html.escape(_transcript(it['path']))}</p>
        {'<ul class="flags">' + flags + '</ul>' if flags else ''}
        <p><small>Evidence: {html.escape(', '.join((it.get('evidence') or {}).get('fired', [])) or 'none (deadpan?)')} | converge {(it.get('evidence') or {}).get('convergence', 0)}</small></p>
        <form method="post" action="/decide"><input type="hidden" name="i" value="{i}">
        <button name="d" value="approve">Approve</button> <button name="d" value="reject">Reject</button>
        <a href="/file?p={html.escape(it['path'])}" target="_blank">play full clip</a></form></div>""")
    body = "".join(cards) or "<p>Nothing waiting for review.</p>"
    return f"""<!doctype html><meta charset="utf-8"><title>Shorts review</title>
    <style>body{{font-family:system-ui;margin:2em;background:#111;color:#eee}}.card{{background:#1c1c1c;padding:1em;margin:1em 0;border-radius:8px}}
    .flags{{color:#ffb347}}button{{padding:.5em 1.2em;font-size:1em}}a{{color:#8cf}}</style><h1>Shorts review queue</h1>{body}"""


def _record_feedback(item, good):
    """[v5] Every approve/reject is a LABEL: stored with the evidence that produced the clip. calibrate_weights.py learns from them."""
    if not item.get("evidence"):
        return
    fb = read_json(settings.FEEDBACK_FILE, []) or []
    fb = [f for f in fb if f.get("path") != item["path"]]
    fb.append({"path": item["path"], "label": 1 if good else 0, "families": (item["evidence"] or {}).get("families", {}),
               "convergence": (item["evidence"] or {}).get("convergence", 0), "video_id": item.get("source_video_id"),
               "start": item.get("source_start"), "clip_type": item.get("clip_type"), "source": "review"})
    write_json(settings.FEEDBACK_FILE, fb)


class H(BaseHTTPRequestHandler):
    def _send(self, code, data, ctype="text/html; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(data if isinstance(data, bytes) else data.encode("utf-8"))

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/file":
            p = os.path.abspath(parse_qs(u.query).get("p", [""])[0])
            if not p.startswith(os.path.abspath(settings.BASE_DIR)) or not os.path.isfile(p):
                return self._send(404, "not found")
            ctype = "video/mp4" if p.endswith(".mp4") else "image/jpeg"
            return self._send(200, open(p, "rb").read(), ctype)
        self._send(200, _page())

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        form = parse_qs(self.rfile.read(n).decode("utf-8"))
        try:
            i, d = int(form["i"][0]), form["d"][0]
            q = read_json(settings.UPLOAD_QUEUE_FILE, [])
            if 0 <= i < len(q):
                q[i]["approved"] = d == "approve"
                q[i]["rejected_in_review"] = d == "reject"
                write_json(settings.UPLOAD_QUEUE_FILE, q)
                _record_feedback(q[i], d == "approve")
        except Exception as e:
            print("review: bad request", e)
        self.send_response(303)
        self.send_header("Location", "/")
        self.end_headers()

    def log_message(self, *a):
        pass


def main():
    if "--list" in sys.argv:
        for i, it in enumerate(read_json(settings.UPLOAD_QUEUE_FILE, [])):
            print(i, "APPROVED" if it.get("approved") else "waiting ", "POSTED" if it.get("posted") else "      ",
                  it.get("publish_at"), it.get("title"), it.get("review_reasons") or "")
        return
    if "--approve-all" in sys.argv:
        q = read_json(settings.UPLOAD_QUEUE_FILE, [])
        for it in q:
            if not it.get("posted") and not it.get("rejected_in_review"):
                it["approved"] = True
        write_json(settings.UPLOAD_QUEUE_FILE, q)
        print("Approved everything waiting.")
        return
    print(f"Review page: http://127.0.0.1:{PORT}   (Ctrl+C to stop)")
    try:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    except Exception:
        pass
    HTTPServer(("127.0.0.1", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
