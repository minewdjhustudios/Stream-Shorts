"""
Measurement loop (brief s11). One CSV row per clip event so the selector can be re-weighted against real analytics.

[overhaul] additions: YouTube video id (17.2), source range, facecam upscale (12.5), title path (16.7), review flags,
expression score, fusion score; plus logs/rejections.csv with the reason for EVERY rejected candidate (18.1) and
posted_ranges() for de-duplication against what is already out (13.11).
"""
import os
import sys
import csv
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings

_COLUMNS = (["time", "stage", "source_video_id", "source_start", "source_end", "file", "youtube_id", "duration_s", "clip_type",
             "lane", "hook_type", "caption_style", "edit_mode", "slot", "overall", "fusion", "expression", "facecam_upscale",
             "source_kind", "fps", "title_path", "needs_review", "review_reasons"] +
            [f"score_{a}" for a in settings.SCORING_AXES] + ["qc_passed", "rejected", "reject_reason", "title"])

_REJ_COLUMNS = ["time", "video_id", "start", "end", "stage", "reason", "hook", "payoff", "context", "overall", "title"]


def _caption_style():
    s = settings.SUBTITLE_STYLE
    return f"box_{s['words_per_group']}w_{'upper' if s['uppercase'] else 'sentence'}_{s['font_size']}px"


def _append(path, columns, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    if not new:
        # a file written by an older version has fewer columns: keep its header, extend it once
        with open(path, "r", encoding="utf-8", newline="") as f:
            head = next(csv.reader(f), [])
        if head != columns:
            rows = list(csv.DictReader(open(path, "r", encoding="utf-8", newline="")))
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
                w.writeheader()
                for r in rows:
                    w.writerow(r)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def log_clip(info, stage="rendered", slot=""):
    try:
        scores = info.get("scores") or {}
        row = {"time": datetime.now().isoformat(timespec="seconds"), "stage": stage,
               "source_video_id": info.get("source_video_id", ""), "source_start": round(info.get("source_start") or 0, 2),
               "source_end": round(info.get("source_end") or 0, 2),
               "file": os.path.basename(info.get("path") or ""), "youtube_id": info.get("youtube_id", ""),
               "duration_s": round(info.get("duration") or 0, 1),
               "clip_type": info.get("clip_type", ""), "lane": info.get("lane", ""), "hook_type": info.get("hook_type", ""),
               "caption_style": _caption_style(), "edit_mode": info.get("edit_mode", ""), "slot": slot,
               "overall": round(info.get("overall") or 0, 2), "fusion": round(info.get("fusion") or 0, 2),
               "expression": info.get("expression", ""), "facecam_upscale": info.get("facecam_upscale", ""),
               "source_kind": info.get("source_kind", ""), "fps": info.get("fps", ""), "title_path": info.get("title_path", ""),
               "needs_review": bool(info.get("needs_review", False)),
               "review_reasons": "; ".join(info.get("review_reasons") or []),
               "qc_passed": (info.get("qc") or {}).get("passed", ""), "rejected": info.get("rejected", False),
               "reject_reason": info.get("reject_reason", ""), "title": info.get("title", "")}
        for a in settings.SCORING_AXES:
            row[f"score_{a}"] = scores.get(a, "")
        _append(settings.CLIP_LOG_FILE, _COLUMNS, row)
    except Exception as e:  # logging must never break a render
        print(f"[Metrics] could not write clip log: {e}")


def log_rejection(video_id, start, end, stage, reason, cand=None):
    """[18.1] Every rejected candidate + why, so a false reject shows up in review instead of vanishing."""
    try:
        sc = (cand or {}).get("scores") or {}
        row = {"time": datetime.now().isoformat(timespec="seconds"), "video_id": video_id or "",
               "start": round(start, 1) if start is not None else "", "end": round(end, 1) if end is not None else "",
               "stage": stage, "reason": reason, "hook": sc.get("hook", ""), "payoff": sc.get("payoff", ""),
               "context": sc.get("context_independence", ""), "overall": (cand or {}).get("_overall", ""),
               "title": (cand or {}).get("title", "")}
        _append(settings.REJECTION_LOG_FILE, _REJ_COLUMNS, row)
    except Exception as e:
        print(f"[Metrics] could not write rejection log: {e}")


def posted_ranges(video_id):
    """Source ranges of Shorts already rendered-and-scheduled from this stream (de-duplication, 13.11)."""
    out = []
    try:
        if not os.path.exists(settings.CLIP_LOG_FILE):
            return out
        with open(settings.CLIP_LOG_FILE, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("source_video_id") == video_id and r.get("stage") == "scheduled" and str(r.get("rejected")) != "True":
                    try:
                        a, b = float(r.get("source_start") or 0), float(r.get("source_end") or 0)
                        if b > a:
                            out.append((a, b))
                    except ValueError:
                        pass
    except Exception:
        pass
    return out
