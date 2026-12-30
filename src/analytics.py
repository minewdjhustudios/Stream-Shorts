r"""
Closed-loop analytics  [overhaul section 17].

Every Short scheduled to YouTube is recorded (video id + the features that produced it) in config\published_clips.json.
At 3 and 7 days after it published, run_due() pulls views, average view duration, average view percentage, likes, comments,
shares and subscribers gained from the YouTube Analytics API and appends one row per (clip, day) to logs\analytics.csv,
joined to clip type, lane, hook type, caption style, slot, scores and title path.

report() groups ONE variable at a time and writes logs\analytics_hypotheses.md. These are HYPOTHESES: nothing here ever edits
settings. Below ANALYTICS_MIN_SAMPLES (25) measured clips the report says so instead of guessing (about 8 streams at 3 Shorts each).

Needs the analytics scope: run  python src\uploader.py --reauth  once.
"""
import os
import sys
import csv
from datetime import datetime, timedelta, timezone
from collections import defaultdict

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import read_json, write_json

_METRICS = "views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,likes,comments,shares,subscribersGained"
_COLS = ["measured_at", "day", "youtube_id", "title", "clip_type", "lane", "hook_type", "caption_style", "slot", "title_path",
         "source_kind", "edit_mode", "overall", "fusion", "expression", "views", "estimatedMinutesWatched", "averageViewDuration",
         "averageViewPercentage", "likes", "comments", "shares", "subscribersGained"]
_VARIABLES = ["clip_type", "lane", "hook_type", "slot", "caption_style", "title_path", "source_kind", "edit_mode"]


def _query(service, video_id, start, end):
    r = service.reports().query(ids="channel==MINE", startDate=start, endDate=end, metrics=_METRICS,
                                filters=f"video=={video_id}").execute()
    rows = r.get("rows") or []
    if not rows:
        return None
    names = [h["name"] for h in r["columnHeaders"]]
    return dict(zip(names, rows[0]))


def run_due(now=None):
    """Measure every registered clip that has reached a due day (settings.ANALYTICS_DAYS) and was not measured for it yet."""
    reg = read_json(settings.PUBLISHED_REGISTRY_FILE, []) or []
    if not reg:
        return 0
    now = now or datetime.now(timezone.utc)
    due = []
    for c in reg:
        try:
            pub = datetime.fromisoformat(c["publish_at"])
            if pub.tzinfo is None:
                pub = pub.astimezone()
        except Exception:
            continue
        for d in settings.ANALYTICS_DAYS:
            if str(d) not in c.get("measured", {}) and now >= pub + timedelta(days=d):
                due.append((c, d, pub))
    if not due:
        return 0
    from uploader import _get_analytics_service
    svc = _get_analytics_service()
    if svc is None:
        return 0
    os.makedirs(settings.LOG_DIR, exist_ok=True)
    new = not os.path.exists(settings.ANALYTICS_FILE)
    n = 0
    with open(settings.ANALYTICS_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        for c, d, pub in due:
            try:
                m = _query(svc, c["youtube_id"], pub.date().isoformat(), (pub + timedelta(days=d)).date().isoformat())
            except Exception as e:
                print(f"[Analytics] {c['youtube_id']} day {d}: {e}")
                continue
            if m is None:
                continue
            row = {**c, **m, "measured_at": now.isoformat(timespec="seconds"), "day": d}
            w.writerow(row)
            c.setdefault("measured", {})[str(d)] = True
            n += 1
    write_json(settings.PUBLISHED_REGISTRY_FILE, reg)
    print(f"[Analytics] Measured {n} clip/day pair(s).")
    report()
    return n


def _rows(day=7):
    if not os.path.exists(settings.ANALYTICS_FILE):
        return []
    with open(settings.ANALYTICS_FILE, "r", encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if str(r.get("day")) == str(day)]


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def report(day=7):
    """Hypotheses, one variable at a time. Never changes a setting."""
    rows = _rows(day)
    lines = [f"# Shorts analytics hypotheses (day {day})", "", f"Measured clips: {len(rows)} (minimum {settings.ANALYTICS_MIN_SAMPLES} before any "
             "conclusion is worth acting on). These are hypotheses to TEST one at a time; nothing changes automatically.", ""]
    if len(rows) < settings.ANALYTICS_MIN_SAMPLES:
        lines.append(f"Not enough data yet: {len(rows)}/{settings.ANALYTICS_MIN_SAMPLES}. Keep posting.")
    else:
        for var in _VARIABLES:
            groups = defaultdict(list)
            for r in rows:
                groups[r.get(var) or "(none)"].append(r)
            if len(groups) < 2:
                continue
            lines += [f"## {var}", "", "| value | n | avg view % | avg views | subs gained |", "|---|---|---|---|---|"]
            for k, rs in sorted(groups.items(), key=lambda kv: -sum(_f(x.get("averageViewPercentage")) or 0 for x in kv[1]) / max(1, len(kv[1]))):
                avp = [_f(x.get("averageViewPercentage")) for x in rs if _f(x.get("averageViewPercentage")) is not None]
                vw = [_f(x.get("views")) for x in rs if _f(x.get("views")) is not None]
                sg = [_f(x.get("subscribersGained")) or 0 for x in rs]
                lines.append(f"| {k} | {len(rs)} | {sum(avp) / max(1, len(avp)):.1f} | {sum(vw) / max(1, len(vw)):.0f} | {sum(sg):.0f} |")
            lines.append("")
    with open(settings.HYPOTHESES_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return settings.HYPOTHESES_FILE


if __name__ == "__main__":
    if "--report" in sys.argv:
        print(report())
    else:
        run_due()
