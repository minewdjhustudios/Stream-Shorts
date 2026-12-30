"""
src/clip_bank.py — one Short EVERY day, never the same moment twice, even on days there was no stream.

Before: each run scheduled its (up to 3) clips into the next free slots, so 3 clips covered about a day and a half and then the channel went
quiet until the next stream was processed.  Now every clip that passes every check goes into a persistent BANK (config/clip_bank.json), and a
daily top-up schedules the best unused clip into each upcoming day's slot:

    add(clips)         bank this run's rendered clips; a candidate that overlaps something already banked/scheduled/posted from the same
                       stream is a repeat and is dropped
    top_up(scheduler)  for each day in the horizon with no Short scheduled, pick the best clip and schedule it
    pick(...)          best clip by score x freshness x variety (not the same clip_type or stream as the last few; evergreen types fade slower)

A clip's status only ever moves forward:  banked -> scheduled -> posted  (or  banked -> expired).  There is no code path that returns a
scheduled/posted clip to 'banked', which is what makes reuse impossible.  If the bank is empty the day is skipped: nothing beats a repeat.

CLI:  python src\\clip_bank.py --status | --list | --top-up
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config"))

import settings  # noqa: E402
from common import read_json, write_json  # noqa: E402

USABLE = ("banked",)
BLOCKING = ("banked", "scheduled", "posted")        # statuses a new candidate must not overlap


def _tz():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(getattr(settings, "UPLOAD_TIMEZONE", "Europe/London"))
    except Exception:  # noqa: BLE001
        return None


def now_local() -> datetime:
    tz = _tz()
    return datetime.now(tz) if tz else datetime.now().astimezone()


def clips_cap(duration_seconds: float) -> int:
    """How many clips to keep from a stream of this length (a cap, never a target)."""
    n = round(max(0.0, duration_seconds) / 3600.0 * float(getattr(settings, "CLIPS_PER_HOUR_OF_STREAM", 1.5)))
    return int(max(settings.CLIPS_PER_SOURCE_BANK_MIN, min(settings.CLIPS_PER_SOURCE_BANK_MAX, n)))


def _plain(o):
    if hasattr(o, "item"):
        try:
            return o.item()
        except Exception:  # noqa: BLE001
            pass
    return str(o)


def _clean(d: dict) -> dict:
    """JSON-safe deep copy (numpy numbers etc.)."""
    return json.loads(json.dumps(d, default=_plain))


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    return inter / max(1e-6, min(a1 - a0, b1 - b0))


def clip_id(source_video_id, start, end) -> str:
    return hashlib.sha1(f"{source_video_id}|{round(float(start or 0))}|{round(float(end or 0))}".encode()).hexdigest()[:12]


class ClipBank:
    def __init__(self, path: str | None = None):
        self.path = path or settings.CLIP_BANK_FILE
        data = read_json(self.path, {"version": 1, "clips": []}) or {"version": 1, "clips": []}
        self.clips: list[dict] = data.get("clips", [])

    def save(self) -> None:
        write_json(self.path, {"version": 1, "clips": self.clips})

    # ------------------------------------------------------------------ adding
    def _published_ranges(self) -> list[tuple]:
        """Clips already published or scheduled by earlier code paths (published_clips.json): never repeat those either."""
        out = []
        for r in read_json(getattr(settings, "PUBLISHED_REGISTRY_FILE", ""), []) or []:
            if r.get("source_video_id") is not None and r.get("source_start") is not None:
                s = float(r["source_start"])
                out.append((r["source_video_id"], s, s + float(r.get("duration") or 30.0)))
        return out

    def is_repeat(self, source_video_id, start: float, end: float) -> bool:
        thr = float(getattr(settings, "BANK_OVERLAP_REJECT", 0.35))
        for c in self.clips:
            if c.get("status") in BLOCKING and c.get("source_video_id") == source_video_id:
                if _overlap(start, end, c["source_start"], c["source_end"]) >= thr:
                    return True
        for vid, s, e in self._published_ranges():
            if vid == source_video_id and _overlap(start, end, s, e) >= thr:
                return True
        return False

    def add(self, clips: list[dict], now: datetime | None = None) -> dict:
        now = now or now_local()
        added = repeats = missing = 0
        for clip in clips:
            vid = clip.get("source_video_id") or ""
            s, e = float(clip.get("source_start") or 0), float(clip.get("source_end") or (clip.get("source_start") or 0) + float(clip.get("duration") or 30))
            if not clip.get("path") or not os.path.exists(clip["path"]):
                missing += 1
                continue
            cid = clip_id(vid, s, e)
            if any(c["id"] == cid for c in self.clips) or self.is_repeat(vid, s, e):
                repeats += 1
                continue
            self.clips.append({"id": cid, "status": "banked", "added_at": now.isoformat(), "stream_date": clip.get("stream_date") or now.date().isoformat(),
                               "source_video_id": vid, "source_start": s, "source_end": e, "clip_type": clip.get("clip_type"), "lane": clip.get("lane"),
                               "title": clip.get("title"), "overall": float(clip.get("overall") or 0.0), "path": clip["path"],
                               "scheduled_for": None, "youtube_id": None, "clip": _clean(clip)})
            added += 1
        self.save()
        return {"added": added, "repeats_dropped": repeats, "files_missing": missing}

    # ------------------------------------------------------------------ housekeeping
    def housekeeping(self, now: datetime | None = None) -> dict:
        """scheduled -> posted once its time has passed; banked -> expired once too old or its file is gone."""
        now = now or now_local()
        posted = expired = 0
        max_age = float(settings.BANK_MAX_AGE_DAYS)
        for c in self.clips:
            if c["status"] == "scheduled" and c.get("scheduled_for"):
                if datetime.fromisoformat(c["scheduled_for"]) <= now:
                    c["status"] = "posted"
                    posted += 1
            elif c["status"] == "banked":
                age = (now - datetime.fromisoformat(c["added_at"])).total_seconds() / 86400.0
                if age > max_age or not os.path.exists(c.get("path") or ""):
                    c["status"] = "expired"
                    expired += 1
        if posted or expired:
            self.save()
        return {"posted": posted, "expired": expired}

    # ------------------------------------------------------------------ choosing
    def _recent(self, n: int = 3) -> list[dict]:
        done = [c for c in self.clips if c["status"] in ("scheduled", "posted") and c.get("scheduled_for")]
        return sorted(done, key=lambda c: c["scheduled_for"])[-n:]

    def effective_score(self, c: dict, target: datetime, now: datetime, recent: list[dict] | None = None) -> float:
        base = float(c.get("overall") or 0.0)
        age = max(0.0, (now - datetime.fromisoformat(c["added_at"])).total_seconds() / 86400.0)
        fresh_days, max_age = float(settings.BANK_FRESH_DAYS), float(settings.BANK_MAX_AGE_DAYS)
        fade = 0.0 if age <= fresh_days else min(1.0, (age - fresh_days) / max(1.0, max_age - fresh_days))
        if c.get("clip_type") in set(getattr(settings, "BANK_EVERGREEN_TYPES", [])):
            fade *= 0.5
        mult = 1.0 - (1.0 - float(settings.BANK_FLOOR_MULTIPLIER)) * fade
        try:
            import style_profile
            mult *= style_profile.type_bias(c.get("clip_type"))          # Jack's own taste, from config/style_profile.json
        except Exception:  # noqa: BLE001
            pass
        recent = self._recent(3) if recent is None else recent
        if recent:
            if c.get("clip_type") and c.get("clip_type") == recent[-1].get("clip_type"):
                mult *= 0.92                                        # not the same kind of clip two days running
            if c.get("source_video_id") in {r.get("source_video_id") for r in recent[-2:]}:
                mult *= 0.95                                        # spread one stream's clips across the days
            if c.get("lane") and all(r.get("lane") == c.get("lane") for r in recent[-3:]) and len(recent) >= 3:
                mult *= 0.97
        try:
            if abs((target.date() - datetime.fromisoformat(c["stream_date"]).date()).days) <= 3:
                mult *= 1.04                                        # topical: from the last few days' stream
        except Exception:  # noqa: BLE001
            pass
        return base * mult

    def pick(self, target: datetime, now: datetime | None = None, exclude: set | None = None, recent: list[dict] | None = None) -> dict | None:
        now = now or now_local()
        cands = [c for c in self.clips if c["status"] in USABLE and os.path.exists(c.get("path") or "") and c["id"] not in (exclude or set())]
        if not cands:
            return None
        return max(cands, key=lambda c: self.effective_score(c, target, now, recent))

    # ------------------------------------------------------------------ scheduling
    def target_slots(self, now: datetime | None = None, horizon_days: int | None = None) -> list[datetime]:
        now = now or now_local()
        horizon = int(horizon_days or settings.BANK_SCHEDULE_HORIZON_DAYS)
        slots = sorted(settings.UPLOAD_SLOTS, key=lambda x: tuple(map(int, x.split(":"))))
        out = []
        for d in range(horizon + 1):
            for slot in slots:
                h, m = map(int, slot.split(":"))
                cand = (now + timedelta(days=d)).replace(hour=h, minute=m, second=0, microsecond=0)
                if cand > now + timedelta(minutes=30):              # YouTube needs publishAt comfortably in the future
                    out.append(cand)
        return out[: horizon * len(slots)] if out else []

    def top_up(self, scheduler, now: datetime | None = None, horizon_days: int | None = None, taken: set | None = None) -> dict:
        """scheduler(clip_dict, slot_datetime) -> truthy when the clip was scheduled.  Fills every empty slot in the horizon, best clip first."""
        now = now or now_local()
        hk = self.housekeeping(now)
        booked = {datetime.fromisoformat(c["scheduled_for"]).replace(second=0, microsecond=0).isoformat() for c in self.clips
                  if c["status"] == "scheduled" and c.get("scheduled_for")} | set(taken or set())
        scheduled, empty, failed = [], [], []
        for slot in self.target_slots(now, horizon_days):
            if slot.replace(second=0, microsecond=0).isoformat() in booked:
                continue
            tried: set = set()
            while True:
                c = self.pick(slot, now, exclude=tried)
                if c is None:
                    empty.append(slot.isoformat())
                    break
                tried.add(c["id"])
                clip = dict(c["clip"], path=c["path"])
                try:
                    ok = bool(scheduler(clip, slot))
                except Exception as e:  # noqa: BLE001 — one bad upload must not stop the others
                    print(f"[Bank] scheduling {c['id']} failed: {e}")
                    ok = False
                if ok:
                    c.update(status="scheduled", scheduled_for=slot.isoformat(), youtube_id=clip.get("youtube_id"))
                    c["clip"] = _clean(clip)
                    scheduled.append({"id": c["id"], "title": c.get("title"), "slot": slot.isoformat(), "type": c.get("clip_type")})
                    self.save()                                     # saved per clip: a crash can never lose track of what was already uploaded
                    break
                failed.append(c["id"])
                if len(tried) >= 3:                                 # an uploader that keeps failing: stop, the clips stay banked for the next run
                    break
        self.save()
        return {"scheduled": scheduled, "empty_days": empty, "failed": failed, **hk, **self.counts()}

    def counts(self) -> dict:
        out = {"banked": 0, "scheduled": 0, "posted": 0, "expired": 0}
        for c in self.clips:
            out[c["status"]] = out.get(c["status"], 0) + 1
        return {f"n_{k}": v for k, v in out.items()}


def top_up_schedule(now: datetime | None = None) -> dict | None:
    """The daily call (orchestrator): schedule from the bank into the next days. Safe to call on every run, with or without a new stream."""
    if not getattr(settings, "BANK_ENABLED", False):
        return None
    import uploader
    bank = ClipBank()
    res = bank.top_up(uploader.schedule_clip, now=now, taken=uploader._taken_slots())
    for s in res["scheduled"]:
        print(f"[Bank] scheduled for {s['slot'][:16]}: {s['title']!r} ({s['type']})")
    if res["empty_days"]:
        print(f"[Bank] nothing unused to post on {len(res['empty_days'])} upcoming slot(s) - skipped rather than repeat a clip "
              f"({res['n_banked']} banked, {res['n_scheduled']} scheduled).")
    else:
        print(f"[Bank] {res['n_banked']} clip(s) left in the bank, {res['n_scheduled']} scheduled.")
    return res


def dry_run(clips: list[dict], out_dir: str, days: int = 7, now: datetime | None = None) -> str:
    """The TEST-RUN version of the daily bank: the SAME ClipBank.add / top_up code production uses, on a throwaway bank file inside `out_dir`, with a
    scheduler that uploads nothing. It plays `days` days forward with NO new stream, so the plan shows exactly which clip would go out each day, in
    what order, and (the point of the bank) that no clip or moment ever appears twice. Returns the markdown it also writes to bank_plan.md."""
    now = (now or now_local()).replace(hour=9, minute=0, second=0, microsecond=0)
    path = os.path.join(out_dir, "clip_bank_test.json")
    if os.path.exists(path):
        os.remove(path)
    bank = ClipBank(path)
    good = [c for c in clips if not c.get("rejected")]
    added = bank.add(good, now=now)
    lines = ["# Clip bank dry run (nothing uploaded; your real bank is untouched)", "",
             f"Clips that passed every check: {len(good)}. Banked: {added['added']}, dropped as repeats: {added['repeats_dropped']}, files missing: {added['files_missing']}.", "",
             f"One Short a day at {', '.join(settings.UPLOAD_SLOTS)}, with NO new stream for {days} days:", "",
             "| Day | Slot | Clip | Type | Lane | Score | Ranked score |", "|---|---|---|---|---|---|---|"]
    seen_ids, seen_ranges, empty = [], [], 0

    class _Fake:
        def __call__(self, clip, slot):
            return True
    for d in range(days):
        day_now = now + timedelta(days=d)
        before = {c["id"] for c in bank.clips if c["status"] == "scheduled"}
        recent = bank._recent(3)
        res = bank.top_up(_Fake(), now=day_now, horizon_days=1)
        new = [c for c in bank.clips if c["status"] == "scheduled" and c["id"] not in before]
        if not new:
            empty += 1
            lines.append(f"| {day_now.strftime('%a %d %b')} | - | *(nothing unused left in the bank: day skipped, nothing is reused)* | | | | |")
            continue
        for c in new:
            seen_ids.append(c["id"])
            seen_ranges.append((c["source_video_id"], c["source_start"], c["source_end"]))
            eff = bank.effective_score(c, datetime.fromisoformat(c["scheduled_for"]), day_now, recent)
            lines.append(f"| {day_now.strftime('%a %d %b')} | {c['scheduled_for'][11:16]} | {c.get('title')} | {c.get('clip_type')} | {c.get('lane')} | {c.get('overall', 0):.1f} | {eff:.2f} |")
    reuse = len(seen_ids) != len(set(seen_ids)) or any(
        _overlap(a[1], a[2], b[1], b[2]) >= float(settings.BANK_OVERLAP_REJECT) for i, a in enumerate(seen_ranges) for b in seen_ranges[i + 1:] if a[0] == b[0])
    c = bank.counts()
    lines += ["", f"After {days} days: {c['n_scheduled']} scheduled, {c['n_banked']} still banked for later, {empty} day(s) with nothing to post.",
              f"**Reuse check: {'FAILED - a clip or moment would repeat' if reuse else 'OK - no clip or overlapping moment appears twice'}**"]
    visual = [x for x in good if x.get("clip_type") in settings.VISUAL_CLIP_TYPES]
    if visual:
        lines += ["", f"Visual-lane clips in this run ({len(visual)}): " + ", ".join(f"{x.get('clip_type')} ({x.get('duration', 0):.0f}s)" for x in visual) +
                  f". They were judged against the relaxed gates: {settings.VISUAL_GATES}"]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "bank_plan.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def _cli(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Inspect or top up the Shorts clip bank.")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--top-up", action="store_true")
    a = ap.parse_args(argv)
    bank = ClipBank()
    if a.top_up:
        top_up_schedule()
    c = bank.counts()
    print("Bank:", ", ".join(f"{k[2:]}={v}" for k, v in c.items()))
    if a.list:
        now = now_local()
        for x in sorted(bank.clips, key=lambda x: (x["status"], -float(x.get("overall") or 0))):
            print(f"  {x['status']:<9} {x.get('overall', 0):>5.1f}  {str(x.get('clip_type')):<22} {x.get('scheduled_for') or ''}  {x.get('title')}")


if __name__ == "__main__":
    _cli()
