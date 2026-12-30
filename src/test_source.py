"""
test_source.py — which video does a TEST RUN use?   (identical copy lives in both projects; stdlib only)

Every test run (Shorts: src\\test_pipeline_full.py, VOD: scripts\\process_file.py) now starts the same way:

  1. It connects to the channel's stream page and finds the LATEST FINISHED STREAM, then asks yt-dlp to simulate the download (--simulate: it
     resolves the formats and the size, it does NOT download anything) so you know the real pipeline would be able to fetch it.
  2. It looks in the project's test-video folder for a full-length stream recording.
  3. It asks you which one to use:
         [1] the video in the test folder   <- the same file every time, so before/after comparisons are fair
         [2] download the latest stream from the YouTube page now
     (--source folder | --source download skips the question; no keyboard attached = folder when there is a video, otherwise it says what to do.)

The folder video is then treated as THE video, exactly like a downloaded one: when its length matches the latest YouTube stream (within 2%) it takes that stream's
real title and id (so the stream's format, titles and caches behave exactly as in a real run); when it does not match it gets a private "test_<fingerprint>" id,
so a different file can never reuse another stream's cached transcript.

    choose_source(test_dir, channel_url, ...) -> {"mode": "folder"|"download", "path", "video_id", "title", "matched", "latest", "download_check", "notes"}
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".webm", ".ts", ".m4v")
_SKIP_PREFIXES = ("clip_", "preview", "thumb", "test_report", "bank_plan")      # files a test run itself writes into the folder
_CLIENT_VARIANTS = ["youtube:player_client=android,web,mweb", "youtube:player_client=default", None]
META_FORMAT = "%(timestamp)s|%(release_timestamp)s|%(upload_date)s|%(live_status)s|%(duration)s|%(title)s"
DURATION_MATCH_TOLERANCE = 0.02


# --------------------------------------------------------------------------- small helpers
def hms(seconds) -> str:
    try:
        s = int(float(seconds))
    except (TypeError, ValueError):
        return "?"
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def human_age(iso: str | None) -> str:
    try:
        d = datetime.fromisoformat(iso)
        days = (datetime.now(timezone.utc) - d).total_seconds() / 86400.0
        return "today" if days < 1 else f"{int(days)} day(s) ago"
    except (TypeError, ValueError):
        return "date unknown"


def run_ytdlp(args: list[str], timeout: int = 150) -> tuple[int, str, str]:
    """yt-dlp through the current Python (the same install the pipeline uses), falling back to a yt-dlp on PATH. Tests replace this function."""
    for cmd in ([sys.executable, "-m", "yt_dlp"], ["yt-dlp"]):
        try:
            r = subprocess.run(cmd + args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except FileNotFoundError:
            continue
        except subprocess.TimeoutExpired:
            return 124, "", f"yt-dlp timed out after {timeout}s"
        if r.returncode != 0 and "No module named" in (r.stderr or ""):
            continue
        return r.returncode, r.stdout, r.stderr
    return 127, "", "yt-dlp is not installed (pip install -U yt-dlp)"


def probe_duration(path: str) -> float:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True, timeout=60)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return 0.0


def probe_size(path: str) -> tuple[int, int]:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True, timeout=60)
        w, h = r.stdout.strip().splitlines()[0].split(",")[:2]
        return int(w), int(h)
    except Exception:  # noqa: BLE001
        return 0, 0


def fingerprint(path: str) -> str:
    """Cheap, stable id of a file: name + size + modification time (hashing a 5 GB file would take minutes)."""
    st = os.stat(path)
    return hashlib.sha1(f"{os.path.basename(path)}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:10]


# --------------------------------------------------------------------------- YouTube (read-only)
def _meta_line(line: str) -> dict:
    ts, rel, ud, status, dur, title = (line.split("|", 5) + [""] * 6)[:6]
    when = None
    for cand in (rel, ts):
        try:
            when = datetime.fromtimestamp(float(cand), tz=timezone.utc)
            break
        except (TypeError, ValueError):
            continue
    if when is None and ud.isdigit() and len(ud) == 8:
        when = datetime(int(ud[:4]), int(ud[4:6]), int(ud[6:]), 12, 0, tzinfo=timezone.utc)
    try:
        d = float(dur)
    except ValueError:
        d = None
    return {"date": when.isoformat() if when else None, "live_status": status, "duration": d, "title": title.strip()}


def fetch_meta(video_id: str, runner=None) -> dict | None:
    runner = runner or run_ytdlp
    for variant in _CLIENT_VARIANTS:
        args = ["--skip-download", "--no-playlist", "--no-warnings", "--print", META_FORMAT] + (["--extractor-args", variant] if variant else []) + [f"https://www.youtube.com/watch?v={video_id}"]
        rc, out, _ = runner(args)
        lines = [l for l in out.strip().splitlines() if l.strip()]
        if rc == 0 and lines:
            return _meta_line(lines[-1])
    return None


def find_latest_finished_stream(channel_url: str, *, scan: int = 8, min_minutes: float = 8, runner=None) -> dict:
    """{"ok": True, "id", "title", "duration", "date", "url"} for the newest FINISHED stream (not live, not upcoming, not still processing, not tiny), else {"ok": False, "error"}."""
    runner = runner or run_ytdlp
    rc, out, err = runner(["--flat-playlist", "--playlist-end", str(scan), "--print", "%(id)s", channel_url])
    ids = [l.strip() for l in out.splitlines() if l.strip()]
    if rc != 0 or not ids:
        return {"ok": False, "error": (err.strip().splitlines() or ["no videos listed"])[-1][:200]}
    skipped = []
    for vid in ids:
        m = fetch_meta(vid, runner)
        if not m:
            skipped.append(f"{vid}: metadata unavailable")
            continue
        if m["live_status"] in ("is_live", "is_upcoming", "post_live"):
            skipped.append(f"{vid}: {m['live_status']}")
            continue
        if m["duration"] is None or m["duration"] < min_minutes * 60:
            skipped.append(f"{vid}: too short")
            continue
        return {"ok": True, "id": vid, "url": f"https://www.youtube.com/watch?v={vid}", "skipped": skipped, **m}
    return {"ok": False, "error": "no finished stream found among the latest " + str(len(ids)) + " (" + "; ".join(skipped)[:160] + ")"}


def check_downloadable(video_id: str, max_height: int = 1080, runner=None) -> dict:
    """Asks yt-dlp to resolve the download WITHOUT doing it (--simulate). ok means the real pipeline could fetch this video at the height shown."""
    runner = runner or run_ytdlp
    fmt = f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]/22/18"
    last = "no output"
    for variant in _CLIENT_VARIANTS:
        args = ["--simulate", "--no-playlist", "--no-warnings", "-f", fmt, "--print", "%(format_id)s|%(height)s|%(filesize_approx)s|%(filesize)s"] + \
               (["--extractor-args", variant] if variant else []) + [f"https://www.youtube.com/watch?v={video_id}"]
        rc, out, err = runner(args)
        lines = [l for l in out.strip().splitlines() if l.strip()]
        if rc == 0 and lines:
            fid, height, approx, exact = (lines[-1].split("|") + [""] * 4)[:4]
            size = next((float(x) for x in (exact, approx) if x not in ("", "NA", "None") and x.replace(".", "", 1).isdigit()), None)
            return {"ok": True, "format": fid, "height": int(height) if height.isdigit() else None, "size_gb": round(size / 1e9, 1) if size else None}
        last = (err.strip().splitlines() or ["no output"])[-1]
    return {"ok": False, "error": last[:200]}


# --------------------------------------------------------------------------- the test folder
def find_test_video(test_dir: str, min_minutes: float = 10, probe=None, name: str | None = None) -> dict | None:
    """The full-length stream recording in the test folder (top level only). `name` picks one file explicitly. With several, the most recently
    modified one that is at least `min_minutes` long wins (what you dropped in last)."""
    probe = probe or probe_duration
    if not os.path.isdir(test_dir):
        return None
    files = []
    for f in os.listdir(test_dir):
        p = os.path.join(test_dir, f)
        if not os.path.isfile(p) or not f.lower().endswith(VIDEO_EXTS) or f.lower().startswith(_SKIP_PREFIXES):
            continue
        if name and f.lower() != name.lower():
            continue
        files.append(p)
    files.sort(key=os.path.getmtime, reverse=True)
    for p in files:
        d = probe(p)
        if d >= (0 if name else min_minutes * 60):
            w, h = probe_size(p) if probe is probe_duration else (0, 0)
            return {"path": p, "name": os.path.basename(p), "duration": d, "size_gb": round(os.path.getsize(p) / 1e9, 2), "width": w, "height": h,
                    "others": [os.path.basename(x) for x in files if x != p][:5]}
    return None


def matches_latest(folder_video: dict | None, latest: dict | None, tolerance: float = DURATION_MATCH_TOLERANCE) -> bool:
    if not folder_video or not latest or not latest.get("ok") or not latest.get("duration") or not folder_video.get("duration"):
        return False
    return abs(folder_video["duration"] - latest["duration"]) / latest["duration"] <= tolerance


# --------------------------------------------------------------------------- the chooser
def choose_source(test_dir: str, channel_url: str, *, flag: str | None = None, check_youtube: bool = True, max_height: int = 1080, min_minutes: float = 10,
                  test_file: str | None = None, ask=None, say=print, runner=None, probe=None, interactive: bool | None = None) -> dict:
    """Prints the YouTube check and the test-folder contents, asks which to use, and returns the decision (see module docstring).
    `flag` is "folder" or "download" (from --source) and skips the question. Raises SystemExit with a plain message when nothing usable exists."""
    ask = ask or input
    interactive = sys.stdin.isatty() if interactive is None else interactive
    notes: list[str] = []
    say("\n" + "=" * 70 + "\nTEST SOURCE: which video should this test run use?\n" + "=" * 70)

    latest, dl = None, None
    if check_youtube:
        say(f"YouTube check (read-only, nothing is downloaded): {channel_url}")
        latest = find_latest_finished_stream(channel_url, min_minutes=min_minutes, runner=runner)
        if latest["ok"]:
            say(f"  Latest finished stream: \"{latest['title']}\"")
            say(f"    {hms(latest['duration'])} long, streamed {human_age(latest['date'])}, id {latest['id']}")
            dl = check_downloadable(latest["id"], max_height, runner)
            if dl["ok"]:
                say(f"  Download check: OK. It would download at {dl['height'] or '?'}p" + (f", about {dl['size_gb']} GB" if dl["size_gb"] else "") + f" (format {dl['format']}).")
            else:
                say(f"  Download check: FAILED ({dl['error']}). Option 2 would probably fail; update yt-dlp (pip install -U yt-dlp).")
        else:
            say(f"  Could not read the channel ({latest['error']}). Option 2 is unavailable right now.")
    else:
        say("YouTube check skipped (--no-youtube-check).")

    folder = find_test_video(test_dir, min_minutes, probe, test_file)
    say(f"\nTest folder: {test_dir}")
    matched = matches_latest(folder, latest)
    if folder:
        extra = ""
        if matched:
            extra = "  <- same length as the latest YouTube stream (within 2%), so it will use that stream's real title and id"
        elif latest and latest.get("ok"):
            extra = "  <- a different length from the latest YouTube stream, so it gets its own test id and a title from --title / the file name"
        res = f"  {folder['width']}x{folder['height']}" if folder.get("height") else ""
        say(f"  {folder['name']}  {hms(folder['duration'])}{res}  {folder['size_gb']} GB{extra}")
        if folder.get("height") and folder["height"] < 720:
            offered = f" The latest YouTube stream is available at {dl['height']}p: option 2 would give you a much sharper test." if dl and dl.get("ok") and (dl.get("height") or 0) >= 720 else ""
            say(f"  WARNING: this video is only {folder['width']}x{folder['height']}. Face detection and the webcam crop are unreliable at this size, so it is a poor test video.{offered}")
        if folder["others"]:
            say(f"  (also there: {', '.join(folder['others'])}; the newest is used, or pick one with --test-file NAME)")
    else:
        say(f"  No full-length stream video (at least {min_minutes:g} min) found. Put a stream recording .mp4 in that folder to use option 1.")

    can_download = bool(latest and latest.get("ok") and (dl is None or dl.get("ok")))
    choice = {"folder": "1", "download": "2"}.get((flag or "").lower())
    if flag and flag.lower() not in ("folder", "download"):
        raise SystemExit(f"--source must be 'folder' or 'download', not {flag!r}")
    if choice is None:
        default = "1" if folder else ("2" if can_download else None)
        say("\nWhich video should this test run use?")
        say(f"  [1] The video in the test folder" + ("" if folder else "   (nothing there)") + ("   (default)" if default == "1" else ""))
        say(f"  [2] Download the latest stream from the YouTube page now" + ("" if can_download else "   (unavailable right now)") + ("   (default)" if default == "2" else ""))
        if default is None:
            raise SystemExit("Nothing to test with: the test folder has no stream video and the YouTube download is unavailable. "
                             f"Put a full-length stream .mp4 in {test_dir} and run again.")
        if interactive:
            while True:
                got = (ask(f"Enter 1 or 2 (Enter = {default}): ") or "").strip() or default
                if got in ("1", "2"):
                    choice = got
                    break
                say("Please type 1 or 2.")
        else:
            choice = default
            say(f"(no keyboard attached: using option {default}; pass --source folder|download to choose explicitly)")
    if choice == "1" and not folder:
        raise SystemExit(f"Option 1 needs a full-length stream video in {test_dir} (none found). Put one there, or use --source download.")
    if choice == "2" and not can_download:
        raise SystemExit("Option 2 is unavailable: " + ((latest or {}).get("error") or (dl or {}).get("error") or "the YouTube check was skipped (drop --no-youtube-check)") + ".")

    if choice == "1":
        vid = latest["id"] if matched else f"test_{fingerprint(folder['path'])}"
        title = latest["title"] if matched else None
        if not matched:
            notes.append("the folder video is not the latest YouTube stream (different length): it gets a private test id so no other stream's cache can be reused")
        say(f"\n-> Using the TEST FOLDER video: {folder['name']}  (id {vid}" + (f", title \"{title}\"" if title else "") + ")")
        return {"mode": "folder", "path": folder["path"], "video_id": vid, "title": title, "matched": matched, "latest": latest, "download_check": dl, "notes": notes,
                "url": latest.get("url") if matched else None, "folder": folder}
    say(f"\n-> DOWNLOADING the latest stream: \"{latest['title']}\" ({hms(latest['duration'])})")
    return {"mode": "download", "path": None, "video_id": latest["id"], "title": latest["title"], "matched": True, "latest": latest, "download_check": dl, "notes": notes,
            "url": latest["url"], "folder": folder}
