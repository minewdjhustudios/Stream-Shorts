"""
Step 1: VOD queue management.

v3 changes (critique: "Old stream" - a two-month-old VOD got clipped):
 * Newest first. The old queue processed OLDEST first with no age limit, so a
   stale vod_queue.json from earlier builds meant fresh streams waited behind
   a backlog of old ones.
 * Age cap (settings.MAX_VOD_AGE_DAYS, default 14). Anything older is marked
   "expired" and never downloaded; existing stale queue entries are expired
   automatically the first time this runs, and their raw files cleaned up.
 * Upload dates are looked up per VOD (flat playlists do not carry them).
 * 1080p download (the 720p default made the webcam a blurry 320px upscale).
 * Layout-mismatch / too-short VODs can be marked "skipped" and are never retried.
"""
import os
import sys
import json
import glob
import subprocess
from datetime import datetime, timedelta, timezone

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import read_json, write_json, video_dims

_ACTIVE = ("pending", "downloaded")


def _load_queue():
    q = read_json(settings.QUEUE_FILE, {"vods": {}})
    q.setdefault("vods", {})
    return q


def _save_queue(q):
    write_json(settings.QUEUE_FILE, q)


# ---------------------------------------------------------------- metadata ---
_META_FORMAT = "%(timestamp)s|%(release_timestamp)s|%(upload_date)s|%(live_status)s|%(duration)s"
# Same client setting the downloader has always needed, tried first, then a couple of fallbacks.
_CLIENT_VARIANTS = ["youtube:player_client=android,web,mweb", "youtube:player_client=default", None]


def _parse_meta_line(line):
    ts, rel, ud, status, dur = (line.split("|") + [""] * 5)[:5]
    when = None
    for cand in (rel, ts):
        try:
            when = datetime.fromtimestamp(float(cand), tz=timezone.utc)
            break
        except (TypeError, ValueError):
            continue
    if when is None and ud and ud.isdigit() and len(ud) == 8:
        when = datetime(int(ud[:4]), int(ud[4:6]), int(ud[6:]), 12, 0, tzinfo=timezone.utc)
    try:
        dur_s = float(dur)
    except ValueError:
        dur_s = None
    return {"date": when.isoformat() if when else None, "live_status": status, "duration": dur_s}


def _fetch_meta(video_id):
    """upload date + live status + duration for one video, or None on failure.
    Prints yt-dlp's real error (the last line of its stderr) if every attempt fails."""
    last_err = "no output"
    for variant in _CLIENT_VARIANTS:
        cmd = ["yt-dlp", "--skip-download", "--no-playlist", "--no-warnings", "--print", _META_FORMAT]
        if variant:
            cmd += ["--extractor-args", variant]
        cmd.append(f"https://www.youtube.com/watch?v={video_id}")
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        except Exception as e:
            last_err = str(e)
            continue
        lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
        if r.returncode == 0 and lines:
            return _parse_meta_line(lines[-1])
        err_lines = [l for l in r.stderr.strip().splitlines() if l.strip()]
        if err_lines:
            last_err = err_lines[-1]
    print(f"[Watcher] Could not read metadata for {video_id}: {last_err[:300]}")
    return None


def _age_days(info):
    d = info.get("date")
    if not d:
        return None
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(d)).total_seconds() / 86400
    except ValueError:
        return None


def expire_stale(queue=None, save=True):
    """Marks pending/downloaded VODs older than MAX_VOD_AGE_DAYS as expired and deletes
    their raw downloads. Entries with no date get their metadata fetched first."""
    q = queue or _load_queue()
    expired = 0
    for vid, info in q["vods"].items():
        if info.get("status") not in _ACTIVE:
            continue
        if not info.get("date"):
            meta = _fetch_meta(vid)
            if meta:
                info.update(meta)
        age = _age_days(info)
        if age is not None and age > settings.MAX_VOD_AGE_DAYS:
            info["status"] = "expired"
            info["expired_reason"] = f"{age:.0f} days old (limit {settings.MAX_VOD_AGE_DAYS})"
            expired += 1
            for f in glob.glob(os.path.join(settings.DOWNLOADS_DIR, f"{vid}*")):
                try:
                    os.remove(f)
                except OSError:
                    pass
    if expired:
        print(f"[Watcher] Expired {expired} stale VOD(s) older than {settings.MAX_VOD_AGE_DAYS} days.")
    if save:
        _save_queue(q)
    return q


def scan_for_new_vods():
    cmd = ["yt-dlp", "--flat-playlist", "--playlist-end", str(settings.MAX_VODS_TO_SCAN),
           "--print", "%(id)s", settings.CHANNEL_URL]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    video_ids = [l.strip() for l in result.stdout.strip().splitlines() if l.strip()]

    queue = _load_queue()
    existing_seq = [v.get("seq", 0) for v in queue["vods"].values()]
    next_seq = (max(existing_seq) + 1) if existing_seq else 0

    new_count = 0
    for vid in reversed(video_ids):                       # list is newest-first; seq grows with recency
        if vid in queue["vods"]:
            continue
        meta = _fetch_meta(vid)
        if meta is None:
            continue
        status = "pending"
        if meta["live_status"] in ("is_live", "is_upcoming", "post_live"):
            continue                                              # not a finished VOD yet: do not queue, re-check next scan
        if meta["duration"] is not None and meta["duration"] < settings.MIN_VOD_MINUTES * 60:
            status = "ignored_too_short"
        queue["vods"][vid] = {"status": status, "added": datetime.now().isoformat(), "seq": next_seq,
                              "attempts": 0, **meta}
        next_seq += 1
        new_count += 1
    expire_stale(queue, save=False)
    _save_queue(queue)
    print(f"[Watcher] Scanned channel: {len(video_ids)} VOD(s) checked, {new_count} new added to queue.")
    return queue


def get_next_to_process(skip_ids=()):
    """Newest recent VOD first. Falls back to first-seen order only for VODs whose date is unknown."""
    queue = _load_queue()
    pending = []
    for vid, info in queue["vods"].items():
        if info["status"] not in _ACTIVE or vid in skip_ids:
            continue
        if info.get("attempts", 0) >= settings.QUEUE_MAX_DOWNLOAD_ATTEMPTS:
            continue
        age = _age_days(info)
        if age is not None and age > settings.MAX_VOD_AGE_DAYS:
            continue
        stamp = info.get("date") or info.get("added") or ""
        pending.append((stamp, info.get("seq", 0), vid))
    if not pending:
        return None
    pending.sort(reverse=True)
    return pending[0][2]


# -------------------------------------------------------------- downloading ---
def _remux_ok(raw_path, remuxed):
    """[overhaul 12.4] The remux is accepted only if ffprobe shows a sane file: same duration (+-1%), a video stream, an audio stream,
    and monotonic video timestamps in the first packets."""
    try:
        from common import media_duration, probe_streams
        kinds = {s.get("codec_type") for s in probe_streams(remuxed)}
        if "video" not in kinds or "audio" not in kinds:
            return False
        a, b = media_duration(raw_path), media_duration(remuxed)
        if a <= 0 or abs(a - b) / a > 0.01:
            return False
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                            "-read_intervals", "%+#400", "-of", "csv=p=0", remuxed], capture_output=True, text=True)
        pts = [float(x) for x in r.stdout.split() if x.replace(".", "", 1).replace("-", "", 1).isdigit()]
        # B-frames reorder pts; allow small backwards steps but not big jumps
        for p, q in zip(pts, pts[1:]):
            if q < p - 0.5:
                return False
        return len(pts) > 5
    except Exception:
        return False


def _sanitize_vod(raw_path, video_id, keep_raw=False):
    """Cleans a downloaded VOD (lossless remux, else re-encode). keep_raw=True leaves the input file alone (test runs feed it YOUR test video)."""
    if not settings.SANITIZE_ENABLED:
        return raw_path
    ext = os.path.splitext(raw_path)[1] or ".mp4"
    clean_path = os.path.join(settings.DOWNLOADS_DIR, f"{video_id}_clean{ext}")

    if settings.SANITIZE_TRY_REMUX_FIRST:                        # lossless: no third transcode generation
        print("[Download] Remuxing VOD losslessly (no re-encode)...")
        r = subprocess.run(["ffmpeg", "-y", "-fflags", "+genpts", "-i", raw_path, "-c", "copy", "-movflags", "+faststart", clean_path],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0 and os.path.exists(clean_path) and _remux_ok(raw_path, clean_path):
            if not keep_raw:
                os.remove(raw_path)
            final_path = os.path.join(settings.DOWNLOADS_DIR, f"{video_id}{ext}")
            os.replace(clean_path, final_path)
            print("[Download] Remux OK - the footage was not re-encoded.")
            return final_path
        print("[Download] Remux was broken or failed ffprobe checks; falling back to the re-encode.")
        try:
            os.remove(clean_path)
        except OSError:
            pass

    common = ["-fflags", "+genpts+igndts", "-err_detect", "ignore_err", "-i", raw_path]

    import stream_intel
    with stream_intel.gpu_lock("shorts-nvenc"):
        use_nvenc, nvenc_failed = settings.SANITIZE_USE_NVENC, False
        if use_nvenc:
            print("[Download] Sanitizing VOD (NVENC)...")
            try:
                subprocess.run(["ffmpeg", "-y"] + common + [
                    "-c:v", "h264_nvenc", "-preset", settings.SANITIZE_PRESET, "-rc", "vbr",
                    "-cq", str(settings.SANITIZE_CRF), "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", clean_path], check=True)
            except subprocess.CalledProcessError:
                print("[Download] NVENC failed, falling back to CPU (libx264)...")
                nvenc_failed = True
        if not use_nvenc or nvenc_failed:
            subprocess.run(["ffmpeg", "-y"] + common + [
                "-c:v", "libx264", "-preset", settings.SANITIZE_CPU_PRESET, "-crf", str(settings.SANITIZE_CRF),
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", clean_path], check=True)

    if not keep_raw:
        os.remove(raw_path)
    final_path = os.path.join(settings.DOWNLOADS_DIR, f"{video_id}{ext}")
    os.replace(clean_path, final_path)
    return final_path


_DL_CLIENT_VARIANTS = [None, "youtube:player_client=default,mweb", "youtube:player_client=android,web,mweb"]


def _file_height(path):
    try:
        return video_dims(path)[1]
    except Exception:
        return 0


def download_vod(video_id):
    """Downloads at up to VOD_MAX_HEIGHT. If YouTube only hands back a low-resolution file with one
    client setting, tries the next and keeps the sharpest result (a 360p webcam is useless)."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    h = settings.VOD_MAX_HEIGHT
    fmt = f"bestvideo[height<={h}]+bestaudio/best[height<={h}]/22/18"
    tries = []                                                    # (height, path)
    for i, variant in enumerate(_DL_CLIENT_VARIANTS):
        out_template = os.path.join(settings.DOWNLOADS_DIR, f"{video_id}_try{i}.%(ext)s")
        cmd = ["yt-dlp", "-f", fmt, "--merge-output-format", "mp4"]
        if variant:
            cmd += ["--extractor-args", variant]
        cmd += ["-o", out_template, url]
        print(f"[Download] Fetching VOD {video_id} (attempt {i + 1}/{len(_DL_CLIENT_VARIANTS)}, "
              f"client: {variant or 'yt-dlp default'})...")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[Download] That attempt failed ({e}); trying the next setting.")
            continue
        got = [m for m in glob.glob(os.path.join(settings.DOWNLOADS_DIR, f"{video_id}_try{i}.*")) if not m.endswith(".part")]
        if not got:
            continue
        height = _file_height(got[0])
        print(f"[Download] Got {height}p.")
        tries.append((height, got[0]))
        if height >= settings.VOD_MIN_HEIGHT_WARN:
            break
        print(f"[Download] Only {height}p - trying another client setting for a sharper copy...")
    if not tries:
        raise RuntimeError("Download failed - no output file found.")

    best_h, best_path = max(tries, key=lambda t: t[0])
    for _, path in tries:
        if path != best_path:
            try:
                os.remove(path)
            except OSError:
                pass
    raw_path = os.path.join(settings.DOWNLOADS_DIR, f"{video_id}{os.path.splitext(best_path)[1]}")
    os.replace(best_path, raw_path)
    if best_h < settings.VOD_MIN_HEIGHT_WARN:
        print(f"[Download] WARNING: the best version available was only {best_h}p, so the webcam will look soft. "
              f"Fix: pip install -U yt-dlp, and install Deno (winget install DenoLand.Deno) so yt-dlp can unlock 1080p.")

    clean_path = _sanitize_vod(raw_path, video_id)
    queue = _load_queue()
    queue["vods"][video_id]["status"] = "downloaded"
    queue["vods"][video_id]["height"] = best_h
    _save_queue(queue)
    return clean_path


def prepare_test_copy(src_path, tag):
    """Test runs: takes the video from the test folder through the SAME cleaning step a download goes through (so the pipeline sees exactly what it sees in
    a real run), writing the result to downloads\\testsrc_<tag>.* and leaving the original untouched. Reused on later runs while the original is unchanged."""
    os.makedirs(settings.DOWNLOADS_DIR, exist_ok=True)
    ext = os.path.splitext(src_path)[1] or ".mp4"
    cached = os.path.join(settings.DOWNLOADS_DIR, f"testsrc_{tag}{ext}")
    if os.path.exists(cached) and os.path.getsize(cached) > 0:
        print(f"[TestSource] Cleaned copy already prepared: {os.path.basename(cached)}")
        return cached
    print(f"[TestSource] Preparing the test video the way a download is prepared (your original is not changed)...")
    return _sanitize_vod(src_path, f"testsrc_{tag}", keep_raw=True)


# ------------------------------------------------------------ state changes ---
def mark_failed(video_id):
    queue = _load_queue()
    if video_id in queue["vods"]:
        info = queue["vods"][video_id]
        info["attempts"] = info.get("attempts", 0) + 1
        if info["attempts"] >= settings.QUEUE_MAX_DOWNLOAD_ATTEMPTS:
            info["status"] = "failed_permanently"
            print(f"[Watcher] {video_id} failed {settings.QUEUE_MAX_DOWNLOAD_ATTEMPTS} times - giving up on it.")
        _save_queue(queue)


def mark_skipped(video_id, reason):
    """The VOD is fine but must not be clipped (e.g. old facecam layout). Never retried."""
    queue = _load_queue()
    if video_id in queue["vods"]:
        queue["vods"][video_id]["status"] = "skipped"
        queue["vods"][video_id]["skipped_reason"] = reason
        _save_queue(queue)
    print(f"[Watcher] Skipping {video_id}: {reason}")
    _delete_raw(video_id)


def _delete_raw(video_id):
    for f in glob.glob(os.path.join(settings.DOWNLOADS_DIR, f"{video_id}.*")) + \
             glob.glob(os.path.join(settings.DOWNLOADS_DIR, f"{video_id}_clean.*")):
        try:
            os.remove(f)
            print(f"[Watcher] Deleted raw VOD: {os.path.basename(f)}")
        except OSError:
            pass


def mark_processed(video_id, delete_raw=None):
    queue = _load_queue()
    if video_id in queue["vods"]:
        queue["vods"][video_id]["status"] = "processed"
        queue["vods"][video_id]["processed_at"] = datetime.now().isoformat()
        _save_queue(queue)
    if delete_raw is None:
        delete_raw = not settings.KEEP_RAW_VOD_AFTER_PROCESSING
    if delete_raw:
        _delete_raw(video_id)


def next_vod(skip_ids=()):
    """Returns (video_id, local_path) for the newest eligible VOD, downloading it if needed,
    or (None, None) when there is nothing recent left to do."""
    for _ in range(5):
        video_id = get_next_to_process(skip_ids)
        if not video_id:
            print("[Watcher] Nothing recent left in the queue.")
            return None, None
        queue = _load_queue()
        if queue["vods"][video_id]["status"] == "downloaded":
            matches = [m for m in glob.glob(os.path.join(settings.DOWNLOADS_DIR, f"{video_id}.*")) if not m.endswith(".part")]
            if matches:
                info = queue["vods"][video_id]
                height = info.get("height") or _file_height(matches[0])
                if height and height < settings.VOD_MIN_HEIGHT_WARN and not info.get("redownloaded"):
                    print(f"[Watcher] The saved copy of {video_id} is only {height}p - downloading it again, sharper.")
                    info["redownloaded"] = True
                    info["status"] = "pending"
                    _save_queue(queue)
                    for f in matches:
                        try:
                            os.remove(f)
                        except OSError:
                            pass
                else:
                    return video_id, matches[0]
        try:
            return video_id, download_vod(video_id)
        except Exception as e:
            print(f"[Watcher] Failed to download {video_id} ({e}). Marking failed and trying the next VOD.")
            mark_failed(video_id)
    print("[Watcher] Too many consecutive download failures this run - stopping.")
    return None, None


def get_next_vod_path():
    """Backwards-compatible entry point."""
    scan_for_new_vods()
    return next_vod()[1]


def reset_queue():
    """Wipes the queue file. Use once if you want a completely clean slate."""
    _save_queue({"vods": {}})
    print("[Watcher] Queue cleared.")


if __name__ == "__main__":
    if "--reset-queue" in sys.argv:
        reset_queue()
    elif "--expire" in sys.argv:
        expire_stale()
    else:
        print(get_next_vod_path())
