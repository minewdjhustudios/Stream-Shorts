"""
Where the footage comes from  [overhaul section 12].

Preferred: YOUR OBS RECORDING, not the YouTube copy.
  * skips YouTube's transcode (and our own sanitize re-encode) - two lossy generations gone, the largest visible gain
  * the 14-day age cap is irrelevant and you can clip the moment the stream ends (orchestrator --recording PATH)
  * an isolated webcam file (OBS "Source Record" plugin) gives a native-resolution face panel
  * the mic on its own audio track gives better Whisper accuracy, dead-air detection game audio cannot mask, denoise/EQ/ducking

OBS settings (once): Settings > Output > Advanced > Recording: Audio Tracks 1 (mic) + 2 (game) [+ 3 Discord]; format mkv or mp4.
Source Record plugin: record the webcam source to the same folder, same start. Set OBS_RECORDING_DIR in settings.py.

If no usable recording exists the pipeline falls back to the YouTube VOD (stream_watcher), unchanged.
"""
import os
import sys
import glob
import subprocess
from datetime import datetime, timedelta, timezone

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import read_json, write_json, media_duration, audio_stream_count, video_dims

_STATE = os.path.join(settings.CONFIG_DIR, "obs_processed.json")


def _processed():
    return read_json(_STATE, {"files": {}}) or {"files": {}}


def mark_obs_processed(path):
    st = _processed()
    st["files"][os.path.abspath(path)] = {"mtime": os.path.getmtime(path), "done": datetime.now().isoformat(timespec="seconds")}
    write_json(_STATE, st)


def find_obs_recordings():
    """Finished, recent, long-enough, not-yet-processed recordings - newest first. Isolated webcam files are not returned."""
    d = settings.OBS_RECORDING_DIR
    if not (settings.USE_OBS_RECORDING and d and os.path.isdir(d)):
        return []
    done = _processed()["files"]
    now = datetime.now().timestamp()
    out = []
    for f in glob.glob(os.path.join(d, "*")):
        ext = os.path.splitext(f)[1].lower()
        if ext not in settings.OBS_RECORDING_EXTENSIONS or _is_webcam_file(f):
            continue
        try:
            mt = os.path.getmtime(f)
        except OSError:
            continue
        if now - mt < settings.OBS_RECORDING_MIN_AGE_SECONDS:
            continue                                                  # still being written
        if now - mt > settings.OBS_RECORDING_MAX_AGE_DAYS * 86400:
            continue
        if os.path.abspath(f) in done and abs(done[os.path.abspath(f)].get("mtime", 0) - mt) < 1:
            continue
        try:
            if media_duration(f) < settings.MIN_VOD_MINUTES * 60:
                continue
        except Exception:
            continue
        out.append((mt, f))
    return [f for _, f in sorted(out, reverse=True)]


def _is_webcam_file(path):
    low = os.path.basename(path).lower()
    return "webcam" in low and "source" not in low or low.endswith(("_webcam.mkv", "_webcam.mp4")) or "webcam" in low


def find_webcam_file(recording_path):
    stem = os.path.splitext(os.path.basename(recording_path))[0]
    dirs = [os.path.dirname(recording_path)] + ([settings.OBS_WEBCAM_SOURCE_DIR] if settings.OBS_WEBCAM_SOURCE_DIR else [])
    for d in dirs:
        for pat in settings.OBS_WEBCAM_SOURCE_GLOB:
            for f in sorted(glob.glob(os.path.join(d, pat.format(stem=stem) + "*"))):
                if os.path.abspath(f) != os.path.abspath(recording_path) and os.path.splitext(f)[1].lower() in settings.OBS_RECORDING_EXTENSIONS:
                    return f
    return None


def _remux_to_mp4(path):
    """Lossless container change (-c copy) so every later step reads an ordinary mp4. Falls back to the original on any problem."""
    if not (settings.OBS_REMUX_MKV_TO_MP4 and path.lower().endswith((".mkv", ".ts", ".flv"))):
        return path
    os.makedirs(settings.DOWNLOADS_DIR, exist_ok=True)
    out = os.path.join(settings.DOWNLOADS_DIR, os.path.splitext(os.path.basename(path))[0] + ".mp4")
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(path):
        return out
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-fflags", "+genpts", "-i", path, "-map", "0:v:0", "-map", "0:a?",
                        "-c", "copy", "-movflags", "+faststart", out], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not os.path.exists(out):
        print("[Source] Remux to mp4 failed; reading the original container directly.")
        return path
    return out


def match_youtube_id(recording_path):
    """Which queued YouTube VOD is this recording? (same stream: start within ~12 h). Gives chat replay + description links."""
    try:
        q = read_json(settings.QUEUE_FILE, {"vods": {}})["vods"]
        rec_t = datetime.fromtimestamp(os.path.getmtime(recording_path) - media_duration(recording_path), tz=timezone.utc)
        best, best_dt = None, timedelta(hours=12)
        for vid, info in q.items():
            if not info.get("date"):
                continue
            dt = abs(datetime.fromisoformat(info["date"]) - rec_t)
            if dt < best_dt:
                best, best_dt = vid, dt
        return best
    except Exception:
        return None


def build_obs_source(recording_path, webcam_path=None):
    """Source description for clip_renderer.make_source()."""
    video = _remux_to_mp4(recording_path)
    n_audio = audio_stream_count(video)
    mic = settings.OBS_MIC_AUDIO_TRACK - 1 if (settings.OBS_MIC_AUDIO_TRACK and n_audio >= settings.OBS_MIC_AUDIO_TRACK and n_audio >= 2) else None
    game = (settings.OBS_GAME_AUDIO_TRACK - 1) if (mic is not None and settings.OBS_GAME_AUDIO_TRACK
                                                   and n_audio >= settings.OBS_GAME_AUDIO_TRACK) else None
    discord = (settings.OBS_DISCORD_AUDIO_TRACK - 1) if (mic is not None and settings.OBS_DISCORD_AUDIO_TRACK
                                                         and n_audio >= settings.OBS_DISCORD_AUDIO_TRACK) else None
    cam = webcam_path or find_webcam_file(recording_path)
    if cam and _is_same_timeline_unknown(video, cam):
        print("[Source] WARNING: the webcam file's length differs from the recording by more than 2 s; ignoring it (timelines must match).")
        cam = None
    vid = match_youtube_id(recording_path)
    print(f"[Source] OBS recording {os.path.basename(recording_path)}: {n_audio} audio track(s), "
          f"mic={'track ' + str(mic + 1) if mic is not None else 'mixed only'}, webcam file={'yes' if cam else 'no (overlay crop)'}, "
          f"YouTube match={vid or 'none'}")
    return {"video": video, "face_video": cam, "mic_track": mic, "game_track": game, "discord_track": discord, "kind": "obs",
            "video_id": vid or "obs_" + os.path.splitext(os.path.basename(recording_path))[0], "youtube_id": vid,
            "recording_path": recording_path}


def _is_same_timeline_unknown(video, cam):
    try:
        return abs(media_duration(video) - media_duration(cam)) > 2.0
    except Exception:
        return True
