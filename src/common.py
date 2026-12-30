"""
Shared helpers used by more than one module: path setup, JSON IO,
ffmpeg/ffprobe wrappers, transcript loading (with glossary correction),
and small text utilities. ASCII-only output so a Windows cp1252 console
or a Task Scheduler log can never crash on a print().
"""
import os
import sys
import json
import re
import subprocess
import tempfile

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings  # noqa: E402


# ---------------------------------------------------------------- JSON IO ---
def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    """Atomic write: a crash mid-write can never leave a half-written queue."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


# ----------------------------------------------------------- ffmpeg helpers ---
def run(cmd, check=True, capture=True):
    return subprocess.run(cmd, check=check, capture_output=capture, text=True,
                          encoding="utf-8", errors="replace")


def ffprobe_info(path):
    out = run(["ffprobe", "-v", "error", "-show_entries",
               "format=duration:stream=codec_type,width,height,duration,r_frame_rate",
               "-of", "json", path]).stdout
    return json.loads(out)


def probe_streams(path):
    """List of stream dicts (index, codec_type, codec_name, r_frame_rate, channels, tags) via ffprobe."""
    out = run(["ffprobe", "-v", "error", "-show_entries",
               "stream=index,codec_type,codec_name,r_frame_rate,avg_frame_rate,channels,width,height:stream_tags=title,language",
               "-of", "json", path]).stdout
    return json.loads(out).get("streams", [])


def audio_stream_count(path):
    return sum(1 for s in probe_streams(path) if s.get("codec_type") == "audio")


def _frac(txt):
    try:
        a, b = str(txt).split("/")
        return float(a) / float(b) if float(b) else 0.0
    except Exception:
        try:
            return float(txt)
        except Exception:
            return 0.0


def source_fps(path):
    """Average frame rate of the first video stream (0.0 if unknown)."""
    for s in probe_streams(path):
        if s.get("codec_type") == "video":
            return _frac(s.get("avg_frame_rate")) or _frac(s.get("r_frame_rate"))
    return 0.0


def choose_output_fps(path=None, src_fps=None):
    """[overhaul 12.6] 60 fps source -> 60 fps Short, anything else -> 30. FRAME_QUANTUM follows from this."""
    if not settings.OUTPUT_FPS_MATCH_SOURCE:
        return int(settings.OUTPUT_FPS)
    f = src_fps if src_fps is not None else (source_fps(path) if path else 0.0)
    allowed = sorted(settings.OUTPUT_FPS_ALLOWED)
    if f >= 50 and max(allowed) >= 60 and settings.OUTPUT_FPS_MAX >= 60:
        return 60
    return min(allowed) if allowed else int(settings.OUTPUT_FPS)


def extract_audio_track(path, track_index_0based, out_wav, sr=None):
    """Writes one audio stream of a multi-track recording to a mono wav (for Whisper / analysis)."""
    sr = sr or settings.AUDIO_SAMPLE_RATE
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-i", path, "-map", f"0:a:{int(track_index_0based)}",
           "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", out_wav]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_wav


def video_dims(path):
    for s in ffprobe_info(path)["streams"]:
        if s.get("codec_type") == "video":
            return int(s["width"]), int(s["height"])
    raise RuntimeError(f"No video stream in {path}")


def media_duration(path):
    info = ffprobe_info(path)
    try:
        return float(info["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        return max(float(s.get("duration", 0) or 0) for s in info["streams"])


def stream_duration(path, kind):
    for s in ffprobe_info(path)["streams"]:
        if s.get("codec_type") == kind and s.get("duration"):
            return float(s["duration"])
    return None


def decode_audio(path, start=None, end=None, sr=None, track=None):
    """Mono float32 samples via ffmpeg (no librosa/soundfile dependency).
    track = 0-based audio stream index to read (e.g. the mic-only track); None = default mix."""
    sr = sr or settings.AUDIO_SAMPLE_RATE
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if end is not None and start is not None:
        cmd += ["-t", f"{max(0.05, end - start):.3f}"]
    cmd += ["-i", path]
    if track is not None:
        cmd += ["-map", f"0:a:{int(track)}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def decode_gray_frames(path, start, end, fps, crop=None, size=(64, 64)):
    """Returns an array (N, h, w) of uint8 gray frames. crop = (x, y, w, h) in
    source pixels, applied before scaling to `size`."""
    vf = []
    if crop:
        x, y, w, h = [int(round(v)) for v in crop]
        vf.append(f"crop={w}:{h}:{x}:{y}")
    vf.append(f"fps={fps}")
    vf.append(f"scale={size[0]}:{size[1]}:flags=area")
    vf.append("format=gray")
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{max(0.1, end - start):.3f}",
           "-i", path, "-an", "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (size[0] * size[1])
    if n == 0:
        return np.zeros((0, size[1], size[0]), dtype=np.uint8)
    return np.frombuffer(raw[: n * size[0] * size[1]], dtype=np.uint8).reshape(n, size[1], size[0])


def decode_gray_full(path, t, crop=None):
    """One full-resolution gray frame at time t (for face detection)."""
    vf = []
    if crop:
        x, y, w, h = [int(round(v)) for v in crop]
        vf.append(f"crop={w}:{h}:{x}:{y}")
    vf.append("format=gray")
    w, h = (int(round(crop[2])), int(round(crop[3]))) if crop else video_dims(path)
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1", "-an",
           "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    if len(raw) < w * h:
        return None
    return np.frombuffer(raw[: w * h], dtype=np.uint8).reshape(h, w)


def ff_escape_path(p):
    """Path -> text safe inside an ffmpeg filter option (Windows drive colons etc)."""
    return p.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


# ------------------------------------------------------------- text helpers ---
def norm_token(w):
    return re.sub(r"[^a-z0-9']", "", (w or "").lower())


def is_sentence_end(word):
    return bool(re.search(r"[.!?][\"')\]]*$", (word or "").strip()))


# --------------------------------------------------------------- transcripts ---
def load_transcript(path):
    """Loads a transcript JSON and applies the glossary correction (idempotent),
    so old cached transcripts also get the right spellings."""
    from glossary import correct_transcript
    with open(path, "r", encoding="utf-8") as f:
        transcript = json.load(f)
    return correct_transcript(transcript)


def flat_words(transcript):
    words = [w for seg in transcript for w in seg.get("words", [])]
    words.sort(key=lambda w: w["start"])
    return words


def words_in(words, start, end):
    return [w for w in words if w["end"] > start and w["start"] < end]


def text_in(words, start, end):
    return " ".join(w["word"] for w in words_in(words, start, end))
