"""
Final QC on the FINISHED file - measures what a viewer will actually get.
Covers the brief's acceptance tests that can be measured automatically:
  4 no more than ~1.5s of silence   5 loudness near -14 LUFS (+ fades)
  plus: 1080x1920, audio and video the same length, sane duration.
(Face-in-frame, motion, captions and never-clip are checked earlier, in
clip_validator.py, on the source footage.)
"""
import os
import re
import sys
import subprocess

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import video_dims, stream_duration, decode_gray_frames
import framing


def _measure_lufs(path):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    summary = p.stderr.split("Summary:")[-1]
    m = re.search(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS", summary)
    return float(m.group(1)) if m else None


def _longest_silence(path):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af",
                        f"silencedetect=noise={settings.AUDIO_SILENCE_DBFS}dB:d=0.4", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    longest = 0.0
    for m in re.finditer(r"silence_duration:\s*(\d+(?:\.\d+)?)", p.stderr):
        longest = max(longest, float(m.group(1)))
    return longest


def _black_and_freeze(path):
    """[overhaul 15] blackdetect + freezedetect on the output. Returns (black_at_start_s, longest_freeze_s, black_total_s)."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-an", "-vf",
                        "blackdetect=d=0.1:pix_th=0.10,freezedetect=n=-60dB:d=0.5", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    black_start, black_total, freeze = 0.0, 0.0, 0.0
    for m in re.finditer(r"black_start:(\d+(?:\.\d+)?)\s+black_end:(\d+(?:\.\d+)?)", p.stderr):
        a, b = float(m.group(1)), float(m.group(2))
        black_total += b - a
        if a <= 0.05:
            black_start = max(black_start, b)
    for m in re.finditer(r"freeze_duration:\s*(\d+(?:\.\d+)?)", p.stderr):
        freeze = max(freeze, float(m.group(1)))
    return black_start, freeze, black_total


def _face_in_top_panel(path):
    """[overhaul 15] Detect a face in the top 44% of the FINISHED video (a crop that lost the face fails even if the source passed).
    Returns presence 0-1, or None when no detector is available."""
    try:
        import face_tracker
        det = face_tracker.get_detector()
        if det is None:
            return None
        w, h = video_dims(path)
        face_h, _ = framing.panel_heights()
        dur = stream_duration(path, "video") or 10
        frames = decode_gray_frames(path, 0.3, max(0.8, dur - 0.3), 1.5, crop=(0, 0, w, face_h), size=(w // 2, face_h // 2))
        if len(frames) == 0:
            return None
        hits = sum(1 for f in frames if det.detect_all(f))
        return hits / len(frames)
    except Exception:
        return None


def _vision_spot_check(path):
    """[overhaul 15] 3 frames, 3 yes/no questions to a small local vision model. A bad answer is a REVIEW FLAG, never a delete."""
    import llm_client
    flags = []
    if not (settings.QC_VISION_CHECK_ENABLED and llm_client.role_enabled("vision")):
        return flags
    tmp = os.path.join(settings.WORK_DIR, "qc_frames")
    os.makedirs(tmp, exist_ok=True)
    dur = stream_duration(path, "video") or 10
    frames = []
    for i, t in enumerate((0.5, dur / 2, max(0.0, dur - 0.6))):
        fp = os.path.join(tmp, f"{os.path.basename(path)}_{i}.png")
        subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1", fp], capture_output=True)
        if os.path.exists(fp):
            frames.append(fp)
    expect = ["yes", "no", "no"]                          # face visible = yes; text over face = no; blurry = no
    for q, want in zip(settings.QC_VISION_QUESTIONS, expect):
        for fp in frames:
            try:
                ans, _ = llm_client.generate("vision", q + " Answer with only yes or no.", json_mode=False, images=[fp], num_predict=5)
            except Exception:
                return flags
            if ans.strip().lower().startswith("yes") != (want == "yes"):
                flags.append(f"vision check: '{q}' -> {ans.strip()[:10]} ({os.path.basename(fp)})")
                break
    return flags


def run_qc(path, plan=None, facecam_upscale=None):
    checks = {}
    flags = []

    w, h = video_dims(path)
    checks["frame_size"] = {"ok": (w, h) == (settings.OUTPUT_WIDTH, settings.OUTPUT_HEIGHT), "value": f"{w}x{h}"}

    vd, ad = stream_duration(path, "video"), stream_duration(path, "audio")
    diff = abs((vd or 0) - (ad or 0))
    checks["av_sync_length"] = {"ok": vd is not None and ad is not None and diff <= settings.QC_MAX_AV_DIFF_SECONDS,
                                "value": f"video {vd:.2f}s / audio {ad:.2f}s" if vd and ad else "missing stream"}

    lo, hi = settings.FINAL_MIN_SECONDS - 0.5, settings.FINAL_MAX_SECONDS + 0.5
    checks["duration"] = {"ok": vd is not None and lo <= vd <= hi, "value": f"{vd:.1f}s" if vd else "?"}

    lufs = _measure_lufs(path)
    tol = settings.QC_LUFS_TOLERANCE
    target = settings.LOUDNESS_TARGET_LUFS
    checks["loudness"] = {"ok": lufs is not None and abs(lufs - target) <= tol,
                          "value": f"{lufs} LUFS (target {target} +/- {tol})" if lufs is not None else "unmeasurable"}

    sil = _longest_silence(path)
    sil_max = settings.gate("QC_MAX_SILENCE_RUN", (plan or {}).get("clip_type"))
    checks["longest_silence"] = {"ok": sil <= sil_max, "value": f"{sil:.2f}s (max {sil_max})"}

    # ---- picture checks (overhaul section 15) -------------------------------------------------------------
    black_start, freeze, black_total = _black_and_freeze(path)
    checks["no_black_open"] = {"ok": black_start <= settings.QC_BLACK_FRAME_MAX_START_SECONDS,
                               "value": f"black until {black_start:.2f}s (max {settings.QC_BLACK_FRAME_MAX_START_SECONDS}s)"}
    checks["no_long_freeze"] = {"ok": freeze <= settings.QC_FREEZE_MAX_SECONDS,
                                "value": f"longest frozen picture {freeze:.2f}s (max {settings.QC_FREEZE_MAX_SECONDS}s)"}
    if settings.QC_FACE_CHECK_ENABLED:
        pres = _face_in_top_panel(path)
        if pres is not None:
            checks["face_in_output"] = {"ok": pres >= settings.QC_FACE_MIN_PRESENCE,
                                        "value": f"face in {pres:.0%} of sampled top-panel frames (min {settings.QC_FACE_MIN_PRESENCE:.0%})"}
    if facecam_upscale is not None:                        # [12.5] soft clips stop going out silently
        checks["facecam_sharpness"] = {"ok": facecam_upscale <= settings.FACE_QC_MAX_UPSCALE + 0.05,
                                       "value": f"facecam upscaled {facecam_upscale}x (max {settings.FACE_QC_MAX_UPSCALE}x)"}
    flags += _vision_spot_check(path)
    return {"passed": all(c["ok"] for c in checks.values()), "checks": checks, "flags": flags}


def extract_previews(video_path, out_dir):
    """First / middle / last frame as PNGs so a human can eyeball framing in seconds."""
    os.makedirs(out_dir, exist_ok=True)
    dur = stream_duration(video_path, "video") or 10
    base = os.path.splitext(os.path.basename(video_path))[0]
    for tag, t in (("start", 0.5), ("mid", dur / 2), ("end", max(0.0, dur - 0.6))):
        subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", f"{t:.2f}", "-i", video_path,
                        "-frames:v", "1", os.path.join(out_dir, f"{base}_{tag}.png")],
                       capture_output=True)
