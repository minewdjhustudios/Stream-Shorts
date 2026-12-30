"""
Looks at the actual picture (the text-only LLM never could):
  * motion in the gameplay panel (is anything on screen changing?)
  * face presence + position in the facecam region
  * layout verification for a whole VOD (is this the CURRENT facecam layout?)
Needs opencv for the face parts (pip install opencv-python-headless). If it is
missing, face checks report "unavailable" and the pipeline carries on with a
loud warning rather than crashing.
"""
import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import framing
from common import decode_gray_frames, decode_gray_full, video_dims, media_duration

import face_tracker
cv2 = face_tracker.cv2
HAVE_CV2 = face_tracker.HAVE_CV2
if cv2 is not None and not HAVE_CV2:
    print("[Visual] WARNING: OpenCV is installed (" + str(getattr(cv2, "__file__", None) or "?") + ") but has no "
          "face detector. OpenCV 5.x removed it. Fix: python -m pip uninstall -y opencv-python-headless "
          "&& python -m pip install \"opencv-python-headless<5\"")


def detect_face(gray):
    """Largest face in an image -> (x, y, w, h) or None. [overhaul 14.1] YuNet / MediaPipe first, Haar last."""
    return face_tracker.detect_face(gray)


# ------------------------------------------------------------------ motion ---
def motion_profile(vod_path, start, end):
    """How much the gameplay panel changes. Returns dict with motion_ratio and
    longest_static_seconds. The panel is the same area the renderer uses, so the
    taskbar clock and the webcam never count as 'gameplay movement'."""
    w, h = video_dims(vod_path)
    plan = framing.game_plan(w, h)
    fps = settings.MOTION_SAMPLE_FPS
    frames = decode_gray_frames(vod_path, start, end, fps, crop=plan["crop"], size=(96, 96))
    if len(frames) < 3:
        return {"motion_ratio": 0.0, "longest_static_seconds": end - start, "samples": len(frames)}
    diffs = np.abs(frames[1:].astype(np.int16) - frames[:-1].astype(np.int16))
    changed = (diffs > settings.MOTION_PIXEL_DELTA).mean(axis=(1, 2)) >= settings.MOTION_CHANGED_FRACTION
    # a change only counts if it is not a single-frame glitch: smooth with a 2-sample window
    active = changed.copy()
    if len(changed) > 2:
        active[1:] = changed[1:] | changed[:-1]
    longest, run = 0, 0
    for a in active:
        run = 0 if a else run + 1
        longest = max(longest, run)
    return {"motion_ratio": float(active.mean()), "longest_static_seconds": longest / fps, "samples": int(len(active))}


# -------------------------------------------------------------------- faces ---
def face_region_for(vod_path, face_video=None):
    """(video_path_to_read_faces_from, region_px). With a separate isolated webcam recording the region is the WHOLE
    webcam frame (native resolution, no overlay compression, overview 12.2); otherwise the calibrated overlay region."""
    if face_video and face_video != vod_path:
        w, h = video_dims(face_video)
        return face_video, (0, 0, w, h)
    w, h = video_dims(vod_path)
    return vod_path, framing.facecam_region_px(w, h)


def face_presence(vod_path, start, end, n_samples=None, face_video=None):
    """Samples frames of the facecam region. Returns presence ratio and the
    median face bbox in ABSOLUTE source pixels (None if never found)."""
    if not HAVE_CV2:
        return {"available": False}
    src, (rx, ry, rw, rh) = face_region_for(vod_path, face_video)
    dur = max(0.5, end - start)
    n = n_samples or max(4, min(14, int(dur * settings.FACE_SAMPLE_FPS)))
    times = [start + dur * (i + 0.5) / n for i in range(n)]
    boxes = []
    for t in times:
        g = decode_gray_full(src, t, crop=(rx, ry, rw, rh))
        b = detect_face(g)
        if b:
            boxes.append((b[0] + rx, b[1] + ry, b[2], b[3]))
    median = None
    if boxes:
        arr = np.array(boxes, dtype=float)
        median = tuple(float(v) for v in np.median(arr, axis=0))
    return {"available": True, "presence": len(boxes) / n, "samples": n, "bbox": median}


# ------------------------------------------------------------ scene templates ---
def _hist(gray_or_rgb_small):
    g = np.asarray(gray_or_rgb_small)
    h, _ = np.histogram(g, bins=32, range=(0, 255))
    h = h.astype(float)
    return h / max(1.0, h.sum())


def _scene_signature(frame_gray):
    """Colour-free signature of a frame: 4x4 grid of 16-bin histograms (layout-aware, cheap, no model)."""
    h, w = frame_gray.shape
    sig = []
    for gy in range(4):
        for gx in range(4):
            cell = frame_gray[gy * h // 4:(gy + 1) * h // 4, gx * w // 4:(gx + 1) * w // 4]
            hist, _ = np.histogram(cell, bins=16, range=(0, 255))
            sig.append(hist / max(1, cell.size))
    return np.concatenate(sig)


def _sig_similarity(a, b):
    """Histogram intersection averaged over the 16 cells (0-1)."""
    a, b = a.reshape(16, 16), b.reshape(16, 16)
    return float(np.minimum(a, b).sum(axis=1).mean())


def save_scene_template(name, frame_gray):
    os.makedirs(settings.SCENE_TEMPLATE_DIR, exist_ok=True)
    sig = _scene_signature(frame_gray)
    path = os.path.join(settings.SCENE_TEMPLATE_DIR, f"{name}.npy")
    np.save(path, sig)
    return path


def load_scene_templates():
    out = {}
    if os.path.isdir(settings.SCENE_TEMPLATE_DIR):
        for f in os.listdir(settings.SCENE_TEMPLATE_DIR):
            if f.endswith(".npy"):
                try:
                    out[os.path.splitext(f)[0]] = np.load(os.path.join(settings.SCENE_TEMPLATE_DIR, f))
                except Exception:
                    pass
    return out


def scene_match(vod_path, start, end, n_frames=5, templates=None):
    """[overhaul 14.6] Compare the clip's frames with the stored scene templates (gameplay / chat / BRB ...).
    Returns {"available","best_name","best_score","gameplay_score","ok","reason","profile"}.
    Templates named gameplay* count as OK; names in SCENE_REJECT_NAMES (or anything else that matches better) reject."""
    templates = templates if templates is not None else load_scene_templates()
    if not settings.SCENE_CHECK_ENABLED or not templates:
        return {"available": False, "ok": True, "reason": "no scene templates calibrated (run facecam_calibrator.py --auto)"}
    frames = decode_gray_frames(vod_path, start, end, max(0.1, n_frames / max(1.0, end - start)), size=(128, 72))
    if len(frames) == 0:
        return {"available": False, "ok": True, "reason": "no frames"}
    per = {}
    for name, tsig in templates.items():
        per[name] = float(np.mean([_sig_similarity(_scene_signature(f), tsig) for f in frames]))
    game = {k: v for k, v in per.items() if k.startswith("gameplay")}
    other = {k: v for k, v in per.items() if not k.startswith("gameplay")}
    best_game = max(game.items(), key=lambda kv: kv[1]) if game else (None, 0.0)
    best_other = max(other.items(), key=lambda kv: kv[1]) if other else (None, 0.0)
    ok, reason = True, "matches the gameplay scene"
    if game and best_game[1] < settings.SCENE_MIN_MATCH:
        ok, reason = False, f"does not look like the gameplay scene (best match {best_game[1]:.2f} < {settings.SCENE_MIN_MATCH})"
    if other and best_other[1] > best_game[1] and any(best_other[0].startswith(n) for n in settings.SCENE_REJECT_NAMES):
        ok, reason = False, f"looks like the '{best_other[0]}' scene ({best_other[1]:.2f}) rather than gameplay ({best_game[1]:.2f})"
    return {"available": True, "ok": ok, "reason": reason, "best_name": best_game[0], "best_score": round(best_game[1], 3),
            "gameplay_score": round(best_game[1], 3), "per_template": {k: round(v, 3) for k, v in per.items()},
            "profile": framing.pick_profile(best_game[0]) if best_game[0] else None}


# ------------------------------------------------------------ motion centroid ---
def motion_centroid_track(vod_path, start, end, crop=None, fps=2, size=(96, 96)):
    """[overhaul 14.7] Where in the gameplay area things are moving: [(t_offset, cx, cy)] as 0-1 fractions of the area."""
    plan_crop = crop or framing.game_plan(*video_dims(vod_path))["crop"]
    frames = decode_gray_frames(vod_path, start, end, fps, crop=plan_crop, size=size)
    out = []
    if len(frames) < 2:
        return out
    ys, xs = np.mgrid[0:size[1], 0:size[0]]
    for i in range(1, len(frames)):
        d = np.abs(frames[i].astype(np.int16) - frames[i - 1].astype(np.int16))
        d = np.where(d > settings.MOTION_PIXEL_DELTA, d, 0).astype(float)
        tot = d.sum()
        if tot < 1:
            out.append((i / fps, None, None))
        else:
            out.append((i / fps, float((d * xs).sum() / tot / size[0]), float((d * ys).sum() / tot / size[1])))
    return out


# ------------------------------------------------------------------- layout ---
def _presence_in(vod_path, times, rect_px):
    """Share of `times` whose crop of `rect_px` contains a face, and the faces (absolute coordinates)."""
    rx, ry, rw, rh = [int(round(v)) for v in rect_px]
    found = []
    for t in times:
        b = detect_face(decode_gray_full(vod_path, t, crop=(rx, ry, rw, rh)))
        if b:
            found.append((b[0] + rx, b[1] + ry, b[2], b[3]))
    return len(found) / max(1, len(times)), found


def _find_elsewhere(vod_path, w, h, dur):
    """[adaptive] Search the WHOLE frame for the webcam (layout_finder). Returns a layout dict (ok True/False)."""
    import layout_finder
    face_h_out, _ = framing.panel_heights()
    aspect = settings.OUTPUT_WIDTH / face_h_out

    def get_frame(t):
        return decode_gray_full(vod_path, t)
    return layout_finder.find_facecam(dur, w, h, get_frame, detect_face, n=settings.LAYOUT_SEARCH_FRAMES, aspect=aspect)


def check_layout(vod_path):
    """Is the webcam where we think it is?  Returns {"ok": bool, "reason": str, ...}.
    [adaptive] Order: (1) your configured layout (facecam_region.json), unchanged behaviour when it matches; (2) layouts that worked on earlier streams
    (config/layout_memory.json); (3) search the whole frame for the webcam. A stream is only refused when NO stable face can be found anywhere.
    When (2) or (3) succeeds the layout is ACTIVATED (framing.activate_layout): every crop, face track and panel for this stream uses it, and the result says
    adapted=True so the run log and the test report show it."""
    framing.activate_layout(None)
    if not settings.LAYOUT_CHECK_ENABLED:
        return {"ok": True, "reason": "layout check disabled"}
    if not HAVE_CV2:
        print("[Layout] WARNING: opencv not installed, cannot verify facecam layout "
              "(pip install opencv-python-headless). Continuing UNVERIFIED.")
        return {"ok": True, "reason": "unverified (opencv missing)", "unverified": True}

    w, h = video_dims(vod_path)
    dur = media_duration(vod_path)
    low_res = h < settings.VOD_MIN_HEIGHT_WARN
    n = settings.LAYOUT_CHECK_FRAMES
    lo, hi = dur * 0.08, dur * 0.92
    times = [lo + (hi - lo) * (i + 0.5) / n for i in range(n)]
    rx, ry, rw, rh = framing.facecam_region_px(w, h)

    presence, in_region = _presence_in(vod_path, times, (rx, ry, rw, rh))
    result = {"presence": round(presence, 2), "samples": n, "low_res": low_res, "frame": [w, h]}
    if presence >= settings.LAYOUT_MIN_FACE_PRESENCE:
        arr = np.array(in_region, dtype=float)
        med = np.median(arr, axis=0)
        result["bbox"] = tuple(float(v) for v in med)
        ref = settings.FACE_REFERENCE
        if ref:
            sx, sy = w / settings.SOURCE_RESOLUTION[0], h / settings.SOURCE_RESOLUTION[1]
            rcx, rcy, rwid = (ref["x"] + ref["w"] / 2) * sx, (ref["y"] + ref["h"] / 2) * sy, ref["w"] * sx
            dx, dy = abs((med[0] + med[2] / 2) - rcx) / rw, abs((med[1] + med[3] / 2) - rcy) / rh
            dsize = abs(med[2] - rwid) / max(1.0, rwid)
            if dx > settings.LAYOUT_CENTER_TOLERANCE or dy > settings.LAYOUT_CENTER_TOLERANCE or dsize > settings.LAYOUT_SIZE_TOLERANCE:
                result.update(ok=False, reason=(f"face is at a different place/size than the calibrated layout "
                                                f"(shift {dx:.0%}/{dy:.0%}, size change {dsize:.0%}) - old or changed overlay."))
            else:
                result.update(ok=True, reason="face matches calibrated layout")
        else:
            result.update(ok=True, reason="face present in the configured facecam region")
        if result["ok"]:
            return result
    else:
        result.update(ok=False, reason=f"face seen in the facecam region in only {presence:.0%} of sampled frames.")

    if not settings.LAYOUT_AUTO_ADAPT:
        return result
    configured_reason = result["reason"]
    print(f"[Layout] The configured webcam spot did not match ({configured_reason}) - looking for your webcam instead...")

    # (2) spots that worked before
    import layout_finder
    mem = layout_finder.LayoutMemory(settings.LAYOUT_MEMORY_FILE)
    for cand in mem.candidates():
        r_px = layout_finder.to_px(cand["region_n"], w, h)
        pres, found = _presence_in(vod_path, times, r_px)
        if pres >= settings.LAYOUT_MIN_FACE_PRESENCE:
            med = np.median(np.array(found, dtype=float), axis=0)
            lay = {"ok": True, "frame": [w, h], "low_res": low_res, "presence": round(pres, 2), "agreement": 1.0, "other_faces": [],
                   "segments": [{"start": 0.0, "end": float(dur), "support": len(found), "region_n": tuple(cand["region_n"]),
                                 "face_n": (med[0] / w, med[1] / h, med[2] / w, med[3] / h)}], "reason": "a webcam position remembered from an earlier stream"}
            framing.activate_layout(lay)
            mem.remember(lay)
            result.update(ok=True, adapted=True, layout=lay, reason=f"AUTO-ADAPTED: webcam found at a spot used on an earlier stream "
                                                                      f"(x={med[0] / w:.0%}, y={med[1] / h:.0%} of the frame); the configured spot did not match")
            return result

    # (3) the whole frame
    lay = _find_elsewhere(vod_path, w, h, dur)
    if lay["ok"]:
        framing.activate_layout(lay)
        mem.remember(lay)
        segs = lay["segments"]
        where = "; ".join(f"{s['start']:.0f}-{s['end']:.0f}s at x={s['face_n'][0]:.0%}, y={s['face_n'][1]:.0%}, {s['face_n'][2] * w:.0f}px wide" for s in segs)
        result.update(ok=True, adapted=True, layout=lay, reason=f"AUTO-ADAPTED: found your webcam ({where}) - {lay['reason']}. "
                                                                  f"To make this the default run facecam_calibrator.py --auto on a current VOD.")
        return result
    result.update(ok=False, reason=f"{configured_reason} And no stable webcam could be found anywhere in the frame: {lay['reason']}.")
    return result


# ------------------------------------------------------- calibration helper ---
def detect_static_edges(vod_path, n_frames=24):
    """Finds rows at the top/bottom (and columns at left/right) of the frame that
    barely change across the whole VOD - taskbar, browser chrome. Returns insets
    in SOURCE_RESOLUTION pixels, capped so a plain page background cannot eat the game."""
    w, h = video_dims(vod_path)
    dur = media_duration(vod_path)
    frames = []
    for i in range(n_frames):
        t = dur * (0.05 + 0.9 * i / max(1, n_frames - 1))
        g = decode_gray_full(vod_path, t)
        if g is not None:
            frames.append(g.astype(np.float32))
    if len(frames) < 6:
        return None
    stack = np.stack(frames)
    row_std = stack.std(axis=0).mean(axis=1)         # per-row variation across time
    thr = 2.0
    cap = int(h * 0.12)
    bottom = 0
    while bottom < cap and row_std[h - 1 - bottom] < thr:
        bottom += 1
    top = 0
    while top < cap and row_std[top] < thr:
        top += 1
    sy = settings.SOURCE_RESOLUTION[1] / h
    return {"top": int(top * sy), "bottom": int(bottom * sy)}
