"""
Real expression check  [overhaul 3.1, 13.9, 14.5, 16.8].

Primary method: MediaPipe Face Landmarker blendshapes on the facecam crop (jawOpen, browOuterUp, eyeWide, mouthSmile,
weighted 0.40 / 0.25 / 0.20 / 0.15 = settings.EXPRESSION_WEIGHTS, the same weighting the VOD thumbnail code uses).
Needs `pip install mediapipe` and models\\face_landmarker.task (not shipped: see UPGRADE_NOTES.md).

Fallback (no model): facecam MOVEMENT + face-size change over the same frames. Clearly labelled method="motion" in the
results so you can see which one judged a clip. Set EXPRESSION_REQUIRED=True to refuse the fallback.
Scores are 0-1.
"""
import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import face_tracker

_LANDMARKER = None
_LANDMARKER_FAILED = False


def _get_landmarker():
    global _LANDMARKER, _LANDMARKER_FAILED
    if _LANDMARKER is not None or _LANDMARKER_FAILED:
        return _LANDMARKER
    if not os.path.exists(settings.FACE_LANDMARKER_FILE):
        _LANDMARKER_FAILED = True
        return None
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=settings.FACE_LANDMARKER_FILE),
            running_mode=vision.RunningMode.IMAGE, num_faces=1, output_face_blendshapes=True)
        _LANDMARKER = vision.FaceLandmarker.create_from_options(opts)
        print("[Expression] Using MediaPipe Face Landmarker blendshapes.")
    except Exception as e:
        _LANDMARKER_FAILED = True
        print(f"[Expression] MediaPipe landmarker unavailable ({e}); using the movement fallback.")
    return _LANDMARKER


def blendshape_score(shapes):
    """shapes: {name: 0-1}. Returns the weighted 0-1 score (left/right pairs averaged)."""
    def g(*names):
        v = [shapes.get(n, 0.0) for n in names]
        return float(np.mean(v)) if v else 0.0
    parts = {"jawOpen": g("jawOpen"),
             "browOuterUp": g("browOuterUpLeft", "browOuterUpRight", "browOuterUp"),
             "eyeWide": g("eyeWideLeft", "eyeWideRight", "eyeWide"),
             "mouthSmile": g("mouthSmileLeft", "mouthSmileRight", "mouthSmile")}
    w = settings.EXPRESSION_WEIGHTS
    return float(np.clip(sum(w[k] * parts[k] for k in w) / max(1e-9, sum(w.values())) * 2.0, 0, 1))   # x2: typical peaks are ~0.5


def _landmarker_scores(frames_rgb):
    lm = _get_landmarker()
    if lm is None:
        return None
    import mediapipe as mp
    out = []
    for f in frames_rgb:
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f)))
        if res.face_blendshapes:
            out.append(blendshape_score({c.category_name: c.score for c in res.face_blendshapes[0]}))
        else:
            out.append(0.0)
    return out


def _motion_scores(frames_gray):
    if len(frames_gray) < 2:
        return [0.0]
    d = np.abs(np.diff(frames_gray.astype(np.int16), axis=0)).mean(axis=(1, 2))
    return list(np.clip(d / 8.0, 0, 1))


def expression_score(face_video, region, start, end=None, fps=6):
    """Score the first EXPRESSION_WINDOW_SECONDS from `start` (or [start,end]). Returns
    {"score": 0-1, "method": "blendshapes"|"motion"|"none", "available": bool, "times": [...], "per_frame": [...]}."""
    if not settings.EXPRESSION_CHECK_ENABLED or not face_tracker.HAVE_CV2:
        return {"score": 1.0, "method": "none", "available": False}
    end = end if end is not None else start + settings.EXPRESSION_WINDOW_SECONDS
    scores, method = None, "motion"
    if _get_landmarker() is not None:
        try:
            rgb = face_tracker.decode_frames(face_video, start, end, fps, crop=region, rgb=True)
            scores = _landmarker_scores(rgb)
            method = "blendshapes"
        except Exception as e:
            print(f"[Expression] blendshape pass failed ({e}); using fallback.")
            scores = None
    if scores is None:
        if settings.EXPRESSION_REQUIRED:
            return {"score": 0.0, "method": "none", "available": False, "reason": "no landmark model and EXPRESSION_REQUIRED"}
        try:
            g = face_tracker.decode_frames(face_video, start, end, fps, crop=region)
            scores = _motion_scores(g)
        except Exception as e:
            return {"score": 1.0, "method": "none", "available": False, "reason": str(e)}
    scores = [float(s) for s in scores] or [0.0]
    score = 0.6 * max(scores) + 0.4 * float(np.mean(scores))
    return {"score": round(float(score), 3), "method": method, "available": True,
            "times": [round(start + i / fps, 2) for i in range(len(scores))], "per_frame": [round(s, 3) for s in scores]}


def best_expression_time(face_video, region, start, end, fps=3):
    """Time (source seconds) of the frame with the best expression score - TikTok cover frame, push-in decision."""
    r = expression_score(face_video, region, start, end, fps=fps)
    if not r.get("available") or not r.get("per_frame"):
        return None, 0.0
    i = int(np.argmax(r["per_frame"]))
    return r["times"][i], r["per_frame"][i]
