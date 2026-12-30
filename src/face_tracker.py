"""
Face detection + tracking for the facecam panel  [overhaul section 14].

  * detector   YuNet (cv2.FaceDetectorYN, ONNX) -> MediaPipe face detection -> Haar cascade (last resort, frontal only).
               Copes with angles, glasses and partial faces; Haar is kept only so nothing breaks without the model files.
  * tracking   ~4 samples/s across the clip; outliers (>35% jump between neighbours) dropped; gaps interpolated;
               last position held if the face is lost < 1 s; more than 2 s lost = reject the clip.
  * camera     smooth_track(): a camera operator, not a shake machine - a dead band (hold still while the face stays inside
               the central 10% of the window) and easing outside it. The window SIZE never changes (no zoom pumping).
  * output     per-keyframe crop positions in TIMELINE time, written as a sendcmd file that drives ffmpeg's crop x/y.

6-DoF head pose / Kalman / YOLO HUD / Real-ESRGAN are deliberately NOT built (the audit marks them Skip): this module is the
"simple smoothing filter on face boxes" the audit recommends instead.
"""
import os
import sys
import subprocess
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import video_dims

try:
    import cv2
    HAVE_CV2 = hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")
except Exception:  # pragma: no cover
    cv2 = None
    HAVE_CV2 = False

_DETECTOR = None


# ------------------------------------------------------------------ detectors ---
class _YuNet:
    name = "yunet"

    def __init__(self, path):
        self.det = cv2.FaceDetectorYN.create(path, "", (320, 320), 0.7, 0.3, 5000)

    def detect_all(self, img):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img)
        out = []
        for f in (faces if faces is not None else []):
            x, y, fw, fh = [float(v) for v in f[:4]]
            x0, y0 = max(0.0, x), max(0.0, y)
            out.append((x0, y0, min(fw, w - x0), min(fh, h - y0), float(f[-1]),
                        {"eyes": [(float(f[4]), float(f[5])), (float(f[6]), float(f[7]))]}))
        return out


class _MediaPipe:
    name = "mediapipe"

    def __init__(self):
        import mediapipe as mp
        self.det = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.6)

    def detect_all(self, img):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        res = self.det.process(img)
        out = []
        for d in (res.detections or []):
            b = d.location_data.relative_bounding_box
            x, y, fw, fh = b.xmin * w, b.ymin * h, b.width * w, b.height * h
            x0, y0 = max(0.0, x), max(0.0, y)
            out.append((x0, y0, min(fw, w - x0), min(fh, h - y0), float(d.score[0]), {}))
        return out


class _Haar:
    name = "haar"

    def __init__(self):
        self.cascades = []
        for n in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
            c = cv2.CascadeClassifier(cv2.data.haarcascades + n)
            if not c.empty():
                self.cascades.append(c)

    def detect_all(self, img):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        gray = cv2.equalizeHist(gray)
        min_side = max(24, int(min(w, h) * 0.10))
        for c in self.cascades:
            found = c.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(min_side, min_side))
            if len(found):
                return [(float(x), float(y), float(fw), float(fh), 1.0, {}) for (x, y, fw, fh) in found]
        return []


def get_detector():
    """Best detector available (cached). None if OpenCV itself is missing."""
    global _DETECTOR
    if _DETECTOR is not None:
        return _DETECTOR
    if not HAVE_CV2:
        return None
    choice = settings.FACE_DETECTOR
    if choice in ("auto", "yunet") and hasattr(cv2, "FaceDetectorYN") and os.path.exists(settings.YUNET_MODEL_FILE):
        try:
            _DETECTOR = _YuNet(settings.YUNET_MODEL_FILE)
            print("[Faces] Using the YuNet face detector.")
            return _DETECTOR
        except Exception as e:
            print(f"[Faces] YuNet failed to load ({e}).")
    if choice in ("auto", "mediapipe"):
        try:
            _DETECTOR = _MediaPipe()
            print("[Faces] Using the MediaPipe face detector.")
            return _DETECTOR
        except Exception:
            pass
    _DETECTOR = _Haar()
    if choice == "auto":
        print("[Faces] Using the Haar cascade (frontal faces only). For turned/looking-down faces download "
              "face_detection_yunet_2023mar.onnx into models\\ (see UPGRADE_NOTES.md).")
    return _DETECTOR


def set_detector(det):
    """Tests inject a stub detector here."""
    global _DETECTOR
    _DETECTOR = det


def detect_face(img):
    """Largest face -> (x, y, w, h) or None (same contract the old Haar-only function had)."""
    det = get_detector()
    if det is None or img is None or getattr(img, "size", 0) == 0:
        return None
    faces = det.detect_all(img)
    if not faces:
        return None
    f = max(faces, key=lambda f: f[2] * f[3])
    return (int(f[0]), int(f[1]), int(f[2]), int(f[3]))


# ------------------------------------------------------------------- decoding ---
def decode_frames(path, start, end, fps, crop=None, rgb=False):
    """Native-resolution frames of `crop` (x,y,w,h) as an array (N,h,w[,3]) - gray by default."""
    vw, vh = video_dims(path)
    if crop:
        x, y, w, h = [int(round(v)) for v in crop]
    else:
        x, y, w, h = 0, 0, vw, vh
    w, h = w - (w % 2), h - (h % 2)
    vf = [f"crop={w}:{h}:{x}:{y}", f"fps={fps}"]
    pix = "rgb24" if rgb else "gray"
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{max(0.1, end - start):.3f}", "-i", path, "-an",
           "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", pix, "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    ch = 3 if rgb else 1
    n = len(raw) // (w * h * ch)
    if n == 0:
        return np.zeros((0, h, w, 3) if rgb else (0, h, w), dtype=np.uint8)
    arr = np.frombuffer(raw[: n * w * h * ch], dtype=np.uint8)
    return arr.reshape((n, h, w, 3) if rgb else (n, h, w))


# ------------------------------------------------------------------ tracking ---
def sample_faces(face_video, region, pieces, fps=None, detector=None):
    """pieces = [(src_start, src_end, tl_start)]. Returns (samples, meta): samples = [(tl_time, src_time, bbox|None, all_faces)].
    bbox is ABSOLUTE source px (region offset added)."""
    fps = fps or settings.FACE_TRACK_FPS
    det = detector or get_detector()
    rx, ry, rw, rh = region
    samples = []
    for ss, se, tls in pieces:
        frames = decode_frames(face_video, ss, se, fps, crop=(rx, ry, rw, rh))
        for i, g in enumerate(frames):
            t_off = i / fps
            faces = det.detect_all(g) if det is not None else []
            best = max(faces, key=lambda f: f[2] * f[3]) if faces else None
            bbox = (best[0] + rx, best[1] + ry, best[2], best[3]) if best else None
            allf = [(f[0] + rx, f[1] + ry, f[2], f[3]) for f in faces]
            samples.append((tls + t_off, ss + t_off, bbox, allf))
    return samples


def clean_track(samples, fps=None):
    """Outlier drop -> hold/interpolate. Returns dict(boxes=[bbox|None per sample], lost_seconds, presence, longest_lost)."""
    fps = fps or settings.FACE_TRACK_FPS
    boxes = [s[2] for s in samples]
    n = len(boxes)
    jump = settings.FACE_TRACK_OUTLIER_JUMP
    arr = np.array([b if b else (np.nan,) * 4 for b in boxes], float).reshape(n, 4) if n else np.zeros((0, 4))
    # outlier drop: compare each sample against the median of its neighbours (+-2)
    for i in range(n):
        if np.isnan(arr[i, 0]):
            continue
        lo, hi = max(0, i - 2), min(n, i + 3)
        nb = np.array([arr[k] for k in range(lo, hi) if k != i and not np.isnan(arr[k, 0])])
        if len(nb) < 2:
            continue
        med = np.median(nb, axis=0)
        size = max(1.0, med[2])
        pos_jump = np.hypot((arr[i, 0] + arr[i, 2] / 2) - (med[0] + med[2] / 2), (arr[i, 1] + arr[i, 3] / 2) - (med[1] + med[3] / 2)) / size
        size_jump = abs(arr[i, 2] - med[2]) / size
        if pos_jump > jump * 2 or size_jump > jump:
            arr[i] = np.nan
    present = ~np.isnan(arr[:, 0]) if n else np.zeros(0, bool)
    # longest lost run
    longest, run = 0, 0
    for p in present:
        run = 0 if p else run + 1
        longest = max(longest, run)
    longest_s = longest / fps
    out = arr.copy()
    if present.any():
        idx = np.arange(n)
        for k in range(4):
            out[:, k] = np.interp(idx, idx[present], arr[present, k])          # gaps interpolated, ends held
    return {"boxes": [tuple(r) if present.any() else None for r in out], "present": present,
            "presence": float(present.mean()) if n else 0.0, "longest_lost_seconds": longest_s,
            "reject": (longest_s > settings.FACE_TRACK_REJECT_LOST_SECONDS) or not present.any()}


def smooth_track(centers, win_w, win_h, deadband=None, alpha=None):
    """centers: one (cx, cy) or None per sample. Returns [(cx, cy)] of a camera that holds still inside the dead band and
    eases toward the face outside it. None if the face was never seen."""
    deadband = settings.FACE_TRACK_DEADBAND if deadband is None else deadband
    alpha = settings.FACE_TRACK_ALPHA if alpha is None else alpha
    pts = np.array([c if c else (np.nan, np.nan) for c in centers], float)
    idx = np.arange(len(pts))
    for k in (0, 1):                                     # fill gaps; the ends hold their nearest value
        ok = ~np.isnan(pts[:, k])
        if not ok.any():
            return None
        pts[:, k] = np.interp(idx, idx[ok], pts[ok, k])
    cx, cy = pts[0]
    out = []
    for px, py in pts:
        if abs(px - cx) > deadband * win_w:
            cx += alpha * (px - cx)
        if abs(py - cy) > deadband * win_h:
            cy += alpha * (py - cy)
        out.append((cx, cy))
    return out


def windows_from_track(track, win_w, win_h, region, headroom=None, fixed_scalp=True):
    """Face boxes (cleaned, one per sample) -> list of (x0, y0) crop corners, smoothed, clamped to `region`.
    The window's vertical position keeps the scalp `headroom` x window-height from the top edge."""
    headroom = settings.FACE_HEADROOM_FRACTION if headroom is None else headroom
    rx, ry, rw, rh = region
    centers = []
    for b in track["boxes"]:
        if b is None:
            centers.append(None)
            continue
        fx, fy, fw, fh = b
        scalp = fy - settings.FACE_SCALP_ALLOWANCE * fh
        centers.append((fx + fw / 2.0, scalp + (0.5 - headroom) * win_h))
    cam = smooth_track(centers, win_w, win_h)
    if cam is None:
        return None
    out = []
    for cx, cy in cam:
        x0 = min(max(cx - win_w / 2.0, rx), rx + rw - win_w)
        y0 = min(max(cy - win_h / 2.0, ry), ry + rh - win_h)
        out.append((x0, y0))
    return out


def keyframes(sample_times, corners, duration, step=None):
    """Linear-interpolate sample corners onto a regular grid -> [(t, x0, y0)] (even integers), ready for sendcmd."""
    step = step or settings.FACE_TRACK_COMMAND_STEP
    ts = np.array(sample_times, float)
    xs = np.array([c[0] for c in corners], float)
    ys = np.array([c[1] for c in corners], float)
    grid = np.arange(0.0, duration + step, step)
    gx = np.interp(grid, ts, xs)
    gy = np.interp(grid, ts, ys)
    return [(round(float(t), 3), int(round(x / 2.0) * 2), int(round(y / 2.0) * 2)) for t, x, y in zip(grid, gx, gy)]


def write_sendcmd(path, frames, target, props=("x", "y")):
    """frames = [(t, x, y)]; only changed positions are written. target e.g. 'crop@fc'."""
    lines, last = [], None
    for t, x, y in frames:
        if last is not None and (x, y) == last:
            continue
        lines.append(f"{t:.3f} {target} {props[0]} {x}, {target} {props[1]} {y};")
        last = (x, y)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path
