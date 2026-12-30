"""
One-off calibration tool. Run it on a CURRENT-layout VOD whenever your overlay changes.

    python facecam_calibrator.py --auto <video> [--at 600]
        Finds your face across ~20 frames, writes the facecam region, the face
        reference (used to reject old-layout streams), taskbar/browser-chrome
        insets, then renders a preview composite so you can SEE the result.
    python facecam_calibrator.py --preview <video> [--at 600]
        Renders a full 1080x1920 sample frame with current settings (nothing changed).
    python facecam_calibrator.py --extract <video> [--at 60]
    python facecam_calibrator.py --set X Y W H [--resolution 1920 1080]
    python facecam_calibrator.py --verify <video> [--at 60]
    python facecam_calibrator.py --scene NAME <video> [--at 600]      [overhaul 14.6]
        Stores a template frame for scene recognition. Save 3-5: "gameplay" (or gameplay_minecraft, gameplay_gartic ...),
        "chat", "brb", "camera" (full-screen camera), "alert". Clips whose frames match a non-gameplay template better
        than a gameplay one are rejected; gameplay_* names can also carry per-game crop profiles (see below).
    python facecam_calibrator.py --profile NAME TEMPLATE X Y W H    [overhaul 14.8]
        Adds a per-game gameplay rect (source px) to facecam_region.json "profiles", used when TEMPLATE matches best.
"""
import os
import sys
import json
import argparse
import subprocess

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import numpy as np


def _load():
    if os.path.exists(settings.FACECAM_REGION_FILE):
        with open(settings.FACECAM_REGION_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"source_resolution": list(settings.SOURCE_RESOLUTION), **settings.FACECAM_REGION,
            "face_ref": None, "game": None, "insets": dict(settings.CAPTURE_INSETS)}


def _save(data):
    os.makedirs(os.path.dirname(settings.FACECAM_REGION_FILE), exist_ok=True)
    with open(settings.FACECAM_REGION_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"[Calibrator] Saved {settings.FACECAM_REGION_FILE}")


def extract_frame(video_path, at, out_path):
    subprocess.run(["ffmpeg", "-y", "-ss", str(at), "-i", video_path, "-frames:v", "1", out_path], check=True,
                   capture_output=True)
    print(f"[Calibrator] Frame saved to {out_path}")


def verify(video_path, at, out_path):
    fc = settings.FACECAM_REGION
    subprocess.run(["ffmpeg", "-y", "-ss", str(at), "-i", video_path, "-vf",
                    f"drawbox=x={fc['x']}:y={fc['y']}:w={fc['width']}:h={fc['height']}:color=red:t=4",
                    "-frames:v", "1", out_path], check=True, capture_output=True)
    print(f"[Calibrator] Verification frame -> {out_path} (red box = facecam region)")


def preview(video_path, at, out_path):
    """Renders ONE full composite frame exactly as the renderer would frame it."""
    import framing
    import visual_analyzer
    from common import video_dims, decode_gray_full
    w, h = video_dims(video_path)
    rx, ry, rw, rh = framing.facecam_region_px(w, h)
    bbox = None
    g = decode_gray_full(video_path, at, crop=(rx, ry, rw, rh))
    b = visual_analyzer.detect_face(g)
    if b:
        bbox = (b[0] + rx, b[1] + ry, b[2], b[3])
    else:
        print("[Calibrator] No face found at that moment (falling back to reference/region centre).")
    frag, info = framing.build_stack_filter("[0:v]", w, h, bbox)
    subprocess.run(["ffmpeg", "-y", "-ss", str(at), "-i", video_path, "-filter_complex", frag, "-map", "[stacked]",
                    "-frames:v", "1", out_path], check=True, capture_output=True)
    print(f"[Calibrator] Preview -> {out_path}\n   face crop {info['face_crop']} ({info['face'].get('upscale')}x upscale), "
          f"game {info['game']['mode']} from '{info['game']['area_name']}' crop {info['game']['crop']}")


def auto(video_path, at):
    import visual_analyzer
    from common import video_dims, media_duration, decode_gray_full
    if not visual_analyzer.HAVE_CV2:
        sys.exit("opencv is required: pip install opencv-python-headless")
    w, h = video_dims(video_path)
    dur = media_duration(video_path)
    sx, sy = settings.SOURCE_RESOLUTION[0] / w, settings.SOURCE_RESOLUTION[1] / h
    boxes = []
    for i in range(20):
        t = dur * (0.08 + 0.84 * i / 19)
        b = visual_analyzer.detect_face(decode_gray_full(video_path, t))
        if b:
            boxes.append(b)
    if len(boxes) < 5:
        sys.exit(f"[Calibrator] Only found a face in {len(boxes)}/20 frames - pick a VOD where your webcam is clearly visible.")
    arr = np.array(boxes, dtype=float)
    centers = arr[:, :2] + arr[:, 2:] / 2
    radius = w * 0.08                                   # detections within 8% of the frame width agree with each other
    support = [(np.linalg.norm(centers - c, axis=1) <= radius).sum() for c in centers]
    best = int(np.argmax(support))
    group = arr[np.linalg.norm(centers - centers[best], axis=1) <= radius]
    med = np.median(group, axis=0)
    print(f"[Calibrator] {len(boxes)}/20 frames had a face; {len(group)} of those agree on one position "
          f"(source frame is {w}x{h}).")
    if h < settings.VOD_MIN_HEIGHT_WARN:
        print(f"[Calibrator] WARNING: this video is only {h}p - results will be unreliable. Re-download a 1080p copy first.")
    if len(group) < max(4, len(boxes) * 0.6):
        print("[Calibrator] WARNING: face detections are scattered. Either the overlay changes during the stream, or some "
              "detections are false. Run --extract / --verify at a few timestamps and check where your webcam really is.")
    fx, fy, fw, fh = (med[0] * sx, med[1] * sy, med[2] * sx, med[3] * sy)
    data = _load()
    # region = generous box around the face (about 3.2x the face width), clipped to the frame
    rw_, rh_ = fw * 3.2, fh * 3.2
    rx = max(0, fx + fw / 2 - rw_ / 2)
    ry = max(0, fy + fh / 2 - rh_ / 2)
    rw_ = min(rw_, settings.SOURCE_RESOLUTION[0] - rx)
    rh_ = min(rh_, settings.SOURCE_RESOLUTION[1] - ry)
    old = data.get("width"), data.get("height")
    print(f"[Calibrator] Face found at x={fx:.0f} y={fy:.0f} {fw:.0f}x{fh:.0f} (in {settings.SOURCE_RESOLUTION[0]}x{settings.SOURCE_RESOLUTION[1]} terms).")
    print(f"[Calibrator] Keeping your existing facecam region ({data.get('width')}x{data.get('height')}) if the face is inside it; "
          f"otherwise using the detected one ({rw_:.0f}x{rh_:.0f}).")
    inside = (data["x"] <= fx and data["y"] <= fy and fx + fw <= data["x"] + data["width"] and fy + fh <= data["y"] + data["height"])
    if not inside:
        data.update(x=int(rx), y=int(ry), width=int(rw_), height=int(rh_))
    data["face_ref"] = {"x": int(fx), "y": int(fy), "w": int(fw), "h": int(fh)}
    edges = visual_analyzer.detect_static_edges(video_path)
    if edges:
        data["insets"] = {**data.get("insets", {}), "top": edges["top"], "bottom": max(edges["bottom"], data.get("insets", {}).get("bottom", 0))}
        print(f"[Calibrator] Static strips (taskbar/browser chrome) trimmed: top {edges['top']}px, bottom {data['insets']['bottom']}px.")
    _save(data)
    print("[Calibrator] Now reload settings and look at the preview:")
    import importlib
    importlib.reload(settings)
    preview(video_path, at, os.path.join(settings.WORK_DIR, "calibration_preview.png"))
    print("[Calibrator] Open work\\calibration_preview.png. If the game panel cuts the window badly, add a "
          "\"game\": {\"x\":..,\"y\":..,\"width\":..,\"height\":..} rectangle to config\\facecam_region.json and re-run --preview.")


def save_scene(name, video_path, at):
    import visual_analyzer
    from common import decode_gray_frames
    frames = decode_gray_frames(video_path, at, at + 1.0, 1, size=(128, 72))
    if len(frames) == 0:
        sys.exit("[Calibrator] could not read a frame at that time")
    p = visual_analyzer.save_scene_template(name, frames[0])
    print(f"[Calibrator] Scene template '{name}' saved -> {p}")


def add_profile(name, template, x, y, w, h):
    d = _load()
    profs = [p for p in d.get("profiles", []) if p.get("name") != name]
    profs.append({"name": name, "template": template, "game": {"x": x, "y": y, "width": w, "height": h}})
    d["profiles"] = profs
    _save(d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", nargs=2, metavar=("NAME", "VIDEO"))
    ap.add_argument("--profile", nargs=6, metavar=("NAME", "TEMPLATE", "X", "Y", "W", "H"))
    ap.add_argument("--auto", metavar="VIDEO")
    ap.add_argument("--preview", metavar="VIDEO")
    ap.add_argument("--extract", metavar="VIDEO")
    ap.add_argument("--verify", metavar="VIDEO")
    ap.add_argument("--at", type=float, default=600.0)
    ap.add_argument("--set", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--resolution", nargs=2, type=int, default=[1920, 1080])
    a = ap.parse_args()
    os.makedirs(settings.WORK_DIR, exist_ok=True)
    if a.scene:
        save_scene(a.scene[0], a.scene[1], a.at)
    elif a.profile:
        add_profile(a.profile[0], a.profile[1], *[int(v) for v in a.profile[2:]])
    elif a.auto:
        auto(a.auto, a.at)
        try:                                          # the calibration frame also becomes the first gameplay scene template
            save_scene("gameplay", a.auto, a.at)
        except Exception as e:
            print(f"[Calibrator] could not save the gameplay scene template ({e}); run --scene gameplay <video> manually.")
    elif a.preview:
        preview(a.preview, a.at, os.path.join(settings.WORK_DIR, "calibration_preview.png"))
    elif a.extract:
        extract_frame(a.extract, a.at, os.path.join(settings.WORK_DIR, "calibration_frame.png"))
    elif a.verify:
        verify(a.verify, a.at, os.path.join(settings.WORK_DIR, "calibration_verify.png"))
    elif a.set:
        d = _load()
        d.update(source_resolution=a.resolution, x=a.set[0], y=a.set[1], width=a.set[2], height=a.set[3])
        _save(d)
    else:
        ap.print_help()
