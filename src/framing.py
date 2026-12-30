"""
Pure geometry for the 1080x1920 composite: where the face crop and the
gameplay crop come from. No ffmpeg calls here, so it is easy to test.

v4 (quality overhaul) changes:
 * Face window is placed by HEADROOM (scalp sits FACE_HEADROOM_FRACTION of the window height from the top) and can be DRIVEN OVER
   TIME (sendcmd file written by face_tracker) so a leaning/ducking streamer stays framed. Window size is fixed per clip.
 * The face panel can come from a separate isolated webcam recording (native resolution) instead of the overlay region.
 * Gameplay crop can follow the motion centroid; per-game crop profiles are picked by scene-template match.
 * One earned push-in (scale 1.00 -> ~1.06 over ~1.2 s) on the hook beat only.

v3 changes:
 * The webcam crop is CENTRED ON THE DETECTED FACE (tight, with headroom),
   not on the centre of a fixed 933x508 box. The old centre-crop of a box
   bigger than the webcam cut half the face off and showed Gartic UI.
 * Gameplay is taken from the area NOT occupied by the webcam, minus the
   taskbar / browser-chrome insets, instead of an arbitrary slice.
 * If filling the panel would crop the game window mid-label, the whole
   game area is fitted on a blurred backdrop instead.
"""
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings


def even(x):
    x = int(round(x))
    return x - (x % 2)


def even_up(x):
    x = int(round(x + 0.499))
    return x + (x % 2)


def _scale_rect(rect, actual_w, actual_h):
    sx = actual_w / settings.SOURCE_RESOLUTION[0]
    sy = actual_h / settings.SOURCE_RESOLUTION[1]
    return (rect["x"] * sx, rect["y"] * sy, rect["width"] * sx, rect["height"] * sy)


def pick_profile(template_name):
    """Per-game crop profile (settings.GAME_PROFILES, from facecam_region.json "profiles") whose "template" matches."""
    for p in settings.GAME_PROFILES:
        if template_name and p.get("template") == template_name:
            return p
    return None


def panel_heights():
    face_h = even(settings.OUTPUT_HEIGHT * settings.FACECAM_HEIGHT_RATIO)
    return face_h, settings.OUTPUT_HEIGHT - face_h


# --- [adaptive] the layout found for THIS stream (layout_finder), if it differs from facecam_region.json. Stored in fractions of the frame, so it is
# resolution-independent; time-aware, because the camera can move during a stream. None = use the configured layout exactly as before.
_ACTIVE = {"layout": None, "t": 0.0}


def activate_layout(layout):
    """layout: a layout_finder layout (ok=True) or None to go back to the configured facecam_region.json."""
    _ACTIVE["layout"] = layout if (layout and layout.get("ok") and layout.get("segments")) else None
    _ACTIVE["t"] = 0.0


def at_time(t):
    """Call before measuring/rendering a clip starting at t: picks the camera position that was in use then."""
    _ACTIVE["t"] = float(t or 0.0)


def adapted():
    return _ACTIVE["layout"] is not None


def _active_segment():
    if not _ACTIVE["layout"]:
        return None
    import layout_finder
    return layout_finder.segment_at(_ACTIVE["layout"], _ACTIVE["t"])


def reference_face_px(actual_w, actual_h):
    """Where the face is expected when the tracker finds none: the auto-found position, else the calibrated face_ref (scaled), else None."""
    seg = _active_segment()
    if seg:
        fx, fy, fw, fh = seg["face_n"]
        return (fx * actual_w, fy * actual_h, fw * actual_w, fh * actual_h)
    ref = settings.FACE_REFERENCE
    if ref:
        sx, sy = actual_w / settings.SOURCE_RESOLUTION[0], actual_h / settings.SOURCE_RESOLUTION[1]
        return (ref["x"] * sx, ref["y"] * sy, ref["w"] * sx, ref["h"] * sy)
    return None


def facecam_region_px(actual_w, actual_h):
    seg = _active_segment()
    if seg:
        rx, ry, rw, rh = seg["region_n"]
        return (max(0, rx * actual_w), max(0, ry * actual_h), min(rw * actual_w, actual_w), min(rh * actual_h, actual_h))
    x, y, w, h = _scale_rect(settings.FACECAM_REGION, actual_w, actual_h)
    x, y = max(0, x), max(0, y)
    w, h = min(w, actual_w - x), min(h, actual_h - y)
    return x, y, w, h


def insets_px(actual_w, actual_h):
    sx = actual_w / settings.SOURCE_RESOLUTION[0]
    sy = actual_h / settings.SOURCE_RESOLUTION[1]
    i = settings.CAPTURE_INSETS
    return i.get("left", 0) * sx, i.get("top", 0) * sy, i.get("right", 0) * sx, i.get("bottom", 0) * sy


def face_crop(actual_w, actual_h, face_bbox=None, region=None, target_fraction=None):
    """Crop rect (x, y, w, h) in source px for the facecam panel.
    face_bbox is (x, y, w, h) in source px (absolute, not region-relative).
    region overrides the calibrated overlay region (used when the face comes from a separate webcam recording).
    Returns (crop_rect, info_dict). info["upscale"] is logged and QC-checked (overhaul 12.5)."""
    rx, ry, rw, rh = region if region else facecam_region_px(actual_w, actual_h)
    face_h_out, _ = panel_heights()
    aspect = settings.OUTPUT_WIDTH / face_h_out
    frac = target_fraction or settings.FACE_TARGET_WIDTH_FRACTION

    max_w = min(rw, rh * aspect)                                  # biggest window of this aspect inside the region
    min_w = settings.OUTPUT_WIDTH / settings.FACE_MAX_UPSCALE      # tightest window we allow (blur limit)
    info = {"face_found": face_bbox is not None}

    if face_bbox is None and not region:
        ref_px = reference_face_px(actual_w, actual_h)
        if ref_px:
            face_bbox = ref_px
            info["used_reference"] = True

    if face_bbox is None:
        cw = max_w                                                 # no face info: biggest centred window
        cx = rx + rw / 2
        y0 = ry + (rh - cw / aspect) * settings.FACE_EYE_LINE_FRACTION
    else:
        fx, fy, fw, fh = face_bbox
        cw = fw / frac
        cx = fx + fw / 2
    cw = max(min(cw, max_w), min(min_w, max_w))
    ch = cw / aspect
    if face_bbox is not None:
        scalp = fy - settings.FACE_SCALP_ALLOWANCE * fh
        y0 = scalp - settings.FACE_HEADROOM_FRACTION * ch          # headroom: the streamer is never cut off at the top
    x0 = cx - cw / 2
    x0 = min(max(x0, rx), rx + rw - cw)                            # shift, never shrink, to stay inside the region
    y0 = min(max(y0, ry), ry + rh - ch)
    cw_e, ch_e = even(cw), even(ch)
    info["upscale"] = round(settings.OUTPUT_WIDTH / max(1, cw_e), 2)
    return (even(x0), even(y0), cw_e, ch_e), info


def game_area(actual_w, actual_h, profile=None):
    """The rectangle (x, y, w, h) the gameplay panel is cut from. A per-game profile (14.8) beats the global rect."""
    if profile and profile.get("game") and not adapted():          # per-game rects and GAME_REGION describe the CONFIGURED layout: not valid once the camera was found elsewhere
        gx, gy, gw, gh = _scale_rect(profile["game"], actual_w, actual_h)
        return gx, gy, gw, gh, "profile:" + str(profile.get("name", "?"))
    if settings.GAME_REGION and not adapted():
        gx, gy, gw, gh = _scale_rect(settings.GAME_REGION, actual_w, actual_h)
        return gx, gy, gw, gh, "explicit"
    cx, cy, cw, ch = facecam_region_px(actual_w, actual_h)
    il, it, ir, ib = insets_px(actual_w, actual_h)
    sx0, sy0, sx1, sy1 = il, it, actual_w - ir, actual_h - ib
    _, game_h_out = panel_heights()
    aspect = settings.OUTPUT_WIDTH / game_h_out

    def usable(w, h):                                              # area left after fitting to the panel aspect
        if w <= 0 or h <= 0:
            return 0
        return min(w, h * aspect) * min(h, w / aspect)

    right = (cx + cw, sy0, sx1 - (cx + cw), sy1 - sy0)             # beside the webcam
    below = (sx0, cy + ch, sx1 - sx0, sy1 - (cy + ch))             # under the webcam
    full = (sx0, sy0, sx1 - sx0, sy1 - sy0)
    cam_in_left_or_top = cx <= sx0 + 2 or cy <= sy0 + 2
    cands = [("beside_webcam", right), ("below_webcam", below)] if cam_in_left_or_top else [("full_frame", full)]
    name, rect = max(cands, key=lambda c: usable(c[1][2], c[1][3]))
    return rect[0], rect[1], rect[2], rect[3], name


def game_plan(actual_w, actual_h, profile=None):
    """Returns dict: mode 'fill' (crop to panel) or 'fit_blur', plus crop rect and area."""
    gx, gy, gw, gh, name = game_area(actual_w, actual_h, profile)
    _, game_h_out = panel_heights()
    aspect = settings.OUTPUT_WIDTH / game_h_out
    area_aspect = gw / gh
    if area_aspect > aspect:
        cw, ch = gh * aspect, gh
    else:
        cw, ch = gw, gw / aspect
    loss = 1 - (cw * ch) / (gw * gh)
    if loss <= settings.GAME_FIT_MAX_CROP_LOSS:
        crop = (even_up(gx + (gw - cw) / 2), even_up(gy + (gh - ch) / 2), even(cw), even(ch))
        return {"mode": "fill", "crop": crop, "area_name": name, "loss": round(loss, 3),
                "area": (even_up(gx), even_up(gy), even(gw), even(gh))}
    area = (even_up(gx), even_up(gy), even(gw - 2), even(gh - 2))
    return {"mode": "fit_blur", "crop": area, "area_name": name, "loss": round(loss, 3), "area": area}


def build_stack_filter(in_label, actual_w, actual_h, face_bbox=None, face_label=None, face_dims=None, face_region=None,
                       face_cmd_file=None, face_start_corner=None, game_cmd_file=None, game_start_corner=None,
                       push_in=None, game_profile=None, face_target_fraction=None):
    """filter_complex fragment: in_label -> [stacked]. Returns (fragment, info).

    face_label / face_dims : read the face from a SEPARATE webcam stream (native res) instead of in_label's overlay region.
    face_cmd_file          : sendcmd file that drives the face crop's x/y over time (tracked, smoothed window).
    face_start_corner      : (x0, y0) of the window at t=0 (so frame 0 is already correct).
    game_cmd_file          : same for the gameplay crop's x/y (motion-centroid follow); only used in 'fill' mode.
    push_in                : (t0, seconds, scale) - one earned push-in on the facecam panel.
    """
    fw_, fh_ = face_dims if face_label else (actual_w, actual_h)
    fcrop, finfo = face_crop(fw_, fh_, face_bbox, region=face_region, target_fraction=face_target_fraction)
    gplan = game_plan(actual_w, actual_h, game_profile)
    face_h_out, game_h_out = panel_heights()
    W = settings.OUTPUT_WIDTH
    sharpen = f",{settings.FACECAM_UNSHARP}" if settings.FACECAM_SHARPEN else ""
    gx, gy, gw, gh = gplan["crop"]
    fx0, fy0 = face_start_corner if face_start_corner else (fcrop[0], fcrop[1])
    fx0, fy0 = even(fx0), even(fy0)

    cmd = ""
    if face_cmd_file:
        cmd = f"sendcmd=f='{_ffp(face_cmd_file)}',"
    zoom = ""
    if push_in:
        t0, dur, z = push_in
        prog = f"min(1,max(0,(t-{t0:.3f})/{dur:.3f}))"
        smooth = f"({prog}*{prog}*(3-2*{prog}))"
        zoom = (f",scale=w='trunc({W}*(1+{z - 1:.4f}*{smooth})/2)*2':h=-2:eval=frame:flags=lanczos,"
                f"crop={W}:{face_h_out}")
    face_crop_f = (f"{cmd}crop@fc=w={fcrop[2]}:h={fcrop[3]}:x={fx0}:y={fy0},"
                   f"scale={W}:{face_h_out}:flags=lanczos{zoom}{sharpen}")

    parts = []
    if face_label:
        parts.append(f"{in_label}null[gp_src]")
        parts.append(f"{face_label}{face_crop_f}[facecam]")
    else:
        parts.append(f"{in_label}split=2[fc_src][gp_src]")
        parts.append(f"[fc_src]{face_crop_f}[facecam]")

    gcmd = ""
    gx0, gy0 = (game_start_corner if game_start_corner else (gx, gy))
    if gplan["mode"] == "fill":
        if game_cmd_file:
            gcmd = f"sendcmd=f='{_ffp(game_cmd_file)}',"
        parts.append(f"[gp_src]{gcmd}crop@gp=w={gw}:h={gh}:x={even(gx0)}:y={even(gy0)},scale={W}:{game_h_out}:flags=lanczos[gameplay]")
    else:
        parts.append(f"[gp_src]crop={gw}:{gh}:{gx}:{gy},split=2[gp_a][gp_b]")
        parts.append(f"[gp_a]scale={W}:{game_h_out}:force_original_aspect_ratio=increase,"
                     f"crop={W}:{game_h_out},boxblur=24:4,eq=brightness=-0.08[gp_bg]")
        parts.append(f"[gp_b]scale={W}:{game_h_out}:force_original_aspect_ratio=decrease:flags=lanczos[gp_fg]")
        parts.append(f"[gp_bg][gp_fg]overlay=(W-w)/2:(H-h)/2[gameplay]")
    parts.append("[facecam][gameplay]vstack=inputs=2[stacked]")
    info = {"face_crop": fcrop, "face": finfo, "game": gplan, "face_region": face_region}
    return ";".join(parts), info


def _ffp(p):
    """Path -> text safe inside a single-quoted ffmpeg filter option."""
    return p.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
