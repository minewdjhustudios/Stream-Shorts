"""
Group framing  [overhaul 4.5].

When two or more people share the facecam region (a collab, someone leaning in), a single-face crop cuts the others off.
group_bbox() looks for a PERSISTENT second face across the clip and returns the union box, which the tracker then uses as
the thing to keep in frame (the crop widens, never above FACE_MAX_UPSCALE worth of blur).

Not built: the guide's "speaker indicator tags that highlight who is talking in Discord". They need a live source of who is
speaking (a Discord overlay / separate voice tracks per person) and nothing in this repository provides one. The hook for it is
cfg.OBS_DISCORD_AUDIO_TRACK (signals.overlap_index already uses that track for the cross-talk index).
"""
import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings


def _iou_or_same(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / max(1.0, aw * ah + bw * bh - inter)


def group_bbox(samples):
    """samples: output of face_tracker.sample_faces ([(tl, src, bbox, all_faces)]).
    Returns (union_bbox, info) when a second face is present in >= GROUP_MIN_FACE_PRESENCE of the samples, else (None, info)."""
    if not settings.GROUP_FRAMING_ENABLED or not samples:
        return None, {"group": False}
    second_seen, unions = 0, []
    for _, _, bbox, allf in samples:
        if bbox is None or len(allf) < 2:
            continue
        others = [f for f in allf if _iou_or_same(f, bbox) < 0.3 and f[2] * f[3] >= 0.25 * bbox[2] * bbox[3]]
        if others:
            second_seen += 1
            xs0 = min([bbox[0]] + [f[0] for f in others]); ys0 = min([bbox[1]] + [f[1] for f in others])
            xs1 = max([bbox[0] + bbox[2]] + [f[0] + f[2] for f in others]); ys1 = max([bbox[1] + bbox[3]] + [f[1] + f[3] for f in others])
            unions.append((xs0, ys0, xs1 - xs0, ys1 - ys0))
    share = second_seen / len(samples)
    info = {"group": share >= settings.GROUP_MIN_FACE_PRESENCE, "second_face_share": round(share, 2)}
    if not info["group"] or not unions:
        return None, info
    med = np.median(np.array(unions, float), axis=0)
    return tuple(float(v) for v in med), info
