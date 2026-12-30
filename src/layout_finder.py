"""
layout_finder.py — find the webcam yourself.   (identical copy lives in both projects; numpy only, OpenCV optional)

The pipelines used to assume ONE fixed webcam rectangle (Shorts: top-left, VOD: bottom-right, and the two disagreed). Move the camera, change the
overlay, stream from another scene, and every crop, face track, punch-in and thumbnail was aimed at the wrong place, or the run was refused.

This module looks at the video instead:   sample N frames  ->  find faces anywhere in the frame  ->  cluster the detections  ->  the stable cluster
is your webcam.  It copes with:
  * the camera being anywhere, at any size, at any source resolution (640x360 as well as 1080p; small frames are enlarged before detecting);
  * the camera MOVING during a stream (two stable clusters that do not overlap in time become two time segments);
  * a second face somewhere else (a guest, a face on screen): the stable, most-seen one wins and the others are reported, not followed;
  * no face at all (webcam off): an honest "not found", never a made-up rectangle.

    find_facecam(duration, frame_w, frame_h, get_frame, detect)  ->  layout dict        (get_frame(t) -> gray ndarray, detect(gray) -> (x,y,w,h) | None)
    build_layout(detections, n_frames, frame_w, frame_h)         ->  layout dict        (the pure, unit-tested half)
    segment_at(layout, t)                                         ->  the segment active at time t
    LayoutMemory(path)                                            ->  remembers layouts that worked, newest first, so a camera you moved back is found instantly

A layout is stored in FRACTIONS of the frame (so it survives a change of resolution): segment["face_n"] and segment["region_n"] are (x, y, w, h) in 0-1.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

CLUSTER_RADIUS_FRACTION = 0.08        # detections whose centres are within 8% of the frame width are the same camera
MIN_DETECTIONS = 3
MIN_PRESENCE = 0.20                   # at least this share of the sampled frames must contain a face somewhere
MIN_AGREEMENT = 0.60                  # and this share of the detections must agree on one place
LOW_RES_HEIGHT = 720
REGION_FACE_MULTIPLE = 3.2            # the facecam region is a box this many face-widths wide around the face (clipped to the frame)


def _region_around(face, frame_w, frame_h, multiple=REGION_FACE_MULTIPLE, aspect=None):
    """A generous box around the face, clipped to the frame. `aspect` (w/h), when given, widens/tightens the box so a panel crop of that aspect fits."""
    x, y, w, h = face
    rw, rh = w * multiple, h * multiple
    if aspect:
        rh = max(rh, rw / aspect)
    rw, rh = min(rw, frame_w), min(rh, frame_h)
    rx = min(max(0.0, x + w / 2 - rw / 2), frame_w - rw)
    ry = min(max(0.0, y + h / 2 - rh / 2), frame_h - rh)
    return (rx, ry, rw, rh)


def cluster_faces(dets, frame_w, radius_fraction=CLUSTER_RADIUS_FRACTION):
    """dets: [(t, (x, y, w, h)), ...] -> clusters, biggest first. Each: {bbox (median), support, times, first, last}."""
    clusters: list[dict] = []
    radius = frame_w * radius_fraction
    for t, b in sorted(dets, key=lambda d: d[0]):
        c = np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])
        for cl in clusters:
            if np.linalg.norm(c - cl["centre"]) <= radius:
                cl["boxes"].append(b)
                cl["times"].append(t)
                cl["centre"] = np.mean([[bb[0] + bb[2] / 2, bb[1] + bb[3] / 2] for bb in cl["boxes"]], axis=0)
                break
        else:
            clusters.append({"boxes": [b], "times": [t], "centre": c})
    out = []
    for cl in clusters:
        med = np.median(np.array(cl["boxes"], float), axis=0)
        out.append({"bbox": tuple(float(v) for v in med), "support": len(cl["boxes"]), "times": cl["times"], "first": min(cl["times"]), "last": max(cl["times"])})
    return sorted(out, key=lambda c: -c["support"])


def build_layout(dets, n_frames, frame_w, frame_h, *, duration=None, aspect=None, multiple=REGION_FACE_MULTIPLE):
    """The pure half. Returns {ok, reason, presence, agreement, frame, low_res, segments:[{start,end,face_n,region_n,support}], other_faces}."""
    base = {"frame": [int(frame_w), int(frame_h)], "low_res": frame_h < LOW_RES_HEIGHT, "n_frames": n_frames, "detections": len(dets)}
    presence = len(dets) / max(1, n_frames)
    if len(dets) < MIN_DETECTIONS or presence < MIN_PRESENCE:
        return {**base, "ok": False, "presence": round(presence, 2), "segments": [], "other_faces": [],
                "reason": f"a face was found in only {len(dets)} of {n_frames} sampled frames: the webcam is off, covered, or too small/blurry to detect"
                          + (f" (this video is only {int(frame_w)}x{int(frame_h)})" if base["low_res"] else "")}
    clusters = cluster_faces(dets, frame_w)
    top = clusters[0]
    agreement = top["support"] / len(dets)
    # a second stable cluster that lives in a DIFFERENT part of the stream = the camera moved mid-stream
    moved = [c for c in clusters[1:] if c["support"] >= max(MIN_DETECTIONS, 0.25 * len(dets))]
    chosen = [top]
    for c in moved:
        a, b = (top, c) if top["first"] <= c["first"] else (c, top)
        if a["last"] < b["first"]:                              # no interleaving: one ends before the other starts
            chosen.append(c)
    if len(chosen) == 1 and agreement < MIN_AGREEMENT:
        return {**base, "ok": False, "presence": round(presence, 2), "agreement": round(agreement, 2), "segments": [], "other_faces": [],
                "reason": f"faces were found in {len(clusters)} different places and none is stable ({agreement:.0%} agree): a guest or an on-screen face is confusing the search"}
    chosen.sort(key=lambda c: c["first"])
    dur = float(duration or max(t for t, _ in dets) + 1)
    segments = []
    for i, c in enumerate(chosen):
        start = 0.0 if i == 0 else (chosen[i - 1]["last"] + c["first"]) / 2
        end = dur if i == len(chosen) - 1 else (c["last"] + chosen[i + 1]["first"]) / 2
        face = c["bbox"]
        reg = _region_around(face, frame_w, frame_h, multiple, aspect)
        segments.append({"start": round(start, 1), "end": round(end, 1), "support": c["support"],
                         "face_n": (face[0] / frame_w, face[1] / frame_h, face[2] / frame_w, face[3] / frame_h),
                         "region_n": (reg[0] / frame_w, reg[1] / frame_h, reg[2] / frame_w, reg[3] / frame_h)})
    used = {id(c) for c in chosen}
    others = [{"face_n": (c["bbox"][0] / frame_w, c["bbox"][1] / frame_h, c["bbox"][2] / frame_w, c["bbox"][3] / frame_h), "support": c["support"]}
              for c in clusters if id(c) not in used]
    total_agree = sum(c["support"] for c in chosen) / len(dets)
    return {**base, "ok": True, "presence": round(presence, 2), "agreement": round(total_agree, 2), "segments": segments, "other_faces": others,
            "moved_during_stream": len(segments) > 1,
            "reason": f"webcam found in {len(dets)}/{n_frames} sampled frames" + (f", and it MOVED during the stream ({len(segments)} positions)" if len(segments) > 1 else "")}


def segment_at(layout, t):
    segs = (layout or {}).get("segments") or []
    if not segs:
        return None
    for s in segs:
        if s["start"] <= t < s["end"]:
            return s
    return segs[0] if t < segs[0]["start"] else segs[-1]


def to_px(rect_n, frame_w, frame_h):
    return (rect_n[0] * frame_w, rect_n[1] * frame_h, rect_n[2] * frame_w, rect_n[3] * frame_h)


def _detect_scaled(gray, detect):
    """Small frames are enlarged before detecting (a 67 px face in a 640x360 video is below many detectors' sweet spot); boxes are mapped back."""
    h, w = gray.shape[:2]
    if w >= 1280:
        return detect(gray)
    try:
        import cv2
        k = 2 if w >= 480 else 3
        big = cv2.resize(gray, (w * k, h * k), interpolation=cv2.INTER_CUBIC)
    except Exception:  # noqa: BLE001 — no OpenCV: detect at native size
        return detect(gray)
    b = detect(big)
    return None if not b else (b[0] / k, b[1] / k, b[2] / k, b[3] / k)


def find_facecam(duration, frame_w, frame_h, get_frame, detect, *, n=16, aspect=None, multiple=REGION_FACE_MULTIPLE):
    """Samples n frames across the stream (skipping the first/last 6%: intros and outros are often a different scene), detects faces anywhere,
    and builds the layout."""
    lo, hi = duration * 0.06, duration * 0.94
    times = [lo + (hi - lo) * (i + 0.5) / n for i in range(n)]
    dets = []
    for t in times:
        try:
            g = get_frame(t)
            if g is None:
                continue
            b = _detect_scaled(g, detect)
        except Exception:  # noqa: BLE001 — one undecodable frame is not a failure
            continue
        if b:
            dets.append((t, tuple(float(v) for v in b)))
    return build_layout(dets, n, frame_w, frame_h, duration=duration, aspect=aspect, multiple=multiple)


# --------------------------------------------------------------------------- memory of layouts that worked
class LayoutMemory:
    """config/layout_memory.json: layouts (in fractions) that were confirmed on a real stream, most recent first. A camera you move back to a spot
    you used before is recognised by testing the remembered spots before searching the whole frame."""

    def __init__(self, path):
        self.path = path
        try:
            with open(path, "r", encoding="utf-8") as f:
                self.items = json.load(f).get("layouts", [])
        except (OSError, ValueError):
            self.items = []

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "layouts": self.items}, f, indent=2)
        os.replace(tmp, self.path)

    @staticmethod
    def _same(a, b, tol=0.06):
        return all(abs(x - y) <= tol for x, y in zip(a["face_n"], b["face_n"]))

    def remember(self, layout):
        for seg in layout.get("segments", []):
            for it in self.items:
                if self._same(it, seg):
                    it.update(uses=it.get("uses", 1) + 1, last_seen=time.strftime("%Y-%m-%d"), face_n=seg["face_n"], region_n=seg["region_n"])
                    break
            else:
                self.items.append({"face_n": seg["face_n"], "region_n": seg["region_n"], "uses": 1, "first_seen": time.strftime("%Y-%m-%d"),
                                   "last_seen": time.strftime("%Y-%m-%d"), "frame": layout.get("frame")})
        self.items.sort(key=lambda i: (i.get("last_seen", ""), i.get("uses", 1)), reverse=True)
        self.items = self.items[:12]
        self.save()

    def candidates(self):
        return list(self.items)
