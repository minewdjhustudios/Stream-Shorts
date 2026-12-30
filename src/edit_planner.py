"""
Decides exactly which pieces of the source make up the finished clip, BEFORE
anything is rendered. This replaces the old "render the whole clip, cut the
hook out of the finished video, glue it on the front with -c copy" approach,
which is what made the hook play twice and left a 0.2s audio hole at the seam.

The plan is a list of source ranges played back-to-back (the "timeline"):
  [optional teaser] + [body pieces with long dead air removed]
Everything downstream (captions, banner, audio, video) is built from this one
plan, so text is drawn once, on the finished timeline, and audio/video lengths
match to the frame.

Hook rules (brief s6):
  * hook within COLD_OPEN_START_TRIM_WITHIN s of the clip start -> start the clip AT the hook. No teaser.
  * hook at least COLD_OPEN_MIN_OFFSET s into the clip          -> short teaser (<= COLD_OPEN_MAX_SECONDS)
  * anything in between                                          -> leave it alone, the hook plays once, in place.
"""
import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import decode_audio, is_sentence_end
from audio_analyzer import rms_db_series

Q = settings.FRAME_QUANTUM          # replaced per clip by plan_edit(fps=...) [overhaul 12.6]


def _q(t):
    return round(t / Q) * Q


def refine_onset(vod_path, words, start, track=None):
    """[overhaul 3.2] Whisper word starts are often a little late. Look up to ONSET_MAX_BACK_SECONDS before the first word for
    where real audio energy begins and put the clip start ONSET_PAD_SECONDS before it (lands within ~50 ms of the first
    high-energy consonant/vowel instead of cutting it off or leaving dead space). Never reaches back into the previous word."""
    first = next((w for w in words if w["end"] > start - 1e-6), None)
    if first is None:
        return start
    ws = max(first["start"], start)
    prev_end = max([w["end"] for w in words if w["end"] <= ws + 1e-6 and w is not first], default=0.0)
    lo = max(prev_end, ws - settings.ONSET_MAX_BACK_SECONDS, 0.0)
    if not settings.ONSET_REFINE_ENABLED:
        return max(lo, ws - settings.TRIM_START_PREROLL)
    try:
        sr = settings.AUDIO_SAMPLE_RATE
        y = decode_audio(vod_path, lo, ws + 0.20, sr=sr, track=track)
        db = rms_db_series(y, sr, 0.01)
        n_pre = int(round((ws - lo) / 0.01))
        if len(db) < n_pre + 3 or n_pre < 1:
            return max(lo, ws - settings.TRIM_START_PREROLL)
        level = float(db[n_pre:n_pre + 15].max())
        thr = level - 18.0
        i = n_pre
        while i > 0 and db[i - 1] >= thr:
            i -= 1
        onset = lo + i * 0.01
        return max(lo, onset - settings.ONSET_PAD_SECONDS)
    except Exception:
        return max(lo, ws - settings.TRIM_START_PREROLL)


def _sentence_start_before(words, t, max_back):
    """Start time of the sentence/phrase containing time t (within max_back s), else None."""
    idx = None
    for i, w in enumerate(words):
        if w["end"] > t:
            idx = i
            break
    if idx is None:
        return None
    limit = words[idx]["start"] - max_back
    while idx > 0:
        prev, cur = words[idx - 1], words[idx]
        if is_sentence_end(prev["word"]) or (cur["start"] - prev["end"]) >= 0.45:
            break
        if prev["start"] < limit:
            return None
        idx -= 1
    return words[idx]["start"]


def _make_teaser(words, hs, he):
    max_len = settings.COLD_OPEN_MAX_SECONDS
    first = next((w for w in words if w["end"] > hs), None)
    if first is None:
        return None
    t0 = max(0.0, first["start"] - 0.05)
    want_end = min(max(he + settings.REACTION_HOLD_MIN_SECONDS, t0 + 0.8), t0 + max_len)
    inside = [w for w in words if w["start"] >= t0 and w["end"] <= t0 + max_len + 0.001]
    if not inside:
        return None
    last_end = inside[-1]["end"]
    t1 = last_end + 0.08 if last_end >= t0 + 0.6 else want_end
    t1 = min(t1, t0 + max_len)
    if t1 - t0 < 0.6:
        return None
    return (_q(t0), _q(t1))


def plan_edit(vod_path, clip, words, fps=None, mic_track=None):
    global Q
    if fps:
        Q = 1.0 / float(fps)
    S, E = float(clip["start"]), float(clip["end"])
    hs, he = clip.get("hook_moment_start"), clip.get("hook_moment_end")
    hs = float(hs) if hs is not None else None
    he = float(he) if he is not None else None
    mode, teaser = "none", None

    # never begin or end inside a spoken word
    for w in words:
        if w["start"] < S < w["end"]:
            S = max(0.0, w["start"] - settings.TRIM_START_PREROLL)
            break
    for w in words:
        if w["start"] < E < w["end"]:
            E = w["end"] + settings.END_TAIL_PAD
            break

    # ---- hook handling --------------------------------------------------------
    if settings.COLD_OPEN_ENABLED and hs is not None and S <= hs <= E:
        offset = hs - S
        if 1.0 < offset <= settings.COLD_OPEN_START_TRIM_WITHIN:
            new_s = _sentence_start_before(words, hs, 3.0)
            if new_s is None:
                first = next((w for w in words if w["end"] > hs), None)
                new_s = first["start"] if first else hs
            new_s = max(S, new_s - settings.TRIM_START_PREROLL)
            if E - new_s >= settings.FINAL_MIN_SECONDS + 1.5:
                S, mode = new_s, "trimmed_to_hook"
        elif offset >= settings.COLD_OPEN_MIN_OFFSET and he is not None:
            teaser = _make_teaser(words, hs, he)
            if teaser:
                mode = "cold_open"

    S = refine_onset(vod_path, words, S, track=mic_track)
    S, E = _q(S), _q(E)

    # ---- dead-air removal -----------------------------------------------------
    cuts = []   # source-time intervals to remove
    removed = 0.0
    if settings.DEAD_AIR_CUT_ENABLED and E - S > 3:
        sr = settings.AUDIO_SAMPLE_RATE
        frame = 0.05
        y = decode_audio(vod_path, S, E, sr=sr, track=mic_track)
        db = rms_db_series(y, sr, frame)
        n = len(db)
        times = S + np.arange(n) * frame
        speech = np.zeros(n, dtype=bool)
        for w in words:
            if w["end"] < S or w["start"] > E:
                continue
            a = int(max(0, (w["start"] - 0.06 - S) / frame))
            b = int(min(n, np.ceil((w["end"] + 0.06 - S) / frame)))
            speech[a:b] = True
        speech_db = float(np.median(db[speech])) if speech.any() else -30.0
        quiet_thr = max(settings.AUDIO_SILENCE_DBFS, speech_db - 20.0)
        quiet = (~speech) & (db < quiet_thr)
        digital = db < settings.AUDIO_DIGITAL_ZERO_DBFS

        i = 0
        while i < n:
            if not quiet[i]:
                i += 1
                continue
            j = i
            while j < n and quiet[j]:
                j += 1
            a, b = S + i * frame, S + j * frame
            run = b - a
            is_digital = digital[i:j].mean() >= 0.7
            keep = settings.DIGITAL_ZERO_MAX_KEPT_SECONDS if is_digital else settings.gate("MAX_KEPT_SILENCE_SECONDS", clip.get("clip_type"))
            leading, trailing = i == 0, j == n
            if leading:
                keep = min(keep, 0.2)
            if trailing:
                keep = min(keep, settings.END_TAIL_PAD)
            if run > keep + 0.1:
                if leading:
                    cuts.append((a, b - keep))
                elif trailing:
                    cuts.append((a + keep, b))
                else:
                    cuts.append((a + keep * 0.45, b - keep * 0.55))
            i = j

    body, gaps = [], []
    cursor = S
    for a, b in sorted(cuts):
        a, b = _q(a), _q(b)
        if a > cursor:
            body.append([cursor, a])
            gaps.append(max(0.0, b - a))          # stretch removed AFTER this piece
        cursor = max(cursor, b)
        removed += max(0.0, b - a)
    if cursor < E:
        body.append([cursor, E])
        gaps.append(0.0)
    kept = [(i, a, b) for i, (a, b) in enumerate(body) if _q(b) - _q(a) >= settings.SEGMENT_MIN_SECONDS]
    gaps = [gaps[i] for i, _, _ in kept]
    body = [[_q(a), _q(b)] for _, a, b in kept]
    if not body:
        body, gaps = [[S, E]], [0.0]

    # ---- timeline ---------------------------------------------------------------
    timeline, t = [], 0.0
    if teaser:
        d = _q(teaser[1] - teaser[0])
        timeline.append({"src_start": teaser[0], "src_end": teaser[0] + d, "tl_start": t, "dur": d, "kind": "teaser",
                         "seam_in": "none", "tail_extra": 0.0})
        t += d
    for k, (a, b) in enumerate(body):
        d = _q(b - a)
        timeline.append({"src_start": a, "src_end": a + d, "tl_start": t, "dur": d, "kind": "body",
                         "seam_in": "none", "tail_extra": 0.0, "gap_after": gaps[k]})
        t += d
    duration = _q(t)
    _classify_seams(timeline, words)

    ok, reason = True, ""
    if duration < settings.FINAL_MIN_SECONDS:
        ok, reason = False, f"only {duration:.1f}s left after cutting dead air (min {settings.FINAL_MIN_SECONDS}s)"
    elif duration > settings.FINAL_MAX_SECONDS:
        ok, reason = False, f"{duration:.1f}s is over the {settings.FINAL_MAX_SECONDS}s limit"

    return {"clip_type": clip.get("clip_type"), "ok": ok, "reason": reason, "mode": mode, "start": S, "end": E, "teaser": teaser, "fps": 1.0 / Q,
            "timeline": timeline, "duration": duration, "removed_silence": round(removed, 2),
            "cuts": [(round(a, 2), round(b, 2)) for a, b in cuts]}


def _speech_near(words, t, side, reach=0.20):
    """Is a word spoken within `reach` seconds on the given side of t?"""
    for w in words:
        if side == "before" and t - reach <= w["end"] <= t + 0.02:
            return True
        if side == "after" and t - 0.02 <= w["start"] <= t + reach:
            return True
    return False


def _classify_seams(timeline, words):
    """[overhaul 15.3] Every join between two pieces gets a seam type:
         fade       a 30 ms dip (right when the cut lands in silence)
         crossfade  an equal-power acrossfade (settings.SEAM_CROSSFADE_SECONDS) where a breath/filler was removed BETWEEN speech
                    (both sides speech-adjacent, removed stretch short). The earlier piece's audio is extended by the fade length
                    (real source audio from the removed stretch) so the overall length - and A/V sync - does not change."""
    mode = settings.SEAM_MODE
    d = settings.SEAM_CROSSFADE_SECONDS
    for i in range(1, len(timeline)):
        prev, cur = timeline[i - 1], timeline[i]
        kind = "fade"
        if mode == "auto" and prev["kind"] == "body" and cur["kind"] == "body":
            gap = cur["src_start"] - prev["src_end"]
            if d <= gap <= settings.SEAM_CROSSFADE_MAX_GAP and _speech_near(words, prev["src_end"], "before") \
                    and _speech_near(words, cur["src_start"], "after"):
                kind = "crossfade"
                prev["tail_extra"] = d
        cur["seam_in"] = kind


def remap_words(plan, words):
    """Words in TIMELINE time, ready for captions. A word is drawn in every
    timeline piece it overlaps (so a teaser's words are captioned too)."""
    out = []
    for piece in plan["timeline"]:
        ss, se, ts = piece["src_start"], piece["src_end"], piece["tl_start"]
        for w in words:
            if w["end"] <= ss or w["start"] >= se:
                continue
            a = ts + max(w["start"], ss) - ss
            b = ts + min(w["end"], se) - ss
            if b - a >= 0.03:
                out.append({**w, "start": a, "end": b, "piece": piece["kind"]})
    out.sort(key=lambda w: w["start"])
    return out


def src_to_timeline(plan, t, prefer_body=True):
    """Source time -> timeline time (body pieces preferred over the teaser)."""
    pieces = [p for p in plan["timeline"] if (p["kind"] == "body") == prefer_body] or plan["timeline"]
    for p in pieces:
        if p["src_start"] - 1e-6 <= t <= p["src_end"] + 1e-6:
            return p["tl_start"] + t - p["src_start"]
    return None
