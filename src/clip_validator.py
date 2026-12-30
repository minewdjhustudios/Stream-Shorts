"""
Deterministic checks on the REAL footage, run on every shortlisted candidate
before anything is rendered. The LLM only reads text, so it cannot see a blank
canvas, a frozen screen, a muted track or a missing face. This can.

Rejects clips that are:
  * mostly frozen in the gameplay panel (the Gartic Phone dead-time clips)
  * mostly silent / muted, or without enough actual speech
  * made of filler ("lock that in", "have a good one")
  * missing Jack's face in the facecam crop
  * touching the never-clip list
Then picks the final few: best first, spaced apart, at most one community clip,
never padded to fill upload slots.
"""
import os
import sys
import re
import json
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import framing
import visual_analyzer
import expression
import metrics_log
import clip_selector
import signals as sigmod
from common import load_transcript, flat_words, words_in, text_in, decode_audio, write_json, norm_token, media_duration
from content_filter import check_text
from audio_analyzer import rms_db_series


def _speech_stats(words, start, end):
    ws = words_in(words, start, end)
    dur = max(0.1, end - start)
    cover = np.zeros(int(dur * 20) + 2, dtype=bool)                     # 50ms grid
    for w in ws:
        a = int(max(0, w["start"] - 0.35 - start) * 20)
        b = int(min(dur, w["end"] + 0.35 - start) * 20) + 1
        cover[a:b] = True
    return {"words": len(ws), "wps": len(ws) / dur, "coverage": float(cover[: int(dur * 20)].mean()) if len(cover) else 0.0}


def _phrase_fraction(text, phrases):
    low = " " + re.sub(r"[^a-z0-9' ]", " ", text.lower()) + " "
    low = re.sub(r"\s+", " ", low)
    total = max(1, len(low.split()))
    hit_words = 0
    for phrase in phrases:
        p = " " + phrase.lower() + " "
        hit_words += low.count(p) * len(phrase.split())
    return min(1.0, hit_words / total)


def _filler_fraction(text):
    """Share of words that are strong filler expressions (lock that in, know what I mean ...)  [overhaul 3.3: max 15%]."""
    return _phrase_fraction(text, settings.FILLER_PHRASES)


def _disfluency_fraction(text):
    return _phrase_fraction(text, settings.DISFLUENCIES)


def opens_on_filler(text):
    """[3.3] A clip that OPENS on 'um', 'so basically', 'alright guys' loses short-form retention inside a second."""
    low = re.sub(r"[^a-z' ]", " ", text.lower()).split()
    head = " ".join(low[:3])
    return any(head.startswith(p) for p in settings.OPENING_FILLER_STARTS)


def validate_candidate(vod_path, words, c, face_video=None, signals=None, mic_track=None):
    """Returns (ok, reasons list, metrics dict). The LLM only proposed; every check below measures the real footage."""
    s, e = c["start"], c["end"]
    framing.at_time(s)                                  # [adaptive] the camera position that was in use at this moment (it can move mid-stream)
    reasons, m = [], {}

    ok, why = check_text(text_in(words, s, e))
    if not ok:
        reasons.append("never-clip content: " + why[0])

    sp = _speech_stats(words, s, e)
    m.update(sp)
    ctype = c.get("clip_type")
    g_words, g_wps, g_cov = settings.gate("MIN_WORDS_IN_CLIP", ctype), settings.gate("MIN_WORDS_PER_SECOND", ctype), settings.gate("MIN_SPEECH_COVERAGE", ctype)
    if sp["words"] < g_words:
        reasons.append(f"only {sp['words']} words spoken (min {g_words})")
    if sp["wps"] < g_wps:
        reasons.append(f"too little talking ({sp['wps']:.1f} words/s, min {g_wps})")
    if sp["coverage"] < g_cov:
        reasons.append(f"speech covers only {sp['coverage']:.0%} of the clip (min {g_cov:.0%})")

    clip_txt = text_in(words, s, e)
    ff = _filler_fraction(clip_txt)
    m["filler"] = round(ff, 2)
    if ff > settings.FILLER_MAX_FRACTION:
        reasons.append(f"{ff:.0%} of the words are filler expressions (max {settings.FILLER_MAX_FRACTION:.0%})")
    dis = _disfluency_fraction(clip_txt)
    m["disfluency"] = round(dis, 2)
    if dis > settings.DISFLUENCY_MAX_FRACTION:
        reasons.append(f"{dis:.0%} of the words are um/uh/like/you-know")
    if opens_on_filler(clip_txt):
        reasons.append("the clip opens on filler (um / so basically / alright guys)")

    try:
        y = decode_audio(vod_path, s, e, track=mic_track)
        db = rms_db_series(y, settings.AUDIO_SAMPLE_RATE, 0.1)
        muted = float((db < settings.AUDIO_DIGITAL_ZERO_DBFS).mean())
        m["muted_fraction"] = round(muted, 2)
        if muted > settings.MAX_MUTED_FRACTION:
            reasons.append(f"{muted:.0%} of the clip is muted/digital silence")
    except Exception as ex:
        reasons.append(f"audio could not be analysed ({ex})")

    try:
        mp = visual_analyzer.motion_profile(vod_path, s, e)
        m["motion_ratio"], m["longest_static_s"] = round(mp["motion_ratio"], 2), round(mp["longest_static_seconds"], 1)
        if mp["motion_ratio"] < settings.gate("MIN_MOTION_RATIO", ctype):
            reasons.append(f"gameplay panel changes in only {mp['motion_ratio']:.0%} of the clip (min {settings.gate('MIN_MOTION_RATIO', ctype):.0%})")
        if mp["longest_static_seconds"] > settings.gate("MAX_STATIC_RUN_SECONDS", ctype):
            reasons.append(f"gameplay panel frozen for {mp['longest_static_seconds']:.1f}s straight")
    except Exception as ex:
        reasons.append(f"video could not be analysed ({ex})")

    fsrc, fregion = visual_analyzer.face_region_for(vod_path, face_video)
    if settings.FACE_CHECK_ENABLED:
        fp = visual_analyzer.face_presence(vod_path, s, e, face_video=face_video)
        if fp.get("available"):
            m["face_presence"] = round(fp["presence"], 2)
            if fp["presence"] < settings.FACE_MIN_PRESENCE:
                reasons.append(f"face visible in only {fp['presence']:.0%} of the facecam crop (min {settings.FACE_MIN_PRESENCE:.0%})")
        else:
            m["face_presence"] = None

    # [14.6] BRB / chat / full-screen-camera / alert scenes pass the layout check but are not gameplay
    try:
        sm = visual_analyzer.scene_match(vod_path, s, e)
        m["scene_match"] = sm.get("gameplay_score")
        if sm.get("available") and not sm["ok"]:
            reasons.append("scene check: " + sm["reason"])
    except Exception as ex:
        m["scene_match"] = None

    # [3.1 / 13.9] opening expression: first 3 s must not be a flat face
    expr_score = None
    if settings.EXPRESSION_CHECK_ENABLED and visual_analyzer.HAVE_CV2:
        try:
            ex = expression.expression_score(fsrc, fregion, s)
            if ctype in settings.VISUAL_CLIP_TYPES:
                # a stare clip OPENS calm on purpose: the wide-eyed look comes later, so judge the best expression anywhere in the clip
                for t_ in (s + (e - s) * 0.35, s + (e - s) * 0.6, max(s, e - 5.0)):
                    alt = expression.expression_score(fsrc, fregion, t_)
                    if alt.get("available") and (not ex.get("available") or alt["score"] > ex["score"]):
                        ex = alt
            m["expression"], m["expression_method"] = ex.get("score"), ex.get("method")
            expr_score = ex.get("score") if ex.get("available") else None
            if ex.get("available") and ex["score"] < settings.EXPRESSION_MIN_SCORE:
                reasons.append(f"opening is a flat face (expression {ex['score']:.2f} < {settings.EXPRESSION_MIN_SCORE}, via {ex['method']})")
            elif not ex.get("available") and settings.EXPRESSION_REQUIRED:
                reasons.append("expression could not be measured (landmark model missing)")
        except Exception as exn:
            m["expression"] = None

    # [3.11] ShortFormContentValidator again, now on MEASURED evidence (real motion, real peak, real laughter)
    stats = sigmod.window_stats(signals, s, e) if signals else {}
    probe = dict(c)
    probe["has_in_game_action"] = bool(m.get("motion_ratio", 0) >= settings.gate("MIN_MOTION_RATIO", ctype)) if "motion_ratio" in m else c.get("has_in_game_action", True)
    if signals:
        probe["peak_energy_delta"] = stats.get("peak_energy_delta", 0.0)
        probe["has_collective_laughter"] = stats.get("has_collective_laughter", False) or bool(stats.get("beats"))
        if ctype in settings.VISUAL_CLIP_TYPES:                  # [style] a hush-then-release, a screen/game-audio spike or a voice peak counts as the climax
            try:
                probe["visual_peak"] = bool(sigmod.window_evidence(signals, s, e).get("fired"))
            except Exception:  # noqa: BLE001
                probe["visual_peak"] = False
        ok_v, why_v = clip_selector._short_form_validator().validate_clip_candidate(probe)
        if not ok_v:
            reasons.append(why_v.replace("Rejected: ", ""))

    # [3.9] fusion on all four parts now that visual + motion are measured
    audio_c = clip_selector.audio_component(stats) if signals else c.get("_audio_component")
    visual_c = None if expr_score is None else 10.0 * expr_score
    motion_c = None if "motion_ratio" not in m else 10.0 * min(1.0, m["motion_ratio"] / 0.6)
    fusion = clip_selector.fusion_score(c.get("_overall", 0.0), audio=audio_c, visual=visual_c, motion=motion_c)
    m["fusion"] = fusion
    c["_fusion"], c["_expression"] = fusion, expr_score
    if fusion < settings.FUSION_MIN_SCORE:
        reasons.append(f"fusion score {fusion:.1f} < {settings.FUSION_MIN_SCORE}")
    return (len(reasons) == 0), reasons, m


def select_final(vod_path, transcript_path, clips_path, face_video=None, signals=None, mic_track=None, video_id=None):
    """Validates the shortlist best-first and returns the path of the final clips file."""
    with open(clips_path, "r", encoding="utf-8") as f:
        shortlist = json.load(f)
    words = flat_words(load_transcript(transcript_path))

    if not visual_analyzer.HAVE_CV2 and settings.FACE_CHECK_ENABLED:
        print("[Validator] WARNING: opencv is not installed - the 'is there a face in the crop' check is OFF. "
              "Run: pip install opencv-python-headless")

    final, community = [], 0
    cap = settings.CLIPS_PER_SOURCE_MAX
    if getattr(settings, "BANK_ENABLED", False):
        try:                                         # the clip bank wants more than 3 per stream: a long stream has more good moments, and days to fill
            import clip_bank
            cap = clip_bank.clips_cap(media_duration(vod_path))
        except Exception as e:  # noqa: BLE001
            print(f"[Validator] bank clip cap unavailable ({e}); using CLIPS_PER_SOURCE_MAX")
    print(f"[Validator] Checking {len(shortlist)} shortlisted candidate(s) against the real footage (keeping at most {cap})...")
    for c in shortlist:
        if len(final) >= cap:
            break
        tag = f"{c['start']:.0f}s-{c['end']:.0f}s ({c.get('clip_type')})"
        if c.get("lane") == "community" and community >= settings.MAX_COMMUNITY_CLIPS_PER_SOURCE:
            print(f"[Validator]   skip {tag}: community-lane limit reached")
            continue
        if sum(1 for f_ in final if f_.get("clip_type") == c.get("clip_type")) >= settings.MAX_SAME_TYPE_PER_SOURCE:
            print(f"[Validator]   skip {tag}: already have {settings.MAX_SAME_TYPE_PER_SOURCE} '{c.get('clip_type')}' clips (variety)")
            continue
        if any(abs(c["start"] - f_["start"]) < settings.MIN_CLIP_SEPARATION_SECONDS for f_ in final):
            print(f"[Validator]   skip {tag}: too close to a clip already chosen")
            continue
        if settings.VALIDATE_ENABLED:
            ok, reasons, metrics = validate_candidate(vod_path, words, c, face_video=face_video, signals=signals, mic_track=mic_track)
            c["_validation"] = metrics
            if not ok:
                print(f"[Validator]   REJECT {tag}: " + "; ".join(reasons))
                for r_ in reasons:
                    metrics_log.log_rejection(video_id, c["start"], c["end"], "footage", r_, c)
                continue
            print(f"[Validator]   PASS   {tag}: {metrics}")
        final.append(c)
        if c.get("lane") == "community":
            community += 1

    out_path = clips_path.replace("_clips.json", "_final_clips.json")
    write_json(out_path, final)
    if not final:
        print("[Validator] Nothing survived. That is a valid result - better to post nothing than filler.")
    else:
        print(f"[Validator] {len(final)} clip(s) approved -> {out_path}")
    return out_path
