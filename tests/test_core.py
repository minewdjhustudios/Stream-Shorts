"""Pure-function tests [overhaul 18.7]: run with  python -m pytest tests -q   (needs ffmpeg on PATH for the synthetic-media ones)."""
import os
import subprocess
import numpy as np
import pytest
import settings


def words_from(text, t0=0.0, dur=0.3, gap=0.08):
    out, t = [], t0
    for w in text.split():
        out.append({"word": w, "start": t, "end": t + dur})
        t += dur + gap
    return out


# ---------------------------------------------------------------- content filter
@pytest.mark.parametrize("text,blocked", [
    ("I'm 12 blocks from the church", False), ("he's only 8 hearts", False), ("he's 2 for 2", False), ("I'm 40 feet up", False),
    ("college level difficulty", False), ("I'm 15 years old", True), ("I'm turning 17", True), ("she's 14 and she plays", True),
    ("my college exams are next week", True)])
def test_age_regex(text, blocked):
    from content_filter import check_text
    assert (not check_text(text)[0]) == blocked


def test_profanity_mask():
    from content_filter import mask_profanity
    assert mask_profanity("what the fuck") == "what the f***"
    assert mask_profanity("class assassin") == "class assassin"


# ----------------------------------------------------------------------- glossary
def test_glossary_variants_and_correction():
    import glossary, stream_intel
    assert stream_intel.same_entity("Yana", "Jana") and stream_intel.same_entity("Horsino", "Horsinho")
    assert not stream_intel.same_entity("Yana", "Murza")
    assert glossary.correct_words([{"word": "horsino", "start": 0, "end": 1}])[0]["word"] == "Horsinho"


# ------------------------------------------------------------------------ framing
def test_face_crop_inside_region_and_headroom():
    import framing
    rx, ry, rw, rh = framing.facecam_region_px(1920, 1080)
    crop, info = framing.face_crop(1920, 1080, (rx + 200, ry + 120, 160, 170))
    x, y, w, h = crop
    assert rx <= x and ry <= y and x + w <= rx + rw and y + h <= ry + rh
    assert info["upscale"] <= settings.FACE_MAX_UPSCALE + 0.05
    scalp = (ry + 120) - settings.FACE_SCALP_ALLOWANCE * 170
    if y > ry:                                              # not clamped by the region edge
        assert abs((scalp - y) / h - settings.FACE_HEADROOM_FRACTION) < 0.02


def test_game_plan_modes():
    import framing
    assert framing.game_plan(1920, 1080)["mode"] in ("fill", "fit_blur")


# -------------------------------------------------------------------- face tracker
def _samples(n=40, lost=(), outlier=None, drift_after=None):
    s = []
    for i in range(n):
        box = (400 + (3 * (i - drift_after) if drift_after and i > drift_after else 0), 200, 150, 160)
        if i == outlier:
            box = (900, 500, 60, 60)
        if i in lost:
            box = None
        s.append((i / 4, i / 4, box, []))
    return s


def test_tracker_drops_outlier_holds_and_rejects():
    import face_tracker as ft
    tr = ft.clean_track(_samples(outlier=10, lost=(15, 16)))
    assert not tr["reject"] and tr["longest_lost_seconds"] <= 0.75
    assert ft.clean_track(_samples(lost=range(6, 20)))["reject"]


def test_camera_deadband_and_ease():
    import face_tracker as ft
    still = ft.smooth_track([(100 + (i % 2), 100) for i in range(30)], 400, 300)
    assert max(c[0] for c in still) - min(c[0] for c in still) < 1.0          # jitter inside the dead band: camera holds
    moving = ft.smooth_track([(100, 100)] * 5 + [(300, 100)] * 25, 400, 300)
    assert moving[-1][0] > 250 and moving[6][0] < moving[-1][0]               # eases toward the face, not a jump


def test_keyframes_and_sendcmd(tmp_path):
    import face_tracker as ft
    kf = ft.keyframes([0, 1, 2], [(0, 0), (100, 50), (200, 100)], 2.0, step=0.5)
    assert kf[0][1:] == (0, 0) and kf[-1][1:] == (200, 100) and all(v % 2 == 0 for _, x, y in kf for v in (x, y))
    p = ft.write_sendcmd(str(tmp_path / "c.txt"), kf, "crop@fc")
    assert "crop@fc x" in open(p).read()


# ---------------------------------------------------------------------- selector
def test_sentences_and_exact_edges():
    import clip_selector as cs
    w = words_from("we cannot find the church.") + words_from("oh no there it is!", t0=5.0)
    sents = cs.build_sentences(w)
    assert len(sents) == 2 and sents[1]["start"] == pytest.approx(5.0)
    c = {"start_sentence": 1, "end_sentence": 1}
    assert cs.edges_from_sentences(c, sents, w)
    assert c["start"] == pytest.approx(5.0) and c["end"] > sents[1]["end"]
    assert cs.edges_from_sentences({"start_sentence": 5, "end_sentence": 9}, sents, w) is None      # invalid ids -> reject, never guess
    assert cs.edges_from_sentences({"start_sentence": "x"}, sents, w) is None


def _cand(**kw):
    base = {"never_clip": False, "lane": "discovery", "context_caption": "",
            "scores": {a: 8 for a in settings.SCORING_AXES}, "story": {"setup": "we are lost", "escalation": "a mob forms", "payoff": "found it"}}
    base.update(kw)
    return base


def test_gate_thresholds():
    import clip_selector as cs
    assert cs._gate(_cand()) is None
    assert "context_independence" in cs._gate(_cand(scores={**_cand()["scores"], "context_independence": 6}))
    assert "micro-story" in cs._gate(_cand(story={"setup": "x" * 6, "escalation": "", "payoff": ""}))
    assert cs._gate(_cand(never_clip=True))
    assert cs._gate(_cand(lane="community")) == "community clip without a context caption"


def test_short_form_validator():
    import clip_selector as cs
    v = cs.ShortFormContentValidator()
    good = _cand(involved_people=["Jack", "chat"], has_in_game_action=True, peak_energy_delta=0.6, has_collective_laughter=False)
    assert v.validate_clip_candidate(good)[0]
    assert not v.validate_clip_candidate({**good, "involved_people": ["Jack"], "has_in_game_action": False})[0]
    assert not v.validate_clip_candidate({**good, "peak_energy_delta": 0.1})[0]
    assert v.validate_clip_candidate({**good, "peak_energy_delta": 0.1, "has_collective_laughter": True})[0]


def test_fusion_renormalises_missing_parts():
    import clip_selector as cs
    assert cs.fusion_score(8.0) == 8.0
    assert cs.fusion_score(8, 8, 8, 8) == 8.0
    assert cs.fusion_score(10, 0, None, None) == pytest.approx(10 * 0.35 / 0.6, abs=0.01)


def test_micro_story_length():
    import clip_selector as cs
    assert cs.micro_story_length_ok({"start": 0, "end": 30}) is None
    assert cs.micro_story_length_ok({"start": 0, "end": 8})
    assert cs.micro_story_length_ok({"start": 0, "end": 70})


def test_full_selection_with_mocked_llm(monkeypatch, tmp_path):
    """Whole stage-1 + stage-2 selection with a scripted model: sentence ids -> exact times, gates, cold viewer, self-consistency, ranking."""
    import json, clip_selector as cs, llm_client
    words = []
    for k in range(6):                                               # six 6-s sentences
        words += words_from("we cannot find the church anywhere.", t0=k * 6.0, dur=0.25, gap=0.05)
    tr = [{"start": 0, "end": 36, "text": "", "words": words}]
    tp = tmp_path / "vid1_transcript.json"
    tp.write_text(json.dumps(tr))
    good = {"candidates": [
        {"start_sentence": 0, "end_sentence": 3, "hook_sentence": 1, "lane": "discovery", "clip_type": "deadpan_reaction",
         "hook_type": "line", "never_clip": False, "involved_people": ["Jack", "chat"], "on_screen_action": True,
         "story": {"setup": "cannot find it", "escalation": "mob forms", "payoff": "finds church"},
         "scores": {a: 9 for a in settings.SCORING_AXES}, "hook_text": "cannot find the church", "title": "Jack cannot find the church",
         "summary": "They search.", "reason": "ok"},
        {"start_sentence": 2, "end_sentence": 2, "scores": {a: 9 for a in settings.SCORING_AXES}, "story": {}},       # too short + no story
        {"start_sentence": 99, "end_sentence": 100, "scores": {a: 9 for a in settings.SCORING_AXES}}]}               # invalid ids
    calls = {"judge": 0}

    def fake_json(role, prompt, schema=None, **kw):
        if role == "chunk":
            return good, json.dumps(good)
        if role == "judge":
            calls["judge"] += 1
            return {"scores": {a: 9 for a in settings.SCORING_AXES}, "never_clip": False, "ends_on_payoff": True, "self_contained": True,
                    "story": good["candidates"][0]["story"]}, ""
        if role == "ranker":
            return {"ranking": [0]}, ""
        return None, ""

    monkeypatch.setattr(llm_client, "generate_json", fake_json)
    monkeypatch.setattr(llm_client, "generate", lambda *a, **k: ("A group searches for a church and finally finds it.", {}))
    monkeypatch.setattr(settings, "MICRO_STORY_MIN_SECONDS", 15)
    out = cs.select_clips(str(tp), None, signals=None, video_id="vid1")
    picks = json.load(open(out))
    assert len(picks) == 1 and picks[0]["start"] == pytest.approx(0.0) and calls["judge"] == settings.SELF_CONSISTENCY_RUNS
    assert picks[0]["_cold_summary"] and picks[0]["_judge"]["passes"] == settings.SELF_CONSISTENCY_RUNS
    rej = open(settings.REJECTION_LOG_FILE, encoding="utf-8").read()
    assert "invalid sentence ids" in rej and "micro-story" in rej


# ------------------------------------------------------------------------ signals
def test_prerank_peak_and_gap():
    import signals as sg
    n = 600
    laugh, loud = np.zeros(n), np.zeros(n)
    laugh[100:104] = 1
    laugh[400:403] = 1
    w = sg.prerank_windows(n, laugh, loud + np.random.default_rng(0).random(n) * 0.01, None, None, None, win=30, step=5, top_n=5, min_gap=120)
    starts = [a for a, _, _ in w]
    assert any(abs(s - 100) <= 30 for s in starts) and any(abs(s - 400) <= 30 for s in starts)
    assert all(abs(a - b) >= 120 for i, a in enumerate(starts) for b in starts[i + 1:])
    assert sg.prerank_windows(n, None, None, None, None, None) == []


def test_laughter_and_reaction_beat_on_synthetic_audio():
    import signals as sg
    sr, rng = 16000, np.random.default_rng(1)
    t = np.arange(sr * 50) / sr
    y = (0.02 * rng.standard_normal(len(t))).astype(np.float32)
    m = (t > 20) & (t < 26)
    y[m] += (0.25 * rng.standard_normal(m.sum()) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 5 * t[m])))).astype(np.float32)
    sp = np.zeros(50)
    lg = sg.laughter_per_second(y, sr, sp)
    assert lg[21:25].mean() > 0.25 > lg[2:15].mean()
    # scream after speech, then a lull -> beat; same scream with NO speech before -> no beat
    y2 = (0.02 * rng.standard_normal(len(t))).astype(np.float32)
    y2[(t > 35) & (t < 35.6)] += (0.5 * rng.standard_normal(((t > 35) & (t < 35.6)).sum())).astype(np.float32)
    y2[(t > 35.6) & (t < 37.5)] = 0.0005
    words = [{"word": "x", "start": s, "end": s + 0.3} for s in np.arange(31, 35.2, 0.4)]
    assert sg.reaction_beats(y2, sr, words)
    assert sg.reaction_beats(y2, sr, []) == []


def test_chat_parsing_and_anchor(tmp_path):
    import chat_analyzer as ca
    p = tmp_path / "chat.json"
    import json
    p.write_text(json.dumps([{"time": 100 + i * 0.1, "text": "KEKW KEKW LUL"} for i in range(30)] + [{"time": 5, "text": "hello"}]))
    msgs = ca.parse_chat_file(str(p))
    assert len(msgs) == 31 and ca.emote_hits("KEKW LUL ???") == 3
    assert ca.anchor_times(msgs, 300) and abs(ca.anchor_times(msgs, 300)[0] - 101) < 5


# ------------------------------------------------------------------- stream intel
def test_moment_index_and_gpu_lock():
    import stream_intel as si
    si.register_moment("abc", 100, 130, title="t", system="vod")
    assert si.overlapping_moments("abc", 120, 150, other_system="vod")
    assert not si.overlapping_moments("abc", 900, 930, other_system="vod")
    with si.gpu_lock("t1"):
        with si.gpu_lock("t1"):
            pass


# ----------------------------------------------------------------- captions/uploads
def test_caption_grouping_and_clamp():
    import subtitle_builder as sb
    w = words_from("we finally found the portal what the heck is that")
    groups = sb._group_words(w, 3)
    assert all(2 <= len(g) <= 4 for g in groups)
    assert sb._clamp_margin(1200, 200) <= settings.SAFE_ZONE_MAX_FROM_BOTTOM_PX - 200
    assert sb._clamp_margin(10, 100) == settings.SAFE_BOTTOM_PX


def test_slot_generation_unique_future():
    import uploader
    slots = uploader._generate_slot_times(3)
    assert len(slots) == 3 and len(set(slots)) == 3


# ------------------------------------------------------------- media (ffmpeg needed)
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("m") / "s.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=30", "-f", "lavfi", "-i",
                    "aevalsrc='if(lt(mod(t,10),4)+between(mod(t,10),5,6.4),0.3*sin(2*PI*220*t)*sin(2*PI*3*t),0.0001*random(0))':s=48000:d=30",
                    "-c:v", "libx264", "-c:a", "aac", p], check=True)
    return p


def test_edit_plan_cuts_dead_air_and_keeps_grid(synth):
    import edit_planner as ep
    w = words_from("hello there friends", 0.3) + words_from("again ok sure", 5.1) + words_from("and then more", 20.2) + words_from("done now", 25.0)
    plan = ep.plan_edit(synth, {"start": 0.0, "end": 28.0}, w, fps=30)
    assert plan["fps"] == pytest.approx(30)
    for p in plan["timeline"]:
        assert abs(p["dur"] * 30 - round(p["dur"] * 30)) < 1e-6          # every piece is a whole number of frames
    assert plan["removed_silence"] > 0


def test_onset_refinement_never_crosses_previous_word(synth):
    import edit_planner as ep
    w = [{"word": "a", "start": 0.0, "end": 0.4}, {"word": "b", "start": 0.45, "end": 0.7}]
    s = ep.refine_onset(synth, w, 0.45)
    assert 0.4 - 1e-6 <= s <= 0.45 + 1e-6


def test_fps_choice():
    import common
    assert common.choose_output_fps(src_fps=59.94) == 60 and common.choose_output_fps(src_fps=29.97) == 30


def test_audio_chain_renders_and_normalises(synth, tmp_path):
    import clip_renderer as cr, quality_check as qc
    plan = {"timeline": [{"src_start": 1.0, "dur": 4.0, "tl_start": 0, "kind": "body", "seam_in": "none", "tail_extra": 0.06},
                         {"src_start": 5.3, "dur": 4.0, "tl_start": 4.0, "kind": "body", "seam_in": "crossfade", "tail_extra": 0.0},
                         {"src_start": 12.0, "dur": 4.0, "tl_start": 8.0, "kind": "body", "seam_in": "fade", "tail_extra": 0.0}], "duration": 12.0}
    out = str(tmp_path / "a.wav")
    cr._render_audio_once(synth, plan, cr.make_source(synth), out, True, True)
    d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out], capture_output=True, text=True).stdout)
    assert d == pytest.approx(12.0, abs=0.01)                               # crossfade did not change the length (A/V stays in sync)
    assert abs(qc._measure_lufs(out) - settings.LOUDNESS_TARGET_LUFS) < 1.5
