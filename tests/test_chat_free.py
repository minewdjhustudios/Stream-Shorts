"""Tests for the chat-free evidence engine (v5)."""
import json
import subprocess
import numpy as np
import pytest
import settings


def make_sig(n=600, **over):
    z = np.zeros(n)
    sig = {"duration": float(n), "loud": z - 40, "speech": z, "laughter": z.copy(), "arousal": z.copy(), "text": z.copy(),
           "face": z.copy() + 0.01, "screen": z.copy() + 0.01, "game_audio": None, "overlap": None, "chat": None, "beats": [], "cues": [],
           "chat_reliable": False}
    sig.update(over)
    return sig


def rng_noise(n, seed=0, scale=0.05):
    return np.abs(np.random.default_rng(seed).normal(0, scale, n))


def test_arousal_separates_excited_from_calm():
    import vocal_arousal as va
    sr, T = 16000, 60
    t = np.arange(sr * T) / sr
    rng = np.random.default_rng(2)
    voice = lambda f0, a: a * sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
    y = np.where((t > 40) & (t < 43), voice(260, 0.35) * (1 + 0.3 * np.sin(2 * np.pi * 4 * t)), voice(120, 0.08)).astype(np.float32)
    y += (0.003 * rng.standard_normal(len(t))).astype(np.float32)
    wps = np.full(T, 2.5)
    wps[40:43] = 6
    a = va.arousal_per_second(y, sr, wps)["arousal"]
    assert a[40:43].mean() > 0.6 and a[5:35].mean() < 0.2


def test_text_cues_detect_deadpan_friendly_patterns():
    import text_signals as ts
    spec = [("no", 30.0), ("no", 30.3), ("no", 30.6), ("oh", 40), ("my", 40.2), ("god!", 40.4), ("ha", 50), ("ha", 50.3), ("ha", 50.6)]
    words = [{"word": w, "start": t, "end": t + 0.25} for w, t in spec]
    types = {c["type"] for c in ts.cue_list(words)}
    assert {"repetition", "reaction", "laugh"} <= types


def test_text_callback_running_gag():
    import text_signals as ts
    words = []
    for t in (100, 400, 900):
        for i, w in enumerate("the sandwich incident again".split()):
            words.append({"word": w, "start": t + i * 0.3, "end": t + i * 0.3 + 0.25})
    assert any(c["type"] == "callback" for c in ts.cue_list(words))


def test_convergence_beats_a_single_loud_channel():
    import signals as sg
    n = 600
    arousal = rng_noise(n) * 0.2
    arousal[100:104] = 1.0                                    # one channel only at 100 s
    face, screen, text = rng_noise(n, 1), rng_noise(n, 2), np.zeros(n)
    arousal[300:304] = 1.0                                    # three channels together at 300 s
    face[300:304] = face.max() * 6
    screen[300:304] = screen.max() * 6
    text[300:304] = 0.9
    sig = make_sig(n, arousal=arousal, face=face, screen=screen, text=text, loud=np.full(n, -30.0))
    pre = sg.prerank_windows_v2(sig, win=20, step=5, top_n=3, min_gap=60)
    assert pre and abs(pre[0][0] - 290) <= 20                 # the converging moment ranks first
    ev = sg.window_evidence(sig, 295, 310)
    assert ev["convergence"] >= 3 and {"voice", "text"} <= set(ev["fired"])
    assert sg.window_evidence(sig, 100, 115)["convergence"] < 2


def test_chat_ignored_when_it_does_not_track_the_stream():
    import signals as sg
    n = 900
    voice = np.zeros(n)
    voice[100:110] = voice[400:410] = voice[700:710] = 1.0
    arousal = voice.copy()
    track = np.convolve(voice, np.ones(5), mode="same") * 20 + rng_noise(n, 3) * 5          # chat reacts to the stream
    spam = np.zeros(n)
    spam[::37] = 40                                                                          # chat spamming on its own schedule
    s_good = make_sig(n, arousal=arousal, chat=track)
    s_off = make_sig(n, arousal=arousal, chat=spam)
    s_none = make_sig(n, arousal=arousal, chat=np.zeros(n))
    assert sg.chat_reliability(s_good)[0] is True
    assert sg.chat_reliability(s_off)[0] is False
    ok, _ = sg.chat_reliability(s_none)
    assert ok is False and "silent" in s_none["chat_why"]
    s_off["chat_reliable"] = False
    assert "audience" not in sg.family_units(s_off)


def test_chat_burst_needs_corroboration():
    import signals as sg
    n = 600
    arousal = np.zeros(n)
    arousal[200:204] = 1.0
    sig = make_sig(n, arousal=arousal, chat=np.ones(n), chat_reliable=True)
    kept = sg.corroborated_anchors(sig, [202, 450])
    assert kept == [202]                                       # the burst at 450 s has nothing else behind it
    assert sg.corroborated_anchors(make_sig(n, arousal=arousal, chat_reliable=False), [202]) == []


def test_window_stats_composite_calls_deadpan_with_strong_text_not_flat():
    import signals as sg
    text = np.zeros(300)
    text[100:103] = 0.9
    st = sg.window_stats(make_sig(300, text=text, loud=np.full(300, -35.0)), 95, 120)
    assert st["peak_energy_delta"] >= 0.7 and "text" in st["fired"]


def test_learned_weights_recover_the_informative_channel():
    import calibrate_weights as cw
    rng = np.random.default_rng(0)
    X = rng.random((120, 5)) * 0.4
    y = (rng.random(120) < 0.5).astype(float)
    X[:, 1] += y * 0.5                                         # only "text" carries the label
    w, b = cw.fit(X, y)
    wt = cw.weights_from(w)
    assert max(wt, key=wt.get) == "text"
    assert cw.cross_val(X, y) > 0.8


def test_family_weights_use_learned_file(tmp_path, monkeypatch):
    import signals as sg
    p = tmp_path / "lw.json"
    p.write_text(json.dumps({"n": 99, "weights": {"voice": 0.1, "text": 0.9}}))
    monkeypatch.setattr(settings, "LEARNED_WEIGHTS_FILE", str(p))
    w = sg.family_weights({"voice", "text"})
    assert w["text"] > w["voice"] and sum(w.values()) == pytest.approx(1.0)


def test_timeline_and_probe_render(tmp_path):
    import signals as sg, timeline_report as tr
    n = 400
    a = np.zeros(n)
    a[100:104] = 1.0
    out = tr.write_timeline(make_sig(n, arousal=a), str(tmp_path / "t.html"), prerank=[(90, 120, 1.0)],
                            shortlist=[{"start": 92, "end": 118}], final=[], known=[tr.parse_ts("1:41")])
    page = open(out, encoding="utf-8").read()
    assert "<svg" in page and "known moment" in page and tr.parse_ts("1:02:03") == 3723


def test_selector_uncorroborated_candidate_needs_unanimity(monkeypatch, tmp_path):
    import clip_selector as cs, llm_client
    words = []
    for k in range(6):
        for i, w in enumerate("we cannot find the church anywhere.".split()):
            words.append({"word": w, "start": k * 6.0 + i * 0.3, "end": k * 6.0 + i * 0.3 + 0.25})
    tp = tmp_path / "v9_transcript.json"
    tp.write_text(json.dumps([{"start": 0, "end": 36, "text": "", "words": words}]))
    cand = {"start_sentence": 0, "end_sentence": 3, "hook_sentence": 1, "lane": "discovery", "clip_type": "deadpan_reaction", "hook_type": "line",
            "never_clip": False, "involved_people": ["Jack", "chat"], "on_screen_action": True,
            "story": {"setup": "cannot find it", "escalation": "mob forms", "payoff": "finds church"},
            "scores": {a: 9 for a in settings.SCORING_AXES}, "title": "t", "summary": "s", "reason": "r"}
    state = {"fail_one": True}

    def fake_json(role, prompt, schema=None, **kw):
        if role == "chunk":
            return {"chunk_summary": "searching", "candidates": [json.loads(json.dumps(cand))]}, ""
        if role == "judge":
            sc = 9 if not state["fail_one"] else 5
            state["fail_one"] = False                        # first judge run weak, the rest strong -> 2/3 only
            return {"scores": {a: sc for a in settings.SCORING_AXES}, "never_clip": False, "ends_on_payoff": True, "self_contained": True,
                    "story": cand["story"]}, ""
        return {"ranking": [0]}, ""

    monkeypatch.setattr(llm_client, "generate_json", fake_json)
    monkeypatch.setattr(llm_client, "generate", lambda *a, **k: ("A group looks for a church and finds it.", {}))
    quiet = make_sig(40, loud=np.full(40, -30.0))               # nothing fires: deadpan, uncorroborated
    out = cs.select_clips(str(tp), None, signals=None, video_id="v9a")
    assert len(json.load(open(out))) == 1                       # without signals the normal 2-of-3 rule applies
    # With signals that corroborate nothing, a 2/3 judge result must be rejected (needs unanimity) ...
    state["fail_one"] = True
    sig = make_sig(40, loud=np.full(40, -30.0))
    sig["arousal"] = np.zeros(40)
    monkeypatch.setattr(cs, "signals_window_stats", lambda s, a, b: {"peak_energy_delta": 0.6, "has_collective_laughter": False, "fired": [],
                                                                      "convergence": 0, "evidence": {}, "beats": []})
    out = cs.select_clips(str(tp), None, signals=sig, video_id="v9b")
    assert json.load(open(out)) == []
    # ... but is accepted when a chat-free channel backs it
    state["fail_one"] = True
    monkeypatch.setattr(cs, "signals_window_stats", lambda s, a, b: {"peak_energy_delta": 0.6, "has_collective_laughter": False, "fired": ["voice"],
                                                                      "convergence": 1, "evidence": {"fired": ["voice"]}, "beats": []})
    out = cs.select_clips(str(tp), None, signals=sig, video_id="v9c")
    assert len(json.load(open(out))) == 1


def test_laughter_tail_extends_only_into_silence():
    import clip_selector as cs
    lg = np.zeros(100)
    lg[30:34] = 0.8
    words = [{"word": "x", "start": 20.0, "end": 29.6}, {"word": "y", "start": 40.0, "end": 41.0}]
    c = {"start": 20.0, "end": 29.8}
    cs._extend_laughter_tail(c, {"laughter": lg}, words)
    assert 29.8 < c["end"] <= 31.4
    c2 = {"start": 20.0, "end": 29.8}
    words2 = [{"word": "x", "start": 20.0, "end": 29.6}, {"word": "y", "start": 30.2, "end": 31.0}]
    cs._extend_laughter_tail(c2, {"laughter": lg}, words2)
    assert c2["end"] <= 30.2


def test_compute_signals_end_to_end_on_synthetic_stream(tmp_path):
    import signals as sg
    p = str(tmp_path / "s.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=10:d=40", "-f", "lavfi", "-i",
                    "aevalsrc='0.1*sin(2*PI*140*t)*(1+0.5*between(t,20,24))*(1+2*between(t,20,24))':s=48000:d=40", "-f", "lavfi", "-i",
                    "aevalsrc='0.05*sin(2*PI*90*t)+0.6*between(t,30,30.4)*sin(2*PI*500*t)':s=48000:d=40",
                    "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "libx264", "-c:a", "aac", p], check=True)
    words = [{"word": w, "start": 18 + i * 0.4, "end": 18.3 + i * 0.4} for i, w in enumerate(["oh", "my", "god!", "no", "no", "no", "what", "is", "that?"])]
    sig = sg.compute_signals(p, words, mic_track=0, face_region=(0, 0, 320, 180), screen_area=(0, 0, 640, 360), game_track=1,
                             cache_key="e2e_syn", use_cache=False)
    for k in ("arousal", "text", "face", "screen", "game_audio", "laughter"):
        assert sig.get(k) is not None and len(sig[k]) >= 39, k
    ev = sg.window_evidence(sig, 15, 35)
    assert ev["fired"] and "text" in ev["fired"]
    assert sig["game_audio"][30] > sig["game_audio"][10]       # the game-track spike is seen
    again = sg.compute_signals(p, words, mic_track=0, cache_key="e2e_syn", use_cache=True)
    assert len(again["cues"]) == len(sig["cues"]) and isinstance(again["beats"], list)
