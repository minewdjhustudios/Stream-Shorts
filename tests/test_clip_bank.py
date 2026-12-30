"""Clip bank: one Short a day, never the same moment twice, memory that survives between streams."""
import os
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import settings  # noqa: E402
import clip_bank  # noqa: E402

TZ = ZoneInfo("Europe/London")
NOW = datetime(2026, 12, 15, 12, 0, tzinfo=TZ)


@pytest.fixture()
def bank(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CLIP_BANK_FILE", str(tmp_path / "bank.json"))
    monkeypatch.setattr(settings, "PUBLISHED_REGISTRY_FILE", str(tmp_path / "published.json"))
    monkeypatch.setattr(settings, "UPLOAD_SLOTS", ["19:00"])
    monkeypatch.setattr(settings, "BANK_SCHEDULE_HORIZON_DAYS", 3)
    monkeypatch.setattr(clip_bank, "_tz", lambda: TZ)
    return tmp_path


def mk(tmp, vid, start, kind="funny", overall=8.0, dur=30.0, lane="discovery"):
    p = tmp / f"{vid}_{int(start)}.mp4"
    p.write_bytes(b"x")
    return {"path": str(p), "title": f"{vid} {start}", "source_video_id": vid, "source_start": start, "source_end": start + dur,
            "duration": dur, "clip_type": kind, "overall": overall, "lane": lane, "description": "d"}


class Sched:
    def __init__(self, ok=True):
        self.calls, self.ok = [], ok

    def __call__(self, clip, slot):
        self.calls.append((clip["title"], slot))
        clip["youtube_id"] = "yt" + str(len(self.calls))
        return self.ok


def test_cap_scales_with_stream_length():
    assert clip_bank.clips_cap(1 * 3600) == 3          # floor
    assert clip_bank.clips_cap(4 * 3600) == 6
    assert clip_bank.clips_cap(20 * 3600) == 8         # ceiling


def test_one_per_day_best_first_and_no_reuse(bank):
    b = clip_bank.ClipBank()
    b.add([mk(bank, "s1", 100 * i, kind=f"t{i}", overall=9 - i) for i in range(5)], now=NOW)
    s = Sched()
    r = b.top_up(s, now=NOW)
    assert len(r["scheduled"]) == 3                                   # horizon = 3 days, one slot a day
    assert [c[1].date() for c in s.calls] == [NOW.date(), NOW.date() + timedelta(days=1), NOW.date() + timedelta(days=2)]
    assert s.calls[0][0] == "s1 0"                                    # the best clip goes first
    # a second top-up at the same moment does nothing: those days are booked
    s2 = Sched()
    assert b.top_up(s2, now=NOW)["scheduled"] == [] and s2.calls == []
    # next day: only the new day is filled, and never with a clip that is already scheduled
    s3 = Sched()
    b.top_up(s3, now=NOW + timedelta(days=1))
    used = {c[0] for c in s.calls}
    assert all(c[0] not in used for c in s3.calls)


def test_persists_between_runs_and_streams(bank):
    clip_bank.ClipBank().add([mk(bank, "s1", 0), mk(bank, "s1", 900, kind="b")], now=NOW)
    b2 = clip_bank.ClipBank()                                         # a fresh process: memory comes from the file
    assert b2.counts()["n_banked"] == 2
    s = Sched()
    b2.top_up(s, now=NOW, horizon_days=1)
    assert clip_bank.ClipBank().counts()["n_scheduled"] == 1


def test_repeat_of_scheduled_or_posted_moment_is_dropped(bank):
    b = clip_bank.ClipBank()
    b.add([mk(bank, "s1", 100)], now=NOW)
    b.top_up(Sched(), now=NOW, horizon_days=1)
    later = NOW + timedelta(days=5)                                   # long posted by now
    b.housekeeping(later)
    assert b.counts()["n_posted"] == 1
    res = b.add([mk(bank, "s1", 110)], now=later)                     # overlaps the posted one by ~90%
    assert res["repeats_dropped"] == 1 and res["added"] == 0
    assert b.add([mk(bank, "s1", 2000)], now=later)["added"] == 1     # a different moment of the same stream is fine
    assert b.add([mk(bank, "s2", 110)], now=later)["added"] == 1      # the same timestamp in a different stream is fine


def test_moment_already_in_published_registry_is_dropped(bank):
    from common import write_json
    write_json(settings.PUBLISHED_REGISTRY_FILE, [{"source_video_id": "s1", "source_start": 100, "duration": 30}])
    assert clip_bank.ClipBank().add([mk(bank, "s1", 105)], now=NOW)["repeats_dropped"] == 1


def test_variety_prefers_a_different_clip_type_when_scores_tie(bank):
    b = clip_bank.ClipBank()
    b.add([mk(bank, "s1", 0, kind="stare", overall=8), mk(bank, "s1", 500, kind="stare", overall=8), mk(bank, "s2", 0, kind="play", overall=8)], now=NOW)
    s = Sched()
    b.top_up(s, now=NOW, horizon_days=2)
    kinds = [next(c["clip_type"] for c in b.clips if c["title"] == t) for t, _ in s.calls]
    assert kinds[0] != kinds[1]


def test_empty_bank_skips_the_day_instead_of_repeating(bank):
    r = clip_bank.ClipBank().top_up(Sched(), now=NOW)
    assert r["scheduled"] == [] and len(r["empty_days"]) == 3


def test_failed_upload_leaves_the_clip_banked(bank):
    b = clip_bank.ClipBank()
    b.add([mk(bank, "s1", 0)], now=NOW)
    r = b.top_up(Sched(ok=False), now=NOW, horizon_days=1)
    assert r["scheduled"] == [] and b.counts()["n_banked"] == 1 and b.counts()["n_scheduled"] == 0


def test_old_clips_fade_and_evergreen_fades_slower_and_expiry(bank):
    b = clip_bank.ClipBank()
    b.add([mk(bank, "s1", 0, kind="funny", overall=8), mk(bank, "s1", 900, kind="insane_play", overall=8)], now=NOW)
    old = NOW + timedelta(days=40)
    f, e = b.clips
    assert b.effective_score(f, old, old, []) < b.effective_score(e, old, old, [])
    assert b.effective_score(f, old, old, []) < 8 * 0.99
    gone = NOW + timedelta(days=61)
    b.housekeeping(gone)
    assert b.counts()["n_expired"] == 2


def test_deleted_file_is_never_picked(bank):
    b = clip_bank.ClipBank()
    c = mk(bank, "s1", 0)
    b.add([c], now=NOW)
    os.remove(c["path"])
    assert b.pick(NOW + timedelta(days=1), NOW) is None


# ---------------------------------------------------------------- style + visual lane (Jack's signature moves)
def test_style_profile_ships_signature_moves_and_feeds_prompt():
    import style_profile
    p = style_profile.load()
    assert {m["clip_type"] for m in p["signature_moves"]} >= {"stealth_stare", "insane_play"}
    assert "stealth_stare" in style_profile.clip_type_lines(p)
    assert "DELIBERATE silence" in style_profile.persona_text(p)
    assert style_profile.type_bias("stealth_stare") > 1.0 and style_profile.type_bias("nonsense") == 1.0


def test_visual_gates_relax_only_visual_types():
    assert settings.gate("MIN_WORDS_IN_CLIP", "stealth_stare") < settings.gate("MIN_WORDS_IN_CLIP", "story")
    assert settings.gate("MAX_KEPT_SILENCE_SECONDS", "stealth_stare") > settings.gate("MAX_KEPT_SILENCE_SECONDS", "chat_banter")
    assert settings.gate("QC_MAX_SILENCE_RUN", "insane_play") > settings.gate("QC_MAX_SILENCE_RUN", None)
    assert settings.gate("SCORING_HARD_MINIMUMS", "story") == settings.SCORING_HARD_MINIMUMS


def test_short_form_validator_lets_a_visual_clip_through_on_hush_evidence_but_not_a_speech_clip():
    import clip_selector
    v = clip_selector.ShortFormContentValidator()
    base = {"involved_people": ["Jack"], "has_in_game_action": True, "scores": {"hook": 7, "payoff": 7, "context_independence": 5},
            "lane": "discovery", "peak_energy_delta": 0.0, "has_collective_laughter": False, "visual_peak": True}
    assert v.validate_clip_candidate(dict(base, clip_type="stealth_stare"))[0]
    assert not v.validate_clip_candidate(dict(base, clip_type="chat_banter"))[0]            # same scores fail the speech bar
    assert not v.validate_clip_candidate(dict(base, clip_type="stealth_stare", visual_peak=False))[0]   # no climax evidence at all


def test_hush_release_fires_on_a_released_hush_and_not_on_an_unreleased_one():
    import numpy as np
    import signals
    n = 900
    rng = np.random.default_rng(3)
    loud = -28 + rng.normal(0, 1.5, n)
    speech, laugh, arousal = np.ones(n) * 2, np.zeros(n), np.zeros(n)
    face = np.abs(rng.normal(1, .3, n))
    loud[200:215], speech[200:215], face[200:215] = -55, 0, 0.1          # hides, goes silent and still ...
    laugh[215:219], face[215:219] = 0.9, 3                                # ... then laughs
    loud[400:411], speech[400:411], face[400:411] = -55, 0, 0.1          # quiet and still, but never reacts
    h = signals.hush_release({"loud": loud, "speech": speech, "laughter": laugh, "arousal": arousal, "face": face, "duration": n, "mic_clean": True})
    assert (h[208:219] >= 0.6).all()
    assert not (h[395:420] >= 0.6).any()
    assert not (h[0:190] >= 0.6).any()


# ---------------------------------------------------------------- the TEST RUN must show exactly what production would do
def test_dry_run_plays_a_week_forward_without_touching_the_real_bank_or_uploading(bank, tmp_path):
    import clip_bank as cb
    clips = [mk(bank, "s1", 100 * i, kind=("stealth_stare" if i % 2 else "story"), overall=9 - 0.3 * i) for i in range(5)]
    clips.append(dict(mk(bank, "s1", 9999), rejected=True, reject_reason="qc"))
    out = tmp_path / "out"
    out.mkdir()
    text = cb.dry_run(clips, str(out), days=7, now=NOW)
    assert (out / "bank_plan.md").exists() and "Reuse check: OK" in text
    assert text.count("nothing unused left") == 2                     # 5 clips over 7 days: the last two days are skipped, never filled with a repeat
    assert "9999" not in text                                         # the rejected clip never enters the bank
    assert "VISUAL lane" not in text and "Visual-lane clips in this run (2)" in text
    assert not os.path.exists(settings.CLIP_BANK_FILE)                # production's bank file was never created or written


def test_the_test_harness_runs_the_style_and_bank_checks_and_calls_the_dry_run(capsys):
    import importlib
    h = importlib.import_module("test_pipeline_full")
    h.check_style_and_bank()
    out = capsys.readouterr().out
    assert "signature moves" in out and "stealth_stare" in out and "[Bank] enabled=True" in out
    assert h.RESULTS["connectivity"]["style profile"] == "OK" and h.RESULTS["connectivity"]["clip bank"] == "ON"
    src = open(h.__file__, encoding="utf-8").read()
    assert "clip_bank.dry_run(" in src and "check_style_and_bank();" in src          # the harness really calls them in its main flow


def test_the_harness_pipeline_is_the_production_pipeline():
    import inspect
    import pipeline_core
    src = open(os.path.join(os.path.dirname(__file__), "..", "src", "test_pipeline_full.py"), encoding="utf-8").read()
    assert "from pipeline_core import produce_clips" in src                              # same function production calls
    assert "produce_clips" in inspect.getsource(__import__("orchestrator"))
    assert "BANK_ENABLED" in inspect.getsource(__import__("clip_validator"))              # the bank's per-stream cap is applied inside produce_clips: test runs get it too
