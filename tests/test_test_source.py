"""Test runs choose their video: [1] the stream in the test folder, or [2] download the latest stream. YouTube is checked read-only first."""
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import settings  # noqa: E402
import test_source as TS  # noqa: E402

GOOD = "1766000000|NA|20261214|was_live|6|Getting MARRIED on my MINECRAFT SERVER | the proposal"


class FakeYT:
    """Stands in for yt-dlp: a live stream, then a finished one."""
    def __init__(self, downloadable=True, reachable=True, duration="6"):
        self.downloadable, self.reachable, self.duration, self.calls = downloadable, reachable, duration, []

    def __call__(self, args, timeout=0):
        self.calls.append(args)
        if not self.reachable:
            return 1, "", "ERROR: Unable to download webpage: getaddrinfo failed"
        if "--flat-playlist" in args:
            return 0, "LIVE1\nGOOD1\nOLD1\n", ""
        url = args[-1]
        if "--simulate" in args:
            return (0, "137+140|1080|NA|4100000000\n", "") if self.downloadable else (1, "", "ERROR: Requested format is not available")
        if url.endswith("LIVE1"):
            return 0, "1766100000|NA|20261215|is_live|NA|Streaming right now\n", ""
        return 0, GOOD.replace("|6|", f"|{self.duration}|") + "\n", ""


def video(tmp_path, name="stream.mp4", seconds=6):
    p = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=25:duration={seconds}", "-f", "lavfi", "-i", f"sine=duration={seconds}",
                    "-c:v", "libx264", "-g", "25", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p)], check=True)
    return p


def sink():
    out = []
    return out, out.append


def test_latest_finished_stream_skips_a_live_stream_and_keeps_a_pipe_in_the_title():
    r = TS.find_latest_finished_stream("https://yt/@x/streams", min_minutes=0.05, runner=FakeYT())
    assert r["ok"] and r["id"] == "GOOD1" and r["title"] == "Getting MARRIED on my MINECRAFT SERVER | the proposal" and r["duration"] == 6.0
    assert any("is_live" in s for s in r["skipped"])


def test_download_check_simulates_and_never_downloads():
    yt = FakeYT()
    r = TS.check_downloadable("GOOD1", 1080, yt)
    assert r == {"ok": True, "format": "137+140", "height": 1080, "size_gb": 4.1}
    assert all("--simulate" in c for c in yt.calls)                                    # every call was a simulation
    bad = TS.check_downloadable("GOOD1", 1080, FakeYT(downloadable=False))
    assert not bad["ok"] and "not available" in bad["error"]


def test_folder_video_is_found_newest_first_and_the_tests_own_outputs_are_ignored(tmp_path):
    a, b = video(tmp_path, "old.mp4"), video(tmp_path, "new.mp4")
    video(tmp_path, "clip_01.mp4")
    os.utime(a, (1, 1))
    got = TS.find_test_video(str(tmp_path), min_minutes=0.05)
    assert got["name"] == "new.mp4" and got["others"] == ["old.mp4"]
    assert TS.find_test_video(str(tmp_path), min_minutes=5) is None                    # nothing is a full-length stream
    assert TS.find_test_video(str(tmp_path), 0.05, name="old.mp4")["name"] == "old.mp4"
    assert TS.find_test_video(str(tmp_path / "nope"), 1) is None


def test_choosing_the_folder_video_that_matches_the_latest_stream_adopts_its_real_id_and_title(tmp_path):
    video(tmp_path)
    out, say = sink()
    d = TS.choose_source(str(tmp_path), "https://yt/@x/streams", flag="folder", min_minutes=0.05, runner=FakeYT(), say=say)
    assert d["mode"] == "folder" and d["matched"] and d["video_id"] == "GOOD1" and d["title"].startswith("Getting MARRIED")
    text = "\n".join(out)
    assert "Download check: OK" in text and "1080p" in text and "same length as the latest YouTube stream" in text


def test_a_folder_video_of_a_different_length_gets_a_private_test_id(tmp_path):
    video(tmp_path)
    d = TS.choose_source(str(tmp_path), "u", flag="folder", min_minutes=0.05, runner=FakeYT(duration="11954"), say=lambda *_: None)
    assert not d["matched"] and d["video_id"].startswith("test_") and d["title"] is None and d["notes"]


def test_the_question_is_asked_with_two_options_and_the_answer_is_used(tmp_path):
    video(tmp_path)
    out, say = sink()
    answers = iter(["7", "2"])                                                         # a wrong answer is asked again
    d = TS.choose_source(str(tmp_path), "u", min_minutes=0.05, runner=FakeYT(), say=say, ask=lambda p: next(answers), interactive=True)
    text = "\n".join(out)
    assert "[1] The video in the test folder" in text and "[2] Download the latest stream from the YouTube page now" in text and "Please type 1 or 2" in text
    assert d["mode"] == "download" and d["video_id"] == "GOOD1" and d["path"] is None


def test_enter_alone_picks_the_folder_video_when_there_is_one(tmp_path):
    video(tmp_path)
    d = TS.choose_source(str(tmp_path), "u", min_minutes=0.05, runner=FakeYT(), say=lambda *_: None, ask=lambda p: "", interactive=True)
    assert d["mode"] == "folder"


def test_without_a_keyboard_it_does_not_hang(tmp_path):
    video(tmp_path)
    out, say = sink()
    d = TS.choose_source(str(tmp_path), "u", min_minutes=0.05, runner=FakeYT(), say=say, interactive=False)
    assert d["mode"] == "folder" and any("no keyboard attached" in l for l in out)


def test_empty_folder_defaults_to_the_download_and_says_option_1_is_empty(tmp_path):
    out, say = sink()
    d = TS.choose_source(str(tmp_path), "u", min_minutes=0.05, runner=FakeYT(), say=say, interactive=False)
    assert d["mode"] == "download" and any("nothing there" in l for l in out)
    with pytest.raises(SystemExit, match="Option 1 needs a full-length stream video"):
        TS.choose_source(str(tmp_path), "u", flag="folder", min_minutes=0.05, runner=FakeYT(), say=lambda *_: None)


def test_when_youtube_is_unreachable_the_folder_still_works_and_the_download_is_refused(tmp_path):
    video(tmp_path)
    out, say = sink()
    d = TS.choose_source(str(tmp_path), "u", min_minutes=0.05, runner=FakeYT(reachable=False), say=say, interactive=False)
    assert d["mode"] == "folder" and not d["matched"] and any("Could not read the channel" in l for l in out)
    with pytest.raises(SystemExit, match="Option 2 is unavailable"):
        TS.choose_source(str(tmp_path), "u", flag="download", min_minutes=0.05, runner=FakeYT(reachable=False), say=lambda *_: None)


def test_nothing_to_test_with_is_a_plain_message(tmp_path):
    with pytest.raises(SystemExit, match="Nothing to test with"):
        TS.choose_source(str(tmp_path), "u", min_minutes=0.05, runner=FakeYT(reachable=False), say=lambda *_: None, interactive=False)


def test_no_youtube_check_skips_every_network_call(tmp_path):
    video(tmp_path)
    yt = FakeYT()
    d = TS.choose_source(str(tmp_path), "u", check_youtube=False, flag="folder", min_minutes=0.05, runner=yt, say=lambda *_: None)
    assert yt.calls == [] and d["mode"] == "folder" and d["video_id"].startswith("test_")


# ------------------------------------------------------------------ the Shorts harness uses it
@pytest.fixture()
def harness(tmp_path, monkeypatch):
    import importlib
    h = importlib.import_module("test_pipeline_full")
    monkeypatch.setattr(settings, "TEST_OUTPUT_DIR", str(tmp_path / "test_videos"))
    monkeypatch.setattr(settings, "DOWNLOADS_DIR", str(tmp_path / "downloads"))
    monkeypatch.setattr(settings, "TEST_SOURCE_MIN_MINUTES", 0.05)
    os.makedirs(settings.TEST_OUTPUT_DIR)
    h.SOURCE_INFO.clear()
    return h


def test_harness_folder_mode_cleans_a_copy_and_never_touches_your_original(harness, monkeypatch):
    orig = video(__import__("pathlib").Path(settings.TEST_OUTPUT_DIR))
    size, mtime = orig.stat().st_size, orig.stat().st_mtime
    monkeypatch.setattr(TS, "run_ytdlp", FakeYT())
    path, vid, d = harness.resolve_test_source(["--source", "folder"])
    assert os.path.exists(orig) and orig.stat().st_size == size and orig.stat().st_mtime == mtime      # the original is untouched
    assert path != str(orig) and os.path.dirname(path) == settings.DOWNLOADS_DIR and os.path.basename(path).startswith("testsrc_")
    assert vid == "GOOD1" and harness.SOURCE_INFO["mode"] == "folder" and harness.SOURCE_INFO["title"].startswith("Getting MARRIED")
    assert harness.RESULTS["connectivity"]["download check (no download)"] == "OK"
    first = os.path.getmtime(path)
    path2, *_ = harness.resolve_test_source(["--source", "folder"])                                    # a second run reuses the prepared copy
    assert path2 == path and os.path.getmtime(path2) == first


def test_harness_download_mode_asks_the_production_downloader_for_exactly_the_latest_stream(harness, monkeypatch, tmp_path):
    import stream_watcher
    monkeypatch.setattr(TS, "run_ytdlp", FakeYT())
    calls = {}
    monkeypatch.setattr(stream_watcher, "scan_for_new_vods", lambda: calls.setdefault("scan", True))
    monkeypatch.setattr(stream_watcher, "_load_queue", lambda: {"vods": {"OLD1": {}, "GOOD1": {}, "OTHER": {}}})
    fake = tmp_path / "GOOD1.mp4"
    fake.write_bytes(b"x")

    def next_vod(skip_ids=()):
        calls["skip"] = sorted(skip_ids)
        return "GOOD1", str(fake)
    monkeypatch.setattr(stream_watcher, "next_vod", next_vod)
    path, vid, d = harness.resolve_test_source(["--source", "download", "--no-keep-copy"])
    assert calls["scan"] and calls["skip"] == ["OLD1", "OTHER"] and path == str(fake) and vid == "GOOD1"
    assert harness.RESULTS["connectivity"]["test source"] == "downloaded from YouTube"


def test_harness_main_flow_uses_the_chooser_and_passes_the_id_to_the_pipeline():
    src = open(os.path.join(os.path.dirname(__file__), "..", "src", "test_pipeline_full.py"), encoding="utf-8").read()
    assert "vod, _vid, _decision = resolve_test_source(args)" in src and 'video_id=SOURCE_INFO.get("video_id")' in src
    assert "Source video:" in src                                                                    # the report says where the video came from
