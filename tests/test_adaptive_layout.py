"""The webcam can be anywhere: the pipeline finds it instead of refusing the stream. Synthetic videos with a bright 'face' box stand in for a webcam."""
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import settings  # noqa: E402
import framing  # noqa: E402
import layout_finder as LF  # noqa: E402
import visual_analyzer as VA  # noqa: E402


def make_video(path, w, h, boxes, seconds=40):
    """boxes: [(x, y, bw, bh, from_s, to_s)] bright rectangles on black. Concatenates segments so a box can move mid-stream."""
    parts = []
    for i, (x, y, bw, bh, a, b) in enumerate(boxes):
        part = f"{path}.{i}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:r=5:d={b - a}", "-vf",
                        f"drawbox=x={x}:y={y}:w={bw}:h={bh}:color=white:t=fill" if bw else "null", "-c:v", "libx264", "-g", "5", "-pix_fmt", "yuv420p", part], check=True)
        parts.append(part)
    lst = f"{path}.txt"
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", str(path)], check=True)
    return str(path)


def blob_detector(min_w=0):
    def detect(gray):
        if gray is None:
            return None
        ys, xs = np.nonzero(gray > 200)
        if len(xs) < 40:
            return None
        w = int(xs.max() - xs.min() + 1)
        if w < min_w:
            return None
        return (int(xs.min()), int(ys.min()), w, int(ys.max() - ys.min() + 1))
    return detect


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "LAYOUT_MEMORY_FILE", str(tmp_path / "layout_memory.json"))
    monkeypatch.setattr(settings, "LAYOUT_AUTO_ADAPT", True)
    monkeypatch.setattr(VA, "HAVE_CV2", True)
    monkeypatch.setattr(VA, "detect_face", blob_detector())
    framing.activate_layout(None)
    yield tmp_path
    framing.activate_layout(None)


def test_your_reported_case_a_webcam_at_the_bottom_left_is_found_not_refused(env):
    v = make_video(env / "stream.mp4", 1920, 1080, [(340, 706, 200, 230, 0, 40)])          # exactly where your run found the face
    r = VA.check_layout(v)
    assert r["ok"] and r["adapted"] and "AUTO-ADAPTED" in r["reason"]
    assert framing.adapted()
    rx, ry, rw, rh = framing.facecam_region_px(1920, 1080)
    assert rx <= 340 and ry <= 706 and rx + rw >= 540 and ry + rh >= 936                    # the face is inside the region every crop now uses
    crop, info = framing.face_crop(1920, 1080)                                              # no face tracked: the auto-found position is the reference
    assert info.get("used_reference") and crop[0] <= 440 <= crop[0] + crop[2]


def test_a_layout_that_matches_the_config_is_left_alone(env):
    v = make_video(env / "ok.mp4", 1920, 1080, [(300, 100, 200, 230, 0, 40)])                # inside the default top-left region (0,0,933,508)
    r = VA.check_layout(v)
    assert r["ok"] and not r.get("adapted") and not framing.adapted()


def test_the_second_run_recognises_a_remembered_spot_without_searching_the_frame(env, monkeypatch):
    v = make_video(env / "a.mp4", 1920, 1080, [(1500, 700, 220, 250, 0, 40)])
    assert VA.check_layout(v)["adapted"] and os.path.exists(settings.LAYOUT_MEMORY_FILE)
    framing.activate_layout(None)
    monkeypatch.setattr(VA, "_find_elsewhere", lambda *a, **k: pytest.fail("should have used the remembered spot, not searched the whole frame"))
    v2 = make_video(env / "b.mp4", 1920, 1080, [(1510, 705, 220, 250, 0, 40)])             # same corner, a few pixels different
    r = VA.check_layout(v2)
    assert r["ok"] and "earlier stream" in r["reason"]


def test_no_webcam_anywhere_is_refused_with_a_reason(env):
    v = make_video(env / "empty.mp4", 1920, 1080, [(0, 0, 0, 0, 0, 40)])
    r = VA.check_layout(v)
    assert not r["ok"] and "no stable webcam could be found anywhere" in r["reason"] and not framing.adapted()


def test_auto_adapt_can_be_switched_off_for_the_old_strict_behaviour(env, monkeypatch):
    monkeypatch.setattr(settings, "LAYOUT_AUTO_ADAPT", False)
    v = make_video(env / "x.mp4", 1920, 1080, [(340, 706, 200, 230, 0, 40)])
    r = VA.check_layout(v)
    assert not r["ok"] and not framing.adapted()


def test_a_camera_that_moves_mid_stream_gets_a_region_per_moment(env):
    v = make_video(env / "moved.mp4", 1920, 1080, [(1500, 60, 200, 230, 0, 30), (100, 700, 200, 230, 30, 70)])
    r = VA.check_layout(v)
    assert r["ok"] and r["adapted"] and len(r["layout"]["segments"]) == 2 and r["layout"]["moved_during_stream"]
    framing.at_time(5)
    early = framing.facecam_region_px(1920, 1080)
    framing.at_time(60)
    late = framing.facecam_region_px(1920, 1080)
    assert early[0] > 1000 and late[0] < 600                                                # top-right early, bottom-left later


def test_a_small_face_in_a_640x360_video_is_still_found_because_small_frames_are_enlarged(env, monkeypatch):
    monkeypatch.setattr(VA, "detect_face", blob_detector(min_w=100))                         # a detector that cannot see a 67 px face at native size
    v = make_video(env / "low.mp4", 640, 360, [(113, 235, 67, 78, 0, 40)])
    r = VA.check_layout(v)
    assert r["low_res"] and r["ok"] and r["adapted"], r["reason"]
    rx, ry, rw, rh = framing.facecam_region_px(640, 360)
    assert rx <= 113 and ry <= 235 and rx + rw >= 180


def test_low_resolution_is_flagged_in_the_result_and_the_pipeline_says_so(env, capsys):
    import pipeline_core
    src = open(pipeline_core.__file__, encoding="utf-8").read()
    assert "layout.get(\"low_res\")" in src and "is only" in src and "LAST_LAYOUT" in src


def test_the_pure_finder_ignores_a_guest_face_that_is_seen_alternately():
    d = [(t, (1400, 50, 200, 230)) for t in range(60, 1200, 100)] + [(t, (300, 600, 180, 200)) for t in range(110, 1200, 200)]
    lay = LF.build_layout(d, 16, 1920, 1080, duration=1300)
    assert lay["ok"] and len(lay["segments"]) == 1 and len(lay["other_faces"]) == 1
    assert lay["segments"][0]["face_n"][0] > 0.7                                            # it follows the stable one (top right), not the guest


def test_the_harness_report_carries_the_layout_line():
    src = open(os.path.join(os.path.dirname(__file__), "..", "src", "test_pipeline_full.py"), encoding="utf-8").read()
    assert "Webcam layout:" in src and "pipeline_core.LAST_LAYOUT" in src and "FOUND automatically" in src
