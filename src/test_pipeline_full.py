"""
DRY-RUN TEST HARNESS. Runs the SAME pipeline_core.produce_clips() that
production uses, writes into test_videos\\, NEVER uploads (uploader.py is not
imported), and writes test_report.md with every acceptance test per clip.

Usage:
    python test_pipeline_full.py                  newest recent VOD (or newest already downloaded)
    python test_pipeline_full.py --refresh        re-transcribe / re-analyse
    python test_pipeline_full.py                  asks: [1] the stream video in test_videos\\  or  [2] download the latest stream from YouTube
    python test_pipeline_full.py --source folder|download   answer that question up front;  --test-file NAME  picks one file in test_videos\\;  --no-youtube-check
    python test_pipeline_full.py --vod PATH       use a specific video file (no question asked)
    python test_pipeline_full.py --any-age        allow VODs older than MAX_VOD_AGE_DAYS
    python test_pipeline_full.py --cache          reuse cached transcript/audio flags (fast tuning loop)
    python test_pipeline_full.py --recording PATH [--webcam PATH]   test on an OBS recording (mic track, isolated webcam)
    python test_pipeline_full.py --bank-days 10        how many days the clip-bank dry run plays forward (default 7)
    python test_pipeline_full.py --known 12:34,45:10   mark moments YOU know were funny; the timeline page shows whether the
                                                       evidence channels and the selector found them (then run probe_moments.py)
"""
import os
import shutil
import sys
import glob
import subprocess
import traceback

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))

import settings
from init_and_guard import setup_environment
from common import write_json

RESULTS = {"connectivity": {}, "pipeline": {}}


def _section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def check_tools():
    for tool in ("ffmpeg", "ffprobe", "yt-dlp"):
        try:
            flag = "--version" if tool == "yt-dlp" else "-version"
            out = (subprocess.run([tool, flag], capture_output=True, text=True).stdout.splitlines() or ["(no output)"])[0]
            print(f"[Tools] {tool}: {out[:60]}")
            RESULTS["connectivity"][tool] = "OK"
        except Exception:
            print(f"[Tools] {tool}: NOT FOUND (put ffmpeg.exe/ffprobe.exe in bin\\, pip install yt-dlp)")
            RESULTS["connectivity"][tool] = "MISSING"
    try:
        filt = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
        for f in ("subtitles", "loudnorm", "concat", "acompressor", "unsharp", "sendcmd", "afftdn", "deesser", "acrossfade",
                  "sidechaincompress", "alimiter", "blackdetect", "freezedetect", "equalizer"):
            ok = f" {f} " in filt
            RESULTS["connectivity"][f"ffmpeg filter {f}"] = "OK" if ok else "MISSING"
            if not ok:
                print(f"[Tools] ffmpeg is missing the '{f}' filter - use the gyan.dev 'full' or 'essentials' build.")
    except Exception:
        pass


def check_style_and_bank():
    """Shows that the personalised parts are actually switched on in THIS test run."""
    try:
        import style_profile, clip_bank
        p = style_profile.load()
        moves = [m["clip_type"] for m in p.get("signature_moves", [])]
        print(f"[Style] profile loaded from {style_profile.PROFILE_FILE if os.path.exists(style_profile.PROFILE_FILE) else style_profile._SHIPPED_FILE}: signature moves {moves}")
        print(f"[Style] visual lane: {settings.VISUAL_CLIP_TYPES} (gates: {settings.VISUAL_GATES})")
        print(f"[Bank] enabled={settings.BANK_ENABLED}, slots={settings.UPLOAD_SLOTS}, horizon={settings.BANK_SCHEDULE_HORIZON_DAYS} days, "
              f"clips per stream: {settings.CLIPS_PER_SOURCE_BANK_MIN}-{settings.CLIPS_PER_SOURCE_BANK_MAX} ({settings.CLIPS_PER_HOUR_OF_STREAM}/hour of stream)")
        RESULTS["connectivity"]["style profile"] = "OK" if moves else "NO SIGNATURE MOVES"
        RESULTS["connectivity"]["clip bank"] = "ON" if settings.BANK_ENABLED else "OFF"
        c = clip_bank.ClipBank().counts()
        print(f"[Bank] your REAL bank right now (read-only): {c}")
    except Exception as e:
        print(f"[Style] could not load: {e}")
        RESULTS["connectivity"]["style profile"] = "FAILED"


def check_tracked_crop():
    """[overhaul 14.4] Confirms YOUR ffmpeg build lets sendcmd drive crop x/y (tracked face window). If not, clips fall back to a static crop."""
    import tempfile
    d = tempfile.mkdtemp()
    cmd = os.path.join(d, "c.txt")
    with open(cmd, "w") as f:
        f.write("0.5 crop@fc x 100, crop@fc y 20;\n")
    r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=1.5", "-vf",
                        f"sendcmd=f='{cmd.replace(chr(92), '/').replace(':', chr(92) + ':')}',crop@fc=w=320:h=180:x=0:y=0", "-f", "null", "-"],
                       capture_output=True, text=True)
    ok = r.returncode == 0 and not r.stderr.strip()
    RESULTS["connectivity"]["tracked face crop (sendcmd)"] = "OK" if ok else "FAILED -> static crop fallback will be used"
    print(f"[Tools] tracked crop via sendcmd: {'OK' if ok else 'FAILED ' + r.stderr.strip()[:120]}")


def check_models():
    """Optional model files and packages (each missing one degrades gracefully; the line says what you lose)."""
    import importlib.util
    items = [("YuNet face detector", os.path.exists(settings.YUNET_MODEL_FILE), "models\\face_detection_yunet_2023mar.onnx - without it turned/looking-down faces are missed (Haar fallback)"),
             ("face_landmarker.task", os.path.exists(settings.FACE_LANDMARKER_FILE), "models\\face_landmarker.task - without it the expression check uses facecam movement only"),
             ("mediapipe package", importlib.util.find_spec("mediapipe") is not None, "pip install mediapipe - needed for blendshape expression scores"),
             ("RNNoise model", bool(settings.AUDIO_DENOISE_RNNOISE_MODEL) and os.path.exists(settings.AUDIO_DENOISE_RNNOISE_MODEL), "optional, mic-only track")]
    for name, ok, hint in items:
        RESULTS["connectivity"][name] = "OK" if ok else "not installed: " + hint
        print(f"[Models] {name}: {'OK' if ok else 'missing - ' + hint}")
    obs = settings.OBS_RECORDING_DIR
    RESULTS["connectivity"]["OBS recording source"] = (f"OK ({obs})" if obs and os.path.isdir(obs) else
                                                        "OFF - set OBS_RECORDING_DIR (clipping the YouTube copy is the biggest quality loss)")


def check_python_deps():
    import visual_analyzer
    RESULTS["connectivity"]["opencv (face checks)"] = "OK" if visual_analyzer.HAVE_CV2 else \
        "MISSING -> pip install opencv-python-headless"
    from font_utils import resolve_caption_font
    fam, found = resolve_caption_font()
    RESULTS["connectivity"]["caption font"] = f"OK ({fam})" if found else "MISSING -> put Montserrat-ExtraBold.ttf in library\\fonts"
    ref = "calibrated" if settings.FACE_REFERENCE else "not calibrated: that is fine, the webcam is now FOUND automatically on every stream (see [Layout] below)"
    RESULTS["connectivity"]["face layout reference"] = ref
    print(f"[Deps] opencv: {RESULTS['connectivity']['opencv (face checks)']}")
    print(f"[Deps] font: {RESULTS['connectivity']['caption font']}")
    print(f"[Deps] layout reference: {ref}")


def check_ollama():
    import requests
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        ok = any(settings.OLLAMA_MODEL.split(":")[0] in m for m in models)
        print(f"[Ollama] {'OK' if ok else 'REACHABLE (model not pulled)'}. Models: {models}")
        RESULTS["connectivity"]["ollama"] = "OK" if ok else "MODEL NOT PULLED"
    except Exception as e:
        print(f"[Ollama] FAILED: {e}")
        RESULTS["connectivity"]["ollama"] = f"FAILED: {e}"


def check_accounts():
    RESULTS["connectivity"]["youtube"] = ("OK (token present)" if os.path.exists(settings.YOUTUBE_TOKEN_FILE)
                                          else "SKIPPED (no token yet)")
    RESULTS["connectivity"]["tiktok"] = ("OK (credentials present)" if os.path.exists(settings.TIKTOK_CLIENT_KEY_FILE)
                                         else "SKIPPED (no credentials)")


def check_task_scheduler():
    for task in ["Stream Shorts Pipeline", "TikTok Poster - Lunch", "TikTok Poster - Evening"]:
        try:
            r = subprocess.run(["schtasks", "/query", "/tn", task], capture_output=True, text=True)
            status = "FOUND" if r.returncode == 0 else "NOT FOUND"
        except FileNotFoundError:
            status = "UNAVAILABLE"
        RESULTS["connectivity"][f"task:{task}"] = status


def get_test_vod(any_age):
    """Newest recent VOD. Old files lying in downloads\\ are NOT silently reused any more
    (that is how a two-month-old VOD got clipped)."""
    import stream_watcher
    from datetime import datetime, timedelta
    candidates = sorted(glob.glob(os.path.join(settings.DOWNLOADS_DIR, "*.mp4")), key=os.path.getmtime, reverse=True)
    if candidates:
        newest = candidates[0]
        age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(newest))
        if any_age or age <= timedelta(days=settings.MAX_VOD_AGE_DAYS):
            print(f"[Setup] Using existing VOD: {os.path.basename(newest)}")
            return newest
        print(f"[Setup] Ignoring {os.path.basename(newest)} (downloaded {age.days} days ago). Fetching a recent one.")
    stream_watcher.scan_for_new_vods()
    video_id, path = stream_watcher.next_vod()
    if not path:
        raise RuntimeError("No recent VODs available (nothing within the last "
                           f"{settings.MAX_VOD_AGE_DAYS} days). Use --vod PATH or --any-age to test on older footage.")
    return path


SOURCE_INFO = {}          # filled by resolve_test_source: where this run's video came from (shown in the report)


def resolve_test_source(args):
    """Test runs only. Checks YouTube (read-only), looks in test_videos\\ and asks which video to use: [1] the stream video in the test folder, or [2] download the
    latest stream. Returns (path, video_id, decision). The folder video goes through the SAME cleaning step as a download (its original is never touched); the
    download goes through the production downloader (stream_watcher), so the pipeline sees exactly what a real run would see."""
    import test_source
    import stream_watcher
    flag = args[args.index("--source") + 1] if "--source" in args else None
    d = test_source.choose_source(
        settings.TEST_OUTPUT_DIR, settings.CHANNEL_URL, flag=flag, check_youtube=("--no-youtube-check" not in args), max_height=settings.VOD_MAX_HEIGHT,
        min_minutes=settings.TEST_SOURCE_MIN_MINUTES, test_file=(args[args.index("--test-file") + 1] if "--test-file" in args else None))
    latest, dl = d.get("latest") or {}, d.get("download_check") or {}
    RESULTS["connectivity"]["youtube latest stream"] = "OK" if latest.get("ok") else f"UNREACHABLE ({latest.get('error', 'skipped')})"
    RESULTS["connectivity"]["download check (no download)"] = "OK" if dl.get("ok") else ("FAILED" if dl else "skipped")
    RESULTS["connectivity"]["test source"] = "test folder" if d["mode"] == "folder" else "downloaded from YouTube"
    if d["mode"] == "folder":
        path = stream_watcher.prepare_test_copy(d["path"], test_source.fingerprint(d["path"]))
    else:
        if "--any-age" in args:
            settings.MAX_VOD_AGE_DAYS = 10 ** 6
        stream_watcher.scan_for_new_vods()
        queue = stream_watcher._load_queue()
        vid, path = stream_watcher.next_vod(skip_ids=[i for i in queue["vods"] if i != d["video_id"]])
        if not path or vid != d["video_id"]:
            raise RuntimeError(f"The latest stream ({d['video_id']}) could not be downloaded by the normal pipeline (too old for MAX_VOD_AGE_DAYS="
                               f"{settings.MAX_VOD_AGE_DAYS}, shorter than MIN_VOD_MINUTES, or the download failed). Use --any-age, or put the video in {settings.TEST_OUTPUT_DIR}.")
        _offer_to_keep_copy(path, args)
    SOURCE_INFO.update({"mode": d["mode"], "video_id": d["video_id"], "title": d.get("title"), "matched": d["matched"], "file": d.get("path") or path, "notes": d["notes"]})
    return path, d["video_id"], d


def _offer_to_keep_copy(path, args):
    """After a download: keep it for next time as the test-folder video (hard link, so it costs no extra disk when on the same drive)."""
    if "--no-keep-copy" in args or not sys.stdin.isatty():
        return
    try:
        if input(f"Keep this download in {settings.TEST_OUTPUT_DIR} so later test runs can reuse it as option 1? [y/N] ").strip().lower() != "y":
            return
        dest = os.path.join(settings.TEST_OUTPUT_DIR, os.path.basename(path))
        if os.path.exists(dest):
            return
        try:
            os.link(path, dest)
        except OSError:
            shutil.copy2(path, dest)
        print(f"[TestSource] Saved: {dest}")
    except (EOFError, KeyboardInterrupt):
        pass


def write_report(results):
    src_line = []
    if SOURCE_INFO:
        src_line = [f"Source video: {'the test folder' if SOURCE_INFO['mode'] == 'folder' else 'downloaded from YouTube'} - {os.path.basename(str(SOURCE_INFO.get('file')))} "
                    f"(id {SOURCE_INFO['video_id']}" + (f", title \"{SOURCE_INFO['title']}\"" if SOURCE_INFO.get("title") else "") + ")", ""]
    try:
        import pipeline_core
        lay = pipeline_core.LAST_LAYOUT
    except Exception:
        lay = None
    if lay:
        src_line += [f"Webcam layout: {lay.get('reason')}" + (" **(auto-adapted)**" if lay.get("adapted") else ""), ""]
        if lay.get("low_res"):
            src_line += [f"**WARNING: the video is only {lay['frame'][0]}x{lay['frame'][1]}; face detection and the webcam crop are unreliable at this size.**", ""]
    lines = ["# Test run report", ""] + src_line + [f"Clips produced: {len([r for r in results if not r.get('rejected')])} "
             f"approved, {len([r for r in results if r.get('rejected')])} rejected", ""]
    for r in results:
        name = os.path.basename(r["path"]) if r.get("path") else "(dropped before render)"
        lines += [f"## {name}", ""]
        if r.get("rejected"):
            lines += [f"**REJECTED:** {r.get('reject_reason')}", ""]
        vis = r.get("clip_type") in settings.VISUAL_CLIP_TYPES
        lines += [f"- Title: {r.get('title')}", f"- Banner: {r.get('banner')}", f"- Lane/type: {r.get('lane')} / {r.get('clip_type')}"
                  + (" (VISUAL lane: judged on the relaxed speech/silence/motion gates, the picture carries it)" if vis else ""),
                  f"- Length: {r.get('duration')}s, edit mode: {r.get('edit_mode')}",
                  f"- Face present (source): {r.get('face_presence')}", f"- TikTok caption: {r.get('tiktok_caption')}",
                  f"- Source: {r.get('source_kind')} @ {r.get('fps')} fps, facecam upscale {r.get('facecam_upscale')}x, fusion {r.get('fusion')}, expression {r.get('expression')}",
                  f"- Title path: {r.get('title_path')}, needs review: {r.get('needs_review')} {r.get('review_reasons') or ''}", ""]
        qc = (r.get("qc") or {}).get("checks", {})
        for k, v in qc.items():
            lines.append(f"- [{'PASS' if v['ok'] else 'FAIL'}] {k}: {v['value']}")
        lines.append("")
    path = os.path.join(settings.TEST_OUTPUT_DIR, "test_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def print_summary():
    _section("SUMMARY")
    for k, v in RESULTS["connectivity"].items():
        print(f"  {k:35s} {v}")
    rendered = RESULTS["pipeline"].get("rendered")
    if rendered is None:
        print("  Pipeline did not finish - see log above.")
        return
    ok = [r for r in rendered if not r.get("rejected")]
    print(f"\n{len(ok)} clip(s) approved, {len(rendered) - len(ok)} rejected. Nothing uploaded anywhere.")
    for r in ok:
        print(f"  -> {r['path']}\n     Title: {r['title']}\n     {r['duration']:.1f}s | {r['lane']} | {r['clip_type']} | edit: {r['edit_mode']}")
    print(f"\nReport + preview frames: {settings.TEST_OUTPUT_DIR}")


if __name__ == "__main__":
    args = sys.argv[1:]
    try:
        setup_environment()
        os.makedirs(settings.TEST_OUTPUT_DIR, exist_ok=True)
        _section("CHECKS (read-only)")
        check_tools(); check_style_and_bank(); check_tracked_crop(); check_models(); check_python_deps(); check_ollama(); check_accounts(); check_task_scheduler()

        source = None
        if "--recording" in args:
            import source_resolver
            from clip_renderer import make_source
            rec = args[args.index("--recording") + 1]
            cam = args[args.index("--webcam") + 1] if "--webcam" in args else None
            d = source_resolver.build_obs_source(rec, cam)
            source = make_source(d["video"], **{k: d.get(k) for k in ("face_video", "mic_track", "game_track", "kind", "video_id")})
            source["discord_track"] = d.get("discord_track")
            vod = d["video"]
        elif "--vod" in args:
            vod = args[args.index("--vod") + 1]
        else:
            vod, _vid, _decision = resolve_test_source(args)

        try:
            from common import video_dims
            vw, vh = video_dims(vod)
            print(f"[Setup] VOD resolution: {vw}x{vh}")
            if vh < settings.VOD_MIN_HEIGHT_WARN:
                print(f"[Setup] WARNING: this file is only {vh}p. Face detection and the webcam crop will be unreliable. "
                      f"Delete it and run: python src\\stream_watcher.py  (it re-downloads sharper copies).")
        except Exception:
            pass
        from pipeline_core import produce_clips, LayoutMismatch
        _section("PIPELINE -> test_videos\\")
        try:
            results = produce_clips(vod, settings.TEST_OUTPUT_DIR,
                                    use_cache=("--cache" in args and "--refresh" not in args), previews=True,
                                    source=source, video_id=SOURCE_INFO.get("video_id"), refresh=("--refresh" in args),
                                    known_moments=(args[args.index("--known") + 1].split(",") if "--known" in args else None))
            RESULTS["pipeline"]["rendered"] = results
            print("[Report] " + write_report(results))
            _section("CLIP BANK DRY RUN (one Short a day, never reused; nothing is uploaded)")
            try:
                import clip_bank
                days = int(args[args.index("--bank-days") + 1]) if "--bank-days" in args else 7
                print(clip_bank.dry_run(results, settings.TEST_OUTPUT_DIR, days=days))
            except Exception:
                print("[Bank] dry run failed:")
                traceback.print_exc()
        except LayoutMismatch as e:
            print(f"\n[STOPPED] Layout check failed: {e}\n"
                  f"This is the safeguard working: this VOD would not be clipped in production either.\n"
                  f"If the layout IS current, run: python facecam_calibrator.py --auto \"{vod}\"")
    except Exception:
        print("\n[TEST FAILED]")
        traceback.print_exc()
    print_summary()
