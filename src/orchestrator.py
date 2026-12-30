"""
The REAL, full-automation entry point. Wired to Windows Task Scheduler.

v4 flow: [OBS recording if one is ready] else scan -> expire stale VODs -> guard -> newest recent VOD -> layout check
-> pipeline_core.produce_clips -> review flags -> upload only clips that passed every check -> analytics loop.

    python orchestrator.py                          normal scheduled run
    python orchestrator.py --force                  ignore the 24 h run guard
    python orchestrator.py --recording PATH         clip THIS finished OBS recording now (also bypasses the guard);
                                                    add --webcam PATH for an isolated webcam file
    python orchestrator.py --no-obs                 skip OBS recordings, use the YouTube VOD
"""
import os
import sys
import argparse
import traceback
from datetime import datetime

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))

import settings
from init_and_guard import setup_environment, check_can_run_today, update_last_run
import stream_watcher
import source_resolver
import stream_intel
from pipeline_core import produce_clips, LayoutMismatch
from clip_renderer import make_source
from uploader import queue_and_upload


class _Tee:
    """Mirror stdout/stderr to a log file (Task Scheduler discards console output)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def _setup_logging():
    os.makedirs(settings.LOG_DIR, exist_ok=True)
    for stream in (sys.__stdout__, sys.__stderr__):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    log_path = os.path.join(settings.LOG_DIR, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    log_file = open(log_path, "a", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    print(f"[Orchestrator] Logging this run to {log_path}")
    return log_file


def _finish_and_upload(results, source_label):
    good = [r for r in results if not r.get("rejected")]
    print(f"[Orchestrator] {len(good)} clip(s) passed every check, {len(results) - len(good)} rejected.")
    if good and settings.BANK_ENABLED:
        # [clip bank] every clip that passed goes into the persistent bank; the daily top-up (run at the end of every run) schedules ONE per
        # day, best first, and never the same moment twice.
        import clip_bank
        print(f"[Orchestrator] Clip bank: {clip_bank.ClipBank().add(good)}")
        return good
    if good:
        summary = queue_and_upload(good)
        print(f"[Orchestrator] Upload summary: {summary}")
        if summary.get("youtube_failed", 0) > 0:
            print("[Orchestrator] WARNING: a YouTube upload failed - the clip files remain in processed_clips\\ and can be uploaded manually.")
        if settings.REVIEW_GATE_ENABLED:
            print("[Orchestrator] TikTok items wait for approval: run  python src\\review_server.py  and approve them.")
    else:
        print("[Orchestrator] No clip cleared the quality bar. Posting nothing is the correct outcome here.")
    return good


def _run_obs(recording, webcam=None):
    print(f"[Orchestrator] Processing OBS recording {os.path.basename(recording)}")
    src_desc = source_resolver.build_obs_source(recording, webcam)
    source = make_source(src_desc["video"], **{k: src_desc.get(k) for k in ("face_video", "mic_track", "game_track", "kind", "video_id")})
    source["discord_track"] = src_desc.get("discord_track")
    results = produce_clips(src_desc["video"], settings.PROCESSED_DIR, source=source, video_id=src_desc["video_id"])
    _finish_and_upload(results, recording)
    source_resolver.mark_obs_processed(recording)
    if src_desc.get("youtube_id"):
        try:
            stream_watcher.mark_processed(src_desc["youtube_id"])                  # never clip the same stream twice
        except Exception:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--recording")
    ap.add_argument("--webcam")
    ap.add_argument("--no-obs", action="store_true")
    args = ap.parse_args(argv)

    log_file = _setup_logging()
    print(f"[Orchestrator] Starting run on {settings.BASE_DIR}")
    setup_environment()
    try:
        stream_intel.publish_glossary()
    except Exception:
        pass

    # recording-triggered: clip the moment the stream ends, no scan, no 24 h guard
    if args.recording:
        try:
            _run_obs(args.recording, args.webcam)
            update_last_run(success=True)
        except Exception:
            print("[Orchestrator] Recording run FAILED:")
            traceback.print_exc()
            update_last_run(success=False)
        finally:
            _analytics()
            log_file.close()
        return

    try:
        stream_watcher.scan_for_new_vods()          # also expires VODs older than MAX_VOD_AGE_DAYS
    except Exception as e:
        print(f"[Orchestrator] Channel scan failed ({e}) - continuing with whatever's already queued.")
        try:
            stream_watcher.expire_stale()
        except Exception:
            pass

    if not check_can_run_today(force=args.force):
        _analytics()
        log_file.close()
        return

    try:
        if settings.USE_OBS_RECORDING and not args.no_obs:
            recs = source_resolver.find_obs_recordings()
            if recs:
                _run_obs(recs[0])
                update_last_run(success=True)
                print("[Orchestrator] Pipeline complete (OBS recording).")
                return
            if settings.OBS_RECORDING_DIR:
                print("[Orchestrator] No finished OBS recording waiting - using the YouTube VOD.")

        skipped = set()
        for _ in range(4):                          # layout-skips fall through to the next newest VOD
            video_id, vod_path = stream_watcher.next_vod(skip_ids=skipped)
            if not video_id:
                update_last_run(success=True)
                print("[Orchestrator] Nothing recent to process. Done.")
                return

            print(f"[Orchestrator] Processing VOD {video_id}")
            try:
                results = produce_clips(vod_path, settings.PROCESSED_DIR, video_id=video_id)
            except LayoutMismatch as e:
                stream_watcher.mark_skipped(video_id, f"old/changed facecam layout: {e}")
                skipped.add(video_id)
                continue
            _finish_and_upload(results, vod_path)
            stream_watcher.mark_processed(video_id)
            update_last_run(success=True)
            print("[Orchestrator] Pipeline complete.")
            return
        update_last_run(success=True)
        print("[Orchestrator] Every candidate VOD was skipped (layout). Nothing to do.")
    except Exception:
        print("[Orchestrator] Pipeline FAILED:")
        traceback.print_exc()
        update_last_run(success=False)
    finally:
        _analytics()
        log_file.close()


def _daily_schedule():
    """[clip bank] One Short a day: top the schedule up from the bank on EVERY run, with or without a new stream. Never breaks a run."""
    if not getattr(settings, "BANK_ENABLED", False):
        return
    try:
        import clip_bank
        clip_bank.top_up_schedule()
    except Exception as e:
        print(f"[Orchestrator] daily schedule skipped ({e})")


def _analytics():
    """[overhaul 17] Pull 3/7-day numbers for what is already out. Never lets analytics break a run."""
    _daily_schedule()
    if not settings.ANALYTICS_ENABLED:
        return
    try:
        import analytics
        analytics.run_due()
    except Exception as e:
        print(f"[Orchestrator] analytics skipped ({e})")


if __name__ == "__main__":
    main()
