"""
Step 0: folder setup + 24-hour run guard.

FIX #15: the guard previously blocked EVERY subsequent run for 24h
regardless of whether the last run succeeded, and it ran before the scan
in the orchestrator, contradicting the documented "scans every run"
behaviour. Now: the guard only checks time elapsed since the last
SUCCESSFUL run (a failed run can retry immediately), and the orchestrator
is responsible for calling scan_for_new_vods() unconditionally before ever
consulting this guard - see the fixed orchestrator.py.
"""
import os
import sys
import json
from datetime import datetime, timedelta

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings


def setup_environment():
    for d in [settings.DOWNLOADS_DIR, settings.WORK_DIR, settings.PROCESSED_DIR,
              settings.LOG_DIR, settings.FONTS_DIR, settings.REJECTED_DIR, settings.CONFIG_DIR]:
        os.makedirs(d, exist_ok=True)
    print(f"[Init] Environment verified on {settings.BASE_DIR}")


def check_can_run_today(force: bool = False) -> bool:
    """[overhaul 18.8] force=True (or a recording-triggered run) bypasses the cooldown; the window is settings.RUN_GUARD_HOURS."""
    if force:
        print("[Guard] Forced / recording-triggered run - cooldown bypassed.")
        return True
    if not os.path.exists(settings.STATE_FILE):
        return True
    try:
        with open(settings.STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        last_run_str = data.get("last_run")
        last_run_success = data.get("success", False)
        if not last_run_str:
            return True

        # FIX #15: a failed run should never block a same-day retry - the
        # 24h cooldown only applies after a run that actually succeeded.
        if not last_run_success:
            print("[Guard] Last run failed - allowing an immediate retry.")
            return True

        last_run_time = datetime.fromisoformat(last_run_str)
        if datetime.now() - last_run_time >= timedelta(hours=settings.RUN_GUARD_HOURS):
            return True
        remaining = timedelta(hours=settings.RUN_GUARD_HOURS) - (datetime.now() - last_run_time)
        hours, rem = divmod(remaining.seconds, 3600)
        minutes, _ = divmod(rem, 60)
        print(f"[Guard] Already ran successfully today. Next run available in ~{hours}h {minutes}m.")
        return False
    except Exception as e:
        print(f"[Guard Error] Reading state file failed: {e}. Defaulting to run.")
        return True


def update_last_run(success: bool = True):
    data = {"last_run": datetime.now().isoformat(), "success": success}
    with open(settings.STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


if __name__ == "__main__":
    setup_environment()
    print("Can run today:", check_can_run_today())
