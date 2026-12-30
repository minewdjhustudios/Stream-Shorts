"""
Step 7: YouTube scheduled upload (upload now, publish later) + TikTok
queue (TikTok can't schedule server-side, so a companion script posts at
the actual slot time - see tiktok_poster.py).
"""
import os
import sys
import json
from datetime import datetime, timedelta

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import metrics_log
import stream_intel
import time
from common import read_json, write_json


def _tz():
    """UK time for the posting slots (needs `pip install tzdata` on Windows); falls back to the PC clock."""
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(settings.UPLOAD_TIMEZONE)
    except Exception:
        print("[Uploader] WARNING: timezone data unavailable (pip install tzdata) - using the PC's local time.")
        return None

YOUTUBE_SCOPES = settings.YOUTUBE_SCOPES      # upload + read + analytics [overhaul 17.1]; re-authorise once: python src\\uploader.py --reauth


def _creds(force_reauth=False):
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request

    creds = None
    if force_reauth and os.path.exists(settings.YOUTUBE_TOKEN_FILE):
        os.replace(settings.YOUTUBE_TOKEN_FILE, settings.YOUTUBE_TOKEN_FILE + ".bak")
    if os.path.exists(settings.YOUTUBE_TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(settings.YOUTUBE_TOKEN_FILE)   # keeps whatever scopes it was granted with
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as e:
                # If the Google Cloud OAuth app is in "Testing" mode, refresh tokens expire after 7 days regardless of use.
                raise RuntimeError(
                    "YouTube token refresh failed. If this app is in 'Testing' publishing status "
                    "in Google Cloud Console, refresh tokens expire after 7 days - re-authorize "
                    "manually (python src\\uploader.py --reauth) or move the app out of Testing. Original error: " + str(e))
        else:
            # Opens a browser and BLOCKS: complete the first authorisation interactively, never from an unattended task.
            flow = InstalledAppFlow.from_client_secrets_file(settings.YOUTUBE_CLIENT_SECRETS, YOUTUBE_SCOPES)
            creds = flow.run_local_server(port=0)
        with open(settings.YOUTUBE_TOKEN_FILE, "w", encoding="utf-8") as f:
            f.write(creds.to_json())
    return creds


def _get_youtube_service(force_reauth=False):
    from googleapiclient.discovery import build
    return build("youtube", "v3", credentials=_creds(force_reauth))


def _get_analytics_service():
    """YouTube Analytics API client; None if the token was granted without the analytics scope (run --reauth once)."""
    from googleapiclient.discovery import build
    creds = _creds()
    if not creds.has_scopes(["https://www.googleapis.com/auth/yt-analytics.readonly"]):
        print("[Analytics] The saved YouTube token has no analytics scope. Run once: python src\\uploader.py --reauth")
        return None
    return build("youtubeAnalytics", "v2", credentials=creds)


def _build_public_title(raw_title):
    """Natural, searchable title (no hashtag suffix needed: Shorts are detected from format),
    hard-capped at YouTube's 100 characters."""
    return raw_title[:settings.YOUTUBE_TITLE_MAX_LEN].rstrip()


def upload_youtube(clip, publish_at_iso):
    if not settings.YOUTUBE_UPLOAD_ENABLED:
        print("[YouTube] SKIPPED - disabled in settings.")
        return None
    if not os.path.exists(settings.YOUTUBE_CLIENT_SECRETS):
        print(f"[YouTube] SKIPPED - no client secret at {settings.YOUTUBE_CLIENT_SECRETS}")
        return None

    from googleapiclient.http import MediaFileUpload
    youtube = _get_youtube_service()
    public_title = _build_public_title(clip["title"])
    body = {
        "snippet": {"title": public_title, "description": clip["description"],
                    "tags": clip.get("tags") or settings.DEFAULT_TAGS, "categoryId": settings.YOUTUBE_CATEGORY_ID,
                    "defaultLanguage": "en", "defaultAudioLanguage": "en"},
        "status": {"privacyStatus": "private", "publishAt": publish_at_iso, "selfDeclaredMadeForKids": False},
        # An unaudited YouTube API project is restricted to private uploads regardless of this request;
        # nothing to change here once the project passes YouTube's audit.
    }
    media = MediaFileUpload(clip["path"], chunksize=settings.YOUTUBE_UPLOAD_CHUNK_BYTES, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = _resumable_upload(request)
    video_id = response["id"]
    clip["youtube_id"] = video_id
    print(f"[YouTube] Scheduled '{public_title}' -> https://youtu.be/{video_id} (publishes {publish_at_iso})")
    return video_id


def _resumable_upload(request):
    """[overhaul 18.3] Chunked resumable upload with exponential backoff: one network blip no longer fails the clip."""
    from googleapiclient.errors import HttpError
    retriable_status = (500, 502, 503, 504)
    response, attempt = None, 0
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                print(f"[YouTube]   uploaded {int(status.progress() * 100)}%")
            attempt = 0
        except HttpError as e:
            if e.resp.status not in retriable_status:
                raise
            err = f"HTTP {e.resp.status}"
        except (ConnectionError, TimeoutError, OSError) as e:
            err = f"{type(e).__name__}: {e}"
        else:
            continue
        attempt += 1
        if attempt > settings.YOUTUBE_UPLOAD_MAX_RETRIES:
            raise RuntimeError(f"YouTube upload gave up after {settings.YOUTUBE_UPLOAD_MAX_RETRIES} retries ({err})")
        wait = min(2 ** attempt, settings.YOUTUBE_UPLOAD_MAX_BACKOFF_SECONDS)
        print(f"[YouTube]   {err}; retry {attempt}/{settings.YOUTUBE_UPLOAD_MAX_RETRIES} in {wait}s")
        time.sleep(wait)
    return response


def queue_tiktok(clip, publish_at_iso):
    if not settings.TIKTOK_UPLOAD_ENABLED:
        print("[TikTok] SKIPPED - disabled in settings.")
        return
    # [overhaul 15] nothing posts under your name unreviewed: items start UNAPPROVED (review_server.py approves them).
    flagged = bool(clip.get("needs_review") or clip.get("review_reasons"))
    approved = (not settings.REVIEW_GATE_ENABLED) or (settings.REVIEW_AUTO_APPROVE_IF_CLEAN and not flagged)
    existing = read_json(settings.UPLOAD_QUEUE_FILE, [])
    existing.append({"path": clip["path"], "title": clip["title"], "caption": clip.get("tiktok_caption") or clip["title"],
                     "publish_at": publish_at_iso, "posted": False, "approved": approved,
                     "needs_review": flagged, "review_reasons": clip.get("review_reasons") or [],
                     "cover_ms": clip.get("cover_ms"), "youtube_id": clip.get("youtube_id", ""),
                     "evidence": clip.get("evidence") or {}, "source_video_id": clip.get("source_video_id"),
                     "source_start": clip.get("source_start"), "clip_type": clip.get("clip_type")})
    write_json(settings.UPLOAD_QUEUE_FILE, existing)
    print(f"[TikTok] Queued for {publish_at_iso}" + ("" if approved else " (waiting for approval in review_server.py)") + ".")


def _taken_slots():
    """Slots already used by clips queued on earlier runs, so two runs never double-book 19:00."""
    taken = set()
    for item in read_json(settings.UPLOAD_QUEUE_FILE, []):
        if not item.get("posted"):
            try:
                taken.add(datetime.fromisoformat(item["publish_at"]).replace(second=0, microsecond=0).isoformat())
            except (KeyError, ValueError):
                pass
    return taken


def _generate_slot_times(count):
    """The next `count` free posting slots in UK time, chronological, skipping slots that are
    already booked. `count` is however many clips PASSED the quality bar - never padded."""
    tz = _tz()
    slots = sorted(settings.UPLOAD_SLOTS, key=lambda x: tuple(map(int, x.split(":"))))
    now = datetime.now(tz) if tz else datetime.now().astimezone()
    taken = _taken_slots()
    times, day = [], 0
    while len(times) < count and day < 60:
        for slot in slots:
            h, m = map(int, slot.split(":"))
            cand = (now + timedelta(days=day)).replace(hour=h, minute=m, second=0, microsecond=0)
            if cand <= now + timedelta(minutes=30):          # YouTube needs publishAt comfortably in the future
                continue
            if cand.replace(second=0, microsecond=0).isoformat() in taken:
                continue
            times.append(cand)
            if len(times) >= count:
                break
        day += 1
    return times


def schedule_clip(clip, slot_time):
    """Upload ONE clip to YouTube (scheduled) and queue it for TikTok at `slot_time`. True when at least one platform took it, so the clip bank
    only marks a clip used when it really went somewhere (a failed upload leaves it banked for the next run)."""
    publish_at_iso = slot_time.isoformat()
    yt_ok = tt_ok = False
    try:
        yt_ok = bool(upload_youtube(clip, publish_at_iso))
    except Exception as e:
        print(f"[YouTube] Upload failed for {clip['path']}: {e}")
    try:
        queue_tiktok(clip, publish_at_iso)
        tt_ok = True
    except Exception as e:
        print(f"[TikTok] Failed to queue {clip['path']}: {e}")
    if yt_ok or tt_ok:
        metrics_log.log_clip(clip, stage="scheduled", slot=slot_time.strftime("%a %H:%M"))
        _register(clip, publish_at_iso, slot_time.strftime("%a %H:%M"))
    clip["_schedule_result"] = {"youtube_ok": yt_ok, "tiktok_queued": tt_ok}
    return yt_ok or tt_ok


def queue_and_upload(rendered_clips):
    """rendered_clips: result dicts from clip_renderer (best first). Returns a summary."""
    slot_times = _generate_slot_times(len(rendered_clips))
    results = {"youtube_ok": 0, "youtube_failed": 0, "tiktok_queued": 0}

    for clip, slot_time in zip(rendered_clips, slot_times):
        schedule_clip(clip, slot_time)
        r = clip.get("_schedule_result") or {}
        results["youtube_ok"] += int(bool(r.get("youtube_ok")))
        results["youtube_failed"] += int(not r.get("youtube_ok"))
        results["tiktok_queued"] += int(bool(r.get("tiktok_queued")))
    return results


def _register(clip, publish_at_iso, slot):
    """[17.2/17.3] Keep the YouTube id with the clip's features for the analytics loop, and tell the shared moment index."""
    try:
        reg = read_json(settings.PUBLISHED_REGISTRY_FILE, []) or []
        if clip.get("youtube_id"):
            scores = clip.get("scores") or {}
            reg.append({"youtube_id": clip["youtube_id"], "publish_at": publish_at_iso, "slot": slot, "title": clip.get("title"),
                        "source_video_id": clip.get("source_video_id"), "source_start": clip.get("source_start"),
                        "clip_type": clip.get("clip_type"), "lane": clip.get("lane"), "hook_type": clip.get("hook_type"),
                        "title_path": clip.get("title_path"), "edit_mode": clip.get("edit_mode"), "duration": clip.get("duration"),
                        "overall": clip.get("overall"), "fusion": clip.get("fusion"), "expression": clip.get("expression"),
                        "source_kind": clip.get("source_kind"), "caption_style": metrics_log._caption_style(),
                        "scores": scores, "evidence": clip.get("evidence") or {}, "measured": {}})
            write_json(settings.PUBLISHED_REGISTRY_FILE, reg)
        stream_intel.register_moment(clip.get("source_video_id", ""), clip.get("source_start") or 0, clip.get("source_end") or 0,
                                     title=clip.get("title", ""), url=f"https://youtu.be/{clip['youtube_id']}" if clip.get("youtube_id") else "",
                                     published=bool(clip.get("youtube_id")))
    except Exception as e:
        print(f"[Uploader] could not register clip: {e}")


if __name__ == "__main__":
    if "--reauth" in sys.argv:
        _get_youtube_service(force_reauth=True)
        print("[Uploader] Re-authorised with scopes: " + ", ".join(YOUTUBE_SCOPES))
    else:
        print("This module is called by orchestrator.py. Run with --reauth once to grant the analytics scopes.")
