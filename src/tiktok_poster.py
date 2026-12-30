"""
Runs via its OWN Windows Scheduled Task at each upload slot time.

[overhaul] changes:
  * APPROVAL GATE (section 15): an item is skipped unless "approved": true (set in review_server.py). Nothing posts unreviewed.
  * DRAFT / INBOX mode (18.4, settings.TIKTOK_POST_MODE = "inbox"): the video lands in your TikTok app as a draft for you to
    publish - the safe path for an unaudited app, and the second review step. "direct" posts publicly (needs an audited app).
  * TOKEN REFRESH: tiktok_credentials.json may hold client_key, client_secret and refresh_token; an expired access token
    (they last ~24 h) is refreshed automatically and written back.
  * COVER FRAME (16.8): direct posts pass video_cover_timestamp_ms (the best-expression frame) instead of frame 0.
  Check TikTok's current Content Posting API docs before relying on endpoint/field names; they change.
"""
import os
import sys
import json
import time
import requests
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings

_API = "https://open.tiktokapis.com"


def _load_creds():
    with open(settings.TIKTOK_CLIENT_KEY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_creds(c):
    with open(settings.TIKTOK_CLIENT_KEY_FILE, "w", encoding="utf-8") as f:
        json.dump(c, f, indent=2)


def refresh_access_token(creds):
    """Exchanges the refresh token for a new access token. Returns updated creds (also saved), or raises."""
    need = ("client_key", "client_secret", "refresh_token")
    if not all(creds.get(k) for k in need):
        raise RuntimeError("TikTok access token expired and tiktok_credentials.json has no client_key/client_secret/refresh_token to refresh it.")
    r = requests.post(f"{_API}/v2/oauth/token/", headers={"Content-Type": "application/x-www-form-urlencoded"},
                      data={"client_key": creds["client_key"], "client_secret": creds["client_secret"],
                            "grant_type": "refresh_token", "refresh_token": creds["refresh_token"]}, timeout=60)
    r.raise_for_status()
    d = r.json()
    if "access_token" not in d:
        raise RuntimeError(f"TikTok refresh failed: {d}")
    creds["access_token"] = d["access_token"]
    if d.get("refresh_token"):
        creds["refresh_token"] = d["refresh_token"]
    creds["expires_at"] = time.time() + int(d.get("expires_in", 80000)) - 300
    _save_creds(creds)
    print("[TikTok] Access token refreshed.")
    return creds


def _token():
    creds = _load_creds()
    if creds.get("expires_at") and time.time() > float(creds["expires_at"]) and creds.get("refresh_token"):
        creds = refresh_access_token(creds)
    return creds


def _post(url, creds, **kw):
    headers = {"Authorization": f"Bearer {creds['access_token']}", "Content-Type": "application/json"}
    r = requests.post(url, headers=headers, timeout=120, **kw)
    if r.status_code == 401 and creds.get("refresh_token"):
        creds = refresh_access_token(creds)
        headers["Authorization"] = f"Bearer {creds['access_token']}"
        r = requests.post(url, headers=headers, timeout=120, **kw)
    r.raise_for_status()
    return r.json()


def upload_tiktok(video_path: str, title: str, cover_ms=None) -> str:
    """`title` is the full TikTok caption (hook first, CTA, 3-5 tags). Returns publish_id."""
    creds = _token()
    size = os.path.getsize(video_path)
    source_info = {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": size, "total_chunk_count": 1}
    if settings.TIKTOK_POST_MODE == "direct":
        post_info = {"title": title, "privacy_level": "PUBLIC_TO_EVERYONE",
                     "disable_duet": False, "disable_comment": False, "disable_stitch": False}
        if cover_ms is not None:
            post_info["video_cover_timestamp_ms"] = int(cover_ms)
        body = {"post_info": post_info, "source_info": source_info}
        url = f"{_API}/v2/post/publish/video/init/"
    else:                                              # inbox / draft: lands in the TikTok app for you to publish
        body = {"source_info": source_info}
        url = f"{_API}/v2/post/publish/inbox/video/init/"
    init = _post(url, creds, json=body)
    data = init["data"]

    with open(video_path, "rb") as f:
        video_bytes = f.read()
    # FIX #20: a failed upload must raise, never fall through to "posted"
    put_resp = requests.put(data["upload_url"], headers={"Content-Type": "video/mp4",
                            "Content-Range": f"bytes 0-{len(video_bytes)-1}/{len(video_bytes)}"}, data=video_bytes, timeout=600)
    put_resp.raise_for_status()
    print(f"[TikTok] {'Sent to your TikTok drafts' if settings.TIKTOK_POST_MODE != 'direct' else 'Posted'}: '{title[:60]}', "
          f"publish_id={data['publish_id']}")
    return data["publish_id"]


def run():
    if not os.path.exists(settings.UPLOAD_QUEUE_FILE):
        print("[TikTokPoster] No upload queue found.")
        return
    with open(settings.UPLOAD_QUEUE_FILE, "r", encoding="utf-8") as f:
        queue = json.load(f)

    now = datetime.now().astimezone()
    changed = False
    tolerance_seconds = settings.TIKTOK_UPLOAD_QUEUE_TOLERANCE_MINUTES * 60

    for item in queue:
        if item.get("posted") or item.get("expired") or item.get("rejected_in_review"):
            continue
        publish_at = datetime.fromisoformat(item["publish_at"])
        late_h = (now - publish_at).total_seconds() / 3600
        if late_h > settings.TIKTOK_MAX_LATE_HOURS:
            item["expired"] = True
            changed = True
            print(f"[TikTokPoster] Expired (>{settings.TIKTOK_MAX_LATE_HOURS}h late): {item['path']}")
            continue
        if not os.path.exists(item["path"]):
            item["expired"] = True
            changed = True
            print(f"[TikTokPoster] File missing, dropping: {item['path']}")
            continue
        if settings.REVIEW_GATE_ENABLED and not item.get("approved", False):
            if now >= publish_at:
                print(f"[TikTokPoster] NOT approved, skipping: {os.path.basename(item['path'])} (python src\\review_server.py)")
            continue
        if abs((now - publish_at).total_seconds()) <= tolerance_seconds or now >= publish_at:
            try:
                upload_tiktok(item["path"], item.get("caption") or item["title"], item.get("cover_ms"))
                item["posted"] = True
                changed = True
            except Exception as e:
                print(f"[TikTokPoster] Failed to post {item['path']}: {e}")     # stays queued, retried next run

    if changed:
        with open(settings.UPLOAD_QUEUE_FILE, "w", encoding="utf-8") as f:
            json.dump(queue, f, indent=2)


if __name__ == "__main__":
    run()
