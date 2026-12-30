"""
Chat heatmap  [overhaul 3.10, 13.2]  - the one signal that comes from the AUDIENCE.

    yt-dlp --skip-download --write-subs --sub-langs live_chat <url>   -> <id>.live_chat.json  (finished streams)

parse_chat_file() also reads a simple chat.json ([{"time": s, "text": ".."}]) and Twitch-style IRC logs
("[01:02:03] user: message"), so any chat source can feed the same matrix.

Outputs per-second arrays: messages and emote hits. Emote bursts (CHAT_ANCHOR_EMOTE_BURST inside
CHAT_ANCHOR_WINDOW_SECONDS) become MANDATORY anchor candidates for the selector.
When chat is missing the callers drop its weight and renormalise: nothing here ever raises into the pipeline.
"""
import os
import re
import sys
import json
import subprocess
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings

_EMOTE_SET = {e.lower() for e in settings.CHAT_EMOTES}


def fetch_chat_replay(video_id):
    """Downloads the live-chat replay JSON for a finished stream. Returns the path or None."""
    if not settings.CHAT_REPLAY_ENABLED or not video_id:
        return None
    os.makedirs(settings.CHAT_DIR, exist_ok=True)
    existing = os.path.join(settings.CHAT_DIR, f"{video_id}.live_chat.json")
    if os.path.exists(existing) and os.path.getsize(existing) > 0:
        return existing
    cmd = ["yt-dlp", "--skip-download", "--write-subs", "--sub-langs", "live_chat", "--no-warnings",
           "-o", os.path.join(settings.CHAT_DIR, "%(id)s"), f"https://www.youtube.com/watch?v={video_id}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    except Exception as e:
        print(f"[Chat] chat download failed ({e}); continuing without chat.")
        return None
    if os.path.exists(existing) and os.path.getsize(existing) > 0:
        print(f"[Chat] Saved chat replay -> {existing}")
        return existing
    tail = (r.stderr or "").strip().splitlines()[-1:] or [""]
    print(f"[Chat] No chat replay available for {video_id} ({tail[0][:120]}). Continuing without chat.")
    return None


def _runs_text(runs):
    out = []
    for run in runs or []:
        if "text" in run:
            out.append(run["text"])
        elif "emoji" in run:
            e = run["emoji"]
            sc = (e.get("shortcuts") or [e.get("emojiId", "")])
            out.append(str(sc[0] if sc else "").strip(":"))
    return " ".join(out)


def parse_chat_file(path):
    """-> list of (t_seconds, text). Tolerant of three formats; returns [] on anything unreadable."""
    msgs = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            head = f.read(4096)
            f.seek(0)
            if head.lstrip().startswith("["):
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    data = None
                if isinstance(data, list):
                    for m in data:
                        if isinstance(m, dict) and "text" in m:
                            t = m.get("time", m.get("t", m.get("offset")))
                            try:
                                msgs.append((float(t), str(m["text"])))
                            except (TypeError, ValueError):
                                pass
                    return sorted(msgs)
                f.seek(0)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rc = obj.get("replayChatItemAction")
                    if not rc:
                        continue
                    off = rc.get("videoOffsetTimeMsec")
                    for act in rc.get("actions", []):
                        item = (act.get("addChatItemAction") or {}).get("item", {})
                        r = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
                        if r and off is not None:
                            msgs.append((float(off) / 1000.0, _runs_text((r.get("message") or {}).get("runs"))))
                else:
                    m = re.match(r"\[?(\d+):(\d{2}):(\d{2})\]?\s+<?([\w]+)>?:?\s+(.*)", line)
                    if m:
                        h, mi, se = int(m.group(1)), int(m.group(2)), int(m.group(3))
                        msgs.append((h * 3600 + mi * 60 + se, m.group(5)))
    except Exception as e:
        print(f"[Chat] could not read {path}: {e}")
        return []
    return sorted(msgs)


def emote_hits(text):
    """Number of emote tokens in one message (KEKW, LUL, OMEGALUL, '???', 'lol' ...)."""
    n = 0
    for tok in re.findall(r"[A-Za-z0-9]+|\?{2,}", text or ""):
        if tok.lower() in _EMOTE_SET:
            n += 1
    if re.search(r"\?{2,}", text or ""):
        n = max(n, 1)
    return n


def chat_arrays(msgs, duration):
    """Per-second arrays (messages, emote hits)."""
    n = int(max(1, np.ceil(duration)))
    m = np.zeros(n)
    e = np.zeros(n)
    off = settings.CHAT_TIME_OFFSET_SECONDS
    for t, text in msgs:
        i = int(t + off)
        if 0 <= i < n:
            m[i] += 1
            e[i] += emote_hits(text)
    return m, e


def chat_signal(msgs, duration, smooth=3):
    """One per-second 'audience excitement' array: emote hits weighted over plain message rate."""
    m, e = chat_arrays(msgs, duration)
    sig = e * 1.0 + m * 0.35
    if smooth > 1:
        k = np.ones(smooth) / smooth
        sig = np.convolve(sig, k, mode="same")
    return sig


def anchor_times(msgs, duration):
    """Seconds where >= CHAT_ANCHOR_EMOTE_BURST emotes land inside CHAT_ANCHOR_WINDOW_SECONDS (merged, 30 s apart)."""
    _, e = chat_arrays(msgs, duration)
    w = int(settings.CHAT_ANCHOR_WINDOW_SECONDS)
    if len(e) < w:
        return []
    csum = np.concatenate([[0], np.cumsum(e)])
    win = csum[w:] - csum[:-w]
    hits = np.where(win >= settings.CHAT_ANCHOR_EMOTE_BURST)[0]
    anchors = []
    for i in hits:
        t = float(i + w / 2.0)
        if not anchors or t - anchors[-1] > 30:
            anchors.append(t)
    return anchors


def load_for_video(video_id, duration, explicit_path=None):
    """Convenience: (signal_array_or_None, anchors_list). Never raises."""
    try:
        path = explicit_path or fetch_chat_replay(video_id)
        if not path:
            return None, []
        msgs = parse_chat_file(path)
        if not msgs:
            return None, []
        sig = chat_signal(msgs, duration)
        anchors = anchor_times(msgs, duration)
        print(f"[Chat] {len(msgs)} chat messages, {len(anchors)} emote-burst anchor(s).")
        return sig, anchors
    except Exception as e:
        print(f"[Chat] chat unavailable ({e}); continuing without it.")
        return None, []
