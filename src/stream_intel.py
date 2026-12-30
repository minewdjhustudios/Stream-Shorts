"""
One layer of stream knowledge shared between Shorts and the long-form (VOD) project  [overhaul section 17].

  1. SHARED GLOSSARY    shared/glossary.json  (names, aliases, variant groups such as Yana/Jana, Horsinho/Horsino)
  2. TRANSCRIPT CACHE   shared/transcripts/<video_id>__<model>.json  (so a stream is not transcribed twice)
  3. MOMENT INDEX       shared/moment_index.json  (what each system chose and published, per video id)
  4. GPU LOCK           shared/gpu.lock  (Whisper, Ollama and NVENC never run together on the 8 GB card)

Point both projects at the same folder with the STREAM_INTEL_DIR environment variable (or edit
settings.STREAM_INTEL_DIR). Every function degrades gracefully: a missing / unreadable file is simply "nothing shared yet".
"""
import os
import sys
import json
import time
import contextlib
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import read_json, write_json

INTEL_DIR = os.environ.get("STREAM_INTEL_DIR") or getattr(settings, "STREAM_INTEL_DIR", None) \
    or os.path.join(settings.BASE_DIR, "shared")
SYSTEM_NAME = "shorts"


def _p(*parts):
    os.makedirs(INTEL_DIR, exist_ok=True)
    return os.path.join(INTEL_DIR, *parts)


# ------------------------------------------------------------------ glossary ---
def load_shared_glossary():
    """Merged view: settings (this project) + shared/glossary.json (either project may add to it)."""
    data = read_json(_p("glossary.json"), {}) or {}
    terms = list(dict.fromkeys(list(settings.GLOSSARY) + list(data.get("terms", []))))
    aliases = {**{k.lower(): v for k, v in settings.GLOSSARY_ALIASES.items()},
               **{k.lower(): v for k, v in (data.get("aliases") or {}).items()}}
    groups = [list(g) for g in settings.GLOSSARY_VARIANT_GROUPS] + [list(g) for g in data.get("variant_groups", [])]
    return {"terms": terms, "aliases": aliases, "variant_groups": groups}


def publish_glossary():
    """Writes this project's glossary to the shared folder (never removes what the other project added)."""
    cur = load_shared_glossary()
    write_json(_p("glossary.json"), {"terms": cur["terms"], "aliases": cur["aliases"], "variant_groups": cur["variant_groups"],
                                     "updated": datetime.now().isoformat(timespec="seconds"), "by": SYSTEM_NAME})


def _norm(s):
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def same_entity(a, b):
    """True if two spellings are the same name/keyword (Yana == Jana, Horsinho == Horsino). Use this for any
    matching by name or keyword so the spelling gap between the two projects can never silently break it."""
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return True
    for grp in load_shared_glossary()["variant_groups"]:
        ng = {_norm(x) for x in grp}
        if na in ng and nb in ng:
            return True
    return False


def entity_variants(name):
    """All spellings that mean the same thing as `name` (including itself)."""
    out = {name}
    n = _norm(name)
    for grp in load_shared_glossary()["variant_groups"]:
        if n in {_norm(x) for x in grp}:
            out.update(grp)
    return sorted(out)


# ---------------------------------------------------------------- transcripts ---
def shared_transcript_path(video_id, model_tag):
    return _p("transcripts", f"{video_id}__{model_tag}.json")


def find_shared_transcript(video_id, preferred_tags=("large-v3", "medium_en", "medium.en")):
    d = os.path.join(INTEL_DIR, "transcripts")
    if not os.path.isdir(d):
        return None
    for tag in preferred_tags:
        p = os.path.join(d, f"{video_id}__{tag}.json")
        if os.path.exists(p):
            return p
    return None


def publish_transcript(video_id, model_tag, local_path):
    try:
        os.makedirs(os.path.join(INTEL_DIR, "transcripts"), exist_ok=True)
        data = read_json(local_path, None)
        if data is not None:
            write_json(shared_transcript_path(video_id, model_tag), data)
    except Exception as e:
        print(f"[Intel] could not publish transcript: {e}")


# ---------------------------------------------------------------- moment index ---
def _load_index():
    return read_json(_p("moment_index.json"), {"moments": []}) or {"moments": []}


def register_moment(video_id, start, end, title="", url="", published=False, system=SYSTEM_NAME, extra=None):
    idx = _load_index()
    idx["moments"] = [m for m in idx["moments"] if not (m["system"] == system and m["video_id"] == video_id
                                                       and abs(m["start"] - start) < 1.0)]
    idx["moments"].append({"system": system, "video_id": video_id, "start": round(float(start), 2), "end": round(float(end), 2),
                           "title": title, "url": url, "published": bool(published),
                           "time": datetime.now().isoformat(timespec="seconds"), **(extra or {})})
    write_json(_p("moment_index.json"), idx)


def overlapping_moments(video_id, start, end, other_system=None, margin=None):
    """Moments in the index for the same video overlapping [start,end]. other_system='vod' returns only the long-form picks."""
    margin = settings.DEDUPE_OVERLAP_SECONDS if margin is None else margin
    out = []
    for m in _load_index()["moments"]:
        if m["video_id"] != video_id:
            continue
        if other_system and m["system"] != other_system:
            continue
        if m["start"] - margin <= end and start - margin <= m["end"]:
            out.append(m)
    return out


# -------------------------------------------------------------------- GPU lock ---
@contextlib.contextmanager
def gpu_lock(name="shorts", timeout=3 * 3600, poll=5.0, stale_after=6 * 3600):
    """Cross-project mutex for the single GPU. Stale locks (dead holder or older than stale_after) are broken.
    Re-entrant within this process."""
    global _HELD
    if _HELD > 0:
        _HELD += 1
        try:
            yield
        finally:
            _HELD -= 1
        return
    path = _p("gpu.lock")
    t0 = time.time()
    announced = False
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                json.dump({"holder": name, "pid": os.getpid(), "since": time.time()}, f)
            break
        except FileExistsError:
            info = read_json(path, {}) or {}
            since = float(info.get("since", 0) or 0)
            pid = info.get("pid")
            if (since and time.time() - since > stale_after) or (pid and not _pid_alive(pid)):
                try:
                    os.remove(path)
                    print(f"[Intel] Broke a stale GPU lock held by {info.get('holder')} (pid {pid}).")
                except OSError:
                    pass
                continue
            if not announced:
                print(f"[Intel] GPU is busy ({info.get('holder', '?')}); waiting for it...")
                announced = True
            if time.time() - t0 > timeout:
                raise TimeoutError("GPU lock wait timed out")
            time.sleep(poll)
    _HELD = 1
    try:
        yield
    finally:
        _HELD = 0
        try:
            os.remove(path)
        except OSError:
            pass


_HELD = 0


def _pid_alive(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        try:
            import ctypes
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if h:
                ctypes.windll.kernel32.CloseHandle(h)
                return True
            return False
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
