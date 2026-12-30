"""
Turns a chosen clip into platform-ready text. Fixes from the critique:
 * The YouTube title used to be the hook banner text ("STUNNED SILENCE"),
   with no description or tags. Titles are now natural, searchable and
   state the moment; description/tags/TikTok caption are generated per brief s7.
 * The hook banner is only allowed to be words Jack actually said (brief s6:
   "captions reproduce what Jack said"), so it can never describe the footage.
"""
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import norm_token, words_in, text_in
from content_filter import check_text, mask_profanity
import llm_client

_TYPE_PHRASE = {
    "tech_disaster": "Streamer's tech falls apart live and he turns it into a bit",
    "mock_trial_or_funeral": "Minecraft server court case played completely straight",
    "chat_banter": "Streamer roasts chat live",
    "deadpan_reaction": "Streamer's deadpan reaction to something absurd",
    "story": "Streamer tells a story mid-stream",
    "build_reveal": "Streamer shows off a build he made",
    "game_chaos": "Chaos with friends on stream",
}
_GAME_TAGS = {
    "gartic phone": ("Gartic Phone", "garticphone"), "helldivers": ("Helldivers 2", "helldivers2"),
    "among us": ("Among Us", "amongus"), "roblox": ("Roblox", "roblox"), "fortnite": ("Fortnite", "fortnite"),
    "geoguessr": ("GeoGuessr", "geoguessr"), "content warning": ("Content Warning", "contentwarning"),
    "kahoot": ("Kahoot", "kahoot"), "blooket": ("Blooket", "blooket"), "peak": ("PEAK", "peakgame"),
    "minewdsmp": ("MinewdSMP", "minewdsmp"), "minecraft": ("Minecraft", "minecraft"),
    "bedrock": ("Minecraft Bedrock", "minecraft"),
}


def _tokens(s):
    return [t for t in (norm_token(x) for x in s.split()) if t]


def _find_window(tokens, words):
    """Index range of a contiguous run of `words` matching tokens, else None."""
    wt = [norm_token(w["word"]) for w in words]
    n = len(tokens)
    for i in range(0, len(wt) - n + 1):
        if wt[i:i + n] == tokens:
            return i, i + n
    return None


def _vet_banner(clip, words, plan):
    """Returns banner text (verbatim speech, <= HOOK_BANNER_MAX_WORDS words, never crossing a
    sentence boundary) or None. Never a description of the footage."""
    from common import is_sentence_end
    if not settings.ADD_HOOK_TITLE:
        return None
    clip_words = words_in(words, plan["start"], plan["end"])
    if not clip_words:
        return None
    mx = settings.HOOK_BANNER_MAX_WORDS
    cand = re.sub(r"[#\"\u201c\u201d]", "", (clip.get("hook_text") or "")).strip()
    tokens = _tokens(cand)
    picked = None
    if len(tokens) >= 2:
        win = _find_window(tokens, clip_words)                 # must be words Jack actually said, in order
        if win:
            picked = clip_words[win[0]:win[1]][-mx:]          # over the cap? keep the punchline end of the phrase
    if picked is None and clip.get("hook_moment_start") is not None:
        hs = float(clip["hook_moment_start"])
        i = next((k for k, w in enumerate(clip_words) if w["end"] > hs), None)
        if i is not None:
            j = i
            while j > 0 and i - j < 3 and not is_sentence_end(clip_words[j - 1]["word"]) \
                    and clip_words[j]["start"] - clip_words[j - 1]["end"] < 0.45:
                j -= 1
            picked = []
            for w in clip_words[j:j + 14]:
                picked.append(w)
                if is_sentence_end(w["word"]):
                    break
            picked = picked[-mx:]
    if not picked or len(picked) < 2:
        return None
    chosen = re.sub(r"[,;:.!?]+$", "", " ".join(w["word"] for w in picked).strip())
    if len(chosen) < 6 or not check_text(chosen)[0]:
        return None
    return chosen


def _would_duplicate_captions(banner, words, plan):
    """True if the banner's words are being captioned on screen during the banner window,
    in which case showing both is just the same text twice."""
    if not banner:
        return False
    window_end = settings.HOOK_TITLE_DURATION_SECONDS
    first = plan["timeline"][0]
    src_window_end = first["src_start"] + min(window_end, first["dur"])
    spoken = {norm_token(w["word"]) for w in words_in(words, first["src_start"], src_window_end)}
    toks = _tokens(banner)
    return bool(toks) and sum(t in spoken for t in toks) / len(toks) >= 0.6


def _clean_title(t):
    t = re.sub(r"#\w+", "", t or "")
    t = re.sub(r"[\"“”]", "", t)
    t = re.sub(r"\s+", " ", t).strip(" -|:.,!")
    if t.isupper() and len(t) > 8:
        t = t.capitalize()
    return t


def _title_ok(title, banner):
    if not (14 <= len(title) <= settings.YOUTUBE_TITLE_MAX_LEN):
        return False
    if banner:
        tt, bt = set(_tokens(title)), _tokens(banner)
        if bt and set(bt) <= tt and len(tt) <= len(bt) + 1:       # the title IS the banner
            return False
    return check_text(title)[0]


def _trim(s, n):
    s = s.strip()
    if len(s) <= n:
        return s
    cut = s[:n].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "..."


def _games(text):
    low = text.lower()
    found = []
    for k, v in _GAME_TAGS.items():
        if k in low and v not in found:
            found.append(v)
    return found


_TITLE_PROMPT = """Write ONE YouTube Shorts title for this clip from a UK live-stream (Jack: dry, deadpan). 35-70 characters, natural \
and searchable, states what happens, no hashtags, no quotes, not a copy of these words: "{banner}". Do not use these titles \
already used: {used}.
Clip summary: {summary}
Clip transcript: {text}
Return ONLY JSON: {{"title": "..."}}"""


def _regenerate_title(clip, clip_text, summary, banner):
    """[overhaul 16.7] ONE LLM retry before any generic fallback. Returns a clean title or ''."""
    if not settings.TITLE_REGENERATE_ONCE or not llm_client.role_enabled("title"):
        return ""
    try:
        obj, _ = llm_client.generate_json("title", _TITLE_PROMPT.format(
            banner=banner or "", used=", ".join(sorted(_USED_TITLES)[-6:]) or "none", summary=summary or "(none)",
            text=clip_text[:700]), retries=0, num_predict=120)
        t = _clean_title((obj or {}).get("title", "")) if isinstance(obj, dict) else ""
        return t if _title_ok(t, banner) else ""
    except Exception as e:
        print(f"[Metadata] title regeneration unavailable ({e}).")
        return ""


_USED_TITLES = set()


def finalize(clip, words, plan, video_id):
    banner = _vet_banner(clip, words, plan)
    if banner and _would_duplicate_captions(banner, words, plan):
        print(f"[Metadata] Banner '{banner}' is spoken right at the start and already captioned - not drawing it twice.")
        banner = None

    clip_text = text_in(words, plan["start"], plan["end"])
    summary = re.sub(r"\s+", " ", (clip.get("summary") or "")).strip()
    title = _clean_title(clip.get("title", ""))
    title_path = "llm"
    if not _title_ok(title, banner):
        title, title_path = _clean_title(_trim(summary, settings.YOUTUBE_TITLE_TARGET_MAX)) if summary else "", "summary"
    if not _title_ok(title, banner) or title.lower() in _USED_TITLES:
        regen = _regenerate_title(clip, clip_text, summary, banner)
        if regen and regen.lower() not in _USED_TITLES:
            title, title_path = regen, "regenerated"
    if not _title_ok(title, banner) or title.lower() in _USED_TITLES:
        title, title_path = _TYPE_PHRASE.get(clip.get("clip_type"), "Funny moment from a live stream"), "fallback"
    title = _trim(mask_profanity(title), settings.YOUTUBE_TITLE_TARGET_MAX)
    if len(title) > settings.YOUTUBE_TITLE_MAX_LEN:
        title = title[:settings.YOUTUBE_TITLE_MAX_LEN].rstrip()
    _USED_TITLES.add(title.lower())
    summary = mask_profanity(summary)

    games = _games(clip_text + " " + title)
    t_link = int(plan["start"])
    desc_lines = [summary or title, ""]
    if not str(video_id).startswith("obs_"):
        desc_lines.append(f"Full stream: https://youtu.be/{video_id}?t={t_link}s")
    if clip.get("_link_vod", {}).get("url"):
        desc_lines.append(f"The long version: {clip['_link_vod']['url']}")
    desc_lines += [
                  settings.LIVE_SCHEDULE_TEXT + "."]
    if settings.DISCORD_URL:
        desc_lines.append(f"Discord: {settings.DISCORD_URL}")
    hashtags = ["#shorts", "#minewdjhu"] + [f"#{g[1]}" for g in games[:2]]
    desc_lines += ["", " ".join(hashtags)]
    description = "\n".join(desc_lines)

    tags = list(settings.DEFAULT_TAGS) + [g[0] for g in games]
    seen, uniq, total = set(), [], 0
    for t in tags:
        if t.lower() in seen or total + len(t) > 450:
            continue
        seen.add(t.lower())
        uniq.append(t)
        total += len(t) + 1

    tt_tags = ["#minewdjhu"] + [f"#{g[1]}" for g in games[:2]] + ["#ukstreamer", "#funny"]
    tt_tags = list(dict.fromkeys(tt_tags))[:5]
    cta = settings.LIVE_SCHEDULE_SHORT + (f" | Discord in bio" if settings.DISCORD_URL else "")
    tail = f" {cta} " + " ".join(tt_tags)
    room = max(30, min(110, settings.TIKTOK_CAPTION_MAX - len(tail)))
    tiktok_caption = (_trim(summary or title, room) + tail).strip()
    if len(tiktok_caption) > settings.TIKTOK_CAPTION_MAX:
        tiktok_caption = _trim(summary or title, room - (len(tiktok_caption) - settings.TIKTOK_CAPTION_MAX)) + tail

    context = None
    if clip.get("lane") == "community" and clip.get("context_caption"):
        context = _trim(re.sub(r"\s+", " ", clip["context_caption"]).strip(), 80)

    return {"banner": mask_profanity(banner) if banner else banner, "title": title, "title_path": title_path,
            "description": mask_profanity(description), "tags": uniq,
            "tiktok_caption": mask_profanity(tiktok_caption), "context_caption": mask_profanity(context) if context else context}
