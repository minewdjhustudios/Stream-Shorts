"""
Forces the channel's names and terms to their correct spellings (brief s0)
on top of faster-whisper's initial_prompt, which only nudges the model.
Works on word dicts so captions, hook banners and the LLM all see the
corrected text. Idempotent: running it twice changes nothing.
"""
import os
import sys
import re
import difflib

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings

try:                                    # [overhaul 17] one shared glossary for both projects (falls back to settings alone)
    import stream_intel
    _SHARED = stream_intel.load_shared_glossary()
except Exception:                       # pragma: no cover
    _SHARED = {"terms": list(settings.GLOSSARY), "aliases": {k.lower(): v for k, v in settings.GLOSSARY_ALIASES.items()}}
_TERMS = _SHARED["terms"]
_SINGLE = {g.lower(): g for g in _TERMS if " " not in g}
_ALIASES = dict(_SHARED["aliases"])
_MULTI = {g.lower(): g for g in _TERMS if " " in g}
_PUNCT_RE = re.compile(r"^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$")


def _split_punct(token):
    m = _PUNCT_RE.match(token)
    return m.group(1), m.group(2), m.group(3)


def _canon_for(core):
    """Canonical spelling for a bare word (no punctuation) or None."""
    low = core.lower()
    if low in _ALIASES:
        return _ALIASES[low]
    if low in _SINGLE:
        return _SINGLE[low]
    if len(low) >= 5:
        hit = difflib.get_close_matches(low, list(_SINGLE.keys()), n=1, cutoff=settings.GLOSSARY_FUZZY_CUTOFF)
        if hit:
            return _SINGLE[hit[0]]
    return None


def correct_words(words):
    """words: list of {"word","start","end"} -> new list with names fixed.
    Merges runs of 2-6 tokens that together spell a glossary term
    (e.g. "mine W D J H U", "hell divers", "garlic phone")."""
    out, i, n = [], 0, len(words)
    while i < n:
        merged = False
        for span in range(min(6, n - i), 1, -1):
            chunk = words[i:i + span]
            parts = [_split_punct(c["word"]) for c in chunk]
            cores = [p[1] for p in parts]
            if any(not c for c in cores):
                continue
            joined_space = " ".join(cores).lower()
            joined_tight = "".join(cores).lower()
            target = _ALIASES.get(joined_space) or _MULTI.get(joined_space)
            if not target and joined_tight in _SINGLE:
                target = _SINGLE[joined_tight]
            if not target and len(joined_tight) >= 7 and all(len(c) <= 7 for c in cores):
                # strict: near-identical length AND near-identical letters, so a real
                # neighbouring word ("hell divers IS") can never be swallowed
                hit = difflib.get_close_matches(joined_tight, list(_SINGLE.keys()), n=1, cutoff=0.94)
                if hit and abs(len(hit[0]) - len(joined_tight)) <= 1:
                    target = _SINGLE[hit[0]]
            if target:
                out.append({**chunk[0], "word": parts[0][0] + target + parts[-1][2], "end": chunk[-1]["end"]})
                i += span
                merged = True
                break
        if merged:
            continue
        w = dict(words[i])
        pre, core, post = _split_punct(w["word"])
        if core:
            canon = _canon_for(core)
            if canon:
                w["word"] = pre + canon + post
        out.append(w)
        i += 1
    return out


def correct_transcript(transcript):
    fixed = []
    for seg in transcript:
        words = correct_words(seg.get("words", []))
        text = " ".join(w["word"] for w in words) if words else _fix_text(seg.get("text", ""))
        fixed.append({**seg, "words": words, "text": text})
    return fixed


def _fix_text(text):
    for alias, canon in sorted(_ALIASES.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(re.escape(alias), canon, text, flags=re.IGNORECASE)
    return text
