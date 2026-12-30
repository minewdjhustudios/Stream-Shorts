"""
Hard exclusions from the brief (section 8). Runs on the text of a candidate
clip AND is described to the LLM, so a clip that touches any of these is
auto-rejected no matter how it scored.

Deliberately NOT blocked: the words "church", "funeral", "trial" (calibration
clips for this channel) or "oh my god" (constant, harmless). Add anything
extra to settings.NEVER_CLIP_EXTRA_TERMS.
"""
import os
import sys
import re

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings

_PATTERNS = [
    ("contact/account detail", r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b"),
    ("contact/account detail", r"\b(?:\+?44|0)\s?\d{3,4}\s?\d{3}\s?\d{3,4}\b"),
    ("contact/account detail", r"\b\d{3,}[\s-]?\d{3,}[\s-]?\d{3,}\b"),
    ("server IP", r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),
    ("server IP", r"\b(?:server\s+)?ip\s+(?:address|is)\b"),
    ("address/postcode", r"\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b"),
    ("address/postcode", r"\b(?:my|his|her|their)\s+(?:home\s+)?address\b"),
    # [overhaul 18.1] age needs an AGE CONTEXT. The old pattern (i'm|he's + 1-2 digits) rejected "I'm 12 blocks from the church",
    # "he's only 8 hearts", "he's 2 for 2". A bare "I'm 16" now only counts when nothing but a clause break follows it.
    ("personal info (age)", r"\b(?:i'?m|i am|he'?s|she'?s|they'?re)\s+(?:only\s+|just\s+|about\s+)?\d{1,2}\s+years?\s+old\b"),
    ("personal info (age)", r"\b\d{1,2}[\s-]+years?[\s-]+old\b"),
    ("personal info (age)", r"\b(?:turn(?:ing|ed|s)|aged?|my age is|i'?m|i am|he'?s|she'?s)\s+(?:only\s+|just\s+)?(?:1[0-9]|2[0-9]|3[0-9])\s*(?=$|[.,!?]|\s+(?:and|so|but|because)\b)(?!\s*(?:blocks?|hearts?|health|levels?|kills?|points?|metres?|meters?|feet|foot|ft|minutes?|seconds?|hours?|times?|percent|%|k\b|pounds|quid|damage|hp|xp))"),
    ("personal info (birthday)", r"\b(?:birthday|b-?day|born in|date of birth)\b"),
    ("personal info (school/exams)", r"\b(?:gcse|a-?levels?|my exam|exam results?|results day|my school|his school|her school|sixth form|(?:my|his|her|at|to) college|college (?:exams?|results?|application|course))\b"),
    ("personal info (location)", r"\b(?:i live in|he lives in|she lives in|live near|lives near|my town|my street|my house number)\b"),
    ("personal info (family)", r"\b(?:my (?:mum|mom|dad|brother|sister|parents|nan|nana|grandma|grandad)'?s? (?:name|job|address))\b"),
    ("personal info (relationships)", r"\b(?:girlfriend|boyfriend|my ex\b|broke up|break ?up|breakup|dumped|crush on)\b"),
    ("personal info (health)", r"\b(?:diagnosed|my (?:anxiety|depression|adhd|autism)|in hospital|medication|my therapist)\b"),
    ("money (earnings/donations)", r"\b(?:i (?:earn|make)\s+(?:about\s+)?[\u00a3$]?\d|donated?\s+[\u00a3$]\d|[\u00a3$]\d+\s+(?:donation|sub|bits))"),
    ("alcohol", r"\b(?:alcohol|vodka|whisk(?:e)?y|beer|lager|pint of|wine|tequila|drunk|hungover|hangover|shots? of|got wasted|getting wasted)\b"),
    ("politics", r"\b(?:election|politic\w*|trump|biden|farage|starmer|sunak|labour party|tory|tories|conservative party|brexit|prime minister|democrat|republican|vote for|manifesto|immigration policy)\b"),
    ("religion", r"\b(?:religio\w*|bible|quran|koran|allah|jesus christ|atheis\w*|muslim|christian\w*|islam\w*|jewish|hindu|buddhis\w*|pray(?:er|ing)? to)\b"),
    ("copyright (film/music)", r"\b(?:movie night|film night|watch(?:ing)? the (?:movie|film)|reaction video|reacting to (?:the )?(?:trailer|video|music video)|copyright(?:ed)? (?:music|song)|dmca|play(?:ing)? (?:a )?song on stream)\b"),
    ("account/discord details", r"\b(?:discord\.gg|discord\.com/invite|my discord (?:tag|username|id)|my password|stream key)\b"),
]
_COMPILED = [(label, re.compile(rx, re.IGNORECASE)) for label, rx in _PATTERNS]


def check_text(text: str):
    """Returns (ok, reasons). ok=False means auto-reject."""
    if not settings.NEVER_CLIP_ENABLED:
        return True, []
    reasons = []
    for label, rx in _COMPILED:
        m = rx.search(text)
        if m:
            reasons.append(f"{label}: '{m.group(0).strip()[:40]}'")
    for term in settings.NEVER_CLIP_EXTRA_TERMS:
        if term and re.search(r"\b" + re.escape(term) + r"\b", text, re.IGNORECASE):
            reasons.append(f"custom blocked term: '{term}'")
    return (len(reasons) == 0), reasons


NEVER_CLIP_PROMPT_LINES = (
    "- personal information about anyone (age, birthday, where anyone lives or goes to school, exam results, "
    "family, relationships/breakups, health, what anyone earns or is donated)\n"
    "- phone numbers, addresses, emails, server IPs, on-screen Discord/account details, passwords\n"
    "- alcohol, politics, religion\n"
    "- movie nights, copyrighted films/music, reaction-video content\n"
    "- dead air: blank or static game screens, long silences, muted audio, menu navigation, tech setup, "
    "Jack quietly typing or reading chat silently"
)


# ------------------------------------------------------------- profanity ---
def _profanity_re():
    words = sorted({w.lower() for w in settings.PROFANITY_WORDS if w}, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE) if words else None


_PROF_RE = None


def mask_profanity(text):
    """[overhaul 16.5] ONE profanity rule for captions, banners, titles, descriptions and TikTok captions:
    settings.PROFANITY_POLICY == "mask" keeps the first letter and stars the rest (f***); "allow" leaves text alone."""
    global _PROF_RE
    if not text or settings.PROFANITY_POLICY != "mask":
        return text
    if _PROF_RE is None:
        _PROF_RE = _profanity_re()
    if _PROF_RE is None:
        return text
    return _PROF_RE.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), text)


def has_profanity(text):
    global _PROF_RE
    if _PROF_RE is None:
        _PROF_RE = _profanity_re()
    return bool(text and _PROF_RE and _PROF_RE.search(text))
