"""
src/style_profile.py — Jack's style, as data.

Everything that says WHAT KIND of moment is a good Short for this channel lives in config/style_profile.json (voice, signature moves, what to
prefer/avoid, a per-clip-type ranking bias).  The selector prompt, the judge and the daily clip-bank ranking read it, so when the channel
changes (a new game, a new running bit, a different humour as you get older) you edit ONE json file instead of the code.

    load()                  -> the profile dict (built-in defaults if the file is missing or broken)
    persona_text(p)         -> the paragraph the selector prompt opens with
    clip_type_lines(p)      -> the "BEST CLIP TYPES" lines (built-in types + the profile's signature moves)
    type_bias(clip_type)    -> ranking multiplier for that type (1.0 if unknown)
    suggest(...)            -> proposed type_bias numbers from measured retention (python src\\style_profile.py --suggest [--apply])
"""
from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config"))

import settings  # noqa: E402

PROFILE_FILE = os.path.join(settings.CONFIG_DIR, "style_profile.json")
_SHIPPED_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "style_profile.json")   # next to the code, if BASE_DIR differs

_DEFAULT = {
    "voice": "dry, deadpan, self-deprecating, sarcastic humour with occasional spikes of energy, improvising through failures, treating chat as co-hosts",
    "draw": "Jack's face and reaction are the product; the game is just the backdrop",
    "open_to": "Any genuinely funny or entertaining moment qualifies.",
    "prefer": ["GROUP EVENTS with several people reacting beat one person talking", "moments a stranger understands with no context"],
    "signature_moves": [], "type_bias": {}, "avoid": ["stream setup, menu navigation, reading chat silently"],
}

_BUILTIN_TYPES = [
    ("tech_disaster", "a tech or server disaster Jack turns into comedy"),
    ("mock_trial_or_funeral", "a mock trial / funeral played completely straight"),
    ("chat_banter", "chat banter and roasts, reading and answering chat by name"),
    ("deadpan_reaction", "Jack's deadpan reaction to something absurd in chat or in game"),
    ("story", "a short self-contained story he tells"),
    ("build_reveal", "a build or project reveal showing real engineering"),
    ("game_chaos", "community game chaos (Gartic Phone, Among Us, Helldivers...) WITH a clear funny payoff"),
    ("general_funny", "anything else that is genuinely funny or entertaining, whatever the game or topic"),
]


def load(path: str | None = None) -> dict:
    p = dict(_DEFAULT)
    for candidate in ([path] if path else [PROFILE_FILE, _SHIPPED_FILE]):
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                p.update(json.load(f))
            break
        except (OSError, ValueError):
            continue
    return p


def persona_text(p: dict | None = None) -> str:
    p = p or load()
    return (f"You are the clip editor for Minewdjhu (pronounced \"mine-W-D-J-H-U\"), a UK personality-first live-stream channel run by Jack. "
            f"His style is {p['voice']}. {p['draw'][0].upper() + p['draw'][1:]}.\n\n"
            f"{p['open_to']} " + " ".join(s[0].upper() + s[1:] + "." for s in p.get("prefer", [])) +
            " Mark lore moments as \"community\" clips that need a one-line context caption. Reject DEAD air (nothing happening, static screens, filler, setup, "
            "anything on the never-clip list); a DELIBERATE silence (Jack hiding, going quiet, staring at the camera) that ends in a reaction is a moment, not dead air. "
            "If nothing is good, return no clip - for most {chunk_minutes}-minute windows that is the CORRECT answer.")


def clip_type_lines(p: dict | None = None) -> str:
    p = p or load()
    lines = [f"- {n}: {d}" for n, d in _BUILTIN_TYPES]
    for m in p.get("signature_moves", []):
        lines.append(f"- {m['clip_type']}: {m['description']}")
    return "\n".join(lines)


def story_rules(min_s, max_s) -> str:
    visual = ", ".join(settings.VISUAL_CLIP_TYPES)
    return (f"A VALID SHORT IS A MICRO-STORY of {min_s}-{max_s} seconds.\n"
            "  SPEECH clips need all three beats:\n"
            "    setup       (e.g. \"we cannot find the church\")\n"
            "    escalation  (a conflict or complication: confusion, a mob, things going wrong)\n"
            "    payoff      (a clear resolution or punchline the clip ENDS on)\n"
            f"  VISUAL clips ({visual}) need only setup + payoff (leave escalation empty if there is none). Little or no speech is fine: the quiet build-up, the stare,\n"
            "    the play itself ARE the content. The clip must START as the situation begins and END on the reaction or outcome (the laugh, the explanation, the result).\n"
            "FORBIDDEN: monologues explaining future plans, stream setup steps, menu navigation, walking around with nothing happening, "
            "reading chat silently, a long intro monologue about something that is not an event.")


def type_bias(clip_type: str | None) -> float:
    try:
        return float(load().get("type_bias", {}).get(clip_type or "", 1.0))
    except (TypeError, ValueError):
        return 1.0


def suggest(min_per_type: int = 5, metric: str = "averageViewPercentage") -> dict:
    """Per clip_type mean of `metric` (YouTube average view percentage by default) from logs/analytics.csv, relative to the all-clip mean.
    Suggested bias = (type mean / overall mean) ** 0.5 clamped to 0.85-1.20; types with fewer than `min_per_type` measured clips are left alone."""
    path = getattr(settings, "ANALYTICS_FILE", "")
    rows = []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get(metric) not in (None, "")]
    except OSError:
        return {"n": 0, "types": {}, "note": f"no analytics yet ({path})"}
    latest = {}
    for r in rows:
        latest[r.get("youtube_id")] = r                             # the most recent measurement of each clip
    vals = [(r.get("clip_type") or "?", float(r[metric])) for r in latest.values()]
    if not vals:
        return {"n": 0, "types": {}, "note": "no measured clips yet"}
    overall = sum(v for _, v in vals) / len(vals)
    by = {}
    for t, v in vals:
        by.setdefault(t, []).append(v)
    out = {}
    for t, vs in by.items():
        if len(vs) >= min_per_type and overall > 0:
            out[t] = {"n": len(vs), "mean": round(sum(vs) / len(vs), 1), "suggested_bias": round(max(0.85, min(1.20, (sum(vs) / len(vs) / overall) ** 0.5)), 2)}
    return {"n": len(vals), "overall_mean": round(overall, 1), "metric": metric, "types": out}


def _cli(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Show or tune Jack's style profile.")
    ap.add_argument("--suggest", action="store_true", help="propose type_bias numbers from measured YouTube retention")
    ap.add_argument("--apply", action="store_true", help="with --suggest: write the proposals into style_profile.json")
    a = ap.parse_args(argv)
    if not a.suggest:
        print(json.dumps(load(), indent=2, ensure_ascii=False))
        return
    res = suggest()
    print(json.dumps(res, indent=2))
    if a.apply and res["types"]:
        p = load()
        p.setdefault("type_bias", {}).update({t: v["suggested_bias"] for t, v in res["types"].items()})
        with open(PROFILE_FILE, "w", encoding="utf-8") as f:
            json.dump(p, f, indent=2, ensure_ascii=False)
        print(f"Wrote type_bias to {PROFILE_FILE}")


if __name__ == "__main__":
    _cli()
