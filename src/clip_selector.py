"""
Step 4: the "brain". The LLM PROPOSES, deterministic code DISPOSES  (overhaul principle 3).

v4 (quality overhaul) - what changed and why (section numbers = the Quality Overhaul Guide):
  * SENTENCE IDS, not timestamps (13.3). The transcript is numbered ("[S41 | 612s] ...") and the model returns
    start_sentence / end_sentence. Timestamps are therefore exact; the old +-4 s "snap" heuristics are gone, and a candidate
    whose ids are invalid is REJECTED and logged instead of silently opening mid-sentence (18.5).
  * Schema-enforced JSON + one stricter retry; truncated answers are salvaged (18.2).
  * Signal PRE-RANKING (13.1): laughter / chat / facecam movement / loudness / speech windows (signals.prerank_windows) plus every
    chat emote burst (3.10) are MANDATORY windows the LLM must judge, next to whatever it proposes from the transcript.
  * Hard gates raised: hook >= 8, payoff >= 8, context_independence >= 7 (3.1); micro-story = setup + escalation + payoff inside
    15-45 s (3.6); ShortFormContentValidator (3.11) with energy/laughter delta and solo-without-action rejection.
  * Multimodal FUSION (3.9): 0.35 LLM + 0.25 audio + 0.25 visual emotion + 0.15 motion. Missing parts are dropped and the rest
    renormalised (the visual/motion parts are measured in clip_validator on the real footage).
  * Stage 2 on the shortlist: de-duplicate against posted Shorts and the long-form pick (13.11) -> cold-viewer test (13.7) ->
    3x self-consistency judge at temperature 0.4, keep if >= 2 of 3 runs clear the gates (13.6) -> comparative ranking (13.4).
    The stage-2 calls go through the "judge"/"viewer"/"ranker" roles of llm_client (a bigger model can be plugged in, 13.8).
  * Few-shot calibration from your own winners and flops (13.5): config/fewshot_examples.json.
  * Every rejection is written to logs/rejections.csv with its reason (18.1).
"""
import os
import sys
import json
import re
import time
import numpy as np
import requests

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import llm_client
import stream_intel
import metrics_log
from typing import Dict, Any, Tuple
from common import load_transcript, flat_words, is_sentence_end, text_in, write_json, read_json
from content_filter import check_text, NEVER_CLIP_PROMPT_LINES
import style_profile

_AXIS_DESCRIPTIONS = {
    "hook": "is the first 1-3 seconds of the clip striking on its own (a reaction, a funny line, a visible failure)?",
    "context_independence": "would a stranger with zero lore understand and enjoy this?",
    "payoff": "is there a clear punchline/resolution and does the clip END on it?",
    "comedy": "how funny is it, regardless of who is involved?",
    "emotion": "how much genuine feeling or reaction does Jack show?",
    "surprise": "how much does it break a reasonable prediction?",
    "rewatchability": "is there enough density to reward a second viewing?",
}


def _axis_lines():
    return "\n".join(f"- {a}: {_AXIS_DESCRIPTIONS.get(a, '')}" for a in settings.SCORING_AXES)


def _scores_shape():
    return ", ".join(f'"{a}": <1-10>' for a in settings.SCORING_AXES)


# ====================================================================== prompts
PROMPT_TEMPLATE = """{persona}

{story_rules}

BEST CLIP TYPES (use one of these exact names as clip_type):
{clip_type_lines}

TWO LANES (set "lane"):
- "discovery": fully understandable with zero context (about two thirds of clips).
- "community": depends on channel lore (trials, funerals, the Griefer saga, the managers/NDA bit, "I love Jack Henderson" \
chat accounts). These MUST include "context_caption": one plain line (max 70 characters) that lets a stranger follow.

NEVER CLIP (set "never_clip": true if the moment touches any of these):
{never_clip}

SENTENCE IDS - IMPORTANT: every transcript line starts with a sentence id like S41. Return start_sentence and end_sentence \
(inclusive) as those integers. Do NOT write timestamps. The clip must START on the sentence that opens the moment and END on \
the sentence that delivers the payoff. hook_sentence = the single strongest sentence inside the clip (a line, a scream).

HONEST SCORING (1-10 per axis). Most moments are 3-5. 6-7 = decent. 8+ = you would genuinely send it to a friend. \
Do not give every candidate 7-9. Filler like "lock that in", "let me just see what people have messaged", "have a good one", \
reading chat silently, menus, drawing time with no talking = 1-3 on hook and payoff.
{axis_lines}
{fewshot}
EVIDENCE FROM THE VOICE, THE WORDS, THE FACE AND THE SCREEN (independent of your reading of the transcript; trust it over your own guess).
Chat is NOT used. "converge" means several independent channels fired together = a real moment. "mandatory" windows are where the
evidence peaked: judge them seriously. A moment with NO spike can still be excellent if Jack is deadpan: judge those on the words.
Silent/muted DEAD ZONES are never picks:
---
{audio_flags}
---
{focus}
{story_so_far}TRANSCRIPT (format "[S<id> | <start>s] spoken text"):
---
{chunk}
---

TEXT FIELDS:
- hook_text: 2-6 words copied EXACTLY, in order, from what Jack says in the clip (never a description like "stunned silence").
- title: natural, searchable YouTube title that states the moment, 35-70 characters, no hashtags, not just the hook words.
- summary: one plain sentence (max 110 characters) saying what happens.
- reason: one short internal sentence.
- involved_people: names or "chat" for everyone who speaks or acts in the clip (a solo monologue lists just one).
- on_screen_action: true if something visibly happens in the game/screen during the clip (not just talking).

Return ONLY valid JSON, no commentary, no markdown fences. "chunk_summary" = one plain sentence on what is going on in this stretch
(it is handed to the next chunk as context). At most {max_cands} candidates, best first:
{{"chunk_summary": "...", "candidates": [
  {{"start_sentence": <int>, "end_sentence": <int>, "hook_sentence": <int>,
    "lane": "discovery" or "community", "clip_type": "<one of the types>", "hook_type": "reaction|line|visual|chat|story",
    "never_clip": false, "context_caption": "<only for community>",
    "involved_people": ["..."], "on_screen_action": true,
    "story": {{"setup": "...", "escalation": "...", "payoff": "..."}},
    "scores": {{{scores_shape}}},
    "hook_text": "...", "title": "...", "summary": "...", "reason": "..."}}
]}}
If nothing here is worth clipping return {{"candidates": []}}.
"""

JUDGE_PROMPT = """You are a strict second-opinion judge for short-form clips from the live stream of Minewdjhu (Jack: dry, deadpan, \
UK humour). Below is the transcript of ONE proposed Short ({secs:.0f} seconds). Judge ONLY what is in it.{visual} Most moments are 3-5 \
out of 10; 8+ means you would genuinely send it to a friend. A valid Short is a micro-story: setup, escalation, payoff, ending ON \
the payoff, understandable by a stranger with no lore.
{fewshot}
AXES:
{axis_lines}

CLIP TRANSCRIPT:
---
{text}
---
Return ONLY JSON: {{"scores": {{{scores_shape}}}, "never_clip": false, "story": {{"setup": "...", "escalation": "...", "payoff": "..."}}, \
"ends_on_payoff": true, "self_contained": true}}"""

COLD_VIEWER_PROMPT = """You have never seen this stream. Below is ALL you get: the transcript of one {secs:.0f}-second clip. \
In ONE sentence, say what happened and why it is funny or striking. If you cannot tell what is going on or what the point is, \
reply with the single word UNCLEAR.

TRANSCRIPT:
---
{text}
---"""

RANK_PROMPT = """These are {n} candidate Shorts from the same live stream. Rank them: which would you send to a friend FIRST? \
Judge only the content below.

{items}

Return ONLY JSON: {{"ranking": [<ids best first, every id exactly once>]}}"""


def _candidate_schema():
    axes = {a: {"type": "number"} for a in settings.SCORING_AXES}
    return {"type": "object", "properties": {"chunk_summary": {"type": "string"}, "candidates": {"type": "array", "items": {"type": "object", "properties": {
        "start_sentence": {"type": "integer"}, "end_sentence": {"type": "integer"}, "hook_sentence": {"type": "integer"},
        "lane": {"type": "string", "enum": ["discovery", "community"]},
        "clip_type": {"type": "string", "enum": list(settings.CLIP_TYPES)},
        "hook_type": {"type": "string", "enum": list(settings.HOOK_TYPES)},
        "never_clip": {"type": "boolean"}, "context_caption": {"type": "string"},
        "involved_people": {"type": "array", "items": {"type": "string"}}, "on_screen_action": {"type": "boolean"},
        "story": {"type": "object", "properties": {"setup": {"type": "string"}, "escalation": {"type": "string"},
                                                   "payoff": {"type": "string"}}, "required": ["setup", "escalation", "payoff"]},
        "scores": {"type": "object", "properties": axes, "required": list(settings.SCORING_AXES)},
        "hook_text": {"type": "string"}, "title": {"type": "string"}, "summary": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["start_sentence", "end_sentence", "scores"]}}}, "required": ["candidates"]}


def _judge_schema():
    axes = {a: {"type": "number"} for a in settings.SCORING_AXES}
    return {"type": "object", "properties": {
        "scores": {"type": "object", "properties": axes, "required": list(settings.SCORING_AXES)},
        "never_clip": {"type": "boolean"},
        "story": {"type": "object", "properties": {"setup": {"type": "string"}, "escalation": {"type": "string"},
                                                   "payoff": {"type": "string"}}},
        "ends_on_payoff": {"type": "boolean"}, "self_contained": {"type": "boolean"}}, "required": ["scores"]}


# =================================================================== few-shot
def _fewshot_block():
    """[13.5] Two clips that performed and two that flopped (anonymised transcripts) as calibration."""
    data = read_json(settings.FEWSHOT_FILE, None)
    if not data:
        return ""
    lines = ["\nCALIBRATION FROM THIS CHANNEL'S OWN RESULTS (anonymised transcripts):"]
    for kind, label in (("winners", "PERFORMED WELL"), ("flops", "FLOPPED")):
        for ex in (data.get(kind) or [])[:2]:
            txt = re.sub(r"\s+", " ", ex.get("transcript", "")).strip()[:500]
            if txt:
                lines.append(f'- {label}: "{txt}"' + (f"  (why: {ex['why']})" if ex.get("why") else ""))
    return "\n".join(lines) + "\n" if len(lines) > 1 else ""


# ================================================================== sentences
def build_sentences(words, max_words=28, pause=0.5):
    """Numbered sentences from the word list: [{id, start, end, i0, i1, text}]. A sentence ends on . ! ? or a pause >= `pause` s;
    run-ons longer than max_words are split at their longest internal gap."""
    sents, cur = [], []

    def flush():
        nonlocal cur
        while len(cur) > max_words:
            gaps = [(cur[k + 1]["start"] - cur[k]["end"], k) for k in range(3, len(cur) - 3)]
            k = max(gaps)[1] if gaps else max_words
            sents.append(cur[:k + 1])
            cur = cur[k + 1:]
        if cur:
            sents.append(cur)
        cur = []

    for i, w in enumerate(words):
        cur.append(w)
        nxt_gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 99
        if is_sentence_end(w["word"]) or nxt_gap >= pause:
            flush()
    flush()
    out, idx = [], 0
    for sid, ws in enumerate(sents):
        out.append({"id": sid, "start": ws[0]["start"], "end": ws[-1]["end"], "i0": idx, "i1": idx + len(ws) - 1,
                    "text": " ".join(x["word"] for x in ws)})
        idx += len(ws)
    return out


def _format_sentences(sents):
    return "\n".join(f"[S{s['id']} | {s['start']:.0f}s] {s['text']}" for s in sents)


def _chunk_sentences(sents):
    if not sents:
        return []
    total_end = sents[-1]["end"]
    chunks, start = [], 0.0
    while start < total_end:
        end = start + settings.LLM_CHUNK_SECONDS
        part = [s for s in sents if s["end"] >= start and s["start"] <= end]
        if part:
            chunks.append(part)
        if end >= total_end:
            break
        start = end - settings.LLM_CHUNK_OVERLAP_SECONDS
    return chunks


def edges_from_sentences(c, sents, words):
    """Exact clip edges from sentence ids. Returns None if the ids are not usable, else sets c["start"], c["end"] and
    returns True. START = first word of the start sentence; END = last word of the end sentence + END_TAIL_PAD (never into the
    next word). The sub-100 ms onset refinement happens in edit_planner against the real audio."""
    try:
        a, b = int(c["start_sentence"]), int(c["end_sentence"])
    except (KeyError, TypeError, ValueError):
        return None
    if a < 0 or b >= len(sents) or b < a:
        return None
    s0, s1 = sents[a], sents[b]
    start = max(0.0, words[s0["i0"]]["start"])
    last = words[s1["i1"]]
    end = last["end"] + settings.END_TAIL_PAD
    if s1["i1"] + 1 < len(words):
        end = min(end, words[s1["i1"] + 1]["start"] - 0.03)
    end = max(end, last["end"] + 0.08)
    c["start"], c["end"] = round(start, 3), round(end, 3)
    return True


def _fix_hook_moment(c, sents, words):
    hs_id = c.get("hook_sentence")
    try:
        s = sents[int(hs_id)]
    except (TypeError, ValueError, IndexError):
        c["hook_moment_start"] = c["hook_moment_end"] = None
        return
    hs = max(c["start"], min(s["start"], c["end"]))
    he = min(s["end"], hs + settings.LLM_MAX_HOOK_MOMENT_SECONDS, c["end"])
    he = max(he, hs + 0.4)
    c["hook_moment_start"], c["hook_moment_end"] = round(hs, 3), round(he, 3)


# ============================================================ evidence for LLM
def _format_evidence(audio_flags, c0, c1, words, signals=None, windows=None, anchors=None):
    lines = []
    if audio_flags:
        for a, b in audio_flags.get("dead_zones", []) + audio_flags.get("muted_spans", []):
            if b >= c0 and a <= c1 and b - a >= settings.AUDIO_DEAD_ZONE_MIN_SECONDS:
                lines.append((a, f"[{a:.0f}s-{b:.0f}s] DEAD ZONE (silent or muted audio)"))
        for f in audio_flags.get("loud_then_pause", []):
            if not (c0 <= f["time"] <= c1):
                continue
            spoken = [w for w in words if f["time"] - 4.0 <= w["start"] <= f["time"] + 0.5]
            if len(spoken) >= settings.LOUD_THEN_PAUSE_MIN_WORDS_BEFORE:
                lines.append((f["time"], f"[{f['time']:.1f}s] loud moment then quiet (weak hint; speech preceded it)"))
        spikes = sorted((f for f in audio_flags.get("spikes", []) if c0 <= f["time"] <= c1),
                        key=lambda f: -f.get("ratio", 0))[:3]
        for f in spikes:
            lines.append((f["time"], f"[{f['time']:.1f}s] audio spike ({f['ratio']}x baseline)"))
    if signals:
        for b in signals.get("beats", []):
            if c0 <= b["time"] <= c1:
                what = "laughter right after a peak" if b["kind"] == "laughter" else "stunned silence right after a peak"
                lines.append((b["time"], f"[{b['time']:.1f}s] REACTION BEAT: speech, then a loud peak, then {what}"))
        lg = signals.get("laughter")
        if lg is not None:
            seg = lg[int(c0):int(c1)]
            for i in np.where(seg >= 0.5)[0][::10][:3]:
                lines.append((c0 + float(i), f"[{c0 + float(i):.0f}s] laughter detected"))
    if signals:
        ar = signals.get("arousal")
        if ar is not None:
            seg = ar[int(c0):int(c1)]
            for i in np.where(seg >= 0.7)[0][::8][:3]:
                lines.append((c0 + float(i), f"[{c0 + float(i):.0f}s] Jack's voice spikes (pitch/loudness/speed well above his normal)"))
        for cue in signals.get("cues", []):
            if c0 <= cue["t"] <= c1 and cue["type"] != "callback" and cue["weight"] >= 0.6:
                lines.append((cue["t"], f"[{cue['t']:.0f}s] words: {cue['type']} -> \"{cue['text'][:40]}\""))
            elif c0 <= cue["t"] <= c1 and cue["type"] == "callback":
                lines.append((cue["t"], f"[{cue['t']:.0f}s] RUNNING GAG recurs: \"{cue['text']}\""))
        try:
            import signals as sg
            fam = sg.family_units(signals)
            fm = sg._fired_matrix(fam, int(signals["duration"]))
            conv = np.sum(list(fm.values()), axis=0) if fm else np.zeros(1)
            seg = conv[int(c0):int(c1)]
            for i in np.where(seg >= 3)[0][::15][:2]:
                names = [k for k, m in fm.items() if m[int(c0) + int(i)] >= 1]
                lines.append((c0 + float(i), f"[{c0 + float(i):.0f}s] CONVERGE: {'+'.join(names)} all firing together"))
            hush = fam.get("hush")
            if hush is not None:
                hs = hush[int(c0):int(c1)]
                prev = 0.0
                for i, v in enumerate(hs):
                    if v >= 0.6 > prev:
                        lines.append((c0 + float(i), f"[{c0 + float(i):.0f}s] HUSH THEN REACT: Jack goes quiet and still, then reacts (laugh/burst) - "
                                                     "a likely stealth_stare moment; the silence is the build-up, keep it"))
                    prev = v
        except Exception:
            pass
    for t in (anchors or []):
        if c0 <= t <= c1:
            lines.append((t, f"[{t:.0f}s] audience burst (confirmed by the stream itself)"))
    for (a, b, sc) in (windows or []):
        if a <= c1 and b >= c0:
            lines.append((a, f"[{a:.0f}s-{b:.0f}s] mandatory window (signal pre-rank score {sc:.1f}): judge it seriously"))
    lines.sort(key=lambda x: x[0])
    lines = [t for _, t in lines][:settings.LLM_MAX_AUDIO_FLAG_LINES + 12]
    return "\n".join(lines) if lines else "(nothing notable in this window)"


# ============================================================== LLM plumbing
def _extract_complete_json_objects(text):
    objects, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    objects.append(json.loads(text[start:i + 1]))
                except json.JSONDecodeError:
                    pass
                start = None
    return objects


def _salvage(raw):
    k = raw.find('"candidates"')
    objs = [o for o in _extract_complete_json_objects(raw[k:] if k != -1 else raw) if "start_sentence" in o and "end_sentence" in o]
    return objs


def _ask_candidates(role, prompt, schema=None):
    """Returns (candidates_list, status, chunk_summary) with status in ok|salvaged|failed. Retries timeouts (LLM_RETRIES) and bad JSON once."""
    last = None
    for attempt in range(settings.LLM_RETRIES + 1):
        try:
            obj, raw = llm_client.generate_json(role, prompt, schema=schema or _candidate_schema())
            if isinstance(obj, list):
                obj = {"candidates": obj}
            if isinstance(obj, dict) and "candidates" in obj:
                return obj["candidates"], "ok", str(obj.get("chunk_summary") or "").strip()[:240]
            salv = _salvage(raw or "")
            if salv:
                print(f"[Selector]   -> Salvaged {len(salv)} complete candidate(s) from a truncated/malformed response.")
                return salv, "salvaged", ""
            return [], "failed", ""
        except requests.exceptions.Timeout as e:
            last = e
            if attempt < settings.LLM_RETRIES:
                print(f"[Selector]   -> timeout on attempt {attempt + 1}, retrying...")
    raise last


def _num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        m = re.search(r"-?\d+(?:\.\d+)?", str(v))
        return float(m.group(0)) if m else default


def _norm_scores(sc):
    sc = sc if isinstance(sc, dict) else {}
    return {a: max(0.0, min(10.0, _num(sc.get(a), 0.0))) for a in settings.SCORING_AXES}


def _normalize_candidate(c):
    if not isinstance(c, dict):
        return None
    c["scores"] = _norm_scores(c.get("scores"))
    lane = str(c.get("lane", "discovery")).lower().strip()
    c["lane"] = "community" if lane.startswith("comm") else "discovery"
    ctype = str(c.get("clip_type", "")).lower().strip()
    c["clip_type"] = ctype if ctype in settings.CLIP_TYPES else "deadpan_reaction"
    htype = str(c.get("hook_type", "")).lower().strip()
    c["hook_type"] = htype if htype in settings.HOOK_TYPES else "line"
    c["never_clip"] = str(c.get("never_clip", False)).lower() in ("true", "1", "yes")
    for k in ("hook_text", "title", "summary", "reason", "context_caption"):
        c[k] = str(c.get(k) or "").strip()
    people = c.get("involved_people")
    c["involved_people"] = [str(p).strip() for p in people if str(p).strip()] if isinstance(people, list) else []
    c["has_in_game_action"] = str(c.get("on_screen_action", True)).lower() in ("true", "1", "yes")
    st = c.get("story") if isinstance(c.get("story"), dict) else {}
    c["story"] = {k: str(st.get(k) or "").strip() for k in settings.MICRO_STORY_REQUIRED_FIELDS}
    return c


def _overall(c):
    vals = [c["scores"][a] for a in settings.SCORING_AXES]
    return sum(vals) / len(vals) if vals else 0.0


def _gate(c, story_required=True):
    """None if the candidate clears the bar, else a short reason string."""
    if c["never_clip"]:
        return "model flagged never-clip content"
    mins = dict(settings.gate("SCORING_HARD_MINIMUMS", c.get("clip_type")))
    if c["lane"] == "community":
        if not c["context_caption"]:
            return "community clip without a context caption"
        mins["context_independence"] = settings.SCORING_COMMUNITY_CONTEXT_MIN
    for axis, floor in mins.items():
        if c["scores"].get(axis, 0) < floor:
            return f"{axis} {c['scores'].get(axis, 0):.0f} < {floor}"
    if _overall(c) < settings.SCORING_MIN_OVERALL:
        return f"overall {_overall(c):.1f} < {settings.SCORING_MIN_OVERALL}"
    if max(c["scores"].get(a, 0) for a in settings.SCORING_PEAK_AXES) < settings.SCORING_PEAK_MIN:
        return "nothing genuinely funny/emotional/surprising (peak axes below bar)"
    if story_required:
        missing = [k for k in settings.gate("MICRO_STORY_REQUIRED_FIELDS", c.get("clip_type")) if len(c.get("story", {}).get(k, "")) < 4]
        if missing:
            return "no micro-story (missing " + "/".join(missing) + ")"
    return None


def micro_story_length_ok(c):
    d = c["end"] - c["start"]
    if d < settings.MICRO_STORY_MIN_SECONDS - 0.5:
        return f"shorter than the {settings.MICRO_STORY_MIN_SECONDS}s micro-story minimum ({d:.0f}s)"
    if d > settings.MICRO_STORY_MAX_SECONDS + 1.0:
        return f"longer than the {settings.MICRO_STORY_MAX_SECONDS}s micro-story maximum ({d:.0f}s)"
    return None


# =========================================== ShortFormContentValidator (3.11)
class ShortFormContentValidator:
    """
    Ensures short-form clips are self-contained highlights with narrative punchlines
    rather than mundane setup dialogue.
    """
    def __init__(self, min_hook_score: float = 8.0, min_payoff_score: float = 8.0,
                 min_context_score: float = 7.0, min_energy_delta: float = 0.35):
        self.min_hook_score = min_hook_score
        self.min_payoff_score = min_payoff_score
        self.min_context_score = min_context_score
        self.min_energy_delta = min_energy_delta

    def validate_clip_candidate(self, candidate: Dict[str, Any]) -> Tuple[bool, str]:
        # 1. Reject solo talking without visual/action context
        involved_people = candidate.get("involved_people", [])
        has_action = candidate.get("has_in_game_action", True)
        if len(involved_people) <= 1 and not has_action and not settings.VALIDATOR_ALLOW_SOLO_WITHOUT_ACTION:
            return False, "Rejected: Solo monologue without gameplay action."

        # 2. Hard threshold on Hook and Payoff
        hook_score = candidate.get("scores", {}).get("hook", 0)
        payoff_score = candidate.get("scores", {}).get("payoff", 0)
        min_hook, min_payoff, min_context = self.min_hook_score, self.min_payoff_score, self.min_context_score
        if candidate.get("clip_type") in settings.VISUAL_CLIP_TYPES:          # [style] the picture carries these: the visual lane's own bar
            vm = settings.gate("SCORING_HARD_MINIMUMS", candidate.get("clip_type"))
            min_hook, min_payoff, min_context = min(min_hook, vm["hook"]), min(min_payoff, vm["payoff"]), min(min_context, vm["context_independence"])
        if hook_score < min_hook:
            return False, f"Rejected: Hook score ({hook_score}) below threshold ({min_hook})."
        if payoff_score < min_payoff:
            return False, f"Rejected: Payoff score ({payoff_score}) below threshold ({min_payoff})."

        # 3. Require laughter or energy delta (climax)
        energy_delta = candidate.get("peak_energy_delta", 0.0)
        has_laughter = candidate.get("has_collective_laughter", False)
        if energy_delta < self.min_energy_delta and not has_laughter and not candidate.get("visual_peak"):
            return False, "Rejected: Flat energy curve without emotional peak or laughter."

        # 4. Context Independence check
        context_score = candidate.get("scores", {}).get("context_independence", 0)
        if candidate.get("lane") != "community" and context_score < min_context:
            return False, f"Rejected: Clip requires outside context (Score: {context_score})."

        return True, "Passed: High-quality short candidate."


def _short_form_validator():
    return ShortFormContentValidator(settings.VALIDATOR_MIN_HOOK, settings.VALIDATOR_MIN_PAYOFF,
                                     settings.VALIDATOR_MIN_CONTEXT, settings.VALIDATOR_MIN_ENERGY_DELTA)


# ===================================================================== fusion
def fusion_score(llm_overall, audio=None, visual=None, motion=None):
    """[3.9] Final = 0.35 S_LLM + 0.25 S_AudioSpike + 0.25 S_VisualEmotion + 0.15 S_MotionChange, all on 0-10.
    A component that is None (not measured yet / not available) is dropped and the remaining weights are renormalised."""
    w = settings.FUSION_WEIGHTS
    parts = {"llm": llm_overall, "audio": audio, "visual": visual, "motion": motion}
    use = {k: v for k, v in parts.items() if v is not None}
    tot = sum(w[k] for k in use)
    if tot <= 0:
        return 0.0
    return round(sum(w[k] * float(use[k]) for k in use) / tot, 2)


def audio_component(stats):
    """0-10 chat-free evidence: the best of loudness-over-baseline, laughter, vocal arousal, reaction beat and CONVERGENCE of
    independent channels. (chat_peak is only non-zero when chat proved trustworthy for this stream.)"""
    chat = min(1.0, stats.get("chat_peak", 0.0) / max(1.0, settings.CHAT_ANCHOR_EMOTE_BURST / 4.0))
    beat = 1.0 if stats.get("beats") else 0.0
    conv = stats.get("convergence", 0)
    conv_term = 0.0 if conv < 2 else (0.6 if conv == 2 else 0.85)
    return round(10.0 * max(stats.get("audio_spike", 0.0), stats.get("laughter_peak", 0.0), 0.8 * chat, 0.8 * beat,
                            stats.get("arousal_peak", 0.0), conv_term), 2)


# ================================================================== stage 1
def _stage1_candidates(sents, words, audio_flags, signals, anchors, windows):
    chunks = _chunk_sentences(sents)
    n_jobs = len(chunks)
    print(f"[Selector] Analysing {n_jobs} chunk(s) + {len(windows)} mandatory signal window(s) with '{settings.LLM_ROLES['chunk']['model']}'...")
    all_cands, failed = [], 0
    fewshot = _fewshot_block()

    summaries = []

    def build_prompt(part, focus=""):
        c0, c1 = part[0]["start"], part[-1]["end"]
        so_far = ""
        if summaries and settings.STORY_CONTEXT_CHUNKS:
            so_far = "WHAT HAS HAPPENED EARLIER IN THE STREAM (context only, not a transcript):\n" + \
                     "\n".join(f"- {t}" for t in summaries[-settings.STORY_CONTEXT_CHUNKS:]) + "\n\n"
        return PROMPT_TEMPLATE.format(
            chunk_minutes=max(1, int(round((c1 - c0) / 60))) if not focus else 1, min_s=settings.MIN_CLIP_SECONDS,
            max_s=settings.MAX_CLIP_SECONDS, never_clip=NEVER_CLIP_PROMPT_LINES, axis_lines=_axis_lines(),
            scores_shape=_scores_shape(), max_cands=settings.LLM_MAX_CANDIDATES_PER_CHUNK, fewshot=fewshot,
            audio_flags=_format_evidence(audio_flags, c0, c1, words, signals, windows, anchors), focus=focus,
            chunk=_format_sentences(part), story_so_far=so_far,
            persona=style_profile.persona_text().replace("{chunk_minutes}", str(max(1, int(round((c1 - c0) / 60))) if not focus else 1)),
            story_rules=style_profile.story_rules(settings.MIN_CLIP_SECONDS, settings.MAX_CLIP_SECONDS),
            clip_type_lines=style_profile.clip_type_lines())

    for i, part in enumerate(chunks):
        t0 = time.time()
        try:
            cands, status, summ = _ask_candidates("chunk", build_prompt(part))
            if summ:
                summaries.append(f"{part[0]['start'] / 60:.0f}min: {summ}")
            if status == "failed":
                failed += 1
            tag = " (JSON PARSE FAILED)" if status == "failed" else (" (salvaged)" if status == "salvaged" else "")
            print(f"[Selector] Chunk {i + 1}/{n_jobs}: {len(cands)} candidate(s){tag} ({time.time() - t0:.0f}s)")
            for c in cands:
                if isinstance(c, dict):
                    c["_source"] = "chunk"
            all_cands.extend(cands)
        except Exception as e:
            failed += 1
            print(f"[Selector] Chunk {i + 1} failed ({e}), skipping.")
    if chunks and failed == len(chunks):
        raise RuntimeError(f"All {len(chunks)} chunk(s) failed during clip selection - looks systemic (e.g. Ollama "
                           f"unreachable). Refusing to mark this VOD as processed.")

    # mandatory windows (signal pre-rank + chat anchors) that no chunk candidate already covers
    def covered(a, b):
        for c in all_cands:
            try:
                s0, s1 = sents[int(c["start_sentence"])]["start"], sents[int(c["end_sentence"])]["end"]
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if min(b, s1) - max(a, s0) >= 0.5 * (b - a):
                return True
        return False

    wfail = 0
    for wi, (a, b, sc) in enumerate(windows):
        if covered(a, b):
            continue
        part = [s for s in sents if s["end"] >= a - 12 and s["start"] <= b + 12]
        if len(part) < 2:
            continue
        focus = (f"\nFOCUS: judge the moment inside {a:.0f}s-{b:.0f}s. Return at most 1 candidate whose sentences surround that "
                 f"moment, or none if it is not a real micro-story.\n")
        try:
            cands, status, _ = _ask_candidates("chunk", build_prompt(part, focus))
            if status == "failed":
                wfail += 1
            for c in cands[:1]:
                if isinstance(c, dict):
                    c["_source"] = "signal_window"
                    all_cands.append(c)
        except Exception as e:
            wfail += 1
            print(f"[Selector] Window {a:.0f}s failed ({e}).")
    if windows:
        print(f"[Selector] Mandatory windows judged ({len(windows) - wfail} ok, {wfail} failed).")
    return all_cands


# ================================================================== stage 2
def _clip_text(words, c):
    return text_in(words, c["start"], c["end"])


def _dedupe_external(c, video_id):
    """[13.11] Same moment twice is one idea twice: skip it, or link the two."""
    if not video_id:
        return None
    if settings.DEDUPE_AGAINST_POSTED:
        for m in stream_intel.overlapping_moments(video_id, c["start"], c["end"], other_system=stream_intel.SYSTEM_NAME):
            return f"already clipped as a Short ({m.get('title') or m['start']})"
        log = metrics_log.posted_ranges(video_id)
        for (a, b) in log:
            if a - settings.DEDUPE_OVERLAP_SECONDS <= c["end"] and c["start"] <= b + settings.DEDUPE_OVERLAP_SECONDS:
                return "already posted from the same stretch (clip_log.csv)"
    vod = stream_intel.overlapping_moments(video_id, c["start"], c["end"], other_system="vod")
    if vod:
        if settings.MOMENT_DEDUPE_VOD_MODE == "skip":
            return "the long-form video already centres on this moment"
        c["_link_vod"] = vod[0]
    return None


def _cold_viewer(words, c):
    """[13.7] A model cannot summarise a point it cannot see. Returns (ok, one_sentence)."""
    if not settings.COLD_VIEWER_TEST_ENABLED:
        return True, ""
    if c.get("clip_type") in settings.VISUAL_CLIP_TYPES:      # [style] a transcript cannot explain a silent stare or a play; the deterministic checks judge these
        return True, c.get("summary", "")
    text = _clip_text(words, c)
    try:
        raw, _ = llm_client.generate("viewer", COLD_VIEWER_PROMPT.format(secs=c["end"] - c["start"], text=text),
                                     json_mode=False, num_predict=120)
    except Exception as e:
        print(f"[Selector]   cold-viewer test unavailable ({e}); not applying it.")
        return True, ""
    ans = re.sub(r"\s+", " ", (raw or "")).strip()
    if not ans or ans.upper().startswith("UNCLEAR") or len(ans.split()) < 4:
        return False, ans
    return True, ans[:240]


def _judge_runs(words, c, visual=""):
    """[13.6] Judge the clip N times at temperature 0.4. Returns (passes, runs_ok, avg_scores, last_reason)."""
    text = _clip_text(words, c)
    if c.get("clip_type") in settings.VISUAL_CLIP_TYPES:
        st = c.get("story") or {}
        visual = (visual or "") + (" This is a VISUAL clip (" + c["clip_type"] + "): little speech is by design, the picture and Jack's face carry it. "
                                   f"Judge it from this description of what happens: setup: {st.get('setup', '')}; payoff: {st.get('payoff', '')}; "
                                   f"summary: {c.get('summary', '')}. A deliberate silence before a reaction is NOT dead air.")
    prompt = JUDGE_PROMPT.format(secs=c["end"] - c["start"], visual=visual, fewshot=_fewshot_block(), axis_lines=_axis_lines(),
                                 scores_shape=_scores_shape(), text=text)
    passes, runs, acc, reason = 0, 0, [], ""
    for _ in range(settings.SELF_CONSISTENCY_RUNS):
        try:
            obj, _raw = llm_client.generate_json("judge", prompt, schema=_judge_schema(), temperature=settings.SELF_CONSISTENCY_TEMPERATURE)
        except Exception as e:
            reason = f"judge call failed ({e})"
            continue
        if not isinstance(obj, dict) or "scores" not in obj:
            continue
        runs += 1
        probe = {"scores": _norm_scores(obj.get("scores")), "never_clip": str(obj.get("never_clip", False)).lower() in ("true", "1"),
                 "lane": c["lane"], "context_caption": c.get("context_caption", ""), "clip_type": c.get("clip_type"),
                 "story": {k: str((obj.get("story") or {}).get(k) or "").strip() for k in settings.MICRO_STORY_REQUIRED_FIELDS}}
        why = _gate(probe)
        if why is None and obj.get("ends_on_payoff") is False:
            why = "judge says the clip does not end on the payoff"
        if why is None and obj.get("self_contained") is False and c["lane"] != "community":
            why = "judge says it is not self-contained"
        if why is None:
            passes += 1
        else:
            reason = why
        acc.append(probe["scores"])
    avg = {a: round(float(np.mean([s[a] for s in acc])), 2) for a in settings.SCORING_AXES} if acc else None
    return passes, runs, avg, reason


def _rank(cands, words):
    """[13.4] One call: which would you send to a friend first? Returns ids best-first (or None)."""
    if len(cands) < 2 or not settings.COMPARATIVE_RANKING_ENABLED:
        return None
    items = "\n\n".join(f"ID {i}: ({c['end'] - c['start']:.0f}s, {c.get('clip_type')}) {c.get('summary', '')} | {_clip_text(words, c)[:600]}" for i, c in enumerate(cands))
    try:
        obj, _ = llm_client.generate_json("ranker", RANK_PROMPT.format(n=len(cands), items=items))
    except Exception as e:
        print(f"[Selector]   comparative ranking unavailable ({e}).")
        return None
    order = obj.get("ranking") if isinstance(obj, dict) else None
    if not isinstance(order, list):
        return None
    out = []
    for x in order:
        try:
            xi = int(x)
        except (TypeError, ValueError):
            continue
        if 0 <= xi < len(cands) and xi not in out:
            out.append(xi)
    for i in range(len(cands)):
        if i not in out:
            out.append(i)
    return out


# ===================================================================== main
def select_clips(transcript_path, audio_flags_path=None, signals=None, chat_anchors=None, video_id=None, prerank=None, media_path=None):
    """Returns the path of '<stem>_clips.json' (ranked shortlist). `signals` = signals.compute_signals() dict; `chat_anchors` =
    emote-burst times; `prerank` = signals.prerank_windows() result. All optional: missing evidence is simply not used."""
    transcript = load_transcript(transcript_path)
    words = flat_words(transcript)
    audio_flags = read_json(audio_flags_path, None) if audio_flags_path else None
    base = os.path.splitext(os.path.basename(transcript_path))[0].replace("_transcript", "")
    video_id = video_id or re.sub(r"(_medium_en|_large-v3|_clean)$", "", base)
    sents = build_sentences(words)

    windows = list(prerank or [])
    for t in (chat_anchors or []):                                       # [3.10] chat bursts are mandatory anchors
        if not any(a - 10 <= t <= b + 10 for a, b, _ in windows):
            windows.append((max(0.0, t - 20.0), t + 10.0, 99.0))
    if not settings.PRERANK_ENABLED:
        windows = []

    all_cands = _stage1_candidates(sents, words, audio_flags, signals, chat_anchors or [], windows) if sents else []

    rejected = {}

    near = []

    def reject(why, c=None, stage="selection"):
        if c and c.get("start") is not None and c.get("scores"):
            near.append((_overall(c), c["start"], c["end"], stage, why))
        key = re.sub(r"\d+(?:\.\d+)?", "N", why)
        rejected[key] = rejected.get(key, 0) + 1
        metrics_log.log_rejection(video_id, (c or {}).get("start"), (c or {}).get("end"), stage, why, c)

    validator = _short_form_validator()
    valid = []
    for raw in all_cands:
        c = _normalize_candidate(raw)
        if c is None:
            reject("malformed candidate")
            continue
        if edges_from_sentences(c, sents, words) is None:                # [13.3, 18.5] no usable sentence ids -> no clip
            reject("invalid sentence ids (cannot place clip edges exactly)", c)
            continue
        why = micro_story_length_ok(c)
        if why:
            reject(why, c)
            continue
        why = _gate(c)
        if why:
            reject(why, c)
            continue
        ok, reasons = check_text(text_in(words, c["start"], c["end"]))
        if not ok:
            reject("never-clip: " + reasons[0], c)
            continue
        _fix_hook_moment(c, sents, words)
        _extend_laughter_tail(c, signals, words)
        stats = signals_window_stats(signals, c["start"], c["end"])
        c["_evidence"] = stats.get("evidence", {})
        c["_corroborated"] = bool(set(stats.get("fired", [])) - {"audience"}) if signals is not None else None
        c.update({"peak_energy_delta": stats["peak_energy_delta"], "has_collective_laughter": stats["has_collective_laughter"],
                  "_signal_stats": {k: v for k, v in stats.items() if k != "beats"}, "_beats": stats.get("beats", [])})
        if signals is not None:
            ok, why = validator.validate_clip_candidate(c)
            if not ok:
                reject(why.replace("Rejected: ", ""), c)
                continue
        c["_overall"] = round(_overall(c), 2)
        c["_audio_component"] = audio_component(stats) if signals is not None else None
        c["_fusion"] = fusion_score(c["_overall"], audio=c["_audio_component"])
        valid.append(c)

    valid.sort(key=lambda c: c["_fusion"], reverse=True)
    picked = []
    for c in valid:
        if any(abs(c["start"] - p["start"]) < settings.MIN_CLIP_SEPARATION_SECONDS or
               not (c["end"] <= p["start"] or c["start"] >= p["end"]) for p in picked):
            continue
        picked.append(c)
        if len(picked) >= settings.LLM_JUDGE_SHORTLIST_MAX:
            break

    # ---- stage 2: de-dupe, cold viewer, self-consistency, comparative ranking -----------------------------------
    survivors = []
    for c in picked:
        why = _dedupe_external(c, video_id)
        if why:
            reject(why, c, "dedupe")
            continue
        ok, summary = _cold_viewer(words, c)
        if not ok:
            reject("cold-viewer test: UNCLEAR without outside context", c, "cold_viewer")
            continue
        c["_cold_summary"] = summary
        passes, runs, avg, why = _judge_runs(words, c, _vision_context(media_path, c))
        c["_judge"] = {"passes": passes, "runs": runs, "avg_scores": avg}
        if runs and passes < min(settings.SELF_CONSISTENCY_MIN_PASS, runs):
            reject(f"self-consistency {passes}/{runs} runs cleared the gates ({why})", c, "self_consistency")
            continue
        if c.get("_corroborated") is False:       # no chat-free channel backs this: deadpan is allowed, mediocre is not
            if runs and settings.UNCORROBORATED_REQUIRE_UNANIMOUS and passes < runs:
                reject(f"uncorroborated by voice/text/face/screen and the judge was not unanimous ({passes}/{runs})", c, "uncorroborated")
                continue
            if avg and sum(avg.values()) / len(avg) < settings.UNCORROBORATED_MIN_OVERALL:
                reject(f"uncorroborated and only {sum(avg.values()) / len(avg):.1f} overall (needs {settings.UNCORROBORATED_MIN_OVERALL})", c, "uncorroborated")
                continue
        if avg:
            c["scores_stage1"] = c["scores"]
            c["scores"] = avg                                              # averaged, steadier than one lucky run
            c["_overall"] = round(_overall(c), 2)
            c["_fusion"] = fusion_score(c["_overall"], audio=c.get("_audio_component"))
        survivors.append(c)

    order = _rank(survivors, words)
    if order:
        for pos, i in enumerate(order):
            survivors[i]["_rank"] = pos + 1
        survivors = [survivors[i] for i in order]
    else:
        survivors.sort(key=lambda c: c["_fusion"], reverse=True)

    out_path = os.path.join(settings.WORK_DIR, base + "_clips.json")
    write_json(out_path, survivors)
    if rejected:
        print("[Selector] Rejected by the quality bar: " + ", ".join(f"{k} x{v}" for k, v in sorted(rejected.items(), key=lambda kv: -kv[1])))
    if near:
        print("[Selector] Closest misses (so you can judge whether the bar is right):")
        for ov, a_, b_, stg, why in sorted(near, reverse=True)[:5]:
            print(f"   ~ {a_:.0f}s-{b_:.0f}s overall {ov:.1f} [{stg}] {why}")
    print(f"[Selector] {len(survivors)} candidate(s) shortlisted -> {out_path}")
    for p in survivors:
        print(f"   -> {p['start']:.1f}s-{p['end']:.1f}s | {p['lane']} | {p['clip_type']} | overall {p['_overall']:.1f} | "
              f"fusion {p['_fusion']:.1f} | {p['reason']}")
    return out_path


def _extend_laughter_tail(c, signals, words):
    """The laugh after the punchline is part of the joke. If laughter continues after the last word and nobody speaks,
    keep it (up to LAUGHTER_TAIL_EXTEND_SECONDS) instead of cutting dead on the final syllable."""
    lg = (signals or {}).get("laughter")
    if lg is None or settings.LAUGHTER_TAIL_EXTEND_SECONDS <= 0:
        return
    nxt = next((w["start"] for w in words if w["start"] > c["end"] - 0.05), c["end"] + 99)
    limit = min(c["end"] + settings.LAUGHTER_TAIL_EXTEND_SECONDS, nxt - 0.05)
    t = c["end"]
    while t + 0.5 <= limit and int(t + 0.25) < len(lg) and lg[int(t + 0.25)] >= 0.3:
        t += 0.5
    if t > c["end"] + 0.2:
        c["end"] = round(t, 3)
        c["_laughter_tail"] = True


def _vision_context(media_path, c):
    """Optional: a vision model describes 3 frames in one sentence each, so the judge sees what the transcript cannot."""
    if not (settings.VISION_CONTEXT_ENABLED and media_path and llm_client.role_enabled("vision")):
        return ""
    try:
        import subprocess, tempfile
        d = tempfile.mkdtemp()
        parts = []
        for i, f in enumerate((0.15, 0.5, 0.92)):
            t = c["start"] + f * (c["end"] - c["start"])
            fp = os.path.join(d, f"{i}.jpg")
            subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", f"{t:.2f}", "-i", media_path, "-frames:v", "1",
                            "-vf", "scale=640:-2", fp], capture_output=True)
            if os.path.exists(fp):
                ans, _ = llm_client.generate("vision", "In ONE short sentence, say what is happening on screen (game events, "
                                             "the streamer's face/expression, any text).", json_mode=False, images=[fp], num_predict=60)
                parts.append(ans.strip().split("\n")[0][:160])
        return ("\nWHAT THE PICTURE SHOWS (start / middle / end, from a vision model): " + " | ".join(parts) + "\n") if parts else ""
    except Exception as e:
        print(f"[Selector]   vision context unavailable ({e}).")
        return ""


def signals_window_stats(signals, start, end):
    import signals as sigmod
    return sigmod.window_stats(signals, start, end)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python clip_selector.py <transcript.json> [audio_flags.json]")
        sys.exit(1)
    select_clips(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
