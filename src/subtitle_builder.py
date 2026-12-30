"""
Step 5: builds ONE ASS file for the finished timeline: karaoke captions,
the hook banner, an optional one-line context caption (community clips)
and the watermark. Everything is drawn once, after the edit is assembled.

v3 changes:
 * Captions now sit inside the gameplay panel, above the bottom UI zone, on a
   translucent box (they used to sit ~72% down in white-on-white canvas).
 * The hook banner is capped at 2 lines, sized to fit the width, placed in the
   gameplay panel below the face, and shown once.
 * Hook banner / captions never describe the footage: the banner text is vetted
   in metadata_builder.
 * Watermark is part of the ASS file (no drawtext/font-path escaping).
"""
import os
import sys
import re

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import framing
from font_utils import resolve_caption_font
from common import is_sentence_end
from content_filter import mask_profanity
import numpy as np

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{styles}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _fmt_time(t):
    t = max(0.0, t)
    h, m, s = int(t // 3600), int((t % 3600) // 60), t % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def _esc(text):
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def _wrap_balanced(text, max_lines):
    words = text.split()
    if len(words) <= 1 or max_lines <= 1:
        return [text]
    best, best_score = [text], 10 ** 9
    for k in range(1, len(words)):
        a, b = " ".join(words[:k]), " ".join(words[k:])
        score = max(len(a), len(b))
        if score < best_score:
            best, best_score = [a, b], score
    return best if len(text) > 16 else [text]


def _group_words(words, group_size, min_size=None, max_size=None):
    """Groups of 2-4 words [overhaul 6/10: one rule, target `group_size`]. A group ends at a sentence end or a pause > 0.7 s;
    a lone orphan word is merged into a neighbour when that keeps the group within max_size."""
    min_size = min_size or settings.SUBTITLE_STYLE.get("min_words_per_group", 2)
    max_size = max_size or settings.SUBTITLE_STYLE.get("max_words_per_group", 4)
    group_size = max(min_size, min(max_size, group_size))
    groups, cur = [], []
    for i, w in enumerate(words):
        if cur and (w["start"] - cur[-1]["end"] > 0.7):
            groups.append(cur)
            cur = []
        cur.append(w)
        if len(cur) >= group_size or is_sentence_end(w["word"]):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    merged = []
    for g in groups:
        if len(g) < min_size and merged:
            prev = merged[-1]
            if len(prev) + len(g) <= max_size and g[0]["start"] - prev[-1]["end"] <= 0.7:
                prev.extend(g)
                continue
        merged.append(list(g))
    out = []
    for i, g in enumerate(merged):                       # an orphan at the start of a sentence joins the next group
        if len(g) < min_size and i + 1 < len(merged) and len(g) + len(merged[i + 1]) <= max_size \
                and merged[i + 1][0]["start"] - g[-1]["end"] <= 0.7:
            merged[i + 1] = g + merged[i + 1]
            continue
        out.append(g)
    return out


_STOP = {"the", "and", "with", "in", "a", "an", "of", "to", "is", "it", "that", "this", "for", "on", "at", "but", "or", "so", "i", "you"}


def emphasis_indices(words, loudness=None):
    """[overhaul 16.4] Emphasis by DELIVERY, not part of speech: at most ONE word per sentence - the one stretched well beyond the
    sentence's average word duration or said loudest. Returns a set of word indices."""
    style = settings.SUBTITLE_STYLE
    if not style.get("emphasis"):
        return set()
    picked, i = set(), 0
    n = len(words)
    while i < n:
        j = i
        while j < n and not is_sentence_end(words[j]["word"]) and (j + 1 >= n or words[j + 1]["start"] - words[j]["end"] < 0.7):
            j += 1
        idx = list(range(i, min(j, n - 1) + 1))
        i = j + 1
        if len(idx) < 3:
            continue
        durs = np.array([max(0.02, words[k]["end"] - words[k]["start"]) for k in idx])
        # a long word is naturally longer: normalise by letter count
        per_char = durs / np.array([max(2, len(re.sub(r"[^A-Za-z]", "", words[k]["word"]))) for k in idx])
        ratio = per_char / max(1e-6, float(per_char.mean()))
        best, best_score = None, 0.0
        for pos, k in enumerate(idx):
            core = re.sub(r"[^a-z]", "", words[k]["word"].lower())
            if len(core) < 4 or core in _STOP:
                continue
            score = ratio[pos] / style.get("emphasis_min_duration_ratio", 1.45)
            if loudness is not None and loudness[k] is not None:
                lv = np.array([loudness[m] for m in idx])
                score = max(score, (loudness[k] - float(lv.mean())) / 6.0)
            if score >= 1.0 and score > best_score:
                best, best_score = k, score
        if best is not None:
            picked.add(best)
    return picked


def _display(word, upper):
    w = re.sub(r"[,;:]+$", "", word.strip())
    if settings.SUBTITLE_STYLE.get("mask_profanity", True):
        w = mask_profanity(w)
    if not re.search(r"[?!]$", w):
        w = w.rstrip(".")
    return _esc(w.upper() if upper else w)


def _clamp_margin(margin_v, text_height):
    """[overhaul 6] Every overlay stays between SAFE_BOTTOM_PX and SAFE_ZONE_MAX_FROM_BOTTOM_PX from the bottom edge."""
    lo = settings.SAFE_BOTTOM_PX
    hi = settings.SAFE_ZONE_MAX_FROM_BOTTOM_PX - text_height
    return int(min(max(margin_v, lo), max(lo, hi)))


def build_ass(words_tl, duration, hook_text=None, context_caption=None, key="clip", word_loudness=None):
    style = settings.SUBTITLE_STYLE
    W, H = settings.OUTPUT_WIDTH, settings.OUTPUT_HEIGHT
    face_h, _ = framing.panel_heights()
    family, found = resolve_caption_font()
    if not found:
        print("[Subtitles] WARNING: no font file in library\\fonts - captions will use Arial. "
              "Drop Montserrat-ExtraBold.ttf into that folder.")
    side = style["side_margin_px"]

    bold = -1 if style["bold"] else 0
    box_c, text_c, hi_c = style["outline_colour"], style["primary_colour"], style["highlight_colour"]

    def style_line(name, size, align, margin_v, primary, secondary, outline_c=box_c, outline=style["outline"], ml=side, mr=side):
        return (f"Style: {name},{family},{size},{primary},{secondary},{outline_c},{style['back_colour']},{bold},0,0,0,"
                f"100,100,0,0,3,{outline},{style['shadow']},{align},{ml},{mr},{margin_v},1")

    # captions: bottom-anchored, clamped to the 450-850 px safe band
    cap_lines = 2
    cap_h = int(cap_lines * style["font_size"] * 1.2 + 2 * style["outline"])
    cap_margin = _clamp_margin(style["bottom_margin_px"], cap_h)
    cap_top = cap_margin + cap_h
    # banner / context caption: bottom-anchored directly above the captions, also inside the band (never on the face)
    banner_lines = _wrap_balanced(mask_profanity(hook_text.upper()), settings.HOOK_BANNER_MAX_LINES) if hook_text else []
    longest = max((len(l) for l in banner_lines), default=1)
    avail = W - 2 * side - 2 * style["outline"]
    banner_bottom = cap_top + 12
    room = max(120, settings.SAFE_ZONE_MAX_FROM_BOTTOM_PX - banner_bottom)
    fit_h = int((room - 2 * style["outline"]) / (1.2 * max(1, len(banner_lines))))
    banner_size = int(max(40, min(80, avail / (longest * 0.74), fit_h)))
    banner_h = int(len(banner_lines) * banner_size * 1.2 + 2 * style["outline"])
    banner_margin = _clamp_margin(banner_bottom, banner_h)
    ctx_h = int(2 * 44 * 1.2 + 24)
    ctx_margin = _clamp_margin(banner_bottom, ctx_h)

    styles = "\n".join([
        style_line("Default", style["font_size"], 2, cap_margin, hi_c, text_c),
        style_line("Banner", banner_size, 2, banner_margin, text_c, text_c),
        style_line("Context", 44, 2, ctx_margin, text_c, text_c, outline=12),
        f"Style: Mark,{family},30,&H8CFFFFFF,&H8CFFFFFF,&H00000000,&H00000000,{bold},0,0,0,100,100,0,0,1,0,0,1,36,36,{H - face_h + 18},1",
    ])
    lines = [ASS_HEADER.format(width=W, height=H, styles=styles)]

    groups = _group_words(words_tl, style["words_per_group"])
    emph = emphasis_indices(words_tl, word_loudness)
    widx = {id(w): k for k, w in enumerate(words_tl)}
    scale = style.get("emphasis_scale", 108)
    for gi, group in enumerate(groups):
        g_start, g_last = group[0]["start"], group[-1]["end"]
        nxt = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else duration
        g_end = min(g_last + 0.15, nxt) if nxt - g_last < 0.6 else g_last + 0.15
        g_end = min(max(g_end, g_start + 0.12), duration)
        text, prev_end = "", g_start
        for w in group:
            gap = w["start"] - prev_end
            if gap > 0.02:
                text += f"{{\\k{max(1, int(round(gap * 100)))}}}"
            shown = _display(w['word'], style['uppercase'])
            if widx.get(id(w)) in emph:
                shown = f"{{\\fscx{scale}\\fscy{scale}}}{shown}{{\\fscx100\\fscy100}}"
            text += f"{{\\kf{max(1, int(round((w['end'] - w['start']) * 100)))}}}{shown} "
            prev_end = w["end"]
        pop = "{\\t(0,80,\\fscx100\\fscy100)\\fscx92\\fscy92}" if style.get("pop_animation") else ""
        lines.append(f"Dialogue: 0,{_fmt_time(g_start)},{_fmt_time(g_end)},Default,,0,0,0,,{pop}{text.strip()}")

    t_cursor = 0.0
    if hook_text and settings.ADD_HOOK_TITLE:
        end = min(settings.HOOK_TITLE_DURATION_SECONDS, duration)
        body = "\\N".join(_esc(l) for l in banner_lines)
        lines.append(f"Dialogue: 2,{_fmt_time(0)},{_fmt_time(end)},Banner,,0,0,0,,{{\\fad(100,150)}}{body}")
        t_cursor = end + 0.15

    if context_caption and settings.ADD_CONTEXT_CAPTION:
        ctx_lines = _wrap_balanced(context_caption, 2)
        if len(context_caption) > 34 and len(ctx_lines) == 1:
            ctx_lines = _wrap_balanced(context_caption + " ", 2)
        end = min(t_cursor + settings.CONTEXT_CAPTION_SECONDS, duration)
        if end - t_cursor > 0.5:
            body = "\\N".join(_esc(l) for l in ctx_lines)
            lines.append(f"Dialogue: 2,{_fmt_time(t_cursor)},{_fmt_time(end)},Context,,0,0,0,,{{\\fad(120,150)}}{body}")

    if settings.ADD_OUTRO_WATERMARK and settings.WATERMARK_TEXT:
        lines.append(f"Dialogue: 3,{_fmt_time(0)},{_fmt_time(duration)},Mark,,0,0,0,,{_esc(settings.WATERMARK_TEXT)}")

    out_path = os.path.join(settings.WORK_DIR, f"subs_{key}.ass")
    os.makedirs(settings.WORK_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out_path
