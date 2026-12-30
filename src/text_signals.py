"""
Transcript cues for humour/reaction: the channel that still works when the voice stays flat (deadpan) and when chat is silent.

Per-second weight from patterns that real funny moments leave in the words:
  laugh        "ha ha ha", "lol", "hahaha" (Whisper writes laughter as text)                           weight 1.0
  reaction     "oh my god", "what the", "no way", "I can't", "how did", "I'm dying", "bro" ...         0.6
  repetition   the same word 3+ times inside 2 s ("no no no", "wait wait wait")                         0.7
  burst        a short exclaimed line right after a >= 3 s lull                                        0.7
  stack        several "?" lines in 4 s (confusion/escalation)                                         0.5
  swear_burst  two or more swear words in 3 s                                                          0.5
  callback     a 3-word phrase that has recurred 3+ times across the stream (running gag)             0.5
Returns (per_second_array, cues[]) - cues carry t, type, weight and the words, and are shown to the LLM as evidence.
"""
import os
import re
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings

_LAUGH = re.compile(r"^(?:ha){2,}h?$|^(?:he){2,}h?$|^lol+$|^lmao+$|^ahaha+h?$|^hahaha+$|^kek+w?$", re.I)
_REACT_PHRASES = ["oh my god", "oh my days", "what the", "no way", "i can't", "i cant", "how did", "i'm dying", "im dying", "i'm crying",
                  "are you kidding", "you're joking", "youre joking", "what is happening", "what's happening", "oh no", "not again",
                  "why would", "that's insane", "thats insane", "holy", "oh my", "wait what", "hold on", "bro", "dude", "mate what",
                  "i don't believe", "i dont believe", "you've got to be", "stop it", "shut up", "are you serious", "that did not just"]
_STOP = {"the", "and", "that", "this", "with", "have", "just", "like", "what", "you", "are", "for", "but", "not", "was", "its", "it's",
         "i'm", "going", "gonna", "okay", "yeah", "right", "know", "think", "they", "there", "then", "here"}


def _norm(w):
    return re.sub(r"[^a-z0-9']", "", w.lower())


def cue_list(words):
    cues = []
    n = len(words)
    toks = [_norm(w["word"]) for w in words]
    # laughter tokens: >= 3 'ha' like tokens within 3 s, or one long ha-run token
    ha_idx = [i for i, t in enumerate(toks) if t in ("ha", "haha", "hah", "he", "heh", "hehe") or _LAUGH.match(t or "")]
    i = 0
    while i < len(ha_idx):
        j = i
        while j + 1 < len(ha_idx) and words[ha_idx[j + 1]]["start"] - words[ha_idx[i]]["start"] <= 3.0:
            j += 1
        if (j - i + 1 >= 3) or any(_LAUGH.match(toks[k] or "") and len(toks[k]) >= 4 for k in ha_idx[i:j + 1]):
            cues.append({"t": words[ha_idx[i]]["start"], "type": "laugh", "weight": 1.0,
                         "text": " ".join(words[k]["word"] for k in range(ha_idx[i], min(n, ha_idx[j] + 1)))})
        i = j + 1
    # reaction phrases
    text_pos = []
    full = ""
    for i, t in enumerate(toks):
        text_pos.append(len(full))
        full += t + " "
    for ph in _REACT_PHRASES:
        for m in re.finditer(r"\b" + re.escape(ph) + r"\b", full):
            k = max(0, np.searchsorted(text_pos, m.start(), side="right") - 1)
            cues.append({"t": words[k]["start"], "type": "reaction", "weight": 0.6, "text": ph})
    # repetition
    i = 0
    while i < n:
        j = i
        while j + 1 < n and toks[j + 1] == toks[i] and toks[i] and words[j + 1]["start"] - words[i]["start"] <= 2.0:
            j += 1
        if j - i + 1 >= 3 and len(toks[i]) >= 2 and toks[i] not in ("the", "and", "a", "to", "i"):
            cues.append({"t": words[i]["start"], "type": "repetition", "weight": 0.7, "text": " ".join([words[i]["word"]] * (j - i + 1))})
        i = j + 1
    # burst after a lull
    for i in range(1, n):
        if words[i]["start"] - words[i - 1]["end"] >= 3.0:
            k = i
            while k + 1 < n and words[k]["end"] - words[i]["start"] < 2.5 and not words[k]["word"].rstrip().endswith(("!", "?")):
                k += 1
            if k - i + 1 <= 7 and words[k]["word"].rstrip().endswith(("!", "?!", "!?")):
                cues.append({"t": words[i]["start"], "type": "burst", "weight": 0.7, "text": " ".join(w["word"] for w in words[i:k + 1])})
    # question stack
    qs = [i for i, w in enumerate(words) if w["word"].rstrip().endswith("?")]
    for a in range(len(qs) - 2):
        if words[qs[a + 2]]["start"] - words[qs[a]]["start"] <= 4.0:
            cues.append({"t": words[qs[a]]["start"], "type": "stack", "weight": 0.5, "text": "stacked questions"})
    # swear burst
    sw = {w.lower() for w in settings.PROFANITY_WORDS}
    sidx = [i for i, t in enumerate(toks) if t in sw]
    for a in range(len(sidx) - 1):
        if words[sidx[a + 1]]["start"] - words[sidx[a]]["start"] <= 3.0:
            cues.append({"t": words[sidx[a]]["start"], "type": "swear_burst", "weight": 0.5, "text": "swearing burst"})
    # callbacks / running gags: 3-grams repeated >= 3 times, spaced >= 60 s apart
    grams = {}
    for i in range(n - 2):
        g = tuple(toks[i:i + 3])
        if all(g) and sum(1 for x in g if x not in _STOP and len(x) > 2) >= 2:
            grams.setdefault(g, []).append(words[i]["start"])
    for g, ts in grams.items():
        spaced = [ts[0]]
        for t in ts[1:]:
            if t - spaced[-1] >= 60:
                spaced.append(t)
        if len(spaced) >= 3:
            for t in spaced[1:]:
                cues.append({"t": t, "type": "callback", "weight": 0.5, "text": " ".join(g)})
    cues.sort(key=lambda c: c["t"])
    out, last = [], {}
    for c in cues:                                          # one cue of each type per 1.5 s
        if c["t"] - last.get(c["type"], -9) >= 1.5:
            out.append(c)
            last[c["type"]] = c["t"]
    return out


def text_per_second(words, duration, cues=None):
    cues = cues if cues is not None else cue_list(words)
    n = int(max(1, duration))
    arr = np.zeros(n)
    for c in cues:
        s = int(c["t"])
        for d, f in ((-1, 0.4), (0, 1.0), (1, 0.9), (2, 0.6), (3, 0.3)):      # a cue lifts the seconds around it
            if 0 <= s + d < n:
                arr[s + d] = max(arr[s + d], c["weight"] * f)
    return arr, cues
