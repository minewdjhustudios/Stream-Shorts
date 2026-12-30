r"""
"Why didn't it find THIS?"  - check the system against moments YOU know are funny.

    python src\probe_moments.py <stream_id_or_cache_name> 12:34 45:10 1:02:30

For each timestamp it reports: the evidence in the +-20 s around it (which channels fired and how strongly, the transcript cues),
whether a pre-rank window covered it, whether the LLM/selector produced a candidate there and, if it was rejected, the exact
reason (from logs\rejections.csv). It also rebuilds the stream's timeline page with your moments marked in red.
Use it after every stream where you remember something funny that did not come out: it turns "the system missed it" into
"it missed it BECAUSE ...", which is what tells you which setting or channel to fix.
"""
import os
import sys
import csv
import glob
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import signals as sg
from common import read_json
from timeline_report import parse_ts, write_timeline


def _load_sig(key):
    cands = glob.glob(os.path.join(settings.WORK_DIR, f"*{key}*{sg.SIGNALS_SUFFIX}"))
    if not cands:
        sys.exit(f"No cached signals for '{key}' in {settings.WORK_DIR}. Run a pipeline pass first (test_pipeline_full.py --vod ...).")
    d = read_json(cands[0])
    sig = {k: (np.array(v) if isinstance(v, list) and v and isinstance(v[0], (int, float)) else v) for k, v in d.items()}
    sig["chat_reliable"], sig["chat_corr"] = sg.chat_reliability(sig) if sig.get("chat") is not None else (False, 0.0)
    return sig, os.path.basename(cands[0]).replace(sg.SIGNALS_SUFFIX, "")


def probe(key, stamps):
    sig, base = _load_sig(key)
    pre = read_json(os.path.join(settings.WORK_DIR, base + "_prerank.json"), [])
    shortlist = read_json(os.path.join(settings.WORK_DIR, base + "_clips.json"), [])
    final = read_json(os.path.join(settings.WORK_DIR, base + "_final_clips.json"), [])
    rej = []
    if os.path.exists(settings.REJECTION_LOG_FILE):
        rej = [r for r in csv.DictReader(open(settings.REJECTION_LOG_FILE, encoding="utf-8")) if key in (r.get("video_id") or "") or base in (r.get("video_id") or "")]
    known = []
    for s in stamps:
        t = parse_ts(s)
        known.append(t)
        ev = sg.window_evidence(sig, t - 20, t + 20)
        print(f"\n=== {s} ({t:.0f}s) ===")
        print(f"evidence: fired={ev['fired'] or 'NOTHING'} convergence={ev['convergence']} peaks={ev['families']}")
        for c in ev["cues"]:
            print(f"   cue {c['type']} @ {c['t']:.0f}s: {c['text'][:50]}")
        in_pre = [w for w in pre if w[0] - 5 <= t <= w[1] + 5]
        print("pre-rank window:", f"YES ({in_pre[0][0]:.0f}-{in_pre[0][1]:.0f}s, score {in_pre[0][2]:.2f})" if in_pre else
              "NO  -> the evidence channels did not make this stand out; the LLM only saw it if the transcript chunk proposed it")
        hit = [c for c in shortlist if c["start"] - 5 <= t <= c["end"] + 5]
        fin = [c for c in final if c["start"] - 5 <= t <= c["end"] + 5]
        if fin:
            print(f"RESULT: became a FINAL clip ({fin[0]['start']:.0f}-{fin[0]['end']:.0f}s)")
        elif hit:
            print(f"RESULT: shortlisted but dropped at the footage validator (see its REJECT line).")
        else:
            near = [r for r in rej if r.get("start") and r.get("end") and float(r["start"]) - 10 <= t <= float(r["end"]) + 10]
            if near:
                print("RESULT: candidate was created then REJECTED:")
                for r in near[:4]:
                    print(f"   - [{r['stage']}] {r['reason']}")
            else:
                print("RESULT: no candidate was ever produced here (the LLM never proposed it). If the evidence above is strong, the "
                      "prompt/model missed it; if the evidence is empty, this moment is deadpan - check the transcript wording.")
    out = write_timeline(sig, os.path.join(settings.LOG_DIR, f"timeline_{base}.html"), prerank=pre, shortlist=shortlist,
                         final=final, known=known, title=base)
    print(f"\nTimeline with your moments in red: {out}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    probe(sys.argv[1], sys.argv[2:])
