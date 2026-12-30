"""
Offline scoring of the selector against your own labels  [overhaul section 17].

Label ~40 moments once (config\labelled_moments.json): the stream's transcript file, the second range, and a label of
"good" (you would post it) or "bad" (you would not). Then after ANY change to prompts, thresholds, weights or the model:

    python src\eval_selector.py                 runs select_clips on each labelled transcript and prints
        top-3 hit rate  : of the moments labelled good, how many land in the selector's top 3 for their stream
        bad pass rate   : how many labelled-bad moments the selector still shortlists
        recall          : good moments found at all
    python src\eval_selector.py --template      writes a labelled_moments.json skeleton from your clip_log.csv
    python src\eval_selector.py --cache         reuse the last shortlist per transcript (instant; scores the cached run again)

Compare two runs before and after a tweak: the number that matters is the bad pass rate going down without top-3 hits going down.
This is the missing measurement step that turns "tune by feel" into "tune by evidence" (the PRERANK_WEIGHTS are guesses until then).
"""
import os
import sys
import csv
import json

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import read_json, write_json


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0)) / max(1e-6, min(a1 - a0, b1 - b0))


def template():
    rows = []
    if os.path.exists(settings.CLIP_LOG_FILE):
        with open(settings.CLIP_LOG_FILE, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("stage") == "scheduled" and r.get("source_video_id"):
                    rows.append({"video_id": r["source_video_id"], "start": float(r["source_start"] or 0), "end": float(r["source_end"] or 0),
                                 "label": "good or bad", "note": r.get("title", "")})
    data = {"transcripts": {"<video_id>": "path to the _transcript.json"}, "moments": rows or
            [{"video_id": "<id>", "start": 0, "end": 30, "label": "good", "note": ""}]}
    write_json(settings.LABELS_FILE, data)
    print(f"Skeleton written to {settings.LABELS_FILE}. Fill in the transcripts map and set each label to good or bad.")


def main():
    if "--template" in sys.argv:
        return template()
    data = read_json(settings.LABELS_FILE, None)
    if not data:
        sys.exit(f"No labels yet: run  python src\\eval_selector.py --template  then label ~40 moments in {settings.LABELS_FILE}")
    use_cache = "--cache" in sys.argv
    from clip_selector import select_clips
    by_video = {}
    for m in data["moments"]:
        by_video.setdefault(m["video_id"], []).append(m)
    good_total = good_found = good_top3 = bad_total = bad_pass = 0
    for vid, moments in by_video.items():
        tpath = data["transcripts"].get(vid)
        if not tpath or not os.path.exists(tpath):
            print(f"skip {vid}: transcript missing")
            continue
        out = os.path.join(settings.WORK_DIR, os.path.splitext(os.path.basename(tpath))[0].replace("_transcript", "") + "_clips.json")
        if not (use_cache and os.path.exists(out)):
            out = select_clips(tpath, video_id=vid + "__eval")
        picks = read_json(out, [])
        for m in moments:
            hit = next((i for i, c in enumerate(picks) if _overlap(m["start"], m["end"], c["start"], c["end"]) >= 0.5), None)
            if m["label"] == "good":
                good_total += 1
                good_found += hit is not None
                good_top3 += hit is not None and hit < 3
            elif m["label"] == "bad":
                bad_total += 1
                bad_pass += hit is not None
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "n/a"
    print("\n=== Selector scorecard ===")
    print(f"good moments in top 3 : {good_top3}/{good_total} ({pct(good_top3, good_total)})")
    print(f"good moments found    : {good_found}/{good_total} ({pct(good_found, good_total)})")
    print(f"bad moments shortlisted: {bad_pass}/{bad_total} ({pct(bad_pass, bad_total)})   <- lower is better")


if __name__ == "__main__":
    main()
