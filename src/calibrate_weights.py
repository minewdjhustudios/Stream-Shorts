r"""
Learn how much to trust each evidence channel FROM YOUR OWN JUDGEMENT  [v5].

Labels come from three places, all chat-free:
  1. every Approve / Reject you click in review_server.py                 (config\review_feedback.json)
  2. moments you labelled good/bad for eval_selector.py                   (config\labelled_moments.json + cached signals)
  3. real performance: Shorts above/below the median average-view-% at 7 days (logs\analytics.csv + published_clips.json)

    python src\calibrate_weights.py            fit, show before/after and cross-validated accuracy, save if it genuinely helps
    python src\calibrate_weights.py --dry      fit and show only

A small numpy logistic regression over the channel peaks (voice, text, face, screen, audience) of each labelled clip.
It is only saved when there are >= LEARNED_WEIGHTS_MIN_SAMPLES labels AND cross-validated accuracy beats guessing by a margin;
signals.family_weights() then uses it automatically. Nothing else in the system is changed by it.
"""
import os
import sys
import csv
import glob
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import read_json, write_json

FAMILIES = ["voice", "text", "face", "screen", "audience"]


def _row(families):
    return [float((families or {}).get(f, 0.0)) for f in FAMILIES]


def gather():
    X, y, src = [], [], []
    for fb in read_json(settings.FEEDBACK_FILE, []) or []:
        X.append(_row(fb.get("families")))
        y.append(int(fb["label"]))
        src.append("review")
    labels = read_json(settings.LABELS_FILE, {}) or {}
    if labels.get("moments"):
        import signals as sg
        for m in labels["moments"]:
            if m.get("label") not in ("good", "bad"):
                continue
            cache = glob.glob(os.path.join(settings.WORK_DIR, f"*{m['video_id']}*{sg.SIGNALS_SUFFIX}"))
            if not cache:
                continue
            d = read_json(cache[0])
            sig = {k: (np.array(v) if isinstance(v, list) and v and isinstance(v[0], (int, float)) else v) for k, v in d.items()}
            sig["chat_reliable"] = False
            ev = sg.window_evidence(sig, m["start"], m["end"])
            X.append(_row(ev["families"]))
            y.append(1 if m["label"] == "good" else 0)
            src.append("labelled")
    if os.path.exists(settings.ANALYTICS_FILE):
        reg = {c["youtube_id"]: c for c in (read_json(settings.PUBLISHED_REGISTRY_FILE, []) or [])}
        rows = [r for r in csv.DictReader(open(settings.ANALYTICS_FILE, encoding="utf-8")) if str(r.get("day")) == "7"]
        vals = [float(r["averageViewPercentage"]) for r in rows if r.get("averageViewPercentage")]
        if len(vals) >= 10:
            med = float(np.median(vals))
            for r in rows:
                ev = (reg.get(r.get("youtube_id")) or {}).get("evidence")
                if ev and r.get("averageViewPercentage"):
                    X.append(_row(ev.get("families")))
                    y.append(1 if float(r["averageViewPercentage"]) >= med else 0)
                    src.append("analytics")
    return np.array(X, float).reshape(-1, len(FAMILIES)), np.array(y, float), src


def fit(X, y, l2=0.5, iters=3000, lr=0.3):
    """Logistic regression with L2 (numpy). Returns (weights, bias)."""
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = X.T @ (p - y) / n + l2 * w / n
        w -= lr * g
        b -= lr * float(np.mean(p - y))
    return w, b


def cross_val(X, y, k=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(y))
    folds = np.array_split(idx, k)
    correct = 0
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        w, b = fit(X[tr], y[tr])
        pred = (1 / (1 + np.exp(-(X[te] @ w + b)))) >= 0.5
        correct += int((pred == (y[te] >= 0.5)).sum())
    return correct / len(y)


def weights_from(w):
    pos = np.clip(w, 0, None)
    pos = np.maximum(pos, 0.03 * pos.sum() if pos.sum() > 0 else 0.03)       # never switch a channel fully off
    pos = pos / pos.sum()
    return {f: round(float(v), 3) for f, v in zip(FAMILIES, pos)}


def main():
    X, y, src = gather()
    n = len(y)
    print(f"Labels: {n} ({sum(1 for s in src if s == 'review')} review clicks, {sum(1 for s in src if s == 'labelled')} labelled, "
          f"{sum(1 for s in src if s == 'analytics')} from analytics); {int(y.sum())} good / {int(n - y.sum())} bad.")
    print("Current weights:", {k: round(v, 3) for k, v in settings.FAMILY_WEIGHTS.items()})
    if n < settings.LEARNED_WEIGHTS_MIN_SAMPLES or y.sum() < 5 or (n - y.sum()) < 5:
        print(f"Not enough labels yet (need {settings.LEARNED_WEIGHTS_MIN_SAMPLES} with at least 5 good and 5 bad). Keep approving/rejecting in "
              f"review_server.py - each click is a label.")
        return
    w, b = fit(X, y)
    acc, base = cross_val(X, y), max(y.mean(), 1 - y.mean())
    new = weights_from(w)
    print(f"Learned weights: {new}\nCross-validated accuracy {acc:.0%} vs {base:.0%} for always guessing the majority.")
    if acc < base + 0.03:
        print("Not better than guessing by a useful margin - NOT saved. More labels will help.")
        return
    if "--dry" in sys.argv:
        print("(dry run - not saved)")
        return
    write_json(settings.LEARNED_WEIGHTS_FILE, {"weights": new, "n": n, "cv_accuracy": round(acc, 3), "baseline": round(base, 3)})
    print(f"Saved -> {settings.LEARNED_WEIGHTS_FILE}. The pre-ranker uses these from the next run.")


if __name__ == "__main__":
    main()
