"""
Step 3: audio analysis.

v3 changes (brief s9 / critique):
 * The old analyzer labelled ANY loud-then-quiet moment a "classic shocked/
   stunned reaction" and the prompt called that "a STRONG signal". A drawing
   game is full of loud-then-quiet moments, which is how dead Gartic Phone
   time kept getting picked. It is now called loud_then_pause, it is only a
   weak hint, and the selector only shows it when real speech came just
   before it.
 * Muted/dropped-track stretches (true digital zero) and long silent
   stretches are reported as DEAD ZONES so the LLM can see them.
"""
import os
import sys
import json
import time
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import decode_audio, write_json

FLAGS_SUFFIX = "_audio_flags_v3.json"


def rms_db_series(y, sr, frame_s=0.1):
    hop = max(1, int(sr * frame_s))
    n = len(y) // hop
    if n == 0:
        return np.array([-120.0])
    frames = y[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-7))


def _runs(mask, frame_s, min_seconds):
    """[(start_s, end_s)] for runs of True at least min_seconds long."""
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if (i - start) * frame_s >= min_seconds:
                runs.append((round(start * frame_s, 2), round(i * frame_s, 2)))
            start = None
    if start is not None and (len(mask) - start) * frame_s >= min_seconds:
        runs.append((round(start * frame_s, 2), round(len(mask) * frame_s, 2)))
    return runs


def analyze_audio(video_path: str, track: int = None) -> str:
    print(f"[AudioAnalyzer] Loading audio track from {os.path.basename(video_path)}...")
    t0 = time.time()
    sr = settings.AUDIO_SAMPLE_RATE
    y = decode_audio(video_path, sr=sr, track=track)      # [overhaul 12.3] mic-only track when available: game audio cannot mask dead air

    window_seconds = settings.AUDIO_WINDOW_SECONDS
    hop = int(window_seconds * sr)
    n_windows = max(1, len(y) // hop)
    energy = np.array([np.sqrt(np.mean(y[i * hop:(i + 1) * hop] ** 2)) for i in range(n_windows)])
    min_lin = 10 ** (settings.AUDIO_SPIKE_MIN_DBFS / 20)

    flags = []
    for i in range(n_windows):
        start_idx = max(0, i - settings.AUDIO_BASELINE_WINDOW_COUNT)
        baseline = np.mean(energy[start_idx:i]) if i > 0 else energy[i]
        if baseline <= 1e-6 or energy[i] < min_lin:
            continue
        ratio = energy[i] / baseline
        t = i * window_seconds
        if ratio >= settings.AUDIO_SPIKE_THRESHOLD_RATIO:
            entry = {"time": t, "type": "spike", "ratio": round(float(ratio), 2)}
            if flags and (t - flags[-1]["time"]) < settings.AUDIO_MIN_SPIKE_GAP_SECONDS:
                if ratio > flags[-1]["ratio"]:
                    flags[-1] = entry
            else:
                flags.append(entry)

    flags.sort(key=lambda f: f["ratio"], reverse=True)
    flags = flags[:settings.AUDIO_MAX_FLAGS_PER_STREAM]
    flags.sort(key=lambda f: f["time"])

    loud_then_pause = []
    look_ahead = int(settings.AUDIO_POST_SPIKE_WINDOW / window_seconds)
    for flag in flags:
        idx = int(flag["time"] / window_seconds)
        after = energy[idx + 1: idx + 1 + look_ahead]
        if len(after) == 0:
            continue
        after_mean = float(np.mean(after))
        if after_mean < 1e-5:          # exactly-muted afterwards = dropped track, not a reaction
            continue
        if after_mean <= energy[idx] * settings.AUDIO_SILENCE_RATIO:
            loud_then_pause.append({"time": flag["time"], "type": "loud_then_pause",
                                    "note": "loud moment, then quiet (weak hint only; meaningless without speech before it)"})

    db = rms_db_series(y, sr, 0.1)
    muted = _runs(db < settings.AUDIO_DIGITAL_ZERO_DBFS, 0.1, 0.4)
    quiet = _runs(db < settings.AUDIO_SILENCE_DBFS, 0.1, settings.AUDIO_DEAD_ZONE_MIN_SECONDS)

    out_name = os.path.splitext(os.path.basename(video_path))[0] + FLAGS_SUFFIX
    out_path = os.path.join(settings.WORK_DIR, out_name)
    write_json(out_path, {"spikes": flags, "loud_then_pause": loud_then_pause,
                          "muted_spans": muted, "dead_zones": quiet,
                          "duration": round(len(y) / sr, 2)})
    print(f"[AudioAnalyzer] Done in {time.time() - t0:.1f}s. {len(flags)} spike(s), "
          f"{len(loud_then_pause)} loud-then-pause hint(s), {len(muted)} muted span(s), "
          f"{len(quiet)} long quiet stretch(es).")
    return out_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python audio_analyzer.py <video_path>")
        sys.exit(1)
    analyze_audio(sys.argv[1])
