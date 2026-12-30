"""
On-screen and game-audio events (no chat).  Something visibly happens: a death screen, an explosion, a sudden scene change,
a big UI flash; or the GAME track gets a sudden spike. One cheap ffmpeg pass over the gameplay area at low rate/size.
"""
import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import decode_gray_frames, decode_audio


def _smooth(a, k):
    """Moving average, same length as the input for ANY length (np.convolve 'same' misbehaves when the kernel is longer)."""
    a = np.asarray(a, float)
    k = max(1, min(int(k), len(a)))
    pad = np.pad(a, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def screen_change_per_second(video_path, area, duration, fps=2):
    """Per-second burstiness of picture change inside `area` = (x, y, w, h). Returns an array or None."""
    try:
        fr = decode_gray_frames(video_path, 0, duration, fps, crop=area, size=(64, 36))
    except Exception as e:
        print(f"[Screen] unavailable ({e})")
        return None
    if len(fr) < 4:
        return None
    d = np.abs(np.diff(fr.astype(np.int16), axis=0))
    mean_change = d.mean(axis=(1, 2))
    big = (d > 40).mean(axis=(1, 2))                       # share of pixels that changed a lot (flashes, cuts)
    score = mean_change / 12.0 + big * 4.0
    per = np.zeros(int(np.ceil(duration)))
    cnt = np.zeros_like(per)
    for i, v in enumerate(score):
        s = int((i + 1) / fps)
        if s < len(per):
            per[s] = max(per[s], v)
            cnt[s] += 1
    # an event is a change that stands out from the local level (constant fast gameplay is not an event)
    base = _smooth(per, 31)
    return np.clip(per - base, 0, None)


def game_audio_per_second(video_path, track, duration):
    """Sudden spikes on the GAME audio track (death sound, explosion, jump-scare), relative to the track's own level."""
    if track is None:
        return None
    try:
        y = decode_audio(video_path, sr=8000, track=track)
    except Exception as e:
        print(f"[Screen] game audio unavailable ({e})")
        return None
    n = len(y) // 8000
    if n < 5:
        return None
    db = 20 * np.log10(np.maximum(np.sqrt((y[: n * 8000].reshape(n, 8000).astype(np.float64) ** 2).mean(axis=1)), 1e-7))
    base = _smooth(db, 31)
    return np.clip(db - base, 0, None)
