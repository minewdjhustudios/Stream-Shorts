"""
Vocal arousal: how EXCITED does Jack's voice sound right now?  (no chat, no model download, pure numpy)

Funny/shocking moments change HOW he talks, not just how loud: pitch jumps up, pitch range widens, speech accelerates, a short
loud burst follows a quiet stretch. Per second this measures
    loudness over his own baseline         (robust z, median/MAD of THIS stream - quiet streams and loud streams both work)
    pitch level over baseline              (autocorrelation F0, 70-420 Hz, voiced frames only)
    pitch range inside the second          (jumps and squeals)
    speech-rate surge                      (words/second vs the surrounding 60 s)
and combines them to a 0-1 `arousal` series. Deadpan delivery stays low by design: the text-cue and LLM channels cover that.
"""
import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings


def _smooth(a, k):
    """Moving average, same length as the input for ANY length (np.convolve 'same' misbehaves when the kernel is longer)."""
    a = np.asarray(a, float)
    k = max(1, min(int(k), len(a)))
    pad = np.pad(a, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def _robust_z(a, mask=None):
    a = np.asarray(a, float)
    ref = a[mask] if mask is not None and mask.sum() > 20 else a
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826
    return (a - med) / max(mad, 1e-6)


def pitch_frames(y, sr, hop_s=0.04, fmin=70.0, fmax=420.0, batch=4000):
    """F0 per frame (Hz, 0 = unvoiced) + frame rms. FFT-based normalised autocorrelation, vectorised in batches."""
    hop = int(sr * hop_s)
    win = hop * 2
    n = max(0, (len(y) - win) // hop)
    f0 = np.zeros(n)
    rms = np.zeros(n)
    if n == 0:
        return f0, rms, hop_s
    lag_lo, lag_hi = int(sr / fmax), int(sr / fmin)
    nfft = 1
    while nfft < 2 * win:
        nfft *= 2
    idx_base = np.arange(win)
    for b0 in range(0, n, batch):
        b1 = min(n, b0 + batch)
        frames = np.stack([y[i * hop:i * hop + win] for i in range(b0, b1)]).astype(np.float64)
        frames -= frames.mean(axis=1, keepdims=True)
        frames *= np.hanning(win)
        r = np.sqrt((frames ** 2).mean(axis=1))
        spec = np.fft.rfft(frames, nfft, axis=1)
        ac = np.fft.irfft(spec * np.conj(spec), nfft, axis=1)[:, :lag_hi + 1]
        ac0 = np.maximum(ac[:, 0], 1e-9)
        nac = ac[:, lag_lo:lag_hi + 1] / ac0[:, None]
        best = nac.argmax(axis=1)
        peak = nac[np.arange(len(best)), best]
        voiced = (peak > 0.38) & (r > 0.004)
        f = sr / (best + lag_lo)
        f0[b0:b1] = np.where(voiced, f, 0.0)
        rms[b0:b1] = r
    return f0, rms, hop_s


def arousal_per_second(y, sr, speech_wps=None):
    """Returns dict(arousal 0-1, loud_z, pitch_z, range_z, rate_z) per second (length = whole seconds of audio)."""
    f0, rms, hop_s = pitch_frames(y, sr)
    n_s = int(len(y) // sr)
    if n_s < 5 or len(f0) < 50:
        z = np.zeros(max(1, n_s))
        return {"arousal": z, "loud_z": z, "pitch_z": z, "range_z": z, "rate_z": z}
    per = int(round(1.0 / hop_s))
    loud = np.zeros(n_s)
    pmed = np.zeros(n_s)
    prange = np.zeros(n_s)
    voiced_frac = np.zeros(n_s)
    for s in range(n_s):
        a, b = s * per, min(len(f0), (s + 1) * per)
        if b <= a:
            continue
        seg, rseg = f0[a:b], rms[a:b]
        loud[s] = 20 * np.log10(max(1e-6, float(np.sqrt((rseg ** 2).mean()))))
        v = seg[seg > 0]
        voiced_frac[s] = len(v) / len(seg)
        if len(v) >= 4:
            pmed[s] = np.median(v)
            prange[s] = np.percentile(v, 90) - np.percentile(v, 10)
    speaking = (voiced_frac > 0.25) & (loud > np.percentile(loud, 25))
    loud_z = _robust_z(loud, speaking)
    # pitch measured in semitones so a deep voice and a high voice are comparable
    semis = np.where(pmed > 0, 12 * np.log2(np.maximum(pmed, 1.0) / 100.0), 0.0)
    pitch_z = np.where(pmed > 0, _robust_z(semis, speaking & (pmed > 0)), 0.0)
    rng_semis = np.where(prange > 0, prange / np.maximum(pmed, 1.0) * 12.0, 0.0)
    range_z = np.where(prange > 0, _robust_z(rng_semis, speaking & (prange > 0)), 0.0)
    rate_z = np.zeros(n_s)
    if speech_wps is not None:
        sp = np.zeros(n_s)
        k = min(n_s, len(speech_wps))
        sp[:k] = speech_wps[:k]
        sm = _smooth(sp, 3)
        base = _smooth(sp, 61)
        rate_z = np.clip((sm - base) / np.maximum(base + 1.0, 1.0), -1, 3)
    raw = (0.40 * np.clip(loud_z, -2, 6) + 0.25 * np.clip(pitch_z, -2, 6) + 0.20 * np.clip(range_z, -2, 6) + 0.15 * 3.0 * rate_z)
    arousal = np.clip(_smooth(raw, 2) / 3.5, 0, 1)
    arousal[~(voiced_frac > 0.05)] *= 0.5                    # no voice in that second: a loud game sound is not Jack getting excited
    return {"arousal": arousal, "loud_z": loud_z, "pitch_z": pitch_z, "range_z": range_z, "rate_z": rate_z}
