"""
Acoustic + engagement signals per stream  [overhaul 3.5, 3.7, 13.1, 13.10].

All outputs are per-second numpy arrays so they can be fused:
    loud      RMS loudness in dB (1 s)
    speech    words per second (from the transcript)
    laughter  0-1 laughter likelihood  (heuristic: periodic 3-8 Hz energy bursts, strong, little transcribed speech)
    overlap   0-1 share of the second with 2+ voice tracks active (needs separate tracks, else None)
    face      facecam movement (frame difference of the facecam region, ONE ffmpeg pass)
    chat      audience excitement (chat_analyzer), optional

+ reaction_beats(): speech -> peak >= 8 dB over the 30 s baseline -> laughter or a >= 0.8 s lull
+ prerank_windows(): the guide's peak-based pre-ranker, returning the windows the LLM MUST judge
The laughter detector is a transparent heuristic, not a trained model: calibrate its weight on the labelled set (eval_selector.py).
"""
import os
import sys
import json
import time
import numpy as np

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from common import decode_audio, write_json, read_json, decode_gray_frames, video_dims, media_duration
import vocal_arousal
import text_signals
import screen_events

SIGNALS_SUFFIX = "_signals_v2.json"


def _z(a):
    a = np.asarray(a, float)
    sd = a.std()
    return (a - a.mean()) / sd if sd > 1e-9 else np.zeros_like(a)


# ----------------------------------------------------------------- loudness ---
def loudness_db_per_second(y, sr):
    hop = sr
    n = len(y) // hop
    if n == 0:
        return np.array([-120.0])
    fr = y[: n * hop].reshape(n, hop).astype(np.float64)
    return 20 * np.log10(np.maximum(np.sqrt((fr ** 2).mean(axis=1)), 1e-7))


def speech_per_second(words, n):
    sp = np.zeros(n)
    for w in words:
        i = int((w["start"] + w["end"]) / 2)
        if 0 <= i < n:
            sp[i] += 1
    return sp


# ----------------------------------------------------------------- laughter ---
def laughter_per_second(y, sr, speech_wps=None):
    """Heuristic laughter likelihood in [0,1] per second.
    Laughter = repeated bursts (ha-ha-ha) at 3-8 Hz in the energy envelope, loud, with few transcribed words.
    Collective laughter / wheezing is louder and more broadband than one voice, which raises the loudness term."""
    hop_s = 0.02
    hop = int(sr * hop_s)
    n_f = len(y) // hop
    if n_f < 100:
        return np.zeros(max(1, len(y) // sr))
    env = np.sqrt((y[: n_f * hop].reshape(n_f, hop).astype(np.float64) ** 2).mean(axis=1))
    env_db = 20 * np.log10(np.maximum(env, 1e-7))
    n_s = int(n_f * hop_s)
    out = np.zeros(max(1, n_s))
    win = int(2.0 / hop_s)                                         # 2 s analysis window
    fr_axis = np.fft.rfftfreq(win, d=hop_s)
    band = (fr_axis >= 3.0) & (fr_axis <= 8.0)
    total = (fr_axis >= 0.5) & (fr_axis <= 12.0)
    floor = np.percentile(env_db, 20)
    ceil = np.percentile(env_db, 95)
    for s in range(n_s):
        a = int(s / hop_s) - win // 2
        a = max(0, min(a, n_f - win))
        seg = env_db[a:a + win]
        if len(seg) < win:
            continue
        loud_term = np.clip((seg.mean() - floor) / max(6.0, ceil - floor), 0, 1)
        x = seg - seg.mean()
        spec = np.abs(np.fft.rfft(x * np.hanning(win))) ** 2
        periodic = spec[band].max() / max(1e-9, spec[total].sum()) if spec[total].sum() > 0 else 0.0
        burst = np.clip(x.std() / 6.0, 0, 1)                          # bursts need real dynamics
        out[s] = float(np.clip(periodic * 3.0, 0, 1) * burst * loud_term)
    if speech_wps is not None:
        sp = np.zeros(len(out))
        k = min(len(out), len(speech_wps))
        sp[:k] = np.clip(speech_wps[:k] / 3.0, 0, 1)               # >= 3 words/s: transcribed speech, not laughter
        out = out * (1.0 - 0.7 * sp)
    k = np.ones(3) / 3
    return np.clip(np.convolve(out, k, mode="same"), 0, 1)


# ------------------------------------------------------------------ overlap ---
def overlap_index(track_wavs_or_arrays, sr):
    """Cross-talk index from SEPARATE voice tracks (mic + Discord): share of each second where >= 2 tracks carry voice.
    Returns None when fewer than two tracks are available (a mixed track cannot show overlap)."""
    tracks = [t for t in track_wavs_or_arrays if t is not None and len(t) > sr]
    if len(tracks) < 2:
        return None
    n = min(len(t) for t in tracks) // sr
    act = []
    for t in tracks:
        db = 20 * np.log10(np.maximum(np.sqrt((t[: n * sr].reshape(n, sr).astype(np.float64) ** 2).mean(axis=1)), 1e-7))
        act.append(db > max(-45.0, np.percentile(db, 60)))
    count = np.sum(act, axis=0)
    return (count >= 2).astype(float)


# ---------------------------------------------------------------- face motion ---
def facecam_motion_per_second(video_path, region, duration, fps=None):
    """Facecam movement per second from a SINGLE ffmpeg pass over the facecam region (cheap proxy for
    expressiveness: leaning, ducking, laughing, big head movement)."""
    fps = fps or settings.PRERANK_FACE_SAMPLE_FPS
    try:
        frames = decode_gray_frames(video_path, 0, duration, fps, crop=region, size=(64, 36))
    except Exception as e:
        print(f"[Signals] facecam motion unavailable ({e})")
        return None
    if len(frames) < 3:
        return None
    d = np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=(1, 2))
    per = np.zeros(int(np.ceil(duration)))
    cnt = np.zeros_like(per)
    for i, v in enumerate(d):
        s = int((i + 1) / fps)
        if s < len(per):
            per[s] += v
            cnt[s] += 1
    return per / np.maximum(cnt, 1)


# ----------------------------------------------------------- reaction beats ---
def reaction_beats(y, sr, words, laughter=None):
    """[13.10 / 3.5] A moment is a reaction beat ONLY if all three hold:
         1. speech in the REACTION_BEAT_SPEECH_BEFORE_SECONDS before the peak,
         2. a peak >= REACTION_BEAT_MIN_PEAK_DB_OVER dB above the 30 s baseline,
         3. then laughter, or a lull of >= REACTION_BEAT_MIN_LULL_SECONDS (not digital zero = muted track).
    A drawing-game lull cannot fire because rule 1 needs speech and rule 2 needs a real peak."""
    frame = 0.1
    db = 20 * np.log10(np.maximum(np.array([np.sqrt(np.mean(y[i:i + int(sr * frame)].astype(np.float64) ** 2))
                                            for i in range(0, len(y) - int(sr * frame), int(sr * frame))] or [1e-7]), 1e-7))
    n = len(db)
    base_n = int(settings.REACTION_BEAT_BASELINE_SECONDS / frame)
    wstarts = np.array([w["start"] for w in words]) if words else np.array([])
    beats = []
    i = 0
    while i < n:
        a = max(0, i - base_n)
        baseline = float(np.median(db[a:i])) if i - a >= 10 else float(np.median(db[: min(n, base_n)]))
        if db[i] >= baseline + settings.REACTION_BEAT_MIN_PEAK_DB_OVER and db[i] > settings.AUDIO_SPIKE_MIN_DBFS:
            j = i
            while j + 1 < n and db[j + 1] >= db[i] - 6.0 and j - i < 40:
                j += 1
            peak_t = i * frame
            peak_end = j * frame
            spoke = bool(len(wstarts)) and bool(np.any((wstarts >= peak_t - settings.REACTION_BEAT_SPEECH_BEFORE_SECONDS) & (wstarts <= peak_t + 0.5)))
            if spoke:
                after_a = int(peak_end / frame) + 1
                after_b = after_a + int(3.0 / frame)
                seg = db[after_a:after_b]
                lull = False
                if len(seg):
                    need = int(settings.REACTION_BEAT_MIN_LULL_SECONDS / frame)
                    quiet = (seg < max(settings.AUDIO_SILENCE_DBFS, baseline - 6.0)) & (seg > settings.AUDIO_DIGITAL_ZERO_DBFS)
                    run = best = 0
                    for q in quiet:
                        run = run + 1 if q else 0
                        best = max(best, run)
                    lull = best >= need
                laugh = False
                if laughter is not None:
                    s0, s1 = int(peak_end), int(peak_end) + 4
                    laugh = bool(len(laughter[s0:s1]) and laughter[s0:s1].max() >= 0.35)
                if lull or laugh:
                    beats.append({"time": round(peak_t, 2), "kind": "laughter" if laugh else "stunned_silence",
                                  "peak_db": round(float(db[i]), 1), "baseline_db": round(baseline, 1)})
            i = j + int(5.0 / frame)                                  # one beat per 5 s
        else:
            i += 1
    return beats


# ------------------------------------------------------------------- compute ---
def _is_num_list(v):
    """Cached JSON list -> ndarray only for real numeric series (beats/cues stay lists, even when empty)."""
    return isinstance(v, list) and len(v) > 0 and isinstance(v[0], (int, float))


def compute_signals(video_path, transcript_words, mic_track=None, other_tracks=None, face_region=None, chat_sig=None,
                    cache_key=None, use_cache=True, face_video=None, game_track=None, screen_area=None):
    """Builds (and caches) every per-second signal for the stream. Returns a dict of numpy arrays + beats + cues.
    CHAT-FREE channels (these carry detection on their own): laughter, vocal arousal, reaction beats, transcript cues,
    facecam movement, on-screen events, game-audio spikes, cross-talk. Chat is optional and only used if it proves trustworthy."""
    cache = os.path.join(settings.WORK_DIR, (cache_key or os.path.splitext(os.path.basename(video_path))[0]) + SIGNALS_SUFFIX)
    if use_cache and os.path.exists(cache):
        try:
            d = read_json(cache)
            sig = {k: (np.array(v) if _is_num_list(v) else v) for k, v in d.items()}
            if chat_sig is not None:
                sig["chat"] = np.asarray(chat_sig, float)
                sig["chat_reliable"], sig["chat_corr"] = chat_reliability(sig)
            print(f"[Signals] Reusing cached signals: {cache}")
            return sig
        except Exception:
            pass
    t0 = time.time()
    sr = settings.AUDIO_SAMPLE_RATE
    y = decode_audio(video_path, sr=sr, track=mic_track) if mic_track is not None else decode_audio(video_path, sr=sr)
    dur = len(y) / sr
    n = int(max(1, dur))
    loud = loudness_db_per_second(y, sr)
    speech = speech_per_second(transcript_words, n)
    laugh = laughter_per_second(y, sr, speech)
    beats = reaction_beats(y, sr, transcript_words, laugh)
    try:
        arousal = vocal_arousal.arousal_per_second(y, sr, speech)["arousal"]
    except Exception as e:
        print(f"[Signals] vocal arousal unavailable ({e})")
        arousal = None
    text_arr, cues = text_signals.text_per_second(transcript_words, dur)
    overlap = None
    if other_tracks:
        arrs = [y] + [decode_audio(video_path, sr=sr, track=t) for t in other_tracks]
        overlap = overlap_index(arrs, sr)
    face = facecam_motion_per_second(face_video or video_path, face_region, dur) if face_region else None
    screen = screen_events.screen_change_per_second(video_path, screen_area, dur) if screen_area else None
    game_audio = screen_events.game_audio_per_second(video_path, game_track, dur)

    def fit(a):
        if a is None:
            return None
        out = np.zeros(n)
        k = min(n, len(a))
        out[:k] = np.asarray(a)[:k]
        return out
    sig = {"duration": dur, "loud": fit(loud), "speech": fit(speech), "laughter": fit(laugh), "arousal": fit(arousal),
           "text": fit(text_arr), "overlap": fit(overlap), "face": fit(face), "screen": fit(screen), "game_audio": fit(game_audio),
           "chat": fit(chat_sig), "beats": beats, "cues": cues}
    sig["mic_clean"] = mic_track is not None
    sig["chat_reliable"], sig["chat_corr"] = chat_reliability(sig)
    write_json(cache, {k: (v.round(3).tolist() if isinstance(v, np.ndarray) else v) for k, v in sig.items() if k not in ("chat",)}
               | ({"chat": sig["chat"].round(3).tolist()} if sig.get("chat") is not None else {}))
    fam = family_units(sig)
    print(f"[Signals] Done in {time.time() - t0:.0f}s: {len(beats)} reaction beat(s), {len(cues)} transcript cue(s), "
          f"laughter {int((laugh > 0.35).sum())}s, arousal peaks {int((arousal > 0.6).sum()) if arousal is not None else 0}s, "
          f"families {sorted(k for k in fam)}; chat "
          f"{'trusted' if sig['chat_reliable'] else ('ignored (' + sig.get('chat_why', 'n/a') + ')' if chat_sig is not None else 'none')}.")
    return sig


# ------------------------------------------------------- evidence families ---
FIRE = 0.6                                  # a family "fires" when its unit value reaches this


def _pct_unit(a):
    """0-1 from how far a value stands out of THIS stream's own noise: robust z = (x - median) / scale, scale = max(1.48*MAD, 0.5*std).
    Starts at 2 sigma, saturates at 6, so it fires (>= 0.6) only on a genuine outlier (about 4.4 sigma). A quiet stream and a loud
    stream are judged by their own baseline, and ordinary wobble never fires (a plain percentile rule would fire on the top 1%
    of ANY stream, which would invent 'convergence' out of noise)."""
    a = np.asarray(a, float)
    if len(a) < 20 or a.std() < 1e-9:
        return np.zeros_like(a)
    med = np.median(a)
    scale = max(1.4826 * np.median(np.abs(a - med)), 0.5 * a.std(), 1e-9)
    return np.clip(((a - med) / scale - 2.0) / 4.0, 0, 1)


def _mark_beats(n, beats, width=2):
    m = np.zeros(n)
    for b in beats or []:
        s = int(b["time"])
        m[max(0, s - 1):min(n, s + width + 1)] = 1.0
    return m



def hush_release(sig, min_hush=3, max_hush=30, release_window=10, drop_db=9.0):
    """Per-second 0-1 'went quiet and still, then let it out' detector: Jack hides, someone walks past, he stops talking and stares wide-eyed at the
    camera, then laughs / bursts out / explains the insane play.  The joke IS the silence, so a speech-based ranking cannot see it.

      hush    = voice more than `drop_db` below his own talking level (rolling median over 4 minutes) AND the facecam is still, for min_hush..max_hush s
      release = within `release_window` s AFTER the hush: laughter, a vocal-arousal burst, a loud spike, or a jump in facecam movement
    Returns an array that is >= 0.6 (so the family 'fires') only across a hush that was actually released, strongest when the release is."""
    loud = sig.get("loud")
    if loud is None or len(loud) < 30:
        return np.zeros(int(sig.get("duration", 0) or 0))
    loud = np.asarray(loud, float)
    n = len(loud)

    def pad(a):
        out = np.zeros(n)
        if a is not None:
            k = min(n, len(a))
            out[:k] = np.asarray(a, float)[:k]
        return out
    speech, laugh, arousal, face = pad(sig.get("speech")), pad(sig.get("laughter")), pad(sig.get("arousal")), sig.get("face")
    # his own talking level: median loudness over the seconds where words were spoken, in a +-120 s window
    talk = np.where(speech > 0, loud, np.nan)
    base = np.full(n, np.nanmedian(talk) if np.isfinite(talk).any() else float(np.median(loud)))
    for i in range(0, n, 10):
        w = talk[max(0, i - 120):i + 120]
        if np.isfinite(w).sum() >= 8:
            base[i:i + 10] = np.nanmedian(w)
    clean = bool(sig.get("mic_clean", True))
    quiet = (loud < base - drop_db) if clean else (speech == 0)       # a mixed track hides his voice dropping under the game audio
    if face is not None:
        f = pad(face)
        still = f <= np.percentile(f, 40)
        hi = f >= np.percentile(f, 95)
        jump = hi & (np.roll(hi, -1) | np.roll(hi, 1))             # a real jump lasts 2+ seconds; one noisy second is not a reaction
    else:
        still, jump = np.ones(n, bool), np.zeros(n, bool)
    hush = quiet & still
    out = np.zeros(n)
    i = 0
    while i < n:
        if not hush[i]:
            i += 1
            continue
        j = i
        while j < n and (hush[j] or (j + 1 < n and hush[j + 1])):    # bridge one-second gaps
            j += 1
        if min_hush <= j - i <= max_hush:
            a, b = j, min(n, j + release_window)
            rel = 0.0
            if b > a:
                rel = max(float(np.max(np.clip(laugh[a:b] / 0.5, 0, 1))), float(np.max(np.clip(arousal[a:b] / 0.6, 0, 1))),
                          float(np.max(np.clip((loud[a:b] - base[a:b] - 3.0) / 6.0, 0, 1))), 0.7 if jump[a:b].any() else 0.0)
            if rel >= 0.5:
                lo = max(i, j - 8)                                      # the last 8 s of the hush through the release: the whole beat
                out[lo:b] = np.maximum(out[lo:b], 0.6 + 0.4 * rel)
        i = j + 1
    return out


def family_units(sig, use_chat=None):
    """{family: per-second 0-1 array}. voice / text / face / screen always; audience only if chat is trustworthy."""
    n = int(len(sig["loud"])) if sig.get("loud") is not None else int(sig.get("duration", 0))
    def pad(a):
        out = np.zeros(n)
        if a is not None:
            k = min(n, len(a))
            out[:k] = np.asarray(a)[:k]
        return out
    fam = {}
    voice_parts = []
    if sig.get("laughter") is not None:
        # laughter is a rhythm detector: on a MIXED track game music/effects can imitate it, so it counts less there
        scale = 1.0 if sig.get("mic_clean", True) else settings.LAUGHTER_MIXED_TRACK_SCALE
        voice_parts.append(np.clip(pad(sig["laughter"]) * scale / 0.5, 0, 1))
    if sig.get("arousal") is not None:
        voice_parts.append(np.clip(pad(sig["arousal"]) / 0.6, 0, 1))
    voice_parts.append(_mark_beats(n, sig.get("beats")))
    fam["voice"] = np.max(voice_parts, axis=0)
    if sig.get("text") is not None:
        fam["text"] = np.clip(pad(sig["text"]), 0, 1)
    if sig.get("face") is not None:
        fam["face"] = _pct_unit(pad(sig["face"]))
    try:
        hr = hush_release(sig)                                   # [style] the quiet-stare-then-laugh moment: computed from existing arrays, so old caches work
        if hr.any():
            fam["hush"] = pad(hr)
    except Exception:  # noqa: BLE001 — an optional family must never break detection
        pass
    sc = [x for x in (sig.get("screen"), sig.get("game_audio")) if x is not None]
    if sc:
        fam["screen"] = np.max([_pct_unit(pad(x)) for x in sc], axis=0)
    use_chat = sig.get("chat_reliable", False) if use_chat is None else use_chat
    if use_chat and sig.get("chat") is not None:
        fam["audience"] = _pct_unit(pad(sig["chat"]))
    return fam


def chat_reliability(sig, min_corr=None):
    """Is chat actually reacting to what happens? Correlate the chat signal with the CHAT-FREE evidence (voice/text/face/screen,
    smoothed 10 s). Off-topic chat, an empty chat, or one that only spams on its own schedule has ~no correlation and is dropped
    for this stream: it can neither create a candidate nor raise a score."""
    min_corr = settings.CHAT_MIN_CORRELATION if min_corr is None else min_corr
    ch = sig.get("chat")
    sig["chat_why"] = ""
    if ch is None or len(ch) < 120:
        sig["chat_why"] = "no chat data"
        return False, 0.0
    if float(np.sum(np.asarray(ch) > 0)) < settings.CHAT_MIN_ACTIVE_SECONDS:
        sig["chat_why"] = "chat nearly silent"
        return False, 0.0
    base = family_units(sig, use_chat=False)
    n = len(ch)
    ref = np.max([np.pad(v[:n], (0, max(0, n - len(v)))) for v in base.values()], axis=0)
    k = 10
    kern = np.ones(k) / k
    a = np.convolve(ref, kern, mode="same")
    b = np.convolve(np.asarray(ch, float)[:n], kern, mode="same")
    if a.std() < 1e-9 or b.std() < 1e-9:
        sig["chat_why"] = "flat signal"
        return False, 0.0
    c = float(np.corrcoef(a, b)[0, 1])
    ok = c >= min_corr
    if not ok:
        sig["chat_why"] = f"chat does not track the stream (corr {c:.2f} < {min_corr})"
    return ok, round(c, 3)


def family_weights(names):
    """Default weights, replaced by LEARNED ones (calibrate_weights.py) once there are enough labelled examples."""
    w = dict(settings.FAMILY_WEIGHTS)
    learned = read_json(settings.LEARNED_WEIGHTS_FILE, None)
    if learned and learned.get("n", 0) >= settings.LEARNED_WEIGHTS_MIN_SAMPLES and learned.get("weights"):
        w.update({k: float(v) for k, v in learned["weights"].items() if k in w})
    w = {k: v for k, v in w.items() if k in names}
    tot = sum(w.values()) or 1.0
    return {k: v / tot for k, v in w.items()}


def _fired_matrix(fam, n, spread=3):
    """Per family: 1 where it fires within +-spread seconds (so a laugh and a face reaction a second apart still count together)."""
    out = {}
    for k, v in fam.items():
        f = (np.pad(v[:n], (0, max(0, n - len(v)))) >= FIRE).astype(float)
        out[k] = np.maximum.reduce([np.roll(f, d) for d in range(-spread, spread + 1)])
    return out


def window_evidence(sig, start, end):
    """What independent evidence supports [start, end]? Used for candidate gating, the LLM prompt, the review page and learning.
    Returns {families: {name: peak}, fired: [...], convergence: n, cues: [...], peak_time, emotional_peak}."""
    if not sig or sig.get("loud") is None:
        return {"families": {}, "fired": [], "convergence": 0, "cues": [], "emotional_peak": 0.0, "peak_time": None}
    n = len(sig["loud"])
    a, b = int(max(0, start)), int(min(n, max(start + 1, end)))
    fam = family_units(sig)
    peaks = {k: float(v[a:b].max()) if len(v[a:b]) else 0.0 for k, v in fam.items()}
    fired = sorted(k for k, p in peaks.items() if p >= FIRE)
    fm = _fired_matrix(fam, n)
    conv_series = np.sum([m[a:b] for m in fm.values()], axis=0) if fm and b > a else np.zeros(1)
    conv = int(conv_series.max()) if len(conv_series) else 0
    peak_t = float(a + int(np.argmax(np.sum([v[a:b] for v in fam.values()], axis=0)))) if fam and b > a else None
    cues = [c for c in sig.get("cues", []) if start - 1 <= c["t"] <= end]
    audience_ok = bool(sig.get("chat_reliable"))
    arousal_peak = float(np.max(sig["arousal"][a:b])) if sig.get("arousal") is not None and len(sig["arousal"][a:b]) else 0.0
    text_peak = peaks.get("text", 0.0)
    em = max(arousal_peak, 0.8 * text_peak, 0.5 if conv >= 2 else 0.0, 0.75 if conv >= 3 else 0.0, peaks.get("voice", 0.0) * 0.9)
    return {"families": {k: round(v, 2) for k, v in peaks.items()}, "fired": fired, "convergence": conv,
            "cues": cues[:6], "peak_time": peak_t, "emotional_peak": round(float(min(1.0, em)), 3), "audience_used": audience_ok,
            "arousal_peak": round(arousal_peak, 3)}


def prerank_windows_v2(sig, win=None, step=None, top_n=None, min_gap=None):
    """Chat-free pre-ranker: weighted family units + a CONVERGENCE bonus (several independent channels firing together is far
    stronger evidence than any one loud channel). Returns [(start, end, score)] best first."""
    win = win or settings.PRERANK_WINDOW_SECONDS
    step = step or settings.PRERANK_STEP_SECONDS
    top_n = top_n or settings.PRERANK_TOP_N
    min_gap = min_gap or settings.PRERANK_MIN_GAP_SECONDS
    fam = family_units(sig)
    if not fam:
        return []
    n = int(sig["duration"])
    w = family_weights(set(fam))
    per = np.zeros(n)
    for k, v in fam.items():
        a = np.zeros(n)
        a[:min(n, len(v))] = v[:n]
        per += w[k] * a
    fm = _fired_matrix(fam, n)
    conv = np.sum(list(fm.values()), axis=0)
    per = per + settings.CONVERGENCE_BONUS * np.maximum(conv - 1, 0)
    wins = [(t, t + win, float(per[t:t + win].max())) for t in range(0, max(0, n - win), step)]
    wins.sort(key=lambda x: -x[2])
    picked = []
    for cand in wins:
        if cand[2] <= settings.PRERANK_MIN_SCORE:
            break
        if all(abs(cand[0] - p[0]) >= min_gap for p in picked):
            picked.append(cand)
        if len(picked) >= top_n:
            break
    return picked


def corroborated_anchors(sig, anchors):
    """Chat emote bursts are mandatory candidates ONLY if a chat-free channel fired within 8 s of them (otherwise chat is just
    spamming). Returns the anchors that survive."""
    if not anchors or not sig or not sig.get("chat_reliable"):
        return []
    fam = family_units(sig, use_chat=False)
    fm = _fired_matrix(fam, int(sig["duration"]), spread=8)
    any_f = np.sum(list(fm.values()), axis=0) if fm else np.zeros(1)
    return [t for t in anchors if 0 <= int(t) < len(any_f) and any_f[int(t)] >= 1]


# ------------------------------------------------------------------ pre-rank ---
def prerank_windows(duration, laughter, loud, speech, chat, face, win=None, step=None, top_n=None, min_gap=None, weights=None):
    """Every input is a per-second array (None = missing; its weight is dropped and the rest renormalised).
    Returns [(start, end, peak_score)] best first. PEAK, not mean: one big beat is enough for a Short."""
    win = win or settings.PRERANK_WINDOW_SECONDS
    step = step or settings.PRERANK_STEP_SECONDS
    top_n = top_n or settings.PRERANK_TOP_N
    min_gap = min_gap or settings.PRERANK_MIN_GAP_SECONDS
    weights = weights or settings.PRERANK_WEIGHTS
    n = int(duration)
    srcs = {"laughter": laughter, "chat": chat, "face": face, "loud": loud, "speech": speech}
    use = {k: v for k, v in srcs.items() if v is not None and len(v) > 0 and np.asarray(v).std() > 1e-9}
    if not use:
        return []
    tot = sum(weights[k] for k in use)
    s = np.zeros(n)
    for k, v in use.items():
        a = np.zeros(n)
        v = np.asarray(v, float)[:n]
        a[:len(v)] = v
        s += (weights[k] / tot) * _z(a)
    wins = [(t, t + win, float(s[t:t + win].max())) for t in range(0, max(0, n - win), step)]
    wins.sort(key=lambda x: -x[2])
    picked = []
    for cand in wins:
        if all(abs(cand[0] - p[0]) >= min_gap for p in picked):
            picked.append(cand)
        if len(picked) >= top_n:
            break
    return picked


def window_stats(sig, start, end):
    """Evidence for one clip window. peak_energy_delta is now the COMPOSITE emotional peak (loudness over baseline, vocal arousal,
    laughter, transcript cues, convergence of independent channels) so deadpan-but-clearly-funny moments are not called "flat"."""
    out = {"peak_energy_delta": 0.0, "has_collective_laughter": False, "audio_spike": 0.0, "chat_peak": 0.0, "overlap": None,
           "arousal_peak": 0.0, "convergence": 0, "fired": [], "cues": [], "evidence": {}}
    if not sig:
        return out
    a, b = int(max(0, start)), int(max(1, end))
    loud = sig.get("loud")
    loud_delta = 0.0
    if loud is not None and len(loud[a:b]) > 3:
        seg = loud[a:b]
        base = float(np.median(loud[max(0, a - 60):a])) if a > 10 else float(np.median(seg))
        peak_over = float(seg.max() - base)
        loud_delta = float(np.clip(peak_over / 20.0, 0, 1))
        out["audio_spike"] = float(np.clip(peak_over / 15.0, 0, 1))
    lg = sig.get("laughter")
    if lg is not None and len(lg[a:b]):
        out["has_collective_laughter"] = bool(lg[a:b].max() >= 0.35)
        out["laughter_peak"] = float(lg[a:b].max())
    ch = sig.get("chat")
    if ch is not None and len(ch[a:b]) and sig.get("chat_reliable"):
        out["chat_peak"] = float(ch[a:b].max())
    ov = sig.get("overlap")
    if ov is not None and len(ov[a:b]):
        out["overlap"] = float(ov[a:b].mean())
    out["beats"] = [b_ for b_ in sig.get("beats", []) if start <= b_["time"] <= end]
    ev = window_evidence(sig, start, end)
    out.update(arousal_peak=ev["arousal_peak"], convergence=ev["convergence"], fired=ev["fired"], cues=ev["cues"], evidence=ev)
    out["peak_energy_delta"] = float(max(loud_delta, ev["emotional_peak"]))
    return out
