"""
Re-transcribe ONLY the chosen clips with the big model  [overhaul 16.1, 16.2].

Stream-wide transcription uses medium.en for speed. Captions are the most visible text published, so after selection the
1-3 chosen clips (well under 3 minutes of audio in total) are re-run through Whisper large-v3 (beam 8) with the glossary
plus the PREVIOUS 30 s of the stream as initial_prompt. The result replaces the clip's words (same absolute timestamps).

Low-confidence words (probability < LOW_CONFIDENCE_WORD_PROB) are counted afterwards; a clip that still has more than
LOW_CONFIDENCE_MAX_WORDS of them is flagged needs_review rather than burning a wrong word into the picture.
"""
import os
import sys
import json

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import stream_intel
from common import words_in, write_json, extract_audio_track
from glossary import correct_words


def low_confidence_words(words, start, end):
    thr = settings.LOW_CONFIDENCE_WORD_PROB
    return [w for w in words_in(words, start, end) if w.get("prob") is not None and w["prob"] < thr]


def _context_prompt(words, start):
    prev = " ".join(w["word"] for w in words_in(words, max(0.0, start - settings.RETRANSCRIBE_CONTEXT_SECONDS), start))
    return (settings.WHISPER_INITIAL_PROMPT + " " + prev).strip()[-900:]


def retranscribe_clip(media_path, words, clip, audio_track=None):
    """Returns (new_words_for_whole_transcript, info). `words` is the full-stream flat word list; only the clip's
    range is replaced. Never raises: on any failure the original words are kept and info["ok"] is False."""
    s, e = float(clip["start"]), float(clip["end"])
    before = len(low_confidence_words(words, s, e))
    info = {"ok": False, "low_conf_before": before, "low_conf_after": before}
    if not settings.RETRANSCRIBE_CLIPS:
        info["reason"] = "disabled"
        return words, info
    try:
        import transcriber
        pad = 1.0
        a, b = max(0.0, s - pad), e + pad
        wav = os.path.join(settings.WORK_DIR, f"retx_{int(s)}_{int(e)}.wav")
        os.makedirs(settings.WORK_DIR, exist_ok=True)
        import subprocess
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", media_path]
        if audio_track is not None:
            cmd += ["-map", f"0:a:{int(audio_track)}"]
        cmd += ["-vn", "-ac", "1", "-ar", str(settings.AUDIO_SAMPLE_RATE), "-c:a", "pcm_s16le", wav]
        subprocess.run(cmd, check=True, capture_output=True)
        with stream_intel.gpu_lock("shorts-whisper-large"):
            model = transcriber._get_model(settings.RETRANSCRIBE_MODEL_SIZE, settings.WHISPER_DEVICE, settings.WHISPER_COMPUTE_TYPE)
            segs, _ = transcriber._do_transcribe(model, wav, initial_prompt=_context_prompt(words, s),
                                                 beam_size=settings.RETRANSCRIBE_BEAM_SIZE)
            new_words = []
            for seg in segs:
                for w in (seg.words or []):
                    d = transcriber._word_dict(w)
                    d["start"] += a
                    d["end"] += a
                    new_words.append(d)
            transcriber.free_model()
        new_words = correct_words(new_words)
        new_words = [w for w in new_words if w["end"] > s - 0.2 and w["start"] < e + 0.2]
        if len(new_words) < max(5, 0.5 * len(words_in(words, s, e))):
            info["reason"] = "re-transcription returned too little text; kept the original"
            return words, info
        kept = [w for w in words if w["end"] <= s - 0.2 or w["start"] >= e + 0.2]
        merged = sorted(kept + new_words, key=lambda w: w["start"])
        info.update(ok=True, low_conf_after=len(low_confidence_words(merged, s, e)), model=settings.RETRANSCRIBE_MODEL_SIZE,
                    words_before=len(words_in(words, s, e)), words_after=len(new_words))
        try:
            os.remove(wav)
        except OSError:
            pass
        return merged, info
    except Exception as ex:
        info["reason"] = f"re-transcription failed ({ex}); kept the original words"
        print(f"[Retranscribe] {info['reason']}")
        return words, info


def retranscribe_final(media_path, transcript_path, clips_path, audio_track=None):
    """Re-transcribes every chosen clip, writes a '<stem>_final_transcript.json' (segments rebuilt from words) and flags
    clips with too many low-confidence words. Returns (new_transcript_path, clips_with_flags)."""
    with open(clips_path, "r", encoding="utf-8") as f:
        clips = json.load(f)
    from common import load_transcript, flat_words
    transcript = load_transcript(transcript_path)
    words = flat_words(transcript)
    for c in clips:
        words, info = retranscribe_clip(media_path, words, c, audio_track=audio_track)
        c["_retranscribe"] = info
        low = low_confidence_words(words, c["start"], c["end"])
        c["_low_confidence_words"] = [{"word": w["word"], "prob": w.get("prob"), "t": round(w["start"], 2)} for w in low[:10]]
        if len(low) > settings.LOW_CONFIDENCE_MAX_WORDS:
            c["needs_review"] = True
            c.setdefault("review_reasons", []).append(f"{len(low)} low-confidence caption words (< {settings.LOW_CONFIDENCE_WORD_PROB})")
        print(f"[Retranscribe] clip {c['start']:.0f}s-{c['end']:.0f}s: {info.get('reason') or 'ok'} "
              f"(low-confidence words {info['low_conf_before']} -> {len(low)})")
    segs, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= 14 or w["word"].rstrip().endswith((".", "?", "!")):
            segs.append({"start": cur[0]["start"], "end": cur[-1]["end"], "text": " ".join(x["word"] for x in cur), "words": cur})
            cur = []
    if cur:
        segs.append({"start": cur[0]["start"], "end": cur[-1]["end"], "text": " ".join(x["word"] for x in cur), "words": cur})
    out = transcript_path.replace("_transcript.json", "_final_transcript.json")
    write_json(out, segs)
    write_json(clips_path, clips)
    return out, clips
