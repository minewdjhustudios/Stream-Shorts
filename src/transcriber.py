"""
Step 2: transcription with real word-level timestamps, GPU-accelerated.
"""
import os
import sys
import json
import time
import gc

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
from glossary import correct_words
import stream_intel

_model = None
_model_key = None


def _add_nvidia_dll_dirs():
    if settings.WHISPER_DEVICE != "cuda" or os.name != "nt":
        return
    import importlib.util
    for pkg, subdir in [("nvidia.cublas", "bin"), ("nvidia.cudnn", "bin"), ("nvidia.cuda_runtime", "bin")]:
        try:
            spec = importlib.util.find_spec(pkg)
            if spec and spec.submodule_search_locations:
                pkg_dir = list(spec.submodule_search_locations)[0]
                dll_dir = os.path.join(pkg_dir, subdir)
                if os.path.isdir(dll_dir):
                    os.add_dll_directory(dll_dir)
                    print(f"[Transcriber] Registered DLL directory: {dll_dir}")
        except Exception as e:
            print(f"[Transcriber] Could not locate {pkg}: {e}")


_add_nvidia_dll_dirs()


def _get_model(model_size, device, compute_type):
    global _model, _model_key
    key = (model_size, device, compute_type)
    if _model is None or _model_key != key:
        from faster_whisper import WhisperModel
        print(f"[Transcriber] Loading Whisper model '{model_size}' ({device}/{compute_type})...")
        _model = WhisperModel(model_size, device=device, compute_type=compute_type)
        _model_key = key
    return _model


def free_model():
    """FIX #21: faster-whisper's model was never released after use, so it
    sat resident in VRAM competing with Ollama for the rest of the pipeline
    run. Call this once transcription is done for the run."""
    global _model, _model_key
    if _model is not None:
        print("[Transcriber] Releasing Whisper model from memory...")
        del _model
        _model = None
        _model_key = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass  # faster-whisper's ctranslate2 backend doesn't require torch to be installed


def _do_transcribe(model, video_path, initial_prompt=None, beam_size=None):
    """v3: the glossary goes in as initial_prompt (brief s0) so Whisper leans
    towards Minewdjhu / MinewdSMP / Horsinho / Gartic Phone etc, and
    condition_on_previous_text is off so one hallucination cannot snowball."""
    base = dict(
        word_timestamps=settings.WHISPER_WORD_TIMESTAMPS,
        vad_filter=settings.WHISPER_VAD_FILTER,
        vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
        language=settings.WHISPER_LANGUAGE,
        beam_size=beam_size or settings.WHISPER_BEAM_SIZE,
        initial_prompt=initial_prompt or settings.WHISPER_INITIAL_PROMPT,
        condition_on_previous_text=settings.WHISPER_CONDITION_ON_PREVIOUS,
    )
    try:
        return model.transcribe(video_path, hallucination_silence_threshold=2.0, **base)
    except TypeError:
        # older faster-whisper without hallucination_silence_threshold
        return model.transcribe(video_path, **base)


def _word_dict(w):
    d = {"word": w.word.strip(), "start": w.start, "end": w.end}
    if settings.WHISPER_KEEP_WORD_PROBABILITY and getattr(w, "probability", None) is not None:
        d["prob"] = round(float(w.probability), 3)          # [overhaul 16.2] kept: low-confidence words are a caption risk
    return d


def transcribe(video_path: str, model_size: str = None, video_id: str = None, audio_track: int = None) -> str:
    """audio_track = 0-based audio stream to transcribe (the mic-only track, overhaul 16.6 - captions then contain only what
    Jack said). The track is extracted to a wav first; timestamps are identical to the video's."""
    size = model_size or settings.WHISPER_MODEL_SIZE
    src_path = video_path
    if audio_track is not None:
        from common import extract_audio_track
        os.makedirs(settings.WORK_DIR, exist_ok=True)
        src_path = os.path.join(settings.WORK_DIR, os.path.splitext(os.path.basename(video_path))[0] + f"_track{audio_track}.wav")
        if not os.path.exists(src_path):
            print(f"[Transcriber] Extracting audio track {audio_track + 1} (mic only) for transcription...")
            extract_audio_track(video_path, audio_track, src_path)
    with stream_intel.gpu_lock("shorts-whisper"):
        return _transcribe_locked(video_path, src_path, size, video_id)


def _transcribe_locked(video_path, src_path, size, video_id):
    device, compute_type = settings.WHISPER_DEVICE, settings.WHISPER_COMPUTE_TYPE

    try:
        model = _get_model(size, device, compute_type)
        print(f"[Transcriber] Transcribing {os.path.basename(src_path)}...")
        segments_gen, info = _do_transcribe(model, src_path)
    except Exception as e:
        if device == "cuda":
            print(f"[Transcriber] GPU transcription failed ({e}). Falling back to CPU (int8).")
            global _model, _model_key
            _model, _model_key = None, None
            model = _get_model(size, "cpu", "int8")
            segments_gen, info = _do_transcribe(model, src_path)
            device = "cpu"
        else:
            raise

    out_name = os.path.splitext(os.path.basename(video_path))[0] + f"_{size.replace('.', '_')}_transcript.json"
    out_path = os.path.join(settings.WORK_DIR, out_name)
    os.makedirs(settings.WORK_DIR, exist_ok=True)

    # FIX #9: the old code did `segments = list(segments)` BEFORE the loop
    # that saved progress every 20 segments - which forces faster-whisper to
    # fully decode the entire file before the loop below ever runs, meaning
    # the checkpoint save never actually executed mid-transcription. This is
    # the exact reason a 90-minute stream's transcription was fully lost on
    # a crash in this project's history despite "checkpointing" existing in
    # name. Iterate the generator DIRECTLY so each segment is written to
    # disk as it's produced, not after everything is already done.
    transcript = []
    t0 = time.time()
    checkpoint_every = settings.WHISPER_CHECKPOINT_EVERY_N_SEGMENTS
    for i, seg in enumerate(segments_gen):
        words = []
        if seg.words:
            for w in seg.words:
                words.append(_word_dict(w))
        words = correct_words(words)       # force the channel's spellings (brief s0)
        text = " ".join(w["word"] for w in words) if words else seg.text.strip()
        transcript.append({"start": seg.start, "end": seg.end, "text": text, "words": words})

        if i > 0 and i % checkpoint_every == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(transcript, f, indent=2)
            print(f"[Transcriber] ...checkpoint at segment {i} ({time.time()-t0:.0f}s elapsed)")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, indent=2)

    print(f"[Transcriber] Done in {time.time()-t0:.1f}s. {len(transcript)} segments -> {out_path}")

    if video_id:
        stream_intel.publish_transcript(video_id, size.replace(".", "_"), out_path)     # [overhaul 17] one transcript per stream

    if settings.FREE_WHISPER_MODEL_AFTER_TRANSCRIPTION:
        free_model()

    return out_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python transcriber.py <video_path>")
        sys.exit(1)
    transcribe(sys.argv[1])
