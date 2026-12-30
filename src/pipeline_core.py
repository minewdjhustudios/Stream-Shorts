"""
The ONE content pipeline, used by both orchestrator.py (production) and
test_pipeline_full.py (dry run). Because both call this, the test harness
outputs exactly what production would produce - no drift between them.

    layout check -> transcribe (mic track if present) -> audio analysis -> signals (laughter, loudness, facecam, chat)
    -> signal pre-rank -> LLM shortlist (sentence ids, micro-story, fusion, stage-2 judging)
    -> footage validation (motion, scene, expression, face) -> large-v3 re-transcription of the chosen clips
    -> single-pass tracked render -> final QC
"""
import os
import sys
import json

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import visual_analyzer
import stream_intel
import signals as sigmod
import chat_analyzer
from transcriber import transcribe
from audio_analyzer import analyze_audio, FLAGS_SUFFIX
from clip_selector import select_clips
from clip_validator import select_final
from retranscribe import retranscribe_final
from clip_renderer import render_all, make_source
from common import load_transcript, flat_words, media_duration, read_json


LAST_LAYOUT = None      # the most recent layout check (read by the test harness)


class LayoutMismatch(Exception):
    """The VOD does not use the current facecam layout (brief s8: never clip it)."""


def _cached(path):
    return path if os.path.exists(path) else None


def produce_clips(vod_path, output_dir, use_cache=False, previews=False, source=None, video_id=None, refresh=False, known_moments=None):
    """Returns a list of result dicts (see clip_renderer.render_clip). Rejected
    clips are included with rejected=True so callers can report them; callers
    that upload must filter on `not r['rejected']`.
    `source` (source_resolver.build_obs_source or clip_renderer.make_source) carries the mic/webcam extras; without it the
    single file is used exactly as before."""
    source = source or make_source(vod_path)
    vod_path = source["video"]
    video_id = video_id or source.get("video_id") or os.path.splitext(os.path.basename(vod_path))[0].replace("_clean", "")
    base = os.path.splitext(os.path.basename(vod_path))[0]
    mic = source.get("mic_track")

    global LAST_LAYOUT
    layout = visual_analyzer.check_layout(vod_path)
    LAST_LAYOUT = layout                                   # the test harness reports it
    print(f"[Layout] {layout['reason']}")
    if layout.get("low_res"):
        print(f"[Layout] WARNING: this video is only {layout['frame'][0]}x{layout['frame'][1]}. Face detection and the webcam crop are unreliable at this size "
              f"and the facecam panel will look soft. Use a 1080p copy (the YouTube download check shows what is available).")
    if not layout["ok"]:
        raise LayoutMismatch(layout["reason"])

    # ---- transcript (shared per stream, mic-only when the mic has its own track) ----------------------------------
    size_tag = settings.WHISPER_MODEL_SIZE.replace(".", "_")
    transcript_path = None
    local = os.path.join(settings.WORK_DIR, f"{base}_{size_tag}_transcript.json")
    if (use_cache or not refresh) and os.path.exists(local):
        transcript_path = local
        print(f"[Pipeline] Reusing cached transcript: {transcript_path}")
    elif not refresh:
        shared = stream_intel.find_shared_transcript(video_id)
        if shared:
            transcript_path = shared
            print(f"[Pipeline] Reusing the shared transcript for this stream: {shared}")
    if not transcript_path:
        transcript_path = transcribe(vod_path, video_id=video_id, audio_track=mic)

    flags_path = _cached(os.path.join(settings.WORK_DIR, base + FLAGS_SUFFIX)) if use_cache else None
    if flags_path:
        print(f"[Pipeline] Reusing cached audio flags: {flags_path}")
    else:
        flags_path = analyze_audio(vod_path, track=mic)

    # ---- signals + chat + pre-rank --------------------------------------------------------------------------------
    words = flat_words(load_transcript(transcript_path))
    duration = media_duration(vod_path)
    sig, anchors, prerank = None, [], []
    try:
        import framing
        from common import video_dims
        chat_sig, raw_anchors = None, []
        if settings.CHAT_REPLAY_ENABLED and not str(video_id).startswith("obs_"):
            chat_sig, raw_anchors = chat_analyzer.load_for_video(video_id, duration)
        fvid, fregion = visual_analyzer.face_region_for(vod_path, source.get("face_video"))
        others = [source["discord_track"]] if source.get("discord_track") is not None else None
        vw, vh = video_dims(vod_path)
        screen_area = framing.game_plan(vw, vh)["area"]
        sig = sigmod.compute_signals(vod_path, words, mic_track=mic, other_tracks=others, face_region=fregion, face_video=fvid,
                                     chat_sig=chat_sig, cache_key=base, use_cache=use_cache,
                                     game_track=source.get("game_track"), screen_area=screen_area)
        # chat is only trusted if it tracks the chat-free evidence; its bursts only count if something else agrees
        anchors = sigmod.corroborated_anchors(sig, raw_anchors) if settings.CHAT_ANCHORS_NEED_CORROBORATION else raw_anchors
        if chat_sig is not None:
            print(f"[Pipeline] Chat: {'TRUSTED' if sig.get('chat_reliable') else 'IGNORED'} for this stream "
                  f"(correlation {sig.get('chat_corr')}, {sig.get('chat_why') or 'ok'}); {len(anchors)}/{len(raw_anchors)} burst(s) corroborated.")
        if settings.PRERANK_ENABLED:
            prerank = sigmod.prerank_windows_v2(sig)
            print(f"[Pipeline] Evidence pre-rank: {len(prerank)} mandatory window(s) from chat-free channels.")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[Pipeline] Signals unavailable ({e}); selection continues on transcript + audio flags only.")
        sig = None

    # Selection is never cached: it is the step being tuned.
    with stream_intel.gpu_lock("shorts-ollama"):
        shortlist_path = select_clips(transcript_path, flags_path, signals=sig, chat_anchors=anchors, video_id=video_id,
                                      prerank=prerank, media_path=vod_path)
    final_path = select_final(vod_path, transcript_path, shortlist_path, face_video=source.get("face_video"), signals=sig,
                              mic_track=mic, video_id=video_id)
    if sig is not None:
        try:
            import timeline_report
            tl = timeline_report.write_timeline(sig, os.path.join(settings.LOG_DIR, f"timeline_{base}.html"), prerank=prerank,
                                                shortlist=read_json(shortlist_path, []), final=read_json(final_path, []),
                                                known=[timeline_report.parse_ts(k) for k in (known_moments or [])], title=base)
            print(f"[Pipeline] Evidence timeline: {tl}")
            from common import write_json
            write_json(os.path.join(settings.WORK_DIR, base + "_prerank.json"), [list(w) for w in prerank])
        except Exception as e:
            print(f"[Pipeline] timeline report skipped ({e})")

    with open(final_path, "r", encoding="utf-8") as f:
        has_clips = bool(json.load(f))
    render_transcript = transcript_path
    if has_clips:
        render_transcript, _ = retranscribe_final(vod_path, transcript_path, final_path, audio_track=mic)
    return render_all(vod_path, render_transcript, final_path, output_dir=output_dir, previews=previews, source=source)
