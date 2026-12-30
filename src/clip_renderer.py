"""
Step 6: the edit - SINGLE PASS.

    edit_planner decides the pieces (teaser? trim to hook? dead air out? seam types?)
    -> face is TRACKED across the clip (face_tracker): a fixed-size crop window that moves like a camera operator
    -> audio is built from those pieces (30 ms dips or equal-power crossfades at the seams, denoise, voice chain on a clean
       mic track, game ducking, compressor, two-pass loudnorm to -14 LUFS, limiter), written to a WAV
    -> video is cut from the same pieces, face-tracked + gameplay stacked, captions/banner/watermark drawn ONCE
    -> one x264/AAC encode with BT.709 tags and a 2 s keyframe interval. No stream-copy joins, nothing drawn twice.

v4 (quality overhaul): see UPGRADE_NOTES.md section "Quality overhaul". Every advanced filter has a fallback: if the tracked-crop
commands, crossfades or the mic/game chain fail in ffmpeg, the render retries with the simpler, proven path instead of failing.
"""
import os
import sys
import re
import json
import subprocess
import shutil

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings
import framing
import visual_analyzer
import face_tracker
import multi_face
import expression
from common import (load_transcript, flat_words, video_dims, write_json, ff_escape_path, run, choose_output_fps,
                    audio_stream_count, decode_audio)
from edit_planner import plan_edit, remap_words, src_to_timeline
from subtitle_builder import build_ass
import metadata_builder
import quality_check
import metrics_log


# ------------------------------------------------------------------ sources ---
def make_source(vod_path, **kw):
    """Normalised source description. kind: 'obs' | 'youtube'. mic_track/game_track are 0-based audio stream indexes."""
    return {"video": vod_path, "face_video": kw.get("face_video"), "mic_track": kw.get("mic_track"),
            "game_track": kw.get("game_track"), "kind": kw.get("kind", "youtube"), "video_id": kw.get("video_id")}


def _piece_inputs(path, plan, audio=False):
    args = []
    for p in plan["timeline"]:
        d = p["dur"] + (p.get("tail_extra", 0.0) if audio else 0.0)
        args += ["-ss", f"{p['src_start']:.3f}", "-t", f"{d:.3f}", "-i", path]
    return args


# ------------------------------------------------------------------- audio ---
def _norm_piece(label_in, p, i, n, timeline, seam, fades=True):
    f = [f"aresample={settings.AUDIO_SAMPLE_RATE_OUT}", "aformat=sample_fmts=fltp:channel_layouts=stereo", "asetpts=PTS-STARTPTS"]
    if fades:
        if p["seam_in"] == "fade":
            f.append(f"afade=t=in:st=0:d={seam}")
        if i < n - 1 and timeline[i + 1]["seam_in"] == "fade":
            f.append(f"afade=t=out:st={max(0.0, p['dur'] - seam):.3f}:d={seam}")
    return f"{label_in}{','.join(f)}"


def _join_chain(prefix, in_labels, timeline, use_crossfade):
    """Sequentially joins pieces with concat (fade seams) or acrossfade (speech seams). Returns (filters, out_label)."""
    parts, cur = [], in_labels[0]
    d = settings.SEAM_CROSSFADE_SECONDS
    for i in range(1, len(in_labels)):
        out = f"[{prefix}j{i}]"
        if use_crossfade and timeline[i]["seam_in"] == "crossfade":
            parts.append(f"{cur}{in_labels[i]}acrossfade=d={d}:c1=qsin:c2=qsin{out}")
        else:
            parts.append(f"{cur}{in_labels[i]}concat=n=2:v=0:a=1{out}")
        cur = out
    return parts, cur


def _voice_chain(clean_mic):
    """Pre-loudnorm chain. clean_mic=True only when the mic is its own track (section 15)."""
    c = []
    if settings.AUDIO_DENOISE:
        if clean_mic and settings.AUDIO_DENOISE_RNNOISE_MODEL and os.path.exists(settings.AUDIO_DENOISE_RNNOISE_MODEL):
            c.append(f"arnndn=m='{ff_escape_path(settings.AUDIO_DENOISE_RNNOISE_MODEL)}'")      # mic-only: safe from game warble
        else:
            c.append(f"afftdn=nf={settings.AUDIO_DENOISE_NF}")                                   # denoise BEFORE compressing
    c.append(f"highpass=f={settings.AUDIO_HIGHPASS_MIC_HZ if clean_mic else settings.AUDIO_HIGHPASS_MIXED_HZ}")
    if clean_mic and settings.AUDIO_VOICE_CHAIN:
        c += ["equalizer=f=350:t=q:w=1.4:g=-2", "equalizer=f=3500:t=q:w=1.0:g=2.5", "deesser=i=0.35"]
    if settings.AUDIO_COMPRESS:
        c.append("acompressor=threshold=-21dB:ratio=3:attack=6:release=140:makeup=2")
    return ",".join(c)


def _audio_graph(plan, source, use_crossfade=True, use_tracks=True):
    n = len(plan["timeline"])
    tl = plan["timeline"]
    seam = settings.SEAM_FADE_SECONDS
    mic, game = (source.get("mic_track"), source.get("game_track")) if use_tracks else (None, None)
    parts = []

    def pieces(idx, tag):
        labels = []
        for i, p in enumerate(tl):
            sel = f"[{i}:a:{idx}]" if idx is not None else f"[{i}:a]"
            has_x = use_crossfade and (p.get("tail_extra", 0) > 0 or p["seam_in"] == "crossfade")
            parts.append(_norm_piece(sel, p, i, n, tl, seam, fades=True) + f"[{tag}{i}]")
            labels.append(f"[{tag}{i}]")
        return labels

    if mic is not None:
        # mic = its own track: voice chain on it, game track ducked underneath (if present)
        ml = pieces(mic, "m")
        jp, mcat = _join_chain("m", ml, tl, use_crossfade)
        parts += jp
        parts.append(f"{mcat}{_voice_chain(True)}[micp]")
        if game is not None and settings.AUDIO_DUCK_GAME:
            gl = pieces(game, "g")
            jg, gcat = _join_chain("g", gl, tl, use_crossfade)
            parts += jg
            parts.append(f"[micp]asplit=2[mic_a][mic_b]")
            parts.append(f"{gcat}volume=0.8[gq]")
            parts.append(f"[gq][mic_b]sidechaincompress=threshold={settings.AUDIO_DUCK_THRESHOLD}:ratio={settings.AUDIO_DUCK_RATIO}:attack=15:release=300[gd]")
            parts.append("[mic_a][gd]amix=inputs=2:duration=longest:normalize=0[pre]")
        else:
            parts.append("[micp]anull[pre]")
    else:
        ml = pieces(None, "a")
        jp, cat = _join_chain("a", ml, tl, use_crossfade)
        parts += jp
        parts.append(f"{cat}{_voice_chain(False)}[pre]")
    return ";".join(parts)


def _parse_loudnorm_json(stderr):
    blocks = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.DOTALL)
    return json.loads(blocks[-1]) if blocks else None


def _render_audio_once(vod_path, plan, source, out_wav, use_crossfade, use_tracks):
    inputs = _piece_inputs(vod_path, plan, audio=True)
    graph = _audio_graph(plan, source, use_crossfade, use_tracks)
    dur = plan["duration"]
    tail = (f"afade=t=in:st=0:d={settings.FADE_IN_SECONDS},"
            f"afade=t=out:st={max(0.0, dur - settings.FADE_OUT_SECONDS):.3f}:d={settings.FADE_OUT_SECONDS},"
            f"apad=whole_dur={dur:.3f},atrim=0:{dur:.3f}")
    limiter = f",alimiter=limit={10 ** (settings.LOUDNESS_TRUE_PEAK / 20):.3f}:level=disabled" if settings.AUDIO_LIMITER else ""
    measured = None
    if settings.LOUDNESS_NORMALIZE:
        ln = f"loudnorm=I={settings.LOUDNESS_TARGET_LUFS}:TP={settings.LOUDNESS_TRUE_PEAK}:LRA={settings.LOUDNESS_LRA}"
        p1 = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y"] + inputs +
                            ["-filter_complex", f"{graph};[pre]{ln}:print_format=json[o]", "-map", "[o]", "-f", "null", "-"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p1.returncode != 0:
            raise subprocess.CalledProcessError(p1.returncode, "ffmpeg(loudnorm pass 1)", stderr=p1.stderr)
        measured = _parse_loudnorm_json(p1.stderr)
        if measured and measured.get("input_i") not in ("-inf", "inf"):
            ln2 = (f"{ln}:measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
                   f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
                   f"offset={measured['target_offset']}:linear=true")
        else:
            print("[Renderer] WARNING: loudness pre-measure failed, using single-pass loudnorm.")
            ln2 = ln
        final_chain = f"{ln2},aresample={settings.AUDIO_SAMPLE_RATE_OUT}{limiter},{tail}"
    else:
        final_chain = f"aresample={settings.AUDIO_SAMPLE_RATE_OUT}{limiter},{tail}"
    cmd = (["ffmpeg", "-hide_banner", "-nostats", "-y"] + inputs +
           ["-filter_complex", f"{graph};[pre]{final_chain}[o]", "-map", "[o]",
            "-ar", str(settings.AUDIO_SAMPLE_RATE_OUT), "-c:a", "pcm_s16le", out_wav])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise subprocess.CalledProcessError(r.returncode, "ffmpeg(audio)", stderr=r.stderr)
    return measured


def _render_audio(vod_path, plan, source, out_wav):
    """Tries the full chain, then degrades: no crossfades -> mixed-track chain. Never leaves a clip without audio."""
    has_x = any(p["seam_in"] == "crossfade" for p in plan["timeline"])
    has_tracks = source.get("mic_track") is not None
    attempts = []
    if settings.SEAM_MODE != "fade" and has_x:
        attempts.append((True, True, "equal-power crossfades"))
    attempts.append((False, True, "30 ms seam dips"))
    if has_tracks:
        attempts.append((False, False, "mixed-track chain"))
    err = None
    for use_x, use_tr, label in attempts:
        try:
            if label != attempts[0][2]:
                print(f"[Renderer] Audio fallback -> {label}")
            return _render_audio_once(vod_path, plan, source, out_wav, use_x, use_tr)
        except subprocess.CalledProcessError as e:
            err = (e.stderr or "").strip().splitlines()[-6:]
            print(f"[Renderer] Audio graph '{label}' failed: {' | '.join(err)[:300]}")
    raise RuntimeError("audio render failed in every mode")


# ------------------------------------------------------------------- video ---
def _word_loudness(audio_wav, tl_words):
    """Peak dB of each timeline word in the finished audio (for delivery-based caption emphasis, 16.4)."""
    try:
        sr = 16000
        y = decode_audio(audio_wav, sr=sr)
        out = []
        for w in tl_words:
            seg = y[int(w["start"] * sr):int(max(w["end"], w["start"] + 0.05) * sr) + 1]
            out.append(float(20 * __import__("numpy").log10(max(1e-7, float(abs(seg).max()) if len(seg) else 1e-7))))
        return out
    except Exception:
        return None


def _render_video(source, plan, ass_path, audio_wav, out_path, face_info, game_info, push_in, fps, use_tracking=True):
    vod_path = source["video"]
    face_video = source.get("face_video")
    src_w, src_h = video_dims(vod_path)
    n = len(plan["timeline"])
    inputs = _piece_inputs(vod_path, plan)
    parts = []
    for i in range(n):
        parts.append(f"[{i}:v]fps={fps},setpts=PTS-STARTPTS[v{i}]")
    if n > 1:
        parts.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[src]")
        src_label = "[src]"
    else:
        src_label = "[v0]"
    face_label, face_dims = None, None
    n_inputs = n
    if face_video:
        inputs += _piece_inputs(face_video, plan)
        for i in range(n):
            parts.append(f"[{n + i}:v]fps={fps},setpts=PTS-STARTPTS[f{i}]")
        if n > 1:
            parts.append("".join(f"[f{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[fsrc]")
            face_label = "[fsrc]"
        else:
            face_label = "[f0]"
        face_dims = video_dims(face_video)
        n_inputs = 2 * n
    stack, info = framing.build_stack_filter(
        src_label, src_w, src_h, face_info["bbox"], face_label=face_label, face_dims=face_dims,
        face_region=face_info["region"] if face_video else None,
        face_cmd_file=face_info.get("cmd_file") if use_tracking else None, face_start_corner=face_info.get("start_corner"),
        game_cmd_file=game_info.get("cmd_file") if use_tracking else None, game_start_corner=game_info.get("start_corner"),
        push_in=push_in if use_tracking else None, game_profile=game_info.get("profile"),
        face_target_fraction=face_info.get("target_fraction"))
    parts.append(stack)
    cur = "[stacked]"

    if settings.ADD_PROGRESS_BAR:
        parts.append(f"color=c=white:s={settings.OUTPUT_WIDTH}x10:d={plan['duration']:.3f}[bar]")
        parts.append(f"{cur}[bar]overlay=x='-w+w*t/{plan['duration']:.3f}':y=0[with_bar]")
        cur = "[with_bar]"

    ass_ff = ff_escape_path(ass_path)
    fonts_ff = ff_escape_path(settings.FONTS_DIR)
    parts.append(f"{cur}subtitles='{ass_ff}':fontsdir='{fonts_ff}',format=yuv420p[final]")

    gop = int(round(fps * settings.KEYFRAME_SECONDS))
    color = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"] if settings.VIDEO_COLOR_TAGS else []
    cmd = (["ffmpeg", "-hide_banner", "-nostats", "-y"] + inputs + ["-i", audio_wav,
           "-filter_complex", ";".join(parts),
           "-map", "[final]", "-map", f"{n_inputs}:a",
           "-c:v", "libx264", "-preset", settings.VIDEO_PRESET, "-crf", str(settings.VIDEO_CRF),
           "-profile:v", "high", "-pix_fmt", "yuv420p", "-r", str(fps), "-g", str(gop), "-keyint_min", str(fps)] + color +
           ["-c:a", "aac", "-b:a", settings.AUDIO_BITRATE, "-ar", str(settings.AUDIO_SAMPLE_RATE_OUT),
            "-t", f"{plan['duration']:.3f}", "-movflags", "+faststart", out_path])
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        tail = "\n".join(res.stderr.strip().splitlines()[-12:])
        raise RuntimeError(f"ffmpeg video render failed:\n{tail}")
    return info


# ----------------------------------------------------------- tracking setup ---
def _timeline_pieces(plan):
    return [(p["src_start"], p["src_end"], p["tl_start"]) for p in plan["timeline"]]


def _plan_face(source, plan, base_name):
    """Face window plan. Returns dict(bbox, region, cmd_file, start_corner, target_fraction, track_info, reject_reason)."""
    vod = source["video"]
    face_src, region = visual_analyzer.face_region_for(vod, source.get("face_video"))
    res = {"bbox": None, "region": region, "cmd_file": None, "start_corner": None, "target_fraction": None,
           "track": {}, "reject_reason": None, "face_src": face_src}
    if not face_tracker.HAVE_CV2:
        return res
    pieces = _timeline_pieces(plan)
    if not settings.FACE_TRACKING_ENABLED:
        f = visual_analyzer.face_presence(vod, plan["start"], plan["end"], n_samples=8, face_video=source.get("face_video"))
        res["bbox"] = f.get("bbox") if f.get("available") else None
        res["track"] = {"presence": f.get("presence")}
        return res
    samples = face_tracker.sample_faces(face_src, region, pieces)
    tr = face_tracker.clean_track(samples)
    res["track"] = {"presence": round(tr["presence"], 2), "longest_lost_seconds": round(tr["longest_lost_seconds"], 2)}
    if tr["reject"]:
        res["reject_reason"] = (f"face lost for {tr['longest_lost_seconds']:.1f}s (limit {settings.FACE_TRACK_REJECT_LOST_SECONDS}s)"
                                if tr["presence"] > 0 else "no face found in the facecam during the clip")
        return res
    boxes = [b for b in tr["boxes"] if b]
    med = tuple(float(v) for v in __import__("numpy").median(__import__("numpy").array(boxes), axis=0))
    res["bbox"] = med
    group, ginfo = multi_face.group_bbox(samples)
    res["track"].update(ginfo)
    if group:                                             # several people in the facecam: frame them all, static window
        res["bbox"], res["target_fraction"] = group, 0.62
        return res
    w, h = (face_tracker.video_dims(face_src))
    fcrop, _ = framing.face_crop(w, h, med, region=region if source.get("face_video") else None)
    corners = face_tracker.windows_from_track(tr, fcrop[2], fcrop[3], region)
    if corners:
        times = [s[0] for s in samples]
        kf = face_tracker.keyframes(times, corners, plan["duration"])
        cmd = os.path.join(settings.WORK_DIR, f"{base_name}_facecmd.txt")
        face_tracker.write_sendcmd(cmd, kf, "crop@fc")
        res["cmd_file"], res["start_corner"] = cmd, (kf[0][1], kf[0][2])
        res["track"]["keyframes"] = len(kf)
    return res


def _plan_game_follow(source, plan, base_name):
    """[14.7] Shift the 9:16 gameplay crop toward the motion centroid (same smoothing, same clamp)."""
    res = {"cmd_file": None, "start_corner": None, "profile": None}
    if not settings.GAME_FOLLOW_ENABLED:
        return res
    vod = source["video"]
    try:
        w, h = video_dims(vod)
        scene = visual_analyzer.scene_match(vod, plan["start"], plan["end"]) if settings.SCENE_CHECK_ENABLED else {}
        res["profile"] = scene.get("profile")
        gp = framing.game_plan(w, h, res["profile"])
        if gp["mode"] != "fill":
            return res
        ax, ay, aw, ah = gp["area"]
        cx0, cy0, cw, ch = gp["crop"]
        slack_x, slack_y = aw - cw, ah - ch
        if slack_x < 0.04 * cw and slack_y < 0.04 * ch:
            return res
        centers, times = [], []
        for ss, se, tls in _timeline_pieces(plan):
            for t_off, fx, fy in visual_analyzer.motion_centroid_track(vod, ss, se, crop=(ax, ay, aw, ah)):
                times.append(tls + t_off)
                centers.append(None if fx is None else (ax + fx * aw, ay + fy * ah))
        if len([c for c in centers if c]) < 3:
            return res
        cam = face_tracker.smooth_track(centers, cw, ch, settings.GAME_FOLLOW_DEADBAND, settings.GAME_FOLLOW_ALPHA)
        if not cam:
            return res
        corners = [(min(max(cx - cw / 2, ax), ax + aw - cw), min(max(cy - ch / 2, ay), ay + ah - ch)) for cx, cy in cam]
        kf = face_tracker.keyframes(times, corners, plan["duration"])
        cmd = os.path.join(settings.WORK_DIR, f"{base_name}_gamecmd.txt")
        face_tracker.write_sendcmd(cmd, kf, "crop@gp")
        res["cmd_file"], res["start_corner"] = cmd, (kf[0][1], kf[0][2])
    except Exception as e:
        print(f"[Renderer] gameplay follow skipped ({e}).")
    return res


def _plan_push_in(source, plan, clip, face_plan):
    """[14.5] ONE earned push-in: only on the hook beat, only if the expression is strong. Returns (t0, dur, scale) or None."""
    if not settings.FACE_PUSH_IN_ENABLED or face_plan.get("reject_reason") or not face_tracker.HAVE_CV2:
        return None
    hs = clip.get("hook_moment_start")
    if hs is None:
        return None
    t0 = src_to_timeline(plan, float(hs))
    if t0 is None or t0 > plan["duration"] - settings.FACE_PUSH_IN_SECONDS - 0.5:
        return None
    ex = expression.expression_score(face_plan["face_src"], face_plan["region"], float(hs), float(hs) + settings.FACE_PUSH_IN_SECONDS)
    if ex.get("available") and ex["score"] >= settings.FACE_PUSH_IN_MIN_EXPRESSION:
        return (max(0.0, t0 - 0.1), settings.FACE_PUSH_IN_SECONDS, settings.FACE_PUSH_IN_SCALE)
    return None


# ------------------------------------------------------------------ driver ---
def render_clip(vod_path, transcript_path, clip, index, output_dir=None, previews=False, source=None):
    framing.at_time(clip.get("start"))                 # [adaptive] the camera position in use when this clip happened
    source = source or make_source(vod_path)
    vod_path = source["video"]
    transcript = load_transcript(transcript_path)
    words = flat_words(transcript)
    video_id = source.get("video_id") or os.path.splitext(os.path.basename(vod_path))[0].replace("_clean", "")

    target_dir = output_dir or settings.PROCESSED_DIR
    os.makedirs(target_dir, exist_ok=True)
    os.makedirs(settings.WORK_DIR, exist_ok=True)
    base_name = f"{video_id}_clip{index}"
    fps = choose_output_fps(vod_path)

    plan = plan_edit(vod_path, clip, words, fps=fps, mic_track=source.get("mic_track"))
    if not plan["ok"]:
        print(f"[Renderer] Clip {index} dropped by the edit plan: {plan['reason']}")
        return {"path": None, "rejected": True, "reject_reason": plan["reason"], "title": clip.get("hook_text", "")}

    meta = metadata_builder.finalize(clip, words, plan, video_id)
    print(f"[Renderer] Clip {index}: {plan['mode']} | {plan['duration']:.1f}s final @ {fps}fps "
          f"({plan['removed_silence']:.1f}s dead air removed) | banner: {meta['banner'] or '(none)'} | title via {meta['title_path']}")

    face_plan = _plan_face(source, plan, base_name)
    if face_plan["reject_reason"]:
        print(f"[Renderer] Clip {index} rejected: {face_plan['reject_reason']}")
        r = {"path": None, "rejected": True, "reject_reason": face_plan["reject_reason"], "title": meta["title"],
             "source_video_id": video_id, "source_start": plan["start"], "source_end": plan["end"]}
        metrics_log.log_rejection(video_id, plan["start"], plan["end"], "render", face_plan["reject_reason"], clip)
        return r
    game_plan_ = _plan_game_follow(source, plan, base_name)
    push_in = _plan_push_in(source, plan, clip, face_plan)

    audio_wav = os.path.join(settings.WORK_DIR, f"{base_name}_audio.wav")
    _render_audio(vod_path, plan, source, audio_wav)

    tl_words = remap_words(plan, words)
    loud = _word_loudness(audio_wav, tl_words) if settings.SUBTITLE_STYLE.get("emphasis") else None
    ass_path = build_ass(tl_words, plan["duration"], hook_text=meta["banner"], context_caption=meta["context_caption"],
                         key=base_name, word_loudness=loud)

    out_path = os.path.join(target_dir, f"{base_name}.mp4")
    try:
        layout = _render_video(source, plan, ass_path, audio_wav, out_path, face_plan, game_plan_, push_in, fps, use_tracking=True)
    except RuntimeError as e:
        print(f"[Renderer] Tracked render failed ({str(e).splitlines()[1] if len(str(e).splitlines()) > 1 else e}); "
              f"retrying with a static crop.")
        layout = _render_video(source, plan, ass_path, audio_wav, out_path, face_plan, game_plan_, None, fps, use_tracking=False)
        face_plan["track"]["tracking_fallback"] = True

    upscale = (layout.get("face") or {}).get("upscale")
    qc = quality_check.run_qc(out_path, plan, facecam_upscale=upscale) if settings.QC_ENABLED else {"passed": True, "checks": {}, "flags": []}

    cover_ms, expr_score = None, None
    if settings.TIKTOK_COVER_FROM_EXPRESSION and face_tracker.HAVE_CV2:
        try:
            t_best, expr_score = expression.best_expression_time(face_plan["face_src"], face_plan["region"], plan["start"], plan["end"])
            tl_t = src_to_timeline(plan, t_best) if t_best is not None else None
            cover_ms = int(tl_t * 1000) if tl_t is not None else None
        except Exception:
            pass

    review = list(clip.get("review_reasons") or []) + list(qc.get("flags") or [])
    if meta.get("title_path") == "fallback":
        review.append("generic fallback title - write a real one")
    if clip.get("needs_review") or review:
        clip["needs_review"] = True
    result = {"path": out_path, "title": meta["title"], "description": meta["description"],
              "tiktok_caption": meta["tiktok_caption"], "tags": meta["tags"], "title_path": meta["title_path"],
              "banner": meta["banner"], "lane": clip.get("lane"), "clip_type": clip.get("clip_type"),
              "hook_type": clip.get("hook_type"), "reason": clip.get("reason", ""),
              "scores": clip.get("scores", {}), "overall": clip.get("_overall"), "fusion": clip.get("_fusion"),
              "expression": clip.get("_expression") if clip.get("_expression") is not None else expr_score,
              "duration": plan["duration"], "edit_mode": plan["mode"], "source_video_id": video_id,
              "source_start": plan["start"], "source_end": plan["end"], "source_kind": source.get("kind"), "fps": fps,
              "facecam_upscale": upscale, "face_track": face_plan["track"], "push_in": bool(push_in),
              "cover_ms": cover_ms, "needs_review": bool(clip.get("needs_review")), "review_reasons": review,
              "qc": qc, "layout": layout, "face_presence": face_plan["track"].get("presence"), "rejected": False,
              "link_vod": (clip.get("_link_vod") or {}).get("url", ""),
              "evidence": clip.get("_evidence") or {}, "corroborated": clip.get("_corroborated"),
              "cold_summary": clip.get("_cold_summary", "")}

    if settings.QC_ENABLED and not qc["passed"]:
        os.makedirs(settings.REJECTED_DIR, exist_ok=True)
        moved = os.path.join(settings.REJECTED_DIR, os.path.basename(out_path))
        shutil.move(out_path, moved)
        result.update(path=moved, rejected=True,
                      reject_reason="final QC failed: " + "; ".join(k for k, v in qc["checks"].items() if not v["ok"]))
        print(f"[Renderer] Clip {index} FAILED final QC -> {moved}")
    else:
        print(f"[Renderer] Done -> {out_path}" + ("  (flagged for review)" if result["needs_review"] else ""))

    write_json(os.path.splitext(result["path"])[0] + ".json",
               {**{k: v for k, v in result.items() if k != "layout"}, "layout": {k: str(v) for k, v in layout.items()},
                "transcript": " ".join(w["word"] for w in words if plan["start"] <= w["start"] <= plan["end"])})
    metrics_log.log_clip(result, stage="rendered")
    if previews and result["path"]:
        quality_check.extract_previews(result["path"], os.path.join(target_dir, "previews"))
    return result


def render_all(vod_path, transcript_path, clips_path, output_dir=None, previews=False, source=None):
    with open(clips_path, "r", encoding="utf-8") as f:
        clips = json.load(f)
    results = []
    for i, clip in enumerate(clips, start=1):
        try:
            results.append(render_clip(vod_path, transcript_path, clip, i, output_dir=output_dir, previews=previews, source=source))
        except Exception as e:
            print(f"[Renderer] Clip {i} failed to render ({e}); continuing with the others.")
    return results


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python clip_renderer.py <vod_path> <transcript.json> <clips.json>")
        sys.exit(1)
    render_all(sys.argv[1], sys.argv[2], sys.argv[3])
