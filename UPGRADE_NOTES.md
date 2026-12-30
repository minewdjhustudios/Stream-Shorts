# V5 - CHAT-FREE DETECTION + LEARNING LOOP (added after the quality overhaul)

**Problem:** chat can be off-topic or empty, so finding funny moments must never depend on it. **Result:** detection now stands on
several independent chat-free evidence *families* that must agree; chat is optional, is checked for trustworthiness per stream, and
can never create or promote a candidate on its own.

## The evidence families (all computed from the stream itself)
| family | built from | file |
|---|---|---|
| **voice** | laughter detector + **vocal arousal** (pitch level, pitch range, loudness over *his* baseline, speech-rate surge) + reaction beats | `signals.py`, `vocal_arousal.py` |
| **text** | transcript cues: laughter written out ("ha ha"), reaction phrases ("oh my god", "what the"), repetition ("no no no"), burst after a lull, question stacks, swear bursts, **running-gag callbacks** | `text_signals.py` |
| **face** | facecam movement (one cheap ffmpeg pass) | `signals.py` |
| **screen** | on-screen change bursts (death screens, explosions, cuts) + game-audio-track spikes | `screen_events.py` |
| **audience** | chat, ONLY if it tracks the stream | `chat_analyzer.py`, `signals.chat_reliability` |

* A family "fires" only on a genuine outlier for *that stream* (robust sigma of its own baseline), so quiet and loud streams are both fair and noise never invents a moment.
* **Convergence** (several families firing within +-3 s) is the strongest signal: it adds a bonus in the pre-ranker and appears in the LLM prompt as `CONVERGE: voice+text+screen`.
* **Chat trust check:** chat is correlated against the chat-free evidence. Off-topic, spamming-on-its-own-schedule or near-empty chat (`CHAT_MIN_CORRELATION`, `CHAT_MIN_ACTIVE_SECONDS`) is ignored for that stream. Even trusted chat bursts only become mandatory candidates if another family agrees within 8 s.
* **Deadpan is protected:** a candidate with no voice/text/face/screen corroboration is still allowed, but the judge must be unanimous (3/3) and score >= 8.0 overall. The old "flat energy curve" rejection now uses a composite emotional peak (arousal, text cues, convergence), so quiet-but-clearly-funny lines are no longer called flat.

## Other improvements
* **Story carry-over:** each chunk's one-line summary is passed to the next chunks, so setups and lore are understood.
* **Laughter tail:** if laughter continues after the last word and nobody speaks, the clip keeps up to 1.5 s of it.
* **Picture context for the judge:** if you set a vision model in `LLM_ROLES["vision"]`, 3 frames are described to the judge. Optional.
* **Near-miss report:** every selection prints the 5 closest rejections with the reason, so you can see whether the bar is right.
* **Variety:** at most 2 clips of one `clip_type` per stream.
* **Laughter on mixed tracks is down-weighted** (music can mimic the rhythm) unless the mic has its own track.

## Test-run tools (so you can SEE and measure accuracy)
* `logs\timeline_<stream>.html` is written on every run: all evidence channels across the stream, pre-rank windows (green), shortlisted (blue), final clips (white), YOUR known moments (red).
* `python src\test_pipeline_full.py --known 12:34,45:10` marks moments you remember being funny.
* `python src\probe_moments.py <stream_id> 12:34 45:10` says for each: which channels fired, whether a pre-rank window covered it, whether a candidate existed, and the exact rejection reason if it was dropped. This is the "why did it miss this?" tool.

## It learns from you (no chat involved)
Every Approve/Reject in `review_server.py` is stored as a label with the evidence behind that clip (`config\review_feedback.json`).
`python src\calibrate_weights.py` fits how much to trust each channel from those clicks, your labelled moments and your 7-day analytics,
and saves `config\learned_weights.json` only if there are >= 30 labels and it beats guessing in cross-validation. Until then the defaults
(`FAMILY_WEIGHTS`) apply. After a few weeks of reviewing, the pre-ranker is tuned to YOUR taste rather than my guesses.

## Limits (honest)
* Tested on synthetic media and scripted LLM answers (45 tests). The thresholds (`FIRE`, family weights, 4.4-sigma firing point) are principled starting values, not tuned on your streams: run 2-3 real streams with `--known`, read the timeline, then adjust or let `calibrate_weights.py` do it.
* Vocal arousal and the laughter detector are signal-processing heuristics, not trained models. A pretrained audio-event model (e.g. YAMNet) would be a stronger laughter detector; it needs a model download and an extra dependency, so it is not included.
* Deadpan moments with no vocal change rely on the transcript cues and the LLM. If the model is weak, those are the ones most likely to be missed: use `probe_moments.py` to check.

---

# QUALITY OVERHAUL (v4) - what was implemented from the Overhaul Guide

Everything the guide says to fix or build is in the code. Section numbers refer to *Stream_Shorts_Automator_Quality_Overhaul_Guide.md*.
Run `python -m pytest tests -q` (32 tests) and `python src\test_pipeline_full.py` after installing.

## One-time setup (do these once, in order)
1. `python -m pip install -r requirements.txt` (and `-r requirements-dev.txt` for the tests).
2. `python src\download_models.py` - fetches the YuNet face detector and the MediaPipe face landmarker into `models\`. Optional: `pip install -r requirements-optional.txt` for MediaPipe (read the note in that file about OpenCV clashes).
3. **OBS (the biggest single quality gain, section 12):** Settings > Output > Advanced > Recording: tracks 1 (mic) + 2 (game) [+3 Discord]. Install the *Source Record* plugin to save the webcam alone next to the recording. Then set `OBS_RECORDING_DIR` in `config\settings.py`. Until you do, the pipeline keeps using the YouTube copy exactly as before.
4. `python src\uploader.py --reauth` once, to grant the YouTube read + analytics scopes (needed for the analytics loop). Upload works without it.
5. `python src\facecam_calibrator.py --auto <vod>` now also saves a "gameplay" scene template. Add `--scene chat <vod> --at T`, `--scene brb ...`, `--scene camera ...` for the scenes that must never be clipped.
6. Run `freeze_lock.bat` after your first clean working install (writes `requirements.lock`, 18.6).
7. Decide Yana vs Jana (and Horsinho/Horsino): the first entry of each group in `GLOSSARY_VARIANT_GROUPS` is the canonical caption spelling; matching treats both as one entity (17).
8. To share one transcript cache / glossary / moment index / GPU lock with the VOD project, set the same `STREAM_INTEL_DIR` environment variable for both (17).

## Section-by-section map
| Guide | What changed | Where |
|---|---|---|
| 1 / 12.2 / 12.3 / 12.4 | OBS recording as preferred source (mic track, game track, isolated webcam, lossless remux, recording-triggered run) ; YouTube path remuxes losslessly first and verifies with ffprobe before falling back to re-encode | `source_resolver.py`, `stream_watcher.py`, `orchestrator.py --recording` |
| 2 / 13 stage-2 | Stage 1 reads sentences, stage 2 judges the shortlist | `clip_selector.py` |
| 3.1 | hook>=8, payoff>=8, **context>=7**; real expression check on first 3 s; flat-face reject | `settings.py`, `clip_validator.py`, `expression.py` |
| 3.2 | exact sentence edges, start refined to real audio onset within ~50 ms | `clip_selector.edges_from_sentences`, `edit_planner.refine_onset` |
| 3.3 | filler 40% -> **15%**; um/uh/like counted separately; clips may not OPEN on filler | `clip_validator.py`, `settings.py` |
| 3.4 | mini-narrative / forbidden monologue list in the prompt | `clip_selector.PROMPT_TEMPLATE` |
| 3.5 / 3.7 / 13.10 | laughter detector (heuristic), loud-then-stunned-silence **reaction beat**, cross-talk index from separate tracks | `signals.py` |
| 3.6 | micro-story: setup/escalation/payoff required, 15-45 s | `clip_selector._gate`, `micro_story_length_ok` |
| 3.8 / 13.7 | cold-viewer test ("one sentence or UNCLEAR") | `clip_selector._cold_viewer` |
| 3.9 | fusion 0.35 LLM / 0.25 audio / 0.25 visual / 0.15 motion (missing parts renormalised) | `clip_selector.fusion_score`, `clip_validator.py` |
| 3.10 | chat replay heatmap; emote bursts are mandatory anchors | `chat_analyzer.py` |
| 3.11 | `ShortFormContentValidator` (exact class), run on the LLM output AND again on measured evidence | `clip_selector.py`, `clip_validator.py` |
| 4.1 / 14.1 / 14.2 / 14.3 / 14.4 | YuNet -> MediaPipe -> Haar detector; ~4 fps tracking; outlier drop; hold <1 s; reject if lost >2 s; dead-band + easing; sendcmd-driven crop | `face_tracker.py`, `framing.py`, `clip_renderer.py` |
| 4.2 | one headroom value (15% of crop height above the scalp) | `FACE_HEADROOM_FRACTION` |
| 4.3 / 14.5 | the push-in: ONE 1.00->1.06 over 1.2 s, on the hook beat, only if the expression is strong | `clip_renderer._plan_push_in` |
| 4.4 | `unsharp=5:5:0.8:3:3:0.4` | `FACECAM_UNSHARP` |
| 4.5 | group framing: a persistent 2nd face widens the crop (speaker tags NOT built: no source for who-is-speaking) | `multi_face.py` |
| 5.x / 15 | denoise before compressor, 350 Hz dip, 3.5 kHz presence, de-esser on a clean mic track only; 80 Hz (mic) / 70 Hz (mixed) highpass; sidechain ducking of game audio; final limiter | `clip_renderer._voice_chain` |
| 15.3 | equal-power `acrossfade` (60 ms) on speech seams, 30 ms dip elsewhere; length-neutral so A/V stays in sync | `edit_planner._classify_seams`, `clip_renderer._join_chain` |
| 6 / 16.3 | side margin 110 -> **140** px; every overlay clamped to 450-850 px from the bottom | `subtitle_builder._clamp_margin` |
| 12.5 | upscale cap 3.0 -> 2.5 and a QC check that fails soft clips | `quality_check.py` |
| 12.6 | output fps follows the source (30/60); frame grid, `-g`, `-keyint_min`, BT.709 tags | `common.choose_output_fps`, `clip_renderer.py` |
| 13.1 / 13.2 | signal pre-rank (peak-based) -> top 24 windows are mandatory for the LLM | `signals.prerank_windows`, `clip_selector.py` |
| 13.3 | sentence ids instead of timestamps; invalid ids reject the clip (18.5) | `clip_selector.py` |
| 13.4 / 13.6 / 13.8 | comparative ranking; 3x self-consistency at T=0.4 (>=2/3 must pass); role-routed LLM client (plug a bigger judge model into `LLM_ROLES["judge"]`) | `clip_selector.py`, `llm_client.py` |
| 13.5 | few-shot calibration block from `config\fewshot_examples.json` (empty until you have winners/flops) | `clip_selector._fewshot_block` |
| 13.9 | MediaPipe blendshape expression score (weights .40/.25/.20/.15) with a movement fallback labelled `method="motion"` | `expression.py` |
| 13.11 / 17 | de-dupe against posted Shorts and the long-form pick; shared moment index | `stream_intel.py`, `metrics_log.posted_ranges` |
| 14.6 / 14.8 | scene templates (gameplay vs chat/BRB/camera) and per-game crop profiles | `visual_analyzer.scene_match`, `facecam_calibrator.py --scene/--profile` |
| 14.7 | gameplay crop follows the motion centroid (same smoothing/clamp) | `clip_renderer._plan_game_follow` |
| 15 | review gate: queue items are unapproved until you approve them in a local page; black/frozen-frame QC; face-in-output QC; optional vision spot-check (review flag, never deletes) | `review_server.py`, `quality_check.py`, `tiktok_poster.py` |
| 16.1 / 16.2 | after selection, only the chosen clips are re-run through **large-v3 (beam 8)** with glossary + previous 30 s; low-confidence words flag the clip for review | `retranscribe.py`, `transcriber.py` |
| 16.4 | emphasis by delivery (stretched/loud word, max one per sentence), 2-4 word groups | `subtitle_builder.py` |
| 16.5 | ONE profanity rule: masked (`f***`) in captions, banner, title, description, TikTok caption (`PROFANITY_POLICY`) | `content_filter.mask_profanity` |
| 16.6 | transcription and dead-air detection read the mic-only track when available | `transcriber.py`, `audio_analyzer.py` |
| 16.7 | one LLM title regeneration before any generic fallback; `title_path` logged; fallback flags review | `metadata_builder.py` |
| 16.8 | TikTok cover frame = best-expression frame | `tiktok_poster.py`, `expression.py` |
| 17 (analytics) | video ids kept; 3/7-day pull; one-variable-at-a-time hypotheses report with a 25-sample minimum; never edits settings | `analytics.py`, `uploader.py` |
| 17 (labelled set) | `eval_selector.py` - top-3 hit / bad-pass / recall against ~40 labelled moments | `eval_selector.py` |
| 18.1 | age regex fixed ("I'm 12 blocks" no longer rejected); every rejection + reason in `logs\rejections.csv` | `content_filter.py`, `metrics_log.py` |
| 18.2 | schema-enforced JSON + one stricter retry + truncated-answer salvage | `llm_client.py`, `clip_selector.py` |
| 18.3 | resumable chunked YouTube upload with exponential backoff | `uploader._resumable_upload` |
| 18.4 | TikTok **inbox/draft** mode by default; refresh-token support | `tiktok_poster.py`, `TIKTOK_POST_MODE` |
| 18.6 / 18.7 / 18.8 | `freeze_lock.bat`; `tests\` (32 tests); no hard-coded drive; `--force` / `--recording` bypass the run guard | see files |

## Decisions the guide asked you to make (section 10) - the value now in the code
context_independence minimum **7** | headroom **15%** | highpass **80 Hz mic / 70 Hz mixed** | seam **30 ms dip, 60 ms crossfade on speech seams** | captions **2-4 words, target 3** | side margin **140 px** | facecam panel height unchanged (0.44) | upscale limit **2.5x** | filler limit **15%**. Change any of them in `config\settings.py`; each has one definition.

## Deliberately NOT built (the guide's own audit marks these "Skip")
Real-ESRGAN upscaling, a YOLO HUD detector, 6-DoF head pose, a Kalman filter. Section 14's dead-band smoothing is the audit's recommended replacement. Also not built: the triple-stack layout (calibration solves it), Discord speaker-indicator tags (nothing supplies who is speaking), a dynamic-EQ air shelf.

## Honest limits - read this
* **Verified here with synthetic media:** all 32 tests, the full tracked render (crop moves, BT.709, 2 s GOP, QC pass), mic/game ducking, crossfade length-neutrality, remux validation, the whole selection pipeline with a scripted LLM.
* **Not verifiable here, needs your real streams:** how your Ollama model answers the new sentence-id/story prompt; the laughter detector (a transparent heuristic, not a trained model); the `PRERANK_WEIGHTS` and fusion weights (guesses until `eval_selector.py` has 40 labels); MediaPipe/YuNet (not installed in my sandbox - the Haar fallback and every degrade path were exercised); TikTok's endpoints (check their current docs); the OBS recording-to-YouTube-VOD matching.
* Stricter gates (context 7, filler 15%, micro-story, 2-of-3 judge, cold viewer, fusion >= 5.5) will reject more. That is intended; zero Shorts on a weak stream is the correct output. If everything is rejected for weeks, read `logs\rejections.csv` before loosening anything.
* `FACE_TRACK_COMMAND_STEP` is 0.10 s (guide suggested 0.25 s): with linear interpolation it moves visibly smoother.
* The review gate means TikTok posts nothing until you approve (`python src\review_server.py`). Set `REVIEW_GATE_ENABLED = False` to restore the old behaviour.

---

# StreamAutomation v3 - upgrade notes

## Install the upgrade (5 minutes)
1. Back up your current `E:\StreamAutomation`, then copy this package over it. Your `config\youtube_*.json`,
   `tiktok_credentials.json`, `bin\`, `library\fonts\` are untouched (they are not in the zip). `vod_queue.json`
   is kept and cleaned automatically (stale entries get expired on the first run).
2. `pip install -r requirements.txt`  (new: `opencv-python-headless`, `tzdata`; removed unused `librosa`, `soundfile`).
3. Make sure a Montserrat ExtraBold `.ttf` is in `library\fonts\`.
4. **Calibrate once on a CURRENT stream:**
   `python src\facecam_calibrator.py --auto E:\path\to\recent_vod.mp4`
   then open `work\calibration_preview.png`. If the gameplay half cuts the game window badly, add a
   `"game": {"x":..,"y":..,"width":..,"height":..}` box to `config\facecam_region.json` and run `--preview` again.
5. Optional: set `DISCORD_URL` in `config\settings.py`.
6. Dry run: `python src\test_pipeline_full.py` (add `--refresh` once so the transcript is redone with the new name
   glossary). Read `test_videos\test_report.md` and look at `test_videos\previews\`.
7. Task Scheduler entries are unchanged.

## What changed, against your list
| Problem | Fix | Where |
|---|---|---|
| Hook plays twice (render, cut, glue) | Single-pass edit plan; text drawn once on the finished timeline. Hook within 6 s of the start -> start AT the hook. Teaser only if the moment is 10+ s in, capped at 1.5 s | `edit_planner.py`, `clip_renderer.py` |
| `-c copy` join, 0.2 s audio dropout, audio longer than video | No stream-copy joins. Audio built from the same cut list, 30 ms seam fades, cut points on the 30 fps grid, exact `-t`; QC checks A/V length | `clip_renderer.py`, `quality_check.py` |
| Dead Gartic Phone time, frozen screen | Footage validator: gameplay-panel motion, frozen runs, speech coverage, word count, filler phrases, muted track, face present | `clip_validator.py`, `visual_analyzer.py` |
| Filler captions ("lock that in") | Filler-phrase gate + honest-scoring prompt | `clip_validator.py`, `clip_selector.py` |
| "Loud then quiet = STRONG signal" | Now a weak hint, only shown if speech came first; dead zones/muted spans are shown to the LLM | `audio_analyzer.py`, `clip_selector.py` |
| Pass mark 6 let ordinary clips through | hook >= 8, payoff >= 8, context >= 6, overall >= 7, one peak axis >= 8 | `settings.py`, `clip_selector.py` |
| Text-only model cannot see a blank canvas | Real frame analysis before render | `visual_analyzer.py` |
| Old VOD (two months) processed; oldest-first | Newest first, 14-day cap, stale queue entries auto-expired, test harness no longer reuses any old mp4 | `stream_watcher.py`, `test_pipeline_full.py` |
| Wrong/old overlay | Face-position layout check per VOD; mismatch -> VOD skipped, never retried | `visual_analyzer.check_layout`, `orchestrator.py` |
| Face half cut off, tiny, blurry | Crop centred on the detected face, tight, with headroom; facecam panel 44% of the frame; 1080p download; light sharpen | `framing.py`, `stream_watcher.py` |
| Arbitrary gameplay slice, taskbar/chrome visible | Gameplay taken from the area beside/below the webcam minus insets; whole window fitted on a blurred backdrop if filling would crop too much | `framing.py`, `facecam_calibrator.py` |
| Banner describes footage ("STUNNED SILENCE"), 3 giant lines | Banner must be words Jack said; 2 lines max; sized to fit; skipped if it would just repeat the captions | `metadata_builder.py`, `subtitle_builder.py` |
| Captions over white canvas at 72% | Translucent box, inside safe zones (bottom 450 px clear), sentence case, 3 words per group | `subtitle_builder.py` |
| Title = banner text, no description/tags | Real title, description (stream link at timestamp, schedule, Discord), tags, TikTok caption | `metadata_builder.py`, `uploader.py` |
| Quiet audio, 12 LU swings, mid-speech start/end | -14 LUFS two-pass, compressor, 40/80 ms fades, sentence-boundary edges + tail pad | `clip_renderer.py`, `clip_selector.py` |
| ~half of each clip silent | Dead air over 1.2 s shortened; digital silence trimmed hard; QC rejects any 1.5 s+ silence | `edit_planner.py`, `quality_check.py` |
| Two clips from the same stretch; slots drive the count | `CLIPS_PER_SOURCE_MAX` is a cap not a target; 4-minute minimum spacing; max 1 community clip; nothing padded | `clip_validator.py`, `settings.py` |
| Names wrong in transcript | Whisper initial prompt + correction pass (aliases, fuzzy, merged word runs) | `glossary.py`, `transcriber.py` |
| Never-clip list | Regex filter on every candidate + in the prompt | `content_filter.py` |
| No measurement loop | `logs\clip_log.csv` (length, type, lane, hook type, caption style, slot, scores) | `metrics_log.py` |
| Test harness differed from production | Both call the same `pipeline_core.produce_clips()`; harness writes a report + preview frames | `pipeline_core.py` |

## Things to know
* If opencv is missing the face checks switch off with a loud warning. Install it.
* Cold-open teasers are rare by design (brief: hook must play once). Set `COLD_OPEN_ENABLED = False` to disable entirely.
* `NEVER_CLIP_EXTRA_TERMS` in settings is where to add anything else (a real surname, etc.).
* Re-tune thresholds with `python src\test_pipeline_full.py --cache` (reuses transcript/audio, always reruns selection).
