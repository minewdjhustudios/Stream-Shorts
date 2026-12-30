"""
config/settings.py
Single source of truth for every tunable value in the pipeline.

v3.0 - quality upgrade. Every setting that changed behaviour in this
revision is tagged with  [v3]  and a one-line reason.  Nothing here has
logic beyond loading facecam_region.json and building a couple of derived
strings, so it is still pure configuration.
"""
import os
import json

# --- Paths ------------------------------------------------------------------
# STREAM_AUTOMATION_BASE lets you point the whole project at another folder
# (handy for testing). Normal use: leave unset, it is E:\StreamAutomation.
# [overhaul 18.8] No hard-coded drive: defaults to the folder this project lives in (E:\StreamAutomation for you).
BASE_DIR = os.environ.get("STREAM_AUTOMATION_BASE", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
CONFIG_DIR = os.path.join(BASE_DIR, "config")
DOWNLOADS_DIR = os.path.join(BASE_DIR, "downloads")
WORK_DIR = os.path.join(BASE_DIR, "work")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_clips")
REJECTED_DIR = os.path.join(BASE_DIR, "rejected_clips")          # [v3] clips that failed final QC land here, never uploaded
TEST_OUTPUT_DIR = os.path.join(BASE_DIR, "test_videos")   # ALSO the test-video folder: put ONE full-length stream .mp4 in here and test runs can use it (option 1)
FONTS_DIR = os.path.join(BASE_DIR, "library", "fonts")
LOG_DIR = os.path.join(BASE_DIR, "logs")
BIN_DIR = os.path.join(BASE_DIR, "bin")

QUEUE_FILE = os.path.join(CONFIG_DIR, "vod_queue.json")
UPLOAD_QUEUE_FILE = os.path.join(CONFIG_DIR, "upload_queue.json")
STATE_FILE = os.path.join(CONFIG_DIR, "last_run.json")
YOUTUBE_CLIENT_SECRETS = os.path.join(CONFIG_DIR, "youtube_client_secret.json")
YOUTUBE_TOKEN_FILE = os.path.join(CONFIG_DIR, "youtube_token.json")
TIKTOK_CLIENT_KEY_FILE = os.path.join(CONFIG_DIR, "tiktok_credentials.json")
FACECAM_REGION_FILE = os.path.join(CONFIG_DIR, "facecam_region.json")
CLIP_LOG_FILE = os.path.join(LOG_DIR, "clip_log.csv")             # [v3] measurement loop (brief section 11)
REJECTION_LOG_FILE = os.path.join(LOG_DIR, "rejections.csv")      # [overhaul 18.1] every rejected candidate + reason, so false rejects show up in review
ANALYTICS_FILE = os.path.join(LOG_DIR, "analytics.csv")           # [overhaul 17] 3/7-day YouTube performance
HYPOTHESES_FILE = os.path.join(LOG_DIR, "analytics_hypotheses.md")
PUBLISHED_REGISTRY_FILE = os.path.join(CONFIG_DIR, "published_clips.json")   # [overhaul 17] YouTube ids of what was scheduled
FEWSHOT_FILE = os.path.join(CONFIG_DIR, "fewshot_examples.json")  # [overhaul 13.5] your own winners / flops (anonymised transcripts)
SCENE_TEMPLATE_DIR = os.path.join(CONFIG_DIR, "scene_templates")  # [overhaul 14.6] gameplay / chat / BRB template frames
MODEL_DIR = os.path.join(BASE_DIR, "models")                      # [overhaul 13.9/14.1] face_landmarker.task, face_detection_yunet.onnx
REVIEW_DIR = os.path.join(BASE_DIR, "review")                     # [overhaul 15] contact sheets for the review gate
LABELS_FILE = os.path.join(CONFIG_DIR, "labelled_moments.json")   # [overhaul 17] ~40 labelled moments for offline scoring
CHAT_DIR = os.path.join(WORK_DIR, "chat")
STREAM_INTEL_DIR = os.environ.get("STREAM_INTEL_DIR", os.path.join(BASE_DIR, "shared"))   # [overhaul 17] point BOTH projects at one folder (glossary, transcripts, moment index, GPU lock)

# ffmpeg/ffprobe live in bin\ - put it first on PATH for this process and
# every child process (yt-dlp merge, ffmpeg, ffprobe).
if os.path.isdir(BIN_DIR):
    os.environ["PATH"] = BIN_DIR + os.pathsep + os.environ.get("PATH", "")

# --- Channel, queue and freshness ---------------------------------------------
CHANNEL_URL = "https://www.youtube.com/@minewdjhu/streams"
CHANNEL_NAME = "Minewdjhu"
CHANNEL_HANDLE = "@minewdjhu"
MAX_VODS_TO_SCAN = 10
KEEP_RAW_VOD_AFTER_PROCESSING = False
QUEUE_MAX_DOWNLOAD_ATTEMPTS = 3

# [v3] Brief s10 test 9: source stream must be from the last two weeks, newest first.
# Anything older is marked "expired" in the queue and never downloaded.
MAX_VOD_AGE_DAYS = 14
VOD_MAX_HEIGHT = 1080          # [v3] download 1080p so the webcam is not stretched up from 720p
VOD_MIN_HEIGHT_WARN = 900      # warn in the log if a download comes back softer than this
MIN_VOD_MINUTES = 8            # ignore tiny VODs (test streams / accidental starts)

# --- Facecam / layout (from config/facecam_region.json) -------------------------
_DEFAULT_FACECAM = {
    "source_resolution": [1920, 1080], "x": 0, "y": 0, "width": 933, "height": 508,
    "face_ref": None, "game": None, "insets": {"top": 0, "bottom": 48, "left": 0, "right": 0},
}
if os.path.exists(FACECAM_REGION_FILE):
    with open(FACECAM_REGION_FILE, "r", encoding="utf-8") as _f:
        _fc = {**_DEFAULT_FACECAM, **json.load(_f)}
else:
    _fc = dict(_DEFAULT_FACECAM)
SOURCE_RESOLUTION = tuple(_fc["source_resolution"])
FACECAM_REGION = {"x": _fc["x"], "y": _fc["y"], "width": _fc["width"], "height": _fc["height"]}
FACE_REFERENCE = _fc.get("face_ref")          # {"x","y","w","h"} in SOURCE_RESOLUTION px, written by facecam_calibrator --auto
GAME_REGION = _fc.get("game")                 # optional explicit gameplay rect, same units
GAME_PROFILES = _fc.get("profiles") or []      # [overhaul 14.8] per-game crop profiles, picked by scene-template match
CAPTURE_INSETS = {**_DEFAULT_FACECAM["insets"], **(_fc.get("insets") or {})}  # px to shave off (taskbar, browser chrome)

# [v3] Vertical split: face is the product (brief s5/s6), so it gets 44% of the frame (was 38%).
FACECAM_HEIGHT_RATIO = 0.44
FACE_TARGET_WIDTH_FRACTION = 0.36   # detected face box width / facecam panel width -> "tight on the face"
FACE_EYE_LINE_FRACTION = 0.40       # how far down the panel the face centre sits (leaves headroom)
FACE_MAX_UPSCALE = 2.5              # [overhaul 12.5] was 3.0; never zoom in so far that the webcam gets stretched more than this
FACE_QC_MAX_UPSCALE = 2.5           # [overhaul 12.5] final QC fails a clip whose facecam upscale is above this
FACE_HEADROOM_FRACTION = 0.15       # [overhaul 4.2/10] ONE value: gap above the scalp = 15% of the crop height (15% per-frame-tracking value; 18% was the 6-DoF value)
FACE_SCALP_ALLOWANCE = 0.18         # detector boxes start at the brow: the scalp is about this fraction of the box height higher
FACECAM_SHARPEN = True              # light unsharp on the facecam strip (webcams are soft after upscaling)
FACECAM_UNSHARP = "unsharp=5:5:0.8:3:3:0.4"   # [overhaul 4.4] edge crispness without halos
GAME_FIT_MAX_CROP_LOSS = 0.12       # if filling the game panel would crop away more than this share of the game area, fit it whole on a blurred backdrop instead

# Platform UI safe zones, in output pixels (brief s6). Text never goes in these.
SAFE_TOP_PX = 150
SAFE_BOTTOM_PX = 450
SAFE_ZONE_MAX_FROM_BOTTOM_PX = 850      # [overhaul 6] every caption/banner overlay is clamped between 450 and 850 px from the bottom
SAFE_RIGHT_PX = 130

# --- Face tracking (face_tracker.py) [overhaul section 14] ----------------------------------
FACE_TRACKING_ENABLED = True        # per-clip tracked + smoothed crop instead of one median crop
FACE_TRACK_FPS = 4                  # sample rate across the clip
FACE_TRACK_OUTLIER_JUMP = 0.35      # drop a sample whose position/size jumps more than this between neighbours
FACE_TRACK_HOLD_SECONDS = 1.0       # hold the last position if the face is lost for less than this
FACE_TRACK_REJECT_LOST_SECONDS = 2.0  # lose the face for longer than this -> reject the clip
FACE_TRACK_DEADBAND = 0.10          # camera holds still while the face stays inside the central 10% of the window
FACE_TRACK_ALPHA = 0.30             # easing factor outside the dead band
FACE_TRACK_COMMAND_STEP = 0.10      # seconds between sendcmd keyframes (guide suggests 0.25; 0.10 with linear interpolation moves smoother)
FACE_PUSH_IN_ENABLED = True         # [14.5] one earned push-in per Short, on the hook beat only
FACE_PUSH_IN_SCALE = 1.06
FACE_PUSH_IN_SECONDS = 1.2
FACE_PUSH_IN_MIN_EXPRESSION = 0.55  # expression score (0-1) needed before the push-in is allowed
FACE_DETECTOR = "auto"              # auto = YuNet (models/face_detection_yunet.onnx) -> MediaPipe -> Haar fallback
YUNET_MODEL_FILE = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
FACE_LANDMARKER_FILE = os.path.join(MODEL_DIR, "face_landmarker.task")   # [13.9] not shipped: see UPGRADE_NOTES (download once)
GAME_FOLLOW_ENABLED = True          # [14.7] shift the 9:16 gameplay crop toward the motion centroid
GAME_FOLLOW_DEADBAND = 0.12
GAME_FOLLOW_ALPHA = 0.18
GROUP_FRAMING_ENABLED = True        # [4.5] two or more faces in the facecam region -> widen the crop to keep everyone
GROUP_MIN_FACE_PRESENCE = 0.5       # second face must be seen in this share of samples before the crop widens

# Scene templates (14.6): calibrator stores gameplay / chat / BRB frames; clips whose frames do not match "gameplay" are rejected
SCENE_CHECK_ENABLED = True
SCENE_MIN_MATCH = 0.55              # histogram correlation (0-1) with the best gameplay template
SCENE_REJECT_NAMES = ["brb", "chat", "camera", "alert"]   # template names that, if they match better than gameplay, reject the clip
# Per-game crop profiles (14.8): picked by scene template match. Example entry:
#   {"name": "minecraft", "template": "gameplay_minecraft", "game": {"x":..,"y":..,"width":..,"height":..}}
# They are read from config/facecam_region.json -> "profiles".

# Layout verification before a VOD is clipped (brief s8: never clip old facecam layouts)
LAYOUT_CHECK_ENABLED = True
LAYOUT_AUTO_ADAPT = True            # [adaptive] camera not where facecam_region.json says? FIND it (remembered spots first, then the whole frame) instead of refusing the stream
LAYOUT_MEMORY_FILE = os.path.join(CONFIG_DIR, "layout_memory.json")   # camera positions that worked on earlier streams
LAYOUT_SEARCH_FRAMES = 16           # frames sampled when searching the whole frame for the webcam
LAYOUT_CHECK_FRAMES = 12
LAYOUT_MIN_FACE_PRESENCE = 0.40     # share of sampled frames that must show a face inside the facecam region
LAYOUT_CENTER_TOLERANCE = 0.18      # face centre may drift this fraction of the region size from face_ref
LAYOUT_SIZE_TOLERANCE = 0.40        # face width may differ this fraction from face_ref

# --- Glossary / names (brief s0) ------------------------------------------------
GLOSSARY = ["Minewdjhu", "MinewdSMP", "Yana", "Murza", "Callum", "Patrick", "Leona",
            "William", "Nathan", "Elijah", "Horsinho", "Bedrock Together", "Helldivers", "Gartic Phone"]
# Misspellings Whisper really makes -> canonical spelling. Extend freely.
GLOSSARY_ALIASES = {
    "garlic phone": "Gartic Phone", "garic phone": "Gartic Phone", "gartic phone": "Gartic Phone",
    "hell divers": "Helldivers", "hell diver": "Helldivers", "helldiver": "Helldivers", "helldivers": "Helldivers",
    "horsino": "Horsinho", "horcinho": "Horsinho", "horsenho": "Horsinho", "hosinho": "Horsinho",
    "horsinio": "Horsinho", "horse inho": "Horsinho", "horsinho": "Horsinho",
    "bedrock together": "Bedrock Together",
    "yanna": "Yana", "yarna": "Yana", "mursa": "Murza", "murzah": "Murza",
    "minewd smp": "MinewdSMP", "mine wd smp": "MinewdSMP", "minewdsmp": "MinewdSMP",
    "mine wdjhu": "Minewdjhu", "minewdjhu": "Minewdjhu",
}
GLOSSARY_FUZZY_CUTOFF = 0.86
# [overhaul 17] Spellings the two projects disagree on. Matching by name or keyword treats each group as ONE entity.
# The canonical spelling used in captions is the FIRST entry; put the correct one first once you decide (VOD lore says "Jana").
GLOSSARY_VARIANT_GROUPS = [["Yana", "Jana"], ["Horsinho", "Horsino"]]

# --- Transcription -----------------------------------------------------------------
WHISPER_MODEL_SIZE = "medium.en"
WHISPER_DEVICE = "cuda"
WHISPER_COMPUTE_TYPE = "float16"
WHISPER_WORD_TIMESTAMPS = True
WHISPER_VAD_FILTER = True
WHISPER_CHECKPOINT_EVERY_N_SEGMENTS = 20
WHISPER_LANGUAGE = "en"
WHISPER_BEAM_SIZE = 5
WHISPER_KEEP_WORD_PROBABILITY = True    # [overhaul 16.2] keep faster-whisper's per-word probability
# [overhaul 16.1] after selection only the 1-3 chosen clips are re-transcribed with the big model
RETRANSCRIBE_CLIPS = True
RETRANSCRIBE_MODEL_SIZE = "large-v3"
RETRANSCRIBE_BEAM_SIZE = 8
RETRANSCRIBE_CONTEXT_SECONDS = 30       # previous 30 s go in as initial_prompt (with the glossary)
LOW_CONFIDENCE_WORD_PROB = 0.5          # [16.2] a word under this probability is a caption risk
LOW_CONFIDENCE_MAX_WORDS = 2            # more than this many risky words left after re-transcription -> send to review
WHISPER_CONDITION_ON_PREVIOUS = False   # [v3] stops one hallucinated loop poisoning the rest of a 3-hour stream
WHISPER_INITIAL_PROMPT = "Names and terms used on this stream: " + ", ".join(GLOSSARY) + "."   # [v3] forces the spellings in brief s0

# --- Audio analysis ----------------------------------------------------------------
AUDIO_WINDOW_SECONDS = 1.0
AUDIO_SPIKE_THRESHOLD_RATIO = 4.0
AUDIO_SPIKE_MIN_DBFS = -32.0         # [v3] a "spike" must also be genuinely loud, not just louder than near-silence
AUDIO_SILENCE_RATIO = 0.2
AUDIO_POST_SPIKE_WINDOW = 4.0
AUDIO_MIN_SPIKE_GAP_SECONDS = 5.0
AUDIO_MAX_FLAGS_PER_STREAM = 40
AUDIO_SAMPLE_RATE = 16000
AUDIO_BASELINE_WINDOW_COUNT = 30
AUDIO_SILENCE_DBFS = -45.0           # below this a 0.1s frame counts as quiet
AUDIO_DIGITAL_ZERO_DBFS = -75.0      # below this = muted/dropped track, not "quiet"
AUDIO_DEAD_ZONE_MIN_SECONDS = 4.0    # silent/muted stretches this long are reported to the LLM as dead zones
LOUD_THEN_PAUSE_MIN_WORDS_BEFORE = 4 # [v3] a loud-then-quiet flag only counts if this many words were spoken in the 4s before it

# --- Local LLM clip selection (Ollama) -------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.1:8b-instruct-q4_K_M"
OLLAMA_TEMPERATURE = 0.2
OLLAMA_NUM_PREDICT = 3200            # structured candidates now carry a three-beat story + people list, so the answer cap is higher
OLLAMA_NUM_CTX = 8192
OLLAMA_JSON_MODE = True
OLLAMA_STRUCTURED_OUTPUT = True      # [overhaul 18.2] pass a JSON schema in `format` so the shape is enforced
LLM_PARSE_RETRIES = 1                # [overhaul 18.2] one stricter retry when a chunk's JSON cannot be parsed
# [overhaul 13.8] role routing (llm_client.py). Each role can point at a different model / backend.
#   backend "ollama" uses /api/generate; backend "openai" uses any OpenAI-compatible /chat/completions endpoint.
LLM_ROLES = {
    "chunk":   {"backend": "ollama", "model": OLLAMA_MODEL, "url": OLLAMA_URL, "temperature": OLLAMA_TEMPERATURE},
    "judge":   {"backend": "ollama", "model": OLLAMA_MODEL, "url": OLLAMA_URL, "temperature": 0.4},   # stage-2: set a bigger model here
    "ranker":  {"backend": "ollama", "model": OLLAMA_MODEL, "url": OLLAMA_URL, "temperature": 0.2},
    "viewer":  {"backend": "ollama", "model": OLLAMA_MODEL, "url": OLLAMA_URL, "temperature": 0.1},
    "title":   {"backend": "ollama", "model": OLLAMA_MODEL, "url": OLLAMA_URL, "temperature": 0.6},
    "vision":  {"backend": "ollama", "model": "", "url": OLLAMA_URL, "temperature": 0.0},              # e.g. "llava:7b" or "qwen2.5vl:7b"; "" = off
}
LLM_API_KEY_ENV = "STREAM_LLM_API_KEY"   # env var read for backend "openai"
LLM_CHUNK_SECONDS = 600              # [v3] was 900; the prompt is richer now, so chunks are shorter to stay inside the context window
LLM_CHUNK_OVERLAP_SECONDS = 45
LLM_MAX_AUDIO_FLAG_LINES = 8
LLM_REQUEST_TIMEOUT = 420
LLM_RETRIES = 1
LLM_MAX_CANDIDATES_PER_CHUNK = 3
LLM_MAX_HOOK_MOMENT_SECONDS = 1.5    # [v3] was 3.0 - a 3s hook + 1s hold was the 4s "cold open" that played twice

# --- Selection, scoring and quality bar --------------------------------------------
SCORING_AXES = ["hook", "context_independence", "payoff", "comedy", "emotion", "surprise", "rewatchability"]
# [v3] bar raised from 6 to 8 on hook and payoff ("ordinary" is 3-6 in the prompt, so 6 let ordinary clips through)
# [overhaul 3.1/10] context_independence raised 6 -> 7 (one value: the validator code and the "strengthened" rule both use 7)
SCORING_HARD_MINIMUMS = {"hook": 8, "payoff": 8, "context_independence": 7}
SCORING_COMMUNITY_CONTEXT_MIN = 3    # lore clips may be hard to follow cold, but must carry a context caption
# [overhaul 3.9] multimodal fusion: Final = 0.35 LLM + 0.25 audio spike + 0.25 visual emotion + 0.15 motion change
FUSION_WEIGHTS = {"llm": 0.35, "audio": 0.25, "visual": 0.25, "motion": 0.15}
FUSION_MIN_SCORE = 5.5               # 0-10 scale; below this the candidate is dropped (the hard gates still apply first)
# [overhaul 3.6] micro-story rule: a valid Short has setup -> escalation -> payoff inside 15-45 s
MICRO_STORY_MIN_SECONDS = 15
MICRO_STORY_MAX_SECONDS = 45
MICRO_STORY_REQUIRED_FIELDS = ["setup", "escalation", "payoff"]
# [overhaul 3.11] ShortFormContentValidator
VALIDATOR_MIN_HOOK = 8.0
VALIDATOR_MIN_PAYOFF = 8.0
VALIDATOR_MIN_CONTEXT = 7.0
VALIDATOR_MIN_ENERGY_DELTA = 0.35    # peak energy delta (0-1) or collective laughter required
VALIDATOR_ALLOW_SOLO_WITHOUT_ACTION = False
# [overhaul 13.1-13.4, 13.6-13.7, 13.11] stage-2 evidence
# ---- chat-free detection (v5): independent evidence FAMILIES must agree; chat is optional and auto-distrusted -----------
# families: voice (laughter + vocal arousal + reaction beats) | text (transcript cues) | face (facecam movement)
#           | screen (on-screen events + game-audio spikes) | audience (chat, ONLY if it tracks the stream)
FAMILY_WEIGHTS = {"voice": 0.34, "text": 0.22, "face": 0.14, "screen": 0.14, "audience": 0.16, "hush": 0.14}   # replaced by learned weights (calibrate_weights.py)
CONVERGENCE_BONUS = 0.18             # added per extra family firing together (+-3 s): agreement beats any single loud channel
PRERANK_MIN_SCORE = 0.30             # windows below this are not worth the LLM's time
CHAT_MIN_CORRELATION = 0.12          # chat must correlate with the chat-free evidence at least this much, or it is ignored for the stream
CHAT_MIN_ACTIVE_SECONDS = 120        # fewer than this many seconds with any chat = "no one is there"
CHAT_ANCHORS_NEED_CORROBORATION = True
LEARNED_WEIGHTS_FILE = os.path.join(CONFIG_DIR, "learned_weights.json")
LEARNED_WEIGHTS_MIN_SAMPLES = 30
FEEDBACK_FILE = os.path.join(CONFIG_DIR, "review_feedback.json")    # every approve/reject in review_server.py becomes a label
# a candidate with NO chat-free corroboration (a quiet deadpan moment) is allowed, but must be unanimous and clearly strong:
UNCORROBORATED_MIN_OVERALL = 8.0
UNCORROBORATED_REQUIRE_UNANIMOUS = True
MAX_SAME_TYPE_PER_SOURCE = 2          # variety: at most this many clips of one clip_type from a single stream
LAUGHTER_MIXED_TRACK_SCALE = 0.6      # laughter evidence is weaker when the mic is not on its own track (music can mimic the rhythm)
LAUGHTER_TAIL_EXTEND_SECONDS = 1.5   # keep the laugh after the punchline if no one is talking (the reaction IS part of the joke)
STORY_CONTEXT_CHUNKS = 3             # earlier chunk summaries handed to each chunk so setups/lore are understood
VISION_CONTEXT_ENABLED = True        # if LLM_ROLES["vision"]["model"] is set: one-line description of the picture is given to the judge
PRERANK_ENABLED = True
PRERANK_TOP_N = 24
PRERANK_WINDOW_SECONDS = 30
PRERANK_STEP_SECONDS = 5
PRERANK_MIN_GAP_SECONDS = 120
PRERANK_WEIGHTS = {"laughter": 0.30, "chat": 0.25, "face": 0.20, "loud": 0.15, "speech": 0.10}   # guesses: calibrate on the labelled set
PRERANK_FACE_SAMPLE_FPS = 2.0        # facecam movement sampled in ONE ffmpeg pass (no per-frame detector calls over a 3 h stream)
CHAT_ANCHOR_EMOTE_BURST = 20         # [3.10] 20+ emotes inside 5 s = mandatory anchor candidate
CHAT_ANCHOR_WINDOW_SECONDS = 5
CHAT_EMOTES = ["kekw", "lul", "lulw", "pog", "poggers", "pogchamp", "omegalul", "lol", "lmao", "lmfao", "icant", "5head",
               "monkas", "pepega", "sadge", "copium", "???", "??", "w", "l", "gigachad", "kappa", "xd", "haha", "hahaha"]
CHAT_REPLAY_ENABLED = True
CHAT_TIME_OFFSET_SECONDS = 0.0       # add this to chat timestamps when your recording starts later/earlier than the live stream
SELF_CONSISTENCY_RUNS = 3            # [13.6] judge each shortlisted candidate this many times ...
SELF_CONSISTENCY_MIN_PASS = 2        # ... and keep it only if it clears the gates in at least this many
SELF_CONSISTENCY_TEMPERATURE = 0.4
COMPARATIVE_RANKING_ENABLED = True   # [13.4] rank the shortlist against each other in one call
COMPARATIVE_RANKING_MAX = 10
COLD_VIEWER_TEST_ENABLED = True      # [13.7] one-sentence "what happened and why is it funny" or UNCLEAR
LLM_JUDGE_SHORTLIST_MAX = 10
DEDUPE_AGAINST_POSTED = True         # [13.11] skip moments already posted from the same stream
DEDUPE_OVERLAP_SECONDS = 20
MOMENT_DEDUPE_VOD_MODE = "link"      # "link": a great Short may come from the moment the long video centres on (the VOD is the flagship; the Short is its trailer). "skip" excludes that moment
# [overhaul 13.10] reaction beat: speech in the 4 s before, peak >= 8 dB over the 30 s baseline, then laughter or a >= 0.8 s lull
REACTION_BEAT_SPEECH_BEFORE_SECONDS = 4.0
REACTION_BEAT_MIN_PEAK_DB_OVER = 8.0
REACTION_BEAT_BASELINE_SECONDS = 30.0
REACTION_BEAT_MIN_LULL_SECONDS = 0.8
SCORING_MIN_OVERALL = 7.0
SCORING_PEAK_AXES = ["comedy", "emotion", "surprise"]
SCORING_PEAK_MIN = 8                 # at least one of the peak axes must hit this
CLIPS_PER_SOURCE_MAX = 3             # [v3] a CAP, never a target. Nothing is padded to fill upload slots.
CLIPS_PER_SOURCE = CLIPS_PER_SOURCE_MAX
MAX_COMMUNITY_CLIPS_PER_SOURCE = 1   # brief s4: about two thirds discovery, one third community
CANDIDATES_TO_VALIDATE = 10          # the LLM proposes, deterministic checks dispose
MIN_CLIP_SEPARATION_SECONDS = 240    # [v3] two clips from the same stretch of the same game are one idea twice
MIN_CLIP_SECONDS = 15                # [overhaul 3.6] raw window: micro-story 15-45 s
MAX_CLIP_SECONDS = 45
FINAL_MIN_SECONDS = 12               # after dead air is cut
FINAL_MAX_SECONDS = 60
CLIP_TYPES = ["tech_disaster", "mock_trial_or_funeral", "chat_banter", "deadpan_reaction",
              "story", "build_reveal", "game_chaos",
              # [style] Jack's signature visual moments: little or no speech, the picture and the face ARE the clip
              "stealth_stare", "insane_play", "clutch_survival", "scare_reaction", "general_funny"]
VISUAL_CLIP_TYPES = ["stealth_stare", "insane_play", "clutch_survival", "scare_reaction"]
HOOK_TYPES = ["reaction", "line", "visual", "chat", "story"]

# --- Deterministic pre-render checks (clip_validator.py) ----------------------------
VALIDATE_ENABLED = True
MIN_WORDS_IN_CLIP = 14
MIN_WORDS_PER_SECOND = 1.2
MIN_SPEECH_COVERAGE = 0.55          # share of the clip covered by speech (words padded by 0.35s)
MAX_MUTED_FRACTION = 0.20           # share of the clip that may be digital zero (muted/dropped track)
FILLER_MAX_FRACTION = 0.15          # [overhaul 3.3] was 0.40: discard clips with more than 15% filler expressions
DISFLUENCY_MAX_FRACTION = 0.25      # um / uh / like / you know are counted separately (they are normal speech in small doses)
OPENING_FILLER_STARTS = ["um", "uh", "so basically", "alright guys", "all right guys", "okay guys", "hey guys", "so yeah",
                         "okay so", "right so", "so um", "so uh", "welcome back"]   # [3.3] a clip may not OPEN on these
FILLER_PHRASES = ["lock that in", "let me just see", "let me just", "have a good one", "see what people",
                  "just give me a", "one second", "hold on", "sorry guys", "can you hear me",
                  "how's everyone", "hows everyone", "welcome back", "welcome in", "give me a second",
                  "let me see", "i'm just gonna", "im just gonna", "okay so", "know what i mean", "let's go ahead and",
                  "lets go ahead and", "so basically", "alright guys"]
DISFLUENCIES = ["um", "uh", "like", "you know", "kind of", "sort of"]
MOTION_SAMPLE_FPS = 4
MOTION_PIXEL_DELTA = 25             # a pixel counts as changed if it moved by more than this (0-255)
MOTION_CHANGED_FRACTION = 0.004     # a sample step counts as "something happened" if this share of the panel changed
MIN_MOTION_RATIO = 0.30             # share of the clip where the gameplay panel changes
MAX_STATIC_RUN_SECONDS = 8.0        # longest stretch the gameplay panel may sit frozen
FACE_CHECK_ENABLED = True
FACE_SAMPLE_FPS = 1.5
FACE_MIN_PRESENCE = 0.55            # share of sampled frames that must show a face in the facecam crop
# [overhaul 13.9/3.1] real expression check on the first 3 s (MediaPipe blendshapes: jawOpen, browOuterUp, eyeWide, mouthSmile)
EXPRESSION_CHECK_ENABLED = True
EXPRESSION_WINDOW_SECONDS = 3.0
EXPRESSION_MIN_SCORE = 0.30         # 0-1; below this the clip opens on a flat face. Weighted .40/.25/.20/.15 like the VOD thumbnail code
EXPRESSION_WEIGHTS = {"jawOpen": 0.40, "browOuterUp": 0.25, "eyeWide": 0.20, "mouthSmile": 0.15}
EXPRESSION_REQUIRED = False         # True = reject when no landmark model is available instead of using the motion fallback
NEVER_CLIP_ENABLED = True           # content_filter.py (brief s8)
NEVER_CLIP_EXTRA_TERMS = []         # add your own words/phrases here, e.g. a real surname

# --- Editing (edit_planner.py) --------------------------------------------------------
COLD_OPEN_ENABLED = True
COLD_OPEN_START_TRIM_WITHIN = 6.0   # [v3] hook within 6s of clip start -> start the clip AT the hook, no cold open (brief s6)
COLD_OPEN_MIN_OFFSET = 10.0         # a teaser is only allowed if the real moment is at least this far into the clip, so the replay is never "straight afterwards"
COLD_OPEN_MAX_SECONDS = 1.5         # [v3] teaser cap INCLUDING the reaction hold
REACTION_HOLD_MIN_SECONDS = 0.6
TRIM_START_PREROLL = 0.08           # [overhaul 3.2] breathing room before the first word (was 0.15); onset refinement lands within ~50 ms
ONSET_REFINE_ENABLED = True         # move the start to the first real audio energy before the first word (Whisper starts are often late)
ONSET_MAX_BACK_SECONDS = 0.30
ONSET_PAD_SECONDS = 0.05
END_TAIL_PAD = 0.35                 # room after the last word so a sentence never lands on a cut
DEAD_AIR_CUT_ENABLED = True
MAX_KEPT_SILENCE_SECONDS = 1.2      # silent stretches longer than this are shortened to this (brief s10 test 4 allows 1.5)
DIGITAL_ZERO_MAX_KEPT_SECONDS = 0.15
SEGMENT_MIN_SECONDS = 0.35
# [overhaul 12.6] frame rate follows the source (30 or 60). FRAME_QUANTUM is derived per clip from the chosen fps, never set by hand.
OUTPUT_FPS_MATCH_SOURCE = True
OUTPUT_FPS_ALLOWED = [30, 60]
OUTPUT_FPS_MAX = 60
FRAME_QUANTUM = 1.0 / 30.0          # only the fallback; edit_planner uses 1/fps of the clip actually being rendered
SEAM_MODE = "auto"                  # [15.3] "fade" = 30 ms dip at every seam; "auto" = equal-power crossfade where a breath/filler was removed between speech
SEAM_CROSSFADE_SECONDS = 0.06       # [15.3] acrossfade d (section 10 listed 30/45/60 ms: 60 ms for speech seams, 30 ms dip elsewhere)
SEAM_CROSSFADE_MAX_GAP = 0.6        # only seams where the removed stretch is shorter than this are crossfaded

# --- Rendering ---------------------------------------------------------------------------
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
OUTPUT_FPS = 30
VIDEO_CRF = 16
VIDEO_PRESET = "slow"
VIDEO_COLOR_TAGS = True             # [12.6] -colorspace/-color_primaries/-color_trc bt709
KEYFRAME_SECONDS = 2                # [15.5] -g = fps*2, -keyint_min = fps
AUDIO_BITRATE = "192k"
AUDIO_SAMPLE_RATE_OUT = 48000
ADD_HOOK_TITLE = True
HOOK_TITLE_DURATION_SECONDS = 1.4
HOOK_BANNER_MAX_WORDS = 6
HOOK_BANNER_MAX_LINES = 2
ADD_CONTEXT_CAPTION = True          # community-lane clips only
CONTEXT_CAPTION_SECONDS = 3.2
ADD_PROGRESS_BAR = False            # [v3] off by default: Shorts/TikTok draw their own and it sat inside their UI zone
ADD_OUTRO_WATERMARK = True
WATERMARK_TEXT = "@minewdjhu"
ADD_OUTRO_FULL_CARD = False         # brief s6: no full-screen follow card, ever
FULL_CARD_TEXT = "Follow for more"
FULL_CARD_DURATION_SECONDS = 1.2

# Loudness (brief s6: about -14 LUFS for short-form, not -24 broadcast)
LOUDNESS_NORMALIZE = True
LOUDNESS_TARGET_LUFS = -14.0
LOUDNESS_TRUE_PEAK = -1.5
LOUDNESS_LRA = 9
AUDIO_COMPRESS = True               # gentle compressor so speech/silence swings are not 12 LU wide
AUDIO_DENOISE = True                # [15.1] afftdn ahead of the compressor so it does not lift room noise
AUDIO_DENOISE_NF = -25
AUDIO_DENOISE_RNNOISE_MODEL = ""    # path to an RNNoise .rnnn model; ONLY used on a mic-only track (arnndn can warble game audio)
AUDIO_HIGHPASS_MIXED_HZ = 70        # [10] mixed YouTube/game track
AUDIO_HIGHPASS_MIC_HZ = 80          # [10] clean mic track
AUDIO_VOICE_CHAIN = True            # [15.2] 350 Hz dip, 3.5 kHz presence, de-esser: only on a clean mic track
AUDIO_LIMITER = True                # final true-peak safety limiter
AUDIO_DUCK_GAME = True              # [5.3] simple sidechain ducking of the game track under the mic (needs separate tracks)
AUDIO_DUCK_THRESHOLD = 0.05
AUDIO_DUCK_RATIO = 6
FADE_IN_SECONDS = 0.04
FADE_OUT_SECONDS = 0.08
SEAM_FADE_SECONDS = 0.03            # click-free dip at every jump cut

# --- Final QC (quality_check.py) ----------------------------------------------------------
QC_ENABLED = True
QC_LUFS_TOLERANCE = 1.8
QC_MAX_SILENCE_RUN = 1.5
QC_MAX_AV_DIFF_SECONDS = 0.20
QC_BLACK_FRAME_MAX_START_SECONDS = 0.25   # [15] a Short that opens on black fails
QC_FREEZE_MAX_SECONDS = 2.5               # [15] frozen picture longer than this fails
QC_FACE_CHECK_ENABLED = True              # [15] the finished video's top panel must still contain a face
QC_FACE_MIN_PRESENCE = 0.5
QC_VISION_CHECK_ENABLED = False           # [15] 3-frame spot-check with a small vision model; "no" = review flag, never auto-delete
QC_VISION_QUESTIONS = ["Is the person's face fully visible and not cut off?",
                       "Is there text covering the person's face?",
                       "Is the image obviously blurry?"]

# --- Source quality: OBS recording instead of the YouTube copy [overhaul section 12] -----------
USE_OBS_RECORDING = True            # prefer your own recording; fall back to the YouTube VOD when none matches
OBS_RECORDING_DIR = ""              # folder OBS writes to, e.g. r"E:\Recordings". Empty = feature off
OBS_RECORDING_EXTENSIONS = [".mkv", ".mp4", ".mov", ".flv", ".ts"]
OBS_RECORDING_MIN_AGE_SECONDS = 90  # file must not have changed for this long (recording finished)
OBS_RECORDING_MAX_AGE_DAYS = 14
OBS_MIC_AUDIO_TRACK = 1             # 1-based. OBS Advanced output -> Recording -> Audio Tracks: mic on track 1 ...
OBS_GAME_AUDIO_TRACK = 2            # ... game on track 2. Set to None if you only record one mixed track
OBS_DISCORD_AUDIO_TRACK = None      # optional third track (Discord) enables the cross-talk / overlap index [3.7]
OBS_WEBCAM_SOURCE_GLOB = ["{stem}*webcam*", "{stem}*cam*", "{stem}*Webcam*"]   # Source Record plugin output next to the recording
OBS_WEBCAM_SOURCE_DIR = ""          # extra folder to look in for the isolated webcam file (VOD project: thumbnail.webcam_full_res_source)
OBS_REMUX_MKV_TO_MP4 = True         # lossless -c copy so every later step reads a normal mp4

# --- Run guard [overhaul 18.8] ------------------------------------------------------------------
RUN_GUARD_HOURS = 24                # daily scheduled task; bypassed by --force or --recording PATH

# --- Sanitizing re-encode ------------------------------------------------------------------
SANITIZE_ENABLED = True
SANITIZE_USE_NVENC = True
SANITIZE_PRESET = "p4"
SANITIZE_CRF = 19
SANITIZE_CPU_PRESET = "veryfast"
SANITIZE_TRY_REMUX_FIRST = True     # [overhaul 12.4] lossless remux first; re-encode only if the remux is broken

# --- Uploads and metadata ----------------------------------------------------------------------
YOUTUBE_UPLOAD_ENABLED = True
TIKTOK_UPLOAD_ENABLED = True
UPLOAD_SLOTS = ["19:00"]            # ONE Short a day (clip bank): an hour before the 8pm stream. Change this one variable to test other times
UPLOAD_TIMEZONE = "Europe/London"   # [v3] slots are UK time even if the PC clock is not
YOUTUBE_CATEGORY_ID = "23"
DEFAULT_TAGS = ["Minewdjhu", "MinewdSMP", "minecraft", "streamer", "funny moments", "uk streamer"]
YOUTUBE_TITLE_MAX_LEN = 100
YOUTUBE_TITLE_TARGET_MAX = 70
TIKTOK_UPLOAD_QUEUE_TOLERANCE_MINUTES = 20
TIKTOK_POST_MODE = "inbox"          # [overhaul 18.4] "inbox" = video lands in your TikTok app as a draft for you to publish; "direct" = post publicly
REVIEW_GATE_ENABLED = True          # [overhaul 15] queue items post only after approval (review_server.py)
REVIEW_AUTO_APPROVE_IF_CLEAN = False  # True = items with no review flags are approved automatically
YOUTUBE_UPLOAD_MAX_RETRIES = 8      # [18.3] resumable chunked upload with backoff
YOUTUBE_UPLOAD_MAX_BACKOFF_SECONDS = 64
YOUTUBE_UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube.upload",
                  "https://www.googleapis.com/auth/youtube.readonly",
                  "https://www.googleapis.com/auth/yt-analytics.readonly"]   # [17.1] re-authorise once: python src\\uploader.py --reauth
ANALYTICS_ENABLED = True
ANALYTICS_DAYS = [3, 7]
ANALYTICS_MIN_SAMPLES = 25
PROFANITY_POLICY = "mask"           # [overhaul 16.5] "mask" (f***) in captions, titles, descriptions, TikTok captions; or "allow"
PROFANITY_WORDS = ["fuck", "fucking", "fucked", "fucker", "motherfucker", "shit", "shitting", "shitty", "bullshit", "bitch",
                   "bastard", "cunt", "dick", "dickhead", "asshole", "arse", "arsehole", "piss", "pissed", "wanker", "twat",
                   "bollocks", "prick", "slut", "whore"]
TITLE_REGENERATE_ONCE = True        # [16.7] one LLM retry before falling back to a generic phrase
TIKTOK_COVER_FROM_EXPRESSION = True # [16.8] cover timestamp = frame with the best expression score
TIKTOK_MAX_LATE_HOURS = 30          # [v3] a queued post older than this is expired, not posted days late
TIKTOK_CAPTION_MAX = 150
DISCORD_URL = ""                    # paste your invite link; it goes in descriptions/captions when set
LIVE_SCHEDULE_TEXT = "Live Thursday to Saturday and Monday, 8pm UK"
LIVE_SCHEDULE_SHORT = "Live Thu-Sat + Mon 8pm UK"

# --- Caption style (subtitle_builder.py) ---------------------------------------------------------
# Colours are ASS &HAABBGGRR. Captions sit inside the gameplay panel, above the bottom UI zone,
# on a translucent box so they stay readable on white canvases (brief s6).
SUBTITLE_STYLE = {
    "font_name": "Montserrat ExtraBold",   # auto-replaced by the family name of the font actually found in library\fonts
    "font_size": 64,
    "primary_colour": "&H00FFFFFF",        # words not yet spoken
    "highlight_colour": "&H0000D7FF",      # word being spoken
    "outline_colour": "&H8C000000",        # translucent caption box
    "back_colour": "&H00000000",
    "outline": 14,                         # box padding
    "shadow": 0,
    "bold": True,
    "words_per_group": 3,                  # [overhaul 10] ONE value: groups hold 2-4 words, 3 is the target
    "min_words_per_group": 2,
    "max_words_per_group": 4,
    "emphasis": True,                      # [16.4] one word per sentence: the one stretched or said loudest
    "emphasis_scale": 108,
    "emphasis_min_duration_ratio": 1.45,   # word duration vs the group mean
    "mask_profanity": True,
    "uppercase": False,                    # restrained, deadpan - set True for the shouty look
    "pop_animation": False,                # restrained - no scale-pop
    "bottom_margin_px": SAFE_BOTTOM_PX + 10,       # [overhaul 6] captions sit right above the 450 px dead zone, inside 450-850 px from the bottom
    "side_margin_px": 140,                 # [overhaul 16.3] was 110: SAFE_RIGHT_PX is 130, so lines could reach the button column
}

FREE_WHISPER_MODEL_AFTER_TRANSCRIPTION = True


# --- Clip bank: one Short EVERY day, never the same moment twice, even on days you did not stream -----------------------------
BANK_ENABLED = True                  # False = the old behaviour (schedule this run's clips straight into the next slots)
CLIP_BANK_FILE = os.path.join(CONFIG_DIR, "clip_bank.json")
BANK_SCHEDULE_HORIZON_DAYS = 3       # how many days ahead are kept scheduled on YouTube. Small on purpose: a great new stream can still jump the queue
BANK_FRESH_DAYS = 7                  # a banked clip loses no ranking value for this long ...
BANK_MAX_AGE_DAYS = 60               # ... then fades, and is dropped from the bank after this many days unposted
BANK_FLOOR_MULTIPLIER = 0.70         # the most an old clip's score can fade (x0.70)
BANK_OVERLAP_REJECT = 0.35           # a new candidate overlapping an already banked/scheduled/posted range of the SAME stream this much is a repeat
BANK_EVERGREEN_TYPES = ["insane_play", "stealth_stare", "silent_stare_reaction", "clutch_survival"]   # these fade at half speed: skill and reactions do not date
CLIPS_PER_HOUR_OF_STREAM = 1.5       # how many clips are rendered into the bank per hour of stream ...
CLIPS_PER_SOURCE_BANK_MIN = 3        # ... never fewer than this ...
CLIPS_PER_SOURCE_BANK_MAX = 8        # ... never more than this (a CAP: nothing is padded, every clip must still pass every check)


# --- [style] Visual-lane gates ---------------------------------------------------------------------------------------------------
# A hide-go-silent-stare-then-laugh clip is mostly silence, and an insane play is mostly gameplay. The speech-shaped gates (14 words, 55% speech,
# silence cut to 1.2 s, a gameplay panel that may not sit still for 8 s) would reject exactly those clips, so the clip types in VISUAL_CLIP_TYPES
# use these instead. Everything NOT listed here (never-clip, filler, face presence, loudness, black frames...) still applies to them.
VISUAL_GATES = {
    "MIN_WORDS_IN_CLIP": 3, "MIN_WORDS_PER_SECOND": 0.2, "MIN_SPEECH_COVERAGE": 0.10,
    "MAX_KEPT_SILENCE_SECONDS": 4.5,         # the silence before the reaction is the joke: keep up to this much of it
    "QC_MAX_SILENCE_RUN": 5.5,
    "MIN_MOTION_RATIO": 0.05, "MAX_STATIC_RUN_SECONDS": 14.0,     # hiding in a locker: the gameplay panel really is still
    "SCORING_HARD_MINIMUMS": {"hook": 7, "payoff": 7, "context_independence": 5},
    "MICRO_STORY_REQUIRED_FIELDS": ["setup", "payoff"],
}


def gate(name, clip_type=None):
    """The value of a gate constant for this clip type: the visual-lane override when the clip is a visual type, else the normal setting."""
    if clip_type in VISUAL_CLIP_TYPES and name in VISUAL_GATES:
        return VISUAL_GATES[name]
    return globals()[name]

TEST_SOURCE_MIN_MINUTES = 10         # a video in test_videos\\ counts as "the full-length stream" only if it is at least this long (clips the test run writes there are shorter)
