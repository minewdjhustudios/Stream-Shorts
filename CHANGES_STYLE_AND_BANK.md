# Shorts system: your style, a visual lane, and a clip bank (what changed and how to test it)

## 1. One Short every day, never reused (`src/clip_bank.py`)
* Every clip that passes every check goes into a persistent bank (`config/clip_bank.json`) instead of being scheduled in a burst. 3-8 clips per stream
  (1.5 per hour of stream, a CAP, nothing is padded).
* Every run (with or without a new stream) tops the schedule up: one clip per day (`UPLOAD_SLOTS = ["19:00"]`), 3 days ahead.
* Status only moves forward: banked -> scheduled -> posted/expired. A new candidate that overlaps an already banked/scheduled/posted moment of the same stream is dropped.
* Ranking = score x freshness (fades after 7 days, gone after 60; evergreen types fade half as fast) x variety (not the same type or stream as the last few) x your type bias.
* Empty bank = that day is skipped. Nothing beats a repeat. `python src\clip_bank.py --status | --list | --top-up`.
* `MOMENT_DEDUPE_VOD_MODE` is now `"link"`: the VOD's central moment may become a Short (the trailer for the flagship video).

## 2. Your signature moves (`config/style_profile.json`, `src/style_profile.py`)
* New clip types: `stealth_stare` (hide, go silent, stare at the camera, laugh), `insane_play`, `clutch_survival`, `scare_reaction`, `general_funny`.
* New signal `hush`: you go quiet AND still, then a laugh / burst / loud spike / facecam jump within 10 s. Without a release it does not fire.
* **Visual lane**: these types are judged on relaxed gates (`settings.VISUAL_GATES`): few words OK, silence kept up to 4.5 s, a still gameplay panel OK, expression judged
  anywhere in the clip, only setup + payoff required, and the cold-viewer test is skipped. Everything else (never-clip, filler, face, loudness, black frames) still applies.
* The prompt, judge and ranking read your style from the json. When the channel changes, edit the file. `python src\style_profile.py --suggest` proposes
  `type_bias` numbers from your measured YouTube retention (`--apply` writes them).


## Test runs choose their video: the test folder, or the latest YouTube stream (added)
Every test run now starts by checking YouTube **read-only** (finds the latest finished stream on the minewdjhu streams page and asks yt-dlp to *simulate* the
download, so it tells you the title, length, resolution and size it would fetch without downloading anything), looks in the test folder, then asks:

    [1] The video in the test folder   (default when there is one)
    [2] Download the latest stream from the YouTube page now

* The folder video is treated as THE video, like a downloaded one. If its length is within 2% of the latest YouTube stream it takes that stream's real id and title
  (so the stream's format, caches and titles behave exactly as in a real run). If not, it gets a private `test_<fingerprint>` id so it can never pick up another stream's cached transcript.
* Skip the question: `--source folder` or `--source download`. No keyboard attached = folder when there is a video. `--no-youtube-check` makes no network call at all.
* An explicit file (`--vod PATH` / `--recording PATH` on Shorts, a path or drag-and-drop on VOD) skips the question and never contacts YouTube.
* YouTube unreachable: option 1 still works; option 2 is refused with a plain message.

**Shorts:** the test folder is `test_videos\\` (put ONE full-length stream .mp4 in it; clips the test run writes there are ignored). Also `--test-file NAME`, `--any-age` (download an older latest stream).
The folder video goes through the SAME cleaning step as a download, on a copy (`downloads\\testsrc_*`): your original is never touched or deleted. Option 2 uses the production downloader
(`stream_watcher`), and afterwards offers to keep a copy in `test_videos\\` (hard link, no extra disk) so next time it can be option 1. `test_report.md` states where the video came from.


## The webcam can be anywhere (adaptive layout)
Both systems used to assume ONE fixed webcam rectangle (Shorts: top-left, VOD: bottom-right, and they disagreed). Move the camera and the Shorts run was refused
("face only in the expected spot in 8% of frames") or every crop aimed at the wrong place. Now, once per stream, in this order:
1. Your configured spot is tried first. If a face is in it, nothing changes.
2. Spots that worked on earlier streams (`layout_memory.json` / `state\webcam_layouts.json`) are tried next, so a camera you move back is recognised instantly.
3. Otherwise the WHOLE frame is searched (`layout_finder.py`, identical in both projects): faces are found in 16 sampled frames, clustered, and the stable one is your webcam.
   A second face somewhere else (a guest) is ignored, and a camera that MOVES mid-stream gets a separate position for each part of the stream.
4. Only if no stable face exists anywhere is it reported as "no webcam" (VOD: webcam punch-ins and split screens are switched off for that run instead of zooming into an empty
   corner; Shorts: the stream is refused with the reason).
The log, `test_report.md` (Shorts) and the run's fallbacks (VOD) say `AUTO-ADAPTED` / the position found. `facecam_region.json` is never overwritten; to make a new position the default run `facecam_calibrator.py --auto`.
Small videos: frames under 1280 px wide are enlarged before detecting, and anything under 720p is flagged. VOD crops are now converted to each video's own pixels (before, a 640x360 file was
cropped at pixel 1520, outside the frame). The test-source question now shows the folder video's resolution and warns when it is low, comparing it with what YouTube offers.
Switch off with `LAYOUT_AUTO_ADAPT = False` (Shorts).

## Test it (SAME pipeline as production: `produce_clips`)
    python src\test_pipeline_full.py --recording "D:\Recordings\stream.mkv" --webcam "D:\Recordings\webcam.mkv" --bank-days 7
It now (a) prints the style profile + bank settings up front, (b) marks visual-lane clips in `test_report.md`, (c) ends with a CLIP BANK DRY RUN: the real bank code on a
throwaway file, 7 days with no new stream, which clip goes out each day, and a reuse check. Written to `test_videos\bank_plan.md`. Uploads nothing; your real bank is untouched.
Use `--known 12:34,45:10` with the timestamps of your real stare/insane-play moments to see whether the hush signal and the selector found them.

## Automated tests
    python -m pytest tests          (77 tests; `tests\test_clip_bank.py` covers the bank, gates, hush signal and that the harness wiring is present; `tests\test_test_source.py` covers the YouTube check, the two-option question and the folder/download paths)

`tests\test_webcam_layout.py` covers the webcam search, remembered spots, per-resolution crops and the full pipeline with no webcam / a moved webcam.

## Not done / be aware
* The hush detector is tuned on synthetic data (198/200 random trials). Calibrate on your real footage with `--known`; the knobs are `drop_db`, `min_hush`, `release_window` in `signals.hush_release`.
* The judge and cold-viewer steps are text-only; for visual types they rely on the model's own written story plus the deterministic evidence. Enable the vision role if you want it to look.
* Nothing was run against YouTube/Ollama/Whisper here.

* The webcam search was tested with stand-in face detectors on synthetic video (a bright box). Your real detector (Haar on VOD, the Shorts face tracker) is untested on your footage; a 640x360 video may still be too small for it to find a face. Use a 1080p test video.
