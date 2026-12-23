# SKY-Piano: notes and hands on a third dataset (branch `KeyWise-SKY`)

Goal: the paper-1 note experiments (KeyWise, unchanged recipe) and the KeyWise-H hand /
finger experiments on SKY-Piano, run by one restartable runner. SKY-Piano is the first
dataset whose finger labels come from motion capture rather than from MediaPipe, so it is
the independent test of the hand model. Branch `KeyWise-SKY` = `KeyWise-R3` (a25829a) +
this work. SKY results go to paper 2 / reports, not into paper 1.

Rules kept from paper 1 (anything else is a new, named variant, never "KeyWise"):
4-corner homography to a 1408x112 strip, 88 tiles, 30 fps labels, the vam_full recipe,
checkpoint = best valid onset F1, thresholds from valid (`full_f1`), test never used for
a choice, 3 seeds, all runs reported, Wilcoxon + Holm + bootstrap (`paper/compare_runs.py`).
Video only: audio, mocap (`hand.csv`, `body.csv`) and fingering are never model inputs.
SKY gives no keyboard corners: we set them ourselves (as for R3) and say so.

## 1. The dataset

SKY-Piano (arXiv 2607.27296, ISMIR 2026), Hugging Face `SKY-Piano/SKY-Piano` (gated),
CC BY-NC-ND 4.0 + research permission: code, predictions and benchmark numbers may be
published; **no SKY file, frame, landmark file or picture goes into this repository**.

* Server copy: `/raid_storage/data_achatzigiannis/Sky_piano` (downloaded 2026-11-18 as card
  v0.3.5). `HF_HOME=/raid_storage/data_achatzigiannis/.hf_cache` must be exported BEFORE
  `hf auth login` (the token is stored under it).
* Layout: `data/P<id>/<task>/<piece>/r<n>/` = one performance clip: `top.mp4` (+ `left`,
  `right`, `right_low`), `midi.mid`, `audio.wav`, `hand.csv` (mocap markers, 120 fps),
  `hand_suspect_mask.csv`, `body.csv`, `fingering.csv(.gz)`; `data/P<id>/takes/` = whole
  takes (MIDI/audio/mocap, no fingering; ignored); `metadata/performances.csv`,
  `participants.csv`, `pieces.csv`, `takes.csv`.
* Piano: Yamaha Disklavier DC7X ENPRO (velocity, pedals). Audio, MIDI and mocap share one
  clock; the video does not (see sync).
* **Version trap.** Card v0.3.16: "From 0.3.16 the MIDI of the 2024 sessions carries the
  played timing: earlier versions held it ... note-ons quantized to a 125 ms grid". Our
  copy is v0.3.5, so 240523 / 240828 are probably quantised: checked by `sky_audit`
  (R125); if so, those files are downloaded again before any onset is scored. v0.3.16 also
  adds `metadata/videos.csv` (`video_offset_s`: MIDI time = clip time + offset, empty
  where not measured) and `fingering_human.csv.gz` (hand-labelled: P04 Clementi Op.36
  No.1 r1, P06 Schubert Op.90 No.4 r1, P07 Mozart K.545 r1).
* Fingering: one row per MIDI note (onset, offset, pitch, velocity, hand, finger, tier,
  ambiguity, candidates, confidence). Tiers: A geometric, B press-depth refined, C BiLSTM
  fill. Labels = tiers A+B; tier C and the human labels are reported separately. What
  L / R and the finger numbers mean is not written down: `sky_audit` tests it on the data.

**Top view per session** (one or two frames per player, checked by eye 2026-11-18 and
again 2026-12-09 at full resolution):

| session | players | clips | top.mp4 | usable |
|---|---|---|---|---|
| 220819 | P01, P02, P08, P09 | 186 | normal view: player below, A0 at the left | yes |
| 221112 | P10-P13, P15-P17, P19 | 261 | a portrait fisheye camera on the music stand facing the player and the room (pillar-boxed 1920x1080) | **no** |
| 240523 | P08 (free pieces) | 10 (whole takes, 9 with top video) | normal view, warm light, narrower keyboard | yes |
| 240828 | P03-P07 | 558 | turned 180 deg like R3: player above, A0 at the RIGHT (the lone black key A#0 is at the image's right end) | yes, `orientation: rot180` |

* All 88 keys are inside the frame in every usable session; the keyboard spans about
  1660 px (220819), 1430 px (240523) and 1510 px (240828) of the 1920.
* Camera per player: by eye (2026-12-09) the 220819 keyboard seemed to sit 10-25 px
  differently from player to player; the corner detector (2026-12-10) puts P01, P02, P08
  and P09 within ~3 px of each other (the strip behind the black keys is visible for some
  players only, which misled the eye), and P04 / P06 / P07 of 240828 within ~2.5 px.
  Corners are still set per camera set-up = session x player (`sky_group`): it costs
  nothing and absorbs small moves.
* The automatic face mosaic sometimes lands on the keys (seen in 220819 P01, P09 and
  240523 P08, where a third of the keyboard is hidden). Such clips are found with a rule
  fixed before any scoring (phase D) and left out.
* fps: 567 clips at 59.94, 261 at 29.97, 186 at 30.0 (survey of 2026-11-18); the groups
  look like 240523+240828 / 221112 / 220819 -- checked per clip by `sky_audit`.
* Video covers the MIDI: video length minus last note end, median 0.86 s (min -0.03 s).

### Audit of the v0.3.5 copy (`sky_audit`, 2026-12-10)

* Copy = card "version 0.3.5", one download commit (`043fbd896a95`, 11,247 files); no
  `metadata/videos.csv`, no human fingering.
* 1,111 performances: 1,101 clip folders + the 10 free pieces of 240523 (P08), which are
  stored as whole takes (`data/P08/takes/240523_*`; the first audit missed them, fixed).
* top.mp4: all 1920x1080 H.264 (avc1, High), constant frame rate: 220819 30.0 fps,
  221112 29.97, 240828 59.94. Every video covers its MIDI (video end - last note end:
  min -0.03, median ~1.0, max 4.8 s). Not HEVC, so no decord memory problem; the cache
  still uses the OpenCV reader (`data.cache_reader: cv2`).
* Usable top video (220819 + 240828; 240523 to add): 178.7 min. Per player:
  P01 1.9 min (24 clips, technique2 only), P02 10.7, P08 2.7, P09 8.2 (220819: 23.5 min,
  technique clips only; 28 of its 214 clips have no top video); P03 30.0, P04 28.4,
  P05 40.1, P06 24.4, P07 32.2 (240828: 155 min, incl. the 39 graded pieces).
* **MIDI of 240828 and 240523 IS QUANTISED** (performances and takes): R125 median 1.00,
  554 of 559 clips > 0.9, every onset on one 125 ms grid; 98 % of the notes share their
  onset with another note (played sessions: 15 %). Note-offs are not on the grid. The
  fingering rows carry the same onsets (0 ms from the MIDI), so they are quantised too.
  220819 / 221112 are played timing (R125 ~0.12). -> no onset can be scored on 240828
  with this copy (error up to 62.5 ms): v0.3.16 needed.
* MIDI facts: one track, 220 ticks/beat at 120 bpm (1 tick = 2.27 ms); pitch 21-108;
  velocity 1-118; CC64 sustain, CC67 soft, CC66 sostenuto (16 events) -> pedals ignored
  as for R3; 75-87 % of note-offs fall while the sustain pedal is down, so note-off = key
  release (like PianoVAM's `key_offset`); 280 re-strikes in ~112,000 notes.
* Fingering: exactly one row per MIDI note in all 1,101 files (both directions 100 %).
  `hand` L = left hand (median pitch 52 vs 70; left lower in 1,035 of 1,053 clips with
  both hands). `finger` 1 = thumb ... 5 = little finger: in one-hand chords (tiers A+B)
  the higher key has the higher number in the right hand 18,663 times vs 9, the lower
  number in the left hand 17,910 vs 6. Tiers A+B per usable player: P01 84 %, P02 73 %,
  P03 85 %, P04 89 %, P05 90 %, P06 90 %, P07 93 %, P08 87 %, P09 76 % (221112: 4-75 %).
* No `video_offset_s` in this copy (arrives with v0.3.16).

### v0.3.5 -> v0.3.16 (`sky_release compare`, 2026-12-10)

v0.3.16 = commit `0af1c2bf6d3e` (43.3 GB, 17,443 files). Changed: **every top.mp4** of
220819 / 240523 / 240828 (the card now says top.mp4 is "not masked", no face in view:
the mosaic on the keys should be gone); the 261 top.mp4 of 221112 are removed; the MIDI of
the 2024 sessions (played timing; 701 files with the takes; 220819 / 221112 unchanged);
every CSV under `data/` is now `.csv.gz`; new `fingering_human.csv.gz` (3 performances)
and `metadata/videos.csv` (`path, view, video_offset_s, method`: the MIDI time shown by
the clip's first frame, measured from the clip's audio against `audio.wav`; empty where
no measurement held); 5 metadata files changed; side videos, audio and mocap also changed.
Fetched: only `sky_release.KEYWISE_FILES` (card, metadata, top.mp4, MIDI, fingering;
~4.2 GB) into `/raid_storage/data_achatzigiannis/Sky_piano_v0316`, checked file by file
against the release. The v0.3.5 copy stays as it is and is not used for any score.

### v0.3.16 checked (audit + local checks on the PC, 2026-12-10)

* MIDI of 240828 now played timing (R125 median 0.11, as 2022). The one clip at 0.92
  (`P04/technique2/octave_repeat_moderate/r1`, 32 notes) is repeated octaves in a steady
  rhythm, not quantisation. Restrikes 0, chords sharing an onset 10 %.
* top.mp4: same lengths and fps as v0.3.5; files ~30 % smaller (P01-P09 5.6 -> 4.0 GB,
  2.2-4.3 Mbit/s) but **as sharp at 1:1** (old/new frames of P02, P04, P08 compared)
  and **the mosaic is gone** (it covered keys in the old P02 frame).
* `video_offset_s` (top view; `videos.csv` columns `release_path, view, video_offset_s,
  method`, views `Top/Left/Right/RightLow`): **240828 all 558 measured, -0.37 ... -0.08 s,
  median ~ -0.135 s** (so on the video every note comes ~135 ms LATER than in the MIDI;
  method `audio` 414, `model` 144); 220819 median ~0 (-0.21 ... +0.08), 240523 median 0.02
  (one take +1.34 s). **29 clips not measured, all of train players** (220819 28, 240523 1)
  -> left out (`sky_require_offset`). Valid and test: every clip measured.
* Sign checked without labels or models (key motion in the video vs the MIDI onsets, the 3
  human-fingered pieces): motion lines up at a NEGATIVE offset near the card's in all three
  (P04 -0.133 vs card -0.102; P06 -0.200 vs -0.131; P07 -0.066 vs -0.112), offset 0 and
  the opposite sign fit clearly worse -> the card's rule "MIDI time = clip time + offset"
  holds. But with the card's offsets the key motion peaks at +1..+2 frames (P04), +4..+5
  (P06), -3..-4 (P07) around the note-on: a spread of ~130 ms that may mean per-clip
  offset errors of ~50-80 ms (crude measure: rough keyboard ends, hands' own motion).
  -> phase D checks every clip with the landmarks (`hands.alignment_curve`) before any
  50 ms score is trusted.
* Automatic vs human fingering (2,269 notes of the 3 test pieces, same notes and order):
  hand 99.7 %; hand + finger **tier A 88.0 %, tier B 53.8 %, tier C 59.0 %** (A+B 81.3 %,
  all 79.4 %; per piece 86.7 / 74.8 / 77.9 %). 419 of 447 finger disagreements are one
  finger apart. Even at confidence >= 0.99 (54 % of notes) only 90.6 %: the card's "94.5 %
  strict precision at 94 % coverage" is not reproduced with these files. -> the automatic
  finger labels are a noisy reference; hands are reliable. These human labels are in
  TEST, so they are not used to choose anything (e.g. which tiers count as labels):
  tiers A+B stay the pre-declared labels and every finger result is also given per tier
  (A, B, C) and on the human labels.

### Decisions (user, 2026-12-10, before any SKY result)

* Data: v0.3.16 (`Sky_piano_v0316`).
* Split by player (no player in two parts): **test P04, P06, P07** (240828, ~85 min, with
  the 3 human-labelled pieces); **valid P03** (240828, ~30 min: same camera as test, other
  player); **train P01, P02, P05, P08, P09** (P05 of 240828, 220819, and P08's 240523 free
  pieces; ~80 min). 221112 is not used (no keyboard view; no top.mp4 in v0.3.16).
* Hand labels: tiers A+B; tier C reported separately; the human labels separately.
* Corner-jitter level: chosen on the valid player P03 (best hand + finger, zero-shot) and
  all levels reported on test. This replaces "the test also picks the corner-jitter level"
  of the pre-registered criterion, so that no choice is made on test; the rest stays:
  zero-shot hand >= 98 % AND hand + finger at least 5 points above At Your Fingertips
  (test, tiers A+B).
* (2026-12-10, later) The same criterion is ALSO reported on the 2,269 human-labelled
  notes (P04 / P06 / P07), side by side with tiers A+B. Report only: human labels are
  test data and decide nothing.
* (2026-12-11, before any leave-one-player-out result) **Both protocols** are run: the
  split above AND leave-one-player-out (LOPO) over the five 240828 professionals, the folds
  of the SKY paper's only experiment ("5-fold leave-one-pianist-out", Professional cohort).
  Fold Pk: **test Pk, valid = the next player** (P03 -> P04 -> P05 -> P06 -> P07 -> P03),
  **train = the other seven** (P01, P02, P08, P09 + three of P03-P07). Every player is test
  once and valid once; valid always shares the test player's camera, as P03 does above.
  Clips per player: P01 22, P02 75, P03 116, P04 113, P05 110, P06 103, P07 116, P08 33,
  P09 36 (724). Configs `configs/sky_lopo_p0k.yaml` (+ `_ft`); jobs: part 7.

## 2. Plan (gates = stop and decide with the user)

| phase | what | where | gate |
|---|---|---|---|
| A | audit: version / quantisation, counts, minutes per player, fps / codec, MIDI facts, fingering vs MIDI, L/R and finger meaning, tiers, sync file | server, CPU | **1**: facts + the split (by player; P04/P06/P07's human-labelled pieces in test) |
| B | `data.format: skypiano` loader, `configs/sky.yaml`, fingering -> hand labels, landmark layout, per-recording native fps in the hand code, tests | PC | commit / pull |
| C | corners: export one median picture per session x player, **automatic corner detection**, check / fix by hand in `scripts/corner_tool.html`, `corners.py refine`, per-octave check | server + PC | **2** |
| D | strip cache (cv2), alignment, MediaPipe landmarks, mosaic rule, tag convention vs mocap, sync | server | **3** |
| E | `scripts/sky_all.sh` runner + `scripts/preflight_sky.sh`, dry run on the PC | PC | **4**: job list + time |
| F | results, reports, cross-links | PC | |

Corners (phase C): SKY has no corners, so a detector proposes them and the user only
corrects (`corners.detect_corners`, no labels, a geometric model of the 88-key keyboard,
not a trained network): (1) the black keys = dark, tall, solid blobs on one row (only
short dark runs per image row, so a dark fallboard cannot join them); (2) numbered by the
2-3 pattern from pairs one octave apart (real black keys are NOT where the model grid
draws them: C#/D# and F#/A# sit 0.12-0.17 white keys outward), then a gentle curve for
the perspective; (3) of the possible octaves, the one whose strip ends ON the keyboard's
ends (bright key inside, dark end block outside) -- with one end hidden the pattern also
fits an octave off (seen on a 240523 frame); (4) back = black keys' back ends, front =
the white keys' front edge, black-key length free (SKY's end at 0.68 of the strip, the
model's 0.62); (5) left-right from the 51 white-key gaps at two heights (exactly k/52 on
every piano) and the 15 gaps without a black key (B-C, E-F) near the key backs, three
rounds. Its verdict: black keys found, gaps found, end contrast, and the offset of the
gaps per octave after the fit (the check a person makes). On the real pictures (3 median
pictures of 240828, 5 single frames of 220819 / 240523): per-octave offset <= 0.018 white
keys (~0.5 px of the strip) on all 8, all 36 black keys on the medians; frames with many
hands are flagged. `corners.py export` (SKY config) writes one median picture per camera
set-up + the detector's corners (`sessions.json`, `detected_corners.json`); the tool
(`scripts/corner_tool.html`) starts every picture from the detector's corners (dashed
white), shows its first guess (dashed orange) and its verdict, and lists the pictures it
is unsure about first; the user corrects and downloads `sky_corners_hand.json`;
`corners.py refine` (SKY gap rows) lines them up -> `configs/sky_corners.json`.

**First experiment = SKE3** (after C and D): the paper's PianoVAM checkpoints
(`runs/vam_full_s2`, `_s3`) zero-shot on SKY, evaluation only (no training, ~1 GPU hour):
it runs the whole chain (corners, cache, labels with offsets, scoring) on a known model.
Checks before any number is trusted, fixed now:
1. corners: per-octave check of every camera set-up (the R3 lesson: a one-key shift is
   invisible to `check_alignment`); after SKE3, `offset_scan` must find best key shift 0
   on every clip (else the corners are wrong, not the model);
2. sync: card offsets are the labels (no correction, no clip removed); 50 and 100 ms are
   always both reported. CHANGED 2026-12-10, after the phase-D data check and before any
   SKY model result: the per-clip rule "clips > 33 ms from the reference are listed and
   results given without them" is dropped -- the model-free measure cannot judge single
   SKY clips (it flagged 333 of 724, see phase D below). Instead, a model-based timing
   check: `offset_scan` on the SKE3 test outputs (per-clip best lag and drift, reported,
   never used for a choice), and one named calibration variant, SKE3c = SKE3b + one onset
   time shift tuned on SKY valid (P03) only (`TIMING=1`), reported next to SKE3a/b;
3. no choice on test: checkpoints, thresholds and any calibration from valid (P03) only;
   all seeds reported;
4. one job at a time on the server (training never next to an evaluation).
Then the trainings: SKE4 (fine-tune from vam_full_s2/s3, expected best with ~80 min of
training video), SKE1 (from scratch, 3 seeds), R3 zero-shot (SKR3), hands.

Hand code with mixed fps: `hands.project_skeleton` maps label frame k to native frame
`round(k * native_fps / fps)` with ONE `hands.native_fps` per config (60 for PianoVAM).
SKY needs the fps of each video (59.94 vs 60 alone drifts ~60 ms per minute): phase B.

## 3. Runbook (GPU server)

```bash
# 0. code + environment (every new SSH login: the activate line)
cd ~/tivit_vam_v2_repo/vision_transcription && git fetch && git checkout KeyWise-SKY && git pull
source .venv/bin/activate
python -m pytest tests/test_sky_audit.py -q             # 3 passed

# A. audit (read-only, CPU, a few minutes; nothing in the dataset is changed)
R=/raid_storage/data_achatzigiannis/Sky_piano
mkdir -p results/sky_audit
python -m pianovam_vision.sky_audit --root $R --out results/sky_audit --workers 8 \
    > results/sky_audit/audit.txt 2>&1; cat results/sky_audit/audit.txt

# A2. what differs between our copy and a newer release: Hugging Face's file list with
#     hashes vs the hashes our download stored; NO data file is downloaded (only the
#     public dataset card). The token lives in .hf_cache (WITH the dot), not in the
#     HF_HOME of ~/.bashrc.
export HF_HOME=/raid_storage/data_achatzigiannis/.hf_cache
mkdir -p results/sky_release
python -m pianovam_vision.sky_release compare --root $R --revision v0.3.16 --out results/sky_release \
    > results/sky_release/compare.txt 2>&1; cat results/sky_release/compare.txt

# A3. fetch what KeyWise needs of v0.3.16 into a NEW folder (~4.2 GB), checked against the
#     release file by file; refuses a folder that holds another release. Dry run first.
R16=/raid_storage/data_achatzigiannis/Sky_piano_v0316
python -m pianovam_vision.sky_release download --root $R16 --revision v0.3.16 --out results/sky_release_v0316 --dry_run
nohup python -m pianovam_vision.sky_release download --root $R16 --revision v0.3.16 \
    --out results/sky_release_v0316 > logs/sky_download.log 2>&1 &
tail -f logs/sky_download.log                           # until "VERDICT: ... download complete"

# A4. the audit again, on v0.3.16 (quantisation gone? offsets, human labels, bitrate)
mkdir -p results/sky_audit_v0316
python -m pianovam_vision.sky_audit --root $R16 --out results/sky_audit_v0316 --workers 8 \
    > results/sky_audit_v0316/audit.txt 2>&1; cat results/sky_audit_v0316/audit.txt

# B. the loader on the real data (no GPU): counts per split, clips left out and why,
#    label shifts per split; corners "NOT SET" until phase C. Whole test suite first.
python -m pytest tests -q
python -m pianovam_vision.check_data --config configs/sky.yaml

# C. keyboard corners (CPU, ~2 min): one median picture per camera set-up (10) + the
#    detector's corners; then on the PC: the tool, refine, check (GATE 2)
python -m pianovam_vision.corners export --config configs/sky.yaml --out ~/sky_corner_frames
#    PC: copy ~/sky_corner_frames, open scripts/corner_tool.html, choose the folder, check /
#    correct every picture (Enter = done), download sky_corners_hand.json; then
python -m pianovam_vision.corners refine --frames <the copied folder>     --corners sky_corners_hand.json --out configs/sky_corners.json
#    DONE 2026-12-10 (GATE 2 passed): detector OK on 10/10 set-ups; the user accepted all 10
#    in the tool unchanged (configs/sky_corners_hand.json); refine moved them <= 1.7 px
#    (configs/sky_corners.json, used by configs/sky.yaml). Checked three ways: the
#    detector's verdict; every white-key gap measured against the grid (102/102 found per
#    set-up, worst gap 1.0-1.5 px of the strip = 0.04-0.06 white keys, no octave block off
#    by more than 0.018); the strips at 4x at the A0 end, the middle and the C8 end.

# D1. strip cache (CPU, background; OpenCV reader; JPEG quality 90 as PianoVAM's cache)
CONFIGS=configs/sky.yaml GB_PER_CACHE=30 bash scripts/build_caches.sh 8
tail -f logs/build_caches.log                           # until "all caches done", 0 failed
python -m pianovam_vision.build_cache --config configs/sky.yaml --check
# D2. geometry on every clip, from the cache (black-key fit of A0 / C8 ends)
python -m pianovam_vision.check_alignment --config configs/sky.yaml --csv results/alignment_sky.csv     > results/alignment_sky.txt 2>&1; tail -n 12 results/alignment_sky.txt
# D3. sync without a model: key motion around the labelled onsets, per clip, against a
#     dataset known to be in sync (PianoVAM valid, its cache); flagged = > 33 ms from it
python -m pianovam_vision.motion_sync --config configs/vam_full.yaml --splits valid     --csv results/motion_sync_vam_valid.csv > results/motion_sync_vam_valid.txt 2>&1
python -m pianovam_vision.motion_sync --config configs/sky.yaml --reference results/motion_sync_vam_valid.csv     --csv results/motion_sync_sky.csv --flag_out results/motion_sync_sky_flagged.txt     > results/motion_sync_sky.txt 2>&1
# D4. pictures with the labels drawn (valid / train clips only): fingers on the marked keys?
python -m pianovam_vision.preview --config configs/sky.yaml --record_time P03_graded_bach_minuet_g_r1     --snap_to_onset --time 20 --out_dir preview/sky
#    DONE 2026-12-10 (notes part of GATE 3 passed):
#    D1 cache: all 724 clips (check: train+valid 392 cached, 0 undecodable; the 332 test
#       clips were all read by D3, none skipped).
#    D2 geometry: 724/724 OK; worst-end error median 0.04, 95th pct 0.10, max 0.17 white
#       keys (a model column is 0.59); no clip at the search limit.
#    D3 sync, model-free: PianoVAM valid (9 recordings) median lag -8.8 ms, but 2 of its 9
#       at -105 / +75 ms with thousands of notes -> the measure itself can be 3 frames off.
#       SKY: median -34 ms in every split, set-up (220819 at 30 fps and 240828 at 59.94),
#       offset method and player -> SKY's key motion comes ~25 ms (under one frame) earlier
#       before the label than PianoVAM's; on clear peaks (contrast >= 3, 476 clips) -34 ms
#       [IQR -47, -18]. Per clip it is noise: 84 clips |lag| > 150 ms (repeated notes,
#       octave repeats: the profile has a peak every repetition), the two rounds of the
#       same exercise agree only weakly (r = 0.29), dense pedalled pieces (contrast ~1)
#       scatter both ways, no link to the card offset (r = -0.05). 333 clips flagged by
#       the 33 ms rule = the measure's noise + the -25 ms shift, not a list of bad clips:
#       the rule is replaced (section 2, check 2). Causes of the -25 ms that a model will
#       tell apart: a constant bias of the audio-based offsets (camera audio latency) or
#       a different motion-to-onset delay of these players; SKE3c / offset_scan measure it.
#    D4 pictures (P03 valid, P05 train): the fingers are on the marked keys (P03 left
#       pinky on G2; P05 left hand on F#3 + G#3, right thumb on C4).

# E. FIRST EXPERIMENT, SKE3: PianoVAM checkpoints zero-shot on SKY (evaluation only, GPU;
#    nothing else on the GPU). b = thresholds from SKY valid (computes the valid + test
#    outputs once, kept in rolls/); then a = PianoVAM's thresholds and c = b + one time
#    shift tuned on SKY valid reuse those outputs (copy of rolls/, CPU only).
for s in 2 3; do
  DATA_CONFIG=configs/sky.yaml \
    bash scripts/evaluate_run.sh SKE3b_s$s configs/vam_full.yaml runs/vam_full_s$s/best.pt full_f1
done
#    after both are done:
for s in 2 3; do
  cp -r rolls/SKE3b_s$s rolls/SKE3a_s$s; cp -r rolls/SKE3b_s$s rolls/SKE3c_s$s
  DATA_CONFIG=configs/sky.yaml THRESHOLDS_FROM=results/E1s${s}_vam_full_calibrate.txt \
    bash scripts/evaluate_run.sh SKE3a_s$s configs/vam_full.yaml runs/vam_full_s$s/best.pt full_f1
  DATA_CONFIG=configs/sky.yaml TIMING=1 TIMING_GRID=-0.10:0.10:0.01 \
    bash scripts/evaluate_run.sh SKE3c_s$s configs/vam_full.yaml runs/vam_full_s$s/best.pt full_f1
done
#    then the time / pitch scan of the test outputs (CPU): best key shift must be 0
for r in SKE3b_s2 SKE3b_s3; do
  python -m pianovam_vision.offset_scan --config configs/sky.yaml --split test --pred out/${r}_test \
      --csv results/${r}_offsets.csv > results/${r}_offsets.txt 2>&1
done
#    DONE 2026-12-10: results in section 4.

# F. EVERYTHING ELSE, by one runner (phase E; GATE 4 = the user's OK on the job list and
#    the time). Jobs: scripts/jobs_sky.txt. First the readiness check (foreground or nohup,
#    ~15 min: tests, data, cache, inputs of every job, ONE training epoch on the GPU that
#    measures the time per epoch):
nohup bash scripts/preflight_sky.sh > logs/preflight_sky.txt 2>&1 &
tail -f logs/preflight_sky.txt                          # until VERDICT: READY / NOT READY
bash scripts/sky_all.sh dry                             # the job list, inputs, time left
bash scripts/sky_all.sh start                           # in the background; PuTTY can close
bash scripts/sky_all.sh status                          # done / running (epoch k of n) / next
tail -f logs/sky_all.log
bash scripts/sky_all.sh stop                            # runner + the running job
#    A failure stops everything: cat logs/sky_all.FAILED (job, reason, last 40 lines);
#    fix it, then `start` again (finished jobs skipped, a training resumes from last.pt).
#    At the end: cat logs/sky_all.DONE (every job, hours, On@50 / On@100 per run).
#    Tested without GPU or data (stub jobs): bash tests/sky_all_test.sh (PC: Git Bash;
#    server: inside pytest, tests/test_sky_all.py).

# G. THE V2N BASELINE ON OUR SPLIT (user, 2026-12-11: run V2N's public code). V2N's own code
#    (github.com/yonghyunk1m/V2N, MIT, pinned at a6408c4, 2026-11-14) in its own venv
#    (~/venvs/v2n, same torch build as ours); our code only writes SKY in its input layout
#    from OUR loader (pianovam_vision/sky_v2n.py) and scores its MIDI with our metric code.
#    Data folder + runs next to the SKY data (v2n_sky, v2n_runs); nothing is committed.
bash scripts/v2n_sky.sh setup                           # once: code, venv, checkpoint, GPU facts
bash scripts/v2n_sky.sh data                            # data folder + check against our loader
nohup bash scripts/v2n_sky.sh preprocess > logs/v2n_preprocess.log 2>&1 &   # V2N's own HDF5
bash scripts/v2n_sky.sh preview                         # crops -> ~/v2n_preview (PC: GATE V1)
touch logs/v2n_crops.ok                                 # only after the crops were checked
#    2026-12-11: the first smoke (in the runner) stopped at once: V2N's train.py passes
#    warmup_ratio, removed in transformers 5.2; pip had installed 5.20.2 (V2N asks only
#    >=4.40). setup now pins transformers 4.57.x + accelerate 1.10.x and ends with `env`
#    (V2N's own TrainingArguments built from its config). The smoke left the runner.
#    2026-12-12: the preflight's smoke stopped at the first training batch: V2N's
#    data/augment.py is written for AlbumentationsX (Compose(..., telemetry=False)), but its
#    requirements say "albumentations", and pip took the archived albumentations 2.0.8 (no
#    such argument). setup now installs V2N's list with three lines changed: transformers
#    4.57.x, accelerate 1.10.x, albumentationsx 2.0.x (the AlbumentationsX of the time of
#    transformers 4.57: V2N needs transformers < 5.2 = before 2026-02-16; 2.0.x runs on our
#    Python 3.10, and every argument V2N's augment.py passes exists in it; AGPL-3.0, used,
#    not shipped). Its telemetry is off (ALBUMENTATIONS_NO_TELEMETRY=1). `env` now also reads
#    every V2N file, imports its modules and runs its train / val / test augmentations;
#    `check-data` runs V2N's dataset class on our split and each fold; the smoke also runs
#    the released checkpoint (= the zeroshot jobs). Nothing had trained; no result changed.
#    2026-12-12, next preflight (sections 1-4 and the KeyWise steps passed; V2N's dataset class
#    read our split and all 5 folds): V2N's training crashed at step 2 inside PyTorch's
#    compiler. V2N's config compiles the model (torch_compile: true); its velocity loss calls
#    .item() (criterions/multitask.py:147), the value changes every batch, PyTorch compiles
#    again, and torch 2.6 fails there ("SpeculationLog diverged", a PyTorch bug). Now
#    TORCHDYNAMO_SUPPRESS_ERRORS=1 (read by torch 2.6, checked in its source): a piece the
#    compiler cannot handle runs uncompiled -- the same maths, compiling only changes the
#    speed; not a recipe change -- and is not compiled again; the rest stays compiled. `env`
#    checks it is on; the smoke lists those pieces ("compiler:" lines) and has a new step 2:
#    a short training whose segment count is not a multiple of 16, past the end of epoch 1,
#    because V2N keeps the smaller last batch of each epoch (P03 fold: 11305 x 16 + 2) and the
#    long run compiles again there, every ~11k steps, which 400 steps never reach. A failed
#    V2N step now also shows its error lines. Nothing had trained; no result changed.

# H. EVERYTHING LEFT, CHECKED FIRST (user, 2026-12-11: both protocols, one queue for weeks).
#    Part 6 (V2N on our split) + part 7 (leave-one-player-out: KeyWise and V2N on 5 folds).
bash scripts/v2n_sky.sh setup 2>&1 | tee logs/v2n_setup2.txt   # the version pin + env check
bash scripts/v2n_sky.sh data-lopo                       # the same clips, split = player
nohup bash scripts/v2n_sky.sh preprocess-lopo > logs/v2n_preprocess_lopo.log 2>&1 &
#    ends with `same`: by-player crops = the crops checked by eye (gate V1 carries over)
nohup bash scripts/preflight_v2n_lopo.sh > logs/preflight_v2n_lopo.txt 2>&1 &
#    ~1-1.5 h: SKY checks, the folds, V2N env + data, disk, then on the GPU with the jobs'
#    own code: V2N smoke on our split and on fold P03 (400 steps, an epoch end, a restart
#    that must resume, predict with the trained checkpoint, our scoring, predict + scoring with the
#    released checkpoint; measures one V2N training), a KeyWise epoch + full evaluation on
#    fold P03 (calibrate P04, score P03); time of all jobs left. Each GPU step runs even
#    when another failed (one preflight shows every problem). VERDICT: READY / NOT READY.
touch logs/v2n_train.ok                                 # gate V2: the V2N time accepted
bash scripts/sky_all.sh start                           # then status / tail -f logs/sky_all.log
#    2026-12-12 (user: "I accept the time for the queue"): run instead as
#    START_IF_READY=96 nohup bash scripts/preflight_v2n_lopo.sh > logs/preflight_v2n_lopo.txt 2>&1 &
#    = on READY with at most 96 h (4 days) per V2N training it does the two lines above itself.

# I. PART 8 (valid-calibrated variants, section 4), ONLY after the runner has finished every
#    job of parts 1-7 (status: every job done, runner not running): a pull while it runs could
#    change a script under a running job. About 4-5 h (no training).
git pull
python -m pytest tests/test_v2n_calibrate.py tests/test_sky_all.py tests/test_sky_lopo.py -q
bash scripts/sky_all.sh dry                             # part 8 to do, every input there
bash scripts/sky_all.sh start                           # then status / tail -f logs/sky_all.log

# J. PARTS 9 + 10 (2026-12-23; section 4): the threshold diagnosis (CPU, ~30 min) and the
#    hands on SKY (MediaPipe ~1.5 h on CPU, 6 short hand trainings ~1 h, evaluation minutes).
#    The runner is stopped (all of part 8 done), so the pull is safe.
git pull
python -m pytest tests/test_testgrid.py tests/test_sky_hands.py tests/test_sky_all.py tests/test_extract_landmarks.py -q
bash scripts/sky_hands.sh check                         # MediaPipe venv, landmarks so far, hand models
bash scripts/sky_all.sh dry                             # parts 9 + 10 to do
bash scripts/sky_all.sh start
```

V2N on SKY (section 3 G; fixed before any V2N result on SKY). What V2N gets is what
KeyWise gets: the same 724 clips and player split, the same labels (`read_reference`: MIDI on
the video's clock, key-release offsets) and our keyboard corners. Its recipe is its PianoVAM
recipe, unchanged (25 fps, 800 x 144 grayscale crop, 1 s windows, S2S ResNet-18 + 3
Conformer blocks + 4 BiLSTM heads, loss weights 2/1/1/1, AdamW 5e-4, cosine, batch 16,
100k steps, last checkpoint, thresholds 0.5, ONE run, seed 42 = its default), except what
the data needs:
* `dataset.train.split=[train]` (SKY has no ext-train);
* the 100 px margin below the keyboard (towards the player on PianoVAM) is put into the
  front corners, scaled to each keyboard (100 x width / 1673, PianoVAM's median width: 85-99
  px on SKY), because V2N adds it in +y, the wrong way for the turned 240828 camera;
  `bottom_margin=0`. Corners rounded to whole pixels (V2N's format);
* `ped_offset` = `key_offset` in the TSV (V2N's labeler uses it only where the two are equal,
  so the targets are unchanged); training clips without a note on the video are left out
  (V2N cannot read an empty TSV; none in valid / test, or the build stops);
* 4 data workers (RAM), no wandb (nothing leaves the server).
Runs: SKN3 = V2N's released PianoVAM checkpoint zero-shot (cf. SKE3a); SKN1 = V2N trained
on SKY train. Comparisons: SKE1 (3 runs) vs SKN1 and SKE4 (2 runs) vs SKN1 (`compare_runs`,
as paper 1's E1 vs V2N). GATE V1 = the crops (A0 left, key backs at the top, the front edge
and the hands below); GATE V2 = the smoke's time estimate for 100k steps (V2N: about 2 days
on an RTX 5080), because every V2N training holds the GPU that long. The smoke measures
100 steps without validation (checkpoint 200 -> 300), with a validation (100 -> 200) and
with V2N's MIDI check (300 -> 400), so the estimate counts V2N's 200 validations (every
500 steps) and 100 MIDI checks of a real run (not only an upper bound).

Leave-one-player-out (part 7; fixed 2026-12-11, before any LOPO result). Per fold, the
recipes of parts 1-6 unchanged, only the split: SKL1 = KeyWise from scratch (seeds
1234-1236), SKL4 = PianoVAM -> SKY fine-tuning (PianoVAM runs 2, 3), the seed ensembles
SKL1ens / SKL1ens23 / SKL4ens (rules of part 4-5), SKLN3 = V2N's PianoVAM checkpoint
zero-shot, SKLN1 = V2N trained (one run, its recipe). Every threshold / best epoch is chosen
on the fold's valid player; the fold's test player only scores. V2N reads ONE by-player
folder (`v2n_sky_lopo`: split = player, identical videos, corners, TSV and crops as
`v2n_sky`, checked by `sky_v2n same`); a fold picks its players with dataset.train / val /
test.split, from the fold's config (`sky_v2n fold`). Pooled results (`merge_folds`): the
five test players' clips together (448 clips, each scored once by a model that never saw
its player) -> `results/<recipe>_lopo_vs_baseline.csv`, mean per fold and over clips;
comparisons by `compare_runs` on the pool, as on our split: SKL4 vs SKL1 (runs 2-3 vs 2-3),
SKL1ens vs SKL1, SKL4ens vs SKL1ens / SKL1ens23, SKL1 vs SKLN1, SKL4 vs SKLN1. Order in the
queue: SKN3, SKN1 (our split), KeyWise on all folds, V2N zero-shot, KeyWise pools and
comparisons (about one week in: our split complete + KeyWise LOPO), then the five V2N
trainings (the longest part), their pool and comparisons.

Done 2026-12-11 (before any V2N result on SKY): setup on the RTX 3090 (V2N's venv: torch
2.6.0+cu124 = ours, transformers 5.20.2, bf16; checkpoint v0.1, 112809304 bytes, sha256
cd8a2aa9602475949b16f4331e3afd107edf5d5ab89d4d55e8073306079a0af5);
data folder = the loader's 276 / 116 / 332 clips, 36971 / 13569 / 36714 notes, no train clip
left out; margins 99.5 px (220819), 84.5 (240523), 89.9 (240828); V2N's preprocessing (~5
min) 107697 / 44964 / 127742 frames = 71.8 / 30.0 / 85.2 min at 25 fps, every clip in the
HDF5. GATE V1 passed (all 10 camera set-ups: whole keyboard, A0 left and C8 right by the
black-key groups at both ends, also for the turned 240828; key backs at the top, front edge
and hands below; 240523 shows its lens bend at the top-left edge, the same corners as
KeyWise). Scoring check: `evaluate` drops reference notes that start after the video's
last frame, `score_midi` keeps them (31 of the 36714 test notes, 11 clips; SKE1 onset@50
49.02 vs 48.97). `compare_runs` reads `score_midi` files for BOTH sides, so KeyWise and V2N
are scored on the same notes.

2026-12-12: preflight READY (V2N: 100 steps 69 s, a validation 22 s, the MIDI check ~70 s ->
one 100k-step training ~21.8 h on the RTX 3090; KeyWise fold epoch 10.1 min, fold evaluation
4.7 min; everything left ~221 h = 9.2 days); the runner started at 12:25 (START_IF_READY=96).
**SKN3 (V2N's released PianoVAM checkpoint, zero-shot, its thresholds 0.5), test 332 clips:
On@50 1.1, On@100 1.7, frame F1 0.9** (P04 0.3 / 0.6 / 0.4, P06 1.6 / 2.6 / 1.2, P07 1.5 /
1.8 / 1.1). The smoke's zero-shot on valid P03 (same predict code): On@50 24.5. Checked, NOT
a pipeline error: V2N predicts almost no notes on the test players (P04 64, P06 193, P07 185
notes for ~12,200 reference notes each), and the few it predicts are mostly right (about
40-60 % of them match a reference note of the same pitch within +-40 ms, best time shift
-0.02 to -0.04 s, no pitch shift, mirror or time stretch does better); KeyWise's SKE1s2 on
the same clips with the same check: 66-67 % of the reference notes matched at shift 0. The
V2N crops of P03, P04 and P06 (gate V1 pictures) look the same; the two data folders give
the same P04 scores (smoke on fold P03: On@50 0.3). So the released model is under-confident
on SKY (very low recall at 0.5), less so on P03, as KeyWise's R3 models with R3's own
thresholds (SKR3a). A V2N zero-shot with thresholds chosen on SKY valid (as SKR3b; V2N's
`eval.decoding.onset_threshold` / `frame_threshold`) would be a NEW variant: user's decision.

**SKN1 (V2N trained on SKY train, its recipe, checkpoint-100000, thresholds 0.5), test 332
clips** (2026-12-13, 21.7 h; one piece ran uncompiled, `_velocity_loss`'s resume, as in the
smoke): **On@50 72.1, On@100 86.2**, onset+offset@50 (V2N) 63.7, frame F1 69.6, ++Vel@50 63.5;
On@50 per player P04 73.3, P06 71.3, P07 71.6. KeyWise - V2N (`compare_runs`, 95 % CI):
* SKE1 (runs 49.0 / 78.9 / 75.9): On@50 -4.1 [-6.6, -1.8] (p_Holm 0.043), On@100 -15.7,
  onset+offset@50 -2.2 [-4.6, +0.1] not significant, frame -13.3;
* SKE4 (runs 68.6 / 72.0): On@50 -1.8 [-4.4, +0.9] not significant, On@100 -13.7,
  onset+offset@50 +2.8 [+0.4, +5.2] (p_Holm 0.006), frame -12.1.

Timing check of the test outputs (a diagnosis, no choice; `results/SKN1_timing_check.txt`;
d = predicted onset - nearest reference onset of the same pitch, within 150 ms): V2N's onsets
come EARLY, d median -20 ms, quartiles -40 / +3 ms, 15 % of its notes more than 50 ms early;
KeyWise's five runs: median 0 to +8 ms, 0.5-2.7 % more than 50 ms early, 10-14 % more than
50 ms late. 95-96 % of the predicted notes of every run have a reference note near (V2N 30,195
notes, KeyWise 15,691-29,644, reference 36,714). Moving every V2N note later by 20 ms would
give On@50 80.5 (+10 ms 77.9, +30 ms 79.6); KeyWise's curves are flat around 0 (no shift
helps). So the labels and times are right (KeyWise is centred on the same clips), and V2N's
50 -> 100 ms jump (+14 points; KeyWise +2; V2N on PianoVAM +2.3) is mostly notes one V2N
frame (40 ms at 25 fps) early. Likely cause, V2N's own design meeting SKY's timing: its
LinearLabeler (lenience 2) gives the frame before the onset the target 0.5, and NoteDecoder
starts a note at the first frame whose onset probability is > 0.5; SKY's key motion comes
~25-34 ms earlier before the label than PianoVAM's (D3), so that frame often passes 0.5. The
same direction as SKN3 (-20 to -40 ms). SKN1 stays the pre-registered result; +20 ms is
chosen on test (an upper bound only).

Part 8 (user's OK, 2026-12-13, fixed before any of its results; `scripts/jobs_sky.txt`, at the
END of the queue: the server pulls only after every earlier job is done). Named post-hoc
variants; the pre-registered runs stay as they are. NO training and NO change to any model or
its outputs, only how the outputs are decoded, chosen on valid (P03; per LOPO fold the fold's
valid player), test never chooses:
* **c** = KeyWise + its timing calibration (`calibrate --timing`: onset rule first / centroid,
  one time shift for all keys, then an extra one for black keys; shifts +-0.10 s as SKE3c) on
  the run's saved outputs (no GPU): SKE1c (3 runs), SKE4c (2), SKL1c / SKL4c per fold, pooled.
* **SKN1c / SKLN1c** = V2N's trained run (thresholds 0.5): its own test notes moved by one time
  shift (+ a black-key shift) chosen on valid by the same search (`v2n_calibrate shift`) on
  V2N's valid MIDI (checkpoint-100000 on the valid clips; V2N's onset rule stays its own).
  2026-12-22: SKLN1c_p05 stopped in the scoring: the shifted MIDI were written at 19200 ticks
  per second and pretty_midi refuses to read a file past 1e7 ticks (an 11-min P05 clip). Now
  4800 per second (a multiple of V2N's 960 and of the 10 ms shift grid: the same note times as
  before, exactly; holds 34 min, a longer clip stops at the writing). SKN1c and SKLN1c_p03/p04
  were not run again (same times); the runner resumed at SKLN1c_p05. A file-format fix only.
* **SKN3b / SKLN3b** = V2N's released checkpoint with thresholds chosen on valid (as SKR3b):
  V2N's predict on valid keeps the probabilities its decoder reads (`scripts/v2n_probs.py`;
  each file must decode again to exactly V2N's notes), V2N's own decoder at each threshold pair,
  `calibrate`'s search and target (full_f1), our metric (`v2n_calibrate thresholds`); then
  V2N's own predict on test with the chosen pair.
* comparisons: SKE1c vs SKE1, SKE4c vs SKE4 (does the timing calibration help KeyWise?), SKE1c
  / SKE4c vs SKN1c (both sides timing-calibrated on valid); the same on the LOPO pool.
The user reports KeyWise only (V2N = how the other model behaves on SKY, not in the paper).

Part 9 (2026-12-23, after the part-7 / part-8 results; the user: "do whatever should be
done" about the missing notes). A DIAGNOSIS, never a result or a choice: wherever KeyWise is
low it predicts too few notes, and valid chose onset 0.80-0.90 in every run. `testgrid.py`
re-decodes every run's SAVED test outputs (all 30 KeyWise runs, none picked; read only, no
model runs) at onset thresholds 0.5-0.9 with the run's other decode settings unchanged, and
must reproduce the run's own score at valid's threshold (else it stops). Outputs in
`results/diag/threshold_check/` (the 2026-12-11 files in `results/diag/` stay). If the
threshold is the cause, the fix is a decoding rule chosen on valid (no model change); if the
model is, a fix changes the model and the user asks the professor first.

Part 10 (2026-12-23; the user asked to run the hand experiments): KeyWise-H ZERO-SHOT on SKY,
as pre-registered on 2026-12-10 (section 1: tiers A+B; tier C and the 2,269 human-labelled
notes separately; the corner-jitter level chosen on P03; success = hand >= 98 % AND hand +
finger >= At Your Fingertips + 5 on P04 / P06 / P07). No model is changed: the hand models are
PianoVAM's `hand_notes` runs (official split = train + ext-train), jitter 0 =
`runs/hn/official_keyrel`, 0.005 = `official_cornerjit` (3 seeds each, suite of 2026-11-14);
the round-2 levels 0.0025 / 0.01 get the same official training here (3 seeds each). Chain
(`scripts/sky_hands.sh`, `pianovam_vision/sky_hands.py`, `configs/sky_hands.yaml`):
* landmarks: `scripts/extract_landmarks.py` (MediaPipe defaults = the settings that reproduce
  PianoVAM's own landmarks, HANDS.md) on every clip's top video, output named by clip; the
  240828 camera is upside down, so MediaPipe sees the frame turned by 180 deg (as a PianoVAM
  frame looks) and the points are turned back (a rotation keeps the hands' chirality, a
  mirror would not); files outside the repository (`data.root/../sky_landmarks_v0316`);
* each clip's own fps (30 / 59.94) from its landmark meta file (`hands.native_fps: auto`);
* labels: `fingering.csv.gz` rows on the video's clock (`label_shift`, as the note labels),
  offsets from the MIDI where the file has none; human labels paired by `note_idx`;
* the tag convention (which MediaPipe tag is the pianist's left hand) per session from the
  training + valid players only: the one under which the key-ROI rule's hand agrees more
  with the labels; it stops if the better one explains < 80 % (then something else is wrong);
* rules on the same landmarks: At Your Fingertips, key-ROI, nearest fingertip, pitch split.
Later, not in part 10: the video hand models zero-shot, hands trained on SKY (LOPO), hands end
to end on the SKE / SKL notes.

Gate 4 job list (`scripts/jobs_sky.txt`, 2026-12-10), in this order, one at a time:
SKE4 fine-tuning PianoVAM -> SKY (`configs/sky_finetune.yaml` = sky.yaml + the E4 / R3E4
changes: init from `vam_full_s2|s3`, lr 2e-4, 12 epochs, warmup 5 %), seeds 2 and 3, each
evaluated; `offset_scan` of both (the key-shift check SKE3 could not settle); SKE1 KeyWise
from scratch on SKY, seeds 1-3, each evaluated, `offset_scan` of each; SKR3 = the three R3
models (`r3c_full*`) zero-shot on SKY, b = SKY-valid thresholds, a = R3's thresholds on
the same outputs; SKE4 vs SKE1 (`compare_runs`, run k vs run k). Estimate before the
preflight measurement: ~6 min per epoch (R3: 65 min per epoch for 21.8 h of training
video; SKY has ~1.3 h) and ~10 min per evaluation (SKE3 took 8-9) = ~12 h. Optional, not
in the list (commented out, can be added while it runs): SKA1 strip model and SKE7
velocity head (`configs/sky_vel.yaml`), 3 seeds each (~15 h). Hands jobs are added after
the hand code (gate 3, hands part).

`motion_sync` (phase D): for every clip, from the strip cache, the motion of each key's
tile around its labelled onsets; the lag of the motion peak (sub-frame) is compared with
the same measure on PianoVAM valid (known to be in sync). It lists clips more than 33 ms
away (`results/motion_sync_sky_flagged.txt`); on SKY that list is mostly the measure's
noise (phase D result above), so it is kept as a record and NOT used to remove clips
(section 2, check 2). The landmark check (`hands.alignment_curve`) adds a second,
independent measure once the MediaPipe landmarks exist.

Phase B code (`data.format: skypiano`): `metadata.load_recordings_skypiano` (one
`Recording` per performance clip, named `P04_graded_clementi_op36_no1_r1`; split by player;
`subset` = player, so `evaluate` prints a mean per player; `session` = camera set-up
`240828_P04`; `label_shift = -video_offset_s`; clips without a top video or without a
measured offset left out and counted), `labels.read_reference` applies `label_shift`
(notes before the video are dropped; evaluate / calibrate already drop notes after its
end), `keyboard.perspective_matrix` refuses missing (NaN) corners, `check_data` prints the
SKY split, `configs/sky.yaml` (= vam_full + data block, 720p), `tests/test_sky.py`.

## 4. Results

### SKE3: PianoVAM checkpoints zero-shot on SKY (2026-12-10)

Test = P04 P06 P07 (332 clips, 36,683 notes). Both seeds reported; F1 / P / R in %, mean
over recordings; a = PianoVAM's thresholds, b = thresholds from SKY valid (P03), c = b +
one onset time shift from SKY valid (`TIMING=1`). b and c use the same model outputs.

| variant | seed | thresholds (onset / frame) | time shift | On@50 | On@100 | P@50 | R@50 | Frame | predicted notes |
|---|---|---|---|---|---|---|---|---|---|
| SKE3a | s2 | 0.90 / 0.70 (PianoVAM) | -- | 4.3 | 4.9 | 33.7 | 2.4 | 6.5 | 1,510 |
| SKE3a | s3 | PianoVAM | -- | 1.5 | 2.3 | 14.1 | 0.9 | 4.2 | 847 |
| SKE3b | s2 | 0.70 / 0.70 | -- | 9.6 | 11.8 | 34.7 | 6.3 | 12.6 | 5,367 |
| SKE3b | s3 | 0.20 / 0.30 | -- | 5.5 | 8.5 | 12.2 | 4.2 | 12.4 | 10,223 |
| SKE3c | s2 | 0.70 / 0.70 | 0 ms (black keys -10) | 10.3 | 11.9 | 36.6 | 6.7 | 12.4 | 5,367 |
| SKE3c | s3 | 0.20 / 0.30 | -30 ms | 6.7 | 9.8 | 14.6 | 5.2 | 12.1 | 10,223 |

Mean of the two seeds, On@50: a 2.9, b 7.5, c 8.5 (PianoVAM test with the same
checkpoints: ~95). The PianoVAM model does not transfer to SKY: it misses 93-99 % of the
notes and most of what it predicts is wrong, also with SKY's own thresholds -- as for R3
(R3E3a/b, On@50 1.4 / 2.9 on R3s). Timing is not the cause: the time shift tuned on valid
gains 0.7 / 1.2 points.

Chain checks (`offset_scan` on the SKE3b test outputs, report only):
* time: best lag median 0 ms (s2) / +20 ms (s3) per player; drift first-vs-last third
  ~0 (P07 -20 / +30 ms); 0 / 3-4 / 7-9 clips per player moved >= 100 ms. With the shift
  of SKE3c this agrees with the card's offsets to within one frame.
* keyboard: mirrored keyboard F1 2.1-2.6 vs 5-11 as read -> orientation right; best pitch
  shift 0 on 253/332 (s2) and 185/332 (s3) clips, the others split evenly between -1 and
  +1 within every player (= camera set-up): no consistent one-key error. The check
  "best key shift 0 on every clip" (section 2, check 1) is NOT met clip by clip, but at
  F1 ~10 % it cannot be: a +-1 key shift wins by chance on scales. The corners were
  checked geometrically (gate 2, phase D2); the key-shift check is repeated on the first
  SKY-trained model (SKE4), where it means something.

### SKE4 / SKE1 / SKR3 (runner, 2026-12-10 19:36 -> 2026-12-11 05:27, all 17 jobs done)

Test = P04 P06 P07 (332 clips); On@50 / On@100 = onset+pitch F1 (%), mean over clips;
thresholds and checkpoint chosen on valid (P03), as pre-registered. Every run listed.

| run | seed | best epoch (valid onset F1) | thresholds | On@50 | On@100 | P04 | P06 | P07 |
|---|---|---|---|---|---|---|---|---|
| SKE4 fine-tune | s2 | 5 of 12 (63.5) | 0.90 / 0.60 | 68.7 | 70.7 | 70.5 | 66.5 | 68.9 |
| SKE4 fine-tune | s3 | 7 of 12 (63.0) | 0.90 / 0.60 | 72.0 | 74.4 | 77.4 | 65.2 | 72.9 |
| SKE1 scratch | s1 | 16 of 25 (62.5) | 0.90 / 0.50 | **49.0** | 50.1 | 71.9 | **38.7** | **35.9** |
| SKE1 scratch | s2 | 10 of 25 (62.7) | 0.80 / 0.50 | 79.0 | 81.7 | 77.1 | 80.7 | 79.2 |
| SKE1 scratch | s3 | 8 of 25 (61.9) | 0.80 / 0.50 | 75.9 | 79.8 | 74.0 | 77.3 | 76.6 |
| SKR3b (R3 zero-shot, SKY thr.) | s1 / s2 / s3 | -- | from P03 | 14.9 / 13.7 / 6.5 | 49.7 / 48.4 / 39.2 | | | |
| SKR3a (R3 zero-shot, R3 thr.) | s1 / s2 / s3 | -- | R3's | 5.3 / 2.9 / 4.4 | 20.8 / 16.5 / 11.3 | | | |

Means: SKE4 70.4 / 72.6, SKE1 68.0 / 70.5 (seed spread 30 points). Per-player columns =
On@50. `SKE4_vs_SKE1` (seeds 2-3 vs 2-3, 332 clips): SKE1 better by 7.1 points @50
[CI -8.3, -5.9], p < 0.001 after Holm, also @100 and frame F1 (see the caveat below).
* SKE4 misses rather than invents (P 86-97, R 54-72 %); 8-12 % of the notes are shorter
  than one frame. Graded pieces are low for every run (43-57), technique2 ~90-95.
* Chain checks, SKE4 `offset_scan`: best pitch shift 0 on every P06 / P07 clip and on
  106/109 and 104/107 P04 clips (the exceptions +1, +12 / +7, -8 differ between seeds =
  chance on repetitive exercises): **check 1 (corners) met**; mirrored keyboard F1 ~5;
  best lag median 0 ms (P06, P07) and -20 ms (P04), drift 0.
* SKR3b `offset_scan`: best pitch shift 0; best lag median -60 to -100 ms (R3 model late
  by 2-3 frames), F1 at the best per-clip lag 54-62 (an upper bound: one lag per clip) ->
  the R3 models transfer far better than PianoVAM's once timing is fixed (On@100 39-50 vs
  2-12 for SKE3), as PianoVAM -> R3 / PianoYT in paper 1 (E3c). SKR3c (valid-tuned shift):
  results below.

**Why seed 1 fails (analysis 2026-12-11; nothing here changes a reported number).**
1. Its thresholds: target `full_f1` on P03 chose onset 0.90 over 0.80 for +1.9 points of
   onset+offset F1, while onset F1 on P03 itself was higher at 0.80 (90.0 vs 88.9); above
   0.90 the curve falls off a cliff (0.95: 79.3). The same happened to SKE4 s2 (+0.1
   point) and s3 (+1.7). Onset F1 on P03 peaks at 0.80 for 4 of 5 runs (0.70 for SKE1 s2).
2. Its model: P04 is normal; on P06 / P07 recall drops to 27-29 % with precision 79-88 %
   (under-confident there). It kept training longest (best epoch 16 vs 8-10). The five
   240828 players look alike by eye (same camera, light, bare arms with markers): no
   visible cause. Only ONE 240828 player (P05) is in training, and ONE (P03) chooses
   checkpoint and thresholds, so a player-specific drop cannot be seen on valid.
3. Training is unstable from scratch: valid onset F1 jumps 3-5 points between epochs and
   frame F1 even 86 -> 48 -> 86 (SKE1 s2 / s3); the fine-tuned runs are smooth.

Diagnostic, **test used, never a result or a choice** (`results/diag/testgrid_*.txt`,
calibrate --split test on copies of the rolls, frame threshold 0.50, onset F1 %):

| run | chosen on P03 | test at 0.70 | test at 0.80 | test at 0.90 | best on test |
|---|---|---|---|---|---|
| SKE4 s2 | 0.90 -> 68.7 | 79.6 | **80.5** | 68.7 | 0.80 |
| SKE4 s3 | 0.90 -> 72.0 | 78.0 | **82.2** | 72.0 | 0.80 |
| SKE1 s1 | 0.90 -> 49.0 | **62.8** | 58.3 | 49.0 | 0.70 |
| SKE1 s2 | 0.80 -> 79.0 | **83.5** | 79.0 | 65.8 | 0.70 |
| SKE1 s3 | 0.80 -> 75.9 | **77.3** | 75.9 | 63.1 | 0.70 |

Every run prefers a lower onset threshold on test than on P03 (the test players get lower
probabilities). Seed 1 is weak even at its best test threshold (62.8 vs 77-84). At the
same threshold (0.80) SKE4 is 80.5 / 82.2 and SKE1 s2 / s3 79.0 / 75.9, so **the
significant SKE4 < SKE1 result above comes from the threshold choice, not from the
models**: report it with this caveat, never as "fine-tuning hurts".

**Literature check (2026-12-11).** No paper reports video transcription on SKY-Piano: the
SKY paper (arXiv 2607.27296) has one case study, hand-motion generation (Tipiano,
key-contact F1 / MPJPE, Table 6, "5-fold leave-one-pianist-out"), and recommends
leave-one-pianist-out and leave-one-piece-out (Sec. 6.2); no official split. V2N (arXiv
2608.03419) and PPAN (IJCAI 2025) use PianoVAM / R3 / PianoYT only, ONE run each, fixed
threshold 0.5 (PPAN: Gaussian smoothing + peak picking), V2N the final checkpoint, both
grayscale input; V2N's PianoVAM <-> R3 transfer gives 0-6 % onset F1 (its Table 4).
So: SKY numbers can only be compared by running a baseline on our split (V2N's code is
public: user's decision), and a single-run protocol on SKY could land anywhere between 49
and 79 (our seed spread).

**Post-hoc variants (decided 2026-12-11 after the test results; named, reported as
post-hoc, every choice still on valid):**
* SKE1ens / SKE4ens: seed ensembles = the frame-by-frame mean of all runs' saved outputs
  (`ensemble_rolls`, no training), thresholds from P03; jobs in `jobs_sky.txt` part 4.
* SKR3c: SKR3b + one valid-tuned time shift (grid +-0.20 s), as SKE3c.
* SKE1ens23 (added 2026-12-11 evening, after the ensemble results below): the SKE1
  ensemble of seeds 2 + 3 only, for ONE use: the matched comparison with SKE4ens (seeds
  2 + 3). The pairing rule "run k vs run k, seeds 2 and 3" was fixed before any result
  (SKE4_vs_SKE1, as R3E4 vs R3E1) because PianoVAM run 1 is lost; seed 1 is left out by
  that rule, not for its score. SKE1ens (all three seeds) stays THE SKE1 ensemble result.
* Proposed, waiting for the user: leave-one-player-out over the five 240828 players (the
  protocol the SKY authors recommend; every model trains on three players of the test
  camera, chooses on a fourth, tests on the fifth); V2N on our split (DECIDED by the user
  2026-12-11: section 3 G, jobs part 6); robustness variants
  from the literature (grayscale input, random erasing, weight averaging) tried only
  inside that design and chosen on validation.

### Post-hoc variants: results (runner, 2026-12-11 16:47 -> 16:54, all 11 jobs done)

Same test set and metrics (mean over the 332 clips, %); thresholds and SKR3c's shift
chosen on P03. No model was trained or changed: the ensembles average saved outputs,
SKR3c re-decodes SKR3b's outputs. `--verify` OK for both ensembles (the 116 valid and 332
test averaged rolls unchanged after the evaluation: it read them, no model ran).

| variant | runs | thresholds (P03) | shift (P03) | On@50 | On@100 | P@50 | R@50 | P04 | P06 | P07 |
|---|---|---|---|---|---|---|---|---|---|---|
| SKE1ens | s1 + s2 + s3 | 0.80 / 0.50 | -- | 68.1 | 70.2 | 90.0 | 59.9 | 76.5 | 65.3 | 62.4 |
| SKE4ens | s2 + s3 | 0.80 / 0.60 | -- | **81.5** | **86.0** | 88.9 | 76.7 | 82.5 | 79.9 | 82.0 |
| SKR3c | s1 | 0.05 / 0.90 | -100 ms (black keys -20) | 48.3 | 63.9 | 52.8 | 46.1 | 42.5 | 51.3 | 51.2 |
| SKR3c | s2 | 0.05 / 0.90 | -130 ms (black keys -10) | 56.7 | 62.6 | 65.4 | 52.4 | 53.8 | 58.6 | 58.0 |
| SKR3c | s3 | 0.05 / 0.90 | -130 ms | 54.7 | 63.2 | 69.7 | 46.5 | 50.0 | 57.3 | 56.9 |

(Per-player columns = On@50. SKR3c onset timing = centroid, chosen with the shift.)

* **SKE1ens = no gain.** vs its three runs (`SKE1ens_vs_SKE1`, run mean 67.9): @50 +0.1
  [CI -0.8, +1.0] and @100 -0.4 [-1.3, +0.5], **not significant**; frame -0.5, not
  significant; only onset+offset @50 +1.3 [+0.5, +2.1]. Seed 1's low probabilities on P06 /
  P07 pull the mean down there (R 60 %, P 90 %): averaging does not repair a weak member.
* **SKE4ens = best SKY result so far** (81.5 / 86.0, players 80-83), above both its runs
  (68.7, 72.0). The cause is mostly the threshold: on the averaged outputs P03 chose onset
  0.80, not 0.90, and at 0.80 the two runs alone reach 80.5 / 82.2 on test (diagnostic
  table above). So the ensemble's own gain is small; what it fixed is the threshold choice.
* `SKE4ens_vs_SKE1ens`: +13.4 @50 [+11.8, +15.0], +15.8 @100, frame +15.3, all p < 0.001
  after Holm. **Not a fair fine-tune-vs-scratch test**: SKE1ens holds seed 1, SKE4 cannot
  (PianoVAM run 1 lost). The matched test (seeds 2 + 3 vs 2 + 3) = SKE1ens23, queued.
* **SKR3c: the R3 models transfer once timing is fixed.** The shift chosen on P03 (-100 /
  -130 ms: the R3 models are 3-4 frames late on SKY) lifts On@50 from 6.5-14.9 (SKR3b) to
  48.3-56.7 and On@100 from 39-50 to 63-64; PianoVAM's models stay at 7-10 (SKE3c). The
  onset threshold is the LOWEST grid value (0.05) for all three seeds: the R3 models are
  under-confident on SKY, a lower optimum is possible but was not searched (it would be one
  more post-hoc choice).
* Literature context (not head-to-head: other target datasets): V2N's cross-dataset onset
  F1 is 1-6 % with a fixed threshold and no shift (its Table 4); PPAN R3 -> PianoYT
  zero-shot 40 @100. Ours, R3 -> SKY: 11-21 @100 with R3's own thresholds (SKR3a, the
  strict zero-shot), 39-50 with thresholds from SKY valid (SKR3b), 63-64 with thresholds +
  one shift from SKY valid (SKR3c).

**SKE1ens23 (part 5, 2026-12-11 19:06; `--verify` OK on valid and test).** SKE1 seeds 2 + 3
averaged: thresholds 0.80 / 0.50 (P03), On@50 77.8, On@100 80.7, P 90.0 / R 72.1; P04 76.1,
P06 79.0, P07 78.4. Matched comparison `SKE4ens_vs_SKE1ens23` (seeds 2 + 3 vs 2 + 3):
SKE4ens better by +3.7 @50 [CI +2.6, +4.8], +5.3 @100 [+4.0, +6.7], onset+offset @50 +1.9
[+0.8, +3.0], frame +6.5 [+4.9, +8.3]; all significant after Holm. So with the threshold
problem removed by averaging, fine-tuning from PianoVAM is BETTER than training from
scratch, the opposite of the single-run SKE4_vs_SKE1 (-7.1). Both are post-hoc variants:
report them next to the pre-registered single runs, as the explanation of that reversal.

**Leave-one-player-out in the literature (checked 2026-12-11).** Still no paper with
transcription on SKY (video or audio): the SKY paper names audio and visual transcription
as uses of the data (its Sec. 6.1) but runs only the Tipiano hand-motion case study: "5-fold
leave-one-pianist-out" on the "Professional cohort", no validation set mentioned, one
result per row (Table 6), no player IDs. Its cohort table gives 5 professionals in the
Professional cohort and 2 + 2 in a Mixed one; with participants.csv (professionals P01-P07;
220819 = P01, P02 + amateurs P08, P09; 240828 = P03-P07) the five folds are, almost surely,
P03-P07 = the five players of our test camera. So a LOPO over P03-P07 has the same five
held-out players as the only SKY experiment published, and it is the protocol the SKY
authors recommend; the paper does not say it in so many words (no IDs).

### LOPO (part 7): results (runner, 2026-12-13 10:08 -> 2026-12-22 11:34, all jobs done)

Five folds (test P03..P07 once, valid = the next player, train = the other seven), pooled
over all 558 test clips (mean over clips, %; the mean of the five fold means differs by
<= 0.3). Every run is listed; thresholds chosen on each fold's valid player.

| recipe | runs | On@50 | On@100 | OnOff@50 | Frame |
|---|---|---|---|---|---|
| SKL1 KeyWise from scratch | s1 / s2 / s3 | 87.3 / 83.5 / 84.0 | 91.3 / 86.4 / 87.2 | 79.9 / 77.6 / 77.6 | 77.8 / 73.1 / 73.7 |
| SKL4 fine-tuned from PianoVAM | s2 / s3 | 88.5 / 88.6 | 91.7 / 91.8 | 81.7 / 80.5 | 77.0 / 77.7 |
| SKL1ens / SKL1ens23 / SKL4ens | ensembles | 85.2 / 83.8 / 88.3 | 88.3 / 87.1 / 91.3 | 79.5 / 78.1 / 81.7 | 75.4 / 74.0 / 77.1 |
| SKLN1 V2N trained (not reported) | 1 | 80.2 | 92.1 | 72.7 | 76.2 |
| SKLN3 V2N released (not reported) | 1 | 5.9 | 8.5 | 3.6 | 5.8 |

Per player (On@50): P05 is the easiest (91-94 for every KeyWise run), P04 the hardest for
the fine-tuned runs (83-85); the scratch seeds spread most on P03 (84.0 / 79.4 / 77.9) and
P07 (86.1 / 71.9 / 77.5).
* **Fine-tuning from PianoVAM helps** (`SKL4_vs_SKL1`, seeds 2 + 3 vs 2 + 3): On@50 +4.9
  [+4.0, +5.7], On@100 +4.9, onset+offset@50 +3.5, frame +4.0, all significant after Holm;
  and it is stable (88.5 / 88.6 vs 83.5-87.3 from scratch). The gain is on P03 and P07
  (where the scratch runs are weak); none on P04 / P05.
* **Ensembles add little.** SKL1ens vs its three runs: On@50 +0.3 [-0.1, +0.7], **not
  significant** (the Wilcoxon p is small, the CI includes 0); onset+offset@50 +1.2 [+0.8,
  +1.6] and frame +0.6 [+0.1, +1.0]. SKL4ens (88.3) is below both its runs (88.5, 88.6).
  On our split the ensemble mostly fixed the threshold choice (above); in LOPO there is
  little to fix. SKL4ens vs SKL1ens +3.1 @50, vs SKL1ens23 +4.5, all significant.
* **LOPO >> our split for KeyWise** on the same test clips: fine-tuned P04 / P06 / P07 =
  83-85 / 93 / 84-85 (SKE4 on our split: 65-77 per player). Seven training players (four
  of the test camera) instead of five (one of it).
* Where KeyWise is low it predicts too few notes (predicted / reference notes, from the
  test files): our split 0.27-0.83 per player (SKE1 s1 on P06 / P07: 0.27-0.28 -> On@50
  36-39), LOPO 0.70-0.98 (lowest: P07 scratch s2 / s3, 0.70 / 0.72 -> 72 / 78; fine-tuned
  0.83-0.98). The onset thresholds chosen on valid are 0.80-0.90 in every run: the same
  pattern as the diagnostic table above (test players get lower probabilities than the
  valid player).
* V2N (not reported; for understanding): KeyWise fine-tuned - V2N On@50 +8.4 [+6.7,
  +10.1] significant, On@100 -0.4 [-1.3, +0.6] not significant, onset+offset@50 +8.5
  significant, frame +1.1 [-0.1, +2.3] not significant; scratch - V2N On@50 +4.7
  significant, On@100 -3.8 significant (V2N better). The released V2N is silent again
  (5.9; P03 24.5, the others 0.3-1.6), as SKN3.

### Part 8: valid-calibrated variants, results (runner, 2026-12-22 11:49 -> 2026-12-22, all jobs done)

No model trained or changed: only decoding, chosen on valid (SKLN1c_p05 first stopped on a
MIDI-writing limit, fixed, see part 8 above; no number changed).

| variant | runs | On@50 | On@100 | OnOff@50 | Frame |
|---|---|---|---|---|---|
| SKE1c (our split) | s1 / s2 / s3 | 49.1 / 79.5 / 77.5 | 50.1 / 81.7 / 80.0 | 46.3 / 72.3 / 70.7 | 38.1 / 64.7 / 64.0 |
| SKE4c (our split) | s2 / s3 | 68.7 / 72.5 | 70.8 / 74.5 | 65.5 / 64.4 | 54.3 / 58.5 |
| SKN1c (our split, not reported) | 1 | 77.9 | 86.5 | 68.3 | 71.2 |
| SKN3b (our split, not reported) | 1 | 0.8 | 1.2 | 0.4 | 0.8 |
| SKL1c (LOPO) | s1 / s2 / s3 | 88.9 / 84.0 / 84.7 | 91.3 / 86.5 / 87.3 | 83.2 / 79.0 / 79.5 | 78.4 / 73.2 / 73.6 |
| SKL4c (LOPO) | s2 / s3 | 89.0 / 89.1 | 91.8 / 92.0 | 83.7 / 83.1 | 77.3 / 78.1 |
| SKLN1c (LOPO, not reported) | 1 | 86.8 | 92.2 | 75.7 | 76.9 |
| SKLN3b (LOPO, not reported) | 1 | 4.3 | 11.7 | 1.9 | 7.7 |

What valid chose: KeyWise (30 runs) always moves its notes EARLIER, -10 ms (24 runs) or
-20 ms (6), black keys +0 or +10 ms more, onset rule centroid in 26 of 30 (first in 4);
V2N's trained runs always LATER, +10 ms (our split, P03, P06) or +20 ms (P04, P05, P07).
SKN3b thresholds 0.60 / 0.40 (valid P03; the same on fold P07), the other folds 0.05-0.10 /
0.10-0.20.
* **KeyWise c: a small, steady gain at 50 ms.** c - base: our split SKE1 On@50 +0.8 [+0.5,
  +1.1] significant, onset+offset@50 +1.7 significant, frame -0.8 significant (worse);
  SKE4 On@50 +0.3 [+0.0, +0.6], p_Holm 0.051 **not significant**, onset+offset@50 -1.5 and
  frame -1.1 significant (worse). LOPO SKL1 On@50 +0.95 [+0.7, +1.2], onset+offset@50
  +2.2, both significant, frame +0.3 not significant; SKL4 On@50 +0.5 [+0.2, +0.8],
  onset+offset@50 +2.3, both significant, frame +0.3 [-0.1, +0.7] not significant. On@100
  +0.1 to +0.2 everywhere. The biggest single change: SKL1 s1 on P07 86.0 -> 90.1. So
  KeyWise's timing was nearly right; c does not touch the missing-notes problem (SKE1c s1
  stays 49.1).
* **V2N's 50 ms gap was its timing.** SKN1c - SKN1 = +5.8 On@50 (72.1 -> 77.9), SKLN1c -
  SKLN1 = +6.6 (80.2 -> 86.8), On@100 unchanged. After both sides are calibrated:
  our split V2N ahead (SKE1c - SKN1c On@50 -9.2, SKE4c - SKN1c -7.3, all metrics but
  SKE4c's onset+offset@50 significant); LOPO fine-tuned KeyWise still ahead at 50 ms
  (SKL4c - SKLN1c +2.3 [+0.9, +3.6] significant, onset+offset@50 +7.7 significant, On@100
  -0.3 not significant, frame +0.75 [-0.45, +1.93] not significant); KeyWise from scratch
  level at 50 ms (SKL1c - SKLN1c -0.9 [-2.3, +0.5] not significant), V2N ahead at 100 ms
  (-3.8 significant), KeyWise ahead on onset+offset@50 (+4.9 significant).
* **The released V2N is not a threshold problem.** Thresholds chosen on valid do not help
  (our split 1.1 -> 0.8, LOPO 5.9 -> 4.3): on SKY it misses the notes, not only the cut-off.

### Part 9: threshold diagnosis, results (runner, 2026-12-23 01:10, all 31 jobs done)

**DIAGNOSIS ONLY: the test data are used, so nothing here is a result or a choice.** All 30
KeyWise runs (none picked): saved test outputs re-decoded at onset 0.5 / 0.6 / 0.7 / 0.8 / 0.9,
every other decode setting as chosen on valid; each run first reproduced its own reported
score at valid's threshold (`results/diag/threshold_check/`). On@50 %; ratio = predicted /
reference notes; "best" = the best of the five thresholds ON TEST, an upper bound.

| protocol: test <- valid | runs | valid chose | On@50 there | best on test | On@50 there | gain |
|---|---|---|---|---|---|---|
| our split: P04 / P06 / P07 <- P03 | SKE1 s1 / s2 / s3, SKE4 s2 / s3 | 0.9 / 0.8 / 0.8 / 0.9 / 0.9 | 49.0 / 79.0 / 75.9 / 68.7 / 72.0 | 0.7 / 0.7 / 0.7 / 0.8 / 0.8 | 62.8 / 83.5 / 77.3 / 80.5 / 82.2 | +13.8 / +4.5 / +1.4 / +11.8 / +10.1 |
| LOPO P03 <- P04 | SKL1 s1 / s2 / s3, SKL4 s2 / s3 | 0.9 (all) | 84.1 / 79.5 / 78.1 / 92.3 / 88.1 | 0.8 / 0.8 / 0.8 / 0.8 / 0.7 | 88.2 / 84.8 / 83.0 / 93.5 / 91.7 | +4.1 / +5.4 / +5.0 / +1.3 / +3.6 |
| LOPO P04 <- P05 | same | 0.9 (all) | 83.0 / 85.4 / 83.2 / 83.1 / 84.7 | the same | the same | 0 (all) |
| LOPO P05 <- P06 | same | 0.9 (all) | 93.4 / 91.2 / 92.7 / 91.5 / 92.8 | 0.9 / 0.8 / 0.9 / 0.9 / 0.8 | 93.4 / 92.1 / 92.7 / 91.5 / 93.8 | 0 / +0.9 / 0 / 0 / +1.0 |
| LOPO P06 <- P07 | same | 0.8 / 0.9 / 0.8 / 0.8 / 0.8 | 90.9 / 90.8 / 89.5 / 92.8 / 92.9 | 0.8 (all) | 90.9 / 91.0 / 89.5 / 92.8 / 92.9 | 0 / +0.2 / 0 / 0 / 0 |
| LOPO P07 <- P03 | same | 0.8 / 0.8 / 0.9 / 0.9 / 0.9 | 86.1 / 72.0 / 77.6 / 83.7 / 85.5 | 0.9 / 0.7 / 0.8 / 0.8 / 0.8 | 86.8 / 73.1 / 83.6 / 89.3 / 87.7 | +0.7 / +1.1 / +6.0 / +5.7 / +2.2 |

* **Our split: the threshold chosen on the one valid player is the main cause** (gain median
  +10.1, +1.4 to +13.8). The five numbers are exactly those of the 2026-12-11 diagnostic,
  now with each run's own decode settings. Not all of it: even at the best test threshold
  seed 1 stays at 62.8 and the runs predict 0.66-0.92 of the notes (0.43-0.81 at valid's
  choice), so part is the model (one training player of this camera).
* **LOPO: valid's choice costs little.** Right (best on test) in 12 of 25 runs; <= 1.0 point in
  the folds P04, P05, P06. The cost is in fold P03 (all 5 runs, +1.3 to +5.4) and fold P07
  (4 runs +1.1 to +6.0; SKL1 s1 the other way, +0.7 at 0.9). Over the 25 runs median +0.2,
  mean +1.5 per fold (upper bounds). At the best test threshold LOPO predicts 0.84-1.00 of
  the notes (0.70-0.98 at valid's choice).
* Direction: test prefers a lower threshold in 17 of 30 runs, a higher one in 1, the same in
  12. The best on test is always 0.7-0.9 (never 0.5 / 0.6): the grid is not the problem.
* **Decision proposed (Claude, 2026-12-23; the user decides): no new decoding variant.** A rule
  designed now, after seeing which way test goes, would be a choice informed by test even if
  its value were set on valid; and in LOPO (the proposed main protocol) there is little to
  gain. Report the diagnosis as an analysis ("best of five thresholds on test, an upper
  bound"); it is one more reason for LOPO (one valid player for three test players can cost
  up to 13.8 points). The part that remains (the model less sure on unseen players) could
  only be fixed in the model or its training data: a model change, for the professor first.

### Part 10: status (runner, 2026-12-23)

* `SKH_landmarks` done: 724 of 724 clips (0.9 h). `SKH_train_cj0025` / `SKH_train_cj01` done
  (3 seeds each): all 12 hand models present.
* **`SKH_tags` stopped** (03:04): session 220819 (P01, P02, P08, P09; 9,238 notes of tiers
  A+B) -- the key-ROI rule's hand is the labels' hand for 16.8 % (tags as stored) / 25.8 %
  (swapped). Together only 42.6 %, so on most notes NO hand is seen on the note's frames,
  and where one is, the hand is near random: not a question of tags; landmarks and notes
  do not meet (in space or in time) in this session. The other sessions were not printed
  (the check stopped at the first); it now names every session before it stops.
* Next: `bash scripts/sky_hands.sh diagnose` (`sky_hands diagnose`; training + valid players
  only, nothing chosen): per camera set-up, for the landmarks as read and read in the
  wrong ways (mirrored in x / y, turned by 180 deg, the video's fps x2 / /2), how many notes
  have a hand on their frames, the tag agreement, how many have a fingertip within 1/4 key
  one frame after the onset, and the time shift (-3..+3 s) where most do. Its output says
  what to fix (a reading fix is a bug fix: no model change); then `tags` runs again.
* **Diagnosis (`results/SKH_diag.txt`, 392 training + valid clips):** the reading is right
  and the 2024 landmarks work. 240828 P03 / P05 and 240523 P08: a hand on 99.9-100 % of the
  notes; with the tags swapped (as PianoVAM) the key-ROI hand is the labels' hand for 99.3 /
  97.7 / 93.4 %; a fingertip within 1/4 key of the pressed key for 85-93 % at shift 0, 94-99 %
  at the best shift (-3 label frames, i.e. the finger on the key ~0.1 s before the label
  onset; report only, nothing is shifted). Every wrong reading (mirrored, turned, fps x2
  / /2) is far worse. **220819 (P01, P02, P08, P09): MediaPipe itself fails** -- both hands
  found on 3-20 % of the frames (2024: 98-99 %), a hand on 18-54 % of the notes, a fingertip
  on the key for 7-29 % under every reading and shift. By eye (a 220819 frame of P02): the
  players wear black motion-capture straps with markers over the backs of their hands and
  a marker cap over the wrists; the 2024 players have bare hands with small markers.
* **Rule (2026-12-23, after the diagnosis; Claude, for the user to confirm):** a session
  whose tag decision is unclear (< 80 %) is LEFT OUT of the hand evaluation when it has no
  valid or test player, with the reason in `SKH_tags.json` / `left_out.json` and in the
  report; a session WITH valid or test players still stops everything. This leaves out
  220819 (training players only, 158 clips). The pre-registered test is unchanged: valid
  P03 and test P04 / P06 / P07 are all 240828, where the landmarks work. No model change.
* Then `bash scripts/sky_all.sh start` runs `SKH_tags` again, then `SKH_eval` (GPU) and
  `SKH_report`. Later: whether MediaPipe can be made to work on 220819 (only matters for
  hands trained on SKY with the 2022 players).

### Part 10: results (runner, 2026-12-23, `SKH_tags` -> `SKH_eval` (2.1 min) -> `SKH_report`)

`results/SKH_report.txt`; 566 clips scored (240828 + 240523), 220819 left out (158 clips,
training players; MediaPipe found both hands on 12.0 % of its frames). Tags: 240828 SWAP
(98.4 % of 29,032 notes), 240523 SWAP (93.4 %). Hand + finger %, note-sequence decoder,
mean of 3 seeds, test players P04 / P06 / P07:

| method | hand A+B | h+f A+B | tier A | tier B | tier C | human (2,269) |
|---|---|---|---|---|---|---|
| KeyWise-H jitter 0 (chosen on P03) | 98.76 | 89.65 | 92.65 | 72.09 | 50.63 | 79.23 |
| KeyWise-H jitter 0.0025 | 98.79 | 89.81 | 92.74 | 72.68 | 49.78 | 80.71 |
| KeyWise-H jitter 0.005 | 98.73 | 88.25 | 91.23 | 70.86 | 49.73 | 80.51 |
| KeyWise-H jitter 0.01 | 98.41 | 84.13 | 86.99 | 67.39 | 48.42 | 76.45 |
| At Your Fingertips | 98.49 | 89.01 | 92.40 | 69.20 | 46.96 | 80.52 |
| key-ROI rule | 98.59 | 87.36 | 91.18 | 65.02 | 45.90 | 80.52 |
| nearest fingertip | 98.52 | 88.13 | 91.49 | 68.51 | 46.93 | 79.81 |
| pitch split C4 (hand only) | 79.79 | - | - | - | - | - |

* Level chosen on P03 (A+B, h+f, seq, seed mean): jitter 0 85.00 / 0.0025 84.95 / 0.005 83.61 /
  0.01 79.52 -> 0 (a tie with 0.0025).
* **Pre-registered criterion: NOT PASSED.** Hand 98.76 % >= 98 yes (seeds 98.75 / 98.52 /
  98.99); hand + finger 89.65 vs At Your Fingertips 89.01 = **+0.64 [+0.11, +1.18]**
  (clips resampled): significant, far below +5; 0 of 3 seeds pass alone (seeds 89.7 / 89.2
  / 90.0).
* Frame read-out: 89.66 at jitter 0, falls with jitter (88.00 / 80.91 / 70.25), as on PianoVAM.
* Per player (A+B, chosen level vs AYF, h+f): P04 90.1 vs 89.7, P06 88.4 vs 88.0, P07 90.5 vs
  89.4 (hand 97.8 / 99.4 / 99.1); valid P03 85.0 vs 84.8; training players (unseen too) P05
  83.6 vs 82.5 (hand 97.1), P08 (240523) 81.6 vs 78.8 (hand 93.7).
* Reading (not tested): (1) SKY's landmarks are clean (both hands on 99 % of the frames, a
  fingertip on the pressed key for 85-93 % of the notes), so the rules are already strong
  (AYF 89.0 here, 86.1 on PianoVAM's manual labels). On PianoVAM the model's gain sits where
  the landmarks are poor: on the 3 manual test recordings the key-ROI rule is 68.7 / 84.0 /
  94.7 % and the new cj0025 / cj01 runs 81-91 / 86-91 / 86-98 %. (2) The references cap what
  can be shown: the automatic labels agree with the human ones on 81.3 % (A+B); on the
  human-labelled notes every method is at 79-81 % (KeyWise-H 79.2, AYF 80.5; report only).
  (3) Timing: best landmark shift -3 label frames on SKY vs -1 on PianoVAM (not corrected,
  as pre-registered).
* Next, for the user and the professor (none started): robustness on SKY's clean landmarks
  (the PianoVAM corruption tests, pre-registered; no training); error analysis on the human
  labels (no training); KeyWise-H trained / fine-tuned on SKY with LOPO (new weights:
  professor first).

### Parts 11-13: fixed 2026-12-23 BEFORE running (after part 10's result; the user asked for all three)

**Part 11 -- robustness on SKY (no training, no model change).** Does KeyWise-H's PianoVAM
claim -- it holds up where the landmarks are bad, the rules do not -- hold on an independent
dataset? Test players P04 / P06 / P07, tiers A+B; PianoVAM's nine test-time damages with the
same code and the same draw per clip and damage (`hand_notes.perturb_track`): corners off by
1/4, 1/2, 1 key (0.005 / 0.01 / 0.02 of the width), landmark noise 0.1 / 0.25 key, hand tags
swapped on 5 / 20 % of the frames, a hand missing on 20 / 50 % of the frames. The 12 zero-shot
models (part 10) and the rules on the same damaged landmarks; every level and seed reported.
* Model that carries the claim: landmark damages = the level chosen on P03 (no jitter); wrong
  corners = jitter 1/4 key (PianoVAM round 2's setting for corners from a detector).
* Criterion per damage: KeyWise-H (note sequence, mean of 3 seeds) - At Your Fingertips, hand
  + finger, >= +5 points AND the 95 % CI (clips resampled) above 0.
* Primary damages = PianoVAM's headline ones: noise 1/4 key, tags swapped on 20 %, hands missing
  on 50 %, corners off by 1/2 key. **Robustness holds on SKY if all four hold**; the other
  five are reported only.

**Part 12 -- error analysis (diagnosis, decides nothing).** Test players, the chosen level
(no jitter) and At Your Fingertips, on the 2,269 hand-labelled notes and on tiers A+B: hand +
finger by kind of note (single / chord, white / black, register, labelled finger, hand), who
is right when the other is wrong, kinds of mistake (no decision, wrong hand, finger off by 1 /
2+, toward the thumb or the little finger), the commonest finger confusions, and -- where the
release's automatic label differs from the hand label -- which of the two each method gives.

**Part 13 -- KeyWise-H TRAINED on SKY (NEW WEIGHTS; same architecture; the user asked for it,
with a separate report for the professor).** Leave one player out over P03-P07 (as the notes):
fold Pk tests Pk; the four other professionals + P08 (240523) train; 220819 is left out
(MediaPipe fails there). Nothing is chosen (fixed recipe, fixed 3,000 steps, the last weights),
so no validation player. Training labels: tiers A+B (tier C ignored); clips with fewer than 64
notes do not train (the recipe's window) but are evaluated. Two recipes, 3 seeds each, 5 folds:
* `sky` = from scratch: `configs/hand_notes.yaml` unchanged, no corner jitter (SKY's corners
  are exact; PianoVAM round 2's rule);
* `skyft` = fine-tuned: the same, started from PianoVAM's `official_keyrel` model of the same
  seed, learning rate 1e-3 / 3 = 3e-4 (the ratio the note fine-tuning used, 6e-4 -> 2e-4).
* Evaluation pooled over the folds (558 clips), on the notes and labels of part 10, against the
  rules and the zero-shot model (no jitter; that level was chosen on P03, also a test fold
  here; 0 and 1/8 key were tied).
* **Primary criterion: `skyft`, note sequence, mean of 3 seeds, tiers A+B: hand >= 98 % AND
  hand + finger >= At Your Fingertips + 5** (the rule of part 10). Reported with 95 % CIs:
  sky / skyft - AYF, - zero-shot, skyft - sky, on A+B and on the human labels (human: report
  only). Caveat written now: the models learn from the release's automatic labels, so a gain on
  those labels can be learning the labeller; the hand-labelled notes are the check.

Runbook (SERVER, after `git pull`): `bash scripts/sky_all.sh start` runs jobs SKH_robust ->
SKH_robust_report -> SKH_errors -> SKH_lopo_scratch -> SKH_lopo_ft -> SKH_lopo_report
(`scripts/jobs_sky.txt` parts 11-13; ~15 min + ~5 min + ~5 h).

### Parts 11-13: results (runner, 2026-12-23, all 6 jobs done; robustness 7.2 min, 30 trainings 7.5-7.8 min each)

**Part 11, robustness (`results/SKH_robust.txt`): pre-registered verdict DOES NOT HOLD (3 of 4
primary damages).** Test P04 / P06 / P07, A+B, 33,705 notes, hand + finger %, note sequence,
mean of 3 seeds:

| damage | jit 0 | jit 1/8 | jit 1/4 | jit 1/2 | AYF | key-ROI | tip | hand: jit 0 / jit 1/4 / AYF |
|---|---|---|---|---|---|---|---|---|
| clean | 89.6 | 89.8 | 88.3 | 84.1 | 89.0 | 87.4 | 88.1 | 98.8 / 98.7 / 98.5 |
| corners 1/4 key | 62.3 | 84.3 | 87.0 | 83.5 | 61.7 | 62.6 | 61.1 | 96.1 / 98.6 / 97.1 |
| corners 1/2 key | 44.8 | 64.5 | 79.0 | 82.4 | 44.8 | 46.4 | 44.4 | 89.1 / 97.5 / 93.6 |
| corners 1 key | 28.4 | 37.8 | 54.9 | 74.2 | 29.5 | 30.2 | 29.2 | 75.7 / 89.5 / 83.5 |
| noise 0.1 key | 89.6 | 89.8 | 88.2 | 84.1 | 88.8 | 87.1 | 87.8 | 98.8 / 98.7 / 98.5 |
| noise 1/4 key | 89.1 | 89.6 | 87.9 | 83.9 | 87.3 | 86.3 | 85.1 | 98.7 / 98.7 / 98.5 |
| tags swapped 5 % | 89.2 | 89.2 | 87.5 | 83.1 | 85.4 | 84.1 | 84.0 | 98.3 / 98.2 / 94.5 |
| tags swapped 20 % | 84.3 | 83.6 | 81.3 | 77.2 | 71.9 | 71.0 | 70.5 | 92.8 / 92.6 / 79.7 |
| hand missing 20 % | 88.8 | 89.1 | 87.1 | 81.9 | 71.8 | 82.4 | 70.5 | 97.9 / 98.5 / 79.2 |
| hand missing 50 % | 82.8 | 84.4 | 80.9 | 74.2 | 52.1 | 71.3 | 44.9 | 93.2 / 97.7 / 57.6 |

* Criterion (KeyWise-H - AYF >= +5 and CI > 0): PRIMARY corners 1/2 key (jitter 1/4) 79.0 vs
  44.8 = +34.2 [+29.5, +38.6] holds; noise 1/4 key (jitter 0) 89.1 vs 87.3 = **+1.8 [+1.2,
  +2.5] does not hold**; tags 20 % +12.3 [+11.4, +13.2] holds; hands missing 50 % +30.6 [+29.4,
  +31.9] holds. Secondary (report only): corners 1/4 key +25.3, 1 key +25.4, drop 20 % +17.0
  hold; noise 0.1 +0.8, swap 5 % +3.8 do not.
* Reading (not tested): noise hurts NO method here (AYF 89.0 -> 87.3, model 89.6 -> 89.1),
  and on PianoVAM it did not hurt the rule either (key-ROI 85.9 -> 85.4; model 93.2): there the
  "+7.8 under noise" was the clean gap. So this damage cannot separate the methods; with a
  clean gap of +0.6 it could not pass. Not a reason to change the verdict, which stays
  "does not hold". Where a damage does hurt the rules (swapped tags, missing hands, wrong
  corners), the model's lead replicates on SKY, larger than the +5 asked: the rules lose 17-44
  points, the model 5-9. As on PianoVAM, wrong corners need the jitter-trained model (no
  jitter: 44.8 = the rules).

**Part 12, error analysis (`results/SKH_errors.txt`; diagnosis only, zero-shot model jitter 0
vs AYF, test players).**
* Hand-labelled notes (2,269): 79.2 vs 80.5. Hardest for both: right hand (73.0 vs 75.5), C5
  and above (67.5 vs 71.7), labelled fingers 3 / 4 (64.4 / 58.9 vs 67.5 / 62.0); easiest:
  below C3 (94.3 both), finger 5 (93.2 vs 88.0). Chords 82.2 = 82.3; single notes 76.4 vs 78.8.
* Mistakes are the finger, not the hand: wrong hand 0.4 / 0.5 %, finger off by one 17.8 /
  17.3 %, off by 2+ 2.6 / 1.7 %. KeyWise-H errs toward the little finger (14.0 % vs AYF
  10.7 %; AYF toward the thumb 8.3 vs 6.4); its commonest confusion is 4 -> 5 (20 % of its
  finger mistakes; AYF 16 %).
* **The labels disagree with each other:** on 468 of the 2,269 hand-labelled notes (20.6 %)
  the release's motion-capture label differs from the hand label. There both video methods
  give the motion-capture label (62.9 / 61.5 %), rarely the hand label (30.3 / 32.1 %). Where
  the two labels agree (1,801 notes): KeyWise-H 91.9 %, AYF 93.1 %. So the ~80 % on the hand
  labels is mostly these 468 notes: landmarks from the video and motion capture agree there,
  the annotators chose another finger (we cannot tell who is right).
* Tiers A+B (33,705): +0.6 overall; KeyWise-H ahead in chords (+0.9), below C3 (+2.6), fingers
  4 / 5 (+2.4 / +3.6), left hand (+1.4); level elsewhere.

**Part 13, KeyWise-H trained on SKY (`results/SKH_lopo.txt`, NEW WEIGHTS): pre-registered
criterion NOT PASSED.** All 30 trainings ran (3,000 steps, last weights); the fine-tuned runs
loaded `official_keyrel/official_s<seed>`; in every fold 185-190 of the 450-463 training clips
(13-15 % of the labelled notes; 263-275 clips, 42.8k-49.6k notes train) have fewer than 64
notes and do not train (the recipe's window, fixed in advance). Pooled 558 clips (62,737 notes A+B), mean of 3 seeds:

| method | hand | h+f A+B | tier A | tier B | tier C | human (2,269) | seeds h+f |
|---|---|---|---|---|---|---|---|
| `skyft` fine-tuned, seq (primary) | 98.85 | 88.91 | 92.18 | 72.18 | 61.46 | 81.62 | 88.9 / 89.0 / 88.8 |
| `skyft` frame read-out | 98.75 | 88.79 | 92.02 | 72.30 | 60.41 | 81.50 | 88.7 / 88.9 / 88.7 |
| `sky` from scratch, seq | 98.80 | 88.09 | 91.50 | 70.64 | 60.80 | 80.71 | 88.1 / 88.1 / 88.0 |
| `sky` frame read-out | 98.72 | 88.32 | 91.66 | 71.22 | 59.97 | 80.86 | 88.4 / 88.3 / 88.3 |
| zero-shot (part 10), seq | 98.41 | 87.11 | 90.73 | 68.58 | 58.69 | 79.23 | 87.2 / 86.7 / 87.4 |
| At Your Fingertips | 98.31 | 86.42 | 90.35 | 66.33 | 56.94 | 80.52 | |
| key-ROI rule | 98.48 | 85.17 | 89.74 | 61.83 | 56.08 | 80.52 | |
| nearest fingertip | 98.30 | 85.35 | 89.19 | 65.72 | 56.40 | 79.81 | |
| pitch split C4 | 79.42 | - | | | | | |

* Criterion: hand 98.85 >= 98 yes; hand + finger 88.91 vs AYF 86.42 = **+2.49 [+2.01, +2.99]**,
  needed +5 -> **NOT PASSED**.
* A+B, all significant: sky - AYF +1.66 [+1.23, +2.11]; sky - zero-shot +0.98 [+0.60, +1.38];
  skyft - AYF +2.49; skyft - zero-shot +1.80 [+1.38, +2.22]; skyft - sky +0.83 [+0.62, +1.02].
  Fine-tuned > from scratch > zero-shot, every seed within 0.2.
* Human labels, all **not significant**: sky - AYF +0.19 [-1.58, +1.05]; skyft - AYF +1.10
  [-0.41, +2.46]; skyft - zero-shot +2.39 [+0.00, +3.58]; skyft - sky +0.91 [-0.45, +1.41].
* Per fold (skyft vs AYF): P03 86.4 vs 84.8, P04 91.4 vs 89.7, P05 85.2 vs 82.5, P06 90.7 vs
  88.0, P07 92.9 vs 89.4 (ahead in all 5). Gain mostly on tiers B / C (+5.9 / +4.5; tier A +1.8).
* The note-sequence part adds nothing on SKY (seq = frame read-out within 0.3).
* Reading (not tested): the pre-registered caveat applies. The gain is on the labels the
  model learns from and does not show on the hand labels, where part 12 says the remaining
  disagreement is mostly between the two kinds of label.

**Parts 10-13 together (reading for the user and the professor; no further run proposed).**
On SKY's clean landmarks a learned hand model is only a little better than the best rule
(+0.6 zero-shot, +2.5 trained on SKY, both on the automatic labels; nothing measurable on
the hand labels). Where the landmarks are damaged (swapped tags, missing hands, wrong corners
with jitter training) its lead replicates on an independent dataset (+12 to +34). For paper 2:
the hand model's case is robustness to poor landmarks (e.g. video in the wild), not accuracy
on clean studio landmarks. Both pre-registered tests (part 10, part 11) and part 13's criterion
failed and are reported as such. Not done, on purpose: any new recipe (e.g. a shorter window
for the short clips) would be chosen after seeing these test results.
