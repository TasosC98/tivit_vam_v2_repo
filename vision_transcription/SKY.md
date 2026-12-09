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
* **The camera / keyboard is not identical for all players of 220819**: the white-key
  front edge sits ~10-25 px higher or lower from player to player, and the strip behind
  the black keys is visible for P02 but covered for P01. 240828 looks the same for all
  five players (within a few px). So corners are exported per session AND per player.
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
corrects. It is a geometric model of the 88-key keyboard, not a trained network: it finds
the black keys in the session picture (dark blobs inside the bright white-key band), puts
them in order with the 2-3 pattern, fits the strip homography to their back and front
ends, and polishes with the black-key / white-key-gap fit of `corners.py refine` (no
labels). The tool then shows, per picture, the detector's first guess (dashed), its
refined corners (the start, solid) and how sure it is (black keys found, fit error), so
the pictures that need a human look come first.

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
```

## 4. Results

(after the runs)
