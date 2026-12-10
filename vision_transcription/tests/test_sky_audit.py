"""SKY-Piano audit on a tiny synthetic copy (no real data, no GPU).

    cd vision_transcription && python -m pytest tests/test_sky_audit.py -q
"""
import csv
from pathlib import Path

import numpy as np
import pytest

from pianovam_vision import sky_audit as A

pretty_midi = pytest.importorskip("pretty_midi")
cv2 = pytest.importorskip("cv2")

HEADER = ["onset", "offset", "pitch", "velocity", "hand", "finger", "tier",
          "ambiguity", "candidates", "confidence"]
# (onset, pitch, hand, finger, tier): a right-hand chord C4-E4-G4 = 1-3-5 and a
# left-hand chord C3-G3 = 5-1 (1 = thumb), then single notes
NOTES = [(0.50, 60, "R", 1, "A"), (0.50, 64, "R", 3, "A"), (0.51, 67, "R", 5, "B"),
         (0.52, 48, "L", 5, "A"), (0.52, 55, "L", 1, "A"),
         (1.10, 62, "R", 2, "C"), (1.70, 50, "L", 4, "A"), (2.30, 65, "R", 4, "A")]


def _midi(path: Path, onsets, pitches, pedal=True):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    for t, p in zip(onsets, pitches):
        inst.notes.append(pretty_midi.Note(velocity=70, pitch=int(p), start=float(t), end=float(t) + 0.3))
    if pedal:
        inst.control_changes += [pretty_midi.ControlChange(64, 100, 0.4),
                                 pretty_midi.ControlChange(64, 0, 2.0)]
    pm.instruments.append(inst)
    pm.write(str(path))


def _video(path: Path, seconds=3.0, fps=30.0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(int(seconds * fps)):
        w.write(np.full((48, 64, 3), i % 255, np.uint8))
    w.release()


@pytest.fixture
def sky(tmp_path):
    root = tmp_path / "Sky_piano"
    played = root / "data/P01/technique1/scale_c/r1"
    quant = root / "data/P03/graded/clementi/r1"
    take = root / "data/P03/takes/240828_t01"
    free = root / "data/P08/takes/240523_t02"            # a performance stored as a whole take
    for d in (played, quant, take, free, root / "metadata"):
        d.mkdir(parents=True)
    _midi(played / "midi.mid", [n[0] for n in NOTES], [n[1] for n in NOTES])
    with open(played / "fingering.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for t, p, h, fi, ti in NOTES:
            w.writerow([t, t + 0.3, p, 70, h, fi, ti, 0, "", 0.9])
    _video(played / "top.mp4")
    rng = np.random.default_rng(0)
    grid = 0.037 + 0.125 * np.sort(rng.choice(np.arange(1, 40), 20, replace=False))
    _midi(quant / "midi.mid", grid, 60 + rng.integers(-12, 12, 20), pedal=False)
    _video(quant / "top.mp4", seconds=6.0, fps=59.94)
    _midi(take / "midi.mid", grid, np.full(20, 60), pedal=False)
    _midi(free / "midi.mid", grid, np.full(20, 62), pedal=False)
    _video(free / "top.mp4", seconds=6.0, fps=59.94)
    with open(root / "metadata/performances.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "participant_id", "task", "piece_id", "session"])
        w.writerow(["data/P01/technique1/scale_c/r1", "1", "technique1", "scale_c", "220819"])
        w.writerow(["data/P03/graded/clementi/r1", "3", "graded", "clementi", "240828"])
        w.writerow(["data/P08/takes/240523_t02", "8", "free", "chopin", "240523"])
    return root


def test_session_key_and_grid():
    assert A.session_key("2022-08-19") == "220819"
    assert A.session_key(240828) == "240828"
    t = 0.041 + 0.125 * np.arange(30)                       # any phase of the grid
    r, frac = A.grid_stats(t)
    assert r > 0.999 and frac == 1.0
    played = np.random.default_rng(1).uniform(0, 30, 200)
    assert A.grid_stats(played)[0] < 0.3
    chords = np.repeat(np.random.default_rng(2).uniform(0, 30, 20), 4)  # counted once
    assert A.grid_stats(chords)[0] < 0.6


def test_fingering_columns_and_values():
    c = A.fingering_columns(HEADER)
    assert (c["onset"], c["pitch"], c["hand"], c["finger"], c["tier"]) == (0, 2, 4, 5, 6)
    c2 = A.fingering_columns(["note_onset_s", "midi_pitch", "hand_label", "finger_id", "tier",
                              "finger_candidates", "confidence"])
    assert (c2["onset"], c2["pitch"], c2["hand"], c2["finger"]) == (0, 1, 2, 3)
    assert A.norm_hand("left") == "L" and A.norm_hand("RH") == "R"
    assert A.norm_finger("R3") == 3 and A.norm_finger("") is None


def test_audit_end_to_end(sky, tmp_path, capsys):
    out = tmp_path / "out"
    A.main(["--root", str(sky), "--out", str(out), "--workers", "1", "--no_ffprobe"])
    text = capsys.readouterr().out
    rows = {r["clip"]: r for r in csv.DictReader(open(out / "clips.csv", newline=""))}
    played, quant = rows["P01/technique1/scale_c/r1"], rows["P03/graded/clementi/r1"]
    # quantisation found in the 2024 clip only, whatever the grid phase
    assert float(quant["R125_on"]) > 0.99 and float(quant["grid_on"]) == 1.0
    assert float(played["R125_on"]) < 0.9
    assert "sessions 240523, 240828 -> re-download" in text
    # video header: fps and length; video minus MIDI end
    assert abs(float(quant["fps"]) - 59.94) < 0.01 and abs(float(played["video_s"]) - 3.0) < 0.05
    assert abs(float(played["video_minus_midi"]) - (3.0 - 2.6)) < 0.05
    # fingering rows all match MIDI notes; pedal: note-offs inside the pedal counted
    assert float(played["f_match"]) == 1.0 and float(played["midi_covered"]) == 1.0
    assert 0 < float(played["off_in_pedal"]) < 1
    # semantics: right-hand chords "same" direction, left-hand "opposite" (1 = thumb)
    assert "R tiers A+B: same 3, opposite 0" in text
    assert "L tiers A+B: same 0, opposite 1" in text
    assert "left hand lower on average in" in text
    # sessions from performances.csv; the take is read
    assert played["session"] == "220819" and quant["session"] == "240828"
    assert played["pianist"] == "P01"
    # the performance kept under takes/ is a clip (session, task from the metadata),
    # the other take stays a take
    free = rows["P08/takes/240523_t02"]
    assert (free["session"], free["task"], free["piece"], free["usable"]) == ("240523", "free", "chopin", "1")
    takes = list(csv.DictReader(open(out / "takes.csv", newline="")))
    assert [t["take"] for t in takes] == ["P03/takes/240828_t01"]
    assert "rows have no folder on disk" not in text
    assert "metadata/videos.csv missing" in text


def test_audit_v0316_offsets_and_human_labels(sky, tmp_path, capsys):
    import gzip

    played = sky / "data/P01/technique1/scale_c/r1"
    with gzip.open(played / "fingering_human.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["note_idx", "hand", "finger"])
        for i, (t, p, h, fi, ti) in enumerate(NOTES):
            w.writerow([i, h, 2 if i == 1 else fi])          # one finger differs (a tier-A note)
    with open(sky / "metadata/videos.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["release_path", "view", "video_offset_s", "method"])   # as in v0.3.16
        w.writerow(["data/P01/technique1/scale_c/r1/top.mp4", "Top", "0.2", "audio"])
        w.writerow(["data/P01/technique1/scale_c/r1/left.mp4", "Left", "0.9", "audio"])
        w.writerow(["data/P03/graded/clementi/r1/top.mp4", "Top", "", ""])   # not measured
    out = tmp_path / "out16"
    A.main(["--root", str(sky), "--out", str(out), "--workers", "1", "--no_ffprobe"])
    text = capsys.readouterr().out
    rows = {r["clip"]: r for r in csv.DictReader(open(out / "clips.csv", newline=""))}
    r = rows["P01/technique1/scale_c/r1"]
    # clip time = MIDI time - offset: first note 0.5 -> 0.3 s, last note end 2.6 -> 2.4 s
    assert float(r["video_offset_s"]) == 0.2 and abs(float(r["first_on_clip"]) - 0.3) < 1e-6
    assert abs(float(r["video_minus_midi_clip"]) - (3.0 - 2.4)) < 0.05
    assert "usable clips WITHOUT video_offset_s: 2" in text
    # automatic vs human: 8 notes, every hand right, one finger wrong (tier A+B: 6 of 7)
    assert float(r["human_hand_agree"]) == 1.0 and abs(float(r["human_hf_agree"]) - 7 / 8) < 1e-6
    assert "hand 100.0%, hand+finger 85.7%" in text
    assert float(r["top_mb"]) > 0


def test_release_download_dry_run_and_guard(sky, tmp_path, monkeypatch, capsys):
    from pianovam_vision import sky_release as SR

    sha = "0af1c2bf6d3e" + "0" * 28
    remote = {"data/P01/x/r1/top.mp4": ("h1", 2_000_000_000, True),
              "data/P01/x/r1/audio.wav": ("h2", 5_000_000_000, True),
              "data/P01/x/r1/hand.csv.gz": ("h3", 100_000_000, True),
              "data/P01/x/r1/fingering.csv.gz": ("h4", 10_000, False),
              "data/P01/takes/240828_t1/midi.mid": ("h5", 5_000, False),
              "metadata/videos.csv": ("h6", 5_000, False)}
    monkeypatch.setattr(SR, "_remote", lambda repo, rev: (remote, sha, ["v0.3.16"]))
    assert SR.download(tmp_path / "new", "v0.3.16", tmp_path / "o", dry_run=True) == 0
    text = capsys.readouterr().out
    assert "4 of 6 files, 2.00 GB" in text               # no audio, no motion capture
    assert not (tmp_path / "new").exists()               # a dry run writes nothing
    # a folder that holds another release (the v0.3.5 copy) is refused
    m = sky / SR.META_DIR / "metadata" / "performances.csv.metadata"
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text("\n".join(["043fbd896a95" + "1" * 28, "etag", "1700000000", ""]))
    with pytest.raises(SystemExit, match="another release"):
        SR.download(sky, "v0.3.16", tmp_path / "o", dry_run=True)
    assert SR.matches("data/P08/takes/240523_t02/top.mp4", SR.KEYWISE_FILES)
    assert not SR.matches("data/P08/takes/240523_t02/left.mp4", SR.KEYWISE_FILES)


def test_release_diff(sky, tmp_path, capsys):
    from pianovam_vision import sky_release as SR

    meta = sky / SR.META_DIR
    mid = "data/P01/technique1/scale_c/r1/midi.mid"
    top = "data/P03/graded/clementi/r1/top.mp4"
    perf = "metadata/performances.csv"
    for p, etag in ((top, "aaa"), (mid, "old-blob")):
        (meta / (p + ".metadata")).parent.mkdir(parents=True, exist_ok=True)
        (meta / (p + ".metadata")).write_text("\n".join(["043fbd896a95", etag, "1700000000", ""]))
    remote = {
        top: ("aaa", 10_000_000, True),                              # same (LFS etag)
        "data/P08/takes/240523_t02/top.mp4": ("bbb", 2_000_000_000, True),  # no etag: unknown
        mid: ("0" * 40, 500, False),                                 # small file, new content
        perf: (SR.git_blob_id(sky / perf), 300, False),              # same (hashed here)
        "metadata/videos.csv": ("ccc", 100, False),                   # new in the release
    }
    status = SR.compare(sky, "v0.3.16", tmp_path / "rel", remote=remote)
    assert status[top] == "same" and status[perf] == "same"
    assert status[mid] == "changed" and status["metadata/videos.csv"] == "new"
    assert status["data/P08/takes/240523_t02/top.mp4"] == "unknown"
    assert status["data/P03/takes/240828_t01/midi.mid"] == "gone"
    assert SR.kind_of(mid) == "midi" and SR.kind_of(perf) == "metadata"
    assert SR.session_of("data/P08/takes/240523_t02/top.mp4", {}) == "240523"
    assert SR.session_of(mid, {"P01/technique1/scale_c/r1": "220819"}) == "220819"
    changed = (tmp_path / "rel" / "changed_files.txt").read_text().split()
    assert changed == ["data/P01/technique1/scale_c/r1/midi.mid", "metadata/videos.csv"]
    text = capsys.readouterr().out
    assert "midi" in text and "220819" in text
