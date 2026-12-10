"""SKY-Piano support: loader (split by player, per-clip video offset, exclusions, corners
per camera set-up), labels on the video's clock, the corner guard, the config = the
paper recipe. No video or GPU needed.

    cd vision_transcription && python -m pytest tests/test_sky.py -q
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pianovam_vision.config import load_config, load_yaml
from pianovam_vision.keyboard import perspective_matrix
from pianovam_vision.labels import read_reference, reference_path
from pianovam_vision.metadata import (load_r3_corners, load_recordings_skypiano, recordings_from_cfg,
                                      sky_group, sky_session_key)

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": [1, 2, 5, 8, 9], "valid": [3], "test": [4, 6, 7]}

# (path, participant, task, piece, round, session, top offset or "" (not measured) or None (no top))
CLIPS = [
    ("data/P01/technique2/arpeggio_fast/r1", 1, "technique2", "arpeggio_fast", 1, "220819", "-0.0043"),
    ("data/P02/technique1/fink_7/r2", 2, "technique1", "fink_7", 2, "220819", ""),        # not measured
    ("data/P03/graded/bach_minuet_g/r1", 3, "graded", "bach_minuet_g", 1, "240828", "-0.150"),
    ("data/P04/graded/clementi_op36_no1/r1", 4, "graded", "clementi_op36_no1", 1, "240828", "-0.102"),
    ("data/P05/free/scriabin_sonata_no_2/r1", 5, "free", "scriabin_sonata_no_2", 1, "240828", "-0.120"),
    # 240523: whole takes, piece_id and round EMPTY in performances.csv (as in v0.3.16)
    ("data/P08/takes/240523_T9_P1_t1", 8, "free", "", "", "240523", "1.338"),
    ("data/P08/takes/240523_T9_P2_t1", 8, "free", "", "", "240523", "0.020"),
    ("data/P10/technique1/fink_4/r1", 10, "technique1", "fink_4", 1, "221112", None),      # no top
    ("data/P07/technique2/scale_fast/r1", 7, "technique2", "scale_fast", 1, "240828", None),  # no top
]


def _tree(tmp_path: Path, notes=((0.30, 60), (1.00, 64))) -> Path:
    import pretty_midi

    root = tmp_path / "Sky_piano_v0316"
    (root / "metadata").mkdir(parents=True)
    with open(root / "metadata/performances.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "participant_id", "group", "task", "piece_id", "round", "session"])
        for path, pid, task, piece, rnd, ses, _ in CLIPS:
            w.writerow([path, pid, "professional", task, piece, rnd, ses])
    with open(root / "metadata/videos.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["release_path", "view", "video_offset_s", "method"])
        for path, *_, off in CLIPS:
            if off is not None:
                w.writerow([f"{path}/top.mp4", "Top", off, "audio" if off else "unmeasured"])
                w.writerow([f"{path}/left.mp4", "Left", "0.5", "audio"])      # never used
    for path, *_ in CLIPS:
        d = root / path
        d.mkdir(parents=True)
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(0)
        inst.notes += [pretty_midi.Note(velocity=64, pitch=p, start=t, end=t + 0.2) for t, p in notes]
        pm.instruments.append(inst)
        pm.write(str(d / "midi.mid"))
    return root


def test_session_and_camera_setup_names():
    assert sky_session_key("2024-08-28") == "240828" and sky_session_key(220819) == "220819"
    assert sky_group("240828", "4") == "240828_P04"


def test_loader_split_by_player_offsets_and_exclusions(tmp_path):
    root = _tree(tmp_path)
    rep = {}
    recs = load_recordings_skypiano(root, splits=SPLITS, report=rep)
    by = {r.record_time: r for r in recs}
    assert sorted(by) == ["P01_technique2_arpeggio_fast_r1", "P03_graded_bach_minuet_g_r1",
                          "P04_graded_clementi_op36_no1_r1", "P05_free_scriabin_sonata_no_2_r1",
                          "P08_free_240523_T9_P1_t1", "P08_free_240523_T9_P2_t1"]
    r = by["P04_graded_clementi_op36_no1_r1"]
    assert (r.split, r.performer, r.subset, r.session) == ("test", "P04", "P04", "240828_P04")
    assert r.label_shift == pytest.approx(0.102) and r.offset_method == "audio"
    assert r.video_filename == "data/P04/graded/clementi_op36_no1/r1/top.mp4"
    assert r.label_filename == "data/P04/graded/clementi_op36_no1/r1/midi.mid"
    assert np.isnan(r.corners).all()                          # no corners file yet
    assert by["P03_graded_bach_minuet_g_r1"].split == "valid"
    assert by["P08_free_240523_T9_P1_t1"].session == "240523_P08"       # a whole take
    assert by["P08_free_240523_T9_P1_t1"].piece == "240523_T9_P1_t1"
    assert rep == {"train: used": 4, "valid: used": 1, "test: used": 1,
                   "train: video_offset_s not measured": 1, "no top video": 1,
                   "session not used": 1}
    # with require_offset=False the unmeasured clip comes back, unshifted
    recs2 = load_recordings_skypiano(root, splits=SPLITS, require_offset=False)
    r2 = {r.record_time: r for r in recs2}["P02_technique1_fink_7_r2"]
    assert r2.label_shift == 0.0 and r2.offset_method == "unmeasured"


def test_loader_errors_name_the_problem(tmp_path):
    root = _tree(tmp_path)
    with pytest.raises(ValueError, match="player 3 is in two splits"):
        load_recordings_skypiano(root, splits={"train": [3], "valid": [3]})
    with pytest.raises(KeyError, match="no corners"):
        load_recordings_skypiano(root, splits=SPLITS, corners={"240828_P04": np.zeros((4, 2))})
    (root / "metadata/videos.csv").unlink()
    with pytest.raises(FileNotFoundError, match="v0.3.16"):
        load_recordings_skypiano(root, splits=SPLITS)


def test_labels_move_onto_the_video_clock(tmp_path):
    root = _tree(tmp_path)
    cfg = load_config(ROOT / "configs/sky.yaml", [f"data.root={root.as_posix()}"])
    by = {r.record_time: r for r in recordings_from_cfg(cfg)}
    # 240828: video_offset_s -0.102 -> every note 0.102 s later on the video
    notes = read_reference(by["P04_graded_clementi_op36_no1_r1"], cfg)
    assert [round(n.onset, 3) for n in notes] == [0.402, 1.102]
    assert [round(n.offset, 3) for n in notes] == [0.602, 1.302]
    # 240523 take: +1.338 s -> the first note happens before the video starts: dropped
    notes = read_reference(by["P08_free_240523_T9_P1_t1"], cfg)
    assert [round(n.onset, 3) for n in notes] == []                     # 1.00 - 1.338 < 0 too
    assert reference_path(by["P01_technique2_arpeggio_fast_r1"], cfg) == \
        root / "data/P01/technique2/arpeggio_fast/r1/midi.mid"


def test_warp_refuses_missing_corners():
    with pytest.raises(ValueError, match="corners missing"):
        perspective_matrix(np.full((4, 2), np.nan, np.float32), 1408, 112)
    m = perspective_matrix(np.array([[0, 0], [1408, 0], [1408, 112], [0, 112]], np.float32), 1408, 112)
    assert np.allclose(m, np.eye(3), atol=1e-6)


def test_corners_file_per_camera_setup(tmp_path):
    root = _tree(tmp_path)
    q = [[100, 400], [1800, 400], [1800, 600], [100, 600]]
    groups = ["220819_P01", "240828_P03", "240828_P04", "240828_P05", "240523_P08"]
    p = tmp_path / "sky_corners.json"
    p.write_text(json.dumps({"format": "corners_v1", "corners": {g: q for g in groups}}))
    corners = load_r3_corners(p)
    recs = load_recordings_skypiano(root, splits=SPLITS, corners=corners)
    assert all(np.allclose(r.corners, q) for r in recs) and len(recs) == 6
    cfg = load_config(ROOT / "configs/sky.yaml", [f"data.root={root.as_posix()}", f"data.sky_corners={p.as_posix()}"])
    assert len(recordings_from_cfg(cfg)) == 6


def test_sky_config_is_the_paper_recipe():
    sky, vam = load_yaml(ROOT / "configs/sky.yaml"), load_yaml(ROOT / "configs/vam_full.yaml")
    for block in ("model", "labels", "decode", "infer", "augment", "keyboard"):
        assert sky[block] == vam[block], block              # incl. decode_height 720
    assert sky["train"] == dict(vam["train"], out_dir="runs/sky_full")
    d = sky["data"]
    assert d["format"] == "skypiano" and d["cache_reader"] == "cv2" and d["exclude_records"] == []
    assert d["sky_splits"] == SPLITS and d["sky_require_offset"] is True
    players = [p for ids in d["sky_splits"].values() for p in ids]
    assert len(players) == len(set(players))                # no player in two splits
    assert d["sky_sessions"] == ["220819", "240523", "240828"]
    over = sky["profiles"]["dib"]["overrides"]
    assert over["data.root"].endswith("Sky_piano_v0316") and over["data.strip_cache"].endswith("sky_w1408_h112_dh720")


def test_check_data_reports_the_sky_split(tmp_path, monkeypatch, capsys):
    from pianovam_vision import check_data

    root = _tree(tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_data", "--config", str(ROOT / "configs/sky.yaml"),
                                      f"data.root={root.as_posix()}"])
    check_data.main()
    out = capsys.readouterr().out
    assert "keyboard corners: set" in out                    # configs/sky_corners.json
    assert "test : players P04; camera set-ups 240828_P04; 1 clips" in out
    assert "'train: video_offset_s not measured': 1" in out
    assert "label shift ms min/median/max +102/+102/+102" in out


@pytest.mark.parametrize("name", ["sky_corners_hand.json", "sky_corners.json"])
def test_sky_corners_files_are_complete_and_oriented(name):
    from pianovam_vision.metadata import SKY_ORIENTATIONS

    c = load_r3_corners(ROOT / "configs" / name)
    assert sorted(c) == ["220819_P01", "220819_P02", "220819_P08", "220819_P09", "240523_P08",
                         "240828_P03", "240828_P04", "240828_P05", "240828_P06", "240828_P07"]
    for s, q in c.items():
        a0_back, c8_back, c8_front, a0_front = q
        rot = SKY_ORIENTATIONS[s.split("_")[0]] == "rot180"
        assert (a0_back[0] > c8_back[0]) == rot            # A0 at the image's right in 240828
        assert (a0_front[1] < a0_back[1]) == rot           # key fronts towards the player
        assert 1300 < abs(c8_back[0] - a0_back[0]) < 1750  # the whole keyboard, 88 keys


def test_refined_sky_corners_stay_close_to_the_checked_ones():
    hand = load_r3_corners(ROOT / "configs/sky_corners_hand.json")
    ref = load_r3_corners(ROOT / "configs/sky_corners.json")
    assert max(float(np.abs(ref[s] - hand[s]).max()) for s in hand) < 3.0
