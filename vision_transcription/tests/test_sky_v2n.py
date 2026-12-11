"""SKY-Piano in V2N's input layout (pianovam_vision/sky_v2n.py): margin geometry, the data
folder against our loader, the refusals, collecting V2N's predictions. No video, GPU or
V2N code needed (the HDF5 checks run on the server, in V2N's venv).

    cd vision_transcription && python -m pytest tests/test_sky_v2n.py -q
"""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from pianovam_vision import sky_v2n
from pianovam_vision.sky_v2n import MANIFEST, TSV_HEADER, build, check, collect, v2n_corners
from test_sky import _tree   # the fake SKY-Piano tree of the loader tests

ROOT = Path(__file__).resolve().parents[1]
CFG = str(ROOT / "configs" / "sky.yaml")


def test_margin_is_v2ns_bottom_margin_on_a_pianovam_keyboard():
    # a PianoVAM-like keyboard: 1673 px wide, player below -> exactly V2N's +100 px in y
    c = [[100, 300], [1773, 300], [1773, 477], [100, 477]]
    out, m = v2n_corners(c)
    assert m == pytest.approx(100.0)
    assert np.allclose(out, [[100, 300], [1773, 300], [1773, 577], [100, 577]])


def test_margin_points_to_the_player_on_the_turned_camera():
    # 240828 (rot180): A0 at the image's right, key backs BELOW the front edge -> margin goes up
    c = [[1800, 700], [127, 700], [127, 523], [1800, 523]]
    out, m = v2n_corners(c)
    assert m == pytest.approx(100.0)
    assert np.allclose(out[2:], [[127, 423], [1800, 423]]) and np.allclose(out[:2], c[:2])
    # half as wide a keyboard -> half the margin; NaN corners are refused
    assert v2n_corners(np.array(c) / 2)[1] == pytest.approx(50.0)
    with pytest.raises(ValueError):
        v2n_corners(np.full((4, 2), np.nan))


def _sky(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    for d in root.glob("data/**/midi.mid"):
        (d.parent / "top.mp4").write_bytes(b"video")          # the loader needs no video, build does
    monkeypatch.setattr(sky_v2n, "_link", lambda src, dst: shutil.copyfile(src, dst))  # no symlinks on Windows
    return root, [f"data.root={root.as_posix()}"]


def test_build_writes_v2ns_layout_from_our_loader(tmp_path, monkeypatch):
    root, ov = _sky(tmp_path, monkeypatch)
    out = tmp_path / "v2n_sky"
    man = build(CFG, out, ov)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    by = {m["record_time"]: m for m in meta.values()}
    # the loader's clips, minus the train take whose notes all come before the video
    assert sorted(by) == ["P01_technique2_arpeggio_fast_r1", "P03_graded_bach_minuet_g_r1",
                          "P04_graded_clementi_op36_no1_r1", "P05_free_scriabin_sonata_no_2_r1",
                          "P08_free_240523_T9_P2_t1"]
    assert man["train_left_out_no_notes"] == ["P08_free_240523_T9_P1_t1"]
    assert man["clips"] == {"train": 3, "valid": 1, "test": 1}
    assert by["P04_graded_clementi_op36_no1_r1"]["split"] == "test"
    # TSV = KeyWise's reference on the video's clock (video_offset_s -0.102 -> +0.102 s)
    rows = (out / "TSV" / "P04_graded_clementi_op36_no1_r1.tsv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == TSV_HEADER
    assert rows[1:] == ["0.402000\t0.602000\t0.602000\t60\t64", "1.102000\t1.302000\t1.302000\t64\t64"]
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(str(out / "MIDI" / "P04_graded_clementi_op36_no1_r1.mid"))
    assert [(round(n.start, 3), n.pitch) for n in pm.instruments[0].notes] == [(0.402, 60), (1.102, 64)]
    # corners: ours, with the scaled margin in the front corners; integer pixels for V2N
    corners = json.loads((ROOT / "configs" / "sky_corners.json").read_text(encoding="utf-8"))["corners"]
    want, m = v2n_corners(corners["240828_P04"])
    got = [[int(v) for v in by["P04_graded_clementi_op36_no1_r1"][k].split(",")]
           for k in ("Point_LT", "Point_RT", "Point_RB", "Point_LB")]
    assert np.abs(np.array(got) - want).max() <= 0.5
    assert man["groups"]["240828_P04"]["margin_px"] == pytest.approx(m, abs=0.05) and 80 < m < 110
    assert (out / "Video" / "P04_graded_clementi_op36_no1_r1.mp4").read_bytes() == b"video"
    assert check(CFG, out, ov)


def test_check_finds_a_changed_folder_and_rebuild_repairs_it(tmp_path, monkeypatch, capsys):
    root, ov = _sky(tmp_path, monkeypatch)
    out = tmp_path / "v2n_sky"
    build(CFG, out, ov)
    tsv = out / "TSV" / "P03_graded_bach_minuet_g_r1.tsv"
    tsv.write_text("\n".join(tsv.read_text(encoding="utf-8").splitlines()[:-1]) + "\n", encoding="utf-8")
    (out / "Video" / "P01_technique2_arpeggio_fast_r1.mp4").unlink()
    assert not check(CFG, out, ov)
    err = capsys.readouterr().out
    assert "TSV 1 notes vs reference 2" in err and "video link broken" in err
    (out / "TSV" / "old_clip.tsv").write_text("x", encoding="utf-8")      # from an earlier split
    build(CFG, out, ov)
    assert check(CFG, out, ov) and not (out / "TSV" / "old_clip.tsv").exists()


def test_build_refusals(tmp_path, monkeypatch):
    root, ov = _sky(tmp_path, monkeypatch)
    other = tmp_path / "not_ours"
    other.mkdir()
    (other / "x.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="not made by sky_v2n"):
        build(CFG, other, ov)
    # a valid clip whose notes all come before the video: stop (valid / test must stay KeyWise's)
    vid = root / "metadata" / "videos.csv"
    rows = list(csv.reader(vid.open(encoding="utf-8", newline="")))
    for r in rows:
        if r[0].startswith("data/P03/") and r[1] == "Top":
            r[2] = "5.0"
    with vid.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(SystemExit, match="P03_graded_bach_minuet_g_r1 \\(valid\\) has no note"):
        build(CFG, tmp_path / "v2n_sky", ov)


def test_by_player_folder_has_the_same_input_with_players_as_splits(tmp_path, monkeypatch):
    """Leave-one-player-out: one folder for every fold, V2N's split = the player; videos,
    corners and labels identical to the folder of our split (whose crops were checked)."""
    from test_sky import _tree

    root = _tree(tmp_path, notes=((1.5, 60), (2.2, 64)))   # late enough for P08's 1.338 s offset
    for d in root.glob("data/**/midi.mid"):
        (d.parent / "top.mp4").write_bytes(b"video")
    monkeypatch.setattr(sky_v2n, "_link", lambda src, dst: shutil.copyfile(src, dst))
    ov = [f"data.root={root.as_posix()}"]
    a, b = tmp_path / "v2n_sky", tmp_path / "v2n_sky_lopo"
    build(CFG, a, ov)
    man = build(CFG, b, ov, by_player=True)
    assert man["split_by"] == "player" and man["train_left_out_no_notes"] == []
    assert man["clips"] == {"P01": 1, "P03": 1, "P04": 1, "P05": 1, "P08": 2}
    meta = json.loads((b / "metadata.json").read_text(encoding="utf-8"))
    assert {m["record_time"]: m["split"] for m in meta.values()}["P04_graded_clementi_op36_no1_r1"] == "P04"
    assert check(CFG, b, ov)
    monkeypatch.setattr(sky_v2n, "_video_id", lambda p: Path(p).read_bytes())   # copies, not links
    assert sky_v2n.same(a, b)
    # a changed corner or label is found
    tsv = b / "TSV" / "P03_graded_bach_minuet_g_r1.tsv"
    tsv.write_text(tsv.read_text(encoding="utf-8").replace("\t60\t", "\t61\t"), encoding="utf-8")
    assert not sky_v2n.same(a, b)


def test_by_player_build_stops_on_a_clip_without_notes(tmp_path, monkeypatch):
    root, ov = _sky(tmp_path, monkeypatch)       # P08_free_240523_T9_P1_t1: all notes before the video
    with pytest.raises(SystemExit, match="P08_free_240523_T9_P1_t1 \\(P08\\) has no note"):
        build(CFG, tmp_path / "v2n_sky_lopo", ov, by_player=True)


def test_collect_needs_every_test_clip(tmp_path, monkeypatch):
    root, ov = _sky(tmp_path, monkeypatch)
    pred, to = tmp_path / "pred_midi", tmp_path / "out" / "SKN1_test"
    pred.mkdir()
    with pytest.raises(SystemExit, match="no MIDI for 1 of 1 test clips"):
        collect(CFG, pred, to, overrides=ov)
    (pred / "P04_graded_clementi_op36_no1_r1.mid").write_bytes(b"MThd")
    (pred / "P03_graded_bach_minuet_g_r1.mid").write_bytes(b"MThd")      # valid: not copied
    assert collect(CFG, pred, to, overrides=ov) == 1
    assert sorted(p.name for p in to.iterdir()) == ["P04_graded_clementi_op36_no1_r1.mid"]
