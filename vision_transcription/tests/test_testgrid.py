"""Part 9 of the SKY jobs (SKY.md): the threshold diagnosis of saved test outputs, without
GPU, data or torch: it re-decodes exactly as the evaluation does, refuses to go on when it
does not reproduce the evaluation's score, and never runs a model.

    cd vision_transcription && python -m pytest tests/test_testgrid.py -q
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pianovam_vision import testgrid as tg
from pianovam_vision.labels import Note

CFG = {"labels": {"fps": 30.0},
       "decode": {"onset_threshold": 0.8, "frame_threshold": 0.5, "min_duration_s": 0.0, "default_velocity": 64}}


def _rolls(tmp_path, n_clips=3):
    """Clip k: 12 notes; 8 'confident' (onset prob 0.95), 4 'shy' (0.75) -> at 0.8 the shy
    ones are missed, at 0.7 everything is found."""
    d = tmp_path / "rolls" / "x" / "test"
    d.mkdir(parents=True)
    refs, recs = {}, []
    for k in range(n_clips):
        T = 400
        on = np.zeros((T, 88), np.float32)
        fr = np.zeros((T, 88), np.float32)
        notes = []
        for i in range(12):
            t, key = 20 + 30 * i, 10 + 3 * i
            on[t, key] = 0.95 if i % 3 else 0.75
            fr[t:t + 6, key] = 0.9
            notes.append(Note(t / 30, (t + 6) / 30, key + 21, 64))
        np.savez_compressed(d / f"P0{k + 3}_c{k}.npz", onset=on, frame=fr)
        refs[f"P0{k + 3}_c{k}"] = notes
        recs.append(NS(record_time=f"P0{k + 3}_c{k}", subset=f"P0{k + 3}"))
    return d, refs, recs


def test_parsers(tmp_path):
    cal = tmp_path / "x_calibrate.txt"
    cal.write_text("  onset 0.90 frame 0.50: ...\n=== best settings ===\n"
                   "  decode.onset_threshold=0.80 decode.frame_threshold=0.50\n"
                   "  decode.onset_threshold=0.90 decode.frame_threshold=0.40 decode.onset_timing=centroid\n")
    assert tg.decode_line(cal) == ["decode.onset_threshold=0.90", "decode.frame_threshold=0.40",
                                   "decode.onset_timing=centroid"]          # the LAST line, as evaluate_run
    t = tmp_path / "x_test.txt"
    t.write_text("...\n  headline: Note F1 (onset+pitch, 50 ms) = 0.8412 | 100 ms = 0.8781\n")
    assert tg.headline(t) == pytest.approx(0.8412)
    (tmp_path / "bad.txt").write_text("nothing\n")
    with pytest.raises(SystemExit):
        tg.decode_line(tmp_path / "bad.txt")


def test_grid_reproduces_the_evaluation_and_finds_the_missed_notes(tmp_path, monkeypatch):
    pytest.importorskip("mir_eval")
    d, refs, recs = _rolls(tmp_path)
    import pianovam_vision.labels as L

    monkeypatch.setattr(L, "read_reference", lambda rec, cfg: refs[rec.record_time])
    res = tg.score_grid(recs, d, CFG, [0.7, 0.8, 0.9])
    f = {t: float(np.mean(res["grid"][t]["onset_f1@50"])) for t in (0.7, 0.8, 0.9)}
    assert f[0.7] == pytest.approx(1.0) and f[0.8] < 0.9 and f[0.9] == pytest.approx(f[0.8])
    assert sum(res["grid"][0.8]["est"]) == 3 * 8                          # the shy notes are missed
    out = tg.report("x", 0.8, f[0.8], res, ["decode.onset_threshold=0.80"])
    assert "reproduced" in out and "<- valid's choice" in out
    tag = tg.parse_tag(out)
    assert tag["best"] == "0.70" and float(tag["ratio_chosen"]) == pytest.approx(8 / 12, abs=1e-3)
    with pytest.raises(SystemExit, match="do not give the evaluation's score"):
        tg.report("x", 0.8, f[0.8] - 0.01, res, ["decode.onset_threshold=0.80"])
    (d / "P03_c0.npz").unlink()                                           # never recomputed
    with pytest.raises(SystemExit, match="never runs the model"):
        tg.score_grid(recs, d, CFG, [0.8])


def test_summary_lists_every_run(tmp_path, capsys):
    for i, (c, b) in enumerate([("0.90", "0.70"), ("0.80", "0.80")]):
        (tmp_path / f"testgrid_r{i}.txt").write_text(
            f"...\nTESTGRID name=r{i} chosen={c} f1_chosen=0.7000 best={b} f1_best=0.8000 "
            f"ratio_chosen=0.700 ratio_best=0.900\n")
    tg.main(["summary", "--dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "r0" in out and "r1" in out and "2 runs; best test threshold LOWER than valid's choice in 1" in out
