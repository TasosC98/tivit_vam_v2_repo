"""Pooling the leave-one-player-out folds (pianovam_vision/merge_folds.py): one file with every
fold's clips, read by paper/compare_runs.py; the refusals that keep a pool honest.

    cd vision_transcription && python -m pytest tests/test_merge_folds.py -q
"""
import csv
import subprocess
import sys
from pathlib import Path

import pytest

from pianovam_vision.merge_folds import merge

ROOT = Path(__file__).resolve().parents[1]
HEAD = ["record", "subset", "ref_notes", "pred:onset_f1@50", "pred:onset_f1@100",
        "pred:offtol_f1@50", "pred:offtol_f1@100", "pred:frame_f1"]


def _fold(d, name, player, scores, head=HEAD):
    with (d / f"{name}_vs_baseline.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        for i, s in enumerate(scores):
            w.writerow([f"{player}_clip{i}", player, 10] + [s] * (len(head) - 3))


def test_pool_has_every_fold_and_compare_runs_reads_it(tmp_path, capsys):
    for k, (p, sc) in enumerate((("P03", [0.5, 0.7]), ("P04", [0.9]), ("P05", [0.6, 0.6, 0.9]))):
        _fold(tmp_path, f"A_p0{k + 3}", p, sc)
        _fold(tmp_path, f"B_p0{k + 3}", p, [x - 0.1 for x in sc])
    rows = merge(tmp_path, "A_lopo", ["A_p03", "A_p04", "A_p05"])
    merge(tmp_path, "B_lopo", ["B_p03", "B_p04", "B_p05"])
    assert [r["record"] for r in rows] == ["P03_clip0", "P03_clip1", "P04_clip0",
                                           "P05_clip0", "P05_clip1", "P05_clip2"]
    out = capsys.readouterr().out
    assert "pooled (mean over clips)" in out and "70.0" in out          # (.5+.7+.9+.6+.6+.9)/6
    assert "mean of the fold means" in out and "73.3" in out            # (.6+.9+.7)/3
    r = subprocess.run([sys.executable, str(ROOT / "paper" / "compare_runs.py"), "--results", str(tmp_path),
                        "--a", "A_lopo", "--b", "B_lopo", "--bootstrap", "200"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert "6 recordings" in r.stdout and "+10.00" in r.stdout


def test_pool_refuses_what_is_not_a_clean_lopo(tmp_path):
    _fold(tmp_path, "A_p03", "P03", [0.5])
    _fold(tmp_path, "A_p04", "P04", [0.5])
    with pytest.raises(SystemExit, match="missing"):
        merge(tmp_path, "X", ["A_p03", "A_p09"])
    _fold(tmp_path, "dup", "P03", [0.5])                       # P03 tested twice
    with pytest.raises(SystemExit, match="is in A_p03 and in dup"):
        merge(tmp_path, "X", ["A_p03", "dup"])
    _fold(tmp_path, "other_p03", "P03", [0.5, 0.6])
    (tmp_path / "other_p03_vs_baseline.csv").write_text(
        (tmp_path / "other_p03_vs_baseline.csv").read_text(encoding="utf-8").replace("P03_clip", "Q03_clip"),
        encoding="utf-8")
    with pytest.raises(SystemExit, match="both test P03"):
        merge(tmp_path, "X", ["A_p03", "other_p03"])
    with (tmp_path / "two_vs_baseline.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        w.writerow(["P05_a", "P05", 1] + [0.1] * 5)
        w.writerow(["P06_a", "P06", 1] + [0.1] * 5)
    with pytest.raises(SystemExit, match="tests one player"):
        merge(tmp_path, "X", ["A_p03", "two"])
    _fold(tmp_path, "cols", "P05", [0.5], head=HEAD[:-1])
    with pytest.raises(SystemExit, match="columns differ"):
        merge(tmp_path, "X", ["A_p03", "cols"])
    with pytest.raises(SystemExit, match="two or more"):
        merge(tmp_path, "X", ["A_p03", "A_p03"])
