"""Seed ensemble of saved rolls (pianovam_vision/ensemble_rolls.py), numpy only.

    cd vision_transcription && python -m pytest tests/test_ensemble_rolls.py -q
"""
import json

import numpy as np
import pytest

from pianovam_vision.ensemble_rolls import build, verify
from pianovam_vision.rolls import RollsCache

RECS = ["P04_a_r1", "P06_b_r1"]


def _member(root, name, split, scale, recs=RECS, velocity=False, n=30):
    d = root / name / split
    d.mkdir(parents=True)
    meta = {"checkpoint": f"/x/{name}.pt", "checkpoint_bytes": 1, "checkpoint_mtime": 2,
            "data_format": "skypiano", "data_root": "/data", "split": split, "max_frames": 0,
            "fps": 30, "warp": [1408, 112], "decode_height": 720}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for i, r in enumerate(recs):
        a = {"onset": np.full((n + i, 88), scale, np.float32), "frame": np.full((n + i, 88), scale / 2, np.float32)}
        if velocity:
            a["velocity"] = np.full((n + i, 88), scale, np.float32)
        np.savez_compressed(d / f"{r}.npz", **a)
    return meta


def test_mean_and_reuse_by_the_first_members_meta(tmp_path):
    metas = {}
    for name, s in (("A", 0.9), ("B", 0.6), ("C", 0.3)):
        for sp in ("valid", "test"):
            metas[name, sp] = _member(tmp_path, name, sp, s)
    build(tmp_path, "ENS", ["A", "B", "C"], ["valid", "test"])
    for sp in ("valid", "test"):
        cache = RollsCache(str(tmp_path / "ENS" / sp), metas["A", sp])   # what calibrate/evaluate do
        onset, frame, vel = cache.load(RECS[1])
        assert onset.shape == (31, 88) and np.allclose(onset, 0.6) and np.allclose(frame, 0.3) and vel is None
    assert verify(tmp_path, "ENS")
    build(tmp_path, "ENS", ["A", "B", "C"], ["valid", "test"])            # again: nothing changes
    assert verify(tmp_path, "ENS")


def test_velocity_only_when_every_member_has_it(tmp_path):
    _member(tmp_path, "A", "test", 0.8, velocity=True)
    _member(tmp_path, "B", "test", 0.4, velocity=True)
    build(tmp_path, "E2", ["A", "B"], ["test"])
    with np.load(tmp_path / "E2" / "test" / f"{RECS[0]}.npz") as z:
        assert np.allclose(z["velocity"], 0.6)
    _member(tmp_path, "C", "test", 0.4)
    build(tmp_path, "E3", ["A", "C"], ["test"])
    with np.load(tmp_path / "E3" / "test" / f"{RECS[0]}.npz") as z:
        assert "velocity" not in z.files


def test_refuses_members_that_do_not_match(tmp_path):
    _member(tmp_path, "A", "test", 0.9)
    _member(tmp_path, "B", "test", 0.5, recs=RECS[:1])
    with pytest.raises(SystemExit, match="different recordings"):
        build(tmp_path, "E", ["A", "B"], ["test"])
    assert not (tmp_path / "E" / "test").exists()          # nothing half-built is left to be used
    _member(tmp_path, "C", "test", 0.5, n=29)
    with pytest.raises(SystemExit, match="different shapes"):
        build(tmp_path, "E", ["A", "C"], ["test"])
    m = _member(tmp_path, "D", "test", 0.5)
    m["fps"] = 25
    (tmp_path / "D" / "test" / "meta.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(SystemExit, match="other settings"):
        build(tmp_path, "E", ["A", "D"], ["test"])
    with pytest.raises(SystemExit, match="no .*meta.json"):
        build(tmp_path, "E", ["A", "missing"], ["test"])
    with pytest.raises(SystemExit, match="at least two"):
        build(tmp_path, "E", ["A"], ["test"])


def test_verify_catches_an_evaluation_that_did_not_read_the_ensemble(tmp_path):
    meta_a = _member(tmp_path, "A", "test", 0.9)
    _member(tmp_path, "B", "test", 0.5)
    build(tmp_path, "E", ["A", "B"], ["test"])
    d = tmp_path / "E" / "test"
    # another checkpoint/config: RollsCache deletes the averaged rolls
    other = dict(meta_a, checkpoint="/x/other.pt")
    RollsCache(str(d), other)
    assert not verify(tmp_path, "E")
    # a recording the ensemble lacked was predicted by the first member alone
    build(tmp_path, "F", ["A", "B"], ["test"])
    RollsCache(str(tmp_path / "F" / "test"), meta_a).save("P07_new_r1", np.zeros((5, 88)), np.zeros((5, 88)))
    assert not verify(tmp_path, "F")
    # a file rewritten
    build(tmp_path, "G", ["A", "B"], ["test"])
    RollsCache(str(tmp_path / "G" / "test"), meta_a).save(RECS[0], np.ones((30, 88)), np.ones((30, 88)))
    assert not verify(tmp_path, "G")
    assert not verify(tmp_path, "nothing_here")
