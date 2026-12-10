"""SKY-Piano keyboard corners: automatic detection on a synthetic keyboard with known
corners (normal view, 180-degree view, one end covered), the export for the corner
tool, and refine on SKY's gap rows. No real data, no GPU.

    cd vision_transcription && python -m pytest tests/test_sky_corners.py -q
"""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from pianovam_vision.corners import KeyFeatures, SKY_GAP_ROWS, detect_corners, export_sky, refine  # noqa: E402
from pianovam_vision.config import load_config  # noqa: E402
from pianovam_vision.metadata import load_r3_corners, recordings_from_cfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W, H = 1408, 112
TRUE = np.array([[150.0, 405.0], [1820.0, 421.0], [1817.0, 641.0], [146.0, 617.0]])   # 220819-like
# real black keys are not centred on the white-key boundaries (white keys of offset)
OFFSET = {1: -0.12, 3: 0.12, 6: -0.17, 8: 0.0, 10: 0.17}


def render(quad=TRUE, size=(1920, 1080), f=3, cover=None, seed=0):
    """A keyboard seen through the homography strip -> quad, grey surroundings."""
    wk = W / 52.0
    s = np.full((H * f, W * f), 225, np.float32)
    whites = [p for p in range(21, 109) if p % 12 in (0, 2, 4, 5, 7, 9, 11)]
    for k in range(1, 52):
        s[:, int(round(k * wk * f)) - 1:int(round(k * wk * f)) + 1] = 70          # gaps
    for p in range(21, 109):
        if p % 12 in OFFSET:
            cx = (whites.index(p - 1) + 1 + OFFSET[p % 12]) * wk * f
            s[:int(0.68 * H * f), int(cx - 0.29 * wk * f):int(cx + 0.29 * wk * f)] = 25
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [W * f, 0], [W * f, H * f], [0, H * f]]),
                                     np.float32(quad))
    img = cv2.warpPerspective(s, Hm, size, flags=cv2.INTER_AREA, borderValue=35)
    if cover is not None:                     # a "hand" over part of the keyboard (image px)
        x0, x1 = cover
        img[380:660, x0:x1] = 150
    img = img + np.random.default_rng(seed).normal(0, 3, img.shape)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def test_detects_the_corners_of_a_normal_view():
    c, first, info = detect_corners(render(), "normal")
    assert np.abs(c - TRUE).max() < 2.0, (c, info)
    assert info["ok"] and info["black_keys"] == 36 and info["worst_octave_wk"] <= 0.05
    assert info["black_key_end"] == pytest.approx(0.68, abs=0.02)   # longer than the model's 0.62
    assert np.abs(first - TRUE).max() < 30                            # the first guess is rough


def test_detects_the_corners_of_a_180_degree_view():
    img = cv2.rotate(render(), cv2.ROTATE_180)
    true = np.c_[1920 - 1 - TRUE[:, 0], 1080 - 1 - TRUE[:, 1]]     # same keys, turned
    c, _, info = detect_corners(img, "rot180")
    assert np.abs(c - true).max() < 2.0, (c, info)
    assert c[0, 0] > c[1, 0]                                         # A0 at the image's right


def test_one_covered_end_does_not_move_the_grid_by_an_octave():
    # a hand over the first ~10 black keys: the 2-3 pattern alone fits one octave off too
    c, _, info = detect_corners(render(cover=(140, 520)), "normal")
    assert np.abs(c - TRUE).max() < 2.5, (c, info)
    assert info["black_keys"] < 30 and not info["ok"]                # flagged for a look


def test_gap_rows_default_is_unchanged_for_r3():
    f = KeyFeatures()
    assert f.gap_rows == ((0.66, 0.76), (0.86, 0.96))
    assert np.allclose(f.y[f.nb:f.nb + 2], 0.71 * 112) and np.allclose(f.y[-1], 0.91 * 112)


def _video(path, img, n=3, fps=30.0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
    for _ in range(n):
        w.write(img)
    w.release()


def test_export_for_the_tool_and_refine(tmp_path, capsys):
    import pretty_midi

    root = tmp_path / "sky"
    (root / "metadata").mkdir(parents=True)
    clips = [("data/P01/technique2/scale/r1", 1, "220819", "normal"),
             ("data/P03/graded/bach/r1", 3, "240828", "rot180")]
    with open(root / "metadata/performances.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "participant_id", "task", "piece_id", "round", "session"])
        for path, pid, ses, _ in clips:
            w.writerow([path, pid, path.split("/")[2], path.split("/")[3], 1, ses])
    with open(root / "metadata/videos.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["release_path", "view", "video_offset_s", "method"])
        for path, *_ in clips:
            w.writerow([f"{path}/top.mp4", "Top", "-0.1", "audio"])
    img = render()
    for path, _, _, ori in clips:
        (root / path).mkdir(parents=True)
        _video(root / path / "top.mp4", img if ori == "normal" else cv2.rotate(img, cv2.ROTATE_180))
        pm = pretty_midi.PrettyMIDI()
        pm.instruments.append(pretty_midi.Instrument(0))
        pm.write(str(root / path / "midi.mid"))
    cfg = load_config(ROOT / "configs/sky.yaml", [f"data.root={root.as_posix()}"])
    out = tmp_path / "export"
    rows = export_sky(cfg, out, clips_per_setup=5, per_chunk=3)
    meta = json.loads((out / "sessions.json").read_text())
    assert meta["format"] == "sky_sessions_v1" and meta["gap_rows"] == [list(r) for r in SKY_GAP_ROWS]
    by = {r["session"]: r for r in meta["sessions"]}
    assert sorted(by) == ["220819_P01", "240828_P03"]
    assert np.abs(np.array(by["220819_P01"]["official"]) - TRUE).max() < 3
    t180 = np.c_[1920 - 1 - TRUE[:, 0], 1080 - 1 - TRUE[:, 1]]
    assert np.abs(np.array(by["240828_P03"]["official"]) - t180).max() < 3
    assert by["240828_P03"]["orientation"] == "rot180" and by["220819_P01"]["detector"]["ok"]
    assert (out / "frames/220819_P01.jpg").exists() and len(rows) == 2
    # the detected corners are a valid corners file for the loader
    det = load_r3_corners(out / "detected_corners.json")
    cfg2 = load_config(ROOT / "configs/sky.yaml", [f"data.root={root.as_posix()}",
                                                   f"data.sky_corners={(out / 'detected_corners.json').as_posix()}"])
    assert {r.session for r in recordings_from_cfg(cfg2)} == set(det)
    # refine on the export (SKY gap rows, corners_v1 out): nothing to move here
    refine(out, out / "detected_corners.json", tmp_path / "refined.json")
    ref = json.loads((tmp_path / "refined.json").read_text())
    assert ref["format"] == "corners_v1"
    for s, q in ref["corners"].items():
        assert np.abs(np.array(q) - det[s]).max() < 2.0
