"""Model-free sync check (motion_sync): known delays are found, the motion is read right
across chunks, the flag rule. No video or GPU.

    cd vision_transcription && python -m pytest tests/test_motion_sync.py -q
"""
import numpy as np

from pianovam_vision.labels import Note
from pianovam_vision.motion_sync import onset_profile, peak_lag, summarize, tile_motion

FPS = 30.0


def _notes(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return [Note(float(t), float(t) + 0.2, int(p), 64)
            for t, p in zip(np.sort(rng.uniform(1, 60, n)), rng.integers(21, 109, n))]


def test_a_known_delay_is_found():
    notes = _notes()
    motion = np.random.default_rng(1).uniform(0, 0.2, (int(62 * FPS), 88)).astype(np.float32)
    for n in notes:                                   # keys move 3 frames after the label
        motion[int(round(n.onset * FPS)) + 3, n.pitch - 21] += 5
    prof, used = onset_profile(motion, notes, FPS)
    lag, contrast = peak_lag(prof)
    assert used == len(notes) and abs(lag - 3) < 0.15 and contrast > 3


def test_sub_frame_delay_from_the_parabola():
    notes = _notes()
    motion = np.zeros((int(62 * FPS), 88), np.float32)
    for n in notes:                                   # half of the motion at +2, half at +3
        f, k = int(round(n.onset * FPS)), n.pitch - 21
        motion[f + 2, k] += 4
        motion[f + 3, k] += 4
        motion[f + 1, k] += 1
        motion[f + 4, k] += 1
    lag, _ = peak_lag(onset_profile(motion, notes, FPS)[0])
    assert 2.3 < lag < 2.7


class _FakeReader:
    """Strips where key k's tile flashes at the given frames."""

    def __init__(self, T, flashes):
        self.frames = np.full((T, 16, 1408, 3), 100, np.uint8)
        for f, k in flashes:
            self.frames[f, :, 16 * k:16 * k + 16] = 200

    def __len__(self):
        return len(self.frames)

    def read_warped(self, idx):
        return self.frames[np.asarray(idx)]


def test_tile_motion_across_chunk_borders():
    r = _FakeReader(10, [(4, 0), (7, 87), (8, 40)])
    m = tile_motion(r, chunk=4)                       # chunks 0-3, 4-7, 8-9
    assert m.shape == (10, 88)
    assert m[4, 0] == 100 and m[5, 0] == 100 and m[3, 0] == 0      # on and off again
    assert m[7, 87] == 100 and m[8, 87] == 100                     # across a border
    assert m[8, 40] == 100 and m[9, 40] == 100 and m[0].sum() == 0


def test_flags_only_sure_clips_far_from_the_reference():
    rows = [{"record": "a", "split": "test", "session": "240828_P04", "offset_method": "audio",
             "notes": 100, "lag_ms": -20.0, "contrast": 2.0},
            {"record": "b", "split": "test", "session": "240828_P04", "offset_method": "model",
             "notes": 100, "lag_ms": 60.0, "contrast": 2.0},
            {"record": "c", "split": "valid", "session": "240828_P03", "offset_method": "audio",
             "notes": 5, "lag_ms": 200.0, "contrast": 2.0}]
    flagged = summarize(rows, ref_ms=-15.0, flag_ms=33.0, min_notes=20, min_contrast=0.5)
    assert flagged == ["b"]
    assert [r["status"] for r in rows] == ["ok", "flag", "unsure"]
