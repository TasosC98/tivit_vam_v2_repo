"""Part 8 of the SKY jobs (SKY.md): V2N's valid-calibrated variants, without V2N, GPU or data.

  * pianovam_vision/v2n_calibrate.py: the same choices on valid as KeyWise's calibrate
    (threshold search order, timing search and its tie rule), the shift applied to test MIDI;
  * scripts/v2n_probs.py: run against a small stand-in of V2N's code (predict.py, its decoder,
    hydra, torch), it saves what the decoder reads, refuses a file that would not decode to
    V2N's own notes, and decodes the saved files at other thresholds exactly as V2N would.

    cd vision_transcription && python -m pytest tests/test_v2n_calibrate.py -q
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from pianovam_vision import v2n_calibrate as vc
from pianovam_vision.labels import Note

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ the choice logic
def test_shifted_moves_whole_notes_black_keys_more_and_keeps_decode_notes_rules():
    notes = [Note(1.0, 1.2, 60, 70), Note(1.0, 1.2, 61, 71), Note(0.01, 0.3, 62, 72), Note(0.0, 0.015, 64, 73)]
    got = vc.shifted(notes, 0.02, 0.01)
    assert (got[0].onset, got[0].offset) == (pytest.approx(1.02), pytest.approx(1.22))   # white key: the shift
    assert (got[1].onset, got[1].offset) == (pytest.approx(1.03), pytest.approx(1.23))   # black: + extra
    assert [(n.pitch, n.velocity) for n in got] == [(60, 70), (61, 71), (62, 72), (64, 73)]
    got = vc.shifted(notes, -0.02, 0.0)
    assert [n.pitch for n in got] == [60, 61, 62]                    # the 15 ms note at 0 is gone
    assert got[2] == Note(0.0, pytest.approx(0.28), 62, 72)          # start cut at 0
    assert vc.shifted(notes, 0.0, 0.0) == notes


def test_shift_search_is_calibrates_timing_search():
    calls = []

    def score(s, b):
        calls.append((s, b))
        f = 1.0 - abs(s - 0.02) - abs(b + 0.01)
        return {"full_f1": f, "onset_f1": f}

    shifts = vc.parse_grid("-0.03:0.03:0.01")
    blacks = vc.parse_grid("-0.02:0.02:0.01")
    pick, m, tried = vc.search_shift(score, shifts, blacks)
    assert pick == (0.02, -0.01) and m["full_f1"] == pytest.approx(1.0)
    assert calls[0] == (0.0, 0.0)                                      # shift 0 first
    assert calls[1:7] == [(s, 0.0) for s in shifts if s != 0.0]       # then every shift
    assert calls[7:] == [(0.02, b) for b in blacks if b != 0.0]       # black keys at the best shift
    flat = vc.search_shift(lambda s, b: {"full_f1": 0.5, "onset_f1": 0.5}, shifts, blacks)
    assert flat[0] == (0.0, 0.0)                                       # nothing better: no shift
    tie = vc.search_shift(lambda s, b: {"full_f1": 0.5 + 0.1 * (abs(s) == 0.01), "onset_f1": 0.5},
                          shifts, blacks)
    assert tie[0] == (-0.01, 0.0)                                      # equal best: the earlier one


def test_threshold_search_follows_calibrates_order():
    stages = []

    def score(pairs):
        stages.append(list(pairs))
        return {(o, f): {"full_f1": 1 - (o - 0.3) ** 2 - (f - 0.7) ** 2, "onset_f1": 1 - (o - 0.3) ** 2}
                for o, f in pairs}

    og = [float(x) for x in vc.ONSET_GRID.split(",")]
    fg = [float(x) for x in vc.FRAME_GRID.split(",")]
    best, m, results = vc.search_thresholds(score, og, fg)
    assert best == (0.3, 0.7)
    assert stages[0] == [(o, 0.5) for o in sorted(og, reverse=True)]   # high onset thresholds first
    assert stages[1] == [(0.3, f) for f in fg if f != 0.5]             # frame grid at the best onset
    assert stages[2] == [(o, 0.7) for o in sorted(og, reverse=True) if o != 0.3]
    assert len(results) == len(og) + len(fg) - 1 + len(og) - 1
    _, _, onset_only = vc.search_thresholds(score, og, fg, target="onset_f1")
    assert len(onset_only) == len(og) + len(fg) - 1                   # no third pass for onset_f1


def test_shifted_midi_of_long_clips_reads_back_with_exactly_v2ns_times_plus_the_shift(tmp_path):
    """SKLN1c_p05 (2026-12-22): at 19200 ticks per second an 11-min clip passed 1e7 ticks and
    pretty_midi refused to read it back. Now: such a clip reads back, V2N's times (its MIDI grid
    = 960 ticks per second) + a 10 ms shift come back as they were written, as with the first
    version's finer grid, and a clip too long for any reader stops at the writing."""
    pretty_midi = pytest.importorskip("pretty_midi")
    from pianovam_vision.score_midi import load_midi_notes

    rng = np.random.default_rng(3)
    ticks = np.sort(rng.integers(0, 669 * 960, 400))                 # V2N's grid, up to 669 s
    v2n = [Note(t / 960, t / 960 + 0.2, int(p), 64) for t, p in zip(ticks, rng.integers(21, 108, 400))]
    v2n.append(Note(668.0, 669.5, 60, 64))
    notes = vc.shifted(v2n, 0.02, 0.01)
    vc.write_midi(tmp_path / "long.mid", notes)
    got = load_midi_notes(tmp_path / "long.mid")                     # = the scoring's reader
    want = sorted(notes, key=lambda n: (n.onset, n.pitch))
    assert len(got) == len(want)
    assert max(abs(a.onset - b.onset) for a, b in zip(got, want)) < 1e-9
    assert max(abs(a.offset - b.offset) for a, b in zip(got, want)) < 1e-9
    old = pretty_midi.PrettyMIDI(resolution=9600, initial_tempo=120.0)  # the first version (short clips)
    old.instruments.append(pretty_midi.Instrument(0))
    short = [n for n in notes if n.offset < 500]
    old.instruments[0].notes += [pretty_midi.Note(velocity=64, pitch=n.pitch, start=n.onset, end=n.offset)
                                 for n in short]
    old.write(str(tmp_path / "old.mid"))
    vc.write_midi(tmp_path / "new.mid", short)
    assert [(n.onset, n.offset, n.pitch) for n in load_midi_notes(tmp_path / "old.mid")] == \
           [(n.onset, n.offset, n.pitch) for n in load_midi_notes(tmp_path / "new.mid")]
    with pytest.raises(SystemExit, match="could not read the file back"):
        vc.write_midi(tmp_path / "too_long.mid", [Note(0.0, 2100.0, 60, 64)])


def test_choices_are_never_made_on_test():
    with pytest.raises(SystemExit):
        vc.main(["shift", "--config", "configs/sky.yaml", "--split", "test", "--pred", "x"])


# ------------------------------------------------------------------ end to end (our metric)
def _refs():
    rng = np.random.default_rng(1)
    out = {}
    for k in range(3):
        t = np.cumsum(rng.uniform(0.15, 0.4, 60))
        out[f"P03_clip{k}"] = [Note(float(a), float(a) + 0.2, int(p), 64)
                               for a, p in zip(t, rng.integers(40, 90, 60))]
    return out


def test_shift_is_chosen_on_valid_and_applied_to_test(tmp_path, monkeypatch, capsys):
    pytest.importorskip("mir_eval")
    pytest.importorskip("pretty_midi")
    refs = _refs()
    monkeypatch.setattr(vc, "references", lambda config, split, overrides=(): refs)
    valid, test, out = tmp_path / "valid", tmp_path / "test", tmp_path / "out"
    valid.mkdir()
    test.mkdir()
    for name, ref in refs.items():          # V2N-like: every note 80 ms early
        vc.write_midi(valid / f"{name}.mid", vc.shifted(ref, -0.08, 0.0))
        vc.write_midi(test / f"{name}.mid", vc.shifted(ref, -0.08, 0.0))
    vc.main(["shift", "--config", "x", "--pred", str(valid), "--tolerance", "0.005",
             "--apply", str(test), "--to", str(out)])
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1] == "time_shift_s=+0.080 black_shift_s=+0.000", lines[-6:]
    from pianovam_vision.score_midi import load_midi_notes
    for name, ref in refs.items():
        got = load_midi_notes(out / f"{name}.mid")
        assert len(got) == len(ref)
        # these made-up times are off any MIDI grid: written twice, each within half a tick
        assert max(abs(a.onset - b.onset) for a, b in zip(got, sorted(ref, key=lambda n: (n.onset, n.pitch)))) \
            < 1 / vc.MIDI_TICKS_PER_S


_FAKE_DECODE = '''
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[-1].split("@")[1])
from pianovam_vision.labels import Note
from pianovam_vision.v2n_calibrate import write_midi
_, cmd, probs, out, config, *pairs = sys.argv[:-1]
assert cmd == "decode" and Path(config).name == "oofv_1s", sys.argv
for pair in pairs:
    o, f = (float(v) for v in pair.split(":"))
    d = Path(out) / f"on{o:.2f}_fr{f:.2f}"
    d.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(probs).glob("*.npz")):
        z = np.load(p)
        t, k = np.nonzero(z["onset_probs"] > o)
        write_midi(d / f"{p.stem}.mid", [Note(a / 25, a / 25 + 0.2, b + 21, 64) for a, b in zip(t, k)])
    print("decoded", pair)
'''


def test_thresholds_are_chosen_with_the_decoder_on_saved_probabilities(tmp_path, monkeypatch, capsys):
    """A stand-in for V2N's decoder: a note wherever the onset probability passes the
    threshold. Real notes have 0.35, extra ones 0.25 -> onset 0.30 is the only right choice;
    the frame threshold changes nothing, so it stays at 0.5 (ties keep the first)."""
    pytest.importorskip("mir_eval")
    pytest.importorskip("pretty_midi")
    rng = np.random.default_rng(2)
    refs, probs = {}, tmp_path / "probs"
    probs.mkdir()
    for k in range(3):
        on = np.zeros((400, 88), dtype=np.float32)
        frames = np.sort(rng.choice(np.arange(5, 390, 6), 40, replace=False))
        keys = rng.integers(10, 80, 40)
        on[frames, keys] = 0.35
        on[frames + 3, (keys + 5) % 88] = 0.25
        refs[f"P03_c{k}"] = [Note(a / 25, a / 25 + 0.2, int(b) + 21, 64) for a, b in zip(frames, keys)]
        np.savez_compressed(probs / f"P03_c{k}.npz", onset_probs=on)
    monkeypatch.setattr(vc, "references", lambda config, split, overrides=(): refs)
    fake = tmp_path / "fake_decode.py"
    fake.write_text(_FAKE_DECODE, encoding="utf-8")
    monkeypatch.setattr(vc, "PROBS_SCRIPT", Path(str(fake)))
    real_run = subprocess.run
    monkeypatch.setattr(vc.subprocess, "run",                         # repo path for the stand-in
                        lambda cmd, **kw: real_run(cmd + [f"@{ROOT}"], **kw))
    vc.main(["thresholds", "--config", "x", "--probs", str(probs), "--work", str(tmp_path / "grid"),
             "--v2n-python", sys.executable, "--v2n-dir", str(tmp_path),
             "--v2n-config", str(tmp_path / "configs" / "oofv_1s")])
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-1] == "eval.decoding.onset_threshold=0.30 eval.decoding.frame_threshold=0.50", out[-8:]
    assert any(line.startswith("  onset 0.30 frame 0.50: onset_f1 1.0000") for line in out)
    (probs / "P03_c0.npz").unlink()                                  # not the split's clips: stop
    with pytest.raises(SystemExit, match="not the same clips"):
        vc.main(["thresholds", "--config", "x", "--probs", str(probs), "--work", str(tmp_path / "g2"),
                 "--v2n-python", sys.executable, "--v2n-dir", str(tmp_path),
                 "--v2n-config", str(tmp_path / "configs" / "oofv_1s")])


# ------------------------------------------------------------------ scripts/v2n_probs.py
_FAKE_V2N = {
    "torch/__init__.py": '''
import numpy as np
class Tensor:
    def __init__(self, a): self.a = np.asarray(a)
    def detach(self): return self
    def cpu(self): return self
    def float(self): return Tensor(self.a.astype(np.float32))
    def numpy(self): return self.a
def from_numpy(a): return Tensor(a)
def is_tensor(x): return isinstance(x, Tensor)
''',
    "hydra/__init__.py": '''
import contextlib
from types import SimpleNamespace as NS
from . import utils
_D = {}
@contextlib.contextmanager
def initialize_config_dir(config_dir, version_base=None):
    _D["d"] = config_dir
    yield
def compose(config_name, overrides=()):
    ov = dict(o.split("=", 1) for o in overrides)
    dec = {"onset_threshold": 0.5, "frame_threshold": 0.5, "use_extra": ov.get("use_extra") == "1"}
    return NS(eval=NS(decoding=dec, pred_dir=ov.get("output_dir", "x") + "/eval/pred_midi"),
              dataset=NS(fps=25.0, min_midi=21))
''',
    "hydra/utils.py": '''
def instantiate(conf, **kw):
    from model.decoding import NoteDecoder
    d = dict(conf)
    d.update(kw)
    return NoteDecoder(**d)
''',
    "model/__init__.py": "",
    "model/decoding.py": '''
from dataclasses import dataclass
import numpy as np
@dataclass
class NoteEvents:
    pitches: np.ndarray
    intervals: np.ndarray
    velocities: np.ndarray
    def __len__(self): return len(self.pitches)
class BaseDecoder:
    def __call__(self, x):
        return self.decode(x)
class NoteDecoder(BaseDecoder):
    def __init__(self, onset_threshold=0.5, frame_threshold=0.5, fps=25.0, use_extra=False):
        self.ot, self.ft, self.use_extra = onset_threshold, frame_threshold, use_extra
    def decode(self, x):
        on = x["onset_probs"].detach().cpu().numpy()
        if self.use_extra and "extra" in x:          # a decoder that reads more than KEYS
            on = on * 2 * x["extra"].detach().cpu().numpy()
        fr = x["frame_probs"].detach().cpu().numpy()
        b = on > self.ot
        rise = b & ~np.vstack([np.zeros((1, b.shape[1]), bool), b[:-1]])
        t, k = np.nonzero(rise)
        ends = []
        for a, p in zip(t, k):
            e = a + 1
            while e < len(fr) and fr[e, p] > self.ft:
                e += 1
            ends.append(e)
        v = x["velocity"].detach().cpu().numpy()[t, k]
        return NoteEvents(k.astype(int), np.stack([t, np.array(ends, int)], 1).reshape(-1, 2), v)
''',
    "predict.py": '''
from pathlib import Path
import numpy as np
import hydra
import torch
def notes_to_midi(notes, out_path, fps, min_midi):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    rows = [f"{p + min_midi} {a / fps:.4f} {b / fps:.4f} {v:.4f}"
            for p, (a, b), v in zip(notes.pitches, notes.intervals, notes.velocities)]
    Path(out_path).write_text("\\n".join(rows) + "\\n")
def predict(cfg):
    dec = hydra.utils.instantiate(cfg.eval.decoding, fps=cfg.dataset.fps)
    rng = np.random.default_rng(0)
    for name in ("P03_a", "P03_b"):
        merged = {k: torch.from_numpy(rng.random((60, 88)).astype(np.float32))
                  for k in ("onset_probs", "frame_probs", "velocity", "extra", "onset_logits")}
        notes = dec(merged)
        notes_to_midi(notes, Path(cfg.eval.pred_dir) / f"{name}.mid", cfg.dataset.fps, cfg.dataset.min_midi)
''',
}


def _fake_v2n(tmp_path):
    v2n = tmp_path / "V2N"
    for rel, code in _FAKE_V2N.items():
        (v2n / rel).parent.mkdir(parents=True, exist_ok=True)
        (v2n / rel).write_text(textwrap.dedent(code), encoding="utf-8")
    (v2n / "configs" / "oofv_1s").mkdir(parents=True)
    return v2n


def _probs(v2n, *args):
    return subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "v2n_probs.py"), *args],
                          cwd=v2n, capture_output=True, text=True, timeout=120)


def test_v2n_probs_saves_what_the_decoder_reads_and_decodes_like_v2n(tmp_path):
    v2n = _fake_v2n(tmp_path)
    run = tmp_path / "run"
    r = _probs(v2n, "predict", str(run / "probs"), str(v2n / "configs" / "oofv_1s"), f"output_dir={run}")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "2 clips" in r.stdout and "exactly V2N's notes" in r.stdout
    saved = {p.stem: sorted(np.load(p).files) for p in (run / "probs").glob("*.npz")}
    assert saved == {n: ["frame_probs", "onset_probs", "velocity"] for n in ("P03_a", "P03_b")}
    own = run / "eval" / "pred_midi"                                   # V2N's own MIDI, as always
    assert sorted(p.name for p in own.glob("*.mid")) == ["P03_a.mid", "P03_b.mid"]
    r = _probs(v2n, "decode", str(run / "probs"), str(run / "grid"), str(v2n / "configs" / "oofv_1s"),
               "0.5:0.5", "0.9:0.3")
    assert r.returncode == 0, r.stdout + r.stderr
    for n in ("P03_a", "P03_b"):                                       # same thresholds = same notes
        assert (run / "grid" / "on0.50_fr0.50" / f"{n}.mid").read_text() == (own / f"{n}.mid").read_text()
        high = (run / "grid" / "on0.90_fr0.30" / f"{n}.mid").read_text().split("\n")
        assert 0 < len(high) < len((own / f"{n}.mid").read_text().split("\n"))


def test_v2n_probs_stops_when_a_saved_file_would_not_give_v2ns_notes(tmp_path):
    v2n = _fake_v2n(tmp_path)
    run = tmp_path / "run"
    r = _probs(v2n, "predict", str(run / "probs"), str(v2n / "configs" / "oofv_1s"),
               f"output_dir={run}", "use_extra=1")
    assert r.returncode != 0 and "decodes to other notes than V2N's own" in (r.stdout + r.stderr)
    r = _probs(v2n, "decode", str(tmp_path / "none"), str(run / "g"), str(v2n / "configs" / "oofv_1s"), "0.5:0.5")
    assert r.returncode != 0 and "no probabilities" in (r.stdout + r.stderr)
