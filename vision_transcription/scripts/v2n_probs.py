"""V2N's own predict, keeping the note probabilities that its decoder reads, and V2N's own
decoder on those probabilities at other thresholds. Used by scripts/v2n_sky.sh for the
variant whose thresholds are chosen on valid (SKN3b / SKLN3b, SKY.md section 3 G, part 8).
Run with V2N's Python from V2N's folder (its modules: predict.py, model/, data/):

  cd ~/V2N && ~/venvs/v2n/bin/python <repo>/scripts/v2n_probs.py predict <probs dir> <config dir> <overrides...>
      = V2N's predict.py with these Hydra overrides (it writes its MIDI as always) and, per
        clip, the stitched probabilities its decoder reads -> <probs dir>/<clip>.npz. Each
        file is decoded again at once by V2N's decoder; it must give exactly V2N's notes,
        or the run stops.
  cd ~/V2N && ~/venvs/v2n/bin/python <repo>/scripts/v2n_probs.py decode <probs dir> <out dir> <config dir> <onset>:<frame>...
      = V2N's decoder (its eval.decoding; only the two thresholds changed) on the saved
        probabilities -> <out dir>/on<onset>_fr<frame>/<clip>.mid, written by V2N's own
        notes_to_midi: the same MIDI as V2N's predict with those thresholds.

Nothing here changes V2N's network, weights or code: the same outputs, decoded by V2N.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())     # V2N's folder first: its predict.py, model/, data/

import hydra                        # noqa: E402
import numpy as np                  # noqa: E402
import torch                        # noqa: E402
from hydra import compose, initialize_config_dir   # noqa: E402

import predict as P                 # noqa: E402   V2N's predict.py
from model import decoding as D     # noqa: E402   V2N's decoders

# what V2N's decoder reads from the model outputs (BaseDecoder.__call__ / resolve_inputs)
KEYS = ("onset_probs", "onset", "frame_probs", "frame", "offset_probs", "offset", "velocity")


def load_cfg(config_dir: str, overrides) -> "object":
    with initialize_config_dir(config_dir=str(Path(config_dir).resolve()), version_base=None):
        return compose(config_name="config", overrides=list(overrides))


def same_notes(a, b) -> bool:
    return (np.array_equal(np.asarray(a.pitches), np.asarray(b.pitches))
            and np.array_equal(np.asarray(a.intervals), np.asarray(b.intervals))
            and np.allclose(np.asarray(a.velocities), np.asarray(b.velocities)))


def load_probs(path: Path) -> dict:
    with np.load(path) as z:
        return {k: torch.from_numpy(z[k]) for k in z.files}


def run_predict(probs_dir: str, config_dir: str, overrides) -> int:
    cfg = load_cfg(config_dir, overrides)
    out = Path(probs_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.npz"):
        f.unlink()
    check = hydra.utils.instantiate(cfg.eval.decoding, fps=float(cfg.dataset.fps))
    call, to_midi = D.BaseDecoder.__call__, P.notes_to_midi
    seen: dict = {}

    def keep(self, x, *a, **k):                  # V2N's decoder, remembering what it read
        notes = call(self, x, *a, **k)
        seen["x"], seen["notes"] = x, notes
        return notes

    def save(notes, out_path, fps, min_midi):    # V2N's notes_to_midi, after saving the input
        if seen.get("notes") is not notes or not isinstance(seen.get("x"), dict):
            raise SystemExit("v2n_probs: V2N's predict did not decode a dict of outputs right "
                             "before writing its MIDI (its code changed?)")
        x = seen.pop("x")
        seen.pop("notes")
        arrays = {k: x[k].detach().float().cpu().numpy() for k in KEYS
                  if k in x and torch.is_tensor(x[k])}
        f = out / f"{Path(out_path).stem}.npz"
        np.savez_compressed(f, **arrays)
        if not same_notes(notes, call(check, load_probs(f))):
            raise SystemExit(f"v2n_probs: {f} decodes to other notes than V2N's own")
        return to_midi(notes, out_path, fps, min_midi)

    D.BaseDecoder.__call__, P.notes_to_midi = keep, save
    try:
        P.predict(cfg)
    finally:
        D.BaseDecoder.__call__, P.notes_to_midi = call, to_midi
    n = len(list(out.glob("*.npz")))
    if n == 0:
        raise SystemExit(f"v2n_probs: V2N's predict wrote no clip (nothing in {out})")
    print(f"v2n_probs: {n} clips -> {out} (each decodes again to exactly V2N's notes)")
    return n


def run_decode(probs_dir: str, out_dir: str, config_dir: str, pairs) -> None:
    cfg = load_cfg(config_dir, [])
    fps, min_midi = float(cfg.dataset.fps), int(cfg.dataset.min_midi)
    files = sorted(Path(probs_dir).glob("*.npz"))
    if not files:
        raise SystemExit(f"v2n_probs: no probabilities in {probs_dir}")
    probs = {f.stem: load_probs(f) for f in files}
    for pair in pairs:
        ot, ft = (float(v) for v in pair.split(":"))
        dec = hydra.utils.instantiate(cfg.eval.decoding, fps=fps,
                                      onset_threshold=ot, frame_threshold=ft)
        d = Path(out_dir) / f"on{ot:.2f}_fr{ft:.2f}"
        d.mkdir(parents=True, exist_ok=True)
        for name, x in probs.items():
            P.notes_to_midi(dec(x), d / f"{name}.mid", fps, min_midi)
        print(f"decoded {len(probs)} clips at onset {ot:.2f} frame {ft:.2f} -> {d}", flush=True)


def main(argv) -> None:
    usage = __doc__.split("\n\n")[1]
    if len(argv) >= 3 and argv[0] == "predict":
        run_predict(argv[1], argv[2], argv[3:])
    elif len(argv) >= 5 and argv[0] == "decode":
        run_decode(argv[1], argv[2], argv[3], argv[4:])
    else:
        raise SystemExit(usage)


if __name__ == "__main__":
    main(sys.argv[1:])
