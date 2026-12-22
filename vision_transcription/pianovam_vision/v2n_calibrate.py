"""Valid-calibrated variants of V2N on SKY (SKY.md section 3 G, part 8): the same choices
KeyWise's ``calibrate`` makes on valid, made for V2N's outputs. Nothing here touches V2N's
network or weights; test is never used for a choice.

  thresholds  (SKN3b / SKLN3b) V2N's onset and frame thresholds chosen on valid, by the
              search of ``calibrate`` (onset grid at frame 0.5, then the frame grid, then the
              onset grid again; target full_f1, ties broken by onset_f1). Each pair is decoded
              by V2N's own decoder from the probabilities its predict saved
              (scripts/v2n_probs.py, run with V2N's Python) and scored here with our metric.
              Last line: the Hydra overrides for V2N's predict on test.
  shift       (SKN1c / SKLN1c) one time shift for every note (onset and offset), then an
              extra shift for black keys, chosen on V2N's valid MIDI as ``calibrate --timing``
              chooses them (KeyWise's "first" onset rule only: V2N's own rule is fixed), then
              applied to V2N's test MIDI (--apply / --to).

  python -m pianovam_vision.v2n_calibrate thresholds --config configs/sky.yaml --probs <dir> \\
      --work <dir> --v2n-python ~/venvs/v2n/bin/python --v2n-dir ~/V2N --v2n-config ~/V2N/configs/oofv_1s
  python -m pianovam_vision.v2n_calibrate shift --config configs/sky.yaml --pred out/SKN1c_valid \\
      --apply out/SKN1_test --to out/SKN1c_test
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import load_config
from .decode import BLACK_PITCH_CLASSES, parse_grid
from .labels import Note, read_reference
from .metadata import filter_by_split, recordings_from_cfg
from .metrics import note_scores
from .score_midi import load_midi_notes

ONSET_GRID = "0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.98"   # calibrate's grids
FRAME_GRID = "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9"
PROBS_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "v2n_probs.py"


def references(config: str, split: str, overrides: Sequence[str] = ()) -> Dict[str, List[Note]]:
    cfg = load_config(config, list(overrides))
    recs = filter_by_split(recordings_from_cfg(cfg), [split])
    if not recs:
        raise SystemExit(f"no {split} clips in {config}")
    return {r.record_time: read_reference(r, cfg) for r in recs}


def mean_scores(refs: Dict[str, List[Note]], ests: Dict[str, List[Note]], tol: float) -> Dict[str, float]:
    out: Dict[str, list] = {}
    for name, ref in refs.items():
        for k, v in note_scores(ref, ests[name], onset_tolerance=tol).items():
            out.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in out.items()}


def read_folder(folder: Path, names) -> Dict[str, List[Note]]:
    missing = [n for n in names if not (folder / f"{n}.mid").exists()]
    if missing:
        raise SystemExit(f"{folder}: no MIDI for {len(missing)} clips, e.g. {missing[:3]}")
    return {n: load_midi_notes(folder / f"{n}.mid") for n in names}


def better(m: Dict[str, float], b: Dict[str, float], target: str) -> bool:
    other = "onset_f1" if target == "full_f1" else "full_f1"
    return (m[target], m[other]) > (b[target], b[other])


# ---------------------------------------------------------------- thresholds (SKN3b)
def search_thresholds(score, onset_grid: Sequence[float], frame_grid: Sequence[float],
                      target: str = "full_f1"):
    """``calibrate``'s search order. ``score(pairs)`` -> {pair: mean scores} for a list of
    (onset, frame) pairs. Returns (best pair, its scores, every scored pair)."""
    og = sorted(set(onset_grid), reverse=True)
    fg = sorted(set(frame_grid))
    ft0 = 0.5 if 0.5 in fg else fg[len(fg) // 2]
    results: Dict[Tuple[float, float], Dict[str, float]] = {}
    best = None

    def stage(pairs):
        nonlocal best
        new = [p for p in pairs if p not in results]
        if new:
            results.update(score(new))
        for p in pairs:
            if best is None or better(results[p], results[best], target):
                best = p

    stage([(o, ft0) for o in og])
    stage([(best[0], f) for f in fg])
    if target == "full_f1":
        stage([(o, best[1]) for o in og])
    return best, results[best], results


def v2n_decode(args, pairs) -> None:
    cmd = [args.v2n_python, str(PROBS_SCRIPT), "decode", str(Path(args.probs).resolve()),
           str(Path(args.work).resolve()), args.v2n_config] + [f"{o}:{f}" for o, f in pairs]
    r = subprocess.run(cmd, cwd=args.v2n_dir)
    if r.returncode != 0:
        raise SystemExit(f"V2N's decoder failed (exit {r.returncode}): {' '.join(cmd)}")


def cmd_thresholds(args) -> None:
    refs = references(args.config, args.split, args.overrides)
    names = sorted(refs)
    have = sorted(p.stem for p in Path(args.probs).glob("*.npz"))
    if have != names:
        raise SystemExit(f"{args.probs} has probabilities of {len(have)} clips, the {args.split} "
                         f"split of {args.config} {len(names)} (not the same clips)")
    print(f"{len(names)} {args.split} clips of {args.config}; target {args.target}, onset tolerance "
          f"{args.tolerance * 1000:.0f} ms; each pair decoded by V2N's decoder", flush=True)

    def score(pairs):
        v2n_decode(args, pairs)
        out = {}
        for o, f in pairs:
            m = mean_scores(refs, read_folder(Path(args.work) / f"on{o:.2f}_fr{f:.2f}", names),
                            args.tolerance)
            print(f"  onset {o:.2f} frame {f:.2f}: onset_f1 {m['onset_f1']:.4f}  "
                  f"full_f1 {m['full_f1']:.4f}", flush=True)
            out[(o, f)] = m
        return out

    og = [float(x) for x in args.onset_grid.split(",")]
    fg = [float(x) for x in args.frame_grid.split(",")]
    (ot, ft), m, results = search_thresholds(score, og, fg, args.target)
    print(f"\n{'onset':>6} {'frame':>6} {'onset_f1':>9} {'full_f1':>9}")
    for (o, f), s in sorted(results.items()):
        star = "  <-- best" if (o, f) == (ot, ft) else ""
        print(f"{o:>6.2f} {f:>6.2f} {s['onset_f1']:>9.4f} {s['full_f1']:>9.4f}{star}")
    if ot in (min(og), max(og)):
        print(f"\nNOTE: best onset threshold {ot} is at the edge of the grid.")
    print("\n=== best settings ===")
    print(f"  onset_threshold = {ot:.2f}   frame_threshold = {ft:.2f}")
    print(f"  Note F1 (onset+pitch)        : {m['onset_f1']:.4f}")
    print(f"  Note F1 (onset+offset+pitch) : {m['full_f1']:.4f}")
    print(f"eval.decoding.onset_threshold={ot:.2f} eval.decoding.frame_threshold={ft:.2f}")


# ---------------------------------------------------------------- time shift (SKN1c)
def shifted(notes: Sequence[Note], shift: float, black: float) -> List[Note]:
    """``decode_notes``' rule: seconds added to onset and offset (+ ``black`` for black
    keys); a start moved before 0 is cut at 0, a note that then has no length is dropped."""
    out = []
    for n in notes:
        s = shift + (black if n.pitch % 12 in BLACK_PITCH_CLASSES else 0.0)
        on, off = max(n.onset + s, 0.0), n.offset + s
        if off > on:
            out.append(Note(on, off, n.pitch, n.velocity))
    return out


def search_shift(score, shifts: Sequence[float], blacks: Sequence[float], target: str = "full_f1"):
    """``calibrate --timing`` for the "first" onset rule: shift 0 first, then every shift,
    then every black-key shift at the best shift; the earliest of the best wins.
    ``score(shift, black)`` -> mean scores. Returns ((shift, black), scores, every one)."""
    tried: Dict[Tuple[float, float], Dict[str, float]] = {(0.0, 0.0): score(0.0, 0.0)}
    best_s = None
    for s in shifts:
        if (s, 0.0) not in tried:
            tried[(s, 0.0)] = score(s, 0.0)
        if best_s is None or better(tried[(s, 0.0)], tried[best_s], target):
            best_s = (s, 0.0)
    for b in blacks:
        if (best_s[0], b) not in tried:
            tried[(best_s[0], b)] = score(best_s[0], b)
    pick = (0.0, 0.0)
    for k, sc in tried.items():
        if better(sc, tried[pick], target):
            pick = k
    return pick, tried[pick], tried


MIDI_TICKS_PER_S = 4800        # resolution 2400 at 120 bpm


def write_midi(path: Path, notes: Sequence[Note]) -> None:
    """4800 ticks per second: a multiple of V2N's own MIDI grid (960 per second) and of the
    10 ms shift grid, so V2N's times + the shift are written exactly (the same times as the
    first version's 19200 per second). pretty_midi refuses to READ a file past 1e7 ticks:
    19200 per second broke on clips over 8.7 min (SKLN1c_p05, 2026-12-22); 4800 holds 34 min,
    and a longer clip stops here, not in the scoring."""
    import pretty_midi

    end = max((float(n.offset) for n in notes), default=0.0)
    if end * MIDI_TICKS_PER_S >= pretty_midi.pretty_midi.MAX_TICK:
        raise SystemExit(f"{path}: a note ends at {end:.1f} s; at {MIDI_TICKS_PER_S} ticks per second "
                         f"pretty_midi could not read the file back (limit {pretty_midi.pretty_midi.MAX_TICK:.0f} ticks)")
    pm = pretty_midi.PrettyMIDI(resolution=MIDI_TICKS_PER_S // 2, initial_tempo=120.0)
    inst = pretty_midi.Instrument(0)
    inst.notes += [pretty_midi.Note(velocity=int(min(127, max(1, n.velocity))), pitch=int(n.pitch),
                                    start=float(n.onset), end=float(n.offset)) for n in notes]
    pm.instruments.append(inst)
    pm.write(str(path))


def cmd_shift(args) -> None:
    refs = references(args.config, args.split, args.overrides)
    names = sorted(refs)
    ests = read_folder(Path(args.pred), names)
    print(f"{len(names)} {args.split} clips of {args.config} from {args.pred}; target {args.target}, "
          f"onset tolerance {args.tolerance * 1000:.0f} ms", flush=True)

    def score(s, b):
        m = mean_scores(refs, {n: shifted(e, s, b) for n, e in ests.items()}, args.tolerance)
        print(f"  shift {s * 1000:+5.0f} ms, black keys {b * 1000:+4.0f} ms more: onset_f1 "
              f"{m['onset_f1']:.4f}  full_f1 {m['full_f1']:.4f}", flush=True)
        return m

    shifts, blacks = parse_grid(args.grid), parse_grid(args.black_grid)
    (s, b), m, tried = search_shift(score, shifts, blacks, args.target)
    base = tried[(0.0, 0.0)]
    print(f"\nbest timing: shift {s * 1000:+.0f} ms, black keys {b * 1000:+.0f} ms more "
          f"(onset_f1 {base['onset_f1']:.4f} -> {m['onset_f1']:.4f}, "
          f"full_f1 {base['full_f1']:.4f} -> {m['full_f1']:.4f})")
    if s in (min(shifts), max(shifts)) and len(shifts) > 1:
        print(f"NOTE: best shift {s} s is at the edge of the grid.")
    if args.apply:
        src, dst = Path(args.apply), Path(args.to)
        files = sorted(src.glob("*.mid"))
        if not files:
            raise SystemExit(f"no MIDI in {src}")
        dst.mkdir(parents=True, exist_ok=True)
        for f in files:
            write_midi(dst / f.name, shifted(load_midi_notes(f), s, b))
        print(f"{len(files)} MIDI files of {src}, shifted -> {dst}")
    print("\n=== best timing ===")
    print(f"time_shift_s={s:+.3f} black_shift_s={b:+.3f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("thresholds", "shift"):
        p = sub.add_parser(c)
        p.add_argument("--config", required=True)
        p.add_argument("--split", default="valid")
        p.add_argument("--target", default="full_f1", choices=["onset_f1", "full_f1"])
        p.add_argument("--tolerance", type=float, default=0.05)
        p.add_argument("overrides", nargs="*")
    p = sub.choices["thresholds"]
    p.add_argument("--probs", required=True, help="V2N's saved probabilities (scripts/v2n_probs.py)")
    p.add_argument("--work", required=True, help="where the decoded MIDI of each pair goes")
    p.add_argument("--v2n-python", required=True)
    p.add_argument("--v2n-dir", required=True)
    p.add_argument("--v2n-config", required=True, help="V2N's configs/oofv_1s")
    p.add_argument("--onset_grid", default=ONSET_GRID)
    p.add_argument("--frame_grid", default=FRAME_GRID)
    p = sub.choices["shift"]
    p.add_argument("--pred", required=True, help="V2N's MIDI of the valid clips")
    p.add_argument("--grid", default="-0.10:0.10:0.01", help="time shifts (s), as SKE3c")
    p.add_argument("--black_grid", default="-0.03:0.03:0.01", help="extra shifts for black keys (s)")
    p.add_argument("--apply", default=None, help="V2N's test MIDI to shift with the chosen values")
    p.add_argument("--to", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "shift" and bool(args.apply) != bool(args.to):
        ap.error("--apply and --to go together")
    if args.split == "test":
        ap.error("choices are made on valid, never on test")
    (cmd_thresholds if args.cmd == "thresholds" else cmd_shift)(args)


if __name__ == "__main__":
    main(sys.argv[1:])
