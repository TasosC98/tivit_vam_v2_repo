"""DIAGNOSIS ONLY -- the test data are used, so nothing here is a result or a choice.

Why does KeyWise find too few notes on SKY players it has not seen? (SKY.md, part 9.)
On our split the onset threshold chosen on the valid player was too high for the test
players (the 2026-12-11 table in SKY.md). This re-decodes ONE
evaluation's SAVED test outputs (``rolls/<name>/test``, read only) at other onset
thresholds and scores them exactly as ``evaluate`` does: the decode settings of
``results/<name>_calibrate.txt`` with only the onset threshold changed. At the threshold
the valid player chose it must give the evaluation's own headline (else it stops), so
the other rows differ from the reported run in the threshold alone.

    python -m pianovam_vision.testgrid run --name SKL1s2_p07 --config configs/sky_lopo_p07.yaml \\
        --checkpoint runs/lopo_p07_s2/best.pt          > results/diag/threshold_check/SKL1s2_p07.txt
    python -m pianovam_vision.testgrid summary --dir results/diag/threshold_check \\
        > results/diag/threshold_check/summary.txt

No model runs: a missing or foreign saved output is an error, never recomputed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

GRID = "0.5,0.6,0.7,0.8,0.9"
TAG = "TESTGRID"                 # the machine-readable last line of a run's output


def decode_line(path: Path) -> List[str]:
    """The last ``decode.onset_threshold=...`` line of a calibrate output, as overrides
    (what scripts/evaluate_run.sh passes to the evaluation)."""
    line = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if s.startswith("decode.onset_threshold="):
            line = s
    if line is None:
        raise SystemExit(f"no 'decode.onset_threshold=' line in {path}")
    return line.split()


def headline(path: Path) -> float:
    """Onset F1 at 50 ms (0..1) of an evaluation output (results/<name>_test.txt)."""
    for raw in reversed(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        m = re.search(r"headline: .*50 ms\) = ([0-9.]+)", raw)
        if m:
            return float(m.group(1))
    raise SystemExit(f"no headline in {path}")


def with_onset(cfg: Dict, t: float) -> Dict:
    c = dict(cfg)
    c["decode"] = dict(cfg["decode"], onset_threshold=float(t))
    return c


def score_grid(recs, rolls_dir: Path, cfg: Dict, grid: Sequence[float]) -> Dict:
    """Per threshold: per-clip onset F1 / P / R at 50 ms, F1 at 100 ms, predicted notes;
    per clip: reference notes and player."""
    from .decode import decode_with_cfg
    from .labels import read_reference
    from .metrics import note_scores_protocols

    fps = cfg["labels"]["fps"]
    out = {t: defaultdict(list) for t in grid}
    clips = []
    for rec in recs:
        f = rolls_dir / f"{rec.record_time}.npz"
        if not f.exists():
            raise SystemExit(f"no saved test output {f}: this tool never runs the model")
        with np.load(f) as z:
            on, fr = z["onset"].astype(np.float64), z["frame"].astype(np.float64)
            vel = z["velocity"].astype(np.float64) if "velocity" in z.files else None
        ref = [n for n in read_reference(rec, cfg) if n.onset < len(on) / fps]
        clips.append({"record": rec.record_time, "player": rec.subset or "-", "ref": len(ref)})
        for t in grid:
            est = decode_with_cfg(on, fr, vel, with_onset(cfg, t))
            s = note_scores_protocols(ref, est)
            for k in ("onset_f1@50", "onset_p@50", "onset_r@50", "onset_f1@100"):
                out[t][k].append(s[k])
            out[t]["est"].append(len(est))
    return {"clips": clips, "grid": out}


def report(name: str, chosen: float, want: float, res: Dict, decode: Sequence[str]) -> str:
    clips, g = res["clips"], res["grid"]
    ref = np.array([c["ref"] for c in clips], dtype=np.float64)
    players = sorted({c["player"] for c in clips})
    lines = [f"testgrid {name}: DIAGNOSIS ONLY (test data used; never a result or a choice)",
             f"decode chosen on valid: {' '.join(decode)}",
             f"{len(clips)} test clips, {int(ref.sum())} reference notes; players {', '.join(players)}", ""]
    got = float(np.mean(g[chosen]["onset_f1@50"]))
    ok = f"{got:.4f}" == f"{want:.4f}"          # the evaluation prints its headline with 4 decimals
    lines.append(f"at valid's onset threshold {chosen:.2f}: onset F1@50 {got:.4f}, the evaluation's headline "
                 f"{want:.4f} -> {'reproduced' if ok else 'NOT REPRODUCED'}")
    if not ok:
        raise SystemExit("\n".join(lines) + "\nthe saved outputs do not give the evaluation's score: stopped")
    head = f"\n  onset thr   On@50   P@50   R@50  On@100  pred/ref   " + "  ".join(f"{p:>6s}" for p in players)
    lines.append(head)
    best_t, best_f = chosen, got
    for t in sorted(g):
        f = float(np.mean(g[t]["onset_f1@50"]))
        per = []
        for p in players:
            idx = [i for i, c in enumerate(clips) if c["player"] == p]
            per.append(f"{100 * np.mean([g[t]['onset_f1@50'][i] for i in idx]):6.1f}")
        mark = "  <- valid's choice" if abs(t - chosen) < 1e-9 else ""
        lines.append(f"  {t:9.2f}  {100 * f:6.1f} {100 * np.mean(g[t]['onset_p@50']):6.1f} "
                     f"{100 * np.mean(g[t]['onset_r@50']):6.1f} {100 * np.mean(g[t]['onset_f1@100']):7.1f} "
                     f"{sum(g[t]['est']) / max(1.0, ref.sum()):9.2f}   " + "  ".join(per) + mark)
        if f > best_f + 1e-12:
            best_t, best_f = t, f
    rc = sum(g[chosen]["est"]) / max(1.0, ref.sum())
    rb = sum(g[best_t]["est"]) / max(1.0, ref.sum())
    lines.append(f"\nbest on test: onset threshold {best_t:.2f} (On@50 {100 * best_f:.1f}, "
                 f"{100 * (best_f - got):+.1f} over valid's choice) -- a diagnosis, not a result")
    lines.append(f"{TAG} name={name} chosen={chosen:.2f} f1_chosen={got:.4f} best={best_t:.2f} "
                 f"f1_best={best_f:.4f} ratio_chosen={rc:.3f} ratio_best={rb:.3f}")
    return "\n".join(lines)


def cmd_run(args) -> None:
    import torch

    from .config import config_from_checkpoint
    from .metadata import filter_by_split, recordings_from_cfg
    from .rolls import rolls_meta

    res_dir, rolls_dir = Path(args.results), Path(args.rolls) / args.name / "test"
    decode = decode_line(res_dir / f"{args.name}_calibrate.txt")
    chosen = float(decode[0].split("=", 1)[1])
    want = headline(res_dir / f"{args.name}_test.txt")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = config_from_checkpoint(ckpt, args.config, list(decode))
    meta_p = rolls_dir / "meta.json"
    if not meta_p.exists():
        raise SystemExit(f"no {meta_p}: no saved test outputs of {args.name}")
    if json.loads(meta_p.read_text(encoding="utf-8")) != rolls_meta(args.checkpoint, cfg, "test", 0):
        raise SystemExit(f"{rolls_dir} was not made by {args.checkpoint} with this config: stopped")
    excl = set(cfg["data"].get("exclude_records", []) or [])
    recs = [r for r in filter_by_split(recordings_from_cfg(cfg), ["test"]) if r.record_time not in excl]
    grid = sorted({round(float(x), 4) for x in args.grid.split(",") if x.strip()} | {chosen})
    print(report(args.name, chosen, want, score_grid(recs, rolls_dir, cfg, grid), decode))


def parse_tag(text: str) -> Optional[Dict[str, str]]:
    for raw in reversed(text.splitlines()):
        if raw.startswith(TAG + " "):
            return dict(kv.split("=", 1) for kv in raw.split()[1:])
    return None


def cmd_summary(args) -> None:
    rows = []
    for p in sorted(Path(args.dir).glob("*.txt")):
        if p.name == "summary.txt":
            continue
        t = parse_tag(p.read_text(encoding="utf-8", errors="replace"))
        if t:
            rows.append(t)
    if not rows:
        raise SystemExit(f"no testgrid outputs in {args.dir}")
    print("DIAGNOSIS ONLY (test data used; never a result or a choice): every run's test onset F1 @50 at the "
          "threshold valid chose and at the best threshold on test\n")
    print(f"  {'evaluation':24s} {'valid chose':>11s} {'On@50':>6s} {'pred/ref':>8s} | {'best on test':>12s} "
          f"{'On@50':>6s} {'pred/ref':>8s} {'gain':>6s}")
    gains = []
    for t in rows:
        gain = 100 * (float(t["f1_best"]) - float(t["f1_chosen"]))
        gains.append(gain)
        print(f"  {t['name']:24s} {float(t['chosen']):11.2f} {100 * float(t['f1_chosen']):6.1f} "
              f"{float(t['ratio_chosen']):8.2f} | {float(t['best']):12.2f} {100 * float(t['f1_best']):6.1f} "
              f"{float(t['ratio_best']):8.2f} {gain:+6.1f}")
    lower = sum(1 for t in rows if float(t["best"]) < float(t["chosen"]) - 1e-9)
    print(f"\n{len(rows)} runs; best test threshold LOWER than valid's choice in {lower}; gain median "
          f"{np.median(gains):+.1f}, max {max(gains):+.1f} points (an upper bound: chosen on test)")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True, help="evaluation name: rolls/<name>/test, results/<name>_*.txt")
    r.add_argument("--config", required=True)
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--grid", default=GRID, help="onset thresholds (valid's choice is always added)")
    r.add_argument("--results", default="results")
    r.add_argument("--rolls", default="rolls")
    s = sub.add_parser("summary")
    s.add_argument("--dir", default="results/diag/threshold_check")
    args = ap.parse_args(argv)
    (cmd_run if args.cmd == "run" else cmd_summary)(args)


if __name__ == "__main__":
    main(sys.argv[1:])
