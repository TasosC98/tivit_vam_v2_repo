"""Leave-one-player-out: pool the per-recording score files of the folds into one.

Every fold scores its own test player (results/<fold eval>_vs_baseline.csv, written by
score_midi for KeyWise and V2N alike). Pooled over the five folds, every clip of P03-P07 is
scored exactly once, by a model that never saw its player. This writes
results/<out>_vs_baseline.csv (what paper/compare_runs.py reads) and prints the mean of each
fold and the pooled mean over all clips.

    python -m pianovam_vision.merge_folds --results results --out SKL1_lopo \
        --folds SKL1_p03,SKL1_p04,SKL1_p05,SKL1_p06,SKL1_p07

It stops if a fold file is missing or empty, if the files have different columns, if a clip
is in two folds, or if a fold holds more than one player or two folds the same player.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

SHOWN = [("onset_f1@50", "On@50"), ("onset_f1@100", "On@100"), ("offtol_f1@50", "OnOff@50"),
         ("frame_f1", "Frame")]


def _read(path: Path):
    if not path.exists():
        raise SystemExit(f"missing {path}")
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        rows = list(r)
        return list(r.fieldnames or []), rows


def merge(results: str | Path, out: str, folds: List[str]) -> List[dict]:
    results = Path(results)
    if len(folds) < 2 or len(set(folds)) != len(folds):
        raise SystemExit(f"need two or more different folds, got {folds}")
    header: List[str] = []
    rows: List[dict] = []
    seen: Dict[str, str] = {}
    players: Dict[str, str] = {}
    table = []
    for name in folds:
        cols, part = _read(results / f"{name}_vs_baseline.csv")
        if not part:
            raise SystemExit(f"{name}: no recordings")
        if not header:
            header = cols
        elif cols != header:
            raise SystemExit(f"{name}: columns differ from {folds[0]}")
        for r in part:
            if r["record"] in seen:
                raise SystemExit(f"{r['record']} is in {seen[r['record']]} and in {name}")
            seen[r["record"]] = name
        if "subset" in header:
            who = sorted({r["subset"] for r in part})
            if len(who) != 1:
                raise SystemExit(f"{name}: a fold tests one player, this one {who}")
            if who[0] in players:
                raise SystemExit(f"{name} and {players[who[0]]} both test {who[0]}")
            players[who[0]] = name
        rows += part
        table.append((name, part))
    with (results / f"{out}_vs_baseline.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)

    def mean(part, m):
        v = [float(r[f"pred:{m}"]) for r in part if r.get(f"pred:{m}") not in (None, "")]
        return 100 * sum(v) / len(v) if v else float("nan")

    shown = [(m, s) for m, s in SHOWN if f"pred:{m}" in header]
    print(f"{out}: {len(folds)} folds, {len(rows)} recordings -> {results / (out + '_vs_baseline.csv')}")
    print(f"{'fold':24s} {'player':6s} {'clips':>5s} " + " ".join(f"{s:>8s}" for _, s in shown))
    for name, part in table:
        who = part[0].get("subset", "-") if "subset" in header else "-"
        print(f"{name:24s} {who:6s} {len(part):5d} " + " ".join(f"{mean(part, m):8.1f}" for m, _ in shown))
    print(f"{'pooled (mean over clips)':24s} {'':6s} {len(rows):5d} " + " ".join(f"{mean(rows, m):8.1f}" for m, _ in shown))
    print(f"{'mean of the fold means':24s} {'':6s} {'':5s} "
          + " ".join(f"{sum(mean(p, m) for _, p in table) / len(table):8.1f}" for m, _ in shown))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True, help="name of the pooled file: results/<out>_vs_baseline.csv")
    ap.add_argument("--folds", required=True, help="comma-separated evaluation names, one per fold")
    a = ap.parse_args()
    merge(a.results, a.out, [x for x in a.folds.split(",") if x])


if __name__ == "__main__":
    main()
