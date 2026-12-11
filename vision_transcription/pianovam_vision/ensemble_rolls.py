"""Seed ensemble from saved model outputs: average the probability rolls of several runs.

A named variant, added on 2026-12-11 AFTER the SKY test results were seen (SKY.md,
section 4): the runs of one recipe are averaged frame by frame (onset and frame
probabilities, and velocity when every member has it); then the thresholds are chosen
on valid and test is scored exactly as for a single run. No model is run: the tool reads
the rolls that the members' own evaluations saved in rolls/<eval name>/{valid,test}.

    python -m pianovam_vision.ensemble_rolls --out SKE1ens_sky_full \\
        --members SKE1_sky_full,SKE1s2_sky_full,SKE1s3_sky_full
    bash scripts/evaluate_run.sh SKE1ens_sky_full configs/sky.yaml runs/sky_full/best.pt full_f1
    python -m pianovam_vision.ensemble_rolls --verify SKE1ens_sky_full

How the evaluation reads them: rolls/<out>/<split>/meta.json is a copy of the FIRST
member's, so calibrate / evaluate, run with the first member's checkpoint, config and
data config (the same call as that member's evaluation), load the averaged rolls instead
of running the model. Two traps, both checked:

* a recording missing from the ensemble would be predicted by the first member alone:
  every member must hold every recording, the ensemble is written complete (temporary
  folder, renamed at the end), and --verify, run after the evaluation, checks that no
  file was added, removed or rewritten (SHA-1 of each file, kept in ENSEMBLE.json);
* a call with another checkpoint, config or data config finds a different meta.json and
  DELETES the rolls (rolls.RollsCache): --verify reports that too.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

# meta.json fields that must agree between members (the checkpoint fields differ)
SAME_KEYS = ("data_format", "data_root", "split", "max_frames", "fps", "warp", "decode_height")
MANIFEST = "ENSEMBLE.json"


def _records(d: Path) -> List[str]:
    return sorted(f.name[:-4] for f in d.glob("*.npz") if not f.name.endswith(".partial.npz"))


def _sha1(f: Path) -> str:
    h = hashlib.sha1()
    with open(f, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(f: Path) -> Dict[str, np.ndarray]:
    with np.load(f) as z:
        return {k: z[k].astype(np.float64) for k in z.files}


def _meta(d: Path) -> dict:
    f = d / "meta.json"
    if not f.exists():
        raise SystemExit(f"no {f}: run that member's evaluation first (it saves the rolls)")
    return json.loads(f.read_text(encoding="utf-8"))


def build(rolls_root: Path, out: str, members: List[str], splits: List[str]) -> None:
    if len(members) < 2:
        raise SystemExit("an ensemble needs at least two members")
    if len(set(members)) != len(members) or out in members:
        raise SystemExit("each member once, and the ensemble's name must be new")
    for split in splits:
        dst = rolls_root / out / split
        if (dst / MANIFEST).exists():
            old = json.loads((dst / MANIFEST).read_text(encoding="utf-8"))
            if old.get("members") != members:
                raise SystemExit(f"{dst} holds another ensemble ({old.get('members')}); remove it first")
            print(f"{out}/{split}: already built ({len(old['files'])} recordings)")
            continue
        if dst.exists():
            raise SystemExit(f"{dst} exists and is not an ensemble; remove it first")
        srcs = [rolls_root / m / split for m in members]
        metas = [_meta(s) for s in srcs]
        for m, meta in zip(members[1:], metas[1:]):
            diff = [k for k in SAME_KEYS if meta.get(k) != metas[0].get(k)]
            if diff:
                raise SystemExit(f"{m}/{split} was made with other settings than {members[0]}: {diff}")
        recs = [_records(s) for s in srcs]
        if not recs[0]:
            raise SystemExit(f"no rolls in {srcs[0]}")
        for m, r in zip(members[1:], recs[1:]):
            if r != recs[0]:
                only0, only1 = sorted(set(recs[0]) - set(r)), sorted(set(r) - set(recs[0]))
                raise SystemExit(f"{m}/{split} and {members[0]}/{split} hold different recordings "
                                 f"(only in {members[0]}: {only0[:5]}, only in {m}: {only1[:5]})")
        tmp = rolls_root / out / f"{split}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for rec in recs[0]:
            arrs = [_load(s / f"{rec}.npz") for s in srcs]
            shapes = {(a["onset"].shape, a["frame"].shape) for a in arrs}
            if len(shapes) != 1:
                raise SystemExit(f"{rec}: the members' rolls have different shapes {sorted(shapes)}")
            mean = {k: np.mean([a[k] for a in arrs], axis=0).astype(np.float32) for k in ("onset", "frame")}
            if all("velocity" in a for a in arrs):
                mean["velocity"] = np.mean([a["velocity"] for a in arrs], axis=0).astype(np.float32)
            np.savez_compressed(tmp / f"{rec}.npz", **mean)
        shutil.copyfile(srcs[0] / "meta.json", tmp / "meta.json")
        manifest = {
            "members": members, "split": split, "made": time.strftime("%Y-%m-%d %H:%M"),
            "how": "frame-by-frame mean of the members' probability rolls",
            "meta_from": members[0], "meta": metas[0],
            "evaluate_with": f"the checkpoint, config and data config of {members[0]}'s evaluation",
            "files": {f.name: _sha1(f) for f in sorted(tmp.glob("*.npz"))},
        }
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        tmp.rename(dst)
        print(f"{out}/{split}: mean of {len(members)} runs ({', '.join(members)}), "
              f"{len(recs[0])} recordings -> {dst}")


def verify(rolls_root: Path, out: str) -> bool:
    """True when every split of the ensemble still holds exactly the files it was built with."""
    dirs = sorted(d for d in (rolls_root / out).iterdir() if (d / MANIFEST).exists()) \
        if (rolls_root / out).is_dir() else []
    if not dirs:
        print(f"FAILED: no ensemble in {rolls_root / out}")
        return False
    ok = True
    for d in dirs:
        man = json.loads((d / MANIFEST).read_text(encoding="utf-8"))
        want = man["files"]
        have = {f.name for f in d.glob("*.npz")}
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else None
        problems = []
        if meta != man["meta"]:
            problems.append("meta.json changed: the evaluation used another checkpoint, config or "
                            "data config (the rolls were then deleted or replaced)")
        missing, extra = sorted(set(want) - have), sorted(have - set(want))
        if missing:
            problems.append(f"{len(missing)} file(s) missing, e.g. {missing[:3]}")
        if extra:
            problems.append(f"{len(extra)} file(s) added by a model run, e.g. {extra[:3]}")
        changed = [n for n in sorted(set(want) & have) if _sha1(d / n) != want[n]]
        if changed:
            problems.append(f"{len(changed)} file(s) rewritten, e.g. {changed[:3]}")
        if problems:
            ok = False
            print(f"FAILED {out}/{d.name}: " + "; ".join(problems))
            print("  -> the scores of this evaluation are NOT the ensemble's; delete its results "
                  "and rolls and build it again")
        else:
            print(f"OK {out}/{d.name}: the {len(want)} averaged rolls of {', '.join(man['members'])} "
                  f"are unchanged (the evaluation read them, no model ran)")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rolls_root", default="rolls")
    ap.add_argument("--out", help="name of the ensemble (= its evaluation name)")
    ap.add_argument("--members", help="comma-separated evaluation names; the first one's "
                                      "checkpoint is used to evaluate the ensemble")
    ap.add_argument("--splits", default="valid,test")
    ap.add_argument("--verify", metavar="NAME", help="after the evaluation: check the rolls were read, not replaced")
    args = ap.parse_args()
    root = Path(args.rolls_root)
    if args.verify:
        raise SystemExit(0 if verify(root, args.verify) else 1)
    if not args.out or not args.members:
        ap.error("--out and --members are needed (or --verify NAME)")
    build(root, args.out, [m.strip() for m in args.members.split(",") if m.strip()],
          [s.strip() for s in args.splits.split(",") if s.strip()])


if __name__ == "__main__":
    main()
