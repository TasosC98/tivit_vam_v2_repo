"""SKY-Piano in V2N's input layout, made from OUR loader, so that V2N sees exactly the clips,
split, labels and keyboard corners that KeyWise sees (SKY.md, section 3 G).

V2N (Kim, Sohn, Nam, Lerch, ISMIR 2026; github.com/yonghyunk1m/V2N, MIT licence) reads a
data folder with ``Video/<record>.mp4``, ``TSV/<record>.tsv`` (onset, key_offset,
ped_offset, note, velocity; one header row), ``MIDI/<record>.mid`` (ground truth for its
own evaluation) and ``metadata.json`` ({i: {record_time, split, Point_LT, Point_RT,
Point_RB, Point_LB}}); its preprocessing warps every frame onto an 800 x 144 grayscale crop
at 25 fps. This module writes that folder; V2N's own code does the rest, unchanged.

* labels: ``labels.read_reference`` = KeyWise's references (MIDI put on the video's clock
  by -video_offset_s, notes before the video dropped, note-off = key release). ped_offset
  is written equal to key_offset: V2N's LinearLabeler uses ped_offset only where it equals
  key_offset (then at the same frame), so its training targets are the same as with the
  pedal-extended offset.
* corners: ours (configs/sky_corners.json, [A0 back, C8 back, C8 front, A0 front]), so
  the warp turns the 240828 camera (rot180) the right way by itself. V2N adds
  ``bottom_margin`` = 100 px BELOW the front edge (towards the player on PianoVAM, whose
  keyboard is 1673 px wide: median of its 107 metadata records). On SKY that is the wrong
  direction for the turned camera, so the preprocessing runs with bottom_margin=0 and the
  margin is put into the two front corners here: moved along the keyboard's side, away
  from the key backs, by 100 x (width / 1673) px = the same share of the keyboard as on
  PianoVAM. V2N reads integer pixels, so the corners are rounded (<= 0.5 px).
* clips without any note on the video: V2N's labeler cannot read an empty TSV. Training
  clips like that are left out (listed); in valid / test the build stops (the test set
  must be the same as KeyWise's).

    python -m pianovam_vision.sky_v2n build   --config configs/sky.yaml --out <folder>
    python -m pianovam_vision.sky_v2n check   --config configs/sky.yaml --out <folder>
    <V2N venv>/bin/python -m pianovam_vision.sky_v2n hdf5    --out <folder>   # after V2N's preprocessing
    <V2N venv>/bin/python -m pianovam_vision.sky_v2n preview --out <folder> --pictures <dir>
    python -m pianovam_vision.sky_v2n collect --config configs/sky.yaml --pred <V2N pred_midi> --to out/<name>_test

The folder holds links to the videos and SKY-derived labels: it stays on the server
(licence), it is never committed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REF_WIDTH_PX = 1673.0      # PianoVAM keyboard width (back edge), median of its 107 records
REF_MARGIN_PX = 100.0      # V2N preprocess.video.bottom_margin (PianoVAM pixels)
TSV_HEADER = "onset\tkey_offset\tped_offset\tnote\tvelocity"
MANIFEST = "SKY_V2N.json"
HDF5_NAME = "pianovam_v2.hdf5"       # V2N's default file name (configs/oofv_1s)
SPLITS = ("train", "valid", "test")
CROP_HW = (144, 800)


def v2n_corners(corners, ref_width: float = REF_WIDTH_PX,
                ref_margin: float = REF_MARGIN_PX) -> Tuple[np.ndarray, float]:
    """[LT, RT, RB, LB] = [A0 back, C8 back, C8 front, A0 front] -> the same with both front
    corners moved away from the key backs by V2N's margin scaled to this keyboard.
    Returns (corners, margin in pixels)."""
    c = np.asarray(corners, dtype=np.float64)
    if c.shape != (4, 2) or not np.isfinite(c).all():
        raise ValueError(f"need 4 finite corners [LT, RT, RB, LB], got {c.tolist()}")
    lt, rt, rb, lb = c
    margin = ref_margin * float(np.linalg.norm(rt - lt)) / ref_width

    def push(front, back):
        d = front - back
        return front + margin * d / np.linalg.norm(d)

    return np.array([lt, rt, push(rb, rt), push(lb, lt)]), margin


def _pt(p) -> str:
    return f"{int(round(float(p[0])))}, {int(round(float(p[1])))}"


def _link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and os.readlink(dst) == str(src):
            return
        dst.unlink()
    os.symlink(str(src), str(dst))


def _write_tsv(path: Path, notes) -> None:
    rows = [TSV_HEADER] + [f"{n.onset:.6f}\t{n.offset:.6f}\t{n.offset:.6f}\t{int(n.pitch)}\t{int(n.velocity)}"
                           for n in notes]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_midi(path: Path, notes) -> None:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    inst.notes += [pretty_midi.Note(velocity=int(min(127, max(1, n.velocity))), pitch=int(n.pitch),
                                    start=float(n.onset), end=float(max(n.offset, n.onset + 1e-3)))
                   for n in notes]
    pm.instruments.append(inst)
    pm.write(str(path))


def _recordings(config: str, overrides: Sequence[str] = ()):
    from .config import load_config
    from .metadata import recordings_from_cfg

    cfg = load_config(config, list(overrides))
    if cfg["data"].get("format") != "skypiano":
        raise SystemExit(f"{config}: data.format is not skypiano")
    report: Dict[str, int] = {}
    return cfg, recordings_from_cfg(cfg, report=report), report


def build(config: str, out: str | Path, overrides: Sequence[str] = ()) -> dict:
    from .labels import read_reference

    cfg, recs, report = _recordings(config, overrides)
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not (out / MANIFEST).exists():
        raise SystemExit(f"{out} exists and was not made by sky_v2n: choose an empty folder")
    root = Path(cfg["data"]["root"])
    video_dir = cfg["data"].get("video_dir", "")
    for sub in ("Video", "TSV", "MIDI"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    meta: Dict[str, dict] = {}
    records: Dict[str, dict] = {}
    groups: Dict[str, dict] = {}
    left_out: List[str] = []
    for rec in sorted(recs, key=lambda r: (SPLITS.index(r.split), r.record_time)):
        notes = read_reference(rec, cfg)
        if not notes:
            if rec.split == "train":
                left_out.append(rec.record_time)
                continue
            raise SystemExit(f"{rec.record_time} ({rec.split}) has no note on the video: V2N cannot "
                             f"read an empty TSV, and valid / test must stay KeyWise's")
        src = rec.video_path(root, video_dir, ".mp4")
        if not src.exists():
            raise SystemExit(f"video not found: {src}")
        name = rec.record_time
        _link(src.resolve(), out / "Video" / f"{name}.mp4")
        _write_tsv(out / "TSV" / f"{name}.tsv", notes)
        _write_midi(out / "MIDI" / f"{name}.mid", notes)
        c, margin = v2n_corners(rec.corners)
        meta[str(len(meta))] = {
            "record_time": name, "split": rec.split,
            "Point_LT": _pt(c[0]), "Point_RT": _pt(c[1]), "Point_RB": _pt(c[2]), "Point_LB": _pt(c[3]),
            "sky_group": rec.session, "player": rec.subset, "label_shift": rec.label_shift,
        }
        records[name] = {"split": rec.split, "notes": len(notes), "group": rec.session,
                         "last_offset_s": round(max(n.offset for n in notes), 3)}
        groups.setdefault(rec.session, {"margin_px": round(margin, 1),
                                        "corners_v2n": [meta[str(len(meta) - 1)][k] for k in
                                                        ("Point_LT", "Point_RT", "Point_RB", "Point_LB")]})
    # files of an earlier build that are no longer in the set (e.g. after a split change)
    stale = 0
    for sub, ext in (("Video", ".mp4"), ("TSV", ".tsv"), ("MIDI", ".mid")):
        for f in (out / sub).iterdir():
            if f.name.endswith(ext) and f.name[: -len(ext)] not in records:
                f.unlink()
                stale += 1
    (out / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    counts = {s: sum(r["split"] == s for r in records.values()) for s in SPLITS}
    notes_per = {s: sum(r["notes"] for r in records.values() if r["split"] == s) for s in SPLITS}
    manifest = {
        "made": time.strftime("%Y-%m-%d %H:%M"), "config": str(config), "overrides": list(overrides),
        "data_root": str(root), "clips": counts, "notes": notes_per,
        "train_left_out_no_notes": left_out, "loader_report": report,
        "margin": {"ref_width_px": REF_WIDTH_PX, "ref_margin_px": REF_MARGIN_PX,
                   "v2n_bottom_margin": 0, "note": "margin put into the front corners"},
        "groups": groups, "records": records,
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"V2N data folder {out}: clips {counts}, notes {notes_per}")
    print(f"  train clips left out (no note on the video): {len(left_out)} {left_out[:5]}")
    print(f"  old files removed: {stale}")
    for g, v in sorted(groups.items()):
        print(f"  {g}: margin {v['margin_px']} px, corners {v['corners_v2n']}")
    return manifest


def check(config: str, out: str | Path, overrides: Sequence[str] = ()) -> bool:
    """The folder against our loader: same clips and split, every video link alive, every
    TSV / MIDI with the reference's notes."""
    from .labels import read_reference

    cfg, recs, _ = _recordings(config, overrides)
    out = Path(out)
    man = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    by_meta = {m["record_time"]: m for m in meta.values()}
    want = {r.record_time: r for r in recs if r.record_time not in set(man["train_left_out_no_notes"])}
    problems: List[str] = []
    if set(by_meta) != set(want):
        problems.append(f"clips differ from the loader: only in the folder {sorted(set(by_meta) - set(want))[:5]}, "
                        f"only in the loader {sorted(set(want) - set(by_meta))[:5]}")
    for name, rec in sorted(want.items()):
        m = by_meta.get(name)
        if m is None:
            continue
        if m["split"] != rec.split:
            problems.append(f"{name}: split {m['split']} vs {rec.split}")
        v = out / "Video" / f"{name}.mp4"
        if not v.exists():
            problems.append(f"{name}: video link broken ({v})")
        tsv = out / "TSV" / f"{name}.tsv"
        n_tsv = len(tsv.read_text(encoding="utf-8").splitlines()) - 1 if tsv.exists() else -1
        n_ref = len(read_reference(rec, cfg))
        if n_tsv != n_ref:
            problems.append(f"{name}: TSV {n_tsv} notes vs reference {n_ref}")
        if not (out / "MIDI" / f"{name}.mid").exists():
            problems.append(f"{name}: no MIDI")
    counts = {s: sum(m["split"] == s for m in by_meta.values()) for s in SPLITS}
    for p in problems[:20]:
        print("FAILED", p)
    if problems:
        print(f"FAILED: {len(problems)} problem(s)")
        return False
    print(f"OK {out}: {counts} clips = the loader's ({len(man['train_left_out_no_notes'])} train clips "
          f"without notes left out), links alive, TSV notes = references")
    return True


def _hdf5_path(out: Path, split: str) -> Path:
    return out / "processed_v2" / split / HDF5_NAME


def check_hdf5(out: str | Path) -> bool:
    """After V2N's preprocessing: every clip in the HDF5 of its split, 800 x 144 grayscale
    crops at 25 fps, and how many clips have labels after the video's end."""
    import cv2
    import h5py

    out = Path(out)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    man = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    ok = True
    for split in SPLITS:
        names = sorted(m["record_time"] for m in meta.values() if m["split"] == split)
        p = _hdf5_path(out, split)
        if not p.exists():
            print(f"FAILED {split}: no {p}")
            ok = False
            continue
        with h5py.File(p, "r") as hf:
            have = set(hf.keys())
            missing = [n for n in names if n not in have]
            bad, late, frames = [], [], 0
            for n in names:
                if n not in have:
                    continue
                g = hf[n]
                nf = int(g.attrs["n_frames"])
                frames += nf
                img = cv2.imdecode(np.asarray(g["frames"][0], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is None or img.shape != CROP_HW or abs(float(g.attrs["actual_fps"]) - 25) > 1e-6:
                    bad.append(n)
                if man["records"][n]["last_offset_s"] > float(g.attrs["duration"]) + 0.04:
                    late.append(n)
        line = (f"{split}: {len(names) - len(missing)}/{len(names)} clips, {frames} frames "
                f"({frames / 25 / 60:.1f} min at 25 fps)")
        if missing or bad:
            ok = False
            print(f"FAILED {line}; missing {missing[:5]}, wrong size / fps {bad[:5]}")
        else:
            print(f"OK {line}; labels after the video's end in {len(late)} clip(s) {late[:3]}")
    return ok


def preview(out: str | Path, pictures: str | Path) -> Path:
    """One crop per camera set-up (the middle frame of its first clip, as V2N's model sees
    it), stacked with the set-up's name: A0 must be at the LEFT, the key backs at the TOP,
    the front edge and the hands below them."""
    import cv2
    import h5py

    out, pictures = Path(out), Path(pictures)
    pictures.mkdir(parents=True, exist_ok=True)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    first: Dict[str, dict] = {}
    for m in sorted(meta.values(), key=lambda m: m["record_time"]):
        first.setdefault(m["sky_group"], m)
    rows = []
    for group, m in sorted(first.items()):
        with h5py.File(_hdf5_path(out, m["split"]), "r") as hf:
            g = hf[m["record_time"]]
            nf = int(g.attrs["n_frames"])
            img = cv2.imdecode(np.asarray(g["frames"][nf // 2], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(pictures / f"{group}.png"), img)
        band = np.full((22, img.shape[1]), 255, np.uint8)
        cv2.putText(band, f"{group}  {m['record_time']}  (frame {nf // 2})", (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
        rows += [band, img]
    grid = pictures / "v2n_crops.png"
    cv2.imwrite(str(grid), np.vstack(rows))
    print(f"{len(first)} camera set-ups -> {grid}")
    return grid


def collect(config: str, pred: str | Path, to: str | Path, split: str = "test",
            overrides: Sequence[str] = ()) -> int:
    """Copy V2N's predicted MIDI of every clip of ``split`` into ``to`` (what score_midi
    reads); stops if V2N missed a clip (the comparison needs the same clips)."""
    _, recs, _ = _recordings(config, overrides)
    pred, to = Path(pred), Path(to)
    names = sorted(r.record_time for r in recs if r.split == split)
    missing = [n for n in names if not (pred / f"{n}.mid").exists()]
    if missing:
        raise SystemExit(f"V2N has no MIDI for {len(missing)} of {len(names)} {split} clips, "
                         f"e.g. {missing[:5]} (in {pred})")
    if to.exists():
        shutil.rmtree(to)
    to.mkdir(parents=True)
    for n in names:
        shutil.copyfile(pred / f"{n}.mid", to / f"{n}.mid")
    print(f"{len(names)} {split} predictions of V2N -> {to}")
    return len(names)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("build", "check", "collect"):
        p = sub.add_parser(c)
        p.add_argument("--config", required=True)
        p.add_argument("overrides", nargs="*")
        if c == "collect":
            p.add_argument("--pred", required=True, help="V2N's pred_midi folder")
            p.add_argument("--to", required=True, help="e.g. out/SKN1_test")
            p.add_argument("--split", default="test")
        else:
            p.add_argument("--out", required=True, help="the V2N data folder")
    p = sub.add_parser("hdf5")
    p.add_argument("--out", required=True)
    p = sub.add_parser("preview")
    p.add_argument("--out", required=True)
    p.add_argument("--pictures", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.config, a.out, a.overrides)
    elif a.cmd == "check":
        raise SystemExit(0 if check(a.config, a.out, a.overrides) else 1)
    elif a.cmd == "hdf5":
        raise SystemExit(0 if check_hdf5(a.out) else 1)
    elif a.cmd == "preview":
        preview(a.out, a.pictures)
    else:
        collect(a.config, a.pred, a.to, a.split, a.overrides)


if __name__ == "__main__":
    main()
