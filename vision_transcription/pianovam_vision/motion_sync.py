"""Model-free sync check: when do the keys move in the strip, around the labelled onsets?

    # what "in sync" looks like: a dataset known to be in sync (PianoVAM valid)
    python -m pianovam_vision.motion_sync --config configs/vam_full.yaml --splits valid \
        --csv results/motion_sync_vam_valid.csv
    # SKY-Piano, every split, compared with it
    python -m pianovam_vision.motion_sync --config configs/sky.yaml \
        --reference results/motion_sync_vam_valid.csv --csv results/motion_sync_sky.csv \
        --flag_out results/motion_sync_sky_flagged.txt

For each recording (from the strip cache, at the label rate): motion = mean absolute frame
difference in each key's tile (the model's 88 tiles); for every labelled onset, the motion
of its key from -L to +L frames around the onset frame, minus that key's median motion,
averaged over the recording's notes = a profile. Its peak (sub-frame, parabola) is the lag
between the key motion and the labels; ``contrast`` says how clear the peak is. A recording
in sync shows the lag of the reference dataset; SKY clips more than ``--flag_ms`` from it
are listed (SKY.md: the card's offsets are the labels, flagged clips are reported with and
without -- never dropped silently). It reads the labels of every split: it is a data
check fixed before any result, not a choice of model or threshold. CPU only.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import N_KEYS, PITCH_MIN
from .config import load_config
from .labels import read_reference
from .metadata import filter_by_split, recordings_from_cfg


def tile_motion(reader, chunk: int = 256) -> np.ndarray:
    """(T, 88) mean absolute difference to the previous frame in each key's tile."""
    n = len(reader)
    out = np.zeros((n, N_KEYS), np.float32)
    prev = None
    for a in range(0, n, chunk):
        fr = reader.read_warped(np.arange(a, min(n, a + chunk))).astype(np.float32).mean(axis=-1)
        stack = fr if prev is None else np.concatenate([prev[None], fr])
        d = np.abs(np.diff(stack, axis=0))                         # (k, H, W)
        k, h, w = d.shape
        m = d.reshape(k, h, N_KEYS, w // N_KEYS).mean(axis=(1, 3))
        out[a + (1 if prev is None else 0):a + (1 if prev is None else 0) + k] = m
        prev = fr[-1]
    return out


def onset_profile(motion: np.ndarray, notes, fps: float, half: int = 15) -> tuple[np.ndarray, int]:
    """Mean motion of each note's key at onset frame + lag (lag -half..+half), minus the
    key's median motion. Returns (profile, notes used)."""
    T = len(motion)
    base = np.median(motion, axis=0)
    prof = np.zeros(2 * half + 1)
    used = 0
    for n in notes:
        k = n.pitch - PITCH_MIN
        f = int(round(n.onset * fps))
        if 0 <= k < N_KEYS and half <= f < T - half:
            prof += motion[f - half:f + half + 1, k] - base[k]
            used += 1
    return (prof / used if used else prof), used


def peak_lag(prof: np.ndarray) -> tuple[float, float]:
    """(lag in frames of the profile's peak, sub-frame; contrast = peak minus the mean of
    the profile's outer third)."""
    half = (len(prof) - 1) // 2
    i = int(np.argmax(prof))
    lag = float(i - half)
    if 0 < i < len(prof) - 1:
        y0, y1, y2 = prof[i - 1], prof[i], prof[i + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            lag += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    outer = np.r_[prof[:half // 3 + 1], prof[-(half // 3 + 1):]]
    return lag, float(prof[i] - outer.mean())


def summarize(rows: List[Dict], ref_ms: Optional[float], flag_ms: float, min_notes: int,
              min_contrast: float) -> List[str]:
    """Print the summary; mark rows 'flag' / 'unsure' in place; return the flagged ids."""
    for r in rows:
        sure = r["notes"] >= min_notes and r["contrast"] >= min_contrast
        r["status"] = ("unsure" if not sure else
                       "flag" if ref_ms is not None and abs(r["lag_ms"] - ref_ms) > flag_ms else "ok")
    groups = defaultdict(list)
    for r in rows:
        for key in (f"split {r['split']}", f"set-up {r['session'] or '-'}",
                    f"offset method {r['offset_method'] or '-'}"):
            groups[key].append(r)
    print(f"\n{'group':34} {'recs':>5} {'sure':>5} lag ms median [IQR]   " +
          ("flagged (> %.0f ms from %.0f)" % (flag_ms, ref_ms) if ref_ms is not None else ""))
    for g in sorted(groups):
        rs = groups[g]
        lags = np.array([r["lag_ms"] for r in rs if r["status"] != "unsure"])
        q = np.percentile(lags, [25, 50, 75]) if len(lags) else [np.nan] * 3
        print(f"{g:34} {len(rs):5d} {len(lags):5d} {q[1]:+7.0f} [{q[0]:+.0f}, {q[2]:+.0f}]"
              + (f"   {sum(r['status'] == 'flag' for r in rs)}" if ref_ms is not None else ""))
    flagged = [r["record"] for r in rows if r["status"] == "flag"]
    if ref_ms is not None:
        print(f"\nflagged ({len(flagged)}): {' '.join(flagged) if flagged else '-'}")
    return flagged


def main(argv: Optional[Sequence[str]] = None) -> None:
    from .strip_cache import try_open_cached

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", nargs="*", default=None, help="default: train + valid + test")
    ap.add_argument("--half", type=int, default=15, help="lags -half..+half frames (15 = 0.5 s at 30 fps)")
    ap.add_argument("--reference", default=None, help="CSV of a dataset in sync (its median lag)")
    ap.add_argument("--flag_ms", type=float, default=33.0)
    ap.add_argument("--min_notes", type=int, default=20)
    ap.add_argument("--min_contrast", type=float, default=0.5)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--flag_out", default=None, help="text file: the flagged recordings, one per line")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    d, fps = cfg["data"], float(cfg["labels"]["fps"])
    splits = a.splits or (list(d["train_splits"]) + list(d["valid_splits"]) + list(d["test_splits"]))
    excl = set(d.get("exclude_records", []) or [])
    recs = [r for r in filter_by_split(recordings_from_cfg(cfg), splits) if r.record_time not in excl]
    rows = []
    for rec in recs:
        reader, why = try_open_cached(cfg, rec, 0)
        if reader is None:
            print(f"{rec.record_time}: [skipped] {why}", flush=True)
            continue
        prof, used = onset_profile(tile_motion(reader), read_reference(rec, cfg), fps, a.half)
        lag, contrast = peak_lag(prof)
        rows.append({"record": rec.record_time, "split": rec.split, "subset": rec.subset,
                     "session": rec.session, "offset_method": rec.offset_method,
                     "label_shift_ms": round(1000 * rec.label_shift, 1), "notes": used,
                     "lag_frames": round(lag, 2), "lag_ms": round(1000 * lag / fps, 1),
                     "contrast": round(contrast, 3)})
        print(f"{rec.record_time:40} {rec.split:5} notes {used:5d}  lag {rows[-1]['lag_ms']:+7.1f} ms  "
              f"contrast {contrast:.2f}", flush=True)
    if not rows:
        raise SystemExit("nothing analysed (no strip cache?)")
    ref_ms = None
    if a.reference:
        with open(a.reference, encoding="utf-8", newline="") as f:
            ref = [r for r in csv.DictReader(f)
                   if int(r["notes"]) >= a.min_notes and float(r["contrast"]) >= a.min_contrast]
        ref_ms = float(np.median([float(r["lag_ms"]) for r in ref]))
        print(f"\nreference {a.reference}: {len(ref)} recordings, median lag {ref_ms:+.1f} ms")
    flagged = summarize(rows, ref_ms, a.flag_ms, a.min_notes, a.min_contrast)
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"per-recording table -> {a.csv}")
    if a.flag_out:
        Path(a.flag_out).write_text("".join(x + "\n" for x in flagged), encoding="utf-8")
        print(f"flagged list -> {a.flag_out}")


if __name__ == "__main__":
    main()
