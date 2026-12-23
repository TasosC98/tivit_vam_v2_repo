"""KeyWise-H on SKY-Piano (SKY.md, part 10): which hand and which finger played each note,
ZERO-SHOT -- the hand models trained on PianoVAM (hand_notes, no SKY training, no model
change) against the release's motion-capture fingering.

Fixed before any SKY hand result (SKY.md section 1, 2026-12-10):
* labels = tiers A+B of ``fingering.csv.gz``; tier C and the 2,269 hand-labelled notes
  (``fingering_human.csv.gz``, 3 test pieces) are reported separately and decide nothing;
* the corner-jitter level is chosen on the valid player (P03): best hand + finger, tiers
  A+B, note-sequence decoder (the pre-declared main decoder), mean over its 3 seeds;
  every level is reported on test;
* success = hand >= 98 % AND hand + finger at least 5 points above At Your Fingertips,
  on the test players (P04, P06, P07), tiers A+B.
Video only: mocap and fingering are labels here, never inputs.

Commands (scripts/sky_hands.sh runs them; jobs_sky.txt part 10):
  videos        every clip's top video -> a ``--pairs`` file for scripts/extract_landmarks.py
                (output named by clip; 240828 turned by 180 deg for MediaPipe, see there)
  landmark-dir  where the landmark files go (``data.handskeleton_dir``, outside the repository)
  tags          which MediaPipe hand tag is the pianist's LEFT hand, per session, from the
                TRAINING and VALID players only (never test): the convention under which
                the key-ROI rule's hand agrees more with the labels; refuses unclear cases.
                + how well the landmarks line up with the notes in time (report only)
  diagnose      where landmarks and notes disagree, per camera set-up, training + valid
                players only: hands seen, tag agreement, fingertips on the pressed key,
                best time shift, for the landmarks as read and read in the wrong ways
  evaluate      every hand model + the rules on every clip -> one .npz per clip
  report        the tables, the jitter level chosen on valid, the criterion on test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import hands as H
from .config import load_config
from .labels import Note
from .metadata import SKY_ORIENTATIONS, recordings_from_cfg

TIER_CODE = {"A": 0, "B": 1, "C": 2}
LABEL_SETS = ("A+B", "A", "B", "C", "human")
RULES = ("ayf", "roi", "tip", "pitch")
RULE_NAMES = {"ayf": "At Your Fingertips rule", "roi": "key-ROI rule", "tip": "nearest fingertip",
              "pitch": "pitch split at C4 (hand only)"}
MIN_TAG_AGREEMENT = 0.80          # the winning tag convention must explain >= 80 % of the hands


# ===================================================================== labels
def clip_dir(cfg: Dict[str, Any], rec) -> Path:
    return Path(cfg["data"]["root"]) / Path(rec.video_filename).parent


def label_file(cfg: Dict[str, Any], rec, kind: str = "fingering") -> Optional[Path]:
    d = clip_dir(cfg, rec)
    for ext in (".csv.gz", ".csv"):
        if (d / f"{kind}{ext}").exists():
            return d / f"{kind}{ext}"
    return None


def read_labels(path: Path) -> Dict[str, Any]:
    """A SKY fingering table -> arrays in FILE order: onset, offset (NaN if absent), pitch,
    velocity, class (``hands.class_id``; IGNORE without hand L/R and finger 1-5), tier code
    (A 0, B 1, C 2, else -1), note_idx (or None). Columns are found by name, as sky_audit."""
    from .sky_audit import _col, fingering_columns, norm_finger, norm_hand, read_table

    header, rows = read_table(path)
    c = fingering_columns(header)
    miss = [k for k in ("onset", "pitch", "hand", "finger") if c[k] is None]
    if miss:
        raise ValueError(f"{path}: no column for {miss} (header {header})")
    off = _col(header, ["offset", "offset_sec", "offset_s", "end"], ["offset"], ["video"])
    vel = _col(header, ["velocity"], ["veloc"])
    idx = _col(header, ["note_idx"])

    def num(r, i, default=np.nan):
        try:
            return float(r[i])
        except (TypeError, ValueError, IndexError):
            return default

    return {
        "onset": np.array([num(r, c["onset"]) for r in rows], np.float64),
        "offset": np.array([num(r, off) if off is not None else np.nan for r in rows], np.float64),
        "pitch": np.array([int(num(r, c["pitch"], 0)) for r in rows], np.int64),
        "velocity": np.array([int(num(r, vel, 64)) if vel is not None else 64 for r in rows], np.int64),
        "cls": np.array([H.class_id(norm_hand(r[c["hand"]]), norm_finger(r[c["finger"]]))
                         for r in rows], np.int64),
        "tier": np.array([TIER_CODE.get(r[c["tier"]].strip().upper(), -1) if c["tier"] is not None else -1
                          for r in rows], np.int64),
        "note_idx": [r[idx].strip() for r in rows] if idx is not None else None,
    }


def _fill_offsets(a: Dict[str, Any], midi_path: Path) -> None:
    """Rows without an offset take the MIDI note's (same pitch, onset within 5 ms)."""
    if not np.isnan(a["offset"]).any():
        return
    from .labels import read_midi

    mid = read_midi(midi_path)
    by: Dict[int, List[Note]] = defaultdict(list)
    for n in mid:
        by[n.pitch].append(n)
    for i in np.flatnonzero(np.isnan(a["offset"])):
        c = [n for n in by.get(int(a["pitch"][i]), []) if abs(n.onset - a["onset"][i]) < 0.005]
        a["offset"][i] = min(c, key=lambda n: abs(n.onset - a["onset"][i])).offset if c else a["onset"][i] + 0.1


def human_labels(a: Dict[str, Any], h: Dict[str, Any], path: Path) -> np.ndarray:
    """The hand-labelled classes per automatic row (IGNORE where none). The card: the same
    notes in the same order as fingering.csv; paired by note_idx when both have it."""
    out = np.full(len(a["cls"]), H.IGNORE, np.int64)
    if a["note_idx"] is not None and h["note_idx"] is not None:
        pos = {k: i for i, k in enumerate(a["note_idx"])}
        pairs = [(pos[k], j) for j, k in enumerate(h["note_idx"]) if k in pos]
    elif len(h["cls"]) == len(a["cls"]):
        pairs = [(i, i) for i in range(len(a["cls"]))]
    else:
        raise ValueError(f"{path}: {len(h['cls'])} rows vs {len(a['cls'])} automatic, no note_idx to pair them")
    bad = sum(1 for i, j in pairs if a["pitch"][i] != h["pitch"][j])
    if bad:
        raise ValueError(f"{path}: {bad} hand-labelled rows have another pitch than their automatic row")
    for i, j in pairs:
        out[i] = h["cls"][j]
    return out


def sky_references(cfg: Dict[str, Any], rec) -> Tuple[List[Note], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """A clip's notes ON THE VIDEO'S CLOCK (``rec.label_shift``, as the note labels) with their
    automatic class and tier, and the hand-labelled class (None for clips without one).
    Notes that would start before the video are left out, as ``labels.shift_notes`` does."""
    fp = label_file(cfg, rec)
    if fp is None:
        raise FileNotFoundError(f"no fingering file in {clip_dir(cfg, rec)}")
    a = read_labels(fp)
    _fill_offsets(a, Path(cfg["data"]["root"]) / rec.label_filename)
    human = None
    hp = label_file(cfg, rec, "fingering_human")
    if hp is not None:
        human = human_labels(a, read_labels(hp), hp)
    sh = float(getattr(rec, "label_shift", 0.0) or 0.0)
    keep = a["onset"] + sh >= 0.0
    notes = [Note(float(o + sh), float(max(f, o) + sh), int(p), int(v))
             for o, f, p, v, k in zip(a["onset"], a["offset"], a["pitch"], a["velocity"], keep) if k]
    return (notes, a["cls"][keep], a["tier"][keep], None if human is None else human[keep])


# ===================================================================== landmarks
def session_of(rec) -> str:
    return str(rec.session)[:6]


def load_track(cfg: Dict[str, Any], rec, swap: bool, raw: Optional[np.ndarray] = None) -> H.SkeletonTrack:
    """The clip's landmarks at the label frame rate in strip coordinates; ``swap``: the tag
    "Right" is the pianist's LEFT hand (PianoVAM's case). fps / frame size from the clip's
    landmark meta file when ``hands.native_fps`` / ``native_size`` are 'auto'."""
    c = dict(cfg)
    c["hands"] = dict(cfg.get("hands") or {}, swap_tags=bool(swap))
    meta = H._skeleton_meta(c, rec)
    if raw is None:
        raw = H.read_skeleton_json(H.skeleton_json_path(cfg, rec.record_time), swap_tags=False)
    r = raw[:, ::-1] if swap else raw
    return H.project_skeleton(r, rec.corners, meta["native_size"], meta["native_fps"], meta["fps"])


def hand_agreement(notes: Sequence[Note], cls: np.ndarray, mask: np.ndarray, track: H.SkeletonTrack,
                   fps: float, label_frames: int) -> int:
    """How many masked notes the key-ROI rule gives the labels' hand."""
    s = H.fingertip_scores(notes, track, fps, label_frames, roi=True)
    c, _ = H.decide(notes, s)
    ok = (c >= 0) & (cls >= 0) & (c // 5 == cls // 5)
    return int((ok & mask).sum())


def choose_tags(counts: Dict[str, Dict[str, int]], needed: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Per session: {'stored': agree, 'swapped': agree, 'n': notes} -> the decision.
    A session is unclear when it has no notes or the better convention explains < 80 % of
    the hands (then the landmarks, corners or labels are wrong, and no tag choice fixes
    it). An unclear session in ``needed`` (it has valid or test players; default: every
    session) stops everything; any other is left out of the hand evaluation, with the
    reason (``left_out``). SKY 220819: MediaPipe finds the hands on 13-37 % of the frames
    only (SKY.md part 10), and that session has training players only."""
    out: Dict[str, Any] = {"swap": {}, "agreement": {}, "left_out": {}}
    needed = set(counts) if needed is None else set(needed)
    lines, bad = [], False        # every session is checked and named before stopping
    for s, c in sorted(counts.items()):
        if c["n"] == 0:
            ok, why = False, "no labelled notes with landmarks on the non-test players"
            lines.append(f"session {s}: {why}")
        else:
            a0, a1 = c["stored"] / c["n"], c["swapped"] / c["n"]
            ok = max(a0, a1) >= MIN_TAG_AGREEMENT
            why = (f"the key-ROI rule gives the labels' hand for only {100 * a0:.1f} % (tags as stored) / "
                   f"{100 * a1:.1f} % (swapped) of {c['n']} notes")
            lines.append(f"session {s}: the key-ROI rule gives the labels' hand for {100 * a0:.1f} % (tags as stored) "
                         f"/ {100 * a1:.1f} % (swapped) of {c['n']} notes: {'clear' if ok else 'only, NOT clear'}")
            out["agreement"][s] = {"stored": round(a0, 4), "swapped": round(a1, 4), "notes": c["n"]}
        if ok:
            out["swap"][s] = bool(a1 > a0)
        elif s in needed:
            bad = True
        else:                     # no valid or test player in it: left out of the hand evaluation
            out["left_out"][s] = why
            lines[-1] += " -> LEFT OUT (no valid or test player in this session)"
    if bad:
        raise SystemExit("\n".join(lines) + "\nstopped: a session with valid or test players is not clear "
                         "(bash scripts/sky_hands.sh diagnose: where the landmarks and the notes disagree)")
    return out


def cmd_tags(cfg: Dict[str, Any], out_json: Path, splits: Sequence[str]) -> None:
    if "test" in splits:
        raise SystemExit("the tag convention is never chosen on test")
    fps = float(cfg["labels"]["fps"])
    lf = int((cfg.get("hands") or {}).get("label_frames", 8))
    recs = [r for r in recordings_from_cfg(cfg) if r.split in splits]
    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"stored": 0, "swapped": 0, "n": 0})
    best_shift: Dict[str, List[int]] = defaultdict(list)
    found: Dict[str, List[float]] = defaultdict(list)       # MediaPipe: both hands found (share of frames)
    shifts = list(range(-6, 7))
    missing = []
    t0 = time.time()
    for i, r in enumerate(recs):
        jp = H.skeleton_json_path(cfg, r.record_time)
        if not jp.exists():
            missing.append(r.record_time)
            continue
        notes, cls, tier, _ = sky_references(cfg, r)
        mask = (cls >= 0) & (tier >= 0) & (tier <= 1)
        raw = H.read_skeleton_json(jp, swap_tags=False)
        s = session_of(r)
        tracks = {swap: load_track(cfg, r, swap, raw) for swap in (False, True)}
        for name, swap in (("stored", False), ("swapped", True)):
            counts[s][name] += hand_agreement(notes, cls, mask, tracks[swap], fps, lf)
        counts[s]["n"] += int(mask.sum())
        found[s].append(float(H.landmark_meta(cfg, r.record_time).get("both_present", np.nan)))
        d, _ = H.alignment_curve(tracks[False], notes, fps, shifts)    # either hand: tags do not matter
        if np.isfinite(d).any():
            best_shift[s].append(shifts[int(np.nanargmin(d))])
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(recs)} clips ({time.time() - t0:.0f} s)", flush=True)
    if missing:
        raise SystemExit(f"{len(missing)} clips have no landmarks yet (e.g. {missing[0]}): run the landmarks first")
    print("MediaPipe found both hands on (share of frames, mean over the clips; no labels needed):")
    for s, v in sorted(found.items()):
        print(f"  session {s}: {100 * np.nanmean(v):5.1f} % ({len(v)} clips)")
    needed = sorted({session_of(r) for r in recordings_from_cfg(cfg) if r.split in ("valid", "test")})
    dec = choose_tags(dict(counts), needed)
    for s in dec["left_out"]:
        dec["left_out"][s] += f"; MediaPipe found both hands on {100 * np.nanmean(found[s]):.1f} % of the frames"
    dec["splits"] = list(splits)
    dec["sync_best_shift_frames"] = {s: {"median": float(np.median(v)), "clips": len(v),
                                         "within_1": round(float(np.mean(np.abs(v) <= 1)), 3)}
                                     for s, v in sorted(best_shift.items())}
    print(f"hand tag convention, chosen on the {'+'.join(splits)} players only "
          f"(key-ROI rule's hand vs the labels' hand, tiers A+B):")
    for s, a in dec["agreement"].items():
        verdict = "LEFT OUT" if s in dec["left_out"] else "SWAP" if dec["swap"][s] else "as stored"
        print(f"  session {s}: tags as stored {100 * a['stored']:5.1f} %, swapped {100 * a['swapped']:5.1f} % "
              f"of {a['notes']} notes -> {verdict}")
    for s, why in dec["left_out"].items():
        print(f"  LEFT OUT of the hand evaluation: session {s} (no valid or test player): {why}")
    print("landmarks vs notes in time (report only; label frames of 1/fps, + = landmarks later): "
          "best shift per clip, median")
    for s, v in dec["sync_best_shift_frames"].items():
        print(f"  session {s}: median {v['median']:+.1f} frames over {v['clips']} clips, "
              f"{100 * v['within_1']:.0f} % within +-1 frame")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(dec, indent=1), encoding="utf-8")
    print(f"-> {out_json}")


# ===================================================================== diagnose
DIAG_SHIFTS = list(range(-90, 91, 3))      # label frames (30 fps): -3 ... +3 s
DIAG_MAX_NOTES = 600                       # per clip, for the time-shift search
# ways the landmarks could be read wrongly: name -> (x -> 1-x, y -> 1-y, fps factor)
DIAG_VARIANTS = {"as read": (False, False, 1.0), "mirror x": (True, False, 1.0),
                 "mirror y": (False, True, 1.0), "turn 180": (True, True, 1.0),
                 "fps x2": (False, False, 2.0), "fps /2": (False, False, 0.5)}


def near_curve(track: H.SkeletonTrack, notes: Sequence[Note], fps: float, shifts: Sequence[int],
               max_notes: int = DIAG_MAX_NOTES, tol: float = 0.25) -> np.ndarray:
    """Per shift s: the share of ALL notes with a fingertip within ``tol`` white keys of the
    pressed key at landmark frame onset + 1 + s (a missing hand counts as not near, so
    every shift has the same notes; ``hands.alignment_curve`` keeps only notes seen at
    every shift, too few over +-3 s). NaN without notes."""
    notes = [n for n in notes if H.PITCH_MIN <= n.pitch <= H.PITCH_MAX]
    if len(notes) > max_notes:
        notes = [notes[i] for i in np.linspace(0, len(notes) - 1, max_notes).astype(int)]
    if not notes or not len(track):
        return np.full(len(shifts), np.nan)
    cx, hw, ln = H.key_layout()
    k = np.array([n.pitch - H.PITCH_MIN for n in notes])
    f = np.array([int(round(n.onset * fps)) + 1 for n in notes])[:, None] + np.asarray(shifts)[None]
    ok = (f >= 0) & (f < len(track))
    fc = np.clip(f, 0, len(track) - 1)
    tips = track.pts[fc][:, :, :, H.FINGERTIPS, :2]                     # (N,S,2,5,2)
    pres = track.present[fc] & ok[..., None]                             # (N,S,2)
    kk = (slice(None), None, None, None)
    dx = np.maximum(np.abs(tips[..., 0] - cx[k][kk]) - hw[k][kk], 0) * H.N_WHITE
    dy = (np.maximum(tips[..., 1] - ln[k][kk], 0) + np.maximum(-tips[..., 1], 0)) * H.KEY_ASPECT
    d = np.where(pres[..., None], np.hypot(dx, dy), np.inf).min(axis=(2, 3))   # (N,S)
    return (d < tol).mean(0)


def _diag_clip(cfg: Dict[str, Any], rec, fps: float, lf: int) -> Dict[str, Any]:
    """One clip's numbers for every way of reading its landmarks (see cmd_diagnose)."""
    notes, cls, tier, _ = sky_references(cfg, rec)
    mask = (cls >= 0) & (tier >= 0) & (tier <= 1)
    raw = H.read_skeleton_json(H.skeleton_json_path(cfg, rec.record_time), swap_tags=False)
    lm = H.landmark_meta(cfg, rec.record_time)
    meta = H._skeleton_meta(dict(cfg, hands=dict(cfg.get("hands") or {}, swap_tags=False)), rec)
    nf = meta["native_fps"]
    dur = len(raw) / nf if nf else 0.0
    out: Dict[str, Any] = {"notes": int(mask.sum()), "native_fps": nf, "size": lm.get("size"),
                           "turned": bool(lm.get("rotate180", False)),
                           "present": lm.get("present") or {}, "both": lm.get("both_present"),
                           "after_end": int(sum(1 for n, m in zip(notes, mask) if m and n.onset >= dur)),
                           "variants": {}}
    for name, (mx, my, fk) in DIAG_VARIANTS.items():
        r = raw.copy()
        if mx:
            r[..., 0] = 1.0 - r[..., 0]
        if my:
            r[..., 1] = 1.0 - r[..., 1]
        tr = H.project_skeleton(r, rec.corners, meta["native_size"], nf * fk, fps)
        s = H.fingertip_scores(notes, tr, fps, lf, roi=True)
        c, _ = H.decide(notes, s)
        seen = (c >= 0) & mask
        same = seen & (c // 5 == cls // 5)
        near = near_curve(tr, notes, fps, DIAG_SHIFTS)
        ok = np.isfinite(near).all()
        best = max(range(len(DIAG_SHIFTS)), key=lambda i: (near[i], -abs(DIAG_SHIFTS[i]))) if ok else None
        out["variants"][name] = {                          # ties: the shift nearest 0
            "seen": int(seen.sum()), "same": int(same.sum()), "other": int((seen & ~same).sum()),
            "near0": float(near[DIAG_SHIFTS.index(0)]) if ok else np.nan,
            "best_shift": int(DIAG_SHIFTS[best]) if ok else None,
            "near_best": float(near[best]) if ok else np.nan}
    return out


def cmd_diagnose(cfg: Dict[str, Any], splits: Sequence[str]) -> None:
    """Where do the landmarks and the notes disagree? Per camera set-up (session x player),
    TRAINING + VALID players only, nothing chosen: how often a hand is seen on a note's
    frames, how often the key-ROI rule's hand is the labels' hand (either tag convention:
    'same' / 'other' tag), the share of notes with a fingertip within 1/4 key one frame
    after the onset, and the time shift (-3..+3 s) where that share is highest -- for the
    landmarks as read and for the ways they could be read wrongly (mirrored, turned, the
    video's frame rate off by 2). The way that is right has many notes near a fingertip
    at a shift near 0, and one tag convention far ahead of the other."""
    if "test" in splits:
        raise SystemExit("the diagnosis uses the training and valid players only")
    fps = float(cfg["labels"]["fps"])
    lf = int((cfg.get("hands") or {}).get("label_frames", 8))
    recs = [r for r in recordings_from_cfg(cfg) if r.split in splits]
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    missing = 0
    for r in recs:
        if not H.skeleton_json_path(cfg, r.record_time).exists():
            missing += 1
            continue
        groups[str(r.session)].append(_diag_clip(cfg, r, fps, lf))
    print(f"landmark diagnosis on the {'+'.join(splits)} players ({sum(map(len, groups.values()))} clips"
          f"{f', {missing} without landmarks' if missing else ''}); nothing here chooses anything")
    print("  seen = notes (tiers A+B) with a hand on their frames; same / other = the key-ROI rule's hand is the "
          "labels' hand with the tags as stored / swapped;\n  near@0 = notes with a fingertip within 1/4 key one "
          "frame after the onset; best = the shift (label frames of 1/30 s, + = landmarks later) where near is "
          "highest (median over clips)")
    for g, cl in sorted(groups.items()):
        n = sum(c["notes"] for c in cl)
        pres = {t: np.mean([c["present"].get(t, np.nan) for c in cl]) for t in ("Left", "Right")}
        both = np.mean([c["both"] if c["both"] is not None else np.nan for c in cl])
        fpss = sorted({round(c["native_fps"], 2) for c in cl})
        sizes = sorted({tuple(c["size"]) for c in cl if c["size"]})
        turned = "/".join(sorted({"yes" if c["turned"] else "no" for c in cl}))
        print(f"\n{g}: {len(cl)} clips, {n} notes; video fps {fpss}, size {sizes}, turned by 180 deg for "
              f"MediaPipe: {turned}; MediaPipe found the hand "
              f"tagged Left on {100 * pres['Left']:.0f} %, Right {100 * pres['Right']:.0f} %, both "
              f"{100 * both:.0f} % of frames; notes after the landmarks' end {sum(c['after_end'] for c in cl)}")
        print(f"  {'reading':10s} {'seen':>6s} {'same':>6s} {'other':>6s} {'near@0':>7s} {'best':>5s} {'near@best':>9s}")
        for v in DIAG_VARIANTS:
            vs = [c["variants"][v] for c in cl]
            seen, same, other = (sum(x[k] for x in vs) for k in ("seen", "same", "other"))
            w = np.array([c["notes"] for c in cl], np.float64)
            n0 = np.array([x["near0"] for x in vs]); nb = np.array([x["near_best"] for x in vs])
            okw = np.isfinite(n0) & (w > 0)
            shifts = [x["best_shift"] for x in vs if x["best_shift"] is not None]
            avg = (lambda a: float(np.average(a[okw], weights=w[okw])) if okw.any() else np.nan)
            print(f"  {v:10s} {100 * seen / max(n, 1):5.1f}% {100 * same / max(n, 1):5.1f}% "
                  f"{100 * other / max(n, 1):5.1f}% {100 * avg(n0):6.1f}% "
                  f"{(f'{np.median(shifts):+.0f}' if shifts else '-'):>5s} {100 * avg(nb):8.1f}%")


# ===================================================================== evaluate
def eval_cfg(cfg: Dict[str, Any], mcfg: Dict[str, Any]) -> Dict[str, Any]:
    """SKY's data with the hand model's own labels / model / hand_notes settings; the
    data-specific landmark settings (native fps, frame size) stay SKY's."""
    ev = dict(cfg)
    for k in ("labels", "model", "hand_notes"):
        ev[k] = mcfg[k]
    sky_h = cfg.get("hands") or {}
    ev["hands"] = dict(mcfg.get("hands") or {}, native_fps=sky_h.get("native_fps", "auto"),
                       native_size=sky_h.get("native_size", [1920, 1080]))
    return ev


def model_level(name: str) -> Tuple[float, int]:
    """'j0.005_s2' -> (0.005, 2)."""
    lv, _, seed = name.partition("_s")
    if not lv.startswith("j") or not seed.isdigit():
        raise ValueError(f"model name {name!r}: want j<jitter>_s<seed>, e.g. j0.005_s2")
    return float(lv[1:]), int(seed)


def cmd_evaluate(cfg: Dict[str, Any], tags_path: Path, models: Sequence[str], out_dir: Path,
                 splits: Sequence[str]) -> None:
    import torch

    from . import hand_notes as HN

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tags = json.loads(tags_path.read_text(encoding="utf-8"))
    loaded = []
    for m in models:
        name, _, path = m.partition("=")
        lv, _ = model_level(name)
        model, mcfg, _ = HN.load_note_model(path, device)
        cj = float((mcfg.get("hand_notes") or {}).get("corner_jitter", 0.0))
        if abs(cj - lv) > 1e-9:
            raise SystemExit(f"{path} was trained with corner_jitter {cj}, not {lv} as its name {name} says")
        loaded.append((name, model, mcfg))
    if not loaded:
        raise SystemExit("no --model given")
    key = lambda c: (c["labels"]["fps"], (c.get("hands") or {}).get("label_frames"),
                     (c.get("hand_notes") or {}).get("features"))
    if len({json.dumps(key(c)) for _, _, c in loaded}) != 1:
        raise SystemExit("the hand models differ in label fps / label_frames / features")
    ev = eval_cfg(cfg, loaded[0][2])
    recs = [r for r in recordings_from_cfg(cfg) if r.split in splits]
    out_dir.mkdir(parents=True, exist_ok=True)
    want = {f"p_seq__{n}" for n, _, _ in loaded}
    missing: Dict[str, List[str]] = defaultdict(list)
    left = tags.get("left_out") or {}
    skipped: Dict[str, int] = defaultdict(int)
    print(f"{len(recs)} clips ({', '.join(splits)}), {len(loaded)} hand models, device {device} -> {out_dir}",
          flush=True)
    t0 = time.time()
    for i, r in enumerate(recs):
        if session_of(r) in left:                  # the tag step left it out (training players only)
            if r.split in ("valid", "test"):
                raise SystemExit(f"{r.record_time} ({r.split}) is in session {session_of(r)}, left out in {tags_path}")
            skipped[session_of(r)] += 1
            continue
        dst = out_dir / f"{r.record_time}.npz"
        if dst.exists():
            with np.load(dst) as z:
                if want <= set(z.files):
                    continue
        if not H.skeleton_json_path(cfg, r.record_time).exists():
            missing[r.split].append(r.record_time)
            continue
        s = session_of(r)
        if s not in tags["swap"]:
            raise SystemExit(f"no tag decision for session {s} in {tags_path}")
        notes, cls, tier, human = sky_references(cfg, r)
        track = load_track(ev, r, bool(tags["swap"][s]))
        ns = HN.make_noteset(notes, ev, track.model_input(np.arange(len(track))), r.corners, cls,
                             human, {"record_time": r.record_time}, track)
        arr: Dict[str, Any] = {"rows": ns.rows, "onset": np.array([n.onset for n in ns.notes]),
                               "offset": np.array([n.offset for n in ns.notes]),
                               "pitch": np.array([n.pitch for n in ns.notes], np.int64),
                               "auto": ns.auto, "gt": ns.gt, "tier": tier[ns.rows]}
        arr.update(HN.rule_scores(ns, ev))
        for name, model, _ in loaded:
            pf, ps = HN.predict_noteset(model, ns, device)
            arr[f"p_seq__{name}"] = ps
            if pf is not None:
                arr[f"p_frame__{name}"] = pf
        arr["meta"] = np.array(json.dumps({"record_time": r.record_time, "split": r.split,
                                           "player": r.performer, "session": s, "swap_tags": tags["swap"][s]}))
        tmp = dst.with_name(dst.stem + ".partial.npz")
        np.savez_compressed(tmp, **arr)
        tmp.replace(dst)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(recs)} clips ({time.time() - t0:.0f} s)", flush=True)
    for sp, v in missing.items():
        print(f"  {sp}: {len(v)} clips without landmarks (e.g. {v[0]})", flush=True)
    for s, k in sorted(skipped.items()):
        print(f"  left out: session {s}, {k} clips ({left[s]})", flush=True)
    (out_dir / "left_out.json").write_text(json.dumps({s: {"clips": k, "why": left[s]} for s, k in skipped.items()},
                                                      indent=1), encoding="utf-8")
    if missing.get("valid") or missing.get("test"):
        raise SystemExit("valid / test clips without landmarks: stopped (run the landmarks first)")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


# ===================================================================== report
def label_mask(z: Dict[str, np.ndarray], which: str) -> Tuple[np.ndarray, np.ndarray]:
    """(mask, labels) of a label set: tiers of the automatic labels, or the human ones."""
    if which == "human":
        return z["gt"] >= 0, z["gt"]
    t = z["tier"]
    m = {"A+B": (t == 0) | (t == 1), "A": t == 0, "B": t == 1, "C": t == 2}[which]
    return m & (z["auto"] >= 0), z["auto"]


def decisions(z: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Class per note for every method of one clip's npz."""
    notes = [Note(float(a), float(b), int(p), 64) for a, b, p in zip(z["onset"], z["offset"], z["pitch"])]
    out = {}
    for k in z:
        if k.startswith(("p_seq__", "p_frame__")):
            out[k] = H.decide(notes, np.log(np.clip(z[k].astype(np.float64), 1e-12, 1)))[0]
    for r in RULES:
        if f"s_{r}" in z:
            out[r] = H.decide(notes, z[f"s_{r}"], joint=(r == "ayf"))[0]
    return out


class Tally:
    """Correct hand / hand+finger counts per (method, label set, clip)."""

    def __init__(self):
        self.c: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
        self.clips: List[Dict[str, Any]] = []

    def add(self, meta: Dict[str, Any], z: Dict[str, np.ndarray]) -> None:
        dec = decisions(z)
        self.clips.append(meta)
        for ls in LABEL_SETS:
            m, y = label_mask(z, ls)
            for k, c in dec.items():
                e = self.c.setdefault((k, ls), {"n": [], "hand": [], "hf": []})
                ok_h = (c >= 0) & (c // 5 == y // 5)
                e["n"].append(int(m.sum()))
                e["hand"].append(int((ok_h & m).sum()))
                e["hf"].append(int(((c == y) & m).sum()))

    def arrays(self, k: str, ls: str, sel: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        e = self.c[(k, ls)]
        return (np.asarray(e["n"])[sel], np.asarray(e["hand"])[sel], np.asarray(e["hf"])[sel])

    def acc(self, k: str, ls: str, sel: np.ndarray) -> Tuple[int, float, float]:
        n, h, f = self.arrays(k, ls, sel)
        N = int(n.sum())
        return N, (100.0 * h.sum() / N if N else float("nan")), (100.0 * f.sum() / N if N else float("nan"))


def bootstrap_diff(n: np.ndarray, a: np.ndarray, b: np.ndarray, reps: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """95 % interval of (sum a - sum b) / sum n with clips resampled (block bootstrap)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(reps, len(n)))
    d = 100.0 * (a[idx].sum(1) - b[idx].sum(1)) / np.maximum(1, n[idx].sum(1))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def report(tally: Tally, cfg: Dict[str, Any], left_out: Optional[Dict[str, Any]] = None) -> List[str]:
    sp = cfg["data"]["sky_splits"]
    pl = np.array([c["player"] for c in tally.clips])
    split = np.array([c["split"] for c in tally.clips])
    test_p = [f"P{int(i):02d}" for i in sp["test"]]
    valid_p = [f"P{int(i):02d}" for i in sp["valid"]]
    models = sorted({k.split("__", 1)[1] for k, _ in tally.c if k.startswith("p_seq__")},
                    key=lambda n: model_level(n))
    levels = sorted({model_level(n)[0] for n in models})
    by_level = {lv: [n for n in models if model_level(n)[0] == lv] for lv in levels}
    sel_test, sel_valid = split == "test", split == "valid"
    L: List[str] = []
    L.append(f"KeyWise-H zero-shot on SKY-Piano: {len(tally.clips)} clips; hand models {', '.join(models)}")
    L.append(f"test players {', '.join(test_p)} | valid {', '.join(valid_p)} | the others are extra (all are unseen: "
             f"the models never saw SKY)")
    L.append(f"sessions scored: {', '.join(sorted({str(c.get('session', '?')) for c in tally.clips}))}")
    for s, v in sorted((left_out or {}).items()):
        L.append(f"LEFT OUT: session {s}, {v['clips']} clips of training players ({v['why']})")
    for ls in LABEL_SETS:
        L.append(f"  notes with {ls:5s} labels: test {tally.acc(RULES[0], ls, sel_test)[0]:6d}, "
                 f"valid {tally.acc(RULES[0], ls, sel_valid)[0]:6d}, all {tally.acc(RULES[0], ls, np.ones(len(pl), bool))[0]:6d}")

    # 1. the jitter level, chosen on valid
    L.append("\n=== 1. corner-jitter level, chosen on the VALID player (tiers A+B, hand + finger, note-sequence "
             "decoder, mean over seeds) ===")
    score = {}
    for lv in levels:
        per = [tally.acc(f"p_seq__{n}", "A+B", sel_valid)[2] for n in by_level[lv]]
        score[lv] = float(np.mean(per))
        L.append(f"  jitter {lv:<7g} {score[lv]:6.2f}   (seeds: {' / '.join(f'{v:.2f}' for v in per)})")
    chosen = max(levels, key=lambda lv: (score[lv], -lv))        # ties: the smaller jitter
    L.append(f"  -> chosen: jitter {chosen:g}")

    # 2. test, A+B: every level and decoder, the rules, the criterion
    def block(ls: str, sel: np.ndarray, title: str) -> None:
        L.append(f"\n=== {title} ===")
        L.append(f"  {'method':42s} {'notes':>6s} {'hand %':>7s} {'hand+finger %':>14s}")
        for lv in levels:
            for dec in ("seq", "frame"):
                keys = [f"p_{dec}__{n}" for n in by_level[lv] if (f"p_{dec}__{n}", ls) in tally.c]
                if not keys:
                    continue
                vals = [tally.acc(k, ls, sel) for k in keys]
                h = [v[1] for v in vals]
                f = [v[2] for v in vals]
                mark = " <- chosen level" if (lv == chosen and dec == "seq") else ""
                L.append(f"  {f'KeyWise-H jitter {lv:g}, {dec} (mean of {len(keys)})':42s} {vals[0][0]:6d} "
                         f"{np.mean(h):7.2f} {np.mean(f):14.2f}   seeds {' / '.join(f'{x:.1f}' for x in f)}{mark}")
        for r in RULES:
            if (r, ls) not in tally.c:
                continue
            n, h, f = tally.acc(r, ls, sel)
            L.append(f"  {RULE_NAMES[r]:42s} {n:6d} {h:7.2f} " + (f"{f:14.2f}" if r != "pitch" else f"{'-':>14s}"))

    block("A+B", sel_test, "2. TEST players, tiers A+B (the pre-registered test)")
    keys = [f"p_seq__{n}" for n in by_level[chosen]]
    hs = [tally.acc(k, "A+B", sel_test)[1] for k in keys]
    fs = [tally.acc(k, "A+B", sel_test)[2] for k in keys]
    ayf_h, ayf_f = tally.acc("ayf", "A+B", sel_test)[1:]
    n, _, ayf_c = tally.arrays("ayf", "A+B", sel_test)
    mod_c = np.mean([tally.arrays(k, "A+B", sel_test)[2] for k in keys], axis=0)
    lo, hi = bootstrap_diff(n, mod_c, ayf_c)
    ok_h, ok_f = np.mean(hs) >= 98.0, np.mean(fs) >= ayf_f + 5.0
    L.append(f"\n  criterion (fixed 2026-12-10), chosen level {chosen:g}, note-sequence decoder, mean of {len(keys)} seeds:")
    L.append(f"    hand {np.mean(hs):.2f} % >= 98 ?  {'yes' if ok_h else 'NO'}   (seeds {' / '.join(f'{x:.2f}' for x in hs)})")
    L.append(f"    hand + finger {np.mean(fs):.2f} % vs At Your Fingertips {ayf_f:.2f} %: {np.mean(fs) - ayf_f:+.2f} points "
             f"[95 % CI {lo:+.2f}, {hi:+.2f}, clips resampled] >= +5 ?  {'yes' if ok_f else 'NO'}")
    seeds_ok = sum(1 for h, f in zip(hs, fs) if h >= 98.0 and f >= ayf_f + 5.0)
    L.append(f"    -> {'PASSED' if ok_h and ok_f else 'NOT PASSED'} ({seeds_ok} of {len(keys)} seeds pass alone)")
    for ls, t in (("human", "3. TEST, the 2,269 hand-labelled notes (report only; decide nothing)"),
                  ("A", "4. TEST, tier A only"), ("B", "5. TEST, tier B only"),
                  ("C", "6. TEST, tier C (BiLSTM fill; reported separately)")):
        block(ls, sel_test, t)
    if (f"p_seq__{by_level[chosen][0]}", "human") in tally.c:
        hs2 = [tally.acc(k, "human", sel_test)[2] for k in keys]
        L.append(f"  (human labels, chosen level: hand + finger {np.mean(hs2):.2f} vs At Your Fingertips "
                 f"{tally.acc('ayf', 'human', sel_test)[2]:.2f})")

    # 7. per player
    L.append(f"\n=== 7. per player, tiers A+B: chosen level (note sequence, mean of seeds) | At Your Fingertips | "
             f"key-ROI rule -- hand / hand + finger % ===")
    for p in sorted(set(pl)):
        sel = pl == p
        role = "test" if p in test_p else "valid" if p in valid_p else "train (unseen too)"
        vals = [tally.acc(k, "A+B", sel) for k in keys]
        n = vals[0][0]
        a, r = tally.acc("ayf", "A+B", sel), tally.acc("roi", "A+B", sel)
        L.append(f"  {p} {role:18s} {n:6d} notes | {np.mean([v[1] for v in vals]):5.1f} / {np.mean([v[2] for v in vals]):5.1f}"
                 f" | {a[1]:5.1f} / {a[2]:5.1f} | {r[1]:5.1f} / {r[2]:5.1f}")
    L.append(f"\nSKH chosen_level={chosen:g} test_hand={np.mean(hs):.2f} test_hf={np.mean(fs):.2f} "
             f"ayf_hf={ayf_f:.2f} ci_lo={lo:.2f} ci_hi={hi:.2f} passed={int(ok_h and ok_f)}")
    return L


def cmd_report(cfg: Dict[str, Any], in_dir: Path) -> None:
    files = sorted(p for p in in_dir.glob("*.npz") if not p.name.endswith(".partial.npz"))
    if not files:
        raise SystemExit(f"no .npz in {in_dir}")
    t = Tally()
    for p in files:
        with np.load(p) as zz:
            z = {k: zz[k] for k in zz.files}
        meta = json.loads(str(z.pop("meta")))
        t.add(meta, z)
    lo = in_dir / "left_out.json"
    print("\n".join(report(t, cfg, json.loads(lo.read_text(encoding="utf-8")) if lo.exists() else {})))


# ===================================================================== videos
def cmd_videos(cfg: Dict[str, Any], out: Path) -> None:
    root = Path(cfg["data"]["root"])
    recs = recordings_from_cfg(cfg)
    lines, n_rot = [], 0
    for r in recs:
        rot = SKY_ORIENTATIONS.get(session_of(r), "normal") == "rot180"
        n_rot += rot
        lines.append(f"{root / r.video_filename}\t{r.record_time}\t{180 if rot else 0}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} clips ({n_rot} turned by 180 deg for MediaPipe) -> {out}; "
          f"landmarks go to {H.skeleton_json_path(cfg, 'x').parent}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("videos", "landmark-dir", "tags", "diagnose", "evaluate", "report"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("overrides", nargs="*")
        if name == "videos":
            p.add_argument("--out", required=True)
        if name == "tags":
            p.add_argument("--out", required=True, help="the decision (JSON)")
            p.add_argument("--splits", default="train,valid")
        if name == "diagnose":
            p.add_argument("--splits", default="train,valid")
        if name == "evaluate":
            p.add_argument("--tags", required=True)
            p.add_argument("--model", action="append", default=[], help="j<jitter>_s<seed>=<model.pt>")
            p.add_argument("--out", required=True)
            p.add_argument("--splits", default="train,valid,test")
        if name == "report":
            p.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    if a.cmd == "videos":
        cmd_videos(cfg, Path(a.out))
    elif a.cmd == "landmark-dir":
        print(H.skeleton_json_path(cfg, "x").parent)
    elif a.cmd == "tags":
        cmd_tags(cfg, Path(a.out), [s.strip() for s in a.splits.split(",") if s.strip()])
    elif a.cmd == "diagnose":
        cmd_diagnose(cfg, [s.strip() for s in a.splits.split(",") if s.strip()])
    elif a.cmd == "evaluate":
        cmd_evaluate(cfg, Path(a.tags), a.model, Path(a.out), [s.strip() for s in a.splits.split(",") if s.strip()])
    else:
        cmd_report(cfg, Path(a.dir))


if __name__ == "__main__":
    main(sys.argv[1:])
