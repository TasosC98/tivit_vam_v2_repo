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
  robust        part 11: the same on DAMAGED landmarks of the test clips (PianoVAM's nine damages)
  robust-report part 11: model vs rules per damage, the criterion fixed before running
  errors        part 12: where the model and the rules go wrong (diagnosis, decides nothing)
  lopo          part 13: KeyWise-H TRAINED on SKY, one fold per player (new weights)
  lopo-report   part 13: pooled over the folds, against the rules and the zero-shot model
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


def load_models(models: Sequence[str], device: str):
    """``j<jitter>_s<seed>=<model.pt>`` -> [(name, model, its cfg)]; the name must tell the
    model's corner jitter, and all models must read the notes the same way."""
    from . import hand_notes as HN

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
    return loaded


def clip_set(ev: Dict[str, Any], rec, swap: bool):
    """A clip's reference notes as a hand_notes NoteSet (model input + the landmarks the rules
    read) and the per-note arrays every output file carries."""
    from . import hand_notes as HN

    notes, cls, tier, human = sky_references(ev, rec)
    track = load_track(ev, rec, swap)
    ns = HN.make_noteset(notes, ev, track.model_input(np.arange(len(track))), rec.corners, cls,
                         human, {"record_time": rec.record_time}, track)
    base = {"rows": ns.rows, "onset": np.array([n.onset for n in ns.notes]),
            "offset": np.array([n.offset for n in ns.notes]),
            "pitch": np.array([n.pitch for n in ns.notes], np.int64),
            "auto": ns.auto, "gt": ns.gt, "tier": tier[ns.rows]}
    return ns, base


def predict_all(loaded, ns, device: str) -> Dict[str, np.ndarray]:
    from . import hand_notes as HN

    out: Dict[str, np.ndarray] = {}
    for name, model, _ in loaded:
        pf, ps = HN.predict_noteset(model, ns, device)
        out[f"p_seq__{name}"] = ps
        if pf is not None:
            out[f"p_frame__{name}"] = pf
    return out


def has_keys(path: Path, want: set) -> bool:
    if not path.exists():
        return False
    with np.load(path) as z:
        return want <= set(z.files)


def save_npz(dst: Path, arr: Dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".partial.npz")
    np.savez_compressed(tmp, **arr)
    tmp.replace(dst)


def cmd_evaluate(cfg: Dict[str, Any], tags_path: Path, models: Sequence[str], out_dir: Path,
                 splits: Sequence[str]) -> None:
    import torch

    from . import hand_notes as HN

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tags = json.loads(tags_path.read_text(encoding="utf-8"))
    loaded = load_models(models, device)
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
        if has_keys(dst, want):
            continue
        if not H.skeleton_json_path(cfg, r.record_time).exists():
            missing[r.split].append(r.record_time)
            continue
        s = session_of(r)
        if s not in tags["swap"]:
            raise SystemExit(f"no tag decision for session {s} in {tags_path}")
        ns, arr = clip_set(ev, r, bool(tags["swap"][s]))
        arr.update(HN.rule_scores(ns, ev))
        arr.update(predict_all(loaded, ns, device))
        arr["meta"] = np.array(json.dumps({"record_time": r.record_time, "split": r.split,
                                           "player": r.performer, "session": s, "swap_tags": tags["swap"][s]}))
        save_npz(dst, arr)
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


# ===================================================================== robustness (part 11)
# The nine test-time damages of PianoVAM's robustness tests (scripts/hands_reports.sh), the same
# code (hand_notes.perturb_track) and the same draw per clip and damage.
ROBUST_TESTS = "corner:0.005,corner:0.01,corner:0.02,noise:0.1,noise:0.25,swap:0.05,swap:0.2,drop:0.2,drop:0.5"
# Fixed 2026-12-23 before running (SKY.md part 11): PianoVAM's four headline damages and the
# jitter level that carries the claim for each (landmark damages: the level chosen on P03,
# no jitter; wrong corners: 1/4 key, PianoVAM round 2's setting for corners from a detector).
ROBUST_PRIMARY = (("noise", 0.25, 0.0), ("swap", 0.2, 0.0), ("drop", 0.5, 0.0), ("corner", 0.01, 0.005))
ROBUST_MIN_GAIN = 5.0             # points of hand + finger over At Your Fingertips, and the CI above 0


def parse_tests(spec: str) -> List[Tuple[str, float]]:
    from .hand_notes import PERTURBATIONS

    out = []
    for item in spec.split(","):
        k, _, v = item.strip().partition(":")
        if k not in PERTURBATIONS or not v:
            raise SystemExit(f"bad damage {item!r}: want kind:level, kind in {PERTURBATIONS}")
        out.append((k, float(v)))
    return out


def cond_name(kind: str, level: float) -> str:
    return f"{kind}{level:g}"


def cmd_robust(cfg: Dict[str, Any], tags_path: Path, models: Sequence[str], out_dir: Path,
               tests: Sequence[Tuple[str, float]], splits: Sequence[str]) -> None:
    """Every hand model and the rules on DAMAGED landmarks of the test clips:
    <out>/<kind><level>/<clip>.npz (as ``evaluate``'s files)."""
    import zlib
    from dataclasses import replace

    import torch

    from . import hand_notes as HN

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tags = json.loads(tags_path.read_text(encoding="utf-8"))
    loaded = load_models(models, device)
    ev = eval_cfg(cfg, loaded[0][2])
    left = tags.get("left_out") or {}
    recs = [r for r in recordings_from_cfg(cfg) if r.split in splits and session_of(r) not in left]
    want = {f"p_seq__{n}" for n, _, _ in loaded}
    print(f"{len(recs)} clips ({', '.join(splits)}) x {len(tests)} damages x {len(loaded)} hand models, "
          f"device {device} -> {out_dir}", flush=True)
    t0 = time.time()
    for i, r in enumerate(recs):
        todo = [(k, v) for k, v in tests if not has_keys(out_dir / cond_name(k, v) / f"{r.record_time}.npz", want)]
        if not todo:
            continue
        s = session_of(r)
        if s not in tags["swap"]:
            raise SystemExit(f"no tag decision for session {s} in {tags_path}")
        if not H.skeleton_json_path(cfg, r.record_time).exists():
            raise SystemExit(f"{r.record_time} ({r.split}) has no landmarks")
        ns, base = clip_set(ev, r, bool(tags["swap"][s]))
        for kind, level in todo:
            rng = np.random.default_rng(zlib.crc32(f"{r.record_time}|{kind}|{level}".encode()))
            tr = HN.perturb_track(ns.track, ns.corners, kind, level, rng)
            ns2 = replace(ns, skel=tr.model_input(np.arange(len(tr))), track=tr)
            arr = dict(base)
            arr.update(HN.rule_scores(ns2, ev))
            arr.update(predict_all(loaded, ns2, device))
            arr["meta"] = np.array(json.dumps({"record_time": r.record_time, "split": r.split, "player": r.performer,
                                               "session": s, "swap_tags": tags["swap"][s],
                                               "perturbation": f"{kind}:{level:g}"}))
            save_npz(out_dir / cond_name(kind, level) / f"{r.record_time}.npz", arr)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(recs)} clips ({time.time() - t0:.0f} s)", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


def tally_dir(d: Path, splits: Sequence[str] = ("test",)) -> Tally:
    files = sorted(p for p in d.glob("*.npz") if not p.name.endswith(".partial.npz"))
    if not files:
        raise SystemExit(f"no .npz in {d}")
    t = Tally()
    for p in files:
        with np.load(p) as zz:
            z = {k: zz[k] for k in zz.files}
        meta = json.loads(str(z.pop("meta")))
        if meta["split"] in splits:
            t.add(meta, z)
    if not t.clips:
        raise SystemExit(f"no {'/'.join(splits)} clips in {d}")
    return t


def level_keys(tally: Tally, lv: float, dec: str = "seq") -> List[str]:
    out = []
    for k, ls in tally.c:
        if ls == "A+B" and k.startswith(f"p_{dec}__"):
            try:
                if abs(model_level(k.split("__", 1)[1])[0] - lv) < 1e-12:
                    out.append(k)
            except ValueError:
                continue
    return sorted(out)


def seed_mean(tally: Tally, keys: Sequence[str], ls: str, sel: np.ndarray):
    """Mean over seeds: hand %, hand + finger %, and per clip the notes and the (mean) correct
    hand + finger counts (for the bootstrap)."""
    n = tally.arrays(keys[0], ls, sel)[0]
    h = np.mean([tally.arrays(k, ls, sel)[1] for k in keys], axis=0)
    f = np.mean([tally.arrays(k, ls, sel)[2] for k in keys], axis=0)
    N = max(1, int(n.sum()))
    return 100.0 * h.sum() / N, 100.0 * f.sum() / N, n, f


def cmd_robust_report(cfg: Dict[str, Any], robust_dir: Path, clean_dir: Path) -> None:
    conds: List[Tuple[str, Optional[Tuple[str, float]], Path]] = [("clean", None, clean_dir)]
    for kind, level in parse_tests(ROBUST_TESTS):
        d = robust_dir / cond_name(kind, level)
        if d.exists():
            conds.append((cond_name(kind, level), (kind, level), d))
    if len(conds) == 1:
        raise SystemExit(f"no damage folders in {robust_dir}")
    tallies = {name: tally_dir(d) for name, _, d in conds}
    levels = sorted({model_level(k.split("__", 1)[1])[0] for k, ls in tallies["clean"].c
                     if ls == "A+B" and k.startswith("p_seq__")})
    L = ["KeyWise-H robustness on SKY-Piano (part 11; damages and criterion fixed 2026-12-23 before running): test "
         "players, tiers A+B; the PianoVAM-trained models (no SKY training) and the rules on the SAME damaged landmarks",
         "hand + finger % (note-sequence decoder, mean of 3 seeds) | hand %", ""]
    head = "  ".join(f"{'jit ' + format(lv, 'g'):>9s}" for lv in levels)
    L.append(f"  {'damage':12s} {'notes':>6s}  {head}  {'AYF':>6s} {'key-ROI':>7s} {'tip':>6s} | hand: "
             f"{'jit 0':>6s} {'jit .005':>8s} {'AYF':>6s}")
    for name, _, _ in conds:
        t = tallies[name]
        sel = np.ones(len(t.clips), bool)
        cells, hands = [], {}
        for lv in levels:
            keys = level_keys(t, lv)
            h, f, n, _ = seed_mean(t, keys, "A+B", sel)
            cells.append(f"{f:9.1f}")
            hands[lv] = h
        n_notes, ayf_h, ayf_f = t.acc("ayf", "A+B", sel)
        roi_f, tip_f = t.acc("roi", "A+B", sel)[2], t.acc("tip", "A+B", sel)[2]
        L.append(f"  {name:12s} {n_notes:6d}  {'  '.join(cells)}  {ayf_f:6.1f} {roi_f:7.1f} {tip_f:6.1f} | hand: "
                 f"{hands.get(0.0, float('nan')):6.1f} {hands.get(0.005, float('nan')):8.1f} {ayf_h:6.1f}")
    L.append(f"\ncriterion per damage (fixed before running): KeyWise-H - At Your Fingertips, hand + finger, >= "
             f"+{ROBUST_MIN_GAIN:g} points AND the 95 % CI (clips resampled) above 0")
    held = 0
    prim = {(k, v): lv for k, v, lv in ROBUST_PRIMARY}
    for name, kv, _ in conds:
        if kv is None:
            continue
        lv = prim.get(kv, 0.005 if kv[0] == "corner" else 0.0)
        t = tallies[name]
        sel = np.ones(len(t.clips), bool)
        _, f, n, fc = seed_mean(t, level_keys(t, lv), "A+B", sel)
        ayf_f = t.acc("ayf", "A+B", sel)[2]
        _, _, ayf_c = t.arrays("ayf", "A+B", sel)
        lo, hi = bootstrap_diff(n, fc, ayf_c)
        ok = (f - ayf_f >= ROBUST_MIN_GAIN) and lo > 0
        primary = kv in prim
        held += int(ok and primary)
        L.append(f"  {'PRIMARY ' if primary else 'secondary'} {name:12s} jitter {lv:<6g} {f:5.1f} vs {ayf_f:5.1f}: "
                 f"{f - ayf_f:+5.1f} [{lo:+.1f}, {hi:+.1f}] -> {'holds' if ok else 'does not hold'}"
                 + ("" if primary else " (report only)"))
    n_prim = sum(1 for _, kv, _ in conds if kv in prim)
    verdict = "HOLDS" if held == len(ROBUST_PRIMARY) == n_prim else "DOES NOT HOLD"
    L.append(f"\n-> robustness on SKY: {held} of {len(ROBUST_PRIMARY)} primary damages hold -> {verdict}"
             + ("" if n_prim == len(ROBUST_PRIMARY) else f" (only {n_prim} primary damages were run)"))
    L.append(f"SKR primary_held={held} of={len(ROBUST_PRIMARY)} verdict={verdict.replace(' ', '_')}")
    print("\n".join(L))


# ===================================================================== error analysis (part 12)
BLACK = (1, 3, 6, 8, 10)


def note_kinds(z: Dict[str, np.ndarray], chord_tol_s: float = 0.034) -> Dict[str, np.ndarray]:
    """Per note: in a chord (another onset within ``chord_tol_s``), black key, register."""
    on, pitch = z["onset"].astype(np.float64), z["pitch"].astype(np.int64)
    order = np.argsort(on, kind="stable")
    chord = np.zeros(len(on), bool)
    so = on[order]
    near = np.zeros(len(on), bool)
    if len(on) > 1:
        d = np.diff(so) <= chord_tol_s
        near[:-1] |= d
        near[1:] |= d
    chord[order] = near
    return {"chord": chord, "black": np.isin(pitch % 12, BLACK),
            "low": pitch < 48, "high": pitch >= 72}


def cmd_errors(cfg: Dict[str, Any], in_dir: Path, level: float = 0.0) -> None:
    """DIAGNOSIS on the test players (decides nothing): where KeyWise-H (the chosen level,
    note-sequence decoder, each seed) and At Your Fingertips are right or wrong, by kind of
    note, on the hand-labelled notes and on tiers A+B; what kind of mistake; and, where the
    release's automatic label differs from the hand label, which of the two each method follows."""
    files = sorted(p for p in in_dir.glob("*.npz") if not p.name.endswith(".partial.npz"))
    rows: Dict[str, List[np.ndarray]] = defaultdict(list)
    seeds: Optional[List[str]] = None
    for p in files:
        with np.load(p) as zz:
            z = {k: zz[k] for k in zz.files}
        meta = json.loads(str(z.pop("meta")))
        if meta["split"] != "test":
            continue
        dec = decisions(z)
        names = sorted(k for k in dec if k.startswith("p_seq__") and abs(model_level(k[7:])[0] - level) < 1e-12)
        if seeds is None:
            seeds = names
        if names != seeds:
            raise SystemExit(f"{p.name}: models {names}, others {seeds}")
        kinds = note_kinds(z)
        for k, v in kinds.items():
            rows[k].append(v)
        for k in ("auto", "gt", "tier", "pitch"):
            rows[k].append(z[k])
        for i, k in enumerate(seeds):
            rows[f"m{i}"].append(dec[k])
        rows["ayf"].append(dec["ayf"])
    if not seeds:
        raise SystemExit(f"no test clips with jitter-{level:g} models in {in_dir}")
    R = {k: np.concatenate(v) for k, v in rows.items()}
    M = [f"m{i}" for i in range(len(seeds))]
    L = [f"KeyWise-H errors on SKY-Piano (part 12): DIAGNOSIS ONLY, test players, decides nothing",
         f"KeyWise-H = jitter {level:g}, note-sequence decoder, {len(M)} seeds ({', '.join(s[7:] for s in seeds)}): "
         f"numbers are means over the seeds; AYF = At Your Fingertips", ""]

    def acc(c, y, m):
        return 100.0 * float(((c == y) & m).sum()) / max(1, int(m.sum()))

    for ls, y, base in (("hand-labelled notes", R["gt"], R["gt"] >= 0),
                        ("tiers A+B (automatic labels)", R["auto"], (R["tier"] <= 1) & (R["tier"] >= 0) & (R["auto"] >= 0))):
        L.append(f"=== {ls}: hand + finger % by kind of note ===")
        L.append(f"  {'notes':28s} {'n':>6s} {'KeyWise-H':>9s} {'AYF':>6s} {'diff':>6s}")
        groups = [("all", base), ("single notes", base & ~R["chord"]), ("in a chord", base & R["chord"]),
                  ("white keys", base & ~R["black"]), ("black keys", base & R["black"]),
                  ("below C3", base & R["low"]), ("C3 - B4", base & ~R["low"] & ~R["high"]), ("C5 and above", base & R["high"])]
        for f in range(1, 6):
            groups.append((f"label finger {f} ({H.FINGER_NAMES[f]})", base & (y >= 0) & (y % 5 == f - 1)))
        groups += [("label left hand", base & (y >= 0) & (y < 5)), ("label right hand", base & (y >= 5))]
        for name, m in groups:
            km = float(np.mean([acc(R[k], y, m) for k in M]))
            ka = acc(R["ayf"], y, m)
            L.append(f"  {name:28s} {int(m.sum()):6d} {km:9.1f} {ka:6.1f} {km - ka:+6.1f}")
        # agreement of the two methods
        both = np.mean([100.0 * ((R[k] == y) & (R["ayf"] == y) & base).sum() / max(1, base.sum()) for k in M])
        only_m = np.mean([100.0 * ((R[k] == y) & (R["ayf"] != y) & base).sum() / max(1, base.sum()) for k in M])
        only_a = np.mean([100.0 * ((R[k] != y) & (R["ayf"] == y) & base).sum() / max(1, base.sum()) for k in M])
        L.append(f"  both right {both:.1f} %, only KeyWise-H {only_m:.1f} %, only AYF {only_a:.1f} %, "
                 f"both wrong {100 - both - only_m - only_a:.1f} %")
        # kinds of mistakes
        L.append(f"  mistakes (% of these notes):  {'KeyWise-H':>9s} {'AYF':>6s}")
        for what, fn in (("no decision", lambda c: c < 0),
                         ("wrong hand", lambda c: (c >= 0) & (c // 5 != y // 5)),
                         ("finger off by 1", lambda c: (c >= 0) & (c // 5 == y // 5) & (np.abs(c % 5 - y % 5) == 1)),
                         ("finger off by 2+", lambda c: (c >= 0) & (c // 5 == y // 5) & (np.abs(c % 5 - y % 5) >= 2)),
                         ("  toward the thumb", lambda c: (c >= 0) & (c // 5 == y // 5) & (c % 5 < y % 5)),
                         ("  toward the little finger", lambda c: (c >= 0) & (c // 5 == y // 5) & (c % 5 > y % 5))):
            km = float(np.mean([100.0 * (fn(R[k]) & base).sum() / max(1, base.sum()) for k in M]))
            ka = 100.0 * float((fn(R["ayf"]) & base).sum()) / max(1, base.sum())
            L.append(f"    {what:28s} {km:9.1f} {ka:6.1f}")
        L.append("")
    # where the automatic label and the hand label differ
    h = R["gt"] >= 0
    diff = h & (R["auto"] >= 0) & (R["auto"] != R["gt"])
    L.append(f"=== hand-labelled notes whose automatic label differs from the hand label: {int(diff.sum())} of "
             f"{int(h.sum())} ({100 * diff.sum() / max(1, h.sum()):.1f} %) ===")
    for name, ks in (("KeyWise-H", M), ("AYF", ["ayf"])):
        g = np.mean([100.0 * ((R[k] == R["gt"]) & diff).sum() / max(1, diff.sum()) for k in ks])
        a = np.mean([100.0 * ((R[k] == R["auto"]) & diff).sum() / max(1, diff.sum()) for k in ks])
        L.append(f"  {name:10s} gives the hand label {g:5.1f} %, the automatic label {a:5.1f} %, neither {100 - g - a:5.1f} %")
    same = h & (R["auto"] == R["gt"])
    for name, ks in (("KeyWise-H", M), ("AYF", ["ayf"])):
        g = np.mean([100.0 * ((R[k] == R["gt"]) & same).sum() / max(1, same.sum()) for k in ks])
        L.append(f"  where both labels agree ({int(same.sum())} notes): {name} right {g:.1f} %")
    # finger confusions (hand right, finger wrong) on the hand-labelled notes
    L.append("\n=== hand-labelled notes, hand right but finger wrong: label finger -> given finger (% of those mistakes) ===")
    for name, ks in (("KeyWise-H", M), ("AYF", ["ayf"])):
        cm = np.zeros((5, 5))
        for k in ks:
            c = R[k]
            m = h & (c >= 0) & (c // 5 == R["gt"] // 5) & (c != R["gt"])
            np.add.at(cm, (R["gt"][m] % 5, c[m] % 5), 1.0 / len(ks))
        tot = max(1.0, cm.sum())
        top = sorted(((cm[i, j], i, j) for i in range(5) for j in range(5) if i != j), reverse=True)[:6]
        L.append(f"  {name:10s} {int(round(tot))} mistakes; most common: " +
                 ", ".join(f"{i + 1}->{j + 1} {100 * v / tot:.0f} %" for v, i, j in top if v > 0))
    print("\n".join(L))


# ===================================================================== KeyWise-H trained on SKY (part 13)
# Fixed 2026-12-23 before running (SKY.md part 13): leave one player out over the five
# professionals of the test camera (as the notes' LOPO); the four others + P08 (240523) train;
# nothing is chosen, so no validation player; tiers A+B are the training labels (C ignored).
LOPO_PLAYERS = ("P03", "P04", "P05", "P06", "P07")
LOPO_NAMES = {"sky": "KeyWise-H trained on SKY (from scratch)",
              "skyft": "KeyWise-H fine-tuned on SKY (from PianoVAM)"}
LOPO_PRIMARY = "skyft"


def train_cfg(cfg: Dict[str, Any], hn_config: str, hn_set: Sequence[str]) -> Dict[str, Any]:
    """SKY's data with the hand recipe (configs/hand_notes.yaml + ``hn_set`` overrides): its
    labels / model / hand_notes / augment / keyboard / train blocks."""
    mcfg = load_config(hn_config, list(hn_set))
    tcfg = eval_cfg(cfg, mcfg)
    for k in ("augment", "keyboard", "train"):
        if k in mcfg:
            tcfg[k] = mcfg[k]
    return tcfg


def cmd_lopo(cfg: Dict[str, Any], tags_path: Path, hn_config: str, hn_set: Sequence[str], name: str,
             runs_dir: Path, pred_dir: Path, seeds: Sequence[int], players: Sequence[str],
             init_dir: Optional[str]) -> None:
    """Train KeyWise-H on SKY, one fold per player (that player's clips = test), every seed;
    predictions -> <pred>/<name>_s<seed>/<clip>.npz (the clip's notes in the order of
    ``evaluate``'s files), models -> <runs>/<name>_<player>_s<seed>/."""
    import copy
    from dataclasses import replace

    from . import hand_notes as HN

    tags = json.loads(tags_path.read_text(encoding="utf-8"))
    left = tags.get("left_out") or {}
    tcfg = train_cfg(cfg, hn_config, hn_set)
    hn = tcfg["hand_notes"]
    recs = [r for r in recordings_from_cfg(cfg) if session_of(r) in tags["swap"] and session_of(r) not in left]
    nolm = [r.record_time for r in recs if not H.skeleton_json_path(cfg, r.record_time).exists()]
    if nolm:
        raise SystemExit(f"{len(nolm)} clips without landmarks (e.g. {nolm[0]})")
    missing_p = [p for p in players if not any(r.performer == p for r in recs)]
    if missing_p:
        raise SystemExit(f"no clips of {missing_p}")
    inits = {}
    if init_dir:
        for s in seeds:
            f = Path(init_dir) / f"official_s{s}" / "model.pt"
            if not f.exists():
                raise SystemExit(f"no {f} to fine-tune from")
            inits[s] = str(f)
    todo = [(p, s) for p in players for s in seeds
            if not (runs_dir / f"{name}_{p.lower()}_s{s}" / "DONE").exists()]
    print(f"{name}: {len(recs)} clips ({', '.join(sorted({session_of(r) for r in recs}))}), folds "
          f"{', '.join(players)} x seeds {', '.join(map(str, seeds))}; {len(todo)} trainings to do; recipe "
          f"{hn_config} {' '.join(hn_set)}; lr {hn.get('lr')}, steps {hn.get('steps')}, corner jitter "
          f"{hn.get('corner_jitter')}{'; from ' + str(init_dir) if init_dir else '; from scratch'}", flush=True)
    if not todo:
        return
    pool_tr: Dict[str, Any] = {}
    pool_ev: Dict[str, Any] = {}
    by_player: Dict[str, List[str]] = defaultdict(list)
    t0 = time.time()
    for i, r in enumerate(recs):
        ns, base = clip_set(tcfg, r, bool(tags["swap"][session_of(r)]))
        ns = replace(ns, track=None)                       # the model reads ns.skel; frees the landmarks
        ab = (base["tier"] >= 0) & (base["tier"] <= 1)
        pool_tr[r.record_time] = replace(ns, y=np.where(ab, ns.y, H.IGNORE))     # training labels: A+B
        pool_ev[r.record_time] = (ns, base, r)
        by_player[r.performer].append(r.record_time)
        if (i + 1) % 100 == 0:
            print(f"  loaded {i + 1}/{len(recs)} clips ({time.time() - t0:.0f} s)", flush=True)
    for p, s in todo:
        fd = runs_dir / f"{name}_{p.lower()}_s{s}"
        fd.mkdir(parents=True, exist_ok=True)
        log = HN.Log(fd / "train.log")
        test_rts = sorted(by_player[p])
        train_rts = sorted(rt for q, v in by_player.items() if q != p for rt in v)
        if set(test_rts) & set(train_rts):
            raise SystemExit(f"fold {p}: test clips in training")
        fcfg = copy.deepcopy(tcfg)
        fcfg["hand_notes"]["init_from"] = inits.get(s, "")
        n_lab = sum(int((pool_tr[rt].y >= 0).sum()) for rt in train_rts)
        log(f"=== {time.strftime('%Y-%m-%d %H:%M')} {name} fold {p} seed {s}: train {len(train_rts)} clips of "
            f"{', '.join(sorted(q for q in by_player if q != p))} ({n_lab:,} notes with tier A/B labels), "
            f"test {len(test_rts)} clips of {p}")
        t1 = time.time()
        model, prior = HN.train_model(fcfg, [pool_tr[rt] for rt in train_rts], s, log)
        info = {"name": name, "fold": p, "seed": s, "train": train_rts, "eval": test_rts,
                "init_from": fcfg["hand_notes"]["init_from"], "minutes": round((time.time() - t1) / 60, 2)}
        HN.save_model(fd / "model.pt", model, fcfg, prior, info)
        device = str(next(model.parameters()).device)
        for rt in test_rts:
            ns, base, r = pool_ev[rt]
            pf, ps = HN.predict_noteset(model, ns, device)
            arr = {"rows": base["rows"], "pitch": base["pitch"], f"p_seq__{name}_s{s}": ps}
            if pf is not None:
                arr[f"p_frame__{name}_s{s}"] = pf
            arr["meta"] = np.array(json.dumps({"record_time": rt, "player": p, "fold": p, "seed": s, "name": name}))
            save_npz(pred_dir / f"{name}_s{s}" / f"{rt}.npz", arr)
        (fd / "fold.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        (fd / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
        log(f"=== {name} fold {p} seed {s} done in {(time.time() - t1) / 60:.1f} min -> {fd}")


def cmd_lopo_report(cfg: Dict[str, Any], zs_dir: Path, pred_dir: Path, names: Sequence[str],
                    players: Sequence[str] = LOPO_PLAYERS) -> None:
    """Pooled over the five folds: the SKY-trained models against the rules and the zero-shot
    PianoVAM model (no jitter) on the same notes; the criterion fixed before running."""
    tally = Tally()
    missing: List[str] = []
    files = sorted(p for p in zs_dir.glob("*.npz") if not p.name.endswith(".partial.npz"))
    for f in files:
        with np.load(f) as zz:
            z = {k: zz[k] for k in zz.files}
        meta = json.loads(str(z.pop("meta")))
        if meta["player"] not in players:
            continue
        for name in names:
            dirs = sorted(pred_dir.glob(f"{name}_s*"))
            if not dirs:
                raise SystemExit(f"no {pred_dir}/{name}_s*")
            for d in dirs:
                q = d / f.name
                if not q.exists():
                    missing.append(f"{d.name}/{f.name}")
                    continue
                with np.load(q) as pp:
                    if not (np.array_equal(pp["rows"], z["rows"]) and np.array_equal(pp["pitch"], z["pitch"])):
                        raise SystemExit(f"{q}: other notes than {f}")
                    for k in pp.files:
                        if k.startswith(("p_seq__", "p_frame__")):
                            z[k] = pp[k]
        tally.add(meta, z)
    if missing:
        raise SystemExit(f"{len(missing)} predictions missing (e.g. {missing[0]}): run the LOPO trainings first")
    if not tally.clips:
        raise SystemExit(f"no clips of {', '.join(players)} in {zs_dir}")
    pl = np.array([c["player"] for c in tally.clips])
    allsel = np.ones(len(pl), bool)
    keys = {n: sorted(k for k, ls in tally.c if ls == "A+B" and k.startswith(f"p_seq__{n}_s")) for n in names}
    zs = level_keys(tally, 0.0)
    L = [f"KeyWise-H trained on SKY-Piano (part 13; fixed 2026-12-23 before running): leave one player out over "
         f"{', '.join(players)}, pooled over the folds: {len(tally.clips)} clips",
         "the zero-shot row = the PianoVAM-trained model, no jitter (part 10); every row on the same notes", ""]
    L.append(f"  {'method':50s} {'notes':>6s} {'hand':>6s} {'h+f':>6s} {'A':>6s} {'B':>6s} {'C':>6s} {'human':>6s}   seeds (h+f A+B)")
    rows = [(LOPO_NAMES.get(n, n) + ", seq", keys[n]) for n in names]
    rows += [(LOPO_NAMES.get(n, n) + ", frame", [k.replace("p_seq__", "p_frame__") for k in keys[n]
                                                 if (k.replace("p_seq__", "p_frame__"), "A+B") in tally.c]) for n in names]
    rows += [("zero-shot (PianoVAM, part 10), seq", zs)]
    for label, ks in rows:
        if not ks:
            continue
        n_ab = tally.acc(ks[0], "A+B", allsel)[0]
        h, f, _, _ = seed_mean(tally, ks, "A+B", allsel)
        cols = [seed_mean(tally, ks, ls, allsel)[1] for ls in ("A", "B", "C", "human")]
        per = [tally.acc(k, "A+B", allsel)[2] for k in ks]
        L.append(f"  {label:50s} {n_ab:6d} {h:6.2f} {f:6.2f} " + " ".join(f"{c:6.2f}" for c in cols)
                 + "   " + " / ".join(f"{x:.1f}" for x in per))
    for r in RULES:
        if (r, "A+B") not in tally.c:
            continue
        n_ab, h, f = tally.acc(r, "A+B", allsel)
        cols = [tally.acc(r, ls, allsel)[2] for ls in ("A", "B", "C", "human")]
        if r == "pitch":
            L.append(f"  {RULE_NAMES[r]:50s} {n_ab:6d} {h:6.2f}      -")
        else:
            L.append(f"  {RULE_NAMES[r]:50s} {n_ab:6d} {h:6.2f} {f:6.2f} " + " ".join(f"{c:6.2f}" for c in cols))
    n_h = tally.acc("ayf", "human", allsel)[0]
    L.append(f"  (human = the {n_h} hand-labelled notes of P04 / P06 / P07; reported only, they decide nothing)")

    def diff(a_keys, b_keys, ls):
        _, fa, n, ca = seed_mean(tally, a_keys, ls, allsel)
        _, fb, _, cb = seed_mean(tally, b_keys, ls, allsel)
        lo, hi = bootstrap_diff(n, ca, cb)
        return fa - fb, lo, hi

    prim = keys.get(LOPO_PRIMARY) or []
    ph = pf = af = lo = hi = float("nan")
    passed = False
    if prim:
        ph, pf, _, _ = seed_mean(tally, prim, "A+B", allsel)
        af = tally.acc("ayf", "A+B", allsel)[2]
        _, lo, hi = diff(prim, ["ayf"], "A+B")
        passed = ph >= 98.0 and pf >= af + 5.0
        L.append(f"\n  criterion (fixed before running; the same as part 10), {LOPO_NAMES[LOPO_PRIMARY]}, "
                 f"note-sequence decoder, mean of {len(prim)} seeds, tiers A+B:")
        L.append(f"    hand {ph:.2f} % >= 98 ?  {'yes' if ph >= 98 else 'NO'}")
        L.append(f"    hand + finger {pf:.2f} % vs At Your Fingertips {af:.2f} %: {pf - af:+.2f} [95 % CI {lo:+.2f}, "
                 f"{hi:+.2f}] >= +5 ?  {'yes' if pf >= af + 5 else 'NO'}")
        L.append(f"    -> {'PASSED' if passed else 'NOT PASSED'}")
    L.append("\n  differences, hand + finger (95 % CI, clips resampled; 'not significant' when it includes 0):")
    pairs = []
    for n in names:
        pairs.append((f"{n} - At Your Fingertips", keys[n], ["ayf"]))
        pairs.append((f"{n} - zero-shot", keys[n], zs))
    if len(names) == 2:
        pairs.append((f"{names[1]} - {names[0]}", keys[names[1]], keys[names[0]]))
    for ls in ("A+B", "human"):
        for label, a, b in pairs:
            if not a or not b:
                continue
            d, l2, h2 = diff(a, b, ls)
            sig = "significant" if (l2 > 0 or h2 < 0) else "not significant"
            L.append(f"    {ls:6s} {label:32s} {d:+6.2f} [{l2:+.2f}, {h2:+.2f}] {sig}")
    L.append("\n  per player (fold), tiers A+B, hand + finger: " + " | ".join(names + ["zero-shot", "AYF"]))
    for p in players:
        sel = pl == p
        vals = [seed_mean(tally, keys[n], "A+B", sel)[1] for n in names if keys[n]]
        vals += [seed_mean(tally, zs, "A+B", sel)[1], tally.acc("ayf", "A+B", sel)[2]]
        L.append(f"    {p} {int(sel.sum()):4d} clips: " + " | ".join(f"{v:5.1f}" for v in vals))
    L.append(f"\nSKL primary={LOPO_PRIMARY} hand={ph:.2f} hf={pf:.2f} ayf_hf={af:.2f} ci_lo={lo:.2f} ci_hi={hi:.2f} "
             f"passed={int(passed)}")
    print("\n".join(L))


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
    for name in ("videos", "landmark-dir", "tags", "diagnose", "evaluate", "report", "robust", "robust-report",
                 "errors", "lopo", "lopo-report"):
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
        if name in ("evaluate", "robust"):
            p.add_argument("--tags", required=True)
            p.add_argument("--model", action="append", default=[], help="j<jitter>_s<seed>=<model.pt>")
            p.add_argument("--out", required=True)
            p.add_argument("--splits", default="train,valid,test" if name == "evaluate" else "test")
        if name == "robust":
            p.add_argument("--tests", default=ROBUST_TESTS, help="kind:level,... (hand_notes.PERTURBATIONS)")
        if name in ("report", "robust-report", "errors"):
            p.add_argument("--dir", required=True)
        if name == "robust-report":
            p.add_argument("--clean", required=True, help="the undamaged outputs (evaluate's folder)")
        if name == "errors":
            p.add_argument("--level", type=float, default=0.0, help="the jitter level analysed (chosen on P03: 0)")
        if name == "lopo":
            p.add_argument("--tags", required=True)
            p.add_argument("--hn_config", default="configs/hand_notes.yaml", help="the hand recipe")
            p.add_argument("--hn_set", action="append", default=[], help="a recipe override, e.g. hand_notes.lr=0.0003")
            p.add_argument("--name", required=True, choices=sorted(LOPO_NAMES))
            p.add_argument("--runs", required=True, help="models: <runs>/<name>_<player>_s<seed>/")
            p.add_argument("--pred", required=True, help="predictions: <pred>/<name>_s<seed>/<clip>.npz")
            p.add_argument("--seeds", default="1,2,3")
            p.add_argument("--players", default=",".join(LOPO_PLAYERS))
            p.add_argument("--init_dir", default="", help="fine-tune from <init_dir>/official_s<seed>/model.pt")
        if name == "lopo-report":
            p.add_argument("--zeroshot", required=True, help="evaluate's folder (labels, rules, zero-shot models)")
            p.add_argument("--pred", required=True)
            p.add_argument("--names", default="sky,skyft")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    if a.cmd == "videos":
        cmd_videos(cfg, Path(a.out))
    elif a.cmd == "landmark-dir":
        print(H.skeleton_json_path(cfg, "x").parent)
    elif a.cmd == "tags":
        cmd_tags(cfg, Path(a.out), split(a.splits))
    elif a.cmd == "diagnose":
        cmd_diagnose(cfg, split(a.splits))
    elif a.cmd == "evaluate":
        cmd_evaluate(cfg, Path(a.tags), a.model, Path(a.out), split(a.splits))
    elif a.cmd == "robust":
        cmd_robust(cfg, Path(a.tags), a.model, Path(a.out), parse_tests(a.tests), split(a.splits))
    elif a.cmd == "robust-report":
        cmd_robust_report(cfg, Path(a.dir), Path(a.clean))
    elif a.cmd == "errors":
        cmd_errors(cfg, Path(a.dir), a.level)
    elif a.cmd == "lopo":
        cmd_lopo(cfg, Path(a.tags), a.hn_config, a.hn_set, a.name, Path(a.runs), Path(a.pred),
                 [int(s) for s in split(a.seeds)], split(a.players), a.init_dir or None)
    elif a.cmd == "lopo-report":
        cmd_lopo_report(cfg, Path(a.zeroshot), Path(a.pred), split(a.names))
    else:
        cmd_report(cfg, Path(a.dir))


if __name__ == "__main__":
    main(sys.argv[1:])
