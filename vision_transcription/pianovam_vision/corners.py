"""Keyboard corners for R3, annotated by hand.

R3 gives one rotated rectangle per session. That is too coarse for a per-key
model, which reads key k from column k of the warped strip: R3E1 (official
boxes) predicted one key too low on 56 of 74 R3s test chunks and one key too
high on 16 of 107 R3x test chunks (``offset_scan``), while V2N (one global
model) was not affected. The fix gives R3 what PianoVAM has: four corners per
keyboard that follow its perspective, set by eye with the model's key grid on
the warped strip (``scripts/corner_tool.html``). No labels are used, and train,
valid and test sessions are annotated the same way.

1. server: one picture per session (median of frames from several chunks, so
   the hands disappear) + the official corners as a starting point:

     python -m pianovam_vision.corners export --config configs/r3.yaml --out ~/r3_corner_frames

2. PC: copy that folder, open scripts/corner_tool.html in a browser, choose the
   folder, set the corners, download r3_corners.json -> configs/r3_corners_hand.json
3. refine them (any machine with the exported folder; a few minutes):

     python -m pianovam_vision.corners refine --frames ~/r3_corner_frames \
         --corners configs/r3_corners_hand.json --out configs/r3_corners.json \
         --keep rach3_2021-08-19_a01

4. ``data.r3_corners: configs/r3_corners.json`` makes the loader use them
   (``metadata.load_r3_corners``); every session must then have corners.

Why step 3: hand-set quads had both ends right but the middle of the keyboard up to
~0.5 white keys off on 17 of 144 sessions (2026-11-20). A few px of error in a front
corner gives the homography a perspective ALONG the keyboard that the scene does not
have; the ends stay pinned and the middle moves. ``refine`` moves each session's
corners by a few px (median 1, at most ~8) so that the black keys and the white-key
gaps of its strip sit where they sit in the median session, over the whole keyboard.
Sessions whose picture is too covered (hands in all sampled frames) are kept as set
by hand (``--keep``).

Points are [A0 back, C8 back, C8 front, A0 front] in native frame pixels -- the
order of ``Recording.corners`` (strip: A0 left, key backs at the top).
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .config import load_config
from .metadata import Recording, recordings_from_cfg
from .strip_cache import video_path_for


def session_background(videos: List[Path], per_chunk: int = 5) -> np.ndarray:
    """Per-pixel median of frames spread over the given videos (BGR uint8).

    The keyboard does not move, the hands do: the median shows the bare keys.
    OpenCV with seeking (HEVC-safe, a few hundred MB at most).
    """
    import cv2

    frames = []
    for v in videos:
        cap = cv2.VideoCapture(str(v), cv2.CAP_FFMPEG)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for f in np.linspace(0.1 * (n - 1), 0.9 * (n - 1), per_chunk).round().astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, img = cap.read()
            if ok:
                frames.append(img)
        cap.release()
    if not frames:
        raise IOError(f"no frame could be read from {[str(v) for v in videos]}")
    return np.median(np.stack(frames), axis=0).round().astype(np.uint8)


def export(cfg: Dict, out: Path, chunks_per_session: int = 3, per_chunk: int = 5,
           quality: int = 92, only: List[str] | None = None) -> List[Dict]:
    """Write ``out/frames/<session>.jpg`` and ``out/sessions.json``."""
    import cv2

    cfg = copy.deepcopy(cfg)
    cfg["data"]["r3_corners"] = None                  # start from the OFFICIAL boxes
    by_session: Dict[str, List[Recording]] = defaultdict(list)
    for r in recordings_from_cfg(cfg):
        by_session[r.session].append(r)
    if only:
        by_session = {s: v for s, v in by_session.items() if s in set(only)}
    groups: Dict[tuple, int] = {}
    rows = []
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for i, session in enumerate(sorted(by_session)):
        recs = sorted(by_session[session], key=lambda r: int(r.record_time.rsplit("split", 1)[1]))
        pick = sorted({int(round(x)) for x in np.linspace(0, len(recs) - 1, chunks_per_session)})
        img = session_background([video_path_for(cfg, recs[k]) for k in pick], per_chunk)
        cv2.imwrite(str(out / "frames" / f"{session}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        official = np.asarray(recs[0].corners, dtype=np.float64).round(2)
        key = (recs[0].subset, tuple(official.ravel()))
        rows.append({"session": session, "subset": recs[0].subset,
                     "splits": sorted({r.split for r in recs}), "chunks": len(recs),
                     "group": groups.setdefault(key, len(groups)),
                     "official": official.tolist(), "image": f"frames/{session}.jpg",
                     "frame_size": [int(img.shape[1]), int(img.shape[0])]})
        print(f"[{i + 1}/{len(by_session)}] {session}: {len(recs)} chunks, median of "
              f"{len(pick)} x {per_chunk} frames, box group {rows[-1]['group']}", flush=True)
    rows.sort(key=lambda r: (r["group"], r["session"]))
    with open(out / "sessions.json", "w", encoding="utf-8") as f:
        json.dump({"format": "r3_sessions_v1",
                   "order": "A0 back, C8 back, C8 front, A0 front (native frame px)",
                   "sessions": rows}, f, indent=1)
    print(f"{len(rows)} sessions, {len(groups)} distinct official boxes -> {out}")
    return rows


# ------------------------------------------------------------------------- refine
STRIP_W, STRIP_H = 1408, 112          # the R3 strip; the px constants below are tuned for it
_SHIFTS = np.arange(-12, 12.01, 0.5)  # px searched around each feature (~0.44 white keys)
_BLOCKS = ((0, 8), (8, 16), (16, 24), (24, 32), (32, 40), (40, 48), (48, 52))  # white keys


class KeyFeatures:
    """Where the model grid puts the black keys and the white-key gaps of a strip, and
    how far from there a warped strip shows them.

    Black keys: rows 0.40-0.58 of the strip (just before their front end, below most of
    what lies on the keys). White-key gaps: two heights, rows 0.66-0.76 and 0.86-0.96,
    so that the gaps must stay vertical (with one height a shear could stand in for a
    shift where hands hide keys). ``gap_rows`` moves them below longer black keys
    (SKY-Piano's end at ~0.68 of the strip: ``SKY_GAP_ROWS``).
    """

    def __init__(self, w: int = STRIP_W, h: int = STRIP_H,
                 gap_rows: Sequence[Sequence[float]] = ((0.66, 0.76), (0.86, 0.96))):
        from .keyboard import key_geometry

        self.w, self.h, self.wk = w, h, w / 52.0
        self.gap_rows = tuple(tuple(float(v) for v in r) for r in gap_rows)
        black = np.array(sorted((x0 + x1) / 2 for kind, x0, _, x1, _ in key_geometry(w, h).values()
                                if kind == "black"))
        gaps = np.arange(1, 52) * self.wk
        self.nb, self.ng = len(black), len(gaps)
        self.x = np.r_[black, gaps, gaps]
        self.y = np.r_[np.full(self.nb, 0.49 * h), np.full(self.ng, np.mean(self.gap_rows[0]) * h),
                       np.full(self.ng, np.mean(self.gap_rows[1]) * h)]
        self._cols = np.arange(w, dtype=np.float64)

    def _dark(self, strip: np.ndarray, y0: float, y1: float, k: int) -> np.ndarray:
        from scipy.ndimage import median_filter

        g = strip[int(y0 * self.h):int(y1 * self.h)].astype(np.float64).mean(axis=(0, 2))
        return -(g - median_filter(g, k, mode="nearest"))

    def _shift(self, d: np.ndarray, centre: float, width: float) -> Tuple[float, float]:
        """Best shift of a dark box of ``width`` px (contrast with a 6 px ring around it)."""
        a = np.abs(self._cols[None, :] - (centre + _SHIFTS)[:, None])
        box = a <= width / 2
        ring = (a <= width / 2 + 6) & ~box
        q = (box * d).sum(1) / box.sum(1) - (ring * d).sum(1) / ring.sum(1)
        k = int(np.argmax(q))
        return float(_SHIFTS[k]), float(q[k])

    def measure(self, strip: np.ndarray) -> np.ndarray:
        """Shift (px, + = to the right) of every feature from its grid place; nan = not found."""
        out = np.full(len(self.x), np.nan)
        db = self._dark(strip, 0.40, 0.58, 61)
        for i in range(self.nb):
            s, q = self._shift(db, self.x[i], 0.58 * self.wk)
            if q > 5 and abs(s) < 11.5:
                out[i] = s
        for k, (y0, y1) in enumerate(self.gap_rows):
            dg = self._dark(strip, y0, y1, 9)
            for i in range(self.ng):
                j = self.nb + k * self.ng + i
                s, q = self._shift(dg, self.x[j], 2)
                if q > 3 and abs(s) < 11.5:
                    out[j] = s
        return out

    def blocks(self, shifts: np.ndarray) -> np.ndarray:
        """Median shift per block of 8 white keys (about an octave), in white keys."""
        pos = self.x / self.wk
        res = []
        for a, b in _BLOCKS:
            v = shifts[(pos >= a) & (pos < b) & ~np.isnan(shifts)]
            res.append(np.median(v) / self.wk if len(v) >= 3 else np.nan)
        return np.array(res)


def homography64(corners: np.ndarray, w: int = STRIP_W, h: int = STRIP_H) -> np.ndarray:
    """Image -> strip homography of ``perspective_matrix``, in float64 (OpenCV's is
    float32, too coarse for the finite differences of the solver)."""
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    a, b = [], []
    for (x, y), (u, v) in zip(np.asarray(corners, dtype=np.float64), dst):
        a += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.r_[np.linalg.solve(np.array(a), np.array(b)), 1.0].reshape(3, 3)


def _warp(img: np.ndarray, corners: np.ndarray, w: int, h: int) -> np.ndarray:
    import cv2

    from .keyboard import perspective_matrix

    return cv2.warpPerspective(img, perspective_matrix(np.asarray(corners, np.float32), w, h),
                               (w, h), flags=cv2.INTER_LINEAR)


def refine_one(img: np.ndarray, corners: np.ndarray, target: np.ndarray, feats: KeyFeatures,
               rounds: int = 3, prior_px: float = 1.5, max_move: float = 10.0) -> np.ndarray:
    """Corners near ``corners`` whose strip shows the features at ``target`` (strip px).

    Each round: measure the features on the strip, map them back to the image, solve
    the corners by robust least squares (soft-L1, 2 px) with the given corners as prior
    (a move of ``prior_px`` costs as much as 1 px of feature error), moves bounded.
    """
    from scipy.optimize import least_squares

    q0 = np.asarray(corners, dtype=np.float64)
    q = q0.copy()
    for _ in range(rounds):
        sh = feats.measure(_warp(img, q, feats.w, feats.h))
        ok = ~np.isnan(sh) & ~np.isnan(target)
        if ok.sum() < 12:
            break
        p = np.c_[feats.x[ok] + sh[ok], feats.y[ok], np.ones(ok.sum())] @ np.linalg.inv(
            homography64(q, feats.w, feats.h)).T
        pts = np.c_[p[:, :2] / p[:, 2:], np.ones(ok.sum())]
        tgt = target[ok]

        def resid(v):
            s = pts @ homography64(v.reshape(4, 2), feats.w, feats.h).T
            return np.r_[s[:, 0] / s[:, 2] - tgt, (v - q0.ravel()) / prior_px]

        q = least_squares(resid, q.ravel(), loss="soft_l1", f_scale=2.0, diff_step=1e-5,
                          bounds=(q0.ravel() - max_move, q0.ravel() + max_move)).x.reshape(4, 2)
    return q


def refine_sessions(images: Mapping[str, np.ndarray], corners: Mapping[str, np.ndarray],
                    keep: Iterable[str] = (), w: int = STRIP_W, h: int = STRIP_H,
                    gap_rows: Sequence[Sequence[float]] = ((0.66, 0.76), (0.86, 0.96))
                    ) -> Tuple[Dict[str, np.ndarray], List[Dict]]:
    """Refine every session (except ``keep``) towards the median session's key pattern.

    Returns the new corners and one report row per session (largest corner move in px,
    per-block offsets from the median session before/after, in white keys).
    """
    feats = KeyFeatures(w, h, gap_rows)
    keep = set(keep)
    before = {s: feats.measure(_warp(images[s], corners[s], w, h)) for s in sorted(corners)}
    typical = np.nanmedian(np.array(list(before.values())), axis=0)
    target = feats.x + typical
    new, rows = {}, []
    for s in sorted(corners):
        q0 = np.asarray(corners[s], dtype=np.float64)
        new[s] = q0.copy() if s in keep else refine_one(images[s], q0, target, feats)
        after = feats.measure(_warp(images[s], new[s], w, h))
        rows.append({"session": s, "kept": s in keep, "move_px": float(np.abs(new[s] - q0).max()),
                     "before": feats.blocks(before[s] - typical).round(3).tolist(),
                     "after": feats.blocks(after - typical).round(3).tolist()})
    return new, rows


def save_corners(path: Path, corners: Mapping[str, np.ndarray], fmt: str = "r3_corners_v1",
                 **meta) -> None:
    """Write a corners file (``r3_corners_v1`` / ``corners_v1``), one session per line."""
    lines = ['{', f' "format": {json.dumps(fmt)},']
    lines += [f' {json.dumps(k)}: {json.dumps(v)},' for k, v in meta.items() if k != "format"]
    lines += [f' "n": {len(corners)},', ' "corners": {']
    names = sorted(corners)
    for i, s in enumerate(names):
        q = ", ".join(f"[{x:g}, {y:g}]" for x, y in np.round(np.asarray(corners[s], float), 2))
        lines.append(f'  {json.dumps(s)}: [{q}]' + ("," if i < len(names) - 1 else ""))
    Path(path).write_text("\n".join(lines + [' }', '}', '']), encoding="utf-8", newline="\n")


def refine(frames: Path, corners_in: Path, out: Path, keep: Iterable[str] = ()) -> List[Dict]:
    """``refine_sessions`` on the pictures of ``export`` (``frames/sessions.json``)."""
    import cv2

    src = json.loads(Path(corners_in).read_text(encoding="utf-8"))
    hand = {s: np.asarray(q, dtype=np.float64) for s, q in src["corners"].items()}
    exported = json.loads((Path(frames) / "sessions.json").read_text(encoding="utf-8"))
    sessions = exported["sessions"]
    sky = str(exported.get("format", "")).startswith("sky")      # SKY: own gap rows, corners_v1
    gap_rows = exported.get("gap_rows") or ((0.66, 0.76), (0.86, 0.96))
    images = {r["session"]: cv2.imread(str(Path(frames) / r["image"])) for r in sessions}
    missing = sorted(s for s in hand if images.get(s) is None)
    if missing:
        raise FileNotFoundError(f"no picture in {frames} for {missing}")
    keep = sorted(set(keep))
    unknown = [s for s in keep if s not in hand]
    if unknown:
        raise KeyError(f"--keep: no such session {unknown}")
    new, rows = refine_sessions(images, hand, keep, gap_rows=gap_rows)
    meta = {k: v for k, v in src.items() if k not in ("format", "n", "corners")}
    meta["refined"] = {"from": Path(corners_in).name, "by": "pianovam_vision.corners refine",
                       "kept_as_set_by_hand": keep}
    save_corners(out, new, fmt="corners_v1" if sky else "r3_corners_v1", **meta)
    split = {r["session"]: "/".join(r["splits"]) for r in sessions}
    worst = lambda b: float(np.nanmax(np.abs(b))) if np.isfinite(b).any() else float("nan")
    print(f"{'session':24} {'split':6} move px  offset per octave block vs the median session "
          f"(white keys): before -> after")
    for r in rows:
        if worst(np.array(r["before"])) > 0.2 or worst(np.array(r["after"])) > 0.2 or r["kept"]:
            print(f"{r['session']:24} {split.get(r['session'], ''):6} {r['move_px']:6.1f}   "
                  + " ".join(f"{v:+.2f}" for v in r["before"]) + "  ->  "
                  + " ".join(f"{v:+.2f}" for v in r["after"]) + ("   (kept)" if r["kept"] else ""))
    wb = np.array([worst(np.array(r["before"])) for r in rows])
    wa = np.array([worst(np.array(r["after"])) for r in rows])
    mv = np.array([r["move_px"] for r in rows])
    print(f"worst block per session: before median {np.nanmedian(wb):.2f} (> 0.3: {(wb > 0.3).sum()}), "
          f"after median {np.nanmedian(wa):.2f} (> 0.3: {(wa > 0.3).sum()}) of {len(rows)}; "
          f"corner moves median {np.median(mv):.1f} px, max {mv.max():.1f} px -> {out}")
    return rows


# ------------------------------------------------------------- automatic detection (SKY)
# SKY-Piano's black keys end at ~0.68 of the strip (R3 / PianoVAM ~0.62): read the
# white-key gaps below them.
SKY_GAP_ROWS = ((0.76, 0.86), (0.88, 0.97))
_STRIP_QUAD = lambda w, h: np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)


def _h_apply(G: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[np.asarray(pts, np.float64).reshape(-1, 2), np.ones(len(pts))] @ G.T
    return p[:, :2] / p[:, 2:]


def _dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares homography src -> dst (any number >= 4 of point pairs)."""
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    G = np.linalg.svd(np.asarray(a, np.float64))[2][-1].reshape(3, 3)
    return G / G[2, 2]


def _black_blobs(g: np.ndarray) -> np.ndarray:
    """Dark, tall, solid blobs: (x centre, top, bottom, x at top, x at bottom, width)."""
    import cv2

    H, W = g.shape
    th = cv2.adaptiveThreshold(np.clip(g, 0, 255).astype(np.uint8), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 51, 25)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # keep only SHORT dark runs in every row (a black key is ~1-3 % of the width): a dark
    # fallboard or cloth right behind the keys would otherwise join all 36 into one blob
    max_run = int(0.035 * W)
    m = th > 0
    pad = np.zeros((H, 1), bool)
    d = np.diff(np.c_[pad, m, pad].astype(np.int8), axis=1)
    keep = np.zeros_like(m)
    for y in np.nonzero(m.any(axis=1))[0]:
        starts, ends = np.flatnonzero(d[y] == 1), np.flatnonzero(d[y] == -1)
        for a, b in zip(starts, ends):
            if b - a <= max_run:
                keep[y, a:b] = True
    th = keep.astype(np.uint8) * 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(th, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not (0.04 * H <= h <= 0.35 * H and 5 <= w <= 0.035 * W):
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        # the solid body only: rows at least 60 % as wide as the key (a thin dark line
        # touching the key, e.g. a white-key gap, must not make it look longer)
        width = np.bincount(ys, minlength=h)
        body = np.nonzero(width >= 0.6 * np.median(width[width > 0]))[0]
        if len(body) < 2:
            continue
        b0, b1 = int(body[0]), int(body[-1]) + 1
        bh, bw = b1 - b0, float(np.median(width[b0:b1]))
        if not (0.04 * H <= bh <= 0.3 * H and bh >= 2.5 * bw and width[b0:b1].sum() >= 0.5 * bw * bh):
            continue
        sel = (ys >= b0) & (ys < b1)
        ys, xs = ys[sel], xs[sel]
        top, bot = ys < b0 + 0.25 * bh, ys >= b0 + 0.75 * bh
        out.append((x + xs.mean(), y + b0, y + b1, x + xs[top].mean(), x + xs[bot].mean(), bw))
    return np.array(out, np.float64).reshape(-1, 6)


def _row_of_keys(b: np.ndarray, tol: float = 10.0) -> np.ndarray:
    """The largest set of blobs whose tops and bottoms lie on two straight lines."""
    best = np.zeros(len(b), bool)
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            if abs(b[j, 0] - b[i, 0]) < 1:
                continue
            ok = np.ones(len(b), bool)
            for col in (1, 2):
                s = (b[j, col] - b[i, col]) / (b[j, 0] - b[i, 0])
                ok &= np.abs(b[i, col] + s * (b[:, 0] - b[i, 0]) - b[:, col]) < tol
            if ok.sum() > best.sum():
                best = ok
    r = b[best]
    return r[np.argsort(r[:, 0])]


def _number_keys(xs: np.ndarray, bx: np.ndarray, wk: float) -> np.ndarray:
    """Index (0..35) of each observed black key on the model keyboard, -1 = none.

    Hypotheses from two observed keys one octave apart = two model keys one octave apart:
    same-name black keys are exactly 7 white keys apart on any piano, whatever the real
    black-key offsets (C#/D#, F#/A# sit ~0.12-0.17 white keys off the white boundaries,
    where the model grid draws them)."""
    best, best_score = np.full(len(xs), -1), (-1, 0.0)
    for a in range(len(xs)):
        for da in (5, 10, 4, 6):
            if a + da >= len(xs):
                continue
            for i in range(len(bx) - 5):
                s = (xs[a + da] - xs[a]) / (bx[i + 5] - bx[i])
                if s <= 0:
                    continue
                pred = s * bx + xs[a] - s * bx[i]
                d = np.abs(xs[:, None] - pred[None, :])
                j = d.argmin(1)
                dd = d[np.arange(len(xs)), j]
                ok = dd < 0.3 * s * wk
                score = (len(set(j[ok])), -float(dd[ok].sum()))
                if score > best_score:
                    best_score, best = score, np.where(ok, j, -1)
    # perspective makes the spacing change along the keyboard: fit a gentle curve through
    # the numbered keys and number again (keys at the ends fall outside a straight line)
    for _ in range(2):
        m = best >= 0
        if m.sum() < 6:
            break
        coef = np.polyfit(bx[best[m]], xs[m], 2)
        pred = np.polyval(coef, bx)
        scale = np.abs(np.polyval(np.polyder(coef), bx))
        d = np.abs(xs[:, None] - pred[None, :])
        j = d.argmin(1)
        ok = d[np.arange(len(xs)), j] < 0.3 * scale[j] * wk
        new = np.where(ok, j, -1)
        u, cnt = np.unique(new[new >= 0], return_counts=True)
        new[np.isin(new, u[cnt > 1])] = -1                 # two blobs on one key: neither
        best = new
    return best


def _front_points(g: np.ndarray, G: np.ndarray, w: int, h: int) -> np.ndarray:
    """Front edge of the white keys: walking from 3/4 of each white key towards its
    front, the first place where the picture gets clearly darker than the key."""
    H, W = g.shape
    pts = []
    wk = w / 52.0
    for k in range(52):
        u = (k + 0.5) * wk
        p0, p1 = _h_apply(G, np.array([[u, 0.75 * h], [u, 1.0 * h]]))
        step = (p1 - p0) / 25.0                       # 1/100 of the strip height
        prof = []
        for t in range(60):                          # to 1.35 h
            q = p0 + t * step
            xi, yi = int(round(q[0])), int(round(q[1]))
            if not (0 <= yi < H and 1 <= xi < W - 1):
                break
            prof.append(g[yi, xi - 1:xi + 2].mean())
        prof = np.array(prof)
        if len(prof) < 12:
            continue
        white = np.median(prof[:8])
        dark = np.nonzero(prof < 0.6 * white)[0]
        if white >= 80 and len(dark) and dark[0] >= 3:
            pts.append(p0 + dark[0] * step)
    return np.array(pts, np.float64).reshape(-1, 2)


def _line_inliers(pts: np.ndarray, tol: float = 3.0) -> np.ndarray:
    best = np.ones(len(pts), bool)
    if len(pts) < 6:
        return best
    best = np.zeros(len(pts), bool)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = pts[j] - pts[i]
            nrm = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)
            inl = np.abs((pts - pts[i]) @ nrm) < tol
            if inl.sum() > best.sum():
                best = inl
    return best


def _end_contrast(g: np.ndarray, G: np.ndarray, w: int, h: int) -> float:
    """How much brighter the keyboard is just inside its two ends (A0, C8 white keys) than
    just outside (the end blocks). An octave-shifted grid has keys on both sides: ~0."""
    wk = w / 52.0
    H, W = g.shape

    def mean_at(xs):
        pts = _h_apply(G, np.array([(x, y) for x in xs for y in np.linspace(0.80 * h, 0.95 * h, 4)]))
        v = [g[int(round(y)), int(round(x))] if 0 <= round(y) < H and 0 <= round(x) < W else 0.0
             for x, y in pts]
        return float(np.mean(v))

    inner = lambda a, b: np.linspace(a, b, 4)
    return (mean_at(inner(0.2 * wk, 0.8 * wk)) - mean_at(inner(-0.8 * wk, -0.2 * wk))
            + mean_at(inner(w - 0.8 * wk, w - 0.2 * wk)) - mean_at(inner(w + 0.2 * wk, w + 0.8 * wk)))


def detect_corners(img: np.ndarray, orientation: str = "normal", w: int = STRIP_W, h: int = STRIP_H,
                   gap_rows: Sequence[Sequence[float]] = SKY_GAP_ROWS, rounds: int = 3
                   ) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Keyboard corners [A0 back, C8 back, C8 front, A0 front] found in a picture, no labels.

    1. the black keys: dark, tall, solid blobs on one row; numbered by the 2-3 pattern;
    2. first guess: their back ends at strip row 0 and front ends at 0.62 (the model's
       black-key length) -> a homography (``first``);
    3. the white keys' front edge (strip row ``h``), the black keys' back ends (row 0) and
       their front ends (one free row: real black keys may be longer than the model's);
    4. the left-right placement from the 51 white-key gaps at two heights (exactly at k/52
       of the strip on every piano; the black keys are not where the grid draws them),
       measured on the warped strip and solved again, ``rounds`` times.
    Returns (corners, first, info); ``info`` holds what was found and the per-octave
    offset of the gaps after the fit (white keys), the check a person also makes.
    """
    import cv2
    from scipy.optimize import least_squares

    up = img if orientation == "normal" else cv2.rotate(img, cv2.ROTATE_180)
    g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float64)
    feats = KeyFeatures(w, h, gap_rows)
    bx = feats.x[:feats.nb]
    keys = _row_of_keys(_black_blobs(g))
    if len(keys) < 12:
        raise ValueError(f"only {len(keys)} black keys found in one row")
    idx = _number_keys(keys[:, 0], bx, feats.wk)
    keys, idx = keys[idx >= 0], idx[idx >= 0]
    if len(set(idx)) < 12:
        raise ValueError(f"only {len(set(idx))} black keys could be numbered")
    tops, bots = keys[:, [3, 1]], keys[:, [4, 2]]
    # the 2-3 pattern repeats every octave (5 black keys): with keys hidden at one end the
    # numbering can be an octave off. Keep the octave whose strip ends ON the keyboard's
    # ends (bright key inside, dark end block outside).
    best = None
    for m in range(-7, 8):
        j = idx + 5 * m
        if j.min() < 0 or j.max() >= len(bx):
            continue
        Gm = _dlt(np.r_[np.c_[bx[j], np.zeros(len(j))], np.c_[bx[j], np.full(len(j), 0.62 * h)]],
                  np.r_[tops, bots])
        c = _end_contrast(g, Gm, w, h)
        if best is None or c > best[0]:
            best = (c, m, j, Gm)
    end_contrast, octave_shift, idx, G = best
    first = _h_apply(G, _STRIP_QUAD(w, h))
    front = _front_points(g, G, w, h)
    front = front[_line_inliers(front)]

    def strip_y(Gm, pts):
        return _h_apply(np.linalg.inv(Gm), pts)[:, 1] if len(pts) else np.zeros(0)

    whites = [p for p in range(21, 109) if p % 12 in (0, 2, 4, 5, 7, 9, 11)]
    naked = np.array([k * feats.wk for k in range(1, 52) if whites[k - 1] % 12 in (4, 11)])
    gap_img = np.zeros((0, 2))
    gap_x = np.zeros(0)
    for rnd in range(rounds + 1):
        def resid(v):
            Gm = np.r_[v[:8], 1.0].reshape(3, 3)
            r = [strip_y(Gm, tops), strip_y(Gm, bots) - v[8], 2.0 * (strip_y(Gm, front) - h)]
            if len(gap_x):                               # left-right from the white-key gaps
                r.append(_h_apply(np.linalg.inv(Gm), gap_img)[:, 0] - gap_x)
            else:                                        # first pass: black keys (approximate)
                r.append(_h_apply(np.linalg.inv(Gm), np.r_[tops, bots])[:, 0] - np.r_[bx[idx], bx[idx]])
            return np.concatenate(r)

        v0 = np.r_[(G / G[2, 2]).ravel()[:8], 0.62 * h if rnd == 0 else yb]
        sol = least_squares(resid, v0, loss="soft_l1", f_scale=1.0, x_scale="jac")
        G, yb = np.r_[sol.x[:8], 1.0].reshape(3, 3), float(sol.x[8])
        strip = cv2.warpPerspective(up, np.linalg.inv(G), (w, h), flags=cv2.INTER_LINEAR)
        sh = feats.measure(strip)
        # the B-C and E-F gaps have no black key: measured near the key backs too (rows
        # 0.08-0.34), they fix the keys' direction there, where the back corners are
        dn = feats._dark(strip, 0.08, 0.34, 9)
        nk = []
        for x in naked:
            s_, q_ = feats._shift(dn, x, 2)
            nk.append(s_ if q_ > 3 and abs(s_) < 11.5 else np.nan)
        nk = np.array(nk)
        if rnd == rounds:
            break
        m = ~np.isnan(sh[feats.nb:])
        mn = ~np.isnan(nk)
        gx = np.r_[feats.x[feats.nb:][m], naked[mn]]
        gy = np.r_[feats.y[feats.nb:][m], np.full(mn.sum(), 0.21 * h)]
        gap_img = _h_apply(G, np.c_[gx + np.r_[sh[feats.nb:][m], nk[mn]], gy])   # where they really are
        gap_x = gx
    gaps = sh.copy()
    gaps[:feats.nb] = np.nan                                       # judge by the gaps only
    blocks = feats.blocks(gaps)
    corners = _h_apply(G, _STRIP_QUAD(w, h))
    if orientation != "normal":
        Hh, Ww = img.shape[:2]
        flip = lambda q: np.c_[Ww - 1 - q[:, 0], Hh - 1 - q[:, 1]]
        corners, first = flip(corners), flip(first)
    worst = float(np.nanmax(np.abs(blocks))) if np.isfinite(blocks).any() else float("nan")
    info = {"black_keys": int(len(set(idx))), "octave_moved": int(octave_shift),
            "end_contrast": round(end_contrast, 1), "front_points": int(len(front)),
            "gaps_found": int(np.isfinite(sh[feats.nb:]).sum()), "gaps_total": int(2 * feats.ng),
            "back_gaps_found": int(np.isfinite(nk).sum()), "back_gaps_total": int(len(naked)),
            "black_key_end": round(yb / h, 3),
            "octave_offsets_wk": [None if not np.isfinite(b) else round(float(b), 3) for b in blocks],
            "worst_octave_wk": round(worst, 3)}
    info["ok"] = bool(info["black_keys"] >= 30 and info["gaps_found"] >= 60 and info["front_points"] >= 20
                      and worst <= 0.1 and end_contrast >= 100)
    return corners, first, info


def export_sky(cfg: Dict, out: Path, clips_per_setup: int = 5, per_chunk: int = 5, quality: int = 92,
               only: List[str] | None = None) -> List[Dict]:
    """SKY-Piano: one median picture per camera set-up (session x player) from clips spread
    over it, and the corners the detector finds there (``detect_corners``), for
    ``scripts/corner_tool.html`` -> ``out/frames/<set-up>.jpg`` + ``out/sessions.json``
    (``sky_sessions_v1``; the pictures that need a look come first) and
    ``out/detected_corners.json`` (corners_v1, every set-up the detector solved)."""
    import cv2

    from .metadata import SKY_ORIENTATIONS

    by_setup: Dict[str, List[Recording]] = defaultdict(list)
    for r in recordings_from_cfg(cfg):
        by_setup[r.session].append(r)
    if only:
        by_setup = {s: v for s, v in by_setup.items() if s in set(only)}
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows, found = [], {}
    for i, setup in enumerate(sorted(by_setup)):
        recs = sorted(by_setup[setup], key=lambda r: r.record_time)
        pick = sorted({int(round(x)) for x in np.linspace(0, len(recs) - 1, min(clips_per_setup, len(recs)))})
        img = session_background([video_path_for(cfg, recs[k]) for k in pick], per_chunk)
        cv2.imwrite(str(out / "frames" / f"{setup}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        ori = SKY_ORIENTATIONS[setup.split("_")[0]]
        try:
            corners, first, info = detect_corners(img, ori)
            found[setup] = corners
        except Exception as e:                       # the tool then starts from a plain box
            corners, first, info = None, None, {"ok": False, "error": repr(e)}
        rows.append({"session": setup, "subset": recs[0].subset, "splits": sorted({r.split for r in recs}),
                     "chunks": len(recs), "orientation": ori,
                     "official": None if corners is None else np.round(corners, 2).tolist(),
                     "first": None if first is None else np.round(first, 2).tolist(),
                     "detector": info, "image": f"frames/{setup}.jpg",
                     "frame_size": [int(img.shape[1]), int(img.shape[0])]})
        print(f"[{i + 1}/{len(by_setup)}] {setup}: {len(recs)} clips, median of {len(pick)} x {per_chunk} "
              f"frames; detector: {'OK' if info.get('ok') else 'LOOK AT IT'} {info}", flush=True)
    rows.sort(key=lambda r: (bool(r["detector"].get("ok")), r["session"]))
    for r in rows:
        r["group"] = 1 if r["detector"].get("ok") else 0
        r["group_label"] = "detector OK (still check)" if r["group"] else "needs a look"
    with open(out / "sessions.json", "w", encoding="utf-8") as f:
        json.dump({"format": "sky_sessions_v1",
                   "order": "A0 back, C8 back, C8 front, A0 front (native frame px)",
                   "start": "detector", "gap_rows": [list(r) for r in SKY_GAP_ROWS],
                   "sessions": rows}, f, indent=1)
    save_corners(out / "detected_corners.json", found, fmt="corners_v1",
                 source="pianovam_vision.corners detect (automatic, not checked)")
    print(f"{len(rows)} camera set-ups, detector OK on {sum(r['group'] for r in rows)} -> {out}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="one keyboard picture per session (R3) or camera set-up "
                                       "(SKY-Piano) + official / detected corners")
    ex.add_argument("--config", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--chunks_per_session", type=int, default=3)
    ex.add_argument("--frames_per_chunk", type=int, default=5)
    ex.add_argument("--quality", type=int, default=92)
    ex.add_argument("--clips_per_setup", type=int, default=5, help="SKY-Piano: clips per camera set-up")
    ex.add_argument("--sessions", nargs="*", default=None, help="only these (testing)")
    ex.add_argument("overrides", nargs="*")
    rf = sub.add_parser("refine", help="line the key pattern up along the whole keyboard")
    rf.add_argument("--frames", required=True, help="the folder written by export")
    rf.add_argument("--corners", required=True, help="hand-set corners (r3_corners_v1 / corners_v1)")
    rf.add_argument("--out", required=True)
    rf.add_argument("--keep", nargs="*", default=[], help="sessions to keep as set by hand")
    args = ap.parse_args()
    if args.cmd == "refine":
        refine(Path(args.frames).expanduser(), Path(args.corners), Path(args.out), args.keep)
        return
    cfg = load_config(args.config, args.overrides)
    if cfg["data"].get("format") == "skypiano":
        export_sky(cfg, Path(args.out).expanduser(), args.clips_per_setup, args.frames_per_chunk,
                   args.quality, args.sessions)
        return
    export(cfg, Path(args.out).expanduser(), args.chunks_per_session, args.frames_per_chunk,
           args.quality, args.sessions)


if __name__ == "__main__":
    main()
