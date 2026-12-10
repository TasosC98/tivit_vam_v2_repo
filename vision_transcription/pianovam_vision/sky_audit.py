"""SKY-Piano audit (SKY.md, phase A): what is in the downloaded copy, read-only, CPU only.

    python -m pianovam_vision.sky_audit --root /raid_storage/data_achatzigiannis/Sky_piano \
        --out results/sky_audit > results/sky_audit/audit.txt 2>&1

Needs no project config. Reads every performance clip (``data/P<id>/<task>/<piece>/r<n>/``)
and the whole takes (``data/P<id>/takes/<take>/``, MIDI only) and prints one short table
per question; ``<out>/clips.csv`` gets one row per clip.

0. release   which card version, which files (``metadata/videos.csv`` and
             ``fingering_human`` only exist from v0.3.16), the commit of the download
1. clips     clips per session / pianist / task and which files each has
2. video     fps, frame count, size, codec of top.mp4 (ffprobe, else OpenCV); video
             length minus MIDI end; usable minutes per pianist
3. MIDI      notes, pitch / velocity range, pedals, re-strikes, note-offs during the
             pedal (key release or pedal-extended?), and QUANTISATION: the v0.3.16 card
             says the 2024 sessions' note-ons were on a 125 ms grid before that version.
             ``R125`` = how strongly the onsets line up with ONE 125 ms grid (any phase):
             played timing gives ~0.1-0.3, a quantised file 1.0.
4. fingering rows vs MIDI notes; tiers per pianist; what L / R and the finger numbers
             mean (left hand lower? in a chord of one hand, does the higher key get the
             higher finger number?); the automatic labels vs ``fingering_human`` (v0.3.16+)
5. sync      ``metadata/videos.csv`` ``video_offset_s`` (MIDI time shown by the clip's first
             frame, v0.3.16+): per session, and the MIDI in CLIP time (clip time = MIDI time
             - offset): notes before the video starts / after it ends

Nothing is written outside ``--out``; no file of the dataset is changed.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

GRID_S = 0.125                 # the grid named on the v0.3.16 card
NEAR_GRID_S = 0.003            # "on the grid" = within 3 ms
CHORD_S = 0.030                # notes of one hand starting within 30 ms = one chord
VIDEOS = ("top.mp4", "left.mp4", "right.mp4", "right_low.mp4")
FINGERING = {"auto": "fingering", "imputed": "fingering_imputed", "human": "fingering_human"}
DEFAULT_EXCLUDE = ("221112",)  # top.mp4 is a fisheye room camera there (checked 2026-11-18)


# ----------------------------------------------------------------------------- helpers
def session_key(s: Any) -> str:
    """'2022-08-19', '20220819', '220819' -> '220819' (other names unchanged)."""
    d = re.sub(r"\D", "", str(s))
    return d[-6:] if len(d) >= 6 else str(s).strip()


def grid_stats(times: Iterable[float], period: float = GRID_S,
               tol: float = NEAR_GRID_S) -> Tuple[float, float]:
    """(R, fraction within ``tol`` of the best grid) of the DISTINCT times.

    R = length of the mean of exp(2 pi i t / period): 1 when every time sits on one grid
    of that period (whatever its phase), ~1/sqrt(n) for played timing. Chords are
    counted once (times rounded to 1 ms), so they cannot fake a grid.
    """
    t = np.unique(np.round(np.asarray(list(times), dtype=np.float64), 3))
    if len(t) < 4:
        return float("nan"), float("nan")
    z = np.exp(2j * np.pi * t / period).mean()
    c = np.angle(z) / (2 * np.pi) * period
    d = (t - c + period / 2) % period - period / 2
    return float(abs(z)), float(np.mean(np.abs(d) < tol))


def _rate(s: Optional[str]) -> float:
    if not s or s in ("0/0", "N/A"):
        return float("nan")
    a, _, b = str(s).partition("/")
    return float(a) / float(b) if b else float(a)


def probe_video(path: Path, ffprobe: Optional[str]) -> Dict[str, Any]:
    """fps, frames, size, codec, duration of one video (header only, no decoding)."""
    if ffprobe:
        cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=codec_name,codec_tag_string,profile,width,height,r_frame_rate,"
               "avg_frame_rate,nb_frames,duration:format=duration", "-of", "json", str(path)]
        try:
            j = json.loads(subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout)
            st = (j.get("streams") or [{}])[0]
            fps = _rate(st.get("avg_frame_rate"))
            dur = float(st.get("duration") or j.get("format", {}).get("duration") or "nan")
            n = int(st["nb_frames"]) if str(st.get("nb_frames", "")).isdigit() else \
                int(round(dur * fps)) if np.isfinite(dur * fps) else -1
            return {"fps": round(fps, 3), "r_fps": round(_rate(st.get("r_frame_rate")), 3),
                    "frames": n, "width": st.get("width"), "height": st.get("height"),
                    "codec": f"{st.get('codec_name')}/{st.get('codec_tag_string')}"
                             f"/{st.get('profile', '')}", "video_s": round(dur, 3)}
        except Exception as e:                       # fall back to OpenCV
            err = repr(e)[:120]
    else:
        err = ""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"video_error": f"cannot open {err}".strip()}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    codec = "".join(chr((cc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00") or "?"
    return {"fps": round(fps, 3), "r_fps": round(fps, 3), "frames": n, "width": w,
            "height": h, "codec": f"cv2:{codec}", "video_s": round(n / fps, 3) if fps else -1}


def midi_stats(path: Path) -> Tuple[Dict[str, Any], np.ndarray]:
    """Facts about one MIDI file; also its notes as rows (onset, offset, pitch, velocity),
    read exactly as training reads labels (``labels.read_midi``: pretty_midi)."""
    import mido
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(path))
    rows, ccs, pedal = [], Counter(), []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        rows += [(n.start, n.end, n.pitch, n.velocity) for n in inst.notes]
        for c in inst.control_changes:
            ccs[c.number] += 1
            if c.number == 64:
                pedal.append((c.time, c.value))
    notes = np.array(sorted(rows), dtype=np.float64).reshape(-1, 4)
    r_on, g_on = grid_stats(notes[:, 0])
    r_off, _ = grid_stats(notes[:, 1])
    out: Dict[str, Any] = {"notes": len(notes), "R125_on": r_on, "grid_on": g_on,
                           "R125_off": r_off}
    if len(notes):
        dur = notes[:, 1] - notes[:, 0]
        on_ms = np.round(notes[:, 0], 4)
        _, cnt = np.unique(on_ms, return_counts=True)
        out.update({
            "midi_end": round(float(notes[:, 1].max()), 3), "first_on": round(float(notes[0, 0]), 3),
            "pitch_min": int(notes[:, 2].min()), "pitch_max": int(notes[:, 2].max()),
            "out_of_88": int(((notes[:, 2] < 21) | (notes[:, 2] > 108)).sum()),
            "vel_min": int(notes[:, 3].min()), "vel_max": int(notes[:, 3].max()),
            "vel_distinct": int(len(np.unique(notes[:, 3]))),
            "dur_med_ms": round(float(np.median(dur)) * 1000, 1),
            "dur_lt33ms": round(float(np.mean(dur < 1 / 30)), 4),
            "dur_gt2s": round(float(np.mean(dur > 2.0)), 4),
            "same_onset": round(float(cnt[cnt > 1].sum() / len(notes)), 4),
        })
    # note-offs while the sustain pedal is down: ~0 if the file's note-offs were
    # pushed to the pedal release, clearly > 0 if they are key releases
    if pedal and len(notes):
        pt = np.array(pedal, dtype=np.float64)
        pt = pt[np.argsort(pt[:, 0], kind="stable")]
        k = np.searchsorted(pt[:, 0], notes[:, 1], side="right") - 1
        down = np.where(k >= 0, pt[np.maximum(k, 0), 1] >= 64, False)
        out["off_in_pedal"] = round(float(down.mean()), 4)
        out["pedal_down_frac"] = round(float(np.mean(pt[:, 1] >= 64)), 4)
    out["ccs"] = " ".join(f"{k}:{v}" for k, v in sorted(ccs.items()))
    # raw messages: re-strikes (note-on while that key is still down), timing base
    mf = mido.MidiFile(str(path))
    active: Counter = Counter()
    restrike = 0
    for msg in mido.merge_tracks(mf.tracks):
        if msg.type == "note_on" and msg.velocity > 0:
            restrike += active[(msg.channel, msg.note)] > 0
            active[(msg.channel, msg.note)] += 1
        elif msg.type in ("note_off", "note_on"):
            active[(msg.channel, msg.note)] = max(0, active[(msg.channel, msg.note)] - 1)
    _, tempi = pm.get_tempo_changes()
    out.update({"restrikes": restrike, "tracks": len(mf.tracks), "tpq": mf.ticks_per_beat,
                "tempi": " ".join(f"{t:g}" for t in np.unique(np.round(tempi, 3))[:4])})
    return out, notes


# ----------------------------------------------------------------------------- fingering
def read_table(path: Path) -> Tuple[List[str], List[List[str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return (rows[0], rows[1:]) if rows else ([], [])


def _col(header: Sequence[str], names: Sequence[str], contains: Sequence[str] = (),
         exclude: Sequence[str] = ()) -> Optional[int]:
    h = [c.strip().lower() for c in header]
    for n in names:
        if n in h:
            return h.index(n)
    for n in contains:
        for i, c in enumerate(h):
            if n in c and not any(e in c for e in exclude):
                return i
    return None


def fingering_columns(header: Sequence[str]) -> Dict[str, Optional[int]]:
    return {
        "onset": _col(header, ["onset", "onset_sec", "onset_s", "start"], ["onset"]),
        "pitch": _col(header, ["pitch", "midi_pitch", "note", "midi"], ["pitch"]),
        "hand": _col(header, ["hand"], ["hand"], ["cand", "conf", "prob"]),
        "finger": _col(header, ["finger"], ["finger"], ["cand", "conf", "prob"]),
        "tier": _col(header, ["tier"], ["tier"]),
        "conf": _col(header, ["confidence"], ["conf"]),
        "ambig": _col(header, ["ambiguity"], ["ambig"]),
    }


def norm_hand(v: str) -> str:
    s = v.strip().lower()
    if s in ("l", "left", "lh"):
        return "L"
    if s in ("r", "right", "rh"):
        return "R"
    return v.strip() or "?"


def norm_finger(v: str) -> Optional[int]:
    m = re.search(r"(\d)", v)
    return int(m.group(1)) if m else None


def fingering_stats(path: Path, notes: Optional[np.ndarray]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Row facts + the material of the semantics tests (aggregated over clips)."""
    header, rows = read_table(path)
    c = fingering_columns(header)
    ex: Dict[str, Any] = {"header": header, "cols": c, "tiers": Counter(), "hands": Counter(),
                          "fingers": Counter(), "chord": Counter(), "pitch": defaultdict(list)}
    out: Dict[str, Any] = {"f_rows": len(rows)}
    if c["onset"] is None or c["pitch"] is None:
        out["f_error"] = "no onset/pitch column"
        return out, ex
    on = np.array([float(r[c["onset"]]) for r in rows]) if rows else np.zeros(0)
    pi = np.array([int(float(r[c["pitch"]])) for r in rows]) if rows else np.zeros(0, int)
    hand = [norm_hand(r[c["hand"]]) if c["hand"] is not None else "?" for r in rows]
    fing = [norm_finger(r[c["finger"]]) if c["finger"] is not None else None for r in rows]
    tier = [r[c["tier"]].strip() if c["tier"] is not None else "?" for r in rows]
    ex["tiers"].update(tier)
    ex["hands"].update(hand)
    ex["fingers"].update(f"{h}{f}" for h, f in zip(hand, fing))
    for h, p in zip(hand, pi):
        ex["pitch"][h].append(int(p))
    # rows vs MIDI notes: same pitch, onset within 5 ms
    if notes is not None and len(notes) and len(rows):
        used = np.zeros(len(notes), bool)
        hit, lag = 0, []
        for o, p in zip(on, pi):
            idx = np.nonzero((notes[:, 2] == p) & ~used)[0]
            if len(idx):
                j = idx[np.argmin(np.abs(notes[idx, 0] - o))]
                if abs(notes[j, 0] - o) < 0.005:
                    used[j], hit = True, hit + 1
                    lag.append(notes[j, 0] - o)
        out.update({"f_match": round(hit / len(rows), 4), "midi_covered": round(used.mean(), 4),
                    "f_lag_ms": round(float(np.median(lag)) * 1000, 2) if lag else float("nan")})
    # chords of one hand: does the higher key get the higher finger number?
    order = np.argsort(on, kind="stable")
    for a_i, a in enumerate(order):
        for b in order[a_i + 1:]:
            if on[b] - on[a] > CHORD_S:
                break
            if hand[a] != hand[b] or hand[a] not in "LR" or fing[a] is None or fing[b] is None:
                continue
            dp, df = int(pi[b] - pi[a]), fing[b] - fing[a]
            if dp == 0 or df == 0:
                continue
            ab = "AB" if tier[a] in ("A", "B") and tier[b] in ("A", "B") else "any"
            ex["chord"][(hand[a], ab, "same" if (dp > 0) == (df > 0) else "opposite")] += 1
    return out, ex


def human_vs_auto(human: Path, auto: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Agreement of the automatic labels with the hand-labelled ones, per automatic tier.

    The card: the human file has "the same notes in the same order as fingering.csv";
    rows are paired by ``note_idx`` when both files have it, else by order (and must
    then be as many). A human row without hand L/R and finger 1-5 counts as unlabelled.
    """
    hh, hr = read_table(human)
    ah, ar = read_table(auto)
    hc, ac = fingering_columns(hh), fingering_columns(ah)
    hi, ai = _col(hh, ["note_idx"]), _col(ah, ["note_idx"])
    if hi is not None and ai is not None:
        amap = {r[ai]: r for r in ar}
        pairs = [(r, amap.get(r[hi])) for r in hr]
    elif len(hr) == len(ar):
        pairs = list(zip(hr, ar))
    else:
        raise ValueError(f"human {len(hr)} rows vs automatic {len(ar)}, no note_idx to pair them")
    cnt: Counter = Counter()
    for h, a in pairs:
        if a is None:
            cnt["no automatic row"] += 1
            continue
        if hc["pitch"] is not None and ac["pitch"] is not None and \
                int(float(h[hc["pitch"]])) != int(float(a[ac["pitch"]])):
            cnt["pitch differs"] += 1
        h_hand, h_f = norm_hand(h[hc["hand"]]), norm_finger(h[hc["finger"]])
        if h_hand not in ("L", "R") or h_f is None:
            cnt["human unlabelled"] += 1
            continue
        a_hand, a_f = norm_hand(a[ac["hand"]]), norm_finger(a[ac["finger"]])
        tier = a[ac["tier"]].strip() if ac["tier"] is not None else "?"
        g = "A+B" if tier in ("A", "B") else tier
        cnt[(g, "n")] += 1
        cnt[(g, "hand")] += a_hand == h_hand
        cnt[(g, "hand+finger")] += a_hand == h_hand and a_f == h_f
    n = sum(v for k, v in cnt.items() if isinstance(k, tuple) and k[1] == "n")
    hand = sum(v for k, v in cnt.items() if isinstance(k, tuple) and k[1] == "hand")
    hf = sum(v for k, v in cnt.items() if isinstance(k, tuple) and k[1] == "hand+finger")
    return ({"human_rows": len(hr), "human_labelled": n,
             "human_hand_agree": round(hand / n, 4) if n else float("nan"),
             "human_hf_agree": round(hf / n, 4) if n else float("nan")},
            {"cmp": cnt, "header": hh})


# ----------------------------------------------------------------------------- one clip
def audit_clip(job: Tuple[str, str, Optional[str]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    d, rel, ffprobe = Path(job[0]), job[1], job[2]
    row: Dict[str, Any] = {"clip": rel}
    for v in VIDEOS:
        row["has_" + v[:-4]] = int((d / v).exists())
    for f in ("midi.mid", "audio.wav", "hand.csv", "hand_suspect_mask.csv", "body.csv"):
        row["has_" + f.split(".")[0]] = int((d / f).exists() or (d / (f + ".gz")).exists())
    if row["has_top"]:
        row.update(probe_video(d / "top.mp4", ffprobe))
        row["top_mb"] = round((d / "top.mp4").stat().st_size / 1e6, 2)
    notes, extras = None, {}
    if row["has_midi"]:
        try:
            m, notes = midi_stats(d / "midi.mid")
            row.update(m)
        except Exception as e:
            row["midi_error"] = repr(e)[:160]
    if row.get("video_s") not in (None, -1) and "midi_end" in row:
        row["video_minus_midi"] = round(float(row["video_s"]) - float(row["midi_end"]), 3)
    paths = {}
    for kind, stem in FINGERING.items():
        p = next((d / f"{stem}{e}" for e in (".csv", ".csv.gz") if (d / f"{stem}{e}").exists()), None)
        row[f"has_{kind}"] = int(p is not None)
        paths[kind] = p
    if paths["auto"] is not None:
        try:
            f_out, ex = fingering_stats(paths["auto"], notes)
            row.update(f_out)
            extras["auto"] = ex
        except Exception as e:
            row["auto_error"] = repr(e)[:160]
    if paths["human"] is not None and paths["auto"] is not None:
        try:
            h_out, h_ex = human_vs_auto(paths["human"], paths["auto"])
            row.update(h_out)
            extras["human"] = h_ex
        except Exception as e:
            row["human_error"] = repr(e)[:160]
    return row, extras


def audit_take(job: Tuple[str, str, Optional[str]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    d, rel = Path(job[0]), job[1]
    row: Dict[str, Any] = {"take": rel}
    try:
        m, _ = midi_stats(d / "midi.mid")
        row.update({k: m.get(k) for k in ("notes", "R125_on", "grid_on", "R125_off")})
    except Exception as e:
        row["midi_error"] = repr(e)[:160]
    return row, {}


# ----------------------------------------------------------------------------- discovery
def find_dirs(root: Path, perf_paths: Iterable[str] = ()) -> Tuple[List[Path], List[Path]]:
    """(performance clip folders, take folders) under ``root/data``.

    A performance is a folder outside ``takes/`` with a MIDI or video file, or ANY folder
    that ``performances.csv`` names (the 2024-05-23 free pieces are whole takes:
    ``data/P08/takes/240523_...``); the other take folders with a MIDI are takes.
    """
    data = root / "data"
    clips, takes = set(), set()
    for name in ("midi.mid",) + VIDEOS:
        for p in data.rglob(name):
            parts = p.parent.relative_to(data).parts
            (takes if "takes" in parts else clips).add(p.parent)
    clips |= {data / k for k in perf_paths if (data / k).is_dir()}
    takes = {t for t in takes - clips if (t / "midi.mid").exists()}
    return sorted(clips), sorted(takes)


def _key(path: str) -> str:
    s = str(path).strip().replace("\\", "/").strip("/")
    s = s[2:] if s.startswith("./") else s
    return s[5:] if s.startswith("data/") else s


def load_performances(root: Path) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
    p = root / "metadata" / "performances.csv"
    if not p.exists():
        return {}, []
    with open(p, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        cols = rd.fieldnames or []
    pc = next((c for c in cols if c.lower() == "path"), next((c for c in cols if "path" in c.lower()), None))
    return ({_key(r[pc]): r for r in rows} if pc else {}), cols


def load_videos(root: Path) -> Tuple[Dict[str, Dict[str, Tuple[Optional[float], str]]], List[str]]:
    """``metadata/videos.csv`` (v0.3.16+) -> {clip folder: {view: (video_offset_s or None,
    method)}}; the folder key is the one of ``performances.csv`` (no ``data/``)."""
    p = root / "metadata" / "videos.csv"
    if not p.exists():
        return {}, []
    with open(p, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        rows, cols = list(rd), rd.fieldnames or []
    pc = next((c for c in cols if c.lower() == "path"), next((c for c in cols if "path" in c.lower()), None))
    oc = next((c for c in cols if "offset" in c.lower()), None)
    vc = next((c for c in cols if c.lower() == "view"), None)
    mc = next((c for c in cols if c.lower() == "method"), None)
    out: Dict[str, Dict[str, Tuple[Optional[float], str]]] = defaultdict(dict)
    for r in rows:
        k = _key(r.get(pc, "")) if pc else ""
        folder, name = k.rsplit("/", 1) if k.lower().endswith(".mp4") else (k, "")
        view = (r.get(vc) or "").strip() if vc else ""
        # v0.3.16 writes 'Top', 'Left', 'Right', 'RightLow'; keys here are file stems
        view = (view or (name[:-4] if name else "?")).lower().replace("rightlow", "right_low")
        raw = (r.get(oc) or "").strip() if oc else ""
        try:
            off = float(raw) if raw else None
        except ValueError:
            off = None
        out[folder][view] = (off if off is None or np.isfinite(off) else None,
                             (r.get(mc) or "").strip() if mc else "")
    return dict(out), cols


# ----------------------------------------------------------------------------- report
def _med(v: Iterable[Any]) -> float:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    return float(np.median(a)) if len(a) else float("nan")


def _q(v: Sequence[float], fmt: str = "{:.2f}") -> str:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if not len(a):
        return "-"
    return "/".join(fmt.format(x) for x in (a.min(), np.median(a), a.max()))


def section_release(root: Path) -> None:
    print("=== 0. release ===")
    print("top level:", " ".join(sorted(p.name + ("/" if p.is_dir() else "") for p in root.iterdir())))
    card = root / "README.md"
    if card.exists():
        lines = [ln.strip() for ln in card.read_text(encoding="utf-8", errors="replace").splitlines()]
        hits = [ln for ln in lines if re.search(r"(?i)\bversion\b|\bv?0\.\d+\.\d+\b|quantiz|video_offset", ln)]
        print(f"README.md: {len(lines)} lines; version / quantisation / offset lines:")
        for ln in hits[:15]:
            print("   ", ln[:170])
    else:
        print("README.md (dataset card): not in the copy")
    meta = root / "metadata"
    if meta.is_dir():
        print("metadata/:", " ".join(f"{p.name}({p.stat().st_size // 1024} KB)" for p in sorted(meta.iterdir())))
    shas = Counter()
    for m in (root / ".cache" / "huggingface").rglob("*.metadata") if (root / ".cache").is_dir() else []:
        first = m.read_text(errors="replace").splitlines()[:1]
        shas[first[0][:12] if first else "?"] += 1
    print("download commits (.cache/huggingface):", dict(shas) or "none found")
    print("metadata/videos.csv (video_offset_s, v0.3.16+):", "PRESENT" if (meta / "videos.csv").exists() else "missing")


def report(root: Path, rows: List[Dict], extras: List[Dict], takes: List[Dict],
           perf: Dict[str, Dict[str, str]], perf_cols: List[str], exclude: Sequence[str],
           videos: Optional[Dict[str, Dict[str, Tuple[Optional[float], str]]]] = None,
           video_cols: Sequence[str] = ()) -> None:
    print(f"\n=== 1. clips ({len(rows)} performance folders, {len(takes)} takes with MIDI) ===")
    print("performances.csv columns:", ", ".join(perf_cols) or "file missing")
    scol = next((c for c in perf_cols if c.lower() == "session"), None)
    pcol = next((c for c in perf_cols if c.lower() in ("participant_id", "participant")), None)
    no_meta = 0
    for r in rows:
        m = perf.get(r["clip"]) or {}
        parts = r["clip"].split("/")
        pid = m.get(pcol, "") if pcol else ""
        r["pianist"] = f"P{int(pid):02d}" if pid.strip().isdigit() else parts[0]
        r["task"] = m.get("task") or (parts[1] if len(parts) > 1 else "?")
        r["piece"] = m.get("piece_id") or (parts[2] if len(parts) > 3 else "")
        r["session"] = session_key(m[scol]) if scol and m.get(scol) else "?"
        no_meta += not m
        off = (videos or {}).get(r["clip"], {}).get("top", (None, ""))
        r["video_offset_s"], r["offset_method"] = off
        if off[0] is not None and "midi_end" in r:
            r["first_on_clip"] = round(float(r["first_on"]) - off[0], 3)
            if r.get("video_s") not in (None, -1):
                r["video_minus_midi_clip"] = round(float(r["video_s"]) - (float(r["midi_end"]) - off[0]), 3)
        r["usable"] = int(r["session"] not in exclude and bool(r["has_top"]) and bool(r["has_midi"]))
    if no_meta:
        print(f"!! {no_meta} clip folders have no row in performances.csv (session '?')")
    lost = sorted(set(perf) - {r["clip"] for r in rows})
    if lost:
        print(f"!! {len(lost)} performances.csv rows have no folder on disk, e.g. {lost[:3]}")
    by_s = defaultdict(list)
    for r in rows:
        by_s[r["session"]].append(r)
    print(f"{'session':8} {'pianists':34} {'clips':>5} {'top':>4} {'midi':>4} {'fing':>4} "
          f"{'human':>5} {'hand.csv':>8}  tasks")
    for s in sorted(by_s):
        rs = by_s[s]
        tasks = Counter(r["task"] for r in rs)
        print(f"{s:8} {' '.join(sorted({str(r['pianist']) for r in rs})):34} {len(rs):5d} "
              f"{sum(r['has_top'] for r in rs):4d} {sum(r['has_midi'] for r in rs):4d} "
              f"{sum(r['has_auto'] for r in rs):4d} {sum(r['has_human'] for r in rs):5d} "
              f"{sum(r['has_hand'] for r in rs):8d}  " + " ".join(f"{k}:{v}" for k, v in sorted(tasks.items())))
    print(f"excluded sessions: {', '.join(exclude)}; usable clips (top + MIDI, not excluded): "
          f"{sum(r['usable'] for r in rows)}")

    print("\n=== 2. video (top.mp4) ===")
    print(f"{'session':8} {'clips':>5} {'fps (avg)':22} {'r_fps':16} {'size':16} {'codec':28} "
          f"{'minutes':>7}  video-MIDI end s (min/med/max)  MIDI past video")
    for s in sorted(by_s):
        rs = [r for r in by_s[s] if r["has_top"] and "fps" in r]
        if not rs:
            continue
        late = sum(1 for r in rs if r.get("video_minus_midi", 0) < -0.05)
        sizes = Counter("{}x{}".format(r.get("width"), r.get("height")) for r in rs)
        print(f"{s:8} {len(rs):5d} {str(dict(Counter(r['fps'] for r in rs)))[:22]:22} "
              f"{str(dict(Counter(r['r_fps'] for r in rs)))[:16]:16} "
              f"{str(dict(sizes))[:16]:16} "
              f"{str(dict(Counter(r['codec'] for r in rs)))[:28]:28} "
              f"{sum(float(r['video_s']) for r in rs) / 60:7.1f}  "
              f"{_q([r.get('video_minus_midi') for r in rs]):30}  {late}")
    errs = [r["clip"] for r in rows if r.get("video_error")]
    if errs:
        print(f"!! {len(errs)} top.mp4 could not be opened, e.g. {errs[:3]}")
    print("top.mp4 size: Mbit/s per session (min/med/max):", "; ".join(
        f"{s} " + _q([r["top_mb"] * 8 / float(r["video_s"]) for r in by_s[s]
                      if r.get("top_mb") and float(r.get("video_s", 0) or 0) > 0])
        for s in sorted(by_s) if any(r.get("top_mb") for r in by_s[s])))
    print("usable minutes of top video per pianist (by task):")
    mins = defaultdict(Counter)
    for r in rows:
        if r["usable"] and r.get("video_s", -1) > 0:
            mins[r["pianist"]][r["task"]] += float(r["video_s"]) / 60
    for p in sorted(mins):
        tot = sum(mins[p].values())
        n = sum(1 for r in rows if r["usable"] and r["pianist"] == p)
        print(f"  {p:5} {tot:6.1f} min, {n:4d} clips  " + " ".join(f"{k}:{v:.1f}" for k, v in sorted(mins[p].items())))
    print(f"  total {sum(sum(c.values()) for c in mins.values()):.1f} min")

    print("\n=== 3. MIDI ===")
    print(f"{'session':8} {'clips':>5} {'notes':>7} {'R125 on (min/med/max)':22} {'>0.9':>5} "
          f"{'on grid':>7} {'R125 off':>8} {'same on':>7} {'restrk':>6} {'off in ped':>10} "
          f"{'pitch':>7} {'vel':>7} {'dur med ms':>10}")
    for s in sorted(by_s):
        rs = [r for r in by_s[s] if r.get("notes")]
        if not rs:
            continue
        r_on = [r["R125_on"] for r in rs]
        print(f"{s:8} {len(rs):5d} {sum(r['notes'] for r in rs):7d} {_q(r_on):22} "
              f"{sum(1 for x in r_on if x > 0.9):5d} {_med([r['grid_on'] for r in rs]):7.2f} "
              f"{_med([r['R125_off'] for r in rs]):8.2f} {np.median([r['same_onset'] for r in rs]):7.2f} "
              f"{sum(r['restrikes'] for r in rs):6d} "
              f"{_med([r.get('off_in_pedal', np.nan) for r in rs]):10.2f} "
              f"{min(r['pitch_min'] for r in rs):3d}-{max(r['pitch_max'] for r in rs):3d} "
              f"{min(r['vel_min'] for r in rs):3d}-{max(r['vel_max'] for r in rs):3d} "
              f"{np.median([r['dur_med_ms'] for r in rs]):10.0f}")
    print("controllers seen (number:events, summed):",
          dict(sum((Counter({int(k): int(v) for k, v in (x.split(':') for x in r.get('ccs', '').split())})
                    for r in rows), Counter())))
    print("ticks/beat:", dict(Counter(r.get("tpq") for r in rows if r.get("notes"))),
          " tempi:", dict(Counter(r.get("tempi") for r in rows if r.get("notes")).most_common(4)))
    bad = [r["clip"] for r in rows if r.get("midi_error")]
    if bad:
        print(f"!! {len(bad)} MIDI files failed, e.g. {bad[:3]}")
    if takes:
        by_t = defaultdict(list)
        for t in takes:
            name = t["take"].split("/")[-1]
            by_t[session_key(name.split("_")[0])].append(t)
        print("takes (whole recordings): session, takes, R125 on (min/med/max)")
        for s in sorted(by_t):
            print(f"  {s:8} {len(by_t[s]):4d}  {_q([t.get('R125_on') for t in by_t[s]])}")
    # a session is quantised when most of its clips are; one clip can sit on the grid by
    # itself (an exercise played to a metronome at 120 bpm puts sixteenths 125 ms apart)
    quant, single = [], []
    for s in sorted(by_s):
        hi = [r for r in by_s[s] if (r.get("R125_on") or 0) > 0.9]
        if by_s[s] and len(hi) > 0.5 * len(by_s[s]):
            quant.append(s)
        else:
            single += [f"{r['clip']} ({r['R125_on']:.2f}, {r['notes']} notes)" for r in hi]
    print("VERDICT quantisation:", ("onsets on a 125 ms grid in sessions " + ", ".join(quant) +
                                    " -> re-download those MIDI before any onset scoring") if quant
          else "no session has onsets on a 125 ms grid")
    if single:
        print("  single clips with R125 > 0.9 in played sessions (look at them):", "; ".join(single))

    print("\n=== 4. fingering ===")
    auto = [(r, e["auto"]) for r, e in zip(rows, extras) if "auto" in e]
    if not auto:
        print("no fingering files read")
    else:
        h = auto[0][1]["header"]
        print("columns:", ", ".join(h))
        print("used:", {k: (h[v] if v is not None else None) for k, v in auto[0][1]["cols"].items()})
        f_match = [r.get("f_match") for r, _ in auto]
        cov = [r.get("midi_covered") for r, _ in auto]
        print(f"{len(auto)} files; rows matched to a MIDI note (same pitch, onset < 5 ms) per file "
              f"min/med/max {_q(f_match)}; MIDI notes with a row {_q(cov)}; "
              f"median onset lag MIDI-row {_q([r.get('f_lag_ms') for r, _ in auto], '{:.1f}')} ms")
        print(f"{'pianist':7} {'session':8} {'files':>5} {'rows':>7}  tiers                         hands")
        grp = defaultdict(lambda: [0, 0, Counter(), Counter()])
        for r, e in auto:
            g = grp[(r["pianist"], r["session"])]
            g[0] += 1
            g[1] += r.get("f_rows", 0)
            g[2].update(e["tiers"])
            g[3].update(e["hands"])
        for (p, s), (n, k, t, hh) in sorted(grp.items()):
            ts = " ".join(f"{a}:{b} ({100 * b / max(k, 1):.0f}%)" for a, b in sorted(t.items()))
            print(f"{p:7} {s:8} {n:5d} {k:7d}  {ts:30} {dict(hh)}")
        fing = sum((e["fingers"] for _, e in auto), Counter())
        print("hand+finger values:", dict(sorted(fing.items())))
        pitch = defaultdict(list)
        for _, e in auto:
            for k, v in e["pitch"].items():
                pitch[k] += v
        for k in sorted(pitch):
            a = np.asarray(pitch[k])
            print(f"  hand {k}: {len(a)} notes, median pitch {np.median(a):.0f}, below C4 (60) {np.mean(a < 60):.1%}")
        lower = [(np.mean(e["pitch"]["L"]) < np.mean(e["pitch"]["R"])) for _, e in auto
                 if len(e["pitch"].get("L", [])) >= 5 and len(e["pitch"].get("R", [])) >= 5]
        print(f"  files with both hands (>= 5 notes each): left hand lower on average in "
              f"{sum(lower)}/{len(lower)}")
        ch = sum((e["chord"] for _, e in auto), Counter())
        print("finger numbering, chords of one hand (pairs where the HIGHER key has the HIGHER finger "
              "number = same; 1 = thumb predicts R: same, L: opposite):")
        for hand in "LR":
            for ab in ("AB", "any"):
                s_, o_ = ch[(hand, ab, "same")], ch[(hand, ab, "opposite")]
                if s_ + o_:
                    print(f"  {hand} tiers {'A+B' if ab == 'AB' else 'mixed/C'}: same {s_}, opposite {o_} "
                          f"({s_ / (s_ + o_):.1%} same)")
    hum = [(r, e["human"]) for r, e in zip(rows, extras) if "human" in e]
    herr = [r["clip"] for r in rows if r.get("human_error")]
    print(f"human fingering files: {len(hum)}" + (" -> " + ", ".join(r["clip"] for r, _ in hum) if hum else "")
          + (f"; FAILED to read {herr}: {[r['human_error'] for r in rows if r.get('human_error')]}" if herr else ""))
    if hum:
        print("  human columns:", ", ".join(hum[0][1]["header"]))
        for r, e in hum:
            print(f"  {r['clip']}: {r['human_labelled']} of {r['human_rows']} notes labelled; automatic "
                  f"labels agree: hand {r['human_hand_agree']:.1%}, hand+finger {r['human_hf_agree']:.1%}")
        tot = sum((e["cmp"] for _, e in hum), Counter())
        for g in sorted({k[0] for k in tot if isinstance(k, tuple)}):
            n = tot[(g, "n")]
            print(f"  automatic tier {g:4}: {n:5d} notes, hand {tot[(g, 'hand')] / n:.1%}, "
                  f"hand+finger {tot[(g, 'hand+finger')] / n:.1%}")
        other = {k: v for k, v in tot.items() if not isinstance(k, tuple)}
        if other:
            print("  ", other)

    print("\n=== 5. sync ===")
    if not videos:
        print("metadata/videos.csv missing (it arrives with v0.3.16): no video_offset_s in this copy")
        return
    views = Counter(v for d in videos.values() for v in d)
    print("videos.csv columns:", ", ".join(video_cols), "| views:", dict(views))
    print(f"{'session':8} {'top clips':>9} {'offset':>6} {'offset s (min/med/max)':26} methods; "
          "in CLIP time: first note s (min/med/max), notes before 0, video - last note end s "
          "(min/med/max), notes after the end")
    for s in sorted(by_s):
        rs = [r for r in by_s[s] if r["has_top"]]
        if not rs:
            continue
        have = [r for r in rs if r.get("video_offset_s") is not None]
        meth = Counter(r.get("offset_method") or "-" for r in rs)
        print(f"{s:8} {len(rs):9d} {len(have):6d} {_q([r['video_offset_s'] for r in have], '{:.3f}'):26} "
              f"{dict(meth)}; {_q([r.get('first_on_clip') for r in have])}, "
              f"{sum(1 for r in have if r.get('first_on_clip', 0) < 0)}, "
              f"{_q([r.get('video_minus_midi_clip') for r in have])}, "
              f"{sum(1 for r in have if r.get('video_minus_midi_clip', 0) < 0)}")
    no_off = [r["clip"] for r in rows if r["usable"] and r.get("video_offset_s") is None]
    print(f"usable clips WITHOUT video_offset_s: {len(no_off)}" + (f", e.g. {no_off[:4]}" if no_off else ""))


def write_csv(path: Path, rows: List[Dict]) -> None:
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="the SKY-Piano download (has data/ and metadata/)")
    ap.add_argument("--out", required=True, help="folder for clips.csv / takes.csv")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--exclude_sessions", nargs="*", default=list(DEFAULT_EXCLUDE))
    ap.add_argument("--no_ffprobe", action="store_true", help="use OpenCV for the video headers")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (testing)")
    a = ap.parse_args(argv)
    root, out = Path(a.root).expanduser(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ffprobe = None if a.no_ffprobe else shutil.which("ffprobe")
    section_release(root)
    print("video headers read with:", ffprobe or "OpenCV")
    perf, cols = load_performances(root)
    clips, takes = find_dirs(root, perf)
    if a.limit:
        clips = clips[:a.limit]
    data = root / "data"
    jobs = [(str(d), d.relative_to(data).as_posix(), ffprobe) for d in clips]
    tjobs = [(str(d), d.relative_to(data).as_posix(), None) for d in takes]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(audit_clip, jobs, chunksize=4))
            tres = list(ex.map(audit_take, tjobs, chunksize=2))
    else:
        res, tres = [audit_clip(j) for j in jobs], [audit_take(j) for j in tjobs]
    rows, extras = [r for r, _ in res], [e for _, e in res]
    videos, vcols = load_videos(root)
    report(root, rows, extras, [t for t, _ in tres], perf, cols, [session_key(s) for s in a.exclude_sessions],
           videos, vcols)
    write_csv(out / "clips.csv", rows)
    if tres:
        write_csv(out / "takes.csv", [t for t, _ in tres])
    print(f"\nper-clip table: {out / 'clips.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
