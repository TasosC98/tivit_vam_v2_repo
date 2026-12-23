"""Part 10 of the SKY jobs (SKY.md): KeyWise-H zero-shot on SKY-Piano, on a small fake SKY
tree (no GPU, torch, MediaPipe or data): the release's fingering read as labels on the
video's clock, the hand-tag convention chosen on non-test players only, every clip
evaluated with the rules (and stand-in hand models), the jitter level chosen on valid and
the pre-registered criterion computed on test; the landmark tool's names and 180-degree turn.

    cd vision_transcription && python -m pytest tests/test_sky_hands.py -q
"""
import csv
import gzip
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pianovam_vision import hands as H
from pianovam_vision import sky_hands as SH
from pianovam_vision.config import load_config

ROOT = Path(__file__).resolve().parents[1]
# path, participant, task, piece, round, session, video_offset_s
CLIPS = [("data/P01/technique1/a/r1", 1, "technique1", "a", 1, "220819", "0.500"),
         ("data/P03/graded/b/r1", 3, "graded", "b", 1, "240828", "-0.100"),
         ("data/P04/graded/c/r1", 4, "graded", "c", 1, "240828", "-0.100"),
         ("data/P05/free/d/r1", 5, "free", "d", 1, "240828", "-0.100")]
SPLITS = {"train": [1, 5], "valid": [3], "test": [4]}
NORMAL = [[200, 400], [1700, 400], [1700, 600], [200, 600]]     # A0 back, C8 back, C8 front, A0 front
ROT180 = [[1700, 600], [200, 600], [200, 400], [1700, 400]]     # the 240828 camera: A0 at the right
FPS = {"220819": 30.0, "240828": 59.94}
LEFT = {1: 55, 2: 53, 3: 52, 4: 50, 5: 48}                      # finger -> the key it rests on
RIGHT = {1: 72, 2: 74, 3: 76, 4: 77, 5: 79}
TIPS = {1: 4, 2: 8, 3: 12, 4: 16, 5: 20}                         # MediaPipe landmark of each fingertip


def _notes():
    """10 notes alternating hands, MIDI time; tiers A, B, C, A, ..."""
    out = []
    for i in range(10):
        hand, f = ("L", i % 5 + 1) if i % 2 == 0 else ("R", (i + 2) % 5 + 1)
        p = (LEFT if hand == "L" else RIGHT)[f]
        out.append((i, 0.3 + 0.5 * i, 0.3 + 0.5 * i + 0.3, p, hand, f, "ABC"[i % 3]))
    return out


def _write_table(path, header, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _hand_points(corners, fingers, wrist_key):
    """21 MediaPipe points (normalised to 1920 x 1080) with each fingertip on its key."""
    cx, _, _ = H.key_layout()
    to_px = np.linalg.inv(H.strip_homography(np.asarray(corners, np.float64)))
    wrist = H.apply_homography(to_px, np.array([[cx[wrist_key - 21], 1.4]]))[0]
    pts = [list(wrist / [1920, 1080]) + [0.0]] * 21
    for f, key in fingers.items():
        xy = H.apply_homography(to_px, np.array([[cx[key - 21], 0.8]]))[0]
        pts[TIPS[f]] = list(xy / [1920, 1080]) + [-0.01]
    return [[float(a) for a in p] for p in pts]


def _tree(tmp_path):
    root = tmp_path / "Sky_piano_v0316"
    (root / "metadata").mkdir(parents=True)
    with open(root / "metadata/performances.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "participant_id", "group", "task", "piece_id", "round", "session"])
        for path, pid, task, piece, rnd, ses, _ in CLIPS:
            w.writerow([path, pid, "professional", task, piece, rnd, ses])
    with open(root / "metadata/videos.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["release_path", "view", "video_offset_s", "method"])
        for path, *_, off in CLIPS:
            w.writerow([f"{path}/top.mp4", "Top", off, "audio"])
    corners = {"format": "corners_v1", "corners": {}}
    lm_dir = tmp_path / "sky_landmarks_v0316"
    lm_dir.mkdir()
    for path, pid, task, piece, rnd, ses, off in CLIPS:
        d = root / path
        d.mkdir(parents=True)
        group = f"{ses}_P{pid:02d}"
        c = ROT180 if ses == "240828" else NORMAL
        corners["corners"][group] = c
        notes = _notes()
        if pid == 5:          # no offset column: the offsets come from the MIDI
            import pretty_midi
            pm = pretty_midi.PrettyMIDI()
            inst = pretty_midi.Instrument(0)
            inst.notes += [pretty_midi.Note(velocity=64, pitch=p, start=a, end=b) for _, a, b, p, *_ in notes]
            pm.instruments.append(inst)
            pm.write(str(d / "midi.mid"))
            _write_table(d / "fingering.csv.gz", ["note_idx", "onset", "pitch", "velocity", "hand", "finger", "tier"],
                         [[i, a, p, 64, h, f, t] for i, a, b, p, h, f, t in notes])
        else:
            _write_table(d / "fingering.csv.gz",
                         ["note_idx", "onset", "offset", "pitch", "velocity", "hand", "finger", "tier", "confidence"],
                         [[i, a, b, p, 64, h, f, t, 0.9] for i, a, b, p, h, f, t in notes])
        if pid == 4:          # hand-labelled: note 0 has another finger than the automatic label
            _write_table(d / "fingering_human.csv.gz", ["note_idx", "onset", "pitch", "hand", "finger"],
                         [[i, a, p, h, (f % 5 + 1) if i == 0 else f] for i, a, b, p, h, f, t in notes])
        name = f"P{pid:02d}_{task}_{piece}_r{rnd}"
        left, right = _hand_points(c, LEFT, 52), _hand_points(c, RIGHT, 76)
        n = int(8 * FPS[ses])
        # MediaPipe's tags on a top view are MIRRORED: the pianist's left hand is tagged "Right"
        (lm_dir / f"{name}.json").write_text(json.dumps({str(k): {"Left": right, "Right": left} for k in range(n)}))
        (lm_dir / f"{name}.meta.json").write_text(json.dumps({"native_fps": FPS[ses], "size": [1920, 1080],
                                                             "frames": n, "rotate180": ses == "240828",
                                                             "present": {"Left": 1.0, "Right": 1.0},
                                                             "both_present": 1.0}))
    (tmp_path / "corners.json").write_text(json.dumps(corners))
    cfg = load_config(str(ROOT / "configs" / "sky_hands.yaml"))
    cfg["data"].update(root=str(root), sky_splits=SPLITS, sky_corners=str(tmp_path / "corners.json"))
    return cfg


# ------------------------------------------------------------------ labels
def test_labels_on_the_video_clock_with_tiers_human_labels_and_midi_offsets(tmp_path):
    pytest.importorskip("pretty_midi")
    from pianovam_vision.metadata import recordings_from_cfg

    cfg = _tree(tmp_path)
    by = {r.record_time: r for r in recordings_from_cfg(cfg)}
    notes, cls, tier, human = SH.sky_references(cfg, by["P04_graded_c_r1"])
    assert len(notes) == 10 and notes[0].onset == pytest.approx(0.4)          # MIDI 0.3 + 0.1 (offset -0.1)
    assert [H.class_hand(c) for c in cls[:2]] == ["L", "R"] and cls[0] == H.class_id("L", 1)
    assert list(tier[:4]) == [0, 1, 2, 0]
    assert human is not None and human[0] == H.class_id("L", 2) and (human[1:] == cls[1:]).all()
    notes, cls, tier, human = SH.sky_references(cfg, by["P01_technique1_a_r1"])
    assert len(notes) == 9 and human is None                                  # 0.3 - 0.5 < 0: left out
    notes, *_ = SH.sky_references(cfg, by["P05_free_d_r1"])                   # offsets from the MIDI
    assert notes[0].offset - notes[0].onset == pytest.approx(0.3, abs=0.01)


def test_human_rows_must_pair_with_the_automatic_ones():
    a = {"cls": np.array([1, 2]), "pitch": np.array([60, 62]), "note_idx": ["0", "1"]}
    h = {"cls": np.array([3]), "pitch": np.array([61]), "note_idx": ["1"]}
    with pytest.raises(ValueError, match="another pitch"):
        SH.human_labels(a, h, Path("x"))
    h["pitch"] = np.array([62])
    assert list(SH.human_labels(a, h, Path("x"))) == [H.IGNORE, 3]


# ------------------------------------------------------------------ tags
def test_tag_convention_is_chosen_per_session_on_non_test_players(tmp_path, capsys):
    pytest.importorskip("pretty_midi")
    cfg = _tree(tmp_path)
    out = tmp_path / "tags.json"
    SH.cmd_tags(cfg, out, ["train", "valid"])
    dec = json.loads(out.read_text())
    assert dec["swap"] == {"220819": True, "240828": True}                    # mirrored, as PianoVAM
    assert dec["agreement"]["240828"]["swapped"] == 1.0 and dec["agreement"]["240828"]["stored"] == 0.0
    assert dec["agreement"]["240828"]["notes"] == 2 * 7                       # P03 + P05, tiers A+B
    with pytest.raises(SystemExit, match="never chosen on test"):
        SH.cmd_tags(cfg, out, ["valid", "test"])


def test_unclear_tags_stop():
    with pytest.raises(SystemExit, match="only"):
        SH.choose_tags({"240828": {"stored": 50, "swapped": 60, "n": 100}})
    assert SH.choose_tags({"x": {"stored": 1, "swapped": 95, "n": 100}})["swap"] == {"x": True}
    with pytest.raises(SystemExit) as e:          # every session is named before stopping
        SH.choose_tags({"220819": {"stored": 17, "swapped": 26, "n": 100},
                        "240828": {"stored": 1, "swapped": 95, "n": 100}})
    assert "220819" in str(e.value) and "240828" in str(e.value) and "diagnose" in str(e.value)


def test_diagnosis_finds_how_the_landmarks_were_read_wrongly(tmp_path, capsys):
    pytest.importorskip("pretty_midi")
    from pianovam_vision.metadata import recordings_from_cfg

    cfg = _tree(tmp_path)
    rec = {r.record_time: r for r in recordings_from_cfg(cfg)}["P01_technique1_a_r1"]
    d = SH._diag_clip(cfg, rec, 30.0, 8)
    v = d["variants"]
    assert d["notes"] == 6 and d["after_end"] == 0 and d["native_fps"] == 30.0
    assert v["as read"]["near0"] == 1.0 and v["as read"]["best_shift"] == 0
    assert v["as read"]["seen"] == v["as read"]["other"] == 6               # tags mirrored, as PianoVAM
    # the fake hands sit almost mirror-symmetric and never move (so the fps readings cannot
    # differ here): a mirrored reading misses the outer keys (7 of 9 notes near) and flips the hands
    for wrong in ("mirror x", "turn 180"):
        assert v[wrong]["near0"] == pytest.approx(7 / 9) and v[wrong]["same"] > v[wrong]["other"], wrong
    # the landmarks mirrored left-right: now only the mirrored reading fits
    jp = H.skeleton_json_path(cfg, rec.record_time)
    raw = json.loads(jp.read_text())
    for fr in raw.values():
        for tag in fr:
            fr[tag] = [[1.0 - x, y, z] for x, y, z in fr[tag]]
    jp.write_text(json.dumps(raw))
    v = SH._diag_clip(cfg, rec, 30.0, 8)["variants"]
    assert v["mirror x"]["near0"] == 1.0 and v["as read"]["near0"] == pytest.approx(7 / 9)
    SH.cmd_diagnose(cfg, ["train", "valid"])
    out = capsys.readouterr().out
    assert "220819_P01" in out and "240828_P03" in out and "mirror x" in out
    with pytest.raises(SystemExit, match="training and valid"):
        SH.cmd_diagnose(cfg, ["valid", "test"])


def test_near_curve_counts_missing_hands_as_not_near():
    from pianovam_vision.labels import Note

    cx, _, _ = H.key_layout()
    pts = np.zeros((20, 2, 21, 3), np.float32)
    pts[:, 1, list(H.FINGERTIPS), 0], pts[:, 1, list(H.FINGERTIPS), 1] = cx[60 - 21], 0.8
    present = np.zeros((20, 2), bool)
    present[:9, 1] = True                                    # the right hand only in frames 0-8
    tr = H.SkeletonTrack(pts, present)
    notes = [Note(0.0, 0.1, 60, 64), Note(0.2, 0.3, 60, 64)]  # read at frames 1 and 7 (fps 30)
    # -6: frame -5 (before the video) and 1; 0: 1 and 7; +6: 7 and 13 (no hand)
    assert list(SH.near_curve(tr, notes, 30.0, [-6, 0, 6])) == [0.5, 1.0, 0.5]


def test_native_fps_auto_reads_the_clip_meta(tmp_path):
    pytest.importorskip("pretty_midi")
    from pianovam_vision.metadata import recordings_from_cfg

    cfg = _tree(tmp_path)
    r = {r.record_time: r for r in recordings_from_cfg(cfg)}["P03_graded_b_r1"]
    c = dict(cfg, hands=dict(cfg["hands"], swap_tags=True))
    assert H._skeleton_meta(c, r)["native_fps"] == pytest.approx(59.94)
    with pytest.raises(ValueError, match="swap_tags"):
        H._skeleton_meta(cfg, r)                                            # 'per_session' never read as true


# ------------------------------------------------------------------ evaluate + report
def _fake_hand_models(monkeypatch):
    """Stand-ins for the PianoVAM hand models (no torch): the automatic labels, with wrong
    fingers on the VALID player for jitter > 0; the names j<level>_s<seed>=..."""
    from pianovam_vision import hand_notes as HN

    monkeypatch.setitem(sys.modules, "torch", NS(cuda=NS(is_available=lambda: False)))

    def load(path, device):
        lv = float(Path(path).name.split("_")[0][2:])
        mcfg = {"labels": {"fps": 30.0}, "model": {},
                "hands": {"label_frames": 8, "swap_tags": True, "native_fps": 60, "native_size": [1920, 1080]},
                "hand_notes": {"features": "keyrel", "corner_jitter": lv, "chord_tol_s": 0.034}}
        return NS(level=lv), mcfg, None

    def predict(model, ns, device):
        y = ns.auto.copy()
        if model.level > 0 and ns.meta["record_time"].startswith("P03"):
            y = np.where(y >= 0, (y // 5) * 5 + (y % 5 + 1) % 5, y)          # wrong fingers on VALID only
        p = np.full((len(ns), 10), 0.01, np.float32)
        p[np.arange(len(ns))[y >= 0], y[y >= 0]] = 0.91
        return p, p

    monkeypatch.setattr(HN, "load_note_model", load)
    monkeypatch.setattr(HN, "predict_noteset", predict)
    return [f"j{lv}_s{s}=lv{lv}_s{s}.pt" for lv in (0.0, 0.005) for s in (1, 2)]


def test_evaluate_and_report_choose_the_level_on_valid_and_score_test(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pretty_midi")
    cfg = _tree(tmp_path)
    tags = tmp_path / "tags.json"
    SH.cmd_tags(cfg, tags, ["train", "valid"])
    models = _fake_hand_models(monkeypatch)
    out = tmp_path / "npz"
    SH.cmd_evaluate(cfg, tags, models, out, ["train", "valid", "test"])
    assert sorted(p.stem for p in out.glob("*.npz")) == ["P01_technique1_a_r1", "P03_graded_b_r1",
                                                         "P04_graded_c_r1", "P05_free_d_r1"]
    with np.load(out / "P04_graded_c_r1.npz") as z:
        assert {"p_seq__j0.0_s1", "p_frame__j0.005_s2", "s_ayf", "s_roi", "tier", "gt"} <= set(z.files)
    capsys.readouterr()
    SH.cmd_report(cfg, out)
    text = capsys.readouterr().out
    assert "-> chosen: jitter 0" in text                                     # the better level ON VALID
    last = dict(kv.split("=") for kv in text.strip().splitlines()[-1].split()[1:])
    assert last["chosen_level"] == "0" and float(last["test_hand"]) == 100.0 and float(last["test_hf"]) == 100.0
    assert "3. TEST, the 2,269 hand-labelled notes" in text
    with pytest.raises(SystemExit, match="corner_jitter"):                   # a name that lies about its level
        SH.cmd_evaluate(cfg, tags, ["j0.01_s1=lv0.005_s1.pt"], tmp_path / "npz2", ["test"])


def test_a_training_only_session_whose_landmarks_fail_is_left_out_with_its_reason(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pretty_midi")
    cfg = _tree(tmp_path)
    # SKY 220819: MediaPipe finds (almost) no hands; that session has training players only (P01 here)
    jp = H.skeleton_json_path(cfg, "P01_technique1_a_r1")
    jp.write_text(json.dumps({str(k): {"Left": None, "Right": None} for k in range(240)}))
    mp = jp.with_name("P01_technique1_a_r1.meta.json")
    mp.write_text(json.dumps(dict(json.loads(mp.read_text()), present={"Left": 0.0, "Right": 0.0}, both_present=0.0)))
    tags = tmp_path / "tags.json"
    SH.cmd_tags(cfg, tags, ["train", "valid"])
    dec = json.loads(tags.read_text())
    assert dec["swap"] == {"240828": True} and list(dec["left_out"]) == ["220819"]
    assert "no valid or test player" in capsys.readouterr().out
    assert "both hands on 0.0 %" in dec["left_out"]["220819"]
    out = tmp_path / "npz"
    SH.cmd_evaluate(cfg, tags, _fake_hand_models(monkeypatch), out, ["train", "valid", "test"])
    assert sorted(p.stem for p in out.glob("*.npz")) == ["P03_graded_b_r1", "P04_graded_c_r1", "P05_free_d_r1"]
    assert json.loads((out / "left_out.json").read_text())["220819"]["clips"] == 1
    capsys.readouterr()
    SH.cmd_report(cfg, out)
    text = capsys.readouterr().out
    assert "sessions scored: 240828" in text.splitlines()
    assert "LEFT OUT: session 220819, 1 clips" in text
    # a session with valid or test players is never left out: it stops everything
    with pytest.raises(SystemExit, match="valid or test players is not clear"):
        SH.choose_tags({"240828": {"stored": 17, "swapped": 26, "n": 100}}, ["240828"])
    assert SH.choose_tags({"220819": {"stored": 17, "swapped": 26, "n": 100},
                           "240828": {"stored": 1, "swapped": 95, "n": 100}}, ["240828"])["left_out"].keys() == {"220819"}


# ------------------------------------------------------------------ scripts/extract_landmarks.py
def test_landmark_tool_names_outputs_and_turns_upside_down_cameras_back(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    spec = importlib.util.spec_from_file_location("extract_landmarks", ROOT / "scripts" / "extract_landmarks.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)

    class Hands:                      # a stand-in for MediaPipe: one "hand" at the bright square's centre
        def __init__(self, **kw):
            pass

        def process(self, rgb):
            ys, xs = np.nonzero(rgb[..., 0] > 128)
            x, y = xs.mean(), ys.mean()
            lm = [NS(x=(x + 0.5) / rgb.shape[1], y=(y + 0.5) / rgb.shape[0], z=0.0)] * 21
            return NS(multi_hand_landmarks=[NS(landmark=lm)],
                      multi_handedness=[NS(classification=[NS(label="Left", score=0.9)])])

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "mediapipe", NS(solutions=NS(hands=NS(Hands=Hands)), __version__="fake"))
    video = tmp_path / "top.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48))
    for _ in range(3):
        img = np.zeros((48, 64, 3), np.uint8)
        img[9:15, 13:19] = 255                     # bright square around x 16 / 64, y 12 / 48
        w.write(img)
    w.release()
    pairs = tmp_path / "pairs.tsv"
    pairs.write_text(f"{video}\tP04_clip_r1\t180\n{video}\tP01_clip_r1\t0\n")
    got = E.read_pairs(str(pairs))
    assert got == [(str(video), "P04_clip_r1", True), (str(video), "P01_clip_r1", False)]
    res = E.run_extract(got, str(tmp_path / "lm"), workers=1)
    assert all("error" not in r for r in res)
    for name in ("P04_clip_r1", "P01_clip_r1"):                # named by clip, both back in stored coords
        raw = E.read_raw(str(tmp_path / "lm" / f"{name}.json"))
        assert raw[0, 0, 0, 0] == pytest.approx(16 / 64, abs=0.03) and raw[0, 0, 0, 1] == pytest.approx(12 / 48, abs=0.03)
    meta = json.loads((tmp_path / "lm" / "P04_clip_r1.meta.json").read_text())
    assert meta["rotate180"] is True and meta["name"] == "P04_clip_r1"
    pairs.write_text(f"{video}\tsame\n{video}\tsame\n")
    with pytest.raises(SystemExit, match="used twice"):
        E.read_pairs(str(pairs))


# ------------------------------------------------------------------ parts 11-13
def _zeroshot(tmp_path, monkeypatch):
    cfg = _tree(tmp_path)
    tags = tmp_path / "tags.json"
    SH.cmd_tags(cfg, tags, ["train", "valid"])
    models = _fake_hand_models(monkeypatch)
    zs = tmp_path / "zeroshot"
    SH.cmd_evaluate(cfg, tags, models, zs, ["train", "valid", "test"])
    return cfg, tags, models, zs


def test_robustness_damages_the_test_landmarks_and_reports_the_fixed_criterion(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pretty_midi")
    cfg, tags, models, zs = _zeroshot(tmp_path, monkeypatch)
    out = tmp_path / "robust"
    SH.cmd_robust(cfg, tags, models, out, [("drop", 0.5), ("swap", 0.2)], ["test"])
    assert sorted(p.name for p in out.iterdir()) == ["drop0.5", "swap0.2"]
    assert [p.stem for p in (out / "drop0.5").glob("*.npz")] == ["P04_graded_c_r1"]     # test clips only
    with np.load(out / "drop0.5" / "P04_graded_c_r1.npz") as z, np.load(zs / "P04_graded_c_r1.npz") as c:
        assert json.loads(str(z["meta"]))["perturbation"] == "drop:0.5"
        assert c["present"].all() and not z["present"].all()                           # hands removed
        assert np.array_equal(z["rows"], c["rows"]) and {"s_ayf", "p_seq__j0.0_s1"} <= set(z.files)
    with np.load(out / "swap0.2" / "P04_graded_c_r1.npz") as z2:                       # one fixed draw per clip
        SH.cmd_robust(cfg, tags, models, tmp_path / "again", [("swap", 0.2)], ["test"])
        with np.load(tmp_path / "again" / "swap0.2" / "P04_graded_c_r1.npz") as z3:
            assert np.array_equal(z2["s_ayf"], z3["s_ayf"])
    capsys.readouterr()
    SH.cmd_robust_report(cfg, out, zs)
    text = capsys.readouterr().out
    assert "clean" in text and "drop0.5" in text and "PRIMARY  drop0.5" in text and "PRIMARY  swap0.2" in text
    assert "(only 2 primary damages were run)" in text and text.strip().splitlines()[-1].startswith("SKR ")
    with pytest.raises(SystemExit, match="bad damage"):
        SH.parse_tests("blur:0.1")


def test_error_analysis_shows_which_label_each_method_follows(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pretty_midi")
    cfg, tags, models, zs = _zeroshot(tmp_path, monkeypatch)
    capsys.readouterr()
    SH.cmd_errors(cfg, zs, 0.0)
    text = capsys.readouterr().out
    assert "DIAGNOSIS ONLY" in text and "in a chord" in text and "black keys" in text
    # P04's note 0: the hand label has another finger; the stand-in model gives the automatic label
    assert "automatic label differs from the hand label: 1 of 10" in text
    assert "KeyWise-H  gives the hand label   0.0 %, the automatic label 100.0 %" in text


def test_lopo_trains_without_the_test_player_on_tiers_a_b_and_reports_on_the_same_notes(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pretty_midi")
    from pianovam_vision import hand_notes as HN

    cfg, tags, models, zs = _zeroshot(tmp_path, monkeypatch)
    seen = []

    def train(c, sets, seed, log, monitor=()):
        seen.append((c["hand_notes"]["init_from"], seed, [s.meta["record_time"] for s in sets],
                     [s.y.copy() for s in sets], c["hand_notes"]["lr"]))
        return NS(level=0.0, parameters=lambda: iter([NS(device="cpu")])), NS(to_dict=lambda: {})

    monkeypatch.setattr(HN, "train_model", train)
    monkeypatch.setattr(HN, "save_model", lambda path, *a, **k: Path(path).write_text("m"))
    init = tmp_path / "init"
    for s in (1, 2):
        (init / f"official_s{s}").mkdir(parents=True)
        (init / f"official_s{s}" / "model.pt").write_text("pianovam")
    players = ["P03", "P04", "P05"]
    runs, pred = tmp_path / "runs", tmp_path / "pred"
    SH.cmd_lopo(cfg, tags, "configs/hand_notes.yaml", [], "sky", runs, pred, [1, 2], players, None)
    SH.cmd_lopo(cfg, tags, "configs/hand_notes.yaml", ["hand_notes.lr=0.0003"], "skyft", runs, pred, [1, 2],
                players, str(init))
    assert len(seen) == 2 * 3 * 2 and (runs / "sky_p04_s2" / "DONE").exists()
    for init_from, seed, rts, ys, lr in seen:
        held = [p for p in players if not any(rt.startswith(p) for rt in rts)]
        assert len(held) == 1 and "P01_technique1_a_r1" in rts                     # the test player never trains
        assert init_from == ("" if lr == 0.001 else str(init / f"official_s{seed}" / "model.pt"))
        for y in ys:                                                               # tier C (every 3rd note) hidden
            assert (y == H.IGNORE).sum() >= len(y) // 3 - 1
    assert sorted(p.name for p in pred.iterdir()) == ["sky_s1", "sky_s2", "skyft_s1", "skyft_s2"]
    n = len(seen)
    SH.cmd_lopo(cfg, tags, "configs/hand_notes.yaml", [], "sky", runs, pred, [1, 2], players, None)
    assert len(seen) == n                                                          # done folds are not redone
    capsys.readouterr()
    monkeypatch.setattr(SH, "LOPO_PLAYERS", tuple(players))
    SH.cmd_lopo_report(cfg, zs, pred, ["sky", "skyft"], players)
    text = capsys.readouterr().out
    assert "fine-tuned on SKY (from PianoVAM), seq" in text and "zero-shot (PianoVAM, part 10), seq" in text
    assert "criterion (fixed before running" in text and "skyft - sky" in text
    assert text.strip().splitlines()[-1].startswith("SKL primary=skyft")
    f = pred / "sky_s1" / "P04_graded_c_r1.npz"                                    # predictions on other notes
    with np.load(f) as z:
        d = {k: z[k] for k in z.files}
    d["rows"] = d["rows"][::-1]
    np.savez_compressed(f, **d)
    with pytest.raises(SystemExit, match="other notes"):
        SH.cmd_lopo_report(cfg, zs, pred, ["sky", "skyft"], players)
