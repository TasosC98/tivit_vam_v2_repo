"""SKY leave-one-player-out (LOPO; user, 2026-12-11): the fold configs are configs/sky.yaml
with only the split changed (and the SKE4 changes for _ft), the folds are the planned ones,
our loader and V2N's split overrides follow them, and part 7 of the job list runs every
recipe on every fold, pools them, and compares them after their inputs exist.

    cd vision_transcription && python -m pytest tests/test_sky_lopo.py -q
"""
from pathlib import Path

import pytest

from pianovam_vision.config import load_config

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ["p03", "p04", "p05", "p06", "p07"]
NEXT = {3: 4, 4: 5, 5: 6, 6: 7, 7: 3}           # valid = the next player (user, 2026-12-11)


def _cfg(name, ov=()):
    return load_config(str(ROOT / "configs" / name), list(ov))


def _without(cfg, data_keys=("sky_splits",), train_keys=("out_dir",)):
    c = {k: v for k, v in cfg.items()}
    c["data"] = {k: v for k, v in cfg["data"].items() if k not in data_keys}
    c["train"] = {k: v for k, v in cfg["train"].items() if k not in train_keys}
    return c


@pytest.mark.parametrize("f", FOLDS)
def test_fold_config_is_sky_with_only_the_split_changed(f):
    t = int(f[1:])
    sky, fold = _cfg("sky.yaml"), _cfg(f"sky_lopo_{f}.yaml")
    assert fold["data"]["sky_splits"] == {"test": [t], "valid": [NEXT[t]],
                                          "train": [p for p in range(1, 10) if p not in (t, NEXT[t])]}
    assert _without(fold) == _without(sky)
    assert fold["train"]["out_dir"] == f"runs/lopo_{f}"


@pytest.mark.parametrize("f", FOLDS)
def test_fold_finetune_config_is_the_fold_plus_the_ske4_changes(f):
    fold, ft = _cfg(f"sky_lopo_{f}.yaml"), _cfg(f"sky_lopo_{f}_ft.yaml")
    sky, sky_ft = _cfg("sky.yaml"), _cfg("sky_finetune.yaml")
    for sec in ft:
        if sec != "train":
            assert ft[sec] == fold[sec], sec
    changed = {k: v for k, v in ft["train"].items() if fold["train"].get(k) != v}
    want = {k: v for k, v in sky_ft["train"].items() if sky["train"].get(k) != v}
    assert set(changed) == set(want)
    assert {k: v for k, v in changed.items() if k != "out_dir"} == {k: v for k, v in want.items() if k != "out_dir"}
    assert changed["out_dir"] == f"runs/lopo_ft_{f}"


def test_every_player_is_test_once_and_valid_once():
    tests, valids = [], []
    for f in FOLDS:
        s = _cfg(f"sky_lopo_{f}.yaml")["data"]["sky_splits"]
        assert sorted(s["train"] + s["valid"] + s["test"]) == list(range(1, 10))   # all nine, no player twice
        tests += s["test"]
        valids += s["valid"]
    assert sorted(tests) == sorted(valids) == [3, 4, 5, 6, 7]


def test_loader_and_v2n_split_follow_the_fold(tmp_path):
    from pianovam_vision.metadata import recordings_from_cfg
    from pianovam_vision.sky_v2n import fold
    from test_sky import _tree

    root = _tree(tmp_path)
    ov = [f"data.root={root.as_posix()}"]
    recs = recordings_from_cfg(_cfg("sky_lopo_p03.yaml", ov))
    by = {r.record_time: r.split for r in recs}
    assert by["P03_graded_bach_minuet_g_r1"] == "test" and by["P04_graded_clementi_op36_no1_r1"] == "valid"
    assert by["P05_free_scriabin_sonata_no_2_r1"] == "train" and by["P01_technique2_arpeggio_fast_r1"] == "train"
    cfgp = str(ROOT / "configs" / "sky_lopo_p03.yaml")
    assert fold(cfgp, ov) == ["dataset.train.split=[P01,P05,P08]", "dataset.val.split=P04", "dataset.test.split=P03"]
    assert fold(cfgp, ov, predict_on="valid")[2] == "dataset.test.split=P04"
    with pytest.raises(SystemExit, match="ONE valid player"):       # the fake tree has no P06
        fold(str(ROOT / "configs" / "sky_lopo_p05.yaml"), ov)


# ------------------------------------------------------------------ part 7 of the job list
def _jobs():
    for line in (ROOT / "scripts" / "jobs_sky.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if p and not p[0].startswith("#"):
            yield p


def test_part7_runs_every_recipe_on_every_fold():
    jobs = list(_jobs())
    train = {p[4]: p for p in jobs if p[0] == "train"}
    for f in FOLDS:
        c, cf = f"configs/sky_lopo_{f}.yaml", f"configs/sky_lopo_{f}_ft.yaml"
        for ev, run, cfg, extra in (
                (f"SKL1_{f}", f"lopo_{f}_s1", c, ["train.seed=1234"]),
                (f"SKL1s2_{f}", f"lopo_{f}_s2", c, ["train.seed=1235"]),
                (f"SKL1s3_{f}", f"lopo_{f}_s3", c, ["train.seed=1236"]),
                (f"SKL4s2_{f}", f"lopo_ft_{f}_s2", cf, ["train.seed=1235", "train.init_from=runs/vam_full_s2/best.pt"]),
                (f"SKL4s3_{f}", f"lopo_ft_{f}_s3", cf, ["train.seed=1236", "train.init_from=runs/vam_full_s3/best.pt"])):
            p = train[ev]
            assert (p[1], p[2], p[3], p[5]) == (run, "tiled", cfg, "full_f1") and p[6:] == extra, p
        for ens in (f"SKL1ens_{f}", f"SKL1ens23_{f}", f"SKL4ens_{f}"):
            assert [p for p in jobs if p[0] == "eval" and p[1] == ens], ens
        for kind, name in (("zeroshot", f"SKLN3_{f}"), ("train", f"SKLN1_{f}")):
            p = [q for q in jobs if q[0] == "gcmd" and q[1] == name]
            assert len(p) == 1 and p[0][3:] == ["bash", "scripts/v2n_sky.sh", kind, name, c], p
    # the configs of part 7 are fold configs only
    for p in jobs:
        if p[0] in ("train", "eval") and p[1].startswith(("lopo_", "SKL")):
            cfg = p[3] if p[0] == "train" else p[2]
            assert cfg.startswith("configs/sky_lopo_p0"), p


def test_part7_pools_after_the_folds_and_compares_after_the_pools():
    jobs = list(_jobs())
    names = [p[1] for p in jobs]
    made = {}                                       # evaluation name -> index of the job that makes it
    for i, p in enumerate(jobs):
        made[p[4] if p[0] == "train" else p[1]] = i
    merges = {p[p.index("--out") + 1]: (i, p) for i, p in enumerate(jobs)
              if p[0] == "cmd" and "pianovam_vision.merge_folds" in p}
    recipes = ["SKL1", "SKL1s2", "SKL1s3", "SKL4s2", "SKL4s3", "SKL1ens", "SKL1ens23", "SKL4ens", "SKLN3", "SKLN1",
               # part 8 (SKY.md): the valid-calibrated variants, pooled the same way
               "SKL1c", "SKL1cs2", "SKL1cs3", "SKL4cs2", "SKL4cs3", "SKLN1c", "SKLN3b"]
    assert sorted(merges) == sorted(f"{r}_lopo" for r in recipes)
    for r in recipes:
        i, p = merges[f"{r}_lopo"]
        assert p[1] == f"{r}_lopo"
        folds = p[p.index("--folds") + 1].split(",")
        assert folds == [f"{r}_{f}" for f in FOLDS]
        assert all(made[x] < i for x in folds), r
    for i, p in enumerate(jobs):
        if p[0] == "cmd" and "paper/compare_runs.py" in p and any(x.endswith("_lopo") for x in p):
            sides = p[p.index("--a") + 1].split(",") + p[p.index("--b") + 1].split(",")
            assert all(s in merges and merges[s][0] < i for s in sides), p
    # every recipe's comparisons use all of its runs (no seed left out)
    a = {p[1]: p[p.index("--a") + 1] for p in jobs if p[0] == "cmd" and "paper/compare_runs.py" in p}
    assert a["SKL1_vs_SKLN1"] == "SKL1_lopo,SKL1s2_lopo,SKL1s3_lopo"
    assert a["SKL4_vs_SKLN1"] == "SKL4s2_lopo,SKL4s3_lopo"
    # order: all KeyWise trainings before the first V2N training (the KeyWise results come first)
    first_v2n = min(i for i, p in enumerate(jobs) if p[0] == "gcmd" and "train" in p and p[1].startswith("SKLN1"))
    last_kw = max(i for i, p in enumerate(jobs) if p[0] == "train" and p[1].startswith("lopo_"))
    assert last_kw < first_v2n and names.index("SKN1") < names.index("lopo_p03_s1")
