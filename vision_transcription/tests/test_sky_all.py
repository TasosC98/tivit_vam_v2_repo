"""The SKY runner (scripts/sky_all.sh) and its job list, without GPU, data or models.

    cd vision_transcription && python -m pytest tests/test_sky_all.py -q
    (on the PC run the shell test itself in Git Bash: bash tests/sky_all_test.sh)
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NEEDS_BASH = pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None,
                                reason="needs bash on Linux (PC: bash tests/sky_all_test.sh in Git Bash)")


@NEEDS_BASH
def test_runner_end_to_end_with_stub_jobs():
    r = subprocess.run(["bash", str(HERE / "sky_all_test.sh")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "ALL PASSED" in r.stdout, r.stdout[-4000:] + r.stderr[-2000:]


def _jobs():
    for line in (ROOT / "scripts" / "jobs_sky.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if p and not p[0].startswith("#"):
            yield p


def test_jobs_file_follows_the_plan():
    jobs = list(_jobs())
    kinds = {p[0] for p in jobs}
    assert kinds <= {"train", "eval", "cmd", "gcmd"}
    train = [p for p in jobs if p[0] == "train"]
    for p in train:                       # train <run> <arch> <config> <eval name> <target> ...
        assert (ROOT / p[3]).exists(), p
        assert p[5] == "full_f1"
    names = [p[1] for p in jobs] + [p[4] for p in train]
    assert len(names) == len(set(names)), "a name is used twice"
    runs = [p[1] for p in train]
    assert len(runs) == len(set(runs)), "two trainings write the same runs/<run>"
    # the paper's seeds; fine-tuning run k starts from PianoVAM run k
    ft = {p[1]: p for p in train if p[3] == "configs/sky_finetune.yaml"}
    assert set(ft) == {"sky_finetune_s2", "sky_finetune_s3"}
    for k, seed in (("2", "1235"), ("3", "1236")):
        p = ft[f"sky_finetune_s{k}"]
        assert f"train.seed={seed}" in p and f"train.init_from=runs/vam_full_s{k}/best.pt" in p
    scratch = sorted(p[1] for p in train if p[3] == "configs/sky.yaml" and p[2] == "tiled")
    assert scratch == ["sky_full", "sky_full_s2", "sky_full_s3"]
    # every evaluation scores SKY: the zero-shot evals with data=, the others with a SKY config
    for p in jobs:
        if p[0] == "eval":
            assert "data=configs/sky.yaml" in p or p[2].startswith("configs/sky"), p
    # the fine-tuning jobs come first (the key-shift check of SKE3 needs a SKY-trained model)
    assert train[0][1] == "sky_finetune_s2"


def test_ensembles_are_read_with_the_first_members_checkpoint():
    """ensemble_rolls copies the first member's meta.json: its evaluation must use that
    member's checkpoint and config with no data= / ov= (or the rolls are deleted and the
    first member alone is scored), come after the build, and be checked by --verify."""
    jobs = list(_jobs())
    names = [p[1] for p in jobs]
    by_eval = {p[4]: p for p in jobs if p[0] == "train"}        # eval name -> its training
    builds = [p for p in jobs if p[0] == "cmd" and "pianovam_vision.ensemble_rolls" in p and "--out" in p]
    assert builds
    for b in builds:
        out = b[b.index("--out") + 1]
        members = b[b.index("--members") + 1].split(",")
        assert len(members) >= 2 and all(m in by_eval for m in members), members
        first = by_eval[members[0]]
        ev = [p for p in jobs if p[0] == "eval" and p[1] == out]
        assert len(ev) == 1, out
        ev = ev[0]
        assert ev[2] == first[3] and ev[3] == f"runs/{first[1]}/best.pt", ev
        assert not any(k.startswith(("data=", "ov=", "rolls=", "from=", "timing=")) for k in ev[5:]), ev
        ver = [i for i, p in enumerate(jobs) if p[0] == "cmd" and "--verify" in p and p[-1] == out]
        assert len(ver) == 1 and names.index(b[1]) < names.index(out) < ver[0], out


def test_v2n_jobs_use_the_script_and_the_preregistered_runs():
    """Parts 6-7: every GPU command runs a stage that scripts/v2n_sky.sh has (the smoke runs
    in preflight_v2n_lopo.sh, before the runner); the V2N runs are scored before their
    comparisons, and the KeyWise side is ALL runs of SKE1 / SKE4."""
    import re

    jobs = list(_jobs())
    names = [p[1] for p in jobs]
    script = (ROOT / "scripts" / "v2n_sky.sh").read_text(encoding="utf-8")
    stages = set(re.findall(r"^  ([a-z]+)\)\s", script, flags=re.M))
    pre = (ROOT / "scripts" / "preflight_v2n_lopo.sh").read_text(encoding="utf-8")
    assert "v2n_sky.sh smoke >" in pre and "v2n_sky.sh smoke configs/sky_lopo_p03.yaml" in pre
    v2n = [p for p in jobs if p[0] == "gcmd"]
    assert [p[1] for p in v2n][:2] == ["SKN3", "SKN1"]
    assert {p[1] for p in v2n[2:]} == {f"SKLN{k}_p0{t}" for k in (1, 3) for t in range(3, 8)}
    for p in v2n:
        assert p[3:5] == ["bash", "scripts/v2n_sky.sh"] and p[5] in stages and p[5] != "smoke", p
        if p[5] in ("zeroshot", "train"):
            assert p[6] == p[1], p            # the stage writes results/<job name>_vs_baseline.csv
            assert p[7:] == [] or (len(p) == 8 and (ROOT / p[7]).exists()), p   # optional fold config
    evals = {p[4] for p in jobs if p[0] == "train"}
    for p in jobs:
        if p[0] == "cmd" and "--b" in p and p[p.index("--b") + 1] == "SKN1":
            a = p[p.index("--a") + 1].split(",")
            assert set(a) <= evals and names.index("SKN1") < names.index(p[1]), p
            same = {x for x in evals if x.split("_", 1)[1] == a[0].split("_", 1)[1]}
            assert set(a) == same, (a, same)  # every run of that recipe, no seed left out


def test_finetune_config_is_the_paper_recipe_with_e4_changes():
    from pianovam_vision.config import load_config

    sky = load_config(str(ROOT / "configs" / "sky.yaml"))
    ft = load_config(str(ROOT / "configs" / "sky_finetune.yaml"))
    for sec in ("model", "keyboard", "labels", "augment", "data", "decode"):
        if sec in sky:
            assert ft[sec] == sky[sec], sec
    t = {k: v for k, v in ft["train"].items() if sky["train"].get(k) != v}
    assert t == {"init_from": "runs/vam_full_s2/best.pt", "lr": 0.0002, "epochs": 12,
                 "warmup_frac": 0.05, "out_dir": "runs/sky_finetune"}
