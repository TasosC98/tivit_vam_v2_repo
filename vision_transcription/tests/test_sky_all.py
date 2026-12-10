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
    assert kinds <= {"train", "eval", "cmd"}
    train = [p for p in jobs if p[0] == "train"]
    for p in train:                       # train <run> <arch> <config> <eval name> <target> ...
        assert (ROOT / p[3]).exists(), p
        assert p[5] == "full_f1"
    names = [p[1] for p in jobs] + [p[4] for p in train]
    assert len(names) == len(set(names)), "a name is used twice"
    # the paper's seeds; fine-tuning run k starts from PianoVAM run k
    ft = {p[1]: p for p in train if p[3] == "configs/sky_finetune.yaml"}
    assert set(ft) == {"sky_finetune_s2", "sky_finetune_s3"}
    for k, seed in (("2", "1235"), ("3", "1236")):
        p = ft[f"sky_finetune_s{k}"]
        assert f"train.seed={seed}" in p and f"train.init_from=runs/vam_full_s{k}/best.pt" in p
    scratch = sorted(p[1] for p in train if p[3] == "configs/sky.yaml" and p[2] == "tiled")
    assert scratch == ["sky_full", "sky_full_s2", "sky_full_s3"]
    # every evaluation scores SKY: the trainings use SKY configs, the zero-shot evals data=
    for p in jobs:
        if p[0] == "eval":
            assert "data=configs/sky.yaml" in p
    # the fine-tuning jobs come first (the key-shift check of SKE3 needs a SKY-trained model)
    assert train[0][1] == "sky_finetune_s2"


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
