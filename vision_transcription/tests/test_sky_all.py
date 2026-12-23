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
    stages = set(re.findall(r"^  ([a-z-]+)\)\s", script, flags=re.M))
    pre = (ROOT / "scripts" / "preflight_v2n_lopo.sh").read_text(encoding="utf-8")
    assert "v2n_sky.sh smoke >" in pre and "v2n_sky.sh smoke configs/sky_lopo_p03.yaml" in pre
    v2n = [p for p in jobs if p[0] == "gcmd" and p[3:5] == ["bash", "scripts/v2n_sky.sh"]]
    others = [p[1] for p in jobs if p[0] == "gcmd" and p not in v2n]
    assert all(n.startswith("SKH_") for n in others), others            # part 10 (hands) only
    assert [p[1] for p in v2n][:2] == ["SKN3", "SKN1"]
    folds = [f"_p0{t}" for t in range(3, 8)]
    assert {p[1] for p in v2n[2:]} == ({f"SKLN{k}{f}" for k in ("1", "3", "1c", "3b") for f in folds}
                                       | {"SKN1c", "SKN3b"})
    for p in v2n:
        assert p[3:5] == ["bash", "scripts/v2n_sky.sh"] and p[5] in stages and p[5] != "smoke", p
        assert p[6] == p[1], p                # the stage writes results/<job name>_vs_baseline.csv
        if p[5] in ("zeroshot", "train", "zeroshot-thr"):
            assert p[7:] == [] or (len(p) == 8 and (ROOT / p[7]).exists()), p   # optional fold config
        else:                                 # train-shift <name> <trained run> [fold config]
            assert p[5] == "train-shift", p
            base = [q for q in v2n if q[1] == p[7]]
            assert len(base) == 1 and base[0][5] == "train" and base[0][7:] == p[8:], p
            assert names.index(p[7]) < names.index(p[1]), p
    evals = {p[4] for p in jobs if p[0] == "train"}
    for p in jobs:
        if p[0] == "cmd" and "--b" in p and p[p.index("--b") + 1] == "SKN1":
            a = p[p.index("--a") + 1].split(",")
            assert set(a) <= evals and names.index("SKN1") < names.index(p[1]), p
            same = {x for x in evals if x.split("_", 1)[1] == a[0].split("_", 1)[1]}
            assert set(a) == same, (a, same)  # every run of that recipe, no seed left out


def test_part8_variants_reuse_the_outputs_of_their_run_and_cover_every_run():
    """Part 8 (SKY.md): every c evaluation re-decodes the SAVED outputs of one earlier
    evaluation with the same checkpoint and config (else calibrate would run the model again
    and delete those outputs), with KeyWise's timing calibration on SKE3c's grid; every run of
    SKE1 / SKE4 and of each LOPO recipe gets one, and the comparisons use all of them."""
    jobs = list(_jobs())
    names = [p[1] for p in jobs]
    src = {p[4]: (p[3], f"runs/{p[1]}/best.pt", p[1]) for p in jobs if p[0] == "train"}
    src.update({p[1]: (p[2], p[3], p[1]) for p in jobs if p[0] == "eval"})
    c_evals = [p for p in jobs if p[0] == "eval" and any(k.startswith("timing=") for k in p[5:])
               and not p[1].startswith("SKR3c")]
    for p in c_evals:
        rolls = [k[len("rolls="):] for k in p[5:] if k.startswith("rolls=")]
        assert len(rolls) == 1 and rolls[0] in src, p
        config, ckpt, job = src[rolls[0]]
        assert (p[2], p[3]) == (config, ckpt), p
        assert "timing=-0.10:0.10:0.01" in p and not any(k.startswith(("data=", "ov=", "from=")) for k in p[5:]), p
        assert names.index(job) < names.index(p[1]), p
        assert p[1] == rolls[0][:4] + "c" + rolls[0][4:], p      # SKE1s2_sky_full -> SKE1cs2_sky_full
    runs = {p[4] for p in jobs if p[0] == "train"}                # every KeyWise run has its c variant
    assert sorted(k for p in c_evals for k in p[5:] if k.startswith("rolls=")) == sorted(f"rolls={r}" for r in runs)
    n_cmp = 0
    for p in jobs:                            # comparisons: ALL c runs of a recipe (no seed left out)
        if p[0] != "cmd" or "paper/compare_runs.py" not in p:
            continue
        a = p[p.index("--a") + 1].split(",")
        b = p[p.index("--b") + 1].split(",")
        if a[0][4:5] != "c":
            continue
        n_cmp += 1
        family = {n for n in names if n[:5] == a[0][:5] and n.split("_", 1)[1] == a[0].split("_", 1)[1]}
        assert set(a) == family and all(names.index(x) < names.index(p[1]) for x in a), (p, family)
        if not b[0].startswith(("SKN", "SKLN")):              # c vs the same runs without it
            assert b == [x[:4] + x[5:] for x in a], p
        else:
            assert b in (["SKN1c"], ["SKLN1c_lopo"]), p
    assert n_cmp == 8


def test_part9_diagnoses_every_run_and_part10_runs_the_hand_test_in_order():
    """Part 9 (SKY.md): the threshold diagnosis covers EVERY KeyWise run (none picked), each
    with its own config and checkpoint, after its training; the summary comes last. Part 10:
    landmarks -> the two missing jitter levels -> tags -> evaluate -> report, through stages
    scripts/sky_hands.sh has; its four jitter levels are the PianoVAM suite's official runs or
    trained here with exactly that level."""
    import re

    jobs = list(_jobs())
    names = [p[1] for p in jobs]
    train = [p for p in jobs if p[0] == "train"]
    tg = {p[1]: p for p in jobs if p[0] == "cmd" and "pianovam_vision.testgrid" in p}
    runs = [p for p in tg.values() if p[p.index("pianovam_vision.testgrid") + 1] == "run"]
    assert sorted(p[p.index("--name") + 1] for p in runs) == sorted(t[4] for t in train)
    for t in train:
        p = tg[f"TG_{t[4]}"]
        assert p[p.index("--config") + 1] == t[3] and p[p.index("--checkpoint") + 1] == f"runs/{t[1]}/best.pt", p
        assert p[2] == f"results/diag/threshold_check/{t[4]}.txt"          # never the 11 Dec files
        assert names.index(t[1]) < names.index(p[1])
    assert all(names.index(n) < names.index("TG_summary") for n in tg if n != "TG_summary")
    assert names.index("SKL4c_vs_SKLN1c") < min(names.index(n) for n in tg)      # after part 8

    order = ["SKH_landmarks", "SKH_train_cj0025", "SKH_train_cj01", "SKH_tags", "SKH_eval", "SKH_report"]
    assert [n for n in names if n.startswith("SKH_")][:len(order)] == order
    assert names.index("TG_summary") < names.index("SKH_landmarks")
    by = {p[1]: p for p in jobs}
    script = (ROOT / "scripts" / "sky_hands.sh").read_text(encoding="utf-8")
    stages = set(re.findall(r"^  ([a-z-]+)\)\s", script, flags=re.M))
    for n, kind in (("SKH_landmarks", "cmd"), ("SKH_tags", "cmd"), ("SKH_eval", "gcmd"), ("SKH_report", "cmd")):
        p = by[n]
        assert p[0] == kind and p[3:5] == ["bash", "scripts/sky_hands.sh"] and p[5] in stages, p
    models = re.findall(r'"j([0-9.]+)=(runs/hn/[a-z0-9_]+)"', script)
    assert [float(m[0]) for m in models] == [0.0, 0.0025, 0.005, 0.01]
    trained = {p[p.index("--out") + 1]: p for p in jobs if p[1].startswith("SKH_train")}
    suite = (ROOT / "scripts" / "jobs_hands_suite.txt").read_text(encoding="utf-8")
    for lv, d in models:
        if d in trained:
            p = trained[d]
            assert p[0] == "gcmd" and p[p.index("--scheme") + 1] == "official" and p[p.index("--seeds") + 1] == "1,2,3"
            assert f"hand_notes.corner_jitter={lv}" in p and p[p.index("--config") + 1] == "configs/hand_notes.yaml"
        else:                         # the suite's own official runs, 3 seeds, with this level
            run = d.split("/")[-1]
            line = re.search(rf"^{run}\s+official\s+1,2,3(.*)$", suite, flags=re.M)
            assert line, run
            assert (float(lv) == 0 and "corner_jitter" not in line.group(1)) or \
                f"hand_notes.corner_jitter={lv}" in line.group(1), (run, line.group(0))


def test_v2n_setup_installs_what_v2ns_code_needs(tmp_path):
    """V2N's requirements.txt pins almost nothing; the newest releases broke its code twice
    (transformers 5.2 removed warmup_ratio; the archived albumentations has no telemetry
    argument). Setup must install exactly V2N's list with those three lines changed, remove the
    archived package before AlbumentationsX goes in, and keep the telemetry off. The smoke and
    check-data must reach every piece the jobs use (released checkpoint, each fold's data)."""
    import re
    import sys

    script = (ROOT / "scripts" / "v2n_sky.sh").read_text(encoding="utf-8")
    pins = {k: re.search(rf'^{k}="([^"]+)"', script, flags=re.M).group(1)
            for k in ("V2N_TRANSFORMERS", "V2N_ACCELERATE", "V2N_ALBUMENTATIONS")}
    assert pins == {"V2N_TRANSFORMERS": "transformers>=4.57,<4.58", "V2N_ACCELERATE": "accelerate>=1.10,<1.11",
                    "V2N_ALBUMENTATIONS": "albumentationsx>=2.0.9,<2.1"}
    # the rewrite of requirements.txt, run on V2N's own lines (a6408c4)
    code = re.search(r"<<'EOF' \|\| die \"could not write \$req\"\n(.*?)\nEOF\n", script, flags=re.S).group(1)
    (tmp_path / "rw.py").write_text(code, encoding="utf-8")
    v2n = ["# Core / model", "torch>=2.1", "transformers>=4.40", "accelerate", "wandb", "",
           "# Data loading / augmentation", "albumentations", "opencv-python", "mir_eval>=0.7"]
    (tmp_path / "req.txt").write_text("\n".join(v2n) + "\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", str(tmp_path / "rw.py"), str(tmp_path / "req.txt"),
                        str(tmp_path / "out.txt"), *pins.values()], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    got = (tmp_path / "out.txt").read_text(encoding="utf-8").splitlines()
    assert got == ["# Core / model", "torch>=2.1", "transformers>=4.57,<4.58", "accelerate>=1.10,<1.11", "wandb", "",
                   "# Data loading / augmentation", "albumentationsx>=2.0.9,<2.1", "opencv-python", "mir_eval>=0.7"]
    (tmp_path / "req.txt").write_text("torch\n", encoding="utf-8")        # V2N changed its file: stop
    r = subprocess.run([sys.executable, "-I", str(tmp_path / "rw.py"), str(tmp_path / "req.txt"),
                        str(tmp_path / "out.txt"), *pins.values()], capture_output=True, text=True)
    assert r.returncode != 0 and "has no line for" in r.stderr
    setup = script[script.index("do_setup() {"):script.index("do_data() {")]
    assert setup.index("pip uninstall -y -q albumentations") < setup.index('pip install -q --no-cache-dir -r "$req"')
    assert '-r "$V2N_DIR/requirements.txt"' not in setup                  # never V2N's unpinned list
    assert re.search(r"^export .*ALBUMENTATIONS_NO_TELEMETRY=1", script, flags=re.M)
    assert re.search(r"^export WANDB_MODE=disabled", script, flags=re.M)
    smoke = script[script.index("do_smoke() {"):script.index("do_score() {")]
    assert 'v2n_predict "$out/zeroshot" "$CKPT"' in smoke                 # = the zeroshot jobs
    check = script[script.index("do_check_data() {"):script.index("do_preview() {")]
    assert 'for f in "" configs/sky_lopo_p0{3,4,5,6,7}.yaml; do v2n_dataset "$f"; done' in check


_FAKE_HYDRA = '''
import contextlib
from types import SimpleNamespace as NS
@contextlib.contextmanager
def initialize_config_dir(config_dir, version_base=None):
    yield
def compose(config_name, overrides):
    d = dict(o.split("=", 1) for o in overrides if "=" in o)
    assert d["dataset.train.segment_stride_frames"] == "25" and d["dataset.train.split"] == "[train]", d
    return NS(dataset=NS(train=NS(batch_size=16, coverage=int(d["dataset.train.coverage_seconds"]))))
'''
_FAKE_TRAIN = '''
import os
N = {int(k): int(v) for k, v in (p.split(":") for p in os.environ["FAKE_N"].split(","))}
class DS:
    def __init__(self, cfg, split_key):
        assert split_key == "train"
        self.n = N[cfg.dataset.train.coverage]
        print(f"[train] {self.n} samples")      # V2N's dataset prints a line too
    def __len__(self):
        return self.n
def _resolve_dataset_cls(cfg):
    return DS
'''


def test_v2n_smoke_reaches_an_epoch_end_and_the_compiler_fallback_is_on(tmp_path):
    """With torch 2.6 PyTorch's compiler crashed at step 2 of V2N's training (velocity loss,
    .item()); TORCHDYNAMO_SUPPRESS_ERRORS=1 runs such a piece uncompiled. The 100k-step run also
    meets the smaller last batch of every epoch (a new compile) that 400 steps never reach: the
    smoke trains a short set whose segment count is not a multiple of the batch size, past the
    end of epoch 1."""
    import re
    import sys

    script = (ROOT / "scripts" / "v2n_sky.sh").read_text(encoding="utf-8")
    assert re.search(r"^export TORCHDYNAMO_SUPPRESS_ERRORS=1\b", script, flags=re.M)
    env = script[script.index("do_env() {"):script.index("do_setup() {")]
    assert "torch._dynamo.config.suppress_errors" in env
    smoke = script[script.index("do_smoke() {"):script.index("do_score() {")]
    assert smoke.index('v2n_epoch_end "${out}_epoch_end"') < smoke.index('"${lg}_resume.log"')
    assert smoke.count("compile_report ") == 3
    pre = (ROOT / "scripts" / "preflight_v2n_lopo.sh").read_text(encoding="utf-8")
    assert pre.count("^  (compiler|epoch end|coverage_seconds)|^    [0-9]+ x ") == 2
    # the choice of the short training set, run on a fake V2N (its dataset class gives the count)
    code = re.search(r"<<'EOF' \| tail -n 1\n(.*?)\nEOF\n", script, flags=re.S).group(1)
    (tmp_path / "hydra").mkdir()
    (tmp_path / "hydra" / "__init__.py").write_text(_FAKE_HYDRA, encoding="utf-8")
    (tmp_path / "train.py").write_text(_FAKE_TRAIN, encoding="utf-8")
    args = [sys.executable, "-", "cfgdir", "dataset.dataloader.num_workers=4", "dataset.train.split=[train]"]

    def run(counts):
        e = dict(os.environ, FAKE_N=",".join(f"{c}:{n}" for c, n in zip(range(2, 8), counts)))
        return subprocess.run(args, input=code, cwd=tmp_path, env=e, capture_output=True, text=True)

    r = run([512, 768, 1000, 5, 6, 7])                    # 2 s, 3 s: whole batches; 4 s: 62 x 16 + 8
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[-1] == "dataset.train.coverage_seconds=4 dataset.train.segment_stride_frames=25 1000 16 63"
    r = run([8, 40, 4, 5, 6, 7])                          # fewer than one batch: not an epoch end
    assert r.stdout.splitlines()[-1].endswith(" 40 16 3")
    r = run([32, 48, 64, 80, 96, 112])                    # never a smaller last batch: stop
    assert r.returncode != 0 and "no coverage" in r.stderr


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


def test_parts_11_to_13_follow_part_10_through_sky_hands_stages():
    """Part 11 (robustness, zero-shot models), part 12 (error analysis) and part 13 (KeyWise-H
    trained on SKY, LOPO) run after part 10's report, in this order, through stages that
    scripts/sky_hands.sh has; the GPU ones wait for the GPU; their outputs never overwrite part
    10's; fine-tuning starts from the no-jitter PianoVAM runs at a third of the recipe's lr."""
    import re

    jobs = list(_jobs())
    names = [p[1] for p in jobs]
    by = {p[1]: p for p in jobs}
    order = ["SKH_report", "SKH_robust", "SKH_robust_report", "SKH_errors", "SKH_lopo_scratch", "SKH_lopo_ft",
             "SKH_lopo_report"]
    assert [n for n in names if n in order] == order
    script = (ROOT / "scripts" / "sky_hands.sh").read_text(encoding="utf-8")
    stages = set(re.findall(r"^  ([a-z-]+)\)\s", script, flags=re.M))
    for n, kind, stage in (("SKH_robust", "gcmd", "robust"), ("SKH_robust_report", "cmd", "robust-report"),
                           ("SKH_errors", "cmd", "errors"), ("SKH_lopo_scratch", "gcmd", "lopo-scratch"),
                           ("SKH_lopo_ft", "gcmd", "lopo-ft"), ("SKH_lopo_report", "cmd", "lopo-report")):
        p = by[n]
        assert p[0] == kind and p[3:6] == ["bash", "scripts/sky_hands.sh", stage] and stage in stages, p
    outs = [by[n][2] for n in order]
    assert len(set(outs)) == len(outs) and "results/SKH_report.txt" == outs[0]
    assert re.search(r"^ROBUST=out/sky_hands/robust$", script, flags=re.M)
    assert re.search(r"^LOPO_PRED=out/sky_hands/lopo$", script, flags=re.M)
    assert re.search(r"^FT_FROM=runs/hn/official_keyrel ", script, flags=re.M)
    assert re.search(r"^FT_LR=0\.0003 ", script, flags=re.M)

