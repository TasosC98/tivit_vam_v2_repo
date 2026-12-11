#!/usr/bin/env bash
# V2N (Kim, Sohn, Nam, Lerch, ISMIR 2026; github.com/yonghyunk1m/V2N, MIT licence) on OUR
# SKY-Piano split: the baseline of paper 2 (SKY.md, section 3 G). V2N's own code at a pinned
# commit, in its own venv, with its PianoVAM recipe. Our code only (1) writes SKY in V2N's
# input layout from our loader -- the same clips, split, labels and corners as KeyWise
# (pianovam_vision/sky_v2n.py) -- and (2) scores V2N's MIDI with our metric code
# (score_midi -> results/<name>_vs_baseline.csv -> paper/compare_runs.py).
#
# By hand, in this order (run from vision_transcription with OUR venv active):
#   bash scripts/v2n_sky.sh setup        # once; CPU + network: V2N code, its venv, its checkpoint, GPU facts
#   bash scripts/v2n_sky.sh data         # CPU, minutes: the V2N data folder + check against our loader
#   nohup bash scripts/v2n_sky.sh preprocess > logs/v2n_preprocess.log 2>&1 &
#                                        # CPU: V2N's own preprocessing -> HDF5 (+ its check)
#   bash scripts/v2n_sky.sh preview      # one crop per camera set-up -> ~/v2n_preview (check on the PC)
#   touch logs/v2n_crops.ok              # ONLY after the crops were checked (gate V1)
# then the runner (scripts/jobs_sky.txt, part 6; GPU jobs of kind gcmd):
#   smoke              200 training steps: does V2N train here, how long will 100k steps take
#   zeroshot <name>    V2N's released PianoVAM checkpoint on SKY test, threshold 0.5 (their protocol)
#   train <name>       V2N trained on SKY train (their recipe: 100k steps, last checkpoint,
#                      threshold 0.5, seed 42 = HF default), then SKY test; resumes by itself.
#                      Waits for a second OK (gate V2): touch logs/v2n_train.ok once the time
#                      that smoke measured is accepted (it holds the GPU for that long)
#   score <name> <pred_midi>   (CPU) collect + score_midi, used by zeroshot / train
#
# The only changes to V2N's PianoVAM recipe are what the data needs: dataset.train.split=[train]
# (SKY has no ext-train), preprocess.video.bottom_margin=0 (the margin is put into the corners:
# sky_v2n.py), dataloader workers V2N_WORKERS (RAM) and no wandb (report_to=[], WANDB_MODE=disabled:
# nothing leaves the server).
#
# Settings (environment): V2N_DIR (~/V2N), V2N_VENV (~/venvs/v2n), V2N_SKY (data folder; default
# v2n_sky next to the SKY data root of configs/sky.yaml), V2N_RUNS (v2n_runs next to it),
# V2N_WORKERS (4), V2N_STEPS (100000).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
cd "$REPO"

V2N_COMMIT=a6408c4575d03ba5d87f33d9c1df7bc661cde170          # 2026-11-14, the code we read
V2N_URL=https://github.com/yonghyunk1m/V2N.git
CKPT_URL=https://github.com/yonghyunk1m/V2N/releases/download/v0.1/v2n_pianovam.safetensors
V2N_DIR="${V2N_DIR:-$HOME/V2N}"
V2N_VENV="${V2N_VENV:-$HOME/venvs/v2n}"
VPY="$V2N_VENV/bin/python"
W="${V2N_WORKERS:-4}"
STEPS="${V2N_STEPS:-100000}"
CKPT="$V2N_DIR/checkpoints/v2n_pianovam.safetensors"
GATE=logs/v2n_crops.ok
TRAIN_GATE=logs/v2n_train.ok
export WANDB_MODE=disabled WANDB_DISABLED=true HYDRA_FULL_ERROR=1

say() { echo "=== $(date '+%Y-%m-%d %H:%M') $*"; }
die() { echo "ERROR: $*"; exit 1; }
sky_parent() {
  local r
  r="$(python -c "from pianovam_vision.config import load_config; print(load_config('configs/sky.yaml')['data']['root'])")"
  dirname "$r"
}
S="${V2N_SKY:-}"; R="${V2N_RUNS:-}"
paths() { [ -n "$S" ] || S="$(sky_parent)/v2n_sky"; [ -n "$R" ] || R="$(sky_parent)/v2n_runs"; }
need_v2n() {
  [ -x "$VPY" ] || die "no V2N venv ($VPY): run 'bash scripts/v2n_sky.sh setup' first"
  [ "$(git -C "$V2N_DIR" rev-parse HEAD 2>/dev/null)" = "$V2N_COMMIT" ] \
    || die "$V2N_DIR is not V2N at $V2N_COMMIT: run setup"
}
last_step() {                # highest checkpoint-<step> in a V2N output folder ("" if none)
  local d
  for d in "$1"/checkpoint-*; do if [ -d "$d" ]; then echo "${d##*checkpoint-}"; fi; done | sort -n | tail -n 1
}
gate() {
  [ -f "$GATE" ] && return 0
  echo "STOP (not a bug): the V2N crops have not been checked yet. Run 'bash scripts/v2n_sky.sh preview',"
  echo "look at the pictures on the PC, and only when they are right: touch $GATE ; then start again."
  exit 3
}
# V2N's Hydra overrides shared by every stage (paths are absolute: Hydra resolves
# --config-path against V2N's run.py)
hy() {
  HY=(--config-path "$V2N_DIR/configs/oofv_1s" "data_dir=$S" "dataset.dataloader.num_workers=$W"
      "train.trainer.report_to=[]" "dataset.train.split=[train]" "preprocess.video.bottom_margin=0")
}

do_setup() {
  paths
  say "GPU"
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv || true
  say "disk (home, data)"
  df -h "$HOME" "$(dirname "$S")" | sed 's/^/  /'
  say "our torch (V2N's venv gets the same build: it is known to work on this GPU)"
  local ourt base suf
  ourt="$(python -c 'import torch; print(torch.__version__)')"
  python -c 'import torch; d = torch.cuda.is_available(); print(" ", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0) if d else "NO GPU", "bf16", d and torch.cuda.is_bf16_supported())'
  say "V2N code at $V2N_COMMIT -> $V2N_DIR"
  if [ -d "$V2N_DIR/.git" ]; then
    git -C "$V2N_DIR" fetch -q origin || true
  else
    git clone -q "$V2N_URL" "$V2N_DIR"
  fi
  git -C "$V2N_DIR" checkout -q "$V2N_COMMIT"
  [ "$(git -C "$V2N_DIR" rev-parse HEAD)" = "$V2N_COMMIT" ] || die "could not check out $V2N_COMMIT"
  [ -z "$(git -C "$V2N_DIR" status --porcelain --untracked-files=no)" ] || die "$V2N_DIR has local changes"
  say "venv $V2N_VENV"
  [ -x "$VPY" ] || python3 -m venv "$V2N_VENV"
  "$VPY" -c 'import sys; assert sys.version_info >= (3, 10), "V2N needs Python >= 3.10, this is " + sys.version; print(" ", sys.version.split()[0])'
  "$VPY" -m pip install -q --no-cache-dir --upgrade pip
  base="${ourt%%+*}"; suf=""
  case "$ourt" in *+cu*) suf="${ourt##*+}";; esac
  if [ -n "$suf" ]; then
    "$VPY" -m pip install -q --no-cache-dir "torch==$base" torchvision --index-url "https://download.pytorch.org/whl/$suf"
  else
    "$VPY" -m pip install -q --no-cache-dir "torch==$base" torchvision
  fi
  "$VPY" -m pip install -q --no-cache-dir -r "$V2N_DIR/requirements.txt"
  say "checkpoint (V2N on PianoVAM, release v0.1)"
  [ -s "$CKPT" ] || curl -fsSL -o "$CKPT" "$CKPT_URL"
  ls -l "$CKPT" | sed 's/^/  /'
  sha256sum "$CKPT" | sed 's/^/  sha256 /'
  say "imports in V2N's venv"
  (cd "$V2N_DIR" && "$VPY" - <<'EOF'
import torch, torchvision, transformers, accelerate, hydra, h5py, albumentations, timm, mir_eval, cv2
from model.transcriber import Transcriber_OnsetOffsetFrameVelocity  # V2N's model imports
d = torch.cuda.is_available()
print("  torch", torch.__version__, "cuda", torch.version.cuda, "GPU", torch.cuda.get_device_name(0) if d else "NONE",
      "bf16", d and torch.cuda.is_bf16_supported())
print("  transformers", transformers.__version__, "accelerate", accelerate.__version__, "hydra", hydra.__version__,
      "timm", timm.__version__, "albumentations", albumentations.__version__, "opencv", cv2.__version__)
EOF
  )
  say "setup done"
}

do_data() {
  paths
  say "V2N data folder $S (from our loader, configs/sky.yaml)"
  python -m pianovam_vision.sky_v2n build --config configs/sky.yaml --out "$S"
  python -m pianovam_vision.sky_v2n check --config configs/sky.yaml --out "$S"
}

do_preprocess() {
  paths; need_v2n; hy
  [ -f "$S/metadata.json" ] || die "no $S/metadata.json: run 'bash scripts/v2n_sky.sh data' first"
  say "V2N preprocessing (its own code: warp, 25 fps, 800 x 144 grayscale, JPEG 95) -> $S/processed_v2"
  (cd "$V2N_DIR" && "$VPY" run.py "${HY[@]}" 'stages=[preprocess]' "output_dir=$S/hydra_preprocess" \
      'preprocess.video.splits=[train,valid,test]' "preprocess.video.workers=$W")
  (cd "$REPO" && "$VPY" -m pianovam_vision.sky_v2n hdf5 --out "$S")
  say "preprocessing done"
}

do_preview() {
  paths; need_v2n
  "$VPY" -m pianovam_vision.sky_v2n hdf5 --out "$S"
  "$VPY" -m pianovam_vision.sky_v2n preview --out "$S" --pictures "$HOME/v2n_preview"
}

do_smoke() {
  gate; paths; need_v2n; hy
  local out="$R/smoke" log sps
  rm -rf "$out"; mkdir -p "$out"; log="$out/smoke.log"
  say "smoke: 200 training steps (evaluation at 100 and 200, with V2N's MIDI check at 200) -> $out"
  (cd "$V2N_DIR" && "$VPY" run.py "${HY[@]}" 'stages=[train]' "output_dir=$out" \
      train.trainer.max_steps=200 train.trainer.eval_steps=100 train.trainer.save_steps=100) 2>&1 | tee "$log"
  sps="$( (grep -o "'train_steps_per_second': [0-9.]*" "$log" || true) | tail -n 1 | awk '{print $2}')"
  [ -n "$sps" ] || die "no train_steps_per_second in the log: the smoke training did not finish"
  awk -v s="$sps" -v n="$STEPS" 'BEGIN{printf "SMOKE OK: %.3f steps/s over 200 steps (with start-up) -> %d steps take about %.1f h (an upper bound)\n", s, n, n / s / 3600}'
  rm -rf "$out"
}

do_score() {                 # do_score <name> <pred_midi folder>
  local name="$1" pred="$2"
  python -m pianovam_vision.sky_v2n collect --config configs/sky.yaml --pred "$pred" --to "out/${name}_test"
  python -m pianovam_vision.score_midi --config configs/sky.yaml --split test --pred "out/${name}_test" \
      --csv "results/${name}_vs_baseline.csv" > "results/${name}_test.txt"
  say "${name}: SKY test (mean over clips, our metric code) -> results/${name}_test.txt"
  grep -A12 -iE "mean over|^metric|onset" "results/${name}_test.txt" | head -n 20 || true
}

do_zeroshot() {              # do_zeroshot <name>
  local name="${1:?name}"
  gate; paths; need_v2n; hy
  [ -s "$CKPT" ] || die "no $CKPT: run setup"
  local out="$R/$name"
  say "${name}: V2N's PianoVAM checkpoint on SKY test (thresholds 0.5) -> $out"
  (cd "$V2N_DIR" && "$VPY" predict.py "${HY[@]}" "output_dir=$out" "eval.eval_ckpt=$CKPT")
  do_score "$name" "$out/eval/pred_midi"
}

do_train() {                 # do_train <name>
  local name="${1:?name}"
  gate; paths; need_v2n; hy
  if [ ! -f "$TRAIN_GATE" ]; then
    echo "STOP (not a bug): the V2N training holds the GPU for the time that SKN_smoke measured"
    echo "(results/SKN_smoke.txt). When that time is accepted: touch $TRAIN_GATE ; then start again."
    exit 3
  fi
  local out="$R/$name" last
  mkdir -p "$out"
  last="$(last_step "$out")"
  if [ "${last:-0}" -ge "$STEPS" ]; then
    say "${name}: already trained (checkpoint-${last})"
  else
    say "${name}: V2N training on SKY train, ${STEPS} steps (resumes from ${last:-nothing}) -> $out"
    (cd "$V2N_DIR" && "$VPY" run.py "${HY[@]}" 'stages=[train]' "output_dir=$out" "train.trainer.max_steps=$STEPS")
    last="$(last_step "$out")"
    [ "${last:-0}" -ge "$STEPS" ] || die "${name}: training ended at checkpoint ${last:-none}, not ${STEPS}"
  fi
  say "${name}: last checkpoint (checkpoint-${last}) on SKY test (thresholds 0.5)"
  (cd "$V2N_DIR" && "$VPY" predict.py "${HY[@]}" "output_dir=$out" "eval.eval_ckpt=$out/checkpoint-${last}")
  do_score "$name" "$out/eval/pred_midi"
}

case "${1:-}" in
  setup)      do_setup;;
  data)       do_data;;
  preprocess) do_preprocess;;
  preview)    do_preview;;
  smoke)      do_smoke;;
  zeroshot)   do_zeroshot "${2:-}";;
  train)      do_train "${2:-}";;
  score)      paths; do_score "${2:?name}" "${3:?pred_midi folder}";;
  *) echo "usage: bash scripts/v2n_sky.sh setup|data|preprocess|preview|smoke|zeroshot <name>|train <name>|score <name> <pred_midi>"; exit 2;;
esac
