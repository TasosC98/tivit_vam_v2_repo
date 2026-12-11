#!/usr/bin/env bash
# V2N (Kim, Sohn, Nam, Lerch, ISMIR 2026; github.com/yonghyunk1m/V2N, MIT licence) on OUR
# SKY-Piano splits: the baseline of paper 2 (SKY.md, section 3 G and H). V2N's own code at a
# pinned commit, in its own venv, with its PianoVAM recipe. Our code only (1) writes SKY in
# V2N's input layout from our loader -- the same clips, split, labels and corners as KeyWise
# (pianovam_vision/sky_v2n.py) -- and (2) scores V2N's MIDI with our metric code
# (score_midi -> results/<name>_vs_baseline.csv -> paper/compare_runs.py).
#
# By hand, in this order (run from vision_transcription with OUR venv active):
#   bash scripts/v2n_sky.sh setup        # CPU + network: V2N code, its venv, its checkpoint, GPU facts;
#                                        # ends with the check of V2N's training arguments (env)
#   bash scripts/v2n_sky.sh data         # CPU, minutes: the V2N data folder + check against our loader
#   nohup bash scripts/v2n_sky.sh preprocess > logs/v2n_preprocess.log 2>&1 &
#                                        # CPU: V2N's own preprocessing -> HDF5 (+ its check)
#   bash scripts/v2n_sky.sh preview      # one crop per camera set-up -> ~/v2n_preview (check on the PC)
#   touch logs/v2n_crops.ok              # ONLY after the crops were checked (gate V1)
#   bash scripts/v2n_sky.sh data-lopo    # leave-one-player-out: the same clips with split = player
#   nohup bash scripts/v2n_sky.sh preprocess-lopo > logs/v2n_preprocess_lopo.log 2>&1 &
#                                        # its HDF5, then `same`: identical crops to the checked folder
# then scripts/preflight_v2n_lopo.sh (runs smoke and smoke <fold config>), then the runner
# (scripts/jobs_sky.txt; GPU jobs of kind gcmd):
#   smoke [fold config]   does the WHOLE chain work, how long will 100k steps take: 400 steps
#                         (checkpoints every 100, validation at 200 and 400, V2N's MIDI check
#                         at 400), a restart that must resume (to 500), V2N's predict with that
#                         checkpoint on the VALID clips, our collect + scoring. Writes the time
#                         of one 100k-step training to logs/v2n_train.hours.
#   zeroshot <name> [fold config]   V2N's released PianoVAM checkpoint on the test clips,
#                         threshold 0.5 (their protocol)
#   train <name> [fold config]      V2N trained on the train clips (their recipe: 100k steps,
#                         last checkpoint, threshold 0.5, seed 42 = HF default), then the test
#                         clips; resumes by itself. Waits for a second OK (gate V2): touch
#                         logs/v2n_train.ok once the time that smoke measured is accepted.
#   env                   (V2N venv) versions + V2N's TrainingArguments built from its config
#   score <name> <pred_midi> [config]   (CPU) collect + score_midi, used by zeroshot / train
# With a fold config (configs/sky_lopo_pXX.yaml) the job reads the by-player folder and the
# fold's players (sky_v2n fold); without one, our split (train / valid / test).
#
# The only changes to V2N's PianoVAM recipe are what the data needs: the train split (SKY has
# no ext-train), preprocess.video.bottom_margin=0 (the margin is put into the corners:
# sky_v2n.py), dataloader workers V2N_WORKERS (RAM) and no wandb (report_to=[], WANDB_MODE=
# disabled: nothing leaves the server). transformers / accelerate are pinned to the last 4.x
# release (V2N's requirements say transformers>=4.40, but its train.py passes warmup_ratio,
# which transformers removed in 5.2: with 5.20 the training stopped at once, 2026-12-11).
#
# Settings (environment): V2N_DIR (~/V2N), V2N_VENV (~/venvs/v2n), V2N_SKY (data folder; default
# v2n_sky next to the SKY data root of configs/sky.yaml), V2N_SKY_LOPO (v2n_sky_lopo next to
# it), V2N_RUNS (v2n_runs next to it), V2N_WORKERS (4), V2N_STEPS (100000).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
cd "$REPO"

V2N_COMMIT=a6408c4575d03ba5d87f33d9c1df7bc661cde170          # 2026-11-14, the code we read
V2N_URL=https://github.com/yonghyunk1m/V2N.git
CKPT_URL=https://github.com/yonghyunk1m/V2N/releases/download/v0.1/v2n_pianovam.safetensors
V2N_TRANSFORMERS="transformers>=4.57,<4.58"   # still has warmup_ratio (gone in 5.2)
V2N_ACCELERATE="accelerate>=1.10,<1.11"       # the accelerate of that time
V2N_DIR="${V2N_DIR:-$HOME/V2N}"
V2N_VENV="${V2N_VENV:-$HOME/venvs/v2n}"
VPY="$V2N_VENV/bin/python"
W="${V2N_WORKERS:-4}"
STEPS="${V2N_STEPS:-100000}"
EVAL_EVERY=500                                # V2N's eval_steps (configs/oofv_1s/train)
CKPT="$V2N_DIR/checkpoints/v2n_pianovam.safetensors"
GATE=logs/v2n_crops.ok
TRAIN_GATE=logs/v2n_train.ok
HOURS_FILE=logs/v2n_train.hours
export WANDB_MODE=disabled WANDB_DISABLED=true HYDRA_FULL_ERROR=1
mkdir -p logs results out

say() { echo "=== $(date '+%Y-%m-%d %H:%M') $*"; }
die() { echo "ERROR: $*"; exit 1; }
sky_parent() {
  local r
  r="$(python -c "from pianovam_vision.config import load_config; print(load_config('configs/sky.yaml')['data']['root'])")"
  dirname "$r"
}
S="${V2N_SKY:-}"; SL="${V2N_SKY_LOPO:-}"; R="${V2N_RUNS:-}"
paths() {
  local p=""
  if [ -z "$S" ] || [ -z "$SL" ] || [ -z "$R" ]; then p="$(sky_parent)"; fi
  [ -n "$S" ] || S="$p/v2n_sky"; [ -n "$SL" ] || SL="$p/v2n_sky_lopo"; [ -n "$R" ] || R="$p/v2n_runs"
}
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
# --config-path against V2N's run.py). hy [fold config] [test|valid]: with a fold config the
# by-player folder and the fold's players; "valid" = predict the valid clips (smoke).
hy() {
  local cfg="${1:-}" on="${2:-test}" line
  HY=(--config-path "$V2N_DIR/configs/oofv_1s" "dataset.dataloader.num_workers=$W"
      "train.trainer.report_to=[]" "preprocess.video.bottom_margin=0")
  if [ -n "$cfg" ]; then
    [ -f "$cfg" ] || die "no fold config $cfg"
    [ -f "$SL/processed_v2/P03/pianovam_v2.hdf5" ] || die "no by-player HDF5 in $SL: run data-lopo and preprocess-lopo"
    line="$(python -m pianovam_vision.sky_v2n fold --config "$cfg" --predict-on "$on" | tail -n 1)"
    local -a fs
    read -ra fs <<< "$line"
    [ ${#fs[@]} -eq 3 ] && [[ "${fs[0]}" == dataset.train.split=* ]] || die "could not read the fold's players from $cfg: '$line'"
    HY+=("data_dir=$SL" "${fs[@]}")
  else
    HY+=("data_dir=$S" "dataset.train.split=[train]")
    [ "$on" = valid ] && HY+=("dataset.test.split=valid")
  fi
  return 0
}

do_env() {                   # versions + V2N's own TrainingArguments from its config (no GPU work)
  need_v2n
  say "V2N's venv: versions, and V2N's training arguments built by its own code"
  (cd "$V2N_DIR" && "$VPY" - "$V2N_DIR/configs/oofv_1s" <<'EOF'
import inspect, sys, tempfile
import torch, torchvision, transformers, accelerate, hydra, h5py, albumentations, timm, mir_eval, cv2
from hydra import compose, initialize_config_dir
from model.transcriber import Transcriber_OnsetOffsetFrameVelocity  # V2N's model imports
d = torch.cuda.is_available()
print("  torch", torch.__version__, "cuda", torch.version.cuda, "GPU", torch.cuda.get_device_name(0) if d else "NONE",
      "bf16", d and torch.cuda.is_bf16_supported())
print("  transformers", transformers.__version__, "accelerate", accelerate.__version__, "hydra", hydra.__version__,
      "timm", timm.__version__, "albumentations", albumentations.__version__, "opencv", cv2.__version__)
with initialize_config_dir(config_dir=sys.argv[1], version_base=None):
    cfg = compose(config_name="config", overrides=["output_dir=" + tempfile.mkdtemp(), "train.trainer.report_to=[]"])
import train  # V2N's train.py
a = train.build_training_args(cfg)
print("  TrainingArguments OK: max_steps", a.max_steps, "lr", a.learning_rate, "warmup_ratio", a.warmup_ratio,
      "scheduler", a.lr_scheduler_type, "eval/save every", a.eval_steps, a.save_steps, "bf16", a.bf16,
      "torch_compile", a.torch_compile, "seed", a.seed)
assert "dataloader" in inspect.signature(transformers.Trainer._wrap_model).parameters, \
    "Trainer._wrap_model has no 'dataloader' argument (V2N's trainer overrides it)"
from transformers.trainer_utils import get_last_checkpoint  # noqa: F401 (predict / resume)
print("  Trainer API OK")
EOF
  ) || die "V2N's code does not work with these package versions (above)"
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
  say "transformers / accelerate that V2N's train.py works with: $V2N_TRANSFORMERS $V2N_ACCELERATE"
  "$VPY" -m pip install -q --no-cache-dir "$V2N_TRANSFORMERS" "$V2N_ACCELERATE"
  "$VPY" -c "import torch; assert torch.__version__ == '$ourt', 'torch changed to ' + torch.__version__"
  say "checkpoint (V2N on PianoVAM, release v0.1)"
  [ -s "$CKPT" ] || curl -fsSL -o "$CKPT" "$CKPT_URL"
  ls -l "$CKPT" | sed 's/^/  /'
  sha256sum "$CKPT" | sed 's/^/  sha256 /'
  do_env
  say "setup done"
}

do_data() {                  # do_data [lopo]
  paths
  if [ "${1:-}" = lopo ]; then
    say "V2N data folder for leave-one-player-out $SL (split = player; from our loader, configs/sky.yaml)"
    python -m pianovam_vision.sky_v2n build --config configs/sky.yaml --out "$SL" --by-player
    python -m pianovam_vision.sky_v2n check --config configs/sky.yaml --out "$SL"
  else
    say "V2N data folder $S (from our loader, configs/sky.yaml)"
    python -m pianovam_vision.sky_v2n build --config configs/sky.yaml --out "$S"
    python -m pianovam_vision.sky_v2n check --config configs/sky.yaml --out "$S"
  fi
}

do_preprocess() {            # do_preprocess [lopo]
  paths; need_v2n
  local d="$S" splits='[train,valid,test]'
  if [ "${1:-}" = lopo ]; then
    d="$SL"
    splits="[$(python -c "import json, sys; print(','.join(sorted({m['split'] for m in json.load(open(sys.argv[1])).values()})))" "$SL/metadata.json")]"
  fi
  [ -f "$d/metadata.json" ] || die "no $d/metadata.json: run 'bash scripts/v2n_sky.sh data${1:+-$1}' first"
  say "V2N preprocessing (its own code: warp, 25 fps, 800 x 144 grayscale, JPEG 95) -> $d/processed_v2, splits $splits"
  (cd "$V2N_DIR" && "$VPY" run.py --config-path "$V2N_DIR/configs/oofv_1s" "data_dir=$d" 'stages=[preprocess]' \
      "output_dir=$d/hydra_preprocess" "preprocess.video.splits=$splits" "preprocess.video.workers=$W" \
      preprocess.video.bottom_margin=0)
  (cd "$REPO" && "$VPY" -m pianovam_vision.sky_v2n hdf5 --out "$d")
  if [ "${1:-}" = lopo ]; then
    say "the by-player folder against the folder whose crops were checked (gate V1)"
    (cd "$REPO" && "$VPY" -m pianovam_vision.sky_v2n same --a "$S" --b "$SL")
  fi
  say "preprocessing done"
}

do_check_data() {            # both folders against our loader, their HDF5, and the same crops
  paths; need_v2n
  [ -f "$GATE" ] || die "the crops were not checked yet (gate V1: $GATE)"
  python -m pianovam_vision.sky_v2n check --config configs/sky.yaml --out "$S"
  python -m pianovam_vision.sky_v2n check --config configs/sky.yaml --out "$SL"
  "$VPY" -m pianovam_vision.sky_v2n hdf5 --out "$S"
  "$VPY" -m pianovam_vision.sky_v2n hdf5 --out "$SL"
  "$VPY" -m pianovam_vision.sky_v2n same --a "$S" --b "$SL"
  [ -s "$CKPT" ] || die "no $CKPT: run setup"
  df -h "$(dirname "$S")" | tail -n 1 | awk '{print "disk of the V2N data and runs: " $4 " free"}'
}

do_preview() {
  paths; need_v2n
  "$VPY" -m pianovam_vision.sky_v2n hdf5 --out "$S"
  "$VPY" -m pianovam_vision.sky_v2n preview --out "$S" --pictures "$HOME/v2n_preview"
}

v2n_train() {                # v2n_train <out> <log> <hydra overrides...>: V2N's training stage
  local out="$1" log="$2"; shift 2
  if ! (cd "$V2N_DIR" && "$VPY" run.py "${HY[@]}" 'stages=[train]' "output_dir=$out" "$@") > "$log" 2>&1; then
    tail -n 40 "$log"; die "V2N's training failed (log: $log)"
  fi
}
v2n_predict() {              # v2n_predict <out> <checkpoint> <log>: V2N's predict on dataset.test.split
  if ! (cd "$V2N_DIR" && "$VPY" predict.py "${HY[@]}" "output_dir=$1" "eval.eval_ckpt=$2") > "$3" 2>&1; then
    tail -n 40 "$3"; die "V2N's predict failed (log: $3)"
  fi
}

do_smoke() {                 # do_smoke [fold config]
  local cfg="${1:-}" tag="" out lg s t100 t200 t300 t400 pure e1 e2 h
  gate; paths; need_v2n
  [ -n "$cfg" ] && tag="_$(basename "$cfg" .yaml)"
  out="$R/smoke${tag}"; lg="logs/v2n_smoke${tag}"
  hy "$cfg" valid
  rm -rf "$out"; mkdir -p "$out"
  say "smoke${cfg:+ ($cfg)} 1/4: 400 training steps (checkpoints every 100, validation at 200 and 400, V2N's MIDI check at 400) -> $out"
  v2n_train "$out" "${lg}_train.log" train.trainer.max_steps=400 train.trainer.eval_steps=200 \
      train.trainer.save_steps=100 train.trainer.save_total_limit=10
  for s in 100 200 300 400; do [ -f "$out/checkpoint-$s/trainer_state.json" ] || die "smoke: no checkpoint-$s"; done
  grep -q "eval_loss" "${lg}_train.log" || die "smoke: no validation in ${lg}_train.log"
  t100="$(stat -c %Y "$out/checkpoint-100/trainer_state.json")"; t200="$(stat -c %Y "$out/checkpoint-200/trainer_state.json")"
  t300="$(stat -c %Y "$out/checkpoint-300/trainer_state.json")"; t400="$(stat -c %Y "$out/checkpoint-400/trainer_state.json")"
  pure=$(( t300 - t200 )); e1=$(( t200 - t100 - pure )); e2=$(( t400 - t300 - pure ))
  [ "$e1" -ge 0 ] || e1=0; [ "$e2" -ge 0 ] || e2=0
  say "smoke 2/4: a restart must resume from checkpoint-400 (to 500), as after a reboot"
  v2n_train "$out" "${lg}_resume.log" train.trainer.max_steps=500 train.trainer.eval_steps=200 \
      train.trainer.save_steps=100 train.trainer.save_total_limit=10
  grep -q "resume checkpoint: .*checkpoint-400" "${lg}_resume.log" || die "smoke: the restart did not resume from checkpoint-400 (${lg}_resume.log)"
  [ -f "$out/checkpoint-500/trainer_state.json" ] || die "smoke: no checkpoint-500 after the restart"
  say "smoke 3/4: V2N's predict with checkpoint-500 (the 'transcriber.' weights of a trained run) on the valid clips"
  v2n_predict "$out" "$out/checkpoint-500" "${lg}_predict.log"
  say "smoke 4/4: our collect + scoring on the valid clips (500 steps: the numbers mean nothing)"
  python -m pianovam_vision.sky_v2n collect --config "${cfg:-configs/sky.yaml}" --split valid \
      --pred "$out/eval/pred_midi" --to "$out/collected"
  python -m pianovam_vision.score_midi --config "${cfg:-configs/sky.yaml}" --split valid --pred "$out/collected" \
      > "${lg}_score.txt" 2>&1 || { tail -n 20 "${lg}_score.txt"; die "smoke: scoring failed"; }
  sed -n '/^mean over/,/^Frame F1/p' "${lg}_score.txt" | head -n 8
  # one V2N training = STEPS/100 x (100 steps) + STEPS/EVAL_EVERY validations, every second
  # one with the MIDI check (V2N: eval every 500 steps, the callbacks every 2nd evaluation)
  h="$(awk -v p="$pure" -v a="$e1" -v b="$e2" -v n="$STEPS" -v ev="$EVAL_EVERY" \
        'BEGIN{k = n / ev; printf "%.1f", (n / 100 * p + k / 2 * a + k / 2 * b) / 3600}')"
  echo "SMOKE OK${tag:+ ($cfg)}: 100 steps take ${pure} s, a validation ${e1} s, + V2N's MIDI check ${e2} s" \
       "-> one V2N training (${STEPS} steps) takes about ${h} h ($(awk -v h="$h" 'BEGIN{printf "%.1f", h / 24}') days)"
  [ -n "$cfg" ] || echo "$h" > "$HOURS_FILE"
  rm -rf "$out"
}

do_score() {                 # do_score <name> <pred_midi folder> [config]
  local name="$1" pred="$2" cfg="${3:-configs/sky.yaml}"
  python -m pianovam_vision.sky_v2n collect --config "$cfg" --pred "$pred" --to "out/${name}_test"
  python -m pianovam_vision.score_midi --config "$cfg" --split test --pred "out/${name}_test" \
      --csv "results/${name}_vs_baseline.csv" > "results/${name}_test.txt"
  say "${name}: SKY test (mean over clips, our metric code, ${cfg}) -> results/${name}_test.txt"
  grep -A12 -iE "mean over|^metric|onset" "results/${name}_test.txt" | head -n 20 || true
}

do_zeroshot() {              # do_zeroshot <name> [fold config]
  local name="${1:?name}" cfg="${2:-}"
  gate; paths; need_v2n; hy "$cfg" test
  [ -s "$CKPT" ] || die "no $CKPT: run setup"
  local out="$R/$name"
  say "${name}: V2N's PianoVAM checkpoint on the test clips${cfg:+ of $cfg} (thresholds 0.5) -> $out"
  v2n_predict "$out" "$CKPT" "logs/${name}_predict.log"
  do_score "$name" "$out/eval/pred_midi" "${cfg:-configs/sky.yaml}"
}

do_train() {                 # do_train <name> [fold config]
  local name="${1:?name}" cfg="${2:-}"
  gate; paths; need_v2n; hy "$cfg" test
  if [ ! -f "$TRAIN_GATE" ]; then
    echo "STOP (not a bug): the V2N training holds the GPU for the time that the smoke measured"
    echo "($HOURS_FILE). When that time is accepted: touch $TRAIN_GATE ; then start again."
    exit 3
  fi
  local out="$R/$name" last
  mkdir -p "$out"
  last="$(last_step "$out")"
  if [ "${last:-0}" -ge "$STEPS" ]; then
    say "${name}: already trained (checkpoint-${last})"
  else
    say "${name}: V2N training${cfg:+ ($cfg)}, ${STEPS} steps (resumes from ${last:-nothing}) -> $out (log: $out/train.log)"
    v2n_train "$out" "$out/train.log.$(date +%Y%m%d-%H%M%S)" "train.trainer.max_steps=$STEPS"
    last="$(last_step "$out")"
    [ "${last:-0}" -ge "$STEPS" ] || die "${name}: training ended at checkpoint ${last:-none}, not ${STEPS}"
  fi
  say "${name}: last checkpoint (checkpoint-${last}) on the test clips (thresholds 0.5)"
  v2n_predict "$out" "$out/checkpoint-${last}" "logs/${name}_predict.log"
  do_score "$name" "$out/eval/pred_midi" "${cfg:-configs/sky.yaml}"
}

case "${1:-}" in
  setup)      do_setup;;
  env)        do_env;;
  data)       do_data;;
  data-lopo)  do_data lopo;;
  preprocess) do_preprocess;;
  preprocess-lopo) do_preprocess lopo;;
  preview)    do_preview;;
  check-data) do_check_data;;
  smoke)      do_smoke "${2:-}";;
  zeroshot)   do_zeroshot "${2:-}" "${3:-}";;
  train)      do_train "${2:-}" "${3:-}";;
  score)      paths; do_score "${2:?name}" "${3:?pred_midi folder}" "${4:-}";;
  *) echo "usage: bash scripts/v2n_sky.sh setup|env|data|data-lopo|preprocess|preprocess-lopo|preview|check-data|smoke [fold]|zeroshot <name> [fold]|train <name> [fold]|score <name> <pred_midi> [config]"; exit 2;;
esac
