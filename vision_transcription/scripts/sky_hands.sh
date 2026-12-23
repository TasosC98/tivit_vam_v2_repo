#!/usr/bin/env bash
# KeyWise-H on SKY-Piano, zero-shot (SKY.md part 10): the stages the runner calls
# (scripts/jobs_sky.txt part 10), from vision_transcription/ with the project's .venv active.
# No stage trains or changes a model: the hand models are the PianoVAM ones (runs/hn/).
#
#   bash scripts/sky_hands.sh landmarks   MediaPipe on every clip's top video (CPU, ~1.5 h,
#                                         restartable: finished clips are skipped)
#   bash scripts/sky_hands.sh tags        hand-tag convention per session, chosen on the
#                                         training + valid players only -> results/SKH_tags.json
#   bash scripts/sky_hands.sh diagnose    when tags stops: where the landmarks and the notes
#                                         disagree, per camera set-up (training + valid only)
#   bash scripts/sky_hands.sh evaluate    the 12 hand models (4 jitter levels x 3 seeds) + the
#                                         rules on every clip -> out/sky_hands/zeroshot/*.npz (GPU)
#   bash scripts/sky_hands.sh report      the tables, the level chosen on valid, the criterion
#   bash scripts/sky_hands.sh robust      part 11: the same models + rules on DAMAGED test landmarks (GPU)
#   bash scripts/sky_hands.sh robust-report   part 11's table and its criterion (fixed before running)
#   bash scripts/sky_hands.sh errors      part 12: where the model and the rules go wrong (diagnosis)
#   bash scripts/sky_hands.sh lopo-scratch    part 13: KeyWise-H TRAINED on SKY, from scratch, LOPO (GPU)
#   bash scripts/sky_hands.sh lopo-ft     part 13: the same, fine-tuned from the PianoVAM model (GPU)
#   bash scripts/sky_hands.sh lopo-report part 13's table and its criterion (fixed before running)
#   bash scripts/sky_hands.sh check       what exists (MediaPipe, landmarks, hand models)
#
# Settings (environment): MP_PY (MediaPipe's own python, default ~/venvs/mediapipe/bin/python;
# MediaPipe pins numpy / protobuf versions the project must not get), SKH_WORKERS (8: the
# server has little free RAM).
set -uo pipefail
cd "$(dirname "$0")/.."

CONFIG=configs/sky_hands.yaml
MP_PY="${MP_PY:-$HOME/venvs/mediapipe/bin/python}"
WORKERS="${SKH_WORKERS:-8}"
PAIRS=logs/sky_hand_videos.tsv
TAGS=results/SKH_tags.json
OUT=out/sky_hands/zeroshot
ROBUST=out/sky_hands/robust
LOPO_RUNS=runs/hn_sky
LOPO_PRED=out/sky_hands/lopo
FT_FROM=runs/hn/official_keyrel           # PianoVAM, no jitter (the level chosen on P03), seeds 1-3
FT_LR=0.0003                              # fine-tuning: the recipe's 1e-3 / 3, as the notes (6e-4 -> 2e-4)
# jitter level (share of the keyboard width; 0.005 = 1/4 white key) -> its PianoVAM runs
MODELS=("j0=runs/hn/official_keyrel" "j0.0025=runs/hn/official_cj0025"
        "j0.005=runs/hn/official_cornerjit" "j0.01=runs/hn/official_cj01")
SEEDS=(1 2 3)

die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "=== $(date '+%Y-%m-%d %H:%M') $*"; }

landmark_dir() { python -m pianovam_vision.sky_hands landmark-dir --config "$CONFIG"; }

model_args() {               # --model j<level>_s<seed>=<model.pt> for every level and seed
  local m lvl d s f
  for m in "${MODELS[@]}"; do
    lvl="${m%%=*}"; d="${m#*=}"
    for s in "${SEEDS[@]}"; do
      f="$d/official_s$s/model.pt"
      [ -f "$f" ] || { echo "MISSING $f" >&2; return 1; }
      printf '%s\n' "--model" "${lvl}_s${s}=$f"
    done
  done
}

do_check() {
  local dir n ok=1
  if [ -x "$MP_PY" ] && "$MP_PY" -c "import mediapipe, cv2" 2>/dev/null; then
    echo "MediaPipe: $("$MP_PY" -c 'import mediapipe; print(mediapipe.__version__)') in $MP_PY"
  else
    echo "MediaPipe: NOT usable at $MP_PY (python3 -m venv ~/venvs/mediapipe; ~/venvs/mediapipe/bin/pip install mediapipe==0.10.14)"
    ok=0
  fi
  dir="$(landmark_dir)" || die "cannot read $CONFIG"
  n="$(find "$dir" -maxdepth 1 -name '*.meta.json' 2>/dev/null | wc -l)"
  echo "landmarks: $n clips done in $dir"
  model_args > /dev/null && echo "hand models: all $(( ${#MODELS[@]} * ${#SEEDS[@]} )) present" \
    || { echo "hand models: some missing (the jitter levels 0.0025 / 0.01 are trained by part 10's gcmd jobs)"; ok=0; }
  [ "$ok" = 1 ]
}

do_landmarks() {
  local dir
  [ -x "$MP_PY" ] || die "no MediaPipe python at $MP_PY (python3 -m venv ~/venvs/mediapipe; pip install mediapipe==0.10.14)"
  "$MP_PY" -c "import mediapipe, cv2" || die "MediaPipe does not import in $MP_PY"
  mkdir -p logs
  python -m pianovam_vision.sky_hands videos --config "$CONFIG" --out "$PAIRS" || die "could not list the clips"
  dir="$(landmark_dir)" || die "cannot read $CONFIG"
  mkdir -p "$dir"
  say "MediaPipe (defaults = PianoVAM's landmarks) on every clip, $WORKERS workers -> $dir"
  "$MP_PY" scripts/extract_landmarks.py extract --pairs "$PAIRS" --out_dir "$dir" --workers "$WORKERS" \
    || die "landmark extraction failed for some clips (see above); start again: finished clips are skipped"
  say "landmarks done: $(find "$dir" -maxdepth 1 -name '*.meta.json' | wc -l) clips"
}

do_tags() {
  python -m pianovam_vision.sky_hands tags --config "$CONFIG" --out "$TAGS" --splits train,valid
}

do_diagnose() {
  python -m pianovam_vision.sky_hands diagnose --config "$CONFIG" --splits train,valid
}

MARGS=()
need_models() {
  local line
  [ -f "$TAGS" ] || die "no $TAGS (run: bash scripts/sky_hands.sh tags)"
  MARGS=()
  while IFS= read -r line; do MARGS+=("$line"); done < <(model_args) || true
  [ "${#MARGS[@]}" -eq $(( 2 * ${#MODELS[@]} * ${#SEEDS[@]} )) ] || die "hand models missing (bash scripts/sky_hands.sh check)"
}

do_evaluate() {
  need_models
  python -m pianovam_vision.sky_hands evaluate --config "$CONFIG" --tags "$TAGS" --out "$OUT" "${MARGS[@]}"
}

do_robust() {
  need_models
  python -m pianovam_vision.sky_hands robust --config "$CONFIG" --tags "$TAGS" --out "$ROBUST" "${MARGS[@]}"
}

do_robust_report() {
  python -m pianovam_vision.sky_hands robust-report --config "$CONFIG" --dir "$ROBUST" --clean "$OUT"
}

do_errors() {
  python -m pianovam_vision.sky_hands errors --config "$CONFIG" --dir "$OUT"
}

do_lopo() {                   # $1 = sky (from scratch) | skyft (fine-tuned)
  local -a extra=()
  [ -f "$TAGS" ] || die "no $TAGS (run: bash scripts/sky_hands.sh tags)"
  [ "$1" = skyft ] && extra=(--init_dir "$FT_FROM" --hn_set "hand_notes.lr=$FT_LR")
  python -m pianovam_vision.sky_hands lopo --config "$CONFIG" --tags "$TAGS" --name "$1"     --runs "$LOPO_RUNS" --pred "$LOPO_PRED" --seeds 1,2,3 "${extra[@]}"
}

do_lopo_report() {
  python -m pianovam_vision.sky_hands lopo-report --config "$CONFIG" --zeroshot "$OUT" --pred "$LOPO_PRED"
}

do_report() {
  python -m pianovam_vision.sky_hands report --config "$CONFIG" --dir "$OUT"
}

case "${1:-}" in
  check)     do_check;;
  landmarks) do_landmarks;;
  tags)      do_tags;;
  diagnose)  do_diagnose;;
  evaluate)  do_evaluate;;
  report)    do_report;;
  robust)    do_robust;;
  robust-report) do_robust_report;;
  errors)    do_errors;;
  lopo-scratch)  do_lopo sky;;
  lopo-ft)   do_lopo skyft;;
  lopo-report)   do_lopo_report;;
  *) echo "usage: bash scripts/sky_hands.sh check|landmarks|tags|diagnose|evaluate|report|robust|robust-report|errors|lopo-scratch|lopo-ft|lopo-report"; exit 2;;
esac
