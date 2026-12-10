#!/usr/bin/env bash
# Is the server ready for the SKY-Piano runner (scripts/sky_all.sh)? Run it in the
# foreground, with the environment active, when nothing else of yours runs:
#
#   cd ~/<repo>/vision_transcription && source .venv/bin/activate && bash scripts/preflight_sky.sh
#
# Read-only checks, then ONE training epoch on the GPU (~10 min; it measures the real time
# per epoch for the estimate and tests data, model, checkpoint loading and validation
# end to end; SKIP_GPU_TEST=1 skips it). Ends with READY or NOT READY and the reasons.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
problems=()
warn=()
JOBS="${JOBS:-scripts/jobs_sky.txt}"

echo "================ 1. GPU and your running jobs"
busy=0
if ! command -v nvidia-smi >/dev/null 2>&1; then
  problems+=("no nvidia-smi: no GPU driver on this machine")
else
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
  echo "--- processes on the GPU (user, pid, running for, command):"
  pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')"
  if [ -z "$pids" ]; then echo "    none"; else
    for p in $pids; do ps -o user=,pid=,etime=,args= -p "$p" 2>/dev/null | cut -c1-160; done
    warn+=("something is using the GPU now (see section 1): the runner waits until it has ${MIN_GPU_MB:-12000} MiB free")
  fi
fi
echo "--- your own jobs that still run:"
for f in logs/sky_all.pid logs/*.pid runs/*/run.pid runs/*/*/run.pid; do
  [ -f "$f" ] || continue
  p="$(cat "$f" 2>/dev/null)"
  if [ -n "$p" ] && kill -0 "$p" 2>/dev/null && ps -o args= -p "$p" 2>/dev/null | grep -qE 'pianovam_vision|\.sh|python'; then
    echo "    RUNNING: $f (pid $p): $(ps -o args= -p "$p" | cut -c1-100)"; busy=1
  fi
done
echo "    (end of list)"
[ $busy = 1 ] && problems+=("a job of yours is still running (section 1): wait for it or stop it first")
python - <<'EOF'
import sys
try:
    import torch
except Exception as e:
    print(f"cannot import torch: {e}"); sys.exit(1)
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit(1)
free, total = torch.cuda.mem_get_info()
print(f"GPU {torch.cuda.current_device()}: {torch.cuda.get_device_name()} -- free {free / 2**30:.1f} of {total / 2**30:.1f} GB")
EOF
[ $? -eq 0 ] || problems+=("PyTorch cannot use the GPU (section 1): is the environment active? (source .venv/bin/activate)")

echo
echo "================ 2. memory and disk"
free -g | head -n 2
ram="$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)"
echo "RAM available: ${ram} GB (a training needs ~6; the runner waits below ${MIN_RAM_GB:-6})"
[ "${ram:-0}" -ge "${MIN_RAM_GB:-6}" ] || warn+=("only ${ram} GB of RAM available now: the runner will wait for more")
df -h . | tail -n 1 | awk '{print "disk of the repo: " $4 " free of " $2 " (" $6 ")"}'
disk="$(df -Pk . | awk 'NR == 2 {print int($4 / 1048576)}')"
[ "${disk:-0}" -ge 30 ] || problems+=("only ${disk} GB free on the repo's disk (checkpoints, model outputs): need >= 30")

echo
echo "================ 3. code and environment"
br="$(git branch --show-current)"
echo "branch: ${br}   commit: $(git log --oneline -1)"
[ "$br" = "KeyWise-SKY" ] || problems+=("on branch '${br}', not KeyWise-SKY: git checkout KeyWise-SKY && git pull")
if git fetch -q origin "$br" 2>/dev/null; then
  behind="$(git rev-list --count HEAD..FETCH_HEAD 2>/dev/null || echo 0)"
  [ "${behind:-0}" -eq 0 ] || problems+=("${behind} newer commit(s) on GitHub: git pull")
else
  warn+=("could not ask GitHub for newer commits (no network?): make sure you pulled")
fi
if git status --porcelain -- pianovam_vision configs scripts tests | grep -q .; then
  git status --short -- pianovam_vision configs scripts tests
  warn+=("uncommitted changes in the code (section 3): fine only if intended")
fi
echo "python: $(command -v python)"
case "$(command -v python)" in *venv*) ;; *) problems+=("python is not the one of .venv: source .venv/bin/activate");; esac
python -m pytest tests -q > logs/preflight_sky_tests.log 2>&1
rc=$?
tail -n 2 logs/preflight_sky_tests.log
[ $rc -eq 0 ] || problems+=("unit tests fail: cat logs/preflight_sky_tests.log")

echo
echo "================ 4. data: SKY clips, corners, strip cache"
python -m pianovam_vision.check_data --config configs/sky.yaml > logs/preflight_sky_data.log 2>&1
rc=$?
grep -E "keyboard corners|clips used|^  *(train|valid|test)" logs/preflight_sky_data.log | head -n 12
[ $rc -eq 0 ] || problems+=("check_data failed: cat logs/preflight_sky_data.log")
grep -q "keyboard corners: set" logs/preflight_sky_data.log || problems+=("keyboard corners not set (configs/sky_corners.json)")
for sp in "train valid" "test"; do
  out="$(python -m pianovam_vision.build_cache --config configs/sky.yaml --check --splits $sp 2>&1 | grep -E "cached" | tail -n 1)"
  echo "cache ${sp}: ${out}"
  echo "$out" | grep -qE " 0 NOT cached" || problems+=("strip cache of ${sp} incomplete: ${out}")
done

echo
echo "================ 5. the jobs: order, inputs (checkpoints, threshold files), old outputs"
bash scripts/sky_all.sh dry > logs/preflight_sky_dry.log 2>&1
rc=$?
cat logs/preflight_sky_dry.log
[ $rc -eq 0 ] || problems+=("the job list is not ready (section 5: MISSING lines or jobs file errors)")
old=()
while read -r kind name a b c _; do
  case "$kind" in train) cands=("runs/${name}" "results/${c}_test.txt");; eval) cands=("results/${name}_test.txt" "rolls/${name}");; *) continue;; esac
  [ -f "logs/sky_all.d/${name}.ok" ] && continue
  for x in "${cands[@]}"; do [ -e "$x" ] && old+=("$x"); done
done < <(grep -vE '^\s*(#|$)' "$JOBS")
if [ ${#old[@]} -gt 0 ]; then
  echo "outputs of an earlier attempt (the runner would REUSE them):"; printf '    %s\n' "${old[@]}"
  warn+=("outputs of an earlier attempt exist (section 5): delete them for a clean start, or keep them on purpose")
fi

echo
echo "================ 6. one training epoch on the GPU (the SKE4 config, ~10 min)"
if [ "${SKIP_GPU_TEST:-0}" = "1" ]; then
  echo "skipped (SKIP_GPU_TEST=1)"
elif [ ${#problems[@]} -gt 0 ]; then
  echo "skipped: fix the problems above first"
else
  rm -rf runs/_preflight_sky
  t0="$(date +%s)"
  python -m pianovam_vision.train --config configs/sky_finetune.yaml model.arch=tiled \
      train.out_dir=runs/_preflight_sky train.epochs=1 train.init_from=runs/vam_full_s2/best.pt \
      > logs/preflight_sky_train.log 2>&1
  rc=$?
  t1="$(date +%s)"
  grep -E "^device=|model params|initialised|lr schedule|^\[epoch 0\]|^done\.|Error|error" logs/preflight_sky_train.log | cut -c1-200
  if [ $rc -eq 0 ] && grep -q '^done\. best' logs/preflight_sky_train.log; then
    m="$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", (b - a) / 60}')"
    echo "$m" > logs/preflight_sky.epoch_min
    echo "one epoch with validation (and start-up): ${m} min -> logs/preflight_sky.epoch_min"
    echo "--- the estimate with this time:"
    bash scripts/sky_all.sh dry 2>&1 | tail -n 3
  else
    problems+=("the GPU training test failed: cat logs/preflight_sky_train.log")
  fi
  rm -rf runs/_preflight_sky
fi

echo
echo "================ VERDICT"
for w in "${warn[@]+"${warn[@]}"}"; do echo "  warning: $w"; done
if [ ${#problems[@]} -eq 0 ]; then
  echo "READY. Start everything with:"
  echo "  bash scripts/sky_all.sh start"
else
  echo "NOT READY:"
  for p in "${problems[@]}"; do echo "  - $p"; done
  exit 1
fi
