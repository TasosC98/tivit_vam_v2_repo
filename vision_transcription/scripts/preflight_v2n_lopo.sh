#!/usr/bin/env bash
# Before the long queue (scripts/jobs_sky.txt parts 6-7: V2N on our split, then leave-one-
# player-out for KeyWise and V2N; weeks of GPU): does EVERY kind of job work on this server,
# and how long will it all take? Run it when nothing else of yours runs, with our venv active
# (~1-1.5 h, most of it on the GPU):
#
#   nohup bash scripts/preflight_v2n_lopo.sh > logs/preflight_v2n_lopo.txt 2>&1 &
#   tail -f logs/preflight_v2n_lopo.txt            # until VERDICT: READY / NOT READY
#
#  1. the checks of preflight_sky.sh without its GPU epoch: GPU free, RAM, disk, branch up to
#     date, unit tests, SKY data, strip cache, the inputs of every job (sky_all.sh dry)
#  2. the five folds through our loader: players and clips per split; each of P03-P07 is the
#     test player once and the valid player once
#  3. V2N: its venv, modules, training arguments and augmentations (v2n_sky.sh env); both data
#     folders against our loader, their HDF5, the by-player crops = the crops checked by eye,
#     V2N's dataset class on our split and each fold (v2n_sky.sh check-data)
#  4. disk for what the queue will write (from the sizes of the finished SKY runs)
#  5. GPU, the same code as the jobs: V2N smoke on our split and on fold P03 (train, the end of
#     an epoch, restart that must resume, predict with the trained checkpoint, our scoring,
#     predict + scoring with the released checkpoint = zeroshot; the pieces PyTorch's compiler
#     runs uncompiled), then a KeyWise epoch + a full evaluation on
#     fold P03 (calibrate on P04, score P03, per-clip scores). Each step runs even when
#     another one failed, so that one preflight shows every problem.
#  6. the time of everything left (sky_all.sh dry with the measured times) and the VERDICT
# What it trains and scores is thrown away (runs/_preflight_lopo, its results / outputs /
# rolls, the V2N smoke runs). It keeps its logs (logs/preflight_*), the measured times
# logs/preflight_lopo.epoch_min, logs/preflight_lopo.eval_min and logs/v2n_train.hours
# (read by `sky_all.sh dry`). SKIP_GPU_TEST=1 skips section 5. START_IF_READY=<hours>: when
# the verdict is READY and one V2N training takes at most that long, pass gate V2 (touch
# logs/v2n_train.ok) and start the runner (the user accepted that time beforehand).
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results out
problems=()
warn=()
FOLDS="p03 p04 p05 p06 p07"
say() { echo; echo "================ $*"; }
say "0. $(date '+%Y-%m-%d %H:%M') preflight for parts 6-7 (V2N + leave-one-player-out)"

say "1. the SKY checks (preflight_sky.sh without its GPU epoch) -> logs/preflight_v2n_lopo_sky.log"
SKIP_GPU_TEST=1 bash scripts/preflight_sky.sh > logs/preflight_v2n_lopo_sky.log 2>&1
rc=$?
sed -n '/^================ 1\./,/^================ 2\./p' logs/preflight_v2n_lopo_sky.log | head -n 12
grep -E "^(branch|python):|passed|failed|cache (train|test)|time for what is left|^OK:|^NOT OK" logs/preflight_v2n_lopo_sky.log | head -n 12
grep -E '^( M|M |MM|A |AM| D|D |R |\?\?) ' logs/preflight_v2n_lopo_sky.log | head -n 20 | sed 's/^/  uncommitted: /'
sed -n '/^================ VERDICT/,$p' logs/preflight_v2n_lopo_sky.log
[ $rc -eq 0 ] || problems+=("preflight_sky.sh is NOT READY (section 1; cat logs/preflight_v2n_lopo_sky.log)")
grep -q "warning:" logs/preflight_v2n_lopo_sky.log && warn+=("preflight_sky.sh warnings (section 1)")

say "2. the five folds through our loader"
python - $FOLDS <<'EOF'
import collections, sys
from pianovam_vision.config import load_config
from pianovam_vision.metadata import recordings_from_cfg
tests, valids, ok = [], [], True
for f in sys.argv[1:]:
    recs = recordings_from_cfg(load_config(f"configs/sky_lopo_{f}.yaml"))
    by = collections.defaultdict(collections.Counter)
    for r in recs:
        by[r.split][r.subset] += 1
    n = {s: sum(by[s].values()) for s in ("train", "valid", "test")}
    print(f"fold {f}: test {sorted(by['test'])} {n['test']} clips | valid {sorted(by['valid'])} {n['valid']} "
          f"| train {sorted(by['train'])} {n['train']} | all {len(recs)}")
    if len(by["test"]) != 1 or len(by["valid"]) != 1 or len(by["train"]) != 7 or f.upper() not in by["test"]:
        ok = False
        print(f"  FAILED: fold {f} is not one test player {f.upper()}, one valid player, seven train players")
    tests += list(by["test"]); valids += list(by["valid"])
want = [f"P0{i}" for i in range(3, 8)]
if sorted(tests) != want or sorted(valids) != want:
    ok = False
    print(f"FAILED: test players {sorted(tests)}, valid players {sorted(valids)}; want each of {want} once")
else:
    print(f"OK: each of {', '.join(want)} is the test player once and the valid player once")
sys.exit(0 if ok else 1)
EOF
[ $? -eq 0 ] || problems+=("the fold configs do not give the planned folds (section 2)")
n12=${#problems[@]}

say "3. V2N: venv, training arguments, data folders -> logs/preflight_v2n_env.log"
if bash scripts/v2n_sky.sh env > logs/preflight_v2n_env.log 2>&1; then
  grep -E "^  " logs/preflight_v2n_env.log
else
  tail -n 15 logs/preflight_v2n_env.log
  problems+=("V2N's code does not run with its venv (section 3): bash scripts/v2n_sky.sh setup")
fi
if bash scripts/v2n_sky.sh check-data > logs/preflight_v2n_data.log 2>&1; then
  grep -E "^(OK|disk)" logs/preflight_v2n_data.log
else
  grep -E "FAILED|ERROR|Error" logs/preflight_v2n_data.log | head -n 10
  problems+=("V2N data folders not ready (section 3; cat logs/preflight_v2n_data.log): data-lopo / preprocess-lopo")
fi
n3=${#problems[@]}

say "4. disk for what the queue writes (KeyWise runs, model outputs, MIDI on the repo's disk)"
run_mb="$(du -sm runs/sky_full_s2 2>/dev/null | awk '{print $1}')"
rolls_mb="$(du -sm rolls/SKE1s2_sky_full 2>/dev/null | awk '{print $1}')"
out_mb="$(du -sm out/SKE1s2_sky_full_test 2>/dev/null | awk '{print $1}')"
free_gb="$(df -Pk . | awk 'NR == 2 {print int($4 / 1048576)}')"
n_train="$(grep -cE '^train +lopo_' scripts/jobs_sky.txt)"
n_eval=$(( n_train + $(grep -cE '^eval +SKL' scripts/jobs_sky.txt) ))
need_gb="$(awk -v r="${run_mb:-500}" -v o="${rolls_mb:-1000}" -v m="${out_mb:-20}" -v nt="$n_train" -v ne="$n_eval" \
            'BEGIN{printf "%d", (nt * r + ne * (o + m)) / 1024 + 1}')"
echo "one SKY run ${run_mb:-?} MB, its saved outputs ${rolls_mb:-?} MB + MIDI ${out_mb:-?} MB (SKE1s2);" \
     "${n_train} LOPO trainings and ${n_eval} evaluations -> at most ~${need_gb} GB; free ${free_gb} GB"
[ "$free_gb" -ge $(( need_gb + 20 )) ] || problems+=("the repo's disk has ${free_gb} GB free, the queue needs ~${need_gb} GB + 20 (section 4)")

say "5. GPU: the same code as the jobs, on our split and on fold P03"
if [ "${SKIP_GPU_TEST:-0}" = "1" ]; then
  echo "skipped (SKIP_GPU_TEST=1)"
elif [ "$n12" -gt 0 ]; then
  echo "skipped: fix the problems of sections 1-2 first"
else
  # each step runs even when another one failed: one preflight shows every problem
  if [ "$n3" -gt "$n12" ]; then
    echo "--- 5a, 5b. V2N smokes skipped: V2N's venv or data folders are not ready (section 3)"
  else
    echo "--- 5a. V2N smoke on our split -> logs/preflight_v2n_smoke.log ($(date '+%H:%M'))"
    if bash scripts/v2n_sky.sh smoke > logs/preflight_v2n_smoke.log 2>&1 && grep -q "^SMOKE OK" logs/preflight_v2n_smoke.log; then
      grep -E "^===|^SMOKE|^  (compiler|epoch end|coverage_seconds)|^    [0-9]+ x |Onset F1 @50" logs/preflight_v2n_smoke.log
    else
      tail -n 25 logs/preflight_v2n_smoke.log
      problems+=("the V2N smoke on our split failed (section 5a; logs/preflight_v2n_smoke.log, logs/v2n_smoke_*.log)")
    fi
    echo "--- 5b. V2N smoke on fold P03 (by-player data, 7 train players, valid P04) -> logs/preflight_v2n_smoke_lopo.log ($(date '+%H:%M'))"
    if bash scripts/v2n_sky.sh smoke configs/sky_lopo_p03.yaml > logs/preflight_v2n_smoke_lopo.log 2>&1 \
       && grep -q "^SMOKE OK" logs/preflight_v2n_smoke_lopo.log; then
      grep -E "^SMOKE|^  (compiler|epoch end|coverage_seconds)|^    [0-9]+ x |Onset F1 @50" logs/preflight_v2n_smoke_lopo.log
      grep -h "train/coverage\|valid/coverage\|\[P0" logs/v2n_smoke_sky_lopo_p03_train.log 2>/dev/null | head -n 3
    else
      tail -n 25 logs/preflight_v2n_smoke_lopo.log
      problems+=("the V2N smoke on fold P03 failed (section 5b; logs/preflight_v2n_smoke_lopo.log)")
    fi
  fi
  {
    echo "--- 5c. KeyWise on fold P03: one training epoch -> logs/preflight_lopo_train.log ($(date '+%H:%M'))"
    rm -rf runs/_preflight_lopo rolls/_preflight_lopo out/_preflight_lopo_test results/_preflight_lopo_*
    t0="$(date +%s)"
    python -m pianovam_vision.train --config configs/sky_lopo_p03.yaml model.arch=tiled \
        train.out_dir=runs/_preflight_lopo train.epochs=1 train.seed=1234 > logs/preflight_lopo_train.log 2>&1
    rc=$?
    t1="$(date +%s)"
    grep -E "^device=|model params|lr schedule|^\[epoch 0\]|^done\.|Error|error" logs/preflight_lopo_train.log | cut -c1-200
    if [ $rc -eq 0 ] && grep -q '^done\. best' logs/preflight_lopo_train.log && [ -f runs/_preflight_lopo/best.pt ]; then
      m="$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", (b - a) / 60}')"
      echo "$m" > logs/preflight_lopo.epoch_min
      echo "one fold epoch with validation (and start-up): ${m} min -> logs/preflight_lopo.epoch_min"
      echo "--- 5d. KeyWise on fold P03: the full evaluation the jobs run (calibrate on valid P04, score test P03) ($(date '+%H:%M'))"
      t2="$(date +%s)"
      _EVAL_CHILD=1 bash scripts/evaluate_run.sh _preflight_lopo configs/sky_lopo_p03.yaml \
          runs/_preflight_lopo/best.pt full_f1 > logs/preflight_lopo_eval.log 2>&1
      rc=$?
      t3="$(date +%s)"
      python -m pianovam_vision.score_midi --config configs/sky_lopo_p03.yaml --split test \
          --pred out/_preflight_lopo_test --csv results/_preflight_lopo_vs_baseline.csv \
          > logs/preflight_lopo_score.log 2>&1 || rc=1
      python - <<'EOF'
import csv, os, sys
ok = True
d = "rolls/_preflight_lopo/valid"
valid = sorted(f.split("_")[0] for f in os.listdir(d) if f.endswith(".npz")) if os.path.isdir(d) else []
test = [r["subset"] for r in csv.DictReader(open("results/_preflight_lopo_vs_baseline.csv", encoding="utf-8"))]
print(f"calibrated on {len(valid)} clips of {sorted(set(valid))}; scored {len(test)} clips of {sorted(set(test))}")
if set(valid) != {"P04"} or set(test) != {"P03"}:
    ok = False
    print("FAILED: fold P03 must calibrate on P04 only and score P03 only")
sys.exit(0 if ok else 1)
EOF
      [ $? -eq 0 ] || rc=1
      if [ $rc -eq 0 ] && grep -q '=== mean over recordings' results/_preflight_lopo_test.txt 2>/dev/null; then
        v="$(awk -v a="$t2" -v b="$t3" 'BEGIN{printf "%.1f", (b - a) / 60}')"
        echo "$v" > logs/preflight_lopo.eval_min
        echo "one fold evaluation: ${v} min -> logs/preflight_lopo.eval_min (the 1-epoch model's numbers mean nothing)"
      else
        tail -n 15 logs/preflight_lopo_eval.log
        problems+=("the KeyWise evaluation on fold P03 failed (section 5d; logs/preflight_lopo_eval.log, logs/preflight_lopo_score.log)")
      fi
    else
      problems+=("the KeyWise training on fold P03 failed (section 5c; cat logs/preflight_lopo_train.log)")
    fi
    rm -rf runs/_preflight_lopo rolls/_preflight_lopo out/_preflight_lopo_test results/_preflight_lopo_* logs/_preflight_lopo.*
  }
fi

say "6. time of everything left (sky_all.sh dry with the measured times)"
bash scripts/sky_all.sh dry > logs/preflight_v2n_lopo_dry.log 2>&1
rc=$?
grep -E "^time for what is left|^OK:|^NOT OK" logs/preflight_v2n_lopo_dry.log
[ $rc -eq 0 ] || problems+=("sky_all.sh dry: the job list is not ready (cat logs/preflight_v2n_lopo_dry.log)")
n_v2n="$(grep -cE '^gcmd .*v2n_sky\.sh train ' scripts/jobs_sky.txt)"
h="$(cat logs/v2n_train.hours 2>/dev/null || echo '?')"

say "VERDICT"
for w in "${warn[@]+"${warn[@]}"}"; do echo "  warning: $w"; done
if [ ${#problems[@]} -eq 0 ]; then
  echo "READY. One V2N training takes about ${h} h; the queue has ${n_v2n} of them (time of everything: section 6)."
  if [ -n "${START_IF_READY:-}" ]; then
    # the user accepted the queue's time beforehand, up to START_IF_READY hours per V2N training
    if awk -v h="$h" -v m="$START_IF_READY" 'BEGIN{exit !(h + 0 > 0 && h + 0 <= m + 0)}'; then
      echo "START_IF_READY=${START_IF_READY}: ${h} h is within the accepted ${START_IF_READY} h -> gate V2 passed, starting the runner"
      touch logs/v2n_train.ok
      bash scripts/sky_all.sh start
      exit $?
    fi
    echo "START_IF_READY=${START_IF_READY}: ${h} h is MORE than the accepted ${START_IF_READY} h: NOT started."
    echo "Decide; if the time is fine:"
  else
    echo "If that time is fine, accept it and start everything:"
  fi
  echo "  touch logs/v2n_train.ok"
  echo "  bash scripts/sky_all.sh start"
else
  echo "NOT READY:"
  for p in "${problems[@]}"; do echo "  - $p"; done
  exit 1
fi
