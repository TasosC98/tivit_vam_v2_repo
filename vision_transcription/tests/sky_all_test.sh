#!/usr/bin/env bash
# Dry-run test of scripts/sky_all.sh, no GPU, data or model (SKY_ALL_FAKE=1: every
# training / evaluation / command is replaced by a stub that writes the files the real
# one writes). Checks: order, one job at a time, skipping finished jobs, the stop at the
# first failure with logs/sky_all.FAILED, resume after it, logs/sky_all.DONE, input checks,
# waiting for the GPU / for another job, jobs-file errors, `dry`, `status`, jobs added later,
# GPU commands (gcmd).
#
#   bash tests/sky_all_test.sh          (PC: Git Bash; server: also run by pytest)
set -uo pipefail
RUNNER="$(cd "$(dirname "$0")/.." && pwd)/scripts/sky_all.sh"
TMPS=()
nfail=0
cleanup() { for d in "${TMPS[@]+"${TMPS[@]}"}"; do rm -rf "$d"; done; }
trap cleanup EXIT

check() {                    # check <what> <condition (bash)>; no pipefail inside: grep -q
  # ends a pipe early and the writer's SIGPIPE must not count as a failed check
  if (set +o pipefail; eval "$2"); then echo "PASS  $1"; else echo "FAIL  $1"; nfail=$((nfail + 1)); fi
}
fresh() {                    # a new empty root with two configs and a start checkpoint
  T="$(mktemp -d)"; TMPS+=("$T")
  mkdir -p "$T/configs" "$T/runs/base"
  : > "$T/configs/a.yaml"; : > "$T/configs/b.yaml"; : > "$T/runs/base/best.pt"
  cat > "$T/jobs.txt" <<'EOF'
# test jobs
train  r1   tiled  configs/a.yaml  E_r1  full_f1  train.seed=1 train.init_from=runs/base/best.pt
cmd    c1   results/c1.txt  echo hello
eval   Z_b  configs/b.yaml  runs/r1/best.pt  full_f1  data=configs/a.yaml ov=keyboard.decode_height=720
eval   Z_a  configs/b.yaml  runs/r1/best.pt  full_f1  data=configs/a.yaml from=results/E_r1_calibrate.txt rolls=Z_b
train  r2   strip  configs/a.yaml  E_r2  onset_f1
EOF
}
sky() {                      # run the runner on root $T in the foreground
  SKY_ALL_FAKE=1 SKY_ALL_ROOT="$T" SKY_ALL_FOREGROUND=1 JOBS="$T/jobs.txt" WAIT_MAX_MIN=0 \
    MIN_DISK_GB=0 bash "$RUNNER" "$@"
}
n_lines() { grep -c "$2" "$1" 2>/dev/null || true; }

echo "--- 1. dry run before anything ran"
fresh
mkdir -p "$T/results"; : > "$T/results/E_r1_calibrate.txt"
out="$(sky dry 2>&1)"; rc=$?
check "dry: exit 0 when every input exists or comes from an earlier job" "[ $rc -eq 0 ]"
check "dry: the checkpoint of r1 is an input made by job 1" "echo \"\$out\" | grep -q 'runs/r1/best.pt comes from job 1'"
check "dry: the saved outputs of Z_b come from job 3" "echo \"\$out\" | grep -q 'rolls/Z_b comes from job 3'"
check "dry: started nothing" "[ ! -d \"$T/runs/r1\" ] && [ ! -f \"$T/logs/sky_all.log\" ]"

echo "--- 2. a full run"
sky start; rc=$?
L="$T/logs/sky_all.log"
check "start: exit 0" "[ $rc -eq 0 ]"
check "every job has its marker" "[ \$(ls \"$T/logs/sky_all.d\" | wc -l) -eq 5 ]"
check "DONE table written, with all 5 jobs" "[ -f \"$T/logs/sky_all.DONE\" ] && [ \$(grep -cE '^(r1|c1|Z_b|Z_a|r2) ' \"$T/logs/sky_all.DONE\") -eq 5 ]"
check "DONE table shows the results" "grep -q 'E_r1: On@50 51.2  On@100 62.3' \"$T/logs/sky_all.DONE\""
order="$(grep -oE '\-\-\-\- job [A-Za-z0-9_]+' "$L" | awk '{print $3}' | paste -sd' ' -)"
check "jobs ran in the file's order (got: $order)" "[ \"$order\" = 'r1 c1 Z_b Z_a r2' ]"
check "each training was followed by its evaluation" "grep -A3 'r1: training' \"$L\" | grep -q 'done. best' && [ -f \"$T/results/E_r1_test.txt\" ] && [ -f \"$T/results/E_r2_test.txt\" ]"
check "per-recording scores written for compare_runs" "[ -f \"$T/results/E_r1_vs_baseline.csv\" ] && [ -f \"$T/results/Z_a_vs_baseline.csv\" ]"
check "the command's output went to its file" "grep -q 'fake output of: echo hello' \"$T/results/c1.txt\""
check "Z_a reused the model outputs of Z_b" "[ -d \"$T/rolls/Z_a\" ] && grep -q 'Z_a: reusing the model outputs of Z_b' \"$L\""
check "no FAILED file" "[ ! -f \"$T/logs/sky_all.FAILED\" ]"
st="$(sky status 2>&1)"
check "status: not running, every job done" "echo \"\$st\" | grep -q 'runner: not running' && [ \$(echo \"\$st\" | grep -cE ' done ') -eq 5 ]"

echo "--- 3. start again: nothing is repeated; a job added later runs alone"
n1="$(n_lines "$L" 'r1: training')"
sky start >/dev/null 2>&1
check "second start repeats nothing" "[ \"$(n_lines "$L" 'r1: training')\" = \"$n1\" ] && [ \$(grep -c -- '---- job' \"$L\") -eq 5 ]"
echo "cmd    c2   results/c2.txt  echo later" >> "$T/jobs.txt"
sky start >/dev/null 2>&1
check "the added job ran, and only it" "[ -f \"$T/results/c2.txt\" ] && [ \$(grep -c -- '---- job' \"$L\") -eq 6 ]"

echo "--- 4. an evaluation fails: stop at once, report, resume"
fresh
mkdir -p "$T/results"; : > "$T/results/E_r1_calibrate.txt"
SKY_ALL_FAKE_FAIL="E_r1" sky start >/dev/null 2>&1; rc=$?
F="$T/logs/sky_all.FAILED"
check "start: exit 1" "[ $rc -eq 1 ]"
check "FAILED names the job, the reason and shows the log" "grep -q '^job: r1$' \"$F\" && grep -q 'reason: evaluation E_r1 failed' \"$F\" && grep -q 'FAILED: evaluation -- fake failure' \"$F\""
check "nothing after the failed job ran" "[ ! -f \"$T/logs/sky_all.d/c1.ok\" ] && [ ! -f \"$T/results/c1.txt\" ]"
st="$(sky status 2>&1)"
check "status shows FAILED and the failed job" "grep -q 'LAST RUN FAILED' <<< \"\$st\" && grep -qE '^r1 +train +FAILED' <<< \"\$st\""
sky start >/dev/null 2>&1; rc=$?
check "after the fix: exit 0, all done" "[ $rc -eq 0 ] && [ -f \"$T/logs/sky_all.DONE\" ]"
check "the training was not repeated" "[ \$(grep -c 'r1: training' \"$T/logs/sky_all.log\") -eq 1 ] && grep -q 'r1: already trained' \"$T/logs/sky_all.log\""
check "the old failure report was kept, the active one removed" "[ ! -f \"$F\" ] && ls \"$T/logs\" | grep -q 'sky_all.FAILED.20'"

echo "--- 5. a training stops before its end"
fresh
mkdir -p "$T/results"; : > "$T/results/E_r1_calibrate.txt"
SKY_ALL_FAKE_FAIL="r1" sky start >/dev/null 2>&1; rc=$?
check "exit 1, reason and the training log in FAILED" "[ $rc -eq 1 ] && grep -q 'the training stopped before the end' \"$T/logs/sky_all.FAILED\" && grep -q 'RuntimeError: fake failure' \"$T/logs/sky_all.FAILED\""
check "no evaluation of the failed training" "[ ! -f \"$T/results/E_r1_test.txt\" ]"

echo "--- 6. a missing input"
fresh
sed -i 's#runs/base/best.pt#runs/nope/best.pt#' "$T/jobs.txt"
out="$(sky dry 2>&1)"; rc=$?
check "dry: exit 1 and names the missing checkpoint" "[ $rc -eq 1 ] && echo \"\$out\" | grep -q 'MISSING: checkpoint to start from runs/nope/best.pt'"
sky start >/dev/null 2>&1; rc=$?
check "start: stops before training, with the reason" "[ $rc -eq 1 ] && grep -q 'missing input(s): checkpoint to start from runs/nope/best.pt' \"$T/logs/sky_all.FAILED\" && [ ! -d \"$T/runs/r1\" ]"

echo "--- 7. the GPU is taken / another job of yours runs"
fresh
mkdir -p "$T/results"; : > "$T/results/E_r1_calibrate.txt"
SKY_ALL_FAKE_GPU_FREE_MB=100 sky start >/dev/null 2>&1; rc=$?
check "GPU nearly full: waits, then stops with the reason" "[ $rc -eq 1 ] && grep -q 'the GPU has 100 MiB free' \"$T/logs/sky_all.FAILED\""
fresh
mkdir -p "$T/results" "$T/runs/other"; : > "$T/results/E_r1_calibrate.txt"
sleep 60 & sp=$!
echo "$sp" > "$T/runs/other/run.pid"
sky start >/dev/null 2>&1; rc=$?
kill "$sp" 2>/dev/null
check "another job of yours runs: no training next to it" "[ $rc -eq 1 ] && grep -q 'another job of yours is running: runs/other/run.pid' \"$T/logs/sky_all.FAILED\" && [ ! -d \"$T/runs/r1\" ]"
rm -f "$T/runs/other/run.pid" "$T/logs/sky_all.FAILED"
sky start >/dev/null 2>&1; rc=$?
check "once it has ended the runner goes on" "[ $rc -eq 0 ] && [ -f \"$T/logs/sky_all.DONE\" ]"

echo "--- 8. errors in the jobs file: nothing starts"
fresh
cat >> "$T/jobs.txt" <<'EOF'
trian  r3  tiled  configs/a.yaml  E_r3  full_f1
train  r4  tiled  configs/missing.yaml  E_r4  full_f1
train  r1  tiled  configs/a.yaml  E_r5  full_f1
eval   Z_c  configs/b.yaml  runs/r1/best.pt  full_f1  colour=blue
EOF
out="$(sky start 2>&1)"; rc=$?
check "start refuses (exit 1)" "[ $rc -eq 1 ]"
check "it names each error" "echo \"\$out\" | grep -q \"unknown kind 'trian'\" && echo \"\$out\" | grep -q 'no config configs/missing.yaml' && echo \"\$out\" | grep -q \"name 'r1' already used\" && echo \"\$out\" | grep -q \"unknown key 'colour=blue'\""
check "nothing ran" "[ ! -f \"$T/logs/sky_all.log\" ] && [ ! -d \"$T/runs/r1\" ]"

echo "--- 9. gcmd = a command on the GPU: it waits for the GPU, a cmd does not"
fresh
cat > "$T/jobs.txt" <<'EOF'
cmd    c1   results/c1.txt  echo cpu
gcmd   g1   results/g1.txt  echo gpu
EOF
out="$(sky dry 2>&1)"; rc=$?
check "dry: exit 0, the gcmd listed as a GPU job" "[ $rc -eq 0 ] && echo \"\$out\" | grep -qE 'g1 +gcmd .*GPU'"
SKY_ALL_FAKE_GPU_FREE_MB=100 sky start >/dev/null 2>&1; rc=$?
check "GPU nearly full: the cmd ran, the gcmd waited and stopped with the reason" "[ $rc -eq 1 ] && [ -f \"$T/logs/sky_all.d/c1.ok\" ] && [ ! -f \"$T/logs/sky_all.d/g1.ok\" ] && grep -q '^job: g1$' \"$T/logs/sky_all.FAILED\" && grep -q 'the GPU has 100 MiB free' \"$T/logs/sky_all.FAILED\""
sky start >/dev/null 2>&1; rc=$?
check "GPU free: the gcmd ran, its output in its file, DONE lists it" "[ $rc -eq 0 ] && grep -q 'fake output of: echo gpu' \"$T/results/g1.txt\" && grep -qE '^g1 +gcmd ' \"$T/logs/sky_all.DONE\""

echo
if [ "$nfail" -eq 0 ]; then echo "ALL PASSED"; else echo "$nfail CHECK(S) FAILED"; exit 1; fi
