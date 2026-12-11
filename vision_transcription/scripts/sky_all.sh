#!/usr/bin/env bash
# SKY-Piano: every experiment of scripts/jobs_sky.txt, ONE job at a time, in the background
# (closing PuTTY is fine). Runbook: SKY.md, section 3 (F).
#
#   bash scripts/preflight_sky.sh      # first: is the server ready? (READY / NOT READY)
#   bash scripts/sky_all.sh dry        # what would run, in which order, inputs, time; starts nothing
#   bash scripts/sky_all.sh start      # start, or resume after a stop / crash / reboot / failure
#   bash scripts/sky_all.sh status     # done / running / next, progress of the running job
#   bash scripts/sky_all.sh stop       # stop the runner AND the job it is running
#
# Strictly one job at a time: a training, then its evaluation, then the next job; never a
# training next to an evaluation. Before each job: free disk, free RAM, no other job of
# yours on the GPU and enough free GPU memory (it WAITS for these, up to WAIT_MAX_MIN),
# and the job's inputs (checkpoints, threshold files) -- a missing input is a failure.
# The first failure STOPS everything and writes logs/sky_all.FAILED (job, reason, the last
# 40 lines of its log). Fix the cause, then `start` again: finished jobs are skipped (one
# marker per job in logs/sky_all.d/), a training resumes from its last.pt, and an
# evaluation reuses the model outputs it already saved in rolls/.
# When every job is done: logs/sky_all.DONE (table of all jobs with times and results).
# Jobs can be added at the end of the jobs file while it runs: it reads the file again
# before every job.
#
# Jobs file (blank lines and # comments skipped; no comment at the end of a job line):
#   train <run> <arch> <config> <eval name> <target> [overrides...]
#         train runs/<run> (scripts/run_experiment.sh), then evaluate it (calibrate on
#         valid, score test: scripts/evaluate_run.sh), then score its MIDI per recording
#         (results/<eval name>_vs_baseline.csv, read by paper/compare_runs.py)
#   eval  <eval name> <config> <checkpoint> <target> [key=value...]
#         an evaluation only. Keys: data=<config of the dataset to score> (DATA_CONFIG),
#         from=<calibrate.txt whose thresholds to reuse> (THRESHOLDS_FROM),
#         rolls=<other eval name> (reuse its saved model outputs: same model, same data),
#         timing=<grid> (TIMING=1, TIMING_GRID), ov=<config override> (repeatable)
#   cmd   <name> <output file> <command...>
#         a CPU command (no pipes, no quotes); its output goes to <output file>
#   gcmd  <name> <output file> <command...>
#         the same for a command that uses the GPU (e.g. scripts/v2n_sky.sh): it waits for
#         a free GPU first, like a training
#
# Settings (environment): JOBS (default scripts/jobs_sky.txt), MIN_GPU_MB (12000),
# MIN_RAM_GB (6), MIN_DISK_GB (20), WAIT_MAX_MIN (720), POLL_S (300), EPOCH_MIN /
# EVAL_MIN (time estimate of `dry`; EPOCH_MIN defaults to what preflight_sky.sh measured).
# Test mode (no GPU, no data): SKY_ALL_FAKE=1 SKY_ALL_ROOT=<empty folder>, see
# tests/sky_all_test.sh.
set -uo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
HERE="$(dirname "$SELF")"
REPO="$(cd "$HERE/.." && pwd)"
ROOT="${SKY_ALL_ROOT:-$REPO}"
cd "$ROOT" || exit 1

JOBS="${JOBS:-scripts/jobs_sky.txt}"
FAKE="${SKY_ALL_FAKE:-0}"
LOG=logs/sky_all.log
PIDF=logs/sky_all.pid
FAILED=logs/sky_all.FAILED
DONEF=logs/sky_all.DONE
LEDGER=logs/sky_all.ledger
CUR=logs/sky_all.current
MARKS=logs/sky_all.d
MIN_GPU_MB="${MIN_GPU_MB:-12000}"
MIN_RAM_GB="${MIN_RAM_GB:-6}"
MIN_DISK_GB="${MIN_DISK_GB:-20}"
WAIT_MAX_MIN="${WAIT_MAX_MIN:-720}"
if [ "$FAKE" = "1" ]; then POLL_S="${POLL_S:-1}"; JOB_POLL_S=1; else POLL_S="${POLL_S:-300}"; JOB_POLL_S=60; fi
mkdir -p logs "$MARKS"

say() { echo "=== $(date '+%Y-%m-%d %H:%M') $*"; }
alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }
runner_pid() { [ -f "$PIDF" ] && cat "$PIDF"; }
runner_alive() {             # the pid file names a live sky_all.sh (not an old, reused pid)
  local p; p="$(runner_pid)"
  alive "$p" || return 1
  [ "$FAKE" = "1" ] || ps -o args= -p "$p" 2>/dev/null | grep -q "sky_all.sh"
}

# ------------------------------------------------------------------ the jobs file
J_KIND=(); J_NAME=(); J_REST=()
parse_jobs() {               # fills J_KIND / J_NAME / J_REST; prints every error; 1 = error
  J_KIND=(); J_NAME=(); J_REST=()
  [ -f "$JOBS" ] || { echo "ERROR: no jobs file $JOBS"; return 1; }
  local lno=0 err=0 line kind name rest kv key o id
  local -A seen=()
  while IFS= read -r line || [ -n "$line" ]; do
    lno=$((lno + 1))
    line="${line%$'\r'}"
    read -r kind name rest <<< "$line"
    case "$kind" in ''|'#'*) continue;; esac
    local -a f=()
    read -ra f <<< "${rest:-}"
    local ids=("$name")
    case "$kind" in
      train)
        if [ ${#f[@]} -lt 4 ]; then
          echo "jobs line $lno: 'train' needs: run arch config eval_name target"; err=1; continue
        fi
        case "${f[0]}" in strip|tiled) ;; *) echo "jobs line $lno: arch must be strip or tiled, not '${f[0]}'"; err=1;; esac
        [ -f "${f[1]}" ] || { echo "jobs line $lno: no config ${f[1]}"; err=1; }
        case "${f[3]}" in onset_f1|full_f1) ;; *) echo "jobs line $lno: target must be onset_f1 or full_f1"; err=1;; esac
        for o in "${f[@]:4}"; do
          [[ "$o" == *=* ]] || { echo "jobs line $lno: override '$o' is not key=value"; err=1; }
        done
        ids+=("${f[2]}")
        ;;
      eval)
        if [ ${#f[@]} -lt 3 ]; then
          echo "jobs line $lno: 'eval' needs: eval_name config checkpoint target"; err=1; continue
        fi
        [ -f "${f[0]}" ] || { echo "jobs line $lno: no config ${f[0]}"; err=1; }
        case "${f[2]}" in onset_f1|full_f1) ;; *) echo "jobs line $lno: target must be onset_f1 or full_f1"; err=1;; esac
        for kv in "${f[@]:3}"; do
          key="${kv%%=*}"
          case "$key" in
            data) [ -f "${kv#data=}" ] || { echo "jobs line $lno: no config ${kv#data=}"; err=1; };;
            from|rolls|timing|ov) ;;
            *) echo "jobs line $lno: unknown key '$kv' (data= from= rolls= timing= ov=)"; err=1;;
          esac
        done
        ;;
      cmd|gcmd)
        if [ ${#f[@]} -lt 2 ]; then
          echo "jobs line $lno: '$kind' needs: name output_file command..."; err=1; continue
        fi
        ;;
      *) echo "jobs line $lno: unknown kind '$kind' (train, eval, cmd or gcmd)"; err=1; continue;;
    esac
    for id in "${ids[@]}"; do
      [[ "$id" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "jobs line $lno: bad name '$id'"; err=1; }
      if [ -n "${seen[$id]:-}" ]; then
        echo "jobs line $lno: name '$id' already used on line ${seen[$id]}"; err=1
      fi
      seen[$id]=$lno
    done
    J_KIND+=("$kind"); J_NAME+=("$name"); J_REST+=("${rest:-}")
  done < "$JOBS"
  return $err
}

is_done() { [ -f "$MARKS/$1.ok" ]; }

# Inputs a job needs before it starts (they may be made by earlier jobs, so this is
# checked just before the job; `dry` lists them). One line per missing input:
# "<path><TAB><what it is>".
missing_inputs() {           # missing_inputs <kind> <name (eval name for an eval)> <rest>
  local kind="$1" name="$2" rest="$3" kv o
  local -a f=()
  read -ra f <<< "$rest"
  case "$kind" in
    train)
      for o in "${f[@]:4}"; do
        case "$o" in train.init_from=*) [ -f "${o#*=}" ] || printf '%s\t%s\n' "${o#*=}" "checkpoint to start from";; esac
      done
      ;;
    eval)
      [ -f "${f[1]}" ] || printf '%s\t%s\n' "${f[1]}" "checkpoint"
      for kv in "${f[@]:3}"; do
        case "$kv" in
          from=*) [ -f "${kv#from=}" ] || printf '%s\t%s\n' "${kv#from=}" "thresholds file";;
          rolls=*) [ -d "rolls/${name}" ] || [ -d "rolls/${kv#rolls=}" ] || is_done "${kv#rolls=}" \
                     || printf '%s\t%s\n' "rolls/${kv#rolls=}" "saved model outputs of eval ${kv#rolls=}";;
        esac
      done
      ;;
  esac
}
made_by() {                  # paths a job makes (for `dry`: an input made by an earlier job is fine)
  local kind="$1" name="$2" rest="$3"
  local -a f=()
  read -ra f <<< "$rest"
  case "$kind" in
    train) echo "runs/${name}/best.pt"; echo "results/${f[2]}_calibrate.txt"; echo "rolls/${f[2]}";;
    eval)  echo "results/${name}_calibrate.txt"; echo "rolls/${name}";;
    cmd|gcmd) echo "${f[0]}";;
  esac
}

# ------------------------------------------------------------------ results for the tables
headline() {                 # "On@50 x  On@100 y" (%) from an evaluation's test.txt
  local line
  line="$(grep -h 'headline:' "results/$1_test.txt" 2>/dev/null | tail -n 1)"
  [ -n "$line" ] || { echo "-"; return; }
  echo "$line" | sed -E 's/.*50 ms\) = ([0-9.]+) \| 100 ms = ([0-9.]+).*/\1 \2/' \
    | awk '{printf "On@50 %.1f  On@100 %.1f", 100 * $1, 100 * $2}'
}
result_of() {
  local kind="$1" name="$2" rest="$3" best
  local -a f=()
  read -ra f <<< "$rest"
  case "$kind" in
    train) best="$(grep -h '^done\. best' "runs/${name}/train.log" 2>/dev/null | tail -n 1 | sed 's/^done\. best //')"
           echo "${f[2]}: $(headline "${f[2]}")${best:+  (valid $best)}";;
    eval)  headline "$name";;
    cmd|gcmd) echo "-> ${f[0]}";;
  esac
}
ledger() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(date +%s)" >> "$LEDGER"; }
ledger_time() {              # last epoch second of <name> <status>
  [ -f "$LEDGER" ] && awk -F'\t' -v n="$1" -v s="$2" '$1 == n && $3 == s {t = $4} END {if (t) print t}' "$LEDGER"
}
summary_table() {
  local i name kind t0 t1 state hours started cur=""
  [ -f "$CUR" ] && runner_alive && cur="$(awk '{print $2}' "$CUR")"
  printf '%-26s %-5s %-8s %-16s %6s  %s\n' job kind state started hours result
  for i in "${!J_NAME[@]}"; do
    name="${J_NAME[$i]}"; kind="${J_KIND[$i]}"
    t0="$(ledger_time "$name" started)"; t1="$(ledger_time "$name" done)"
    if is_done "$name"; then state=done
    elif [ "$name" = "$cur" ]; then state=RUNNING
    elif [ -n "$(ledger_time "$name" FAILED)" ] && [ -f "$FAILED" ] && grep -q "^job: $name\$" "$FAILED"; then state=FAILED
    else state="to do"; fi
    started="-"; [ -n "$t0" ] && started="$(date -d "@$t0" '+%m-%d %H:%M' 2>/dev/null || echo "$t0")"
    hours="-"
    if [ -n "$t0" ] && [ -n "$t1" ] && [ "$state" = done ]; then
      hours="$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", (b - a) / 3600}')"
    fi
    printf '%-26s %-5s %-8s %-16s %6s  %s\n' "$name" "$kind" "$state" "$started" "$hours" \
      "$( [ "$state" = done ] && result_of "$kind" "$name" "${J_REST[$i]}" || echo "")"
  done
}

# ------------------------------------------------------------------ failure = stop
fail() {                     # fail <job> <reason> [log file]
  {
    echo "job: $1"
    echo "time: $(date '+%Y-%m-%d %H:%M')"
    echo "reason: $2"
    if [ -n "${3:-}" ]; then
      echo "log: $3 (last 40 lines below)"
      echo "----------------------------------------------------------------"
      tail -n 40 "$3" 2>/dev/null
    fi
    echo "----------------------------------------------------------------"
    echo "Fix the cause, then start again: bash scripts/sky_all.sh start (finished jobs are skipped)."
  } > "$FAILED"
  ledger "$1" "?" FAILED
  say "FAILED: $1 -- $2${3:+ (see $3)}"
  say "runner stopped; details: cat $FAILED"
  rm -f "$CUR"
  exit 1
}

# ------------------------------------------------------------------ checks before a job
WHY=""
own_jobs_ok() {              # no other job of ours is running (training, evaluation, queue)
  local p pid
  for p in runs/*/run.pid runs/*/*/run.pid logs/*.pid; do
    [ -f "$p" ] || continue
    [ "$p" = "$PIDF" ] && continue
    pid="$(cat "$p" 2>/dev/null)"
    alive "$pid" || continue
    # an old pid file whose number now belongs to another program does not count
    if [ "$FAKE" != "1" ] && ! ps -o args= -p "$pid" 2>/dev/null | grep -qE 'pianovam_vision|\.sh|python'; then
      continue
    fi
    WHY="another job of yours is running: $p (pid $pid)"; return 1
  done
  return 0
}
gpu_ok() {
  own_jobs_ok || return 1
  local free
  if [ "$FAKE" = "1" ]; then
    free="${SKY_ALL_FAKE_GPU_FREE_MB:-24000}"
  else
    free="$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')"
    [ -n "$free" ] || { WHY="nvidia-smi gives no answer"; return 1; }
  fi
  if [ "$free" -lt "$MIN_GPU_MB" ]; then
    WHY="the GPU has ${free} MiB free, the job needs ${MIN_GPU_MB} (someone else's job?)"; return 1
  fi
}
ram_ok() {
  local kb
  if [ "$FAKE" = "1" ]; then kb=$(( ${SKY_ALL_FAKE_RAM_GB:-64} * 1048576 ))
  else kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null)"; fi
  [ -n "$kb" ] || return 0
  if [ "$kb" -lt $(( MIN_RAM_GB * 1048576 )) ]; then
    WHY="only $(( kb / 1048576 )) GB of RAM available, the job needs ${MIN_RAM_GB}"; return 1
  fi
}
wait_until() {               # wait_until <job> <check function...>: wait while a check fails
  local job="$1"; shift
  local waited=0 limit=$(( WAIT_MAX_MIN * 60 )) said=-1 c ok
  while :; do
    ok=1
    for c in "$@"; do "$c" || { ok=0; break; }; done
    [ $ok = 1 ] && return 0
    [ "$waited" -ge "$limit" ] && fail "$job" "waited $(( waited / 60 )) min and still: $WHY"
    if [ $(( waited / 1800 )) -ne "$said" ]; then said=$(( waited / 1800 )); say "$job: waiting -- $WHY"; fi
    sleep "$POLL_S"; waited=$(( waited + POLL_S ))
  done
}
precheck() {                 # precheck <job> <kind> <name> <rest> <gpu: 1/0>
  local avail miss
  avail="$(df -Pk . | awk 'NR == 2 {print int($4 / 1048576)}')"
  [ "${avail:-0}" -ge "$MIN_DISK_GB" ] || fail "$1" "only ${avail} GB free on the disk of $(pwd), need ${MIN_DISK_GB}"
  miss="$(missing_inputs "$2" "$3" "$4" | awk -F'\t' '{printf "%s%s %s", (NR > 1 ? "; " : ""), $2, $1}')"
  [ -z "$miss" ] || fail "$1" "missing input(s): $miss"
  if [ "$5" = 1 ]; then wait_until "$1" ram_ok gpu_ok; else wait_until "$1" ram_ok; fi
}

# ------------------------------------------------------------------ the three kinds of job
fake_fails() { [[ " ${SKY_ALL_FAKE_FAIL:-} " == *" $1 "* ]]; }

do_eval() {                  # do_eval <job> <eval name> <config> <checkpoint> <target> [key=value...]
  local job="$1" ename="$2" config="$3" ckpt="$4" target="$5"; shift 5
  local data="" from="" rolls="" timing="" kv
  local -a ov=()
  for kv in "$@"; do
    case "$kv" in
      data=*) data="${kv#data=}";; from=*) from="${kv#from=}";; rolls=*) rolls="${kv#rolls=}";;
      timing=*) timing="${kv#timing=}";; ov=*) ov+=("${kv#ov=}");;
    esac
  done
  if grep -q '=== mean over recordings' "results/${ename}_test.txt" 2>/dev/null; then
    say "$ename: already evaluated"
  else
    if [ -n "$rolls" ] && [ ! -d "rolls/${ename}" ]; then
      [ -d "rolls/${rolls}" ] || fail "$job" "no rolls/${rolls} to reuse (eval ${rolls} must run first)"
      cp -r "rolls/${rolls}" "rolls/${ename}" || fail "$job" "could not copy rolls/${rolls}"
      say "$ename: reusing the model outputs of ${rolls}"
    fi
    say "$ename: evaluation (${ckpt}${data:+ on $data}${from:+, thresholds of $from}${timing:+, timing $timing}${ov[*]:+, ${ov[*]}}) -> logs/${ename}.log"
    if [ "$FAKE" = "1" ]; then
      fake_fails "$ename" && { echo "FAILED: evaluation -- fake failure" > "logs/${ename}.log"; fail "$job" "evaluation ${ename} failed" "logs/${ename}.log"; }
      mkdir -p results "out/${ename}_test" "rolls/${ename}/test"
      printf '=== mean over recordings (higher = better, 0..1) ===\n  headline: Note F1 (onset+pitch, 50 ms) = 0.5123 | 100 ms = 0.6234\n' > "results/${ename}_test.txt"
      echo "=== fake ${ename} done" > "logs/${ename}.log"
    else
      _EVAL_CHILD=1 DATA_CONFIG="$data" THRESHOLDS_FROM="$from" THRESHOLDS="" OVERRIDES="${ov[*]:-}" \
        TIMING="${timing:+1}" TIMING_GRID="$timing" \
        bash "$HERE/evaluate_run.sh" "$ename" "$config" "$ckpt" "$target" > "logs/${ename}.log" 2>&1 \
        || fail "$job" "evaluation ${ename} failed" "logs/${ename}.log"
    fi
    grep -q '=== mean over recordings' "results/${ename}_test.txt" 2>/dev/null \
      || fail "$job" "evaluation ${ename} ended without results" "logs/${ename}.log"
    say "$ename: $(headline "$ename")"
  fi
  # per-recording scores of the saved MIDI, the file paper/compare_runs.py reads
  if [ ! -s "results/${ename}_vs_baseline.csv" ]; then
    if [ "$FAKE" = "1" ]; then
      echo "record,pred:onset_f1@50" > "results/${ename}_vs_baseline.csv"
    else
      python -m pianovam_vision.score_midi --config "${data:-$config}" --split test --pred "out/${ename}_test" \
          --csv "results/${ename}_vs_baseline.csv" > "results/${ename}_score_midi.txt" 2>&1 \
        || fail "$job" "per-recording scoring of ${ename} failed" "results/${ename}_score_midi.txt"
    fi
  fi
}

do_train() {                 # do_train <run> <arch> <config> <eval name> <target> [overrides...]
  local run="$1" arch="$2" config="$3" ename="$4" target="$5"; shift 5
  local out="runs/${run}" pid
  if grep -q '^done\. best' "${out}/train.log" 2>/dev/null; then
    say "${run}: already trained"
  else
    pid="$(cat "${out}/run.pid" 2>/dev/null)"
    if alive "$pid"; then
      say "${run}: its training is still running (pid ${pid}); waiting for it"
    else
      precheck "$run" train "$run" "$arch $config $ename $target $*" 1
      say "${run}: training (${arch}, ${config}${*:+, $*}) -> ${out}/train.log"
      if [ "$FAKE" = "1" ]; then
        mkdir -p "$out"
        if fake_fails "$run"; then
          printf 'Traceback (most recent call last):\nRuntimeError: fake failure\n' >> "${out}/train.log"
        else
          printf '[epoch 0] train loss 0.1 | 1.0 min\ndone. best onset_f1_best=0.5000\n' >> "${out}/train.log"
          : > "${out}/best.pt"
        fi
        pid=""
      else
        CONFIG="$config" bash "$HERE/run_experiment.sh" "$run" "$arch" "$@" \
          || fail "$run" "the training did not start (see the lines above in the log)" "$LOG"
        pid="$(cat "${out}/run.pid" 2>/dev/null)"
      fi
      echo "train $run $(date +%s) ${pid}" > "$CUR"
    fi
    while alive "$pid"; do sleep "$JOB_POLL_S"; done
    grep -q '^done\. best' "${out}/train.log" 2>/dev/null \
      || fail "$run" "the training stopped before the end" "${out}/train.log"
    say "${run}: $(grep -h '^done\. best' "${out}/train.log" | tail -n 1)"
  fi
  [ -f "${out}/best.pt" ] || fail "$run" "no ${out}/best.pt after the training" "${out}/train.log"
  if ! grep -q '=== mean over recordings' "results/${ename}_test.txt" 2>/dev/null; then
    precheck "$run" eval "$ename" "$config ${out}/best.pt $target" 1
  fi
  echo "eval $run $(date +%s) ${ename}" > "$CUR"
  do_eval "$run" "$ename" "$config" "${out}/best.pt" "$target"
}

do_cmd() {                   # do_cmd <gpu: 1/0> <name> <output file> <command...>
  local gpu="$1" name="$2" outf="$3"; shift 3
  precheck "$name" cmd "$name" "$outf $*" "$gpu"
  mkdir -p "$(dirname "$outf")"
  say "${name}: $* > ${outf}"
  if [ "$FAKE" = "1" ]; then
    echo "fake output of: $*" > "$outf"
    fake_fails "$name" && { echo "Traceback: fake failure" >> "$outf"; fail "$name" "the command failed" "$outf"; }
  else
    "$@" > "$outf" 2>&1 || fail "$name" "the command failed (exit $?)" "$outf"
  fi
}

# ------------------------------------------------------------------ the runner itself
run_all() {
  if runner_alive && [ "$(runner_pid)" != "$$" ]; then
    echo "ERROR: the runner is already running (pid $(runner_pid))"; exit 1
  fi
  echo $$ > "$PIDF"
  trap 'say "runner stopped by a signal"; rm -f "$CUR"; exit 143' TERM INT
  say "runner started: ${JOBS} (root $(pwd))"
  local i kind name
  local -a f
  while :; do
    parse_jobs > logs/sky_all.parse 2>&1 || fail "(jobs file)" "the jobs file has errors" logs/sky_all.parse
    i=-1
    for k in "${!J_NAME[@]}"; do is_done "${J_NAME[$k]}" || { i=$k; break; }; done
    [ "$i" -ge 0 ] || break
    kind="${J_KIND[$i]}"; name="${J_NAME[$i]}"
    read -ra f <<< "${J_REST[$i]}"
    echo "$kind $name $(date +%s) $name" > "$CUR"
    ledger "$name" "$kind" started
    say "---- job ${name} (${kind})"
    case "$kind" in
      train) do_train "$name" "${f[@]}";;
      eval)  grep -q '=== mean over recordings' "results/${name}_test.txt" 2>/dev/null \
               || precheck "$name" eval "$name" "${J_REST[$i]}" 1
             do_eval "$name" "$name" "${f[@]}";;
      cmd)   do_cmd 0 "$name" "${f[@]}";;
      gcmd)  do_cmd 1 "$name" "${f[@]}";;
    esac
    : > "$MARKS/${name}.ok"
    ledger "$name" "$kind" done
    rm -f "$CUR"
  done
  {
    echo "SKY-Piano runner: every job of ${JOBS} is done ($(date '+%Y-%m-%d %H:%M'))."
    echo "On@50 / On@100 = onset+pitch F1 (%) on test, mean over recordings; valid = the"
    echo "checkpoint's validation score. Every run is listed (all seeds)."
    echo
    summary_table
  } > "$DONEF"
  rm -f "$CUR"
  say "all jobs done; table: cat ${DONEF}"
}

case "${1:-}" in
  start)
    parse_jobs || { echo "Fix the jobs file ($JOBS) first; nothing was started."; exit 1; }
    if runner_alive; then echo "The runner is already running (pid $(runner_pid)). Status: bash scripts/sky_all.sh status"; exit 1; fi
    if [ "$FAKE" != "1" ] && ! python -c "import torch" 2>/dev/null; then
      echo "ERROR: python cannot import torch: activate the environment first (source .venv/bin/activate)"; exit 1
    fi
    if [ -f "$FAILED" ]; then
      mv "$FAILED" "${FAILED}.$(date +%Y%m%d-%H%M%S)"
      echo "(the earlier failure report was kept as ${FAILED}.<date>)"
    fi
    rm -f "$DONEF"
    if [ "${SKY_ALL_FOREGROUND:-0}" = "1" ]; then
      run_all >> "$LOG" 2>&1; exit $?
    fi
    if command -v setsid >/dev/null 2>&1; then
      setsid nohup bash "$SELF" run >> "$LOG" 2>&1 < /dev/null &
    else
      nohup bash "$SELF" run >> "$LOG" 2>&1 < /dev/null &
    fi
    echo "SKY runner started in the background (pid $!)."
    echo "  status:  bash scripts/sky_all.sh status"
    echo "  log:     tail -f $LOG"
    echo "  stop:    bash scripts/sky_all.sh stop"
    ;;
  run)
    run_all
    ;;
  stop)
    pid="$(runner_pid)"
    if ! runner_alive; then echo "The runner is not running."; fi
    if [ -f "$CUR" ]; then
      read -r ckind cname _ <<< "$(cat "$CUR")"
      tp="$(cat "runs/${cname}/run.pid" 2>/dev/null)"
      if [ "$ckind" = train ] && alive "$tp"; then
        kill "$tp" && echo "stopped the training ${cname} (pid ${tp}); it resumes from its last epoch on the next start"
      fi
    fi
    if runner_alive; then
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
      pkill -TERM -P "$pid" 2>/dev/null
      echo "stopped the runner (pid ${pid}) and the job it was running"
      ledger "(runner)" "-" stopped
    fi
    rm -f "$CUR"
    ;;
  status)
    pid="$(runner_pid)"
    if runner_alive; then echo "runner: RUNNING (pid ${pid}); log: tail -f $LOG"
    else echo "runner: not running"; fi
    if [ -f "$FAILED" ]; then
      echo; echo "LAST RUN FAILED:"; head -n 4 "$FAILED" | sed 's/^/  /'; echo "  (full report: cat $FAILED)"
    fi
    if [ -f "$CUR" ] && runner_alive; then
      read -r ckind cname csince _ <<< "$(cat "$CUR")"
      echo; echo "now: ${ckind} ${cname} since $(date -d "@${csince}" '+%m-%d %H:%M' 2>/dev/null || echo "$csince")"
      if [ "$ckind" = train ]; then
        tl="runs/${cname}/train.log"
        ne="$(grep -c '^\[epoch [0-9]*\] valid' "$tl" 2>/dev/null)"
        te="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['train']['epochs'])" "runs/${cname}/config.json" 2>/dev/null || echo "?")"
        echo "  epochs done: ${ne:-0} of ${te}"
        grep -h '^\[epoch [0-9]*\] train loss' "$tl" 2>/dev/null | tail -n 1 | sed 's/^/  last: /'
        grep -h 'new best' "$tl" 2>/dev/null | tail -n 1 | sed 's/^/  /'
      elif [ "$ckind" = eval ]; then
        tail -n 3 "logs/$(awk '{print $4}' "$CUR").log" 2>/dev/null | sed 's/^/  /'
      fi
    fi
    echo
    if parse_jobs > /dev/null 2>&1; then summary_table; else echo "(the jobs file has errors: bash scripts/sky_all.sh dry)"; fi
    ;;
  dry)
    echo "jobs file: ${JOBS}   (root $(pwd))"
    parse_jobs || { echo; echo "NOT OK: fix the jobs file."; exit 1; }
    em="${EPOCH_MIN:-$(cat logs/preflight_sky.epoch_min 2>/dev/null || echo 6)}"
    vm="${EVAL_MIN:-10}"
    # leave-one-player-out folds train on ~1.8x the clips: their own epoch / evaluation time
    # (preflight_v2n_lopo.sh); a V2N training: the time its smoke measured
    eml="$(cat logs/preflight_lopo.epoch_min 2>/dev/null || awk -v m="$em" 'BEGIN{print 1.8 * m}')"
    vml="$(cat logs/preflight_lopo.eval_min 2>/dev/null || echo "$vm")"
    v2h="$(cat logs/v2n_train.hours 2>/dev/null || echo 72)"
    total=0; nmiss=0; n=0
    declare -A made=()
    printf '\n%-4s %-26s %-5s %-6s %7s  %s\n' "#" job kind state "~hours" "what"
    for i in "${!J_NAME[@]}"; do
      kind="${J_KIND[$i]}"; name="${J_NAME[$i]}"; rest="${J_REST[$i]}"
      read -ra f <<< "$rest"
      n=$((n + 1))
      ename="$name"; [ "$kind" = train ] && ename="${f[2]}"
      if is_done "$name"; then state=done; h=0; else
        state="to do"
        jm_e="$em"; jm_v="$vm"
        case "$rest" in *configs/sky_lopo_*) jm_e="$eml"; jm_v="$vml";; esac
        case "$kind" in
          train)
            ep="$(cd "$REPO" && python -c "import sys; from pianovam_vision.config import load_config; print(load_config(sys.argv[1], sys.argv[2:])['train']['epochs'])" "$ROOT/${f[1]}" "${f[@]:4}" 2>/dev/null || echo 25)"
            h="$(awk -v e="$ep" -v m="$jm_e" -v v="$jm_v" 'BEGIN{printf "%.1f", (e * m + v) / 60}')"
            what="train ${f[1]} (${ep} epochs) ${f[*]:4} -> eval ${f[2]}";;
          eval)
            case " $rest " in *" rolls="*) h="$(awk -v v="$jm_v" 'BEGIN{printf "%.1f", v / 3 / 60}')";;
                              *) h="$(awk -v v="$jm_v" 'BEGIN{printf "%.1f", v / 60}')";; esac
            what="eval ${f[1]} with ${f[0]} ${f[*]:3}";;
          cmd) h=0.0; what="${f[*]:1} > ${f[0]}";;
          gcmd)
            case " $rest " in
              *"/v2n_sky.sh train "*) h="$(awk -v t="$v2h" 'BEGIN{printf "%.1f", t + 0.3}')";;
              *"/v2n_sky.sh zeroshot "*) h=0.3;;
              *) h=0.0;;
            esac
            what="GPU ${f[*]:1} > ${f[0]}";;
        esac
        total="$(awk -v a="$total" -v b="$h" 'BEGIN{print a + b}')"
      fi
      [ "$state" = done ] && what="$(result_of "$kind" "$name" "$rest")"
      printf '%-4s %-26s %-5s %-6s %7s  %s\n' "$n" "$name" "$kind" "$state" "$h" "$what"
      if [ "$state" != done ]; then
        jm=0
        while IFS=$'\t' read -r mpath mwhat; do
          [ -n "$mpath" ] || continue
          if [ -n "${made[$mpath]:-}" ]; then
            echo "        (input ${mpath} comes from job ${made[$mpath]})"
          else
            echo "        MISSING: ${mwhat} ${mpath}"; jm=1
          fi
        done <<< "$(missing_inputs "$kind" "$ename" "$rest")"
        nmiss=$((nmiss + jm))
      fi
      while read -r mpath; do made[$mpath]="$n ($name)"; done <<< "$(made_by "$kind" "$name" "$rest")"
    done
    echo
    echo "time for what is left: about $(awk -v t="$total" 'BEGIN{printf "%.0f h = %.1f days", t, t / 24}') of GPU time" \
         "(${em} min per training epoch, ${vm} min per evaluation; folds ${eml} / ${vml} min; a V2N training" \
         "${v2h} h; measured by preflight_sky.sh / preflight_v2n_lopo.sh)"
    if [ "$nmiss" -gt 0 ]; then
      echo "NOT OK: ${nmiss} job(s) miss an input (above). Inputs made by an earlier job of the list are fine."
      exit 1
    fi
    echo "OK: the jobs file is valid and every input exists."
    ;;
  *)
    sed -n '2,40p' "$SELF"; exit 1
    ;;
esac
