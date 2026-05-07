#!/usr/bin/env bash
# ---------------------------------------------------------------
# TRIAD parallel launcher
#
# Runs the two MCQ prompts by default:
#   - P_main: normal closed-form answer
#   - P_alt2: CoT closed-form answer
#
# Optionally also runs P_open open-ended answers and sends them to the
# AI judge pipeline after inference finishes.
#
# Usage:
#   bash run_batch_parallel.sh                         # MCQ normal + CoT
#   RUN_OPEN=1 RUN_JUDGE=1 bash run_batch_parallel.sh  # plus open answer + AI judge
#   bash run_batch_parallel.sh --limit 10              # quick subset test
#   MODELS="gemini-2.5-flash gemini-3-pro" \
#     bash run_batch_parallel.sh                       # custom model subset
#   CONCURRENCY=8 bash run_batch_parallel.sh           # raise per-worker threads
#
# Logs go to  runs/_logs/<model>__<prompt>.log
#
# NOTE: gemini-3.1-pro and gemini-2.5-pro were both dropped from the
#       default MODELS list because their AIHub routes returned
#       code=1021 / code=2000 on every request as of 2026-05-02
#       (single-threaded, nothing to do with our code). Re-add them
#       to MODELS if the routes recover.
# ---------------------------------------------------------------
set -u  # NOTE: do NOT set -e; we want failures of one worker not to kill others

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

: "${MODELS:=gemini-2.5-flash gemini-3-flash gemini-3-pro qwen3.5-omni-plus}"
: "${MCQ_PROMPTS:=P_main P_alt2}"
: "${CLIENT:=aihub}"
: "${CONCURRENCY:=4}"    # per-worker thread pool size
: "${RUN_OPEN:=0}"       # 1 = also run P_open open-ended inference
: "${RUN_JUDGE:=0}"      # 1 = judge P_open after all inference workers finish
: "${JUDGE_WORKERS:=4}"

LOG_DIR="runs/_logs"
mkdir -p "$LOG_DIR" "runs/_shadow"

extra_args=("$@")   # forward --limit / --timeout / etc. to every worker

pids=()
tags=()

echo "[launcher] starting grid at $(date '+%F %T')"
echo "[launcher] models       : $MODELS"
echo "[launcher] mcq prompts  : $MCQ_PROMPTS"
echo "[launcher] run open     : $RUN_OPEN"
echo "[launcher] run judge    : $RUN_JUDGE"
echo "[launcher] concurrency : $CONCURRENCY (per inference worker)"
echo "[launcher] extra        : ${extra_args[*]:-(none)}"
echo

launch_eval() {
    local model="$1"
    local prompt="$2"
    local mode="$3"
    local tag="${model}__${prompt}"
    local log="${LOG_DIR}/${tag}.log"

    (
        echo "==== ${tag} mode=${mode} started $(date '+%F %T') ===="
        python3 run_eval.py \
            --client      "$CLIENT" \
            --model       "$model" \
            --prompt      "$prompt" \
            --mode        "$mode" \
            --concurrency "$CONCURRENCY" \
            ${extra_args[@]+"${extra_args[@]}"}
        echo "==== ${tag} mode=${mode} exit=$? at $(date '+%F %T') ===="
    ) >"$log" 2>&1 &

    local pid=$!
    pids+=("$pid")
    tags+=("$tag")
    echo "  [launched] pid=$pid  tag=$tag  mode=$mode  log=$log"
}

for m in $MODELS; do
    for p in $MCQ_PROMPTS; do
        launch_eval "$m" "$p" "mcq"
    done
    if [ "$RUN_OPEN" = "1" ]; then
        launch_eval "$m" "P_open" "open"
    fi
done

echo
echo "[launcher] ${#pids[@]} workers running. Monitor with:"
echo "   tail -f $LOG_DIR/*.log"
echo

# Wait for all, collect exit codes
fail=0
for i in "${!pids[@]}"; do
    pid="${pids[$i]}"
    tag="${tags[$i]}"
    if wait "$pid"; then
        echo "[done ] $tag  (pid=$pid)"
    else
        rc=$?
        echo "[FAIL ] $tag  (pid=$pid rc=$rc)  see ${LOG_DIR}/${tag}.log"
        fail=$((fail + 1))
    fi
done

echo

if [ "$RUN_JUDGE" = "1" ]; then
    if [ "$RUN_OPEN" != "1" ]; then
        echo "[judge] RUN_JUDGE=1 but RUN_OPEN!=1; judging existing runs/*__P_open.json files."
    fi
    if [ "$fail" -ne 0 ]; then
        echo "[judge] skipped because ${fail} inference worker(s) failed."
    else
        judge_log="${LOG_DIR}/judge_P_open.log"
        echo "[judge] starting AI judge for P_open at $(date '+%F %T')  log=$judge_log"
        if python3 run_judge.py --models $MODELS --workers "$JUDGE_WORKERS" >"$judge_log" 2>&1; then
            echo "[judge] finished. Aggregating OE accuracy."
            python3 compute_oe_accuracy.py --csv "runs/_judge/oe_accuracy.csv" | tee "${LOG_DIR}/oe_accuracy.log"
        else
            rc=$?
            echo "[judge] FAILED rc=$rc; see $judge_log"
            fail=$((fail + 1))
        fi
    fi
fi

echo

echo "[launcher] finished at $(date '+%F %T').  ${fail} worker(s) failed."
exit "$fail"
