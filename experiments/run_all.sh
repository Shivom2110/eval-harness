#!/usr/bin/env bash
# Re-run every experiment in the evaluation report and save the results in
# experiments/results/. Needs Ollama running with llama3.2:3b and qwen2.5:3b pulled.
#
#   bash experiments/run_all.sh            # everything (about 15 minutes on an M2)
#   SKIP_BASELINES=1 bash experiments/run_all.sh   # do not touch baseline.json
#
# Exit codes are recorded, not treated as script failures: several experiments are
# *supposed* to FAIL (that is what they demonstrate).
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=experiments/results
mkdir -p "$OUT"
SUMMARY="$OUT/exit_codes.txt"
: > "$SUMMARY"
LLAMA=llama3.2:3b
QWEN=qwen2.5:3b

run() {  # run <name> <args...>
  local name=$1; shift
  echo "=== $name: run_eval.py $*"
  "$PY" src/run_eval.py --quiet --experiment "$name" --output "$OUT/$name.json" "$@" \
    | grep -E "^(Mode|Dataset|Accuracy|Latency|Invalid|RESULT|  - |Baseline|Refused|refused)"
  local code=${PIPESTATUS[0]}
  echo "exit=$code"
  echo "$name exit=$code" >> "$SUMMARY"
}

baseline() {  # record a baseline from a production run (refused if below 0.80 or lower)
  if [ "${SKIP_BASELINES:-0}" != "1" ]; then
    "$PY" src/run_eval.py --quiet --update-baseline "$@" | grep -iE "baseline|refused"
  fi
}

# --- A/B: mock classifier, normal and with the billing rule switched off
run A_mock_golden --mode mock
run B_mock_broken_billing --mode mock --mock-variant broken-billing

# --- Prompt selection on the expanded DEV split only (both models, all candidates)
for p in v1 v2 v2b v3; do
  run "dev_llama_${p}" --mode ollama --model $LLAMA --prompt $p --dataset expanded --split dev
  run "dev_qwen_${p}"  --mode ollama --model $QWEN  --prompt $p --dataset expanded --split dev
done

# --- C/D: original vs improved (production) prompt on the original golden set
run C_llama_golden_v1 --mode ollama --model $LLAMA --prompt v1
run D_llama_golden_v3 --mode ollama --model $LLAMA --prompt v3
run D2_llama_golden_v2 --mode ollama --model $LLAMA --prompt v2

# --- Model comparison on golden (same prompt, settings and scoring)
run F_qwen_golden_v1 --mode ollama --model $QWEN --prompt v1
run F_qwen_golden_v3 --mode ollama --model $QWEN --prompt v3

# --- Held-out TEST split, evaluated once with the frozen prompt
run H_llama_test_v1 --mode ollama --model $LLAMA --prompt v1 --dataset expanded --split test
run H_llama_test_v3 --mode ollama --model $LLAMA --prompt v3 --dataset expanded --split test
run H_qwen_test_v1  --mode ollama --model $QWEN  --prompt v1 --dataset expanded --split test
run H_qwen_test_v3  --mode ollama --model $QWEN  --prompt v3 --dataset expanded --split test
run H_mock_test     --mode mock --dataset expanded --split test

# --- Accept the production-prompt runs as per-model, per-dataset baselines
baseline --mode ollama --model $LLAMA --prompt v3
baseline --mode ollama --model $QWEN  --prompt v3
baseline --mode ollama --model $LLAMA --prompt v3 --dataset expanded --split test
baseline --mode ollama --model $QWEN  --prompt v3 --dataset expanded --split test

# --- E: deliberately degraded prompts, judged against the accepted Llama baseline
run E1_llama_golden_degraded_no_definitions --mode ollama --model $LLAMA --prompt degraded-no-definitions
run E2_llama_golden_degraded_swapped        --mode ollama --model $LLAMA --prompt degraded-swapped
run E1_qwen_golden_degraded_no_definitions  --mode ollama --model $QWEN  --prompt degraded-no-definitions

# --- Repeatability: the production run again, now gated against its own baseline
run R_llama_golden_v3_rerun --mode ollama --model $LLAMA --prompt v3

echo
echo "Exit codes:"; cat "$SUMMARY"
