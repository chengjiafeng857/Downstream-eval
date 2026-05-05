#!/usr/bin/env bash
set -euo pipefail

EXPECTED_COMMIT="b281b0921b636bc36ad05c0b0b0763bd6dd43463"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARNESS_DIR="${OLD_LM_EVAL_DIR:-${SCRIPT_DIR}/lm-evaluation-harness-${EXPECTED_COMMIT:0:7}}"
VENV_DIR="${UV_VENV_DIR:-${SCRIPT_DIR}/.venv}"
PYTHON_BIN="${PYTHON:-}"

MODEL_PATH="${MODEL_PATH:-${1:-}}"
OUTPUT_DIR="${OUTPUT_DIR:-${2:-}}"
REVISION="${REVISION:-${3:-}}"
BATCH_SIZE="${BATCH_SIZE:-${4:-1}}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${5:-}}"
MODEL_NAME="${MODEL_NAME:-$(basename "${MODEL_PATH:-model}")}"

if [[ -z "${PYTHON_BIN}" && -x "${VENV_DIR}/bin/python" ]]; then
  PYTHON_BIN="${VENV_DIR}/bin/python"
elif [[ -z "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python"
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    echo "ERROR: no Python is available. Run setup_old_lm_eval.sh first to create the uv venv." >&2
    exit 2
  fi
fi

usage() {
  cat <<USAGE
Usage:
  MODEL_PATH=/path/or/hf-id OUTPUT_DIR=outputs/name [REVISION=rev] [BATCH_SIZE=1] [TOKENIZER_PATH=repo] $0
  $0 /path/or/hf-id outputs/name [revision] [batch_size] [tokenizer_path]

Runs the archived Open LLM Leaderboard v1 task set with per-task few-shot counts.
USAGE
}

require_harness() {
  if [[ ! -d "${HARNESS_DIR}/.git" ]]; then
    echo "ERROR: missing old harness checkout at ${HARNESS_DIR}. Run setup_old_lm_eval.sh first or set OLD_LM_EVAL_DIR." >&2
    exit 2
  fi
  local actual_commit
  actual_commit="$(git -C "${HARNESS_DIR}" rev-parse HEAD)"
  if [[ "${actual_commit}" != "${EXPECTED_COMMIT}" ]]; then
    echo "ERROR: expected lm-evaluation-harness commit ${EXPECTED_COMMIT}, got ${actual_commit}" >&2
    exit 2
  fi
}

verify_tasks() {
  (cd "${HARNESS_DIR}" && "${PYTHON_BIN}" - <<'PY')
from lm_eval import tasks
required = ["arc_challenge", "hellaswag", "truthfulqa_mc", "winogrande", "gsm8k"]
missing = [name for name in required if name not in tasks.ALL_TASKS]
mmlu = [name for name in tasks.ALL_TASKS if name.startswith("hendrycksTest-")]
if missing:
    raise SystemExit(f"ERROR: missing pinned harness tasks: {missing}")
if len(mmlu) != 57:
    raise SystemExit(f"ERROR: expected 57 hendrycksTest-* MMLU tasks, found {len(mmlu)}")
print("Verified Open LLM Leaderboard v1 task names:")
for name in required:
    print(f"  {name}")
print("  hendrycksTest-*")
PY
}

assert_no_modern_cli() {
  if grep -nE '^[[:space:]]*[l]m_eval([[:space:]]|$)|-m[[:space:]]+[l]m_eval([[:space:]]|$)' "$0" >/dev/null; then
    echo "ERROR: this script contains a modern evaluator CLI invocation. Use the pinned main.py path only." >&2
    exit 2
  fi
}

run_task() {
  local task="$1"
  local shots="$2"
  local output_name="$3"

  if [[ "${task}" == "gsm8k" && "${shots}" != "5" ]]; then
    echo "ERROR: GSM8K in Open LLM Leaderboard v1 mode must be 5-shot." >&2
    exit 2
  fi

  echo "Running task=${task} num_fewshot=${shots}"
  (
    cd "${HARNESS_DIR}"
    "${PYTHON_BIN}" main.py \
      --model=hf-causal-experimental \
      --model_args="${MODEL_ARGS}" \
      --tasks="${task}" \
      --num_fewshot="${shots}" \
      --batch_size="${BATCH_SIZE}" \
      --output_path="${OUTPUT_DIR}/${output_name}.json"
  )
}

if [[ -z "${MODEL_PATH}" || -z "${OUTPUT_DIR}" ]]; then
  usage >&2
  exit 2
fi

require_harness
verify_tasks
assert_no_modern_cli

mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"
MODEL_ARGS="pretrained=${MODEL_PATH},use_accelerate=True"
if [[ -n "${REVISION}" ]]; then
  MODEL_ARGS="${MODEL_ARGS},revision=${REVISION}"
fi
if [[ -n "${TOKENIZER_PATH}" ]]; then
  MODEL_ARGS="${MODEL_ARGS},tokenizer=${TOKENIZER_PATH}"
fi

run_task "arc_challenge" 25 "arc_challenge_25shot"
run_task "hellaswag" 10 "hellaswag_10shot"
run_task "hendrycksTest-*" 5 "mmlu_hendrycksTest_5shot"
run_task "truthfulqa_mc" 0 "truthfulqa_mc_0shot"
run_task "winogrande" 5 "winogrande_5shot"
run_task "gsm8k" 5 "gsm8k_5shot"

"${PYTHON_BIN}" "${SCRIPT_DIR}/parse_results.py" \
  --input "${OUTPUT_DIR}"/*.json \
  --model-name "${MODEL_NAME}" \
  --output-csv "${OUTPUT_DIR}/normalized_results.csv" \
  --summary-md "${OUTPUT_DIR}/summary.md"
