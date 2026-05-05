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
NUM_FEWSHOT="${NUM_FEWSHOT:-5}"
WRITE_OUT="${WRITE_OUT:-0}"
SAMPLE_LIMIT="${SAMPLE_LIMIT:-50}"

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

This is the archived Open LLM Leaderboard v1 GSM8K 5-shot path only.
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

verify_task() {
  (cd "${HARNESS_DIR}" && "${PYTHON_BIN}" - <<'PY')
from lm_eval import tasks
if "gsm8k" not in tasks.ALL_TASKS:
    raise SystemExit("ERROR: pinned harness does not expose task 'gsm8k'")
PY
}

assert_no_modern_cli() {
  if grep -nE '^[[:space:]]*[l]m_eval([[:space:]]|$)|-m[[:space:]]+[l]m_eval([[:space:]]|$)' "$0" >/dev/null; then
    echo "ERROR: this script contains a modern evaluator CLI invocation. Use the pinned main.py path only." >&2
    exit 2
  fi
}

if [[ -z "${MODEL_PATH}" || -z "${OUTPUT_DIR}" ]]; then
  usage >&2
  exit 2
fi

if [[ "${NUM_FEWSHOT}" != "5" ]]; then
  echo "ERROR: Open LLM Leaderboard v1 GSM8K reproduction must use NUM_FEWSHOT=5, got ${NUM_FEWSHOT}" >&2
  exit 2
fi

require_harness
verify_task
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

RESULT_JSON="${OUTPUT_DIR}/gsm8k.json"
echo "Running archived harness GSM8K 5-shot for ${MODEL_PATH}"
if [[ -n "${TOKENIZER_PATH}" ]]; then
  echo "Tokenizer override: ${TOKENIZER_PATH}"
fi
echo "Output: ${RESULT_JSON}"

(
  cd "${HARNESS_DIR}"
  "${PYTHON_BIN}" main.py \
    --model=hf-causal-experimental \
    --model_args="${MODEL_ARGS}" \
    --tasks=gsm8k \
    --num_fewshot=5 \
    --batch_size="${BATCH_SIZE}" \
    --output_path="${RESULT_JSON}"
)

"${PYTHON_BIN}" "${SCRIPT_DIR}/parse_results.py" \
  --input "${RESULT_JSON}" \
  --model-name "${MODEL_NAME}" \
  --output-csv "${OUTPUT_DIR}/normalized_results.csv" \
  --summary-md "${OUTPUT_DIR}/summary.md"

if [[ "${WRITE_OUT}" == "1" ]]; then
  SAMPLE_DIR="${OUTPUT_DIR}/raw_samples_50"
  mkdir -p "${SAMPLE_DIR}"
  echo "Running separate write_out sample pass for ${SAMPLE_LIMIT} GSM8K examples. Do not report this limited metric."
  (
    cd "${HARNESS_DIR}"
    "${PYTHON_BIN}" main.py \
      --model=hf-causal-experimental \
      --model_args="${MODEL_ARGS}" \
      --tasks=gsm8k \
      --num_fewshot=5 \
      --batch_size="${BATCH_SIZE}" \
      --limit="${SAMPLE_LIMIT}" \
      --write_out \
      --output_base_path="${SAMPLE_DIR}" \
      --output_path="${SAMPLE_DIR}/gsm8k_50sample_metric_do_not_report.json"
  )
fi
