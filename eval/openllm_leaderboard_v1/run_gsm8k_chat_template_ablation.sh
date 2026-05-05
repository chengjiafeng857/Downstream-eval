#!/usr/bin/env bash
set -euo pipefail

EXPECTED_COMMIT="b281b0921b636bc36ad05c0b0b0763bd6dd43463"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARNESS_DIR="${OLD_LM_EVAL_DIR:-${SCRIPT_DIR}/lm-evaluation-harness-${EXPECTED_COMMIT:0:7}}"
VENV_DIR="${UV_VENV_DIR:-${SCRIPT_DIR}/.venv}"
PYTHON_BIN="${PYTHON:-}"

MODEL_PATH="${MODEL_PATH:-${1:-}}"
OUTPUT_DIR="${OUTPUT_DIR:-${2:-}}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${3:-}}"
REVISION="${REVISION:-}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MODEL_NAME="${MODEL_NAME:-$(basename "${MODEL_PATH:-model}")}"
CHAT_TEMPLATE_SYSTEM_PROMPT="${CHAT_TEMPLATE_SYSTEM_PROMPT:-}"

if [[ -z "${PYTHON_BIN}" && -x "${VENV_DIR}/bin/python" ]]; then
  PYTHON_BIN="${VENV_DIR}/bin/python"
elif [[ -z "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python"
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "ERROR: no Python is available. Run setup_old_lm_eval.sh first." >&2
  exit 2
fi

usage() {
  cat <<USAGE
Usage:
  MODEL_PATH=repo OUTPUT_DIR=outputs/chat_ablation TOKENIZER_PATH=tokenizer_repo $0

This is a non-Table-9 chat-template ablation. It runs GSM8K 5-shot through the
old harness task but wraps prompts with tokenizer.apply_chat_template.
USAGE
}

if [[ -z "${MODEL_PATH}" || -z "${OUTPUT_DIR}" ]]; then
  usage >&2
  exit 2
fi

if [[ ! -d "${HARNESS_DIR}/.git" ]]; then
  echo "ERROR: missing old harness checkout at ${HARNESS_DIR}. Run setup_old_lm_eval.sh first." >&2
  exit 2
fi

ACTUAL_COMMIT="$(git -C "${HARNESS_DIR}" rev-parse HEAD)"
if [[ "${ACTUAL_COMMIT}" != "${EXPECTED_COMMIT}" ]]; then
  echo "ERROR: expected lm-evaluation-harness commit ${EXPECTED_COMMIT}, got ${ACTUAL_COMMIT}" >&2
  exit 2
fi

"${PYTHON_BIN}" "${SCRIPT_DIR}/patch_chat_template_ablation.py" --harness-dir "${HARNESS_DIR}"

mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"

MODEL_ARGS="pretrained=${MODEL_PATH},use_accelerate=True,apply_chat_template=True"
if [[ -n "${TOKENIZER_PATH}" ]]; then
  MODEL_ARGS="${MODEL_ARGS},tokenizer=${TOKENIZER_PATH}"
fi
if [[ -n "${REVISION}" ]]; then
  MODEL_ARGS="${MODEL_ARGS},revision=${REVISION}"
fi
if [[ -n "${CHAT_TEMPLATE_SYSTEM_PROMPT}" ]]; then
  MODEL_ARGS="${MODEL_ARGS},chat_template_system_prompt=${CHAT_TEMPLATE_SYSTEM_PROMPT}"
fi

RESULT_JSON="${OUTPUT_DIR}/gsm8k_chat_template_ablation.json"
echo "Running chat-template ablation for ${MODEL_PATH}"
echo "Tokenizer: ${TOKENIZER_PATH:-<model default>}"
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
  --model-path "${MODEL_PATH}" \
  --evaluator "openllm_leaderboard_v1_chat_template_ablation" \
  --evaluator-commit "${EXPECTED_COMMIT}+local_chat_template_patch" \
  --output-csv "${OUTPUT_DIR}/normalized_results.csv" \
  --summary-md "${OUTPUT_DIR}/summary.md"
