#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZEROEVAL_DIR="${ZEROEVAL_DIR:-${SCRIPT_DIR}/ZeroEval}"
VENV_DIR="${UV_VENV_DIR:-${SCRIPT_DIR}/.venv}"
PYTHON_BIN="${PYTHON:-}"

MODEL_PATH="${MODEL_PATH:-${1:-}}"
MODEL_NAME="${MODEL_NAME:-${2:-$(basename "${MODEL_PATH:-model}")}}"
OUTPUT_DIR="${OUTPUT_DIR:-${3:-${SCRIPT_DIR}/outputs/${MODEL_NAME}}}"
SHARDS="${SHARDS:-1}"
ENGINE="${ENGINE:-vllm}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
RUN_NAME="${RUN_NAME:-appendix_j_${MODEL_NAME}}"
TASKS="${TASKS:-gsm,mmlu-redux}"

if [[ -z "${PYTHON_BIN}" && -x "${VENV_DIR}/bin/python" ]]; then
  PYTHON_BIN="${VENV_DIR}/bin/python"
elif [[ -z "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python"
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    echo "ERROR: no Python is available. Run setup_zeroeval.sh first to create the uv venv." >&2
    exit 2
  fi
fi

usage() {
  cat <<USAGE
Usage:
  MODEL_PATH=/path/or/hf-id MODEL_NAME=name OUTPUT_DIR=eval/zeroeval_appendix_j/outputs/name $0
  $0 /path/or/hf-id name output_dir

Optional:
  SHARDS=1 ENGINE=vllm BATCH_SIZE=4 MAX_TOKENS=4096 TASKS=gsm,mmlu-redux

This is only for SimPO Appendix J-style ZeroEval zero-shot GSM/MMLU reporting.
Do not compare these numbers directly with Table 9 GSM8K 5-shot numbers.
USAGE
}

if [[ -z "${MODEL_PATH}" ]]; then
  usage >&2
  exit 2
fi

if [[ ! -d "${ZEROEVAL_DIR}/.git" ]]; then
  echo "ERROR: missing ZeroEval checkout at ${ZEROEVAL_DIR}. Run setup_zeroeval.sh first or set ZEROEVAL_DIR." >&2
  exit 2
fi

ZEROEVAL_COMMIT_ACTUAL="$(git -C "${ZEROEVAL_DIR}" rev-parse HEAD)"
mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"
echo "${ZEROEVAL_COMMIT_ACTUAL}" > "${OUTPUT_DIR}/zeroeval_commit.txt"

IFS=',' read -r -a TASK_ARRAY <<< "${TASKS}"
for task in "${TASK_ARRAY[@]}"; do
  if [[ "${task}" != "gsm" && "${task}" != "mmlu-redux" ]]; then
    echo "ERROR: this Appendix J wrapper only allows ZeroEval tasks 'gsm' and 'mmlu-redux', got '${task}'." >&2
    exit 2
  fi
  echo "Running ZeroEval task=${task} model=${MODEL_PATH} commit=${ZEROEVAL_COMMIT_ACTUAL}"
  (
    cd "${ZEROEVAL_DIR}"
    bash zero_eval_local.sh \
      -d "${task}" \
      -m "${MODEL_PATH}" \
      -p "${MODEL_NAME}" \
      -s "${SHARDS}" \
      -f "${ENGINE}" \
      -b "${BATCH_SIZE}" \
      -x "${MAX_TOKENS}" \
      -r "${RUN_NAME}"

    if [[ "${task}" == "gsm" ]]; then
      "${PYTHON_BIN}" src/evaluation/math_eval.py gsm || true
    else
      "${PYTHON_BIN}" src/evaluation/mcqa_eval.py mmlu-redux || true
    fi
  )

  src_json="${ZEROEVAL_DIR}/result_dirs/${task}/${RUN_NAME}/${MODEL_NAME}.json"
  if [[ -f "${src_json}" ]]; then
    cp "${src_json}" "${OUTPUT_DIR}/${task}_${MODEL_NAME}.json"
  else
    echo "WARNING: expected ZeroEval result JSON not found at ${src_json}" >&2
  fi

  summary_json="${ZEROEVAL_DIR}/result_dirs/${task}.summary.json"
  summary_md="${ZEROEVAL_DIR}/result_dirs/${task}.summary.md"
  [[ -f "${summary_json}" ]] && cp "${summary_json}" "${OUTPUT_DIR}/${task}.summary.json"
  [[ -f "${summary_md}" ]] && cp "${summary_md}" "${OUTPUT_DIR}/${task}.summary.md"
done

cat > "${OUTPUT_DIR}/README_ZEROEVAL_APPENDIX_J.txt" <<EOF
ZeroEval Appendix J output.

Model: ${MODEL_NAME}
Model path: ${MODEL_PATH}
ZeroEval commit: ${ZEROEVAL_COMMIT_ACTUAL}
Tasks: ${TASKS}
Run name: ${RUN_NAME}

These are ZeroEval zero-shot JSON-prompt results. They are intentionally separate
from Open LLM Leaderboard v1 Table 9 GSM8K 5-shot outputs.
EOF

echo "ZeroEval Appendix J outputs written to ${OUTPUT_DIR}"
