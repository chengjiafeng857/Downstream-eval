#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_ROOT="${RUN_ROOT:-${SCRIPT_DIR}/outputs/table9_gsm8k_compare_$(date -u +%Y%m%dT%H%M%SZ)}"
BATCH_SIZE="${BATCH_SIZE:-1}"
REVISION="${REVISION:-}"
VENV_DIR="${UV_VENV_DIR:-${SCRIPT_DIR}/.venv}"
PYTHON_BIN="${PYTHON:-}"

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
  SFT=/path/sft DPO=/path/dpo SIMPO=/path/simpo OUR=/path/ours $0

Optional:
  RUN_ROOT=eval/openllm_leaderboard_v1/outputs/compare
  BATCH_SIZE=1
  REVISION=<shared revision>
  WRITE_OUT=1 SAMPLE_LIMIT=50
USAGE
}

declare -A MODELS=(
  [SFT]="${SFT:-}"
  [DPO]="${DPO:-}"
  [SimPO]="${SIMPO:-${SimPO:-}}"
  [our_method]="${OUR:-${OUR_METHOD:-}}"
)

for label in SFT DPO SimPO our_method; do
  if [[ -z "${MODELS[$label]}" ]]; then
    usage >&2
    echo "ERROR: missing model path for ${label}" >&2
    exit 2
  fi
done

mkdir -p "${RUN_ROOT}"
RUN_ROOT="$(cd "${RUN_ROOT}" && pwd)"
for label in SFT DPO SimPO our_method; do
  out_dir="${RUN_ROOT}/${label}"
  MODEL_NAME="${label}" MODEL_PATH="${MODELS[$label]}" OUTPUT_DIR="${out_dir}" REVISION="${REVISION}" BATCH_SIZE="${BATCH_SIZE}" \
    "${SCRIPT_DIR}/run_gsm8k.sh"
done

"${PYTHON_BIN}" "${SCRIPT_DIR}/parse_results.py" \
  --input "${RUN_ROOT}"/*/gsm8k.json \
  --output-csv "${RUN_ROOT}/gsm8k_comparison_normalized.csv" \
  --summary-md "${RUN_ROOT}/gsm8k_comparison_summary.md"

echo "Comparison outputs written to ${RUN_ROOT}"
