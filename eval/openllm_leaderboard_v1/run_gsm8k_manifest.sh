#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${MANIFEST:-${1:-}}"
RUN_ROOT="${RUN_ROOT:-${2:-${SCRIPT_DIR}/outputs/gsm8k_manifest_$(date -u +%Y%m%dT%H%M%SZ)}}"
BATCH_SIZE="${BATCH_SIZE:-1}"
REVISION="${REVISION:-}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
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
  MANIFEST=eval/openllm_leaderboard_v1/model_manifests/all_gsm8k.tsv \\
  RUN_ROOT=eval/openllm_leaderboard_v1/outputs/all_families_gsm8k \\
  TOKENIZER_PATH=optional-shared-tokenizer-repo \\
  BATCH_SIZE=1 \\
  $0

Manifest format:
  family<TAB>method<TAB>model_path

Comment lines starting with # and a header line are skipped.
USAGE
}

if [[ -z "${MANIFEST}" || ! -f "${MANIFEST}" ]]; then
  usage >&2
  exit 2
fi

mkdir -p "${RUN_ROOT}"
RUN_ROOT="$(cd "${RUN_ROOT}" && pwd)"

while IFS=$'\t' read -r family method model_path extra; do
  [[ -z "${family:-}" ]] && continue
  [[ "${family}" == \#* ]] && continue
  [[ "${family}" == "family" && "${method}" == "method" ]] && continue
  if [[ -n "${extra:-}" ]]; then
    echo "ERROR: manifest row has too many tab-separated fields: ${family} ${method} ${model_path} ${extra}" >&2
    exit 2
  fi
  if [[ -z "${method:-}" || -z "${model_path:-}" ]]; then
    echo "ERROR: malformed manifest row. Expected family<TAB>method<TAB>model_path." >&2
    exit 2
  fi

  out_dir="${RUN_ROOT}/${family}/${method}"
  model_name="${family}__${method}"
  if [[ "${SKIP_EXISTING}" == "1" && -f "${out_dir}/gsm8k.json" ]]; then
    echo "Skipping existing result: ${out_dir}/gsm8k.json"
    MODEL_NAME="${model_name}" MODEL_PATH="${model_path}" OUTPUT_DIR="${out_dir}" \
      "${PYTHON_BIN}" "${SCRIPT_DIR}/parse_results.py" \
        --input "${out_dir}/gsm8k.json" \
        --model-name "${model_name}" \
        --model-path "${model_path}" \
        --output-csv "${out_dir}/normalized_results.csv" \
        --summary-md "${out_dir}/summary.md"
    continue
  fi

  MODEL_NAME="${model_name}" MODEL_PATH="${model_path}" OUTPUT_DIR="${out_dir}" REVISION="${REVISION}" BATCH_SIZE="${BATCH_SIZE}" TOKENIZER_PATH="${TOKENIZER_PATH}" \
    "${SCRIPT_DIR}/run_gsm8k.sh"
done < "${MANIFEST}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/aggregate_normalized_results.py" \
  --input-root "${RUN_ROOT}" \
  --output-csv "${RUN_ROOT}/gsm8k_manifest_normalized.csv" \
  --summary-md "${RUN_ROOT}/gsm8k_manifest_summary.md"

echo "Manifest GSM8K outputs written to ${RUN_ROOT}"
