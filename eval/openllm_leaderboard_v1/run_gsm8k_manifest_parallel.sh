#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${MANIFEST:-${1:-}}"
RUN_ROOT="${RUN_ROOT:-${2:-${SCRIPT_DIR}/outputs/gsm8k_manifest_parallel_$(date -u +%Y%m%dT%H%M%SZ)}}"
GPUS="${GPUS:-0,1,2,3}"
BATCH_SIZE="${BATCH_SIZE:-1}"
REVISION="${REVISION:-}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
PYTHON_BIN="${PYTHON:-}"
VENV_DIR="${UV_VENV_DIR:-${SCRIPT_DIR}/.venv}"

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
  MANIFEST=openllm_leaderboard_v1/model_manifests/llama3_base_ultrafeedback.tsv \\
  RUN_ROOT=openllm_leaderboard_v1/outputs/llama3_base_ultrafeedback_gsm8k \\
  GPUS=0,1,2,3 \\
  TOKENIZER_PATH=optional-shared-tokenizer-repo \\
  BATCH_SIZE=1 \\
  $0

This splits a manifest across GPUs and runs one model per GPU worker. It preserves
the strict old harness path by delegating each shard to run_gsm8k_manifest.sh.
USAGE
}

if [[ -z "${MANIFEST}" || ! -f "${MANIFEST}" ]]; then
  usage >&2
  exit 2
fi

mkdir -p "${RUN_ROOT}"
RUN_ROOT="$(cd "${RUN_ROOT}" && pwd)"
LOG_DIR="${RUN_ROOT}/parallel_logs"
SHARD_DIR="${RUN_ROOT}/parallel_shards"
mkdir -p "${LOG_DIR}" "${SHARD_DIR}"

IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
if [[ "${#GPU_ARRAY[@]}" -lt 1 ]]; then
  echo "ERROR: GPUS must contain at least one GPU id." >&2
  exit 2
fi

header="$(head -n 1 "${MANIFEST}")"
if [[ "${header}" != $'family\tmethod\tmodel_path' ]]; then
  echo "ERROR: manifest must start with header: family<TAB>method<TAB>model_path" >&2
  exit 2
fi

for idx in "${!GPU_ARRAY[@]}"; do
  shard="${SHARD_DIR}/shard_${idx}_gpu_${GPU_ARRAY[$idx]}.tsv"
  printf '%s\n' "${header}" > "${shard}"
done

row_idx=0
while IFS= read -r line; do
  [[ -z "${line}" ]] && continue
  [[ "${line}" == \#* ]] && continue
  shard_idx=$((row_idx % ${#GPU_ARRAY[@]}))
  printf '%s\n' "${line}" >> "${SHARD_DIR}/shard_${shard_idx}_gpu_${GPU_ARRAY[$shard_idx]}.tsv"
  row_idx=$((row_idx + 1))
done < <(tail -n +2 "${MANIFEST}")

echo "Split ${row_idx} manifest rows across ${#GPU_ARRAY[@]} GPU workers."

pids=()
for idx in "${!GPU_ARRAY[@]}"; do
  gpu="${GPU_ARRAY[$idx]}"
  shard="${SHARD_DIR}/shard_${idx}_gpu_${gpu}.tsv"
  log="${LOG_DIR}/shard_${idx}_gpu_${gpu}.log"

  if [[ "$(wc -l < "${shard}")" -le 1 ]]; then
    echo "Skipping empty shard ${shard}"
    continue
  fi

  echo "Launching shard ${idx} on GPU ${gpu}; log=${log}"
  (
    CUDA_VISIBLE_DEVICES="${gpu}" \
    MANIFEST="${shard}" \
    RUN_ROOT="${RUN_ROOT}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    REVISION="${REVISION}" \
    TOKENIZER_PATH="${TOKENIZER_PATH}" \
    SKIP_EXISTING="${SKIP_EXISTING}" \
    PYTHON="${PYTHON_BIN}" \
    bash "${SCRIPT_DIR}/run_gsm8k_manifest.sh"
  ) > "${log}" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

if [[ "${status}" != "0" ]]; then
  echo "ERROR: at least one GPU worker failed. Inspect logs in ${LOG_DIR}" >&2
  exit "${status}"
fi

"${PYTHON_BIN}" "${SCRIPT_DIR}/aggregate_normalized_results.py" \
  --input-root "${RUN_ROOT}" \
  --output-csv "${RUN_ROOT}/gsm8k_manifest_normalized.csv" \
  --summary-md "${RUN_ROOT}/gsm8k_manifest_summary.md"

echo "Parallel GSM8K outputs written to ${RUN_ROOT}"
echo "Logs written to ${LOG_DIR}"
