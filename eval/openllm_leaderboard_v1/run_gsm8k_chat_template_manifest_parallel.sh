#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${MANIFEST:-${1:-}}"
RUN_ROOT="${RUN_ROOT:-${2:-${SCRIPT_DIR}/outputs/gsm8k_chat_template_manifest_parallel_$(date -u +%Y%m%dT%H%M%SZ)}}"
GPUS="${GPUS:-0,1,2,3}"
BATCH_SIZE="${BATCH_SIZE:-1}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
REVISION="${REVISION:-}"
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
  MANIFEST=eval/openllm_leaderboard_v1/model_manifests/llama3_base_ultrafeedback.tsv \\
  RUN_ROOT=eval/openllm_leaderboard_v1/outputs/llama3_base_ultrafeedback_gsm8k_chat_template \\
  TOKENIZER_PATH=W-61/llama-3-8b-base-sft-ultrachat-8xh200 \\
  GPUS=0,1,2,3 \\
  BATCH_SIZE=1 \\
  $0

This is a non-Table-9 chat-template ablation. It splits a manifest across GPUs
and runs one model per GPU worker through run_gsm8k_chat_template_ablation.sh.
USAGE
}

if [[ -z "${MANIFEST}" || ! -f "${MANIFEST}" ]]; then
  usage >&2
  exit 2
fi

if [[ -z "${TOKENIZER_PATH}" ]]; then
  echo "ERROR: TOKENIZER_PATH is required for the chat-template manifest runner." >&2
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

echo "Split ${row_idx} manifest rows across ${#GPU_ARRAY[@]} chat-template GPU workers."

pids=()
for idx in "${!GPU_ARRAY[@]}"; do
  gpu="${GPU_ARRAY[$idx]}"
  shard="${SHARD_DIR}/shard_${idx}_gpu_${gpu}.tsv"
  log="${LOG_DIR}/shard_${idx}_gpu_${gpu}.log"

  if [[ "$(wc -l < "${shard}")" -le 1 ]]; then
    echo "Skipping empty shard ${shard}"
    continue
  fi

  echo "Launching chat-template shard ${idx} on GPU ${gpu}; log=${log}"
  (
    while IFS=$'\t' read -r family method model_path extra; do
      [[ -z "${family:-}" ]] && continue
      [[ "${family}" == \#* ]] && continue
      [[ "${family}" == "family" && "${method}" == "method" ]] && continue
      if [[ -n "${extra:-}" || -z "${method:-}" || -z "${model_path:-}" ]]; then
        echo "ERROR: malformed manifest row in ${shard}: ${family} ${method} ${model_path} ${extra:-}" >&2
        exit 2
      fi

      out_dir="${RUN_ROOT}/${family}/${method}"
      result_json="${out_dir}/gsm8k_chat_template_ablation.json"
      if [[ "${SKIP_EXISTING}" == "1" && -f "${result_json}" ]]; then
        echo "Skipping existing chat-template result: ${result_json}"
        "${PYTHON_BIN}" "${SCRIPT_DIR}/parse_results.py" \
          --input "${result_json}" \
          --model-name "${family}__${method}_chat_template" \
          --model-path "${model_path}" \
          --evaluator "openllm_leaderboard_v1_chat_template_ablation" \
          --evaluator-commit "b281b0921b636bc36ad05c0b0b0763bd6dd43463+local_chat_template_patch" \
          --output-csv "${out_dir}/normalized_results.csv" \
          --summary-md "${out_dir}/summary.md"
        continue
      fi

      CUDA_VISIBLE_DEVICES="${gpu}" \
      MODEL_PATH="${model_path}" \
      MODEL_NAME="${family}__${method}_chat_template" \
      TOKENIZER_PATH="${TOKENIZER_PATH}" \
      OUTPUT_DIR="${out_dir}" \
      REVISION="${REVISION}" \
      BATCH_SIZE="${BATCH_SIZE}" \
      PYTHON="${PYTHON_BIN}" \
      bash "${SCRIPT_DIR}/run_gsm8k_chat_template_ablation.sh"
    done < "${shard}"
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
  echo "ERROR: at least one chat-template GPU worker failed. Inspect logs in ${LOG_DIR}" >&2
  exit "${status}"
fi

"${PYTHON_BIN}" "${SCRIPT_DIR}/aggregate_normalized_results.py" \
  --input-root "${RUN_ROOT}" \
  --output-csv "${RUN_ROOT}/gsm8k_chat_template_normalized.csv" \
  --summary-md "${RUN_ROOT}/gsm8k_chat_template_summary.md"

echo "Chat-template GSM8K outputs written to ${RUN_ROOT}"
echo "Logs written to ${LOG_DIR}"
