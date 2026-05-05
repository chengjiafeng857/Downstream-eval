#!/usr/bin/env bash
set -euo pipefail

EXPECTED_COMMIT="b281b0921b636bc36ad05c0b0b0763bd6dd43463"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARNESS_DIR="${OLD_LM_EVAL_DIR:-${SCRIPT_DIR}/lm-evaluation-harness-${EXPECTED_COMMIT:0:7}}"
ENV_DIR="${SCRIPT_DIR}/env_info"
ENV_FILE="${ENV_DIR}/old_lm_eval_env_$(date -u +%Y%m%dT%H%M%SZ).txt"
PYTHON_BIN="${PYTHON:-python}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    echo "ERROR: neither python nor python3 is available." >&2
    exit 2
  fi
fi

mkdir -p "${ENV_DIR}"

if [[ ! -d "${HARNESS_DIR}/.git" ]]; then
  git clone https://github.com/EleutherAI/lm-evaluation-harness.git "${HARNESS_DIR}"
fi

git -C "${HARNESS_DIR}" fetch --tags --prune
git -C "${HARNESS_DIR}" checkout "${EXPECTED_COMMIT}"

ACTUAL_COMMIT="$(git -C "${HARNESS_DIR}" rev-parse HEAD)"
echo "lm-evaluation-harness commit: ${ACTUAL_COMMIT}"
if [[ "${ACTUAL_COMMIT}" != "${EXPECTED_COMMIT}" ]]; then
  echo "ERROR: expected lm-evaluation-harness commit ${EXPECTED_COMMIT}, got ${ACTUAL_COMMIT}" >&2
  exit 2
fi

"${PYTHON_BIN}" -m pip install -e "${HARNESS_DIR}"

{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "harness_dir=${HARNESS_DIR}"
  echo "harness_commit=${ACTUAL_COMMIT}"
  echo
  echo "## Python"
  "${PYTHON_BIN}" --version
  command -v "${PYTHON_BIN}" || true
  echo
  echo "## Pip"
  "${PYTHON_BIN}" -m pip --version
  echo
  echo "## Key package versions"
  "${PYTHON_BIN}" - <<'PY'
import importlib

for name in ["torch", "transformers", "datasets", "accelerate", "peft"]:
    try:
        mod = importlib.import_module(name)
        print(f"{name}={getattr(mod, '__version__', 'unknown')}")
    except Exception as exc:
        print(f"{name}=NOT_INSTALLED ({exc})")
PY
  echo
  echo "## Torch CUDA"
  "${PYTHON_BIN}" - <<'PY'
try:
    import torch
    print(f"torch.cuda.is_available={torch.cuda.is_available()}")
    print(f"torch.version.cuda={torch.version.cuda}")
    print(f"torch.cuda.device_count={torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"gpu[{i}]={props.name}, total_memory={props.total_memory}")
except Exception as exc:
    print(f"torch_cuda_info_error={exc}")
PY
  echo
  echo "## nvidia-smi"
  nvidia-smi || true
  echo
  echo "## pip freeze"
  "${PYTHON_BIN}" -m pip freeze
} | tee "${ENV_FILE}"

echo "Environment info saved to ${ENV_FILE}"
