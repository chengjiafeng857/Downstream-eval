#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZEROEVAL_REPO="${ZEROEVAL_REPO:-https://github.com/WildEval/ZeroEval.git}"
ZEROEVAL_DIR="${ZEROEVAL_DIR:-${SCRIPT_DIR}/ZeroEval}"
ZEROEVAL_COMMIT="${ZEROEVAL_COMMIT:-}"
ENV_DIR="${SCRIPT_DIR}/env_info"
ENV_FILE="${ENV_DIR}/zeroeval_env_$(date -u +%Y%m%dT%H%M%SZ).txt"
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

if [[ ! -d "${ZEROEVAL_DIR}/.git" ]]; then
  git clone "${ZEROEVAL_REPO}" "${ZEROEVAL_DIR}"
fi

git -C "${ZEROEVAL_DIR}" fetch --tags --prune
if [[ -n "${ZEROEVAL_COMMIT}" ]]; then
  git -C "${ZEROEVAL_DIR}" checkout "${ZEROEVAL_COMMIT}"
fi

ACTUAL_COMMIT="$(git -C "${ZEROEVAL_DIR}" rev-parse HEAD)"
echo "ZeroEval commit: ${ACTUAL_COMMIT}"

"${PYTHON_BIN}" -m pip install -r "${ZEROEVAL_DIR}/requirements.txt"

{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "zeroeval_repo=${ZEROEVAL_REPO}"
  echo "zeroeval_dir=${ZEROEVAL_DIR}"
  echo "zeroeval_commit=${ACTUAL_COMMIT}"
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

for name in ["torch", "transformers", "datasets", "accelerate", "vllm"]:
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
