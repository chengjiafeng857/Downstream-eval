#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZEROEVAL_REPO="${ZEROEVAL_REPO:-https://github.com/WildEval/ZeroEval.git}"
ZEROEVAL_DIR="${ZEROEVAL_DIR:-${SCRIPT_DIR}/ZeroEval}"
ZEROEVAL_COMMIT="${ZEROEVAL_COMMIT:-}"
VENV_DIR="${UV_VENV_DIR:-${SCRIPT_DIR}/.venv}"
UV_PYTHON="${UV_PYTHON:-3.10}"
ENV_DIR="${SCRIPT_DIR}/env_info"
ENV_FILE="${ENV_DIR}/zeroeval_env_$(date -u +%Y%m%dT%H%M%SZ).txt"

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv is required. Install it from https://docs.astral.sh/uv/ and rerun this script." >&2
  exit 2
fi

mkdir -p "${ENV_DIR}"
uv venv "${VENV_DIR}" --python "${UV_PYTHON}"
PYTHON_BIN="${VENV_DIR}/bin/python"

if [[ ! -d "${ZEROEVAL_DIR}/.git" ]]; then
  git clone "${ZEROEVAL_REPO}" "${ZEROEVAL_DIR}"
fi

git -C "${ZEROEVAL_DIR}" fetch --tags --prune
if [[ -n "${ZEROEVAL_COMMIT}" ]]; then
  git -C "${ZEROEVAL_DIR}" checkout "${ZEROEVAL_COMMIT}"
fi

ACTUAL_COMMIT="$(git -C "${ZEROEVAL_DIR}" rev-parse HEAD)"
echo "ZeroEval commit: ${ACTUAL_COMMIT}"

uv pip install --python "${PYTHON_BIN}" -r "${ZEROEVAL_DIR}/requirements.txt"

if [[ -n "${UV_EXTRA_PACKAGES:-}" ]]; then
  uv pip install --python "${PYTHON_BIN}" ${UV_EXTRA_PACKAGES}
fi

{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "zeroeval_repo=${ZEROEVAL_REPO}"
  echo "zeroeval_dir=${ZEROEVAL_DIR}"
  echo "zeroeval_commit=${ACTUAL_COMMIT}"
  echo "venv_dir=${VENV_DIR}"
  echo
  echo "## uv"
  uv --version
  echo
  echo "## Python"
  "${PYTHON_BIN}" --version
  echo "${PYTHON_BIN}"
  echo
  echo "## uv pip"
  uv pip check --python "${PYTHON_BIN}"
  echo "uv pip environment check passed"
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
  uv pip freeze --python "${PYTHON_BIN}"
} | tee "${ENV_FILE}"

echo "Environment info saved to ${ENV_FILE}"
echo "Use this Python for ZeroEval: ${PYTHON_BIN}"
