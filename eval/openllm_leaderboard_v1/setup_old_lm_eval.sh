#!/usr/bin/env bash
set -euo pipefail

EXPECTED_COMMIT="b281b0921b636bc36ad05c0b0b0763bd6dd43463"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARNESS_DIR="${OLD_LM_EVAL_DIR:-${SCRIPT_DIR}/lm-evaluation-harness-${EXPECTED_COMMIT:0:7}}"
VENV_DIR="${UV_VENV_DIR:-${SCRIPT_DIR}/.venv}"
UV_PYTHON="${UV_PYTHON:-3.10}"
CONSTRAINTS_FILE="${CONSTRAINTS_FILE:-${SCRIPT_DIR}/constraints-old-harness.txt}"
ENV_DIR="${SCRIPT_DIR}/env_info"
ENV_FILE="${ENV_DIR}/old_lm_eval_env_$(date -u +%Y%m%dT%H%M%SZ).txt"

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv is required. Install it from https://docs.astral.sh/uv/ and rerun this script." >&2
  exit 2
fi

mkdir -p "${ENV_DIR}"
uv venv "${VENV_DIR}" --python "${UV_PYTHON}"
PYTHON_BIN="${VENV_DIR}/bin/python"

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

uv pip install --python "${PYTHON_BIN}" -c "${CONSTRAINTS_FILE}" -e "${HARNESS_DIR}"

if [[ -n "${UV_EXTRA_PACKAGES:-}" ]]; then
  uv pip install --python "${PYTHON_BIN}" -c "${CONSTRAINTS_FILE}" ${UV_EXTRA_PACKAGES}
fi

{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "harness_dir=${HARNESS_DIR}"
  echo "harness_commit=${ACTUAL_COMMIT}"
  echo "venv_dir=${VENV_DIR}"
  echo "constraints_file=${CONSTRAINTS_FILE}"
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
  uv pip freeze --python "${PYTHON_BIN}"
} | tee "${ENV_FILE}"

echo "Environment info saved to ${ENV_FILE}"
echo "Use this Python for evaluation: ${PYTHON_BIN}"
