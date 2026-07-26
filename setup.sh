#!/usr/bin/env bash
# setup.sh — One-shot environment bootstrap for Skunkworks AICR
#
# Creates a Python 3.11+ virtualenv named skunkworks-env and installs packages
# for Track 1 (multi-GPU vLLM benchmarking + results analysis).
#
# Usage (from repo root):
#   bash setup.sh
#   source skunkworks-env/bin/activate
#
# On AICR (no system python3.11), prefer conda:
#   module load conda/latest
#   conda create -y -n skunkworks-py311 python=3.11
#   conda activate skunkworks-py311
#   PYTHON_BIN="$(which python)" bash setup.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_NAME="skunkworks-env"
VENV_PATH="${REPO_ROOT}/${VENV_NAME}"
# Prefer python3.11, then python3, then python
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN=python3.11
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=python3
  else
    PYTHON_BIN=python
  fi
fi

echo "==> Skunkworks AICR setup"
echo "    Repo:   ${REPO_ROOT}"
echo "    Python: ${PYTHON_BIN}"
echo "    Venv:   ${VENV_PATH}"

# ---------------------------------------------------------------------------
# 1. Verify Python >= 3.11
# ---------------------------------------------------------------------------
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "ERROR: ${PYTHON_BIN} not found."
  echo "On AICR:"
  echo "  module load conda/latest"
  echo "  conda create -y -n skunkworks-py311 python=3.11 && conda activate skunkworks-py311"
  echo "  PYTHON_BIN=\$(which python) bash setup.sh"
  echo "Or: module load yale/StdEnv && module load Python/3.12.3-GCCcore-13.3.0"
  exit 1
fi

PY_VERSION="$("${PYTHON_BIN}" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
PY_MAJOR="$("${PYTHON_BIN}" -c 'import sys; print(sys.version_info[0])')"
PY_MINOR="$("${PYTHON_BIN}" -c 'import sys; print(sys.version_info[1])')"
if [[ "${PY_MAJOR}" -lt 3 ]] || [[ "${PY_MAJOR}" -eq 3 && "${PY_MINOR}" -lt 11 ]]; then
  echo "ERROR: Need Python >= 3.11, found ${PY_VERSION} (${PYTHON_BIN})."
  echo "System /usr/bin/python3 is often 3.9 — use conda/latest to create 3.11."
  exit 1
fi
echo "    Version: ${PY_VERSION}"

# ---------------------------------------------------------------------------
# 2. Create venv if missing
# ---------------------------------------------------------------------------
if [[ ! -d "${VENV_PATH}" ]]; then
  echo "==> Creating virtualenv ${VENV_NAME} ..."
  "${PYTHON_BIN}" -m venv "${VENV_PATH}"
else
  echo "==> Virtualenv already exists; reusing ${VENV_PATH}"
fi

# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"

python -m pip install --upgrade pip wheel setuptools

# ---------------------------------------------------------------------------
# 3. Install research-stack dependencies
# ---------------------------------------------------------------------------
# Note: vLLM has CUDA / driver constraints on HPC nodes. Install on a GPU
# node (or matching CUDA module) if the login node lacks the right toolkit.
echo "==> Installing Python packages (Track 1) ..."
pip install \
  vllm \
  transformers \
  datasets \
  huggingface_hub \
  prometheus-client \
  matplotlib \
  pandas \
  jupyter \
  pyyaml

# ---------------------------------------------------------------------------
# 4. Optional: load .env if present
# ---------------------------------------------------------------------------
if [[ -f "${REPO_ROOT}/.env" ]]; then
  echo "==> Found .env — remember to source it in your shell:"
  echo "    set -a; source ${REPO_ROOT}/.env; set +a"
else
  echo "==> No .env yet. Copy the template:"
  echo "    cp ${REPO_ROOT}/.env.example ${REPO_ROOT}/.env"
fi

echo ""
echo "==> Setup complete."
echo "    Activate with:  source ${VENV_PATH}/bin/activate"
echo "    Deactivate:     deactivate"
