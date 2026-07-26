#!/usr/bin/env bash
#SBATCH --job-name=vllm-bench
#SBATCH --partition=b200-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err
#
# run_vllm_benchmark.sh — Slurm wrapper around vLLM's benchmark_throughput.py
#
# AICR partitions (from sinfo -s):
#   b200-devel / rtx-devel   — short interactive/dev (4h wall)
#   b200-batch / rtx-batch   — production sweeps (up to 1 day)
#   cpu                      — no GPUs; analysis only
#
# Override partition at submit time without editing this file:
#   sbatch --partition=rtx-batch --gpus=1 run_vllm_benchmark.sh
#
# Submit from the benchmarks/ directory:
#   export MODEL=meta-llama/Meta-Llama-3-8B-Instruct
#   export TENSOR_PARALLEL_SIZE=2
#   sbatch run_vllm_benchmark.sh
#
# Optional env vars:
#   MODEL                  HF model id (required for a useful run)
#   TENSOR_PARALLEL_SIZE   GPUs for tensor parallel (default: 2; must match --gpus)
#   NUM_PROMPTS            Number of prompts (default: 100)
#   INPUT_LEN              Input tokens per prompt (default: 512)
#   OUTPUT_LEN             Output tokens per prompt (default: 128)
#   DTYPE                  Model dtype (default: bfloat16)
#   CONFIG                 Optional YAML from configs/ (informational / future use)

set -euo pipefail

# ---------------------------------------------------------------------------
# Paths: resolve repo root relative to this script
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${SCRIPT_DIR}/results"
VENV_PATH="${REPO_ROOT}/skunkworks-env"

mkdir -p "${RESULTS_DIR}"

# Load .env if present (HF_TOKEN, MODEL, etc.)
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

# ---------------------------------------------------------------------------
# Configurable parameters (env overrides)
# ---------------------------------------------------------------------------
MODEL="${MODEL:-meta-llama/Meta-Llama-3-8B-Instruct}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
NUM_PROMPTS="${NUM_PROMPTS:-100}"
INPUT_LEN="${INPUT_LEN:-512}"
OUTPUT_LEN="${OUTPUT_LEN:-128}"
DTYPE="${DTYPE:-bfloat16}"
CONFIG="${CONFIG:-}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUT_CSV="${RESULTS_DIR}/run_${TIMESTAMP}.csv"

echo "=============================================="
echo " vLLM throughput benchmark (Slurm)"
echo " Job ID:              ${SLURM_JOB_ID:-local}"
echo " Node:                $(hostname)"
echo " Model:               ${MODEL}"
echo " tensor_parallel:     ${TENSOR_PARALLEL_SIZE}"
echo " num_prompts:         ${NUM_PROMPTS}"
echo " input_len/output_len:${INPUT_LEN}/${OUTPUT_LEN}"
echo " dtype:               ${DTYPE}"
echo " config:              ${CONFIG:-<none>}"
echo " output:              ${OUT_CSV}"
echo "=============================================="

# ---------------------------------------------------------------------------
# Activate project venv
# ---------------------------------------------------------------------------
if [[ ! -f "${VENV_PATH}/bin/activate" ]]; then
  echo "ERROR: venv not found at ${VENV_PATH}"
  echo "Run: bash ${REPO_ROOT}/setup.sh"
  exit 1
fi
# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"

# Prefer the benchmark script shipped with the installed vllm package
BENCH_SCRIPT="$(python -c 'import vllm, pathlib; print(pathlib.Path(vllm.__file__).resolve().parent / "benchmarks" / "benchmark_throughput.py")')"
if [[ ! -f "${BENCH_SCRIPT}" ]]; then
  # Fallback: some installs keep examples under site-packages/vllm/entrypoints or docs
  BENCH_SCRIPT="$(python -c 'import importlib.util, pathlib; spec=importlib.util.find_spec("vllm"); print(pathlib.Path(spec.origin).parent / "benchmarks" / "benchmark_throughput.py")')"
fi
if [[ ! -f "${BENCH_SCRIPT}" ]]; then
  echo "ERROR: Could not locate vllm benchmark_throughput.py"
  echo "Ensure vllm is installed in ${VENV_PATH} and the package includes benchmarks/."
  exit 1
fi

echo "Using benchmark script: ${BENCH_SCRIPT}"

# ---------------------------------------------------------------------------
# Run benchmark; capture stdout and write a simple CSV summary row
# ---------------------------------------------------------------------------
# vLLM's CLI prints throughput metrics to stdout. We tee the full log and
# also emit a machine-readable CSV header + row for notebooks/.
LOG_FILE="${RESULTS_DIR}/run_${TIMESTAMP}.log"

set +e
python "${BENCH_SCRIPT}" \
  --model "${MODEL}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --num-prompts "${NUM_PROMPTS}" \
  --input-len "${INPUT_LEN}" \
  --output-len "${OUTPUT_LEN}" \
  --dtype "${DTYPE}" \
  2>&1 | tee "${LOG_FILE}"
BENCH_RC=${PIPESTATUS[0]}
set -e

# Parse common throughput line if present; otherwise leave placeholders.
# Example vLLM output fragment: "Throughput: 12.34 requests/s, 5678.90 tokens/s"
REQ_S="$(grep -oE 'Throughput:[[:space:]]*[0-9.]+[[:space:]]*requests/s' "${LOG_FILE}" | head -1 | grep -oE '[0-9.]+' | head -1 || true)"
TOK_S="$(grep -oE '[0-9.]+[[:space:]]*tokens/s' "${LOG_FILE}" | head -1 | grep -oE '[0-9.]+' | head -1 || true)"

{
  echo "timestamp,job_id,hostname,model,tensor_parallel_size,num_prompts,input_len,output_len,dtype,requests_per_s,tokens_per_s,exit_code"
  echo "${TIMESTAMP},${SLURM_JOB_ID:-local},$(hostname),${MODEL},${TENSOR_PARALLEL_SIZE},${NUM_PROMPTS},${INPUT_LEN},${OUTPUT_LEN},${DTYPE},${REQ_S:-},${TOK_S:-},${BENCH_RC}"
} > "${OUT_CSV}"

echo "Wrote CSV summary: ${OUT_CSV}"
exit "${BENCH_RC}"
