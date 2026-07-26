# Skunkworks AICR — Multi-GPU vLLM Benchmarking

Research project at **Northeastern University's AI Skunkworks** on the
**[AICR](https://rc.northeastern.edu/aicr/) HPC cluster**.

**Scope (Track 1 only):** characterize [vLLM](https://github.com/vllm-project/vllm)
serving performance across **1 / 2 / 4 / 8 GPU** configurations — throughput,
latency, and time-to-first-token (TTFT) — on AICR’s multi-GPU nodes.

vLLM is the inference engine under test. This repo is the **experiment harness**
(Slurm jobs, configs, results, analysis). Upstream vLLM contributions and
agentic workloads are out of scope for now.

## Team

| Role | Name |
|------|------|
| PI / Advisor | *TBD* |
| Student researchers | *TBD* |

## Goals

1. Run reproducible vLLM throughput / serving benchmarks on AICR via Slurm.
2. Sweep tensor parallelism over **1, 2, 4, and 8 GPUs** (same model + prompt mix).
3. Record CSV metrics and plot scaling (tokens/s and requests/s vs GPU count).
4. Optionally add TTFT / latency traces with vLLM’s serving benchmark tools once
   the throughput sweep is stable.

## Repository Layout

```
skunkworks-aicr/
├── README.md
├── setup.sh                   # Python 3.11 venv + benchmark deps
├── .env.example               # HF_TOKEN, MODEL, TP size, cluster vars
├── benchmarks/
│   ├── run_vllm_benchmark.sh  # Slurm job → vLLM benchmark_throughput.py
│   ├── configs/
│   │   ├── 1gpu.yaml
│   │   ├── 2gpu.yaml
│   │   ├── 4gpu.yaml
│   │   └── 8gpu.yaml
│   └── results/               # CSV + Slurm logs (gitignored)
└── notebooks/
    └── results_analysis.ipynb # Plot run_*.csv sweeps
```

> `agentic/` and `llm-d/` may still exist from earlier scaffolding; they are
> **not part of the active Track 1 plan**.

## Quick Start

### 1. Configure

```bash
cp .env.example .env
# Set HF_TOKEN, HF_HOME (project storage), MODEL
```

### 2. Environment (AICR login or GPU node)

```bash
# Load Python 3.11 if required on AICR, e.g.:
# module load python/3.11

bash setup.sh
source skunkworks-env/bin/activate
```

Prefer developing/smoke-testing on **Explorer**, then production sweeps on **AICR**.

### 3. Submit a throughput job

From `benchmarks/`:

```bash
export MODEL=meta-llama/Meta-Llama-3-8B-Instruct   # or a smaller open model for smoke tests
export TENSOR_PARALLEL_SIZE=2
# Match Slurm GPUs to TP size (--gpus=N). Override partition/gpus on the sbatch line if needed.
sbatch run_vllm_benchmark.sh
```

Outputs:
- `results/run_YYYYMMDD_HHMMSS.csv` — one summary row for the notebook
- `results/run_YYYYMMDD_HHMMSS.log` — full benchmark stdout
- `results/slurm-<jobid>.out/.err` — Slurm logs

### 4. Analyze

Open `notebooks/results_analysis.ipynb` (Open OnDemand Jupyter on AICR works well)
and point it at `benchmarks/results/`.

## Benchmark matrix (Track 1)

| Config | `TENSOR_PARALLEL_SIZE` | Slurm GPUs | YAML |
|--------|------------------------|------------|------|
| 1 GPU  | 1 | `--gpus=1` | `configs/1gpu.yaml` |
| 2 GPU  | 2 | `--gpus=2` | `configs/2gpu.yaml` |
| 4 GPU  | 4 | `--gpus=4` | `configs/4gpu.yaml` |
| 8 GPU  | 8 | `--gpus=8` | `configs/8gpu.yaml` |

Hold constant across the sweep: model, dtype (`bfloat16`), `max_model_len`,
`num_prompts`, `input_len`, `output_len`. Change only GPU / TP count.

Confirm AICR **partition names** and max GPUs per node with
[AICR docs](https://docs.aicr.ai/) / NU RC before large sweeps (e.g. B200 vs
RTX PRO partitions, devel vs batch time limits).

## Cluster notes (AICR)

Confirmed partitions (`sinfo -s`):

| Partition | GPUs | Walltime | Use for |
|-----------|------|----------|---------|
| `b200-devel` / `rtx-devel` | B200 / RTX PRO | 4h | Interactive smoke tests (`salloc`) |
| `b200-batch` / `rtx-batch` | B200 / RTX PRO | up to 1 day | Track 1 sweeps (`sbatch`) |
| `cpu` | none | 1 day | Notebooks / CSV analysis only |

- Request GPUs with `#SBATCH --gpus=N` (must match `TENSOR_PARALLEL_SIZE`).
- Default job script uses `b200-batch`; override e.g. `sbatch --partition=rtx-batch --gpus=1 ...`.
- Home is `/home/<user>` on NFS — fine for code; put large HF caches in `HF_HOME` (scratch/project if you have it).
- Gated models need `HF_TOKEN` and an accepted Hugging Face license.
- First smoke test: `salloc -t 01:00:00 -p rtx-devel -c 4 -G 1` with a small open model.

## License / Citation

Internal research scaffolding for AI Skunkworks. vLLM retains its own license.
Cite the [PagedAttention paper](https://arxiv.org/abs/2309.06180) when publishing.
