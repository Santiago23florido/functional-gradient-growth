#!/bin/bash
#SBATCH --job-name=fgd-v2-poc1
#SBATCH --partition=ENSTA-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/v2/mesogip/%x_%j.out
#SBATCH --error=logs/v2/mesogip/%x_%j.err

# Scalable O(P) Krylov-Pullback FGD (v2) — Proof of Concept 1 on Mesogip.
# Operational compliance:
#   - Zero compute on login node (pytest + PoC 1 both run here on compute node)
#   - Short walltime (<= 03:50:00) with USR1 graceful signal trap
#   - Reuses existing ~/venvs/pact-icml (no NFS package bloat)
#   - Node-local /tmp scratch + MNIST staging cleaned up unconditionally on EXIT

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_DIR="${MESOGIP_VENV:-$HOME/venvs/pact-icml}"
JOB_TMP="/tmp/ensta_santiago_fgd_poc1_${SLURM_JOB_ID:-local}"
CHILD_PID=""

cleanup() {
    local exit_code=$?
    if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
        kill -TERM "${CHILD_PID}" 2>/dev/null || true
        wait "${CHILD_PID}" 2>/dev/null || true
    fi
    rm -rf "${JOB_TMP}"
    echo "=== Cleanup completed (exit=${exit_code}) at $(date -u) ==="
}

handle_usr1() {
    echo "=== Received USR1 near walltime at $(date -u); terminating gracefully ==="
    if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
        kill -TERM "${CHILD_PID}" 2>/dev/null || true
        wait "${CHILD_PID}" 2>/dev/null || true
    fi
    exit 0
}

trap cleanup EXIT
trap handle_usr1 USR1

cd "${REPO_ROOT}"
mkdir -p logs/v2/mesogip results/v2/poc1 "${JOB_TMP}/pytest" "${JOB_TMP}/torch_cache"

export TMPDIR="${JOB_TMP}"
export TORCH_HOME="${JOB_TMP}/torch_cache"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_WAIT_POLICY=PASSIVE
export KMP_BLOCKTIME=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

source "${VENV_DIR}/bin/activate"

echo "=== Job ${SLURM_JOB_ID:-local} (${SLURM_JOB_NAME:-fgd-v2-poc1}) ==="
echo "Host: $(hostname) | Partition: ${SLURM_JOB_PARTITION:-unknown} | UTC: $(date -u)"
echo "Git: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
df -h /tmp "${HOME}"

echo "=== [1/2] Running v2 unit tests (tests/v2/) ==="
python -m pytest -v -p no:cacheprovider --basetemp "${JOB_TMP}/pytest" tests/v2/

echo "=== [2/2] Running PoC 1 (1A + 1B + 1C) ==="
DATA_DIR="${SCALABLE_FGD_DATA_DIR:-${JOB_TMP}/mnist}"
python -m scalable_fgd.poc1_runner \
    --output-dir "${REPO_ROOT}/results/v2/poc1" \
    --data-dir "${DATA_DIR}" \
    --device cuda &
CHILD_PID=$!
wait "${CHILD_PID}"
CHILD_PID=""

echo "=== PoC 1 finished cleanly at $(date -u) ==="
