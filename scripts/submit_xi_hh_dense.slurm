#!/bin/bash -l
#SBATCH --job-name=annyun_xi_hh_dense
#SBATCH --partition=cosma8-serial
#SBATCH --account=dp203
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/cosma8/data/dp203/dc-ruan1/annyun/slurm_logs/xi_hh_dense.%A_%a.out

# Re-measure xi_hh(r | logM1, logM2) for LCDM imodel=0 ibox=1..10 at z=0.25
# on a Delta logM = 0.20 mass grid (10 bins), replacing the existing 4-bin
# cubes. Submit as:
#
#   mkdir -p /cosma8/data/dp203/dc-ruan1/annyun/slurm_logs
#   sbatch --array=1-10 scripts/submit_xi_hh_dense.slurm

set -euo pipefail
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

MM=/cosma/home/durham/dc-ruan1/.local/bin/micromamba
HALOCAT=/cosma8/data/dp203/dc-ruan1/halocat
ANNYUN=/cosma8/data/dp203/dc-ruan1/annyun
CONFIG="${ANNYUN}/scripts/config_xi_hh_dlogM_0p2.yaml"

mkdir -p "${ANNYUN}/slurm_logs"
cd "${HALOCAT}"

IBOX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID not set; submit with --array=1-10}"

echo "=== job started $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname) ==="
echo "=== JobID=${SLURM_JOB_ID} ArrayJobID=${SLURM_ARRAY_JOB_ID} ArrayTaskID=${SLURM_ARRAY_TASK_ID} ==="
echo "=== gravity=LCDM  redshift=0.25  imodel=0  ibox=${IBOX}  config=${CONFIG} ==="
echo "=== OMP_NUM_THREADS=${OMP_NUM_THREADS}  cpus-per-task=${SLURM_CPUS_PER_TASK} ==="

"${MM}" run -n cosemu python3 scripts/measure_xi_hh.py \
    --gravity LCDM \
    --redshifts 0.25 \
    --imodels 0 \
    --iboxes "${IBOX}" \
    --config "${CONFIG}" \
    --overwrite

echo "=== job finished $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
