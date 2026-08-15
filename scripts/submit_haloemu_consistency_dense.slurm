#!/bin/bash -l
#SBATCH --job-name=annyun_haloemu_dense
#SBATCH --partition=cosma8-serial
#SBATCH --account=dp004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/cosma8/data/dp203/dc-ruan1/annyun/slurm_logs/haloemu_dense.%A_%a.out

# Dense-r end-to-end HOD mock-vs-theory check using haloemu xi_hh.
#
# Submit as:
#
#   mkdir -p /cosma8/data/dp203/dc-ruan1/annyun/slurm_logs
#   sbatch --array=1-2 scripts/submit_haloemu_consistency_dense.slurm
#
# Array task 1: Delta logM = 0.10
# Array task 2: Delta logM = 0.05

set -euo pipefail

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu
export JAX_PLATFORM_NAME=cpu

MM=/cosma/home/durham/dc-ruan1/.local/bin/micromamba
ANNYUN=/cosma8/data/dp203/dc-ruan1/annyun

mkdir -p "${ANNYUN}/slurm_logs"
cd "${ANNYUN}"

case "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID not set; submit with --array=1-2}" in
    1) DLOGM=0.1 ;;
    2) DLOGM=0.05 ;;
    *) echo "Unsupported SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac

echo "=== job started $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname) ==="
echo "=== JobID=${SLURM_JOB_ID} ArrayJobID=${SLURM_ARRAY_JOB_ID} ArrayTaskID=${SLURM_ARRAY_TASK_ID} ==="
echo "=== gravity=LCDM redshift=0.25 imodel=0 ibox=1..20 dlogM=${DLOGM} ==="
echo "=== source=haloemu route=auto two_halo_profile=point output_r_nedges=61 emulator_r_min=2.5 ==="
echo "=== internal_transform_r=[2.0,124.0] transform_r_nedges=257 ==="
echo "=== OMP_NUM_THREADS=${OMP_NUM_THREADS} cpus-per-task=${SLURM_CPUS_PER_TASK} ==="

"${MM}" run -n cosemu python3 scripts/run_xiab_ensemble_consistency.py \
    --gravity LCDM \
    --redshift 0.25 \
    --imodel 0 \
    --ibox-start 1 \
    --ibox-end 20 \
    --dlogm "${DLOGM}" \
    --xi-hh-source emulator \
    --emulator-route auto \
    --two-halo-profile point \
    --r-nedges 61 \
    --emulator-r-min 2.5 \
    --transform-r-min 2.0 \
    --transform-r-max 124.0 \
    --transform-r-nedges 257 \
    --out results/haloemu_ensemble_imodel0_ibox1_20_point_r61

echo "=== job finished $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
