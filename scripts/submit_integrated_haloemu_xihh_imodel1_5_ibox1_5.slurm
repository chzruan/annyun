#!/bin/bash -l
#SBATCH --job-name=annyun_xihh_i1_5
#SBATCH --partition=cosma8-serial
#SBATCH --account=dp004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/cosma8/data/dp203/dc-ruan1/annyun/slurm_logs/xihh_integrated_i1_5_b1_5.%j.out

# Direct mass-selected halo xi_hh comparison over LCDM imodel=1..5, ibox=1..5:
# simulation pycorr measurement for 12.5 <= log10(M) <= 14.0
# versus haloemu xi_hh(r | logM1, logM2) integrated over same per-box halo counts.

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

echo "=== job started $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname) ==="
echo "=== gravity=LCDM redshift=0.25 imodel=1..5 ibox=1..5 ==="
echo "=== mass range: 12.5 <= log10M <= 14.0 dlogM=0.05 ==="
echo "=== r edges: geomspace(1,100,25), emulator finite bins centers >= 2.5 ==="
echo "=== OMP_NUM_THREADS=${OMP_NUM_THREADS} cpus-per-task=${SLURM_CPUS_PER_TASK} ==="

"${MM}" run -n cosemu python3 scripts/compare_integrated_haloemu_xihh.py \
    --gravity LCDM \
    --redshift 0.25 \
    --imodel-start 1 \
    --imodel-end 5 \
    --ibox-start 1 \
    --ibox-end 5 \
    --logm-min 12.5 \
    --logm-max 14.0 \
    --dlogm 0.05 \
    --r-min 1.0 \
    --r-max 100.0 \
    --r-nedges 25 \
    --emulator-r-min 2.5 \
    --emulator-route auto \
    --out results/haloemu_xihh_integrated_logm12p5_14p0_imodel1_5_ibox1_5

echo "=== job finished $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
