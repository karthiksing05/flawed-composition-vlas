#!/usr/bin/env bash
#SBATCH --job-name=rev_r5_nli
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/rev_r5_nli_%j.out

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
SMOLPY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1

"$SMOLPY" -u "$REPO/experiments/revival_nli_fair_check.py"
