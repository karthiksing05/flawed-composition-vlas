#!/bin/bash
#SBATCH --job-name=rev_vid
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --exclude=walle
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_vid_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_vid_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
VID_PY=/coc/flash10/ksingara3/robot/simpler/.venv_pi0/bin/python

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

cd "$REPO"
echo "=== [VIDEO] Rendering VF-RUA animated explainer on $(hostname) $(date) ==="
"$VID_PY" -u experiments/revival_make_explainer_video.py
echo "=== [VIDEO COMPLETE] $(date) ==="
