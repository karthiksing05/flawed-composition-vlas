#!/bin/bash
#SBATCH --job-name=rev_pr41_ccal
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr41_ccal_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr41_ccal_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
echo "=== PR41-C 3-Plane RGB Calibration (with 8 Held-Out Val Points) start $(date) on $(hostname) ==="
$LIBERO_PY -u experiments/revival_r41_c_unified_all12_fresh.py --stage calibrate
echo "=== PR41-C Calibration COMPLETE $(date) ==="
