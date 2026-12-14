#!/bin/bash
#SBATCH --job-name=rev_pr36_aprep
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr36_aprep_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr36_aprep_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
OPENPI_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=$REPO:$REPO/experiments:/coc/flash10/ksingara3/robot/openpi/src

cd "$REPO"
echo "=== PR36-A Prep (Extract LIBERO-Goal pack + Build REL_680 + Pixel/BoW control) start $(date) on $(hostname) ==="
$OPENPI_PY -u experiments/revival_r36_a_causal_coupling.py --stage extract_and_build
$QWEN35_PY -u experiments/revival_r36_a_causal_coupling.py --stage pixel_bow
echo "=== PR36-A PREP COMPLETE $(date) ==="
