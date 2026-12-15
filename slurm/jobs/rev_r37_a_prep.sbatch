#!/bin/bash
#SBATCH --job-name=rev_pr37_aprep
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr37_aprep_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr37_aprep_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
OPENPI_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=$REPO:$REPO/experiments:/coc/flash10/ksingara3/robot/openpi/src

cd "$REPO"
echo "=== PR37-A Prep (10k LIBERO-Goal pack + proprio + baselines + per-axis pixel) start $(date) on $(hostname) ==="
$OPENPI_PY -u experiments/revival_r37_a_real_causal_coupling.py --stage prep
echo "=== PR37-A PREP COMPLETE $(date) ==="
