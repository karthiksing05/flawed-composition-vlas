#!/bin/bash
#SBATCH --job-name=rev_pr38_aprep
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr38_aprep_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr38_aprep_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
OPENPI_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
export PYTHONUNBUFFERED=1
export PYTHONPATH=$REPO:$REPO/experiments
cd "$REPO"
echo "=== PR38-A Prep start $(date) on $(hostname) ==="
$OPENPI_PY -u experiments/revival_r38_a_vision_closedloop_factorial.py --stage prep
echo "=== PR38-A Prep COMPLETE $(date) ==="
