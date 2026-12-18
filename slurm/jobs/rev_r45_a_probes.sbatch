#!/bin/bash
#SBATCH --job-name=rev_pr45_aprobe
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --nodelist=dynamics
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr45_aprobe_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr45_aprobe_%A_%a.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments

cd "$REPO"
SEEDS=(11 22 33)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
echo "=== PR45-A Dense Embodied Probes seed=$SEED on $(hostname) $(date) ==="
$QWEN35_PY -u experiments/revival_r45_a_dense_embodied_probes.py --stage run_seed --seed "$SEED"
echo "=== PR45-A Dense Embodied Probes seed=$SEED COMPLETE $(date) ==="
