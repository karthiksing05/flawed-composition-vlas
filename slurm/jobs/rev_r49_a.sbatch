#!/bin/bash
#SBATCH --job-name=rev_pr49_a
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --nodelist=grom
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr49_a_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr49_a_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$REPO:$REPO/experiments

cd "$REPO"
echo "=== PR49-A Stage 1: DINOv2-Large@448 extraction on $(hostname) $(date) ==="
$SMOL_PY -u experiments/revival_r49_a_native512_residual_probes.py --stage extract_dino_large
echo "=== PR49-A Stage 2: Strict-Downward Linear + Residual-MLP Probes on $(hostname) $(date) ==="
$QWEN35_PY -u experiments/revival_r49_a_native512_residual_probes.py --stage run_probes
echo "=== PR49-A COMPLETE $(date) ==="
