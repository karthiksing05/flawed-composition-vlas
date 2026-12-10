#!/bin/bash
#SBATCH --job-name=rev_pr19_se_esb
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=bishop
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr19_se_esb_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr19_se_esb_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

SMOL_PY="/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python"
REPO="/nethome/ksingara3/flash/flawed-composition-vlas"
cd "$REPO"

echo "[PR19] host=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) start=$(date -Iseconds)"
"$SMOL_PY" experiments/revival_r19_scene_exhaustive_esb.py
echo "[PR19] finished=$(date -Iseconds)"
