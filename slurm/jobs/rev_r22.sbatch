#!/bin/bash
#SBATCH --job-name=rev_pr22_marg
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --exclude=bishop,spd-13,gundam
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr22_marg_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr22_marg_%j.err

set -euo pipefail
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

REPO="/nethome/ksingara3/flash/flawed-composition-vlas"
SMOL_PY="/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python"

echo "[PR22] host=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader) start=$(date -Iseconds)"
cd "$REPO"
"$SMOL_PY" experiments/revival_r22_u3mmarg_transfer.py
echo "[PR22] finished=$(date -Iseconds)"
