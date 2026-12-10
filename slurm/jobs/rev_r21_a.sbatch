#!/bin/bash
#SBATCH --job-name=rev_pr21_a_unmir
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=bishop,spd-13,gundam
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr21_a_unmir_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr21_a_unmir_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

REPO="/nethome/ksingara3/flash/flawed-composition-vlas"
SMOL_PY="/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python"

cd "$REPO"
echo "[PR21-A] host=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) start=$(date -Iseconds)"
"$SMOL_PY" experiments/revival_r21_unmirrored_audit.py --part a
echo "[PR21-A] finished=$(date -Iseconds)"
