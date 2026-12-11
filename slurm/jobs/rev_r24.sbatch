#!/bin/bash
#SBATCH --job-name=rev_pr24_ref
#SBATCH --partition=tail-lab,overcap
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr24_ref_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr24_ref_%j.err

set -euo pipefail
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

REPO="/nethome/ksingara3/flash/flawed-composition-vlas"
SMOL_PY="/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python"
cd "$REPO"
echo "=== PR24 Learned Refusal Audit start $(date) on $(hostname) ==="
"$SMOL_PY" -u experiments/revival_r24_learned_refusal_audit.py
echo "=== PR24 Learned Refusal Audit done $(date) ==="
