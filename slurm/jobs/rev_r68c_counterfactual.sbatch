#!/bin/bash
#SBATCH --job-name=rev_r68c_cf
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu,olivaw,oppy,chomps,clank,gideon
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=00:25:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r68c_cf_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r68c_cf_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
echo "=== [PR68-C Fair Equal-Input & Open-Ended Counterfactual Reasoning] on $(hostname) $(date) ==="
"$QWEN35_PY" -u experiments/revival_r68_fair_counterfactual_and_open.py
echo "=== [PR68-C COMPLETE] $(date) ==="
