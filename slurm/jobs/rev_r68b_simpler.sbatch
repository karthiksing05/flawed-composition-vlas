#!/bin/bash
#SBATCH --job-name=rev_r68b_simp
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu,olivaw,oppy,chomps,clank,gideon
#SBATCH --cpus-per-task=2
#SBATCH --mem=36G
#SBATCH --time=01:15:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r68b_simp_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r68b_simp_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
SIMPLER_PY=/coc/flash10/ksingara3/robot/simpler/.venv_pi0/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TRANSFORMERS_CACHE=/coc/flash10/ksingara3/robot/data/paligemma_tok
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
echo "=== [PR68-B Live SimplerEnv Verification & Ablations] on $(hostname) $(date) ==="
"$SIMPLER_PY" -u experiments/revival_r68_live_simpler.py
echo "=== [PR68-B COMPLETE] $(date) ==="
