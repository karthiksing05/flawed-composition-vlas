#!/bin/bash
#SBATCH --job-name=rev_r54_simpler
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=consu,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r54_simpler_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r54_simpler_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
SIMPLER_PY=/coc/flash10/ksingara3/robot/simpler/.venv_pi0/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
QWEN_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TRANSFORMERS_CACHE=/coc/flash10/ksingara3/robot/data/paligemma_tok
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
echo "=== [R54 SimplerEnv WidowX] Stage 3: closed-loop SAPIEN eval (720 rollouts + case frames) on $(hostname) $(date) ==="
$SIMPLER_PY -u experiments/revival_r54_simpler_widowx.py --stage eval

echo "=== [R54 SimplerEnv WidowX] Stage 4: summarize $(date) ==="
$SIMPLER_PY -u experiments/revival_r54_simpler_widowx.py --stage summarize
echo "=== R54 SIMPLERENV WIDOWX COMPLETE $(date) ==="
