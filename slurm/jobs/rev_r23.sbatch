#!/bin/bash
#SBATCH --job-name=rev_pr23_c24
#SBATCH --partition=tail-lab,overcap
#SBATCH --account=tail-lab
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=bishop,spd-13
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/logs/rev_pr23_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/logs/rev_pr23_%j.err

set -euo pipefail
source /nethome/ksingara3/flash/miniconda3/etc/profile.d/conda.sh
conda activate vla_eval

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== PR23 CLEAN_24 + Tri-Modal Transfer Audit ==="
echo "Host: $(hostname) | Date: $(date) | Job: ${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

cd /nethome/ksingara3/flash/flawed-composition-vlas
python3 -u experiments/revival_r23_clean24_fresh100.py
echo "=== PR23 COMPLETE: $(date) ==="
