#!/usr/bin/env bash
#SBATCH --job-name=rev_clean_bench
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/rev_clean_bench_%j.out

set -euo pipefail

REPO=/nethome/ksingara3/flash/flawed-composition-vlas
SMOLPY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
PIPY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

echo "=== [1/4] Verify FRESH50 benchmark ==="
"$SMOLPY" "$REPO/experiments/revival_fresh50_suite.py"

echo "=== [2/4] Factorial matched control: SmolVLA + SmolVLM2 (2x2x2 + 32L) ==="
"$SMOLPY" -u "$REPO/experiments/revival_factorial_matched.py" --stage smolvla

echo "=== [3/4] Factorial matched control: pi0.5 (prefix18 kv + hid) & merge ==="
"$PIPY" -u "$REPO/experiments/revival_factorial_matched.py" --stage pi05
"$SMOLPY" -u "$REPO/experiments/revival_factorial_matched.py" --stage merge

echo "=== [4/4] Neutral zero-hint 4-arm generative router ablation (Qwen2.5-VL-7B & SmolVLM2-500M) ==="
"$SMOLPY" -u "$REPO/experiments/revival_neutral_router_ablation.py"

echo "=== ALL CLEAN BENCHMARK STAGES COMPLETE ==="
