#!/usr/bin/env bash
#SBATCH --job-name=rev_r5_fac
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=00:25:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/rev_r5_fac_%j.out

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
SMOLPY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
PIPY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

echo "=== [0/4] Verify preregistered suite SHA-256 ==="
"$SMOLPY" "$REPO/experiments/revival_prereg_suite.py"

echo "=== [1/4] SmolVLA (16L SmolVLM2) Pre/Post-BC De-Confounded Factorial ==="
"$SMOLPY" -u "$REPO/experiments/revival_factorial_deconfounded.py" --stage smolvla

echo "=== [2/4] X-VLA (12L Florence-2-large) Pre/Post-BC De-Confounded Factorial ==="
"$SMOLPY" -u "$REPO/experiments/revival_factorial_deconfounded.py" --stage xvla

echo "=== [3/4] pi0.5 (18L PaliGemma) De-Confounded Readout Control ==="
"$PIPY" -u "$REPO/experiments/revival_factorial_deconfounded.py" --stage pi05

echo "=== [4/4] Merge + Paired Permutations + TOST + 2x2 Interaction Tests ==="
"$SMOLPY" -u "$REPO/experiments/revival_factorial_deconfounded.py" --stage merge

echo "=== ALL DE-CONFOUNDED FACTORIAL STAGES COMPLETE ==="
