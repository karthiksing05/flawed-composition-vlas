#!/usr/bin/env bash
#SBATCH --job-name=rev_r5_front
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=00:35:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/rev_r5_front_%j.out

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
SMOLPY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBPY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=0
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

echo "=== [1/2] Render 5 real LIBERO upright scene images for PRECOND46 ==="
PYTHONPATH="/coc/flash10/ksingara3/robot/openpi/third_party/libero:$REPO" \
  "$LIBPY" -u "$REPO/experiments/revival_render_precond_scenes.py"

echo "=== [2/2] Run 16-arm Verifier Capacity/Readout Frontier + Precondition Seam ==="
"$SMOLPY" -u "$REPO/experiments/revival_verifier_frontier.py"

echo "=== VERIFIER FRONTIER COMPLETE ==="
