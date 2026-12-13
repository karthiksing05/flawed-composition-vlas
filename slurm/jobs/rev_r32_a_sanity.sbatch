#!/bin/bash
#SBATCH --job-name=rev_pr32_a_san
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr32_a_san_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr32_a_san_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
echo "=== PR32-A Single-Task Rank-64 Sanity Control start $(date) on $(hostname) ==="
$SMOL_PY -u experiments/revival_r32_a_routed_scaled_continual.py --stage train_sanity --seed 11

for SARM in sanity_t55_r64_unscaled sanity_t55_r64_rslora; do
  VLA_PORT=$((10400 + (SLURM_JOB_ID % 300) + (${#SARM} % 7)))
  $SMOL_PY -u experiments/revival_r32_a_routed_scaled_continual.py --stage serve_vla \
    --arm "$SARM" --seed 11 --vla-port "$VLA_PORT" --sanity &
  VLA_PID=$!
  for i in $(seq 1 90); do
    if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$VLA_PORT)); s.close()" 2>/dev/null; then
      break
    fi
    sleep 2
  done
  $LIBERO_PY -u experiments/revival_r32_a_routed_scaled_continual.py --stage client \
    --arm "$SARM" --seed 11 --vla-port "$VLA_PORT" --sanity
  kill "$VLA_PID" 2>/dev/null || true
  wait "$VLA_PID" 2>/dev/null || true
done
echo "=== PR32-A Sanity Control COMPLETE $(date) ==="
