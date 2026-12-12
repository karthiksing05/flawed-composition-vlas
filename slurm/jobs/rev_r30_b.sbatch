#!/bin/bash
#SBATCH --job-name=rev_pr30_b
#SBATCH --partition=tail-lab,overcap
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr30_b_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr30_b_%j.err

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
SEED=${SEED:?Must set SEED (7, 17, or 27)}

BASE_PORT=$((9850 + (SLURM_JOB_ID % 60) * 6))
VLA_PID=""

cleanup() {
  if [ -n "${VLA_PID}" ]; then
    kill "${VLA_PID}" 2>/dev/null || true
    wait "${VLA_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

wait_for_port() {
  local port=$1
  local label=$2
  for i in $(seq 1 120); do
    if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$port)); s.close()" 2>/dev/null; then
      echo "${label} ready on port ${port} after ${i}x2s"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: ${label} failed to bind port ${port}"
  exit 1
}

echo "=== PR30-B Fixed-Scale Causal Detachment (SEED=$SEED) start $(date) on $(hostname) ==="

# 1. Train & FRESH_85 evaluate detached_refusal + coupled_joint_lam{02,10,50}
$SMOL_PY -u experiments/revival_r30_b_fixed_scale_detachment.py --stage train_refusal --seed "$SEED" --max-epochs 18

# 2. Live closed-loop LIBERO-Goal base rollouts for all 5 fixed-scale arms (20 fresh starts each = 100 eps/seed)
idx=1
for ARM in detached_refusal coupled_refusal_on_vla coupled_joint_lam02 coupled_joint_lam10 coupled_joint_lam50; do
  VLA_PORT=$((BASE_PORT + idx))
  idx=$((idx + 1))
  echo "--- Live Eval ${ARM} s${SEED} (port ${VLA_PORT}) ---"
  $SMOL_PY experiments/revival_r30_b_fixed_scale_detachment.py --stage serve_vla \
    --arm "$ARM" --seed "$SEED" --vla-port "$VLA_PORT" &
  VLA_PID=$!
  wait_for_port "$VLA_PORT" "PR30-B VLA (${ARM} s${SEED})"

  $LIBERO_PY experiments/revival_r30_b_fixed_scale_detachment.py --stage client \
    --arm "$ARM" --seed "$SEED" --vla-port "$VLA_PORT"

  kill "$VLA_PID" 2>/dev/null || true
  wait "$VLA_PID" 2>/dev/null || true
  VLA_PID=""
done

echo "=== PR30-B (SEED=$SEED) COMPLETE ($(date)) ==="
