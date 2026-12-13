#!/bin/bash
#SBATCH --job-name=rev_pr31_a1
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr31_a1_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr31_a1_%j.err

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
SEED=${SEED:?Must set SEED}
ARM=${ARM:?Must set ARM}
VLA_PORT=$((10200 + (SLURM_JOB_ID % 400)))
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
  for i in $(seq 1 120); do
    if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$port)); s.close()" 2>/dev/null; then
      echo "PR31-A VLA (${ARM} s${SEED}) ready on port ${port} after ${i}x2s"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: failed to bind port ${port}"
  exit 1
}

echo "=== PR31-A Single-Arm Live Eval (${ARM} s${SEED}, port ${VLA_PORT}) start $(date) on $(hostname) ==="
$SMOL_PY experiments/revival_r31_a_matched_cap_same_room.py --stage serve_vla \
  --arm "$ARM" --seed "$SEED" --vla-port "$VLA_PORT" &
VLA_PID=$!
wait_for_port "$VLA_PORT"

$LIBERO_PY experiments/revival_r31_a_matched_cap_same_room.py --stage client \
  --arm "$ARM" --seed "$SEED" --vla-port "$VLA_PORT"

echo "=== PR31-A Single-Arm (${ARM} s${SEED}) COMPLETE $(date) ==="
