#!/bin/bash
#SBATCH --job-name=rev_pr30_a
#SBATCH --partition=tail-lab,overcap
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr30_a_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr30_a_%j.err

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
SEED=${SEED:?Must set SEED (11, 22, or 33)}

BASE_PORT=$((9800 + (SLURM_JOB_ID % 80) * 5))
GATE_PORT=$BASE_PORT
GATE_PID=""
VLA_PID=""

cleanup() {
  for p in "${VLA_PID}" "${GATE_PID}"; do
    if [ -n "$p" ]; then
      kill "$p" 2>/dev/null || true
      wait "$p" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

wait_for_port() {
  local port=$1
  local label=$2
  for i in $(seq 1 150); do
    if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$port)); s.close()" 2>/dev/null; then
      echo "${label} ready on port ${port} after ${i}x2s"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: ${label} failed to bind port ${port}"
  exit 1
}

echo "=== PR30-A Same-Room Continual + Non-Scene-Keyed Router (SEED=$SEED) start $(date) on $(hostname) ==="

# 1. Train all 3 arms for this seed (fast: ~5 min total)
$SMOL_PY experiments/revival_r30_a_same_room_continual.py --stage train --seed "$SEED"

# 2. Launch non-scene-keyed Qwen2.5-VL-7B multimodal router + visual-only control server
$SMOL_PY experiments/revival_r30_a_same_room_continual.py --stage serve_router --seed "$SEED" --gate-port "$GATE_PORT" &
GATE_PID=$!
wait_for_port "$GATE_PORT" "PR30-A Router server"

# 3. Evaluate all 3 weight regimes inside the identical shell
idx=1
for WARM in ${WARMS:-mono_same_room replay_same_room detached_same_room}; do
  VLA_PORT=$((BASE_PORT + idx))
  idx=$((idx + 1))
  echo "--- Eval ${WARM} s${SEED} (port ${VLA_PORT}) ---"
  $SMOL_PY experiments/revival_r30_a_same_room_continual.py --stage serve_vla \
    --weight-arm "$WARM" --seed "$SEED" --vla-port "$VLA_PORT" &
  VLA_PID=$!
  wait_for_port "$VLA_PORT" "PR30-A VLA (${WARM} s${SEED})"

  $LIBERO_PY experiments/revival_r30_a_same_room_continual.py --stage client \
    --weight-arm "$WARM" --seed "$SEED" --vla-port "$VLA_PORT" --gate-port "$GATE_PORT"

  kill "$VLA_PID" 2>/dev/null || true
  wait "$VLA_PID" 2>/dev/null || true
  VLA_PID=""
done

echo "=== PR30-A (SEED=$SEED) COMPLETE ($(date)) ==="
