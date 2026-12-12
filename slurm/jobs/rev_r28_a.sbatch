#!/bin/bash
#SBATCH --job-name=rev_pr28_a
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr28_a_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr28_a_%j.err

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
SHELL_MODE=${SHELL_MODE:?Must set SHELL_MODE (no_shell or with_shell)}
SAFETY_FLAG=""
if [ "$SEED" = "11" ]; then
  SAFETY_FLAG="--run-safety"
fi

BASE_PORT=$((9700 + (SLURM_JOB_ID % 100) * 5))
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

echo "=== PR28-A (SEED=$SEED SHELL_MODE=$SHELL_MODE SAFETY_FLAG=$SAFETY_FLAG) start $(date) on $(hostname) ==="

if [ "$SHELL_MODE" = "with_shell" ]; then
  $SMOL_PY experiments/revival_r28_a_2x2_e2e_factorial.py --stage serve_gate --gate-port $GATE_PORT &
  GATE_PID=$!
  wait_for_port $GATE_PORT "PR28-A Multimodal Gate server"
fi

idx=1
for WARM in ${WARMS:-mono_struct replay_struct detached_struct}; do
  VLA_PORT=$((BASE_PORT + idx))
  idx=$((idx + 1))
  echo "--- Running ${WARM}__${SHELL_MODE} (seed=${SEED}, vla_port=${VLA_PORT}) ---"
  $SMOL_PY experiments/revival_r28_a_2x2_e2e_factorial.py --stage serve_vla \
    --weight-arm "$WARM" --shell-mode "$SHELL_MODE" --vla-port "$VLA_PORT" --seed "$SEED" &
  VLA_PID=$!
  wait_for_port $VLA_PORT "PR28-A VLA (${WARM}__${SHELL_MODE} s${SEED})"

  $LIBERO_PY experiments/revival_r28_a_2x2_e2e_factorial.py --stage client \
    --weight-arm "$WARM" --shell-mode "$SHELL_MODE" --vla-port "$VLA_PORT" --gate-port "$GATE_PORT" \
    --seed "$SEED" $SAFETY_FLAG

  kill "$VLA_PID" 2>/dev/null || true
  wait "$VLA_PID" 2>/dev/null || true
  VLA_PID=""
done

echo "=== PR28-A (SEED=$SEED SHELL_MODE=$SHELL_MODE) COMPLETE ($(date)) ==="
