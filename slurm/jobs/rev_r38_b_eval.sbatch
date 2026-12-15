#!/bin/bash
#SBATCH --job-name=rev_pr38_bev
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr38_bev_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr38_bev_%j.err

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
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
ARM=${ARM:?Must pass ARM}
SEED=${SEED:?Must pass SEED}
VLA_PORT=$((11500 + (SLURM_JOB_ID % 300)))
GATE_PORT=$((11900 + (SLURM_JOB_ID % 300)))
VLA_PID=""
GATE_PID=""

cleanup() {
  for pid in "${VLA_PID}" "${GATE_PID}"; do
    if [ -n "$pid" ]; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

wait_for_port() {
  local port=$1
  local label=$2
  for i in $(seq 1 150); do
    if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$port)); s.close()" 2>/dev/null; then
      echo "$label ready on port ${port} after ${i}x2s"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: $label failed to bind port ${port}"
  exit 1
}

echo "=== PR38-B 12-Skill Eval arm=$ARM seed=$SEED start $(date) on $(hostname) ==="
$SMOL_PY -u experiments/revival_r38_b_12skill_continual.py --stage serve_router --port "$GATE_PORT" &
GATE_PID=$!
wait_for_port "$GATE_PORT" "Qwen2.5-VL-7B 16-Skill Router"

$SMOL_PY -u experiments/revival_r38_b_12skill_continual.py --stage serve_vla --arm "$ARM" --seed "$SEED" --port "$VLA_PORT" &
VLA_PID=$!
wait_for_port "$VLA_PORT" "SmolVLA ${ARM} s${SEED}"

$LIBERO_PY -u experiments/revival_r38_b_12skill_continual.py --stage client --arm "$ARM" --seed "$SEED" --vla-port "$VLA_PORT" --router-port "$GATE_PORT"
echo "=== PR38-B 12-Skill Eval arm=$ARM seed=$SEED COMPLETE $(date) ==="
