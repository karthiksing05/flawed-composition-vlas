#!/bin/bash
#SBATCH --job-name=rev_pr33_b2
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr33_b2_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr33_b2_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python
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
ARM=${ARM:?Must set ARM (l1_openvla7b_direct, l3_qwen7b_plus_openvla7b, or l4_sensor_only_rua_7b)}
VLA_PORT=$((11500 + (SLURM_JOB_ID % 180)))
BRAIN_PORT=$((11700 + (SLURM_JOB_ID % 180)))
VLA_PID=""
BRAIN_PID=""

cleanup() {
  for p in "$VLA_PID" "$BRAIN_PID"; do
    if [ -n "$p" ]; then kill "$p" 2>/dev/null || true; wait "$p" 2>/dev/null || true; fi
  done
}
trap cleanup EXIT

wait_for_port() {
  local port=$1; local lbl=$2
  for i in $(seq 1 150); do
    if $OVLA_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$port)); s.close()" 2>/dev/null; then
      echo "$lbl ready on $port"; return 0
    fi
    sleep 2
  done
  echo "ERROR: $lbl failed to bind $port"; exit 1
}

echo "=== PR33-B Study 2 Zero-Shot Recombination ($ARM) start $(date) on $(hostname) ==="
VLA_ARG=""
BRAIN_ARG=""

if [ "$ARM" = "l1_openvla7b_direct" ] || [ "$ARM" = "l3_qwen7b_plus_openvla7b" ]; then
  $OVLA_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py --stage serve_openvla_motor --port "$VLA_PORT" &
  VLA_PID=$!
  wait_for_port "$VLA_PORT" "OpenVLA-7B"
  VLA_ARG="--vla-port $VLA_PORT"
fi

if [ "$ARM" = "l3_qwen7b_plus_openvla7b" ]; then
  $SMOL_PY -u experiments/revival_r33_b_rua_edge_control.py --stage serve_rua_brain --brain-port "$BRAIN_PORT" --no-gdino &
  BRAIN_PID=$!
  wait_for_port "$BRAIN_PORT" "Qwen2.5-VL-7B L3 Router"
  BRAIN_ARG="--brain-port $BRAIN_PORT"
elif [ "$ARM" = "l4_sensor_only_rua_7b" ] || [ "$ARM" = "l4_rua_7b_tool_grounded" ]; then
  $SMOL_PY -u experiments/revival_r33_b_rua_edge_control.py --stage serve_rua_brain --brain-port "$BRAIN_PORT" &
  BRAIN_PID=$!
  wait_for_port "$BRAIN_PORT" "Qwen2.5-VL-7B + GroundingDINO RUA"
  BRAIN_ARG="--brain-port $BRAIN_PORT"
fi

$LIBERO_PY -u experiments/revival_r33_b_rua_edge_control.py --stage client_recomb \
  --arm "$ARM" $VLA_ARG $BRAIN_ARG --n-starts 5
echo "=== PR33-B Study 2 ($ARM) COMPLETE $(date) ==="
