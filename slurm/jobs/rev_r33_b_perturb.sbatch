#!/bin/bash
#SBATCH --job-name=rev_pr33_b1
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr33_b1_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr33_b1_%j.err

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
ARM=${ARM:?Must set ARM (l3_reset_only_vla or l4_edge_monitored_rua)}
VLA_PORT=$((11100 + (SLURM_JOB_ID % 180)))
BRAIN_PORT=$((11300 + (SLURM_JOB_ID % 180)))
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

echo "=== PR33-B Study 1 Edge Perturbation ($ARM) start $(date) on $(hostname) ==="
$OVLA_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py --stage serve_openvla_motor --port "$VLA_PORT" &
VLA_PID=$!
wait_for_port "$VLA_PORT" "OpenVLA-7B"

$SMOL_PY -u experiments/revival_r33_b_rua_edge_control.py --stage serve_rua_brain --brain-port "$BRAIN_PORT" --no-gdino &
BRAIN_PID=$!
wait_for_port "$BRAIN_PORT" "Qwen2.5-VL-7B Edge Monitor"

$LIBERO_PY -u experiments/revival_r33_b_rua_edge_control.py --stage client_perturb \
  --arm "$ARM" --vla-port "$VLA_PORT" --brain-port "$BRAIN_PORT" --n-starts 5
echo "=== PR33-B Study 1 ($ARM) COMPLETE $(date) ==="
