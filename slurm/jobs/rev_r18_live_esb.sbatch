#!/bin/bash
#SBATCH --job-name=rev_r18_live
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:15:00
#SBATCH --output=logs/rev_r18_live_%j.log

set -euo pipefail
cd /nethome/ksingara3/flash/flawed-composition-vlas

export PYTHONUNBUFFERED=1
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.28
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

PI05_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
VLA_PORT=8418
GATE_PORT=8419
VLA_PID=""
GATE_PID=""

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

echo "=== PR18: LIVE CLOSED-LOOP PI0.5 + ESB-BIPARTITE VS PER-ENT CLEAN ON OBJECT+SPATIAL ==="
$PI05_PY experiments/revival_r18_live_esb_new_arenas.py --stage serve_vla --vla-port $VLA_PORT --seed 7 &
VLA_PID=$!
$SMOL_PY experiments/revival_r18_live_esb_new_arenas.py --stage serve_gate --gate-port $GATE_PORT &
GATE_PID=$!
wait_for_port $VLA_PORT "pi0.5 VLA server"
wait_for_port $GATE_PORT "PR18 Live ESB Gate server"
$LIBERO_PY experiments/revival_r18_live_esb_new_arenas.py --stage client --vla-port $VLA_PORT --gate-port $GATE_PORT --max-steps 400 --replan 5
echo "=== PR18 COMPLETE ==="
