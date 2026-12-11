#!/bin/bash
#SBATCH --job-name=rev_pr27_b
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr27_b_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr27_b_%j.err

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

GATE_PORT=$((9620 + (SLURM_JOB_ID % 100)))
VLA_PORT=$((GATE_PORT + 1))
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

echo "=== PR27-B Unified End-to-End Agentic Stack on SmolVLA start $(date) on $(hostname) ==="

# 1. Start unified detached gate server once (Qwen2.5-VL-7B + OWLv2 + CLIP-H)
$SMOL_PY experiments/revival_r27_b_unified_e2e_stack.py --stage serve_gate --gate-port $GATE_PORT &
GATE_PID=$!
wait_for_port $GATE_PORT "PR27-B Unified Gate server"

# 2. Run Arm A: unified_agentic_smolvla (98 live eps)
$SMOL_PY experiments/revival_r27_b_unified_e2e_stack.py --stage serve_vla --arm unified_agentic_smolvla --vla-port $VLA_PORT --seed 11 &
VLA_PID=$!
wait_for_port $VLA_PORT "PR27-B Unified SmolVLA server"
$LIBERO_PY experiments/revival_r27_b_unified_e2e_stack.py --stage client --arm unified_agentic_smolvla --vla-port $VLA_PORT --gate-port $GATE_PORT --seed 11
kill "$VLA_PID" 2>/dev/null || true
wait "$VLA_PID" 2>/dev/null || true
VLA_PID=""

# Stop gate server to free VRAM before monolithic baseline
kill "$GATE_PID" 2>/dev/null || true
wait "$GATE_PID" 2>/dev/null || true
GATE_PID=""

# 3. Run Arm B: monolithic_joint_k5 (98 live eps)
$SMOL_PY experiments/revival_r27_b_unified_e2e_stack.py --stage serve_vla --arm monolithic_joint_k5 --vla-port $VLA_PORT --seed 11 &
VLA_PID=$!
wait_for_port $VLA_PORT "PR27-B Monolithic SmolVLA server"
$LIBERO_PY experiments/revival_r27_b_unified_e2e_stack.py --stage client --arm monolithic_joint_k5 --vla-port $VLA_PORT --seed 11
kill "$VLA_PID" 2>/dev/null || true
wait "$VLA_PID" 2>/dev/null || true
VLA_PID=""

# 4. Summarize paired contrasts
$SMOL_PY experiments/revival_r27_b_unified_e2e_stack.py --stage summarize
echo "=== PR27-B COMPLETE ($(date)) ==="
