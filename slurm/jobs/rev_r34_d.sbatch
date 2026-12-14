#!/bin/bash
#SBATCH --job-name=rev_pr34_d
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_d_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_d_%j.err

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
SEED=${SEED:?Must pass SEED (11, 22, or 33)}
echo "=== PR34-D O-LoRA Continual Learning seed=$SEED start $(date) on $(hostname) ==="

# Step 1: Train both O-LoRA arms (zero-replay & 1x-replay)
$SMOL_PY -u experiments/revival_r34_d_olora_continual.py --stage train --seed "$SEED"

# Step 2: Start live System-2 Qwen2.5-VL-7B 12-skill router (exact PR32-A router)
RPORT=$((19900 + (SLURM_JOB_ID % 180)))
VPORT=$((RPORT + 200))
$SMOL_PY -u experiments/revival_r32_a_routed_scaled_continual.py --stage serve_router --router-port "$RPORT" &
RPID=$!
trap 'kill $RPID ${VPID:-} 2>/dev/null || true' EXIT

for i in $(seq 1 90); do
  if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', $RPORT), 1); s.close()" 2>/dev/null; then
    echo "Router ready on port $RPORT (${i}s)"
    break
  fi
  sleep 2
done

# Step 3: Live-routed eval for both O-LoRA arms
for ARM in olora_r64_rs_taskid olora_replay_r64_rs_taskid; do
  $SMOL_PY -u experiments/revival_r34_d_olora_continual.py --stage serve_vla --arm "$ARM" --seed "$SEED" --vla-port "$VPORT" &
  VPID=$!
  for i in $(seq 1 90); do
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', $VPORT), 1); s.close()" 2>/dev/null; then
      echo "O-LoRA VLA ($ARM) ready on port $VPORT (${i}s)"
      break
    fi
    sleep 2
  done
  $LIBERO_PY -u experiments/revival_r34_d_olora_continual.py --stage client --arm "$ARM" --seed "$SEED" --vla-port "$VPORT" --router-port "$RPORT"
  kill $VPID 2>/dev/null || true
  wait $VPID 2>/dev/null || true
  VPORT=$((VPORT + 1))
done

kill $RPID 2>/dev/null || true
wait $RPID 2>/dev/null || true
echo "=== PR34-D seed=$SEED COMPLETE $(date) ==="
