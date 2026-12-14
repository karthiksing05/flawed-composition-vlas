#!/bin/bash
#SBATCH --job-name=rev_pr34_a
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_a_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_a_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python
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
echo "=== PR34-A OpenVLA-OFT-7B Full Cognitive & Live OOD Audit start $(date) on $(hostname) ==="

# Part 1: FRESH_85 Zero-Shot + Frozen 3-Seed MLP + 3-Seed Rank-16 LoRA
$OVLA_PY -u experiments/revival_r34_a_openvla_oft_full_audit.py --stage oft_cognitive

# Part 2: Live Closed-Loop 122 OOD + 30 Recombination (54.1 Hz chunk-8!)
PORT=$((18900 + (SLURM_JOB_ID % 180)))
$OVLA_PY -u experiments/revival_r34_a_openvla_oft_full_audit.py --stage serve_oft --port "$PORT" &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true' EXIT

# Wait for TCP port to open
for i in $(seq 1 90); do
  if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', $PORT), 1); s.close()" 2>/dev/null; then
    echo "OFT server ready on port $PORT (${i}s)"
    break
  fi
  sleep 2
done

$LIBERO_PY -u experiments/revival_r34_a_openvla_oft_full_audit.py --stage client_live_ood --port "$PORT"
wait $SRV_PID || true

# Part 3: Summarize
$OVLA_PY -u experiments/revival_r34_a_openvla_oft_full_audit.py --stage summarize
echo "=== PR34-A COMPLETE $(date) ==="
