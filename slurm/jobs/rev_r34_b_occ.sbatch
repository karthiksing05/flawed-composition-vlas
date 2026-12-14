#!/bin/bash
#SBATCH --job-name=rev_pr34_b_occ
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_b_occ_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_b_occ_%j.err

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
echo "=== PR34-B Study 2: Occlusion-Aware L4 Edge Control start $(date) on $(hostname) ==="

VLA_PORT=$((19500 + (SLURM_JOB_ID % 180)))
BRAIN_PORT=$((VLA_PORT + 200))

$OVLA_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py --stage serve_openvla_motor --port "$VLA_PORT" &
VLA_PID=$!
$SMOL_PY -u experiments/revival_r34_b_fast_rua_4b_live_and_occlusion_edge.py --stage serve_occlusion_brain --brain-port "$BRAIN_PORT" &
BRAIN_PID=$!
trap 'kill $VLA_PID $BRAIN_PID 2>/dev/null || true' EXIT

for P in $VLA_PORT $BRAIN_PORT; do
  for i in $(seq 1 90); do
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', $P), 1); s.close()" 2>/dev/null; then
      echo "Port $P ready (${i}s)"
      break
    fi
    sleep 2
  done
done

$LIBERO_PY -u experiments/revival_r34_b_fast_rua_4b_live_and_occlusion_edge.py \
  --stage client_occlusion_edge --vla-port "$VLA_PORT" --brain-port "$BRAIN_PORT"
wait $VLA_PID || true
wait $BRAIN_PID || true
echo "=== PR34-B Study 2 COMPLETE $(date) ==="
