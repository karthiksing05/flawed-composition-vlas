#!/bin/bash
#SBATCH --job-name=rev_r52_vlas
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r52_vlas_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r52_vlas_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
OPENPI_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
GROOT_PY=/coc/flash10/ksingara3/robot/groot/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
BASE_PORT=$((19600 + (SLURM_JOB_ID % 800)))

run_vla() {
  local TAG=$1
  local SRV_PY=$2
  local CHUNK=$3
  local PORT=$4
  echo "=== [PR52 Raw VLA] $TAG (chunk=$CHUNK, port=$PORT) on $(hostname) $(date) ==="
  $SRV_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode serve_vla --model_tag "$TAG" --port "$PORT" &
  local PID=$!
  for i in $(seq 1 120); do
    if $LIBERO_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then
      break
    fi
    sleep 2
  done
  $LIBERO_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode eval_client --model_tag "$TAG" --port "$PORT" --chunk_exec "$CHUNK"
  wait $PID || true
}

run_vla pi05    "$OPENPI_PY" 5 $((BASE_PORT + 0))
run_vla groot   "$GROOT_PY"  8 $((BASE_PORT + 1))
run_vla smolvla "$SMOL_PY"   5 $((BASE_PORT + 2))
run_vla xvla    "$SMOL_PY"   5 $((BASE_PORT + 3))
echo "=== PR52 RAW VLAS COMPLETE $(date) ==="
