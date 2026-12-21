#!/bin/bash
#SBATCH --job-name=rev_r52_wams
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r52_wams_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r52_wams_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
WAM_PY=/coc/flash10/ksingara3/robot/wam/.venv/bin/python
OPENPI_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python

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
BASE_PORT=$((19700 + (SLURM_JOB_ID % 800)))

run_pair() {
  local TAG=$1
  local MODE=$2
  local SRV_PY=$3
  local CHUNK=$4
  local PORT=$5
  local DO_RAW=$6
  echo "=== [PR52 WAM/VF-RUA] $TAG (raw=$DO_RAW, chunk=$CHUNK, port=$PORT) on $(hostname) $(date) ==="
  $SRV_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode "$MODE" --model_tag "$TAG" --port "$PORT" &
  local PID=$!
  for i in $(seq 1 150); do
    if $LIBERO_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then
      break
    fi
    sleep 2
  done
  if [ "$DO_RAW" = "1" ]; then
    echo "--- Running RAW $TAG $(date) ---"
    $LIBERO_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode eval_client --model_tag "$TAG" --port "$PORT" --chunk_exec "$CHUNK"
    # Restart server for VF-RUA pass (client shuts down server cleanly at end)
    wait $PID || true
    $SRV_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode "$MODE" --model_tag "$TAG" --port "$PORT" &
    PID=$!
    for i in $(seq 1 150); do
      if $LIBERO_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then
        break
      fi
      sleep 2
    done
  fi
  echo "--- Running VF-RUA($TAG) $(date) ---"
  $LIBERO_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode eval_client --model_tag "$TAG" --port "$PORT" --chunk_exec "$CHUNK" --use_vf_rua
  wait $PID || true
}

run_pair lawam   serve_lawam   "$WAM_PY"    8 $((BASE_PORT + 0)) 1
run_pair fastwam serve_fastwam "$WAM_PY"    8 $((BASE_PORT + 1)) 1
run_pair pi05    serve_vla     "$OPENPI_PY" 5 $((BASE_PORT + 2)) 0
echo "=== PR52 WAMS + VF-RUA COMPLETE $(date) ==="
