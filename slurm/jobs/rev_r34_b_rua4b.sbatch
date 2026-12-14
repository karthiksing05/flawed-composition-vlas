#!/bin/bash
#SBATCH --job-name=rev_pr34_b_4b
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_b_4b_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_b_4b_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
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
echo "=== PR34-B Study 1: Live Half-Sized 4B RUAs (Fast-RUA-4B & Neso-4B) start $(date) on $(hostname) ==="

run_one_rua () {
  local MKEY=$1
  local PORT=$2
  local EXTRA_FLAG=$3
  $QWEN35_PY -u experiments/revival_r34_b_fast_rua_4b_live_and_occlusion_edge.py --stage serve_rua_4b --model-key "$MKEY" --brain-port "$PORT" &
  local PID=$!
  for i in $(seq 1 90); do
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', $PORT), 1); s.close()" 2>/dev/null; then
      echo "$MKEY server ready on port $PORT (${i}s)"
      break
    fi
    sleep 2
  done
  $LIBERO_PY -u experiments/revival_r34_b_fast_rua_4b_live_and_occlusion_edge.py --stage client_recomb_4b --model-key "$MKEY" --brain-port "$PORT" $EXTRA_FLAG
  wait $PID || true
}

P1=$((19100 + (SLURM_JOB_ID % 180)))
P2=$((P1 + 200))
run_one_rua "fast_rua_4b" "$P1" "--run-ood122"
run_one_rua "neso_4b" "$P2" ""

echo "=== PR34-B Study 1 COMPLETE $(date) ==="
