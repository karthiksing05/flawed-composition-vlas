#!/bin/bash
#SBATCH --job-name=rev_pr48_bcal
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --nodelist=dynamics
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr48_bcal_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr48_bcal_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
GPORT=21310
VPORT=21420
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

wait_port() {
  for i in $(seq 1 180); do
    if (echo >/dev/tcp/127.0.0.1/$1) 2>/dev/null; then return 0; fi
    sleep 2
  done
  echo "ERROR: port $1 timeout" >&2
  return 1
}

echo "=== PR48-B Disjoint Image-Only Calibration on $(hostname) $(date) ==="
$QWEN35_PY -u experiments/revival_r48_b_doseresponse_and_calibrated_grounding.py --stage serve_gdino --port "$GPORT" &
PIDS+=($!)
$QWEN35_PY -u experiments/revival_r48_b_doseresponse_and_calibrated_grounding.py --stage serve_vlm --vlm-tier qwen35_9b --port "$VPORT" &
PIDS+=($!)
wait_port "$GPORT"
wait_port "$VPORT"
$LIBERO_PY -u experiments/revival_r48_b_doseresponse_and_calibrated_grounding.py --stage calibrate --gdino-port "$GPORT" --vlm-port "$VPORT"
echo "=== PR48-B Calibration COMPLETE $(date) ==="
