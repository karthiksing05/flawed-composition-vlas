#!/bin/bash
#SBATCH --job-name=rev_pr49_bcal
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --nodelist=zhurong
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr49_bcal_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr49_bcal_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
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

echo "=== PR49-B Select Top-4 & Equal-Budget 1D Image Calibration on $(hostname) $(date) ==="
$LIBERO_PY -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py --stage select_screen

$QWEN35_PY -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py --stage serve_gdino --port 22415 &
PIDS+=($!)
$QWEN35_PY -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py --stage serve_vlm --vlm-tier qwen35_9b --port 22410 &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py --stage serve_vlm --vlm-tier qwen25_7b --port 22412 &
PIDS+=($!)

wait_port 22415
wait_port 22410
wait_port 22412

$LIBERO_PY -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py \
  --stage calibrate --gdino-port 22415 --vlm9b-port 22410 --vlm7b-port 22412
echo "=== PR49-B Calibration COMPLETE $(date) ==="
