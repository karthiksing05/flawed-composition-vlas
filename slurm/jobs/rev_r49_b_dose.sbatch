#!/bin/bash
#SBATCH --job-name=rev_pr49_bdose
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --nodelist=zhurong
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr49_bdose_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr49_bdose_%j.err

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

for VLM in qwen35_9b qwen25_7b qwen35_4b; do
  PORT=22410
  PYBIN=$QWEN35_PY
  if [ "$VLM" = "qwen25_7b" ]; then PORT=22412; PYBIN=$SMOL_PY; fi
  if [ "$VLM" = "qwen35_4b" ]; then PORT=22411; fi
  echo "=== PR49-B Stage 1 Latin-Square VLM=$VLM on $(hostname) $(date) ==="
  $PYBIN -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py --stage serve_vlm --vlm-tier "$VLM" --port "$PORT" &
  VPID=$!
  PIDS+=($VPID)
  wait_port "$PORT"
  $LIBERO_PY -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py --stage stage1_latin --vlm-tier "$VLM" --vlm-port "$PORT"
  kill "$VPID" 2>/dev/null || true
  wait "$VPID" 2>/dev/null || true
done
echo "=== PR49-B Stage 1 COMPLETE $(date) ==="
