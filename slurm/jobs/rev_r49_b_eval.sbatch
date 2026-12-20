#!/bin/bash
#SBATCH --job-name=rev_pr49_beval
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --nodelist=zhurong
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:45:00
#SBATCH --array=0-2%3
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr49_beval_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr49_beval_%A_%a.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
SEEDS=(101 112 123)
IDX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
SEED=${SEEDS[$IDX]}

PL4=$((22250 + IDX * 31))
PJ3=$((22260 + IDX * 31))
GPORT=$((22270 + IDX * 31))
V9PORT=$((22280 + IDX * 31))
V7PORT=$((22290 + IDX * 31))

PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

wait_port() {
  for i in $(seq 1 240); do
    if (echo >/dev/tcp/127.0.0.1/$1) 2>/dev/null; then return 0; fi
    sleep 2
  done
  echo "ERROR: port $1 timeout" >&2
  return 1
}

echo "=== PR49-B CRN Live Eval seed=$SEED on $(hostname) $(date) ==="
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm l4_skills_r8 --seed "$SEED" --port "$PL4" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm joint_12_3x_r96 --seed "$SEED" --port "$PJ3" &
PIDS+=($!)
$QWEN35_PY -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py --stage serve_gdino --port "$GPORT" &
PIDS+=($!)
$QWEN35_PY -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py --stage serve_vlm --vlm-tier qwen35_9b --port "$V9PORT" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py --stage serve_vlm --vlm-tier qwen25_7b --port "$V7PORT" &
PIDS+=($!)

wait_port "$PL4"
wait_port "$PJ3"
wait_port "$GPORT"
wait_port "$V9PORT"
wait_port "$V7PORT"

$LIBERO_PY -u experiments/revival_r49_b_crn_latinsquare_typed_grounding.py \
  --stage eval_live --seed "$SEED" --l4-port "$PL4" --joint3x-port "$PJ3" \
  --gdino-port "$GPORT" --vlm9b-port "$V9PORT" --vlm7b-port "$V7PORT"
echo "=== PR49-B CRN Live Eval seed=$SEED COMPLETE $(date) ==="
