#!/bin/bash
#SBATCH --job-name=rev_pr48_beval
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --nodelist=dynamics
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --array=0-2%3
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr48_beval_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr48_beval_%A_%a.err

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
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
SEEDS=(77 88 99)
IDX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
SEED=${SEEDS[$IDX]}

PL4=$((21150 + IDX * 23))
PJ3=$((21250 + IDX * 23))
GPORT=$((21350 + IDX * 23))
VPORT=$((21450 + IDX * 23))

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

echo "=== PR48-B Live Eval seed=$SEED on $(hostname) PL4=$PL4 PJ3=$PJ3 G=$GPORT V=$VPORT $(date) ==="
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm l4_skills_r8 --seed "$SEED" --port "$PL4" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm joint_12_3x_r96 --seed "$SEED" --port "$PJ3" &
PIDS+=($!)
$QWEN35_PY -u experiments/revival_r48_b_doseresponse_and_calibrated_grounding.py --stage serve_gdino --port "$GPORT" &
PIDS+=($!)
$QWEN35_PY -u experiments/revival_r48_b_doseresponse_and_calibrated_grounding.py --stage serve_vlm --vlm-tier qwen35_9b --port "$VPORT" &
PIDS+=($!)

wait_port "$PL4"
wait_port "$PJ3"
wait_port "$GPORT"
wait_port "$VPORT"

$LIBERO_PY -u experiments/revival_r48_b_doseresponse_and_calibrated_grounding.py \
  --stage eval_live --seed "$SEED" --port-l4 "$PL4" --port-j3 "$PJ3" --gdino-port "$GPORT" --vlm-port "$VPORT"
echo "=== PR48-B Live Eval seed=$SEED COMPLETE $(date) ==="
