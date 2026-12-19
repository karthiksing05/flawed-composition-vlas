#!/bin/bash
#SBATCH --job-name=rev_pr47_bvlm
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --nodelist=zhurong
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-5%4
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr47_bvlm_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr47_bvlm_%A_%a.err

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
VLMS=(qwen35_4b qwen35_9b)
IDX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
SEED=${SEEDS[$((IDX % 3))]}
VLM=${VLMS[$((IDX / 3))]}

PL4=$((20700 + IDX * 17))
PJ3=$((20850 + IDX * 17))
MPORT=$((21000 + IDX * 17))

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

echo "=== PR47-B Zero-Rule 2x2 VLM=$VLM seed=$SEED on $(hostname) PL4=$PL4 PJ3=$PJ3 M=$MPORT $(date) ==="
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm l4_skills_r8 --seed "$SEED" --port "$PL4" &
PIDS+=($!)
if [ "$VLM" = "qwen35_9b" ]; then
  $SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm joint_12_3x_r96 --seed "$SEED" --port "$PJ3" &
  PIDS+=($!)
fi
$QWEN35_PY -u experiments/revival_r47_b_zerorule_2x2_grounding.py --stage serve_vlm --vlm-tier "$VLM" --port "$MPORT" &
PIDS+=($!)

wait_port "$PL4"
if [ "$VLM" = "qwen35_9b" ]; then
  wait_port "$PJ3"
else
  PJ3=0
fi
wait_port "$MPORT"

$LIBERO_PY -u experiments/revival_r47_b_zerorule_2x2_grounding.py --stage eval_vlm --seed "$SEED" --vlm-tier "$VLM" --port-l4 "$PL4" --port-j3 "$PJ3" --vlm-port "$MPORT"
echo "=== PR47-B Zero-Rule 2x2 VLM=$VLM seed=$SEED COMPLETE $(date) ==="
