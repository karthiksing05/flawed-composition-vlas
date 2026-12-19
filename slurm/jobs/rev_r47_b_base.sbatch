#!/bin/bash
#SBATCH --job-name=rev_pr47_bbase
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --nodelist=zhurong
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --array=0-2
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr47_bbase_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr47_bbase_%A_%a.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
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
SEEDS=(77 88 99)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
PJ3=$((20400 + SLURM_ARRAY_TASK_ID * 23))
PL4=$((20500 + SLURM_ARRAY_TASK_ID * 23))
PGD=$((20600 + SLURM_ARRAY_TASK_ID * 23))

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

echo "=== PR47-B Baselines+GDINO s=$SEED on $(hostname) PJ3=$PJ3 PL4=$PL4 PGD=$PGD $(date) ==="
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm joint_12_3x_r96 --seed "$SEED" --port "$PJ3" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm l4_skills_r8 --seed "$SEED" --port "$PL4" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r47_b_zerorule_2x2_grounding.py --stage serve_gdino --port "$PGD" &
PIDS+=($!)
wait_port "$PJ3"
wait_port "$PL4"
wait_port "$PGD"
$LIBERO_PY -u experiments/revival_r47_b_zerorule_2x2_grounding.py --stage eval_baselines --seed "$SEED" --port-j3 "$PJ3" --port-l4 "$PL4" --gdino-port "$PGD"
echo "=== PR47-B Baselines+GDINO s=$SEED COMPLETE $(date) ==="
