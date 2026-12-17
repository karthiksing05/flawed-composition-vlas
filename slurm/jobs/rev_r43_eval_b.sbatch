#!/bin/bash
#SBATCH --job-name=rev_pr43_eb
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --nodelist=zhurong
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-3%4
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr43_eb_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr43_eb_%A_%a.err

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
ARMS=(autocal_rgb_tool l3b_joint3x_notool l3b_joint3x_noprefix_notool l4_skills_notool)
CKPT_ARMS=(NONE joint_12_3x_r96 joint_12_3x_noprefix_r96 l4_skills_r8)
IDX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
ARM=${ARMS[$IDX]}
CKPT=${CKPT_ARMS[$IDX]}

VPORT=$((17100 + IDX * 11))
BPORT=$((17500 + IDX * 11))
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

wait_port() {
  for i in $(seq 1 150); do
    if (echo >/dev/tcp/127.0.0.1/$1) 2>/dev/null; then return 0; fi
    sleep 2
  done
  echo "ERROR: port $1 timeout" >&2
  return 1
}

echo "=== PR43-B Blind Cross-Arena arm=$ARM (ckpt=$CKPT) on $(hostname) V=$VPORT B=$BPORT ==="
$SMOL_PY -u experiments/revival_r43_b_autocal_blind_tool.py --stage serve_brain --brain-port "$BPORT" &
PIDS+=($!)
wait_port "$BPORT"

if [[ "$CKPT" != "NONE" ]]; then
  $SMOL_PY -u experiments/revival_r42_train_fresh_seeds.py --stage serve_ckpt --arm "$CKPT" --seed 44 --port "$VPORT" &
  PIDS+=($!)
  wait_port "$VPORT"
  $LIBERO_PY -u experiments/revival_r43_b_autocal_blind_tool.py --stage eval --arm "$ARM" --vla-port "$VPORT" --brain-port "$BPORT"
else
  $LIBERO_PY -u experiments/revival_r43_b_autocal_blind_tool.py --stage eval --arm "$ARM" --vla-port 0 --brain-port "$BPORT"
fi
echo "=== PR43-B Blind Cross-Arena arm=$ARM COMPLETE $(date) ==="
