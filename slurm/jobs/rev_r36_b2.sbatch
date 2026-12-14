#!/bin/bash
#SBATCH --job-name=rev_pr36_b2
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr36_b2_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr36_b2_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python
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
echo "=== PR36-B Study 2 (Clean Wrapper-Level L3b Edge Audit, Identical 512px, Strict Post-t=40) start $(date) on $(hostname) ==="

wait_port() {
  python3 -c "
import socket, time
for _ in range(180):
    try:
        s = socket.create_connection(('127.0.0.1', $1), timeout=2); s.close(); break
    except OSError:
        time.sleep(2)
else:
    raise RuntimeError('Port $1 timeout')
"
}

BPORT=$((21720 + (SLURM_JOB_ID % 40)))
VPORT=$((21770 + (SLURM_JOB_ID % 40)))
$OVLA_PY -u experiments/revival_r35_a_unconfounded_cognition_and_oft.py --stage serve_oft_bidir --port "$VPORT" &
P_VLA=$!
$QWEN35_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage serve_brain --backend fast_rua_4b --port "$BPORT" &
P_BR=$!
trap "kill $P_VLA $P_BR 2>/dev/null || true" EXIT

wait_port "$VPORT"; wait_port "$BPORT"

$LIBERO_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage client_study2 --arm l3a_reset_only_oft --vla-port "$VPORT"
$LIBERO_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage client_study2 --arm l3b_oft_plus_gdino_edge --vla-port "$VPORT" --brain-port "$BPORT"
$LIBERO_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage client_study2 --arm l3b_oft_plus_4b_vlm_edge --vla-port "$VPORT" --brain-port "$BPORT"

echo "=== PR36-B STUDY 2 COMPLETE $(date) ==="
