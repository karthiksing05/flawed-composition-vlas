#!/bin/bash
#SBATCH --job-name=rev_pr37_csan
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr37_csan_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr37_csan_%j.err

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
echo "=== PR37-C Valid t55 Single-Task Sanity Check start $(date) on $(hostname) ==="
$SMOL_PY -u experiments/revival_r37_c_olora_moderate_and_t55.py --stage train_sanity_t55 --seed 11

VPORT=$((22180 + (SLURM_JOB_ID % 60)))
$SMOL_PY -u experiments/revival_r37_c_olora_moderate_and_t55.py --stage serve_vla --arm sanity_t55_olora_s1 --seed 11 --port "$VPORT" &
P_V=$!
trap "kill $P_V 2>/dev/null || true" EXIT

python3 -c "
import socket, time
for _ in range(180):
    try:
        s = socket.create_connection(('127.0.0.1', $VPORT), timeout=2); s.close(); break
    except OSError:
        time.sleep(2)
else:
    raise RuntimeError('Port timeout')
"

$LIBERO_PY -u experiments/revival_r37_c_olora_moderate_and_t55.py --stage client_sanity_t55 --seed 11 --vla-port "$VPORT"
echo "=== PR37-C SANITY t55 COMPLETE $(date) ==="
