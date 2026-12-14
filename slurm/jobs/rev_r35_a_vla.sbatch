#!/bin/bash
#SBATCH --job-name=rev_pr35_avla
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr35_avla_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr35_avla_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python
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
echo "=== PR35-A VLA Multi-Layer + Bidirectional OpenVLA-OFT Live start $(date) on $(hostname) ==="

$OVLA_PY -u experiments/revival_r35_a_unconfounded_cognition_and_oft.py --stage build_vcs340

for MK in stage0_prismatic stage1_openvla_oxe stage2_openvla_libero stage2_openvla_oft_bidir; do
  $OVLA_PY -u experiments/revival_r35_a_unconfounded_cognition_and_oft.py --stage eval_vla --model-key "$MK"
done

# Official bidirectional OpenVLA-OFT-7B live 152-ep OOD + recomb steelman
VPORT=$((20500 + (SLURM_JOB_ID % 100)))
$OVLA_PY -u experiments/revival_r35_a_unconfounded_cognition_and_oft.py --stage serve_oft_bidir --port "$VPORT" &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT

python3 -c "
import socket, time
for _ in range(180):
    try:
        s = socket.create_connection(('127.0.0.1', $VPORT), timeout=2); s.close(); break
    except OSError:
        time.sleep(2)
else:
    raise RuntimeError('OFT server timeout')
"

$LIBERO_PY -u experiments/revival_r35_a_unconfounded_cognition_and_oft.py --stage client_oft_bidir_live --vla-port "$VPORT"
wait "$SRV_PID" || true
echo "=== PR35-A VLA COMPLETE $(date) ==="
