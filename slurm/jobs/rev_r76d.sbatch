#!/bin/bash
#SBATCH --job-name=rev_r76d_cont
#SBATCH --partition=overcap,tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-5%3
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r76d_cont_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r76d_cont_%A_%a.err
set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
export PYTHONUNBUFFERED=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO"

SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
SEEDS=(301 302 303 304 305 306)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
BASE_PORT=$((19700 + SLURM_ARRAY_TASK_ID * 10))
PIDS=()
cleanup() {
    for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done
    wait 2>/dev/null || true
}
trap cleanup EXIT

echo "=== [PR76-D s$SEED: Anti-Forgetting Continual 6-Seed] on $(hostname) $(date) ==="
if [ ! -f results/revival/r76_audit/continual_antiforget_6seed/virgin_frames_manifest.json ]; then
    $LIBERO_PY -u experiments/revival_r76d_continual_antiforget_6seed.py --stage dump_frames
fi
if [ ! -f results/revival/r76_audit/continual_antiforget_6seed/live_router_paraphrase_qwen35_9b.json ]; then
    $QWEN35_PY -u experiments/revival_r76d_continual_antiforget_6seed.py --stage router
fi

$SMOL_PY -u experiments/revival_r76d_continual_antiforget_6seed.py --stage train --seed $SEED

# Wait for router JSON if array task > 0
for i in $(seq 1 120); do
    [ -f results/revival/r76_audit/continual_antiforget_6seed/live_router_paraphrase_qwen35_9b.json ] && break
    sleep 5
done

ARMS=(isolated_r8_matched joint_3x_r96_basereplay25 seq_olora_3x_r96_basereplay25 joint_3x_r96_noreplay)
for k in 0 1 2 3; do
    PORT=$((BASE_PORT + k))
    $SMOL_PY -u experiments/revival_r76d_continual_antiforget_6seed.py --stage serve --arm ${ARMS[$k]} --seed $SEED --port $PORT &
    PIDS+=($!)
done
for k in 0 1 2 3; do
    PORT=$((BASE_PORT + k))
    for i in $(seq 1 180); do
        if $LIBERO_PY -c "import socket; s=socket.create_connection(('127.0.0.1',$PORT),1); s.close()" 2>/dev/null; then
            break
        fi
        sleep 1
    done
done

$LIBERO_PY -u experiments/revival_r76d_continual_antiforget_6seed.py --stage eval --seed $SEED \
    --port_iso $BASE_PORT --port_jr $((BASE_PORT+1)) --port_ol $((BASE_PORT+2)) --port_jn $((BASE_PORT+3))
echo "=== [PR76-D s$SEED COMPLETE] $(date) ==="
