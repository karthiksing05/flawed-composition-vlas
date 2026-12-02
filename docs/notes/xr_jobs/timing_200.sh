#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 00:40:00
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,megabot,ripl-s1,gundam,kitt,nestor,samantha,voltron,jill,gideon,walle,xaea-12,spot,cyborg,heistotron,major,baymax
#SBATCH -o /coc/flash10/ksingara3/.claude_tmp/pp/xr_%x_%j.out
# XR 200-step timing job (plan step 4).  NOT SUBMITTED.  Usage: sbatch -J xr_time_pi0_a0 --export=ALL,MODEL=pi0,ARM=a0 timing_200.sh   (repeat for sl hs j and pi05 to fix batch / GPU-h)
# Reads per-step wall time from the 10-step log lines; s/step over steps 50-200 excludes compile + warm-up.  Reference: g3 smoke on pi0_a0 measured about 2.7 s/step at batch 32 (A40).
MODEL=${MODEL:?}; ARM=${ARM:?}; BATCH=${BATCH:-32}
cd /coc/flash10/ksingara3/flawed-composition-vlas
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache HF_HUB_OFFLINE=1 HF_LEROBOT_HOME=/coc/flash10/ksingara3/robot/bench/mesa/xr_lerobot_home OMP_NUM_THREADS=2
B=/coc/flash10/ksingara3/robot/bench/mesa; PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python; PP=/coc/flash10/ksingara3/.claude_tmp/pp
grep -q '"pass": true' results/bench/xr/gates/g1_${MODEL}.json || { echo "g1 gate for $MODEL missing or failed"; exit 4; }
T0=$(date +%s)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 timeout 2000 $PY experiments/xr_train.py xr_${MODEL}_${ARM} --exp-name timing_b${BATCH} --num-train-steps 200 --batch-size $BATCH --save-interval 200 --log-interval 10 --overwrite 2>&1 | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done > $PP/xr_timing_${MODEL}_${ARM}_b${BATCH}.log
echo "total wall $(($(date +%s)-T0)) s"; grep -E "Step [0-9]+:" $PP/xr_timing_${MODEL}_${ARM}_b${BATCH}.log | cut -c1-120
echo "exit=$? | $(date)"
