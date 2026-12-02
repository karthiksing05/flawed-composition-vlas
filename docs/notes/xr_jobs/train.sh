#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,megabot,ripl-s1,gundam,kitt,nestor,samantha,voltron,jill,gideon,walle,xaea-12,spot,cyborg,heistotron,major,baymax
#SBATCH -o /coc/flash10/ksingara3/.claude_tmp/pp/xr_%x_%j.out
#SBATCH --requeue
# XR first-pass training arm.  NOT SUBMITTED.  Usage: sbatch -J xr_pi0_a0_s1 --export=ALL,MODEL=pi0,ARM=a0,SEED=1 train.sh   (ARM in p0 a0 sl hs j; MODEL pi0|pi05; optional STEPS=6000 BATCH=32)
# Plan arms: P0 plain, A0 token/no servo, sL servo, H* = hs frozen head, J = trained branch.  Resumes if a checkpoint dir for this exp already exists (requeue-safe), else starts fresh.
MODEL=${MODEL:?}; ARM=${ARM:?}; SEED=${SEED:-1}; STEPS=${STEPS:-6000}; BATCH=${BATCH:-32}
cd /coc/flash10/ksingara3/flawed-composition-vlas
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache HF_HUB_OFFLINE=1 HF_LEROBOT_HOME=/coc/flash10/ksingara3/robot/bench/mesa/xr_lerobot_home OMP_NUM_THREADS=2
B=/coc/flash10/ksingara3/robot/bench/mesa; PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python; PP=/coc/flash10/ksingara3/.claude_tmp/pp
# step-0 identity gate (plan step 3): xr_train.py does not run it itself, so require the g1 result for this model.
grep -q '"pass": true' results/bench/xr/gates/g1_${MODEL}.json || { echo "g1 gate for $MODEL missing or failed"; exit 4; }
EXP=s${SEED}_${STEPS}x${BATCH}; D=$B/xr_ckpt/xr_${MODEL}_${ARM}/$EXP
if [ -d $D ] && ls $D | grep -qE '^[0-9]+$'; then MODE=--resume; else MODE=--overwrite; fi
echo "[xr_train] $(date) $(hostname) xr_${MODEL}_${ARM} $EXP $MODE"; nvidia-smi -L
XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 $PY experiments/xr_train.py xr_${MODEL}_${ARM} --exp-name $EXP --seed $SEED --num-train-steps $STEPS --batch-size $BATCH $MODE 2>&1 | while IFS= read -r l; do echo "$(date +%s) $l"; done
echo "exit=$? | $(date)"
