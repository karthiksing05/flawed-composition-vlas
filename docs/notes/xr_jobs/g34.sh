#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 00:35:00
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,megabot,ripl-s1,gundam,kitt,nestor,samantha,voltron,jill,gideon,walle,xaea-12,spot,cyborg,heistotron,major,baymax
#SBATCH -o /coc/flash10/ksingara3/.claude_tmp/pp/xr_%x_%j.out
# XR gates g3 (30-step train smoke: finite loss, checkpoint written) + g4 (served rollout smoke, 3 episodes).  Same as robot/.../xr_jobs/g34_*.sh but with --policy-format mesa and no --lr override of other settings.
# Usage: sbatch -J xr_g34_pi0_sl --export=ALL,MODEL=pi0,ARM=sl g34.sh
MODEL=${MODEL:?}; ARM=${ARM:?}
cd /coc/flash10/ksingara3/flawed-composition-vlas
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache HF_HUB_OFFLINE=1 HF_LEROBOT_HOME=/coc/flash10/ksingara3/robot/bench/mesa/xr_lerobot_home OMP_NUM_THREADS=2
B=/coc/flash10/ksingara3/robot/bench/mesa; PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python; PP=/coc/flash10/ksingara3/.claude_tmp/pp
LOG=$PP/xr_g3_${MODEL}_${ARM}.log; T0=$(date +%s)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 timeout 1500 $PY experiments/xr_train.py xr_${MODEL}_${ARM} --exp-name g3 --num-train-steps 30 --batch-size 32 --save-interval 30 --log-interval 1 --lr-schedule.warmup-steps 5 --overwrite > $LOG 2>&1
echo "g3 train wall $(($(date +%s)-T0)) s"; grep -E "Step [0-9]+:" $LOG | cut -c1-120 | tail -32
grep -qiE "nan" <(grep -E "Step [0-9]+:" $LOG) && echo "G3 FAIL: nan in loss" || echo "g3 no-nan ok"
CK=$B/xr_ckpt/xr_${MODEL}_${ARM}/g3/29; ls $CK | head
PORT=$((20000 + SLURM_JOB_ID % 20000))
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 timeout 1200 $PY lifelong_ood/policy/mesa/serve_xr.py --port $PORT --policy-format mesa policy:checkpoint --policy.config=xr_${MODEL}_${ARM} --policy.dir=$CK > $PP/xr_g4_serve_${MODEL}_${ARM}.log 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null' EXIT
for i in $(seq 1 120); do (echo > /dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; kill -0 $SP 2>/dev/null || { echo server died; tail -30 $PP/xr_g4_serve_${MODEL}_${ARM}.log; exit 3; }; sleep 5; done
echo server up
timeout 1200 $B/venv/bin/python experiments/xr_roll_mesa.py --tag g4b_${MODEL}_${ARM} --set mesa-composite --tasks mushroom_tray_on --episodes 3 --port $PORT --chan 1 2>&1 | grep -v -i warn | tail -8
echo "exit=$? | $(date)"
