#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,megabot,ripl-s1,gundam,kitt,nestor,samantha,voltron,jill,gideon,walle,xaea-12,spot,cyborg,heistotron,major,baymax
#SBATCH -o /coc/flash10/ksingara3/.claude_tmp/pp/xr_%x_%j.out
# XR gate g4 (rollout smoke) on an existing g3 checkpoint.  Usage: sbatch -J xr_g4_pi0_a0 --export=ALL,MODEL=pi0,ARM=a0 g4.sh
# Fix vs the earlier g34_*.sh: serve_policy.py picks the MESA observation wrapper only if "mesa" is in the config name (xr_pi0_a0 has none), so pass --policy-format mesa.
MODEL=${MODEL:?}; ARM=${ARM:?}
cd /coc/flash10/ksingara3/flawed-composition-vlas
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache HF_HUB_OFFLINE=1 HF_LEROBOT_HOME=/coc/flash10/ksingara3/robot/bench/mesa/xr_lerobot_home OMP_NUM_THREADS=2
B=/coc/flash10/ksingara3/robot/bench/mesa; PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python; PP=/coc/flash10/ksingara3/.claude_tmp/pp
CK=$B/xr_ckpt/xr_${MODEL}_${ARM}/g3/29; [ -d $CK/params ] || { echo "no g3 checkpoint $CK"; exit 2; }
PORT=$((20000 + SLURM_JOB_ID % 20000))
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 timeout 1200 $PY lifelong_ood/policy/mesa/serve_xr.py --port $PORT --policy-format mesa policy:checkpoint --policy.config=xr_${MODEL}_${ARM} --policy.dir=$CK > $PP/xr_g4_serve_${MODEL}_${ARM}.log 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null' EXIT
for i in $(seq 1 120); do (echo > /dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; kill -0 $SP 2>/dev/null || { echo server died; tail -30 $PP/xr_g4_serve_${MODEL}_${ARM}.log; exit 3; }; sleep 5; done
echo server up
timeout 1200 $B/venv/bin/python experiments/xr_roll_mesa.py --tag g4b_${MODEL}_${ARM} --set mesa-composite --tasks mushroom_tray_on --episodes 3 --port $PORT --chan 1 2>&1 | grep -v -i warn | tail -8
echo "exit=$? | $(date)"
