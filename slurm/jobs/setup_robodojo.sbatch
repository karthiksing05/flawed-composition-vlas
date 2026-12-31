#!/bin/bash
#SBATCH --job-name=setup_rdojo
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/setup_rdojo_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/setup_rdojo_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export PIP_USER=0
export OMNI_KIT_ACCEPT_EULA=YES
export TERM=xterm-256color
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export PIP_CACHE_DIR=/coc/flash10/ksingara3/robot/.pip-cache
export CONDA_PKGS_DIRS=/coc/flash10/ksingara3/robot/.conda-pkgs
export TMPDIR=/coc/flash10/ksingara3/robot/.tmp
export XDG_CACHE_HOME=/coc/flash10/ksingara3/robot/.cache
export XDG_DATA_HOME=/coc/flash10/ksingara3/robot/.local/share
mkdir -p "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_DATA_HOME"

ROOT=/coc/flash10/ksingara3/robot/robodojo
ENV_DIR=/coc/flash10/ksingara3/robot/venvs/robodojo
CONDA=/nethome/ksingara3/flash/miniconda3/bin/conda

echo "=== [Setup RoboDojo] on $(hostname) $(date) ==="
if [ ! -d "$ROOT/.git" ]; then
    git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git "$ROOT"
fi
cd "$ROOT"
git submodule update --init --recursive

if [ ! -x "$ENV_DIR/bin/python" ]; then
    "$CONDA" create -y -p "$ENV_DIR" python=3.11
fi
export PATH="$ENV_DIR/bin:$PATH"
PY="$ENV_DIR/bin/python"

echo "=== [1/4 PyTorch cu128 + IsaacSim 5.1.0 (skip if present)] $(date) ==="
if ! "$PY" -m pip show isaacsim 2>/dev/null | grep -q "5.1.0"; then
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install "numpy==1.26.0" "typing_extensions==4.12.2" "filelock==3.13.1"
    "$PY" -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
    "$PY" -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
fi

echo "=== [2/4 IsaacLab (sudo-free editable pip install)] $(date) ==="
if [ -d "$ROOT/third_party/IsaacLab/source" ]; then
    for pkg in isaaclab isaaclab_assets isaaclab_tasks isaaclab_mimic isaaclab_rl; do
        if [ -d "$ROOT/third_party/IsaacLab/source/$pkg" ]; then
            "$PY" -m pip install --no-build-isolation -e "$ROOT/third_party/IsaacLab/source/$pkg" || true
        fi
    done
fi

echo "=== [3/4 RoboDojo base deps] $(date) ==="
if [ -f "$ROOT/requirements.txt" ]; then
    "$PY" -m pip install -r "$ROOT/requirements.txt" || true
fi
"$PY" -m pip install -e "$ROOT" --no-deps || true

echo "=== [4/4 Smoke check IsaacSim import] $(date) ==="
"$PY" -c "import torch, isaacsim; print('OK:', torch.__version__, isaacsim.__file__)"
echo "=== [Setup RoboDojo COMPLETE] $(date) ==="
