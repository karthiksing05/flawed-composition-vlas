#!/bin/bash
#SBATCH --job-name=rev_dl_ovla
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_dl_ovla_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_dl_ovla_%j.err

set -euo pipefail
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HUGGINGFACE_HUB_CACHE=/coc/flash10/ksingara3/robot/data/hf/home/hub
export HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

/coc/flash10/ksingara3/robot/openvla/.venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("openvla/openvla-7b", token=False)
print("DOWNLOADED openvla/openvla-7b ->", p, flush=True)
EOF
