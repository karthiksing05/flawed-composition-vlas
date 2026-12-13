#!/bin/bash
#SBATCH --job-name=rev_setup_rua
#SBATCH --partition=tail-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/logs/rev_setup_rua_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/logs/rev_setup_rua_%j.err

set -euo pipefail
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HUGGINGFACE_HUB_CACHE=/coc/flash10/ksingara3/robot/data/hf/home/hub
export HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

# 1. Download open-weight matched/sub-7B RUA checkpoints
/coc/flash10/ksingara3/robot/openvla/.venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
for repo in ("Haodong082399/Fast-RUA-4B-SFT", "Haodong082399/Fast-RUA-9B-SFT", "molinx-ai/Neso-4B"):
    p = snapshot_download(repo_id=repo, token=False)
    print(f"DOWNLOADED {repo} -> {p}", flush=True)
EOF

# 2. Build lightweight qwen35 venv for Qwen3.5ForConditionalGeneration (Fast-RUA-4B/9B, Neso-4B)
VENV_DIR=/coc/flash10/ksingara3/robot/qwen35/.venv
if [ ! -x "$VENV_DIR/bin/python" ]; then
    mkdir -p /coc/flash10/ksingara3/robot/qwen35
    /nethome/ksingara3/flash/miniconda3/bin/python3 -m venv "$VENV_DIR" 2>/dev/null || python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install --upgrade pip -q
"$VENV_DIR/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
"$VENV_DIR/bin/pip" install -q "transformers>=5.0.0" accelerate safetensors pillow scipy numpy qwen-vl-utils huggingface_hub

# 3. Smoke-test loading Fast-RUA-4B-SFT config & model class
"$VENV_DIR/bin/python" - <<'EOF'
import torch, transformers
from transformers import AutoConfig, AutoProcessor, AutoModelForImageTextToText
print("transformers version:", transformers.__version__, "torch:", torch.__version__, flush=True)
from huggingface_hub import snapshot_download
p = snapshot_download("Haodong082399/Fast-RUA-4B-SFT", local_files_only=True)
cfg = AutoConfig.from_pretrained(p, local_files_only=True)
print("Fast-RUA-4B-SFT model_type:", cfg.model_type, "hidden:", cfg.text_config.hidden_size, flush=True)
proc = AutoProcessor.from_pretrained(p, local_files_only=True)
m = AutoModelForImageTextToText.from_pretrained(p, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
print("LOADED Fast-RUA-4B-SFT cleanly on", torch.cuda.get_device_name(0), "params=", sum(x.numel() for x in m.parameters()), flush=True)
EOF
