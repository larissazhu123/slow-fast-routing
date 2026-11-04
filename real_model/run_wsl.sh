#!/usr/bin/env bash
# Runs inside WSL. Sets up an isolated Python with CUDA PyTorch, then the study.
set -euo pipefail
cd "$(dirname "$0")"
echo "[wsl] $(uname -a)"
echo "[wsl] distro: $(. /etc/os-release && echo "$PRETTY_NAME")"
nvidia-smi || echo "[wsl] nvidia-smi not found"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] installing uv (a Python installer) into ~/.local/bin"
  if command -v curl >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh
  else wget -qO- https://astral.sh/uv/install.sh | sh; fi
  export PATH="$HOME/.local/bin:$PATH"
fi
VENV="$HOME/dsframe-venv"
if [ ! -x "$VENV/bin/python" ]; then
  echo "[setup] creating Python 3.12 environment in $VENV"
  uv venv --python 3.12 "$VENV"
fi
. "$VENV/bin/activate"
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[setup] installing PyTorch with CUDA 12.8"
  uv pip install torch --index-url https://download.pytorch.org/whl/cu128
fi
uv pip install numpy scipy matplotlib pandas tqdm requests scikit-learn openai
python -c "import torch;print('[gpu] torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
python -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "[error] PyTorch cannot see the GPU"; exit 1; }
if [ ! -f real_results_quick/seed0/summary.csv ]; then
  echo "[run] quick test"
  python run_real.py --quick
fi
echo "QUICK TEST OK"
echo "[run] full run"
python run_real.py
echo "ALL DONE"
