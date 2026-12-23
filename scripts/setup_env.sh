#!/usr/bin/env bash
# Install the Python dependencies (CUDA, Apple MPS or CPU).
# Usage: bash scripts/setup_env.sh

set -e
cd "$(dirname "$0")/.."

python3 -m pip install -r requirements.txt
python3 -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| MPS', torch.backends.mps.is_available())"
