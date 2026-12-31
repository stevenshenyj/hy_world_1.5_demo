#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
git submodule update --init --recursive HY-WorldPlay third_party/aiter
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv --system-site-packages .venv
fi
.venv/bin/python -c 'import torch, torchvision, triton; assert torch.version.hip, "Install a matching ROCm PyTorch stack first"'
.venv/bin/python -m pip install -r hy_world15_aiter/requirements.txt
