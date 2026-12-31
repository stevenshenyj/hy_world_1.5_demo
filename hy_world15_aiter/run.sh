#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
unset PYTHONPATH PYTHONHOME
if [[ -x .venv/bin/python ]]; then
    source .venv/bin/activate
fi
if [[ ! -d third_party/aiter/aiter || ! -d HY-WorldPlay/wan ]]; then
    echo "Missing submodules. Run ./hy_world15_aiter/prepare.sh first." >&2
    exit 1
fi
if [[ -z "${ROCR_VISIBLE_DEVICES:-}" ]]; then
    echo "Set ROCR_VISIBLE_DEVICES to one or two allocated, idle gfx1201 GPUs." >&2
    exit 1
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$PWD/.cache" TORCHDYNAMO_DISABLE=1
export PYTHONPATH="$PWD/third_party/aiter" AITER_META_DIR="$PWD/third_party/aiter"
export AITER_TRITON_ONLY=1 GPU_ARCHS=gfx1201 PYTORCH_ROCM_ARCH=gfx1201
WORLDPLAY_AITER_REVISION=$(git -C third_party/aiter rev-parse HEAD)
export WORLDPLAY_AITER_REVISION
export AITER_JIT_DIR="$PWD/.cache/aiter/$WORLDPLAY_AITER_REVISION"
export TRITON_CACHE_DIR="$PWD/.cache/triton" TORCH_EXTENSIONS_DIR="$PWD/.cache/extensions"
export MIOPEN_USER_DB_PATH="$PWD/.cache/miopen-db" MIOPEN_CUSTOM_CACHE_DIR="$PWD/.cache/miopen"
exec python3 -u hy_world15_aiter/launch.py "$@"
