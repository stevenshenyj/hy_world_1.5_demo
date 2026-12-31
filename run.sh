#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYTHONPATH PYTHONHOME
if [[ -x .venv/bin/python ]]; then
    source .venv/bin/activate
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/.cache" TORCH_HOME="$PWD/.cache/torch"
export MIOPEN_USER_DB_PATH="$PWD/.cache/miopen-db" MIOPEN_CUSTOM_CACHE_DIR="$PWD/.cache/miopen"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/inductor"

case "${1:-}" in
    fetch) shift; exec python3 -u fetch_models.py "$@" ;;
    offline) script=offline.py ;;
    serve) script=server.py ;;
    *) echo "Usage: ./run.sh fetch | offline [args] | serve [args]" >&2; exit 2 ;;
esac
shift
export HF_HUB_OFFLINE=1
exec python3 -u "$script" "$@"
