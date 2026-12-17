#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
site="$(dirname "$here")"
kit="$site/g1-field-20261130"
export UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CYCLONEDDS_HOME="$kit/nx/dds"
export LD_LIBRARY_PATH="$kit/nx/dds/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$here:$kit/deploy:$kit/vendor/unitree_sdk2_python:$kit/nx/dds/python"
exec "$kit/nx/uv" run --no-project --python "$kit/.local/venv/bin/python" \
  python "$here/live_runner.py" --live --site "$site" --layout "$here/handset.json" \
  --telemetry-host "${G1_TELEMETRY_HOST:-192.168.110.37:55123}" "$@"
