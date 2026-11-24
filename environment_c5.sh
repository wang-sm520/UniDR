#!/bin/bash
cd /home/wsm/wang-sm/UniDR-flip-mimic-c5 || return 1
export UV_PROJECT_ENVIRONMENT=/home/wsm/wang-sm/UniDR/.venv
export UV_NO_SYNC=1 UV_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD/vendor/unilab_rl/src:$PWD/vendor/unisim/src"
export UNILAB_LOCAL_UNISIM="$PWD/vendor/unisim"
export PATH="/home/wsm/.local/bin:/home/wsm/wang-sm/UniDR/.venv/bin:/usr/local/bin:/usr/bin:/bin"
export MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=
