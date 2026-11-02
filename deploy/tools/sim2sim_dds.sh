#!/bin/bash
# Step 3: deploy runtime <-> DDS MuJoCo bridge, real time, remote presses scripted.
# Usage: sim2sim_dds.sh BUNDLE MODEL OUTDIR [ACTUATION=position] [DT=0.005] [extra run.py args...]
# Timeline (s after the controller is online): 0.5 L2+up (FIXSTAND, 3 s), 4.5 gantry
# lowered, 5.0 R1+X (MIMIC, 17.38 s clip), end interpolation, quit at 30.
# Override with REMOTE_SCRIPT / BAND_RELEASE (e.g. flip: R1+X at 4.0, release 4.5, --prehold 2).
set -euo pipefail
BUNDLE=$1 MODEL=$2 OUT=$3 ACT=${4:-position} DT=${5:-0.005}
shift $(( $# < 5 ? $# : 5 ))
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=$HERE/.venv/bin/python
mkdir -p "$OUT"
"$PY" -m unidr_g1_deploy.bridge --model "$MODEL" --bundle "$BUNDLE" --actuation "$ACT" --dt "$DT" \
  --band-release "${BAND_RELEASE:-4.5}" --duration 36 --remote-script "${REMOTE_SCRIPT:-0.5:L2+up,5.0:R1+X}" \
  --output "$OUT/bridge.npz" >"$OUT/bridge.log" 2>&1 &
BRIDGE=$!
sleep 1
timeout 60 "$PY" -m unidr_g1_deploy.run --bundle "$BUNDLE" --domain 1 --interface lo \
  --script "30:quit" --no-keyboard --log-dir "$OUT" "$@" >"$OUT/run.log" 2>&1
wait $BRIDGE
RUN=$(ls -t "$OUT"/run-*.npz | head -1)
"$PY" "$HERE/tools/analyze_run.py" "$RUN" --bridge "$OUT/bridge.npz" --output "$OUT/metrics.json" >/dev/null
echo "$OUT/metrics.json"
