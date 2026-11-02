#!/bin/bash
# Prepare the final section-8.4 checkpoint's export and deployment evidence.
set -euo pipefail

if [[ ${1-} == --help ]]; then
    cat <<'USAGE'
Usage: bash logs/flip-mimic-20261102/v2/dr8/run-deploy-acceptance.sh GENESIS_CHECKPOINT
Creates a fresh v2/dr8-deploy-<UTC timestamp>-<pid> directory, exports the checkpoint,
records 224-step nominal and 100-step autoreset (interval 24) goldens, checks the
original reference byte-for-byte, runs all deploy tests with five parity cases,
and records one 225-frame sim2sim video. All Python uses uv and run-readonly.sh.
USAGE
    exit 0
fi
if [[ $# -ne 1 || ! -f $1 ]]; then
    printf 'Expected one existing Genesis checkpoint; use --help.\n' >&2
    exit 2
fi

readonly task_root=/home/wsm/wang-sm/UniDR-flip-mimic
readonly evidence_root="$task_root/logs/flip-mimic-20261102/v2"
readonly isolation="$evidence_root/run-readonly.sh"
readonly uv_binary=/home/wsm/.local/bin/uv
readonly checkpoint_path="$(readlink -f "$1")"
readonly output_dir="$evidence_root/dr8-deploy-$(date -u +%Y%m%dT%H%M%SZ)-$$"
readonly deploy_venv=/home/wsm/wang-sm/UniDR-real-deploy/deploy/.venv
readonly old_case_root=/home/wsm/wang-sm/UniDR-real-deploy/logs/real-deploy-20261031/g157-smoke
readonly old_154_bundle=/home/wsm/wang-sm/UniDR-motion-deploy-dr/logs/motion-deploy-dr-20261015/formal/bundle
readonly old_154_golden="$task_root/logs/real-deploy-20261031/golden/golden_mujoco_nominal.npz"

for input_file in \
    "$old_154_bundle/manifest.json" "$old_154_golden" \
    "$old_case_root/g1_flip_tracking-bundle/manifest.json" \
    "$old_case_root/g1_flip_tracking-golden.npz" \
    "$old_case_root/g1_motion_tracking_deploy-bundle/manifest.json" \
    "$old_case_root/g1_motion_tracking_deploy-golden.npz"; do
    if [[ ! -f $input_file ]]; then
        printf 'Required legacy parity evidence missing: %s\n' "$input_file" >&2
        exit 2
    fi
done

mkdir "$output_dir"
printf 'Evidence directory: %s\n' "$output_dir"
printf '%s\n' "$checkpoint_path" > "$output_dir/checkpoint.txt"
git -C "$task_root" rev-parse HEAD > "$output_dir/observed-head.txt"
sha256sum "$task_root/src/unilab/conf/ppo/task/g1_flip_tracking/unidr_mimic.yaml" \
    > "$output_dir/shared-owner-sha256.txt"
printf 'stage\texit_code\telapsed_seconds\n' > "$output_dir/results.tsv"

run_stage() {
    local stage="$1"
    shift
    printf '%q ' "$@" > "$output_dir/$stage.command.sh"
    printf '\n' >> "$output_dir/$stage.command.sh"
    printf 'Starting %s\n' "$stage"
    local started_seconds=$SECONDS
    local stage_status=0
    "$@" > "$output_dir/$stage.log" 2>&1 || stage_status=$?
    printf '%s\t%s\t%s\n' "$stage" "$stage_status" "$((SECONDS - started_seconds))" \
        >> "$output_dir/results.tsv"
    if [[ $stage_status -ne 0 ]]; then
        printf 'Stage %s failed (%s); see %s/%s.log\n' \
            "$stage" "$stage_status" "$output_dir" "$stage" >&2
        return "$stage_status"
    fi
}

run_stage export "$isolation" "$uv_binary" run --no-sync python \
    scripts/export_motion_policy.py "$checkpoint_path" "$output_dir/mimic-839-bundle" --steps 64
run_stage reference-cmp cmp \
    "$task_root/src/unilab/assets/motions/g1/flip_360_001__A304.npz" \
    "$output_dir/mimic-839-bundle/reference_motion.npz"
run_stage golden-nominal "$isolation" "$uv_binary" run --no-sync python \
    deploy/tools/record_golden.py "$checkpoint_path" "$output_dir/golden-nominal.npz" --steps 224
run_stage golden-autoreset "$isolation" "$uv_binary" run --no-sync python \
    deploy/tools/record_golden.py "$checkpoint_path" "$output_dir/golden-autoreset.npz" \
    --steps 100 --autoreset --autoreset-interval 24

readonly parity_cases="$old_case_root/g1_flip_tracking-bundle=$old_case_root/g1_flip_tracking-golden.npz,$old_case_root/g1_motion_tracking_deploy-bundle=$old_case_root/g1_motion_tracking_deploy-golden.npz,$output_dir/mimic-839-bundle=$output_dir/golden-nominal.npz,$output_dir/mimic-839-bundle=$output_dir/golden-autoreset.npz"
run_stage deploy-tests "$isolation" env \
    "UV_PROJECT_ENVIRONMENT=$deploy_venv" "PYTHONPATH=$task_root/deploy" \
    "UNIDR_DEPLOY_BUNDLE=$old_154_bundle" "UNIDR_DEPLOY_GOLDEN=$old_154_golden" \
    "UNIDR_DEPLOY_CASES=$parity_cases" \
    "$uv_binary" run --no-sync --project deploy python -m pytest deploy/tests -q -s -rs \
    "--junitxml=$output_dir/deploy-tests.xml"
run_stage sim2sim "$isolation" env \
    "UV_PROJECT_ENVIRONMENT=$deploy_venv" "PYTHONPATH=$task_root/deploy" \
    "$uv_binary" run --no-sync --project deploy python deploy/tools/sim2sim_video.py \
    --bundle "$output_dir/mimic-839-bundle" \
    --model "$task_root/src/unilab/assets/robots/g1/scene_flat.xml" \
    --no-self-collision --hold 0 --max-tilt 0 --no-clip-targets \
    --view front --width 640 --height 360 --output "$output_dir/sim2sim"
run_stage summary "$isolation" env \
    "UV_PROJECT_ENVIRONMENT=$deploy_venv" "PYTHONPATH=$task_root/deploy" \
    "$uv_binary" run --no-sync --project deploy python \
    logs/flip-mimic-20261102/v2/dr8/summarize-deploy.py "$output_dir"
printf 'Completed; summary: %s/summary.json\n' "$output_dir"
