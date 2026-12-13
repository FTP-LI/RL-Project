set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl
pinned="records/evaluations/custom_onnx_reference_20261102T001353_s1001/evaluate_fixed_policy.py"
mount --bind "$pinned" scripts/validation/evaluate_fixed_policy.py
log=records/experiments/route-drive-preflight/matched.log
trap 'echo "PREFLIGHT_EXIT_CODE=$?" >> "$log"' EXIT
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/matched_route_drive_preflight.py "$@" 2>&1 | tee -a "$log"
