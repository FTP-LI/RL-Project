set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl
pinned="records/evaluations/custom_onnx_reference_20261102T001353_s1001/evaluate_fixed_policy.py"
mount --bind "$pinned" scripts/validation/evaluate_fixed_policy.py
observer="records/reports/getup-standing-knee-history/formal-observer"
mkdir -p "$observer"
scratch=$(mktemp -d "$HOME/XGO-Duck/getup-observer-XXXXXX")
mount --bind "$scratch" "$observer"
save_view() { umount "$observer"; cp -a "$scratch"/. "$observer"/; }
finish() {
    result=$?
    echo "SAMPLING_EXIT_CODE=$result" >> records/experiments/getup-standing-knee-history/run.log
    save_view
}
trap finish EXIT
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/test_getup_standing_knee_history.py 2>&1 | tee -a records/experiments/getup-standing-knee-history/run.log
