set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl
pinned="records/evaluations/custom_onnx_reference_20261102T001353_s1001/evaluate_fixed_policy.py"
mount --bind "$pinned" scripts/validation/evaluate_fixed_policy.py
observer="records/reports/getup-release-guidance-evaluation/formal-observer"
mkdir -p "$observer"
scratch=$(mktemp -d "$HOME/XGO-Duck/getup-observer-XXXXXX")
mount --bind "$scratch" "$observer"
save_view() { umount "$observer"; cp -a "$scratch"/. "$observer"/; }
trap save_view EXIT
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/evaluate_getup_release_guidance.py freeze sample score 2>&1 | tee -a records/experiments/getup-release-guidance-evaluation/run.log
