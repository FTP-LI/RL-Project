set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
mount --bind records/evaluations/custom_onnx_reference_20261102T001353_s1001/evaluate_fixed_policy.py scripts/validation/evaluate_fixed_policy.py
stage=roll-midturn-neck-ablation-resume
log=records/experiments/$stage/run.log
exec > >(tee -a "$log") 2>&1
trap 'echo "EXIT_CODE=$?"' EXIT
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
set -x
"$py" -u scripts/validation/record_roll_neck_ablation.py
"$py" -u scripts/validation/compare_roll_neck_ablation.py
"$py" -u scripts/validation/render_roll_neck_ablation.py
