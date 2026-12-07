set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
mount --bind records/evaluations/custom_onnx_reference_20261102T001353_s1001/evaluate_fixed_policy.py scripts/validation/evaluate_fixed_policy.py
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/record_roll_neck_ablation.py 2>&1 | tee records/experiments/roll-midturn-neck-ablation/run.log
