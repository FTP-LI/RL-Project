set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
mount --bind records/evaluations/custom_onnx_reference_20261102T001353_s1001/evaluate_fixed_policy.py scripts/validation/evaluate_fixed_policy.py
for role in selected-first selected-repeat; do
    for arm in lateral-median original-a original-b; do
        "$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/test_roll_entry_head_yaw_only.py "$role" "$arm"
    done
done
