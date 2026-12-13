set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
mount --bind records/evaluations/custom_onnx_reference_20261102T001353_s1001/evaluate_fixed_policy.py scripts/validation/evaluate_fixed_policy.py
log=records/experiments/rise-tail-balance/run.log
exec > >(tee -a "$log") 2>&1
trap 'echo "EXIT_CODE=$?"' EXIT
date -Is
case ${1:-trace} in trace|compare) task=${1:-trace} ;; *) exit 2 ;; esac
set -x
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/"${task}_rise_tail_balance.py"
