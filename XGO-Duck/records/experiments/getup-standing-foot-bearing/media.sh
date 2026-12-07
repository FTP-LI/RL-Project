set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
stage=getup-standing-foot-bearing
"$py" -u scripts/validation/resolve_standing_foot_bearing.py "$stage"
"$py" -u scripts/validation/render_supported_pitch_response.py --stage "$stage"
"$py" -u scripts/validation/check_supported_pitch_response.py --stage "$stage"
"$py" -u "records/experiments/$stage/archive.py"
