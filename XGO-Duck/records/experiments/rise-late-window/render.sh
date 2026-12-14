set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export MUJOCO_GL=egl
export PYTHONPATH=scripts/training:scripts/validation
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/render_rise_late_window.py
