set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation:${PYTHONPATH:-}
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
trap 'echo "REVIEW_EXIT_CODE=$?"' EXIT
"$py" -u scripts/validation/archive_online_second_dwell.py
"$py" -u scripts/validation/recount_online_second_dwell.py
"$py" -u scripts/validation/replay_online_command_speeds.py
"$py" -u scripts/validation/plot_online_second_dwell.py
"$py" -u scripts/validation/render_online_second_dwell.py
