set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export MUJOCO_GL=egl
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/render_support_delay_route.py
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/film_support_delay_route.py
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/plot_support_delay_route.py
