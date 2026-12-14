set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export MUJOCO_GL=egl
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/plot_rise_support_delay.py
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/render_rise_support_delay.py
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/render_rise_support_delay.py --watch
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/extract_rise_support_delay.py
