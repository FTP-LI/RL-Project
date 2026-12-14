set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export MUJOCO_GL=egl
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/plot_rise_entry_wait.py

"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/plot_loads_rise_entry_wait.py
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/plot_onset_rise_entry_wait.py
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u scripts/validation/render_rise_entry_wait.py
