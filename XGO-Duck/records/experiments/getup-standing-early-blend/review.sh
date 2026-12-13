set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH="scripts/training:scripts/validation:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
exec 9>"$HOME/XGO-Duck/training.lock"
flock 9
"$py" - <<'PY'
import json
from pathlib import Path
data=json.loads(Path("records/evaluations/getup-standing-early-blend/collection.json").read_bytes())
assert data["status"]=="collected",data.get("reason")
PY
"$py" -u scripts/validation/score_getup_early_blend.py
"$py" -u scripts/validation/check_getup_early_blend_timing.py
"$py" -u scripts/validation/measure_standing_leg_history.py
"$py" -u scripts/validation/probe_standing_knee_history.py
"$py" -u scripts/validation/render_getup_early_blend.py
