set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
exec 9>"$HOME/XGO-Duck/training.lock"
flock 9
"$py" - <<'PY'
from pathlib import Path
import json
raw=json.loads(Path("records/evaluations/getup-reversal-yaw-damping/collection.json").read_bytes())
if raw["status"]!="collected":
    raise SystemExit("Sampling did not finish: "+str(raw.get("reason",raw["status"])))
PY
"$py" -u scripts/validation/score_reversal_yaw_damping.py
"$py" -u scripts/validation/check_standing_reversal_readback.py
XGO_FIGURE_STYLE=1 PYTHONPATH="$PYTHONPATH:/mnt/c/Users/atlas-win/.codex/skills/figure-style" "$py" -u scripts/validation/render_reversal_yaw_response.py
"$py" -u scripts/validation/check_reversal_yaw_response.py
"$py" -u scripts/validation/verify_reversal_command_clock.py
