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
raw=json.loads(Path("records/evaluations/getup-supported-pitch-damping/collection.json").read_bytes())
if raw["status"]!="collected":
    raise SystemExit("Sampling did not finish: "+str(raw.get("reason",raw["status"])))
PY
"$py" -u scripts/validation/score_supported_pitch_damping.py

"$py" -u scripts/validation/render_supported_pitch_response.py
"$py" -u scripts/validation/check_supported_pitch_response.py
