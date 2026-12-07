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
raw=json.loads(Path("records/evaluations/getup-pitch-hold-development/collection.json").read_bytes())
if raw["status"]!="collected":
    raise SystemExit("Sampling did not finish: "+str(raw.get("reason",raw["status"])))
PY
for action in score tracking video; do
    "$py" -u scripts/validation/score_pitch_hold_development.py "$action"
done
