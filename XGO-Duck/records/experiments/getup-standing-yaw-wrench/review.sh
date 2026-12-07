set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
exec 9>"$HOME/XGO-Duck/training.lock"
flock 9
"$py" - <<'PY'
from types import SimpleNamespace
import record_standing_yaw_wrench as stage
from review_getup_terminal_tilt import main
from check_final_standing_components import main as verify
node=stage.route.read(stage.route.PROJECT)["goal_execution"][stage.KEY]
col=stage.route.read(stage.route.ROOT/node["collection"],node["collection_sha256"])
assert col["status"]=="collected"
main("score",SimpleNamespace(KEY=stage.KEY,ROLES=stage.source.ROLES,REPORT=stage.REPORT,route=stage.route))
verify(stage.STAGE)
PY
"$py" -u scripts/validation/score_standing_yaw_wrench.py