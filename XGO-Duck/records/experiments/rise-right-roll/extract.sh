set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
"$py" scripts/validation/recount_rise_right_roll.py --export
"$py" scripts/validation/extract_rise_yaw_impulse.py --right-roll
"$py" scripts/validation/geometry_rise_yaw_impulse.py --right-roll
"$py" scripts/validation/score_rise_yaw_impulse.py --right-roll --write
"$py" scripts/validation/extract_rise_right_edge.py --right-roll
"$py" scripts/validation/recount_rise_right_edge.py --right-roll --write
"$py" scripts/validation/recount_rise_right_roll.py --write-decision
