set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
exec 9>"$HOME/XGO-Duck/training.lock"
flock 9
# Source gate: a qualifying candidate proceeds to the fixed evaluation before a new diagnostic.
"$py" - <<'PY'
import csv
from pathlib import Path
raw=list(csv.DictReader(Path("records/reports/getup-outward-force/results.csv").open()))
rows={}
for r in raw:rows.setdefault(r["world"],{})[r["role"]]=int(r["ending_slow_ms"])>=500
assert len(rows)==6 and all(len(v)==3 for v in rows.values())
assert sum(v["outward-force"] and not v["original-a"] and not v["original-b"] for v in rows.values())<2
PY
for pair in '1262 133' '1262 47' '1263 406' '1263 174' '1262 109' '1263 121'; do
    read -r seed world <<< "$pair"
    receipt="records/reports/getup-braking-moment/seed-${seed}-world-${world}/receipt.json"
    if [[ ! -f "$receipt" ]]; then
        "$py" -u scripts/validation/compare_front_edge_hip.py "$seed" "$world" --counter-moment
    fi
done
"$py" -u scripts/validation/review_first_stand_history.py --counter-moment
