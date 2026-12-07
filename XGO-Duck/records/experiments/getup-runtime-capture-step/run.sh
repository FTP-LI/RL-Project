set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
exec 9>"$HOME/XGO-Duck/training.lock"
flock 9
"$py" - <<'PY'
import csv
from pathlib import Path
path=Path("records/reports/getup-official-capture-step/results.csv")
with path.open() as f:
    cases={}
    for row in csv.DictReader(f):
        cases.setdefault(row["world"],{})[row["role"]]=int(row["ending_slow_ms"])>=500
assert len(cases)==6 and all(len(r)==3 for r in cases.values())
gains=sum(r["official-forward-capture"] and not r["original-a"] and not r["original-b"] for r in cases.values())
if gains>=2:
    raise SystemExit("Advance the current candidate to fixed evaluation first")
print("Completed source study: common new cases",gains,flush=True)
PY
for entry in '1262 47' '1262 133' '1262 109' '1263 174' '1263 406' '1263 121'; do
    read -r seed world <<< "$entry"
    receipt="records/reports/getup-runtime-capture-step/seed-${seed}-world-${world}/receipt.json"
    if [[ ! -f "$receipt" ]]; then
        "$py" -u scripts/validation/compare_front_edge_hip.py "$seed" "$world" --runtime-step
    fi
done
"$py" -u scripts/validation/review_first_stand_history.py --runtime
"$py" -u scripts/validation/audit_capture_step_networks.py --runtime
"$py" -u scripts/validation/review_capture_step_contacts.py --runtime
"$py" -u scripts/validation/trace_capture_foot_motion.py --runtime
