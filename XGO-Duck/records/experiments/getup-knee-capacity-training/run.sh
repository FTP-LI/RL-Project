set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
exec 9>"$HOME/XGO-Duck/training.lock"
flock 9
for entry in '1262 47' '1263 174' '1262 133' '1263 406' '1262 109' '1263 121'; do
    read -r seed world <<< "$entry"
    receipt="records/reports/getup-knee-capacity-training/seed-${seed}-world-${world}/receipt.json"
    if [[ ! -f "$receipt" ]]; then
        "$py" -u scripts/validation/compare_front_edge_hip.py "$seed" "$world" --allocation --entry-only
        "$py" -u scripts/validation/compare_front_edge_hip.py "$seed" "$world" --allocation
    fi
done
"$py" -u scripts/validation/review_front_edge_hip.py --allocation
