set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
exec 9>"$HOME/XGO-Duck/training.lock"
flock 9
for role in original-a original-b; do
    for pair in '1262 133' '1263 174' '1262 109' '1263 121'; do
        read -r seed world <<< "$pair"
        folder="records/reports/getup-ground-reaction/$role/seed-${seed}-world-${world}"
        if [[ ! -f "$folder/receipt.json" ]]; then
            "$py" -u scripts/validation/record_native_stand_transfer.py "$seed" "$world" --contact-repeat "$role" --ground-reaction
        fi
    done
done
