set -eu -o pipefail
cd "$(dirname "$0")/../../.."
source scripts/setup/project_environment.sh
export MUJOCO_GL=egl
export PYTHONPATH=scripts/training:scripts/validation
export OPENBLAS_NUM_THREADS=1
"$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" -u - <<'PY'
import mujoco as m, numpy as np
p=m.MjModel.from_binary_path('records/evaluations/rise-knee-batch/selected-first/pivot-journal/native-planner.mjb')
d=m.MjData(p)
with np.load('records/reports/rise-early-spin/batch.npz') as z:
 for role,j,t in [(0,297,379),(0,439,391),(1,297,379),(1,439,376)]:
    h=z['worlds'][role].tolist().index(j)
    d.qpos[:]=z['qpos'][role,t-330,h]
    m.mj_forward(p,d)
    mat=np.zeros(9);m.mju_quat2Mat(mat,d.qpos[3:7]);assert np.allclose(mat,d.xmat[p.jnt_bodyid[0]])
    print(role,j,[p.joint(i).name for i in (3,5,12,14)],(d.xaxis[[3,5,12,14]]@mat.reshape(3,3)).round(3))
PY
