from pathlib import Path
import json,mujoco
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-knee-ankle-entry'
import hashlib
src=root/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
digest=hashlib.sha256(src.read_bytes()).hexdigest()
assert digest==json.loads((root/'configs/experiments/rise_neck_hold.json').read_bytes())['model_hash']
m=mujoco.MjModel.from_binary_path(str(src))
names=json.loads((out.parent/'rise-neck-hold/receipt.json').read_bytes())['names']
indices=[int(m.jnt_qposadr[m.joint('robot/'+n).id]) for n in names]
print(names,indices)
(out/'joints.json').write_text(json.dumps(dict(names=names,indices=indices,model=digest),indent=2)+'\n')
