"""Read the full archived batches once. Keep all eight fixed cases from both originals."""
from pathlib import Path
import numpy as np
import hashlib,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-late-window'
raw=base/'records/evaluations'
cfg=json.loads((base/'configs/experiments/rise_late_window.json').read_bytes())
ledger=json.loads((base/'project.json').read_bytes())['goal_execution']
def checked(f,digest):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==digest,f
    return f
def branch(stage,role):
    f=raw/stage/'collection.json'
    return json.loads(checked(f,ledger[stage.replace('-','_')]['collection_sha256']).read_bytes())['branches'][role]
def chunks(stage,role,lo,hi):
    rows=[]
    for chunk in branch(stage,role)['chunks']:
        if chunk['first']>hi or chunk['last']<lo:continue
        f=raw/stage/role/chunk['file']
        with np.load(checked(f,chunk['sha256'])) as z:
            k=z['control'];use=np.flatnonzero((k>=lo)&(k<=hi))
            def field(n):return z[n][use[:,None],cfg['worlds']]
            rows.append(dict(k=k[use],quat=field('qpos')[:,:,3:7],height=field('height'),
                rate=field('angular_velocity'),feet=field('original_feet'),active=field('active'),
                joint=field('joint_envelope_ok'),mode=field('mode'),phase=field('roll_phase')))
    data={key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
    np.testing.assert_array_equal(data['k'],np.arange(lo,hi+1))
    return data
pre=chunks('rise-nominal-reserve','selected-first',101,175)
traces=[]
for stage in cfg['stages']:
    for role in cfg['branches']:
        late=chunks(stage,role,176,600)
        traces.append({key:np.concatenate((pre[key],late[key])) for key in pre})
    print('Read pair',stage,flush=True)
np.savez_compressed(out/'fixed.npz',**{k:np.stack([x[k] for x in traces]) for k in pre})
