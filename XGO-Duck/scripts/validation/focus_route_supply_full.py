"""Select the earliest repeated stage loss relative to the archived low-friction runs."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/route-supply-full'
arm='supply'
with (out/'worlds.csv').open() as f:
    world={(r['condition'],r['role'],int(r['world'])):r for r in csv.DictReader(f)}
with (out/'roll.csv').open() as f:
    roll={(r['condition'],r['role'],int(r['world'])):r for r in csv.DictReader(f)}
pairs=[(k,v) for k in ['reference',arm] for v in ['selected-first','selected-repeat']]
def loss(w):
    data=[world[k,v,w] for k,v in pairs]
    for key in ['rise','roll_entry','post_roll_stand']:
        n=sum(x[key]=='0' for x in data[2:])
        if all(x[key]=='1' for x in data[:2]) and n:
            return (2-n,['rise','roll_entry','post_roll_stand'].index(key),w)
    return (3,3,w)
rank=min(loss(w) for w in range(896))
assert rank[0]<3
w=rank[-1]
start,end=(175,600) if rank[1]<=1 else (580,815)
poses=[];info=[]
for group,role in pairs:
    source=root/'records/evaluations'/('online-standing-transfer' if group=='reference' else out.name)
    meta=json.loads((source/'collection.json').read_bytes())
    steps=[];q=[]
    for block in meta['branches'][role]['chunks']:
        if block['first']>end or block['last']<start:continue
        path=source/role/block['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==block['sha256']
        with np.load(path) as z:
            mask=(z['control']>=start)&(z['control']<=end)
            steps.extend(z['control'][mask])
            q.extend(z['qpos'][mask,w])
    np.testing.assert_array_equal(steps,np.arange(start,end+1))
    poses.append(q)
    info.append(dict(case=world[group,role,w],roll=roll[group,role,w]))
np.savez_compressed(out/'excerpt.npz',world=w,steps=steps,qpos=poses)
(out/'focus.json').write_text(json.dumps(info,indent=2)+'\n')
print('Selected',w,start,end,[x['roll']['stage'] for x in info])
