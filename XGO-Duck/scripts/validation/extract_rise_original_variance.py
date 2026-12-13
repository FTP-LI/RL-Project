"""Compare the original controls within each pre-existing pair without changing pair membership."""
from pathlib import Path
import numpy as np,json,csv,hashlib
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-original-variance'
config=json.loads((root/'configs/experiments/rise_original_variance.json').read_bytes())
nodes=json.loads((root/'project.json').read_bytes())['goal_execution']
def verify(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    return p
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
for path,h in config['source'].items():verify(root/path,h)
ids=config['fixed']
steps=np.arange(176,551)
comparisons=[];samples=[]
for name in config['groups']:
    src=out.parent/name
    node=nodes[name.replace('-','_')]
    f=verify(root/node['collection'],node['collection_sha256'])
    meta=json.loads(f.read_bytes())
    folder=f.parent
    with (src/'worlds.csv').open() as stream:world=list(csv.DictReader(stream))
    runs=[]
    for role in config['arms']:
        rows=[r for r in world if r['role']==role]
        assert sorted(int(r['world']) for r in rows)==list(range(896))
        b=meta['branches'][role]
        loc=folder/role
        with np.load(verify(loc/'pre-roll-standing.npz',b['standing_sha256'])) as z:
            target=z['actual_target'][76:451,ids]
        with np.load(verify(loc/'endpoint-contact.npz',b['contact_sha256'])) as z:
            np.testing.assert_array_equal(z['control'][176:551],steps)
            points=z['constraint_points'][176:551,ids,2:4]
            feet=z['fresh'][176:551,ids,2:4]
        pos=[];vel=[];seq=[]
        for c in b['chunks']:
            if c['last']<176 or c['first']>550:continue
            with np.load(verify(loc/c['file'],c['sha256'])) as z:
                take=(z['control']>=176)&(z['control']<=550)
                seq.extend(z['control'][take])
                pos.extend(z['qpos'][take][:,ids,7:])
                vel.extend(z['angular_velocity'][take][:,ids])
        np.testing.assert_array_equal(steps,seq)
        runs.append(dict(angle=np.array(pos),omega=np.array(vel),target=target,points=points,feet=feet))
    for j,w in enumerate(ids):
        for key in runs[0]:
            p,q=[r[key][:,j].astype(float) for r in runs]
            delta=abs(p-q).max(1)
            assert np.isfinite(delta).all()
            def first(limit):
                return next((int(s) for s,d in zip(steps,delta) if d>limit),'')
            comparisons.append(dict(group=name,world=w,signal=key,first=first(0),over=first(config['tolerance']),peak=delta.max()))
            selected=[first(0),first(config['tolerance'])]
            for k,d in zip(steps,delta):
                if d>0 and (k<=178 or k in selected):
                    samples.append(dict(group=name,world=w,signal=key,k=k,delta=d))
save('first.csv',comparisons);save('samples.csv',samples)
print(len(comparisons),'events and',len(samples),'samples')
