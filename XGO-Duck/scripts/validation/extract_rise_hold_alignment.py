"""Read only matched original controls. Freeze full trajectories of three worlds for independent scoring."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-hold-alignment'
spec=json.loads((root/'configs/experiments/rise_hold_alignment.json').read_bytes())
def read(p):return json.loads(p.read_bytes())
def check(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
    return p
for rel,h in spec['source'].items():check(root/rel,h)
ids=spec['focus'];runs=[];proof=None
for name in spec['groups']:
    f=root/'records/evaluations'/name
    m=read(f/'collection.json')
    fork=read(check(f/'handoff.json',m['handoff_sha256']))
    if proof is None:proof=fork
    assert fork==proof and fork['proof']['physical']['counters']==[175,875]
    with (out.parent/name/'worlds.csv').open() as h:worlds=list(csv.DictReader(h))
    for role in spec['arms']:
        loc=f/role;b=m['branches'][role]
        assert m['early_restore'][role]==dict(physical=proof['proof'],planner=proof['memory'])
        worlds3=[next(v for v in worlds if int(v['world'])==w and v['role']==role) for w in ids]
        z={k:np.array([int(v[k]) for v in worlds3]) for k in ('entry','timely','terminal','roll','complete')}
        keys=['qpos','qvel','angular_velocity','original_feet','height','joint_envelope_ok','active','mode','roll_phase','head_contact']
        chunks={k:[] for k in keys};steps=[]
        for c in b['chunks']:
            with np.load(check(loc/c['file'],c['sha256'])) as a:
                ix=(a['control']>=176)&(a['control']<=600)
                steps.extend(a['control'][ix])
                for k in chunks:chunks[k].append(a[k][ix][:,ids])
        np.testing.assert_array_equal(steps,np.arange(176,601))
        for k,v in chunks.items():z[k]=np.concatenate(v)
        with np.load(check(loc/'pre-roll-standing.npz',b['standing_sha256'])) as a:z['command']=a['actual_target'][75:,ids]
        with np.load(check(loc/'endpoint-contact.npz',b['contact_sha256'])) as a:
            z['fresh']=a['fresh'][176:,ids]
            np.testing.assert_array_equal(a['control'][176:],steps)
        runs.append(z)
        print(name,role,z['entry'],z['complete'],flush=True)
archive={k:np.stack([v[k] for v in runs]) for k in runs[0]}
with np.load(root/'records/reports/rise-refresh-horizon/differences.npz') as z:
    for key in ['original_rate','ordered_rate']:archive[key]=z[key][:,ids]
np.savez_compressed(out/'excerpt.npz',**archive)
