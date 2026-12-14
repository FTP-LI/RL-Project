"""Save observed states and path timing. Keep original compensation separate for checking."""
import numpy as np
from review_standing_transfer_repeatability import ROOT,verified,read,window
out=ROOT/'records/reports/stand-package-rise'
cfg=read(ROOT/'configs/experiments/stand_package_rise.json')
f=verified(ROOT/'records/evaluations'/cfg['source']/'collection.json',cfg['source_sha256'])
c=read(f);addr=np.array(c['qpos_joint_addresses']);np.testing.assert_array_equal(addr,np.arange(7,21))
records=[]
for role,b in c['branches'].items():
    d=f.parent/role;p=d/'pivot-journal'
    verified(p/'native-planner.mjb',cfg['model_sha256'])
    packets=read(verified(p/'mix.json',b['mix.json']))
    logs=read(verified(p/'dwell-events.json',b['dwell-events.json']))
    choices=read(verified(p/'measured-selection.json',b['measured-selection.json']))
    a=window(d,b,300,430)
    for label,rows in packets['packets'].items():
        w=int(label)
        assert [r['k'] for r in rows]==list(range(300,431))
        item=next(x for x in choices if x['world']==w)
        with np.load(verified(p/f'measured-path-{w}.npz',item['path_sha256'])) as z:path=z['planned_qpos'][:,addr].astype(np.float32)
        entry=next((r['control'] for r in logs[label] if r['entry']),-1)
        clock=np.array([r['clock'] for r in rows])
        plan=path[np.minimum(clock-175,len(path)-1)]
        np.testing.assert_array_equal(plan,[r['plan'] for r in rows])
        q=a['qpos'][:,w].copy();v=a['qvel'][:,w].copy()
        np.testing.assert_array_equal(q[:,addr],[r['angles'] for r in rows])
        rec={k:np.array([r[k] for r in rows],np.float32) for k in ('feet','head','integral','brake','sensed')}
        rec.update(q=q,v=v,clock=clock,plan=plan,path=np.pad(path,((0,317-len(path)),(0,0)),mode="edge"),world=w,role=role,entry=entry)
        records.append(rec)
assert len(records)==20
np.savez_compressed(out/'observations.npz',**{k:np.stack([x[k] for x in records]) for k in records[0]})
print('Extracted',len(records),'records')
