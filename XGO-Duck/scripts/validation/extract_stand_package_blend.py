"""Collect every complete handoff from the two solver repeats. Do not select by outcome."""
from pathlib import Path
import numpy as np,json
from review_standing_transfer_repeatability import ROOT,read,verified,motor
dest=ROOT/'records/reports/stand-package-blend'
spec=read(ROOT/'configs/experiments/stand_package_blend.json')
n=read(ROOT/'project.json')['goal_execution']['rise_restore_steps']
f=verified(ROOT/n['collection'],n['collection_sha256'])
cfg=read(verified(ROOT/n['protocol'],n['protocol_sha256']))
data=[];absent=[];support={}
for role,m in read(f)['branches'].items():
    d=f.parent/role
    sent,obs=motor(d,m)
    journal=d/'pivot-journal'
    mix=read(verified(journal/'mix.json',m['mix.json']))
    events=read(verified(journal/'dwell-events.json',m['dwell-events.json']))
    assert mix['gate']['blend_controls']==25 and mix['names'][11]=='right_hip_pitch'
    assert mix['gate']['tilt_deg']==19
    for k in ('home','stand','limits'):
        x=np.array(mix[k],np.float32)
        np.testing.assert_array_equal(x,support.setdefault(k,x))
    for label,rows in mix['packets'].items():
        entry=next((r['control'] for r in events[label] if r['entry']),None)
        if entry is None:
            absent.append([role,int(label)]);continue
        seq=[r for r in rows if entry<=r['k']<entry+25]
        assert [r['k'] for r in seq]==list(range(entry,entry+25))
        assert all(r['entry']==entry for r in seq)
        assert all(r['clock']>=400 for r in seq)
        a={k:np.array([r[k] for r in seq],np.float32) for k in ('sensed','plan','integral','brake','output','previous','sent','feet','head','angles')}
        i=entry-100;w=int(label)
        assert not np.any(seq[0]['history'])
        np.testing.assert_allclose(a['previous'],sent[i-1:i+24,w],atol=2e-5,rtol=0)
        np.testing.assert_allclose(a['sent'],sent[i:i+25,w],atol=2e-5,rtol=0)
        np.testing.assert_array_equal(a['sensed'],obs[i:i+25,w])
        a.update(entry=entry,role=role,world=w,cmd=sent[i:i+25,w].copy())
        data.append(a)
assert len(data)+len(absent)==20
np.savez_compressed(dest/'samples.npz',**support,**{k:np.stack([v[k] for v in data]) for k in data[0]})
print('Captured',len(data),'handoffs; no handoff:',absent)
