"""Read causal gravity windows only for the known first eligible controls."""
from pathlib import Path
from review_standing_transfer_repeatability import ROOT,read,verified,motor,window
import csv,numpy as np
out=ROOT/'records/reports/rise-observed-tilt'
spec=read(ROOT/'configs/experiments/rise_observed_tilt.json')
project=read(ROOT/'project.json')
for stage in spec['stages']:
    node=project['goal_execution'][stage.replace('-','_')]
    if 'collection' not in node:continue
    src=verified(ROOT/node['collection'],node['collection_sha256'])
    m=read(src)
    assert m['actual_slide_friction']==1.
    with (out.parent/stage/'handoff.csv').open() as f:events=list(csv.DictReader(f))
    data=[];quat=[];role=[];world=[];step=[]
    for arm,b in m['branches'].items():
        folder=src.parent/arm
        _,x=motor(folder,b)
        a=window(folder,b,301,400)
        for e in events:
            if e['role']!=arm:continue
            k=int(e['eligible']);w=int(e['world'])
            values=x[k-104:k-99,w,3:6].astype(float)
            assert values.shape==(5,3) and np.min(np.linalg.norm(values,axis=-1))>.5
            q=a['qpos'][k-301,w,3:7].astype(float)
            np.testing.assert_allclose(float(e['angle']),np.degrees(np.arccos(np.clip(1-2*(q[1:3]**2).sum(),-1,1))),atol=1e-5)
            np.testing.assert_allclose(float(e['observed_deg']),np.degrees(np.arccos(np.clip(-values[-1,2]/np.linalg.norm(values[-1]),-1,1))),atol=1e-5)
            data.append(values);quat.append(q);role.append(arm);world.append(w);step.append(k)
    assert len(events)==len(data)
    np.savez_compressed(out/(stage+'.npz'),gravity=data,quaternion=quat,arm=role,world=world,k=step)
    print(stage,len(data))
