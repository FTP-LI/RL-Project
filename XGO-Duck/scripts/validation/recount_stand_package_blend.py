"""Independent packet arithmetic and comparison using cached network outputs. NumPy only."""
from pathlib import Path
import json,sys,csv
import numpy as np
base=Path(__file__).resolve().parents[2];out=base/'records/reports/stand-package-blend'
with np.load(out/'samples.npz') as z:d=dict(z)
with np.load(out/'replay.npz') as z:a=dict(z)
bound=json.loads((base/'configs/experiments/stand_package_blend.json').read_bytes())['tolerance_rad']
with (out.parent/'rise-restore-steps/handoff.csv').open() as f:
    reference={(r['role'],int(r['world']),int(r['entry'])) for r in csv.DictReader(f)}
assert len(reference)==len(d['cmd']) and set(zip(d['role'],d['world'],d['entry']))==reference
assert d['cmd'].shape[1:]==(25,14) and d['cmd'].shape==a['cmd'].shape
assert np.all(np.isfinite(a['cmd']))
# Use local previous targets only. The recorded previous tensor is read once at the entrance.
prev=np.concatenate([d['previous'][:,:1],a['cmd'][:,:-1]],axis=1).astype(float)
low=np.maximum(prev-.04,d['limits'][:,0]);hi=np.minimum(prev+.04,d['limits'][:,1])
rise=np.clip(d['plan'].astype(float)+d['integral']-d['brake'],low,hi)
alpha=np.arange(1,26)[None,:,None]/25.
mixed=rise*(1-alpha)+(d['stand']+a['network'])*alpha
before=np.clip(mixed,low,hi)
x=d['sensed'].astype(float)
rate=(-x[:,:,5]*x[:,:,1]+x[:,:,4]*x[:,:,2])/np.maximum(1e-6,np.hypot(x[:,:,4],x[:,:,5]))
supported=(d['head']==0)&(d['feet'].min(-1)>=.1)
raw=np.where(supported,-np.sign(rate)*np.minimum(.04,.02*np.maximum(0,abs(rate)-.3)),0)
after=before.copy()
after[:,:,11]=np.clip(before[:,:,11]+raw,low[:,:,11],hi[:,:,11])
for field,y in [('rise',rise),('mixed',mixed),('feedback',after-before),('cmd',after)]:
    np.testing.assert_allclose(a[field],y,rtol=0,atol=2e-6)
net=abs(a['network']-d['output'])
diff=abs(a['cmd']-d['cmd'])
rows=[]
for i,(role,w,k) in enumerate(zip(d['role'],d['world'],d['entry'])):
    for j in range(25):
        rows.append(dict(role=role,world=w,step=k+j,offset=j,standing_fraction=alpha[0,j,0],
            raw_max=net[i,j].max(),sent_max=diff[i,j].max(),right_hip_rise=rise[i,j,11],
            right_hip_stand=d['stand'][11]+a['network'][i,j,11],right_hip_mix=mixed[i,j,11],
            right_hip_limited=before[i,j,11],right_hip_feedback=a['feedback'][i,j,11],
            right_hip_final=a['cmd'][i,j,11],right_hip_measured_target=d['cmd'][i,j,11]))
dest=out/'packets.csv'
if '--write' in sys.argv:
    with dest.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
with dest.open() as f:seen=list(csv.DictReader(f))
assert len(seen)==len(rows)
for x,y in zip(rows,seen):
    assert x['role']==y['role']
    for k,value in x.items():
        if k!='role':assert abs(float(y[k])-float(value))<1e-6
stats={}
for phase,idx in [('blend',slice(0,24)),('full',slice(24,25))]:
    stats[phase]=dict(values=net[:,idx].size,raw_max=float(net[:,idx].max()),sent_max=float(diff[:,idx].max()),
        raw_outside=int((net[:,idx]>bound).sum()),sent_outside=int((diff[:,idx]>bound).sum()),
        feedback_packets=int((abs(a['feedback'][:,idx,11])>1e-6).sum()))
dest=out/'metrics.json'
if '--write' in sys.argv:dest.write_text(json.dumps(stats,indent=2)+'\n')
assert stats==json.loads(dest.read_bytes())
print('Verified',len(reference),'handoffs',stats)
