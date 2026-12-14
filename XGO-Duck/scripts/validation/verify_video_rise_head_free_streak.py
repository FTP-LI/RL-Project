"""Verify the public film index, plotted states and hold labels against the exported flags."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-head-free-streak'
clip=json.loads((out/'clip.json').read_bytes())
assert clip['sha256']==hashlib.sha256((out/'rise.mp4').read_bytes()).hexdigest()
steps=np.array(clip['steps'])
assert len(steps)==203 and steps[0]==176 and steps[-1]==550 and np.all(np.diff(steps)>0)
np.testing.assert_array_equal(steps[(steps>=300)&(steps<=430)],np.arange(300,431))
with np.load(out/'excerpt.npz') as z:states=dict(z)
for v in states['qpos'][1:]:np.testing.assert_array_equal(v[:242],states['qpos'][0,:242])
with np.load(out/'conditions.npz') as z:checks=dict(z)
with (out/'motion.csv').open() as f:data={(v['role'],int(v['world']),int(v['k'])):v for v in csv.DictReader(f)}
np.testing.assert_array_equal(states['roles'],checks['arms'])
np.testing.assert_array_equal(states['worlds'],clip['worlds'])
np.testing.assert_array_equal(states['control'],np.arange(101,601))
for i,role in enumerate(states['roles']):
    for j,w in enumerate(states['worlds']):
        q=states['qpos'][i,steps-101,j,4:6].astype(float)
        tilt=np.degrees(np.arccos(np.clip(1-2*(q*q).sum(1),-1,1)))
        rows=[data[role,w,k] for k in steps]
        np.testing.assert_allclose(tilt,[float(v['tilt_deg']) for v in rows],rtol=0,atol=1e-6)
        np.testing.assert_array_equal(checks['flags'][i,steps-101,w]==0,[int(v['stable']) for v in rows])
print('Verified clip hash and',len(steps)*len(states["roles"])*len(states["worlds"]),'pose and scoring labels')


with (out/'gate.csv').open() as h:rows=list(csv.DictReader(h))
assert all(float(v['delta'])<=2e-5 for v in rows if v['role']!='head-free')

meta=json.loads((out/'contact.json').read_bytes())
assert hashlib.sha256((out/'contact.mp4').read_bytes()).hexdigest()==meta['sha256']
with (out/'timing.csv').open() as f:entries={(x['role'],int(x['world'])):int(x['first']) for x in csv.DictReader(f) if x['first']}
with np.load(out/'intervals.npz') as z:sol=dict(z)
with np.load(out/'handoff-traces.npz') as z:a=dict(z)
sample={(x['role'],int(x['world']),int(x['k'])):int(x['contact']) for x in rows}
times=list(range(0,61,4))+list(range(80,461,20))
assert len(meta['frames'])==324 and meta['worlds']==[297,439,677] and meta['roles']==a['roles'].tolist()
for step,(w,i,ms,k,h,l,r,speed,flag,digest) in enumerate(meta['frames']):
    assert step%3==i and times[step//9]==ms and meta['worlds'][step%9//3]==w
    role=meta['roles'][i];j=a['worlds'].tolist().index(w)
    assert k==entries[role,w]
    n=(k-342)*5+ms//4-1
    assert 0<=n<440
    q=np.r_[sol['q'][i,n,j],sol['joints'][i,n,step%9//3]]
    assert hashlib.sha256(q.tobytes()).hexdigest()==digest
    if ms%20==0:
        assert flag==sample[role,w,k+ms//20]
        np.testing.assert_array_equal(q,a['q'][i,k-342+ms//20,j])
    else:assert flag==-1
    np.testing.assert_array_equal([h,l,r],sol['bw'][i,n,j])
    assert abs(speed-np.linalg.norm(sol['v'][i,n,j]))<1e-6
print('Verified contact movie and 324 pose hashes, loads, speeds and sensor flags')
