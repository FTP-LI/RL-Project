"""Verify the public film index, plotted states and hold labels against the exported flags."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-balance'
clip=json.loads((out/'clip.json').read_bytes())
assert clip['sha256']==hashlib.sha256((out/'rise.mp4').read_bytes()).hexdigest()
steps=np.array(clip['steps'])
assert len(steps)==203 and steps[0]==176 and steps[-1]==550 and np.all(np.diff(steps)>0)
np.testing.assert_array_equal(steps[(steps>=300)&(steps<=430)],np.arange(300,431))
with np.load(out/'excerpt.npz') as z:states=dict(z)
for v in states['qpos'][1:]:np.testing.assert_array_equal(v[:241],states['qpos'][0,:241])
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

meta=json.loads((out/'entry.json').read_bytes())
assert hashlib.sha256((out/'entry.mp4').read_bytes()).hexdigest()==meta['sha256']
with (out/'handoff.csv').open() as h:entries={(v['role'],int(v['world'])):v['entry'] for v in csv.DictReader(h)}
with np.load(out/'handoff-traces.npz') as h:src=dict(h)
assert list(src['roles'])==meta['roles']==list(states['roles']) and meta['worlds']==[297,439,346,677]
with (out/'gate.csv').open() as f:held={(r['role'],int(r['world']),int(r['k'])):int(r['held']) for r in csv.DictReader(f)}
for pos,(w,i,t,k,*bw,side) in enumerate(meta['frames']):
    assert held.get((src['roles'][i],w,k),0)==side
    assert pos//12-1==t and pos%3==i and meta['worlds'][pos%12//3]==w
    assert k==int(entries[src['roles'][i],w])+t
    assert 341<=k<341+src['q'].shape[1] and 341<=k<341+src['bw'].shape[1]
    n=list(src['worlds']).index(w)
    np.testing.assert_array_equal(bw,src['bw'][i,k-341,n])
    np.testing.assert_array_equal(src['q'][i,k-341,n],states['qpos'][i,k-101,list(states['worlds']).index(w)])
assert len(meta['frames'])==432
print('Verified 3045 common-step and 432 handoff-aligned states, both clip hashes')
