"""Verify the public film index, plotted states and hold labels against the exported flags."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-wait-floor'
import sys
prefix='watch-' if '--watch' in sys.argv else ''
clip=json.loads((out/(prefix+'clip.json')).read_bytes())
assert clip['worlds']==[346,439,677,297]
assert clip['sha256']==hashlib.sha256((out/(prefix+'rise.mp4')).read_bytes()).hexdigest()
steps=np.array(clip['steps'])
assert len(steps)==223 and steps[0]==176 and steps[-1]==550 and np.all(np.diff(steps)>0)
np.testing.assert_array_equal(steps[(steps>=300)&(steps<=430)],np.arange(300,431))
with np.load(out/(prefix+'excerpt.npz')) as z:states=dict(z)
with np.load(out/'conditions.npz') as z:checks=dict(z)
with (out/'motion.csv').open() as f:data={(v['role'],int(v['world']),int(v['k'])):v for v in csv.DictReader(f)}
expected=['selected-repeat','support-b','floor-b'] if prefix else ['selected-first','support-a','floor-a']
np.testing.assert_array_equal(states['roles'],expected)
idx=[list(checks['arms']).index(role) for role in expected]
np.testing.assert_array_equal(states['worlds'],clip['worlds'])
np.testing.assert_array_equal(states['control'],np.arange(101,601))
for i,role in enumerate(states['roles']):
    for j,w in enumerate(states['worlds']):
        q=states['qpos'][i,steps-101,j,4:6].astype(float)
        tilt=np.degrees(np.arccos(np.clip(1-2*(q*q).sum(1),-1,1)))
        rows=[data[role,w,k] for k in steps]
        np.testing.assert_allclose(tilt,[float(v['tilt_deg']) for v in rows],rtol=0,atol=1e-6)
        np.testing.assert_array_equal(checks['flags'][idx[i],steps-101,w]==0,[int(v['stable']) for v in rows])
print('Verified clip hash and',len(steps)*3*len(clip['worlds']),'pose and scoring labels')
