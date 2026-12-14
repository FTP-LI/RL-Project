"""Public comparison of policy request, limited command and measured left hip position."""
from pathlib import Path
import csv
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-hip-request'
with (out/'request.csv').open() as f:rows=list(csv.DictReader(f))
with (out/'sensitivity.csv').open() as f:parts=list(csv.DictReader(f))
with np.load(out/'inputs.npz') as a:inputs=dict(a)
with np.load(out.parent/'rise-late-rebound/aligned.npz') as z:data=dict(z)
assert len(rows)==153 and len(parts)==175
def v(name):return np.array([float(r[name]) for r in rows]).reshape(3,51)
def near(a,b):np.testing.assert_allclose(a,b,atol=2e-6,rtol=1e-6)
def issue(y):
    p=v('previous')
    return p+np.clip(np.clip(y,*inputs['limits'][1])-p,-.04,.04)
near(v('target'),data['target'][:,10:61,1]);near(v('previous'),data['before'][:,10:61,1])
near(v('knee_rate'),data['v'][:,10:61,3]);near(v('observed_knee_rate'),inputs['observations'][:,:,23])
near(v('angle'),data['q'][:,10:61,1]);near(v('stand_only'),issue(v('request')))
for key,lim in zip(['low','high'],inputs['limits'][1]):
    value=issue(lim)
    near(v(key),issue(value+v('weight')*(v('request')-value)))
assert (v('target')>=v('low')-2e-5).all() and (v('target')<=v('high')+2e-5).all()
assert abs(v('target')[:,24:]-v('stand_only')[:,24:]).max()<=2e-5
for k in ['request','target','angle']:
    delta=np.abs(v(k)[0]-v(k)[1])
    print(k,'first > 0.04 rad',355+int(np.flatnonzero(delta>.04)[0]),'k372',round(float(delta[17]),6))
for r in parts:
    i=int(r['offset'])
    assert abs(float(r['gap'])-(v('request')[0,i]-v('request')[1,i]))<2e-6
print('Verified',len(rows),'policy steps and',len(parts),'sensitivity baselines')
