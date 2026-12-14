"""Check a movie's index against two independent pose excerpts and refreshed loads."""
from pathlib import Path
import csv,hashlib,json,numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-after-hold'
src=out.parent/'rise-knee-balance'
meta=json.loads((out/'after.json').read_bytes())
assert hashlib.sha256((out/'after.mp4').read_bytes()).hexdigest()==meta['sha256']
with (out/'events.csv').open() as f:anchors={(r['role'],int(r['world'])):int(r['k']) for r in csv.DictReader(f)}
with (src/'gate.csv').open() as f:held={(r['role'],int(r['world']),int(r['k'])):int(r['held']) for r in csv.DictReader(f)}
with np.load(src/'handoff-traces.npz') as z:a=dict(z)
with np.load(src/'excerpt.npz') as z:b=dict(z)
assert a['roles'].tolist()==b['roles'].tolist()==meta['roles']
assert meta['worlds']==[346,439,677] and len(meta['frames'])==459
for step,(w,i,t,k,head,left,right,speed,side) in enumerate(meta['frames']):
    role=meta['roles'][i]
    assert k==anchors[role,w]+t and 341<=k<=430
    assert t==step//9 and step%3==i and meta['worlds'][step%9//3]==w
    j=a['worlds'].tolist().index(w)
    np.testing.assert_array_equal([head,left,right],a['bw'][i,k-341,j])
    assert abs(speed-np.linalg.norm(a['v'][i,k-341,j,3:6]))<1e-6
    assert held.get((role,w,k),0)==side
    np.testing.assert_array_equal(a['q'][i,k-341,j],b['qpos'][i,k-101,b['worlds'].tolist().index(w)])
print('Verified film hash and',len(meta['frames']),'aligned poses, speeds and loads')
