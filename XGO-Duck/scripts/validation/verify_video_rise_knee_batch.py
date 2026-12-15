"""Check each indexed video pose against the published motion and condition tables."""
from pathlib import Path
import csv, json, hashlib, struct
import numpy as np

out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-batch'
meta=json.loads((out/'film.json').read_bytes())
assert meta['fps']==12 and meta['worlds']==[297,677,439,465]
assert meta['roles']==['selected-first','selected-repeat','phase-a','phase-b']
assert set(meta['hashes'])=={'poses.npz','batch.mp4','step-350.png','step-401.png','step-550.png','focus.csv','motion.csv'}
for name,h in meta['hashes'].items():
    raw=(out/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==h
    if name.endswith('.png'):assert struct.unpack('>II',raw[16:24])==(1280,960)
with np.load(out/'poses.npz') as t:
    q=t['q']
    assert meta['roles']==t['roles'].tolist() and meta['worlds']==t['worlds'].tolist()
    np.testing.assert_array_equal(t['controls'],np.arange(176,551))
with np.load(out/'conditions.npz') as t:
    assert meta['roles']==t['arms'].tolist()
    flags=t['flags']
def rows(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
hold={int(r['entry']) for r in rows('focus.csv') if int(r['world']) in meta['worlds'] and r['entry']}|{401,550}
idx=sorted(hold|set(range(176,326,8))|set(range(326,366))|set(range(366,390,3))|set(range(390,421))|set(range(421,550,4)))
assert meta['frames']==[k for k in idx for _ in range(8 if k in hold else 1)]
motion={(r['role'],int(r['world']),int(r['k'])):r for r in rows('motion.csv')}
for j,role in enumerate(meta['roles']):
    for i,w in enumerate(meta['worlds']):
        for k in range(176,551):
            r=motion[role,w,k]
            pos=q[j,k-176,i].astype(float)
            angle=np.degrees(np.arccos(np.clip(1-2*(pos[4]**2+pos[5]**2),-1,1)))
            assert abs(angle-float(r['tilt_deg']))<1e-5
            assert abs(pos[2]*1000-float(r['height_mm']))<.0001
            assert (flags[j,k-101,w]==0)==bool(int(r['stable']))
print('Verified 6000 poses and',len(meta['frames']),'indexed frames with four matched roles')
