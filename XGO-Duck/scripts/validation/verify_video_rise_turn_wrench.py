"""Check each indexed video pose against the published motion and condition tables."""
from pathlib import Path
import csv, json, hashlib, struct
import numpy as np

out=Path(__file__).resolve().parents[2]/'records/reports/rise-turn-wrench'
meta=json.loads((out/'film.json').read_bytes())
assert meta['fps']==12 and meta['worlds']==[297,677]
assert meta['roles']==['alternate-a','alternate-b','phase-a','phase-b']
assert set(meta['hashes'])=={'poses.npz','handoff.mp4','step-380.png','step-401.png','step-550.png','focus.csv','motion.csv','wrenches.csv'}
for name,h in meta['hashes'].items():
    raw=(out/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==h
    if name.endswith('.png'):assert struct.unpack('>II',raw[16:24])==(1280,640)
with np.load(out/'poses.npz') as t:
    q=t['q']
    assert meta['roles']==t['roles'].tolist() and meta['worlds']==t['worlds'].tolist()
    np.testing.assert_array_equal(t['controls'],np.arange(347,551))
with np.load(out/'conditions.npz') as t:
    assert meta['roles'][2:]==t['arms'].tolist()
    flags=t['flags']
def rows(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
older=out.parent/'rise-knee-phase'
snap=json.loads((older/'receipt.json').read_bytes())['snapshots']
hold={int(r['entry']) for r in rows('focus.csv') if int(r['world']) in (297,677) and r['entry']}|{380,394,401,402,550}
for i,w in enumerate(meta['worlds']):
    with np.load(older/(str(w)+'.npz')) as t:
        for j,r in enumerate(meta['roles'][:2]):
            np.testing.assert_array_equal(q[j,:,i],t['q'][snap[str(w)]['order'].index(r)])
    for j,r in enumerate(meta['roles'][2:]):
        with np.load(out/(r+'.npz')) as t:
            np.testing.assert_array_equal(q[j+2,0:56,i],t['q'][35::5,i])
with (older/'scores.csv').open() as f:
    hold|={int(r['entry']) for r in csv.DictReader(f) if int(r['tag']) in (297,677) and r['arm'].startswith('alternate')}
idx=sorted(hold|set(range(347,412))|set(range(412,550,4)))
assert meta['frames']==[k for k in idx for _ in range(8 if k in hold else 1)]
motion={(r['role'],int(r['world']),int(r['k'])):r for r in rows('motion.csv')}
for j,role in enumerate(meta['roles'][2:]):
    for i,w in enumerate(meta['worlds']):
        for k in range(347,551):
            r=motion[role,w,k]
            pos=q[j+2,k-347,i].astype(float)
            angle=np.degrees(np.arccos(np.clip(1-2*(pos[4]**2+pos[5]**2),-1,1)))
            assert abs(angle-float(r['tilt_deg']))<1e-5
            assert abs(pos[2]*1000-float(r['height_mm']))<.0001
            assert (flags[j,k-101,w]==0)==bool(int(r['stable']))
print('Verified 1632 aligned poses and',len(meta['frames']),'indexed frames')
