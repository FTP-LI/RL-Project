"""Verify frame selection and source poses, including the order of the four replays."""
import hashlib,json,csv,numpy as np
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-shift-feedback'
clip=json.loads((out/'clip.json').read_bytes())
assert hashlib.sha256((out/'standing.mp4').read_bytes()).hexdigest()==clip['sha256']
assert clip['fps']==12 and clip['steps']==[*range(343,421),*range(421,550,3),550]
assert clip['trials']==[0,3,1,2] and clip['worlds']==[297,439,677,223]
with np.load(out/'measurements.npz') as f:
    ids=[f['worlds'][0].tolist().index(w) for w in clip['worlds']]
    ix=np.ix_(clip['trials'],np.array(clip['steps'])-343,ids)
    q=f['q'][ix];v=f['v'][ix];feet=f['feet'][ix]
    assert np.isfinite(q).all() and np.isfinite(v).all() and feet.shape==q.shape[:-1]+(2,)
    assert abs((q[...,3:7]**2).sum(-1)-1).max()<1.e-4
for k in [350,375,401,550]:
    assert k in clip['steps'] and (out/f'step-{k}.png').read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
print('Verified clip hash,',len(clip['steps']),'timestamps, four stills and',int(np.prod(q.shape[:-1])),'recorded poses')
