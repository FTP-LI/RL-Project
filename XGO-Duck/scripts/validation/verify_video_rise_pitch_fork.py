"""Tie the archived synchronized clip and selected stills to the matched run."""
from pathlib import Path
import numpy as np
import csv, hashlib,json
base=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-fork'
clip=json.loads((base/'clip.json').read_bytes())
proof=json.loads((base/'receipt.json').read_bytes())
def sha(name):return hashlib.sha256((base/name).read_bytes()).hexdigest()
assert sha('fork.mp4')==clip['sha256'] and sha('states.npz')==proof['packet_hash']
assert clip['fps']==12 and clip['steps']==list(range(proof['snapshot']['clock'],551))
assert clip['roles']==['original-a','original-b','pitch']
for k,h in clip['stills'].items():assert sha('step-'+k+'.png')==h and int(k) in clip['steps']
with np.load(base/'states.npz') as z:
    idx=proof['worlds'].index(297)
    x=z['q'][:,:,idx]
    with (base/'motion.csv').open() as f:rows=list(csv.DictReader(f))
    for i,role in enumerate(clip['roles']):
        block=[v for v in rows if v['role']==role]
        assert [int(v['k']) for v in block]==clip['steps']
        np.testing.assert_array_equal(np.array([v['angle'] for v in block],dtype='f4'),x[i,:,9])
        np.testing.assert_array_equal(np.array([v['received'] for v in block[:-1]],dtype='f4'),z['received'][i,:,idx,2])
        np.testing.assert_allclose([float(v['speed']) for v in block],np.linalg.norm(z['v'][i,:,idx,3:6],axis=1),atol=2e-6,rtol=0)
print('Verified 202 synchronized steps, 3 film stills and 606 angle and speed readings')
