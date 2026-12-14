"""Check the difference between original score contacts and refreshed contact points."""
from pathlib import Path
import csv,sys,hashlib,json,numpy as np
base=Path(__file__).resolve().parents[2];dest=base/'records/reports/rise-return-axes'
cfg=json.loads((base/'configs/experiments/rise_return_axes.json').read_bytes())
path=dest/'contacts.npz'
if '--extract' in sys.argv:
    raw=base/'records/evaluations'
    data=[]
    for stage in cfg['stages'][-2:]:
        f=raw/stage/'collection.json'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['digests'][stage]
        for role in cfg['branches']:
            src=f.parent/role/'endpoint-contact.npz'
            assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads(f.read_bytes())['branches'][role]['contact_sha256']
            with np.load(src) as z:
                np.testing.assert_array_equal(z['control'],np.arange(601))
                data.append({k:z[k][330:431,cfg['worlds'],2:4] for k in ['cached','fresh','constraint_points']})
    np.savez_compressed(path,**{k:np.stack([x[k] for x in data]) for k in data[0]})
with np.load(path) as z:cache=z['cached'];fresh=z['fresh'];points=z['constraint_points']
with np.load(dest/'paths.npz') as z:
    np.testing.assert_array_equal(z['original_feet'][-4:],cache)
    loads=z['loads'][-4:,:,:,1:]
np.testing.assert_array_equal(fresh,points>0)
rows=[]
for ix in range(4):
    for j,w in enumerate(cfg['worlds']):
        for k in range(330,431):
            i=k-330
            if np.array_equal(fresh[ix,i,j],cache[ix,i,j]) and np.array_equal(fresh[ix,i,j],loads[ix,i,j]>0):continue
            rows.append(dict(stage=cfg['stages'][-2+ix//2],role=cfg['branches'][ix%2],world=w,k=k,
                       score_left=int(cache[ix,i,j,0]),score_right=int(cache[ix,i,j,1]),
                       points_left=int(points[ix,i,j,0]),points_right=int(points[ix,i,j,1]),
                       left_bw=float(loads[ix,i,j,0]),right_bw=float(loads[ix,i,j,1])))
f=dest/'different-contacts.csv'
if '--extract' in sys.argv:
    with f.open('w',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
with f.open() as h:assert list(csv.DictReader(h))==[{k:str(v) for k,v in row.items()} for row in rows]
print('Contact disagreements',len(rows),'of',int(np.prod(fresh.shape[:3])))
for k in [414,415,416,417,418]:
    print(k,cache[-1,k-330,-1],points[-1,k-330,-1],loads[-1,k-330,-1])
