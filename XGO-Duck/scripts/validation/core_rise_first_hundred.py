"""Common read-only inputs for the first five transfer commands."""
from pathlib import Path
import numpy as np, json, hashlib, csv, sys, io
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-first-hundred'
src=out.parent/'rise-knee-feedback'
cfg=json.loads((root/'configs/experiments/rise_first_hundred.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(f,h):
    assert sha(f)==h,f
    return f
def arrays(p,h):
    with np.load(checked(p,h)) as z:return dict(z)
meta=json.loads(checked(src/'receipt.json',cfg['source']).read_bytes())
with checked(out.parent/'rise-unload-duration/entries.csv',cfg['entries']).open() as f:rows=list(csv.DictReader(f))
home,stand,limits=[np.array(cfg[k],np.float32) for k in ('home','stand','limits')]
def emit(name,seq):
    b=io.StringIO();w=csv.DictWriter(b,list(seq[0]),lineterminator='\n');w.writeheader()
    for r in seq:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    path=out/(name+'.csv')
    if '--write' in sys.argv:path.write_bytes(b.getvalue().encode())
    assert path.read_text(encoding='utf8')==b.getvalue(),name
def data():
    for row in rows:
        t=row['tag'];a=row['arm'];j=meta['order'].index(a);k=int(row['entry'])
        assert meta['arms'][t+'-'+a]['entry']==k
        n=k-meta['snapshots'][t]['clock']
        z={key:value[j] for key,value in arrays(src/(t+'.npz'),meta['traces'][t]).items()}
        assert (z['offset'][:n]==-1).all() and (z['policy'][:n]==0).all()
        np.testing.assert_array_equal(z['offset'][n:n+5],np.arange(5))
        yield t,a,j,k,n,z,int(row['stable'])
def sensed(z,i):
    x=z['obs'][i].copy()
    x[6:20]+=home-stand;x[34:]=0.
    return x
