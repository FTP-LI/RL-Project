"""Read paired trajectory packets. Verifiers require only NumPy and the archive."""
from pathlib import Path
import numpy as np,json,hashlib,csv,io,sys
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-replay-momentum'
src=out.parent/'rise-knee-feedback'
raw=root/'records/evaluations'/out.name
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(f,h):
    assert sha(f)==h,f
    with np.load(f) as z:return dict(z)
def emit(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for row in rows:w.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert f.read_text(encoding='utf8')==buf.getvalue(),name
cfg=read(root/'configs/experiments/rise_replay_momentum.json')
prior=read(src/'receipt.json')
tags=cfg['tags']
assert prior['traces']==cfg['inputs']
def early(t):
    m=prior['snapshots'][t]
    return m['clock'],min(prior['arms'][t+'-'+r]['entry'] for r in m['order'][1:3])
def history(t):return load(src/(t+'.npz'),cfg['inputs'][t])
def fixed(t):
    p=out/(t+'.npz')
    return load(p,read(out/'receipt.json')['traces'][t])
def onset(mask,step=4):
    ix=np.flatnonzero(mask)
    return int(ix[0])*step if len(ix) else ''
