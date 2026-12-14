"""Check the archived package outputs, the 14 commanded joints and the pure-standing window."""
from pathlib import Path
import numpy as np,csv,sys
out=Path(__file__).resolve().parents[2]/'records/reports/stand-package-feedback'
with np.load(out/'samples.npz') as z:d=dict(z)
with np.load(out/'outputs.npz') as z:outputs=dict(z)
assert d['raw'].shape==(24,51,14) and d['x'].shape==(24,51,61)
assert np.all(d['x'][:,:,34:]==0)
assert np.max(abs(d['cmd'][:,:-1]-d['prev'][:,1:]))<2e-5
def command(y):
    p=d['prev']
    requested=np.clip(y+d['home'],*d['limits'].T)
    sent=p+np.clip(requested-p,-.04,.04)
    sent[:,:,11]+=d['hip']
    return sent
np.testing.assert_allclose(command(d['raw'])[:,24:],d['cmd'][:,24:],atol=2e-5,rtol=0)
rows=[];details=[]
for name,y in outputs.items():
    assert y.shape==d['raw'].shape and np.isfinite(y).all()
    raw=abs(y-d['raw']).astype(float)
    target=command(y)
    err=abs(target-d['cmd']).astype(float)[:,24:]
    a,t,j=np.unravel_index(err.argmax(),err.shape)
    rows.append(dict(mode=name,raw_mae=raw.mean(),raw_max=raw.max(),command_mae=err.mean(),command_max=err.max(),
        above_2e_5=int((err>2e-5).sum()),count=err.size,role=d['role'][a],world=d['world'][a],
        peak_k=d['entry'][a]+t+24,joint=d['names'][j]))
    print(name,raw.max(),err.mean(),err.max(),(err>2e-5).sum())
    for i in range(24):
        for t in range(24,51):
            j=int(err[i,t-24].argmax())
            details.append(dict(mode=name,role=d['role'][i],world=d['world'][i],step=d['entry'][i]+t,
                 joint=d['names'][j],reference=d['cmd'][i,t,j],predicted=target[i,t,j],
                 largest=err[i,t-24,j],mean=err[i,t-24].mean()))
for file,values in [('summary.csv',rows),('per-step.csv',details)]:
    path=out/file
    if '--write' in sys.argv:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator='\n');w.writeheader();w.writerows(values)
    with path.open() as f:refs=list(csv.DictReader(f))
    assert len(refs)==len(values)
    for ref,r in zip(refs,values):
        for k,v in r.items():
            if isinstance(v,str):assert ref[k]==v
            else:assert abs(float(ref[k])-v)<2e-7
print('Verified',len(details),'command frames and',len(details)*14,'target values')
# Independently recompute the recurrent wrapper from its recorded network outputs.
import hashlib
source=(out.parent/'rise-entry-wait/loads.csv')
import json
assert hashlib.sha256(source.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==json.loads((out.parents[2]/'configs/experiments/stand_package_feedback.json').read_bytes())['loads_lf_sha256']
with source.open() as stream:lookup={(r['role'],int(r['world']),int(r['k'])):r for r in csv.DictReader(stream)}
with np.load(out/'controller.npz') as z:a=dict(z)
assert a['cmd'].shape==(24,27,14)
errors=abs(a['cmd']-d['cmd'][:,24:])
np.testing.assert_array_equal(a['resets'],d['knees'])
for i in range(24):
    angle=d['prev'][i,24].astype(float)
    gap=[]
    for t in range(24,51):
        if len(gap)>=3:expected=any(a0+.04<a1 and a1+.04<a2 for a0,a1,a2 in zip(*gap[-3:]))
        else:expected=False
        assert a['resets'][i,t]==expected
        raw=d['home']+a['actions'][i,t]
        lower=np.maximum(d['limits'][:,0],angle-.04)
        upper=np.minimum(d['limits'][:,1],angle+.04)
        predicted=np.clip(raw,lower,upper)
        r=lookup[d['role'][i],d['world'][i],t+d['entry'][i]]
        if not int(r['head_contact']) and min(float(r['left_bw']),float(r['right_bw']))>=.1:
            _,y,z,_,gy,gz=d['x'][i,t,:6].astype(float)
            rate=(gy*z-gz*y)/np.hypot(gy,gz)
            delta=np.clip(rate-np.clip(rate,-.3,.3),-2,2)*.02
            predicted[11]=np.clip(predicted[11]-delta,lower[11],upper[11])
        angle=a['cmd'][i,t-24].astype(float)
        np.testing.assert_allclose(angle,predicted,atol=2e-6,rtol=0)
        gap.append(abs(raw-angle)[[3,12]])
print('Verified recurrent controller',int(a['resets'].sum()),'resets and',errors.size,'targets, max',float(errors.max()),'MAE',float(errors.mean()))
assert errors.max()<=2e-5
