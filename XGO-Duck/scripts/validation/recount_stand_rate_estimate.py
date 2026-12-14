"""Use only the pre-decision part of each archived path. No board I/O, no extrapolation."""
from pathlib import Path
import csv,sys,hashlib,json
import numpy as np
base=Path(__file__).resolve().parents[2];out=base/'records/reports/stand-rate-estimate'
cfg=json.loads((base/'configs/experiments/stand_rate_estimate.json').read_bytes())
for src,h in cfg['sources'].items():
    b=(base/src).read_bytes()
    assert hashlib.sha256(b if src.endswith('.npz') else b.replace(b'\r\n',b'\n')).hexdigest()==h
with np.load(out.parent/cfg['program']/'observations.npz') as z:d=dict(z)
with (out.parent/'rise-second-wait/gates.csv').open() as f:
    wait={(r['role'],int(r['world']),int(r['step'])):r for r in csv.DictReader(f) if int(r['prior_clock'])<375 and int(r['offset'])<=0}
assert len(wait)==164 and cfg['dt']==.02 and cfg['windows']==[1,2,4,8]
frames=[];paths=[];stats=[]
for method in ['q','sensed','velocity']:
    for width in ([0] if method=='velocity' else cfg['windows']):
        batch=[];cases=[]
        for i,w in enumerate(d['world']):
            role=d['role'][i]
            actual=[];predicted=[]
            for j in range(131):
                k=300+j
                row=wait.get((role,w,k))
                if row is None:continue
                assert j>=width and int(row['flat'])
                v=d['v'][i,j,6:].astype(float)
                feet=d['feet'][i,j].min()
                loaded=feet>=cfg['hold_load']
                ref=abs(v).max()
                assert abs(ref-float(row['speed']))<1e-6
                if width:
                    pos=d['q'][i,:,7:] if method=='q' else d['sensed'][i,:,6:20]
                    est=(pos[j].astype(float)-pos[j-width])/(cfg['dt']*width)
                else:est=d['sensed'][i,j,20:34].astype(float)
                assert est.shape==(14,)
                speed=abs(est).max()
                yes=bool(loaded and ref<=cfg['hold_speed'])
                predicted_yes=bool(loaded and speed<=cfg['hold_speed'])
                assert yes==bool(int(row['ready']))
                if yes:actual.append(k)
                if predicted_yes:predicted.append(k)
                batch.append(dict(source=method,window_ms=20*width,role=role,world=w,k=k,loaded=int(loaded),
                    reference=round(ref,7),estimated=round(speed,7),error=round(abs(speed-ref),7),
                    actual=int(yes),predicted=int(predicted_yes)))
            assert len(actual)<=1
            x=actual[0] if actual else ''
            y=predicted[0] if predicted else ''
            outcome=('silent' if not y else 'extra') if not x else ('unresolved' if not y else 'exact' if y==x else 'early')
            cases.append(dict(source=method,window_ms=20*width,role=role,world=w,original=x,first=y,outcome=outcome))
        assert len(batch)==164 and len(cases)==20
        errors=[z['error'] for z in batch]
        results={k:sum(row['outcome']==k for row in cases) for k in ['exact','early','unresolved','extra','silent']}
        assert results['exact']+results['early']+results['unresolved']==16
        stats.append(dict(source=method,window_ms=20*width,midpoint_age_ms=10*width,frames=len(batch),
            mae=round(float(np.mean(errors)),6),p95=round(float(np.percentile(errors,95)),6),**results))
        frames.extend(batch);paths.extend(cases)
for name,items in [('frames.csv',frames),('paths.csv',paths),('summary.csv',stats)]:
    path=out/name
    keys=list(dict.fromkeys(k for row in items for k in row))
    if '--write' in sys.argv:
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');writer.writeheader();writer.writerows(items)
    with path.open() as f:seen=list(csv.DictReader(f))
    assert len(seen)==len(items)
    for src,row in zip(items,seen):
        for k,x in src.items():
            if isinstance(x,str):assert row[k]==x
            else:assert abs(float(x)-float(row[k]))<1e-6
print('Verified',len(frames),'pre-decision samples and',len(paths),'path comparisons')
