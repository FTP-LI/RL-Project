"""Read the public per-case arrays and verify every summary line."""
from pathlib import Path
import numpy as np,csv
out=Path(__file__).resolve().parents[2]/'records/reports/rise-refresh-horizon'
with (out/'summary.csv').open() as f:rows=list(csv.DictReader(f))
with (out/'fixed.csv').open() as f:fixed=list(csv.DictReader(f))
with np.load(out/'differences.npz') as archive:d=dict(archive)
assert len(rows)==500 and len(fixed)==4000
for row in rows:
    v=d[row['mode']+'_'+row['field']][int(row['k'])-176]
    assert v.shape==(896,) and (v>2e-5).sum()==int(row['above'])
    np.testing.assert_allclose([np.median(v),np.quantile(v,.95),v.max()],[float(row[k]) for k in ('median','p95','maximum')],atol=1e-12,rtol=0)
for row in fixed:
    assert float(row['delta'])==d[row['mode']+'_'+row['field']][int(row['k'])-176,int(row['world'])]
for name in ['angle','rate']:
    a,b=[d[arm+'_'+name] for arm in ('original','ordered')]
    count=lambda z:(z>2e-5).sum(axis=1)
    print(name,'controls with fewer over threshold',int((count(b)<count(a)).sum()),'of 125')
    for t in (176,200,250,300):
        print(t,'above',count(a)[t-176],count(b)[t-176])
print('Verified',len(rows),'summaries and',len(fixed),'fixed rows')
