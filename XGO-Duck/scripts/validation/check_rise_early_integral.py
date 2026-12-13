"""Recheck the archived fork and planning inputs independently of rollout success."""
from pathlib import Path
import json,csv
import numpy as np
from hashlib import sha256

base=Path(__file__).resolve().parents[2]
old=base/'records/evaluations/rise-nominal-reserve'
new=old.with_name('rise-early-integral')
out=base/'records/reports'/new.name
saved=json.loads((old/'handoff.json').read_bytes())
assert saved==json.loads((new/'handoff.json').read_bytes())
rows=[]
with np.load(old/'selected-first/pivot-journal/measured-entry.npz') as ref:
    for label,folder in [('stopped',old/'selected-repeat')]+[(k,new/k) for k in ('selected-first','selected-repeat','early-integral')]:
        source=folder/'pivot-journal/measured-entry.npz'
        if not source.exists():continue
        with np.load(source) as z:
            for k in ('qpos','worlds','mode','previous'):
                np.testing.assert_array_equal(ref[k],z[k])
            load=z['loads']
            base_load=ref['loads']
            np.testing.assert_array_max_ulp(load,base_load,maxulp=8)
            np.testing.assert_array_equal(load>=.01,base_load>=.01)
            np.testing.assert_array_equal(load[:,1:].argmin(1),base_load[:,1:].argmin(1))
            assert load.dtype==base_load.dtype==np.float32 and np.min(load)>0.
            diff=abs(load.view(np.int32)-base_load.view(np.int32))
            for i,w in enumerate(z['worlds']):
                rows.append(dict(group=label,world=w,max_difference=float(abs(load[i]-base_load[i]).max()),
                  max_ulp=int(diff[i].max()),load_threshold_margin=float(load[i].min()-.01),
                  foot_difference=float(abs(load[i,1]-load[i,2])),lighter_foot=['left','right'][load[i,1:].argmin()]))
            print(label,'same poses, IDs, modes, previous targets and decisions',len(load),int(diff.max()),float(abs(load-base_load).max()))
if len(rows)==52:
    with (out/'input-check.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
