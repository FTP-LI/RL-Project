"""Compare policy inputs and actual controller targets separately after the same physical fork."""
from pathlib import Path
import numpy as np
import json,csv
base=Path(__file__).resolve().parents[2]
old=base/'records/evaluations/rise-nominal-reserve'
new=old.with_name('rise-nominal-resume')
out=base/'records/reports'/new.name
names=json.loads((base/'configs/experiments/rise_nominal_resume.json').read_bytes())['walking']['joint_names']
assert (old/'handoff.json').read_bytes()==(new/'handoff.json').read_bytes()
paths={'historical':old/'selected-first','original-a':new/'selected-first','original-b':new/'selected-repeat','candidate':new/'sole-reserve'}
fields=['actor_input','actual_target']
data={}
for name,folder in paths.items():
    if not (folder/'pre-roll-standing.npz').is_file():continue
    with np.load(folder/'pre-roll-standing.npz') as z:
        data[name]={key:z[key][75:350,[297,677]].astype(float) for key in fields}
rows=[]
for label,other in [('historical','original-a'),('original-a','original-b'),('original-a','candidate')]:
    if other not in data:continue
    for j,w in enumerate([297,677]):
        for key in fields:
            a=data[label][key][:,j]
            b=data[other][key][:,j]
            diff=abs(a-b)
            np.testing.assert_array_equal(a[0],b[0])
            for tol in [0.,.00001,.01,.1]:
                crossing=np.flatnonzero(diff.max(axis=1)>tol)
                if not len(crossing):continue
                i=int(crossing[0])
                k=int(diff[i].argmax())
                rows.append(dict(first=label,second=other,world=w,field=key,tolerance=tol,
                    control=i+175,channel=names[k] if key=='actual_target' else str(k),
                    first_value=a[i,k],second_value=b[i,k],abs_delta=diff[i,k]))
                if tol==0:print(label,other,w,key,i+175,rows[-1]['channel'],diff[i,k])
if len(data)==4:
    with (out/'differences.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
