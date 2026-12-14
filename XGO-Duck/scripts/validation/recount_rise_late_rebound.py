"""Recount a common handoff window from a compact public trace."""
from pathlib import Path
import sys,csv,json,io
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-late-rebound'
spec=json.loads((root/'configs/experiments/rise_late_rebound.json').read_bytes())
with np.load(out/'aligned.npz') as z:x=dict(z)
labels=['guard677','prior677','guard439']
rows=[];first=[]
rate=x['rate'];speed=np.linalg.norm(rate,axis=2)
for i,(_,role,w,k) in enumerate(spec['cases']):
    np.testing.assert_array_equal(x['k'][i],np.arange(k-10,k+66))
    np.testing.assert_array_equal(x['target'][i,:-1],x['before'][i,1:])
    assert x['contact'][i,10:,1:].all() and x['scored_feet'][i,10:].all() and not x['contact'][i,10:,0].any()
    for n,step in enumerate(x['k'][i]):
        row=dict(tag=labels[i],world=w,k=step,offset=step-k,speed=float(speed[i,n]),wx=rate[i,n,0],wy=rate[i,n,1],wz=rate[i,n,2])
        for key,j in [('hip_roll',1),('left_knee',3),('left_ankle',4),('right_knee',12)]:
            row[key+'_target']=x['target'][i,n,j]
            row[key+'_measured']=x['q'][i,n,j]
        rows.append(row)
    print(labels[i],'k401,402',speed[i,411-k:413-k].round(5))
for key in ('target','q'):
    for j,name in enumerate(spec['joints']):
        d=abs(x[key][0,10:,j]-x[key][1,10:,j])
        first.append(dict(field=key,joint=name,first_over_004=next((355+i for i,v in enumerate(d) if v>.04),''),max_diff=d.max()))
for name,data in [('motion.csv',rows),('joints.csv',first)]:
    b=io.StringIO()
    writer=csv.DictWriter(b,fieldnames=list(data[0]),lineterminator='\n');writer.writeheader();writer.writerows(data)
    if '--generate' in sys.argv:(out/name).write_bytes(b.getvalue().encode())
    else:assert (out/name).read_text()==b.getvalue()
assert np.all(speed[0,34:46]<=1)
assert np.all(speed[0,46:58]>1) and speed[0,58]<1
assert int(speed[0,34:59].argmax())+379==396
print('Verified',len(rows),'motion rows and',len(first),'joint checks')
