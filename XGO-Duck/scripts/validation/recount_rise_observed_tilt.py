"""Verify the timing and both tilt comparisons without the training environment."""
import csv,json,sys,io
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-observed-tilt'
spec=json.loads((root/'configs/experiments/rise_observed_tilt.json').read_bytes())
def angle(g):return np.degrees(np.arccos(np.clip(-g[:,2]/np.linalg.norm(g,axis=1),-1,1)))
rows=[];metrics=[]
for stage in spec['stages']:
    with np.load(out/(stage+'.npz')) as z:a=dict(z)
    with (out.parent/stage/'handoff.csv').open() as f:events={(r['role'],int(r['world'])):r for r in csv.DictReader(f)}
    assert len(events)==len(a['k']) and a['gravity'].shape[1:]==(5,3)
    actual=np.degrees(np.arccos(np.clip(1-2*np.square(a['quaternion'][:,1:3]).sum(1),-1,1)))
    instant=angle(a['gravity'][:,-1])
    smooth=angle(a['gravity'].mean(1))
    for i,(arm,w,k) in enumerate(zip(a['arm'],a['world'],a['k'])):
        e=events[arm,w]
        assert int(e['eligible'])==k and abs(float(e['angle'])-actual[i])<1e-5 and abs(float(e['observed_deg'])-instant[i])<1e-5
        rows.append(dict(stage=stage,role=arm,world=int(w),k=int(k),true_deg=round(actual[i],6),instant_deg=round(instant[i],6),mean_deg=round(smooth[i],6)))
    for method,value in [('instant',instant),('mean',smooth)]:
        l=spec['limit_deg'];yes=actual<=l;use=value<=l
        m=dict(stage=stage,method=method,n=len(actual),mae_deg=round(np.abs(value-actual).mean(),6),
               agree=int((yes==use).sum()),early=int((~yes&use).sum()),extra_wait=int((yes&~use).sum()))
        metrics.append(m);print(m)
for name,data in [('events.csv',rows),('summary.csv',metrics)]:
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=data[0],lineterminator='\n')
    writer.writeheader();writer.writerows(data)
    if '--generate' in sys.argv:(out/name).write_bytes(buf.getvalue().encode())
    else:assert (out/name).read_text()==buf.getvalue()
print('Verified',len(rows),'eligibility events')
