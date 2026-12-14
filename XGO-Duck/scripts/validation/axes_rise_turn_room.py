"""Count rotated-axis and tilt-axis contributions to the actual speed gate."""
from pathlib import Path
import csv,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-turn-room'
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
summary=rows(out/'summary.csv')
motion=rows(out/'motion.csv')
results=[]
for s in summary:
    name=s['scene']
    r=[x for x in motion if x['scene']==name and 401<=int(x['k'])<=420]
    assert len(r)==20
    y=np.array([float(x['yaw']) for x in r])
    h=np.array([float(x['horizontal']) for x in r])
    v=np.array([float(x['speed']) for x in r])
    np.testing.assert_allclose(np.hypot(y,h),v,atol=1e-7)
    assert (v>1).sum()==int(s['speed_miss'])
    yaw=(abs(y)>1);sway=h>1
    p=int(v.argmax())
    stat=dict(scene=name,peak_step=p+401,peak=v[p],signed_yaw=y[p],sway=h[p],yaw_only=int((yaw&~sway).sum()),
          sway_only=int((~yaw&sway).sum()),both=int((yaw&sway).sum()),combined=int((~yaw&~sway&(v>1)).sum()),
          first_yaw=y[0],first_sway=h[0],first_speed=v[0])
    assert sum(stat[k] for k in ['yaw_only','sway_only','both','combined'])==int(s['speed_miss'])
    results.append(stat)
p=out/'axes.csv'
if '--write' in sys.argv:
    with p.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(results[0]),lineterminator='\n');w.writeheader();w.writerows(results)
for a,b in zip(results,rows(p),strict=True):
    for k,v in a.items():
        if k=='scene':assert v==b[k]
        else:assert abs(v-float(b[k]))<1e-7
print('Verified',len(results)*20,'total speed checks, four disjoint exceedance classes.')
