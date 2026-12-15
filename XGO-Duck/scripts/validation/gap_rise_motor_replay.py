"""Recompute signed mesh clearance and vertical velocity components from frozen transforms."""
from pathlib import Path
import numpy as np,csv,io,sys
out=Path(__file__).resolve().parents[2]/'records/reports/rise-motor-replay'
with np.load(out/'head.npz') as f:h=dict(f)
assert h['names'][11:15].tolist()==['robot/neck_pitch','robot/head_pitch','robot/head_yaw','robot/head_roll']
rows=[]
for run in range(1,13):
    with np.load(out/f'repeat-{run}.npz') as z:
        for i,tag in enumerate(['start']+[f'post{n}' for n in range(10)]):
            j=(run-1)*11+i
            q=z[tag+'_qpos'].astype(float)
            q[3:7]/=np.linalg.norm(q[3:7])
            np.testing.assert_allclose(h['q'][j],q,rtol=0,atol=1e-12)
            v=h['points']@h['up'][j]+h['z0'][j]
            k=v.argmin()
            gap=float(v[k]*1e6)
            vel=h['jac'][j]*z[tag+'_qvel']*1e3
            # The next call uses the pose at the END of this step. Contact sensors refresh every 20ms.
            next_tag='post'+str(i) if i<10 else 'refresh1'
            geom=z[next_tag+'_geom']
            n=int(np.sum(np.all(geom==[0,20],axis=1)))
            event=int(z['refresh'+str(i//5-1)+'_head']) if i in (5,10) else ''
            if event!='':assert event==int(gap<=0)==int(n>0)
            rows.append(dict(run=run,ms=4*i,vertex=int(k),gap_um=round(gap,5),contacts=n,head_flag=event,
                vertical_mm_s=round(float(vel.sum()),6),root=round(float(vel[2]),6),rotation=round(float(vel[3:6].sum()),6),
                neck=round(float(vel[11]),6),head=round(float(vel[12:15].sum()),6)))
buf=io.StringIO()
wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
if '--write' in sys.argv:(out/'gap.csv').write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert (out/'gap.csv').read_text(encoding='utf8')==buf.getvalue()
print('Verified',len(rows),'head mesh poses, velocity components and 24 refreshed flags')
