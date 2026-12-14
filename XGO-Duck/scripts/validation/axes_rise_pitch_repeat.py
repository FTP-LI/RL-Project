"""Resolve measured angular velocity along gravity and the perpendicular plane."""
from pathlib import Path
import hashlib,csv,io,json,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-repeat'
def table(name,rows):
    s=io.StringIO()
    wr=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(s.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==s.getvalue()
meta=json.loads((out/'receipt.json').read_bytes())
assert hashlib.sha256((out/'states.npz').read_bytes()).hexdigest()==meta['packet_hash']
with np.load(out/'states.npz') as z:
    i=meta['worlds'].index(297)
    quat=z['q'][:,:,i,3:7].astype(float)
    v=z['v'][:,:,i,3:6].astype(float)
    loads=z['loads'][:,:,i]
norm=np.linalg.norm(quat,axis=-1,keepdims=True)
np.testing.assert_allclose(norm,1,atol=2e-6,rtol=0)
w,x,y,z=np.moveaxis(quat/norm,-1,0)
# The third row of the free base rotation converts body rates to the world vertical component.
up=np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=-1)
np.testing.assert_allclose(np.linalg.norm(up,axis=-1),1,rtol=0,atol=1e-10)
vertical=(up*v).sum(-1)
side=np.linalg.norm(np.cross(up,v),axis=-1)
total=np.linalg.norm(v,axis=-1)
np.testing.assert_allclose(np.hypot(vertical,side),total,atol=1e-10,rtol=0)
with (out/'motion.csv').open() as f:rec={(x['role'],int(x['k'])):x for x in csv.DictReader(f)}
rows=[];summary=[]
for j,r in enumerate(meta['order']):
    for t,k in enumerate(range(349,551)):
        ref=rec[r,k]
        assert abs(float(ref['speed'])-total[j,t])<2e-6
        assert (float(ref['speed'])>1)==(total[j,t]>1)
        rows.append(dict(role=r,k=k,speed=total[j,t],vertical=vertical[j,t],perpendicular=side[j,t],
            left_bw=loads[j,t,1],right_bw=loads[j,t,2],stable=ref['stable']))
    speed=total[j,-150:];a=vertical[j,-150:];b=side[j,-150:]
    fail=speed>1
    peak=int(np.argmax(speed))
    summary.append(dict(role=r,over=fail.sum(),vertical_only=((abs(a)>1)&(b<=1)).sum(),
        perpendicular_only=((abs(a)<=1)&(b>1)).sum(),both=((abs(a)>1)&(b>1)).sum(),
        combined=(fail&(abs(a)<=1)&(b<=1)).sum(),peak_k=401+peak,peak=speed[peak],vertical_at_peak=a[peak],
        perpendicular_at_peak=b[peak],left_at_peak=loads[j,peak-150,1],right_at_peak=loads[j,peak-150,2]))
    assert sum(list(summary[-1].values())[2:6])==fail.sum()
table("axes.csv",rows);table("peaks.csv",summary)
print('Verified',len(rows),'world-frame projections and',len(summary),'scoring windows')
