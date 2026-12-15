"""Compare spin around gravity and original foot flags after the 25-command blend."""
from pathlib import Path
import numpy as np
import csv,hashlib,io,sys,json
out=Path(__file__).resolve().parents[2]/'records/reports/rise-entry-ankle'
meta=json.loads((out/'receipt.json').read_bytes())
def emit(n,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    f=out/(n+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
detail=[];events=[]
assert meta['names'][0]=='left_hip_yaw' and meta['names'][9]=='right_hip_yaw'
for tag,snap in meta['snapshots'].items():
    path=out/(tag+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['traces'][tag]
    with np.load(path) as z:
        entry=snap['clock'];start=25;last=401-entry
        assert last>start
        for j,role in enumerate(meta['order']):
            w,x,y,u=z['q'][j,:,3:7].astype(float).T
            gravity=np.stack([2*(x*u-w*y),2*(y*u+w*x),1-2*(x*x+y*y)],1)
            assert np.max(abs(np.linalg.norm(gravity,axis=1)-1))<2e-6
            tilt=np.degrees(np.arccos(gravity[:,2].clip(-1,1)))
            vel=z['v'][j,:,3:6]
            spin=(vel*gravity).sum(axis=1)
            speed=np.linalg.norm(vel,axis=1)
            def at(test,n=1):
                for i in range(start,last+2-n):
                    if test[i:i+n].all():return i+entry
                return None
            du=z['received'][j]-z['prev'][j,:-1]
            flag=z['feet'][j].astype(bool)
            limits=np.abs(du[:,[0,9]])>=.04-2e-6
            r=dict(tag=tag,arm=role,entry=entry,blend_end=entry+start,
                   spin3=at(abs(spin)>1,3),speed3=at(speed>1,3),
                   left_off=at(~flag[:,0]),right_off=at(~flag[:,1]),
                   left_low=at(z['loads'][j,:,1]<.1),right_low=at(z['loads'][j,:,2]<.1),
                   left_limit=at(limits[:,0]),right_limit=at(limits[:,1]),
                   peak_spin=float(np.max(abs(spin[start:last+1]))),
                   tilt401=float(tilt[last]),speed401=float(speed[last]),spin401=float(spin[last]))
            events.append(r)
            for i in range(start-5,last+1):
                detail.append(dict(tag=tag,arm=role,k=i+entry,elapsed=i,spin=float(spin[i]),tilt=float(tilt[i]),
                  speed=float(speed[i]),left=int(flag[i,0]),right=int(flag[i,1]),
                  left_bw=float(z['loads'][j,i,1]),right_bw=float(z['loads'][j,i,2]),
                  left_command=float(du[i,0]),right_command=float(du[i,9]),
                  left_last=float(z['q'][j,i,7]-z['q'][j,i-1,7]),right_last=float(z['q'][j,i,16]-z['q'][j,i-1,16])))
emit('rotation',detail);emit('events',events)
print('Verified',len(events),'post-blend windows and',len(detail),'spin/foot records')
