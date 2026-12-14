"""Additional post-score diagnostics, using refreshed contact readings and fixed absolute steps."""
from pathlib import Path
import csv,numpy as np,sys
out=Path(__file__).resolve().parents[2]/'records/reports/stand-velocity-counts'
with np.load(out/'handoff-traces.npz') as z:a=dict(z)
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
def check(file,rows):
    if '--write' in sys.argv:
        with (out/file).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    assert read(file)==[{k:str(v) for k,v in row.items()} for row in rows]
gates=read('handoff.csv')
score={(r['role'],int(r['world']),int(r['k'])):r for r in read('motion.csv')}
summary=[];series=[]
def first(v,count=1):
    t=np.flatnonzero(np.convolve(v.astype(int),np.ones(count),mode='valid')==count)
    return int(t[0]+start) if len(t) else ''
def rd(x):return round(float(x),6)
for w in (297,439,677):
    j=a['worlds'].tolist().index(w)
    logs=[next(x for x in gates if x['role']==r and int(x['world'])==w) for r in a['roles']]
    start=int(logs[2]['first_effect'])
    idx=start-341
    v=a['v'][:,idx:,j,3:6].astype(float)
    b=a['bw'][:,idx:,j]
    q=a['q'][:,idx:,j,3:7].astype(float)
    angle=np.rad2deg(np.arccos((1-2*(q[:,:,1:3]**2).sum(2)).clip(-1,1)))
    ab,ac,bc=[np.linalg.norm(v[u]-v[l],axis=1) for u,l in [(0,1),(0,2),(1,2)]]
    split=first((np.minimum(ac,bc)>np.maximum(.1,ab)),3)
    for i,role in enumerate(a['roles']):
        tilt=angle[i];speed=np.linalg.norm(v[i],axis=1)
        left,right,head=b[i,:,1],b[i,:,2],b[i,:,0]
        summary.append(dict(world=w,role=role,entry=logs[i]['entry'],anchor=start,split=split,
            left_low=first(left<.10),right_low=first(right<.10),left_twice=first(left<.10,2),
            right_twice=first(right<.10,2),tilt_in=first(tilt<=15),tilt_back=first((tilt>15)&np.maximum.accumulate(tilt<=15)),head=first(head>0)))
        for n in range(len(tilt)):
            k=start+n;r=score[role,w,k]
            assert abs(tilt[n]-float(r['tilt_deg']))<1e-5
            np.testing.assert_allclose(speed[n],float(r['speed_rad_s']),atol=1e-6,rtol=1e-6)
            assert (speed[n]<=1)==(float(r['speed_rad_s'])<=1)
            series.append(dict(world=w,role=role,k=k,ms=(k-start)*20,ab=rd(ab[n]),ac=rd(ac[n]),bc=rd(bc[n]),
                tilt=rd(tilt[n]),speed=rd(speed[n]),left=rd(left[n]),right=rd(right[n]),head=rd(head[n])))
check('separation.csv',summary);check('response.csv',series)
print('Verified',len(series),'states on',len(summary),'trajectories')
