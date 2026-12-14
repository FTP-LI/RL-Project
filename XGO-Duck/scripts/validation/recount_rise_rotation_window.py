"""Align step-start loads and targets with subsequent rotation. Retain all single-frame events."""
from pathlib import Path
import numpy as np,sys,hashlib,csv,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-rotation-window'
cfg=json.loads((base/'configs/experiments/rise_rotation_window.json').read_bytes())
src=out.parent/cfg['source'];f=src/'measurements.npz'
assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['hash']
with np.load(f) as z:d=dict(z)
def write(name,data):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=data[0],lineterminator='\n');w.writeheader();w.writerows(data)
    with (out/name).open() as h:
        for a,b in zip(csv.DictReader(h),data,strict=True):
            for k,v in b.items():
                if isinstance(v,float):assert abs(float(a[k])-v)<1.e-6
                else:assert a[k]==str(v)
with (src/'standing.csv').open() as h:
    checks={(int(r['trial']),int(r['world'])):r for r in csv.DictReader(h)}
q=d['q'][...,3:7].astype(float)
q/=np.linalg.norm(q,axis=-1,keepdims=True)
a,b,c,e=np.moveaxis(q,-1,0)
up=np.stack([2*(b*e-a*c),2*(c*e+a*b),1-2*(b*b+c*c)],axis=-1)
np.testing.assert_allclose(np.linalg.norm(up,axis=-1),1,atol=1e-10,rtol=0)
v=d['v'][...,3:6].astype(float)
speed=np.linalg.norm(v,axis=-1)
yaw=(v*up).sum(-1)
tip=np.linalg.norm(v-yaw[...,None]*up,axis=-1)
np.testing.assert_allclose(speed**2,yaw**2+tip**2,atol=1e-10,rtol=0)
before=np.arange(342,550);after=before+1
assert (cfg['threshold'],cfg['minimum_frames'],cfg['score_start'],cfg['dt'],cfg['foot_threshold'])==(1,3,401,.02,.1)
assert d['q'].shape==(4,208,8,21)
with (src.parent/'rise-shift-onset'/'signals.csv').open() as h:
    cross={(int(x['world']),int(x['trial']),int(x['response_step'])):x for x in csv.DictReader(h)}
events=[];samples=[];summary=[]
for w in cfg['worlds']+cfg['comparison']:
    j=d['worlds'][0].tolist().index(w)
    for i,location in enumerate(['original','xy','xy','original']):
        ident=dict(world=w,trial=i+1,location=location)
        y=yaw[i,:,j]
        mag=speed[i,:,j]
        mask=abs(y)>1
        score=after>=401
        assert int(((mag>1)&score).sum())==int(checks[(i+1,w)]['rate'])
        idx=np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
        runs=[]
        for start,stop in idx:
            lo=int(after[start]);hi=int(after[stop-1])
            assert np.all(mask[start:stop])
            if stop-start>=3:runs.append((lo,hi))
            events.append(dict(**ident,start=lo,end=hi,count=hi-lo+1,
                in_score=max(0,hi-max(401,lo)+1),peak_abs=float(abs(y[start:stop]).max())))
        assert sum(int(b-a) for a,b in idx)==int(mask.sum())
        closest=min(runs,key=lambda p:max(0,401-p[1],p[0]-401),default=('',''))
        scored=next((p for p in runs if p[1]>=401),('',''))
        misses=after[score&(mag>1)]
        summary.append(dict(**ident,near_start=closest[0],near_end=closest[1],score_start=scored[0],score_end=scored[1],
            vertical_401=float(y[58]),total_401=float(mag[58]),
            first_total=int(misses[0]) if len(misses) else '',total_count=len(misses),
            vertical_count=int((score&mask).sum())))
        for ix,k in enumerate(after):
            row=cross[(w,i+1,int(k))]
            assert abs(y[ix]-float(row['yaw']))<1e-6 and abs(mag[ix]-float(row['speed']))<1e-6
            if ix==0:continue # no velocity at k=342 in these files
            left,right=d['load'][i,ix,j,1:]
            targets=d['issued'][i,ix,j]
            delta=targets-d['prev'][i,ix,j]
            samples.append(dict(**ident,k=int(k-1),next_k=int(k),vertical=float(y[ix-1]),
                total=float(mag[ix-1]),next_vertical=float(y[ix]),next_total=float(mag[ix]),
                left=float(left),right=float(right),both=int(min(left,right)>=.10),
                left_contact=int(d['feet'][i,ix-1,j,0]),right_contact=int(d['feet'][i,ix-1,j,1]),
                left_knee=float(targets[3]),right_knee=float(targets[12]),
                left_knee_change=float(delta[3]),right_knee_change=float(delta[12]),
                limited=int((abs(delta)>.03999).sum())))
write('episodes.csv',events)
write('summary.csv',summary)
write('aligned.csv',samples)
print('Checked',len(summary),'trials,',len(events),'vertical rotation episodes and',len(samples),'transitions')
