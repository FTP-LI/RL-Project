"""Compare clocks only where previously captured trajectories actually overlap."""
from pathlib import Path
import numpy as np
import csv,sys,json,hashlib
out=Path(__file__).resolve().parents[2]/'records/reports/rise-right-pitch-drive'
def write(name,items):
    p=out/name
    if '--write' in sys.argv:
        with p.open('w',newline='') as s:
            w=csv.DictWriter(s,fieldnames=list(items[0]),lineterminator='\n')
            w.writeheader();w.writerows(items)
    with p.open() as s:
        for a,b in zip(items,csv.DictReader(s),strict=True):
            for k,x in a.items():
                if isinstance(x,str):assert x==b[k]
                else:assert abs(x-float(b[k]))<1e-7
def load(folder,p):
    parent=out.parent/('rise-right-pitch-'+folder)
    meta=json.loads((parent/'receipt.json').read_bytes())
    path=parent/p
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['packet_hash']
    with np.load(path) as z:return meta,dict(z)
rows=[];detail=[];limits=[]
for label in ['response','impulse','drive']:
    meta,z=load(label,'states.npz' if label=='response' else 'solver.npz')
    idx=meta['worlds'].index(297)
    if label=='response':
        keys=sorted(meta['scenes'])
        q,v,cmd=[np.stack([z[x+'_'+k][:,idx] for x in keys]) for k in ['q','v','received']]
    else:
        keys=z['keys'].tolist()
        q,v,cmd=z['q'][:,::5],z['v'][:,::5],z['ctl_received'][:,:,idx]
    a,b,c,d=np.moveaxis(q[...,3:7].astype(float),-1,0)
    up=np.stack([2*(b*d-a*c),2*(c*d+a*b),a*a-b*b-c*c+d*d],axis=-1)/(a*a+b*b+c*c+d*d)[...,None]
    yaw=abs((up*v[...,3:6]).sum(-1))
    speed=np.linalg.norm(v[...,3:6].astype(float),axis=-1)
    for p in range(1,5):
        tags=[f'p{p}-s{j}' for j in (1,2)]
        s,t=[next(r['k'] for r in meta['triggers'] if r['tag']==tag) for tag in tags]
        assert s<t
        limits.append(dict(record=label,p=p,early=s,late=t,common_states=max(0,11+s-t)))
        for k in range(t,s+11):
            r=dict(record=label,p=p,k=k,early_ms=20*(k-s),late_ms=20*(k-t))
            for pref,tag,j in zip(['early','late'],tags,[k-s,k-t]):
                ia,ib,ic=[keys.index(tag+'-'+suffix) for suffix in ['a','b','minus']]
                for key,x in [('yaw',yaw),('total',speed)]:
                    aa,bb,cc=x[[ia,ib,ic],j]
                    r[pref+'_'+key]=cc
                    r[pref+'_'+key+'_delta']=cc-(aa+bb)/2
                    r[pref+'_'+key+'_spread']=abs(aa-bb)
                r[pref+'_target']=cmd[ic,j,11] if j<10 else ''
            rows.append(r)
        if label=='response':continue
        for i in range((t-s)*5,50):
            r=dict(record=label,p=p,k=s+i//5,sub=i%5,early_ms=4*i,late_ms=4*(i-(t-s)*5))
            for pref,tag,j in zip(['early','late'],tags,[i,i-(t-s)*5]):
                ix=keys.index(tag+'-minus')
                f=z['contacts'][ix,j].astype(float);xy=f[f[:,0]==3,1:3]*1000
                r[pref+'_N']=z['normal'][ix,j,3]
                r[pref+'_span']=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1).max(initial=0)
                r[pref+'_rate']=z['v'][ix,j,17]
                r[pref+'_angle']=z['q'][ix,j,18]
                r[pref+'_torque']=z['torque'][ix,j,11] if label=='drive' else ''
            detail.append(r)
write('common_clock.csv',rows);write('common_contact.csv',detail);write('overlap.csv',limits)
print('Compared',len(rows),'same-step readings and',len(detail),'substeps in overlapping windows.')
