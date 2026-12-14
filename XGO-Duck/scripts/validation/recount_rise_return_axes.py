"""Recompute axis projections, determine when the signed turn returns and screen pitch targets."""
from pathlib import Path
import numpy as np,json,hashlib,csv,sys
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-return-axes'
cfg=json.loads((base/'configs/experiments/rise_return_axes.json').read_bytes())
for f,digest in cfg['sources'].items():
    raw=(base/f).read_bytes()
    assert hashlib.sha256(raw if f.endswith('.npz') else raw.replace(b'\r\n',b'\n')).hexdigest()==digest
with np.load(out/'paths.npz') as z:a=dict(z)
with np.load(out/'momentum.npz') as z:M=z['values']
with np.load(out.parent/'rise-late-window/fixed.npz') as z:
    for field,old in [('qpos','quat'),('angular_velocity','rate'),('original_feet','feet')]:
        v=a[field] if field!='qpos' else a[field][...,3:7]
        np.testing.assert_array_equal(v,z[old][:,229:330][:,:,[3,6,7]])
with (out.parent/'rise-late-window/windows.csv').open() as h:refs={(x['stage'],x['role'],int(x['world'])):x for x in csv.DictReader(h)}
v=a['qvel'].astype(float);q=a['qpos'].astype(float);cmd=a['actual'][:,1:].astype(float)
assert np.max(abs(np.diff(a['actual'],axis=1)))<.04001
quat=q[...,3:7];quat/=np.linalg.norm(quat,axis=-1,keepdims=True)
w,x,y,z=np.moveaxis(quat,-1,0)
vertical=np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=-1)
yaw=(vertical*v[...,3:6]).sum(-1)
speed=np.linalg.norm(v[...,3:6],axis=-1);tip=np.sqrt(np.maximum(0,speed**2-yaw**2))
np.testing.assert_allclose(v[...,3:6],a['angular_velocity'],atol=4e-6)
rel=M[...,2:16]*v[...,6:]
np.testing.assert_allclose((M[...,16:]*v).sum(-1)*1000,M[...,0],atol=1e-8)
np.testing.assert_allclose(M[...,1]+rel.sum(-1),yaw,atol=1e-9)
arms=[(s,r) for s in cfg['stages'] for r in cfg['branches']]
rows=[];samples=[]
for i,(stage,role) in enumerate(arms):
    for j,world in enumerate(cfg['worlds']):
        ref=refs[stage,role,world];en=int(ref['entry']);h0=en+24-330
        span=np.arange(h0,h0+41);target=cmd[i,:,j,2]+cmd[i,:,j,11]
        cross=span[abs(target[span])>.45]
        loaded=np.isfinite(a['loads'][i,:,j]).all()
        assert loaded==(i>=8)
        rows.append(dict(stage=stage,role=role,world=world,entry=en,complete=int(ref['complete']),
            peak_abs_sum=abs(target[span]).max(),first_cross=330+int(cross[0]) if len(cross) else None,
            first_cross_offset=int(cross[0]-h0+24) if len(cross) else None,
            peak_yaw=abs(yaw[i,span,j]).max(),has_load=int(loaded)))
        if not loaded:continue
        for k in range(330,431):
            n=k-330
            p=dict(stage=stage,role=role,world=world,k=k,offset=k-en)
            for key,t in zip(['wx','wy','wz'],v[i,n,j,3:6]):p[key]=t
            p.update(speed=speed[i,n,j],vertical=yaw[i,n,j],horizontal=tip[i,n,j],Hz_mNms=M[i,n,j,0],whole=M[i,n,j,1],
                     left_rel=rel[i,n,j,:5].sum(),head_rel=rel[i,n,j,5:9].sum(),right_rel=rel[i,n,j,9:].sum(),
                     left_bw=a['loads'][i,n,j,1],right_bw=a['loads'][i,n,j,2],pitch_sum=target[n])
            for ix,name in [(2,'left'),(11,'right')]:
                p[name+'_target']=cmd[i,n,j,ix];p[name+'_pitch']=q[i,n,j,7+ix];p[name+'_rate']=v[i,n,j,6+ix]
            samples.append(p)
for name,items in [('axes.csv',samples),('screen.csv',rows)]:
    f=out/name
    if '--write' in sys.argv:
        with f.open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n');wr.writeheader();wr.writerows(items)
    with f.open() as h:seen=list(csv.DictReader(h))
    assert len(seen)==len(items)
    for u,t in zip(items,seen):
        for k,x in u.items():
            if x is None:assert t[k]==''
            elif isinstance(x,str):assert x==t[k]
            else:assert abs(x-float(t[k]))<1e-6
for code in (1,0):
    group=[x for x in rows if x['complete']==code]
    print('complete',code,'crossings',sum(x['first_cross'] is not None for x in group),'of',len(group),
          'peak sum range',min(x['peak_abs_sum'] for x in group),max(x['peak_abs_sum'] for x in group))
print('Verified',len(samples),'load records and',int(speed.size),'axis decompositions')
