"""Compare fixed material points and actual solved forces. Run with Python + NumPy."""
from pathlib import Path
import numpy as np
import json,csv
base=Path(__file__).resolve().parents[2]
import sys
comparison='--right-roll' in sys.argv
out=base/'records/reports'/('rise-right-roll' if comparison else 'rise-right-edge')
src=out if comparison else out.parent/'rise-yaw-impulse'
def data(f):
    with np.load(f) as z:return dict(z)
a=data(out/'foot.npz');b=data(src/'solver.npz');mesh=data(src/'geometry.npz')
verts=mesh['vertices'];R=a['rotation'];X=a['origin']
np.testing.assert_allclose(R[:,2],mesh['normal'],atol=1e-10)
np.testing.assert_allclose(X[:,2],mesh['origin'],atol=1e-10)
v=b['v'].reshape(750,-1).astype(float)
J=a['jac'];w=a['motion']
np.testing.assert_allclose((J*v[:,None,:]).sum(-1),w,atol=1e-10)
cfg=json.loads((base/'configs/experiments/rise_right_edge.json').read_bytes())
j=cfg['anchor_ms']//4
# Always bind the same two material points to the original wait-a reference.
ref=a if not comparison else data(out.parent/'rise-right-edge/foot.npz')
reference=b if not comparison else data(out.parent/'rise-yaw-impulse/solver.npz')
pts=verts@ref['rotation'][j].T+ref['origin'][j]
ct=reference['contacts'][0,j];ct=ct[ct[:,0]==3]
dist=np.linalg.norm(pts[:,None,:2]-ct[None,:,1:3],axis=-1)
assert dist.min(0).max()<2e-6
ids=dist.argmin(0)
mask=(ct[:,1]-reference['center'][0,j,0])*1000<cfg['split_x_mm']
# Pick the lowest contacting vertex in each cluster on the reference. Track it even if unloaded.
near,far=[int(i[pts[i,2].argmin()]) for i in [ids[~mask],ids[mask]]]
N,F=[R@verts[i] for i in (near,far)]
delta=F-N
L=np.linalg.norm(verts[far]-verts[near])
tilt=np.degrees(np.arcsin(delta[:,2]/L))
points=np.stack([X+N,X+F],1)
def velocity(r):return w[:,3:]+np.cross(w[:,:3],r)
vn=velocity(N);vf=velocity(F)
def jac_z(r):return J[:,5]+r[:,1,None]*J[:,0]-r[:,0,None]*J[:,1]
contrib=(jac_z(F)-jac_z(N))*v
np.testing.assert_allclose(contrib.sum(-1),vf[:,2]-vn[:,2],atol=1e-10)
with (src/'substeps.csv').open() as h:orig=list(csv.DictReader(h))
rows=[];parts=[]
for ii in range(750):
    ix,i=divmod(ii,250)
    f=b['contacts'][ix,i].astype(float)
    f=f[f[:,0]==3]
    arm=f[:,1:4]-b['center'][ix,i]
    side=arm[:,0]*1000<cfg['split_x_mm']
    mz=np.cross(arm,f[:,4:7])[:,2]+f[:,9]
    assert abs(float(orig[ii]['right_Mz_Nm'])-mz.sum())<1e-8
    assert int(orig[ii]['ms'])==i*4
    speed=w[ii,3:]+np.cross(w[ii,:3],f[:,1:4]-X[ii])
    item=dict(role=orig[ii]['role'],k=388+i//5,sub=i%5,ms=i*4)
    parts.append(dict(**item,**dict(zip(a['names'],contrib[ii]*1000))))
    row=dict(**item,tilt_deg=tilt[ii],far_minus_near_um=delta[ii,2]*1e6,relative_vz_mm_s=contrib[ii].sum()*1000)
    for tag,idx,sel,u in [('near',0,~side,vn),('far',1,side,vf)]:
        row[tag+'_gap_um']=points[ii,idx,2]*1e6
        for axis,c in enumerate('xyz'):
            row[tag+'_v'+c+'_mm_s']=u[ii,axis]*1000
            row[tag+'_F'+c+'_N']=f[sel,4+axis].sum()
        row[tag+'_Mz_mNm']=mz[sel].sum()*1000
        row[tag+'_contact_slip_mm_s']=np.average(np.linalg.norm(speed[sel,:2],axis=1),weights=f[sel,6])*1000 if sel.any() else None
    rows.append(row)
print('Fixed vertices',near,far,'separation mm',L*1000)
for name,items in [('edge.csv',rows),('relative-velocity.csv',parts)]:
    path=out/name
    if '--write' in sys.argv:
        with path.open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n');wr.writeheader();wr.writerows(items)
    with path.open() as h:stored=list(csv.DictReader(h))
    assert len(stored)==len(items)
    for x,y in zip(items,stored):
        for k,u in x.items():
            if u is None:assert y[k]==''
            elif isinstance(u,str):assert y[k]==u
            else:assert abs(float(y[k])-u)<1e-7
for ix in range(3):
    seq=rows[ix*250:(ix+1)*250]
    first=next(x for x in seq if 148<=x['ms']<=220 and x['far_Fz_N']>0)
    print(first['role'],'far load at',first['ms'],'ms, moment mNm',round(first['far_Mz_mNm'],4))
print('Verified 750 edge velocities, contact moments and joint sums')
