"""Recompute angular impulse from individual contacts. Only NumPy is needed."""
from pathlib import Path
import csv,sys
import numpy as np
stage='rise-right-roll' if '--right-roll' in sys.argv else 'rise-yaw-impulse'
out=Path(__file__).resolve().parents[2]/'records/reports'/stage
with np.load(out/'solver.npz') as src:z=dict(src)
with np.load(out/'states.npz') as src:states=dict(src)
for key in ('q','v'):
    np.testing.assert_array_equal(z[key][:,::5],states[key])
assert abs(float(z['dt'])-.004)<1e-9
np.testing.assert_allclose(z['center'],z['com'],atol=5e-6,rtol=0)
np.testing.assert_allclose((z['Az']*z['v']).sum(-1),z['Hz'],atol=1e-10)
f=z['contacts'].astype(float)
assert np.isfinite(f).all()
np.testing.assert_array_equal((f[...,6]>0).sum(-1),z['count'])
assert set(f[...,0].ravel())=={0,2,3} and not (f[...,6][f[...,0]==0]).any()
rel=f[...,1:4]-z['center'][:,:,None,:]
mom=np.cross(rel,f[...,4:7])[...,2]+f[...,9]
H=z['Hz']*1000
with np.load(out/'geometry.npz') as mesh:
    np.testing.assert_allclose(mesh['center'],z['center'].reshape(-1,3),atol=1e-8)
    gap=((mesh['vertices']@mesh['normal'].T).min(0)+mesh['origin']).reshape(3,250)*1e6
np.testing.assert_array_equal(gap>0,z['normal'][...,3]==0)
print('Right foot positive gap in micrometres',gap[gap>0].round(3))
rows=[];blocks=[]
for ix,role in enumerate(states['roles']):
    for j in range(250):
        row=dict(role=str(role),k=388+j//5,sub=j%5,ms=j*4,Hz_mNms=H[ix,j],right_gap_um=gap[ix,j])
        for code,name in [(2,'left'),(3,'right')]:
            active=f[ix,j,:,0]==code
            force=f[ix,j,active,4:7].sum(0)
            np.testing.assert_allclose(force[2],z['normal'][ix,j,code],atol=2e-6)
            offsets=rel[ix,j,active,:2]*1000
            row[name+'_contacts']=int(active.sum())
            row.update({name+'_'+letter:value for letter,value in zip(('Fx','Fy','Fz'),force)})
            row[name+'_min_x_mm']=offsets[:,0].min() if active.any() else None
            row[name+'_max_radius_mm']=np.linalg.norm(offsets,axis=1).max() if active.any() else None
            row[name+'_Mz_Nm']=mom[ix,j,active].sum()
        row['net_Nm']=row['left_Mz_Nm']+row['right_Mz_Nm']
        rows.append(row)
    for first,last in [(388,397),(397,403),(388,390),(396,397)]:
        a,b=5*(first-388),5*(last-388)
        left,right=[(mom[ix,a:b]*(f[ix,a:b,:,0]==code)).sum()*1000*float(z['dt']) for code in [2,3]]
        delta=H[ix,b]-H[ix,a]
        residual=delta-left-right
        blocks.append(dict(role=str(role),first=first,last=last,left=left,right=right,net=left+right,delta_Hz=delta,residual=residual))
        if last-first>=6:assert abs(residual)<.02
        print(role,first,last,np.round([left,right,left+right,delta,residual],5))
for name,items in [('substeps.csv',rows),('impulses.csv',blocks)]:
    path=out/name
    if '--write' in sys.argv:
        with path.open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n')
            wr.writeheader();wr.writerows(items)
    with path.open() as h:seen=list(csv.DictReader(h))
    assert len(items)==len(seen)
    for a,b in zip(items,seen):
        for key,x in a.items():
            if x is None:assert b[key]==''
            elif key=='role':assert x==b[key]
            else:assert abs(x-float(b[key]))<1e-7
print('Verified 750 solver samples and 12 angular impulses')
