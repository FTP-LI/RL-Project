"""Separate momentum, locked inertia and internal motion contributions to total angular speed."""
from pathlib import Path
import csv,io,json,hashlib,sys
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-hip-momentum'
src=out.parent/'rise-hip-trial'
cfg=json.loads((base/'configs/experiments/rise_hip_momentum.json').read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(src/'states.npz')==cfg['packet_hash'] and sha(src/'early.csv')==cfg['summary_hash']
meta=json.loads((src/'receipt.json').read_bytes())
idx=meta['worlds'].index(297)
with np.load(out/'maps.npz') as z:
    A=z['mat'];R=z['rotation'];H=z['total'];names=z['names'].tolist();keys=z['keys'].tolist()
with np.load(src/'states.npz') as z:
    v=np.concatenate([z[key+'_sub_v'][:21] for key in keys]).astype(float)
    q=np.concatenate([z[key+'_sub_q'][:21] for key in keys]).astype(float)
assert keys==sorted(meta['scenes']) and len(q)==252
mul=lambda a,b:np.einsum('bij,bj->bi',a,b)
np.testing.assert_allclose(mul(A,v),H,atol=1e-9,rtol=0)
np.testing.assert_allclose(A[:,:,:3],0,atol=1e-9)
I=A[:,:,3:6]@R.transpose(0,2,1)
np.testing.assert_allclose(I,I.transpose(0,2,1),atol=1e-9)
assert np.linalg.eigvalsh(I).min()>0
G=np.linalg.inv(I)
joint=-(G@A[:,:,6:])*v[:,None,6:]
omega=mul(R,v[:,3:6])
speed=np.linalg.norm(omega,axis=1)
np.testing.assert_allclose(mul(G,H)+joint.sum(-1),omega,atol=1e-8,rtol=0)
assert speed.min()>0
with np.load(src/'states.npz') as z:
    def pick(col):
        return np.concatenate([z[key+'_sub_'+col][:21] for key in keys]).astype(float)
    f,com=pick('contacts'),pick('com')
assert set(f[...,0][f[...,6]>0])=={2,3}
torque=np.cross(f[...,1:4]-com[:,None,:],f[...,4:7])+f[...,7:10]
feet=[(torque*((f[...,0]==g)&(f[...,6]>0))[...,None]).sum(1) for g in (2,3)]
with (src/'early.csv').open() as h:
    for row in csv.DictReader(h):
        for arm in ('a','b','cap'):
            i=keys.index('p'+row['batch']+'-'+arm)*21+int(row['ms'])//4
            for key,val in zip(('speed','yaw','L_Nm','R_Nm'),(speed[i],omega[i,2],feet[0][i,2],feet[1][i,2])):
                assert abs(float(row[key+'_'+arm])-val)<1e-7

def save(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=rows[0],lineterminator=chr(10))
    writer.writeheader()
    for row in rows:
        writer.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in row.items()})
    if '--write' in sys.argv:
        (out/name).write_text(buf.getvalue(),encoding='utf8',newline='')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()

def parts(i,j):
    # Dot product with this vector turns an angular velocity difference into
    # an exact difference of norms, even as the trunk changes direction.
    projection=(omega[i]+omega[j])/(speed[i]+speed[j])
    h=projection@((G[i]+G[j])/2) * (H[i]-H[j])
    inertia=projection@((G[i]-G[j])/2)@(H[i]+H[j])
    rel=projection@(joint[i]-joint[j])
    ds=speed[i]-speed[j]
    assert abs(ds-h.sum()-inertia-rel.sum())<1e-8
    return np.r_[ds,h.sum(),h[2],h[:2].sum(),inertia,rel.sum(),rel[:5].sum(),
                 rel[5:9].sum(),rel[9:].sum(),rel]

cols=['speed','momentum','momentum_z','momentum_xy','inertia','internal','left','head','right']+names
rows=[];changes=[];balance=[]
for n in range(1,5):
    c,a,b=[keys.index(f'p{n}-{arm}')*21 for arm in ('cap','a','b')]
    for label,orig in [('a',[a]),('b',[b]),('mean',[a,b])]:
        vec=[]
        for t in range(21):
            x=np.mean([parts(c+t,j+t) for j in orig],axis=0)
            vec.append(x)
            rows.append(dict(batch=n,reference=label,ms=t*4,**dict(zip(cols,x))))
        for begin,end in [(12,15),(14,15),(12,14)]:
            stamp=dict(batch=n,reference=label,start=4*begin,end=4*end)
            changes.append(dict(**stamp,**dict(zip(cols,vec[end]-vec[begin]))))
            def budget(start):
                i,j=start+begin,start+end
                return np.array([1000*(H[j]-H[i]),*[4*w[i:j].sum(0) for w in feet]])
            dh,L,Rfoot=budget(c)-np.mean([budget(j) for j in orig],axis=0)
            for axis,dv,l,r in zip('xyz',dh,L,Rfoot):
                balance.append(dict(**stamp,axis=axis,H=dv,left=l,right=r,both=l+r,residual=dv-l-r))
save('rates.csv',rows)
save('changes.csv',changes)
save('balance.csv',balance)
print('Reconstructed',len(q),'states and',len(rows),'paired rate differences with',len(balance),'axis balances')

# Attribute the x impulse at each solver step about the instantaneous COM.
axes=[]
for foot,code,tor in zip(('left','right'),(2,3),feet):
    mask=(f[...,0]==code)&(f[...,6]>0)
    F=(f[...,6]*mask).sum(1)
    assert (F>0).all()
    lever=((f[...,2]-com[:,None,1])*f[...,6]*mask).sum(1)/F
    shear=-((f[...,3]-com[:,None,2])*f[...,5]*mask).sum(1)
    direct=(f[...,7]*mask).sum(1)
    np.testing.assert_allclose(F*lever+shear+direct,tor[:,0],atol=1e-10,rtol=0)
    def project(i,j):
        delta_force=0.5*(lever[i]+lever[j])*(F[i]-F[j])
        delta_pos=0.5*(F[i]+F[j])*(lever[i]-lever[j])
        return np.array([F[i]-F[j],1000*(lever[i]-lever[j]),4*delta_force,4*delta_pos,
                         4*(shear[i]-shear[j]),4*(direct[i]-direct[j]),4*(tor[i,0]-tor[j,0])])
    for n in range(1,5):
        c,a,b=[keys.index(f'p{n}-{arm}')*21 for arm in ('cap','a','b')]
        for t in range(20):
            u,vv=project(c+t,a+t),project(c+t,b+t)
            for lab,values in [('a',u),('b',vv),('mean',(u+vv)*0.5)]:
                assert abs(sum(values[2:6])-values[6])<1e-10
                axes.append(dict(batch=n,ms=t*4,foot=foot,reference=lab,
                                 **dict(zip(('dN','dmm','normal','position','shear','local','total'),values))))
save('axis.csv',axes)
print('Verified 252 state reconstructions, 108 impulse balances and 480 individual foot comparisons')

# Describe only the two observed lateral clusters within this time window.
contact=[]
for n in range(1,5):
    for arm in ('a','b','cap'):
        start=keys.index(f'p{n}-{arm}')*21
        for t in range(8,16):
            i=start+t
            left=f[i,(f[i,:,0]==2)&(f[i,:,6]>0)]
            y=1000*(left[:,2]-com[i,1])
            F=left[:,6]
            far=y>30
            assert np.array_equal(far,y>10) and np.array_equal(far,y>50)
            contact.append(dict(batch=n,arm=arm,ms=4*t,count=len(y),y_min=y.min(),y_max=y.max(),
                cop_mm=np.average(y,weights=F),far_count=far.sum(),far_N=F[far].sum(),left_N=F.sum(),
                speed=speed[i],x_impulse=4*feet[0][i,0]))
save('contact.csv',contact)
print('Verified 252 states, 108 angular impulse balances, 480 foot comparisons and 96 matched contact rows')
