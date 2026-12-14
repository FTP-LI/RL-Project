"""Audit the 4 ms replay against its original trigger states. Requires NumPy only."""
from pathlib import Path
import hashlib,json,csv,sys
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-right-pitch-impulse'
ref=out.parent/'rise-right-pitch-response'
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def table(f):
    with f.open(encoding='utf8') as h:return list(csv.DictReader(h))
def emit(name,rows):
    path=out/(name+'.csv')
    if '--write' in sys.argv:
        with path.open('w',newline='',encoding='utf8') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    for r,s in zip(rows,table(path),strict=True):
        assert r.keys()==s.keys()
        for k,x in r.items():
            if isinstance(x,str):assert x==s[k]
            else:assert abs(x-float(s[k]))<1e-7
m=load(out/'receipt.json');r=load(ref/'receipt.json')
cfg=load(base/'configs/experiments/rise_right_pitch_impulse.json')
assert sha(ref/'receipt.json')==cfg['sources']['records/reports/rise-right-pitch-response/receipt.json']
assert m['packet_hash']==sha(out/'solver.npz') and r['packet_hash']==sha(ref/'states.npz')
for key in ['triggers','worlds','snapshot','seed','hardware_io','learning_updates']:assert m[key]==r[key]
assert m['elapsed_controls']==240 and m['physics_steps']==1200 and not m['hardware_io'] and not m['learning_updates']
with np.load(out/'solver.npz') as src:z=dict(src)
keys=list(z['keys']);ix=m['worlds'].index(297)
assert keys==sorted(m['scenes'])==sorted(r['scenes']) and len(keys)==24
with np.load(ref/'states.npz') as src:
    for i,key in enumerate(keys):
        tag,arm=key.rsplit('-',1)
        ev=next(x for x in m['triggers'] if x['tag']==tag)
        for t in ['motion','proof']:assert m['scenes'][key][t]==ev[t]
        np.testing.assert_array_equal(z['ctl_k'][i],np.arange(ev['k'],ev['k']+10))
        # motor is sampled AFTER five physics steps. Compare these outputs separately.
        assert np.isfinite(z['ctl_motor'][i]).all()
        for t in ['q','v','head','feet','loads','prev','obs','target','received','proposed','policy']:
            np.testing.assert_array_equal(z['ctl_'+t][i,0],src[key+'_'+t][0])
        diff=np.zeros_like(z['ctl_target'][i])
        if arm=='minus':diff[0,ix,11]=-.02
        np.testing.assert_allclose(z['ctl_target'][i]-z['ctl_proposed'][i],diff,atol=1e-6)
for key in ('q','v'):
    np.testing.assert_array_equal(z[key][:,::5],z['ctl_'+key][:,:,ix])
np.testing.assert_allclose(z['ctl_received'],z['ctl_target'],rtol=0,atol=2e-5)
np.testing.assert_allclose(z['ctl_prev'][:,1:],z['ctl_received'],rtol=0,atol=2e-5)
assert abs(z['ctl_target']-z['ctl_prev'][:,:-1]).max()<=.040002
np.testing.assert_allclose(z['dt'],.004,atol=1e-10)
np.testing.assert_allclose(z['center'][:,:-1],z['com'],atol=5e-6,rtol=0)
np.testing.assert_allclose((z['Az']*z['v']).sum(-1),z['Hz'],atol=1e-10)
f=z['contacts'].astype(float)
assert np.isfinite(f).all()
np.testing.assert_array_equal((f[...,6]>0).sum(-1),z['count'])
assert set(f[...,0].ravel())=={0,2,3} and not (f[...,4:][f[...,0]==0]).any()
rel=f[...,1:4]-z['center'][:,:-1,None,:]
mom=np.cross(rel,f[...,4:7])[...,2]+f[...,9]
H=z['Hz']*1000
T=[]
for group in [2,3]:
    active=f[...,0]==group
    np.testing.assert_allclose((f[...,6]*active).sum(-1),z['normal'][...,group],atol=2e-6)
    T.append((mom*active).sum(-1))
T=np.stack(T,axis=-1)
J=np.pad(np.cumsum(T*4,axis=1),((0,0),(1,0),(0,0)))
a,b,c,d=np.moveaxis(z['q'][...,3:7].astype(float),-1,0)
up=np.stack([2*(b*d-a*c),2*(c*d+a*b),a*a-b*b-c*c+d*d],axis=-1)/(a*a+b*b+c*c+d*d)[...,None]
omega=(up*z['v'][...,3:6]).sum(-1)
old={(r['tag'],int(r['ms'])):r for r in table(ref/'paired.csv')}
steps=[];blocks=[];pairs=[]
for ev in m['triggers']:
    tag=ev['tag']
    ia,ib,ic=[keys.index(tag+'-'+arm) for arm in ('a','b','minus')]
    def delta(x):return x[ic]-(x[ia]+x[ib])/2
    def spread(x):return abs(x[ia]-x[ib])
    for j in range(50):
        vals=dict(tag=tag,k=ev['k']+j//5,sub=j%5,ms=4*j,yaw_delta=delta(omega)[j],yaw_spread=spread(omega)[j],
                  H_delta=delta(H)[j])
        for n,foot in enumerate(['left','right']):
            vals.update({foot+'_Nm':delta(T)[j,n],foot+'_spread':spread(T)[j,n],foot+'_J':delta(J)[j,n]})
            for i,arm in zip([ia,ib,ic],['a','b','minus']):
                vals[foot+'_'+arm+'_N']=z['normal'][i,j,n+2]
        steps.append(vals)
    for start,end in [(0,15),(15,50)]:
        x=J[:,end]-J[:,start];net=x.sum(-1)
        dh=H[:,end]-H[:,start]
        row=dict(tag=tag,start_ms=start*4,end_ms=end*4,left=delta(x)[0],right=delta(x)[1],net=delta(net),
            left_spread=spread(x)[0],right_spread=spread(x)[1],net_spread=spread(net),delta_H=delta(dh),
            residual=delta(dh-net),max_arm_error=abs((dh-net)[[ia,ib,ic]]).max())
        blocks.append(row)
    for j in [5,15,25,50]:
        y=abs(omega[:,j]);prev=old[tag,j*4]
        margin=min(y[ia],y[ib])-y[ic]-spread(y)
        result='slower' if margin>0 else 'faster' if y[ic]-max(y[ia],y[ib])>spread(y) else 'overlap'
        pairs.append(dict(tag=tag,ms=j*4,original=float(prev['trial'])-(float(prev['a'])+float(prev['b']))/2,
                          original_class=prev['result'],a=y[ia],b=y[ib],trial=y[ic],replay=delta(y),result=result))
# Split each contacting pair exactly around its normal-force-weighted centre.
# Avoid assigning a fictitious point to an airborne foot.
mask=f[...,0]==3
force=(f[...,4:7]*mask[...,None]).sum(-2)
pressure=(rel*(mask*f[...,6])[...,None]).sum(-2)/np.where(force[...,2:]>0,force[...,2:],1)
def cross(u,v):return u[...,0]*v[...,1]-u[...,1]*v[...,0]
couple=T[...,1]-cross(pressure,force)
def split(i,j):
    share=(force[i,:,2]>0)&(force[j,:,2]>0)
    push=cross((pressure[i]+pressure[j])*.5,force[i]-force[j])
    area=cross(pressure[i]-pressure[j],(force[i]+force[j])*.5)
    pieces=np.stack([push*share,area*share,(couple[i]-couple[j])*share,(T[i,:,1]-T[j,:,1])*(~share)],axis=1)
    np.testing.assert_allclose(pieces.sum(-1),T[i,:,1]-T[j,:,1],atol=1e-10)
    return pieces*4
support_rows=[]
for i,key in enumerate(keys):
    for j in range(50):
        pts=rel[i,j,mask[i,j],:2]*1000
        span=np.linalg.norm(pts[:,None]-pts[None,:],axis=-1).max(initial=0)
        support_rows.append(dict(scene=key,k=z['ctl_k'][i,j//5],ms=4*j,points=len(pts),span_mm=span,
            normal_N=force[i,j,2],fx_N=force[i,j,0],fy_N=force[i,j,1],moment_Nm=T[i,j,1],
            couple_Nm=couple[i,j],yaw=omega[i,j],next_yaw=omega[i,j+1],
            post_motor_abs_max=float(abs(z['ctl_motor'][i,j//5,ix]).max())))
emit('right_contact',support_rows)
# Track the same sole vertices through the 4 ms contact transition.
with np.load(out/'geometry.npz') as geom:
    verts=geom['vertices'];jac=geom['jac'].reshape(24,51,3,20)
    R=geom['R'].reshape(24,51,3,3)
    origin=geom['xyz'].reshape(24,51,3)
    np.testing.assert_allclose(geom['center'],z['center'].reshape(-1,3),atol=1e-8,rtol=0)
    np.testing.assert_allclose(geom['normal'],R[:,:,2,:].reshape(-1,3))
    np.testing.assert_allclose(geom['origin'],origin[...,2].ravel())
def points(i,j):return (verts@R[i,j].T+origin[i,j])*1000
rows=[]
for tag,j0 in [('p1-s1',45),('p2-s2',36)]:
    i0=keys.index(tag+'-minus')
    xy=f[i0,j0,mask[i0,j0],1:3].mean(0)*1000
    dist=np.linalg.norm(points(i0,j0)[:,:2]-xy,axis=-1)
    near=dist<10;far=dist>30
    assert near.any() and far.any()
    for arm in ('a','b','minus'):
        name=tag+'-'+arm
        i=keys.index(name)
        for j in range(j0-10,j0+3):
            P=points(i,j)
            lo=P[near,2].min();hi=P[far,2].min()
            rows.append(dict(scene=name,k=int(z['ctl_k'][i,j//5]),ms=j*4,near_mm=lo,far_mm=hi,tilt_mm=hi-lo,
                             span_mm=support_rows[50*i+j]['span_mm'],points=int(mask[i,j].sum())))
emit('sole',rows)
# Use the same two material points in all three arms, selected on the
# candidate at the highlighted sample. Positive means the far side rises.
velocity=[];contributions=[]
for tag,j0 in [('p1-s1',45),('p2-s2',36)]:
    i0=keys.index(tag+'-minus')
    xy=f[i0,j0,mask[i0,j0],1:3].mean(0)*1000
    P=points(i0,j0)
    dist=np.linalg.norm(P[:,:2]-xy,axis=-1)
    u,w=[np.argmin(np.where(sel,P[:,2],np.inf)) for sel in [dist<10,dist>30]]
    all_terms=[]
    for arm in ('a','b','minus'):
        i=keys.index(tag+'-'+arm);local=[]
        for j in range(j0+2):
            # End-of-step qvel at the pre-step geometry approximates the displacement.
            r=points(i,j)[w]-points(i,j)[u]
            after=points(i,j+1)
            measured=(after[w,2]-after[u,2]-r[2])/.004
            coeff=r[1]*jac[i,j,0]-r[0]*jac[i,j,1]
            full=coeff*z['v'][i,j+1]
            assert np.abs(full[6:15]).max()<1e-9 and np.abs(full[:3]).max()<1e-9
            fields=['body','hip_yaw','hip_roll','hip_pitch','knee','ankle']
            terms=np.r_[full[3:6].sum(),full[15:]]
            local.append(np.r_[measured,terms,measured-terms.sum()])
            velocity.append(dict(scene=keys[i],start_ms=j*4,end_ms=(j+1)*4,near_vertex=int(u),far_vertex=int(w),start_height_mm=r[2],end_height_mm=after[w,2]-after[u,2],
                measured_mm_s=measured,**dict(zip(fields,terms)),residual=measured-terms.sum()))
        all_terms.append(np.array(local))
    a1,b1,c1=all_terms
    for j,dif in enumerate(c1-(a1+b1)/2):
        contributions.append(dict(tag=tag,start_ms=(j)*4,end_ms=(j0-9+j)*4,
             spread_mm_s=abs(a1[j,0]-b1[j,0]),measured_mm_s=dif[0],**dict(zip(fields,dif[1:-1])),residual=dif[-1]))
integrated=[]
for tag,j0 in [('p1-s1',45),('p2-s2',36)]:
    for i,j in [(0,5),(0,15),(15,j0-10),(j0-10,j0),(0,j0)]:
        batch=[s for s in contributions if s['tag']==tag and i*4<=s['start_ms']<j*4]
        assert len(batch)==j-i
        row={k:.004*sum(s[k] for s in batch) for k in fields+['residual','measured_mm_s']}
        def dist(arm):
            seq=[x for x in velocity if x['scene']==tag+'-'+arm]
            return seq[j-1]['end_height_mm']-seq[i]['start_height_mm']
        diff=dist('minus')-(dist('a')+dist('b'))/2
        assert abs(diff-row.pop('measured_mm_s'))<1e-9 and abs(diff-sum(row.values()))<1e-9
        integrated.append(dict(tag=tag,start_ms=i*4,end_ms=j*4,extra_height_mm=diff,spread_mm=abs(dist('a')-dist('b')),**row))
emit('integrated',integrated)
emit('velocity',velocity);emit('contributions',contributions)
parts=[];edges=[]
for ev in m['triggers']:
    tag=ev['tag']
    ia,ib,ic=[keys.index(tag+'-'+arm) for arm in ('a','b','minus')]
    x=(split(ic,ia)+split(ic,ib))*.5
    for start,end in [(0,15),(15,50),(15,17),(17,45),(45,50)]:
        terms=x[start:end].sum(0)
        parts.append(dict(tag=tag,start_ms=start*4,end_ms=end*4,push=terms[0],arm=terms[1],couple=terms[2],
                          contact=terms[3],right_total=terms.sum()))
    for line in [.0005,.001,.002]:
        flag=abs(T[ic]-(T[ia]+T[ib])/2)>abs(T[ia]-T[ib])+line
        zero=lambda k:next((j*4 for j in range(50) if flag[j,k]),'')
        edges.append(dict(tag=tag,threshold_Nm=line,left=zero(0),right=zero(1)))
emit('right_components',parts);emit('onset',edges)
assert all(np.isfinite(x['residual']) and np.isfinite(x['max_arm_error']) for x in blocks)
emit('substeps',steps);emit('impulses',blocks);emit('comparison',pairs)
print('Verified 1200 steps, 16 intervals, 32 pairs. Largest single-arm impulse residual',max(x['max_arm_error'] for x in blocks))
