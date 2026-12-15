"""Reconcile measured ground contacts, relative rotations and whole-body dynamics per 4 ms."""
from momentum_rise_pivot_contact import motion,momentum,rotation,mul
from split_rise_pivot_contact import calc,emit
from recount_rise_pivot_contact import cfg,load,out,json,sha,sys,np

def solve(z,j,q,v):
    contacts=z['contacts'][j].astype(float)
    n=len(contacts);valid=np.arange(contacts.shape[1])[None,:]<z['count'][j,:,None]
    assert (z['count'][j]<=contacts.shape[1]).all() and (contacts[:,:,6][valid]>0).all()
    assert not np.any(contacts[~valid])
    pos=contacts[:,:,1:4];force=contacts[:,:,4:7];direct=contacts[:,:,7:10]
    c=z['com'][j].astype(float);r=pos-c[:,None,:]
    tau=np.cross(r,force)+direct
    constraint=z['constraint'][j].astype(float)
    A=rotation(q[:,3:7])
    total=mul(A,constraint[:,3:])+np.cross(q[:,:3]-c,constraint[:,:3])
    err_f=np.max(abs(force.sum(1)-constraint[:,:3]),axis=1)
    err_t=np.max(abs(tau.sum(1)-total),axis=1)
    assert err_f.max()<1e-3 and err_t.max()<1e-4,(err_f.max(),err_t.max())
    normal=z['load_newton'][j].astype(float)
    normal_check=[force[:,:,2].sum(1)]
    points={};data={'err_N':err_f,'err_Nm':err_t,'torque':tau[:,:,2].sum(1)}
    for g,name in enumerate(['other','head','L','R']):
        keep=(contacts[:,:,0]==g)&valid
        weights=force[:,:,2]*keep
        w=weights.sum(1)
        if g:normal_check.append(w)
        data[name+'_Nm']=(tau[:,:,2]*keep).sum(1)
        if g<2:continue
        point=(weights[:,:,None]*pos).sum(1)/np.where(w==0,1,w)[:,None]
        points[name]=point
        data[name+'_N']=w
        data[name+'_Fx']=fx=(force[:,:,0]*keep).sum(1)
        data[name+'_Fy']=fy=(force[:,:,1]*keep).sum(1)
        px,py=(point-c)[:,:2].T
        data[name+'_x_mm']=np.where(w>0,px*1000,np.nan)
        data[name+'_y_mm']=np.where(w>0,py*1000,np.nan)
        # Distinguish the moment of the resultant force from the couple inside the patch.
        data[name+'_centre_Nm']=px*fy-py*fx
        data[name+'_couple_Nm']=np.sum((np.cross(pos-point[:,None,:],force)[:,:,2]+direct[:,:,2])*keep,1)
        np.testing.assert_allclose(data[name+'_centre_Nm']+data[name+'_couple_Nm'],data[name+'_Nm'],atol=1.e-10)
    data['err_load']=abs(np.stack(normal_check,1)-normal).max(1)
    assert data['err_load'].max()<1e-3
    both=(data['L_N']>0)&(data['R_N']>0)
    data['both']=both.astype(int)
    raw=calc(q,v)
    rotations=calc(q,v,points)
    for key,arr in rotations.items():
        if key in ('spin','speed','line'):data[key]=arr
        else:data[key]=np.where(both,arr,np.nan)
    data['low_R_pivot']=raw['R_pivot'];data['low_relative']=raw['relative']
    return data

def events(series):
    return [i for i in range(100,210) if series[i-1]>=0 and np.all(series[i:i+5]<0)]
def nearest(idx):
    return min(idx,key=lambda i:abs(i-155)) if idx else None
def clean(x):
    return {k:'' if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v for k,v in x.items()}

def main():
    meta=json.loads((out/'receipt.json').read_bytes())
    data=[];align=[];turns=[];checks=[]
    with np.load(out/'inertia.npz') as f:A,H=f['A'],f['H']
    for i,tag in enumerate(meta['snapshots']):
        z=load(out/(tag+'.npz'),meta['traces'][tag])
        clock=meta['snapshots'][tag]['clock']
        for j,arm in enumerate(meta['order']):
            key=dict(tag=tag,arm=arm)
            q,v=motion(z,j,clock)
            x=solve(z,j,q[:-1],v[:-1])
            y=momentum(q,v,A[i,j],H[i,j])
            np.testing.assert_allclose(x['spin'],y['spin'][:-1],atol=1e-8)
            residual=np.diff(y['H'])-4*x['torque']
            x.update({k:u[:-1] for k,u in y.items() if k!='spin'})
            x['residual_mNms']=residual
            checks.append(dict(**key,points=z['count'][j].sum(),both=x['both'].sum(),
                max_force_error=x['err_N'].max(),max_moment_error=x['err_Nm'].max(),max_normal_error=x['err_load'].max(),
                sum_abs_residual=abs(residual).sum(),max_abs_residual=abs(residual).max(),sum_abs_impulse=abs(x['torque']).sum()*4))
            for t in range(320):
                data.append(clean(dict(**key,k=360+t//5,ms=t%5*4,**{k:u[t] for k,u in x.items()})))
            ls=events(x['line']);bs=events(x['spin'])
            l,b=nearest(ls),nearest(bs)
            turns.append(dict(**key,line_all_ms=' '.join(str((t-155)*4) for t in ls),spin_all_ms=' '.join(str((t-155)*4) for t in bs),
                line_ms='' if l is None else (l-155)*4,spin_ms='' if b is None else (b-155)*4,
                lag_ms='' if l is None or b is None else 4*(b-l)))
            windows=[('386-392',130,160),('390-391',150,155),('391-392',155,160)]
            if l is not None:windows.append(('before-line',l-5,l))
            for name,a,b in windows:
                part=dict(**key,window=name,begin_ms=(a-155)*4,end_ms=(b-155)*4,both=int(x['both'][a:b+1].min()))
                for field in ['torque','other_Nm','head_Nm','L_Nm','R_Nm','L_centre_Nm','R_centre_Nm','L_couple_Nm','R_couple_Nm']:
                    part['impulse_'+field.removesuffix('_Nm')]=4*x[field][a:b].sum()
                for field in ['H','line','spin','equivalent','left','head','right','right_yaw','relative','L_pivot','R_pivot',
                        'R_body','R_hip_yaw','R_hip_roll','R_hip_pitch','R_knee','R_ankle']:
                    part['delta_'+field]=x[field][b]-x[field][a]
                part['residual']=residual[a:b].sum()
                assert abs(part['delta_H']-part['impulse_torque']-part['residual'])<1e-9
                align.append(clean(part))
    for file,rows in [('solves',data),('windows',align),('events',turns),('checks',checks)]:emit(file,rows)
    print('Verified',len(data),'ground wrenches including',sum(t['points'] for t in checks),'contacts and',len(align),'impulse intervals.')
if __name__=='__main__':main()
