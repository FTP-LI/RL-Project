"""Separate ankle-line motion from the motion of the currently lowest material points."""
from turn_rise_contact_pair import *
with np.load(geom) as mesh:clouds=[mesh[k] for k in ['left_foot','right_foot']]
def sole(q,v,leg,pts):
    rot=rotation(q[:,3:7]);A=rot.copy()
    pos=q[:,:3].copy();axes=[]
    for j in range(leg,leg+5):
        a,b=axis[j],anchor[j];K=skew(a)
        axes.append((j,A@a,pos+A@b))
        angle=q[:,7+j,None,None]
        R=np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)
        pos+=mul(A,b-R@b);A=A@R
    P=axes[-1][2]
    omega=mul(rot,v[:,3:6]);terms=[omega.copy()];V=v[:,:3]+np.cross(omega,P-q[:,:3])
    for j,a,b in axes:
        w=v[:,j+6,None]*a
        V+=np.cross(w,P-b);omega+=w;terms.append(w)
    heights=A[:,2,:]@pts.T+pos[:,2:3]
    ix=heights.argmin(1)
    x=pos+mul(A,pts[ix])
    u=V+np.cross(omega,x-P)
    return dict(terms=np.stack([np.cross(w,P-x) for w in terms]),anchor=P,ankle_v=V,omega=omega,heights=heights,body=A,pos=pos,point=x,linear=u)
def project(d,N,pts):
    # v_s = v_ankle + omega_foot cross (point - ankle). Project on the tangent.
    direction=np.cross(N,d['omega'])
    a=(d['ankle_v']*N).sum(1)
    result=mul(d['body'].transpose(0,2,1),direction)@pts.T
    result+=(a+(direction*(d['pos']-d['anchor'])).sum(1))[:,None]
    values=d['heights'];ix=values.argmin(1);at=result[np.arange(len(values)),ix]
    np.testing.assert_allclose(at,(d['linear']*N).sum(1),atol=1e-9)
    minimum=np.where(values<=0,result,np.inf).min(1)
    maximum=np.where(values<=0,result,-np.inf).max(1)
    return a,at,minimum,maximum
if '--native' in sys.argv:
    import mujoco as mj
    model=base/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_hash']
    m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m);jac=np.zeros((3,m.nv))
samples=[]
for kind,folder in [('previous',past),('current',out)]:
    meta=json.loads((folder/'receipt.json').read_bytes())
    ref=meta['snapshots']['297'];k0=ref['clock']
    file=folder/'297.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['traces']['297']
    with np.load(file) as data:z=dict(data)
    for j,role in enumerate(ref['order']):
        t=np.arange(380,431);ix=t-k0;sub=z['sub'][j,50:];n=len(t)
        q=np.vstack((z['q'][j,ix],sub[:,:21])).astype(float)
        v=np.vstack((z['v'][j,ix],sub[:,21:41])).astype(float)
        loads=np.vstack((z['loads'][j,ix,1:],sub[:,48:50]))
        k=np.r_[t,z['ticks'][j,50:]]
        L,R=[sole(q,v,leg,pts) for leg,pts in zip([0,9],clouds)]
        arm=L['anchor']-R['anchor'];N=np.cross([0,0,1],arm)/(arm[:,:2]**2).sum(1)[:,None]
        a,l,lmin,lmax=project(L,N,clouds[0]);b,r,rmin,rmax=project(R,N,clouds[1])
        contribution=((L['terms']-R['terms'])*N).sum(2)
        np.testing.assert_allclose(contribution.sum(0),a-b-(l-r),atol=1e-9)
        np.testing.assert_allclose(a-b,derive(q,v)[0]['line'],atol=1e-8)
        for i,step in enumerate(k):
            if '--native' in sys.argv:
                d.qpos[:]=q[i];mj.mj_normalizeQuat(m,d.qpos);mj.mj_fwdPosition(m,d)
                for foot,name in [(L,'left'),(R,'right')]:
                    gid=m.geom('robot/'+name+'_foot_collision').id
                    mj.mj_jac(m,d,jac,None,foot['point'][i],m.geom_bodyid[gid])
                    np.testing.assert_allclose(jac@v[i],foot['linear'][i],atol=1e-8)
                    mesh=m.geom_dataid[gid];off=m.mesh_vertadr[mesh]
                    low=d.geom_xpos[gid,2]+np.min(m.mesh_vert[off:off+m.mesh_vertnum[mesh]]@d.geom_xmat[gid,6:])
                    assert abs(low-foot['point'][i,2])<1e-8
            full=bool(min(loads[i])>0 and np.isfinite(lmin[i]) and np.isfinite(rmin[i]))
            samples.append(dict(kind=kind,arm=role,k=step,source='control' if i<n else 'solver',
                ms_start=0 if i<n else 4*((i-n)%5),left_bw=loads[i,0],right_bw=loads[i,1],
                line=a[i]-b[i],lowest=l[i]-r[i],pivot=(a[i]-b[i])-(l[i]-r[i]),
                left_line=l[i],right_line=r[i],left_pivot=a[i]-l[i],right_pivot=r[i]-b[i],
                pivot_root=contribution[0,i],pivot_hip_yaw=contribution[1,i],pivot_hip_roll=contribution[2,i],
                pivot_hip_pitch=contribution[3,i],pivot_knee=contribution[4,i],pivot_ankle=contribution[5,i],left_um=L['point'][i,2]*1e6,right_um=R['point'][i,2]*1e6,
                both=int(full),low=lmin[i]-rmax[i] if full else '',high=lmax[i]-rmin[i] if full else ''))
emit('sole',samples)
print('Verified',len(samples),'ankle-line decompositions and',2*len(samples),'sole velocities.')
