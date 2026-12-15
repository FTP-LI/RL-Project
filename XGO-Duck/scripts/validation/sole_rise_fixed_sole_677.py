"""Foot geometry at the input to each 4ms solve, and forces from that solve."""
from pathlib import Path
import numpy as np
import sys,hashlib,csv,io,json
from force_rise_turn_wrench import rotation,solve,sha,read
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-fixed-sole-677'
past=out.parent/'rise-ankle-677-repeats'
geom=out.parent/'rise-contact-phase/geometry.npz'
cfg=read(base/'configs/experiments/rise_contact_pair.json')
assert sha(geom)==cfg['sources'][geom.relative_to(base).as_posix()]
with np.load(geom) as mesh:
    axis,anchor,pts=mesh['axes'],mesh['anchors'],mesh['left_foot']
def emit(name,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for r in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    f=out/name
    if '--write' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert f.read_text(encoding='utf8')==buf.getvalue(),f
def mul(A,x):return np.einsum('nij,nj->ni',A,x)
def skew(a):
    x,y,z=a
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
# Rigid transform and point velocity from the five joint axes. No collision model is fitted to the forces.
def sole(q,v):
    A=rotation(q[:,3:7]);pos=q[:,:3].copy();axes=[]
    omega=mul(A,v[:,3:6])
    for j in range(5):
        a,b=axis[j],anchor[j];K=skew(a)
        axes.append((j,A@a,pos+A@b))
        angle=q[:,7+j,None,None]
        R=np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)
        pos+=mul(A,b-R@b)
        A=A@R
    height=A[:,2,:]@pts.T+pos[:,2:3]
    ix=height.argmin(1)
    point=pos+mul(A,pts[ix])
    speed=v[:,:3]+np.cross(omega,point-q[:,:3])
    terms=[speed[:,2].copy()]
    for j,a,b in axes:
        delta=np.cross(v[:,j+6,None]*a,point-b)
        terms.append(delta[:,2]);speed+=delta
    return height,ix,point,speed,terms
def sample(z,j,tag,role):
    a=z['sub'][j].astype(float);q=a[:,:21];v=a[:,21:41]
    height,ix,point,speed,terms=sole(q,v)
    force=solve(dict(q=q,contacts=z['contacts'][j],count=z['count'][j],
        constraint=z['constraint'][j],com=z['com'][j],normal=z['load_newton'][j]))
    np.testing.assert_array_equal(z['ticks'][j],np.repeat(np.arange(363,387),5))
    if '--native' in sys.argv:
        import mujoco as mj
        file=base/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
        assert sha(file)==cfg['model_hash']
        m=mj.MjModel.from_binary_path(str(file));d=mj.MjData(m);jac=np.zeros((3,m.nv))
        gid=m.geom('robot/left_foot_collision').id
        mesh=m.geom_dataid[gid];off=m.mesh_vertadr[mesh]
        for i in range(len(q)):
            d.qpos[:]=q[i];mj.mj_normalizeQuat(m,d.qpos);mj.mj_fwdPosition(m,d)
            mj.mj_jac(m,d,jac,None,point[i],m.geom_bodyid[gid])
            np.testing.assert_allclose(jac@v[i],speed[i],atol=1e-8,rtol=0)
            low=d.geom_xpos[gid,2]+np.min(m.mesh_vert[off:off+m.mesh_vertnum[mesh]]@d.geom_xmat[gid,6:])
            assert abs(low-point[i,2])<1e-8
    rows=[]
    np.testing.assert_allclose(sum(terms),speed[:,2],atol=1e-10)
    for i in range(len(q)):
        c=z['contacts'][j,i];c=c[c[:,0]==2]
        r=dict(tag=tag,arm=role,k=int(z['ticks'][j,i]),ms=i*4,low_um=1e6*point[i,2],
            low_vertex=ix[i],below=int((height[i]<0).sum()),vz_mm_s=speed[i,2]*1000,
            points=len(c),left_N=force['left_N'][i],right_N=force['right_N'][i],
            left_mNm=force['left_Nm'][i]*1000,right_mNm=force['right_Nm'][i]*1000,
            total_mNm=force['total_Nm'][i]*1000,left_couple_mNm=1000*force['left_couple_Nm'][i],
            centre_x_mm=force['left_x_mm'][i] if len(c) else '',centre_y_mm=force['left_y_mm'][i] if len(c) else '',
            body_speed=np.linalg.norm(v[i,3:6]))
        for name,u in zip(('trunk','yaw','roll','pitch','knee','ankle'),terms):r[name+'_mm_s']=1000*u[i]
        rows.append(r)
    return rows
if __name__=='__main__':
    meta=read(past/'receipt.json');rows=[]
    for t,h in meta['traces'].items():
        f=past/(t+'.npz')
        assert sha(f)==h
        with np.load(f) as data:z=dict(data)
        for j in [0,3]:
            assert meta['order'][j].startswith('original')
            rows+=sample(z,j,t,meta['order'][j])
    emit('history.csv',rows)
    print('Verified',len(rows),'historical solves and foot velocities, native checks:', '--native' in sys.argv)
