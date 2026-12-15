"""Kinematic projection for each foot quarter. Recompute loads from unordered contact rows."""
from sole_rise_fixed_sole_677 import mul,rotation,axis,anchor,pts,skew,sole
from pathlib import Path
import numpy as np,hashlib,json,sys,csv,io
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-sole-regions'
past=out.parent/'rise-fixed-sole-677'
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def emit(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for row in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    f=out/name
    if '--write' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert f.read_text(encoding='utf8')==buf.getvalue(),f
def load(t,kind='exact'):
    meta=read(past/(kind+'.json'))
    f=past/(kind+'-'+t+'.npz')
    assert sha(f)==meta['traces'][t]
    with np.load(f) as z:return dict(z)
names=('rear_in','rear_out','front_in','front_out')
mid=(pts.min(0)+pts.max(0))*.5
def region(x):
    return 2*(x[...,0]>mid[0]).astype(int)+(x[...,1]>mid[1])
part=region(pts)
def transform(q):
    A=rotation(q[:,3:7]);pos=q[:,:3].copy();axes=[]
    for j in range(5):
        a,b=axis[j],anchor[j];K=skew(a)
        axes.append((j,A@a,pos+A@b))
        angle=q[:,7+j,None,None]
        R=np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)
        pos+=mul(A,b-R@b)
        A=A@R
    return A,pos,axes
def corners(q,v):
    A,pos,axes=transform(q)
    levels=A[:,2,:]@pts.T+pos[:,2:3]
    idx=np.stack([np.where(part==i,levels,np.inf).argmin(1) for i in range(4)],axis=1)
    p=np.einsum('nij,nkj->nki',A,pts[idx])+pos[:,None,:]
    s=v[:,None,:3]+np.cross(mul(rotation(q[:,3:7]),v[:,3:6])[:,None,:],p-q[:,None,:3])
    for j,u,b in axes:
        s+=np.cross((v[:,j+6,None]*u)[:,None,:],p-b[:,None,:])
    return A,pos,p,s,idx
def contacts(q,c):
    A,pos,_=transform(q)
    local=np.einsum('nki,nji->njk',A.transpose(0,2,1),c[:,:,1:4]-pos[:,None,:])
    return region(local)
def distance(x,y):
    if not len(x) or not len(y):return np.inf if len(x)+len(y) else 0.
    D=np.linalg.norm(x[:,None]-y[None],axis=2)
    return max(D.min(0).max(),D.min(1).max())*1000
def patch(c):
    return c[c[:,0]==2,1:3].astype(float)
def one(z,t,i,kind,role,offset):
    # Positive sign denotes an upward material velocity. Mesh interpenetration is signed.
    a=z['sub'][i].astype(float);q=a[:,:21];v=a[:,21:41]
    A,pos,p,s,idx=corners(q,v)
    low=sole(q,v)
    np.testing.assert_allclose(p[:,:,2].min(1),low[2][:,2],atol=1e-10)
    np.testing.assert_allclose(s[np.arange(len(q)),p[:,:,2].argmin(1),2],low[3][:,2],atol=1e-9)
    c=z['contacts'][i].astype(float);area=contacts(q,c)
    F=np.stack([np.where((area==j)&(c[:,:,0]==2),c[:,:,6],0.).sum(1) for j in range(4)],axis=1)
    np.testing.assert_allclose(F.sum(1),z['load_newton'][i,:,2],rtol=0,atol=1e-4)
    if '--native' in sys.argv:
        import mujoco as mj
        f=root/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
        assert sha(f)==read(root/'configs/experiments/rise_contact_pair.json')['model_hash']
        m=mj.MjModel.from_binary_path(str(f));d=mj.MjData(m);jac=np.zeros((3,m.nv))
        gid=m.geom('robot/left_foot_collision').id
        mesh=m.geom_dataid[gid];off=m.mesh_vertadr[mesh]
        meshpts=m.mesh_vert[off:off+m.mesh_vertnum[mesh]].astype(float)
        for j in range(len(q)):
            d.qpos[:]=q[j];mj.mj_normalizeQuat(m,d.qpos);mj.mj_fwdPosition(m,d)
            native=meshpts@d.geom_xmat[gid].reshape(3,3).T+d.geom_xpos[gid]
            loc=(native-pos[j])@A[j]
            for u in range(4):
                pts0=native[region(loc)==u]
                assert abs(pts0[:,2].min()-p[j,u,2])<1e-8
                mj.mj_jac(m,d,jac,None,p[j,u],m.geom_bodyid[gid])
                np.testing.assert_allclose(jac@v[j],s[j,u],atol=1e-8,rtol=0)
    rows=[]
    for j in range(len(q)):
        h=p[j,:,2]*1e6
        # Relative edge inclination from the two midpoints on the actual supporting face.
        def angle(a,b):
            r=p[j,a].mean(0)-p[j,b].mean(0)
            return np.rad2deg(np.arctan2(r[2],np.linalg.norm(r[:2])))
        row=dict(kind=kind,tag=t,role=role,ms=40+4*(j-offset),nose_up_deg=angle([2,3],[0,1]),
                 outer_up_deg=angle([1,3],[0,2]),left_N=F[j].sum())
        for u,n in enumerate(names):
            row[n+'_um']=h[u];row[n+'_mm_s']=s[j,u,2]*1000
            row[n+'_N']=F[j,u];row[n+'_vertex']=idx[j,u]
        rows.append(row)
    return rows
if __name__=='__main__':
    rows=[];events=[]
    for kind,offset in [('exact',0),('pulse',10)]:
        meta=read(past/(kind+'.json'))
        for t in sorted(meta['traces']):
            z=load(t,kind)
            for i,role in enumerate(meta['order']):
                data=one(z,t,i,kind,role,offset)
                rows+=data[offset-0:offset+10]
            for x,y in [(0,1),(3,2)]:
                row=dict(kind=kind,tag=t,pair=meta['order'][x][-1])
                for j in range(10):
                    a,b=(patch(z['contacts'][i,offset+j]) for i in [x,y])
                    row['gap'+str(40+j*4)]=distance(a,b) if len(a)*len(b) else ''
                events.append(row)
    assert len(rows)==640
    emit('regions.csv',rows);emit('sets.csv',events)
    print('Verified 64 arms and 640 pre-solve states at 40-76ms; native:', '--native' in sys.argv)
