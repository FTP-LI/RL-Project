"""Reconstruct the world contact wrench about the measured system COM and verify it independently."""
import numpy as np

def up(q):
    quat=q[...,3:7].astype(float)
    quat/=np.linalg.norm(quat,axis=-1,keepdims=True)
    a,b,c,e=np.moveaxis(quat,-1,0)
    return np.stack([2*(b*e-a*c),2*(c*e+a*b),1-2*(b*b+c*c)],axis=-1)
def rates(q,v):
    u=v[...,3:6].astype(float)
    return np.sum(up(q)*u,axis=-1),np.linalg.norm(u,axis=-1)

def solve_wrench(file,watch,i,checks):
    q=file['q']
    n=len(q)
    assert q.shape==(n,len(watch),21) and len(watch)==4
    pts=file['pts'];edges=file['edges']
    assert edges.shape==(n+1,) and edges[0]==0 and edges[-1]==len(pts)
    t=np.repeat(np.arange(n),np.diff(edges))
    j=np.array([watch.index(w) for w in pts[:,0]])
    g1,g2=pts[:,1:3].astype(int).T
    assert np.all((g1==0)^(g2==0))
    geom=np.where(g1==0,g2,g1)
    kind=file['kind'][geom]
    assert np.all((kind>=0)&(kind<4))
    direction=np.where(g1==0,1.,-1.)[:,None]
    F=pts[:,6:9]*direction
    torque=pts[:,9:12]*direction
    r=pts[:,3:6]-file['com'][t,j]
    M=np.cross(r,F)+torque
    # Rotate into horizontal heading axes. Recompute the same moment from the two force components.
    a,b,c,e=q[t,j,3:7].astype(float).T
    forward=np.stack([1-2*(c*c+e*e),2*(a*e+b*c)],axis=1)
    length=np.linalg.norm(forward,axis=1)
    assert length.min()>1e-4
    forward/=length[:,None]
    leftward=forward[:,::-1]*[-1,1]
    side=(forward*r[:,:2]).sum(1)*(leftward*F[:,:2]).sum(1)
    along=-(leftward*r[:,:2]).sum(1)*(forward*F[:,:2]).sum(1)
    np.testing.assert_allclose(side+along+torque[:,2],M[:,2],atol=1.e-9,rtol=0)
    sums=np.zeros((n,4,4,7))
    np.add.at(sums,(t,j,kind),np.column_stack((F,M,torque[:,2])))
    # The free joint uses world translation and body-local rotation about the base origin.
    wrench=file['constraint'].astype(float)
    expected=(up(q)*wrench[...,3:6]).sum(-1)+np.cross(q[...,:3]-file['com'],wrench[...,:3])[...,2]
    whole=sums.sum(axis=2)
    err=abs(whole[...,:3]-wrench[...,:3]).max()
    resid=abs(whole[...,5]-expected).max()
    normal=sums[...,2].copy()
    normal[...,0]=whole[...,2]
    discrepancy=abs(normal-file['normal']).max()
    print(i+1,len(t),'max errors force, torque, normal',err,resid,discrepancy)
    assert F[:,2].min()>=-1e-5 and err<1.e-3 and resid<1.e-4 and discrepancy<1.e-3
    checks.append(dict(trial=i+1,points=len(t),force_error_N=float(err),moment_error_Nm=float(resid),normal_error_N=float(discrepancy)))
    return sums,t,j,kind,side,along,torque,M
