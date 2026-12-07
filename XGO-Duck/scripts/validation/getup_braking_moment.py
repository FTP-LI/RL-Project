"""Find a feasible redistribution of measured vertical load that counters a horizontal braking moment."""
import numpy as np
from scipy.optimize import linprog
from check_development_support_polygon import nearest_hull


def balance(points, com_height, horizontal_bw):
    foot=points[(points[:,0]==2)|(points[:,0]==3)].astype(float)
    xyz=foot[:,1:4]
    force=foot[:,4]
    total=force.sum()
    height=np.average(xyz[:,2],weights=force)-com_height
    desired=height*horizontal_bw/total
    return redistribute(foot,desired)


def redistribute(foot,desired):
    foot=np.asarray(foot,dtype=float)
    force=foot[:,4];total=force.sum();left=foot[:,0]==2
    xy=foot[:,1:3];center=np.average(xy,axis=0,weights=force)
    fraction=.10/total
    verts=np.concatenate([((1-t)*xy[left,None,:]+t*xy[~left][None,:,:]).reshape(-1,2)
                          for t in (fraction,1-fraction)])
    feasible=nearest_hull(verts,center+desired)-center
    if np.linalg.norm(feasible)<1e-9:return np.zeros_like(force),desired,feasible
    # Keep both feet loaded. Among equivalent vertical-force solutions, minimize the load moved.
    n=len(force);eye=np.eye(n);z=np.zeros((1,n))
    eq=np.zeros((3,2*n));eq[0,:n]=1.;eq[1:,:n]=1000*(xy-center).T
    upper=np.vstack((np.c_[eye,-eye],np.c_[-eye,-eye],np.c_[-left.astype(float)[None,:],z],
                     np.c_[-(~left).astype(float)[None,:],z]))
    result=linprog(np.r_[np.zeros(n),np.ones(n)],A_ub=upper,b_ub=np.r_[force,-force,-.1,-.1],
                   A_eq=eq,b_eq=np.r_[total,1000*total*feasible],bounds=(0,None),method="highs-ds")
    if not result.success:raise ValueError(result.message)
    delta=result.x[:n]-force
    np.testing.assert_allclose(delta.sum(),0,atol=1e-7)
    np.testing.assert_allclose(delta@(xy-center),total*feasible,atol=1e-8)
    return delta,desired,feasible
