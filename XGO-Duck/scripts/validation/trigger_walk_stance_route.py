"""Shared, simulation-only hip offset for development-route replays. Units are radians."""
import numpy as np

def trigger(onset,k,quaternion,contact,omega_y,rolling):
    # Use the preceding physical frame. Trigger once per episode, never read scores or scenario IDs.
    if 650<=k<660:
        _,x,y,_=quaternion.T
        upright=1-2*(x*x+y*y)>=np.cos(np.deg2rad(15))
        matched=contact.all(axis=1)&upright&(omega_y>0)&rolling
        onset[matched&(onset<0)]=k
    use=(onset>=0)&(k-onset<5)&rolling
    magnitude=np.where(onset[use]==650,.30,.15).astype(np.float32)
    return use,np.array([-1,1],np.float32)*magnitude[:,None]
