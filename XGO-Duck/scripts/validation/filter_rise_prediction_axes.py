"""A candidate for measured IMU observations. No access to future or simulator state."""
import numpy as np


def correct(samples,ages):
    """Oldest first. ages gives three [angular velocity, gravity] delays in control ticks."""
    assert len(samples)>0
    now=samples[-1]
    if len(samples)!=3 or ages is None or len(ages)!=3:
        return now.copy(),False
    if tuple(ages[-1])!=(1,1) or any(age[0]!=1 for age in ages):
        return now.copy(),False
    diff=np.diff(np.asarray(samples)[:,:3].astype(float),axis=0)
    if not np.any((np.min(abs(diff),axis=0)>.12)&(diff[0]*diff[1]>0)):
        return now.copy(),False
    # Keep the original gravity integration. Only attenuate the gyro increment
    # delivered to the policy because a change of acceleration can cause overshoot.
    y=now.copy()
    inc=now[:3]-samples[-2][:3]
    y[:3]+=inc
    dr=-.01*(y[:3].astype(float)+now[:3])
    mag=np.linalg.norm(dr)
    cross=np.cross(dr,now[3:6])
    y[3:6]+=np.sinc(mag/np.pi)*cross+.5*np.sinc(mag/(2*np.pi))**2*np.cross(dr,cross)
    def side(x):return np.sign(np.cross(x[3:6],x[:3])[2])
    orig=side(now)
    if orig*side(y)<=0:return now.copy(),False
    y[:3]=now[:3]+.5*inc
    if orig*side(y)<=0:return now.copy(),False
    return y,True
