"""Causal transport of observed gravity to the latest IMU frame."""
import numpy as np


def vertical_from_five(samples):
    """Read five consecutive 20ms samples, oldest first, in gyro/gravity order."""
    z=np.asarray(samples,dtype=float)
    if z.shape!=(5,6) or not np.isfinite(z).all():
        raise ValueError('Expected five finite gyro and gravity readings')
    mag=np.linalg.norm(z[:,3:],axis=-1,keepdims=True)
    if mag.min()<1e-8:
        raise ValueError('Missing gravity direction')
    vertical=-z[:,3:]/mag
    for j in range(1,5):
        # The trunk rotates, so a fixed world direction rotates oppositely in trunk coordinates.
        delta=-.01*(z[j-1,:3]+z[j,:3])
        angle=np.linalg.norm(delta)
        cross=np.cross(delta,vertical[:j])
        vertical[:j]+=np.sinc(angle/np.pi)*cross+.5*np.sinc(angle/(2*np.pi))**2*np.cross(delta,cross)
    mean=vertical.mean(0)
    if np.linalg.norm(mean)<1e-8:
        raise ValueError('Ambiguous gravity direction')
    return mean/np.linalg.norm(mean)
