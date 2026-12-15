"""Apply the same gyro damping when only the angular rate is delayed."""
import numpy as np
from filter_rise_prediction_axes import correct


def selective(samples,ages):
    if len(samples)!=3 or ages is None or len(ages)!=3 or tuple(ages[-1])!=(1,0):
        return correct(samples,ages)
    obs=samples[-1]
    if any(age[0]!=1 for age in ages):return obs.copy(),False
    delta=np.diff(np.asarray(samples)[:,:3].astype(float),axis=0)
    if not np.any((np.min(abs(delta),axis=0)>.12)&(delta[0]*delta[1]>0)):
        return obs.copy(),False
    # Gravity is already current. Use it unchanged for both direction checks.
    full=obs.copy();full[:3]+=obs[:3]-samples[-2][:3]
    half=obs.copy();half[:3]+=.5*(obs[:3]-samples[-2][:3])
    def side(x):return np.sign(np.cross(x[3:6],x[:3])[2])
    if min(side(full)*side(obs),side(half)*side(obs))<=0:return obs.copy(),False
    return half,True
