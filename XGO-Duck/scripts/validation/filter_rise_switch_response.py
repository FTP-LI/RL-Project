"""Causal gain on the existing selective prediction. No access to dynamics truth or identifiers."""
import numpy as np
from filter_rise_gyro_fork import selective

NOISE=.06
def margin(samples):
    d=np.diff(np.asarray(samples)[:,:3].astype(float),axis=0)
    return float(np.where(d[0]*d[1]>0,abs(d).min(0),0).max()-2*NOISE)

def gradual(samples,ages):
    old=samples[-1]
    full,on=selective(samples,ages)
    if not on:return old.copy(),False,0.
    # A noise-sized transition prevents a single borderline increment
    # from switching the entire correction on or off.
    gain=min(1.,max(0.,margin(samples)/NOISE))
    if gain==1:return full,True,gain
    if not gain:return old.copy(),False,0.
    x=old.copy()
    x[:6]+=np.float32(gain)*(full[:6]-old[:6])
    def turn(z):return np.sign(np.cross(z[3:6],z[:3])[2])
    if turn(x)*turn(old)<=0:return old.copy(),False,0.
    return x,True,gain
