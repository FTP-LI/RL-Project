"""Align four bank trajectories on the start of their first 20 ms of head-free bilateral support."""
import csv
import json
from pathlib import Path
import numpy as np

folder=Path(__file__).resolve().parents[2]/"records/reports/getup-portable-entry-bank"
def first_run(mask,n):
    idx=np.flatnonzero(np.convolve(mask.astype(int),np.ones(n,dtype=int),"valid")==n)
    return int(idx[0]) if len(idx) else None

def read(seed,world):
    sub=folder/f"seed-{seed}"
    with np.load(sub/f"world-{world}.npz") as z:
        q=z["qpos"].astype(float);a=z["measurements"]
    quat=q[:,3:7]
    quat/=np.linalg.norm(quat,axis=1,keepdims=True)
    prev,next_=quat[:-1],quat[1:]
    scalar=(prev*next_).sum(axis=1)
    vector=prev[:,0,None]*next_[:,1:]-next_[:,0,None]*prev[:,1:]-np.cross(prev[:,1:],next_[:,1:])
    vector[scalar<0]*=-1
    mag=np.linalg.norm(vector,axis=1)
    angle=2*np.arctan2(mag,abs(scalar))
    omega=np.vstack((np.full((1,3),np.nan),vector*(angle/np.maximum(mag,1e-15)/.004)[:,None]))
    ok=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(axis=1)>=.1)
    zero=first_run(ok,5)
    assert zero is not None
    return a,omega,zero

rows=[];diag=[]
for seed,miss,hold in ((1262,47,109),(1263,174,121)):
    a,oa,ia=read(seed,miss);b,ob,ib=read(seed,hold)
    offsets=np.arange(-min(ia,ib,30),min(len(a)-ia,len(b)-ib,501))
    for i in offsets:
        xa,xb=a[ia+i],b[ib+i]
        rows.append(dict(seed=seed,relative_ms=4*i,brief_world=miss,held_world=hold,
            brief_control=int(xa[0]),held_control=int(xb[0]),brief_yaw_rad_s=oa[ia+i,2],held_yaw_rad_s=ob[ib+i,2],
            brief_left_bw=xa[4],held_left_bw=xb[4],brief_right_bw=xa[5],held_right_bw=xb[5],
            brief_head_bw=xa[3],held_head_bw=xb[3],brief_tilt_deg=xa[7],held_tilt_deg=xb[7]))
    iaidx=ia+offsets;ibidx=ib+offsets
    checks=dict(yaw_rate=(abs(oa[iaidx,2]-ob[ibidx,2]),.5),tilt=(abs(a[iaidx,7]-b[ibidx,7]),3.),
                left_foot=(abs(a[iaidx,4]-b[ibidx,4]),.15),right_foot=(abs(a[iaidx,5]-b[ibidx,5]),.15))
    onset={}
    for name,(diff,threshold) in checks.items():
        ix=first_run(diff>=threshold,5)
        onset[name]=None if ix is None else int(4*offsets[ix])
    diag.append(dict(seed=seed,brief_world=miss,held_world=hold,
        brief_zero_control=int(a[ia,0]),held_zero_control=int(b[ib,0]),window_start_ms=int(4*offsets[0]),
        first_sustained_difference_ms=onset))
with (folder/"aligned-support.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
(folder/"aligned-support.json").write_text(json.dumps(diag,indent=2))
print(diag)
