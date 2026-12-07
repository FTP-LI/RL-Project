"""Separate the right foot's vertical-force pitch impulse into load and contact-position terms."""
import csv
import json
from pathlib import Path
import numpy as np
from classify_online_roll_failures import ROOT,checked
from roll_metrics import rotation

SOURCE="getup-standing-yaw-wrench"
OUT=ROOT/"records/reports/getup-standing-rotation-axes"


def packet(z,aligned,w):
    mask=np.isin(z["control"],[int(row["control"]) for row in aligned])
    j=z["worlds"].tolist().index(w)
    q=z["qpos"][mask,j];axis=rotation(q[0,3:7])[:2,0]
    axis/=np.linalg.norm(axis)
    c=z["contacts"][mask,j].astype(float)
    valid=(np.arange(c.shape[1])[None,:]<z["count"][mask,j,None]) & (c[:,:,0]==3)
    fz=(valid*c[:,:,6]).sum(1)
    relative=c[:,:,1:3]-z["com"][mask,j,None,:2]
    moment=-((relative@axis)*valid*c[:,:,6]).sum(1)
    lever=np.divide(moment,fz,out=np.zeros_like(moment),where=fz>1e-9)
    return fz,lever,moment,z["dt"][mask,j]


def main():
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_standing_yaw_wrench"]
    path=checked(ROOT/node["collection"],node["collection_sha256"])
    branch=json.loads(path.read_bytes())["branches"]
    with (ROOT/"records/reports"/SOURCE/"matched-before-miss.csv").open() as f:events=list(csv.DictReader(f))
    with (OUT/"pitch-ground-impulses.csv").open() as f:
        totals={(r["role"],int(r["reference"]),int(r["world"])):float(r["vertical_force_mNms"]) for r in csv.DictReader(f) if r["group"]=="right"}
    lines=[];summary=[]
    for arm,br in branch.items():
        if "standing_wrench_sha256" not in br:continue
        with np.load(checked(path.parent/arm/"standing-wrench.npz",br["standing_wrench_sha256"])) as data:
            z=dict(data)
        for ref in (176,677):
            subsets={w:[r for r in events if r["role"]==arm and int(r["reference"])==ref and int(r["peer"])==w] for w in (ref,404,428)}
            a,x,m,dt=packet(z,subsets[ref],ref)
            for w in (404,428):
                if len(subsets[w])!=5 or not int(subsets[w][0]["complete"]):continue
                b,y,n,other_dt=packet(z,subsets[w],w)
                np.testing.assert_allclose(dt,other_dt,atol=2e-6)
                # Compare *impulses*, including the measured duration of each physics solve.
                A=a*dt;B=b*other_dt;both=(a>1e-9)&(b>1e-9)
                pos=np.where(both,(x-y)*(A+B)/2,0)*1000
                load=np.where(both,(A-B)*(x+y)/2,0)*1000
                unmatched=np.where(both,0,x*A-y*B)*1000
                diff=1000*(m*dt-n*other_dt)
                np.testing.assert_allclose(pos+load+unmatched,diff,atol=1e-7)
                np.testing.assert_allclose(diff.sum(),totals[arm,ref,ref]-totals[arm,ref,w],atol=2e-5)
                for i in range(len(a)):
                    lines.append(dict(role=arm,reference=ref,peer=w,relative_end_ms=-100+4*(i+1),
                                      miss_right_fz_N=a[i],peer_right_fz_N=b[i],miss_rear_lever_mm=x[i]*1000 if a[i]>1e-9 else "",
                                      peer_rear_lever_mm=y[i]*1000 if b[i]>1e-9 else "",
                                      lever_mNms=pos[i],load_mNms=load[i],unmatched_mNms=unmatched[i],total_mNms=diff[i]))
                summary.append(dict(role=arm,reference=ref,peer=w,shared_loaded=int(both.sum()),lever_mNms=pos.sum(),
                                    load_mNms=load.sum(),unmatched_mNms=unmatched.sum(),total_mNms=diff.sum()))
    for name,data in (("right-foot-lever.csv",lines),("right-foot-lever-summary.csv",summary)):
        with (OUT/name).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
    for r in summary:print(r)


if __name__=="__main__":main()
