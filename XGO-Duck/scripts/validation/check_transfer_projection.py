"""Compare attainable 2D pressure error for the first scalar shift and its orthogonal projection on the foot-COP line."""
import argparse,csv
import numpy as np
import mujoco
from screen_training_support_edge import ROOT,read,geometry

OUT=ROOT/"records/reports/getup-pressure-share"


def main(partial=False):
    cfgref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/cfgref["protocol"],cfgref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(m);root=m.body("robot/trunk_base").id
    rows=[]
    cases=sorted(OUT.glob("seed-*/receipt.json"))
    if not partial:assert len(cases)==6
    for p in cases:
        info=read(p)
        with np.load(p.parent/"pressure-share.npz") as z:a=z["measurements"];q=z["qpos"];changes=z["changes"]
        if not len(changes):continue
        with np.load(p.parent/"pressure-share-solved-points.npz") as z:data=z["points"];offset=z["offsets"]
        fork=info["fork_control"];start=np.flatnonzero(a[:,0]==fork)[0]
        for cmd,_,sid,logged,missing,_ in changes:
            i=start+int(cmd-fork)*5-1;j=i-start
            points=np.load(p.parent/"fork-points.npy") if j<0 else data[offset[j]:offset[j+1]]
            centers=[];loads=[]
            for kind in (2,3):
                ps=points[points[:,0]==kind];loads.append(float(ps[:,4].sum()));centers.append(np.average(ps[:,1:3],weights=ps[:,4],axis=0))
            d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i])
            mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            f=d.xmat[root].reshape(3,3)[:2,0].copy();f/=np.linalg.norm(f);side=np.array([-f[1],f[0]])
            c=d.subtree_com[root];capture=c[:2]+d.subtree_linvel[root,:2]*np.sqrt(c[2]/abs(m.opt.gravity[2]))
            front=int(sid);vec=centers[front]-centers[1-front];cop=np.average(centers,weights=loads,axis=0)
            err=capture-cop
            shift2=float(np.clip(sum(loads)*np.dot(err,vec)/np.dot(vec,vec),0.,logged))
            e1=err-logged*vec/sum(loads);e2=err-shift2*vec/sum(loads)
            assert np.linalg.norm(e2)<=min(np.linalg.norm(err),np.linalg.norm(e1))+1e-7
            rows.append(dict(seed=info["seed"],world=info["world"],control=int(cmd),front_foot=("left","right")[front],
                requested_bw=logged,projected_bw=shift2,gap_before_mm=1000*np.linalg.norm(err),
                predicted_1d_gap_mm=1000*np.linalg.norm(e1),predicted_2d_gap_mm=1000*np.linalg.norm(e2),
                predicted_1d_side_mm=1000*side@e1,predicted_2d_side_mm=1000*side@e2))
    if rows:
        with (OUT/("two-axis-projection"+("-partial" if partial else "")+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print([r for i,r in enumerate(rows) if i==0 or rows[i-1]["world"]!=r["world"]])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");main(p.parse_args().partial)
