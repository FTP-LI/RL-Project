"""Measure COM-to-toe-gap sensitivity at the first anterior event of each training example."""
import csv
import mujoco
import numpy as np
from screen_training_support_edge import ROOT, BANK, OUT, read, geometry, ForwardSupportFeedback

def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    addr=np.asarray([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names])
    kin=ForwardSupportFeedback(m,addr,names);d=kin.data;rows=[]
    with (OUT/"training-support-edge.csv").open() as f:records=list(csv.DictReader(f))
    for r in records:
        if not r["first_two_forward_outside_control"]:continue
        seed,w=int(r["seed"]),int(r["world"]);control=int(r["first_two_forward_outside_control"])
        with np.load(BANK/f"seed-{seed}"/f"world-{w}.npz") as z:
            s=z["measurements"];q=z["qpos"]
        ok=(s[:,0]>=300)&(s[:,3]<=.01)&(s[:,4:6].min(1)>=.10)&(abs(s[:,6]-.139158)<=.02)&(s[:,7]<=15)
        start=int(np.flatnonzero(np.convolve(ok.astype(int),np.ones(5,int),"valid")==5)[0]+4)
        i=next(t for t in range(start,min(start+251,len(s)),5) if s[t,0]==control)
        d.qpos[:]=q[i];mujoco.mj_forward(m,d)
        forward=d.xmat[kin.root].reshape(3,3)[:2,0].copy();forward/=np.linalg.norm(forward)
        toes=[]
        for load,mesh,g in zip(s[i,4:6],kin.vertices,kin.geoms):
            if load<.01:continue
            cloud=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
            valid=np.flatnonzero(cloud[:,2]<=.001)
            if len(valid):
                toe=valid[np.argmax(cloud[valid,:2]@forward)]
                toes.append((cloud[toe,:2]@forward,mesh[toe],g))
        _,vertex,g=max(toes,key=lambda v:v[0])
        def gap(p):
            d.qpos[:]=p;mujoco.mj_forward(m,d)
            point=vertex@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
            return (d.subtree_com[kin.root,:2]-point[:2])@forward
        for name in ("hip_pitch","knee","ankle"):
            indices=addr[[names.index(side+"_"+name) for side in ("left","right")]]
            direction=np.zeros(m.nq);direction[indices]=.001
            deriv=(gap(q[i]+direction)-gap(q[i]-direction))/.002
            rows.append(dict(seed=seed,world=w,control=control,substep=int(s[i,1]),joint_pair=name,
                gap_sensitivity_mm_per_rad=1000*deriv,estimated_change_at_004rad_mm=40*deriv))
    with (OUT/"training-edge-joint-authority.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for name in ("hip_pitch","knee","ankle"):
        x=[r["gap_sensitivity_mm_per_rad"] for r in rows if r["joint_pair"]==name]
        print(name,len(x),np.round(np.percentile(x,[0,50,100]),2))
if __name__=="__main__":
    main()
