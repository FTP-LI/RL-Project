"""Check actual motor command authority before proposing a first-supported neck speed change."""
import csv
import numpy as np
import mujoco
from review_native_stand_transfer import ROOT, OUT, CASES
from screen_training_support_edge import geometry,read


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    d=mujoco.MjData(m);root=m.body("robot/trunk_base").id
    idx=cfg["walking"]["joint_names"].index("neck_pitch");dof=m.jnt_dofadr[m.joint("robot/neck_pitch").id]
    rows=[]
    for seed,world in CASES:
        folder=OUT/f"seed-{seed}-world-{world}"
        with np.load(folder/"transfer.npz") as z:
            a=z["measurements"];q=z["qpos"];k=z["control"];alpha=z["alpha"]
            disp=z["delivered"][:,idx]-z["previous"][:,idx];loads=z["loads"];vneck=z["actual_speed"][:,idx]
        bearing=0;outward=0;events=[]
        for t in np.flatnonzero((k>=300)&(alpha==0)):
            if min(loads[t,1:])<.10 or loads[t,0]>.01:continue
            j=int(np.flatnonzero(a[:,0]==k[t])[0])-1
            if a[j,7]>15 or abs(a[j,6]-.139158)>.02:continue
            bearing+=1;d.qpos[:]=q[j];mujoco.mj_differentiatePos(m,d.qvel,.004,q[j-1],q[j])
            mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            f=d.xmat[root].reshape(3,3)[:,0].copy();f[2]=0;f/=np.linalg.norm(f)
            jac=np.zeros((3,m.nv));mujoco.mj_jacSubtreeCom(m,d,jac,root)
            if f@d.subtree_linvel[root]<=0 or f@jac[:,dof]*vneck[t]<=0:continue
            outward+=1
            if vneck[t]*disp[t]>0 and abs(disp[t])>.02003:
                events.append((k[t],disp[t]))
        rows.append(dict(seed=seed,world=world,bearing=bearing,moving_forward_with_neck=outward,
                         changeable=len(events),first_control=events[0][0] if events else "",
                         first_delivered_delta_rad=events[0][1] if events else ""))
    with (OUT/"pre-stand-neck-authority.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows)


if __name__=="__main__":main()
