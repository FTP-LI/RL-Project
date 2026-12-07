"""Track what a delivered neck-target reduction does to measured neck angle, COM velocity and support."""
import argparse
import csv
import mujoco
import numpy as np
from review_native_stand_transfer import CASES, OUT, ROOT
from screen_training_support_edge import geometry,read


def main(available,exact=False):
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    d=mujoco.MjData(m);body=m.body("robot/trunk_base").id
    joint=m.joint("robot/neck_pitch").id;idx=cfg["walking"]["joint_names"].index("neck_pitch")
    out=OUT.with_name("getup-neck-event-replay" if exact else "getup-supported-neck-slew-training")
    rows=[]
    for seed,world in (((1262,133),(1262,109)) if exact else CASES):
        case=out/f"seed-{seed}-world-{world}"
        if available and not (case/"receipt.json").exists():continue
        with np.load(case/"supported-neck-slew.npz") as z:
            changes=z["changes"]
        if not len(changes):continue
        control=int(changes[0,0])
        for role in ("original-a","original-b","supported-neck-slew"):
            with np.load(case/(role+".npz")) as z:
                samples=z["measurements"];poses=z["qpos"];targets=z["targets"]
            first=int(np.flatnonzero(samples[:,0]==control)[0])
            for i in range(first-1,min(first+125,len(samples))):
                d.qpos[:]=poses[i];mujoco.mj_differentiatePos(m,d.qvel,.004,poses[i-1],poses[i])
                mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
                f=d.xmat[body].reshape(3,3)[:,0].copy();f[2]=0;f/=np.linalg.norm(f)
                jac=np.zeros((3,m.nv));mujoco.mj_jacSubtreeCom(m,d,jac,body);dof=m.jnt_dofadr[joint]
                rows.append(dict(seed=seed,world=world,role=role,ms=(i-first+1)*4,
                                 neck_target_rad=targets[i//5,idx],neck_angle_rad=poses[i,m.jnt_qposadr[joint]],
                                 neck_speed_rad_s=d.qvel[dof],neck_forward_m_s=f@jac[:,dof]*d.qvel[dof],
                                 com_forward_m_s=f@d.subtree_linvel[body],head_bw=samples[i,2],left_bw=samples[i,3],right_bw=samples[i,4]))
    name="partial-response.csv" if available else "neck-response.csv"
    with (out/name).open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(name, len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--available",action="store_true");p.add_argument("--exact",action="store_true")
    args=p.parse_args();main(args.available,args.exact)
