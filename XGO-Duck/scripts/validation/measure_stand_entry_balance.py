"""Compare the whole-body COM trajectory against the front and rear edges of loaded feet."""
import csv
import json
import mujoco
import numpy as np
from getup_forward_support_feedback import ForwardSupportFeedback
from review_native_stand_transfer import CASES, OUT, ROOT
from screen_getup_terminal_height_reserve import geometry


def main():
    cfg=json.loads((ROOT/"configs/experiments/getup_dwell_timing.json").read_bytes())
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    addr=np.array([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names])
    kin=ForwardSupportFeedback(m,addr,names)
    d=kin.data
    rows=[]
    for seed,world in CASES:
        folder=OUT/f"seed-{seed}-world-{world}"
        entry=json.loads((folder/"receipt.json").read_bytes())["standing_control"]
        with np.load(folder/"transfer.npz") as z:
            poses=z["qpos"]; samples=z["measurements"]
        # First stored physics state is after one 4ms step of its control.
        first=int(np.flatnonzero(samples[:,0]==entry)[0])
        for i in range(first-51,first+100):
            q=poses[i]
            mujoco.mj_differentiatePos(m,d.qvel,.004,poses[i-1],q)
            d.qpos[:]=q
            mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            f=d.xmat[kin.root].reshape(3,3)[:2,0].copy()
            f/=np.linalg.norm(f)
            c=d.subtree_com[kin.root];speed=d.subtree_linvel[kin.root,:2]@f
            predicted=c[:2]@f+speed*np.sqrt(c[2]/abs(m.opt.gravity[2]))
            points=[]
            for force,mesh,g in zip(samples[i,4:6],kin.vertices,kin.geoms):
                if force<.01:continue
                p=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                points.extend(p[p[:,2]<=.001,:2]@f)
            rows.append(dict(seed=seed,world=world,ms=(i-first+1)*4,head_bw=samples[i,3],
                left_bw=samples[i,4],right_bw=samples[i,5],forward_com_speed_m_s=float(speed),
                static_forward_margin_mm=(max(points)-c[:2]@f)*1000 if points else "",
                projected_forward_margin_mm=(max(points)-predicted)*1000 if points else "",
                projected_rear_margin_mm=(predicted-min(points))*1000 if points else ""))
    with (OUT/"stand-entry-balance.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
