"""Compare COM speed at independently identifiable double-support events in all 25 training traces."""
import csv
import mujoco
import numpy as np
from screen_training_support_edge import BANK,ROOT,read,geometry,ForwardSupportFeedback
from review_native_stand_transfer import OUT


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    addr=np.array([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names])
    kin=ForwardSupportFeedback(m,addr,names);d=kin.data
    rows=[]
    with (BANK/"coverage.csv").open() as stream:
        for case in csv.DictReader(stream):
            seed,world=case["seed"],case["world"]
            with np.load(BANK/f"seed-{seed}"/f"world-{world}.npz") as archive:
                a,q=archive["measurements"],archive["qpos"]
            upright=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
            ends=np.flatnonzero(np.convolve(upright.astype(int),np.ones(5,int),"valid")==5)+4
            row=dict(seed=seed,world=world,ending_ms=case["slow_support_ms"],first_supported_control="",
                     speed_at_confirmed_support_m_s="",speed_40ms_later_m_s="")
            if len(ends):
                i=ends[0];row["first_supported_control"]=int(a[i,0])
                for off,key in ((0,"speed_at_confirmed_support_m_s"),(10,"speed_40ms_later_m_s")):
                    j=i+off
                    if j>=len(q):continue
                    d.qpos[:]=q[j];mujoco.mj_differentiatePos(m,d.qvel,.004,q[j-1],q[j])
                    mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
                    axis=d.xmat[kin.root].reshape(3,3)[:2,0]
                    row[key]=float(d.subtree_linvel[kin.root,:2]@axis/np.linalg.norm(axis))
            rows.append(row)
    with (OUT/"first-support-speed-25.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
