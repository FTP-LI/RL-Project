"""Measure balance around scene 133's first qualifying forward landing, aligned to the common request."""
import argparse,csv
import numpy as np
import mujoco
from review_native_stand_transfer import OUT,ROOT
from screen_training_support_edge import geometry,read,ForwardSupportFeedback


def main(runtime=False,moving_edge=False,zero_speed=False):
    folder=OUT.with_name("getup-runtime-capture-step" if runtime else "getup-official-capture-step")
    if moving_edge:folder=folder.with_name("getup-moving-edge-capture")
    if zero_speed:folder=folder.with_name("getup-walk-zero-request")
    case=folder/"seed-1262-world-133"
    info=read(case/"receipt.json")
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    kin=ForwardSupportFeedback(m,np.array([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names]),names)
    d=kin.data
    rows=[]
    for role in info["arms"]:
        with np.load(case/(role+".npz")) as z:q=z["qpos"];a=z["measurements"]
        k=info["fork_control"] if moving_edge else info["capture_request"]["start"]
        first=int(np.flatnonzero(a[:,0]==k)[0])
        d.qpos[:]=q[first-1];mujoco.mj_forward(m,d)
        forward=d.xmat[kin.root].reshape(3,3)[:,0].copy();forward[2]=0;forward/=np.linalg.norm(forward)
        for i in range(first-1,min(len(q),first+150)):
            d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i])
            mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            com=d.subtree_com[kin.root];velocity=float(d.subtree_linvel[kin.root]@forward)
            vertices=[]
            for force,mesh,g in zip(a[i,3:5],kin.vertices,kin.geoms):
                if force<.01:continue
                p=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                vertices.extend(p[p[:,2]<=.001]@forward)
            margin=float(max(vertices)-com@forward) if vertices else None
            horizon=np.sqrt(com[2]/abs(m.opt.gravity[2]))
            rows.append(dict(role=role,ms=4*(i-first+1),head_bw=a[i,2],left_bw=a[i,3],right_bw=a[i,4],
                tilt_deg=a[i,6],forward_com_m_s=velocity,
                com_to_front_margin_mm=margin*1000 if margin is not None else "",
                projected_margin_mm=(margin-velocity*horizon)*1000 if margin is not None else ""))
    with (folder/"scene133-landing-balance.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--runtime",action="store_true");p.add_argument("--moving-edge",action="store_true");p.add_argument("--zero-speed",action="store_true");main(**vars(p.parse_args()))
