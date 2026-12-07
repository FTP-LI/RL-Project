"""Check geometrical compensation against the actual brake packets in the measured trials."""
import argparse
import csv
import mujoco
import numpy as np
from review_outward_force import OUT, ROOT, geometry, read, direction
from getup_braking_moment import balance


def screen(path,model):
    case=read(path);folder=path.parent;fork=case["fork_control"]
    with np.load(folder/"outward-force.npz") as z:q=z["qpos"];a=z["measurements"];events=z["changes"]
    with np.load(folder/"outward-force-ground.npz") as z:off=z["offsets"];pts=z["points"];v=z["qvel"]
    d=mujoco.MjData(model);root=model.body("robot/trunk_base").id
    rows=[]
    for event in events:
        k=int(event[0]);start=np.flatnonzero(a[:,0]==k)[0];i=(k-fork)*5-1
        d.qpos[:]=q[start-1]
        if i<0:
            mujoco.mj_differentiatePos(model,d.qvel,.004,q[start-2],q[start-1])
            foot=np.load(folder/"fork-points.npy")
        else:
            d.qvel[:]=v[i];foot=pts[off[i]:off[i+1]]
            foot=foot[(foot[:,0]==2)|(foot[:,0]==3)]
        mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
        axis=direction(model,d,root)
        if axis is None:continue
        delta,desired,feasible=balance(foot,d.subtree_com[root,2],-event[3]*axis)
        changed=foot[:,4]+delta
        rows.append(dict(world=case["world"],control=k,velocity_source="estimated" if i<0 else "measured",
            requested_pressure_shift_mm=1000*np.linalg.norm(desired),achievable_pressure_shift_mm=1000*np.linalg.norm(feasible),
            residual_shift_mm=1000*np.linalg.norm(desired-feasible),vertical_bw_redistributed=.5*abs(delta).sum(),
            left_after_bw=changed[foot[:,0]==2].sum(),right_after_bw=changed[foot[:,0]==3].sum()))
    return rows


def main(partial):
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    model=geometry.Scene(geometry.configured(read(ROOT/node["protocol"],node["protocol_sha256"])).scene,device="cpu").compile()
    paths=sorted(OUT.glob("seed-*/receipt.json"))
    if not partial and len(paths)!=6:raise ValueError("Expected six releases")
    rows=[r for path in paths for r in screen(path,model)]
    if rows:
        with (OUT/("moment-authority-partial.csv" if partial else "moment-authority.csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(len(rows),"actual brake packets;",sum(r["residual_shift_mm"]<.05 for r in rows),"within 0.05mm")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");main(p.parse_args().partial)
