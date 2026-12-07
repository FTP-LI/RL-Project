"""Screen causal brake opportunities per control packet from native measured ground forces."""
import argparse
import csv
import mujoco
import numpy as np
from review_ground_reaction import OUT, ROOT, geometry, read


def packets(path, model):
    with np.load(path.parent/"solved-points.npz") as z:
        points, offsets, controls, vel = (z[k] for k in ("points","offsets","control","qvel"))
    with np.load(path.parent/"transfer.npz") as z:
        q = z["qpos"][z["measurements"][:,0] >= 300]
    receipt = read(path)
    root = model.body("robot/trunk_base").id
    d = mujoco.MjData(model)
    previous_head = None
    history = []
    output = []
    dt = .004
    gravity = abs(model.opt.gravity[2])
    for j, k in enumerate(controls):
        p = points[offsets[j]:offsets[j+1]]
        head = np.sum(p[p[:,0]==1,4]) > .01
        if head:
            previous_head = j
        feet = [p[p[:,0]==i] for i in (2,3)]
        load = np.array([fp[:,4].sum() for fp in feet])
        history.append(p[:,5:7].sum(axis=0))
        if j%5 != 4 or previous_head is None or previous_head == j or j-previous_head>50 or min(load)<.10:
            continue
        d.qpos[:] = q[j]
        d.qvel[:] = vel[j]
        mujoco.mj_forward(model,d)
        mujoco.mj_subtreeVel(model,d)
        forward = d.xmat[root].reshape(3,3)[:2,0].copy()
        forward /= np.linalg.norm(forward)
        velocity = float(d.subtree_linvel[root,:2] @ forward)
        push = float(np.sum(history[-5:],axis=0) @ forward * dt * gravity)
        support = np.concatenate(feet)
        cop = np.average(support[:,1:3],axis=0,weights=support[:,4])
        com = d.subtree_com[root]
        lead = (com[:2]-cop) @ forward + velocity*np.sqrt(com[2]/gravity)
        output.append(dict(world=receipt["world"],seed=receipt["seed"],role=path.parents[1].name,
                           next_control=k+1,ms_since_latest_head=4*(j-previous_head),
                           standing_delta_controls=int(k)+1-receipt["standing_control"],speed_m_s=velocity,
                           previous_20ms_forward_impulse_per_mass=push,forward_capture_ahead_of_cop_mm=1000*lead,
                           left_bw=load[0],right_bw=load[1],eligible=int(velocity>0 and push>0 and lead>.002)))
    return output


def main(partial):
    node = read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    model = geometry.Scene(geometry.configured(read(ROOT/node["protocol"],node["protocol_sha256"])).scene,device="cpu").compile()
    receipts = sorted(OUT.glob("original-*/seed-*/receipt.json"))
    if not partial and len(receipts)!=8:
        raise ValueError("Expected eight recordings")
    rows = [r for path in receipts for r in packets(path,model)]
    if rows:
        with (OUT/("braking-screen-partial.csv" if partial else "braking-screen.csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for path in receipts:
        case=read(path);role=path.parents[1].name
        hits=[r for r in rows if r["world"]==case["world"] and r["role"]==role and r["eligible"]]
        print(role,case["world"],len(hits),[(r["next_control"],round(r["speed_m_s"],3)) for r in hits[:3]])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    main(parser.parse_args().partial)
