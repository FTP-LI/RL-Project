"""Read the three arms from one physical standing-handoff snapshot on a common heading."""
import argparse
import csv
import numpy as np
import mujoco
from review_ground_reaction import ROOT, geometry, read

OUT = ROOT/"records/reports/getup-path-window"


def collect(path, model):
    receipt=read(path)
    folder=path.parent
    k=receipt["fork_control"]
    assert receipt["standing_controls"]["original-a"]==receipt["standing_controls"]["original-b"]==k
    later=receipt["standing_controls"]["path-window"]
    assert later is None or later>=k+30
    root=model.body("robot/trunk_base").id
    d=mujoco.MjData(model)
    rows=[]
    for role in ("original-a","original-b","path-window"):
        with np.load(folder/(role+".npz")) as z:
            q=z["qpos"];a=z["measurements"];command=z["targets"]
        if role=="original-a":
            orig=command.copy()
            d.qpos[:]=q[0];mujoco.mj_forward(model,d)
            axis=d.xmat[root].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
        first_target_gap=float(np.max(abs(command[0]-orig[0])))
        with np.load(folder/(role+"-ground.npz")) as z:
            points=z["points"];offsets=z["offsets"];v=z["qvel"]
            np.testing.assert_array_equal(z["control"],a[:,0])
        if role=="original-b":np.testing.assert_allclose(command[0],orig[0],atol=2e-5,rtol=0)
        impulses=np.zeros(4)
        for i in range(min(len(q),200)):
            frame=points[offsets[i]:offsets[i+1]]
            if i:
                np.add.at(impulses,frame[:,0].astype(int),(frame[:,5:7]@axis)*.004*abs(model.opt.gravity[2]))
            d.qpos[:]=q[i];d.qvel[:]=v[i];mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
            velocity=d.subtree_linvel[root,:2]
            if i==0:initial_speed=float(velocity@axis)
            rows.append(dict(seed=receipt["seed"],world=receipt["world"],role=role,ms=(i+1)*4,
                fork=k,standing=receipt["standing_controls"][role],first_target_gap_rad=first_target_gap,
                forward_m_s=velocity@axis,lateral_m_s=velocity@[-axis[1],axis[0]],tilt_deg=a[i,6],
                left_bw=a[i,3],right_bw=a[i,4],head_bw=a[i,2],forward_delta_from_4ms=velocity@axis-initial_speed,
                contacts_delta_from_4ms=impulses.sum(),left_delta_from_4ms=impulses[2],right_delta_from_4ms=impulses[3]))
    return rows


def main(partial):
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    model=geometry.Scene(geometry.configured(read(ROOT/node["protocol"],node["protocol_sha256"])).scene,device="cpu").compile()
    cases=sorted(OUT.glob("seed-*/receipt.json"))
    if not partial and len(cases)!=6:raise ValueError("Six completed releases required")
    rows=[r for path in cases for r in collect(path,model)]
    if rows:
        with (OUT/("handoff-partial.csv" if partial else "handoff.csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(len(cases),"releases;",len(rows),"aligned measurements")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--partial",action="store_true")
    main(parser.parse_args().partial)
