"""Resolve tipping impulse about the COM into vertical loading and horizontal ground reactions."""
import argparse
import csv
import numpy as np
import mujoco
from review_outward_force import OUT,ROOT,direction,geometry,read


def collect(path,model,candidate="outward-force"):
    folder=path.parent;case=read(path);k=case["fork_control"]
    with np.load(folder/(candidate+".npz")) as z:active=bool(len(z["changes"]))
    if candidate=="braking-moment":
        with np.load(folder/"original-a.npz") as z:active=active or bool(len(z["changes"]))
    if not active:return []
    d=mujoco.MjData(model);root=model.body("robot/trunk_base").id
    mass=model.body_subtreemass[root];weight=mass*abs(model.opt.gravity[2])
    rows=[]
    for role in ("original-a","original-b",candidate):
        with np.load(folder/(role+".npz")) as z:q=z["qpos"];a=z["measurements"]
        start=int(np.flatnonzero(a[:,0]==k)[0])
        with np.load(folder/(role+"-ground.npz")) as z:p=z["points"];off=z["offsets"];v=z["qvel"]
        if role=="original-a":
            d.qpos[:]=q[start];d.qvel[:]=v[0];mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
            forward=direction(model,d,root)
            if forward is None and start>=2:
                d.qpos[:]=q[start-1];mujoco.mj_differentiatePos(model,d.qvel,.004,q[start-2],q[start-1])
                mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d);forward=direction(model,d,root)
            if forward is None:return []
            vectors=np.array([forward,[-forward[1],forward[0]]])
        terms=np.zeros((2,4,2))
        for i in range(min(151,len(v))):
            d.qpos[:]=q[start+i];d.qvel[:]=v[i];mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
            com=d.subtree_com[root].copy()
            up=d.xmat[root].reshape(3,3)[:,2]
            axes=np.stack((-vectors[:,1],vectors[:,0]),axis=1)
            momentum=axes@d.subtree_angmom[root,:2]
            if i==0:
                origin=momentum.copy()
            else:
                frame=p[off[i]:off[i+1]]
                if len(frame):
                    r=frame[:,1:4]-prev_com
                    F=weight*frame[:,5:8]
                    for n,vec in enumerate(vectors):
                        # Projection of r cross F on z cross vec. Forces use the preceding physical state.
                        tangent=r[:,2]*(F[:,:2]@vec)
                        normal=-(r[:,:2]@vec)*F[:,2]
                        np.add.at(terms[n,:,0],frame[:,0].astype(int),.004*tangent)
                        np.add.at(terms[n,:,1],frame[:,0].astype(int),.004*normal)
            prev_com=com
            for n,axis in enumerate(("outward","transverse")):
                per=terms[n]
                observed=momentum[n]-origin[n]
                rows.append(dict(world=case["world"],role=role,axis=axis,ms=4*(i+1),
                    lean_deg=np.degrees(np.arctan2(up[:2]@vectors[n],up[2])),
                    momentum_kg_m2_s=momentum[n],momentum_change_Nms=observed,tangent_Nms=per[:,0].sum(),
                    normal_Nms=per[:,1].sum(),left_tangent_Nms=per[2,0],right_tangent_Nms=per[3,0],
                    left_normal_Nms=per[2,1],right_normal_Nms=per[3,1],residual_Nms=observed-per.sum()))
    return rows


def main(partial,counter_moment=False):
    folder=OUT.with_name("getup-braking-moment") if counter_moment else OUT
    candidate="braking-moment" if counter_moment else "outward-force"
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    model=geometry.Scene(geometry.configured(read(ROOT/node["protocol"],node["protocol_sha256"])).scene,device="cpu").compile()
    cases=sorted(folder.glob("seed-*/receipt.json"))
    if not partial and len(cases)!=6:raise ValueError("Expected six cases")
    rows=[r for path in cases for r in collect(path,model,candidate)]
    if rows:
        with (folder/("tipping-impulse-partial.csv" if partial else "tipping-impulse.csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        print(len(rows),"rows; largest absolute residual",max(abs(r["residual_Nms"]) for r in rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--partial",action="store_true");parser.add_argument("--counter-moment",action="store_true");main(**vars(parser.parse_args()))
