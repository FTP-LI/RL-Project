"""Read movement in fixed world coordinates and relative to the moving COM at each foot sample."""
import argparse,csv,json
import mujoco
import numpy as np
from review_native_stand_transfer import CASES,OUT,ROOT
from screen_training_support_edge import geometry,read


def main(official=False,available=False,runtime=False,moving_edge=False,zero_speed=False):
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    body=model.body("robot/trunk_base").id
    feet=[]
    for side in ("left","right"):
        g=model.geom("robot/"+side+"_foot_collision").id;mesh=model.geom_dataid[g];a=model.mesh_vertadr[mesh]
        feet.append((g,model.mesh_vert[a:a+model.mesh_vertnum[mesh]].copy()))
    out=OUT.with_name("getup-official-capture-step" if official else "getup-capture-step-training")
    rows=[]
    if runtime:out=out.with_name("getup-runtime-capture-step")
    if moving_edge:out=out.with_name("getup-moving-edge-capture")
    if zero_speed:out=out.with_name("getup-walk-zero-request")
    for seed,world in CASES:
        folder=out/f"seed-{seed}-world-{world}"
        if available and not (folder/"receipt.json").exists():continue
        info=json.loads((folder/"receipt.json").read_bytes())
        k=info["capture_request"]["start"]
        if moving_edge:k=info["fork_control"] if any(r["start"] is not None for r in info["capture_request_by_role"].values()) else None
        if k is None:continue
        for role in info["arms"]:
            with np.load(folder/(role+".npz")) as z:
                a=z["measurements"];q=z["qpos"]
            first=int(np.flatnonzero(a[:,0]==k)[0])
            d.qpos[:]=q[first-1];mujoco.mj_forward(model,d)
            f=d.xmat[body].reshape(3,3)[:2,0].copy();f/=np.linalg.norm(f)
            com0=d.subtree_com[body,:2]@f
            anchors=[d.geom_xpos[g,:2]@f for g,_ in feet]
            for i in range(first-1,min(first+250,len(q))):
                d.qpos[:]=q[i];mujoco.mj_forward(model,d)
                com=(d.subtree_com[body,:2]@f-com0)*1000
                r=dict(seed=seed,world=world,role=role,ms=4*(i-first+1),com_forward_mm=com,
                       head_bw=a[i,2],left_bw=a[i,3],right_bw=a[i,4],tilt_deg=a[i,6])
                for j,(g,verts) in enumerate(feet):
                    side=("left","right")[j]
                    forward=(d.geom_xpos[g,:2]@f-anchors[j])*1000
                    r[side+"_forward_mm"]=forward
                    r[side+"_relative_com_mm"]=forward-com
                    r[side+"_floor_mm"]=(verts@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])[:,2].min()*1000
                rows.append(r)
    name="foot-motion-partial.csv" if available else "foot-motion.csv"
    with (out/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(name,len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--official",action="store_true");p.add_argument("--available",action="store_true")
    p.add_argument("--runtime",action="store_true")
    p.add_argument("--moving-edge",action="store_true");p.add_argument("--zero-speed",action="store_true");args=p.parse_args();main(args.official,args.available,args.runtime,args.moving_edge,args.zero_speed)
