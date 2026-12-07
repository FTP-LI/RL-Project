"""Measure static balance and velocity-adjusted support at each observed standing handoff."""
import csv
import json
import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from screen_getup_terminal_height_reserve import ROOT, checked, geometry, balance, write_rows


def main():
    report=ROOT/"records/reports/getup-upright-transfer"
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_upright_transfer"]
    src=checked(ROOT/node["collection"],node["collection_sha256"]);raw=json.loads(src.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    with (report/"actual-target-change.csv").open() as f:
        entry={int(r["world"]):int(r["first_ready"]) for r in csv.DictReader(f) if r["first_ready"]}
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    root=model.body("robot/trunk_base").id
    geoms=[model.geom("robot/"+side+"_foot_collision").id for side in ("left","right")]
    meshes=[]
    for g in geoms:
        m=model.geom_dataid[g];a=model.mesh_vertadr[m];meshes.append(model.mesh_vert[a:a+model.mesh_vertnum[m]].copy())
    role=cfg["standing_pair"]["roles"][-1];branch=raw["branches"][role]
    worlds=sorted(entry);rows=[]
    with np.load(checked(src.parent/role/"pre-roll-standing.npz",branch["standing_sha256"])) as z:
        obs=z["actor_input"][300:450,worlds,:6]
    loadlog=json.loads(checked(src.parent/"settled-leg-adjustment.json",raw["adjustment_sha256"]).read_bytes())
    loads={(r["world"],r["control"]):r["foot_load_bw"] for r in loadlog if r["role"]==role}

    for part in branch["chunks"]:
        lo,hi=max(part["first"],400),min(part["last"],max(entry.values())+15)
        if hi<lo:continue
        with np.load(checked(src.parent/role/part["file"],part["sha256"])) as z:
            sl=slice(lo-part["first"],hi-part["first"]+1)
            qpos=z["qpos"][sl,worlds];qvel=z["qvel"][sl,worlds];head=z["head_contact"][sl,worlds]
        for j,w in enumerate(worlds):
            for k in range(lo,min(hi,entry[w]+15)+1):
                q=qpos[k-lo,j];v=qvel[k-lo,j]
                data.qpos[:]=q;data.qvel[:]=v;mujoco.mj_forward(model,data);mujoco.mj_subtreeVel(model,data)
                com=data.subtree_com[root].copy();vel=data.subtree_linvel[root].copy()
                horizon=np.sqrt(com[2]/abs(model.opt.gravity[2]))
                projected=com[:2]+horizon*vel[:2]
                patches=[]
                for m,g in zip(meshes,geoms):
                    points=m@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
                    patches.append(points[points[:,2]<=.001,:2])
                cloud=np.concatenate(patches)
                static_margin=capture_margin=None
                if len(cloud)>=3:
                    try: edges=ConvexHull(cloud).equations
                    except QhullError:pass
                    else:
                        static_margin=-1000*np.max(edges[:,:2]@com[:2]+edges[:,2])
                        capture_margin=-1000*np.max(edges[:,:2]@projected+edges[:,2])
                fit=balance(model,data,q,.8)
                rows.append(dict(world=w,control=k,relative_ms=(k-entry[w])*20,head=int(head[k-lo,j]),
                    observed_tilt_deg=np.degrees(np.arccos(np.clip(-obs[k-400,j,5]/np.linalg.norm(obs[k-400,j,3:6]),-1,1))),
                    observed_speed_rad_s=np.linalg.norm(obs[k-400,j,:3]),min_foot_load_bw=min(loads[w,k]),
                    height_mm=1000*q[2],current_margin_mm=static_margin,capture_margin_mm=capture_margin,
                    horizon_ms=1000*horizon,horizontal_com_speed_mm_s=1000*np.linalg.norm(vel[:2]),
                    feet_only_static_feasible=int(fit["feasible"]),minimum_peak_torque_fraction=fit["peak_fraction"]))
    write_rows(report/"handoff-support-margin.csv",rows)
    paired=[]
    for w in worlds:
        for threshold in (8,15):
            streak=0
            for row in (r for r in rows if r["world"]==w):
                ready=(not row["head"] and row["min_foot_load_bw"]>=.1 and row["height_mm"]>=119.16 and
                       row["observed_speed_rad_s"]<=1. and row["observed_tilt_deg"]<=threshold)
                streak=streak+1 if ready else 0
                if streak==2:
                    assert threshold!=8 or row["control"]==entry[w]
                    paired.append(dict(world=w,tilt_threshold_deg=threshold,**{field:row[field] for field in
                        ("control","current_margin_mm","capture_margin_mm","feet_only_static_feasible","observed_tilt_deg")}))
                    break
    write_rows(report/"paired-trigger-screen.csv",paired)
    print([(r["world"],r["feet_only_static_feasible"],r["current_margin_mm"],r["capture_margin_mm"]) for r in rows if r["relative_ms"]==0])


if __name__=="__main__":
    main()
