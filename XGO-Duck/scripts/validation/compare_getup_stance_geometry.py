"""Compare measured stance size and support at handoff to successful scheduled standing entries."""
import csv
import json
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from screen_getup_terminal_height_reserve import ROOT, checked, geometry,write_rows


def main():
    out=ROOT/"records/reports/getup-upright-transfer"
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_upright_transfer"]
    file=checked(ROOT/node["collection"],node["collection_sha256"])
    raw=json.loads(file.read_bytes());cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    role=cfg["standing_pair"]["roles"][-1];br=raw["branches"][role]
    with (out/"world-results.csv").open() as f:
        results={int(r["world"]):r for r in csv.DictReader(f) if r["role"]==role}
    with (out/"paired-trigger-screen.csv").open() as f:cases=list(csv.DictReader(f))
    needed={550,*[int(r["control"]) for r in cases]};states={}
    for part in br["chunks"]:
        keys=[k for k in needed if part["first"]<=k<=part["last"]]
        if not keys:continue
        with np.load(checked(file.parent/role/part["file"],part["sha256"])) as z:
            states.update(zip(keys,z["qpos"][[k-part["first"] for k in keys]]))
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();data=mujoco.MjData(model)
    root=model.body("robot/trunk_base").id
    feet=[model.geom("robot/"+side+"_foot_collision").id for side in ("left","right")]
    verts=[];long_axis=[]
    for i in feet:
        mesh=model.geom_dataid[i];a=model.mesh_vertadr[mesh];v=model.mesh_vert[a:a+model.mesh_vertnum[mesh]].copy()
        verts.append(v);long_axis.append(np.linalg.svd(v-v.mean(axis=0),full_matrices=False)[2][0])
    def measure(q):
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        fwd=data.xmat[root].reshape(3,3)[:2,0].copy();fwd/=np.linalg.norm(fwd)
        lateral=np.array([-fwd[1],fwd[0]])
        centers=data.geom_xpos[feet,:2];separation=centers[0]-centers[1]
        ankles=[];patch=[];angles=[]
        for g,v,axis in zip(feet,verts,long_axis):
            rot=data.geom_xmat[g].reshape(3,3);points=v@rot.T+data.geom_xpos[g]
            near=points[points[:,2]<=.001,:2];patch.extend(near)
            direction=(rot@axis)[:2]
            angles.append(float(np.rad2deg(np.arccos(np.clip(abs(direction@fwd)/np.linalg.norm(direction),0.,1.)))))
        xy=np.asarray(patch)
        hull=ConvexHull(xy) if len(xy)>=3 and np.linalg.matrix_rank(xy-xy.mean(axis=0))>=2 else None
        com=data.subtree_com[root,:2]
        return dict(height_mm=1000*q[2],foot_span_mm=1000*abs(separation@lateral),fore_aft_stagger_mm=1000*abs(separation@fwd),
                    left_foot_axis_deg=angles[0],right_foot_axis_deg=angles[1],
                    support_area_mm2=hull.volume*1e6 if hull is not None else 0.,
                    com_margin_mm=-1000*max(hull.equations[:,:2]@com+hull.equations[:,2]) if hull is not None else np.nan)
    healthy={w:measure(states[550][w]) for w,r in results.items() if int(r["complete"])}
    rows=[]
    for case in cases:
        w=int(case["world"]);k=int(case["control"]);current=measure(states[k][w]);pose=results[w]["actual"]
        pool=[h for v,h in healthy.items() if results[v]["actual"]==pose and v!=w]
        for field,x in current.items():
            values=np.array([s[field] for s in pool]);values=values[np.isfinite(values)]
            low,med,high=np.percentile(values,[5,50,95])
            rows.append(dict(world=w,control=k,tilt_threshold_deg=case["tilt_threshold_deg"],actual_pose=pose,metric=field,
                             value=x,reference_count=len(values),p05=low,median=med,p95=high))
    write_rows(out/"standing-foot-geometry.csv",rows)
    print([(r["world"],r["metric"],round(r["value"],2),round(r["median"],2)) for r in rows if r["world"] in (223,428) and r["tilt_threshold_deg"]=="15"])


if __name__=="__main__":
    main()
