"""Resolve angular observations into signed fore-aft displacement and vertical separation changes."""
import argparse
import csv
import numpy as np
import mujoco
from classify_online_roll_failures import ROOT,checked
from render_getup_self_contact_physical import Scene,configured
import json


def main(stage):
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    source=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(source.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    tr=json.loads(checked(source.parent/"standing-transfer.json",meta["standing_transfer_sha256"]).read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile()
    d=mujoco.MjData(model);foot=model.geom("robot/right_foot_collision").id;root=model.body("robot/trunk_base").id
    out=ROOT/"records/reports"/stage
    file=out/"corrected-targets.csv"
    with file.open() as stream:
        actions={(int(r["world"]),int(r["control"])):float(r["signed_right_hip_change_rad"]) for r in csv.DictReader(stream)}
    rows=[]
    for role in cfg["standing_pair"]["roles"][1:]:
        events=[e for e in tr if e["role"]==role]
        worlds=sorted({e["world"] for e in events})
        qs={}
        for part in meta["branches"][role]["chunks"]:
            if part["last"]<min(e["first"] for e in events) or part["first"]>550:continue
            with np.load(checked(source.parent/role/part["file"],part["sha256"])) as z:
                qs.update((int(k),q) for k,q in zip(z["control"],z["qpos"][:,worlds]))
        first={}
        for e in events:
            k,w=e["control"],e["world"]
            d.qpos[:]=qs[k][worlds.index(w)]
            mujoco.mj_kinematics(model,d);mujoco.mj_comPos(model,d)
            f=d.xmat[root].reshape(3,3)[:2,0].copy();f/=np.linalg.norm(f)
            v=d.subtree_com[root]-d.geom_xpos[foot]
            x=float(v[:2]@f);z=max(.001,float(v[2]))
            if k==e["first"]:first[w]=(x,z)
            x0,z0=first[w];angle=np.arctan2(x,z)-np.arctan2(x0,z0)
            dx=.5*((np.arctan2(x,z)-np.arctan2(x0,z))+(np.arctan2(x,z0)-np.arctan2(x0,z0)))
            dz=.5*((np.arctan2(x,z)-np.arctan2(x,z0))+(np.arctan2(x0,z)-np.arctan2(x0,z0)))
            np.testing.assert_allclose(angle,dx+dz,atol=1e-12)
            rows.append(dict(role=role,world=w,control=k,ms=20*(k-e["first"]),fore_change_mm=(x-x0)*1000,
                height_change_mm=(z-z0)*1000,fore_angle_rad=dx,height_angle_rad=dz,total_angle_rad=angle,
                loaded=int(not e["head"] and min(e["feet_bw"])>=cfg["upright_transfer"]["min_foot_bw"]),
                extra_target_rad=actions.get((w,k),0.) if role==cfg["standing_pair"]["roles"][-1] else 0.))
    with (out/"bearing-components.csv").open("w",newline="") as stream:
        wr=csv.DictWriter(stream,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for w in (176,419,677):
        subset=[r for r in rows if r["world"]==w and abs(r["extra_target_rad"])>3e-5]
        if subset:print(subset[0])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage");main(p.parse_args().stage)
