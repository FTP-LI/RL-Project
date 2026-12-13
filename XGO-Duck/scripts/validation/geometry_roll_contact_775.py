"""Kinematic sensitivity at recorded poses; each perturbation is offline only."""
import numpy as np
import mujoco as mj
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from analyze_walk_speed_tracking import ROOT,read,table,digest
OUT=ROOT/"records/reports/roll-contact-775"
def main():
    cfg=read(ROOT/"configs/experiments/walk_speed_route.json")
    model=Scene(configured(cfg).scene,device="cpu").compile()
    data=mj.MjData(model)
    floor=int(np.flatnonzero(model.geom_type==mj.mjtGeom.mjGEOM_PLANE).item())
    head=model.body("robot/jaw_soft").id
    jaw=[int(i) for i in np.flatnonzero(model.geom_bodyid==head) if model.geom_contype[i] or model.geom_conaffinity[i]]
    print("jaw",jaw,[model.geom(i).name for i in jaw])
    def gap(q):
        data.qpos[:]=q
        mj.mj_kinematics(model,data)
        mj.mj_fwdPosition(model,data)
        return min((mj.mj_geomDistance(model,data,floor,i,.2,None)*1000,i) for i in jaw)
    rows=[]
    for src,key in (("success","online_standing_transfer"),("previous","walk_speed_route")):
        node=read(ROOT/"project.json")["goal_execution"][key]
        col=read(ROOT/node["collection"]);role="selected-first"
        item=next(f for f in col["branches"][role]["chunks"] if f["first"]==601)
        f=ROOT/read(ROOT/node["protocol"])["record"]/role/item["file"]
        assert digest(f)==item["sha256"]
        with np.load(f) as z:
            positions=z["qpos"][:,775];on=z["head_contact"][:,775]
        for k in range(618,637):
            q=positions[k-601].astype(float)
            dist,i=gap(q)
            ds=[]
            for x in (12,13):
                q1=q.copy();q1[x]+=.001
                q2=q.copy();q2[x]-=.001
                ds.append((gap(q1)[0]-gap(q2)[0])/.002)
            rows.append(dict(source=src,k=k,head=int(on[k-601]),gap_mm=dist,geom=i,neck=q[12],head_pitch=q[13],dneck=ds[0],dhead=ds[1]))
            if k in (622,624,627,630,632,635): print(src,k,int(on[k-601]),np.round([dist,*ds],5),i)
    table(OUT/"geometry.csv",rows)
if __name__=="__main__":main()
