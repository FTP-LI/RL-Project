"""Probe right-hip yaw torque sensitivity on saved, loaded double-support poses."""
import csv
import json
import numpy as np
import mujoco
from score_standing_yaw_wrench import ROOT,OUT,STAGE,verified,configured,Scene


def main():
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][STAGE.replace("-","_")]
    source=verified(ROOT/node["collection"],node["collection_sha256"])
    cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes());col=json.loads(source.read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    joint=model.joint("robot/right_hip_yaw").id;dof=model.jnt_dofadr[joint]
    worlds=(176,223,677,404,428);rows=[]
    with (OUT/"terminal-components.csv").open() as f:result={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    transfer=json.loads(verified(source.parent/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes())
    # Each local finite difference begins at the recorded state. No state advances or policy lookup occur.
    for role in cfg["standing_pair"]["roles"][1:3]:
        b=col["branches"][role];sub=source.parent/role
        with np.load(verified(sub/"standing-wrench.npz",b["standing_wrench_sha256"])) as z:
            ids=z["worlds"].tolist();control=z["control"];q=z["qpos"];v=z["qvel"];floor=z["normal"]
        with np.load(verified(sub/"pre-roll-standing.npz",b["standing_sha256"])) as z:
            gyro=z["actor_input"][:,:,2]
        for w in worlds:
            j=ids.index(w);first=next(t["first"] for t in transfer if t["role"]==role and t["world"]==w)
            miss=result[role,w]["first_failed_step"];stop=int(miss) if miss else min(first+35,420)
            for k in range(max(366,first),stop):
                i=np.flatnonzero(control==k-1)[-1]
                normal=floor[i,j];load=normal[3]/(9.81*model.body_mass.sum())
                if load<.10 or normal[1]>.01*9.81*model.body_mass.sum():continue
                d.qpos[:]=q[i,j];d.qvel[:]=v[i,j];d.qfrc_applied[:]=0
                for sign in (-1,1):
                    d.qfrc_applied[dof]=sign*.01
                    mujoco.mj_forward(model,d)
                    if sign<0:minus=d.qacc[5]
                    else:plus=d.qacc[5]
                rows.append(dict(role=role,world=w,step=k,ms_after_handoff=20*(k-first),first_missed_state=miss,
                    measured_yaw_rad_s=gyro[k-100,w],physical_yaw_rad_s=v[i,j,5],right_load_bw=load,
                    hip_axis_vertical=d.xaxis[joint,2],yaw_accel_per_positive_Nm=(plus-minus)/.02))
    with (OUT/"right-hip-local-sensitivity.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for w in worlds:
        sel=[r for r in rows if r["world"]==w and abs(r["measured_yaw_rad_s"])>=.3]
        if sel:print(w,len(sel),np.percentile([r["yaw_accel_per_positive_Nm"] for r in sel],[0,50,100]),np.median([r["hip_axis_vertical"] for r in sel]))


if __name__=="__main__":main()
