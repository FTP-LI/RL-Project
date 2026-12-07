"""Check local pitch-acceleration sensitivity of right leg joints at matched standing states."""
import csv
import json
import mujoco
import numpy as np
from classify_online_roll_failures import ROOT,checked
from render_getup_self_contact_physical import Scene,configured
from roll_metrics import rotation

STAGE="getup-standing-yaw-wrench"
OUT=ROOT/"records/reports/getup-standing-rotation-axes"


def main():
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_standing_yaw_wrench"]
    collection=checked(ROOT/node["collection"],node["collection_sha256"])
    branches=json.loads(collection.read_bytes())["branches"]
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    weight=abs(model.opt.gravity[2])*model.body_mass.sum()
    joints=("right_hip_pitch","right_knee","right_ankle")
    actual=cfg["walking"]["joint_names"]
    joints=(*joints[:2],next(n for n in actual if n.startswith("right_ankle")))
    out=[]
    with (ROOT/"records/reports"/STAGE/"matched-before-miss.csv").open() as f:align=list(csv.DictReader(f))
    for arm in ("first-support-a","first-support-b"):
        br=branches[arm]
        with np.load(checked(collection.parent/arm/"standing-wrench.npz",br["standing_wrench_sha256"])) as z:
            q,v,loads,steps,worlds=(z[key] for key in ("qpos","qvel","normal","control","worlds"))
        requests=set((int(r["peer"]),int(r["control"])) for r in align if r["role"]==arm and r["reference"] in ("176","677") and (r["reference"]==r["peer"] or int(r["complete"])))
        for world,k in sorted(requests):
            j=worlds.tolist().index(world);indices=np.flatnonzero(steps==k)
            for i in indices:
                force=loads[i,j]/weight
                if force[1]>.01 or min(force[2:])<.1:continue
                q0=q[i,j];v0=v[i,j]
                R=rotation(q0[3:7]);forward=R[:2,0]/np.linalg.norm(R[:2,0]);lateral=np.r_[-forward[1],forward[0],0.]
                for name in joints:
                    dof=model.jnt_dofadr[model.joint("robot/"+name).id]
                    values=[]
                    for sign in (-1,1):
                        # A fresh forward solve at the same pose, velocity and zero warm start.
                        d.qpos[:]=q0;d.qvel[:]=v0;d.qacc_warmstart[:]=0.;d.qfrc_applied[:]=0.
                        d.qfrc_applied[dof]=sign*.01
                        mujoco.mj_forward(model,d)
                        values.append(float(lateral@(R@d.qacc[3:6])))
                    out.append(dict(role=arm,world=world,control=k,substep=int(i-indices[0]+1),joint=name,
                        right_bw=force[3],pitch_speed_rad_s=lateral@(R@v0[3:6]),
                        pitch_accel_per_Nm=(values[1]-values[0])/.02))
    with (OUT/"right-leg-pitch-sensitivity.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=out[0]);wr.writeheader();wr.writerows(out)
    for w in (176,677):
        for name in joints:
            ss=[r["pitch_accel_per_Nm"] for r in out if r["world"]==w and r["joint"]==name]
            print(w,name,len(ss),np.percentile(ss,[0,50,100]))


if __name__=="__main__":
    main()
