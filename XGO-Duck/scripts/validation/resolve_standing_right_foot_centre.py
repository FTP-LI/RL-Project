"""Split the measured contact lever into COM-to-foot and foot-to-pressure-centre distances."""
import csv
import json
import mujoco
import numpy as np

from compare_standing_right_foot_lever import ROOT, SOURCE, OUT, checked
from render_getup_self_contact_physical import Scene, configured
from roll_metrics import rotation


def main():
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_standing_yaw_wrench"]
    source=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(source.read_bytes());cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile()
    foot=model.geom("robot/right_foot_collision").id
    trunk=model.body("robot/trunk_base").id;d=mujoco.MjData(model)
    with (ROOT/"records/reports"/SOURCE/"matched-before-miss.csv").open() as f:events=list(csv.DictReader(f))
    with (OUT/"right-foot-lever-summary.csv").open() as f:pairs=list(csv.DictReader(f))
    rows=[];summary=[]
    for role,br in meta["branches"].items():
        cases=[r for r in pairs if r["role"]==role]
        if not cases:continue
        with np.load(checked(source.parent/role/"standing-wrench.npz",br["standing_wrench_sha256"])) as z:
            arrays=dict(z)
        for pair in cases:
            ref,w=int(pair["reference"]),int(pair["peer"])
            values=[]
            for who in (ref,w):
                ticks=[int(r["control"]) for r in events if r["role"]==role and int(r["reference"])==ref and int(r["peer"])==who]
                idx=np.flatnonzero(np.isin(arrays["control"],ticks));assert len(idx)==25 and idx[0]>0
                j=arrays["worlds"].tolist().index(who)
                R=rotation(arrays["qpos"][idx[0],j,3:7]);axis=R[:2,0]/np.linalg.norm(R[:2,0])
                group=[]
                for i in idx:
                    d.qpos[:]=arrays["qpos"][i-1,j]
                    mujoco.mj_kinematics(model,d);mujoco.mj_comPos(model,d)
                    centre=arrays["com"][i,j]
                    error_mm=1000*np.linalg.norm(d.subtree_com[trunk]-centre)
                    c=arrays["contacts"][i,j,:arrays["count"][i,j]]
                    c=c[c[:,0]==3].astype(float);fz=float(c[:,6].sum())
                    cop=(c[:,1:3]*c[:,6,None]).sum(0)/fz if fz>1e-9 else None
                    sole=d.geom_xpos[foot,:2]
                    base=(centre[:2]-sole)@axis
                    pressure=(sole-cop)@axis if cop is not None else 0
                    group.append((base,pressure,fz*arrays["dt"][i,j],error_mm))
                values.append(np.array(group))
            a,b=values
            both=(a[:,2]>1e-11)&(b[:,2]>1e-11)
            force=(a[:,2]+b[:,2])/2*1000*both
            com_term=(a[:,0]-b[:,0])*force
            cop_term=(a[:,1]-b[:,1])*force
            np.testing.assert_allclose(sum(com_term+cop_term),float(pair["lever_mNms"]),atol=2e-5)
            summary.append(dict(role=role,reference=ref,peer=w,shared_loaded=int(both.sum()),
                com_to_foot_mNms=sum(com_term),foot_to_cop_mNms=sum(cop_term),total_lever_mNms=sum(com_term+cop_term),
                max_preintegration_com_error_mm=max(a[:,3].max(),b[:,3].max())))
            for t in range(25):
                rows.append(dict(role=role,reference=ref,peer=w,relative_end_ms=-100+4*(t+1),
                    shared_loaded=int(both[t]),com_to_foot_mNms=com_term[t],foot_to_cop_mNms=cop_term[t],
                    miss_com_fore_of_foot_mm=1000*a[t,0],pass_com_fore_of_foot_mm=1000*b[t,0],
                    miss_cop_behind_foot_mm=1000*a[t,1] if a[t,2]>1e-11 else "",
                    pass_cop_behind_foot_mm=1000*b[t,1] if b[t,2]>1e-11 else ""))
    for name,data in (("right-foot-centre-summary.csv",summary),("right-foot-centre-samples.csv",rows)):
        with (OUT/name).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
    for r in summary:print(r)


if __name__=="__main__":main()
