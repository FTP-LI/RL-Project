"""Integrate solved ground yaw impulses about the whole-body COM and check angular momentum."""
import csv
import json
from pathlib import Path
import mujoco
import numpy as np
from compare_world216_entry import ROOT,verified
from render_getup_self_contact_physical import Scene,configured


STAGE="getup-standing-yaw-wrench"
OUT=ROOT/"records/reports"/STAGE
GROUPS=("other","head","left","right")


def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def main():
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][STAGE.replace("-","_")]
    src=verified(ROOT/node["collection"],node["collection_sha256"])
    col=json.loads(src.read_bytes());cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    transfers=json.loads(verified(src.parent/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model);root=model.body("robot/trunk_base").id
    rows=[];pairs=[];balance=[];footprints=[]
    with (OUT/"world-results.csv").open() as f:
        outcomes={(r["role"],int(r["world"])):int(r["complete"]) for r in csv.DictReader(f)}
    with (OUT/"terminal-components.csv").open() as f:
        misses={(r["role"],int(r["world"])):int(r["first_failed_step"]) for r in csv.DictReader(f) if r["first_failed_step"]}
    for role,br in col["branches"].items():
        if "standing_wrench_sha256" not in br:continue
        with np.load(verified(src.parent/role/"standing-wrench.npz",br["standing_wrench_sha256"])) as z:
            c=z["contacts"].astype(float);dt=z["dt"].astype(float);count=z["count"];com=z["com"];control=z["control"];worlds=z["worlds"]
            active=np.arange(c.shape[2])[None,None,:]<count[:,:,None]
            rel=c[:,:,:,1:4]-com[:,:,None,:];forces=c[:,:,:,4:7];free=c[:,:,:,7:10]
            m=np.cross(rel,forces)[:,:,:,2]+free[:,:,:,2]
            torques={};meanforces={};arms={};vertical={}
            for i,name in enumerate(GROUPS):
                mask=active&(c[:,:,:,0]==i)
                torques[name]=(m*mask).sum(2)
                meanforces[name]=(forces*mask[:,:,:,None]).sum(axis=2)
                vertical[name]=meanforces[name][:,:,2]
                # Project contact position relative to the COM onto the floor, weighted by normal force.
                arms[name]=((rel[:,:,:,:2]*(mask*forces[:,:,:,2])[:,:,:,None]).sum(2)/
                            np.maximum(vertical[name][:,:,None],1e-12))
            np.testing.assert_allclose(sum(vertical.values()),z["normal"][:,:,0],rtol=2e-4,atol=2e-4)
            for j,name in enumerate(GROUPS[1:],1):np.testing.assert_allclose(vertical[name],z["normal"][:,:,j],rtol=2e-4,atol=2e-4)
            h=np.empty_like(dt)
            qpos=z["qpos"];qvel=z["qvel"]
            for t in range(len(control)):
                for j in range(len(worlds)):
                    d.qpos[:]=qpos[t,j];d.qvel[:]=qvel[t,j];mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
                    h[t,j]=d.subtree_angmom[root,2]
            total=sum(torques.values())
            for j,world in enumerate(worlds):
                start=next(t["first"] for t in transfers if t["role"]==role and t["world"]==world)
                impulses=total[:,j]*dt[:,j]
                residual=h[1:,j]-h[:-1,j]-impulses[1:]
                balance.append(dict(role=role,world=world,substeps=len(control),dt_ms=round(1000*float(np.median(dt[:,j])),3),
                    total_delta_h=h[-1,j]-h[0,j],sum_ground_impulse=sum(impulses[1:]),
                    absolute_residual_sum=sum(abs(residual)),absolute_ground_impulse_sum=sum(abs(impulses[1:])),
                    residual_rmse=float(np.sqrt(np.mean(residual**2)))))
                for k in np.unique(control):
                    idx=np.flatnonzero(control==k);recent=idx[-1];ds=dt[idx,j]
                    row=dict(role=role,world=world,control=k,ms_from_handoff=20*(k-start),complete=outcomes[role,world],
                             end_hz_nms=h[recent,j],body_yaw_end_rad_s=qvel[recent,j,5])
                    for group in GROUPS:
                        row[group+"_impulse_nms"]=np.sum(torques[group][idx,j]*ds)
                        if group in ("left","right"):
                            row[group+"_mean_normal_n"]=np.average(vertical[group][idx,j],weights=ds)
                            for t in idx:
                                f=meanforces[group][t,j];a=arms[group][t,j]
                                if f[2]>1e-5:
                                    footprints.append(dict(role=role,world=world,control=k,substep=int(t-idx[0]),foot=group,
                                        dx_m=a[0],dy_m=a[1],fx_n=f[0],fy_n=f[1],fz_n=f[2],yaw_nm=torques[group][t,j]))
                    rows.append(row)
            for w in (176,223,677):
                if (role,w) not in misses:continue
                zero=misses[role,w]
                first=next(t["first"] for t in transfers if t["role"]==role and t["world"]==w)
                for peer in (w,404,428):
                    start=next(t["first"] for t in transfers if t["role"]==role and t["world"]==peer)
                    stop=start+zero-first
                    for offset in (-100,-80,-60,-40,-20):
                        k=stop+offset//20
                        items=[r for r in rows if r["role"]==role and r["world"]==peer and r["control"]==k]
                        if not items:continue
                        pairs.append(dict(reference=w,peer=peer,relative_ms=offset,**items[0]))
    write("impulses.csv",rows);write("matched-before-miss.csv",pairs);write("momentum-balance.csv",balance);write("loaded-contact-centres.csv",footprints)
    print(len(rows),"control records",len(pairs),"aligned intervals",len(balance),"momentum checks",flush=True)


if __name__=="__main__":main()
