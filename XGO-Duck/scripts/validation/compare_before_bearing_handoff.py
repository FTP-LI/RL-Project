"""Compare the approach to the standing handoff against successful same-pose controls."""
import csv,json
from pathlib import Path
import numpy as np
from classify_online_roll_failures import ROOT,checked
from roll_metrics import rotation

STAGE="getup-standing-foot-bearing"
def main():
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][STAGE.replace("-","_")]
    src=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(src.read_bytes())
    out=ROOT/"records/reports"/STAGE
    events=json.loads(checked(src.parent/"standing-transfer.json",meta["standing_transfer_sha256"]).read_bytes())
    first={(e["role"],e["world"]):e["first"] for e in events}
    with (out/"world-results.csv").open() as f: scores=list(csv.DictReader(f))
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    joint_names=cfg["walking"]["joint_names"]
    rows=[]
    for role in ("first-support-a","first-support-b"):
        peers=sorted(int(r["world"]) for r in scores if r["role"]==role and r["requested"]==r["actual"]=="supine" and r["complete"]=="1" and (role,int(r["world"])) in first)
        assert peers and 176 not in peers and 677 not in peers
        worlds=[176,677,*peers]
        states={}
        for branch,low,high in (("first-support-a",300,365),(role,366,440)):
            for part in meta["branches"][branch]["chunks"]:
                if part["last"]<low or part["first"]>high:continue
                with np.load(checked(src.parent/branch/part["file"],part["sha256"])) as z:
                    fields={n:z[n][:,worlds] for n in ("quaternion","angular_velocity","height","joint_positions","foot_contact","head_contact")}
                    for i,k in enumerate(z["control"]):
                        if not low<=k<=high:continue
                        for j,w in enumerate(worlds):
                            rot=rotation(fields["quaternion"][i,j])
                            fwd=rot[:2,0];fwd=fwd/np.linalg.norm(fwd)
                            rate=np.r_[-fwd[1],fwd[0],0.]@(rot@fields["angular_velocity"][i,j])
                            features=dict(pitch_rate_rad_s=rate,forward_lean_rad=np.arctan2(-rot[2,0],np.linalg.norm(rot[:2,0])),
                                height_mm=1000*fields["height"][i,j],head_contact=float(fields["head_contact"][i,j]),
                                left_contact=float(fields["foot_contact"][i,j,0]),right_contact=float(fields["foot_contact"][i,j,1]))
                            features.update(zip(joint_names,fields["joint_positions"][i,j]))
                            states[w,int(k)]=features
        for w in worlds[:2]:
            for offset in range(-30,1):
                k=first[role,w]+offset
                ref=[states[p,first[role,p]+offset] for p in peers]
                for field,val in states[w,k].items():
                    values=[a[field] for a in ref]
                    rows.append(dict(role=role,world=w,control=k,relative_ms=20*offset,field=field,value=val,
                        peer_ids=" ".join(map(str,peers)),peer_min=min(values),peer_max=max(values),
                        signed_outside=val-np.clip(val,min(values),max(values))))
    with (out/"before-handoff-peers.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print("measured",len(rows),"paired features")

if __name__=="__main__": main()
