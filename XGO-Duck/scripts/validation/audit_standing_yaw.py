"""Check body-axis rates and the two foot markers before persistent contact loss."""
import csv,json
from pathlib import Path
from itertools import groupby
import numpy as np
from review_standing_transfer_repeatability import source,verified,motor,table,ROOT

OUT=ROOT/"records/reports/standing-yaw-onset"
CASES=[316,677,672,223,402,439]
def main():
    root,c,cfg,_=source("standing-transfer-repeatability")
    OUT.mkdir(exist_ok=True)
    names=cfg["walking"]["joint_names"]
    joints=[names.index(x+"_hip_yaw") for x in ("left","right")]
    addr=np.array(c["qpos_joint_addresses"])[joints]
    tr=[];summary=[]
    for role,b in c["branches"].items():
        folder=root/role
        targets,_=motor(folder,b)
        data={}
        for part in b["chunks"]:
            if part["last"]<350 or part["first"]>450:continue
            with np.load(verified(folder/part["file"],part["sha256"])) as z:
                cut=(z["control"]>=350)&(z["control"]<=450)
                for key in ("control","qpos","qvel","foot_speed","angular_velocity","original_feet","head_contact"):
                    data.setdefault(key,[]).append(z[key][cut])
        d={k:np.concatenate(v) for k,v in data.items()}
        np.testing.assert_array_equal(d["control"],np.arange(350,451))
        for w in CASES:
            for j,k in enumerate(d["control"]):
                x,y,z=d["angular_velocity"][j,w]
                a=dict(role=role,world=w,state=k,previous_command=k-1,roll=x,pitch=y,yaw=z,
                    both=int(d["original_feet"][j,w].all()),head=int(d["head_contact"][j,w]))
                for side,idx,ad,f in zip(("left","right"),joints,addr,d["foot_speed"][j,w]):
                    a.update({side+"_target":targets[k-101,w,idx],side+"_angle":d["qpos"][j,w,ad],
                        side+"_rate":d["qvel"][j,w,ad-1],side+"_foot_m_s":f})
                tr.append(a)
            # Use one window for all roles. A run already active at 370 is left-censored.
            mask=d["control"]>=370
            z=d["angular_velocity"][mask,w,2]
            feet=d["original_feet"][mask,w].all(1)
            gap=next((j for j in range(len(z)-2) if not feet[j:j+3].any()),len(z))
            def streak(v):
                ids=[list(g) for key,g in groupby(range(len(v)),lambda i:bool(v[i])) if key]
                sub=max(ids,key=len,default=[])
                return (sub[0]+370 if sub else None,len(sub))
            first,count=streak(z[:gap]<-1)
            positive,npos=streak(z[:gap]>1)
            summary.append(dict(role=role,world=w,gap_step=370+gap if gap<len(z) else None,
                longest_negative_start=first,negative_ms=count*20,longest_positive_start=positive,positive_ms=npos*20))
    table(OUT/"motion.csv",tr)
    table(OUT/"durations.csv",summary)
    for r in summary:print(*r.values())
if __name__=="__main__":main()
