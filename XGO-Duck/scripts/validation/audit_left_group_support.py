"""Separate admission losses and align the four measured get-up trajectories at transfer start."""
import json
from pathlib import Path
import numpy as np
from review_online_second_dwell import ROOT,OUT,STAGE,read,table,verified

def main():
    node=read(ROOT/"project.json")["goal_execution"][STAGE.replace("-","_")]
    path=verified(ROOT/node["collection"],node["collection_sha256"])
    cfg=read(verified(ROOT/node["protocol"],node["protocol_sha256"]))
    group=set(cfg["seven_command"]["groups"]["turn-left"])
    losses=[];motion=[];summary=[]
    names=cfg["walking"]["joint_names"]
    for role,b in read(path)["branches"].items():
        d=path.parent/role
        logs=read(verified(d/"pivot-journal/dwell-events.json",b["dwell_events_sha256"]))
        selected=sorted(group&set(map(int,logs)))
        assert selected==[316,672,677,863]
        data={}
        for part in b["chunks"]:
            if part["first"]>600:break
            with np.load(verified(d/part["file"],part["sha256"])) as z:
                if part["last"]==600:rolled=set(np.where((z["mode"][-1]==1)&(z["roll_phase"][-1]==1))[0].tolist())
                for key in ("qpos","angular_velocity","original_feet","head_contact"):
                    data.setdefault(key,[]).append(z[key][:,selected])
        entered=set(b["command_entry_worlds"])
        for w in sorted(group-entered):
            losses.append(dict(role=role,world=w,phase="roll-or-landing" if w in rolled else "before-roll"))
        a={k:np.concatenate(v) for k,v in data.items()}
        with np.load(verified(d/"pre-roll-standing.npz",b["standing_sha256"])) as z:
            targets=z["actual_target"][:,selected]
        with np.load(verified(d/"pivot-journal/measured-targets.npz",b["measured-targets.npz"])) as z:
            for j,w in enumerate(selected):
                mask=z["world"]==w
                np.testing.assert_allclose(z["target"][mask],targets[z["control"][mask]-100,j],rtol=0,atol=2e-5)
        for j,w in enumerate(selected):
            entry,=[e["control"] for e in logs[str(w)] if e["entry"]]
            sub=[]
            for k in range(entry-12,entry+76):
                i=k-101
                q=a["qpos"][i,j]
                g=targets[k-100,j]-targets[k-101,j]
                hit=[name for name,x in zip(names,g) if abs(x)>=.03999]
                an=float(np.degrees(np.arccos((1-2*(q[4:6].astype(float)**2).sum()).clip(-1,1))))
                x=dict(role=role,world=w,k=k,ms=20*(k-entry),tilt=an,speed=float(np.linalg.norm(a["angular_velocity"][i,j])),
                       left=int(a["original_feet"][i,j,0]),right=int(a["original_feet"][i,j,1]),head=int(a["head_contact"][i,j]),
                       slew_count=len(hit),slew_joints=" ".join(hit))
                for n,beta in enumerate(names):
                    x[beta+"_target"]=targets[k-100,j,n]
                    x[beta+"_measured"]=q[n+7]
                sub.append(x)
            motion.extend(sub)
            def first(test):
                return next((r["k"] for r in sub if r["ms"]>=0 and test(r)),None)
            row=dict(role=role,world=w,entry=entry,skip_ms=20*sum(r["skip"] for r in logs[str(w)]),
                first_slew=first(lambda r:r["slew_count"]),speed_above_one=first(lambda r:r["speed"]>1),
                foot_gap=first(lambda r:not (r["left"] and r["right"])),head_return=first(lambda r:r["head"]),
                entry_tilt=sub[12]["tilt"],tilt_after_300ms=sub[27]["tilt"],entered_roll=int(w in rolled),entered_command=int(w in entered))
            summary.append(row)
    table(OUT/"left-losses.csv",losses)
    table(OUT/"left-support.csv",summary)
    table(OUT/"left-motion.csv",motion)
    print((OUT/"left-support.csv").read_text())
if __name__=="__main__":main()
