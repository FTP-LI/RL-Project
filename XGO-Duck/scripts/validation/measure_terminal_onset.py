"""Find the last continuous stable interval ending at state 550, without shifting the formal score."""
import csv
import json
from pathlib import Path
import numpy as np
from check_getup_early_blend_timing import ROOT,checked

def measure(stage):
    folder=ROOT/"records/reports"/stage
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    src=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(src.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    fork=meta["late_control"]
    roles=cfg["standing_pair"]["roles"][1:]
    with (folder/"terminal-components.csv").open() as f:
        entries={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    worlds=sorted({w for _,w in entries})
    with (folder/"first-packet.csv").open() as f:
        first={(r["role"],int(r["world"])):int(r["start"]) for r in csv.DictReader(f)}
    values=[]
    for role in roles:
        windows=[]
        for part in meta["branches"][role]["chunks"]:
            if part["last"]<=fork or part["first"]>550:continue
            with np.load(checked(src.parent/role/part["file"],part["sha256"])) as z:
                k=z["control"]
                ids=np.where((k>fork)&(k<=550))[0]
                def field(key):
                    return z[key][ids][:,worlds]
                q=field("quaternion").astype(float)
                stable=(1-2*(q[:,:,1]**2+q[:,:,2]**2)>=np.cos(np.deg2rad(15)))
                stable &= abs(field("height")-.139158)<=.02
                stable &= np.linalg.norm(field("angular_velocity"),axis=-1)<=1
                stable &= field("original_feet").all(-1)&field("active")&field("joint_envelope_ok")
                windows.append(stable)
        valid=np.concatenate(windows)
        assert len(valid)==550-fork
        for i,w in enumerate(worlds):
            bad=np.flatnonzero(~valid[:,i])
            last=int(bad[-1]+fork+1) if bad.size else fork
            terminal=entries[role,w]
            assert int(terminal["terminal"])==int(last<=400)
            assert int(terminal["stable_samples"])==int(valid[-150:,i].sum())
            values.append(dict(role=role,world=w,blend_start=first.get((role,w),""),
                               stable_through_550_from=last+1 if last<550 else "",
                               stable_tail_ms=(550-last)*20,shortfall_ms=max(0,last-400)*20,
                               first_missed=terminal["first_failed_step"],first_terms=terminal["first_failed_terms"]))
    with (folder/"hold-onset.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=values[0])
        w.writeheader()
        w.writerows(values)
    return values

if __name__=="__main__":
    for r in measure("getup-second-dwell"):
        if r["world"] in (176,223,677):print(r)
