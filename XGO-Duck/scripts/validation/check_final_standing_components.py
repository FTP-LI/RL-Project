"""Recompute each restriction of the final 150-control standing hold."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from compare_world216_entry import ROOT, verified


def main(stage):
    report=ROOT/"records/reports"/stage
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    source=verified(ROOT/node["collection"],node["collection_sha256"])
    col=json.loads(source.read_bytes())
    cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    criteria=cfg["environment"]["criteria"];end=round(criteria["max_seconds"]/criteria["step_dt"])
    hold=round(criteria["hold_seconds"]/criteria["step_dt"]);begin=end-hold+1
    with (report/"world-results.csv").open() as f:
        expected={(r["role"],int(r["world"])):bool(int(r["terminal"])) for r in csv.DictReader(f)}
    worlds=[145,176,218,223,235,404,419,428,677]
    rows=[]
    for role in cfg["standing_pair"]["roles"][1:]:
        chunks=col["branches"][role]["chunks"]
        masks=[];steps=[]
        for part in chunks:
            if part["last"]<begin or part["first"]>end:
                continue
            with np.load(verified(source.parent/role/part["file"],part["sha256"])) as z:
                take=(z["control"]>=begin)&(z["control"]<=end)
                steps.extend(z["control"][take])
                def field(key):return z[key][take][:,worlds]
                q=field("quaternion").astype(float)
                masks.append(dict(tilt=1-2*(q[...,1]**2+q[...,2]**2)>=np.cos(np.deg2rad(criteria["tilt_max_deg"])),
                    height=abs(field("height")-criteria["nominal_height_m"])<=criteria["height_tolerance_m"],
                    speed=np.linalg.norm(field("angular_velocity"),axis=-1)<=criteria["angular_speed_max_rad_s"],
                    feet=field("original_feet").all(axis=-1),joint=field("joint_envelope_ok"),active=field("active")))
        steps=np.asarray(steps);np.testing.assert_array_equal(steps,np.arange(begin,end+1))
        components={k:np.concatenate([m[k] for m in masks]) for k in masks[0]}
        stable=np.logical_and.reduce(list(components.values()))
        for i,w in enumerate(worlds):
            valid=stable[:,i];actual=valid.all();assert actual==expected[role,w]
            runs=np.split(np.flatnonzero(valid),np.flatnonzero(np.diff(np.flatnonzero(valid))!=1)+1)
            failures=np.flatnonzero(~valid)
            rows.append(dict(role=role,world=w,terminal=int(actual),stable_samples=int(valid.sum()),
                longest_stable_ms=max(len(r) for r in runs)*20,first_failed_step=int(steps[failures[0]]) if failures.size else "",
                first_failed_terms=" ".join(k for k,m in components.items() if failures.size and not m[failures[0],i]),
                **{k+"_fails":int((~m[:,i]).sum()) for k,m in components.items()}))
    with (report/"terminal-components.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for r in rows:
        if r["world"] in (176,223,677):
            print(r)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage");main(parser.parse_args().stage)
