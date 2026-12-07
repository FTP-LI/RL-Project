"""Reconstruct the roll-landing decision for every scene of both archived online routes."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from roll_landing_latch import RollLandingLatch
from roll_metrics import rotation

ROOT=Path(__file__).resolve().parents[2]
SOURCE="online-route-with-entry-receipts"
FIELDS=("active","quaternion","head_quaternion","height","angular_velocity","ground_contact",
        "head_contact","foot_contact","joint_envelope_ok","head_penetration_m")


def checked(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    return path


def run(role,branch,folder,plan):
    n=plan["roll_route"]["worlds"]
    limits=plan["roll_route"]["roll"]["criteria"]
    latch=RollLandingLatch(limits,n)
    receipt,=[r for r in branch["boundaries"] if r["control"]==600]
    with np.load(checked(folder/receipt["file"],receipt["sha256"])) as z:
        entered=z["mode"]==3
    peak=np.full(n,-np.inf)
    peak_geo=peak.copy()
    best_hold=np.zeros(n,int)
    first_done=np.full(n,-1,int)
    first_invalid=first_done.copy()
    air=np.zeros(n);side=np.zeros(n)
    air_at_peak=np.zeros(n);side_at_peak=np.zeros(n)
    reads=0
    bout_first=np.zeros(n,int);bout_angle=np.zeros(n)
    most_angle=np.zeros(n);most_first=np.zeros(n,int);most_last=np.zeros(n,int)
    before_peak=np.zeros((n,3))
    previous_ground=np.ones(n,bool)
    last_contact=np.zeros(n,np.int8)
    air_by_last=np.zeros((n,4))
    at_peak_by_last=air_by_last.copy()
    for part in branch["chunks"]:
        if part["last"]<600 or part["first"]>1050:
            continue
        with np.load(checked(folder/part["file"],part["sha256"])) as z:
            data={k:z[k] for k in (*FIELDS,"control","roll_phase")}
        for j,k in enumerate(data["control"]):
            if not 600<=k<=1050:
                continue
            assert k==600+reads
            reads+=1
            state={field:data[field][j] for field in FIELDS}
            pending=entered & (latch.first_ready<0)
            state["active"]=state["active"] & pending
            prior=latch.angle.copy()
            fire=latch.advance(state)
            np.testing.assert_array_equal(fire,pending & (data["roll_phase"][j]==2))
            delta=np.maximum(0,latch.angle-prior)
            flat=np.clip((.866-abs(rotation(state["quaternion"])[:,2,1]))/(.866-.5),0,1)
            ground=state["ground_contact"].astype(bool)
            # Classify unloaded samples by the most recent sampled ground support.
            feet=state["foot_contact"].any(axis=1)
            last_contact[ground]=(state["head_contact"][ground].astype(int)+2*feet[ground])
            air_by_last[np.arange(n),last_contact]+=delta*~ground
            air+=delta*~ground
            side+=delta*ground*(1-flat**2*(3-2*flat))
            new_air=(~ground)&previous_ground
            bout_first[new_air]=k
            bout_angle[new_air]=0.
            bout_angle+=delta*~ground
            better=(~ground)&(bout_angle>most_angle)
            most_angle[better]=bout_angle[better]
            most_first[better]=bout_first[better]
            most_last[better]=k
            previous_ground=ground
            new=pending & (latch.supported>peak)
            before_peak[new]=np.column_stack((most_first,most_last,np.degrees(most_angle)))[new]
            at_peak_by_last[new]=air_by_last[new]
            peak[new]=latch.supported[new]
            peak_geo[new]=latch.angle[new]
            air_at_peak[new]=air[new];side_at_peak[new]=side[new]
            best_hold=np.maximum(best_hold,latch.dwell)
            first_done[(first_done<0)&pending&latch.finished]=k
            first_invalid[(first_invalid<0)&pending&~latch.intact]=k
    assert reads==451
    np.testing.assert_allclose((peak_geo[entered]-peak[entered]),(air_at_peak+side_at_peak)[entered],atol=1e-10)
    np.testing.assert_allclose(at_peak_by_last.sum(axis=1),air_at_peak,atol=1e-10)
    admitted=set(branch["command_entry_worlds"])
    landed=set(np.flatnonzero(latch.first_ready>=0))
    assert admitted<=landed
    groups={w:name for name,worlds in plan["seven_command"]["groups"].items() for w in worlds}
    rows=[]
    for w in range(n):
        if not entered[w]:stage="before-roll"
        elif w in admitted:stage="admitted"
        elif w in landed:stage="post-landing"
        elif not latch.seen_head[w]:stage="head-sequence"
        elif first_done[w]<0:stage="angle"
        elif first_invalid[w]>=0:stage="path-invalid"
        else:stage="hold"
        rows.append(dict(role=role,world=w,command=groups[w],stage=stage,
                         turn_completed=int(first_done[w]),first_invalid=int(first_invalid[w]),
                         best_hold_steps=int(best_hold[w]),largest_air_start=int(before_peak[w,0]),
                         largest_air_last_gain=int(before_peak[w,1]), largest_air_deg=before_peak[w,2],peak_supported_deg=np.degrees(peak[w]) if entered[w] else "",
                         geometric_at_peak_deg=np.degrees(peak_geo[w]) if entered[w] else "",
                         air_after_head_deg=np.degrees(at_peak_by_last[w,1]) if entered[w] else "",
                         air_after_feet_deg=np.degrees(at_peak_by_last[w,2]) if entered[w] else "",
                         air_after_both_deg=np.degrees(at_peak_by_last[w,3]) if entered[w] else "",
                         air_after_other_deg=np.degrees(at_peak_by_last[w,0]) if entered[w] else "",
                         airborne_discount_deg=np.degrees(air_at_peak[w]) if entered[w] else "",
                         lateral_discount_deg=np.degrees(side_at_peak[w]) if entered[w] else ""))
    return rows


def main():
    from collections import Counter
    src=ROOT/"records/evaluations"/SOURCE
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["online_route_with_entry_receipts"]
    col=json.loads(checked(src/"collection.json",node["collection_sha256"]).read_bytes())
    plan=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    rows=[]
    for role,branch in col["branches"].items():
        part=run(role,branch,src/role,plan)
        print(role,dict(Counter(r["stage"] for r in part)),flush=True)
        rows.extend(part)
    out=ROOT/"records/reports/online-roll-failure-stages"
    out.mkdir(exist_ok=True,parents=True)
    with (out/"all-scenes.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
