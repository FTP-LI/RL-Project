"""Replay the native roll landing gate and locate which requirement each missed entrance reached."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from roll_landing_latch import RollLandingLatch
from trace_full_route_admission import checked,table


def main(stage):
    root=Path.cwd()
    out=root/"records/reports/live-first-support-full-route"
    with (out/(stage+"-worlds.csv")).open() as stream:
        milestone={(r["role"],int(r["world"])):r for r in csv.DictReader(stream)}
    node=json.loads((root/"project.json").read_bytes())["goal_execution"][stage]
    src=root/node["collection"];checked(src,node["collection_sha256"])
    cfgpath=root/node["protocol"];checked(cfgpath,node["protocol_sha256"])
    cfg=json.loads(cfgpath.read_bytes());col=json.loads(src.read_bytes())
    start,end=[cfg["composition"][k] for k in ("roll_start_control","roll_deadline_control")]
    keys=("active","quaternion","head_quaternion","height","angular_velocity","ground_contact",
          "head_contact","foot_contact","head_penetration_m","joint_envelope_ok")
    result=[]
    for role,branch in col["branches"].items():
        n=cfg["composition"]["worlds"]
        latch=RollLandingLatch(cfg["roll_route"]["roll"]["criteria"],n)
        peak=np.zeros(n);peak_total=peak.copy();max_dwell=np.zeros(n,int)
        first_bad=np.full(n,-1);first_finished=first_bad.copy();first_head=first_bad.copy()
        prev=None;last=start-1
        for part in branch["chunks"]:
            if part["last"]<start or part["first"]>end:continue
            file=src.parent/role/part["file"];checked(file,part["sha256"])
            with np.load(file) as z:
                ticks=z["control"];fields={k:z[k] for k in keys}
                phases=z["roll_phase"]
                for i,k in enumerate(ticks):
                    if not start<=k<=end:continue
                    assert k==last+1;last=k
                    phase=phases[i]
                    rolling=(phase==1) if prev is None else (prev==1)
                    state={key:val[i] for key,val in fields.items()}
                    state["active"]=state["active"]&rolling
                    fired=latch.advance(state)
                    np.testing.assert_array_equal(fired,(phase==2)&rolling)
                    peak=np.where(rolling,np.maximum(peak,latch.supported),peak)
                    peak_total=np.where(rolling,np.maximum(peak_total,latch.angle),peak_total)
                    max_dwell=np.maximum(max_dwell,latch.dwell)
                    for values,mask in ((first_bad,~latch.intact),(first_finished,latch.finished),(first_head,latch.seen_head)):
                        values[(values<0)&rolling&mask]=k
                    prev=phase
        assert last==end
        for w in range(n):
            m=milestone[role,w]
            if m["milestone"]!="before_landing_latch":continue
            if first_bad[w]>=0:reason="path_or_safety"
            elif first_head[w]<0:reason="head_contact_sequence"
            elif first_finished[w]<0:reason="insufficient_rotation"
            else:reason="stable_dwell"
            result.append(dict(role=role,world=w,command=m["command"],first_bad=int(first_bad[w]),head_phase=int(first_head[w]),
                rotation_complete=int(first_finished[w]),peak_supported_deg=np.rad2deg(peak[w]),peak_total_deg=np.rad2deg(peak_total[w]),
                longest_dwell_ms=round(1000*latch.dt*max_dwell[w]),required_dwell_ms=round(1000*latch.dt*latch.hold),
                landing_requirement=reason))
    if result:table(out/(stage+"-landing.csv"),result)
    from collections import Counter
    print(stage,dict(Counter(r["landing_requirement"] for r in result)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage");main(p.parse_args().stage)
