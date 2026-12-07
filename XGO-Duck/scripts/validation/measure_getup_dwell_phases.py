"""Align real-time and path-time landmarks in the shortened and original get-up runs."""
import csv
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT, checked,write_rows
from getup_dwell_clock import path_control


def main(stage='getup_dwell_timing'):
    adaptive=stage=='getup_early_settled_dwell'
    fork_at=300 if adaptive else 331
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage]
    file=checked(ROOT/node["collection"],node["collection_sha256"]);col=json.loads(file.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    out=ROOT/"records/reports"/stage.replace("_","-")
    with (out/"actual-target-change.csv").open() as f:actual={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    with (out/"stable-intervals.csv").open() as f:holds={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    roles=cfg["standing_pair"]["roles"][1:];worlds=list((176,223,404,428,677))
    packets=json.loads(checked(file.parent/"settled-leg-adjustment.json",col["adjustment_sha256"]).read_bytes())
    controls={(r["role"],r["world"],r["control"]):r for r in packets}
    rows=[]
    for role in roles:
        shortened=role==roles[-1];states={}
        branch=col["branches"][role]
        for part in branch["chunks"]:
            lo,hi=max(fork_at,part["first"]),min(550,part["last"])
            if lo>hi:continue
            with np.load(checked(file.parent/role/part["file"],part["sha256"])) as z:
                sl=slice(lo-part["first"],hi-part["first"]+1)
                states.update(zip(range(lo,hi+1),zip(*[z[k][sl,worlds] for k in
                        ("height","quaternion","angular_velocity","head_contact","original_feet")])))
        if role==roles[0]:common=states[fork_at]
        states[fork_at]=common
        for j,w in enumerate(worlds):
            r=actual[role,w];hold=holds[role,w]
            events={"terminal_move":331 if shortened else 335,"COM_move":343 if shortened else 375,
                    "start_neck":368 if shortened else 400,"first_graded_state":401,"last_graded_state":550}
            advance=int(r.get("saved_controls",0))
            if adaptive:
                events.update(terminal_move=335-advance,COM_move=375-advance,start_neck=400-advance)
            if r["first_ready"]:events["stand_command"]=int(r["first_ready"])
            if hold["ending_start"] and int(hold["ending_start"])>=fork_at:events["final_stable_start"]=int(hold["ending_start"])
            for event,k in events.items():
                height,q,omega,head,feet=states[k];up=1-2*(float(q[j,1])**2+float(q[j,2])**2)
                packet=controls.get((role,w,k))
                rows.append(dict(role=role,world=w,event=event,actual_control=k,original_path_control=(k+advance if k>=335-advance else k) if adaptive else path_control(k,shortened),
                                 height_mm=1000*height[j],tilt_deg=np.rad2deg(np.arccos(np.clip(up,-1,1))),
                                 angular_speed_rad_s=np.linalg.norm(omega[j]),head_contact=int(head[j]),
                                 left_contact=int(feet[j,0]),right_contact=int(feet[j,1]),
                                 left_load_bw=packet["foot_load_bw"][0] if packet else "",
                                 right_load_bw=packet["foot_load_bw"][1] if packet else ""))
    write_rows(out/"phase-landmarks.csv",rows)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",nargs="?",default="getup_dwell_timing",choices=("getup_dwell_timing","getup_early_settled_dwell"))
    main(parser.parse_args().stage)
