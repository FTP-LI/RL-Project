"""Did either foot lift and land farther forward while the head stayed clear after the request?"""
import argparse
import csv
import json
import mujoco
import numpy as np
from review_native_stand_transfer import CASES, OUT, ROOT
from screen_training_support_edge import geometry,read


def sustained(mask,start):
    hits=np.flatnonzero(np.convolve(mask.astype(int),np.ones(5,int),"valid")==5)
    valid=hits[hits>=start]
    return int(valid[0]) if len(valid) else None


def main(available=False,official=False,runtime=False,moving_edge=False,zero_speed=False):
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(m)
    root=m.body("robot/trunk_base").id
    feet=[]
    for side in ("left","right"):
        g=m.geom("robot/"+side+"_foot_collision").id;mesh=m.geom_dataid[g];start=m.mesh_vertadr[mesh]
        feet.append((g,m.mesh_vert[start:start+m.mesh_vertnum[mesh]].copy()))
    folder=OUT.with_name("getup-official-capture-step" if official else "getup-capture-step-training");rows=[]
    candidate="official-forward-capture" if official else "forward-capture-step"
    if runtime:folder=folder.with_name("getup-runtime-capture-step")
    if runtime:candidate="runtime-forward-capture"
    if moving_edge:folder=folder.with_name("getup-moving-edge-capture");candidate="moving-front-preview"
    if zero_speed:folder=folder.with_name("getup-walk-zero-request");candidate="zero-speed-walk"
    for seed,w in CASES:
        case=folder/f"seed-{seed}-world-{w}"
        if available and not (case/"receipt.json").exists():continue
        rec=json.loads((case/"receipt.json").read_bytes());control=rec["capture_request"]["start"]
        if moving_edge:control=rec["fork_control"] if any(r["start"] is not None for r in rec["capture_request_by_role"].values()) else None
        if control is None:continue
        for role in ("original-a","original-b",candidate):
            with np.load(case/(role+".npz")) as z:
                a=z["measurements"];q=z["qpos"]
            first=int(np.flatnonzero(a[:,0]==control)[0])
            d.qpos[:]=q[first-1];mujoco.mj_forward(m,d)
            axis=d.xmat[root].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
            origins=[d.geom_xpos[g,:2]@axis for g,_ in feet]
            stop=min(first+250,len(q))
            forward=np.empty((stop-first,2));height=np.empty_like(forward)
            for t,i in enumerate(range(first,stop)):
                d.qpos[:]=q[i];mujoco.mj_forward(m,d)
                for side,(g,verts) in enumerate(feet):
                    forward[t,side]=d.geom_xpos[g,:2]@axis-origins[side]
                    height[t,side]=(verts@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])[:,2].min()
            head=sustained(a[first:stop,2]>.01,0)
            for side in range(2):
                load=a[first:stop,3+side]
                lift=sustained((load<.01)&(height[:,side]>.002),0)
                land=sustained(load>=.10,lift+5) if lift is not None else None
                rows.append(dict(seed=seed,world=w,role=role,foot=("left","right")[side],request_control=control,
                    lift_ms=(lift+1)*4 if lift is not None else "",land_ms=(land+1)*4 if land is not None else "",
                    landing_forward_mm=1000*forward[land,side] if land is not None else "",
                    head_ms=(head+1)*4 if head is not None else "",
                    forward_landing_before_head=int(land is not None and forward[land,side]>0 and (head is None or land+4<head))))
    if moving_edge:
        for row in rows:
            case=folder/f"seed-{row['seed']}-world-{row['world']}"
            receipt=json.loads((case/"receipt.json").read_bytes())
            row["common_fork_control"]=row["request_control"]
            row["request_control"]=receipt["capture_request_by_role"][row["role"]]["start"]
    if not available:
        with (folder/"foot-events.csv").open("w",newline="") as stream:
            fields=("seed","world","role","foot","request_control","lift_ms","land_ms","landing_forward_mm","head_ms","forward_landing_before_head")
            if moving_edge:fields+=("common_fork_control",)
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    for r in rows: print(r)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--available",action="store_true");p.add_argument("--official",action="store_true")
    p.add_argument("--runtime",action="store_true")
    p.add_argument("--moving-edge",action="store_true");p.add_argument("--zero-speed",action="store_true");args=p.parse_args();main(args.available,args.official,args.runtime,args.moving_edge,args.zero_speed)
