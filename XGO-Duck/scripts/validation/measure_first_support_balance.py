"""Compare sagittal and lateral support at and after the first standing-policy packet."""
import csv
from pathlib import Path
import numpy as np
import mujoco
from screen_getup_terminal_height_reserve import geometry
from review_roll_landing_net_progress import read_window
from review_nominal_skill_composition_handoff import read
from getup_forward_support_feedback import ForwardSupportFeedback

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/getup-first-supported-handoff"

def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    role="first-supported"
    node=read(ROOT/"project.json")["goal_execution"]["getup_first_supported_handoff"]
    source=ROOT/node["collection"];raw=read(source,node["collection_sha256"])
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    kin=ForwardSupportFeedback(model,np.asarray(raw["qpos_joint_addresses"]),cfg["walking"]["joint_names"])
    with (OUT/"actual-target-change.csv").open() as f:
        gates={int(r["world"]):int(r["first_ready"]) for r in csv.DictReader(f) if r["role"]==role}
    with (OUT/"world-results.csv").open() as f:
        results={int(r["world"]):int(r["complete"]) for r in csv.DictReader(f) if r["role"]==role}
    ids=sorted(gates);lo=min(gates.values())-8;hi=max(gates.values())+50
    trace=read_window(source.parent,dict(prefix=raw["prefix"],role=role,branch=raw["branches"][role]),ids,lo,hi,
        ("qpos","qvel","head_contact","original_feet"))
    rows=[];summ=[]
    for j,w in enumerate(ids):
        series=[]
        for t in range(-8,51):
            k=gates[w]+t;i=k-lo;d=kin.data
            d.qpos[:]=trace["qpos"][i,j];d.qvel[:]=trace["qvel"][i,j]
            mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
            F=d.xmat[kin.root].reshape(3,3)[:2,0].copy();F/=np.linalg.norm(F)
            axes=np.column_stack([F,[-F[1],F[0]]])
            com=d.subtree_com[kin.root];h=np.sqrt(max(.001,com[2])/abs(model.opt.gravity[2]))
            capture=(com[:2]+d.subtree_linvel[kin.root,:2]*h)@axes
            feet=trace["original_feet"][i,j];head=bool(trace["head_contact"][i,j])
            r=dict(world=w,complete=results[w],control=k,ms_since_stand=t*20,
                left=int(feet[0]),right=int(feet[1]),head=int(head),forward_outside_mm=None,lateral_outside_mm=None,sagittal_edge=None,forward_edge_gap_mm=None,rear_edge_gap_mm=None)
            points=[]
            for contact,mesh,g in zip(feet,kin.vertices,kin.geoms):
                if contact:
                    cloud=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                    points.extend(cloud[cloud[:,2]<=.001,:2])
            if points and not head:
                placed=np.asarray(points)@axes
                signed=np.maximum(capture-placed.max(axis=0),placed.min(axis=0)-capture)*1000
                front=float(capture[0]-placed[:,0].max())*1000
                rear=float(placed[:,0].min()-capture[0])*1000
                r.update(forward_outside_mm=signed[0],lateral_outside_mm=signed[1],sagittal_edge="front" if front>rear else "rear",forward_edge_gap_mm=front,rear_edge_gap_mm=rear)
            rows.append(r);series.append(r)
        out=dict(world=w,complete=results[w],stand_control=gates[w])
        for key in ("forward_outside_mm","lateral_outside_mm"):
            ix=next((a for a in range(8,len(series)-1)
                    if all(v[key] is not None and v[key]>2 for v in series[a:a+2])),None)
            out[key.replace("outside_mm","first_two_samples_outside_2mm_ms")]=series[ix]["ms_since_stand"] if ix is not None else None
        summ.append(out)
    write("standing-support-projection.csv",rows);write("standing-support-onset.csv",summ)
    print(summ)
if __name__=="__main__":
    main()
