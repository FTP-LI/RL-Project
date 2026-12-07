"""Map the geometric braking criterion to archived development cases on their original 20ms clock."""
import csv
import numpy as np
import mujoco
from check_development_support_polygon import ROOT, OUT, geometry, read_window, read, ForwardSupportFeedback, nearest_hull
from measure_first_support_balance import write


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_first_supported_handoff"]
    src=ROOT/node["collection"];raw=read(src,node["collection_sha256"]);cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    kin=ForwardSupportFeedback(model,np.asarray(raw["qpos_joint_addresses"]),cfg["walking"]["joint_names"]);d=kin.data
    with (OUT/"actual-target-change.csv").open() as f:starts=list(csv.DictReader(f))
    with (OUT/"world-results.csv").open() as f:success={(r["role"],int(r["world"])):int(r["complete"]) for r in csv.DictReader(f)}
    out=[];events=[]
    for role in ("early-first","early-repeat","first-supported"):
        gates={int(r["world"]):int(r["first_ready"]) for r in starts if r["role"]==role and r["first_ready"]}
        ids=sorted(gates);lo=min(gates.values())-50;hi=max(gates.values())+50
        tr=read_window(src.parent,dict(prefix=raw["prefix"],role=role,branch=raw["branches"][role]),ids,lo,hi,
                       ("qpos","qvel","head_contact","original_feet"))
        for j,w in enumerate(ids):
            found=[]
            for k in range(gates[w]-50,gates[w]+51):
                i=k-lo;q=tr["qpos"][i,j]
                if tr["head_contact"][i,j] or not tr["original_feet"][i,j].all():continue
                tilt=np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
                if abs(q[2]-.139158)>.02 or tilt>15:continue
                d.qpos[:]=q;d.qvel[:]=tr["qvel"][i,j];mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
                verts=[]
                for mesh,g in zip(kin.vertices,kin.geoms):
                    xyz=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];verts.extend(xyz[xyz[:,2]<=xyz[:,2].min()+.001,:2])
                com=d.subtree_com[kin.root];v=d.subtree_linvel[kin.root,:2]
                capture=com[:2]+v*np.sqrt(com[2]/abs(model.opt.gravity[2]));excess=capture-nearest_hull(verts,capture)
                gap=np.linalg.norm(excess)
                if gap<=.002 or v@excess<=0:continue
                found.append(k);events.append(dict(role=role,world=w,complete=success[role,w],control=k,
                    ms_from_stand=20*(k-gates[w]),gap_mm=1000*gap,outward_speed=v@excess/gap))
            pairs=[k for k in found if k+1 in found]
            out.append(dict(role=role,world=w,complete=success[role,w],geometric_frames=len(found),
                first_ms=20*(found[0]-gates[w]) if found else "",first_two_consecutive_ms=20*(pairs[0]-gates[w]) if pairs else ""))
    write("braking-clock-screen.csv",out);write("braking-clock-events.csv",events)
    print([r for r in out if r["world"] in (176,677,145,218,419)])


if __name__=="__main__":main()
