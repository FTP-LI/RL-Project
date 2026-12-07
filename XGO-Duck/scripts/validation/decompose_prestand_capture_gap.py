"""Resolve growth of the pre-standing capture gap into COM motion, velocity projection and moving foot support."""
import csv
import numpy as np
import mujoco
from check_development_support_polygon import ROOT,OUT,geometry,read_window,read,ForwardSupportFeedback,nearest_hull,write


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_first_supported_handoff"]
    src=ROOT/node["collection"];raw=read(src,node["collection_sha256"]);cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    kin=ForwardSupportFeedback(m,np.asarray(raw["qpos_joint_addresses"]),cfg["walking"]["joint_names"]);d=kin.data
    with (OUT/"actual-target-change.csv").open() as f:gates=list(csv.DictReader(f))
    with (OUT/"world-results.csv").open() as f:results={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    rows=[];components=[]
    for role in ("early-first","early-repeat"):
        clocks={int(r["world"]):int(r["first_ready"]) for r in gates if r["role"]==role and r["first_ready"]}
        ids=[w for w in sorted(clocks) if results[role,w]["actual"]=="supine"]
        successes=[w for w in ids if results[role,w]["complete"]=="1"]
        lo=min(clocks.values())-11;hi=max(clocks.values())
        trace=read_window(src.parent,dict(prefix=raw["prefix"],role=role,branch=raw["branches"][role]),ids,lo,hi,
            ("qpos","qvel","head_contact","original_feet"))
        def sample(world,ms):
            j=ids.index(world);i=clocks[world]+ms//20-lo
            d.qpos[:]=trace["qpos"][i,j];d.qvel[:]=trace["qvel"][i,j]
            mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            com=d.subtree_com[kin.root].copy();vh=d.subtree_linvel[kin.root,:2]*np.sqrt(com[2]/abs(m.opt.gravity[2]))
            axis=d.xmat[kin.root].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
            pts=[]
            for present,mesh,g in zip(trace["original_feet"][i,j],kin.vertices,kin.geoms):
                if present:
                    xyz=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                    pts.extend(xyz[xyz[:,2]<=.001,:2])
            return com[:2],vh,np.array(pts),np.array([axis,[-axis[1],axis[0]]]),bool(trace["head_contact"][i,j])
        for failed in (176,677):
            c,v,pts,axes,_=sample(failed,-60);xc=c+v
            n=xc-nearest_hull(pts,xc);n/=np.linalg.norm(n);local=axes@n
            for w in [failed,*successes]:
                _,_,_,axes,_=sample(w,-60);normal=local@axes
                series={}
                for ms in range(-220,1,20):
                    c,v,pts,_,head=sample(w,ms)
                    if not len(pts):continue
                    edge=float(np.max(pts@normal));cp=float(c@normal);vp=float(v@normal)
                    row=dict(role=role,target=failed,world=w,complete=int(results[role,w]["complete"]),ms=ms,head=int(head),
                        measured_com_m=cp,velocity_projection_mm=1000*vp,foremost_support_m=edge,
                        static_gap_mm=1000*(cp-edge),capture_gap_mm=1000*(cp+vp-edge))
                    rows.append(row);series[ms]=row
                for t0 in (-160,-120,-100,-80):
                    if t0 not in series or -60 not in series:continue
                    b,e=series[t0],series[-60]
                    diff=1000*(e["measured_com_m"]-b["measured_com_m"])
                    dv=e["velocity_projection_mm"]-b["velocity_projection_mm"]
                    motion=1000*(e["foremost_support_m"]-b["foremost_support_m"]);net=e["capture_gap_mm"]-b["capture_gap_mm"]
                    np.testing.assert_allclose(diff+dv-motion,net,atol=1e-8)
                    components.append(dict(role=role,target=failed,world=w,complete=e["complete"],start_ms=t0,end_ms=-60,
                        all_samples_head_free=int(all(ms in series and not series[ms]["head"] for ms in range(t0,-59,20))),
                        com_travel_mm=diff,velocity_term_change_mm=dv,foot_edge_travel_mm=motion,gap_growth_mm=net,
                        end_static_gap_mm=e["static_gap_mm"],end_capture_gap_mm=e["capture_gap_mm"]))
    write("prestand-edge-history.csv",rows);write("prestand-edge-decomposition.csv",components)
    print([r for r in components if r["target"]==r["world"] and r["start_ms"]==-120])


if __name__=="__main__":main()
