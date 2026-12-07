"""Locate the capture point relative to the actual 2D near-floor footprint on recorded development routes."""
import csv
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from measure_first_support_balance import ROOT,OUT,geometry,read_window,read,ForwardSupportFeedback,write


def nearest_hull(vertices,p):
    v=np.unique(np.asarray(vertices),axis=0)
    if len(v)==1:return v[0]
    if len(v)>=3 and np.linalg.matrix_rank(v-v[0],tol=1e-9)==2:
        hull=ConvexHull(v);edge=v[hull.vertices]
        if np.max(hull.equations[:,:2]@p+hull.equations[:,2])<=1e-10:return p.copy()
    else:
        j=np.argmax(np.ptp(v,axis=0));edge=v[[np.argmin(v[:,j]),np.argmax(v[:,j])]]
    tangent=np.roll(edge,-1,axis=0)-edge
    t=np.clip(np.sum((p-edge)*tangent,axis=1)/np.sum(tangent*tangent,axis=1),0,1)
    foot=edge+t[:,None]*tangent
    return foot[np.argmin(np.sum((foot-p)**2,axis=1))]


def main(prestand=False):
    node=read(ROOT/"project.json")["goal_execution"]["getup_first_supported_handoff"]
    src=ROOT/node["collection"];raw=read(src,node["collection_sha256"])
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    kin=ForwardSupportFeedback(m,np.asarray(raw["qpos_joint_addresses"]),cfg["walking"]["joint_names"]);d=kin.data
    with (OUT/"actual-target-change.csv").open() as f:entries=list(csv.DictReader(f))
    with (OUT/"world-results.csv").open() as f:results={(r["role"],r["world"]):int(r["complete"]) for r in csv.DictReader(f)}
    series=[];summary=[]
    for role in ("early-first","early-repeat","first-supported"):
        gates={int(r["world"]):int(r["first_ready"]) for r in entries if r["role"]==role and r["first_ready"]}
        worlds=sorted(gates);lo=min(gates.values())-(50 if prestand else 0);hi=max(gates.values())+(0 if prestand else 50)
        tr=read_window(src.parent,dict(prefix=raw["prefix"],role=role,branch=raw["branches"][role]),worlds,lo,hi,("qpos","qvel","head_contact","original_feet"))
        for j,w in enumerate(worlds):
            streak=0;first=None;start=None;found=[]
            for k in range(gates[w]-(50 if prestand else 0),gates[w]+(1 if prestand else 51)):
                i=k-lo;d.qpos[:]=tr["qpos"][i,j];d.qvel[:]=tr["qvel"][i,j];mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
                if tr["head_contact"][i,j]:streak=0;continue
                f=d.xmat[kin.root].reshape(3,3)[:2,0].copy();f/=np.linalg.norm(f)
                axes=np.array([f,[-f[1],f[0]]]);points=[]
                for active,mesh,g in zip(tr["original_feet"][i,j],kin.vertices,kin.geoms):
                    if active:
                        cloud=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                        points.extend(cloud[cloud[:,2]<=.001,:2])
                if not points:streak=0;continue
                c=d.subtree_com[kin.root];p=c[:2]+d.subtree_linvel[kin.root,:2]*np.sqrt(c[2]/abs(m.opt.gravity[2]))
                v=np.asarray(points);delta=1000*axes@(p-nearest_hull(v,p));gap=float(np.linalg.norm(delta))
                xy=(v-p)@axes.T;rect=float(np.max(np.maximum(np.min(xy,axis=0),-np.max(xy,axis=0))))*1000
                rec=dict(role=role,world=w,complete=results[role,str(w)],control=k,ms=(k-gates[w])*20,
                    polygon_gap_mm=gap,forward_component_mm=delta[0],lateral_component_mm=delta[1],axis_box_gap_mm=max(0.,rect))
                assert max(0.,rect)<=gap+1e-6
                series.append(rec);found.append(rec);streak=streak+1 if gap>2 else 0
                if streak==1:start=rec
                if streak==2 and first is None:first=start
            row=dict(role=role,world=w,complete=results[role,str(w)],eligible_samples=len(found),
                sustained_onset_ms="",gap_mm="",forward_mm="",lateral_mm="",axis_box_gap_mm="")
            if first:row.update(sustained_onset_ms=first["ms"],gap_mm=first["polygon_gap_mm"],forward_mm=first["forward_component_mm"],
                lateral_mm=first["lateral_component_mm"],axis_box_gap_mm=first["axis_box_gap_mm"])
            summary.append(row)
    prefix="development-prestand-footprint" if prestand else "development-footprint"
    write(prefix+"-geometry.csv",series);write(prefix+"-onset.csv",summary)
    print([r for r in summary if r["world"] in (176,677)])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--prestand",action="store_true");main(parser.parse_args().prestand)
