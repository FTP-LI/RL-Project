"""Align each supine case at the end of the last head contact preceding its first standing packet."""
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
    with (OUT/"world-results.csv").open() as f:outcomes={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    rows=[];summary=[]
    for role in ("early-first","early-repeat","first-supported"):
        clocks={int(r["world"]):int(r["first_ready"]) for r in gates if r["role"]==role and r["first_ready"]}
        ids=[w for w in sorted(clocks) if outcomes[role,w]["actual"]=="supine"]
        lo=min(clocks.values())-80;hi=max(clocks.values())+30
        tr=read_window(src.parent,dict(prefix=raw["prefix"],role=role,branch=raw["branches"][role]),ids,lo,hi,("qpos","qvel","head_contact","original_feet"))
        for j,w in enumerate(ids):
            at=clocks[w]-lo;head=tr["head_contact"][:,j].astype(bool).reshape(-1)
            hits=np.flatnonzero(head[:at+1])
            row=dict(role=role,world=w,complete=outcomes[role,w]["complete"],stand_control=clocks[w],release_control="",lead_ms="",uninterrupted_head_free_ms="",release_forward_m_s="",release_pitch_deg="",release_capture_gap_mm="")
            summary.append(row)
            if not len(hits):continue
            anchor=hits[-1]+1
            if anchor>at or anchor<11:continue
            assert head[anchor-1] and not head[anchor:at+1].any()
            again=np.flatnonzero(head[anchor:])
            row.update(release_control=anchor+lo,lead_ms=(at-anchor)*20,
                       uninterrupted_head_free_ms=20*(int(again[0]) if len(again) else len(head)-anchor))
            d.qpos[:]=tr["qpos"][anchor,j];mujoco.mj_forward(m,d);f=d.xmat[kin.root].reshape(3,3)[:,0].copy()
            f[2]=0;f/=np.linalg.norm(f);axes=np.stack((f,np.cross([0.,0.,1.],f)))
            for idx in range(anchor-10,min(anchor+26,len(head))):
                d.qpos[:]=tr["qpos"][idx,j];d.qvel[:]=tr["qvel"][idx,j];mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
                c=d.subtree_com[kin.root];v=axes@d.subtree_linvel[kin.root];xc=v*np.sqrt(c[2]/abs(m.opt.gravity[2]))
                fore=d.xmat[kin.root].reshape(3,3)[:,0];pitch=np.rad2deg(np.arctan2(-fore[2],np.linalg.norm(fore[:2])))
                feet=tr["original_feet"][idx,j];points=[]
                for active,mesh,g in zip(feet,kin.vertices,kin.geoms):
                    if active:
                        xyz=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                        points.extend((xyz[xyz[:,2]<=.001]-c)@axes.T)
                gap=1000*np.linalg.norm(xc-nearest_hull(np.asarray(points),xc)) if points else None
                if idx==anchor:row.update(release_forward_m_s=v[0],release_pitch_deg=pitch,release_capture_gap_mm=gap)
                rows.append(dict(role=role,world=w,complete=row["complete"],control=lo+idx,ms=(idx-anchor)*20,head=int(head[idx]),
                    left=int(feet[0]),right=int(feet[1]),forward_m_s=v[0],lateral_m_s=v[1],pitch_deg=pitch,feet_only_gap_mm=gap))
    write("last-head-release-summary.csv",summary);write("last-head-release-history.csv",rows)
    print([v for v in summary if v["world"] in (145,176,223,677) and v["role"]=="early-first"])


if __name__=="__main__":main()
