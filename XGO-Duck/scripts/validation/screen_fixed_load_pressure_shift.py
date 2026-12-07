"""Bound possible pressure motion within existing loaded contact patches, holding each foot's total force fixed."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from check_development_support_polygon import nearest_hull
from measure_first_support_balance import ROOT,read,geometry
import mujoco

OUT=ROOT/"records/reports/getup-pressure-share"


def main():
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"];cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(m);root=m.body("robot/trunk_base").id
    rows=[]
    for path in sorted(OUT.glob("seed-*/receipt.json")):
        info=read(path);case=path.parent
        with np.load(case/"pressure-share.npz") as z:ch=z["changes"];q=z["qpos"];a=z["measurements"]
        if not len(ch):continue
        k=info["fork_control"];first=np.flatnonzero(a[:,0]==k)[0]
        with np.load(case/"pressure-share-solved-points.npz") as z:p=z["points"];offset=z["offsets"]
        for cmd in ch[:,0].astype(int):
            j=(cmd-k)*5-1;i=first+j
            frame=np.load(case/"fork-points.npy") if j<0 else p[offset[j]:offset[j+1]]
            feet=[frame[frame[:,0]==kind] for kind in (2,3)]
            bw=np.array([f[:,4].sum() for f in feet]);assert min(bw)>=.10-1e-6
            shares=bw/bw.sum()
            # Every combination is one foot's center placed at one contact from each patch.
            vertices=(shares[0]*feet[0][:,None,1:3]+shares[1]*feet[1][None,:,1:3]).reshape(-1,2).astype(float)
            cop=np.average(frame[:,1:3],axis=0,weights=frame[:,4])
            centers=np.array([np.average(f[:,1:3],axis=0,weights=f[:,4]) for f in feet])
            d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i]);mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            com=d.subtree_com[root];capture=com[:2]+d.subtree_linvel[root,:2]*np.sqrt(com[2]/abs(m.opt.gravity[2]))
            patch=nearest_hull(vertices,capture);line=nearest_hull(centers,capture);all_points=nearest_hull(frame[:,1:3],capture)
            err=lambda x:float(1000*np.linalg.norm(x-capture))
            assert err(all_points)<=min(err(patch),err(line))+.001 and max(err(patch),err(line))<=err(cop)+.001
            rows.append(dict(world=info["world"],seed=info["seed"],control=cmd,left_points=len(feet[0]),right_points=len(feet[1]),
                initial_gap_mm=err(cop),fixed_load_patch_gap_mm=err(patch),between_feet_only_gap_mm=err(line),all_contact_gap_mm=err(all_points)))
    with (OUT/"fixed-load-patch-authority.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print([r for j,r in enumerate(rows) if j==0 or rows[j-1]["world"]!=r["world"]])


if __name__=="__main__":main()
