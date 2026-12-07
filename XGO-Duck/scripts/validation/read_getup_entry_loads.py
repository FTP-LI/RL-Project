"""Recompute solved loads from the recorded development fork using the native contact kernel."""
import gzip
import hashlib
import io
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import vec5
from getup_support_credit_device import reduce_solved_floor_load
from screen_getup_terminal_height_reserve import ROOT,checked,geometry


def main():
    proof=json.loads((ROOT/"records/experiments/getup-disk-fork/control-175-capture.json").read_bytes())
    local=Path.home()/"XGO-Duck/getup-disk-fork/control-175.pt.gz"
    with local.open("rb") as stream:assert hashlib.file_digest(stream,"sha256").hexdigest()==proof["sha256"]
    with gzip.open(local,"rb") as stream:
        saved=torch.load(io.BytesIO(stream.read()),weights_only=False,map_location="cpu")
    values=dict(zip(saved["labels"],saved["values"]))
    names=[k for k in values if k.startswith("warp.") and ("contact" in k or "efc.force" in k or k in ("warp.qpos","warp.nacon"))]
    print("archived solver arrays", names, flush=True)
    required=("qpos","nacon","contact.geom","contact.worldid","contact.frame","contact.friction","contact.dim","contact.efc_address","efc.force")
    q,count,geom,world,frame,friction,dim,address,force=[values["warp."+k] for k in required]
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_early_settled_dwell"]
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    floor=np.flatnonzero(model.geom_type==mujoco.mjtGeom.mjGEOM_PLANE).item()
    trunk=model.body("robot/trunk_base").id
    weight=-model.opt.gravity[2]*model.body_subtreemass[trunk]
    kinds=np.where(model.body_rootid[model.geom_bodyid]==trunk,0,-1)
    kinds[model.geom_bodyid==model.body("robot/jaw_soft").id]=1
    for i,side in enumerate(("left","right"),2):kinds[model.geom(f"robot/{side}_foot_collision").id]=i
    device="cuda:0"
    buffers=[wp.array(a,dtype=t,device=device) for a,t in (
        (count,int),(geom,wp.vec2i),(world,int),(kinds.astype(np.int32),int),(frame,wp.mat33),(friction,vec5),
        (dim,int),(address,int),(force,float))]
    sums=wp.zeros((len(q),4),dtype=float,device=device);bad=wp.zeros(1,dtype=int,device=device)
    wp.launch(reduce_solved_floor_load,dim=len(geom),inputs=[int(model.opt.cone),len(geom),floor,len(q),*buffers,force.shape[1],sums,bad],device=device)
    assert bad.numpy()[0]==0
    all_loads=sums.numpy()/weight
    out=ROOT/"records/reports/getup-measured-fork-plans";out.mkdir(exist_ok=True)
    # Check eligibility against the previously recorded selection from this exact fork.
    trace=checked(ROOT/node["collection"],node["collection_sha256"])
    collection=json.loads(trace.read_bytes())
    branch=collection["branches"]["full-dwell-first"]
    journal=json.loads((trace.parent/"full-dwell-first/pivot-journal/pivot-control.json").read_bytes())
    recorded=sorted(r["scene"] for r in journal["selection"])
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
    with np.load(checked(trace.parent/"full-dwell-first/pre-roll-standing.npz",branch["standing_sha256"])) as z:mode=z["mode"][175-100]
    criterion=cfg["left_hip"]["pivot"]
    actual=np.flatnonzero((mode==0)&(tilt>=criterion["tilt_deg"])&(all_loads[:,1:4]>criterion["minimum_each_load_bw"]).all(axis=1))
    assert actual.tolist()==recorded,(actual.tolist(),recorded)
    np.savez_compressed(out/"entry.npz",world=actual,qpos=q[actual],floor_load_bw=all_loads[actual,1:4],mode=mode[actual])
    print("matched original physical selection",actual.tolist(),flush=True)


if __name__=="__main__":
    main()
