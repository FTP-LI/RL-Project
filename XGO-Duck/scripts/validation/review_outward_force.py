"""Check the delivered correction and realized ground impulse from one pre-change state."""
import argparse
import csv
import numpy as np
import mujoco
from review_ground_reaction import ROOT,geometry,read
from check_development_support_polygon import nearest_hull

OUT=ROOT/"records/reports/getup-outward-force"


def direction(model,d,root):
    vertices=[]
    for side in ("left","right"):
        g=model.geom("robot/"+side+"_foot_collision").id;mesh=model.geom_dataid[g];start=model.mesh_vertadr[mesh]
        xyz=model.mesh_vert[start:start+model.mesh_vertnum[mesh]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        vertices.extend(xyz[xyz[:,2]<=xyz[:,2].min()+.001,:2])
    c=d.subtree_com[root];v=d.subtree_linvel[root,:2]
    capture=c[:2]+v*np.sqrt(c[2]/abs(model.opt.gravity[2]))
    extra=capture-nearest_hull(np.array(vertices),capture)
    norm=np.linalg.norm(extra)
    return extra/norm if norm>1e-8 else None


def analyze(path,model,candidate="outward-force"):
    info=read(path);k=info["fork_control"];folder=path.parent
    d=mujoco.MjData(model);root=model.body("robot/trunk_base").id
    with np.load(folder/(candidate+".npz")) as z:events=z["changes"]
    has_event=bool(len(events))
    if candidate=="braking-moment":
        with np.load(folder/"original-a.npz") as z:has_event=has_event or bool(len(z["changes"]))
    summary=dict(world=info["world"],seed=info["seed"],fork=k,actual_packets=len(events),common_prefix=info["common_prefix_physics_samples"])
    rows=[]
    branches={}
    for role in ("original-a","original-b",candidate):
        with np.load(folder/(role+".npz")) as z:
            q=z["qpos"];a=z["measurements"];targets=z["targets"]
        start=int(np.flatnonzero(a[:,0]==k)[0]);ctrl=start//5
        if role=="original-a":
            common_q=q[:start].copy();common_a=a[:start].copy();common_targets=targets[:ctrl].copy();first=targets[ctrl].copy()
        else:
            np.testing.assert_array_equal(q[:start],common_q);np.testing.assert_array_equal(a[:start],common_a)
            np.testing.assert_array_equal(targets[:ctrl],common_targets)
        if role=="original-b":np.testing.assert_array_equal(first,targets[ctrl])
        if role==candidate:
            changed=float(np.max(abs(targets[ctrl]-first)))
            summary.update(first_target_delta_rad=changed)
            if has_event:assert k==550 or changed>3e-5
            else:assert changed<=3e-5
        if not has_event:continue
        with np.load(folder/(role+"-ground.npz")) as z:
            pts=z["points"];off=z["offsets"];vel=z["qvel"]
            np.testing.assert_array_equal(z["control"],a[start:,0])
        if role=="original-a":
            d.qpos[:]=q[start];d.qvel[:]=vel[0];mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
            axis=direction(model,d,root)
            if axis is None:
                # The first post-step state can move inside; keep the named pre-command finite-difference reference.
                d.qpos[:]=q[start-1];mujoco.mj_differentiatePos(model,d.qvel,.004,q[start-2],q[start-1])
                mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d);axis=direction(model,d,root)
                summary["axis_reference"]="last common pre-command state"
            else:summary["axis_reference"]="original-a at +4ms"
            if axis is None:continue
        if axis is None:continue
        imp=np.zeros(4)
        values=[]
        for i in range(min(151,len(vel))):
            d.qpos[:]=q[start+i];d.qvel[:]=vel[i];mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
            frame=pts[off[i]:off[i+1]]
            if len(frame):np.add.at(imp,frame[:,0].astype(int),(frame[:,5:7]@axis)*.004*abs(model.opt.gravity[2]))
            values.append([d.subtree_linvel[root,:2]@axis,*imp.copy(),a[start+i,2],*a[start+i,3:5],a[start+i,6]])
        branches[role]=np.asarray(values)
    if branches:
        original=branches["original-a"]
        for role,values in branches.items():
            for i,row in enumerate(values):
                delta=row-original[i]
                rows.append(dict(world=info["world"],role=role,ms=4*(i+1),outward_speed_m_s=row[0],
                    outward_speed_difference_m_s=delta[0],all_contact_impulse_difference_per_mass=delta[1:5].sum(),
                    left_impulse_difference_per_mass=delta[3],right_impulse_difference_per_mass=delta[4],
                    head_bw=row[5],left_bw=row[6],right_bw=row[7],tilt_deg=row[8]))
    return summary,rows


def main(partial,counter_moment=False):
    folder=OUT.with_name("getup-braking-moment") if counter_moment else OUT
    candidate="braking-moment" if counter_moment else "outward-force"
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    paths=sorted(folder.glob("seed-*/receipt.json"))
    if not partial and len(paths)!=6:raise ValueError("Expected six releases")
    checks=[];rows=[]
    for path in paths:
        check,data=analyze(path,model,candidate);checks.append(check);rows.extend(data)
    for name,data in (("branch-check",checks),("outward-impulse",rows)):
        if data:
            keys=list(dict.fromkeys(k for r in data for k in r))
            with (folder/(name+("-partial" if partial else "")+".csv")).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)
    print(checks)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");p.add_argument("--counter-moment",action="store_true");main(**vars(p.parse_args()))
