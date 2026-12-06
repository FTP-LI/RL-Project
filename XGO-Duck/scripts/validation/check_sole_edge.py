"""Separate sole height from rotation using one fixed material point on the sole."""
import argparse
import csv
import json
import sys
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from analyze_first_reference_step import BASE_HASH,load_run,matched_reset
from analyze_first_walk_comparison import write_csv
from analyze_baseline_forward_amplitude import swing_events
from check_right_landing import touchdown,first_pair
from check_second_switch import PARENT,PARENT_PLAN
from replay_first_walk_comparison import sha,ROOT


def sole_model(band_mm=.5):
    xml=Path(sys.prefix).parent/"src/mjlab_microduck/robot/xgoduck/robot_walk.xml"
    m=mujoco.MjModel.from_xml_path(str(xml))
    d=mujoco.MjData(m)
    geom=m.geom("left_foot_collision").id
    mesh=m.geom_dataid[geom]
    begin,count=m.mesh_vertadr[mesh],m.mesh_vertnum[mesh]
    vertices=m.mesh_vert[begin:begin+count].astype(float)
    mujoco.mj_kinematics(m,d)
    neutral=d.geom_xmat[geom].reshape(3,3).copy()
    body=vertices@neutral.T
    # Footprint in neutral trunk coordinates: +X front, +Y left (outer edge of left foot).
    shape=ConvexHull(body)
    tri=body[shape.simplices]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    underside=np.flatnonzero(shape.equations[:,2]<-.95)
    normal=shape.equations[underside[np.argmax(area[underside])]]
    bottom=-(body@normal[:3]+normal[3])<=band_mm/1000
    assert np.ptp(body[bottom,0])>.05 and np.ptp(body[bottom,1])>.035
    forward=np.array([1,0,-normal[0]/normal[2]])
    outer=np.array([0,1,-normal[1]/normal[2]])
    forward/=np.linalg.norm(forward)
    outer/=np.linalg.norm(outer)
    hull=ConvexHull(body[bottom,:2])
    xy=body[bottom,:2][hull.vertices]
    nxt=np.roll(xy,-1,axis=0)
    cross=xy[:,0]*nxt[:,1]-nxt[:,0]*xy[:,1]
    center=(cross[:,None]*(xy+nxt)).sum(axis=0)/(3*cross.sum())
    ref=np.r_[center,-(center@normal[:2]+normal[3])/normal[2]]@neutral
    return m,d,geom,vertices,ref,body,center,neutral,forward,outer,bottom


def geometry(t,info,offset=None,band_mm=.5):
    m,d,geom,vertices,ref,body,center,neutral,forward,outer,bottom=sole_model(band_mm)
    ad=[m.jnt_qposadr[m.joint(n).id] for n in info["model_metadata"]["joint_names"].split(",")]
    ankle=info["model_metadata"]["joint_names"].split(",").index("left_ankle")
    left,right=[m.site(side+"_foot").id for side in ("left","right")]
    rows={}
    zs={}
    t={key:t[key] for key in ("root_quaternion","joint_positions","active","foot_positions",
                                "requested_joint_targets","foot_force_world","contact")}
    for i,e in np.ndindex(t["active"].shape):
        d.qpos[3:7]=t["root_quaternion"][i,e]
        d.qpos[ad]=t["joint_positions"][i,e]
        if offset is not None:
            d.qpos[ad[offset[0]]]+=offset[1]
        mujoco.mj_kinematics(m,d)
        feet=t["foot_positions"][i,e]
        if offset is None:
            assert np.linalg.norm(feet[1]-feet[0]-d.site_xpos[right]+d.site_xpos[left])<1e-5
        rot=d.geom_xmat[geom].reshape(3,3)[2]
        dz=feet[1,2]-d.site_xpos[right,2]+d.geom_xpos[geom,2]
        z=1000*(dz+vertices@rot)
        mid=1000*(dz+ref@rot)
        idx=z.argmin()
        zs[i,e]=z
        rows[i,e]=dict(step=i+1,env=e,minimum_mm=z[idx],center_mm=mid,tilt_mm=z[idx]-mid,
            low_front_mm=1000*(body[idx,0]-center[0]),low_outer_mm=1000*(body[idx,1]-center[1]),
            fore_slope_deg=np.degrees(np.arcsin(np.clip(rot@(forward@neutral),-1,1))),
            outer_slope_deg=np.degrees(np.arcsin(np.clip(rot@(outer@neutral),-1,1))),
            ankle_target=t["requested_joint_targets"][i,e,ankle],ankle_actual=t["joint_positions"][i,e,ankle],
            left_N=-t["foot_force_world"][i,e,0,2],left_contact=int(t["contact"][i,e,0]))
    return rows,zs,bottom


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--replay",type=Path)
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    info,t,_=load_run(PARENT,1003,"baseline",BASE_HASH)
    anchors=[touchdown(t,e) for e in (0,1)]
    assert anchors==[72,54]
    rows,z,bottom=geometry(t,info)
    pairs=[]
    for k in range(-min(anchors),min(len(t["active"])-a for a in anchors)):
        a,b=[rows[anchor+k,e] for e,anchor in enumerate(anchors)]
        diffs={key:float(b[key]-a[key]) for key in ("minimum_mm","center_mm","tilt_mm","ankle_target","ankle_actual")}
        assert np.isclose(diffs["minimum_mm"],diffs["center_mm"]+diffs["tilt_mm"])
        dz=(z[anchors[1]+k,1]-z[anchors[0]+k,0])[bottom]
        pairs.append(dict(relative=k,**diffs,fraction_sole_points_lower_in_0=float((dz>0).mean()),min_point_difference_mm=dz.min(),max_point_difference_mm=dz.max()))
    with (ROOT/"records/reports/walk-right-landing/motion.csv").open() as f:
        previous=[r for r in csv.DictReader(f) if r["group"]=="parent"]
    assert len(previous)==len(rows)
    assert max(abs(rows[int(r["step"])-1,int(r["env"])]["minimum_mm"]-float(r["sole_gap_mm"])) for r in previous)<.001
    choices=[]
    for width in (.25,.5,1.):
        variants,_,mask=geometry(t,info,band_mm=width)
        for k in (-24,-15,-8,0):
            a,b=[variants[anchor+k,e] for e,anchor in enumerate(anchors)]
            choices.append(dict(band_mm=width,vertices=int(mask.sum()),relative=k,
                center_difference=b["center_mm"]-a["center_mm"],tilt_difference=b["tilt_mm"]-a["tilt_mm"]))
    write_csv(out/"center-check.csv",choices)
    scans=[]
    for start in (-54,-24,-16):
        before=[r for r in pairs if start<=r["relative"]<0]
        for key,th in (("minimum_mm",.5),("center_mm",.5),("tilt_mm",.5),("ankle_target",.025),("ankle_actual",.025)):
            for scale in (.75,1,1.25):
                idx=first_pair(np.array([r[key] for r in before]),th*scale)
                scans.append(dict(start=start,signal=key,threshold=th*scale,onset=None if idx is None else start+idx))
    write_csv(out/"differences.csv",pairs)
    write_csv(out/"onsets.csv",scans)
    write_csv(out/"parent.csv",[dict(relative=i-anchors[e],**r) for (i,e),r in rows.items()])

    onset=next(r["onset"] for r in scans if r["start"]==-16 and r["signal"]=="center_mm" and r["threshold"]==.5)
    idx=anchors[0]+onset
    gain=pairs[onset+min(anchors)]["center_mm"]
    names=info["model_metadata"]["joint_names"].split(",")
    ranking=[]
    for j,name in enumerate(names):
        if not name.startswith("left_"):
            continue
        trial,_,_=geometry(t,info,(j,.005))
        slope=(trial[idx,0]["center_mm"]-rows[idx,0]["center_mm"])/.005
        if abs(slope)<1e-5 or abs(gain/slope)>.10:
            continue
        delta=float(gain/slope)
        shifted,shiftz,_=geometry(t,info,(j,delta))
        lift=(shiftz[idx,0]-z[idx,0])[bottom]
        ranking.append(dict(joint=name,delta_rad=delta,center_gain_mm=shifted[idx,0]["center_mm"]-rows[idx,0]["center_mm"],
            smallest_point_gain_mm=float(lift.min()),largest_point_gain_mm=float(lift.max())))
    winner=max(ranking,key=lambda r:r["smallest_point_gain_mm"])

    plan=dict(parent_sha256=sha(PARENT_PLAN),seed=1003,env=0,joint=winner["joint"],delta=winner["delta_rad"],
              start=idx+1,end=anchors[0]+1)
    if not args.replay:
        write_csv(out/"sensitivity.csv",ranking)
        (out/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    else:
        assert plan==json.loads((out/"plan.json").read_text())
        results=[]
        probe_rows=[]
        audit=[]
        for seed in (1001,1002,1003):
            orig,base,_=load_run(PARENT,seed,"baseline",BASE_HASH)
            rep,test,folder=load_run(args.replay,seed,"baseline",BASE_HASH)
            reset=matched_reset(base,test,orig,rep)
            assert rep["first_step_probe"]==orig["first_step_probe"] and rep["stance_load_probe"]==orig["stance_load_probe"]
            receipt=rep["sole_height_probe"]
            assert receipt["plan_sha256"]==sha(out/"plan.json")
            active_steps=list(range(plan["start"],plan["end"]+1)) if seed==plan["seed"] else []
            assert receipt["applied_steps"]==active_steps
            expect=test["policy_joint_targets"].copy()
            rk=names.index("right_knee")
            lk=names.index("left_knee")
            length=rep["first_step_probe"]["duration_steps"]
            expect[:,:,rk]=base["requested_joint_targets"][:,:,rk]
            expect[:length,:,lk]=base["requested_joint_targets"][:length,:,lk]
            if active_steps:
                expect[plan["start"]-1:plan["end"],plan["env"],names.index(plan["joint"])]+=plan["delta"]
            np.testing.assert_array_equal(expect,test["requested_joint_targets"])
            stop=np.load(folder/"stop-trace.npz")
            np.testing.assert_array_equal(stop["requested_joint_targets"],stop["policy_joint_targets"])
            audit.append(dict(seed=seed,max_initial_obs_difference=reset,intervened_steps=active_steps,trace_sha256=sha(folder/"forward-trace.npz")))
            for group,tr in (("parent",base),("probe",test)):
                for e in (0,1):
                    c=tr["contact"][tr["active"][:,e],e]
                    a=touchdown(tr,e)
                    n=0
                    if a is not None:
                        for l,r in c[a:]:
                            if l or not r: break
                            n+=1
                    results.append(dict(seed=seed,env=e,group=group,right_landing=None if a is None else a+1,
                        left_off_from_landing=n,confirmed_switch=swing_events(c)[2],steps=len(c),
                        falls=int(tr["fell_over"][:len(c),e].any()),mean_vx=float(tr["velocity"][:len(c),e,0].mean())))
                if seed==1003:
                    g=geometry(tr,rep)[0] if group=="probe" else rows
                    joint=names.index(plan["joint"])
                    for (i,e),record in g.items():
                        own=touchdown(tr,e)
                        probe_rows.append(dict(group=group,relative=i-anchors[e],relative_own=None if own is None else i-own,
                            hip_roll_target=tr["requested_joint_targets"][i,e,joint],hip_roll_actual=tr["joint_positions"][i,e,joint],**record))
        write_csv(out/"outcomes.csv",results)
        write_csv(out/"effect.csv",probe_rows)
        (out/"checks.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    main()
