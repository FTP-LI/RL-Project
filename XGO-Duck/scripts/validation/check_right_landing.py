"""Compare original foot trajectories at first right touchdown after a left swing."""
import argparse
import json
import sys
import mujoco
from pathlib import Path
import numpy as np
from analyze_first_reference_step import BASE_HASH, load_run, matched_reset
from analyze_first_walk_comparison import write_csv
from analyze_baseline_forward_amplitude import swing_events
from check_second_switch import PARENT,PARENT_PLAN,stages
from replay_first_walk_comparison import sha


def touchdown(t,e):
    _,land=stages(t,e)
    if land is None:
        return None
    c=t["contact"][:,e]
    swing=np.flatnonzero(c[land:,0]&~c[land:,1])
    if not len(swing):
        return None
    off=land+int(swing[0])
    on=np.flatnonzero(c[off+1:,1])
    return off+1+int(on[0]) if len(on) else None


def kinematics(t,e):
    z=1000*t["foot_positions"][:,e,0,2]
    vz=np.diff(z,prepend=np.nan)/.02
    return z,vz,1000*t["velocity"][:,e,1]


def sole_clearance(trace,info,model):
    # Translation cancels when anchoring the rigid foot mesh to its recorded site.
    # Independently reconstruct the other site and reject a mismatched kinematic chain.
    names=info["model_metadata"]["joint_names"].split(",")
    joints=[model.jnt_qposadr[model.joint(n).id] for n in names]
    geom=model.geom("left_foot_collision").id
    mesh=model.geom_dataid[geom]
    first,count=model.mesh_vertadr[mesh],model.mesh_vertnum[mesh]
    vertices=model.mesh_vert[first:first+count]
    left,right=[model.site(n).id for n in ("left_foot","right_foot")]
    d=mujoco.MjData(model)
    gap=np.empty(trace["contact"].shape[:2])
    errors=[]
    for i,e in np.ndindex(gap.shape):
        d.qpos[3:7]=trace["root_quaternion"][i,e]
        d.qpos[joints]=trace["joint_positions"][i,e]
        mujoco.mj_kinematics(model,d)
        feet=trace["foot_positions"][i,e]
        errors.append(np.linalg.norm(feet[1]-feet[0]-d.site_xpos[right]+d.site_xpos[left]))
        dz=feet[0,2]-d.site_xpos[left,2]
        gap[i,e]=1000*(dz+d.geom_xpos[geom,2]+(vertices@d.geom_xmat[geom].reshape(3,3)[2]).min())
    assert max(errors)<1e-5
    return gap,float(max(errors))


def first_pair(d,limit):
    hits=np.flatnonzero((np.abs(d[:-1])>=limit)&(np.abs(d[1:])>=limit)&(d[:-1]*d[1:]>0))
    return int(hits[0]) if len(hits) else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--probe",type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    xml=Path(sys.prefix).parent/"src/mjlab_microduck/robot/xgoduck/robot_walk.xml"
    model=mujoco.MjModel.from_xml_path(str(xml))
    info,t,_=load_run(PARENT,1003,"baseline",BASE_HASH)
    anchors=[touchdown(t,e) for e in (0,1)]
    assert anchors==[72,54]
    clearance,_=sole_clearance(t,info,model)
    signals=[(*kinematics(t,e),clearance[:,e]) for e in (0,1)]
    scans=[]
    for start in (1-min(anchors),-15,-8):
        ks=np.arange(start,0)
        for j,(name,unit,threshold) in enumerate((("site_height","mm",.5),("site_vz","mm/s",10),("body_vy","mm/s",30),("sole_gap","mm",.5))):
            d=signals[1][j][anchors[1]+ks]-signals[0][j][anchors[0]+ks]
            for scale in (.75,1.,1.25):
                index=first_pair(d,threshold*scale)
                scans.append(dict(start=start,signal=name,unit=unit,threshold=threshold*scale,first=int(ks[index]) if index is not None else None))
    selected=next(r["first"] for r in scans if r["start"]==-8 and r["signal"]=="body_vy" and r["threshold"]==30)
    i,b=[a+selected for a in anchors]
    plan=dict(parent_plan_sha256=sha(PARENT_PLAN),cases=[dict(seed=1003,env=0,after_step=i+1,
         delta_body_y_m_s=float(t["velocity"][b,1,1]-t["velocity"][i,0,1]))])
    planfile=out/"pulse.json"
    if not args.probe:
        planfile.write_text(json.dumps(plan,indent=2)+"\n")
        write_csv(out/"onsets.csv",scans)
    else:
        assert plan==json.loads(planfile.read_text())
    rows=[]
    outcomes=[]
    audits=[]
    for seed in (1001,1002,1003):
        parent_info,parent,_=load_run(PARENT,seed,"baseline",BASE_HASH)
        groups=[("parent",parent)]
        if args.probe:
            rep,probe,_=load_run(args.probe,seed,"baseline",BASE_HASH)
            reset_delta=matched_reset(parent,probe,parent_info,rep)
            assert rep["stance_load_probe"]==parent_info["stance_load_probe"] and rep["first_step_probe"]==parent_info["first_step_probe"]
            assert rep["lateral_correction"]["plan_sha256"]==sha(planfile)
            applied=rep["lateral_correction"]["applied"]
            assert [(r["env"],r["step"]) for r in applied]==([(0,i+2)] if seed==1003 else [])
            joint_names=rep["model_metadata"]["joint_names"].split(",")
            left,right=joint_names.index("left_knee"),joint_names.index("right_knee")
            target=probe["requested_joint_targets"]
            np.testing.assert_array_equal(target[:,:,right],parent["requested_joint_targets"][:,:,right])
            duration=rep["first_step_probe"]["duration_steps"]
            np.testing.assert_array_equal(target[:duration,:,left],parent["requested_joint_targets"][:duration,:,left])
            np.testing.assert_array_equal(target[duration:,:,left],probe["policy_joint_targets"][duration:,:,left])
            other=[idx for idx in range(len(joint_names)) if idx not in (left,right)]
            np.testing.assert_array_equal(target[:,:,other],probe["policy_joint_targets"][:,:,other])
            audits.append(dict(seed=seed,start_obs_max_delta=reset_delta,applied=applied,
                               model_sha256=rep["model_sha256"],plan_sha256=sha(planfile)))
            groups.append(("pulse",probe))
        for group,trace in groups:
            if seed==1003:
                gap,fk_error=sole_clearance(trace,parent_info,model)
            for e in (0,1):
                anchor=touchdown(trace,e)
                c=trace["contact"][trace["active"][:,e],e]
                streak=0
                if anchor is not None:
                    for l,r in c[anchor:]:
                        if l or not r:
                            break
                        streak+=1
                outcomes.append(dict(seed=seed,env=e,group=group,right_land=None if anchor is None else anchor+1,
                    left_off_steps_from_land=streak,confirmed_switch=swing_events(c)[2],steps=len(c),
                    fall=int(trace["fell_over"][:len(c),e].any()),mean_vx=float(trace["velocity"][:len(c),e,0].mean())))
                if seed!=1003:
                    continue
                z,vz,vy=kinematics(trace,e)
                ref_idx=anchors[e]-5
                w,x,y,qz=parent["root_quaternion"][ref_idx,e]
                lateral=np.array([2*(x*y-w*qz),1-2*(x*x+qz*qz)])
                displacement=1000*(trace["xy"][:,e]-trace["xy"][ref_idx,e])@(lateral/np.linalg.norm(lateral))
                for step in range(1,len(c)+1):
                    idx=step-1
                    force=-trace["foot_force_world"][idx,e,:,2]
                    rows.append(dict(group=group,env=e,step=step,rel_parent=idx-anchors[e],
                        rel_own=None if anchor is None else idx-anchor,sole_gap_mm=float(gap[idx,e]),sole_gap_rate_mm_s=float((gap[idx,e]-gap[idx-1,e])/.02) if idx else None,fk_max_error_m=fk_error,left_site_mm=float(z[idx]),
                        left_vz_mm_s=None if idx==0 else float(vz[idx]),body_vy_mm_s=float(vy[idx]),
                        lateral_from_minus100_mm=float(displacement[idx]),left_N=float(force[0]),right_N=float(force[1]),left_contact=int(c[idx,0]),right_contact=int(c[idx,1])))
    write_csv(out/"motion.csv",rows)
    if args.probe:
        write_csv(out/"outcomes.csv",outcomes)
        (out/"run-checks.json").write_text(json.dumps(audits,indent=2)+"\n")


if __name__=="__main__":
    main()
