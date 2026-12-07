"""Branch two originals and one support-side hip correction from the first live edge event."""
import argparse, csv, json
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import warp as wp
from getup_release_scene_state import SceneReleaseSnapshot
from getup_front_edge_hip import FrontEdgeHip
from getup_forward_support_feedback import ForwardSupportFeedback
from getup_measured_route_control import MeasuredRise
from check_getup_early_settled_dwell import Replay
from replay_training_head_floor import rollout
from evaluate_getup_dual_pose_route import guarded_actor
from screen_getup_terminal_height_reserve import ROOT, checked, geometry

OUT=ROOT/"records/reports/getup-front-edge-hip-training"

def duplicate(state):
    clone=copy(state)
    prev=state.replay;law=Replay(state.config)
    law.count=prev.count;law.entry=prev.entry
    law.integral=prev.integral.copy();law.history=prev.history.copy()
    law.law.reference=dict(prev.law.reference);clone.replay=law
    return clone

def main(seed,world,compare_horizon=False,allocation=False,entry_only=False,stand_history=False,com_wait=False,neck_slew=False,capture_step=False,exact_neck=False,official_step=False,runtime_step=False,moving_edge=False,zero_speed=False,pressure_share=False,pressure_planar=False,pressure_patch=False,path_window=False,outward_force=False,counter_moment=False,pitch_hold=False):
    outward_force=outward_force or counter_moment or pitch_hold
    pressure_planar=pressure_planar or pressure_patch
    paired_pressure=pressure_planar or counter_moment
    pressure_share=pressure_share or pressure_planar or outward_force
    official_step=official_step or runtime_step or moving_edge or zero_speed
    capture_step=capture_step or official_step
    neck_slew=neck_slew or exact_neck
    pre_stand_fork=neck_slew or capture_step or pressure_share
    standing_fork=stand_history or com_wait or path_window
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    source=nodes[f"nominal_low_friction_roll_multi_entry_bank_s{seed}"]
    f=checked(ROOT/source["collection"],source["collection_sha256"]);col=json.loads(f.read_bytes())
    cfgref=nodes["getup_dwell_timing"];cfg=json.loads(checked(ROOT/cfgref["protocol"],cfgref["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"];addr=np.array(col["qpos_joint_addresses"])
    config=dict(model=model,addr=addr,names=names,home=np.asarray(cfg["environment"]["model_home"],np.float32),
        stand=np.asarray(cfg["policy_home"]["stand-and-base"],np.float32),limits=np.asarray(cfg["environment"]["joint_limits"],np.float32),
        gate=cfg["upright_transfer"],actor=guarded_actor(cfg["models"]["stand-and-base"],"cpu"),
        legs=[j for j,n in enumerate(names) if n.startswith(("left_","right_"))])
    def edge(scale=1.):return FrontEdgeHip(ForwardSupportFeedback(model,addr,names),names,addr,horizon_scale=scale)
    part=next(c for c in col["chunks"] if c["first"]<=175<=c["last"])
    with np.load(checked(f.parent/part["file"],part["sha256"])) as z:
        q=z["qpos"][175-part["first"],world];velocity=z["qvel"][175-part["first"],world]
    out=OUT.with_name("getup-front-edge-horizon-training") if compare_horizon else OUT
    if allocation:out=OUT.with_name("getup-knee-capacity-training")
    if stand_history:out=OUT.with_name("getup-stand-history-training")
    if path_window:out=OUT.with_name("getup-path-window")
    if com_wait:out=OUT.with_name("getup-stand-forward-speed-training")
    if neck_slew:out=OUT.with_name("getup-supported-neck-slew-training")
    if capture_step:out=OUT.with_name("getup-capture-step-training")
    if exact_neck:out=OUT.with_name("getup-neck-event-replay")
    if official_step:
        out=OUT.with_name("getup-official-capture-step")
        np.testing.assert_array_equal(cfg["policy_home"]["stand-and-base"],cfg["policy_home"]["forward-official"])
        official_actor=guarded_actor(cfg["models"]["forward-official"],"cpu")
    if pressure_share:out=OUT.with_name("getup-pressure-share")
    if pressure_planar:out=OUT.with_name("getup-pressure-planar")
    if pressure_patch:out=OUT.with_name("getup-pressure-patch")
    if outward_force:out=OUT.with_name("getup-outward-force")
    if counter_moment:out=OUT.with_name("getup-braking-moment")
    if pitch_hold:out=OUT.with_name("getup-predictive-pitch")
    if zero_speed:out=OUT.with_name("getup-walk-zero-request")
    if moving_edge:out=OUT.with_name("getup-moving-edge-capture")
    if runtime_step:
        from getup_runtime_forward_reference import RuntimeForwardReference
        runtime_actor=RuntimeForwardReference(names,config["stand"])
        out=OUT.with_name("getup-runtime-capture-step")
    folder=out/f"seed-{seed}-world-{world}";folder.mkdir(parents=True,exist_ok=True)
    state=None;start=None;forked=False;detect=edge(1.5 if compare_horizon or allocation else 1.);base_detect=edge(1.5 if allocation else 1.);receipt=dict(seed=seed,world=world,entry=None,compare_horizon=compare_horizon,source=source["collection_sha256"],protocol=cfgref["protocol_sha256"])
    cache=None
    if allocation or standing_fork or pre_stand_fork:
        from getup_native_training_entry import TrainingEntry
        cache=TrainingEntry(seed,world,source["collection_sha256"],cfgref["protocol_sha256"])
        if (standing_fork or pre_stand_fork) and not cache.saved:
            raise FileNotFoundError(f"Missing same-release entry for seed {seed}, world {world}. Restore the saved native entry first.")
    class EntryReady(Exception):pass
    def corrected(command,prior,event):
        j,offset,_,_=event;lo,hi=config["limits"][j]
        return float(np.clip(command[j]+offset,max(lo,prior[j]-.04),min(hi,prior[j]+.04)))
    def knee_request(law,pose,command,prior,hip):
        if hip is None or abs(corrected(command,prior,hip)-command[hip[0]])>3e-5:return None
        knee=law.joint_request(pose,"knee")
        if knee and abs(corrected(command,prior,knee)-command[knee[0]])>3e-5:return knee
        return None
    prefix_rows=[];prefix_poses=[];prefix_commands=[]
    watch=None;limiter=None;point_recorder=None
    if pressure_share:
        from record_loaded_contact_points import PointRecorder
        from getup_pressure_transfer import PressureTransfer
        point_recorder=PointRecorder()
        if pitch_hold:
            from getup_pitch_rate_hold import PitchRateHold
            crit=cfg["environment"]["criteria"]
            config.update(control_dt=crit["step_dt"],angular_limit=crit["angular_speed_max_rad_s"],
                          hold_first_state=550-round(crit["hold_seconds"]/crit["step_dt"])+1)
            pressure=PitchRateHold(config)
        elif outward_force:
            from getup_outward_force import OutwardForce
            pressure=OutwardForce(config)
        else:
            pressure=PressureTransfer(config)
        pressure.planar=pressure_patch
    if capture_step:
        from getup_capture_step_request import CaptureStepRequest
        watch=CaptureStepRequest(config,moving_edge=zero_speed)
        if moving_edge: alternate_watch=CaptureStepRequest(config,moving_edge=True)
    if exact_neck:
        from getup_supported_neck_slew import SupportedNeckSlew
        limiter=SupportedNeckSlew(model,names)
    def observe(control,forces,pose,tilt):
        if control<300 or forked:return
        prefix_rows.append([control,*forces,pose[2],tilt]);prefix_poses.append(pose.copy())
        if pressure_share:pressure.observe(control,forces[1:4],pose[2],tilt)
        if watch is not None:watch.observe(control,forces[1:4],pose[2],tilt)
        if moving_edge:alternate_watch.observe(control,forces[1:4],pose[2],tilt)
    warmup_changes=[]
    def controller(env,protocol,k,original,addresses,last,previous,native,meter):
        nonlocal state,start,forked
        def sensed():
            return (env.sim.data.qpos[0].cpu().numpy().copy(),env.sim.data.qvel[0].cpu().numpy().copy(),
                env.obs_buf["actor"][0].cpu().numpy().copy(),bool(env.scene["head_ground_contact"].data.found[0].any()))
        pose,v,x,head=sensed();prev=previous[0].cpu().numpy().copy();load=np.array(last[3:6])
        if state is None and cache and cache.saved:
            if k!=cache.saved["control"]:return prev
            state,load=cache.restore(k,env,config,previous)
            prev=previous[0].cpu().numpy().copy();pose,v,x,head=sensed()
            start=k;receipt.update(entry=k,entry_proof=cache.saved,entry_source="disk")
            if entry_only:raise EntryReady
        elif state is None and k<=190:
            state,_=MeasuredRise.from_sensors(model,protocol,config,pose,load,0,prev)
            if state is not None:
                start=k;receipt["entry"]=k
                if cache:
                    receipt.update(entry_proof=cache.capture(k,env,state,previous,load),entry_source="captured")
                    if entry_only:raise EntryReady
        if state is None:return prev
        prior_armed,prior_count=detect.armed,detect.count
        trig=detect.read(pose,v,load) if k>=300 and not forked else None
        base_prior=(base_detect.armed,base_detect.count)
        base_trig=base_detect.read(pose,v,load) if (compare_horizon or allocation) and k>=300 and not forked else None
        branch=bool(trig or base_trig)
        if allocation and trig:
            nominal=duplicate(state).step(k-start,pose,v,x,prev,load[1:],head)
            branch=knee_request(detect,pose,nominal,prev,trig) is not None
        if standing_fork and not forked:
            probe=duplicate(state)
            probe.step(k-start,pose,v,x,prev,load[1:],head)
            branch=state.replay.entry is None and probe.replay.entry is not None
        if pre_stand_fork:branch=(k==300)
        if (capture_step or exact_neck or pressure_share) and k>=300 and not forked:
            if pressure_share:
                before_pressure=copy(pressure)
                probe=duplicate(state);preview=probe.step(k-start,pose,v,x,prev,load[1:],head)
                last_points=point_recorder.points[-1] if point_recorder.points else np.empty((0,5))
                if paired_pressure:
                    alternate_preview=preview.copy()
                    alternate_pressure=copy(before_pressure);alternate_pressure.planar=True;alternate_pressure.patches=pressure_patch
                    if counter_moment:alternate_pressure.counter_moment=True
                    alternate_pressure.adjust(k,pose,v,prev,alternate_preview,last_points,state.replay.entry is not None)
                branch=pressure.adjust(k,pose,v,prev,preview,last_points,state.replay.entry is not None) is not None
                if paired_pressure:
                    branch=bool(np.max(abs(alternate_preview-preview))>3e-5)
                    shared_pressure_target=preview.copy()
            elif capture_step:
                if moving_edge:
                    # Preserve both event histories before consuming the fork packet so each branch consumes it once.
                    saved_rules=[{a:copy(getattr(w,a)) for a in ("support_samples","armed_at","crossings","start","stopped","active","edge_history")} for w in (watch,alternate_watch)]
                    alt=alternate_watch.request(k,pose,v,load,state.replay.entry is not None)
                branch=watch.request(k,pose,v,load,state.replay.entry is not None)
                if moving_edge:branch=branch or alt
            else:
                probe=duplicate(state)
                preview=probe.step(k-start,pose,v,x,prev,load[1:],head)
                branch=limiter.apply(pose,v,load,preview,prev,probe.replay.entry is not None) is not None
            if k==550:branch=True
        if branch and not forked:
            forked=True
            term=env.action_manager.get_term("joint_pos");mem=SimpleNamespace(previous=previous.clone())
            snap=SceneReleaseSnapshot(env,mem,2*1024**3);proof=snap.verify()
            receipt.update(fork_control=k,fork=proof,arms={})
            comparison_role="first-stand-history" if stand_history else "front-hip"
            if path_window:comparison_role="path-window"
            if com_wait:comparison_role="wait-forward-speed"
            if neck_slew:comparison_role="supported-neck-slew"
            if capture_step:comparison_role="forward-capture-step"
            if official_step:comparison_role="official-forward-capture"
            if pressure_share:comparison_role="pressure-share"
            if pressure_planar:comparison_role="planar-pressure-share"
            if pressure_patch:comparison_role="contact-patch-pressure"
            if outward_force:comparison_role="outward-force"
            if counter_moment:comparison_role="braking-moment"
            if pitch_hold:comparison_role="predictive-pitch"
            if zero_speed:comparison_role="zero-speed-walk"
            if moving_edge:comparison_role="moving-front-preview"
            if runtime_step:comparison_role="runtime-forward-capture"
            for role in ("original-a","original-b",comparison_role):
                assert snap.restore()==proof;law=duplicate(state);candidate=role==comparison_role
                policy=edge(1.5 if allocation or (compare_horizon and candidate) else 1.)
                policy.armed,policy.count=(prior_armed,prior_count) if candidate or not compare_horizon else base_prior
                request=None
                if pressure_share:
                    branch_pressure=copy(before_pressure)
                    branch_pressure.planar=pressure_patch or (pressure_planar and candidate)
                    branch_pressure.patches=pressure_patch and candidate
                    if counter_moment:branch_pressure.counter_moment=candidate
                    branch_points=PointRecorder()
                    starting_points=point_recorder.points[-1].copy() if point_recorder.points else np.empty((0,5))
                if path_window or outward_force:
                    from record_ground_reaction import GroundReactionRecorder
                    ground_recorder=GroundReactionRecorder()
                if capture_step and (candidate or official_step):
                    from getup_capture_step_request import CaptureStepRequest
                    request=CaptureStepRequest(config)
                    if runtime_step:request.forward_actor=runtime_actor if candidate else official_actor
                    elif official_step and candidate:request.forward_actor=official_actor
                    for attr in ("support_samples","armed_at","crossings","start","stopped","active"):
                        setattr(request,attr,getattr(watch,attr))
                    if moving_edge:
                        request.forward_actor=official_actor
                        request.moving_edge=candidate
                        for attr,value in saved_rules[int(candidate)].items():
                            setattr(request,attr,copy(value))
                    if zero_speed:
                        # Both branches switch to the same walk actor at the same moving-edge event.
                        request.forward_actor=official_actor
                        request.moving_edge=True
                        request.edge_history=watch.edge_history.copy()
                        request.forward_speed=0. if candidate else .20
                    law.config=dict(config,actor=request.actor)
                    law.replay.r=law.config
                if neck_slew and candidate:
                    from getup_supported_neck_slew import SupportedNeckSlew
                    neck_limiter=SupportedNeckSlew(model,names)
                loads=load.copy();rows=list(prefix_rows);poses=list(prefix_poses);commands=list(prefix_commands);changed=[]
                def capture(*args,**kwargs):
                    nonlocal loads
                    result=native(*args,**kwargs)
                    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                        meter.capture()
                        if path_window or outward_force:ground_recorder.capture(step,meter)
                        if pressure_share:branch_points.capture(step,meter)
                    forces=(wp.to_torch(meter.normal)[0]/meter.weight).cpu().numpy().copy();loads=forces[1:4]
                    p=env.sim.data.qpos[0].cpu().numpy().copy();tilt=np.degrees(np.arccos(np.clip(1-2*(p[4]**2+p[5]**2),-1,1)))
                    if pressure_share:branch_pressure.observe(step,loads,p[2],tilt)
                    if request is not None:request.observe(step,loads,p[2],tilt)
                    rows.append([step,*forces,p[2],tilt]);poses.append(p);return result
                with patch.object(env.sim,"step",capture):
                    for step in range(k,551):
                        p,speed,obs,hd=sensed();prior=mem.previous[0].cpu().numpy().copy()
                        event=None if standing_fork or pre_stand_fork else policy.read(p,speed,loads)
                        if stand_history and candidate and step==k:
                            # Only the first standing observation gets the preceding physical target in standing coordinates.
                            law.replay.history[:]=prior-config["stand"]
                        if path_window and candidate and step-k<30:
                            # Isolate the existing rise controller through the 600ms observation window.
                            # This changes only when standing can start, then restores the usual entry rule.
                            assert law.replay.entry is None
                            law.replay.count=min(law.replay.count,config["gate"]["consecutive"]-2)
                        if com_wait and candidate and law.replay.entry is None and step-k<5:
                            # Give the existing trajectory up to five control packets while COM moves forward.
                            import mujoco
                            d=policy.kin.data;d.qpos[:]=p;d.qvel[:]=speed
                            mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
                            axis=d.xmat[policy.kin.root].reshape(3,3)[:2,0]
                            forward=float(d.subtree_linvel[policy.kin.root,:2]@axis/np.linalg.norm(axis))
                            if forward>0:
                                limit=config["gate"]["consecutive"]-2
                                law.replay.count=min(law.replay.count,limit)
                                receipt.setdefault("forward_wait",[]).append([step,forward])
                        if step==k and not (standing_fork or pre_stand_fork):
                            expected=trig if candidate or not compare_horizon else base_trig
                            assert (event is None)==(expected is None)
                            if expected:np.testing.assert_allclose(event,expected,rtol=0,atol=1e-6)
                        neutral=None
                        if request is not None and request.request(step,p,speed,loads,law.replay.entry is not None):
                            # Replay a neutral packet on a copy to separate motor authority from subsequent physical drift.
                            forward_actor=request.forward_actor
                            desired_speed=request.forward_speed
                            if zero_speed:request.forward_speed=.20
                            elif official_step:
                                request.forward_actor=official_actor if runtime_step else request.base_actor
                            else:
                                request.active=False
                            neutral=duplicate(law).step(step-start,p,speed,obs,prior,loads[1:],hd)
                            request.active=True
                            request.forward_actor=forward_actor
                            request.forward_speed=desired_speed
                            request.record_inputs=official_step
                        pressure_standing=law.replay.entry is not None
                        cmd=law.step(step-start,p,speed,obs,prior,loads[1:],hd)
                        if pressure_share and (candidate or paired_pressure):
                            ch=branch_pressure.adjust(step,p,speed,prior,cmd,branch_points.points[-1] if branch_points.points else starting_points,pressure_standing)
                            if ch:changed.append([step,*ch])
                        if request is not None:request.record_inputs=False
                        if neutral is not None:
                            j=int(np.argmax(abs(cmd-neutral)))
                            changed.append([step,j,request.forward_speed,0.,float(neutral[j]),float(cmd[j]-neutral[j])])
                        if neck_slew and candidate:
                            change=neck_limiter.apply(p,speed,loads,cmd,prior,law.replay.entry is not None)
                            if change:changed.append([step,*change])
                        if candidate and allocation and event:
                            alternate=knee_request(policy,p,cmd,prior,event)
                            if alternate:event=alternate
                        if (candidate or compare_horizon or allocation) and event:
                            j,offset,gap,derivative=event
                            old=float(cmd[j]);lo,hi=config["limits"][j]
                            cmd[j]=np.clip(old+offset,max(lo,prior[j]-.04),min(hi,prior[j]+.04))
                            changed.append([step,j,gap,derivative,offset,float(cmd[j])-old])
                        if standing_fork and step==k and candidate:
                            with np.load(folder/"original-a.npz") as original:
                                changed.extend([step,j,0.,0.,0.,float(delta)] for j,delta in enumerate(cmd-original["targets"][0]) if abs(delta)>3e-5)
                        sent=torch.as_tensor(cmd,device=env.device)[None]
                        _,_,done,timeout,_=env.step((sent-term._offset)/term._scale)
                        assert not (done|timeout).any()
                        torch.testing.assert_close(term._processed_actions,sent,atol=1e-5,rtol=0)
                        mem.previous=sent.clone();commands.append(cmd.copy())
                if standing_fork or pre_stand_fork:receipt.setdefault("standing_controls",{})[role]=None if law.replay.entry is None else start+law.replay.entry-175
                if request is not None:receipt["capture_request"]=dict(armed_at=request.armed_at,start=request.start,requested_packets=len(changed))
                if official_step:
                    trace=dict(armed_at=request.armed_at,start=request.start,requested_packets=len(changed))
                    receipt.setdefault("capture_request_by_role",{})[role]=trace
                    np.savez_compressed(folder/(role+"-inference.npz"),observations=np.asarray(request.inputs,np.float32).reshape(-1,61),
                        outputs=np.asarray(request.outputs,np.float32).reshape(-1,14))
                    assert len(request.inputs)==len(changed)
                if capture_step or exact_neck or pressure_share:
                    assert len(prefix_rows)==(k-300)*5 and len(prefix_commands)==k-300
                    receipt["common_prefix_physics_samples"]=len(prefix_rows)
                if pressure_share:
                    branch_points.save(folder/(role+"-solved-points.npz"))
                    np.save(folder/"fork-points.npy",starting_points)
                if path_window or outward_force:ground_recorder.save(folder/(role+"-ground.npz"))
                output=folder/(role+".npz")
                np.savez_compressed(output,measurements=rows,qpos=poses,targets=commands,changes=np.array(changed).reshape(-1,6))
                receipt["arms"][role]=dict(physics_steps=len(rows),changed_controls=len({r[0] for r in changed if abs(r[-1])>3e-5}))
            assert snap.restore()==proof
        command=state.step(k-start,pose,v,x,prev,load[1:],head)
        if paired_pressure and k>=300 and not forked:command=shared_pressure_target
        if allocation and trig:
            j=trig[0];old=float(command[j]);command[j]=corrected(command,prev,trig)
            if abs(command[j]-old)>3e-5:warmup_changes.append(k)
        if (capture_step or exact_neck or pressure_share) and k>=300 and not forked:prefix_commands.append(command.copy())
        return command
    try:
        a,poses,dt,_=rollout(cfg,seed,q,np.repeat(q[None],376,axis=0),addr,velocity,175,target_provider=controller,physics_observer=observe if (capture_step or exact_neck or pressure_share) else None,contact_recorder=point_recorder)
    except EntryReady:
        (folder/"entry.json").write_text(json.dumps(receipt,indent=2));print(seed,world,receipt["entry_source"],flush=True);return
    receipt["pre_branch_hip_updates"]=warmup_changes
    assert dt==.004 and a[-1,0]==550
    if not forked:np.savez_compressed(folder/"unmodified.npz",measurements=a,qpos=poses)
    receipt["triggered"]=forked
    (folder/"receipt.json").write_text(json.dumps(receipt,indent=2));print(seed,world,receipt.get("fork_control"),receipt.get("arms"))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("seed",type=int,choices=[1262,1263]);parser.add_argument("world",type=int)
    parser.add_argument("--compare-horizon",action="store_true")
    parser.add_argument("--allocation",action="store_true");parser.add_argument("--entry-only",action="store_true")
    parser.add_argument("--stand-history",action="store_true")
    parser.add_argument("--com-wait",action="store_true")
    parser.add_argument("--neck-slew",action="store_true")
    parser.add_argument("--capture-step",action="store_true")
    parser.add_argument("--exact-neck",action="store_true")
    parser.add_argument("--official-step",action="store_true")
    parser.add_argument("--runtime-step",action="store_true")
    parser.add_argument("--moving-edge",action="store_true")
    parser.add_argument("--zero-speed",action="store_true")
    parser.add_argument("--pressure-share",action="store_true")
    parser.add_argument("--pressure-planar",action="store_true")
    parser.add_argument("--pressure-patch",action="store_true")
    parser.add_argument("--path-window",action="store_true")
    parser.add_argument("--outward-force",action="store_true")
    parser.add_argument("--counter-moment",action="store_true")
    parser.add_argument("--pitch-hold",action="store_true")
    args=parser.parse_args();main(args.seed,args.world,args.compare_horizon,args.allocation,args.entry_only,args.stand_history,args.com_wait,args.neck_slew,args.capture_step,args.exact_neck,args.official_step,args.runtime_step,args.moving_edge,args.zero_speed,args.pressure_share,args.pressure_planar,args.pressure_patch,args.path_window,args.outward_force,args.counter_moment,args.pitch_hold)
