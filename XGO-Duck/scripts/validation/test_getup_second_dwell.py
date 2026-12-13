"""Advance only the second constant-pose interval once the joints and both feet settle."""
import mjlab.tasks
from getup_dwell_clock import verify_path
from standing_yaw_damping import correction
import copy
import fcntl
from getup_forward_support_feedback import ForwardSupportFeedback
from screen_getup_terminal_height_reserve import geometry
from plan_getup_settled_target import terminal_transition
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import warp as wp
from getup_disk_fork import load_fork
import getup_planted_shift_control as geometry_solver
from getup_pivot_reuse import RepeatedGeometry
import test_getup_terminal_tilt as previous

route=previous.route
base=previous.physical.base
KEY='getup_second_dwell'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
START,EARLY,LATE=175,300,317
ROLES=(previous.ROLES[0],'first-support-a','first-support-b','second-dwell')
LABELS=dict(route.reference.LABELS,**dict(zip(ROLES[1:],("保留等待第一遍","保留等待第二遍","双脚站稳后结束等待"))))

def collect(env,cfg,actors,folder,observer,watch,ledger):
    ref=cfg['cached_nominal_paths'];source=route.ROOT/ref['collection']
    col=route.read(source,ref['sha256'])
    selected=[s for s in route.read(source.parent/'supported-selection.json',col['support_selection_sha256']) if s['role']==ref['role']]
    capture=route.read(route.ROOT/'records/experiments/getup-disk-fork/control-175-capture.json')
    assert capture['proof']==col['support_fork'][ref['role']]
    fields=('paths','stopped','stand_history','entries','integral','advance_clock','ready','transfer','selected_paths','knee_gaps')
    fork=late=pivot_state=None
    forecast_log=[]
    dwell=[]
    roles=iter(ROLES);proofs={};late_proofs={};selection=[];receipts=[];adjustments=[];transfers=[]
    estimator_model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    term=env.action_manager.get_term('joint_pos')
    def snapshot(control):
        info=previous.physical.gpu_sample();cap=int((info['total_mib']*cfg['composition']['observer']['gpu_memory_fraction_limit']-info['used_mib'])*1024**2)
        return base.StandingFork(env,control,actors['getup'],cap)
    class Entry(route.release.recorder.Composition):
        def action(self,k,sensed,last):
            nonlocal fork,late,pivot_state
            if k==100:self.path_role=next(roles)
            if k==START:
                if fork is None:
                    fork=snapshot(self)
                    load_fork(fork,Path.home()/'XGO-Duck/getup-disk-fork/control-175.pt.gz',capture['sha256'])
                proof=fork.restore();assert proof==capture['proof'];proofs[self.path_role]=proof
                sensed.copy_(env.obs_buf['actor']);last.copy_(term.previous_target)
            if k==LATE and self.path_role!=ROLES[0]:
                if late is None:
                    late=snapshot(self)
                    pivot_state={name:copy.deepcopy(getattr(self.pivot,name)) for name in fields}
                    pivot_state['ankle_reference']=copy.deepcopy(self.pivot.braking.reference)
                proof=late.restore()
                for name in fields:setattr(self.pivot,name,copy.deepcopy(pivot_state[name]))
                self.pivot.braking.reference=copy.deepcopy(pivot_state['ankle_reference'])
                assert proof['physical']['counters']==[LATE,5*LATE] and all(p==proof for p in late_proofs.values())
                late_proofs[self.path_role]=proof
                sensed.copy_(env.obs_buf['actor']);last.copy_(term.previous_target)
            return super().action(k,sensed,last)
    class Cached(route.PlantedShift):
        def __call__(self,env,k,action,last,meter):
            original=super().__call__(env,k,action,last,meter);role=self.folder.parent.name
            if role==ROLES[0]:return original

            if k==START:
                self.selected_paths={};self.integral={};self.ready={};self.transfer={};self.advance_clock={};self.knee_gaps={}
                self.drive_dofs=torch.as_tensor(self.addr,dtype=torch.long,device=env.device)-1
                selected_now={s['scene'] for s in self.selection}
                for s in selected:
                    w=s['world'];assert w in selected_now
                    selection.append(dict(s,role=role))
                    if not s['activated']:continue
                    p=source.parent/ref['role']/'pivot-journal'/f'supported-rise-{w}.npz'
                    assert route.sha(p)==ref['path_sha256'][str(w)]
                    with np.load(p) as z:poses=z['planned_qpos']
                    np.testing.assert_allclose(poses[0],env.sim.data.qpos[w].cpu().numpy(),atol=1e-6,rtol=0)
                    assert len(poses)<=335-START
                    alt=source.parent/cfg['alternate_role']/'pivot-journal'/p.name
                    assert route.sha(alt)==cfg['alternate_path_sha256'][str(w)]
                    with np.load(alt) as z:new=terminal_transition(poses,z['planned_qpos'][-1])
                    np.testing.assert_array_equal(new[:len(poses)],poses)
                    poses=new
                    extension=route.ROOT/'records/reports/getup-supported-neck-return'/f'world-{w}.npz'
                    assert route.sha(extension)==cfg['neck_return_paths'][str(w)]
                    with np.load(extension) as z:tail=z['planned_qpos']
                    np.testing.assert_allclose(tail[0],poses[-1],atol=1e-8,rtol=0)
                    onset=400
                    new_path=route.ROOT/'records/reports/getup-rearward-reserve'/f'world-{w}.npz'
                    assert route.sha(new_path)==cfg['rearward_paths'][str(w)]
                    with np.load(new_path) as z:tail=z['planned_qpos']
                    np.testing.assert_allclose(tail[0],poses[-1],atol=1e-7,rtol=0)
                    onset=375
                    poses=np.vstack([poses,np.repeat(poses[-1:],onset-START-len(poses),axis=0),tail])
                    verify_path(poses)
                    with np.load(p) as original_file:
                        arrays=dict(original_file)
                    arrays['planned_qpos']=poses
                    np.savez_compressed(self.folder/p.name,**arrays)
                    path=torch.as_tensor(poses[:,self.addr],dtype=last.dtype,device=env.device)
                    self.selected_paths[w]=(path,last[w].clone()-path[0]);self.integral[w]=torch.zeros_like(last[w])
            commands={} if original is None else dict(zip(*original))
            if k>=EARLY:
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    meter.capture()
                normal_bw=wp.to_torch(meter.normal)/meter.weight
                loads=normal_bw[:,2:4]
            names=cfg['walking']['joint_names'];leg=[i for i,n in enumerate(names) if n.startswith(('left_','right_'))]
            assert len(leg)==10
            if k==EARLY:
                self.braking=ForwardSupportFeedback(estimator_model,self.addr.cpu().numpy() if isinstance(self.addr,torch.Tensor) else self.addr,names)
            for w,(path,preload) in self.selected_paths.items():
                if action.mode[w]!=0:continue
                if EARLY<=k<335 and w not in self.advance_clock:
                    # Five previous commands and all remaining plateau samples must equal the last target.
                    plateau=path[k-START-5:335-START]
                    stationary=bool((plateau-plateau[-1]).abs().max()<1e-7)
                    speed=float(env.sim.data.qvel[w,self.drive_dofs].abs().max())
                    if stationary and speed<=.10 and bool(loads[w].min()>=.10):
                        self.advance_clock[w]=335-k
                clock=k+self.advance_clock.get(w,0)
                if role==ROLES[-1] and 352<=clock<375:
                    # Keep the first dwell untouched. Skip only a proven constant path segment.
                    plateau=path[clock-START-5:375-START]
                    still=bool((plateau-plateau[-1]).abs().max()<1e-7)
                    speed=float(env.sim.data.qvel[w,self.drive_dofs].abs().max())
                    if still and speed<=.10 and bool(loads[w].min()>=.10):
                        dwell.append(dict(world=w,k=k,clock=clock,skip=375-clock,peak_speed=speed,
                                          feet=loads[w].cpu().tolist()))
                        self.advance_clock[w]=self.advance_clock.get(w,0)+375-clock
                        clock=375
                feedback=clock>=335
                t=clock-START;nominal=path[min(t,len(path)-1)]+preload*max(0.,1-t/20)
                def deliver(goal):return last[w]+(goal.clamp(self.limits[:,0],self.limits[:,1])-last[w]).clamp(-.04,.04)
                sent=deliver(nominal)
                if feedback:
                    q=env.sim.data.qpos[w]
                    supported=bool((loads[w]>=.01).all()) and bool((1-2*(q[4]**2+q[5]**2))>=np.cos(np.deg2rad(25))) and bool(q[2]>=.110)
                    corr=self.integral[w]
                    if supported:
                        trial=corr[leg]+.1*(nominal[leg]-q[self.addr][leg])
                        corr[leg]=trial.clamp(-.12,.12)
                    corrected=deliver(nominal+corr)
                    brake=None
                    if clock>=400:
                        brake=self.braking.measure(w,clock,q.cpu().numpy(),env.sim.data.qvel[w].cpu().numpy(),loads[w].cpu().numpy())
                        requested=nominal+corr
                        delta=torch.tensor(brake['offset_rad'],device=env.device,dtype=requested.dtype)
                        requested[self.braking.indices]-=delta
                        old=corrected;corrected=deliver(requested)
                        brake['sign']=-1
                        brake['delivered_rad']=(corrected-old)[self.braking.indices].cpu().tolist()
                    adjustments.append(dict(head_bw=float(normal_bw[w,1]),path_control=clock,braking=brake,role=role,nominal_rad=nominal.cpu().tolist(),control=k,world=w,supported=supported,foot_load_bw=loads[w].cpu().tolist(),
                        requested_offset_rad=corr.cpu().tolist(),peak_delivered_rad=float((corrected-sent).abs().max())))
                    sent=corrected
                if clock>=400:
                    x=action.actor_input[w:w+1].clone()
                    gravity=x[0,3:6];speed=x[0,:3].norm()
                    head=bool(env.scene['head_ground_contact'].data.found[w].any())
                    gate=cfg['upright_transfer']
                    start_tilt=gate["candidate_start_deg"]  # Both repeats and candidate use 19 degrees.
                    ready=(not head and bool(loads[w].min()>=gate['min_foot_bw']) and
                           bool(q[2]>=gate['min_height_m']) and bool(speed<=gate['speed_rad_s']) and
                           bool(-gravity[2]>=gravity.norm()*np.cos(np.deg2rad(start_tilt))) and bool(gravity.norm()>0))
                    self.ready[w]=self.ready.get(w,0)+1 if ready else 0
                    required=gate['consecutive']
                    if self.ready[w]>=required and w not in self.transfer:
                        self.transfer[w]=(k,torch.zeros_like(self.home))
                    if w in self.transfer:
                        from getup_value_bootstrap import td
                        first,old_action=self.transfer[w]
                        x[:,6:20]+=self.home-self.stand_home
                        x[:,34:48]=old_action;x[:,48:]=0.
                        # Only fully blended packets count. Never use future observations or case IDs.
                        knees=[names.index(side+"_knee") for side in ("left","right")]
                        gaps=self.knee_gaps.setdefault(w,[])
                        fired=len(gaps)==3 and any(b-a>.04 and c-b>.04 for a,b,c in zip(*gaps))
                        # The same one-packet feedback is present in all three arms.
                        replaced=fired
                        if replaced:
                            x[0,[34+i for i in knees]]=last[w,knees]-self.stand_home[knees]
                        raw=actors['stand-and-base'](td('actor',x))[0]
                        self.transfer[w]=(first,raw.clone())
                        alpha=min(1.,(k-first+1)/gate['blend_controls'])
                        unmodified=sent;policy_target=self.stand_home+raw
                        usual=deliver(torch.lerp(unmodified,policy_target,alpha))
                        sent=usual
                        if not head and bool(loads[w].min()>=gate["min_foot_bw"]):
                            # Ground-horizontal lateral axis in the body frame, from measured gravity.
                            yz=gravity[1:3]
                            pitch_rate=float((-yz[1]*x[0,1]+yz[0]*x[0,2])/yz.norm().clamp_min(1e-6))
                            offset=correction(pitch_rate,cfg["environment"]["criteria"]["step_dt"])
                            if offset!=0:
                                joint=names.index("right_hip_pitch")
                                modified=usual.clone()
                                modified[joint]+=float(offset)
                                actual=usual.clone()
                                actual[joint]=deliver(modified)[joint]
                                sent=actual
                                forecast_log.append(dict(role=role,world=w,control=k,pitch_rad_s=pitch_rate,requested_offset_rad=float(offset),
                                    normal_bw=loads[w].cpu().tolist(),usual_target=usual.cpu().tolist(),
                                    corrected_target=actual.cpu().tolist(),applied=True))
                        if alpha==1.:
                            gaps.append((policy_target[knees]-sent[knees]).abs().cpu().tolist())
                            del gaps[:-3]
                        transfers.append(dict(gap_trigger=fired,history_replaced=replaced,
                            role=role,control=k,world=w,first=first,alpha=alpha,observed_speed=float(speed),
                            observed_tilt_deg=float(torch.rad2deg(torch.acos((-gravity[2]/gravity.norm()).clamp(-1,1)))),
                            height_m=float(q[2]),head=head,feet_bw=loads[w].cpu().tolist(),previous=last[w].cpu().tolist(),
                            original_target=unmodified.cpu().tolist(),standing_target=policy_target.cpu().tolist(),actual=sent.cpu().tolist()))
                before=commands[w]+self.home if w in commands else (self.home+action.raw[w]).clamp(self.limits[:,0],self.limits[:,1])
                receipts.append(dict(role=role,world=w,control=k,peak_difference_rad=float((sent-before).abs().max()),target_rad=sent.cpu().tolist()))
                commands[w]=sent-self.home
            return (list(commands),torch.stack(list(commands.values()))) if commands else None
    geometry_cache=RepeatedGeometry(geometry_solver.solve_posture)
    with patch.object(geometry_solver,"solve_posture",geometry_cache),patch.object(route.release.recorder,'Composition',Entry),patch.object(route,'PlantedShift',Cached),patch.object(route,'ROLES',ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    ledger["geometry_cache"]=dict(hits=geometry_cache.hits,misses=geometry_cache.misses,solve_seconds=geometry_cache.elapsed)
    print("GEOMETRY",ledger["geometry_cache"],flush=True)
    for name,value in [('supported-selection',selection),('supported-receipts',receipts),('settled-leg-adjustment',adjustments)]:
        p=folder/(name+'.json');route.write(p,value)
        ledger[{'supported-selection':'support_selection_sha256','supported-receipts':'support_receipts_sha256','settled-leg-adjustment':'adjustment_sha256'}[name]]=route.sha(p)
    fp=folder/"dwell.json"
    route.write(fp,dwell);ledger["dwell_sha256"]=route.sha(fp)
    fp=folder/"pitch-damping.json"
    route.write(fp,forecast_log);ledger["pitch_damping_sha256"]=route.sha(fp)
    transfer_log=folder/'standing-transfer.json';route.write(transfer_log,transfers)
    ledger['standing_transfer_sha256']=route.sha(transfer_log)
    ledger.update(support_fork=proofs,late_fork=late_proofs,late_control=LATE,disk_entry_source=cfg['disk_entry_source'])

def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT)
        node=project["goal_execution"]["getup_standing_knee_carry"]
        assert node["status"]=="reviewed" and not node["continue_training"]
        cfg=route.read(route.ROOT/node["protocol"],node["protocol_sha256"])

        assert cfg["upright_transfer"]["tilt_deg"] == cfg["environment"]["criteria"]["tilt_max_deg"] == 15
        assert cfg["upright_transfer"]["candidate_start_deg"]==19.
        cfg["knee_history"].pop("carry_until_within_rad")
        cfg["knee_history"]["fork"]=LATE
        cfg["second_dwell"]=dict(first_clock=352,end_clock=375,max_joint_speed=.10,min_each_bw=.10,prior_packets=5)
        for p in [REPORT/"screen.csv",REPORT.parent/"getup-standing-knee-carry"/"target-verdict.json"]:
            cfg["references"][route.rel(p)]=route.sha(p)
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
        cfg["environment"]["run_id"]=STAGE
        cfg["standing_pair"]["roles"]=list(ROLES)
        cfg["support_path"].update(only_change="advance constant second wait after five equal targets with low measured speed and bilateral support",
                                   prior_controller_repeats=list(ROLES[1:3]))
        for block,field in (("getup_weight_comparison","model_by_role"),("cross_comparison","roll_by_role")):
            slots=cfg[block][field]
            slots.update(dict.fromkeys(ROLES,slots[ROLES[0]]))
        assert cfg["upright_transfer"]["consecutive"]==1
        for filename in ("test_getup_second_dwell.py","screen_second_dwell.py","getup_pivot_reuse.py","standing_yaw_damping.py"):
            p=Path(__file__).with_name(filename)
            cfg["references"][route.rel(p)]=route.sha(p)
        REPORT.mkdir(parents=True,exist_ok=True)
        route.write(PLAN,cfg)
        project["goal_execution"][KEY]=dict(status="sample-ready",protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        base.main()


if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
