"""Test whether one early left hip pitch pulse advances shared load and trunk reorientation."""
import fcntl
import sys
from pathlib import Path
from datetime import datetime
from unittest.mock import patch
import numpy as np
import check_nominal_pre_roll_standing_snapshot as snapshot
import torch
import warp as wp
import run_low_friction_supine_transfer_reference as base
from routed_getup_sequence import GETUP
from roll_stand_walk_sequence import ROLL

ROOT, PROJECT, read, write, sha, rel = base.ROOT, base.PROJECT, base.read, base.write, base.sha, base.rel
driver, parent, rec = base.driver, base.parent, base.release.recorder
KEY='getup_left_share'
STAGE=KEY.replace('_','-')
PLAN=ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=ROOT/'records/reports'/STAGE
ROLES=('original-first','original-repeat','left-hip-pitch')
SAMPLES=ROLES
LABELS=dict(zip(('shared',*ROLES),('共同起身','原控制第一遍','原控制第二遍','释放早期左髋俯仰')))

diagnosis=read(REPORT/'archive.json')
alignment=read(ROOT/'records/reports/getup-support-interruption/alignment.json')
assert all(diagnosis['command_differences'][r]['103']['left_hip_pitch'][0]<-.08 for r in ROLES[:2])
FIRST=100
START, END=1,600

def freeze():
    j=read(PROJECT)
    node=j['goal_execution'][KEY]
    source=j['goal_execution']['nominal_low_friction_supine_target_hold_trial']
    p=read(ROOT/source['protocol'],source['protocol_sha256'])
    assert node['status']=='registered' and not PLAN.exists()
    run='duck-left-share-friction080-s1257-'+datetime.now().strftime('%Y%m%dT%H%M%S')
    p['environment']['run_id']=run
    p['standing_pair'].update(common_snapshot_control=START,roles=list(SAMPLES))
    p.update(stage=STAGE,record='records/evaluations/'+run,maximum_unique_controls=1800-2*START,maximum_control_transitions=896*(1800-2*START),maximum_physics_substeps=5*(1800-2*START))
    p['left_hip']=dict(command=103,offset_rad=-.10,joint='left_hip_pitch',actual_pose='supine')
    p['references'][source['protocol']]=source['protocol_sha256']
    (REPORT/'early-fork-observer').mkdir(exist_ok=True)
    p['references'][rel(REPORT/'archive.json')]=sha(REPORT/'archive.json')
    write(PLAN,p)
    write(REPORT/'preflight.json',dict(observer=parent.preflight(),protocol_sha256=sha(PLAN)))
    node.update(status='sample-ready',protocol=rel(PLAN),protocol_sha256=sha(PLAN),run_id=run)
    j['staged_training_request'].update(current_protocol=rel(PLAN),current_protocol_frozen=True,current_stage=STAGE)
    write(PROJECT,j)

from run_getup_early_rotation import capture_before_release, restore_before_release

def collect(env,p,actors,folder,observer,watch,ledger,candidate_gate=None,sample_hook=None,retry_policy=None,swing_offset=None,raw_selector=None,observation_selector=None,middle_role=None,new_right_actor=None,right_in_middle=False,physical_override=None,middle_override=None):
    slot=actors[p['common_getup_slot']]
    right=actors['getup-right-side']
    if new_right_actor is not None:
        original_right=right
        class SelectedRight(torch.nn.Module):
            def forward(self,obs):
                active=(role==ROLES[-1]) or (right_in_middle and role==middle_role)
                policy=new_right_actor if active else original_right
                return policy(obs)
        right=SelectedRight()
    actor=parent.route.routes({'reference-a':slot,'reference-b':slot,'candidate':right},actors['getup-fallback'],lambda:env.common_step_counter,p)['candidate']
    names=p['walking']['joint_names']
    cols=list(range(len(names))) if retry_policy is not None else [names.index(p['left_hip']['joint'])]
    if swing_offset is not None:cols=[names.index(name) for name in p['left_hip']['swing_joints']]
    n=env.num_envs
    term=env.action_manager.get_term('joint_pos')

    low,high=torch.as_tensor(p['environment']['joint_limits'],device=env.device)[cols].T
    worlds=sorted({r[name] for rows in alignment['results'].values() for r in rows for name in ('scene','matched')})
    actuator,=env.scene['robot'].actuators
    motors=actuator._global_ctrl_ids[[list(actuator._target_names).index(n) for n in ['right_hip_pitch','right_knee']]]
    meter=base.SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
    native={r:[] for r in ('shared',*SAMPLES)}
    rows=[];middle_rows=[]
    supine=torch.zeros(n,device=env.device,dtype=torch.bool)
    role='shared'
    order=iter(SAMPLES)
    class Fork(rec.StandingFork):
        def restore(self):
            nonlocal role
            state=super().restore()
            role=next(order)
            return state
    class Controller(rec.Composition):
        def action(self,k,sensed,previous):
            action=super().action(k,sensed,previous)
            handler=physical_override if role==ROLES[-1] else middle_override if role==middle_role else None
            if handler is not None:
                override=handler(env,k,action,previous,meter)
                if override is not None:
                    ids,sent=override
                    action.raw[ids]=sent
                    self.commands.history[GETUP,ids]=sent
                    return action
            if retry_policy is None or role not in (ROLES[-1],middle_role) or k not in p['left_hip']['commands']:
                return action
            gate=supine if candidate_gate is None else supine & candidate_gate(env,k,meter)
            if raw_selector is not None:gate=gate & raw_selector(action.raw)
            if observation_selector is not None:gate=gate & observation_selector(action.actor_input)
            ids=torch.where(gate & torch.as_tensor(action.mode==GETUP,device=env.device))[0]
            if len(ids):
                before=action.raw[ids].clone()
                actual=retry_policy(action.actor_input[ids])
                action.raw[ids]=actual
                self.commands.history[GETUP,ids]=actual
                journal=middle_rows if role==middle_role else rows
                journal.append((k,ids.cpu().tolist(),(actual-before).cpu().tolist()))
            return action

        def apply(self,term,previous,k,action):
            super().apply(term,previous,k,action)
            cfg=p['left_hip']
            if role not in (ROLES[-1],middle_role): return
            if k==100:
                gravity=rec.projected_gravity(rec.cpu(env.scene['robot'].data.root_link_quat_w))
                poses=np.asarray(rec.classify_release(gravity,p['environment']['criteria']['release_alignment_min']))
                supine.copy_(torch.as_tensor(poses==cfg['actual_pose'],device=env.device))
            if retry_policy is not None:return
            # At command 103 both successful references request a smaller left hip pitch.
            # Use a single bounded half-gap pulse before the observed change in trunk motion.
            if k not in cfg.get('commands',(cfg['command'],)):return
            gate=supine if candidate_gate is None else supine & candidate_gate(env,k,meter)
            ids=torch.where(gate & torch.as_tensor(action.mode==GETUP,device=env.device))[0]
            if not len(ids):return
            if swing_offset is not None:
                index=(ids[:,None],torch.as_tensor(cols,device=env.device))
                before=term._processed_actions[index].clone()
                delta=swing_offset(env,k,ids).to(before)
                target=before+delta
                valid=((target>=low)&(target<=high)).all(dim=1)
                if not valid.any():return
                ids,target,before=ids[valid],target[valid],before[valid]
                index=(ids[:,None],torch.as_tensor(cols,device=env.device))
                for field in ('_processed_actions','previous_target','projected_destination','requested_target'):
                    getattr(term,field)[index]=target
                rows.append((k,ids.cpu().tolist(),(target-before).cpu().tolist()))
                return
            if 'target_floor_rad' in cfg:
                floor=cfg['target_floor_rad']
                assert low[0]<=floor<=high[0]
                if 'max_lead_rad' in cfg:
                    address=env.sim.mj_model.joint('robot/'+cfg['joint']).qposadr[0]
                    floor=(env.sim.data.qpos[ids,address]+cfg['max_lead_rad']).clamp(min=float(low[0]),max=float(floor))
                    changed=term._processed_actions[ids,cols[0]]<floor
                    ids,floor=ids[changed],floor[changed]
                else:
                    ids=ids[term._processed_actions[ids,cols[0]]<floor]
                if not len(ids):return
            else:
                # Preserve the original full-offset admission test.
                proposed=term._processed_actions[ids,cols[0]]+cfg['offset_rad']
                ids=ids[(proposed>=low[0]) & (proposed<=high[0])]
            index=(ids[:,None],torch.as_tensor(cols,device=env.device))
            before=term._processed_actions[index].clone()
            if 'target_floor_rad' in cfg:
                target=floor[:,None] if torch.is_tensor(floor) else torch.full_like(before,floor)
            else:
                target=before+cfg['offset_rad']
            for field in ('_processed_actions','previous_target','projected_destination','requested_target'):
                getattr(term,field)[index]=target
            rows.append((k,ids.cpu().tolist(),(target-before).cpu().tolist()))
    advance,solve=env.step,env.sim.step
    factor=1
    def step(action):
        nonlocal factor
        desired=2 if 100<=env.common_step_counter<160 else 1
        if desired!=factor:
            with wp.ScopedDevice(env.sim.wp_device): env.sim.wp_model.opt.timestep.fill_(.004/desired)
            factor=desired
        return advance(action)
    def integrate():
        for _ in range(factor):
            solve()
            k=env.common_step_counter
            if k<160:
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    meter.capture()
                if sample_hook is not None:sample_hook(role,k,meter,.004/factor)
                f=wp.to_torch(meter.normal)[worlds].clone()
                torque=env.sim.data.actuator_force[worlds][:,motors].clone()
                motor_ctrl=env.sim.data.ctrl[worlds][:,motors].clone()
                native[role].append((k,.004/factor,f,torque,motor_ctrl,env.sim.data.qpos[worlds].clone(),env.sim.data.qvel[worlds].clone()))
    small=dict(p,composition=dict(p['composition'],maximum_controls=END))
    with patch.multiple(snapshot,capture_controller=capture_before_release,restore_controller=restore_before_release),patch.multiple(rec,ROLES=SAMPLES,LABELS=LABELS,CANDIDATE=None,StandingFork=Fork,Composition=Controller),patch.object(env,'step',step),patch.object(env.sim,'step',integrate):
        counters=base.release.original.CollectorLedger(ledger)
        try:
            rec.collect(env,small,dict(actors,getup=actor),folder,observer,watch,counters)
        finally:
            ledger.update(counters)
    meter.check()
    for name,samples in native.items():
        clock,dt,force,effort,motor_ctrl,qpos,qvel=zip(*samples)
        path=folder/name/'native-load-torque.npz'
        np.savez_compressed(path,control=clock,dt=dt,worlds=worlds,load_bw=torch.stack(force).cpu().numpy()/meter.weight,torque_nm=torch.stack(effort).cpu().numpy(),motor_ctrl=torch.stack(motor_ctrl).cpu().numpy(),sample_qpos=torch.stack(qpos).cpu().numpy(),sample_qvel=torch.stack(qvel).cpu().numpy())
        receipt=ledger['prefix'] if name=='shared' else ledger['branches'][name]
        receipt['native_sha256']=sha(path)
    write(folder/'hip-knee-targets.json',dict(joints=names if retry_policy is not None else [names[c] for c in cols],rows=rows))
    ledger['dose_sha256']=sha(folder/'hip-knee-targets.json')
    if middle_role is not None:
        write(folder/'middle-dose.json',dict(joints=names,rows=middle_rows))
        ledger['middle_dose_sha256']=sha(folder/'middle-dose.json')

def score():
    import run_getup_support_interruption as previous
    original_score=base.composition.recovery_and_standing
    roles=iter(ROLES)
    matched_outcomes={}
    def branch_score(plan,folder,trace,initial,physical):
        # The fork precedes release. Each branch owns its observed fall posture;
        # the legacy collector stores only the last branch at the run root.
        role=next(roles)
        labels=np.asarray(rec.classify_release(rec.projected_gravity(trace['quaternion'][FIRST-1]),
            plan['environment']['criteria']['release_alignment_min']))
        np.savez_compressed(folder/role/'release-poses.npz',poses=labels)
        got,stood,summary=original_score(plan,folder/role,trace,initial,physical)
        entered=got & stood & (trace['roll_phase'][-1]==ROLL)
        matched_outcomes[role]={str(w):dict(actual_pose=str(labels[w]),entered=bool(entered[w])) for w in (297,798,677,344)}
        return got,stood,summary
    with patch.object(base.composition,'recovery_and_standing',branch_score),patch.multiple(previous,KEY=KEY,REPORT=REPORT,START=START,ROLES=ROLES,STAGE=STAGE):
        previous.score()
    write(REPORT/"matched-outcomes.json",matched_outcomes)

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode(),patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT/"early-fork-observer",ROLES=SAMPLES,collect=collect),patch.multiple(parent,config=base.release.base.configured,PLAN=PLAN,RecordedObserver=base.weights.forward.RetryObserver),patch.object(base.release.comparison.feedback,'components',driver.isolated_components):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'freeze':freeze,'sample':driver.sample,'score':score}[sys.argv[1]]()
