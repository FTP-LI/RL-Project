"""Compare two unshifted paths and an added rearward COM reserve with identical neck timing and ankle feedback."""
import copy
import fcntl
from getup_forward_support_feedback import ForwardSupportFeedback
from screen_getup_terminal_height_reserve import geometry
import csv
from plan_getup_settled_target import terminal_transition
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import warp as wp
from getup_disk_fork import load_fork,save_fork
import test_getup_terminal_tilt as previous

route=previous.route
base=previous.physical.base
KEY='getup_rearward_reserve'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
START,LATE=175,375
ROLES=(previous.ROLES[0],'unshifted-first','unshifted-repeat','rearward-reserve')
LABELS=dict(route.reference.LABELS,**dict(zip(ROLES[1:],('原重心第一遍','原重心第二遍','预留后移量'))))

def collect(env,cfg,actors,folder,observer,watch,ledger):
    ref=cfg['cached_nominal_paths'];source=route.ROOT/ref['collection']
    col=route.read(source,ref['sha256'])
    selected=[s for s in route.read(source.parent/'supported-selection.json',col['support_selection_sha256']) if s['role']==ref['role']]
    capture=route.read(route.ROOT/'records/experiments/getup-disk-fork/control-175-capture.json')
    assert capture['proof']==col['support_fork'][ref['role']]
    fields=('paths','stopped','stand_history','entries','integral')
    fork=late=pivot_state=None
    roles=iter(ROLES);proofs={};late_proofs={};selection=[];receipts=[];adjustments=[]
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
                    archive=Path.home()/'XGO-Duck/getup-disk-fork/rearward-control-375.pt.gz'
                    checksum=save_fork(late,archive)
                    aux=archive.with_name('rearward-control-375-pivot.pt');tmp=aux.with_suffix('.partial')
                    torch.save(pivot_state,tmp);tmp.replace(aux)
                    ledger['checkpoint_375']=dict(physical=archive.name,physical_sha256=checksum,
                        auxiliary=aux.name,auxiliary_sha256=route.sha(aux),pivot_fields=list(fields))
                proof=late.restore()
                for name,value in pivot_state.items():setattr(self.pivot,name,copy.deepcopy(value))
                assert proof['physical']['counters']==[LATE,5*LATE] and all(p==proof for p in late_proofs.values())
                late_proofs[self.path_role]=proof
                sensed.copy_(env.obs_buf['actor']);last.copy_(term.previous_target)
            return super().action(k,sensed,last)
    class Cached(route.PlantedShift):
        def __call__(self,env,k,action,last,meter):
            original=super().__call__(env,k,action,last,meter);role=self.folder.parent.name
            if role==ROLES[0]:return original
            if k==START:
                self.selected_paths={};self.integral={}
                selected_now={s['scene'] for s in self.selection}
                for s in selected:
                    w=s['world'];assert w in selected_now
                    selection.append(dict(s,role=role))
                    if not s['activated']:continue
                    p=source.parent/ref['role']/'pivot-journal'/f'supported-rise-{w}.npz'
                    assert route.sha(p)==ref['path_sha256'][str(w)]
                    with np.load(p) as z:poses=z['planned_qpos']
                    np.testing.assert_allclose(poses[0],env.sim.data.qpos[w].cpu().numpy(),atol=1e-6,rtol=0)
                    assert len(poses)<LATE-START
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
                    if role==ROLES[-1]:
                        new_path=REPORT/f'world-{w}.npz';assert route.sha(new_path)==cfg['rearward_paths'][str(w)]
                        with np.load(new_path) as z:tail=z['planned_qpos']
                        np.testing.assert_allclose(tail[0],poses[-1],atol=1e-7,rtol=0)
                        onset=LATE
                    poses=np.vstack([poses,np.repeat(poses[-1:],onset-START-len(poses),axis=0),tail])
                    with np.load(p) as original_file:
                        arrays=dict(original_file)
                    arrays['planned_qpos']=poses
                    np.savez_compressed(self.folder/p.name,**arrays)
                    path=torch.as_tensor(poses[:,self.addr],dtype=last.dtype,device=env.device)
                    self.selected_paths[w]=(path,last[w].clone()-path[0]);self.integral[w]=torch.zeros_like(last[w])
            commands={} if original is None else dict(zip(*original))
            feedback=k>=335
            if feedback:
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    meter.capture()
                loads=wp.to_torch(meter.normal)[:,2:4]/meter.weight
            names=cfg['walking']['joint_names'];leg=[i for i,n in enumerate(names) if n.startswith(('left_','right_'))]
            assert len(leg)==10
            if k==400:
                self.braking=ForwardSupportFeedback(estimator_model,self.addr.cpu().numpy() if isinstance(self.addr,torch.Tensor) else self.addr,names)
            for w,(path,preload) in self.selected_paths.items():
                if action.mode[w]!=0:continue
                t=k-START;nominal=path[min(t,len(path)-1)]+preload*max(0.,1-t/20)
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
                    if k>=400:
                        brake=self.braking.measure(w,k,q.cpu().numpy(),env.sim.data.qvel[w].cpu().numpy(),loads[w].cpu().numpy())
                        requested=nominal+corr
                        delta=torch.tensor(brake['offset_rad'],device=env.device,dtype=requested.dtype)
                        requested[self.braking.indices]-=delta
                        old=corrected;corrected=deliver(requested)
                        brake['sign']=-1
                        brake['delivered_rad']=(corrected-old)[self.braking.indices].cpu().tolist()
                    adjustments.append(dict(braking=brake,role=role,nominal_rad=nominal.cpu().tolist(),control=k,world=w,supported=supported,foot_load_bw=loads[w].cpu().tolist(),
                        requested_offset_rad=corr.cpu().tolist(),peak_delivered_rad=float((corrected-sent).abs().max())))
                    sent=corrected
                before=commands[w]+self.home if w in commands else (self.home+action.raw[w]).clamp(self.limits[:,0],self.limits[:,1])
                receipts.append(dict(role=role,world=w,control=k,peak_difference_rad=float((sent-before).abs().max()),target_rad=sent.cpu().tolist()))
                commands[w]=sent-self.home
            return (list(commands),torch.stack(list(commands.values()))) if commands else None
    with patch.object(route.release.recorder,'Composition',Entry),patch.object(route,'PlantedShift',Cached),patch.object(route,'ROLES',ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    for name,value in [('supported-selection',selection),('supported-receipts',receipts),('settled-leg-adjustment',adjustments)]:
        p=folder/(name+'.json');route.write(p,value)
        ledger[{'supported-selection':'support_selection_sha256','supported-receipts':'support_receipts_sha256','settled-leg-adjustment':'adjustment_sha256'}[name]]=route.sha(p)
    ledger.update(support_fork=proofs,late_fork=late_proofs,late_control=LATE,disk_entry_source=cfg['disk_entry_source'])

def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT);n=project['goal_execution']['getup_ankle_polarity']
        assert n['status']=='reviewed' and not n['continue_training']
        cfg=route.read(route.ROOT/n['protocol'],n['protocol_sha256'])
        ref=cfg['cached_nominal_paths'];src=route.ROOT/ref['collection'];col=route.read(src,ref['sha256'])
        alt=previous.ROLES[-1]
        cfg['alternate_role']=alt
        cfg['alternate_path_sha256']={w:route.sha(src.parent/alt/'pivot-journal'/f'supported-rise-{w}.npz') for w in ref['path_sha256']}
        transition=route.ROOT/'records/reports/getup-settled-target/transition.csv'
        with transition.open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==12*len(ref['path_sha256']) and all(r['feet_only_static']=='True' and float(r['max_joint_delta_rad'])<=.04 for r in rows)
        assert not route.read(route.ROOT/'records/reports/getup-supported-neck-return/target-verdict.json')['eligible']
        precursor=route.ROOT/'records/reports/getup-forward-support'
        assert not route.read(precursor/'target-verdict.json')['eligible']
        with (precursor/'paired-early-response.csv').open() as fp:sentinel=[x for x in csv.DictReader(fp) if x['control']=='414']
        assert len(sentinel)==5 and all(float(x['min_forward_speed_change_m_s'])>0 and x['head_free_in_all_three_windows']=='1' for x in sentinel)
        cfg['neck_return_paths']={}
        for w in ref['path_sha256']:
            target=route.ROOT/'records/reports/getup-supported-neck-return'/f'world-{w}.npz'
            with target.with_suffix('.csv').open() as f:points=list(csv.DictReader(f))
            with np.load(target) as z:path=z['planned_qpos']
            assert len(points)==len(path) and LATE+len(path)<550
            assert all(int(r['static_ok']) and int(r['support_ok']) and float(r['additional_self_mm'])<=.2 for r in points)
            assert np.max(abs(np.diff(path[:,7:],axis=0)))<=.035001
            cfg['neck_return_paths'][w]=route.sha(target)
        assert not route.read(route.ROOT/'records/reports/getup-ankle-polarity/target-verdict.json')['eligible']
        cfg['rearward_paths']={};neck=cfg['walking']['joint_names'].index('neck_pitch')
        for w in ref['path_sha256']:
            target=REPORT/f'world-{w}.npz'
            with np.load(target) as z:q=z['planned_qpos']
            with np.load(route.ROOT/'records/reports/getup-supported-neck-return'/target.name) as z:o=z['planned_qpos']
            assert len(q)==len(o)+25
            np.testing.assert_allclose(q[25:,col['qpos_joint_addresses'][neck]],o[:,col['qpos_joint_addresses'][neck]],atol=1e-8,rtol=0)
            with target.with_suffix('.csv').open() as inp:rows=list(csv.DictReader(inp))
            assert len(rows)==len(q) and all(int(r['static_ok']) and int(r['support_ok']) and float(r['extra_self_mm'])<=.2 and float(r['maximum_joint_step_rad'])<=.04 for r in rows)
            cfg['rearward_paths'][w]=route.sha(target)
        for block,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[block][field];slots.update(dict.fromkeys(ROLES,slots[ROLES[0]]))
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE)
        cfg['environment']['run_id']=STAGE;cfg['standing_pair']['roles']=list(ROLES)
        cfg['support_path'].pop('knee_cap_rad',None)
        cfg['support_path'].update(prior_controller_repeats=list(ROLES[1:3]),only_change='prepare an 8 mm rearward COM target over controls 375-400 and retain that target while unfolding the neck on its original schedule',secondary_fork=LATE,braking_cap_rad=.12,shared_braking_sign=-1,rearward_m=.008)
        for p in (Path(__file__).resolve(),Path(__file__).with_name('getup_forward_support_feedback.py'),Path(__file__).with_name('plan_getup_rearward_reserve.py'),route.ROOT/'records/reports/getup-forward-support/paired-early-response.csv',route.ROOT/n['result']):
            cfg['references'][route.rel(p)]=route.sha(p)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True);route.write(route.PROJECT,project)
    with patch.multiple(base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):base.main()
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
