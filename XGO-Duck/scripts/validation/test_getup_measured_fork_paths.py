"""Compare measured-load paths with stored plans using the same control-175 disk snapshot."""
from getup_dwell_clock import verify_path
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
from getup_disk_fork import load_fork
import test_getup_terminal_tilt as previous

route=previous.route
base=previous.physical.base
KEY='getup_measured_fork_paths'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
START,LATE=175,300
ROLES=(previous.ROLES[0],'stored-first','stored-repeat','measured-path')
LABELS=dict(route.reference.LABELS,**dict(zip(ROLES[1:],('原路径第一遍','原路径第二遍','按实测载荷规划'))))

def collect(env,cfg,actors,folder,observer,watch,ledger):
    ref=cfg['cached_nominal_paths'];source=route.ROOT/ref['collection']
    col=route.read(source,ref['sha256'])
    selected=[s for s in route.read(source.parent/'supported-selection.json',col['support_selection_sha256']) if s['role']==ref['role']]
    capture=route.read(route.ROOT/'records/experiments/getup-disk-fork/control-175-capture.json')
    assert capture['proof']==col['support_fork'][ref['role']]
    fork=None
    roles=iter(ROLES);proofs={};selection=[];receipts=[];adjustments=[];transfers=[]
    estimator_model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    term=env.action_manager.get_term('joint_pos')
    def snapshot(control):
        info=previous.physical.gpu_sample();cap=int((info['total_mib']*cfg['composition']['observer']['gpu_memory_fraction_limit']-info['used_mib'])*1024**2)
        return base.StandingFork(env,control,actors['getup'],cap)
    class Entry(route.release.recorder.Composition):
        def action(self,k,sensed,last):
            nonlocal fork
            if k==100:self.path_role=next(roles)
            if k==START:
                if fork is None:
                    fork=snapshot(self)
                    load_fork(fork,Path.home()/'XGO-Duck/getup-disk-fork/control-175.pt.gz',capture['sha256'])
                proof=fork.restore();assert proof==capture['proof'];proofs[self.path_role]=proof
                sensed.copy_(env.obs_buf['actor']);last.copy_(term.previous_target)
            return super().action(k,sensed,last)
    class Cached(route.PlantedShift):
        def __call__(self,env,k,action,last,meter):
            original=super().__call__(env,k,action,last,meter);role=self.folder.parent.name
            if role==ROLES[0]:return original

            if k==START:
                self.selected_paths={};self.integral={};self.ready={};self.transfer={};self.advance_clock={}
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
                    if role==ROLES[-1]:
                        folder=route.ROOT/'records/reports/getup-measured-fork-plans'
                        item=route.read(folder/f'world-{w}.json',cfg['measured_entry_paths'][str(w)])
                        with np.load(folder/'entry.npz') as packet:
                            i=np.flatnonzero(packet['world']==w).item()
                            np.testing.assert_allclose(packet['qpos'][i],env.sim.data.qpos[w].cpu().numpy(),rtol=0,atol=1e-7)
                            np.testing.assert_allclose(packet['floor_load_bw'][i],item['load_head_left_right_bw'],rtol=0,atol=1e-7)
                        if item['status']=='planned':
                            alt_path=folder/f'world-{w}.npz'
                            assert route.sha(alt_path)==item['path_sha256']
                            with np.load(alt_path) as z:poses=z['planned_qpos']
                            np.testing.assert_allclose(poses[0],env.sim.data.qpos[w].cpu().numpy(),rtol=0,atol=1e-7)
                    verify_path(poses)
                    with np.load(p) as original_file:
                        arrays=dict(original_file)
                    arrays['planned_qpos']=poses
                    np.savez_compressed(self.folder/p.name,**arrays)
                    path=torch.as_tensor(poses[:,self.addr],dtype=last.dtype,device=env.device)
                    self.selected_paths[w]=(path,last[w].clone()-path[0]);self.integral[w]=torch.zeros_like(last[w])
            commands={} if original is None else dict(zip(*original))
            if k>=LATE:
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    meter.capture()
                loads=wp.to_torch(meter.normal)[:,2:4]/meter.weight
            names=cfg['walking']['joint_names'];leg=[i for i,n in enumerate(names) if n.startswith(('left_','right_'))]
            assert len(leg)==10
            if k==LATE:
                self.braking=ForwardSupportFeedback(estimator_model,self.addr.cpu().numpy() if isinstance(self.addr,torch.Tensor) else self.addr,names)
            for w,(path,preload) in self.selected_paths.items():
                if action.mode[w]!=0:continue
                if LATE<=k<335 and w not in self.advance_clock:
                    # Five previous commands and all remaining plateau samples must equal the last target.
                    plateau=path[k-START-5:335-START]
                    stationary=bool((plateau-plateau[-1]).abs().max()<1e-7)
                    speed=float(env.sim.data.qvel[w,self.drive_dofs].abs().max())
                    if stationary and speed<=.10 and bool(loads[w].min()>=.10):
                        self.advance_clock[w]=335-k
                clock=k+self.advance_clock.get(w,0)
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
                    adjustments.append(dict(path_control=clock,braking=brake,role=role,nominal_rad=nominal.cpu().tolist(),control=k,world=w,supported=supported,foot_load_bw=loads[w].cpu().tolist(),
                        requested_offset_rad=corr.cpu().tolist(),peak_delivered_rad=float((corrected-sent).abs().max())))
                    sent=corrected
                if clock>=400:
                    x=action.actor_input[w:w+1].clone()
                    gravity=x[0,3:6];speed=x[0,:3].norm()
                    head=bool(env.scene['head_ground_contact'].data.found[w].any())
                    gate=cfg['upright_transfer']
                    ready=(not head and bool(loads[w].min()>=gate['min_foot_bw']) and
                           bool(q[2]>=gate['min_height_m']) and bool(speed<=gate['speed_rad_s']) and
                           bool(-gravity[2]>=gravity.norm()*np.cos(np.deg2rad(gate['tilt_deg']))) and bool(gravity.norm()>0))
                    self.ready[w]=self.ready.get(w,0)+1 if ready else 0
                    if self.ready[w]>=gate['consecutive'] and w not in self.transfer:
                        self.transfer[w]=(k,torch.zeros_like(self.home))
                    if w in self.transfer:
                        from getup_value_bootstrap import td
                        first,old_action=self.transfer[w]
                        x[:,6:20]+=self.home-self.stand_home
                        x[:,34:48]=old_action;x[:,48:]=0.
                        raw=actors['stand-and-base'](td('actor',x))[0]
                        self.transfer[w]=(first,raw.clone())
                        alpha=min(1.,(k-first+1)/gate['blend_controls'])
                        unmodified=sent;policy_target=self.stand_home+raw
                        sent=deliver(torch.lerp(unmodified,policy_target,alpha))
                        transfers.append(dict(role=role,control=k,world=w,first=first,alpha=alpha,observed_speed=float(speed),
                            observed_tilt_deg=float(torch.rad2deg(torch.acos((-gravity[2]/gravity.norm()).clamp(-1,1)))),
                            height_m=float(q[2]),head=head,feet_bw=loads[w].cpu().tolist(),previous=last[w].cpu().tolist(),
                            original_target=unmodified.cpu().tolist(),standing_target=policy_target.cpu().tolist(),actual=sent.cpu().tolist()))
                before=commands[w]+self.home if w in commands else (self.home+action.raw[w]).clamp(self.limits[:,0],self.limits[:,1])
                receipts.append(dict(role=role,world=w,control=k,peak_difference_rad=float((sent-before).abs().max()),target_rad=sent.cpu().tolist()))
                commands[w]=sent-self.home
            return (list(commands),torch.stack(list(commands.values()))) if commands else None
    with patch.object(route.release.recorder,'Composition',Entry),patch.object(route,'PlantedShift',Cached),patch.object(route,'ROLES',ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    for name,value in [('supported-selection',selection),('supported-receipts',receipts),('settled-leg-adjustment',adjustments)]:
        p=folder/(name+'.json');route.write(p,value)
        ledger[{'supported-selection':'support_selection_sha256','supported-receipts':'support_receipts_sha256','settled-leg-adjustment':'adjustment_sha256'}[name]]=route.sha(p)
    transfer_log=folder/'standing-transfer.json';route.write(transfer_log,transfers)
    ledger['standing_transfer_sha256']=route.sha(transfer_log)
    ledger.update(support_fork=proofs,disk_entry_source=cfg['disk_entry_source'])

def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT);n=project['goal_execution']['getup_early_settled_dwell']
        cfg=route.read(route.ROOT/n['protocol'],n['protocol_sha256'])
        report=route.ROOT/'records/reports/getup-measured-fork-plans'
        cfg['measured_entry_paths']={p.stem.split('-')[-1]:route.sha(p) for p in report.glob('world-*.json')}
        assert len(cfg['measured_entry_paths'])==10
        for block,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[block][field];slots.update(dict.fromkeys(ROLES,slots[ROLES[0]]))
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE)
        cfg['environment']['run_id']=STAGE;cfg['standing_pair']['roles']=list(ROLES)
        cfg['support_path'].pop('knee_cap_rad',None)
        cfg['support_path'].pop('secondary_fork',None)
        cfg['support_path'].update(prior_controller_repeats=list(ROLES[1:3]),only_change='use path planned from measured load and pose at the exact disk entry')
        for p in (Path(__file__).resolve(),Path(__file__).with_name('plan_measured_getup_path.py'),report/'entry.npz'):
            cfg['references'][route.rel(p)]=route.sha(p)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True);route.write(route.PROJECT,project)
    with patch.multiple(base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):base.main()
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
