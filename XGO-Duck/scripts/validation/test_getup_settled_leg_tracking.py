"""Reuse verified joint paths; compare two controls and a bounded leg tracking correction at control 335."""
import copy
import fcntl
import shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import warp as wp
from getup_disk_fork import load_fork
import test_getup_terminal_tilt as previous

route=previous.route
base=previous.physical.base
KEY='getup_settled_leg_tracking'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
START,LATE=175,335
ROLES=(previous.ROLES[0],'nominal-settle-first','nominal-settle-repeat','bounded-leg-tracking')
LABELS=dict(route.reference.LABELS,**dict(zip(ROLES[1:],('原末段第一遍','原末段第二遍','腿部稳态跟踪'))))

def collect(env,cfg,actors,folder,observer,watch,ledger):
    ref=cfg['cached_nominal_paths'];source=route.ROOT/ref['collection']
    col=route.read(source,ref['sha256'])
    selected=[s for s in route.read(source.parent/'supported-selection.json',col['support_selection_sha256']) if s['role']==ref['role']]
    capture=route.read(route.ROOT/'records/experiments/getup-disk-fork/control-175-capture.json')
    assert capture['proof']==col['support_fork'][ref['role']]
    fields=('paths','stopped','stand_history','entries','selected_paths','integral')
    fork=late=pivot_state=None
    roles=iter(ROLES);proofs={};late_proofs={};selection=[];receipts=[];adjustments=[]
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
                    path=torch.as_tensor(poses[:,self.addr],dtype=last.dtype,device=env.device)
                    assert len(path)<LATE-START
                    self.selected_paths[w]=(path,last[w].clone()-path[0]);self.integral[w]=torch.zeros_like(last[w])
                    shutil.copyfile(p,self.folder/p.name)
            commands={} if original is None else dict(zip(*original))
            feedback=role==ROLES[-1] and k>=LATE
            if feedback:
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    meter.capture()
                loads=wp.to_torch(meter.normal)[:,2:4]/meter.weight
            names=cfg['walking']['joint_names'];leg=[i for i,n in enumerate(names) if n.startswith(('left_','right_'))]
            assert len(leg)==10
            for w,(path,preload) in self.selected_paths.items():
                if action.mode[w]!=0:continue
                t=k-START;nominal=path[min(t,len(path)-1)]+preload*max(0.,1-t/20)
                def deliver(goal):return last[w]+(goal.clamp(self.limits[:,0],self.limits[:,1])-last[w]).clamp(-.04,.04)
                sent=deliver(nominal)
                if feedback:
                    q=env.sim.data.qpos[w]
                    supported=bool((loads[w]>=.01).all()) and bool((1-2*(q[4]**2+q[5]**2))>=np.cos(np.deg2rad(25))) and bool(q[2]>=.110)
                    corr=self.integral[w]
                    if supported:corr[leg]=(corr[leg]+.1*(nominal[leg]-q[self.addr][leg])).clamp(-.12,.12)
                    corrected=deliver(nominal+corr)
                    adjustments.append(dict(control=k,world=w,supported=supported,foot_load_bw=loads[w].cpu().tolist(),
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
        project=route.read(route.PROJECT);n=project['goal_execution'][previous.KEY]
        assert n['status']=='reviewed' and not project['staged_training_request']['simulation_running']
        gate=route.read(previous.REPORT/'tilt-change-decision.json');assert not gate['training_eligible']
        cfg=route.read(previous.PLAN,n['protocol_sha256']);src=route.ROOT/n['collection'];col=route.read(src,n['collection_sha256'])
        role=previous.ROLES[1];sel=route.read(src.parent/'supported-selection.json',col['support_selection_sha256'])
        paths={str(s['world']):route.sha(src.parent/role/'pivot-journal'/f"supported-rise-{s['world']}.npz") for s in sel if s['role']==role and s['activated']}
        for block,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[block][field];slots.update(dict.fromkeys(ROLES,slots[ROLES[0]]))
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,cached_nominal_paths=dict(role=role,collection=n['collection'],sha256=n['collection_sha256'],path_sha256=paths))
        cfg['environment']['run_id']=STAGE;cfg['standing_pair']['roles']=list(ROLES)
        cfg['support_path'].update(prior_controller_repeats=list(ROLES[1:3]),only_change='bounded integral of measured ten-leg-joint tracking errors during the final stationary target',
            secondary_fork=LATE,gain=.1,maximum_offset_rad=.12,each_foot_min_bw=.01,max_tilt_deg=25.,min_height_m=.110)
        for p in (Path(__file__).resolve(),previous.REPORT/'tilt-change-decision.json',previous.REPORT/'terminal-leg-joints.csv'):
            cfg['references'][route.rel(p)]=route.sha(p)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True);route.write(route.PROJECT,project)
    with patch.multiple(base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):base.main()
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
