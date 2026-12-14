"""One-step left hip pitch intervention based only on issued targets."""
from pathlib import Path
import fcntl
from unittest.mock import patch
import torch
import numpy as np
from capture_online_handoff_snapshot import current,base,route
from worker_rise_nominal_resume import frozen_packet as paired_plan
from test_standing_transfer_repeatability import NeckRelease
import run_rise_entry_wait as shared

KEY='rise_pitch_guard'
STAGE=KEY.replace('_','-')
ROOT=route.ROOT
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
LOCAL=Path.home()/'XGO-Duck'/'rise-nominal-reserve'
ROLES=(*shared.ROLES[:2],'pitch-guard')
LABELS={**route.reference.LABELS,ROLES[-1]:'左髋单拍'}
FORK=175
END=600

class Guard(shared.Trace):
    """The nominal controller runs once. Change one final output for one cycle only."""
    guarded=False
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        sent=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        k=elapsed+175
        if self.replay.entry is None:return sent
        age=k-self.replay.entry
        if age==0:self.entry_target=float(sent[2])
        if age!=2:return sent
        assert self.config['names'][2]=='left_hip_pitch' and self.trace[-1]['k']==k
        assert len(self.event)==1 and not self.event[0]['deferred']
        # The offline series reversed toward larger angles on the third command in several misses.
        # Continue the preceding downward step once, preserving the ordinary target and slew limits.
        normal=sent.copy()
        t0=self.entry_target
        t1=float(previous[2])
        if t1<t0 and float(sent[2])>t1+2e-5:
            lo,hi=self.config['limits'][2]
            sent=sent.copy()
            sent[2]=np.clip(t1+np.clip(t1-t0,-.04,.04),lo,hi)
        assert abs(sent[2]-previous[2])<=.040002
        self.event[0]['probe']=dict(k=k,t0=t0,t1=t1,normal=normal.tolist(),actual=sent.tolist())
        self.trace[-1]['sent']=sent.tolist()
        return sent

def collect(*args,**kwargs):
    with patch.multiple(shared,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,
                        LABELS=LABELS,GuardedRise=Guard):
        return shared.collect(*args,**kwargs)

def main():
    project=route.read(route.PROJECT)
    assert not project['staged_training_request']['simulation_running']
    assert not any(project['staged_training_request'][k] for k in ('learning_running','deployment_authorized_now'))
    assert project['goal_execution'][KEY]['status']=='planned'
    assert route.sha(ROOT/'records/experiments'/STAGE/'protocol.md')==project['goal_execution'][KEY]['protocol_sha256']
    assert project['goal_execution']['rise_pitch_delivery']['status']=='recounted'
    assert project['goal_execution']['route_lag_full']['status']=='reviewed'
    assert LOCAL.exists() and not PLAN.exists()
    node=project['goal_execution']['accepted_route_nominal']
    cfg=route.read(ROOT/node['protocol'],node['protocol_sha256'])
    assert cfg['composition']['foot_friction']==1. and cfg['environment']['seed']==1257
    assert cfg['live_getup']['controller']=='neck-release'
    assert cfg['independent_seed_reserved']==2247
    cap=100+len(ROLES)*(END-100)
    cfg['environment']['run_id']=STAGE
    cfg['composition']['maximum_controls']=END
    cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,maximum_unique_controls=cap,
        maximum_physics_substeps=cap*5,maximum_control_transitions=896*cap,
        entry_capture=dict(control=FORK,roles=ROLES,score_from=FORK+1,study='original twice and one left hip output at transfer + 2'))
    cfg['solver_comparison']['maximum_solver_launches']=500+len(ROLES)*route.matched.solve_count(END)
    for key,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
        slots=cfg[key][field]
        slots[ROLES[-1]]=slots[ROLES[0]]
    cfg['standing_pair']['roles']=list(ROLES)
    for f in [Path(__file__).resolve(),ROOT/node['protocol'],ROOT/'records/experiments'/STAGE/'protocol.md',
              ROOT/'records/experiments/rise-tail-balance/test.json',*[Path(__file__).with_name(name+'.py') for name in
              ['worker_rise_nominal_resume','capture_online_handoff_snapshot','getup_disk_fork','compare_rise_tail_balance',
               'plan_measured_getup_path','test_standing_transfer_repeatability','trace_rise_tail_balance']]]:
        cfg['references'][route.rel(f)]=route.sha(f)

    cfg['pitch_guard']=dict(offset=2,threshold=2e-5,slew=.04,prior_sensed_gate=19.,scoring_deg=15.)
    for f in [ROOT/'records/reports/rise-pitch-delivery/preview.csv',Path(shared.__file__)]:
        cfg['references'][route.rel(f)]=route.sha(f)
    for f in (ROOT/'records/reports/rise-hip-request/request.csv',ROOT/'records/reports/rise-entry-tilt/handoff.csv',ROOT/'records/experiments/rise-pitch-guard/run.sh',
              *[Path(__file__).with_name(name+'.py') for name in ('check_getup_early_settled_dwell','getup_measured_route_control','run_online_second_dwell_route')]):
        cfg['references'][route.rel(f)]=route.sha(f)
    prior=ROOT/'records/evaluations/rise-nominal-reserve'
    for f in [prior/'handoff.json',prior/'selected-first/pivot-journal/measured-entry.npz',*sorted((prior/'sole-pairs').glob('*'))]:
        cfg['references'][route.rel(f)]=route.sha(f)
    route.write(PLAN,cfg)
    project['goal_execution'][KEY].update(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN))
    project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True,current_protocol_execution='sample-ready')
    project.update(current_phase=STAGE)
    project['goal_execution'].update(current_protocol=route.rel(PLAN),current_protocol_execution='sample-ready')
    route.write(route.PROJECT,project)
    with patch.object(current.support,'solve_packet',paired_plan),patch.object(current,'Rise',NeckRelease),patch.multiple(
         base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        base.main()

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
