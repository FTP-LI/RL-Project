"""One-factor comparison on the actual 175 restore. Reuse the frozen sampler, charge all 896 worlds."""
from pathlib import Path
import fcntl
from unittest.mock import patch
import torch
import numpy as np
import run_rise_knee_batch as sampler
from run_rise_knee_batch import (current,base,route,ROOT,LOCAL,ROLES,FORK,END,NeckRelease,paired_plan)
KEY='rise_before_unload'
STAGE=KEY.replace('_','-')
EXP=ROOT/'records/experiments'/STAGE
PLAN=EXP/'sampler.json'
REPORT=ROOT/'records/reports'/STAGE
LABELS={**sampler.LABELS,'phase-a':'左髋对照甲','phase-b':'左髋对照乙'}

class Trace(NeckRelease):
    # No knee-based handoff or changes to the actor's action history.
    enabled=False
    def __init__(self,*args):
        super().__init__(*args)
        self.trace=[];self.event=[];self.last=False;self.start=None
        assert self.config['names'][2]=='left_hip_pitch'
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        k=FORK+elapsed
        sent=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        normal=sent.copy();entry=self.replay.entry
        if entry==k:
            angle=float(np.degrees(np.arccos(np.clip(1-2*np.square(qpos[4:6].astype(float)).sum(),-1,1))))
            self.event.append(dict(k=int(k),tilt=angle,deferred=False,normal=normal.tolist(),sent=sent.tolist()))
        pitch=float(np.degrees(np.arctan2(float(sensed[3]),-float(sensed[5]))))
        # Observe a first reversal on the same clock in all arms. No IDs or future states.
        age=-1 if entry is None else k-entry
        change=float(normal[2])-float(previous[2])
        turn=12<=age<=33 and self.last and change< -2e-5
        self.last=change>2e-5
        first=turn and self.start is None
        if first:self.start=k
        risk=bool(first and age>=30 and pitch>=5.)
        eligible=bool(risk and not head and min(feet)>=.1)
        # Hold one increment only. All other joints follow the original action.
        if self.enabled and eligible:
            sent[2]=previous[2]
        if 330<=k<=430:
            self.trace.append(dict(k=int(k),feet=np.asarray(feet).tolist(),head=bool(head),active=entry is not None,
                first=bool(first),age=int(age),pitch=pitch,risk=bool(risk),eligible=eligible,normal=normal.tolist(),previous=previous.tolist(),sent=sent.tolist()))
        return sent

class Hip(Trace):
    enabled=True

def collect(*args,**kwargs):
    import getup_planted_shift_control as pivot
    from getup_pivot_reuse import RepeatedGeometry
    # The 90-second watchdog stays active. Memoize only the CPU solver for the
    # identical model, pose, address map, normals and options in this process.
    cache=RepeatedGeometry(pivot.solve_posture)
    with patch.object(pivot,'solve_posture',cache),patch.multiple(sampler,Trace=Trace,GuardedRise=Hip,LABELS=LABELS):
        result=sampler.collect(*args,**kwargs)
    route.write(REPORT/'geometry.json',dict(hits=cache.hits,misses=cache.misses,seconds=cache.elapsed))
    return result


def main():
    project=route.read(route.PROJECT)
    assert not project['staged_training_request']['simulation_running']
    assert not any(project['staged_training_request'][k] for k in ('learning_running','deployment_authorized_now'))
    assert project['goal_execution'][KEY]['status']=='planned'
    assert route.sha(ROOT/'records/experiments'/STAGE/'protocol.md')==project['goal_execution'][KEY]['plan_sha256']
    assert project['goal_execution']['rise_readiness_signal']['status'] in ('recounted','reviewed')
    assert project['goal_execution']['route_lag_full']['status']=='reviewed'
    stage_node=project['goal_execution'][KEY]
    screen=route.read(ROOT/stage_node['screen'],stage_node['screen_sha256'])
    assert screen['selected_pairs']==3 and screen['eligible'] and screen['history_pass_alerts']==0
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
        entry_capture=dict(control=FORK,roles=ROLES,score_from=FORK+1,study='two originals plus two left-hip reversal comparisons'))
    cfg['solver_comparison']['maximum_solver_launches']=500+len(ROLES)*route.matched.solve_count(END)
    for key,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
        slots=cfg[key][field]
        for arm in ROLES[2:]:slots[arm]=slots[ROLES[0]]
    cfg['standing_pair']['roles']=list(ROLES)
    for f in [Path(__file__).resolve(),ROOT/node['protocol'],ROOT/'records/experiments'/STAGE/'protocol.md',
              ROOT/'records/experiments/rise-tail-balance/test.json',*[Path(__file__).with_name(name+'.py') for name in
              ['worker_rise_nominal_resume','capture_online_handoff_snapshot','getup_disk_fork','compare_rise_tail_balance',
               'plan_measured_getup_path','test_standing_transfer_repeatability','trace_rise_tail_balance']]]:
        cfg['references'][route.rel(f)]=route.sha(f)

    cfg['hip_rule']=dict(first=12,last=33,delay=30,pitch=5.,ticks=1,minimum=.1,epsilon=2e-5)
    for f in (ROOT/'scripts/validation/getup_pivot_reuse.py',ROOT/stage_node['screen'],ROOT/'scripts/validation/run_rise_knee_batch.py',
              ROOT/'configs/experiments/rise_before_unload.json',EXP/'run.sh',
              *[Path(__file__).with_name(name+'.py') for name in ('check_getup_early_settled_dwell','getup_measured_route_control','run_online_second_dwell_route','run_rise_knee_phase','schedule_rise_pivot_contact')]):
        cfg['references'][route.rel(f)]=route.sha(f)
    prior=ROOT/'records/evaluations/rise-nominal-reserve'
    for f in [prior/'handoff.json',prior/'selected-first/pivot-journal/measured-entry.npz',*sorted((prior/'sole-pairs').glob('*'))]:
        cfg['references'][route.rel(f)]=route.sha(f)
    cfg['floor']=dict(tilt_deg=15,samples=3,fixed=[152,176,223,297,404,428,439,677],
                      observed_outside_fixed=[167,346,352,465],paired=True)
    assert len(ROLES)==4 and cap==2100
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
