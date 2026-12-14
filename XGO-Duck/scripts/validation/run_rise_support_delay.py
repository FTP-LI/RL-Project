"""Test a load-conditioned minimum wait at standing handoff from the stored pre-rise state."""
from pathlib import Path
import fcntl
from functools import partial
from unittest.mock import patch
import torch
import numpy as np
import capture_online_handoff_snapshot as src
from capture_online_handoff_snapshot import (
    current,base,route,gpu_sample,save_fork,load_fork,signature,digest,extra,put
)
from test_standing_transfer_repeatability import NeckRelease
from worker_rise_nominal_resume import frozen_packet as paired_plan

KEY='rise_support_delay'
STAGE=KEY.replace('_','-')
ROOT=route.ROOT
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
LOCAL=Path.home()/'XGO-Duck'/'rise-nominal-reserve'
ROLES=(*src.ROLES,'support-delay')
LABELS={**route.reference.LABELS,ROLES[-1]:'按支撑等待'}
FORK=175
END=600

from check_getup_early_settled_dwell import Replay

from getup_value_bootstrap import td

class WaitReplay(Replay):
    """Keep the full original command path. Choose once from the last five readings, without scene IDs or future states."""
    def step(self,w,k,short,path,q,v,sensed,prev,feet,head):
        # Five live pre-action load samples include the first eligible control.
        if not hasattr(self,'support'):self.support=[]
        self.support.append(float(min(feet)))
        self.support=self.support[-5:]
        r=self.r;clock=k+short
        goal=path[min(clock-175,len(path)-1)].copy()
        limit=r["limits"];legs=r["legs"]
        def deliver(x):return prev+np.clip(np.clip(x,limit[:,0],limit[:,1])-prev,-.04,.04)
        if clock>=335:
            if min(feet)>=.01 and q[2]>=.110 and 1-2*(q[4]**2+q[5]**2)>=np.cos(np.deg2rad(25)):
                self.integral[legs]=np.clip(self.integral[legs]+.1*(goal[legs]-q[r["addr"][legs]]),-.12,.12)
            goal+=self.integral
        if clock>=400:
            brake=self.law.measure(w,clock,q,v,feet)
            goal[self.law.indices]-=np.asarray(brake["offset_rad"],np.float32)
        sent=deliver(goal)
        if clock<400:return sent
        x=sensed.copy();norm=np.linalg.norm(x[3:6]);gate=r["gate"]
        ready=(not head and min(feet)>=gate["min_foot_bw"] and q[2]>=gate["min_height_m"] and norm>0
               and -x[5]>=norm*np.cos(np.deg2rad(gate["tilt_deg"])) and np.linalg.norm(x[:3])<=gate["speed_rad_s"])
        # Latch the first opportunity. Keep tracking the original path and recheck readiness at handoff.
        if ready and self.entry is None:
            if not hasattr(self,'first_ready'):
                assert len(self.support)==5
                self.first_ready=k
                # A longer pause helped a balanced transfer but left less settling time in lighter support.
                self.delay=4 if min(self.support)>=.40 else 1
            ready=k-self.first_ready>=self.delay
        self.count=self.count+1 if ready else 0
        if self.entry is None and self.count==gate["consecutive"]:self.entry=k
        if self.entry is not None:
            x[6:20]+=r["home"]-r["stand"];x[34:48]=self.history;x[48:]=0.
            self.history=r["actor"](td("actor",torch.from_numpy(x[None])))[0].detach().numpy()
            alpha=min(1.,(k-self.entry+1)/gate["blend_controls"])
            sent=deliver(sent+alpha*(r["stand"]+self.history-sent))
        return sent



# Reuse the exact paired recorder, original shadow policy and archived fork.
import run_rise_entry_wait as shared

def collect(*args,**kwargs):
    with patch.multiple(shared,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,
                        LABELS=LABELS,WaitReplay=WaitReplay):
        return shared.collect(*args,**kwargs)

def main():
    project=route.read(route.PROJECT)
    assert not project['staged_training_request']['simulation_running']
    assert not any(project['staged_training_request'][k] for k in ('learning_running','deployment_authorized_now'))
    assert project['goal_execution'][KEY]['status']=='planned'
    assert route.sha(ROOT/'records/experiments'/STAGE/'protocol.md')==project['goal_execution'][KEY]['protocol_sha256']
    assert project['goal_execution']['rise_readiness_signal']['status']=='recounted'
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
        entry_capture=dict(control=FORK,roles=ROLES,score_from=FORK+1,study='original twice and load-conditioned delay at entry'))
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

    cfg['support_delay']=dict(minimum_steps=[1,4],threshold_bw=.40,samples=5,prior_sensed_gate=19.,scoring_deg=15.)
    for f in [ROOT/'records/reports/rise-readiness-signal/signals.csv',Path(shared.__file__)]:
        cfg['references'][route.rel(f)]=route.sha(f)
    for f in (ROOT/'records/reports/rise-hip-request/request.csv',ROOT/'records/reports/rise-entry-tilt/handoff.csv',ROOT/'records/experiments/rise-support-delay/run.sh',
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
