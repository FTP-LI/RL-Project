"""Read actual contact wrenches, then test one target in the release comparison."""
from pathlib import Path
from datetime import datetime
from unittest.mock import patch
import sys,fcntl
import torch
import run_getup_left_share as common
import getup_floor_wrench_trace as wrench
from analyze_getup_release_turn import read,sha,ROOT
OUT=ROOT/'records/reports/getup-support-moment'
def main(mode,action,*,family="getup_support_moment",out=OUT,candidate="moment-candidate",probe_end=114,wrench_window=(100,113),intermediate=None):
    report=out
    probe=mode=='probe'
    key=family+('_probe' if probe else '')
    stage=key.replace('_','-');plan=ROOT/'configs/experiments'/(key+'.json')
    roles=('original-first','original-repeat') if probe else ('original-first','original-repeat',candidate)
    if intermediate is not None:
        assert not probe
        roles=(*roles[:2],intermediate,candidate)
    labels=dict(zip(('shared',*roles),('共同释放','原控制一','原控制二',*([{'velocity-only':'仅仰卧干预','paired-route':'仰卧干预和右侧卧分流'}.get(intermediate,intermediate)] if intermediate else []),'单项候选')))
    end=probe_end if probe else 600
    assert 100<=wrench_window[0]<wrench_window[1]<=min(160,end)
    if action=='freeze':
        pr=read(common.PROJECT);assert key not in pr['goal_execution'] and not plan.exists()
        src=pr['goal_execution']['getup_release_turn'];p=common.read(ROOT/src['protocol'],src['protocol_sha256'])
        decision=dict(command=999,joint='head_roll',offset_rad=0.,actual_pose='supine') if probe else read(report/'decision.json')['setting']
        p['left_hip']=decision
        if wrench_window!=(100,113):p['wrench_controls']=list(wrench_window)
        if not probe:p['references'][common.rel(report/'decision.json')]=sha(report/'decision.json')
        run=stage+'-'+datetime.now().strftime('%Y%m%dT%H%M%S')
        total=100+len(roles)*(end-100)
        p.update(stage=stage,record='records/evaluations/'+run,maximum_unique_controls=total,maximum_control_transitions=896*total,maximum_physics_substeps=5*total)
        p['environment']['run_id']=run;p['standing_pair'].update(roles=list(roles),common_snapshot_control=100)
        report.mkdir(exist_ok=True);common.write(plan,p)
        pr['goal_execution'][key]=dict(status='sample-ready',worlds=src['worlds'],minimum_recovery=2,protocol=common.rel(plan),protocol_sha256=sha(plan),run_id=run)
        pr['staged_training_request'].update(current_stage=stage,current_protocol=common.rel(plan),current_protocol_frozen=True)
        common.write(common.PROJECT,pr);return
    def collect(env,p,actors,folder,observer,watch,ledger):
        storage={}
        common.collect(env,p,actors,folder,observer,watch,ledger,sample_hook=wrench.hook(env,folder,storage,wrench_window))
        wrench.save(folder,storage,ledger,wrench_window)
    observer=report/(mode+'-observer');observer.mkdir(exist_ok=True)
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode(),patch.multiple(common,KEY=key,STAGE=stage,REPORT=report,PLAN=plan,ROLES=roles,SAMPLES=roles,LABELS=labels,START=100,END=end),patch.multiple(common.driver,KEY=key,STAGE=stage,PLAN=plan,REPORT=observer,ROLES=roles,collect=collect),patch.multiple(common.parent,config=common.base.release.base.configured,PLAN=plan,RecordedObserver=common.base.weights.forward.RetryObserver),patch.object(common.base.release.comparison.feedback,'components',common.driver.isolated_components):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if action=='sample':return common.driver.sample()
        if action=='score' and not probe:return common.score()
        raise ValueError(action)
if __name__=='__main__':
    for op in sys.argv[2:]:main(sys.argv[1],op)

