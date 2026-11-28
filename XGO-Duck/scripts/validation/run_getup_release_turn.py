"""Test one release head-roll command while both successful scenes pivot on the head."""
import fcntl
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
import torch
import run_getup_left_share as shared

KEY='getup_release_turn'
STAGE='getup-release-turn'
ROOT=shared.ROOT
PLAN=ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=ROOT/'records/reports'/STAGE
ROLES=('original-first','original-repeat','release-head-roll')
LABELS=dict(zip(('shared',*ROLES),('共同释放','原控制一','原控制二','头横滚候选')))
base,read,sha,PROJECT=shared.base,shared.read,shared.sha,shared.PROJECT
def freeze():
    project=read(PROJECT)
    assert KEY not in project['goal_execution'] and not PLAN.exists()
    source=project['goal_execution']['getup_left_share']
    p=read(ROOT/source['protocol'],source['protocol_sha256'])
    run=STAGE+'-'+datetime.now().strftime('%Y%m%dT%H%M%S')
    # Both references request an additional 0.042 to 0.058 rad at release.
    # Test a single 20ms in-bounds pulse before the measured divergence.
    evidence=read(REPORT/'alignment.json')
    assert all(row['release_head_roll_gap']>.04 for arm in evidence['roles'].values() for row in arm.values())
    p['left_hip']=dict(command=100,joint='head_roll',offset_rad=.04,actual_pose='supine')
    p['environment']['run_id']=run
    p['standing_pair'].update(common_snapshot_control=100,roles=list(ROLES))
    total=100+3*(600-100)
    p.update(stage=STAGE,record='records/evaluations/'+run,maximum_unique_controls=total,maximum_control_transitions=896*total,maximum_physics_substeps=5*total)
    p['references'][shared.rel(REPORT/'alignment.json')]=sha(REPORT/'alignment.json')
    shared.write(PLAN,p)
    project['goal_execution'][KEY]=dict(status='sample-ready',worlds=source['worlds'],minimum_recovery=2,protocol=shared.rel(PLAN),protocol_sha256=sha(PLAN),run_id=run)
    project['staged_training_request'].update(current_stage=STAGE,current_protocol=shared.rel(PLAN),current_protocol_frozen=True)
    shared.write(PROJECT,project)
def main(action):
    if action=='freeze':return freeze()
    observer=REPORT/'observer'
    observer.mkdir(exist_ok=True)
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode(),patch.multiple(shared,KEY=KEY,STAGE=STAGE,REPORT=REPORT,PLAN=PLAN,ROLES=ROLES,SAMPLES=ROLES,LABELS=LABELS,START=100),patch.multiple(shared.driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=observer,ROLES=ROLES,collect=shared.collect),patch.multiple(shared.parent,config=base.release.base.configured,PLAN=PLAN,RecordedObserver=base.weights.forward.RetryObserver),patch.object(base.release.comparison.feedback,'components',shared.driver.isolated_components):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if action=='sample':return shared.driver.sample()
        if action=='score':return shared.score()
        if action=='render':
            import render_getup_support_interruption as renderer
            with patch.object(renderer,'trial',sys.modules[__name__]):
                return renderer.main(worlds=(297,677),matched=(798,344),first=96,last=142,fps=5,captions=[(96,'第100步冻结并恢复共同状态'),(100,'仰卧释放：头横滚目标增加0.04rad，持续20ms'),(102,'释放34至40ms：成功例靠头部支撑，出现短时速度优势'),(111,'释放228至240ms：头部与左脚共同支撑，持续转正开始'),(122,'比较两对躯干倾角和随后站起过程')])
        raise ValueError(action)
if __name__=='__main__':
    for action in sys.argv[1:]:main(action)

