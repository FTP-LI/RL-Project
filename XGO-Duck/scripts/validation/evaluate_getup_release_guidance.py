"""Keep downstream controls identical and evaluate four supine ONNX branches at the saved release."""
import argparse
import fcntl
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import evaluate_supine_first_transfer_pair as base
from check_getup_rebound import FIXED

ROOT=base.ROOT
KEY='getup_release_guidance_evaluation'
STAGE=KEY.replace('_','-')
PLAN=ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=ROOT/'records/reports'/STAGE
TRAIN=ROOT/'records/reports/getup-release-guidance'
ROLES=('parent','repeat','control','candidate')
SLOTS={'parent':'getup-supine','repeat':'getup-supine','control':'guidance-control','candidate':'guidance-candidate'}


def freeze():
    project=base.read(base.PROJECT);goals=project['goal_execution'];task=project['staged_training_request']
    assert not PLAN.exists() and KEY not in goals
    archived=goals['nominal_low_friction_supine_transfer_pair_evaluation']
    cfg=base.read(ROOT/archived['protocol'],archived['protocol_sha256'])
    evidence=base.read(TRAIN/'training-verification.json')
    assert evidence['matched_start']
    prior=base.read(ROOT/'configs/experiments/getup_pivot_stand_entry.json')
    # Remove all scripted release instructions. Only the supine ONNX differs across branches.
    cfg['models']['getup-supine']=prior['models'][prior['common_getup_slot']]
    cfg['models']['getup-right-side']=prior['left_hip']['right_policy']
    for role,r in evidence['arms'].items():
        path=ROOT/'artifacts'/r['run']/'policy.onnx';assert base.sha(path)==r['onnx_sha256']
        cfg['models'][SLOTS[role]]=dict(model=base.rel(path),model_sha256=r['onnx_sha256'],seed=7411)
        cfg['policy_home'][SLOTS[role]]=cfg['policy_home']['getup-supine']
    run=STAGE+'-'+datetime.now().strftime('%Y%m%dT%H%M%S')
    cfg['environment']['run_id']=run;cfg['standing_pair']['roles']=list(ROLES)
    controls=base.START+len(ROLES)*(base.END-base.START)
    cfg.update(stage=STAGE,record='records/evaluations/'+run,maximum_unique_controls=controls,
        maximum_control_transitions=896*controls,maximum_physics_substeps=5*controls)
    cfg['solver_comparison']['maximum_solver_launches']=5*(controls+len(ROLES)*(base.FINE_END-base.START))
    cfg['references'].update({base.rel(path):base.sha(path) for path in (TRAIN/'training-verification.json',TRAIN/'protocol.json',Path(__file__))})
    REPORT.mkdir(exist_ok=True);base.write(PLAN,cfg)
    goals[KEY]=dict(status='sample-ready',worlds=896,protocol=base.rel(PLAN),protocol_sha256=base.sha(PLAN),run_id=run)
    task.update(current_stage=STAGE,current_protocol=base.rel(PLAN),current_protocol_frozen=True)
    base.write(base.PROJECT,project)


def score():
    # Use the same independent physical gate as the reference evaluation, retaining its true per-world results.
    masks={};roles=iter(ROLES);original=base.recovery_and_standing
    def capture(spec,folder,tr,initial,physical):
        role=next(roles);got,stood,summary=original(spec,folder,tr,initial,physical)
        masks[role]=got&stood&(tr['roll_phase'][-1]==base.ROLL)
        return got,stood,summary
    with patch.object(base,'recovery_and_standing',capture):base.score()
    score=base.read(REPORT/'analysis.json');rows={}
    for role in ROLES[2:]:
        kept=all(score['results'][role]['getup'][basis][pose]['rate']>=score['results'][r]['getup'][basis][pose]['rate']
            for basis in ('requested','actual') for pose in ('prone','supine','left-side','right-side') for r in ROLES[:2])
        recovered=[w for w in FIXED if masks[role][w] and not (masks['parent'][w] or masks['repeat'][w])]
        rows[role]=dict(recovered=recovered,maintained=kept,entered=int(masks[role].sum()),
            full_route_ready=kept and len(recovered)>=2 and role in score['full_route_admitted'])
    base.write(REPORT/'paired-gate.json',dict(arms=rows,seed=1257,reserved_seed=2247))
    print(rows,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('actions',nargs='+',choices=['freeze','sample','score'])
    labels=dict(shared='共同释放',parent='父权重第一遍',repeat='父权重第二遍',control='原奖励续训',candidate='仰卧腿部目标续训')
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode(),patch.multiple(base,
            KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,SLOTS=SLOTS,LABELS=labels),patch.multiple(base.driver,
            KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT/'formal-observer',ROLES=ROLES,collect=base.collect),patch.multiple(base.parent,
            config=base.release.base.configured,PLAN=PLAN,RecordedObserver=base.weights.forward.RetryObserver),patch.object(
                base.release.comparison.feedback,'components',base.driver.isolated_components):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for a in ap.parse_args().actions:{'freeze':freeze,'sample':base.driver.sample,'score':score}[a]()
