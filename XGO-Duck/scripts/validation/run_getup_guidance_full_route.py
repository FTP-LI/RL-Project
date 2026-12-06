"""Run two original low-friction development routes after the frozen-weight screen."""
import argparse
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import run_low_friction_selected_actor_repeat as reference
from getup_planted_shift_control import PlantedShift
from getup_support_credit_device import SolvedFloorLoad

ROOT,PROJECT,read,write,sha,rel=reference.ROOT,reference.PROJECT,reference.read,reference.write,reference.sha,reference.rel
driver,parent,release,matched,cross=reference.driver,reference.parent,reference.release,reference.matched,reference.cross
KEY='getup_guidance_full_route';STAGE=KEY.replace('_','-')
PLAN=ROOT/'configs/experiments'/f'{KEY}.json';REPORT=ROOT/'records/reports'/STAGE
ROLES=reference.ROLES


def freeze():
    project=read(PROJECT);goals=project['goal_execution'];assert KEY not in goals and not PLAN.exists()
    pre=goals['getup_release_guidance_evaluation'];assert pre['status']=='reviewed'
    gate=read(ROOT/'records/reports/getup-release-guidance-evaluation/paired-gate.json')
    selection=next((r for r in ('candidate','control') if gate['arms'][r]['full_route_ready']),None)
    baseline=goals['nominal_low_friction_selected_actor_repeat']
    cfg=read(ROOT/baseline['protocol'],baseline['protocol_sha256'])
    old=goals['getup_pivot_stand_entry'];admitted=read(ROOT/old['protocol'],old['protocol_sha256'])
    verified=read(ROOT/'records/reports/getup-pivot-stand-entry/verification.json')
    assert len(verified['middle_recovered'])>=2 and verified['middle_maintained']
    old_score=read(ROOT/old['result'],old['result_sha256'])
    assert old_score['roles']['pivot-getup']['poses']['functional_coverage_gate']
    slot='guidance-supine-choice'
    if selection:
        p=read(ROOT/pre['protocol'],pre['protocol_sha256'])
        cfg['models'][slot]=p['models']['guidance-'+selection]
    else:
        cfg['models'][slot]=admitted['models'][admitted['common_getup_slot']]
        cfg['left_hip']=dict(admitted['left_hip']);cfg['left_hip'].pop('stand_entry')
    cfg['models']['getup-right-side']=admitted['left_hip']['right_policy']
    cfg['policy_home'][slot]=cfg['policy_home']['getup-supine']
    cfg['getup_weight_comparison']['model_by_role']=dict.fromkeys(ROLES,slot)
    run=STAGE+'-'+datetime.now().strftime('%Y%m%dT%H%M%S')
    cfg['environment']['run_id']=run
    cfg.update(stage=STAGE,record='records/evaluations/'+run,route_selection=selection or 'admitted-pivot-getup')
    cfg['references'].update({rel(f):sha(f) for f in [ROOT/pre['result'],ROOT/'records/reports/getup-release-guidance-evaluation/paired-gate.json',ROOT/old['result'],Path(__file__).resolve()]})
    cfg['selected_pairing']['actors']['getup_model']=slot
    REPORT.mkdir(exist_ok=True);write(PLAN,cfg)
    goals[KEY]=dict(status='sample-ready',run_id=run,development_seed=1257,independent_seed_reserved=2247,
        protocol=rel(PLAN),protocol_sha256=sha(PLAN),frozen_selection=cfg['route_selection'],worlds=896)
    project['staged_training_request'].update(current_stage=STAGE,current_protocol=rel(PLAN),current_protocol_frozen=True)
    write(PROJECT,project);print('Selected',cfg['route_selection'],flush=True)


def collect(env,plan,actors,folder,observer,watch,ledger):
    if plan['route_selection']!='admitted-pivot-getup':
        return cross.collect(env,plan,actors,folder,observer,watch,ledger)
    cfg=plan['left_hip'];meter=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
    target=torch.tensor(cfg['target_raw'],device=env.device);center=torch.tensor(cfg['velocity_center'],device=env.device)
    controls={};roles=iter(ROLES)
    class Guided(release.recorder.Composition):
        def action(self,k,sensed,previous):
            action=super().action(k,sensed,previous)
            if k==100:
                role=next(roles);sub=folder/role/'pivot-journal';sub.mkdir(parents=True,exist_ok=True)
                self.pivot=PlantedShift(env,plan,sub);controls[role]=self.pivot
                q=release.recorder.cpu(env.scene['robot'].data.root_link_quat_w)
                pose=release.recorder.classify_release(release.recorder.projected_gravity(q),plan['environment']['criteria']['release_alignment_min'])
                self.supine=torch.as_tensor(np.asarray(pose)=='supine',device=env.device)
            if k==103:
                ids=torch.where(self.supine & (torch.as_tensor(action.mode,device=env.device)==0) &
                    ((action.raw-target).norm(dim=1)>cfg['threshold']) & ((action.actor_input[:,20:34]-center).norm(dim=1)>cfg['velocity_threshold']))[0]
                action.raw[ids]=target;self.commands.history[0,ids]=target
                write(self.pivot.folder/'supine.json',dict(control=k,ids=ids.tolist()))
            if 175<=k<550:
                result=self.pivot(env,k,action,previous,meter)
                if result is not None:
                    ids,sent=result;action.raw[ids]=sent;self.commands.history[0,ids]=sent
            return action
    with patch.object(release.recorder,'Composition',Guided):
        cross.collect(env,plan,actors,folder,observer,watch,ledger)
    meter.check()
    for role,ctl in controls.items():
        ctl.save()
        branch=ledger['branches'][role]
        branch['pivot_sha256']=sha(ctl.folder/'pivot-control.json');branch['supine_sha256']=sha(ctl.folder/'supine.json')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('actions',nargs='+',choices=['freeze','sample','score'])
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for action in ap.parse_args().actions:
            if action=='freeze':
                freeze();continue
            cfg=read(PLAN);models=cfg['getup_weight_comparison']['model_by_role'];roll=cfg['cross_comparison']['roll_by_role']
            with (patch.multiple(reference,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT),
                  patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT/'formal-observer',ROLES=ROLES,collect=collect),
                  patch.multiple(parent,config=release.base.configured,PLAN=PLAN,RecordedObserver=matched.forward.RetryObserver),
                  patch.multiple(matched,KEY=KEY,STAGE=STAGE,ROLES=ROLES,PLAN=PLAN,REPORT=REPORT,REFERENCES=ROLES,
                                CANDIDATES=(),MODEL_SLOTS=models,LABELS=reference.LABELS),
                  patch.multiple(cross,ROLES=ROLES,ROLL_BY_ROLE=roll),
                  patch.object(release.comparison.feedback,'components',driver.isolated_components)):
                (driver.sample if action=='sample' else reference.score)()
