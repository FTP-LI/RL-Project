"""Run two complete development routes only after the neck candidate passes the short route."""
import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_roll_midpoint_neck_contact as short
from nominal_skill_composition_controller import ROLLING

dev=short.route
KEY='neck_contact_full_route'
STAGE=KEY.replace('_','-')
PLAN=dev.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=dev.ROOT/'records/reports'/STAGE


def collect(env,plan,actors,folder,observer,watch,ledger):
    rule=plan['neck_test'];roles=tuple(plan['standing_pair']['roles']);ordered=iter(roles)
    idx=plan['walking']['joint_names'].index('neck_pitch');limit=plan['environment']['joint_limits'][idx]
    journal={r:[] for r in roles}
    class Guided(dev.release.recorder.Composition):
        def action(self,k,sensed,previous):
            if k==100:self.role=next(ordered)
            return super().action(k,sensed,previous)
        def apply(self,term,previous,k,action):
            super().apply(term,previous,k,action)
            if not rule['first']<=k<rule['stop']:return
            ids=torch.as_tensor(action.mode==ROLLING,device=env.device)
            before=term._processed_actions[:,idx].clone()
            proposed=(before[ids]+rule['offset_rad']).clamp(*limit)
            for key in ('requested_target','projected_destination','previous_target','_processed_actions'):
                getattr(term,key)[ids,idx]=proposed
            delta=(term._processed_actions[:,idx]-before).cpu().numpy()
            journal[self.role].append((k,ids.cpu().numpy(),delta))
    with patch.object(dev.release.recorder,'Composition',Guided),patch.object(dev,'ROLES',roles):
        dev.collect(env,plan,actors,folder,observer,watch,ledger)
    for role,rows in journal.items():
        steps,masks,changes=zip(*rows)
        assert list(steps)==list(range(rule['first'],rule['stop']))
        delta=np.asarray(changes);active=np.asarray(masks)
        assert np.all(delta[~active]==0) and np.all(delta[active]>=0) and delta.max()>.019
        path=folder/role/'neck-application.npz';np.savez_compressed(path,controls=steps,active=active,delta_rad=delta)
        ledger['branches'][role]['neck_application_sha256']=dev.sha(path)


def freeze():
    p=dev.read(dev.PROJECT);nodes=p['goal_execution']
    source=nodes[short.KEY];score=dev.read(dev.ROOT/source['result'],source['result_sha256'])
    row=score['roles'][short.ROLES[-1]]
    assert score['original_route_still_reachable'] and row['landed']>=812 and min(row['admission'].values())>=122
    assert KEY not in nodes and not PLAN.exists()
    short_cfg=dev.read(short.PLAN,source['protocol_sha256'])
    base=nodes[dev.KEY];cfg=dev.read(dev.PLAN,base['protocol_sha256'])
    assert all(cfg['models'][k]==v for k,v in short_cfg['models'].items())
    cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,neck_test=short_cfg['neck_test'])
    cfg['environment']['run_id']=STAGE
    for path in (Path(__file__).resolve(),dev.ROOT/source['result'],short.PLAN):
        cfg['references'][dev.rel(path)]=dev.sha(path)
    dev.write(PLAN,cfg)
    REPORT.mkdir(exist_ok=True)
    nodes[KEY]=dict(status='sample-ready',run_id=STAGE,development_seed=1257,independent_seed_reserved=2247,
                    protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),worlds=896)
    p['staged_training_request'].update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True)
    dev.write(dev.PROJECT,p)


def main():
    if not PLAN.exists():freeze()
    cfg=dev.read(PLAN)
    with (patch.multiple(dev.reference,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT),
          patch.multiple(dev.driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT/'formal-observer',ROLES=dev.ROLES,collect=collect),
          patch.multiple(dev.parent,config=dev.release.base.configured,PLAN=PLAN,RecordedObserver=dev.matched.forward.RetryObserver),
          patch.multiple(dev.matched,KEY=KEY,STAGE=STAGE,ROLES=dev.ROLES,PLAN=PLAN,REPORT=REPORT,REFERENCES=dev.ROLES,
                         CANDIDATES=(),MODEL_SLOTS=cfg['getup_weight_comparison']['model_by_role'],LABELS=dev.reference.LABELS),
          patch.multiple(dev.cross,ROLES=dev.ROLES,ROLL_BY_ROLE=cfg['cross_comparison']['roll_by_role']),
          patch.object(dev.release.comparison.feedback,'components',dev.driver.isolated_components)):
        state=dev.read(dev.PROJECT)['goal_execution'][KEY]
        if 'collection' not in state:dev.driver.sample()
        dev.reference.score()

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
