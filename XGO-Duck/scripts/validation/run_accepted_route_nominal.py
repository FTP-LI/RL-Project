"""Run only the accepted controller at nominal friction, apart from the development candidate."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import run_online_standing_transfer as origin
import score_walk_stance_nominal as nominal

dev=origin.dev
ROOT=dev.ROOT
KEY='accepted_route_nominal'
STAGE=KEY.replace('_','-')
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
EXP=ROOT/'records/experiments'/STAGE

def freeze():
    project=dev.read(dev.PROJECT)
    g=project['goal_execution'];s=project['staged_training_request']
    assert not s['simulation_running'] and not s['learning_running'] and not s['deployment_authorized_now']
    old=g[origin.KEY]
    assert old['both_repeats_passed'] and KEY not in g
    cfg=dev.read(origin.PLAN,old['protocol_sha256'])
    assert cfg['composition']['foot_friction']==.8 and cfg['live_getup']['controller']=='neck-release'
    assert cfg['environment']['seed']==1257 and cfg['composition']['maximum_controls']==2125
    assert len(cfg['models'])==10 and len({z['model_sha256'] for z in cfg['models'].values()})==9 and cfg['composition']['worlds']==896
    assert cfg['seven_command']['minimum_overall']==852 and set(cfg['seven_command']['minimum_by_command'].values())=={122}
    low=ROOT/cfg['friction_development']['startup_fields']
    new=low.parent.parent/'nominal'/low.name
    diffs={}
    for name in ['reset.npz',low.name]:
        with np.load(low.with_name(name)) as a,np.load(new.with_name(name)) as b:
            assert a.files==b.files
            for field in a.files:
                if np.array_equal(a[field],b[field]):continue
                assert field=='expanded_geom_friction' and name==low.name
                idx=np.where(a[field]!=b[field])
                assert set(idx[1])=={12,30} and set(idx[2])=={0} and len(idx[0])==1792
                assert np.all(a[field][idx]==np.float32(.8)) and np.all(b[field][idx]==1.)
                diffs[field]=len(idx[0])
    assert diffs=={'expanded_geom_friction':1792}
    dev.write(REPORT/'initial.json',dict(source=dev.sha(origin.PLAN),low=dev.sha(low),nominal=dev.sha(new),
              reset_equal=True,differences=diffs,geom_ids=[12,30],worlds=896,seed=1257))
    cfg['composition']['foot_friction']=1.
    cfg['friction_development']['startup_fields']=dev.rel(new)
    cfg['standing_pair']['archived_initial']=dev.rel(new.with_name('proof.json'))
    cfg.update(stage=STAGE,record='records/evaluations/'+STAGE)
    cfg['environment']['run_id']=STAGE
    for path in [origin.PLAN,Path(__file__).resolve(),Path(nominal.__file__).resolve(),new,new.with_name('proof.json'),
                  new.with_name('reset.npz'),REPORT/'initial.json',EXP/'protocol.md']:
        cfg['references'][dev.rel(path)]=dev.sha(path)
    dev.write(PLAN,cfg)
    g[KEY]=dict(status='sample-ready',protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),run_id=STAGE,
                development_seed=1257,hardware_io=False,learning_updates=0,adopted=False)
    g.update(current_phase=STAGE,current_protocol=dev.rel(PLAN),current_protocol_execution='sample-ready')
    project.update(current_phase=STAGE)
    s.update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True,current_protocol_execution='sample-ready')
    dev.write(dev.PROJECT,project)
    print('FROZEN',dev.sha(PLAN),flush=True)

def score():
    with patch.object(dev.matched,'score',nominal.score):dev.cross.score()
    project=dev.read(dev.PROJECT)
    node=project['goal_execution'][KEY]
    recorded=dev.read(ROOT/node['result'],node['result_sha256'])
    assert recorded['friction']==1. and recorded['seed']==1257
    check={}
    for name,row in recorded['results'].items():
        poses=[x for b in ('requested','actual') for x in row['getup'][b].values()]
        check[name]=bool(len(poses)==8 and all(x['timely_holds']>=.95*x['episodes'] for x in poses)
                  and row['controls']==2125 and row['roll_complete']>=812 and row['passed_development_gate']
                  and row['complete']>=852 and len(row['commands'])==7 and all(x['complete']>=122 for x in row['commands'].values()))
    dec=REPORT/'decision.json'
    dev.write(dec,dict(roles=check,passed=len(check)==2 and all(check.values()),friction=1.,source=node['result_sha256'],hardware_io=False,learning_updates=0))
    node.update(decision=dev.rel(dec),decision_sha256=dev.sha(dec),both_repeats_passed=dev.read(dec)['passed'])
    dev.write(dev.PROJECT,project)
    print('NOMINAL_ACCEPTED_MODEL',check,flush=True)

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists():freeze()
        spec=dev.read(PLAN)
        assert spec['composition']['foot_friction']==1. and spec['models']==dev.read(origin.PLAN)['models']
        driver=origin.origin.online.previous.live.neck
        with patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,collect=origin.collect),patch.object(dev.reference,'score',score):
            driver.main()
