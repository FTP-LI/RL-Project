"""Open seed 2247 only after both original development routes have passed with one frozen controller."""
import argparse
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import run_getup_guidance_full_route as dev
import confirm_nominal_low_friction_roll_route as independent

ROOT,PROJECT,read,write,sha,rel=dev.ROOT,dev.PROJECT,dev.read,dev.write,dev.sha,dev.rel
driver,parent,release,matched,cross=dev.driver,dev.parent,dev.release,dev.matched,dev.cross
SEED=2247;ROLE='independent';KEY='getup_guidance_independent';STAGE=KEY.replace('_','-')
PLAN=ROOT/'configs/experiments'/f'{KEY}.json';REPORT=ROOT/'records/reports'/STAGE


def freeze():
    project=read(PROJECT);goals=project['goal_execution']
    node=goals[dev.KEY];verdict=read(ROOT/node['decision'],node['decision_sha256'])
    assert node['both_repeats_passed'] and verdict['both_passed'] and node['independent_seed_reserved']==SEED
    results=read(ROOT/node['result'],node['result_sha256'])['results']
    assert all(r['passed_development_gate'] and r['controls']==2125 for r in results.values())
    assert KEY not in goals and not PLAN.exists()
    plan=read(ROOT/node['protocol'],node['protocol_sha256']);env=plan['environment'];d=plan['composition']
    slot=plan['getup_weight_comparison']['model_by_role'][dev.ROLES[0]]
    roll=plan['cross_comparison']['roll_by_role'][dev.ROLES[0]]
    assert len(set(plan['getup_weight_comparison']['model_by_role'].values()))==1
    assert len(set(plan['cross_comparison']['roll_by_role'].values()))==1
    for info in plan['models'].values():assert sha(ROOT/info['model'])==info['model_sha256']
    codes=np.random.default_rng(SEED).permutation(np.repeat(range(4),[d['requested_pose_counts'][p] for p in parent.POSES]))
    groups=parent.balanced_groups(codes,plan['seven_command']['commands'],SEED+70000)
    assert groups!=plan['seven_command']['groups'] and all(len(g)==128 for g in groups.values())
    run=STAGE+'-'+datetime.now().strftime('%Y%m%dT%H%M%S')
    env.update(seed=SEED,run_id=run,split=dict(pose_codes=codes.tolist(),groups={p:np.flatnonzero(codes==i).tolist() for i,p in enumerate(parent.POSES)}))
    d['seed']=SEED;plan['seven_command']['groups']=groups
    plan['standing_pair'].update(roles=[ROLE],archived_initial=rel(REPORT/'zero/proof.json'))
    plan['friction_development']['startup_fields']=rel(REPORT/'zero/physical-fields.npz')
    plan['getup_weight_comparison']['model_by_role']={ROLE:slot}
    plan['cross_comparison']['roll_by_role']={ROLE:roll}
    end=d['maximum_controls'];solves=5*matched.START+matched.solve_count(end)
    plan['solver_comparison']['maximum_solver_launches']=solves
    plan.update(stage=STAGE,record='records/evaluations/'+run,maximum_unique_controls=end,maximum_control_transitions=end*len(codes),
        maximum_physics_substeps=5*end,development_proof=node['decision_sha256'])
    REPORT.mkdir(exist_ok=True);write(PLAN,plan)
    goals[KEY]=dict(status='zero-ready',run_id=run,worlds=len(codes),protocol=rel(PLAN),protocol_sha256=sha(PLAN),seed=SEED)
    project['staged_training_request'].update(current_stage=STAGE,current_protocol=rel(PLAN),current_protocol_frozen=True)
    write(PROJECT,project)


def collect(env,plan,actors,folder,observer,watch,ledger):
    assert plan['environment']['seed']==SEED==plan['composition']['seed']
    ledger['reserved_seed_used']=True
    return dev.collect(env,plan,actors,folder,observer,watch,ledger)


def score():
    project,plan=driver.checked('score-pending');node=project['goal_execution'][KEY];folder=ROOT/plan['record']
    raw=read(folder/'collection.json',node['collection_sha256'])
    assert raw['status']=='collected' and raw['reserved_seed_used'] and not raw['learning_updates'] and not raw['hardware_io']
    assert raw['actor_weights_unchanged'] and raw['actual_slide_friction']==.8 and raw['resets']==1
    assert sha(folder/'protocol.json')==node['protocol_sha256'] and tuple(raw['branches'])==(ROLE,)
    branch=raw['branches'][ROLE];assert raw['controls']==branch['controls'] and raw['transitions']==896*raw['controls']
    assert raw['solver_launches']==5*matched.START+matched.solve_count(branch['controls'])
    common=dict(raw['prefix'],qpos_joint_addresses=raw['qpos_joint_addresses'],camera_command=raw['camera_command'])
    initial=matched.record(folder/'initial.npz',raw['initial_sha256'],('qpos','requested_pose'))
    fork=read(folder/'fork.json',raw['fork_sha256']);prefix=matched.comparison.read_trace(folder/'shared',common['chunks'],1,matched.START,matched.comparison.EVIDENCE_FIELDS,sha)
    verifier=matched.verifier;check=verifier.check_boundaries;roll=plan['cross_comparison']['roll_by_role'][ROLE]
    def boundaries(p,*args):
        models=dict(p['models']);models['official-forward-roll']=models[roll]
        return check(dict(p,models=models),*args)
    with patch.object(verifier,'standing_checks',matched.release_boundary),patch.object(verifier,'check_boundaries',boundaries):
        outcome,_,first=verifier.verify_branch(plan,folder/ROLE,branch,prefix,common,initial,fork)
    route=matched.record(folder/'release-routing.npz',raw['release_routing_sha256'],('latched_supine','right','gravity'))
    poses=matched.record(folder/'release-poses.npz',raw['release_sha256'],('poses',))['poses']
    matched.physical_readback(plan,folder,raw,ROLE,poses,first,route['latched_supine']&~route['right'])
    if branch['controls']==2125:
        assert len(raw['forward_input_readback'][ROLE])==2
        for r in raw['forward_input_readback'][ROLE]:
            assert r['actual']==float(matched.forward.modeled_x(plan['forward_input_route'],r['control']))
    passed=outcome['passed_development_gate'] and branch['controls']==2125
    path=REPORT/'analysis.json';write(path,dict(seed=SEED,independent=True,collection_sha256=node['collection_sha256'],
        source_decision=plan['development_proof'],result=outcome,passed=passed,learning_updates=0,hardware_io=False))
    node.update(status='reviewed',passed=passed,result=rel(path),result_sha256=sha(path));write(PROJECT,project)
    print('INDEPENDENT',passed,outcome['complete'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('actions',nargs='+',choices=['freeze','zero','sample','score'])
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for action in ap.parse_args().actions:
            if action=='freeze':freeze();continue
            plan=read(PLAN);models=plan['getup_weight_comparison']['model_by_role'];roll=plan['cross_comparison']['roll_by_role']
            with (patch.object(dev,'ROLES',(ROLE,)),patch.multiple(independent,KEY=KEY,STAGE=STAGE,SEED=SEED,PLAN=PLAN,REPORT=REPORT),
                  patch.multiple(parent,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,config=release.base.configured,RecordedObserver=matched.forward.RetryObserver),
                  patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT/'formal-observer',ROLES=(ROLE,),collect=collect),
                  patch.multiple(cross,ROLES=(ROLE,),ROLL_BY_ROLE=roll),
                  patch.multiple(matched,ROLES=(ROLE,),MODEL_SLOTS=models,LABELS={'shared':'共同释放',ROLE:'独立路线验收'}),
                  patch.object(release.comparison.feedback,'components',driver.isolated_components)):
                {'zero':independent.zero,'sample':driver.sample,'score':score}[action]()
