"""Recheck an admitted fixed actor pairing twice on the original development route."""

from argparse import ArgumentParser
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import torch

import evaluate_low_friction_archived_actor_cross as cross


ROOT, PROJECT, read, rel, sha, write = cross.ROOT, cross.PROJECT, cross.read, cross.rel, cross.sha, cross.write
driver, parent, release, matched = cross.driver, cross.parent, cross.release, cross.matched
KEY = 'nominal_low_friction_selected_actor_repeat'
STAGE = KEY.replace('_', '-')
PLAN = ROOT/'configs/experiments'/f'{KEY}.json'
REPORT = cross.REPORT/'development-repeat'
ROLES = ('selected-first','selected-repeat')
LABELS = {'shared':'共同跌倒与释放',ROLES[0]:'联合方案固定复验第一遍',ROLES[1]:'联合方案固定复验第二遍'}


def source_choice(project):
    goals = project['goal_execution']
    node = goals[KEY]
    source = goals[node['source']]
    plan = read(ROOT/source['protocol'],source['protocol_sha256'])
    score = read(ROOT/source['result'],source['result_sha256'])
    readback = read(ROOT/source['paired_effects'],source['paired_effects_sha256'])
    assert readback['scored_route_sha256'] == source['result_sha256'] and not readback['reserved_seed_used']
    assert score['passing_roles'] == readback['passing_roles']

    def rank(role):
        row, policy = score['results'][role], readback['result_roles'][role]
        count = min(value['complete'] for value in row['commands'].values())
        changes = int(policy['getup_model']!='getup-supine')+int(policy['roll_model']!='official-forward-roll')
        assert row['passed_development_gate'] and policy['original_route_passed']
        return count,row['complete'],-changes

    selected = max(score['passing_roles'],key=rank)
    assert selected == node['selected_arm']
    return node,source,plan,readback['result_roles'][selected],rank(selected)


def freeze():
    project = read(PROJECT)
    task = project['staged_training_request']
    node, source, plan, actors, chosen_rank = source_choice(project)
    assert parent.allowed(project,STAGE) and node['status']=='registered' and not task['simulation_running']
    assert not (PLAN.exists() or REPORT.exists() or torch.cuda.is_initialized())
    d, seven = plan['composition'], plan['seven_command']
    assert (d['worlds'],d['foot_friction'],plan['environment']['seed'],node['development_seed']) == (896,.8,1257,1257)
    assert (node['release_control'],d['release_control'],node['maximum_control'],d['maximum_controls']) == (100,100,2125,2125)
    assert set(seven['minimum_by_command'].values()) == {node['minimum_original_per_command']} == {122}
    assert seven['minimum_overall'] == node['minimum_original_complete'] == 852
    assert plan['independent_seed_reserved']==node['independent_seed_reserved']==2247
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    run = f'duck-selected-actor-repeat-friction080-s1257-{stamp}'
    start,end = cross.START,cross.END
    controls = start+len(ROLES)*(end-start)
    solves = 5*start+len(ROLES)*matched.solve_count(end)
    plan['environment']['run_id'] = run
    d['observer']['sampling_wall_seconds'] = 1200
    plan['standing_pair'].update(roles=list(ROLES),common_snapshot_control=start)
    plan['solver_comparison']['maximum_solver_launches'] = solves
    plan['getup_weight_comparison']['model_by_role'] = dict.fromkeys(ROLES,actors['getup_model'])
    plan['cross_comparison']['roll_by_role'] = dict.fromkeys(ROLES,actors['roll_model'])
    plan.update(stage=STAGE,record=f'records/evaluations/{run}',maximum_unique_controls=controls,
        maximum_physics_substeps=controls*5,maximum_control_transitions=controls*d['worlds'],
        maximum_sampling_wall_seconds=d['observer']['sampling_wall_seconds'],
        selected_pairing=dict(source_role=node['selected_arm'],rank=list(chosen_rank),actors=actors,
                             original_thresholds=True,both_repeats_required=True))
    for path in (source['protocol'],source['result'],source['paired_effects'],rel(Path(__file__).resolve())):
        plan['references'][path] = sha(ROOT/path)
    parent.base.shared.assert_sources(plan)
    preflight = parent.preflight()
    REPORT.mkdir()
    write(PLAN,plan)
    receipt = REPORT/'preflight.json'
    write(receipt,dict(protocol_sha256=sha(PLAN),observer=preflight,physical_steps=0,learning_updates=0,
        maximum_transitions=plan['maximum_control_transitions'],maximum_solver_launches=solves))
    node.update(status='sample-ready',protocol=rel(PLAN),protocol_sha256=sha(PLAN),preflight=rel(receipt),run_id=run)
    state = dict(current_protocol_execution=STAGE+'-frozen',current_evidence=rel(receipt))
    task.update(state,current_protocol=rel(PLAN),current_protocol_frozen=True,
        next_gate='Verify both complete original development routes before expanding to the independent seed.')
    project.update(state)
    write(PROJECT,project)
    print('SELECTED_ACTOR_REPEAT_FROZEN',run,sha(PLAN),plan['maximum_control_transitions'],solves,flush=True)


def score():
    cross.score()
    project = read(PROJECT)
    node, task = project['goal_execution'][KEY], project['staged_training_request']
    plan = read(PLAN,node['protocol_sha256'])
    scored = read(ROOT/node['result'],node['result_sha256'])
    raw = read(ROOT/node['collection'],node['collection_sha256'])
    assert tuple(scored['results'])==ROLES and tuple(raw['factor_roll_activation'])==ROLES
    assert all(value['model_slot']==plan['selected_pairing']['actors']['roll_model'] for value in raw['factor_roll_activation'].values())
    both = all(row['passed_development_gate'] and row['controls']==cross.END for row in scored['results'].values())
    route = REPORT/'repeat-decision.json'
    assert not route.exists()
    write(route,dict(status='verified-selected-actor-development-repeat',score_sha256=node['result_sha256'],
        protocol_sha256=node['protocol_sha256'],collection_sha256=node['collection_sha256'],
        both_passed=both,development_seed=1257,independent_seed_reserved=2247,
        roles={role:dict(controls=row['controls'],complete=row['complete'],command_admission=row['command_admission'],
                        video=row['video']) for role,row in scored['results'].items()},
        hardware_io=False,learning_updates=0,reserved_seed_used=False))
    node.update(both_repeats_passed=both,decision=rel(route),decision_sha256=sha(route))
    state = dict(current_evidence=rel(route),current_protocol_execution=STAGE+'-reviewed')
    task.update(state,next_gate=('Run the original independent confirmation on seed 2247.' if both else
        'Review the observed original-gate shortfall in the two fixed candidate repeats.'))
    project.update(state)
    write(PROJECT,project)
    print('SELECTED_ACTOR_REPEAT_VERIFIED',sha(route),both,scored['passing_roles'],flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','sample','score'))
    action = parser.parse_args().action
    _, _, _, selection, _ = source_choice(read(PROJECT))
    getup = dict.fromkeys(ROLES,selection['getup_model']) if selection['getup_model']!='getup-supine' else {}
    roll = dict.fromkeys(ROLES,selection['roll_model'])
    with ((Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode(),
          patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,collect=cross.collect),
          patch.multiple(parent,config=release.base.configured,PLAN=PLAN,RecordedObserver=matched.forward.RetryObserver),
          patch.multiple(matched,KEY=KEY,STAGE=STAGE,ROLES=ROLES,PLAN=PLAN,REPORT=REPORT,REFERENCES=ROLES,
                         CANDIDATES=(),MODEL_SLOTS=getup,LABELS=LABELS),
          patch.multiple(cross,ROLES=ROLES,ROLL_BY_ROLE=roll),
          patch.object(release.comparison.feedback,'components',driver.isolated_components)):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'freeze':freeze,'sample':driver.sample,'score':score}[action]()
