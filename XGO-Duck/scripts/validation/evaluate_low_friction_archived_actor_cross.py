"""Evaluate separate and joint changes of the retained get-up and roll actors."""

from argparse import ArgumentParser
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import torch

from review_roll_landing_net_progress import read_window
import run_nominal_low_friction_getup_weight_comparison as matched


ROOT, PROJECT, read, rel, sha, write = matched.ROOT, matched.PROJECT, matched.read, matched.rel, matched.sha, matched.write
driver, parent, release, verifier = matched.driver, matched.parent, matched.release, matched.verifier
KEY = 'nominal_low_friction_archived_actor_cross'
STAGE = KEY.replace('_', '-')
PLAN = ROOT/'configs/experiments'/f'{KEY}.json'
REPORT = ROOT/'records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/archived-actor-cross'
REFERENCE, GETUP, ROLL, BOTH = ROLES = ('original', 'supine-transfer-only', 'loaded-roll-only', 'supine-transfer-and-loaded-roll')
LABELS = dict(zip(('shared', *ROLES), ('共同跌倒与释放', '原仰卧和原厂滚翻', '仰卧首次承重时长权重',
    '承重转角滚翻权重', '仰卧首次承重与承重转角滚翻权重'), strict=True))
START, END = matched.START, matched.END
GETUP_SLOT = 'getup-supine-transfer-duration-reward'
ROLL_SLOT = 'trained-solved-load-roll'
GETUP_BY_ROLE = {GETUP: GETUP_SLOT, BOTH: GETUP_SLOT}
ROLL_BY_ROLE = {role: ROLL_SLOT if role in (ROLL, BOTH) else 'official-forward-roll' for role in ROLES}


def freeze():
    project = read(PROJECT)
    goals, task = project['goal_execution'], project['staged_training_request']
    node = goals[KEY]
    assert parent.allowed(project,STAGE) and node['status']=='registered' and not task['simulation_running']
    assert not (PLAN.exists() or REPORT.exists() or torch.cuda.is_initialized())
    source, mechanism, supine, roll, old_roll = (goals[node[k]] for k in ('source','mechanisms','supine_source','roll_source','roll_action_source'))
    plan = read(ROOT/source['protocol'],source['protocol_sha256'])
    contact = read(ROOT/mechanism['result'],mechanism['result_sha256'])
    getup_verified = read(ROOT/supine['verification'],supine['verification_sha256'])
    roll_verified = read(ROOT/roll['training_results'],roll['training_results_sha256'])
    roll_route = read(ROOT/old_roll['result'],old_roll['result_sha256'])
    d = plan['composition']
    assert (node['development_seed'],d['worlds'],d['foot_friction']) == (plan['environment']['seed'],896,.8)
    assert (START,node['shared_release_control'],d['release_control']) == (100,100,100)
    assert (END,node['maximum_control'],d['maximum_controls']) == (2125,2125,2125)
    assert node['arms'] == len(ROLES) and node['worlds'] == d['worlds']
    assert dict(plan['solver_comparison']['prefix_changes']) == matched.CLOCK_CHANGES
    assert node['independent_seed_reserved'] == contact['independent_seed_reserved'] == plan['independent_seed_reserved'] == 2247
    assert len(contact['supine_contact_transfer']['left_turn_failed_worlds'])==4
    assert getup_verified['matched_initial_state'] and getup_verified['independent_seed_reserved']==2247
    assert roll_route['results']['trained-solved-load-reward']['command_admission']['strafe-right'] >= 122
    a, b = getup_verified['arms']['candidate'], roll_verified['results']['solved-load-reward']
    assert a['updates']==17 and b['actor_updates']==15 and b['export']['metadata_preserved']
    learned = {GETUP_SLOT:dict(onnx=a['onnx'],checkpoint=a['checkpoints']['model-final.pt'],base='getup-supine',training_seed=5623),
               ROLL_SLOT:dict(onnx=dict(path=b['model'],sha256=b['model_sha256']),
                    checkpoint=dict(path=b['checkpoint'],sha256=b['checkpoint_sha256']),base='official-forward-roll',training_seed=1261)}
    plan['references'].update({rel(file):sha(file) for file in (Path(__file__),Path(matched.__file__),
        Path(release.__file__),Path(verifier.__file__),ROOT/source['protocol'],ROOT/mechanism['result'],
        ROOT/supine['verification'],ROOT/roll['training_results'],ROOT/old_roll['result'])})
    for slot, row in learned.items():
        model = row['onnx']
        plan['models'][slot] = dict(model=model['path'],model_sha256=model['sha256'],seed=1257)
        plan['policy_home'][slot] = plan['policy_home'][row['base']]
        for key in ('onnx','checkpoint'):
            file = row[key]
            assert sha(ROOT/file['path'])==file['sha256']
            plan['references'][file['path']] = file['sha256']
    budget = START+len(ROLES)*(END-START)
    solves = 5*START + len(ROLES)*matched.solve_count(END)
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    run = f'duck-archived-actor-cross-friction080-s1257-{stamp}'
    plan['environment']['run_id'] = run
    d['observer']['sampling_wall_seconds'] = 1800
    plan['standing_pair'].update(roles=list(ROLES),common_snapshot_control=START)
    plan['solver_comparison'].update(fine_solver_interval=[START,160],maximum_solver_launches=solves)
    plan.update(stage=STAGE,record=f'records/evaluations/{run}',maximum_unique_controls=budget,
        maximum_physics_substeps=budget*5,maximum_control_transitions=budget*d['worlds'],
        maximum_sampling_wall_seconds=d['observer']['sampling_wall_seconds'],
        getup_weight_comparison=dict(assessed_previous_failures=list(map(int,contact['supine_contact_transfer']['left_turn_failed_worlds'])),
            model_by_role={role:GETUP_BY_ROLE.get(role,'getup-supine') for role in ROLES}),
        cross_comparison=dict(roll_by_role=ROLL_BY_ROLE,learned_provenance=learned,independent_seed_reserved=2247))
    parent.base.shared.assert_sources(plan)
    receipt = dict(observer=parent.preflight(),physical_steps=0,learning_updates=0,
                   maximum_transitions=plan['maximum_control_transitions'],maximum_solver_launches=solves)
    REPORT.mkdir()
    write(PLAN,plan)
    ticket = REPORT/'preflight.json'
    write(ticket,dict(receipt,protocol_sha256=sha(PLAN)))
    node.update(status='sample-ready',protocol=rel(PLAN),protocol_sha256=sha(PLAN),run_id=run,preflight=rel(ticket))
    state = dict(current_protocol_execution=STAGE+'-frozen',current_evidence=rel(ticket))
    task.update(state,current_protocol=rel(PLAN),current_protocol_frozen=True,
                next_gate='Compare four fixed routes from the shared release against the original gates.')
    project.update(state)
    write(PROJECT,project)
    print('ARCHIVED_ACTOR_CROSS_FROZEN',run,sha(PLAN),plan['maximum_control_transitions'],solves,flush=True)


def collect(env,plan,actors,folder,observer,watch,ledger):
    original_fork = release.recorder.StandingFork
    role_order = iter(ROLES)
    assignments = {}

    class AssignRollAtRestore(original_fork):
        def restore(self):
            state = super().restore()
            role = next(role_order)
            slot = plan['cross_comparison']['roll_by_role'][role]
            # Only route the roll network. The saved physical state and
            # hidden controller state are restored by the original collector.
            self.control.roll.networks['roll'] = actors[slot]
            assignments[role] = dict(model_slot=slot,model_sha256=plan['models'][slot]['model_sha256'])
            return state

    with patch.object(release.recorder,'StandingFork',AssignRollAtRestore):
        matched.collect(env,plan,actors,folder,observer,watch,ledger)
    assert tuple(assignments)==ROLES
    ledger['factor_roll_activation'] = assignments


def score():
    check = verifier.check_boundaries

    def verify_actor(plan,folder,record,trace):
        slot = ROLL_BY_ROLE.get(folder.name,'official-forward-roll')
        # Check actual recorded roll inputs and targets with the installed
        # actor for this role. Other original ONNX boundary checks still run.
        design = dict(plan,models=dict(plan['models']))
        design['models']['official-forward-roll'] = plan['models'][slot]
        return check(design,folder,record,trace)

    with patch.object(verifier,'check_boundaries',verify_actor):
        matched.score()


def paired_readback():
    project = read(PROJECT)
    node, task = project['goal_execution'][KEY], project['staged_training_request']
    assert node['status']=='reviewed' and not task['simulation_running'] and not task['learning_running']
    plan = read(PLAN,node['protocol_sha256'])
    raw = read(ROOT/node['collection'],node['collection_sha256'])
    source = read(ROOT/node['result'],node['result_sha256'])
    assert source['collection_sha256']==node['collection_sha256'] and not source['reserved_seed_used']
    assert tuple(raw['branches'])==ROLES and raw['controls']<=plan['maximum_unique_controls']
    folder = ROOT/plan['record']
    roll_control = plan['composition']['roll_start_control']
    worlds = np.arange(plan['composition']['worlds'])
    starts, admitted = {},{}
    for role,row in source['results'].items():
        slot = ROLL_BY_ROLE[role]
        assert raw['factor_roll_activation'][role] == dict(model_slot=slot,model_sha256=plan['models'][slot]['model_sha256'])
        assert row['verified_boundaries']['stand-to-roll']['onnx_model_max_abs_error']['official-forward-roll'] <= 2e-5
        branch = raw['branches'][role]
        record = dict(prefix=raw['prefix'],role=role,branch=branch)
        starts[role] = read_window(folder,record,worlds,roll_control,roll_control,('qpos',))['qpos'][0,:,:3]
        if 'command_entry_worlds' in branch:
            admitted[role] = np.isin(worlds,branch['command_entry_worlds'])
    comparisons = {}
    for a,b in ((REFERENCE,GETUP),(REFERENCE,ROLL),(GETUP,BOTH),(ROLL,BOTH),(REFERENCE,BOTH)):
        drift = 1000.*np.linalg.norm(starts[a]-starts[b],axis=1)
        compare = dict(roll_entry_root_difference_mm_p95=float(np.quantile(drift,.95)),
                       roll_entry_roots_within_0_15_mm=int((drift<=.15).sum()),command_admission=None)
        if a in admitted and b in admitted:
            old,new = admitted[a],admitted[b]
            compare['command_admission'] = {cmd:dict(gained=worlds[ids][new[ids]&~old[ids]].tolist(),
                lost=worlds[ids][old[ids]&~new[ids]].tolist(),net=int(new[ids].sum()-old[ids].sum()))
                for cmd,ids in plan['seven_command']['groups'].items()}
        comparisons[b+' vs '+a] = compare
    path = REPORT/'paired-effects.json'
    assert not path.exists()
    write(path,dict(status='verified-archived-actor-cross',protocol_sha256=node['protocol_sha256'],
        collection_sha256=node['collection_sha256'],scored_route_sha256=node['result_sha256'],run_id=raw['run_id'],
        independent_seed_reserved=2247,result_roles={role:dict(getup_model=plan['getup_weight_comparison']['model_by_role'][role],
            roll_model=ROLL_BY_ROLE[role],original_route_passed=row['passed_development_gate'],video=row['video'])
            for role,row in source['results'].items()},comparisons=comparisons,
        passing_roles=source['passing_roles'],learning_updates=0,hardware_io=False,reserved_seed_used=False))
    node.update(paired_effects=rel(path),paired_effects_sha256=sha(path))
    task['current_evidence'] = project['current_evidence'] = rel(path)
    task['next_gate'] = ('Repeat the qualified fixed pairing in two full original development routes.' if source['passing_roles']
                         else 'Use the crossed per-command gains and regressions to target the measured remaining stage.')
    write(PROJECT,project)
    print('ARCHIVED_ACTOR_CROSS_VERIFIED',sha(path),source['passing_roles'],flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','sample','score','readback'))
    action = parser.parse_args().action
    with ((Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode(),
          patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,collect=collect),
          patch.multiple(parent,config=release.base.configured,PLAN=PLAN,RecordedObserver=matched.forward.RetryObserver),
          patch.multiple(matched,KEY=KEY,ROLES=ROLES,PLAN=PLAN,REPORT=REPORT,REFERENCES=(REFERENCE,ROLL),
                         CANDIDATES=(GETUP,BOTH),MODEL_SLOTS=GETUP_BY_ROLE,LABELS=LABELS),
          patch.object(release.comparison.feedback,'components',driver.isolated_components)):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'freeze':freeze,'sample':driver.sample,'score':score,'readback':paired_readback}[action]()
