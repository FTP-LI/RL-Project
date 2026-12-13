"""Carry the tested forward input into the original low-friction full route."""

from argparse import ArgumentParser
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import torch

from forward_input_timing import post_entry_forward_input
from walking_actuator_yaw_feedback import projected_feedback_target
import run_nominal_low_friction_forward_right_feedback as baseline
from recover_nominal_low_friction_forward_right_feedback import KEY as EARLIER_KEY, RetryObserver


ROOT, PROJECT, read, rel, sha, write = baseline.ROOT, baseline.PROJECT, baseline.read, baseline.rel, baseline.sha, baseline.write
window, driver, parent, comparison = baseline.window, baseline.driver, baseline.parent, baseline.comparison
original, recorder, verifier, controller = baseline.original, baseline.recorder, baseline.verifier, baseline.controller
KEY = 'nominal_low_friction_forward_input_route'
STAGE = KEY.replace('_', '-')
PLAN = ROOT/'configs/experiments'/f'{KEY}.json'
REPORT = baseline.REPORT.with_name('low-friction-forward-input-route')
REFS = ('original-input-first','original-input-repeat')
CANDIDATE = 'forward-input-0115'
ROLES = (*REFS,CANDIDATE)
LABELS = dict(zip(('shared',*ROLES),('共同跌倒、起身、滚翻与站稳','原前进输入第一遍','原前进输入第二遍','前进模型输入0.115m/s'),strict=True))
ENTRY, END = baseline.ENTRY, baseline.END


def modeled_x(settings, control):
    return np.float32(post_entry_forward_input(
        [settings['external_command_m_s'],0.,0.],control,ENTRY,settings['delay_controls'],settings['ramp_controls'],
        settings['external_command_m_s'],settings['internal_input_m_s'])[0])


def freeze():
    project = read(PROJECT)
    g, task = project['goal_execution'], project['staged_training_request']
    node, prior = g[KEY], g[EARLIER_KEY]
    assert parent.allowed(project,STAGE) and node['status']=='design-ready' and not task['simulation_running']
    assert not PLAN.exists() and not REPORT.exists()
    full_input = read(ROOT/node['source'],node['source_sha256'])
    assert full_input['passed_development_motion_gate'] and not full_input['heldout_used']
    assert full_input['candidate']==CANDIDATE and full_input['internal_input_m_s']==.115
    for seed in (1247,1248):
        case = full_input['cases'][f's{seed}-friction-low']
        assert (case['seed'],case['foot_friction'])==(seed,.8)
        assert case['arms'][CANDIDATE]['passed']==128 and case['arms'][CANDIDATE]['action_gate_passed']
    old = read(ROOT/prior['result'],prior['result_sha256'])
    assert prior['status']=='reviewed' and not old['full_route_admitted'] and not old['reserved_seed_used']
    plan = read(ROOT/prior['protocol'],prior['protocol_sha256'])
    d, seven = plan['composition'], plan['seven_command']
    assert (d['worlds'],d['foot_friction'],plan['environment']['seed'],d['existing_low_friction_reserved_seed'])==(896,.8,1257,2246)
    assert (d['command_entry_control'],d['maximum_controls'])==(ENTRY,END)
    assert seven['commands']['forward']==[.15,0.,0.] and seven['minimum_overall']==852
    assert set(seven['minimum_by_command'].values())=={122}
    assert plan['walking']['criteria']['yaw_error_max']==.20
    settings = dict(external_command_m_s=.15,internal_input_m_s=.115,delay_controls=200,ramp_controls=15,
        minimum_paired_yaw_improvement_rad_s=.002,
        proof='Only the official forward actor input slot 48 changes. Score original physical requests and compare all seven groups.')
    np.testing.assert_allclose([modeled_x(settings,ENTRY+t) for t in (199,200,215,999)], [.21,.21,.161,.161],atol=2e-7,rtol=0)
    assert .161 < modeled_x(settings,ENTRY+201) < .21
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    run = 'duck-forward-input-route-friction080-s1257-'+stamp
    plan['environment']['run_id'] = run
    plan['standing_pair'].update(roles=list(ROLES),common_snapshot_control=ENTRY)
    controls = ENTRY+len(ROLES)*(END-ENTRY)
    launches = baseline.PREFIX_LAUNCHES+5*(controls-ENTRY)
    plan['solver_comparison'].update(maximum_solver_launches=launches)
    plan.update(stage=STAGE,record=f'records/evaluations/{run}',maximum_unique_controls=controls,
        maximum_physics_substeps=5*controls,maximum_control_transitions=controls*d['worlds'],forward_input_route=settings)
    for file in (ROOT/prior['protocol'],ROOT/prior['result'],ROOT/node['source'],Path(__file__).resolve(),
                 Path(post_entry_forward_input.__code__.co_filename).resolve()):
        plan['references'][rel(file)] = sha(file)
    parent.base.shared.assert_sources(plan)
    observer = parent.preflight()
    REPORT.mkdir()
    write(PLAN,plan)
    ticket = REPORT/'preflight.json'
    write(ticket,dict(protocol_sha256=sha(PLAN),observer=observer,physical_substeps=0,matched_command_control=ENTRY,
        maximum_batched_controls=controls,maximum_solver_launches=launches,learning_updates=0,hardware_io=False))
    node.update(status='sample-ready',protocol=rel(PLAN),protocol_sha256=sha(PLAN),preflight=rel(ticket),run_id=run)
    info = dict(current_protocol_execution=STAGE+'-frozen',current_evidence=rel(ticket))
    task.update(info,current_protocol=rel(PLAN),current_protocol_frozen=True,
        next_gate='Compare all three physical 42.5 s routes using the original external 0.15 m/s forward and other six commands.')
    project.update(info)
    write(PROJECT,project)
    print('FORWARD_INPUT_ROUTE_FROZEN',run,sha(PLAN),controls,launches,flush=True)


def collect(env, plan, actors, folder, observer, watch, ledger):
    settings = plan['forward_input_route']
    role = 'shared'
    tables = {r:[] for r in ROLES}
    effect = {}
    command_input = controller.SevenCommandTurnFeedbackController
    original_composition = recorder.Composition

    class Clock(original.SolverClock):
        def __init__(self, env, folder, plan):
            super().__init__(env,folder,plan)
            self.rows['shared']['transitions'] = []

        def enter(self, branch):
            nonlocal role
            self.role = role = branch
            self.rows[branch] = self.new_arm()
            self.check_model_step(1)

        def control_step(self, action):
            k = env.common_step_counter
            if self.role=='shared' and k in baseline.PREFIX_CLOCK:
                self.select(baseline.PREFIX_CLOCK[k])
                self.rows['shared']['transitions'].append([k,self.factor])
            return super().control_step(action)

    class ForwardInput(command_input):
        def advance(self, control, sensed):
            inputs, bridge = super().advance(control,sensed)
            if role=='shared':
                return inputs,bridge
            active = self.forward_worlds & (self.mode==controller.COMMAND)
            ids = torch.nonzero(active).flatten()
            before = inputs[ids,48].clone()
            if role==CANDIDATE and control>ENTRY+settings['delay_controls']:
                inputs[ids,48] = float(modeled_x(settings,control))
            tables[role].append(dict(control=control,ids=parent.cpu(ids),before=parent.cpu(before),actual=parent.cpu(inputs[ids,48])))
            return inputs,bridge

    class AuditedComposition(original_composition):
        def apply(self, term, previous, control, action):
            super().apply(term,previous,control,action)
            if role!=CANDIDATE or control!=ENTRY+settings['delay_controls']+1:
                return
            table = tables[role][-1]
            assert table['control']==control and len(table['ids'])>0
            ids = torch.as_tensor(table['ids'],device=env.device)
            assert not action.bridge[ids].any()
            bank = self.commands
            home, limits = bank.homes[controller.COMMAND], bank.limits
            original_input = action.actor_input[ids].clone()
            original_input[:,48] = torch.as_tensor(table['before'],device=env.device)
            actor = actors['forward-official']
            old_raw = actor(parent.base.shared.td('actor',original_input))
            alternative_input = original_input.clone()
            alternative_input[:,50] = action.yaw[ids]
            old_alt = actor(parent.base.shared.td('actor',alternative_input))
            old_target = (old_raw+home).clamp(min=limits[:,0],max=limits[:,1])
            before,_ = projected_feedback_target(old_target,old_alt,home,limits,bank.feedback.maximum_target_change)
            new_target = (action.raw[ids]+home).clamp(min=limits[:,0],max=limits[:,1])
            actual,_ = projected_feedback_target(new_target,action.alternate[ids],home,limits,bank.feedback.maximum_target_change)
            torch.testing.assert_close(actual,term._processed_actions[ids],atol=0,rtol=0)
            delta = float((actual-before).abs().max().item())
            assert np.isfinite(delta) and delta>0
            effect.update(control=control,worlds=len(ids),maximum_target_delta_rad=delta,
                          minimum_actor_input=float(table['actual'].min()),maximum_actor_input=float(table['actual'].max()))
            write(folder/'first-input-effect.json',effect)

    seven = plan['seven_command']
    # Record all 20 seconds even if upstream admission makes the final gate
    # mathematically unreachable. The verifier applies the frozen thresholds.
    recording = dict(plan,seven_command=dict(seven,minimum_overall=0,minimum_by_command={k:0 for k in seven['groups']}))
    publish = observer.publish

    def label(directory,state):
        publish(directory,dict(state,purpose=f'低摩擦整段前进输入对照｜{LABELS[state["phase"]]}'))

    with (patch.multiple(window,WindowClock=Clock,ROLES=ROLES,LABELS=LABELS),
          patch.object(controller,'SevenCommandTurnFeedbackController',ForwardInput),
          patch.object(recorder,'Composition',AuditedComposition),patch.object(observer,'publish',label)):
        window.collect(env,recording,actors,folder,observer,watch,ledger)
    table_file = folder/'forward-input-readback.npz'
    np.savez_compressed(table_file,**{f'{r}/{key}':np.stack([row[key] for row in table])
                                     for r,table in tables.items() for key in table[0]})
    ledger.update(forward_input_sha256=sha(table_file),
                  first_input_effect_sha256=sha(folder/'first-input-effect.json') if effect else None)


def verify_input(plan, folder, raw, first):
    settings = plan['forward_input_route']
    path = folder/'forward-input-readback.npz'
    assert sha(path)==raw['forward_input_sha256']
    controls = np.arange(ENTRY,END)
    changed = (controls>ENTRY+settings['delay_controls'])
    evidence = {}
    with np.load(path,allow_pickle=False) as table:
        for role in ROLES:
            admitted = np.flatnonzero(first[role]['mode']==controller.COMMAND)
            ids = np.intersect1d(admitted,plan['seven_command']['groups']['forward'])
            np.testing.assert_array_equal(table[f'{role}/control'],controls)
            np.testing.assert_array_equal(table[f'{role}/ids'],np.broadcast_to(ids,(len(controls),len(ids))))
            before, actual = (table[f'{role}/{k}'] for k in ('before','actual'))
            np.testing.assert_array_equal(actual[~changed],before[~changed])
            if role==CANDIDATE:
                expected = np.asarray([modeled_x(settings,k) for k in controls[changed]],dtype=np.float32)[:,None]
                np.testing.assert_array_equal(actual[changed],np.broadcast_to(expected,actual[changed].shape))
            else:
                np.testing.assert_array_equal(before,actual)
            evidence[role] = dict(worlds=len(ids),changed_samples=int((actual!=before).sum()),
                final_input=float(actual[-1,0]),first_forward_control=ENTRY)
    effect = read(folder/'first-input-effect.json',raw['first_input_effect_sha256'])
    assert effect['control']==ENTRY+settings['delay_controls']+1 and effect['maximum_target_delta_rad']>0
    assert evidence[CANDIDATE]['changed_samples']>0
    evidence['first_actuation'] = effect
    return evidence


def score():
    project, plan = driver.checked('score-pending')
    node = project['goal_execution'][KEY]
    folder = ROOT/plan['record']
    raw = read(folder/'collection.json',node['collection_sha256'])
    assert (raw['status'],raw['actual_slide_friction'],raw['resets'])==('collected',.8,1)
    assert raw['actor_weights_unchanged'] and not (raw['learning_updates'] or raw['reserved_seed_used'] or raw['hardware_io'])
    assert raw['transitions']==plan['maximum_control_transitions'] and raw['solver_launches']==plan['solver_comparison']['maximum_solver_launches']
    assert sha(folder/'zero/proof.json')==raw['process_local_zero_sha256'] and sha(folder/'protocol.json')==sha(PLAN)
    assert raw['prefix']['controls']==ENTRY and tuple(raw['branches'])==ROLES
    clock = raw['solver_roles']
    assert clock['shared']['transitions']==[list(row) for row in baseline.PREFIX_CLOCK.items()]
    assert clock['shared']['solver_launches']==baseline.PREFIX_LAUNCHES
    fork = read(folder/'fork.json',raw['fork_sha256'])
    assert fork['physical']['counters']==[ENTRY,ENTRY*5]
    assert sha(folder/'initial.npz')==raw['initial_sha256'] and sha(folder/'release-poses.npz')==raw['release_sha256']
    with np.load(folder/'initial.npz',allow_pickle=False) as stored:
        initial = dict(stored)
    common = dict(raw['prefix'],qpos_joint_addresses=raw['qpos_joint_addresses'],camera_command=raw['camera_command'])
    prefix = comparison.read_trace(folder/'shared',common['chunks'],1,ENTRY,comparison.EVIDENCE_FIELDS,sha)
    outcomes,populations,first = {},{},{}
    for role,branch in raw['branches'].items():
        recorded = clock[role]
        assert recorded['motor_ticks']==recorded['solver_launches']==5*(END-ENTRY)
        assert recorded['start_time_s']==clock['shared']['end_time_s']
        audit = read(folder/role/'closed-loop-clock.json',recorded['audit_sha256'])
        assert len(audit['controls'])==original.AUDIT_CONTROLS and audit['motor_delay_ticks']==1
        for row in audit['controls']:
            original.check_control(row,1)
        with patch.object(verifier,'standing_checks',baseline.command_first):
            outcomes[role],populations[role],first[role] = verifier.verify_branch(plan,folder/role,branch,prefix,common,initial,fork)
        for field in ('observed','actor_input','mode','raw','previous_target','actual_target'):
            np.testing.assert_array_equal(first[role][field],first[REFS[0]][field],err_msg=field)
        np.testing.assert_array_equal(first[role]['motor'][0],first[REFS[0]]['motor'][0])
    inputs = verify_input(plan,folder,raw,first)
    errors = {r:{s['world']:s['yaw_error'] for s in v['commands']['forward']['original_command_score']['episode_scores']}
              for r,v in outcomes.items()}
    pairs = {}
    for role in REFS:
        assert errors[role].keys()==errors[CANDIDATE].keys()
        delta = np.asarray([value-errors[CANDIDATE][world] for world,value in errors[role].items()])
        pairs[role] = dict(mean_paired_forward_yaw_reduction_rad_s=float(delta.mean()),
            median_paired_forward_yaw_reduction_rad_s=float(np.median(delta)),forward_worlds_improved=int((delta>0).sum()),
            paired_worlds=len(delta),terminal=verifier.compare(populations[CANDIDATE],populations[role],plan['seven_command']['groups']))
    target = outcomes[CANDIDATE]
    forward = target['commands']['forward']['complete']
    limit = plan['forward_input_route']['minimum_paired_yaw_improvement_rad_s']
    action_gate = forward>=122 and all(p['mean_paired_forward_yaw_reduction_rad_s']>=limit and
        forward>=outcomes[r]['commands']['forward']['complete'] for r,p in pairs.items())
    route_gate = bool(target['passed_development_gate'] and action_gate)
    report = REPORT/'analysis.json'
    assert not report.exists()
    write(report,dict(status='verified-forward-input-full-composition',protocol_sha256=sha(PLAN),
        collection_sha256=node['collection_sha256'],seed=plan['environment']['seed'],friction=.8,matched_fork=fork['physical'],
        results=outcomes,paired_yaw=pairs,input_readback=inputs,forward_admitted=action_gate,full_route_admitted=route_gate,
        transitions=raw['transitions'],solver_launches=raw['solver_launches'],
        peak_gpu_mib=max(x['used_mib'] for x in raw['gpu_samples']),learning_updates=0,reserved_seed_used=False,hardware_io=False))
    node.update(status='reviewed',result=rel(report),result_sha256=sha(report),forward_admitted=action_gate,full_route_admitted=route_gate)
    info = dict(current_protocol_execution=STAGE+'-reviewed',current_evidence=rel(report))
    project['staged_training_request'].update(info,next_gate='Check the full route and each command before an independent confirmation.')
    project.update(info)
    write(PROJECT,project)
    print('FORWARD_INPUT_ROUTE_VERIFIED',sha(report),action_gate,route_gate,
          {r:(v['complete'],v['commands']['forward']['complete']) for r,v in outcomes.items()},flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','sample','score'))
    action = parser.parse_args().action
    with ((Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode(),
          patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,collect=collect),
          patch.multiple(parent,config=window.base.configured,PLAN=PLAN,RecordedObserver=RetryObserver),
          patch.object(comparison.feedback,'components',driver.isolated_components)):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'freeze':freeze,'sample':driver.sample,'score':score}[action]()
