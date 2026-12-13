"""Read the original roll latch and the room for a supported completion motion."""

from collections import Counter

import numpy as np

from record_io import write
from review_nominal_skill_composition_handoff import ROOT, read, sha
from roll_metrics import rotation
from roll_stand_walk_sequence import ROLL, STATE_FIELDS, Sequence


KEY = 'nominal_low_friction_roll_supported_landing_extension_precheck'
REPORT = ROOT/'records/reports/nominal-skill-composition/low-friction-roll-supported-landing'


def read_branch(plan, folder, chunks, limits):
    compose = plan['composition']
    first, start, end = (compose[k] for k in ('getup_to_stand_control','roll_start_control','roll_deadline_control'))
    sequence = Sequence(plan['roll_route'])
    latch = sequence.roll_latch
    worlds = compose['worlds']
    admitted = np.zeros(worlds,dtype=bool)
    entered = admitted.copy()
    peak = np.zeros(worlds)
    stable_count = np.zeros(worlds,dtype=np.int16)
    earliest = {}
    range_start,range_end = (start+round(t/latch.dt) for t in limits['eligible_roll_seconds'])
    geometric_min = np.deg2rad(limits['near_upright_geometric_deg'])
    gap_max = np.deg2rad(limits['maximum_supported_shortfall_deg'])
    assert np.rad2deg(latch.low)==limits['required_original_rotation_deg']
    last = first-1
    for name, entry in chunks:
        begin, stop = max(first,entry['first']),min(end,entry['last'])
        if begin>stop:
            continue
        path = folder/name/entry['file']
        assert sha(path)==entry['sha256']
        with np.load(path,allow_pickle=False) as source:
            saved = {key:source[key] for key in (*STATE_FIELDS,'mode','roll_phase','qpos')}
        for control in range(begin,stop+1):
            assert control==last+1
            last = control
            k = control-entry['first']
            frame = {key:saved[key][k] for key in STATE_FIELDS}
            if control==start:
                admitted = saved['mode'][k]==1
            if control>=start:
                frame['active'] = frame['active'] & admitted
            previous_roll = sequence.phase==ROLL
            sequence.update(control-first,frame)
            np.testing.assert_array_equal(sequence.phase,saved['roll_phase'][k])
            rolling = sequence.phase==ROLL
            entered |= rolling
            peak[previous_roll] = np.maximum(peak[previous_roll],latch.supported[previous_roll])
            if not range_start<=control<=range_end:
                continue
            stable_both = (sequence.stable(frame) & frame['ground_contact'] & ~frame['head_contact'] &
                           rolling & latch.seen_head & latch.intact & ~latch.finished)
            stable_count = np.where(stable_both,stable_count+1,0)
            gap = latch.low-latch.supported
            trial_angle = gap+np.deg2rad(.5)
            r = rotation(frame['quaternion'])
            tipped_vertical = r[:,2,0]*np.sin(trial_angle)+r[:,2,2]*np.cos(trial_angle)
            available = (tipped_vertical>=latch.alignment) & (latch.angle+trial_angle<=latch.high)
            trigger = ((stable_count>=limits['minimum_consecutive_two_foot_controls']) & available &
                       (gap>0.) & (gap<=gap_max) & (latch.angle>=geometric_min))
            for world in np.flatnonzero(trigger):
                if int(world) in earliest:
                    continue
                earliest[int(world)] = dict(control=control,time_after_roll_seconds=round((control-start)*latch.dt,4),
                    supported_deg=float(np.rad2deg(latch.supported[world])), geometric_deg=float(np.rad2deg(latch.angle[world])),
                    supported_shortfall_deg=float(np.rad2deg(gap[world])),
                    body_tilt_deg=float(np.rad2deg(np.arccos(np.clip(r[world,2,2],-1,1)))),
                    projected_tilt_after_extension_deg=float(np.rad2deg(np.arccos(np.clip(tipped_vertical[world],-1,1)))),
                    consecutive_bilateral_controls=int(stable_count[world]),qpos=saved['qpos'][k,world].tolist())
    assert last==end
    passed = sequence.stand_at>=0
    deficit = entered & ~passed & latch.seen_head & ~latch.finished
    return entered,passed,deficit,peak,earliest


def main():
    project_file = ROOT/'project.json'
    project = read(project_file)
    goals,task = project['goal_execution'],project['staged_training_request']
    stage = KEY.replace('_','-')
    node = goals[KEY]
    assert node['status']=='registered' and task['current_stage']==stage and goals['status']=='active'
    assert not goals['pause_requested_by_user'] and not any(task[k] for k in ('simulation_running','learning_running','pause_requested','deployment_authorized_now'))
    preceding = read(ROOT/node['previous'],node['previous_sha256'])
    assert preceding['new_physical_substeps']==0 and preceding['learning_updates']==0
    records = {}
    for source in node['sources'].values():
        plan,book,score = (read(ROOT/source[k],source[k+'_sha256']) for k in ('protocol','collection','result'))
        assert score['protocol_sha256']==source['protocol_sha256'] and score['collection_sha256']==source['collection_sha256']
        assert plan['environment']['seed']==node['development_seed']==1257 and plan['composition']['foot_friction']==.8
        assert book['actor_weights_unchanged'] and not (book['hardware_io'] or book['learning_updates'] or book['reserved_seed_used'])
        folder = ROOT/plan['record']
        release_file = folder/'release-poses.npz'
        assert sha(release_file)==book['release_sha256']
        with np.load(release_file,allow_pickle=False) as stored:
            released = stored['poses']
        by_world = {int(world):command for command,ids in plan['seven_command']['groups'].items() for world in ids}
        assert len(by_world)==len(released)==plan['composition']['worlds']
        for role,branch in book['branches'].items():
            chunks = [(name,item) for name,segment in (('shared',book['prefix']),(role,branch)) for item in segment['chunks']]
            seen,passed,deficit,peak,eligible = read_branch(plan,folder,chunks,node)
            reference = score['results'][role] if 'results' in score else score['route']
            assert int(passed.sum())==reference['roll_complete']
            if 'roll_reasons' in reference:
                assert int(deficit.sum())==reference['roll_reasons'].get('insufficient-ground-supported-rotation',0)
            rows = [dict(world=world,assigned_command=by_world[world],release_pose=str(released[world]),
                          original_roll_passed=bool(passed[world]),original_support_deficit=bool(deficit[world]),
                          original_peak_supported_deg=float(np.rad2deg(peak[world])),**fields)
                    for world,fields in eligible.items()]
            key = role if role not in records else book['run_id']+'/'+role
            records[key] = dict(run=book['run_id'],role=role,entered_roll=int(seen.sum()),scored_landed=int(passed.sum()),
                support_deficit=int(deficit.sum()),eligible=len(rows),eligible_previously_passed=sum(r['original_roll_passed'] for r in rows),
                eligible_support_deficit=sum(r['original_support_deficit'] for r in rows),
                potential_by_command=dict(Counter(r['assigned_command'] for r in rows if r['original_support_deficit'])),candidates=rows)
            print('LANDING_EXTENSION_ARCHIVE',key,records[key]['eligible'],records[key]['potential_by_command'],flush=True)
    assert len(records)==7
    output = REPORT/'eligibility.json'
    assert not output.exists()
    REPORT.mkdir(exist_ok=True)
    write(output,dict(status='verified-archived-landing-extension-eligibility',records=records,
        required_original_rotation_deg=node['required_original_rotation_deg'],
        eligible_roll_seconds=node['eligible_roll_seconds'],near_upright_geometric_deg=node['near_upright_geometric_deg'],
        maximum_supported_shortfall_deg=node['maximum_supported_shortfall_deg'],
        consecutive_bilateral_controls=node['minimum_consecutive_two_foot_controls'],
        geometry_probe_margin_deg=.5,current_source_sha256=node['previous_sha256'],development_seed=1257,
        independent_seed_reserved=2247,physical_steps=0,learning_updates=0,hardware_io=False))
    node.update(status='archived-eligibility-verified',result=output.relative_to(ROOT).as_posix(),result_sha256=sha(output))
    task.update(current_evidence=node['result'],current_protocol_execution=stage+'-verified',
                next_gate='Use the saved physical readiness checks to choose whether a bounded bilateral completion motion qualifies for same-state testing.')
    project.update(current_evidence=task['current_evidence'],current_protocol_execution=task['current_protocol_execution'])
    write(project_file,project)


if __name__=='__main__':
    main()
