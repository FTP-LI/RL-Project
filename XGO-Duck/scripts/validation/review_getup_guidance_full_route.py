"""Trace losses for every assigned command to the earliest failed physical gate."""
import json
from collections import Counter
import numpy as np
from check_getup_35_transfer import ROOT,checked
from review_roll_landing_net_progress import read_window
from review_low_friction_scoring_context_admission import replay
from routed_seven_command_score import recovery_and_standing
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-guidance-full-route'


def main():
    project=json.loads((ROOT/'project.json').read_bytes())
    node=project['goal_execution']['getup_guidance_full_route']
    def record(key):
        return json.loads(checked(ROOT/node[key],node[key+'_sha256']).read_bytes())
    plan,raw,score=(record(k) for k in ('protocol','collection','result'))
    folder=ROOT/plan['record'];limits=np.asarray(plan['environment']['joint_limits'])
    tolerance=np.radians(plan['environment']['applied_joint_limit_tolerance_deg'])
    with np.load(checked(folder/'initial.npz',raw['initial_sha256'])) as z:initial=dict(requested_pose=z['requested_pose'])
    with np.load(checked(folder/'release-poses.npz',raw['release_sha256'])) as z:actual=z['poses']
    ids=np.arange(len(actual));rows=[];details=[];by_role={}
    for role,branch in raw['branches'].items():
        d=score['results'][role];bundle=dict(prefix=raw['prefix'],role=role,branch=branch)
        prefix=read_window(folder,bundle,ids,1,plan['composition']['roll_start_control'],
            ('qpos','height','mode','original_feet','active','quaternion','angular_velocity'))
        joints=prefix['qpos'][...,raw['qpos_joint_addresses']]
        ok=((joints>=limits[:,0]-tolerance)&(joints<=limits[:,1]+tolerance)).all(-1)
        got,stood,summary=recovery_and_standing(plan,folder,prefix,initial,dict(prefix,foot_contact=prefix['original_feet'],joint_envelope_ok=ok))
        chunks=[dict(part,file=f'{name}/{part["file"]}') for name,arm in [('shared',raw['prefix']),(role,branch)] for part in arm['chunks']]
        _,_,rolled,reason,peak,_=replay(plan,folder,dict(chunks=chunks))
        admitted=np.isin(ids,branch['command_entry_worlds'])
        assert summary==d['getup'] and int(rolled.sum())==d['roll_complete'] and not (admitted&~(got&stood&rolled)).any()
        reason=reason.astype(object);reason[rolled&~admitted]='post-roll-standing-entry'
        reason[got&~stood]='pre-roll-standing';reason[~got]='getup-timed-or-terminal-hold';reason[admitted]='entered-command'
        by_role[role]=set(ids[~admitted])
        for command,assigned in plan['seven_command']['groups'].items():
            world=np.asarray(assigned);n=int(admitted[world].sum());assert n==d['command_admission'][command]
            losses=Counter(reason[world[~admitted[world]]])
            rows.append(dict(role=role,command=command,assigned=len(world),admitted=n,required=plan['seven_command']['minimum_by_command'][command],
                complete=d['commands'][command]['complete'] if d['commands'] else '',upstream_losses=json.dumps(dict(losses),sort_keys=True)))
            for w in world[~admitted[world]]:
                details.append(dict(role=role,command=command,scene=w,requested=initial['requested_pose'][w],actual=actual[w],
                    first_failed_gate=reason[w],peak_supported_deg=peak[1,w]))
    save(OUT,'command-losses.csv',rows)
    if details:save(OUT,'upstream-scenes.csv',details)
    common=set.intersection(*by_role.values())
    (OUT/'common-misses.json').write_text(json.dumps(sorted(map(int,common))))
    print(rows,flush=True)


if __name__=='__main__':main()
