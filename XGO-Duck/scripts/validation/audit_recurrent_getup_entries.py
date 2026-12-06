"""Look up historical standing entries for persistently missed initial scenes, without simulating."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/roll-midpoint-neck-contact'
STAGES=('nominal_low_friction_getup_weight_comparison','nominal_low_friction_archived_actor_cross',
        'getup_official_retry','getup_momentum_balance','getup_release_velocity',
        'getup_pivot_stand_entry','getup_release_guidance_evaluation','getup_guidance_full_route',
        'roll_entry_knee_pulse','roll_midpoint_neck_contact')


def checked(path,expected):
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected,path
    return path


def main():
    goals=json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    with np.load(ROOT/'records/evaluations/roll-midpoint-neck-contact/initial.npz') as z:
        q0=z['qpos'];requested=z['requested_pose']
    rows=[];scores={};qualifying=[];group_rows=[]
    for stage in STAGES:
        node=goals[stage]
        src=checked(ROOT/node['collection'],node['collection_sha256']);raw=json.loads(src.read_bytes())
        folder=src.parent;cfg=json.loads((folder/'protocol.json').read_bytes())
        if (cfg['environment']['seed'],cfg['composition']['foot_friction'])!=(1257,.8):continue
        with np.load(folder/'initial.npz') as z:
            if not (np.array_equal(z['qpos'],q0) and np.array_equal(z['requested_pose'],requested)):continue
        with np.load(checked(folder/'release-poses.npz',raw['release_sha256'])) as z:actual=z['poses']
        for role,b in raw['branches'].items():
            hit=[(folder/role/r['file'],r) for r in b['chunks'] if r['first']<=600<=r['last']]
            if not hit:
                hit=[(folder/'shared'/r['file'],r) for r in raw['prefix']['chunks'] if r['first']<=600<=r['last']]
            if not hit:continue
            (f,r),=hit
            with np.load(checked(f,r['sha256'])) as z:stood=z['mode'][600-r['first']]==1
            scores[stage,role]=(stood,actual,src)
            if stage in ('getup_guidance_full_route','roll_entry_knee_pulse','roll_midpoint_neck_contact') and role in ('selected-first','selected-repeat'):
                qualifying.append(stood)
                admitted={int(x) for x in b['command_entry_worlds']}
                for group,assigned in cfg['seven_command']['groups'].items():
                    num=sum(w in admitted for w in assigned)
                    group_rows.append(dict(stage=stage,role=role,command=group,standing_at_600=int(stood[assigned].sum()),
                        admitted=num,missing_before_roll=int((~stood[assigned]).sum()),missing_after_roll=int(stood[assigned].sum())-num))
                # The pulse study restores the first branch again at control 600.
                # Attribute post-entrance losses to that exact shared set, while keeping
                # the branch's own warm-up trace for the historical comparison.
                if stage!='getup_guidance_full_route' and role=='selected-repeat':
                    first=scores[stage,'selected-first'][0]
                    for row in group_rows[-7:]:
                        ids=cfg['seven_command']['groups'][row['command']]
                        row.update(standing_at_600=int(first[ids].sum()),missing_before_roll=int((~first[ids]).sum()),
                                   missing_after_roll=int(first[ids].sum())-row['admitted'])
    with (OUT/'reference-command-losses.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=group_rows[0]);writer.writeheader();writer.writerows(group_rows)
    assert len(qualifying)==6
    common=np.flatnonzero(~np.logical_or.reduce(qualifying))
    for (stage,role),(stood,actual,src) in scores.items():
        for w in common:
            rows.append(dict(stage=stage,role=role,world=int(w),requested=requested[w],actual=actual[w],standing_mode_at_600=int(stood[w]),
                all_worlds_in_standing_mode=int(stood.sum()),collection=src.relative_to(ROOT).as_posix()))
    with (OUT/'recurrent-getup-history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('Six reference repeats; common misses:',common.tolist())
    for w in common:
        applicable=[(k,r) for (k,r),(s,_,_) in scores.items() if s[w]]
        print(int(w),len(applicable),'of',len(scores),applicable[:3])

if __name__=='__main__':main()
