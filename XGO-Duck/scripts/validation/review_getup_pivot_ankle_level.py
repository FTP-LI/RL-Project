"""Compare timely and terminal holds, roll entrance, paired coverage and actual intervention."""
import csv
import numpy as np
from test_getup_pivot_ankle_level import ROLES,KEY,REPORT,route
from verify_getup_anchor_same_release import independent_holds
from review_roll_landing_net_progress import read_window
from check_getup_rebound import FIXED


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY];src=route.ROOT/node['collection']
    raw=route.read(src,node['collection_sha256']);folder=src.parent;cfg=route.read(folder/'protocol.json',raw['protocol_sha256'])
    def read_np(name,key,digest):
        assert route.sha(folder/name)==digest
        with np.load(folder/name) as z:return z[key]
    requested=read_np('initial.npz','requested_pose',raw['initial_sha256'])
    actual=read_np('release-poses.npz','poses',raw['release_sha256'])
    doses=route.read(folder/'ankle-receipts.json',raw['ankle_receipts_sha256'])
    exposed={r['world'] for r in doses if abs(r['applied_rad'])>1e-5}
    assert doses and all(206<=r['control'] and abs(r['applied_rad'])<=.08001 for r in doses)
    data={};rows=[];scores={};criteria=cfg['environment']['criteria']
    for role in ROLES:
        br=raw['branches'][role];run=dict(prefix=raw['prefix'],role=role,branch=br)
        tr=read_window(folder,run,list(range(896)),1,550,('active','quaternion','height','original_feet','angular_velocity','joint_envelope_ok'))
        tr['foot_contact']=tr.pop('original_feet')
        timely,terminal=independent_holds(tr,criteria)
        last=read_window(folder,run,list(range(896)),600,600,('mode','roll_phase'))
        entry=(last['mode'][0]==1)&(last['roll_phase'][0]==1);ok=timely&terminal&entry
        data[role]=set(np.flatnonzero(ok).tolist())
        rates={}
        for label,poses in [('requested',requested),('actual',actual)]:
            rates[label]={}
            for pose in np.unique(poses):
                selected=poses==pose
                rates[label][str(pose)]=dict(total=int(selected.sum()),timely=int(timely[selected].sum()),
                    terminal=int(terminal[selected].sum()),complete=int(ok[selected].sum()))
        scores[role]=dict(complete=int(ok.sum()),entered=int(entry.sum()),fixed=sorted(data[role]&set(FIXED)),rates=rates)
        for w in range(896):rows.append(dict(role=role,world=w,requested=requested[w],actual=actual[w],
            timely=int(timely[w]),terminal=int(terminal[w]),roll_entry=int(entry[w]),complete=int(ok[w]),
            ankle_applied=int(role==ROLES[-1] and w in exposed)))
    a,b,c=[data[r] for r in ROLES];gains=(c-(a|b))&set(FIXED);losses=(a&b)-c
    rates=scores[ROLES[-1]]['rates']
    gate=all(v['timely']>=.95*v['total'] for table in rates.values() for v in table.values())
    maintained=all(v['timely']>=scores[r]['rates'][basis][pose]['timely']
        for basis,table in rates.items() for pose,v in table.items() for r in ROLES[:2])
    with (REPORT/'world-results.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    decision=dict(roles=scores,fixed_joint_gains=sorted(gains),attributable_fixed_gains=sorted(gains&exposed),
        common_losses=sorted(losses),exposed=sorted(exposed),both_pose_coverage=gate,maintained_both_repeats=maintained,continue_training=len(gains&exposed)>=2 and gate and maintained,
        maximum_applied_rad=max(abs(r['applied_rad']) for r in doses),reserved_seed_used=raw['reserved_seed_used'],learning_updates=raw['learning_updates'])
    route.write(REPORT/'decision.json',decision)
    print([(r,scores[r]['complete'],scores[r]['fixed']) for r in ROLES],sorted(exposed),sorted(gains),gate,flush=True)


if __name__=='__main__':main()
