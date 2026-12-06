"""Locate the first divergence in unchanged worlds and count parent-parent outcome flips."""
import json
import numpy as np
from verify_getup_rebound import save
from check_getup_35_transfer import ROOT,checked

OUT=ROOT/'records/reports/getup-release-velocity'
WORLDS=(562,836)


def main():
    ledger=json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    flips=[];first=[]
    for key in ['getup_tilt_knee','getup_rebound','getup_official_retry','getup_swing_step','getup_momentum_balance','getup_release_velocity']:
        node=ledger[key];p=checked(ROOT/node['collection'],node['collection_sha256']);raw=json.loads(p.read_bytes())
        states={};ends={};poses={}
        for role,branch in raw['branches'].items():
            folder=p.parent/role;part=branch['chunks'][-1]
            with np.load(checked(folder/part['file'],part['sha256'])) as z:ends[role]=z['roll_phase'][-1]==1
            with np.load(folder/'release-poses.npz') as z:poses[role]=z['poses']
            if key!='getup_release_velocity':continue
            with np.load(checked(folder/'pre-roll-standing.npz',branch['standing_sha256'])) as z:
                state={name:z[name][:,WORLDS] for name in ('actor_input','raw','actual_target')}
            part=branch['chunks'][0]
            with np.load(checked(folder/part['file'],part['sha256'])) as z:
                for name in ('qpos','qvel'):
                    state[name]=z[name][:,WORLDS]
            states[role]=state
        a,b='original-first','original-repeat'
        right=(poses[a]=='right-side')&(poses[b]=='right-side')
        diff=ends[a]!=ends[b]
        flips.append(dict(experiment=key,total_flips=int(diff.sum()),right_flips=int((diff&right).sum()),
            right_matched=int(right.sum()),**{f'w{w}':f'{int(ends[a][w])}/{int(ends[b][w])}' for w in WORLDS}))
        if states:
            for j,w in enumerate(WORLDS):
                for alt in (b,'release-command'):
                    for name in states[a]:
                        error=np.max(np.abs(states[a][name][:,j]-states[alt][name][:,j]),axis=1)
                        for threshold in (1e-5,1e-3,.01):
                            hit=np.flatnonzero(error>threshold)
                            first.append(dict(scene=w,pose=poses[alt][w],reference=a,compared=alt,field=name,
                                absolute_threshold=threshold,first_release_ms=int(20*(hit[0]+(name in ('qpos','qvel')))) if len(hit) else '',
                                prefix_max_through_60ms=float(np.max(error[:3 if name in ('qpos','qvel') else 4]))))
    save(OUT,'parent-replay-flips.csv',flips);save(OUT,'untouched-first-gap.csv',first)
    print(flips[-1],first[:3])


if __name__=='__main__':main()
