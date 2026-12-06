"""Count late-tilt exposure in unchanged right-side replays before testing the official actor."""
import json
import numpy as np
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-side-retry'


def main():
    OUT.mkdir(exist_ok=True)
    ledger=json.loads((ROOT/'project.json').read_bytes())['goal_execution'];rows=[]
    for key in ('getup_swing_step','getup_momentum_balance','getup_release_velocity'):
        n=ledger[key];p=checked(ROOT/n['collection'],n['collection_sha256']);raw=json.loads(p.read_bytes())
        for role in ('original-first','original-repeat'):
            br=raw['branches'][role];sub=p.parent/role
            with np.load(sub/'release-poses.npz') as z:side=z['poses']=='right-side'
            start,end=br['chunks'][0],br['chunks'][-1]
            with np.load(checked(sub/start['file'],start['sha256'])) as z:
                assert z['control'][74]==175
                q=z['quaternion'][74];tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)))
            with np.load(checked(sub/end['file'],end['sha256'])) as z:ok=z['roll_phase'][-1]==1
            mask=side&(tilt>=25)
            rows.append(dict(experiment=key,role=role,side=int(side.sum()),eligible=int(mask.sum()),
                eventual_pass=int((mask&ok).sum()),eventual_failure=int((mask&~ok).sum()),all_fail=int((side&~ok).sum()),
                eligible_ids=' '.join(map(str,np.flatnonzero(mask)))))
    save(OUT,'archived-exposure.csv',rows)
    old=json.loads((ROOT/'records/reports/getup-official-retry/decision.json').read_bytes())['setting']
    setting=dict(command=175,commands=list(range(175,225)),actual_pose='right-side',min_tilt_deg=25,
        duration_controls=50,policy=old['policy'],sha256=old['sha256'])
    (OUT/'decision.json').write_bytes(json.dumps(dict(setting=setting,rule='At release +1.5s, latch actual right-side worlds still running get-up with tilt >=25 degrees. For up to one second use the official get-up actor and feed its sent action back to history. The supine branch is unchanged in all arms.'),indent=2).encode())
    print(rows)


if __name__=='__main__':main()
