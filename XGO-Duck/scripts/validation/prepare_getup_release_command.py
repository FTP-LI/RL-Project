"""Select one real successful command near the median and check exposure on separate archived runs."""
import json
import numpy as np
from check_getup_35_transfer import ROOT,checked
from check_getup_rebound import FIXED
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-momentum-balance'


def main():
    ledger=json.loads((ROOT/'project.json').read_bytes())['goal_execution'];rows=[]
    for family in ('getup_rebound','getup_swing_step','getup_official_retry','getup_tilt_knee'):
        node=ledger[family];path=checked(ROOT/node['collection'],node['collection_sha256'])
        raw=json.loads(path.read_bytes());folder=path.parent
        for r in ('original-first','original-repeat'):
            b=raw['branches'][r];sub=folder/r;part=b['chunks'][-1]
            with np.load(checked(sub/part['file'],part['sha256'])) as z:entered=z['roll_phase'][-1]==1
            with np.load(sub/'release-poses.npz') as z:sup=z['poses']=='supine'
            with np.load(checked(sub/'pre-roll-standing.npz',b['standing_sha256'])) as z:u=z['raw'][3].copy()
            if family=='getup_rebound' and r=='original-first':
                successes=np.flatnonzero(sup&entered);median=np.median(u[successes],axis=0)
                donor=int(successes[np.argmin(np.linalg.norm(u[successes]-median,axis=1))])
                target=u[donor].copy()
                radius=float(np.quantile(np.linalg.norm(u[successes]-target,axis=1),.9))
                setting=dict(command=103,commands=[103],actual_pose='supine',target_raw=target.tolist(),threshold=radius)
                decision=dict(setting=setting,source=family,role=r,scene=donor,successful_actual_supine=len(successes),
                    collection_sha256=node['collection_sha256'],commands_sha256=b['standing_sha256'],
                    rule='At release +60ms only, replace the full action if its Euclidean distance to this observed successful action exceeds the frozen successful-case 90th percentile. Carry the actual action into policy history.')
                (OUT/'decision.json').write_bytes(json.dumps(decision,indent=2).encode())
            select=sup&(np.linalg.norm(u-target,axis=1)>radius)
            rows.append(dict(family=family,role=r,eligible=int(select.sum()),fixed=' '.join(str(w) for w in FIXED if select[w]),
                selected_parent_success=int((select&entered).sum()),selected_parent_failure=int((select&~entered).sum())))
    save(OUT,'archived-exposure.csv',rows)
    print('donor',donor,'threshold',radius,rows[-1])


if __name__=='__main__':main()
