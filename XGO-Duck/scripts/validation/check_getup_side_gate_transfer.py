"""Apply the frozen right-side eligibility rule to three previously collected development seeds."""
import json
import hashlib
import numpy as np
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-side-retry'


def main():
    cfg=json.loads((OUT/'decision.json').read_bytes())['setting'];assert cfg['command']==175
    current=json.loads((ROOT/'configs/experiments/getup_side_retry.json').read_bytes())
    rows=[]
    for seed in (1260,1262,1263):
        path,=(ROOT/'records/evaluations').glob(f'duck-roll-entry-*-friction080-s{seed}-*/collection.json')
        raw=json.loads(path.read_bytes());folder=path.parent
        plan=json.loads(checked(folder/'protocol.json',raw['protocol_sha256']).read_bytes())
        assert plan['models']['getup-right-side']['model_sha256']==current['models']['getup-right-side']['model_sha256']
        with np.load(checked(folder/'release-poses.npz',raw['release_sha256'])) as z:side=z['poses']=='right-side'
        def frame(step,key):
            part=next(c for c in raw['chunks'] if c['first']<=step<=c['last'])
            with np.load(checked(folder/part['file'],part['sha256'])) as z:
                i=step-part['first'];assert z['control'][i]==step
                return z[key][i]
        q=frame(175,'quaternion')
        tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)))
        triggered=side&(tilt>=cfg['min_tilt_deg'])&(frame(176,'mode')==0)
        entered=frame(601,'roll_phase')==1
        rows.append(dict(seed=seed,actual_right=int(side.sum()),eligible=int(triggered.sum()),
            eligible_entered=int((triggered&entered).sum()),eligible_failed=int((triggered&~entered).sum()),
            missed_failure=int((side&~triggered&~entered).sum()),source=folder.name,
            collection_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    save(OUT,'other-development-seeds.csv',rows);print(rows)


if __name__=='__main__':main()
