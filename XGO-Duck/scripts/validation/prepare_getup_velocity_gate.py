"""Freeze a median joint-speed deviation gate using the archival success cohort."""
import json
import numpy as np
from prepare_getup_release_command import ROOT, checked, FIXED, save

OUT=ROOT/'records/reports/getup-release-velocity'


def main():
    OUT.mkdir(exist_ok=True)
    prior=ROOT/'records/reports/getup-momentum-balance'
    old=json.loads((prior/'decision.json').read_bytes())
    ledger=json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    src=ledger[old['source']]
    path=checked(ROOT/src['collection'],old['collection_sha256'])
    branch=json.loads(path.read_bytes())['branches'][old['role']]
    sub=path.parent/old['role']
    with np.load(checked(sub/'pre-roll-standing.npz',old['commands_sha256'])) as z:
        velocity=z['actor_input'][3,:,20:34]
    with np.load(sub/'release-poses.npz') as z: supine=z['poses']=='supine'
    last=branch['chunks'][-1]
    with np.load(checked(sub/last['file'],last['sha256'])) as z: stable=supine&(z['roll_phase'][-1]==1)
    assert stable.sum()==old['successful_actual_supine']
    center=np.median(velocity[stable],axis=0)
    distance=np.linalg.norm(velocity[stable]-center,axis=1)
    threshold=float(np.median(distance))
    setting=dict(old['setting'],velocity_center=center.tolist(),velocity_threshold=threshold)
    decision=dict(setting=setting,source=old['source'],source_collection=old['collection_sha256'],
        success_count=int(stable.sum()),rule='Retain the command gate and donor. Additionally require the Euclidean deviation of the 14 observed joint velocities from the successful cohort median vector to exceed the median deviation. Freeze before the next simulation.')
    (OUT/'decision.json').write_bytes(json.dumps(decision,indent=2).encode())
    parent=ledger['getup_momentum_balance'];p=checked(ROOT/parent['collection'],parent['collection_sha256'])
    raw=json.loads(p.read_bytes());selected=set(json.loads(checked(p.parent/'hip-knee-targets.json',raw['dose_sha256']).read_bytes())['rows'][0][1])
    r='release-command';br=raw['branches'][r]
    with np.load(checked(p.parent/r/'pre-roll-standing.npz',br['standing_sha256'])) as z: observed=z['actor_input'][3,:,20:34]
    d=np.linalg.norm(observed-center,axis=1)
    v=json.loads((prior/'verification.json').read_bytes())
    rows=[dict(scene=w,velocity_distance=d[w],threshold=threshold,new_gate=int(d[w]>threshold),
        fixed=int(w in FIXED),prior_common_gain=int(w in v['gained']),prior_common_loss=int(w in v['lost'])) for w in sorted(selected)]
    save(OUT,'previous-exposure.csv',rows)
    print('threshold',threshold,'retained',sum(a['new_gate'] for a in rows),'gains/losses',[(a['scene'],a['new_gate']) for a in rows if a['prior_common_gain'] or a['prior_common_loss']])


if __name__=='__main__':main()
