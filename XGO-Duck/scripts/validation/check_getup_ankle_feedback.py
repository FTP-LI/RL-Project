"""Recompute actual ankle doses against the same world's immediately preceding target."""
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows

def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_planted_ankle_feedback']
    f=checked(ROOT/node['collection'],node['collection_sha256'])
    col=json.loads(f.read_bytes())
    cfg=json.loads(checked(ROOT/node['protocol'],col['protocol_sha256']).read_bytes())
    out=ROOT/'records/reports/getup-planted-ankle-feedback'
    result=json.loads((out/'decision.json').read_bytes())
    roles=result['role_order'][1:];role=roles[-1]
    dose=json.loads(checked(f.parent/'ankle-feedback.json',col['ankle_feedback_sha256']).read_bytes())
    changes={(row['world'],row['control']):row for row in dose}
    rec=json.loads(checked(f.parent/'supported-receipts.json',col['support_receipts_sha256']).read_bytes())
    sets=[set(r['world'] for r in rec if r['role']==k) for k in roles]
    assert sets[0]==sets[1]==sets[2]
    with np.load(checked(f.parent/role/'pre-roll-standing.npz',col['branches'][role]['standing_sha256'])) as z:
        targets=z['actual_target']
    accepted=result['role_order'][0]
    with np.load(checked(f.parent/accepted/'pre-roll-standing.npz',col['branches'][accepted]['standing_sha256'])) as z:fork_previous=z['actual_target'][74]
    limits=np.array(cfg['environment']['joint_limits'])
    indices=[cfg['walking']['joint_names'].index(side+'_ankle') for side in ('left','right')]
    rows=[]
    for w in sorted(sets[0]):
        paths=[]
        for k in roles:
            with np.load(f.parent/k/'pivot-journal'/f'supported-rise-{w}.npz') as z:paths.append(z['planned_qpos'])
        for p in paths[1:]:np.testing.assert_array_equal(p,paths[0])
        path=paths[0][:,col['qpos_joint_addresses']].astype(targets.dtype)
        preload=fork_previous[w]-path[0];deltas=[]
        for r in (r for r in rec if r['role']==role and r['world']==w):
            k=r['control'];elapsed=k-175;prev=fork_previous[w] if k==175 else targets[k-101,w];sent=targets[k-100,w]
            raw=path[min(elapsed,len(path)-1)]+preload*max(0,1-elapsed/20)
            def deliver(want):return prev+np.clip(np.clip(want,limits[:,0],limits[:,1])-prev,-.04,.04)
            original=deliver(raw)
            change=changes.get((w,k))
            if change:raw[indices]+=change['offset_rad']
            np.testing.assert_allclose(deliver(raw),sent,atol=3e-5,rtol=0,err_msg=f'world {w} control {k}')
            peak=float(np.max(np.abs(sent-original)))
            if peak>3e-5:deltas.append((k,peak))
        rows.append(dict(world=w,first_actual_change=deltas[0][0] if deltas else '',controls_changed=len(deltas),peak_rad=max((x[1] for x in deltas),default=0)))
    write_rows(out/'delivered-ankle-feedback.csv',rows)
    exposed={r['world'] for r in rows if r['controls_changed']}
    gains=sorted(exposed&set(result['new_over_accepted_and_both']))
    detail=dict(exposed=sorted(exposed),verified_fixed_gains=gains,eligible=len(gains)>=2 and result['both_pose_coverage'] and result['maintained_both_repeats'])
    (out/'ankle-verdict.json').write_text(json.dumps(detail,indent=2))
    print(detail)
if __name__=='__main__':main()
