"""Reconstruct the trigger from measured states and independently score the fixed cohort."""
import json
import numpy as np
from check_getup_35_transfer import ROOT, OUT, checked, save
from check_getup_rebound import FIXED, read_trace


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_35_transfer']
    path=checked(ROOT/node['collection'],node['collection_sha256'])
    raw=json.loads(path.read_bytes());folder=path.parent
    score=json.loads(checked(ROOT/node['result'],node['result_sha256']).read_bytes())
    cfg=json.loads((folder/'protocol.json').read_bytes())
    decision=json.loads((OUT/'decision.json').read_bytes())['setting'];assert cfg['left_hip']==decision
    fork=json.loads(checked(folder/'fork.json',raw['fork_sha256']).read_bytes())
    roles=list(score['roles']);assert roles==['original-first','original-repeat','hip-yaw']
    j=cfg['walking']['joint_names'].index('right_hip_yaw');neck=cfg['walking']['joint_names'].index('neck_pitch')
    doses=json.loads(checked(folder/'hip-knee-targets.json',raw['dose_sha256']).read_bytes())
    assert doses['joints']==['right_hip_yaw']
    changed={}
    for k,ids,delta in doses['rows']:
        assert len(ids)==len(set(ids));np.testing.assert_allclose(delta,decision['offset_rad'],atol=1e-6)
        for w in ids:changed.setdefault(w,[]).append(k)
    results=[];curves=[];ends={}
    for role in roles:
        br=raw['branches'][role];sub=folder/role
        restore=json.loads(checked(sub/'restored-fork.json',br['restore_sha256']).read_bytes())
        assert restore=={k:fork[k] for k in ('physical','controller_sha256')}
        t,ends[role]=read_trace(sub,br)
        assert ends[role].sum()==score['roles'][role]['entered']
        with np.load(sub/br['chunks'][0]['file']) as z:
            actual=z['joint_positions'];feet=z['foot_contact'];head=z['head_contact']
        with np.load(sub/'release-poses.npz') as z:poses=z['poses']
        if role==roles[-1]:
            for w,ks in changed.items():
                k=np.flatnonzero(t[:,w]<=35)[0]
                assert poses[w]=='supine' and actual[k,w,neck]<decision['neck_at_entry_max_rad']
                assert all(k+101<=v<k+101+decision['duration_controls'] for v in ks)
        for w in FIXED:
            k=np.flatnonzero(t[:,w]<=35)[0];count=len(changed.get(w,[])) if role==roles[-1] else 0
            results.append(dict(scene=w,role=role,pose=poses[w],changed_controls=count,
                entry_ms=20*(k+1),entry_hip_yaw=actual[k,w,j],hip_yaw_motion_80ms=actual[k+4,w,j]-actual[k,w,j],
                head_contact_80ms=int(head[k+4,w]),best_tilt_9s=t[:450,w].min(),entered=int(ends[role][w])))
            for i in range(-5,21):
                curves.append(dict(scene=w,role=role,aligned_ms=20*i,tilt=t[k+i,w],right_hip_yaw=actual[k+i,w,j],
                    head=int(head[k+i,w]),left=int(feet[k+i,w,0]),right=int(feet[k+i,w,1])))
    gained=np.flatnonzero(ends[roles[2]] & ~ends[roles[0]] & ~ends[roles[1]])
    lost=np.flatnonzero(~ends[roles[2]] & ends[roles[0]] & ends[roles[1]])
    recovered=sorted(set(FIXED)&set(map(int,gained)))
    maintained=True;postures=[]
    for basis in ('requested','actual'):
        for pose in ('prone','supine','left-side','right-side'):
            items=[score['roles'][r]['poses'][basis][pose] for r in roles]
            held=[i['timely_holds'] for i in items];den=[i['episodes'] for i in items]
            maintained &= all(held[2]*den[i]>=held[i]*den[2] for i in (0,1))
            postures.append(dict(basis=basis,pose=pose,**{r:f'{n}/{d}' for r,n,d in zip(roles,held,den)}))
    assert recovered==score['recovered'] and maintained==score['maintained']
    eligible=len(recovered)>=2 and maintained and score['roles'][roles[2]]['poses']['functional_coverage_gate']
    assert eligible==score['eligible']
    save('fixed-eight.csv',results);save('aligned.csv',curves);save('postures.csv',postures)
    receipt=dict(collection_sha256=node['collection_sha256'],fork_sha256=raw['fork_sha256'],entered=[int(ends[r].sum()) for r in roles],
        exposed=len(changed),exposed_fixed=sorted(set(FIXED)&set(changed)),gained=gained.tolist(),lost=lost.tolist(),
        recovered=recovered,maintained=maintained,eligible=eligible,learning_updates=raw['learning_updates'])
    (OUT/'verification.json').write_text(json.dumps(receipt,indent=2))
    print(receipt)


if __name__=='__main__':
    main()
