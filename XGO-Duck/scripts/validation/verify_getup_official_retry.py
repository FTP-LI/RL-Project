"""Independently replay every switched action, verify motor mapping, and score the full trial."""
import argparse
import hashlib
import json
import numpy as np
import onnxruntime as ort
from check_getup_rebound import FIXED, ROOT, measure, read_trace
from verify_getup_rebound import save


def checked(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,path
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--right-side',action='store_true')
    side=parser.parse_args().right_side
    family='getup_side_retry' if side else 'getup_official_retry'
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][family]
    path=checked(ROOT/node['collection'],node['collection_sha256']);folder=path.parent
    out=(ROOT/node['result']).parent
    score=json.loads(checked(ROOT/node['result'],node['result_sha256']).read_bytes())
    raw=json.loads(path.read_bytes());plan=json.loads((folder/'protocol.json').read_bytes())
    cfg=json.loads((out/'decision.json').read_bytes())['setting']
    assert cfg==plan['left_hip']
    roles=list(score['roles']);assert roles==['original-first','original-repeat','official-retry']
    fork=json.loads(checked(folder/'fork.json',raw['fork_sha256']).read_bytes())
    angles={};ends={}
    for r in roles:
        br=raw['branches'][r];sub=folder/r
        restored=json.loads(checked(sub/'restored-fork.json',br['restore_sha256']).read_bytes())
        assert restored=={k:fork[k] for k in ('physical','controller_sha256')}
        angles[r],ends[r]=read_trace(sub,br)
        assert ends[r].sum()==score['roles'][r]['entered']
    role=roles[-1];sub=folder/role;br=raw['branches'][role]
    dose=json.loads(checked(folder/'hip-knee-targets.json',raw['dose_sha256']).read_bytes())
    assert dose['joints']==plan['walking']['joint_names']
    with np.load(checked(sub/'pre-roll-standing.npz',br['standing_sha256'])) as z:
        x=z['actor_input'];target=z['actual_target'];actions=z['raw'];mode=z['mode']
    with np.load(sub/'release-poses.npz') as z:poses=z['poses']
    home=np.array(plan['environment']['model_home'])
    opts=ort.SessionOptions();opts.intra_op_num_threads=1
    current=plan['models'][plan['common_getup_slot']]
    def actor(p,digest):
        session=ort.InferenceSession(str(checked(p,digest)),opts,providers=['CPUExecutionProvider'])
        meta=session.get_modelmeta().custom_metadata_map
        np.testing.assert_allclose(np.fromstring(meta['default_joint_pos'],sep=','),home)
        assert meta['joint_names'].split(',')==dose['joints'] and float(meta['action_scale'])==1.
        return lambda row:session.run(None,{session.get_inputs()[0].name:row[None]})[0].ravel()
    parent=actor(ROOT/current['model'],current['model_sha256'])
    if side:
        g=x[0,:,3:6].astype(float)
        g/=np.maximum(1e-12,np.linalg.norm(g,axis=1,keepdims=True))
        align=plan['dual_route']['alignment']
        right=(np.abs(g).argmax(1)==1)&(g[:,1]<=-align)
        supine=(-g[:,0]>=align)
        def model(slot):
            m=plan['models'][slot]
            return actor(ROOT/m['model'],m['model_sha256'])
        right_policy=model('getup-right-side');fallback=model('getup-fallback')
    def parent_for(w,row):
        if side:
            if right[w]:return right_policy(row)
            if not supine[w]:return fallback(row)
        return parent(row)
    official=actor(ROOT/cfg['policy'],cfg['sha256'])
    observed=np.zeros(mode.shape,dtype=bool);errors=[];response=[]
    example=[]
    for k,ids,delta in dose['rows']:
        i=k-100
        assert len(set(ids))==len(ids) and not observed[i,ids].any()
        observed[i,ids]=True
        for w,diff in zip(ids,delta):
            ref=official(x[i,w]);orig=parent_for(w,x[i,w])
            discrepancies=[max(abs(actions[i,w]-ref)),max(abs(diff-(ref-orig))),
                max(abs(target[i,w]-(ref+home))),max(abs(x[i+1,w,34:48]-ref)) if mode[i+1,w]==0 else 0.]
            assert max(discrepancies)<2e-5,(k,w,discrepancies)
            errors.append(discrepancies)
            if w==(428 if side else 404) and not example:
                example=[dict(control=k,scene=w,joint=name,parent_raw=orig[j],official_raw=ref[j],sent_raw=actions[i,w,j],
                    home_rad=home[j],sent_target_rad=target[i,w,j],history_next=x[i+1,w,34+j]) for j,name in enumerate(dose['joints'])]
    if example:save(out,'example.csv',example)
    expected=np.zeros_like(observed)
    if side:
        i=cfg['command']-100
        trigger=(poses=='right-side')&(angles[role][i-1]>=cfg['min_tilt_deg'])&(mode[i]==0)
        limit=i+cfg['duration_controls']
        expected[i:limit]=trigger[None,:]&(mode[i:limit]==0)
    else:
        for event in measure(angles[role],ends[role]):
            w=event['scene']
            if poses[w]!='supine':continue
            elapsed=20*np.arange(len(expected))-event['onset_ms']
            expected[:,w]=(elapsed>=600)&(elapsed<1600)&(mode[:,w]==0)
            if event['regain_ms'] is not None:expected[:,w]&=elapsed<event['regain_ms']
    np.testing.assert_array_equal(observed,expected)
    for w in np.flatnonzero(observed.any(0)):
        ix=np.flatnonzero(observed[:,w]);last=ix[-1]+1
        if mode[last,w]==0:np.testing.assert_allclose(actions[last,w],parent_for(w,x[last,w]),atol=2e-5)
        response.append(dict(scene=w,start_ms=ix[0]*20,switched_controls=len(ix),end_ms=(ix[-1]+1)*20,
            tilt_before=angles[role][ix[0]-1,w],tilt_end=angles[role][ix[-1],w],
            minimum_during=angles[role][ix,w].min()))
    save(out,'switches.csv',response)
    curves=[];results=[]
    gained=np.flatnonzero(ends[role]&~ends[roles[0]]&~ends[roles[1]])
    lost=np.flatnonzero(~ends[role]&ends[roles[0]]&ends[roles[1]])
    for w in sorted(set(FIXED)|set(np.flatnonzero(observed.any(0)))|set(gained)|set(lost)):
        for r in roles:
            t=angles[r][:450,w];u=np.flatnonzero(t<=15)
            results.append(dict(scene=w,role=r,entered=int(ends[r][w]),first_upright_ms=(u[0]+1)*20 if len(u) else '',min_deg=t.min()))
            for i,a in enumerate(t[:175]):
                curves.append(dict(scene=w,role=r,release_ms=(i+1)*20,tilt_deg=round(a,3),changed=int(r==role and observed[i,w])))
    save(out,'outcomes.csv',results);save(out,'curves.csv',curves)
    recovered=sorted(set(map(int,gained))&set(FIXED))
    held=True;counts=[]
    for basis in ('requested','actual'):
        for pose in ('prone','supine','left-side','right-side'):
            items=[score['roles'][r]['poses'][basis][pose] for r in roles]
            n=[v['timely_holds'] for v in items];d=[v['episodes'] for v in items]
            held &= all(n[2]*d[i]>=n[i]*d[2] for i in (0,1))
            counts.append(dict(basis=basis,pose=pose,**{r:f'{a}/{b}' for r,a,b in zip(roles,n,d)}))
    save(out,'postures.csv',counts)
    eligible=len(recovered)>=2 and held and score['roles'][role]['poses']['functional_coverage_gate']
    assert [recovered,held,eligible]==[score['recovered'],score['maintained'],score['eligible']]
    result=dict(entered=[int(ends[r].sum()) for r in roles],exposed=len(response),
        fixed_exposed=sorted(set(FIXED)&set(map(int,np.flatnonzero(observed.any(0))))),switched_controls=int(observed.sum()),
        max_errors_raw_difference_target_history=np.max(errors,axis=0).tolist(),gained=gained.tolist(),lost=lost.tolist(),
        recovered=recovered,maintained=held,eligible=eligible,learning_updates=raw['learning_updates'],
        official_sha256=cfg['sha256'],fork_sha256=raw['fork_sha256'],collection_sha256=node['collection_sha256'])
    (out/'verification.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':
    main()
