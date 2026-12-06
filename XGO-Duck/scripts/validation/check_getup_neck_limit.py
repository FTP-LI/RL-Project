"""Recheck the phase gate, recorded neck floor, paired recovery and per-posture scores."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from analyze_getup_release_turn import ROOT,read,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    out=p.parse_args().out
    node=read(ROOT/'project.json')['goal_execution']['getup_neck_limit']
    path=ROOT/node['collection'];folder=path.parent
    assert sha(path)==node['collection_sha256'] and sha(ROOT/node['result'])==node['result_sha256']
    raw=read(path);score=read(ROOT/node['result'])
    roles=list(score['roles']);assert roles==['original-first','original-repeat','neck-limit']
    cfg=read(folder/'protocol.json');setting=cfg['left_hip']
    assert setting==read(out/'decision.json')['setting']
    fork=read(folder/'fork.json');assert sha(folder/'fork.json')==raw['fork_sha256']
    logfile=folder/'hip-knee-targets.json';assert sha(logfile)==raw['dose_sha256']
    dose=read(logfile);assert dose['joints']==['neck_pitch']
    j=cfg['walking']['joint_names'].index('neck_pitch');adr=raw['qpos_joint_addresses'][j]
    floor=setting['target_floor_rad'];masks=np.zeros((101,896),bool)
    fixed=[]
    qdata={}
    for name in roles:
        br=raw['branches'][name];sub=folder/name
        assert sha(sub/'restored-fork.json')==br['restore_sha256']
        assert read(sub/'restored-fork.json')=={k:fork[k] for k in ('physical','controller_sha256')}
        part=br['chunks'][0];source=sub/part['file']
        assert sha(source)==part['sha256']
        with np.load(source) as z:
            q=z['quaternion'].astype(float);tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[...,1]**2+q[...,2]**2),-1,1)))
            neck=z['qpos'][:,:,adr]
        qdata[name]=(tilt,neck)
    cand=folder/roles[-1];br=raw['branches'][roles[-1]]
    target_file=cand/'pre-roll-standing.npz';assert sha(target_file)==br['standing_sha256']
    with np.load(target_file) as z: target=z['actual_target'][:,:,j]
    poses=np.load(cand/'release-poses.npz')['poses']
    tilt,neck=qdata[roles[-1]]
    for k,ids,delta in dose['rows']:
        assert len(ids)==len(set(ids)) and not masks[k-100,ids].any()
        assert np.all(np.array(delta)>0)
        np.testing.assert_allclose(target[k-100,ids],floor,atol=1e-6)
        masks[k-100,ids]=True
    for w in np.flatnonzero(masks.any(0)):
        start=int(np.flatnonzero(tilt[:,w]<=85)[0])
        stop=int(np.flatnonzero(tilt[:,w]<=60)[0]) if (tilt[:,w]<=60).any() else 100
        hits=np.flatnonzero(masks[:,w])+100
        assert poses[w]=='supine' and neck[start,w]<setting['neck_at_entry_max_rad']
        assert hits.min()>=101+start and hits.max()<101+stop
    for w in node['worlds']:
        hits=np.flatnonzero(masks[:,w])+100
        for role in roles:
            t,v=qdata[role];k=np.flatnonzero(t[:,w]<=70)[0]
            fixed.append(dict(scene=w,role=role,candidate_changed_controls=' '.join(map(str,hits)),
                         neck_at_70_rad=v[k,w],speed_at_70_deg_s=(t[k-2,w]-t[k,w])/.04,
                         min_tilt_first_2s_deg=t[:,w].min(),entered=int(w in score['roles'][role]['focus'])))
    with (out/'fixed-eight.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(fixed[0]));w.writeheader();w.writerows(fixed)
    a,b,c=[score['roles'][v] for v in roles]
    recovered=sorted(set(c['focus'])-(set(a['focus'])|set(b['focus'])))
    counts={};kept=True
    for basis in ('requested','actual'):
        counts[basis]={}
        for pose in ['prone','supine','left-side','right-side']:
            group=[[v['poses'][basis][pose][key] for key in ('timely_holds','episodes')] for v in (a,b,c)]
            counts[basis][pose]=group
            kept &= all(group[-1][0]*d>=n*group[-1][1] for n,d in group[:2])
    eligible=len(recovered)>=2 and kept and c['poses']['functional_coverage_gate']
    assert [recovered,kept,eligible]==[score['recovered'],score['maintained'],score['eligible']]
    endpoint=[]
    for role in roles:
        part=raw['branches'][role]['chunks'][-1]
        source=folder/role/part['file']
        assert sha(source)==part['sha256']
        with np.load(source) as z:
            entered=z['roll_phase'][-1]==1
        assert entered.sum()==score['roles'][role]['entered']
        endpoint.append(entered)
    gained=np.flatnonzero(~endpoint[0] & ~endpoint[1] & endpoint[2])
    lost=np.flatnonzero(endpoint[0] & endpoint[1] & ~endpoint[2])
    exposed=[]
    with np.load(cand/raw['branches'][roles[-1]]['chunks'][0]['file']) as z:
        controls=z['control'];feet=z['foot_contact'];head=z['head_contact']
    for w in np.flatnonzero(masks.any(0)):
        first=int(np.flatnonzero(masks[:,w])[0]+100)
        i=int(np.flatnonzero(controls==first)[0]) # completed steps before applying action k
        assert i>=2
        exposed.append(dict(scene=w,first_control=first,tilt_deg=tilt[i,w],neck_rad=neck[i,w],
            closing_deg_s=(tilt[i-2,w]-tilt[i,w])/.04,head_contact=int(head[i,w]),
            left_contact=int(feet[i,w,0]),right_contact=int(feet[i,w,1]),
            original_first=int(endpoint[0][w]),original_repeat=int(endpoint[1][w]),candidate=int(endpoint[2][w])))
    with (out/'before-action.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(exposed[0]));w.writeheader();w.writerows(exposed)
    affected=[]
    for w in sorted([*gained,*lost]):
        for i,role in enumerate(roles):
            t=qdata[role][0][:,w]
            upright=np.flatnonzero(t<=15)
            affected.append(dict(scene=w,role=role,actual_pose=poses[w],candidate_dose_steps=int(masks[:,w].sum()),
                min_tilt_first_2s_deg=t.min(),first_15deg_ms=int(20*(upright[0]+1)) if len(upright) else '',
                roll_entered=int(endpoint[i][w])))
    with (out/'paired-outcomes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(affected[0]));w.writeheader();w.writerows(affected)
    result=dict(roles=roles,entered=[v['entered'] for v in (a,b,c)],recovered=recovered,postures=counts,
        paired_gained=gained.tolist(),paired_lost=lost.tolist(),maintained=kept,eligible=eligible,exposed=int(masks.any(0).sum()),fixed_exposed=[w for w in node['worlds'] if masks[:,w].any()],
        collection_sha256=sha(path),fork_sha256=raw['fork_sha256'],transitions=raw['transitions'],learning_updates=raw['learning_updates'])
    (out/'verification.json').write_text(json.dumps(result,indent=2));print(result)

if __name__=='__main__':
    main()
