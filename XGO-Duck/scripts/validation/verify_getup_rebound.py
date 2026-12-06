"""Recalculate exposure, actuator targets and whole-episode outcomes after delayed recovery."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from check_getup_rebound import FIXED, ROOT, measure, read_trace


def save(output, name, rows):
    with (output/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    project=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_rebound']
    output=(ROOT/project['result']).parent
    def checked(path, digest):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        return json.loads(path.read_bytes())
    score=checked(ROOT/project['result'],project['result_sha256'])
    archive=ROOT/project['collection']
    raw=checked(archive,project['collection_sha256'])
    folder=archive.parent
    fork=checked(folder/'fork.json',raw['fork_sha256'])
    cfg=json.loads((folder/'protocol.json').read_bytes())
    decision=json.loads((output/'decision.json').read_bytes())['setting']
    assert cfg['left_hip']==decision
    j=cfg['walking']['joint_names'].index('neck_pitch')
    addr=raw['qpos_joint_addresses'][j]
    roles=('original-first','original-repeat','late-neck')
    angles={};ends={}
    for role in roles:
        br=raw['branches'][role]
        restored=checked(folder/role/'restored-fork.json',br['restore_sha256'])
        assert restored=={k:fork[k] for k in ('physical','controller_sha256')}
        angles[role],ends[role]=read_trace(folder/role,br)
        assert ends[role].sum()==score['roles'][role]['entered']
    matches=[]
    for label in roles[:2]:
        branch=raw['branches'][label]
        sub=folder/label
        with np.load(sub/'release-poses.npz') as z: actual=z['poses']
        with np.load(sub/branch['chunks'][0]['file']) as z:
            grounded=z['head_contact'] & z['foot_contact'].all(axis=2)
            flexed=z['joint_positions'][:,:,j]<-2.2
        t=angles[label][:100]
        speed=np.full_like(t,np.nan);speed[2:]=(t[:-2]-t[2:])/.04
        base=grounded & flexed & (actual=='supine') & (t>=31) & (t<=35)
        for maximum in (10,30,100):
            match=(base & (np.abs(speed)<=maximum)).any(axis=0)
            matches.append(dict(role=label,maximum_speed_deg_s=maximum,entered=int((match & ends[label]).sum()),
                                did_not_enter=int((match & ~ends[label]).sum())))
    save(output,'posture-matches.csv',matches)
    role=roles[-1];sub=folder/role;br=raw['branches'][role]
    dose=checked(folder/'hip-knee-targets.json',raw['dose_sha256'])
    assert dose['joints']==['neck_pitch']
    with np.load(sub/'release-poses.npz') as z:poses=z['poses']
    source=sub/'pre-roll-standing.npz'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==br['standing_sha256']
    with np.load(source) as z:targets=z['actual_target'][:,:,j]
    neck=[];head=[]
    for part in br['chunks']:
        with np.load(sub/part['file']) as z:
            neck.append(z['qpos'][:,:,addr]);head.append(z['head_contact'])
    neck=np.concatenate(neck);head=np.concatenate(head)
    # k is the number of completed controls. State k precedes target k, saved after the next solve.
    events={r['scene']:r for r in measure(angles[role],ends[role])}
    exposures={}
    for k,ids,delta in dose['rows']:
        assert len(set(ids))==len(ids) and np.all(np.array(delta)>0)
        for w in ids:
            r=events[w];elapsed=(k-100)*20-r['onset_ms']
            assert poses[w]=='supine' and 600<=elapsed<1600
            assert r['regain_ms'] is None or elapsed<r['regain_ms']
            expected=np.clip(neck[k-101,w]+decision['max_lead_rad'],cfg['environment']['joint_limits'][j][0],0.)
            np.testing.assert_allclose(targets[k-100,w],expected,atol=2e-5)
            exposures.setdefault(w,[]).append(k)
    response=[]
    for w,ks in sorted(exposures.items()):
        response.append(dict(scene=w,first_control=ks[0],last_control=ks[-1],changed_controls=len(ks),
            initial_neck_rad=neck[ks[0]-101,w],final_neck_rad=neck[ks[-1]-100,w],
            head_contact_frames=int(head[np.array(ks)-100,w].sum())))
    save(output,'response.csv',response)
    gained=np.flatnonzero(ends[role]&~ends[roles[0]]&~ends[roles[1]])
    lost=np.flatnonzero(~ends[role]&ends[roles[0]]&ends[roles[1]])
    recovered=sorted(set(map(int,gained))&set(FIXED))
    maintained=all(score['roles'][role]['poses'][basis][pose]['rate']>=score['roles'][r]['poses'][basis][pose]['rate']
        for basis in ('requested','actual') for pose in ('prone','supine','left-side','right-side') for r in roles[:2])
    assert [recovered,maintained]==[score['recovered'],score['maintained']]
    rows=[];curves=[]
    for w in sorted(set(FIXED)|set(exposures)|set(gained)|set(lost)):
        for r in roles:
            t=angles[r][:450,w];values=np.flatnonzero(t<=15)
            rows.append(dict(scene=w,role=r,actual_pose=poses[w],changed_controls=len(exposures.get(w,[])) if r==role else 0,
                             first_15_ms=(values[0]+1)*20 if len(values) else '',best_deg=t.min(),entered=int(ends[r][w])))
            for k,a in enumerate(t[:175]):
                curves.append(dict(scene=w,role=r,release_ms=(k+1)*20,tilt_deg=round(a,3),
                    changed=int(r==role and (k+100) in exposures.get(w,[]))))
    save(output,'outcomes.csv',rows);save(output,'curves.csv',curves)
    result=dict(collection_sha256=project['collection_sha256'],fork_sha256=raw['fork_sha256'],exposed=len(exposures),
                exposed_fixed=sorted(set(FIXED)&set(exposures)),gained=gained.tolist(),lost=lost.tolist(),
                recovered=recovered,maintained=maintained,eligible=score['eligible'],entered=[int(ends[r].sum()) for r in roles],
                learning_updates=raw['learning_updates'])
    (output/'verification.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    main()
