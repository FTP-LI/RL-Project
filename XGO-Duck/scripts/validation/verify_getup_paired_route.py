"""Recompute the four-arm recovery gate and replay the latched ONNX routes from observed inputs."""
import argparse
import json
import numpy as np
import onnxruntime as ort
from check_getup_35_transfer import ROOT,checked
from check_getup_rebound import FIXED,read_trace
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-paired-route'
ROLES=('original-first','original-repeat','velocity-only','release-command')


def stable_frames(folder,parts,config,addresses,standing=False):
    env=config['environment'];c=env['criteria'];end=config['sequence']['boundary_controls'][1]
    start=1
    if standing:
        end=config['sequence']['boundary_controls'][-1]
        start=end-config['sequence']['controller']['standing_dwell_controls']+1
    limits=np.asarray(env['joint_limits'])
    tol=np.radians(env['applied_joint_limit_tolerance_deg'])
    rows=[]
    for part in parts:
        if part['last']<start:continue
        if part['first']>end:break
        count=min(part['last'],end)-part['first']+1
        with np.load(checked(folder/part['file'],part['sha256'])) as z:
            q=z['quaternion'][:count].astype(float)
            joints=z['qpos'][:count,:,addresses]
            stable=((1-2*(q[...,1]**2+q[...,2]**2))>=np.cos(np.deg2rad(c['tilt_max_deg'])))
            stable &= abs(z['height'][:count]-c['nominal_height_m'])<=c['height_tolerance_m']
            stable &= np.linalg.norm(z['angular_velocity'][:count],axis=-1)<=c['angular_speed_max_rad_s']
            stable &= z['original_feet'][:count].all(-1)&z['active'][:count]
            stable &= ((joints>=limits[:,0]-tol)&(joints<=limits[:,1]+tol)).all(-1)
            if standing:stable &= z['mode'][:count]==1
        rows.append(stable[max(start-part['first'],0):])
    return np.concatenate(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pivot',action='store_true')
    parser.add_argument('--stand-entry',action='store_true')
    args=parser.parse_args();handoff=args.stand_entry;pivot=handoff or args.pivot
    key='getup_planted_pivot' if pivot else 'getup_paired_route'
    out=ROOT/'records/reports'/key.replace('_','-')
    roles=('original-first','original-repeat','paired-route','release-command') if pivot else ROLES
    if handoff:
        key='getup_pivot_stand_entry';out=ROOT/'records/reports/getup-pivot-stand-entry'
        roles=(*roles[:2],'pivot-getup',roles[-1])
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    p=checked(ROOT/node['collection'],node['collection_sha256']);raw=json.loads(p.read_bytes());folder=p.parent
    cfg=json.loads((folder/'protocol.json').read_bytes());rule=json.loads((out/'decision.json').read_bytes())['setting']
    assert cfg['left_hip']==rule and list(raw['branches'])==list(roles)
    score=json.loads(checked(ROOT/node['result'],node['result_sha256']).read_bytes())
    fork=json.loads(checked(folder/'fork.json',raw['fork_sha256']).read_bytes())
    opt=ort.SessionOptions();opt.intra_op_num_threads=1
    paths=dict(cfg['models'],alternative=rule['right_policy'])
    def session(slot):
        info=paths[slot]
        return ort.InferenceSession(str(checked(ROOT/info['model'],info['model_sha256'])),opt,providers=['CPUExecutionProvider'])
    slots=[cfg['common_getup_slot'],'getup-right-side','getup-fallback','alternative']
    actors={k:session(k) for k in slots}
    with np.load(checked(folder/'initial.npz',raw['initial_sha256'])) as z:requested=z['requested_pose']
    prefix=stable_frames(folder/'shared',raw['prefix']['chunks'],cfg,raw['qpos_joint_addresses'])
    cross=[];counts={};outcomes={};fixed=[];checks=[];curves=[];latched={};active={}
    for role in roles:
        br=raw['branches'][role];sub=folder/role
        assert json.loads(checked(sub/'restored-fork.json',br['restore_sha256']).read_bytes())=={k:fork[k] for k in ('physical','controller_sha256')}
        tilt,rolled=read_trace(sub,br)
        with np.load(sub/'release-poses.npz') as z:actual=z['poses']
        stable=np.concatenate([prefix,stable_frames(sub,br['chunks'],cfg,raw['qpos_joint_addresses'])])
        c=cfg['environment']['criteria'];dt=c['step_dt'];duration=round(c['hold_seconds']/dt)
        release=round(c['freeze_seconds']/dt);deadline=round(c['deadline_seconds']/dt)
        cumulative=np.concatenate([np.zeros((1,stable.shape[1]),np.int16),np.cumsum(stable,axis=0,dtype=np.int16)])
        windows=(cumulative[duration:]-cumulative[:-duration])==duration
        assert len(windows)==deadline+1
        held=windows[release:].any(0)&windows[-1]&np.isin(actual,list(cfg['environment']['split']['groups']))
        stood=stable_frames(sub,br['chunks'],cfg,raw['qpos_joint_addresses'],standing=True).all(0)
        ends=rolled & held & stood
        outcomes[role]=ends
        assert ends.sum()==score['roles'][role]['entered'],(role,int(ends.sum()))
        counts[role]={}
        for basis,poses in [('requested',requested),('actual',actual)]:
            for pose in ('supine','prone','left-side','right-side'):
                mask=poses==pose;d=score['roles'][role]['poses'][basis][pose]
                counts[role][basis,pose]=(d['timely_holds'],d['episodes'])
                assert (int((mask&held).sum()),int(mask.sum()))==counts[role][basis,pose],(role,basis,pose,int((mask&held).sum()),int(mask.sum()),counts[role][basis,pose])
        for req in np.unique(requested):
            for obs in np.unique(actual[requested==req]):
                mask=(requested==req)&(actual==obs)
                cross.append(dict(role=role,requested=req,actual=obs,total=int(mask.sum()),timely=int((held&mask).sum()),
                    failed_ids=' '.join(map(str,np.flatnonzero(mask&~held)))))
        journal={}
        if role in roles[2:]:
            fn,key=('middle-dose.json','middle_dose_sha256') if role==roles[2] else ('hip-knee-targets.json','dose_sha256')
            entry=json.loads(checked(folder/fn,raw[key]).read_bytes())['rows']
            assert len(entry)==1 and entry[0][0]==103
            journal=dict(zip(entry[0][1],entry[0][2]))
        active[role]=set(journal)
        with np.load(checked(sub/'pre-roll-standing.npz',br['standing_sha256'])) as z:
            x=z['actor_input'];sent=z['raw'];mode=z['mode'];target=z['actual_target']
        g=x[0,:,3:6].astype(float);g/=np.linalg.norm(g,axis=1,keepdims=True)
        threshold=cfg['dual_route']['alignment']
        right=(np.argmax(np.abs(g),axis=1)==1)&(g[:,1]<=-threshold)
        latched[role]=right.copy()
        alternate=(role==roles[-1]) or (pivot and role==roles[2])
        assigned=np.where(right,'alternative' if alternate else 'getup-right-side',
                          np.where(-g[:,0]>=threshold,slots[0],'getup-fallback'))
        wanted=np.array(rule['target_raw']);center=np.array(rule['velocity_center']);expected_ids=set()
        pivot_values={}
        if pivot and (role==roles[-1] or handoff and role==roles[2]):
            from verify_getup_pivot_motion import replay
            pivot_values=replay(folder,raw,cfg,mode,target,sent,x,tilt,ends,assigned,actors,out,role,session('stand-and-base') if handoff and role==roles[-1] else None)
        for i in (0,3,4,74,125,200):
            maxerr=0.;peak_delta=0.
            for w in np.flatnonzero(mode[i]==0):
                model=actors[assigned[w]];a=model.run(None,{model.get_inputs()[0].name:x[i,w][None]})[0][0]
                if role in roles[2:] and i==3 and actual[w]=='supine':
                    if np.linalg.norm(a-wanted)>rule['threshold'] and np.linalg.norm(x[i,w,20:34]-center)>rule['velocity_threshold']:
                        expected_ids.add(w);np.testing.assert_allclose(journal[w],wanted-a,atol=1e-5)
                        a=wanted;np.testing.assert_allclose(x[i+1,w,34:48],a,atol=1e-7)
                if (i,w) in pivot_values:a=pivot_values[i,w]
                maxerr=max(maxerr,float(np.max(abs(a-sent[i,w]))))
                desired=a+cfg['environment']['model_home']
                if i==200:
                    # The existing late get-up controller projects the target and limits its change to 2 rad/s.
                    lo,hi=np.asarray(cfg['environment']['joint_limits']).T
                    cap=.02*cfg['composition']['standing_bridge_rate_rad_s']
                    before=target[i-1,w];desired=before+np.clip(np.clip(desired,lo,hi)-before,-cap,cap)
                peak_delta=max(peak_delta,float(np.max(abs(desired-target[i,w]))))
            assert maxerr<2e-5 and peak_delta<2e-5,(role,i,maxerr,peak_delta)
            checks.append(dict(role=role,release_ms=i*20,checked=int(np.sum(mode[i]==0)),max_raw_error=maxerr,max_target_error=peak_delta))
        assert expected_ids==active[role]
        for w in FIXED:
            fixed.append(dict(role=role,scene=w,actual_pose=actual[w],right_model=int(right[w]),supine_change=int(w in journal),
                min_tilt_deg=tilt[:450,w].min(),entered=int(ends[w])))
            for i in range(175):
                curves.append(dict(role=role,scene=w,release_ms=20*(i+1),tilt_deg=round(tilt[i,w],3)))
    post=[];kept=True
    for (basis,pose),(a,n) in counts[roles[-1]].items():
        v=[counts[r][basis,pose] for r in roles]
        kept &= all(a*total>=n*b for b,total in v[:2])
        post.append(dict(basis=basis,pose=pose,**{r:f'{b}/{d}' for r,(b,d) in zip(roles,v)}))
    recovered=sorted(set(FIXED)&set(np.flatnonzero(outcomes[roles[-1]]&~outcomes[roles[0]]&~outcomes[roles[1]])))
    eligible=len(recovered)>=2 and kept and score['roles'][roles[-1]]['poses']['functional_coverage_gate']
    assert [recovered,kept,eligible]==[score['recovered'],score['maintained'],score['eligible']]
    if handoff:
        ceiling=[]
        for role in roles:
            groups=cfg['seven_command']['groups']
            ids=np.concatenate(list(groups.values()))
            np.testing.assert_array_equal(np.sort(ids),np.arange(len(outcomes[role])))
            for name,ids in groups.items():
                valid=outcomes[role][ids]
                threshold=cfg['seven_command']['minimum_by_command'][name]
                ceiling.append(dict(role=role,command=name,assigned=len(ids),entered_roll=int(valid.sum()),
                    minimum_complete=threshold,remaining_loss_budget=int(valid.sum())-threshold,
                    missing_worlds=' '.join(map(str,np.asarray(ids)[~valid]))))
        save(out,'command-entry-ceiling.csv',ceiling)
    a,b=roles[2:];both=latched[a]&latched[b]
    rows=[]
    for label,mask in [('right-in-both',both),('other-in-both',~latched[a]&~latched[b]),('route-disagreed',latched[a]^latched[b])]:
        rows.append(dict(group=label,worlds=int(mask.sum()),middle=int((outcomes[a]&mask).sum()),combined=int((outcomes[b]&mask).sum()),
            gained=' '.join(map(str,np.flatnonzero(mask&outcomes[b]&~outcomes[a]))),lost=' '.join(map(str,np.flatnonzero(mask&~outcomes[b]&outcomes[a])))))
    for name,value in [('requested-actual',cross),('postures',post),('fixed-eight',fixed),('curves',curves),('onnx-replay',checks),('paired-attribution',rows)]:save(out,name+'.csv',value)
    mid_recovered=sorted(set(FIXED)&set(np.flatnonzero(outcomes[a]&~outcomes[roles[0]]&~outcomes[roles[1]])))
    mid_kept=all(n*counts[r][key][1]>=d*counts[r][key][0] for key,(n,d) in counts[a].items() for r in roles[:2])
    result=dict(middle_recovered=list(map(int,mid_recovered)),middle_maintained=mid_kept,entered=[int(outcomes[r].sum()) for r in roles],recovered=list(map(int,recovered)),maintained=kept,eligible=eligible,
        supine_dose=[len(active[r]) for r in roles],right_route=[int(latched[r].sum()) for r in roles],learning_updates=raw['learning_updates'],
        collection=node['collection_sha256'],fork=raw['fork_sha256'])
    (out/'verification.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main()
