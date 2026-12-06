"""Rebuild every applied pivot command and check the measured robot throughout and after the movement."""
import json
import numpy as np
from check_getup_35_transfer import checked
from verify_getup_rebound import save


def longest(mask):
    a=np.diff(np.r_[False,mask,False].astype(int))
    return int(max(np.flatnonzero(a==-1)-np.flatnonzero(a==1),default=0))


def replay(folder,raw,cfg,mode,target,sent,x,tilt,ends,assigned,actors,out,role="release-command",stand_actor=None):
    middle=role=='pivot-getup'
    data=folder/'middle-pivot' if middle else folder
    prefix='middle-' if middle else ''
    dose=json.loads(checked(data/'pivot-control.json',raw['middle_pivot_sha256' if middle else 'pivot_dose_sha256']).read_bytes())
    entries={}
    if stand_actor is not None:
        gates=cfg['left_hip']['stand_entry']
        for r in json.loads(checked(folder/'stand-entry.json',raw['stand_entry_sha256']).read_bytes()):
            assert r['accepted']==(min(r['feet_bw'])>gates['each_foot_min_bw'] and r['tilt_deg']<=gates['tilt_deg'] and r['observed_angular_speed']<=gates['angular_speed_rad_s'])
            if r['accepted']:entries[r['scene']]=r['control']

    plan=cfg['left_hip']['pivot'];start=plan['control'];i0=start-100
    home=np.array(cfg['environment']['model_home']);lo,hi=np.array(cfg['environment']['joint_limits']).T
    journal={(r['control']-100,w):np.array(a) for r in dose['rows'] for w,a in zip(r['scenes'],r['raw'],strict=True)}
    assert len(journal)==sum(len(r['scenes']) for r in dose['rows'])
    selection=dose['selection'];values={};stats=[];series=[];rows=[]
    ids=[r['scene'] for r in selection]
    qpos=[];head=[];feet=[]
    for ch in raw['branches'][role]['chunks']:
        with np.load(checked(folder/role/ch['file'],ch['sha256'])) as z:
            qpos.extend(z['qpos'][:,ids]);head.extend(z['head_contact'][:,ids]);feet.extend(z['original_feet'][:,ids])
    qpos,head,feet=map(np.array,(qpos,head,feet))
    for j,sel in enumerate(selection):
        w=sel['scene'];assert min(sel['head_left_right_bw'])>plan['minimum_each_load_bw']
        assert sel['initial_tilt_deg']>=plan['tilt_deg']
        duration=sel['duration_controls'];n=0;peak=0.
        if sel['eligible']:
            with np.load(data/f'pivot-path-{w}.npz') as z:path=z['physical_qpos'][:,raw['qpos_joint_addresses']]
            np.testing.assert_allclose(path[0],qpos[i0-1,j,raw['qpos_joint_addresses']],atol=2e-5)
            preload=target[i0-1,w]-path[0]
            length=duration+plan['hold_controls']+plan['return_controls']
            if w in entries:
                assert entries[w]==start+duration+plan['hold_controls']
                length=gates['end_control']-start
                stand_home=np.array(cfg['policy_home']['stand-and-base'])
                history=np.zeros(14,dtype=np.float32)
            for t in range(length):
                i=i0+t
                if mode[i,w]!=0:continue
                if t>=15 and tilt[i-1,w]>sel['initial_tilt_deg']+plan['max_tilt_increase_deg']:break
                if t<=duration:
                    point=(len(path)-1)*t/duration;k=min(int(point),len(path)-2)
                    want=(1-point+k)*path[k]+(point-k)*path[k+1]+preload*max(0.,1-t/20)
                elif t<duration+plan['hold_controls']:want=path[-1]
                else:
                    model=actors[assigned[w]]
                    parent=model.run(None,{model.get_inputs()[0].name:x[i,w][None]})[0][0]+home
                    if w in entries:
                        obs=x[i,w].copy();obs[6:20]+=home-stand_home;obs[34:48]=history;obs[48:]=0
                        history=stand_actor.run(None,{stand_actor.get_inputs()[0].name:obs[None]})[0][0]
                        parent=stand_home+history
                    alpha=min(1.,(t-duration-plan['hold_controls']+1)/plan['return_controls'])
                    want=(1-alpha)*path[-1]+alpha*parent
                prev=target[i-1,w]
                expect=prev+np.clip(np.clip(want,lo,hi)-prev,-.04,.04)-home
                np.testing.assert_allclose(expect,journal[i,w],atol=1e-5)
                np.testing.assert_allclose(sent[i,w],expect,atol=1e-5)
                if mode[i+1,w]==0:np.testing.assert_allclose(x[i+1,w,34:48],expect,atol=1e-5)
                np.testing.assert_allclose(target[i,w],expect+home,atol=1e-5)
                values[i,w]=expect;n+=1;peak=max(peak,float(np.max(abs(target[i,w]-prev))))
                delta=np.abs(qpos[i,j,raw['qpos_joint_addresses']]-target[i,w])
                series.append(dict(scene=w,release_ms=20*(i+1),tilt_deg=tilt[i,w],head_contact=int(head[i,j]),
                    both_feet=int(feet[i,j].all()),max_joint_tracking_error_rad=delta.max()))
        span=slice(i0,450)
        stats.append(dict(scene=w,eligible=int(sel['eligible']),issued_controls=n,peak_target_step_rad=peak,
            head_left_right_bw=' '.join(f'{v:.4f}' for v in sel['head_left_right_bw']),
            first_tilt_deg=tilt[i0-1,w],minimum_late_deg=tilt[span,w].min(),
            longest_head_free_ms=20*longest(~head[span,j]),longest_two_feet_head_free_ms=20*longest(~head[span,j]&feet[span,j].all(-1)),
            entered=int(ends[w])))
    assert set(values)==set(journal)
    if stats:save(out,prefix+'pivot-outcomes.csv',stats)
    if series:save(out,prefix+'pivot-motion.csv',series)
    receipt=dict(screened=len(ids),eligible=sum(s['eligible'] for s in stats),issued=len(values),
        completed=[s['scene'] for s in stats if s['eligible'] and s['entered']])
    (out/(prefix+'pivot-verification.json')).write_text(json.dumps(receipt,indent=2));print(receipt,flush=True)
    return values
