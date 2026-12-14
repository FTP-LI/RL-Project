"""Verify the live load meter against the controller input and reproduce the entry clock."""
import numpy as np
from review_standing_transfer_repeatability import ROOT,read,verified,window,motor,table
out=ROOT/'records/reports/rise-knee-clock'
src=ROOT/'records/evaluations'/out.name
spec=read(ROOT/'configs/experiments/rise_knee_clock.json')
meta=read(verified(src/'collection.json',read(ROOT/'project.json')['goal_execution']['rise_knee_clock']['collection_sha256']))
assert spec['knee_clock']['minimum_steps']==[1,4] and spec['knee_clock']['minimum_knee_rad']==.705 and spec['upright_transfer']['consecutive']==1
assert meta['actual_slide_friction']==1. and meta['learning_updates']==0
rows=[];checks=[]
roles=spec['standing_pair']['roles']
lim=spec['upright_transfer']
stand=np.array(spec['policy_home']['stand-and-base'],np.float32)
for role in roles:
    b=meta['branches'][role]
    f=src/role
    a=window(f,b,330,430)
    sent,obs=motor(f,b)
    log=read(verified(f/'pivot-journal/support.json',b['support.json']))
    measured=read(verified(f/'pivot-journal/wait-event.json',b['wait-event.json']))
    events=read(verified(f/'pivot-journal/dwell-events.json',b['dwell-events.json']))
    assert [v['k'] for v in log['loads']]==list(range(330,431))
    loads={v['k']:dict(zip(v['ids'],v['loads'],strict=True)) for v in log['loads']}
    for label,packets in log['traces'].items():
        w=int(label)
        if not packets:continue
        entry=next((v['control'] for v in events[label] if v['entry']),None)
        first=measured[label][0]['k'] if measured[label] else None
        delay=0
        if role==roles[-1] and first is not None:
            delay=next(dt for dt in range(1,5) if dt==4 or float(a['qpos'][first+dt-330,w,10])>=.705)
        earliest=None
        for rec in packets:
            k=rec['k'];i=k-330
            head,left,right=loads[k][w]
            assert np.isfinite([head,left,right]).all() and min(head,left,right)>=-1e-6
            np.testing.assert_array_equal([left,right],rec['feet'])
            pre=np.asarray(rec['previous']);cmd=np.asarray(rec['sent'])
            np.testing.assert_allclose(sent[k-100,w],cmd,atol=2e-5,rtol=0)
            np.testing.assert_allclose(sent[k-101,w],pre,atol=2e-5,rtol=0)
            assert np.max(abs(cmd-pre))<=.040002
            assert rec['active']==(entry is not None and k>=entry)
            q=a['qpos'][i,w];v=a['qvel'][i,w]
            o=obs[k-100,w];gn=np.linalg.norm(o[3:6])
            ready=bool(not rec['head'] and min(left,right)>=lim['min_foot_bw'] and q[2]>=lim['min_height_m']
                and gn>0 and -o[5]>=gn*np.cos(np.deg2rad(19.)) and np.linalg.norm(o[:3])<=lim['speed_rad_s'])
            if first is not None and k==first:assert ready
            if first is not None and ready and earliest is None and k>=first+delay:earliest=k
            req=(stand+np.array(rec['history'],np.float32))[1] if rec['active'] else ''
            if entry is not None and k>=entry+24:
                ref=pre[1]+np.clip(np.clip(req,*spec['environment']['joint_limits'][1])-pre[1],-.04,.04)
                assert abs(cmd[1]-ref)<=2e-5
            rows.append(dict(role=role,world=w,k=k,eligible=first,entry=entry,head_bw=head,left_bw=left,right_bw=right,
                head_contact=int(rec['head']),height_m=q[2],observed_tilt=float(np.rad2deg(np.arccos(np.clip(-o[5]/gn,-1.,1.)))),
                observed_speed=np.linalg.norm(o[:3]),ready=int(ready),active=int(rec['active']),hip_request=req,hip_target=cmd[1],
                hip_position=q[8],left_knee=float(q[10]),knee_speed=v[9],body_z=a['angular_velocity'][i,w,2],body_speed=np.linalg.norm(a['angular_velocity'][i,w])))
        assert earliest==entry,(role,w,earliest,entry)
        checks.append(dict(role=role,world=w,n=len(packets),first=first,earliest=earliest,entry=entry))
table(out/'loads.csv',rows);table(out/'entry_check.csv',checks)
print('verified',len(rows),'load packets,',len(checks),'paths')
