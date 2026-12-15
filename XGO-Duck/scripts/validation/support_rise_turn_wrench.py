"""Verify the live load meter against the controller input and reproduce the entry clock."""
import numpy as np
from review_standing_transfer_repeatability import ROOT,read,verified,window,motor,table
out=ROOT/'records/reports/rise-turn-wrench'
src=ROOT/'records/evaluations'/out.name
spec=read(ROOT/'configs/experiments/rise_turn_wrench.json')
meta=read(verified(src/'collection.json',read(ROOT/'project.json')['goal_execution']['rise_turn_wrench']['collection_sha256']))
assert spec['phase_rule']['degrees']==36 and spec['phase_rule']['threshold_bw']==.4 and spec['upright_transfer']['consecutive']==1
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
    ages={v['k']:dict(zip(v['ids'],v['ages'],strict=True)) for v in log['loads']}
    measured=read(verified(f/'pivot-journal/wait-event.json',b['wait-event.json']))
    events=read(verified(f/'pivot-journal/dwell-events.json',b['dwell-events.json']))
    assert [v['k'] for v in log['loads']]==list(range(330,431))
    loads={v['k']:dict(zip(v['ids'],v['loads'],strict=True)) for v in log['loads']}
    for label,packets in log['traces'].items():
        w=int(label)
        if not packets:continue
        entry=next((v['control'] for v in events[label] if v['entry']),None)
        first=measured[label][0]['k'] if measured[label] else None
        eligible=False
        if first is not None and role in ('phase-a','phase-b'):
            gyro_gravity=obs[first-102:first-99,w,3:6].astype(float)
            outside=np.all(-gyro_gravity[:,2]<np.linalg.norm(gyro_gravity,axis=1)*np.cos(np.deg2rad(15.)))
            eligible=outside and min(min(loads[k][w][1:]) for k in range(first-4,first+1))<.40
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
            phase=float(np.rad2deg(np.abs(pre[[3,12]]).mean()))
            if first is not None and ready and earliest is None and k>=first:
                if not eligible or phase>=36 or k>=first+10:earliest=k
            req=(stand+np.array(rec['history'],np.float32))[1] if rec['active'] else ''
            if entry is not None and k>=entry+24:
                ref=pre[1]+np.clip(np.clip(req,*spec['environment']['joint_limits'][1])-pre[1],-.04,.04)
                assert abs(cmd[1]-ref)<=2e-5
            rows.append(dict(role=role,world=w,k=k,eligible=first,entry=entry,phase=phase,left_target=pre[3],right_target=pre[12],head_bw=head,left_bw=left,right_bw=right,
                gyro_lag=ages[k][w][0],gravity_lag=ages[k][w][1],head_contact=int(rec['head']),height_m=q[2],observed_tilt=float(np.rad2deg(np.arccos(np.clip(-o[5]/gn,-1.,1.)))),
                observed_speed=np.linalg.norm(o[:3]),ready=int(ready),active=int(rec['active']),hip_request=req,hip_target=cmd[1],
                hip_position=q[8],knee_speed=v[9],body_x=a['angular_velocity'][i,w,0],body_y=a['angular_velocity'][i,w,1],
                body_z=a['angular_velocity'][i,w,2],body_speed=np.linalg.norm(a['angular_velocity'][i,w])))
        assert earliest==entry,(role,w,earliest,entry)
        checks.append(dict(role=role,world=w,n=len(packets),first=first,earliest=earliest,entry=entry))
table(out/'loads.csv',rows);table(out/'entry_check.csv',checks)
print('verified',len(rows),'load packets,',len(checks),'paths')
