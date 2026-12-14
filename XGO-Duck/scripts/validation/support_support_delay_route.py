"""Reproduce each online handoff clock from pre-action support readings and verify the delivered targets."""
import numpy as np
from review_standing_transfer_repeatability import ROOT,read,verified,window,motor,table
out=ROOT/'records/reports/support-delay-route'
src=ROOT/'records/evaluations'/out.name
spec=read(ROOT/'configs/experiments/support_delay_route.json')
meta=read(verified(src/'collection.json',read(ROOT/'project.json')['goal_execution']['support_delay_route']['collection_sha256']))
assert spec['support_delay']['minimum_steps']==[1,4] and spec['support_delay']['threshold_bw']==.4 and spec['upright_transfer']['consecutive']==1
assert meta['actual_slide_friction']==1. and meta['learning_updates']==0
rows=[];checks=[]
roles=list(meta['branches'])
lim=spec['upright_transfer']
stand=np.array(spec['policy_home']['stand-and-base'],np.float32)
for role in roles:
    b=meta['branches'][role]
    f=src/role
    a=window(f,b,330,430)
    sent,obs=motor(f,b)
    log=read(verified(f/'pivot-journal/delay.json',b['support_delay_sha256']))
    events=read(verified(f/'pivot-journal/dwell-events.json',b['dwell_events_sha256']))
    for label,record in log.items():
        w=int(label)
        packets=record['trace']
        if not packets: continue
        assert [v['k'] for v in packets]==list(range(330,431))
        entry=next((v['control'] for v in events[label] if v['entry']),None)
        first=record['event'][0]['k'] if record['event'] else None
        delay=0
        small=None
        effect=0.
        if first is not None:
            obs0=record['event'][0]
            assert obs0['deferred']
            effect=float(np.max(np.abs(np.subtract(obs0['normal'],obs0['sent']))))
            history=[v for v in packets if first-4<=v['k']<=first]
            assert len(history)==5
            small=float(min(min(v['feet']) for v in history))
            delay=4 if small>=.40 else 1
            assert delay==record['delay']
        earliest=None
        for rec in packets:
            k=rec['k'];i=k-330
            left,right=rec['feet']
            assert np.isfinite([left,right]).all() and min(left,right)>=-1e-6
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
            rows.append(dict(role=role,world=w,k=k,eligible=first,entry=entry,left_bw=left,right_bw=right,
                head_contact=int(rec['head']),height_m=q[2],observed_tilt=float(np.rad2deg(np.arccos(np.clip(-o[5]/gn,-1.,1.)))),
                observed_speed=np.linalg.norm(o[:3]),ready=int(ready),active=int(rec['active']),hip_request=req,hip_target=cmd[1],
                hip_position=q[8],knee_speed=v[9],body_z=a['angular_velocity'][i,w,2],body_speed=np.linalg.norm(a['angular_velocity'][i,w])))
        assert earliest==entry,(role,w,earliest,entry)
        checks.append(dict(role=role,world=w,n=len(packets),first=first,minimum=small,delay=delay,earliest=earliest,entry=entry,max_rad=effect))
table(out/'loads.csv',rows);table(out/'entry_check.csv',checks)
print('verified',len(rows),'load packets,',len(checks),'paths')
