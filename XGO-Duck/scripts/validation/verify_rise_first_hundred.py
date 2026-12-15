"""Compare actual kinematics with the command pipeline. Do not propagate hypothetical states."""
from core_rise_first_hundred import *
proof=json.loads((out/'receipt.json').read_bytes())
assert proof['model']==cfg['model'] and proof['calls']==160
actor=arrays(out/'model.npz',proof['files']['model.npz'])
plan=arrays(out/'planner.npz',proof['files']['planner.npz'])
legs=[0,1,2,3,4,9,10,11,12,13]
def maxabs(x):return float(abs(x).max())
def clip(goal,prev):
    bounded=np.clip(goal,*limits.T)
    return prev+np.clip(bounded-prev,-.04,.04),abs(bounded-prev)>.0400005,abs(goal-bounded)>5e-7
def project(action,rise,alpha,prev,obs,ok):
    mixed=rise+alpha*(stand+action-rise)
    sent,slew,stop=clip(mixed,prev)
    old=sent[11]
    if ok:
        rate=(-obs[5]*obs[1]+obs[4]*obs[2])/max(1e-6,np.hypot(obs[4],obs[5]))
        damping=-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0.))
        dest=np.clip(old+damping,*limits[11])
        sent[11]=prev[11]+np.clip(dest-prev[11],-.04,.04)
    return sent,mixed,slew,stop,float(sent[11]-old)
frames=[];commands=[];summary=[];parts=[]
for t,a,j,k,n,z,score in data():
    key=dict(tag=t,arm=a,entry=k,stable=score)
    q=z['q'];v=z['v'];u=plan[t+'_initial'].copy()
    assert np.array_equal(plan[t+'_clock'][:n+5],np.arange(n+5)+plan[t+'_clock'][0])
    for i in range(n+5):
        path=plan[t+'_path'][i]
        if min(z['loads'][i,1:])>=.01 and q[i,2]>=.110 and 1-2*(q[i,4]**2+q[i,5]**2)>=np.cos(np.deg2rad(25)):
            u[legs]=np.clip(u[legs]+.1*(path[legs]-q[i,7:][legs]),-.12,.12)
        if i<n:continue
        r=len(commands);p=i-n;alpha=(p+1)/cfg['blend']
        prev=z['prev'][i];obs=z['obs'][i]
        x=sensed(z,i)
        np.testing.assert_array_equal(x,actor['inputs'][r,1])
        if p:x[34:48]=z['policy'][i-1]
        np.testing.assert_array_equal(x,actor['inputs'][r,0])
        raw,cleared=actor['outputs'][r]
        net_gap=maxabs(raw-z['policy'][i]);assert net_gap<2e-5
        goal=path+u-plan[t+'_brake'][j,i]
        rise,rate,limit=clip(goal,prev)
        support=not z['head'][i] and min(z['loads'][i,1:])>=.10
        exact,mix,mask,stop,damp=project(z['policy'][i],rise,alpha,prev,obs,support)
        base=project(raw,rise,alpha,prev,obs,support)[0]
        other=project(cleared,rise,alpha,prev,obs,support)[0]
        discrepancy=max(maxabs(x-y) for x in [base,exact] for y in [z['received'][i],z['target'][i]])
        assert discrepancy<2e-5,(t,a,i,discrepancy)
        assert maxabs(z['received'][i]-prev)<=.040002
        dt=dict(**key,step=k+p,ms=p*20,alpha=alpha)
        commands.append(dict(**dt,model_error=net_gap,target_error=discrepancy,
            rise_slew=int(rate.sum()),rise_stop=int(limit.sum()),mix_slew=int(mask.sum()),mix_stop=int(stop.sum()),
            clipped=int((abs(z['received'][i]-prev)>=.039998).sum()),hip=damp,
            history_max=maxabs(x[34:48]),clear_output=maxabs(raw-cleared),clear_sent=maxabs(base-other),
            cleared_changed=int((abs(base-other)>2e-5).sum())))
        for l,name in enumerate(cfg['names']):
            parts.append(dict(**dt,joint=name,prev=prev[l],plan=path[l],integral=u[l],brake=plan[t+'_brake'][j,i,l],
              rise_goal=goal[l],rise=rise[l],rise_slew=int(rate[l]),rise_stop=int(limit[l]),
              history=x[34+l],network=raw[l],stand_request=stand[l]+raw[l],mixed=mix[l],mix_slew=int(mask[l]),mix_stop=int(stop[l]),
              actual=z['received'][i,l],angle=q[i,7+l],next_angle=q[i+1,7+l],velocity=v[i,6+l],next_velocity=v[i+1,6+l],
              output_change=cleared[l]-raw[l],sent_change=other[l]-base[l]))
    body=[]
    for p in range(6):
        i=n+p
        angle=np.degrees(np.arccos(np.clip(1-2*np.square(q[i,4:6].astype(float)).sum(),-1,1)))
        speed=np.linalg.norm(v[i,3:6].astype(float));feet=z['feet'][i]
        f=dict(**key,k=k+p,ms=p*20,tilt=angle,speed=speed,wx=v[i,3],wy=v[i,4],wz=v[i,5],height=q[i,2],
          left=int(feet[0]),right=int(feet[1]),head=int(z['head'][i]),ok=int(angle<=15 and speed<=1 and feet.all()))
        body.append(f);frames.append(f)
    pair=next((x['ms'] for x,y in zip(body,body[1:]) if x['ok'] and y['ok']),'')
    s=commands[-5:]
    summary.append(dict(**key,first_pair=pair,initial=body[0]['tilt'],end=body[-1]['tilt'],delta=body[-1]['tilt']-body[0]['tilt'],
                  peak_speed=max(x['speed'] for x in body),final_speed=body[-1]['speed'],initial_speed=body[0]['speed'],
                  rise_slew=sum(x['rise_slew'] for x in s),mix_slew=sum(x['mix_slew'] for x in s),clipped=sum(x['clipped'] for x in s),
                  clear_output=max(x['clear_output'] for x in s),clear_sent=max(x['clear_sent'] for x in s)))
assert len(parts)==1120 and len(frames)==96
for name,seq in [('motion',frames),('commands',commands),('joints',parts),('summary',summary)]:emit(name,seq)
print('Verified 16 handoffs, 80 actions, 1120 targets; max abs error',max(x['target_error'] for x in commands))
