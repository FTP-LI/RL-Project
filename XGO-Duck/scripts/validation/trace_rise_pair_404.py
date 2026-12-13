"""Compare previous issued target with current physical angle. Index zero is handoff."""
from review_standing_transfer_repeatability import source,verified,motor,read,table,ROOT
import numpy as np

OUT=ROOT/'records/reports/rise-pair-404'
def tilt(q):
    return np.degrees(np.arccos(np.clip(1-2*np.sum(q[1:3].astype(float)**2),-1,1)))
def main():
    cfg=read(ROOT/'configs/experiments/rise_pair_404.json')

    ids=cfg['worlds']
    keys=['control','qpos','qvel','head_quaternion','head_contact','original_feet','angular_velocity']
    rows=[];events=[];angles=[]
    saved=firstobs=firstgoal=None
    pre=[]
    for run,digest in cfg["sources"].items():
      d,c,plan,proof=source(run)
      verified(d/'collection.json',digest)
      if saved is None:saved=proof
      assert proof==saved
      for role in cfg['roles']:
        b=c['branches'][role]
        assert c['early_restore'][role]==dict(physical=proof['proof'],planner=proof['memory'])
        f=d/role
        logs=read(verified(f/'pivot-journal/dwell-events.json',b['dwell-events.json']))
        goals,obs=motor(f,b)
        if firstobs is None:firstobs=obs[230].copy();firstgoal=goals[230].copy()
        np.testing.assert_array_equal(obs[230],firstobs)
        np.testing.assert_array_equal(goals[230],firstgoal)
        with np.load(verified(f/'endpoint-contact.npz',b['contact_sha256'])) as z:
            points=z['constraint_points'][:,:,1]
        t={n:[] for n in keys}
        for chunk in b['chunks']:
            if chunk['last']<331 or chunk['first']>420:continue
            with np.load(verified(f/chunk['file'],chunk['sha256'])) as a:
                for n in keys:t[n].append(a[n] if n=='control' else a[n][:,ids])
        t={n:np.concatenate(a) for n,a in t.items()}
        for ix,w in enumerate(ids):
            entry,=[x['control'] for x in logs[str(w)] if x['entry']]
            assert entry-10>330
            assert not any('delivered' in x for x in logs[str(w)])
            for k in range(331,entry+1):
                idx=k-int(t['control'][0])
                x=obs[k-100,w]
                assert bool(points[k,w])==bool(t['head_contact'][idx,ix])
                pre.append(dict(run=run,role=role,world=w,k=k,entry=entry,points=int(points[k,w]),
                    tilt=tilt(t['qpos'][idx,ix,3:7]),sensed=np.degrees(np.arccos(np.clip(-x[5]/np.linalg.norm(x[3:6]),-1,1))),
                    speed=np.linalg.norm(x[:3]),neck=goals[k-100,w,5]))
            trace=[]
            for dt in range(-10,61):
                k=entry+dt
                j=k-int(t['control'][0])
                assert t['control'][j]==k
                q=t['qpos'][j,ix];v=t['qvel'][j,ix];h=t['head_quaternion'][j,ix]
                old=goals[k-101,w];current=goals[k-100,w]
                x=obs[k-100,w]
                err=old-q[7:]
                info=dict(run=run,role=role,world=w,entry=entry,k=k,dt=dt)
                a=dict(**info,tilt=round(float(tilt(q[3:7])),5),head_tilt=round(float(tilt(h)),5),head=int(t['head_contact'][j,ix]),
                    left=int(t['original_feet'][j,ix,0]),right=int(t['original_feet'][j,ix,1]),
                    wx=v[3],wy=v[4],wz=v[5],height=q[2],roll_x=2*(q[4]*q[6]-q[3]*q[5]),roll_y=2*(q[5]*q[6]+q[3]*q[4]),
                    sensed_tilt=np.degrees(np.arccos(np.clip(-x[5]/np.linalg.norm(x[3:6]),-1,1))))
                for i,name in enumerate(plan['walking']['joint_names']):
                    angles.append(dict(**info,joint=name,target=old[i],measured=q[i+7],error=err[i],speed=v[i+6],next_target=current[i]))
                trace.append(a);rows.append(a)
            def first(test):return next((r['dt'] for r in trace if r['dt']>=0 and test(r)),None)
            events.append(dict(run=run,role=role,world=w,entry=entry,over20=first(lambda r:r['tilt']>20),right_off=first(lambda r:not r['right']),left_off=first(lambda r:not r['left']),head_on=first(lambda r:r['head'])))
    table(OUT/'body.csv',rows);table(OUT/'joints.csv',angles);table(OUT/'events.csv',events)
    table(OUT/'before.csv',pre)
    print(len(rows),len(angles))
if __name__=='__main__':main()
