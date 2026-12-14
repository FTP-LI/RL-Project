"""Public verification: all worlds, masks and per-packet projection. Requires NumPy only."""
from pathlib import Path
import csv,json,sys,numpy as np
base=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parents[2]/'records/reports/rise-head-free-streak'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
def npz(name):
    with np.load(out/name) as z:return dict(z)
decision=json.loads((out/'comparison.json').read_bytes())
s=npz('conditions.npz')
roles=s['arms'].tolist()
assert roles==['selected-first','selected-repeat','head-free']
assert s['conditions'].tolist()==['tilt','speed','height','left','right','active','joint']
assert s['flags'].shape==(3,450,896) and s['roll'].shape==(3,896)
assert not decision['learning_updates'] and not decision['hardware_io']
worlds=read('worlds.csv');stats=read('postures.csv');focus=read('focus.csv')
assert len(worlds)==3*896 and len(stats)==24
fixed={152,176,223,297,404,428,439,677}
masks=[];labels=[];rates={}
for i,role in enumerate(roles):
    x=sorted((t for t in worlds if t['role']==role),key=lambda t:int(t['world']))
    assert [int(t['world']) for t in x]==list(range(896))
    assert {int(t['world']) for t in x if int(t['fixed'])}==fixed
    labels.append([(t['requested'],t['actual']) for t in x])
    good=s['flags'][i]==0
    cumulative=np.vstack((np.zeros(896,int),np.cumsum(good,0)))
    timely=(cumulative[150:]-cumulative[:-150]==150).any(0)
    terminal=good[-150:].all(0);roll=s['roll'][i].astype(bool)
    complete=timely&terminal&roll
    for t in focus:
        if t['role']==role:assert int(t['stable_controls'])==good[-150:,int(t['world'])].sum()
    for field,score in dict(timely=timely,terminal=terminal,roll=roll,complete=complete).items():
        np.testing.assert_array_equal([int(t[field]) for t in x],score)
        assert int(score.sum())==decision['arms'][i][field]
        for t in stats:
            if t['role']!=role:continue
            sub=[int(u['world']) for u in x if u[t['basis']]==t['pose']]
            assert len(sub)==int(t['total']) and score[sub].sum()==int(t[field])
            rates.setdefault((t['basis'],t['pose']),{})[role]=(int(t['timely']),len(sub))
    masks.append(set(np.flatnonzero(complete).tolist()))
    print(role,'timely terminal roll all',int(timely.sum()),int(terminal.sum()),int(roll.sum()),int(complete.sum()),'fixed missed',sorted(fixed-masks[-1]))
assert labels[0]==labels[1]==labels[2] and len(rates)==8
loss=[]
for key,group in rates.items():
    (a,n),(b,m),(c,p)=[group[role] for role in roles]
    assert n==m==p and n>0
    if c<max(a,b) or c/n<.95:loss.append(list(key))
assert sorted(loss)==sorted(decision['posture_losses'])
events=read('handoff.csv');detail=read('gate.csv')
assert len(events)==30
np.testing.assert_array_equal(s['flags'][0,:242],s['flags'][1,:242])
np.testing.assert_array_equal(s['flags'][0,:242],s['flags'][2,:242])
changed=set()
z=npz('blend.npz')
p=z['pack'];limits=z['limits']
assert p.shape==(len(detail),8,14) and np.isfinite(p).all()
assert z['names'][11]=='right_hip_pitch'
gate=decision['gate']
assert gate==dict(min_foot_bw=.1,min_height_m=.11916,speed_rad_s=1.,tilt_deg=19.,consecutive=1,blend_controls=25)
tr=npz('handoff-traces.npz')
window=[];timing=[];unique={}
def check(name,rows):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator=chr(10));w.writeheader();w.writerows(rows)
    assert read(name)==[{k:('' if v is None else str(v)) for k,v in r.items()} for r in rows]
for event in events:
    role=event['role'];w=int(event['world']);i=roles.index(role);j=tr['worlds'].tolist().index(w)
    lines=[(l,r) for l,r in enumerate(detail) if r['role']==role and int(r['world'])==w]
    assert len(lines)==89
    entry=first=delta=None;free=0
    for offset,(pos,r) in enumerate(lines):
        k=342+offset;clock=int(r['clock']);head=int(r['contact'])
        assert k==int(r['k']) and 0<=clock-k<=58 and unique.setdefault(w,clock-k)==clock-k
        prev,sent,motor,base,plain,original,path,stand=p[pos]
        sensor=z['inputs'][pos];v=sensor[:6].astype(np.float32);height=tr['q'][i,offset,j,2]
        np.testing.assert_array_equal(v,tr['sensors'][i,offset,j])
        np.testing.assert_allclose(motor,tr['u'][i,offset,j],rtol=0,atol=2e-5)
        np.testing.assert_allclose(motor,sent,rtol=0,atol=2e-5)
        if offset:np.testing.assert_allclose(prev,tr['u'][i,offset-1,j],rtol=0,atol=2e-5)
        assert abs(prev-sent).max()<.040001 and head==sensor[8]
        np.testing.assert_allclose(sensor[6:8],tr['bw'][i,offset,j,1:],rtol=0,atol=1e-6)
        norm=np.linalg.norm(v[3:6])
        ready=clock>=400 and not head and min(sensor[6:8])>=.10 and height>=.11916 and norm>0 and -v[5]>=norm*np.cos(np.deg2rad(19)) and np.linalg.norm(v[:3])<=1
        if entry is None:free=free+1 if clock>=400 and not head else 0
        assert free==int(r['free'])
        if ready and not entry and (i<2 or free>=3):entry=k
        assert str(entry or '')==r['entry']
        def project(plan,model,mix):
            y=prev+np.clip(np.clip(plan+mix*(model-plan),*limits.T)-prev,-.04,.04)
            if not head and min(sensor[6:8])>=.10:
                rate=(-v[5]*v[1]+v[4]*v[2])/max(1e-6,np.hypot(v[4],v[5]))
                extra=-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0))
                y[11]=prev[11]+np.clip(np.clip(y[11]+extra,*limits[11])-prev[11],-.04,.04)
            return y
        if entry:
            alpha=min(1.,(k-entry+1)/25)
            assert alpha==float(r['alpha'])
            np.testing.assert_allclose(project(path,stand,alpha),sent,atol=1e-6,rtol=0)
        if r['neck_held']:
            assert z['names'][5]=='neck_pitch' and not entry and clock>=375
            assert 0<=k-int(r['neck_first'])<8 and prev[5]<=limits[5,0]+1e-5
            assert float(r['neck_proposed'])>prev[5]+1e-5
            assert float(r['neck_held'])==prev[5]==sent[5]
        if first is None and ready:
            first=k
            assert str(k)==r['base_entry']
            np.testing.assert_allclose(project(plain,original,1/25),base,atol=1e-6,rtol=0)
            if not entry:
                # The unblended plan still passes through the existing 8-step neck hold.
                expected=plain.copy()
                must_hold=(clock>=375 and prev[5]<=limits[5,0]+1e-5 and plain[5]>prev[5]+1e-5
                           and (not r['neck_first'] or k-int(r['neck_first'])<8))
                assert bool(r['neck_held'])==bool(must_hold)
                if must_hold:
                    assert plain[5]==float(r['neck_proposed'])
                    expected[5]=prev[5]
                np.testing.assert_array_equal(sent,expected)
            diff=abs(motor.astype(float)-base);idx=int(diff.argmax())
            assert abs(float(r['delta'])-diff[idx])<1e-8
            if diff[idx]>2e-5:
                assert i==2 and not entry and free<3
                delta=k;changed.add(w)
                window.append(dict(world=w,k=k,free=free,joint=z['names'][idx],path=float(plain[idx]),standing=float(original[idx]),
                    reference=float(base[idx]),motor=float(motor[idx]),difference=float(motor[idx]-base[idx])))
        else:
            assert not r['base_entry'] and float(r['delta'])==0.
            if first is None:np.testing.assert_array_equal(sent,base)
    assert str(entry or '')==event['entry'] and str(delta or '')==event['first_effect']
    if entry:assert entry+24<=430
    timing.append(dict(role=role,world=w,first=first,entry=entry,wait_ms=(entry-first)*20 if entry and first else None,
        changed=int(bool(delta)),passed=int(w in masks[i])))
check('effects.csv',window);check('timing.csv',timing)
shared=fixed-masks[0]-masks[1]
gains=shared&masks[2]&changed
assert sorted(changed)==decision['changed'] and sorted(gains)==decision['gains']
assert sorted(shared)==decision['shared_omissions'] and sorted((masks[0]&masks[1])-masks[2])==decision['lost']
passed=len(gains)>=2 and not loss and len(masks[2])>=max(map(len,masks[:2]))
assert passed==decision['pass_screen']
print('Recounted',s['flags'].size,'score samples and',len(events),'paths and',len(detail),'gate samples. Effects',sorted(changed),'gains',sorted(gains),'pass',passed)
