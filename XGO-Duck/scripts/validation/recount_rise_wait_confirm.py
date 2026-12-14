"""Public verification: all worlds, masks and per-packet projection. Requires NumPy only."""
from pathlib import Path
import csv,json,numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-wait-confirm'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
def npz(name):
    with np.load(out/name) as z:return dict(z)
decision=json.loads((out/'comparison.json').read_bytes())
s=npz('conditions.npz')
roles=s['arms'].tolist()
assert roles==['selected-first','selected-repeat','wait-confirm']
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
np.testing.assert_array_equal(s['flags'][0,:217],s['flags'][1,:217])
np.testing.assert_array_equal(s['flags'][0,:217],s['flags'][2,:217])
changed=set()
for t in events:
    role=t['role'];cand=role==roles[-1];w=int(t['world'])
    obs=[v for v in detail if v['role']==role and int(v['world'])==w]
    assert obs[0]['k']=='317'
    streak=0;wait=[];real=[];skip=[];active=[]
    for v in obs:
        k=int(v['k']);clock=int(v['clock']);after=int(v['after'])
        ready=352<=clock<375 and int(v['flat']) and float(v['speed'])<=.10 and min(float(v['left']),float(v['right']))>=.10
        streak=streak+1 if ready else 0
        defer=bool(cand and ready and streak<2)
        assert bool(int(v['ready']))==bool(ready) and streak==int(v['count']) and defer==bool(int(v['defer']))
        if ready:active.append(k)
        if defer:wait.append(k)
        assert after==(375 if ready and not defer else clock)
        if after>clock:skip.append(k)
        if v['delta']:
            assert abs(abs(float(v['received'])-float(v['ref']))-float(v['delta']))<2e-7
            if float(v['delta'])>2e-5:real.append(k)
    def head(x):return str(x[0]) if x else ''
    assert len(skip)<=1 and len(wait)==int(t['deferred']) and head(skip)==t['skip']
    assert head(active)==t['first_ready'] and head(real)==t['first_effect']
    if real:
        assert cand and wait and min(real)>=min(wait)
        changed.add(w)
shared=fixed-masks[0]-masks[1]
gains=shared&masks[2]&changed
assert sorted(changed)==decision['changed'] and sorted(gains)==decision['gains']
assert sorted(shared)==decision['shared_omissions'] and sorted((masks[0]&masks[1])-masks[2])==decision['lost']
passed=len(gains)>=2 and not loss and len(masks[2])>=max(map(len,masks[:2]))
assert passed==decision['pass_screen']
print('Recounted',s['flags'].size,'score samples and',len(events),'wait sequences. Effects',sorted(changed),'gains',sorted(gains),'pass',passed)
