"""Public verification: all worlds, masks and per-packet projection. Requires NumPy only."""
from pathlib import Path
import csv,json,numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-sum'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
def npz(name):
    with np.load(out/name) as z:return dict(z)
decision=json.loads((out/'comparison.json').read_bytes())
s=npz('conditions.npz')
roles=s['arms'].tolist()
assert roles==['selected-first','selected-repeat','pitch-sum']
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
targets=npz('targets.npz');lim=targets['limits'];edits=read('projection.csv')
assert targets['data'].shape==(len(edits),4,14)
changed=set();effective=0
for t,(before,prev,after,sent) in zip(edits,targets['data']):
    w=int(t['world'])
    idx=np.array([2,11])
    np.testing.assert_array_equal(np.delete(before,idx),np.delete(after,idx))
    assert max(abs(after-prev))<=.040002 and (after>=lim[:,0]-1e-6).all() and (after<=lim[:,1]+1e-6).all()
    np.testing.assert_allclose(after,sent,atol=2e-5,rtol=0)
    # Solve the Euclidean projection independently via one-dimensional bisection.
    lo=np.maximum(lim[idx,0],prev[idx]-.04);hi=np.minimum(lim[idx,1],prev[idx]+.04)
    orig=before[idx];value=np.clip(np.clip(sum(orig),-.45,.45),sum(lo),sum(hi))
    aa,bb=-10.,10.
    for _ in range(50):
        mid=(aa+bb)/2
        expect=np.clip(orig+mid,lo,hi)
        if expect.sum()<value:aa=mid
        else:bb=mid
    np.testing.assert_allclose(expect,after[idx],rtol=0,atol=2e-6)
    for k,z in [('before',sum(orig)),('after',sum(after[idx])),('left',after[2]),('right',after[11])]:
        assert abs(float(t[k])-z)<1e-7
    assert int(t['effective'])==int(np.max(abs(sent-before))>2e-5)
    if int(t['effective']):changed.add(w);effective+=1
for world in x:
    w=int(world['world'])
    actual=[int(r['k']) for r in edits if int(r['world'])==w]
    offsets=[int(r['offset']) for r in edits if int(r['world'])==w]
    assert offsets==(list(range(24,65)) if world['entry'] else [])
    assert actual==[int(world['entry'])+k for k in offsets]
joint=fixed-masks[0]-masks[1]
gain=joint&changed&masks[2]
assert sorted(changed)==decision['changed'] and sorted(joint)==decision['shared_omissions']
assert sorted(gain)==decision['gains']
assert (len(gain)>=2 and not loss and len(masks[2])>=max(len(masks[0]),len(masks[1])))==decision['pass_screen']
print('Verified',s['flags'].size,'condition samples,',len(edits),'packets,',effective,'effective, gains',sorted(gain),'pass',decision['pass_screen'])
