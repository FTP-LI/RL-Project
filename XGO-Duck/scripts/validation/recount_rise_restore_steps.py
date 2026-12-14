"""Public verification: all worlds and original score masks. Requires NumPy only."""
from pathlib import Path
import csv,json,numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-restore-steps'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
def npz(name):
    with np.load(out/name) as z:return dict(z)
decision=json.loads((out/'comparison.json').read_bytes())
s=npz('conditions.npz')
roles=s['arms'].tolist()
assert roles==['selected-first','selected-repeat']
assert s['conditions'].tolist()==['tilt','speed','height','left','right','active','joint']
assert s['flags'].shape==(2,450,896) and s['roll'].shape==(2,896)
assert not decision['learning_updates'] and not decision['hardware_io']
worlds=read('worlds.csv');stats=read('postures.csv');focus=read('focus.csv')
assert len(worlds)==2*896 and len(stats)==16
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
assert labels[0]==labels[1] and len(rates)==8
assert sorted(fixed-masks[0]-masks[1])==decision['shared_omissions']
print('Verified',s['flags'].size,'score samples. Both missed',decision['shared_omissions'])
