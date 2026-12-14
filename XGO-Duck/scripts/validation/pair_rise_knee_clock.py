"""Find the earliest differences in saved states before the handoff. No post-hoc success filter."""
import csv
import io
import json
import sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-knee-clock'
roles=['selected-first','selected-repeat','knee-clock']
def rows(f):
    with (out/f).open(encoding='utf8') as stream:return list(csv.DictReader(stream))
meta={(r['role'],int(r['world'])):r for r in rows('focus.csv')}
ready={(r['role'],int(r['world'])):int(r['eligible']) for r in rows('handoff.csv')}
ids=[297,439,677]
file=out/'paired.npz'
if '--export' in sys.argv:
    from review_standing_transfer_repeatability import verified,window,motor
    src=base/'records/evaluations'/out.name
    node=json.loads((base/'project.json').read_bytes())['goal_execution']['rise_knee_clock']
    evidence=json.loads(verified(src/'collection.json',node['collection_sha256']).read_bytes())
    data=[]
    for role in roles:
        b=evidence['branches'][role]
        seq=window(src/role,b,176,400)
        sent,_=motor(src/role,b)
        # State k is measured just before command k. Command 175 produced state 176.
        fields={name:seq[name][:,ids] for name in ('qpos','qvel','angular_velocity','original_feet','head_contact')}
        fields['target']=sent[75:301,ids]
        data.append(fields)
    np.savez_compressed(file,worlds=ids,roles=roles,state=np.arange(176,401),command=np.arange(175,401),
                        **{k:np.stack([d[k] for d in data]) for k in fields})
with np.load(file) as z:d=dict(z)
assert d['roles'].tolist()==roles and d['worlds'].tolist()==ids
np.testing.assert_array_equal(d['command'],np.arange(175,401))
np.testing.assert_array_equal(d['state'],np.arange(176,401))
with np.load(out/'excerpt.npz') as z:
    for j,w in enumerate(ids):
        ix=z['worlds'].tolist().index(w)
        np.testing.assert_array_equal(z['qpos'][:,75:300,ix],d['qpos'][:,:,j])
motion={(r['role'],int(r['world']),int(r['k'])):r for r in rows('motion.csv')}
def delta(field,j,i):
    aa=d[field][0,:,j].astype(float)
    bb=d[field][i,:,j].astype(float)
    return np.abs(aa-bb).reshape(len(aa),-1).max(axis=1)
def first(series,start=176,threshold=0):
    ix=np.flatnonzero(series>threshold)
    return int(ix[0]+start) if len(ix) else None
records=[]
for i in [1,2]:
    for j,w in enumerate(ids):
        role=roles[i]
        for k in range(176,401):
            m=motion[role,w,k]
            assert int(m['head'])==d['head_contact'][i,k-176,j]
            assert [int(m['left']),int(m['right'])]==d['original_feet'][i,k-176,j].tolist()
        targets=delta('target',j,i)
        assert targets[0]==0
        target=first(targets,175,2e-5)
        if target:assert target==int(meta[role,w]['first_target_difference'])
        angular=delta('angular_velocity',j,i)
        velocity=delta('qvel',j,i)
        pos=delta('qpos',j,i)
        joint=np.abs(d['qpos'][0,:,j,7:].astype(float)-d['qpos'][i,:,j,7:]).max(axis=1)
        handoff=min(ready[roles[0],w],ready[role,w])
        records.append(dict(against_first=role,world=w,earliest_eligible=handoff,
              qpos=first(pos),qvel=first(velocity),angular=first(angular),
              first_velocity_difference=round(float(velocity[first(velocity)-176]),12) if first(velocity) else '',
              joint_over_1mrad=first(joint,threshold=.001),angular_over_001=first(angular,threshold=.01),
              feet=first(delta('original_feet',j,i)),head=first(delta('head_contact',j,i)),
              target_any=first(targets,175),target_over_20urad=target,
              peak_joint_before=round(float(joint[:handoff-176].max()),7)))
buf=io.StringIO()
writer=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator='\n')
writer.writeheader()
writer.writerows(records)
p=out/'paired.csv'
if '--write' in sys.argv:p.write_text(buf.getvalue(),encoding='utf8',newline='')
assert p.read_text(encoding='utf8')==buf.getvalue()
print('Verified state and command timing for',len(records),'pairs from the same step-175 snapshot')
