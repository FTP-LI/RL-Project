"""Compare the current shared prefix with both prior ankle interventions from the parent snapshot."""
from response_rise_knee_brake_probe import read,out,emit,load
from pathlib import Path
import hashlib,numpy as np
old=out.parent/'rise-ankle-ninth'
here=read(out/'receipt.json')
last=read(old/'receipt.json')
rows=[]
for t in here['snapshots']:
    current=load(t,here)
    f=old/(t+'.npz');assert hashlib.sha256(f.read_bytes()).hexdigest()==last['traces'][t]
    s=here['snapshots'][t]
    assert s==last['snapshots'][t]
    begin=s['clock']
    now=next(x for x in here['starts'] if x['tag']==t)
    ix=now['ankle']['k']-begin
    with np.load(f) as oldz:
        for role in ('alternate-a','alternate-b'):
            j=last['order'].index(role)
            for field in ('v','q','target','loads','obs'):
                a=current[field][0,:ix+1].astype(float)
                b=oldz[field][j,:ix+1].astype(float)
                assert np.array_equal(a[0],b[0])
                gap=abs(a-b)
                def start(limit):
                    found=np.where(gap.max(1)>limit)[0]
                    return int(found[0])+begin if len(found) else ''
                rows.append(dict(tag=t,prior=role,field=field,first=begin,first_unequal=start(0),
                    first_over_1e3rd=start(.001),at_ankle_step=begin+ix,max_gap=gap[-1].max(),
                    prior_ankle=oldz['received'][j,ix,13],current_ankle=current['received'][0,ix,13]))
emit('prefix.csv',rows)
print('Verified 20 prefix comparisons across two common physical snapshots')

# Preserve each side of the pre-action comparison so that different units are never pooled.
tag='677'
current=load(tag,here)
origin=here['snapshots'][tag]['clock']
assert origin==347
details=[]
with np.load(old/'677.npz') as previous:
    for j,label in ((1,'previous-a'),(2,'previous-b'),(0,'current')):
        z=current if label=='current' else previous
        assert np.all(z['ages'][j,:17]==1) and z['offset'][j,7]==0
        for i in range(17):
            details.append(dict(run=label,k=origin+i,head_contact=int(z['head'][j,i]),
                 head_bw=z['loads'][j,i,0],left_bw=z['loads'][j,i,1],right_bw=z['loads'][j,i,2],
                 gyro_lag=z['ages'][j,i,0],gravity_lag=z['ages'][j,i,1],ankle_rate=z['v'][j,i,19],
                 ankle_feedback=z['obs'][j,i,33],ankle_target=z['received'][j,i,13]))
emit('early677.csv',details)
print('Verified 51 aligned observations and contact markers before and at the ankle command')
