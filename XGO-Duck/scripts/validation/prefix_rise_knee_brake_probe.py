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
