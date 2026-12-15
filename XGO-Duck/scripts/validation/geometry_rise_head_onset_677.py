"""Compare contact sets, independent of the order in the solver's contact array."""
import numpy as np
import json,gzip,sys,csv
from pathlib import Path
from force_rise_turn_wrench import check,read,sha
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-head-onset-677'
query=base/'records/experiments'/out.name/'query.json'
for n,h in read(query)['sources'].items():assert sha(base/n)==h,n
data=json.loads(gzip.decompress((out/'geometry.json.gz').read_bytes()))
assert data['steps']==0 and data['clock']==[175,875]
groups=['position','rotation','yaw_roll','pitch','knee','ankle','other']
assert data['groups']==[[0,3],[3,7],[7,9],[9,10],[10,11],[11,12],[12,21]]
def distance(a,b):
    d=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    return max(d.min(axis=1).max(),d.min(axis=0).max())
def points(z,i,t):
    c=z['contacts'][i,t];row=z['sub'][i,t]
    return (c[c[:,0]==2,1:3].astype(float)-row[:2])*1000
origin={}
for i,n in enumerate(['ankle-a','ankle-b']):
    with np.load(out/(n+'.npz')) as z:
        c=z['contacts'][6];origin['677',127*i]=(c[c[:,0]==2,1:3].astype(float)-z['trace'][6,:2])*1000
with np.load(out.parent/'rise-knee-brake-probe/439.npz') as z:
    for tag,a,b in [('439a',0,1),('439b',3,2)]:
        origin[tag,0]=points(z,a,15);origin[tag,127]=points(z,b,15)
states={};summary=[];corners=[]
for rep,shift,tag,w,t,mask,x,y,hits in data['queries']:
    assert shift==[0,1,1,0][rep] and w==int(tag[:3]) and t==(6 if w==677 else 15)
    assert (rep,tag,mask) not in states
    pts=np.asarray([r[1:3] for r in hits if r[-1]],float)
    assert len(pts)>0
    pts=(pts-[x,y])*1000
    cutoff=50 if w==677 else 67
    far=pts[:,0].max()
    states[rep,tag,mask]=int(far>cutoff)
    if mask in (0,127):
        corners.append(dict(rep=rep,shift=shift,tag=tag,mask=mask,count=len(pts),far_mm=far,
            distance_mm=distance(origin[tag,mask],pts),over=int(far>cutoff)))
assert len(states)==1536
for tag in ('677','439a','439b'):
    for shift in (0,1):
        a,b=(0,3) if shift==0 else (1,2)
        v=[states[a,tag,i] for i in range(128)]
        assert v==[states[b,tag,i] for i in range(128)]
        for j,name in enumerate(groups):
            bit=1<<j
            pairs=[(v[i],v[i+bit]) for i in range(128) if not (i&bit)]
            summary.append(dict(tag=tag,shift=shift,field=name,low=v[0],high=v[127],passed=sum(v),
                only_one=v[bit],only_reverse=v[127-bit],changes=sum(x!=y for x,y in pairs),
                leave=sum(x>y for x,y in pairs),enter=sum(x<y for x,y in pairs)))
check(out/'geometry.csv',summary)
check(out/'endpoints.csv',corners)
print('Verified 1536 non-integrating queries, 24 endpoint comparisons and 42 one-factor counts')
