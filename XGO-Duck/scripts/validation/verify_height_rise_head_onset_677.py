"""Verify all height sweeps, including the two repeated geometries at the original height."""
from pathlib import Path
import json,gzip
import numpy as np
from force_rise_turn_wrench import check,read,sha
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-head-onset-677'
query=root/'records/experiments'/out.name/'height.json'
for n,h in read(query)['sources'].items():assert sha(root/n)==h
p=json.loads(gzip.decompress((out/'height.json.gz').read_bytes()))
assert p['steps']==0 and p['clock']==[175,875]
cases={}
for rep,shift,tag,w,t,mask,x,y,z,hits in p['queries']:
    assert shift==[0,1,1,0][rep] and w==int(tag[:3]) and 0<=mask<98
    a=np.asarray([r[1:3] for r in hits if r[-1]],float)
    edge=(a[:,0]-x).max()*1000 if len(a) else -999
    assert (rep,tag,mask) not in cases
    cases[rep,tag,mask]=dict(x=x,y=y,z=z,far_mm=edge,n=len(a),over=int(edge>(50 if w==677 else 67)))
assert len(cases)==1176
components=[];sweep=[]
for tag in ['677','439a','439b']:
    for shift in (0,1):
        r,s=(0,3) if shift==0 else (1,2)
        V=[cases[r,tag,i] for i in range(98)]
        for i,v in enumerate(V):
            assert cases[s,tag,i]==v
        for j,name in enumerate(['x','y','height','rest']):
            bit=2**j
            for i in range(16):
                if j<3:assert V[i][name if j<2 else 'z']==V[15 if i&bit else 0][name if j<2 else 'z']
            pairs=[(V[i]['over'],V[i+bit]['over']) for i in range(16) if not i&bit]
            components.append(dict(tag=tag,shift=shift,group=name,original=V[0]['over'],alternate=V[15]['over'],
                only_forward=V[bit]['over'],only_reverse=V[15-bit]['over'],flips=sum(x!=y for x,y in pairs)))
        for h,m in enumerate((0,15)):
            assert V[16+h*41+20]==V[m]
            for j in range(41):
                v=V[16+h*41+j];dz=(j-20)*5
                assert abs((v['z']-V[m]['z'])*1e6-dz)<.02
                assert V[m]['x']==v['x'] and V[m]['y']==v['y']
                sweep.append(dict(tag=tag,shift=shift,side=h,um=dz,height=v['z'],n=v['n'],over=v['over'],far_mm=v['far_mm']))
check(out/'translation.csv',components);check(out/'sweep.csv',sweep)
print('Verified 1176 static queries, 24 position comparisons and 492 distinct sweep entries')
