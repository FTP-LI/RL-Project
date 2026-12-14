"""Read actual targets and motion separately. The physical sample at k precedes the command at k."""
from pathlib import Path
import numpy as np,csv,sys,json
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-balance'
def rows(name):
    with (out/name).open() as h:return list(csv.DictReader(h))
def check(name,data):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(data[0]),lineterminator='\n')
            w.writeheader();w.writerows(data)
    assert rows(name)==[{k:str(z) for k,z in r.items()} for r in data]
with np.load(out/'handoff-traces.npz') as z:data=dict(z)
events=rows('handoff.csv')
with np.load(out/'blend.npz') as z:names=z['names'];p=z['pack']
scored={(x['role'],int(x['world'])):x for x in rows('focus.csv')}
gates=rows('gate.csv')
curves=[];summary=[];effects=[]
for row in events:
    if not row['entry']:continue
    k=int(row['entry']);t=k-341;w=int(row['world']);role=row['role']
    i=data['roles'].tolist().index(role);j=data['worlds'].tolist().index(w)
    loads=data['bw'][i,t:,j]
    vel=data['v'][i,t:,j,3:6]
    speed=np.linalg.norm(vel.astype(float),axis=1)
    def rnd(v):return round(float(v),5)
    def first(x):return int(np.argmax(x)) if np.any(x) else ''
    indices=[n for n,x in enumerate(gates) if x['role']==role and int(x['world'])==w]
    assert len(indices)==25
    n=indices[0]
    if row['first_effect']:
        h=int(row['first_effect'])-k; n=indices[h];assert 10<=h<25
        delta=p[n,4]-p[n,5]
        top=int(np.argmax(abs(delta)))
        effects.append(dict(world=w,step=k+h,joint=names[top],previous=rnd(p[n,0,top]),rise=rnd(p[n,1,top]),
            stand=rnd(p[n,2,top]),reference=rnd(p[n,5,top]),actual=rnd(p[n,4,top]),difference=rnd(delta[top])))
    hold=int(scored[role,w]['stable_controls'])
    summary.append(dict(role=role,world=w,entry=k,z7=rnd(vel[7,2]),speed7=rnd(speed[7]),
        peak_first_7=rnd(speed[1:8].max()),peak_rest_25=rnd(speed[8:25].max()),
        first_fast=first(speed>1),first_light=first(loads[:,1:].min(axis=1)<.10),
        first_head=first(loads[:,0]>0),good=hold,complete=scored[role,w]['complete']))
    for h in range(min(61,len(speed))):
        curves.append(dict(role=role,world=w,k=k+h,offset=h,alpha=gates[indices[h]]['alpha'] if h<25 else 1,
            x=rnd(vel[h,0]),y=rnd(vel[h,1]),z=rnd(vel[h,2]),speed=rnd(speed[h]),head=rnd(loads[h,0]),
            left=rnd(loads[h,1]),right=rnd(loads[h,2])))
assert sorted(x['world'] for x in effects)==json.loads((out/'comparison.json').read_bytes())['changed']
for file,items in [('events.csv',summary),('timeline.csv',curves),('effects.csv',effects)]:check(file,items)
print('Checked',len(summary),'transfers,',len(curves),'aligned steps and',len(effects),'first changes')
