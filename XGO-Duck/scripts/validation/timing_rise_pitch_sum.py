"""Align each branch to its own handoff, distinguishing a requested intervention from an actual one."""
import numpy as np,json,csv,sys
from pathlib import Path
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-sum'
def table(f):
    with (out/f).open() as h:return list(csv.DictReader(h))
worlds=[223,297,439,677]
roles=['selected-first','selected-repeat','pitch-sum']
focus={(x['role'],int(x['world'])):x for x in table('focus.csv')}
if '--extract' in sys.argv:
    from review_standing_transfer_repeatability import verified,read,window,motor
    node=read(base/'project.json')['goal_execution']['rise_pitch_sum']
    ledger=verified(base/node['collection'],node['collection_sha256'])
    stacked=[]
    for role in roles:
        f=ledger.parent/role
        b=read(ledger)['branches'][role]
        a=window(f,b,330,430)
        sent,_=motor(f,b)
        store=read(verified(f/'pivot-journal/support.json',b['support.json']))
        load=np.array([[row['loads'][row['ids'].index(w)] for w in worlds] for row in store['loads']])
        assert load.shape==(101,len(worlds),3)
        stacked.append(dict(q=a['qpos'][:,worlds],v=a['qvel'][:,worlds],target=sent[230:331,worlds],loads=load))
    np.savez_compressed(out/'timing.npz',**{k:np.stack([x[k] for x in stacked]) for k in stacked[0]})
with np.load(out/'timing.npz') as z:q=z['q'].astype(float);v=z['v'].astype(float);target=z['target'].astype(float);loads=z['loads']
actions={(int(x['world']),int(x['k'])):x for x in table('projection.csv')}
motion={(x['role'],int(x['world']),int(x['k'])):x for x in table('motion.csv')}
quat=q[...,3:7];quat/=np.linalg.norm(quat,axis=-1,keepdims=True)
w,x,y,z=np.moveaxis(quat,-1,0)
n=np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=-1)
yaw=(v[...,3:6]*n).sum(-1)
rows=[]
for i,role in enumerate(roles):
    for j,world in enumerate(worlds):
        entry=int(focus[role,world]['entry'])
        start=entry+24
        end=entry+64
        assert 330<=start<=end<=430
        changed=[];crossed=[]
        for k in range(start,end+1):
            t=k-330
            u=target[i,t,j,2]+target[i,t,j,11]
            raw=u;effective=0
            if role=='pitch-sum':
                event=actions[world,k]
                assert abs(float(event['after'])-u)<4e-5
                raw=float(event['before']);effective=int(event['effective'])
            if effective:changed.append(k)
            if abs(raw)>.45+2e-5:crossed.append(k)
            speed=np.linalg.norm(v[i,t,j,3:6])
            assert abs(speed-float(motion[role,world,k]['speed_rad_s']))<6e-6
            rows.append(dict(role=role,world=world,entry=entry,k=k,offset=k-entry,
              pitch_before=raw,pitch_sent=u,pitch_measured=q[i,t,j,9]+q[i,t,j,18],
              effective=effective,vertical=yaw[i,t,j],speed=speed,left_bw=loads[i,t,j,1],right_bw=loads[i,t,j,2]))
        print(role,world,'entry',entry,'first over',crossed[:1],'changed',len(changed),
              'hold',focus[role,world]['stable_controls'],'complete',focus[role,world]['complete'])
f=out/'timing.csv'
if '--extract' in sys.argv:
    with f.open('w',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
seen=table('timing.csv')
assert len(seen)==len(rows)
for x,y in zip(rows,seen):
    for k,t in x.items():
        if k=='role':assert y[k]==t
        else:assert abs(float(y[k])-t)<1e-6
print('Verified',len(rows),'aligned controls')
