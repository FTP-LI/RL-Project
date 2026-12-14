"""Align the 4 ms solver ticks with the first actual knee change. Keep solver and refreshed loads distinct."""
from pathlib import Path
import json,csv,sys,numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-knee-balance'
with np.load(out/'handoff-traces.npz') as z:a=dict(z)
roles=a['roles'].tolist();ids=a['worlds'].tolist()
path=out/'solver.npz'
if '--extract' in sys.argv:
    from review_standing_transfer_repeatability import verified,read
    node=read(base/'project.json')['goal_execution']['rise_knee_balance']
    c=verified(base/node['collection'],node['collection_sha256'])
    meta=read(c);pieces=[]
    for i,role in enumerate(roles):
        with np.load(verified(c.parent/role/'substeps.npz',meta['branches'][role]['substeps'])) as z:raw=dict(z)
        np.testing.assert_array_equal(raw['ids'],ids)
        for field,key in [('qpos','q'),('qvel','v')]:
            np.testing.assert_array_equal(raw['begin_'+field],a[key][i])
            np.testing.assert_array_equal(raw['post_'+field][4::5],a[key][i,1:])
            np.testing.assert_array_equal(raw['pre_'+field][1:],raw['post_'+field][:-1])
        np.testing.assert_array_equal(raw['target'],a['u'][i,:-1].repeat(5,axis=0))
        np.testing.assert_allclose(raw['begin_bw'][:, :,1:],a['bw'][i],atol=1e-6,rtol=0)
        pieces.append(dict(q=raw['post_qpos'][:,:,[2,10,19]],v=raw['post_qvel'][:,:,[2,3,4,5,9,18]],
            target=raw['target'][:,:,[3,12]],torque=raw['qfrc_actuator'][:,:,[9,18]],
            reaction=raw['qfrc_constraint'][:,:,[9,18]],solved=raw['post_bw'][:,:,1:]))
    np.savez_compressed(path,**{k:np.stack([p[k] for p in pieces]) for k in pieces[0]})
with np.load(path) as z:sol=dict(z)
for field,v in sol.items():
    assert v.shape[:3]==(3,445,10) and np.isfinite(v).all()
np.testing.assert_array_equal(sol['target'],a['u'][:,:-1,:,:][:,:,:,[3,12]].repeat(5,axis=1))
np.testing.assert_array_equal(sol['q'][:,4::5],a['q'][:,1:,:][:,:,:,[2,10,19]])
np.testing.assert_array_equal(sol['v'][:,4::5],a['v'][:,1:,:][:,:,:,[2,3,4,5,9,18]])
def readcsv(file):
    with (out/file).open() as h:return list(csv.DictReader(h))
def check(f,rows):
    if '--write' in sys.argv:
        with (out/f).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    assert readcsv(f)==[{k:str(v) for k,v in row.items()} for row in rows]
def rnd(x):return round(float(x),6)
gate=readcsv('gate.csv')
events=readcsv('handoff.csv')
ticks=[];results=[]
for test in events:
    if not test['first_effect']:continue
    w=int(test['world']);j=ids.index(w)
    offset=int(test['first_effect'])-int(test['entry'])
    direction=next(int(r['held']) for r in gate if r['role']==test['role'] and int(r['world'])==w and r['k']==test['first_effect'])
    leg=0 if direction==1 else 1
    assert direction in (-1,1)
    for i,role in enumerate(roles):
        original=next(e for e in events if int(e['world'])==w and e['role']==role)
        if not original['entry']:continue
        k=int(original['entry'])+offset;t=k-341
        idx=t*5
        q=a['q'][i,t,j];base_angle=q[10+9*leg];v=a['v'][i,t,j]
        for n in range(-9,31):
            pos=idx+n-1
            assert 0<=pos<445
            state=sol['q'][i,pos,j];rate=sol['v'][i,pos,j]
            b=sol['solved'][i,pos,j]
            refreshed=a['bw'][i,(pos+1)//5,j] if n%5==0 else None
            x=dict(world=w,role=role,k=k,offset=offset,ms=n*4,side='left' if leg==0 else 'right',
                target=rnd(sol['target'][i,pos,j,leg]),angle=rnd(state[leg+1]),speed=rnd(rate[4+leg]),
                torque=rnd(sol['torque'][i,pos,j,leg]),reaction=rnd(sol['reaction'][i,pos,j,leg]),
                dz_mm=rnd(1000*(float(state[0])-q[2])),z_rate=rnd(rate[3]),head=rnd(b[0]),left=rnd(b[1]),right=rnd(b[2]),
                fresh_left=rnd(refreshed[1]) if refreshed is not None else '',fresh_right=rnd(refreshed[2]) if refreshed is not None else '')
            ticks.append(x)
        summary=dict(world=w,role=role,k=k,offset=offset,side=x['side'],start=rnd(base_angle),speed0=rnd(v[9+9*leg]))
        for n in (1,5,10,20,30):
            moment=ticks[n-31]
            assert moment['ms']==n*4
            for key in ('target','angle','speed','torque','z_rate','dz_mm'):
                summary[key+str(4*n)]=moment[key]
        results.append(summary)
check('response.csv',results);check('solve-ticks.csv',ticks)
print('Verified 13350 native environment steps,',len(results),'matched responses and',len(ticks),'solver records')
