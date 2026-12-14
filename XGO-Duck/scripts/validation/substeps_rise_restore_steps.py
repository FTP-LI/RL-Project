"""Independent native-solver alignment. Preserve cached, solved and refreshed channels."""
from pathlib import Path
import csv,sys,numpy as np,json
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-restore-steps'
roles=['selected-first','selected-repeat']
ids=[152,176,223,297,404,428,439,677]
path=out/'solves.npz'
if '--extract' in sys.argv:
    from review_standing_transfer_repeatability import window,motor,verified,read
    key=read(root/'project.json')['goal_execution']['rise_restore_steps']
    coll=verified(root/key['collection'],key['collection_sha256']);meta=read(coll)
    data=[]
    for role in roles:
        f=coll.parent/role;b=meta['branches'][role]
        with np.load(verified(f/'substeps.npz',b['substeps'])) as z:d=dict(z)
        np.testing.assert_array_equal(d.pop('ids'),ids)
        a=window(f,b,176,220)
        for field in ['qvel','qpos']:
            np.testing.assert_array_equal(d['begin_'+field][1:],a[field][:,ids])
        sent,_=motor(f,b)
        np.testing.assert_array_equal(d['target'][::5],sent[75:120,ids])
        d['flags']=a['original_feet'][:,ids]
        with np.load(verified(f/'endpoint-contact.npz',b['contact_sha256'])) as z:
            d['fresh']=z['fresh'][176:221,ids,2:4]
        data.append(d)
    np.savez_compressed(path,ids=ids,**{k:np.stack([a[k] for a in data]) for k in data[0]})
with np.load(path) as z:data=dict(z)
np.testing.assert_array_equal(data.pop('ids'),ids)
for k,v in data.items():
    assert np.isfinite(v).all() and v.shape[:3]==(2,(46 if k.startswith('begin_') else 45 if k in ('flags','fresh') else 225),8),k
for k in ['qpos','qvel','qacc_warmstart','ctrl']:
    np.testing.assert_array_equal(*data['begin_'+k][:,0])
    np.testing.assert_array_equal(*data['pre_'+k][:,0])
    if k in ('qpos','qvel'):
        np.testing.assert_array_equal(data['post_'+k][:,:-1],data['pre_'+k][:,1:])
        np.testing.assert_array_equal(data['post_'+k][:,4::5],data['begin_'+k][:,1:])
assert np.all(data['target']==np.repeat(data['target'][:,::5],5,axis=1))
np.testing.assert_array_equal(*data['qfrc_actuator'][:,0])
np.testing.assert_array_equal(*data['qfrc_smooth'][:,0])
def delta(k):
    x,y=data[k].astype(float);return abs(x-y)
def first(diff):
    times=np.flatnonzero(diff)
    return int(times[0]) if len(times) else None
def stamp(diff,period=4):
    t=first(diff);return (t+1)*period if t is not None else ''
rows=[];trace=[]
for j,w in enumerate(ids):
    def mx(k,sl=slice(None)):return delta(k)[:,j,sl].max(-1)
    av=mx('post_qvel',slice(3,6))
    ac=mx('qfrc_actuator',slice(6,None))
    ct=mx('qfrc_constraint',slice(3,6))
    u=mx('target')
    fa,fb=data['post_bw'][:,:,j,2:]
    ra,rb=data['begin_bw'][:,1:,j,2:]
    lost=(fa>=.10)!=(fb>=.10)
    cross=(ra>=.10)!=(rb>=.10)
    contact=delta('flags')[:,j]>0
    fresh=delta('fresh')[:,j]>0
    r=dict(world=w,target_ms=stamp(u>0),constraint_ms=stamp(mx('qfrc_constraint')>0),
           velocity_ms=stamp(mx('post_qvel')>0),body_ms=stamp(av>2e-5),actuator_ms=stamp(ac>0),
           body4=av[0],body20=av[4],peak_body=av.max(),peak_ms=4*(1+int(av.argmax())))
    for foot,side in enumerate(['left','right']):
        for label,x,dt in [('solve',lost,4),('refresh',cross,20),('cached',contact,20),('fresh',fresh,20)]:
            r[side+'_'+label+'_ms']=stamp(x[:,foot],dt)
    rows.append(r)
    for t in range(225):
        d=dict(world=w,ms=4*(t+1),step=176+t//5,substep=t%5+1,target_diff=u[t],
               constraint_rot_diff=ct[t],actuator_diff=ac[t],body_diff=av[t],
               left_a=fa[t,0],left_b=fb[t,0],right_a=fa[t,1],right_b=fb[t,1])
        for field in ['flags','fresh','begin_bw']:
            for i,side in enumerate(['left','right']):
                for z,group in enumerate(['a','b']):
                    d[field+'_'+side+'_'+group]=data[field][z,t//5+int(field=='begin_bw'),j,i-2] if (t+1)%5==0 else ''
        trace.append(d)
    print(r)
for name,values in [('onsets.csv',rows),('ticks.csv',trace)]:
    dest=out/name
    if '--extract' in sys.argv:
        with dest.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator='\n');writer.writeheader();writer.writerows(values)
    with dest.open() as f:src=list(csv.DictReader(f))
    assert len(src)==len(values)
    for r,d in zip(src,values):
        for key,x in d.items():
            if x=='':assert r[key]==''
            elif isinstance(x,(bool,np.bool_)):assert r[key]==str(x)
            else:assert np.isclose(float(r[key]),float(x),atol=1e-12,rtol=1e-6)
print('Verified 2 repeats x 225 native substeps x 8 worlds, cached and refreshed endpoints')
