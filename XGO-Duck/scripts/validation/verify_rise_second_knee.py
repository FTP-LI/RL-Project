"""Verify shared decision states, single-command treatment, measured response and standing."""
from core_rise_first_hundred import sha,checked,arrays,root,np,sys,json,csv,io
import core_rise_first_hundred as reference
out=root/'records/reports/rise-second-knee'
raw=root/'records/evaluations'/out.name
cfg=json.loads((root/'configs/experiments/rise_second_knee.json').read_bytes())
old=json.loads(checked(reference.src/'receipt.json',cfg['parent_experiment']).read_bytes())
assert sha(reference.out/'joints.csv')==cfg['reference']
def export(meta,t):
    b=meta['branches'][t];loc=meta['worlds'].index(int(t))
    pre=arrays(raw/(t+'-prefix.npz'),b['prefix'])
    np.testing.assert_array_equal(pre['k'],np.arange(b['origin'],b['first']))
    seq=[]
    for a in meta['order']:
        label=t+'-'+a;r=meta['arms'][label]
        z=arrays(raw/(label+'.npz'),r['sha256']);tail=arrays(raw/(label+'-550.npz'),r['tail'])
        np.testing.assert_array_equal(z['k'],np.arange(b['first'],550))
        row={}
        for key in ['q','v','prev','head','feet','obs','loads','ages','policy','received','target','offset','motor']:
            row['start_'+key]=z[key][0]
            row['pre_'+key]=pre[key][:,loc]
            data=z[key][:,loc]
            if key in tail:data=np.concatenate([data,tail[key][None,loc]])
            row[key]=data
        row.update(sub=tail['sub'],ticks=tail['ticks'])
        seq.append(row)
    return {key:np.stack([r[key] for r in seq]) for key in seq[0]}
if '--export' in sys.argv:
    record=json.loads((raw/'results.json').read_bytes());record['traces']={}
    for tag in cfg['tags']:
        f=out/(tag+'.npz')
        np.savez_compressed(f,**export(record,tag))
        record['traces'][tag]=sha(f)
    (out/'receipt.json').write_bytes((json.dumps(record,indent=2)+'\n').encode())
meta=json.loads((out/'receipt.json').read_bytes())
assert meta['order']==cfg['order']==['baseline-a','probe-a','probe-b','baseline-b']
assert meta['simulated']==896 and meta['other_playback']==886 and meta['seed']==1257
assert not meta['learning_updates'] and not meta['hardware_io']
assert meta['physics_steps']==meta['elapsed_controls']*5 and len(meta['arms'])==16
assert cfg['reduction_rad']==.004 and meta['parent']==cfg['parent_hash']
scores=[];samples=[];ticks=[];pairs=[];response=[];count=0
def inclination(o):
    return np.degrees(np.arccos(np.clip(-o[:,5]/np.linalg.norm(o[:,3:6],axis=1),-1,1)))
def norm(x):return np.linalg.norm(x.astype(float),axis=-1)
for t in cfg['tags']:
    b=meta['branches'][t];loc=meta['worlds'].index(int(t));s=meta['snapshots'][t]
    assert s==dict(old['snapshots'][t],order=meta['order'])
    start=b['first'];entry=b['entry'];n=550-start
    assert b['origin']==s['clock'] and b['eligible']==(s['eligible'] and s['minimum']<.4)==(t!='465')
    assert entry+1==start and b['proof']['physical']['counters']==[start,5*start]
    count+=start-s['clock']+4*n
    z=arrays(out/(t+'.npz'),meta['traces'][t])
    prior=arrays(reference.src/(t+'.npz'),old['traces'][t])
    assert all(np.isfinite(x).all() for x in z.values())
    for field in ['q','v','prev','head','feet','obs','loads','ages']:
        np.testing.assert_array_equal(z['pre_'+field][0,0],prior[field][0,0])
    for key,x in z.items():
        if key.startswith('pre_') or (key.startswith('start_') and key not in ['start_target','start_received','start_motor']):
            np.testing.assert_array_equal(x,np.broadcast_to(x[0],x.shape))
    q=z['pre_q'][0];o=z['pre_obs'][0].astype(float)
    phase=np.rad2deg(abs(o[:,[9,18]]+np.array(cfg['home'],np.float32)[[3,12]]).mean(1))
    ok=(~z['pre_head'][0].astype(bool))&(z['pre_loads'][0,:,1:].min(1)>=.1)&(q[:,2]>=.11916)&(inclination(o)<=19)&(norm(o[:,:3])<=1)
    if b['eligible']:ok&=(phase>=38)|(np.arange(len(o))>=10)
    assert np.flatnonzero(ok)[0]==len(o)-1
    assert (z['pre_offset'][:,-1]==0).all() and (z['pre_offset'][:,:-1]==-1).all()
    np.testing.assert_allclose(z['pre_received'][:,-1],z['prev'][:,0],atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['prev'][:,1:],z['received'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['received'],z['target'],atol=2e-5,rtol=0)
    assert np.max(abs(z['received']-z['prev'][:,:-1]))<=.040002
    assert len({meta['arms'][t+'-'+a]['unmodified_cmd'] for a in meta['order']})==1
    for j,a in enumerate(meta['order']):
        r=meta['arms'][t+'-'+a];assert r['restore']==b['proof']
        assert r['first']==start and r['entry']==entry and r['last']==549
        np.testing.assert_array_equal(z['ticks'][j],np.repeat(np.arange(start,start+5),5))
        np.testing.assert_array_equal(z['offset'][j],np.arange(1,n+1))
        expected=z['start_target'][0].copy();base=expected[loc,12]
        prev=z['prev'][j,0,12];probe=bool(b['eligible'] and a.startswith('probe'))
        if probe:expected[loc,12]-=min(.004,max(0.,float(base)-float(prev)))
        np.testing.assert_array_equal(z['start_target'][j],expected)
        np.testing.assert_allclose(z['start_received'][j],expected,rtol=0,atol=2e-5)
        change=float(z['received'][j,0,12]-z['received'][0,0,12])
        np.testing.assert_array_equal(z['start_received'][j,:,0:12],z['start_received'][0,:,0:12])
        assert abs(change-(-.004 if probe else 0.))<=2e-6
        q=z['q'][j];v=z['v'][j];sub=z['sub'][j]
        np.testing.assert_array_equal(sub[::5,:21],q[:5])
        np.testing.assert_array_equal(sub[::5,21:41],v[:5])
        np.testing.assert_array_equal(sub[4::5,45],q[1:6,19])
        np.testing.assert_array_equal(sub[4::5,46],v[1:6,18])
        speed=norm(v[:,3:6])
        angle=np.degrees(np.arccos(np.clip(1-2*np.square(q[:,4:6].astype(float)).sum(1),-1,1)))
        lo,hi=reference.limits.T;tol=np.deg2rad(2.)
        tests=dict(tilt=angle<=15.,rate=speed<=1.,height=abs(q[:,2]-.139158)<=.02,
              left=z['feet'][j,:,0].astype(bool),right=z['feet'][j,:,1].astype(bool),
              joints=((q[:,7:]>=lo-tol)&(q[:,7:]<=hi+tol)).all(1))
        good=np.logical_and.reduce(list(tests.values()))
        bad=np.flatnonzero(~good[-150:])+401
        key=dict(tag=t,arm=a)
        scores.append(dict(**key,entry=entry,k=start,change=change,increment=float(z['received'][j,0,12]-prev),stable=150-len(bad),
            first_bad=bad[0] if len(bad) else '',last_bad=bad[-1] if len(bad) else '',**{k:int((~x[-150:]).sum()) for k,x in tests.items()}))
        for i in range(n+1):
            samples.append(dict(**key,k=start+i,ms=i*20,tilt=angle[i],speed=speed[i],height=q[i,2],head=int(z['head'][j,i]),
              left=z['loads'][j,i,1],right=z['loads'][j,i,2],knee=q[i,19],knee_speed=v[i,18],prev=z['prev'][j,i,12],good=int(good[i])))
        for i,u in enumerate(sub):
            ticks.append(dict(**key,ms=i*4,ctrl=u[41],torque=u[42],constraint=u[43],accel=u[44],q=u[19],v=u[39],
                q_next=u[45],v_next=u[46],head=u[47],left=u[48],right=u[49]))
    sc=[r['stable'] for r in scores[-4:]]
    passed=[v==150 for v in sc]
    pairs.append(dict(tag=t,base_a=sc[0],base_b=sc[3],probe_a=sc[1],probe_b=sc[2],
        gained=int(t!='465' and not any(passed[::3]) and all(passed[1:3])),
        lost=int(any(passed[::3]) and not all(passed[1:3]))))
    for x,y in [(0,3),(1,2),(0,1),(3,2)]:
        for i in range(25):
            u=z['sub'][y,i].astype(float)-z['sub'][x,i].astype(float)
            response.append(dict(tag=t,one=meta['order'][x],two=meta['order'][y],ms=(i+1)*4,
                    ctrl=u[41],torque=u[42],constraint=u[43],knee=u[45],speed=u[46],head=u[47],left=u[48],right=u[49]))
assert count==meta['elapsed_controls']
reference.out=out
for key,seq in [('scores',scores),('pairs',pairs),('motion',samples),('solver',ticks),('response',response)]:reference.emit(key,seq)
print('Verified',count,'controls, 16 restores, 400 joint samples, 2400 scored frames; gained',sum(r['gained'] for r in pairs),'lost',sum(r['lost'] for r in pairs))
