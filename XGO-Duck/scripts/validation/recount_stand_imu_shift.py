"""Hold the body and leg votes fixed. Shift only measured IMU inputs by one 20ms tick."""
from pathlib import Path
import numpy as np, json, csv, io, sys, hashlib
root=Path(__file__).resolve().parents[2]
cfg=json.loads((root/'configs/experiments/stand_imu_shift.json').read_bytes())
out=root/'records/reports/stand-imu-shift'
source=out.parent/'rise-wait-floor'
prev=out.parent/'stand-foot-batch'
def sha(p):
    data=p.read_bytes()
    if p.suffix in {'.json','.csv','.md'}:data=data.replace(b'\r\n',b'\n')
    return hashlib.sha256(data).hexdigest()
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def emit(name,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()
for file,h in cfg['sources'].items():assert sha(root/file)==h,file
roles=cfg['roles']
archive=out/'inertial.npz'
if '--export' in sys.argv:
    raw=root/'records/evaluations/rise-wait-floor'
    ledger=json.loads((raw/'collection.json').read_bytes())
    state=json.loads((root/'project.json').read_bytes())['goal_execution']['rise_wait_floor']
    assert sha(raw/'collection.json')==state['collection_sha256']
    pack=[]
    for role in roles:
        file=raw/role/'pre-roll-standing.npz'
        assert sha(file)==ledger['branches'][role]['standing_sha256']
        with np.load(file) as z:
            imu=z['actor_input'][300:451,:,:6].astype(float)
        assert imu.shape==(151,896,6) and np.isfinite(imu).all()
        g=imu[:,:,3:]
        norm=np.linalg.norm(g,axis=-1)
        assert np.all(norm>0)
        pack.append(np.stack([np.linalg.norm(imu[:,:,:3],axis=-1)<=1,
                              -g[:,:,2]>=norm*np.cos(np.deg2rad(15))]))
    np.savez_compressed(archive,roles=roles,tests=np.stack(pack),k=np.arange(400,551))
    (out/'provenance.json').write_text(json.dumps(dict(inertial_sha256=sha(archive),
        references={r:ledger['branches'][r]['standing_sha256'] for r in roles}),indent=2)+'\n',newline='\n')
assert sha(archive)==json.loads((out/'provenance.json').read_bytes())['inertial_sha256']
with np.load(archive) as z:
    assert z['roles'].tolist()==roles
    np.testing.assert_array_equal(z['k'],np.arange(400,551))
    gyro,grav=z['tests'].transpose(1,0,2,3)
with np.load(prev/'peers.npz') as z:
    assert z['roles'].tolist()==roles
    np.testing.assert_array_equal(gyro[:,1:]&grav[:,1:],z['gate'])
    ix=z['neighbors']
bench=json.loads((root/'configs/experiments/stand_foot_batch.json').read_bytes())
library=out.parent/bench['reference']/'states.npz'
assert sha(library)==bench['ref_sha']
with np.load(library) as z:
    book=z['feet'][:,52:].transpose(2,0,1,3).reshape(9000,2).all(-1)
voted=book[ix].all(-1)
three=voted[:,2:]&voted[:,1:-1]&voted[:,:-2]
with np.load(source/'conditions.npz') as z:
    assert z['arms'].tolist()==roles and z['conditions'].tolist()==['tilt','speed','height','left','right','active','joint']
    flags=z['flags'][:,-150:]
truth=(flags&27)==0
assert truth.shape==(6,150,896)
prior={r['role']:r for r in read(prev/'summary.csv') if r['rule']=='combined'}
loads={(r['role'],int(r['world']),int(r['k'])):r for r in read(source/'loads.csv')}
motion={(r['role'],int(r['world']),int(r['k'])):r for r in read(source/'motion.csv')}
decisions=read(source/'decisions.csv')
measures=[];events=[];focus=[];handoffs=[]
for mode,(dg,dt) in cfg['modes'].items():
    result=three&gyro[:,1-dg:151-dg]&grav[:,1-dt:151-dt]
    for i,role in enumerate(roles):
        a=result[i];b=truth[i]
        wrong=a&~b;lost=~a&b
        held=a.all(0);desired=b.all(0)
        row=dict(mode=mode,role=role,steps=a.size,true_eligible=int(b.sum()),false_yes=int(wrong.sum()),false_no=int(lost.sum()),
             wrong_contact=int((wrong&((flags[i]&24)!=0)).sum()),wrong_posture=int((wrong&((flags[i]&24)==0)).sum()),
             eligible_windows=int(desired.sum()),confirmed_windows=int(held.sum()),wrong_windows=int((held&~desired).sum()),
             missed_windows=int((~held&desired).sum()))
        if mode=='normal':
            for field in ('steps','true_eligible','eligible_windows','confirmed_windows','wrong_windows','missed_windows'):
                assert row[field]==int(prior[role][field])
            assert row['false_yes']==int(prior[role]['confirmed'])-int(prior[role]['correct'])
            assert row['false_no']==int(prior[role]['withheld'])
        measures.append(row)
        for t,h in np.argwhere(a!=b):
            events.append(dict(mode=mode,role=role,world=h,k=t+401,truth=int(b[t,h]),estimated=int(a[t,h]),
                vote=int(three[i,t,h]),gyro_ok=int(gyro[i,t+1-dg,h]),gravity_ok=int(grav[i,t+1-dt,h]),flags=int(flags[i,t,h])))
    for r in decisions:
        role,w,k=r['role'],int(r['world']),int(r['entry'])
        g=loads[role,w,k-dg];t=loads[role,w,k-dt]
        here=loads[role,w,k]
        assert int(here['ready'])==1
        ok=float(g['observed_speed'])<=1 and float(t['observed_tilt'])<=19
        if mode=='normal':assert ok
        handoffs.append(dict(mode=mode,role=role,world=w,k=k,gyro_k=k-dg,tilt_k=k-dt,
            speed=g['observed_speed'],tilt=t['observed_tilt'],still_allowed=int(ok)))
    for k in range(406,426):
        h=677;role='floor-b';i=roles.index(role);t=k-401
        actual=motion[role,h,k];r=loads[role,h,k];g=loads[role,h,k-dg];v=loads[role,h,k-dt]
        assert bool(gyro[i,t+1-dg,h])==(float(g['observed_speed'])<=1)
        assert bool(grav[i,t+1-dt,h])==(float(v['observed_tilt'])<=15)
        assert bool(truth[i,t,h])==(float(actual['speed_rad_s'])<=1 and float(actual['tilt_deg'])<=15 and actual['left']==actual['right']=='1')
        focus.append(dict(mode=mode,k=k,speed=actual['speed_rad_s'],sensed=g['observed_speed'],age_ms=20*(dg+int(g['gyro_lag'])),
            observed_tilt=v['observed_tilt'],left=actual['left'],right=actual['right'],left_fresh=actual['left_fresh'],
            left_bw=r['left_bw'],vote=int(three[i,t,h]),estimated=int(result[i,t,h]),truth=int(truth[i,t,h])))
assert len(handoffs)==192
for file,rows in [('summary.csv',measures),('events.csv',events),('focus.csv',focus),('entry.csv',handoffs)]:emit(file,rows)
for mode in cfg['modes']:
    print(mode,*[sum(r[field] for r in measures if r['mode']==mode) for field in ('false_yes','false_no','wrong_windows','missed_windows')],
          'entry veto',sum(1-r['still_allowed'] for r in handoffs if r['mode']==mode))
print('Verified 4 IMU timings across',truth.size,'samples, 5376 windows and 48 handoff decisions each')
