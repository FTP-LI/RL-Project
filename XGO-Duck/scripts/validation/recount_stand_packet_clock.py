"""Offline only. Test timestamp alignment with a fixed transmission delay and known inertial state."""
from pathlib import Path
import numpy as np, csv, hashlib, json, sys, struct
from decode_stand_state_packet import decode,audit,U32
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-packet-clock'
cfg=json.loads((base/'configs/experiments/stand_packet_clock.json').read_bytes())
for p,h in cfg['files'].items():
    raw=(base/p).read_bytes()
    assert hashlib.sha256(raw if p.endswith('.npz') else raw.replace(b'\r\n',b'\n')).hexdigest()==h,p
def rows(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
def save(name,data):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=data[0],lineterminator='\n')
            w.writeheader();w.writerows(data)
    for a,b in zip(rows(name),data,strict=True):
        for k,v in b.items():
            if isinstance(v,float):assert abs(float(a[k])-v)<1e-6
            else:assert str(v)==a[k]
source=json.loads((out.parent/'board-support-audit/source-map.json').read_bytes())
wire=struct.Struct(source['wire_format'])
assert wire.size==240 and cfg['host_ms']==4
scale=json.loads((base/'configs/experiments/stand_servo_resolution.json').read_bytes())['M_N']
gapstep=2*np.pi/scale
with np.load(out.parent/'rise-turn-at-428/turn.npz') as z:q=z['q'];v=z['v']
with np.load(out.parent/'rise-contact-refresh/mesh.npz') as z:verts=z['vertices']
timeline=rows('../stand-contact-timing/timing.csv')
times=np.arange(5,440,5)
assert len(timeline)==783
def flat(a):return a.reshape(783,-1)
target=flat(q[:,:,times,:]).astype(float)
joint=flat(q[:,:,times-1,7:]).astype(float)
desired=np.rint(joint/gapstep)*gapstep
def predict(old,omega,ms):
    a=old/np.linalg.norm(old,axis=1,keepdims=True)
    delta=omega*(ms/1000.)
    half=np.linalg.norm(delta,axis=1,keepdims=True)/2
    b=.5*np.sinc(half/np.pi)*delta
    return np.column_stack([a[:,:1]*np.cos(half)-(a[:,1:]*b).sum(1,keepdims=True),
        a[:,:1]*b+np.cos(half)*a[:,1:]+np.cross(a[:,1:],b)])
states=[];timesets=[];wraps=0
for age in cfg['ages_ms']:
    lag=age//4+1
    assert 4*lag==age+4 and min(times)>=lag
    decoded=[];pairs=[]
    for i,(r,angles) in enumerate(zip(timeline,desired,strict=True)):
        j=i%87
        assert int(r['k'])==343+j
        if not j:prev=host=None
        # Near rollover. Accelerometer, gyroscope and velocity fields are placeholders.
        stamp=(U32-44000+20000*j)&U32
        imu=(stamp-age*1000)&U32
        ordered=dict(zip(source['policy_ids'],np.degrees(angles)))
        blob=wire.pack(b'DQS1',1,1,0x7fff,j,stamp,imu,j,0,20000,*([0]*10),
                       *[ordered.get(x,0.) for x in source['motor_ids']],*([0.]*30))
        item=decode(blob);received=.020*j+.004
        assert not audit(item,received,prev,host)
        diff=(item.sample_us-item.imu_us)&U32
        assert diff==age*1000 and item.seq==j
        if prev and item.sample_us<prev.sample_us:wraps+=1
        decoded.append(item.angles);pairs.append((item.sample_us,item.imu_us,diff//1000))
        prev,host=item,received
    np.testing.assert_allclose(decoded,desired,atol=2e-7,rtol=0)
    old=flat(q[:,:,times-lag,3:7]).astype(float)
    omega=flat(v[:,:,times-lag,3:6]).astype(float)
    for dt in [0,4,pairs[0][2]+4]:
        x=target.copy();x[:,7:]=decoded;x[:,3:7]=predict(old,omega,dt);states.append(x)
    timesets.append(pairs)
assert wraps==36
file=out/'projections.npz'
if '--geometry' in sys.argv:
    import mujoco as mj
    model=base/'records/evaluations/rise-head-free-streak/selected-first/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_sha256']
    m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m);g=m.geom('robot/head_collision').id
    mats=[]
    for group in [target]+states:
        for x in group:
            d.qpos[:]=x
            mj.mj_normalizeQuat(m,d.qpos);mj.mj_fwdPosition(m,d)
            mats.append(np.r_[d.geom_xpos[g,2],d.geom_xmat[g,6:]])
    np.savez_compressed(file,mat=np.array(mats).reshape(13,783,4),states=states)
with np.load(file) as z:
    np.testing.assert_allclose(z['states'],states,atol=1e-12,rtol=0)
    mat=z['mat']
np.testing.assert_allclose(np.linalg.norm(mat[:,:,1:],axis=2),1.,atol=1e-9)
gap=1e6*(mat[:,:,0]+np.array([(verts@n).min() for n in mat[:,:,1:].reshape(-1,3)]).reshape(13,783))
np.testing.assert_allclose(gap[0],[float(x['ideal']) for x in timeline],atol=1e-7)
truth=np.array([int(x['contact']) for x in timeline],bool)
np.testing.assert_array_equal(gap[0]<0,truth)
series=[];summary=[]
for i,age in enumerate(cfg['ages_ms']):
    group=gap[1+i*3:4+i*3]
    if age==0:np.testing.assert_array_equal(group[1],group[2])
    split=(group.min(0)<0)&(group.max(0)>=0)
    for j,r in enumerate(timeline):
        a,b,dt=timesets[i][j]
        series.append(dict(age_ms=dt,role=r['role'],world=r['world'],k=r['k'],sample_us=a,imu_us=b,
            contact=int(truth[j]),through_entry=r['through_entry'],entry=r['entry'],ideal=gap[0,j],
            stale=group[0,j],packet=group[1,j],imu=group[2,j],split=int(split[j])))
    for tag in ['all','through_entry','entry']:
        mask=np.ones(783,bool) if tag=='all' else np.array([int(r[tag]) for r in timeline],bool)
        for k,name in enumerate(['stale','packet','imu','agree']):
            test=group[k%3]<0
            f=mask&~split if k==3 else mask
            summary.append(dict(age_ms=age,scope=tag,method=name,total=int(mask.sum()),tested=int(f.sum()),
                uncertain=int((mask&~f).sum()),contact=int((truth&f).sum()),missed=int((f&truth&~test).sum()),
                extra=int((f&~truth&test).sum())))
save('clock.csv',series);save('summary.csv',summary)
print('Checked',len(series),'synthetic packets,',wraps,'clock rollovers,',len(states)*783,'projections and',len(summary),'counts')
