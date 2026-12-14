"""Export signed geometric height differences and original landing checks. CPU only, no dynamics."""
from trace_roll_sole_gap import ROOT,read,digest,ROLES,Sequence,STATE_FIELDS,RollLandingLatch,Soles
from roll_metrics import rotation
import numpy as np
from pathlib import Path
import mujoco as mj
out=ROOT/'records/reports/roll-sole-motion'
cfg=read(ROOT/'configs/experiments/roll_sole_motion.json')
assert digest(ROOT/cfg['source'])==cfg['source_sha256']
old=read(ROOT/cfg['source'])
node=read(ROOT/'project.json')['goal_execution'][old['source']]
for n in ('protocol','collection'):
    assert digest(ROOT/node[n])==node[n+'_sha256']==old[n+'_sha256']
plan=read(ROOT/node['protocol'])
ledger=read(ROOT/node['collection'])
rules=plan['roll_route']
soles=Soles(old)
quantum=2*np.pi/cfg['resolution']
def signed(batch):
    z=np.empty(len(batch))
    d=soles.data
    for i,q in enumerate(batch):
        d.qpos[3:]=q[3:]
        d.qpos[:3]=0
        mj.mj_normalizeQuat(soles.m,d.qpos)
        mj.mj_kinematics(soles.m,d)
        l,r=[d.xpos[b,2]+(p@d.xmat[b,6:]).min() for b,p,_,_ in soles.points]
        z[i]=(l-r)*1000
    return z
parts=[]
for role in ROLES:
    folder=ROOT/plan['record']/role
    seq=Sequence(rules)
    clock=RollLandingLatch(rules['roll']['criteria'],896)
    assert (clock.dt,clock.hold,round(clock.deadline/clock.dt))==(cfg['dt'],cfg['hold'],cfg['deadline'])
    record=[]
    for block in ledger['branches'][role]['chunks']:
        if block['last']<550 or block['first']>1050:continue
        file=folder/block['file']
        assert digest(file)==block['sha256']
        with np.load(file) as z:batch={key:z[key] for key in (*STATE_FIELDS,'control','mode','roll_phase','qpos')}
        for i,k in enumerate(batch['control']):
            if not 550<=k<=1050:continue
            state={key:batch[key][i] for key in STATE_FIELDS}
            if k==600:entered=batch['mode'][i]==1
            if k>=600:state['active']=state['active']&entered
            seq.update(k-550,state)
            np.testing.assert_array_equal(seq.phase,batch['roll_phase'][i])
            if k<600:continue
            ref=seq.roll_latch
            live=state['active']&((ref.first_ready<0)|(ref.first_ready>=k-600))
            clock.advance(dict(state,active=live))
            np.testing.assert_array_equal(clock.first_ready,ref.first_ready)
            q=batch['qpos'][i,live].astype(float)
            raw=signed(q)
            if k==600:np.testing.assert_allclose(np.abs(raw[:20]),1000*soles.measure(q[:20]),atol=1e-6,rtol=0)
            q[:,7:]=np.rint(q[:,7:]/quantum)*quantum
            rounded=signed(q)
            gap=np.zeros((896,2),np.float32)
            gap[live]=np.stack([raw,rounded],axis=1)
            assert np.array_equal(np.abs(raw)<=1,np.abs(gap[live,0])<=1)
            assert np.array_equal(np.abs(rounded)<=1,np.abs(gap[live,1])<=1)
            feet=state['foot_contact'].all(1)
            head=live&state['head_contact']&(rotation(state['head_quaternion'])[:,2,1]<-.3)&(clock.angle>np.deg2rad(20))&(clock.angle<np.deg2rad(170))
            finish=live&(np.minimum(clock.angle,clock.supported)>=clock.low)
            stable=clock.intact&(clock.angle>=clock.low)&(rotation(state['quaternion'])[:,2,2]>=clock.alignment)&(abs(state['height']-clock.nominal_height)<=clock.height_tolerance)&(np.linalg.norm(state['angular_velocity'],axis=1)<=clock.gyro_limit)
            record.append((gap,np.stack([live,feet,head,finish,stable],axis=1)))
        print(role,'through',min(1050,int(k)),flush=True)
    assert len(record)==451
    gaps,bits=map(np.stack,zip(*record))
    parts.append(dict(signed_mm=gaps,checks=bits,entered=entered,ready=ref.first_ready))
np.savez_compressed(out/'samples.npz',roles=ROLES,**{n:np.stack([item[n] for item in parts]) for n in parts[0]})
print('Verified original simulation replay and geometry on both routes')
