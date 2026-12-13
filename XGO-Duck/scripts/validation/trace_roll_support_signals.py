"""Offline comparison only. Never use alternate readouts to command a robot."""
from analyze_walk_speed_tracking import ROOT,ROLES,read,digest,table
from roll_stand_walk_sequence import Sequence,STATE_FIELDS,ROLL
from roll_landing_latch import RollLandingLatch
from roll_metrics import rotation
import numpy as np
OUT=ROOT/'records/reports/roll-support-signals'

def main():
    cfg=read(ROOT/'configs/experiments/roll_support_signals.json')
    node=read(ROOT/'project.json')['goal_execution'][cfg['source']]
    for field in ('protocol','collection'):
        assert digest(ROOT/node[field])==cfg[field+'_sha256']==node[field+'_sha256']
    plan=read(ROOT/node['protocol']);meta=read(ROOT/node['collection'])
    rules=plan['roll_route'];criteria=rules['roll']['criteria']
    assert rules['initial_stand_controls']==50 and rules['roll_controls']==450
    out=[];stats=[];curves=[];examples=[]
    for role in ROLES:
        base=ROOT/plan['record']/role
        seq=Sequence(rules)
        m={key:RollLandingLatch(criteria,896) for key in ['copy','ground','feet','head','height']}
        imu=np.full(896,-1);hold=np.zeros(896,int);valid=np.ones(896,bool)
        for chunk in meta['branches'][role]['chunks']:
            if chunk['last']<550 or chunk['first']>1050:continue
            path=base/chunk['file'];assert digest(path)==chunk['sha256']
            with np.load(path) as f:t={key:f[key] for key in (*STATE_FIELDS,'control','mode','roll_phase')}
            for i,k in enumerate(t['control']):
                if not 550<=k<=1050:continue
                state={key:t[key][i] for key in STATE_FIELDS}
                if k==600:entered=t['mode'][i]==1
                if k>=600:state['active']=state['active']&entered
                seq.update(k-550,state)
                np.testing.assert_array_equal(seq.phase,t['roll_phase'][i])
                if k<600:continue
                if k==600:
                    joined=seq.phase==ROLL
                    np.testing.assert_array_equal(joined,entered)
                original=seq.roll_latch
                n=k-600
                visible=joined&((original.first_ready<0)|(original.first_ready>=n))
                sample=dict(state,active=state['active']&visible)
                for key,probe in m.items():
                    x=sample.copy()
                    if key in ['ground','feet','head']:
                        field='foot_contact' if key=='feet' else key+'_contact'
                        x[field]=np.ones_like(x[field])
                    if key=='height':x['height']=np.full_like(sample['height'],probe.nominal_height)
                    probe.advance(x)
                np.testing.assert_array_equal(m['copy'].first_ready,original.first_ready)
                ref=m['copy']
                # Upper-information IMU proxy uses ideal gravity and angular rate.
                # The unwrapped pitch from the archived quaternion is invariant to global yaw.
                valid&=(ref.angle>=-ref.reverse)&(ref.angle<=ref.high)&visible
                ok=valid&(ref.angle>=ref.low)&(rotation(state['quaternion'])[:,2,2]>=ref.alignment)
                ok&=np.linalg.norm(state['angular_velocity'],axis=-1)<=ref.gyro_limit
                hold=np.where(ok,hold+1,0)
                if (n-ref.hold)*ref.dt<=ref.deadline+1e-8:imu[(imu<0)&(hold>=ref.hold)]=n
                if role==ROLES[0] and n<=171:
                    for w in (893,1):
                        examples.append(dict(world=w,k=int(k),dt=n,angle=np.rad2deg(ref.angle[w]),effective=np.rad2deg(min(ref.angle[w],ref.supported[w])),
                            ground=int(state['ground_contact'][w]),head=int(state['head_contact'][w]),left=int(state['foot_contact'][w,0]),
                            right=int(state['foot_contact'][w,1]),reference_hold=int(ref.dwell[w]),inertial_hold=int(hold[w]),
                            reference_ready=int(ref.first_ready[w]),inertial_ready=int(imu[w])))
                curves.append(dict(role=role,k=int(k),reference=int((ref.first_ready>=0).sum()),imu=int((imu>=0).sum()),
                    **{name:int((obj.first_ready>=0).sum()) for name,obj in m.items() if name!='copy'}))
        reference=m['copy'].first_ready
        for name in cfg['methods']:
            test=imu if name=='imu' else m[name].first_ready
            counts=dict(same=0,early=0,extra=0,absent=0,neither=0)
            for w in np.flatnonzero(joined):
                a=int(reference[w]);b=int(test[w])
                assert a<0 or b<=a
                verdict=('neither' if b<0 else 'extra') if a<0 else ('absent' if b<0 else 'early' if b<a else 'same')
                counts[verdict]+=1
                out.append(dict(role=role,method=name,world=int(w),reference=a,test=b,verdict=verdict))
            stats.append(dict(role=role,method=name,entered=int(joined.sum()),**counts))
            print(stats[-1])
    table(OUT/'examples.csv',examples)
    table(OUT/'worlds.csv',out);table(OUT/'summary.csv',stats);table(OUT/'curves.csv',curves)
if __name__=='__main__':main()
