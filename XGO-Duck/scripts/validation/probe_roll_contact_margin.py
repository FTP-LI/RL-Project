"""Replay the actual full-route roll entries. Compare local servo outputs without feeding them back."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import fcntl,copy,torch,numpy as np
import run_roll_boundary_77 as run
from run_roll_boundary_77 import ROOT,base,read,dump,digest
STAGE='roll-contact-margin'
SPEC=ROOT/'configs/experiments/roll_contact_margin.json'
class Finished(Exception):pass
@contextmanager
def probe(env,arm,folder):
    mech=env.scene['robot'].actuators[0]
    act=mech._bam_model.actuator
    ids=mech._dof_ids.tolist()
    assert ids==list(range(6,20)),ids
    ctrl=type(act).compute_control
    torque=type(act).compute_torque
    sensor=run.ContactClock.read_contacts
    samples=[];forces=[];seq=[]
    tick=0;ms=0
    def control(self,target,pos,vel,dt):
        nonlocal tick
        tick+=1
        if tick<=80:return ctrl(self,target,pos,vel,dt)
        assert self is act and abs(dt-.004)<1e-6
        # STS3215 is element-wise. Checks at first sampled update also verify
        # all 14 isolated offsets against parallel evaluation before any physics step.
        prior=self.q_target_smooth.clone()
        def attempt(t):
            trial=copy.copy(self);trial.q_target_smooth=prior.clone()
            v=ctrl(trial,t,pos,vel,dt)
            return (trial.q_target_smooth,v,torque(trial,v,True,pos,vel))
        v=ctrl(self,target,pos,vel,dt)
        actual=(self.q_target_smooth,v,torque(self,v,True,pos,vel))
        pack=[target,pos,vel,prior,*actual,torch.ones_like(v)*self.vin*self.max_pwm]
        for sign in (-1,1):
            test=attempt(target+sign*.02)
            if tick==81:
                for j in range(14):
                    t=target.clone();t[:,j]+=sign*.02
                    alone=attempt(t)
                    for a,b,c in zip(actual,test,alone):
                        expected=a.clone();expected[:,j]=b[:,j]
                        torch.testing.assert_close(c,expected,rtol=0,atol=0)
            pack.extend(test)
        samples.append(torch.stack(pack,-1))
        return v
    def solved(self):
        nonlocal ms
        ms+=1
        cnt,normal=sensor(self)
        if ms>320:forces.append((cnt.astype('int16'),(normal/self.weight).astype('float32')))
        return cnt,normal
    observe=base.cmp.Composition.observe_base_stand
    def record(self,k,f):
        observe(self,k,f)
        if k>=617:
            seq.append([f[n].copy() for n in ('qpos','qvel','head_contact','ground_contact','angular_velocity','head_penetration_m')])
        if k==627:
            assert ms==540 and tick==135 and len(samples)==55 and len(forces)==220
            values=base.cpu(torch.stack(samples))
            assert np.isfinite(values).all()
            count,force=map(np.stack,zip(*forces))
            trace=dict(zip(('qpos','qvel','head','ground','gyro','depth'),map(np.stack,zip(*seq))))
            data=folder/'support.npz'
            np.savez_compressed(data,k=np.arange(617,628),entered=self.roll_entry,ms=np.arange(321,541),count=count,load=force,servo=values,**trace)
            dump(folder/'response.json',dict(sha256=digest(data),ticks=tick,ms=ms,fields=['target','pos','scaled_vel','prior','smooth','voltage','torque','limit','minus_smooth','minus_voltage','minus_torque','plus_smooth','plus_voltage','plus_torque'],dof_ids=ids))
            print('SAVED',folder.parent.name,k,int(self.roll_entry.sum()),values.shape,digest(data),flush=True)
            raise Finished()
    with patch.object(type(act),'compute_control',control),patch.object(run.ContactClock,'read_contacts',solved),patch.object(base.cmp.Composition,'observe_base_stand',record):
        yield
if __name__=='__main__':
    cfg=read(SPEC)
    assert cfg['code']==digest(Path(__file__)) and cfg['parent']==digest(Path(run.__file__))
    run.CFG=SPEC;run.STAGE=STAGE;run.KEY=STAGE.replace('-','_')
    run.OUT=ROOT/'records/evaluations'/STAGE
    run.adjustment=probe
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for role in base.ROLES:
            if (run.OUT/'original-b'/role/'entry/response.json').exists():continue
            try:run.main(role,['original-b'])
            except Finished:pass
