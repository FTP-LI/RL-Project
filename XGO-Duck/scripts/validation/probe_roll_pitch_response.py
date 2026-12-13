"""Local actuator sensitivity at identical input state, without affecting physical integration."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import sys,copy,fcntl
import numpy as np
import torch
import run_roll_boundary_77 as run
from run_roll_boundary_77 import ROOT,base,digest,read,dump
STAGE="roll-pitch-response"
class Stop(Exception):pass
cache={}
@contextmanager
def sample(env,arm,folder):
    b=env.scene["robot"].actuators[0];act=b._bam_model.actuator
    j=b._dof_ids.tolist().index(12)
    assert j==6
    print("ACTUATOR",type(act).__module__,type(act).__name__,j,flush=True)
    control=type(act).compute_control
    original_torque=type(act).compute_torque
    results=[];count=0
    def measure(self,target,pos,vel,dt):
        nonlocal count
        count+=1
        if not 101<=count<=160:return control(self,target,pos,vel,dt)
        # Clones share read-only parameters. Each estimator starts from the actual pre-call state.
        test=copy.copy(self)
        if hasattr(self,"q_target_smooth"):test.q_target_smooth=self.q_target_smooth.clone()
        other=target.clone();other[:,j]+=.02
        v=control(self,target,pos,vel,dt)
        vo=control(test,other,pos,vel,dt)
        tau=original_torque(self,v,True,pos,vel);tauo=original_torque(test,vo,True,pos,vel)
        def select(t):return t[:,j].clone()
        smooth=getattr(self,'q_target_smooth',target)
        smooth_o=getattr(test,'q_target_smooth',other)
        vals=list(map(select,[target,pos,vel,smooth,smooth_o,v,vo,tau,tauo]))
        if hasattr(self,"max_pwm"):
            vals.append(select(torch.ones_like(v)*self.vin*self.max_pwm))
        else:vals.append(torch.zeros_like(vals[0]))
        results.append(torch.stack(vals,dim=-1))
        return v
    cache.update(folder=folder,act=act,results=results)
    with patch.object(type(act),'compute_control',measure):yield

def capture(role):
    orig=base.cmp.Composition.observe_roll
    def finish(self,k,f):
        orig(self,k,f)
        if k==632:
            folder,act,results=cache["folder"],cache["act"],cache["results"]
            count=100+len(results);assert count==160,count
            x=base.cpu(torch.stack(results))
            assert np.isfinite(x).all()
            d=folder/"response.npz"
            np.savez_compressed(d,data=x,entered=self.roll_entry)
            dump(folder/"sample.json",dict(sha256=digest(d),samples=count,component=type(act).__module__+'.'+type(act).__name__,dof=12,columns=['target','position','scaled_velocity','smooth','smooth_offset','voltage','voltage_offset','torque','torque_offset','limit']))
            print("RESPONSE",x.shape,digest(d),flush=True)
            raise Stop()
    with patch.object(base.cmp.Composition,'observe_roll',finish):
        run.main(role,["original-b"])
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.OUT=ROOT/"records/evaluations"/STAGE/'motor'
        run.adjustment=sample
        try:capture(sys.argv[1])
        except Stop:pass
