"""Capture exact policy inputs and targets for offline adapter comparisons. Diagnostic only."""
import numpy as np
import fcntl,torch
from pathlib import Path
from unittest.mock import patch
import run_roll_boundary_77 as run
from run_roll_boundary_77 import base,ROOT,read,digest
folder=ROOT/"records/reports/offline-slot-rehearsal"
watch=[77,196,775]
class End(Exception):pass
def main():
    obs=[];actions=[];applied=[];frames=[]
    action=base.cmp.Composition.action;orig=base.cmp.Composition.observe_roll
    def collect(self,k,sensed,prev):
        row=action(self,k,sensed,prev)
        assert np.all(row.mode[watch]==base.cmp.ROLLING)
        obs.append(np.asarray(row.actor_input)[watch].copy())
        actions.append(base.cpu(row.raw)[watch])
        return row
    orig_apply=base.cmp.Composition.apply
    def apply(self,term,prev,k,row):
        if k>600:applied.append(base.cpu(prev)[watch])
        orig_apply(self,term,prev,k,row)
    run.OUT=ROOT/'records/evaluations/offline-slot-rehearsal'
    assert not (run.OUT/'original-a').exists()
    with patch.object(base.cmp.Composition,"action",collect),patch.object(base.cmp.Composition,"apply",apply):
        # The collector stores only 70 actor inputs. The controller still applies its own safety checks.
        def post(self,k,f):
            orig(self,k,f)
            frames.append({key:f[key][watch].copy() for key in ("qpos","qvel","angular_velocity")})
            if k==670:raise End()
        with patch.object(base.cmp.Composition,"observe_roll",post):
            try:run.main("selected-first",["original-a"])
            except End:pass
    assert len(obs)==70 and len(applied)==69
    x,y,z=map(np.stack,[obs,actions,applied])
    assert x.shape==(70,3,61) and y.shape==(70,3,14)
    np.testing.assert_array_equal(x[1:,:,34:48],y[:-1])
    np.savez_compressed(folder/'actor.npz',x=x,y=y,applied=z,world=watch,**{k:np.stack([r[k] for r in frames]) for k in frames[0]})
    print("EXACT",digest(folder/'actor.npz'),flush=True)
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
