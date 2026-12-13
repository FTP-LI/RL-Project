"""Paired mirrored ankle target correction. Preserve all route decisions and contact rules."""
import sys,fcntl
from contextlib import contextmanager
from unittest.mock import patch
import torch
import numpy as np
import run_roll_boundary_77 as run
from run_roll_boundary_77 import ROOT,Path,digest,read,base
STAGE="roll-ankle-support"
SPEC=ROOT/"configs/experiments/roll_ankle_support.json"
@contextmanager
def adjust(env,arm,folder):
    if arm.startswith("original-"):
        yield
        return
    cfg=read(SPEC)
    assert digest(Path(__file__))==cfg["code"]
    p=read(ROOT/"configs/experiments/walk_speed_route.json")
    assert p["walking"]["joint_names"][4::9]==["left_ankle","right_ankle"]
    apply0=base.cmp.Composition.apply
    delivered=[]
    def apply(self,term,prev,k,action):
        if k==640:
            np.testing.assert_allclose(base.cpu(prev[:,[4,13]]),delivered[0],rtol=0,atol=3e-5)
        apply0(self,term,prev,k,action)
        if k!=639:return
        # The target set at 639 is read at the end of step 640. Preserve the left/right bias.
        j=[4,13]
        prior=base.cpu(term._processed_actions[:,j]).copy()
        pair=(prior[:,0]-prior[:,1])/2
        delta=np.where(action.mode==base.cmp.ROLLING,np.clip(cfg["floor"]-pair,0,cfg["cap"]),0)
        after=prior+np.stack([delta,-delta],1)
        for i,idx in enumerate(j):
            lo,hi=p["environment"]["joint_limits"][idx]
            mask=delta>0
            assert mask.any() and ((lo<=after[mask,i])&(after[mask,i]<=hi)).all()
            dev=term._processed_actions.device
            selected=torch.as_tensor(mask,device=dev)
            for field in ("requested_target","projected_destination","previous_target","_processed_actions"):
                getattr(term,field)[selected,idx]=torch.as_tensor(after[mask,i],device=dev)
        actual=base.cpu(term._processed_actions[:,j]).copy()
        np.testing.assert_array_equal(actual,after)
        delivered.append(actual)
        np.savez(folder/"ankle.npz",prior=prior,actual=actual,delta=delta,roll=action.mode==base.cmp.ROLLING)
        print("ANKLE",arm,int((delta>0).sum()),float(delta.max()),flush=True)
    with patch.object(base.cmp.Composition,"apply",apply):
        yield
    assert len(delivered)==1
if __name__=="__main__":
    cfg=read(SPEC)
    assert digest(Path(run.__file__))==cfg['parent']
    assert digest(ROOT/"records/reports/roll-boundary-77/decision.json")==cfg['prior']
    run.CFG=SPEC;run.STAGE=STAGE;run.KEY=STAGE.replace("-","_")
    run.OUT=ROOT/"records/evaluations"/STAGE
    run.adjustment=adjust
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.main(sys.argv[1],sys.argv[2:])
