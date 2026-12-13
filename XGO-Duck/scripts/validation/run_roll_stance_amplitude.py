"""Log whole-batch solved loads with the existing recorder. No scoring or clock changes."""
import sys,fcntl
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
import run_roll_boundary_77 as run
from run_roll_boundary_77 import ROOT,Path,digest,read,base
STAGE="roll-stance-amplitude"
SPEC=ROOT/"configs/experiments/roll_stance_amplitude.json"
@contextmanager
def adjust(env,arm,folder):
    record=run.ContactClock.read_contacts
    pulses=[];tick=0
    def observe(self):
        nonlocal tick
        counts,normal=record(self)
        tick+=1
        if 400<tick<=940:
            pulses.append((counts.astype(np.int16),(normal/self.weight).astype(np.float32)))
        if tick==940:
            counts0,force=map(np.stack,zip(*pulses))
            assert counts0.shape==force.shape==(540,896,4)
            np.savez_compressed(folder/"support.npz",counts=counts0,force=force,ms=np.arange(401,941))
            print("SUPPORT",arm,tick,digest(folder/"support.npz"),flush=True)
        return counts,normal
    with patch.object(run.ContactClock,"read_contacts",observe):
        if arm.startswith("original-"):
            yield
        else:
            from candidate_roll_stance_amplitude import apply_change
            with apply_change(env,folder):yield
    assert tick==1600
if __name__=="__main__":
    cfg=read(SPEC)
    assert digest(Path(run.__file__))==cfg["parent"] and digest(Path(__file__))==cfg["code"]
    assert digest(ROOT/"records/reports/roll-hip-amplitude/decision.json")==cfg["prior"]
    run.CFG=SPEC;run.STAGE=STAGE;run.KEY=STAGE.replace("-","_")
    run.OUT=ROOT/"records/evaluations"/STAGE
    run.adjustment=adjust
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.main(sys.argv[1],sys.argv[2:])
