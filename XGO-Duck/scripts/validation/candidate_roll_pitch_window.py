"""Change only the head pitch reference. Preserve the existing neck command and controller."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
import run_walk_speed_tracking as base
from analyze_walk_speed_tracking import ROOT,read,digest
@contextmanager
def apply_change(env,folder):
    file=ROOT/"configs/experiments/roll_pitch_window_candidate.json"
    assert digest(file)==read(ROOT/"project.json")["goal_execution"]["roll_pitch_window"]["candidate_sha256"]
    rule=read(file)
    assert digest(ROOT/'scripts/validation/candidate_roll_pitch_window.py')==rule["code"]
    plan=read(ROOT/"configs/experiments/walk_speed_route.json")
    j=plan["walking"]["joint_names"].index('head_pitch')
    assert j==6
    lo,hi=plan['environment']['joint_limits'][j]
    original=base.cmp.Composition.apply
    data=[]
    def apply(self,term,prev,k,action):
        if 628<k<=632:np.testing.assert_allclose(base.cpu(prev[:,j]),data[-1][3],atol=3e-5,rtol=0)
        original(self,term,prev,k,action)
        if not 628<=k<632:return
        # Raise the target during the voltage release interval to test measured speed and load response.
        before=base.cpu(term._processed_actions[:,j]).copy()
        mask=action.mode==base.cmp.ROLLING
        target=before[mask]+rule["offset_rad"]
        assert (target<hi).all() and (target>lo).all()
        dev=term._processed_actions.device
        idx=torch.as_tensor(mask,device=dev)
        for field in ("requested_target","projected_destination","previous_target","_processed_actions"):
            getattr(term,field)[idx,j]=torch.as_tensor(target,device=dev)
        data.append((k,mask.copy(),before,base.cpu(term._processed_actions[:,j]).copy()))
        steps,masks,prior,actual=map(np.stack,zip(*data))
        np.savez(folder/"pitch.npz",k=steps,mask=masks,before=prior,actual=actual)
        print("PITCH",k,int(mask.sum()),flush=True)
    with patch.object(base.cmp.Composition,"apply",apply):yield
    assert len(data)==4
