"""One change: cap only the right ankle target for the three landing commands."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
import run_walk_speed_tracking as base
from analyze_walk_speed_tracking import ROOT,digest,read

@contextmanager
def adjust(plan,arm,folder):
    cfg=ROOT/"configs/experiments/roll_landing_196_candidate.json"
    assert digest(cfg)==read(ROOT/"project.json")["goal_execution"]["roll_landing_196"]["candidate_sha256"]
    spec=read(cfg)
    assert (spec["joint"],spec["cap_rad"],spec["start"],spec["stop"])==("right_ankle",-.26,659,662)
    joint=plan["walking"]["joint_names"].index(spec["joint"])
    lo,hi=plan["environment"]["joint_limits"][joint];assert lo<spec["cap_rad"]<hi
    original=base.cmp.Composition.apply
    data=[]
    def apply(self,term,prev,k,action):
        if spec["start"]<k<=spec["stop"]:
            np.testing.assert_allclose(base.cpu(prev[:,joint]),data[-1][3],rtol=0,atol=3e-5)
        original(self,term,prev,k,action)
        if spec["start"]<=k<spec["stop"]:
            # Values nearer zero were followed by excessive ankle opening in the archived fall.
            # The cap is common to all rolling worlds and does not select an ID or alter contact scoring.
            before=base.cpu(term._processed_actions[:,joint])
            m=(action.mode==base.cmp.ROLLING)&(before>spec["cap_rad"])
            ids=torch.as_tensor(m,device=term._processed_actions.device)
            for field in ("requested_target","projected_destination","previous_target","_processed_actions"):
                getattr(term,field)[ids,joint]=spec["cap_rad"]
            data.append((k,m,before,base.cpu(term._processed_actions[:,joint])))
            steps,mask,old,new=map(np.stack,zip(*data))
            np.savez(folder/"ankle.npz",k=steps,changed=mask,prior=old,actual=new)
    with patch.object(base.cmp.Composition,"apply",apply):
        yield
    assert len(data)==3
