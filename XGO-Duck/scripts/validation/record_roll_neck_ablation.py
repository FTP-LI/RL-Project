"""Remove the archived neck offset and measure force on the same restored 896-world roll entry."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import record_roll_midturn_forces as audit

STAGE="roll-midturn-neck-ablation-resume"
ARM="zero-neck-offset"

def main():
    replay=audit.replay
    base=replay.composition.Composition
    packets=[]
    class NoNeckOffset(base):
        def __init__(self,spec,actors,device):
            rule=spec["neck_test"]
            assert (rule["first"],rule["stop"],rule["offset_rad"])==(627,632,.02)
            rule["offset_rad"]=0.
            self.neck=spec["walking"]["joint_names"].index("neck_pitch")
            self.limits=spec["environment"]["joint_limits"][self.neck]
            super().__init__(spec,actors,device)
        def apply(self,term,previous,control,action):
            if 628<=control<=632:
                np.testing.assert_allclose(previous[:,self.neck].cpu().numpy()[self.mask],self.destination,atol=3e-5,rtol=0)
            super().apply(term,previous,control,action)
            if 627<=control<632:
                self.mask=action.mode==replay.composition.ROLLING
                values=term._processed_actions[:,self.neck].cpu().numpy()[self.mask]
                self.destination=np.clip(values,*self.limits)
                alternative=np.clip(values+.02,*self.limits)
                packets.append((control,self.mask.copy(),self.destination.copy(),alternative.copy()))
    with patch.object(audit,"STAGE",STAGE),patch.object(replay.composition,"Composition",NoNeckOffset):
        audit.main(ARM)
    folder=replay.ROOT/"records/evaluations"/STAGE/"selected-repeat"/ARM
    assert [k for k,*_ in packets]==list(range(627,632))
    replay.route.write(folder/"neck-delivery.json",dict(
        controls=[dict(control=k,rolling=int(mask.sum()),different=int((abs(actual-expected)>3e-5).sum()),
                       mean_difference_rad=float((actual-expected).mean())) for k,mask,actual,expected in packets]))
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
