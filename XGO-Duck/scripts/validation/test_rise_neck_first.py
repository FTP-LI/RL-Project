"""Check the first neck pitch command only; all other targets retain their original controller."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_standing_transfer_repeatability as parent
import capture_rise_route_replay as origin
from test_standing_left_yaw import put_all

KEY='rise_neck_first'
STAGE=KEY.replace('_','-')
ROOT=parent.route.ROOT
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
ROLES=(*parent.s.ROLES,'neck-first')
LABELS={**parent.route.reference.LABELS,ROLES[-1]:'站立接手第一拍颈部回升'}

class NeckFirst(parent.NeckRelease):
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        sent=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        k=175+elapsed
        if k!=self.replay.entry:return sent
        i=self.config['names'].index('neck_pitch')
        prev=float(previous[i])
        low,high=map(float,self.config['limits'][i])
        proposed=float(sent[i])
        # The two stable reference cases both used the full existing slew on the first lift.
        # Preserve support checks and the lower-stop rule. Do not override a downward command.
        if not head and min(feet)>=.10 and abs(prev-low)<1e-5 and proposed>prev+1e-5 and proposed<prev+.04-1e-5:
            sent[i]=np.clip(prev+.04,low,high)
            self.events.append(dict(control=k,entry=False,knees=False,skip=0,hip_rad=0.,prior=prev,original=proposed,
                                    delivered=float(sent[i]),head=bool(head),feet=list(map(float,feet))))
        return sent

def main():
    plan=parent.route.read(PLAN)
    assert plan['entry_capture']['receipt']=='records/evaluations/rise-route-replay/handoff.json'
    assert tuple(plan['standing_pair']['roles'])==ROLES
    assert plan['environment']['seed']==1257 and plan['independent_seed_reserved']==2247
    with patch.multiple(parent.s,LOCAL=origin.LOCAL,put=put_all),patch.multiple(parent,KEY=KEY,STAGE=STAGE,
         PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,NeckRelease=NeckFirst):
        parent.main()
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
