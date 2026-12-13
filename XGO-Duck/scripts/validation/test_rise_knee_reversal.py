"""Check the early left knee reversal only; all other targets retain their original controller."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_standing_transfer_repeatability as parent
import capture_rise_route_replay as origin
from test_standing_left_yaw import put_all

KEY='rise_knee_reversal'
STAGE=KEY.replace('_','-')
ROOT=parent.route.ROOT
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
ROLES=(*parent.s.ROLES,'knee-reversal')
LABELS={**parent.route.reference.LABELS,ROLES[-1]:'接手后左膝提前回落'}

class KneeReversal(parent.NeckRelease):
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        sent=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        k=175+elapsed
        if self.replay.entry is None:return sent
        dt=k-self.replay.entry
        if dt<19 or dt>22:return sent
        i=self.config['names'].index('left_knee')
        prev=float(previous[i])
        proposed=float(sent[i])
        measured=float(qpos[self.config['addr'][i]])
        # The stable 404 paths start reversing at +19. Check the proposed overshoot once.
        # Continue down for four packets with the original slew, only while supported on the right.
        if dt==19:
            self.reverse=bool(proposed>measured+.02 and proposed>prev and not head and feet[1]>=.10)
        if head or feet[1]<.10:self.reverse=False
        if getattr(self,'reverse',False):
            low,high=self.config['limits'][i]
            sent[i]=np.clip(prev-.04,low,high)
            self.events.append(dict(control=k,entry=False,knees=False,skip=0,hip_rad=0.,prior=prev,original=proposed,
                measured=measured,delivered=float(sent[i]),head=bool(head),feet=list(map(float,feet))))
        return sent

def main():
    plan=parent.route.read(PLAN)
    assert plan['entry_capture']['receipt']=='records/evaluations/rise-route-replay/handoff.json'
    assert tuple(plan['standing_pair']['roles'])==ROLES
    assert plan['environment']['seed']==1257 and plan['independent_seed_reserved']==2247
    with patch.multiple(parent.s,LOCAL=origin.LOCAL,put=put_all),patch.multiple(parent,KEY=KEY,STAGE=STAGE,
         PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,NeckRelease=KneeReversal):
        parent.main()
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
