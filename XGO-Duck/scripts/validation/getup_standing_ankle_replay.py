"""Rebuild the learned standing target with the existing supported ankle correction."""
import numpy as np
from check_getup_early_settled_dwell import Replay

class StandingAnkleReplay(Replay):
    def step(self,w,k,advance,path,q,v,sensed,prev,feet,head):
        original=super().step(w,k,advance,path,q,v,sensed,prev,feet,head)
        if self.entry is None:return original
        clock=k+advance
        packet=self.law.measure(w,clock,q,v,feet)
        ankle=self.law.indices
        delta=np.asarray(packet["offset_rad"],np.float32)
        if not np.any(delta):return original
        limits=self.r["limits"]
        def deliver(target):
            return prev+np.clip(np.clip(target,limits[:,0],limits[:,1])-prev,-.04,.04)
        goal=path[min(clock-175,len(path)-1)].copy()+self.integral
        goal[ankle]-=delta
        held=deliver(goal)
        policy=self.r["stand"]+self.history
        alpha=min(1.,(k-self.entry+1)/self.r["gate"]["blend_controls"])
        np.testing.assert_allclose(deliver(held+alpha*(policy-held)),original,atol=2e-6,rtol=0)
        policy[ankle]-=delta
        return deliver(held+alpha*(policy-held))
