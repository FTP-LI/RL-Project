"""Replace only the two hip yaw requests with the existing path-side targets during handoff."""
import numpy as np
from check_getup_early_settled_dwell import Replay

class StandingYawReplay(Replay):
    def step(self,w,k,advance,path,q,v,sensed,prev,feet,head):
        sent=super().step(w,k,advance,path,q,v,sensed,prev,feet,head)
        if self.entry is not None:
            yaw=[self.r["names"].index(side+"_hip_yaw") for side in ("left","right")]
            nominal=path[min(k+advance-175,len(path)-1),yaw]+self.integral[yaw]
            limits=self.r["limits"][yaw]
            sent[yaw]=prev[yaw]+np.clip(np.clip(nominal,limits[:,0],limits[:,1])-prev[yaw],-.04,.04)
        return sent
