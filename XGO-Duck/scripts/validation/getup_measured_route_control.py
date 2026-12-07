"""Execute an online, load-selected rise in simulation using the observed pose and the existing joint controller."""
import numpy as np
from check_getup_early_settled_dwell import Replay
from plan_measured_getup_path import plan


class MeasuredRise:
    def __init__(self, config, path, previous):
        self.config=config
        self.path=path[:,config["addr"]].astype(np.float32)
        self.preload=previous-self.path[0]
        self.advance=0
        self.replay=Replay(config)

    @classmethod
    def from_sensors(cls, model, protocol, ctl, qpos, loads, mode, previous):
        path,receipt=plan(model,protocol,qpos,loads,mode)
        if path is None:return None,receipt
        np.testing.assert_allclose(path[0],qpos,rtol=0,atol=1e-7)
        return cls(ctl,path,previous),receipt

    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        k=175+elapsed
        if 300<=k<335 and not self.advance:
            plateau=self.path[elapsed-5:160]
            speed=abs(qvel[self.config["addr"]-1]).max()
            if abs(plateau-plateau[-1]).max()<1e-7 and speed<=.10 and min(feet)>=.10:
                self.advance=335-k
        if elapsed<20:
            nominal=self.path[elapsed]+self.preload*(1-elapsed/20)
            limits=self.config["limits"]
            return previous+np.clip(np.clip(nominal,limits[:,0],limits[:,1])-previous,-.04,.04)
        return self.replay.step(0,k,self.advance,self.path,qpos,qvel,sensed,previous,feet,head)
