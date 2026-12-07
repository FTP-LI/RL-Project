"""Causal sagittal change of COM bearing relative to the loaded right foot since handoff."""
import mujoco
import numpy as np


class StandingFootBearing:
    def __init__(self,model):
        self.model=model
        self.data=mujoco.MjData(model)
        self.root=model.body("robot/trunk_base").id
        self.foot=model.geom("robot/right_foot_collision").id
        self.initial={}

    def read(self,world,step,first,qpos):
        d=self.data
        d.qpos[:]=qpos
        mujoco.mj_kinematics(self.model,d)
        mujoco.mj_comPos(self.model,d)
        forward=d.xmat[self.root].reshape(3,3)[:2,0].copy()
        forward/=max(np.linalg.norm(forward),1e-9)
        delta=d.subtree_com[self.root]-d.geom_xpos[self.foot]
        angle=float(np.arctan2(delta[:2]@forward,max(delta[2],.001)))
        if step==first:self.initial[world]=angle
        reference=self.initial[world]
        # Correct only further forward travel. Use the existing 0.04 rad command budget.
        return angle,reference,-min(.04,max(0.,angle-reference))
