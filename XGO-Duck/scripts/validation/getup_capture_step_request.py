"""Briefly request forward motion from the existing standing actor on an imminent front-edge crossing."""
import mujoco
import numpy as np
from getup_value_bootstrap import td
from getup_forward_support_feedback import ForwardSupportFeedback


class CaptureStepRequest:
    def __init__(self, config):
        self.kin=ForwardSupportFeedback(config["model"],config["addr"],config["names"])
        self.base_actor=config["actor"]
        self.forward_actor=self.base_actor
        self.record_inputs=False
        self.inputs=[];self.outputs=[]
        self.support_samples=0
        self.armed_at=None
        self.crossings=0
        self.start=None
        self.stopped=False
        self.active=False

    def observe(self,k,loads,height,tilt):
        stable=loads[0]<=.01 and min(loads[1:])>=.10 and abs(height-.139158)<=.02 and tilt<=15
        self.support_samples=self.support_samples+1 if stable else 0
        if self.armed_at is None and self.support_samples>=5:self.armed_at=k
        if self.start is not None and loads[0]>.01:self.stopped=True

    def request(self,k,pose,vel,loads,standing):
        self.active=False
        if self.armed_at is None:return False
        if self.start is None and k-self.armed_at<=50:
            d=self.kin.data;m=self.kin.model;d.qpos[:]=pose;d.qvel[:]=vel
            mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            f=d.xmat[self.kin.root].reshape(3,3)[:2,0].copy();f/=np.linalg.norm(f)
            speed=d.subtree_linvel[self.kin.root,:2]@f
            points=[]
            for force,verts,g in zip(loads[1:],self.kin.vertices,self.kin.geoms):
                if force<.01:continue
                cloud=verts@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                points.extend(cloud[cloud[:,2]<=.001,:2]@f)
            cross=bool(points and speed>0 and loads[0]<=.01 and
                       d.subtree_com[self.kin.root,:2]@f+.30*speed-max(points)>.002)
            self.crossings=self.crossings+1 if cross else 0
            if self.crossings>=2 and standing:self.start=k
        if self.start is not None and k-self.start<25 and not self.stopped:
            self.active=True
        return self.active

    def actor(self,batch):
        if not self.active:return self.base_actor(batch)
        x=batch["actor"].clone()
        assert x.shape[-1]==61 and not x[:,48:].count_nonzero()
        x[:,48]=.20
        action=self.forward_actor(td("actor",x))
        if self.record_inputs:
            self.inputs.append(x[0].detach().cpu().numpy().copy())
            self.outputs.append(action[0].detach().cpu().numpy().copy())
        return action
