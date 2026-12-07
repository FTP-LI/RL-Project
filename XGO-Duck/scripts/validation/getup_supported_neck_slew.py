"""Limit forward-driving neck pitch increments while the supported rise still owns the robot."""
import mujoco
import numpy as np


class SupportedNeckSlew:
    def __init__(self, model, names):
        self.model=model
        self.data=mujoco.MjData(model)
        self.root=model.body("robot/trunk_base").id
        self.dof=model.jnt_dofadr[model.joint("robot/neck_pitch").id]
        self.index=names.index("neck_pitch")
        self.jac=np.zeros((3,model.nv))

    def apply(self,pose,velocity,loads,command,prior,standing):
        if standing or loads[0]>.01 or min(loads[1:])<.10 or abs(pose[2]-.139158)>.02:
            return None
        step=command[self.index]-prior[self.index]
        if abs(step)<=.02003 or step*velocity[self.dof]<=0:
            return None
        d=self.data;m=self.model
        d.qpos[:]=pose;d.qvel[:]=velocity
        mujoco.mj_forward(m,d)
        rot=d.xmat[self.root].reshape(3,3)
        if rot[2,2]<np.cos(np.deg2rad(15)):return None
        axis=rot[:,0].copy();axis[2]=0;axis/=np.linalg.norm(axis)
        mujoco.mj_subtreeVel(m,d)
        forward=float(axis@d.subtree_linvel[self.root])
        mujoco.mj_jacSubtreeCom(m,d,self.jac,self.root)
        neck=float(axis@self.jac[:,self.dof]*velocity[self.dof])
        if min(forward,neck)<=0:return None
        old=command[self.index]
        command[self.index]=prior[self.index]+np.clip(step,-.02,.02)
        return (self.index,forward,neck,float(step),float(command[self.index]-old))
