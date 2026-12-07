"""Limit predicted trunk pitch speed during the protected standing interval using vertical foot reactions."""
import numpy as np
import mujoco
from getup_outward_force import OutwardForce
from getup_braking_moment import redistribute


class PitchRateHold(OutwardForce):
    def __init__(self,config):
        super().__init__(config)
        self.dt=config["control_dt"]
        self.limit=config["angular_limit"]
        self.protected=config["hold_first_state"]
        self.previous_pitch=None;self.previous_control=None;self.forecasts=0

    def adjust(self,k,pose,velocity,prior,command,points,standing):
        roll,pitch,yaw=velocity[3:6]
        previous=self.previous_pitch;previous_k=self.previous_control
        self.previous_pitch=float(pitch);self.previous_control=k
        if previous is None or previous_k!=k-1 or self.samples<5:
            self.forecasts=0
            return None
        m=self.model;d=self.data;d.qpos[:]=pose;d.qvel[:]=velocity;mujoco.mj_forward(m,d)
        root_height=d.subtree_com[self.root,2]
        horizon=np.sqrt(root_height/abs(m.opt.gravity[2]))
        forecast=pitch+horizon*(pitch-previous)/self.dt
        available=np.sqrt(max(0.,self.limit**2-roll**2-yaw**2))
        if forecast*pitch<=0 or abs(forecast)<=max(abs(pitch),available):
            self.forecasts=0
            return None
        self.forecasts+=1
        # The state supplied to control k is the preceding endpoint. Preserve normal earlier recovery motion.
        if self.forecasts<2 or k-1+int(np.ceil(horizon/self.dt))<self.protected:return None
        foot=points[(points[:,0]==2)|(points[:,0]==3)]
        loads=[float(foot[foot[:,0]==side,4].sum()) for side in (2,3)]
        if min(loads)<.10:return None
        forward=d.xmat[self.root].reshape(3,3)[:2,0].copy();forward/=np.linalg.norm(forward)
        axis=np.array([-forward[1],forward[0],0.])
        mat=np.zeros((3,m.nv));mujoco.mj_angmomMat(m,d,mat,self.root)
        response=np.linalg.solve(mat[:,3:6],axis)[1]
        if response<=0:raise ValueError("Invalid upright pitch torque axis")
        excess=abs(forecast)-available
        moment=-np.sign(pitch)*excess/(horizon*response)
        desired=-moment*forward/(self.weight*sum(loads))
        delta,_,feasible=redistribute(foot,desired)
        torque=np.zeros(m.nv);jac=np.zeros((3,m.nv))
        for point,increment in zip(foot,delta):
            if abs(increment)<1e-10:continue
            mujoco.mj_jac(m,d,jac,None,point[1:4].astype(float),self.bodies[int(point[0])-2])
            torque-=self.weight*increment*jac[2]
        adjusted=np.clip(command+torque[self.dofs]/self.slope,np.maximum(self.limits[:,0],prior-.04),
                         np.minimum(self.limits[:,1],prior+.04)).astype(np.float32)
        diff=adjusted-command;j=int(np.argmax(abs(diff)))
        if abs(diff[j])<=3e-5:return None
        command[:]=adjusted
        return [j,float(forecast),float(moment),float(np.linalg.norm(feasible)),float(diff[j])]
