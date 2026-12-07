"""Use both loaded legs to oppose the part of capture motion outside their projected soles."""
import mujoco
import numpy as np
from getup_pressure_transfer import PressureTransfer
from check_development_support_polygon import nearest_hull


class OutwardForce(PressureTransfer):
    def __init__(self,config):
        super().__init__(config)
        self.counter_moment=False
        self.geoms=[self.model.geom("robot/"+side+"_foot_collision").id for side in ("left","right")]
        self.meshes=[]
        for g in self.geoms:
            mesh=self.model.geom_dataid[g];start=self.model.mesh_vertadr[mesh]
            self.meshes.append(self.model.mesh_vert[start:start+self.model.mesh_vertnum[mesh]].copy())

    def observe(self,k,forces,height,tilt):
        good=forces[0]<=.01 and min(forces[1:])>=.10 and abs(height-.139158)<=.02 and tilt<=15
        self.samples=self.samples+1 if good else 0

    def adjust(self,k,pose,velocity,prior,command,points,standing):
        if self.samples<5:return None
        loads=[];centers=[]
        for kind in (2,3):
            foot=points[points[:,0]==kind];bw=float(sum(foot[:,4]))
            if bw<.10:return None
            loads.append(bw);centers.append(np.average(foot[:,1:4],axis=0,weights=foot[:,4]))
        m=self.model;d=self.data;d.qpos[:]=pose;d.qvel[:]=velocity
        mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
        soles=[]
        for g,mesh in zip(self.geoms,self.meshes):
            xyz=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
            soles.extend(xyz[xyz[:,2]<=xyz[:,2].min()+.001,:2])
        c=d.subtree_com[self.root];v=d.subtree_linvel[self.root,:2]
        capture=c[:2]+v*np.sqrt(c[2]/abs(m.opt.gravity[2]))
        excess=capture-nearest_hull(np.array(soles),capture)
        gap=np.linalg.norm(excess)
        if gap<=.002 or v@excess<=0:return None
        # Inverted-pendulum acceleration g*error/h, expressed in body-weight units.
        # Negative ground force opposes motion. The actuator correction has the opposite Jacobian sign.
        delta_bw=-excess/c[2]
        torque=np.zeros(m.nv);jac=np.zeros((3,m.nv))
        for side in range(2):
            mujoco.mj_jac(m,d,jac,None,centers[side],self.bodies[side])
            torque-=self.weight*loads[side]/sum(loads)*(delta_bw@jac[:2])
        if self.counter_moment:
            from getup_braking_moment import balance
            foot=points[(points[:,0]==2)|(points[:,0]==3)]
            delta,desired,feasible=balance(foot,c[2],delta_bw)
            for point,change in zip(foot,delta):
                if abs(change)<1e-10:continue
                mujoco.mj_jac(m,d,jac,None,point[1:4].astype(float),self.bodies[int(point[0])-2])
                torque-=self.weight*change*jac[2]
        adjusted=np.clip(command+torque[self.dofs]/self.slope,np.maximum(self.limits[:,0],prior-.04),
                         np.minimum(self.limits[:,1],prior+.04)).astype(np.float32)
        change=adjusted-command;j=int(np.argmax(abs(change)))
        if abs(change[j])<=3e-5:return None
        command[:]=adjusted
        return [j,float(v@excess/gap),float(np.linalg.norm(delta_bw)),float(gap),float(change[j])]
