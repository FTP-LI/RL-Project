"""Change the vertical force share on planted feet when their pressure centers bracket the forward capture point."""
import json
import numpy as np
import mujoco
from mjlab_microduck.robot import xgoduck_constants


class PressureTransfer:
    def __init__(self,config):
        self.model=config["model"];self.data=mujoco.MjData(self.model)
        self.root=self.model.body("robot/trunk_base").id
        self.bodies=[self.model.geom_bodyid[self.model.geom("robot/"+s+"_foot_collision").id] for s in ("left","right")]
        self.dofs=[self.model.jnt_dofadr[self.model.joint("robot/"+n).id] for n in config["names"]]
        self.limits=config["limits"]
        pars=json.loads(xgoduck_constants._HLS1910_JSON.read_bytes())
        self.slope=pars["kt"]/pars["R"]*7.4*xgoduck_constants.actuators.kp_fw*.166*pars["error_gain_ratio"]
        self.weight=self.model.body_subtreemass[self.root]*abs(self.model.opt.gravity[2])
        self.planar=False
        self.patches=False
        self.samples=0;self.anchor=None;self.closed=False;self.streak=0;self.last=None

    def observe(self,k,forces,height,tilt):
        good=forces[0]<=.01 and min(forces[1:])>=.10 and abs(height-.139158)<=.02 and tilt<=15
        self.samples=self.samples+1 if good else 0
        if self.anchor is None and self.samples>=5:self.anchor=k
        if self.anchor is not None and forces[0]>.01:self.closed=True

    def adjust(self,k,pose,velocity,prior,command,points,standing):
        if self.anchor is None or self.closed or k-self.anchor>50:return None
        loads=[];centers=[]
        for kind in (2,3):
            group=points[points[:,0]==kind];bw=float(sum(group[:,4]))
            if bw<.10:self.streak=0;return None
            loads.append(bw);centers.append(np.average(group[:,1:4],axis=0,weights=group[:,4]))
        m=self.model;d=self.data;d.qpos[:]=pose;d.qvel[:]=velocity
        mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
        f=d.xmat[self.root].reshape(3,3)[:,0].copy();f[2]=0;f/=np.linalg.norm(f)
        v=float(d.subtree_linvel[self.root]@f);c=d.subtree_com[self.root]
        point=float(c@f+v*np.sqrt(c[2]/abs(m.opt.gravity[2])))
        x=np.asarray(centers)@f;front=int(np.argmax(x));rear=1-front
        missing=point-float(np.average(x,weights=loads))
        possible=standing and v>0 and missing>.002 and x[front]>=point
        self.streak=(self.streak+1 if self.last==front else 1) if possible else 0;self.last=front
        if self.streak<2:return None
        shift=sum(loads)*missing/(x[front]-x[rear]);assert 0<shift<=loads[rear]+1e-6
        if self.planar:
            # Feet lie on a diagonal. The achievable pressure shift follows that line in both horizontal dimensions.
            span=centers[front][:2]-centers[rear][:2]
            capture=c[:2]+d.subtree_linvel[self.root,:2]*np.sqrt(c[2]/abs(m.opt.gravity[2]))
            error=capture-np.average(np.asarray(centers)[:,:2],weights=loads,axis=0)
            shift=float(np.clip(sum(loads)*(error@span)/(span@span),0.,shift))
        torque=np.zeros(m.nv);jac=np.zeros((3,m.nv))
        if self.patches:
            from getup_contact_patch_geometry import within_foot_displacements
            target_bw=np.asarray(loads).copy()
            target_bw[front]+=shift;target_bw[rear]-=shift
            displacements=within_foot_displacements(points,np.asarray(centers),target_bw,capture)

        for side in (0,1):
            mujoco.mj_jac(m,d,jac,None,centers[side],self.bodies[side])
            torque+=(-1 if side==front else 1)*self.weight*shift*jac[2]
            if self.patches:
                original_jac=jac[2].copy()
                destination=centers[side].copy()
                destination[:2]+=displacements[side]
                mujoco.mj_jac(m,d,jac,None,destination,self.bodies[side])
                torque-=self.weight*target_bw[side]*(jac[2]-original_jac)
        adjusted=np.clip(command+torque[self.dofs]/self.slope,np.maximum(self.limits[:,0],prior-.04),np.minimum(self.limits[:,1],prior+.04)).astype(np.float32)
        diff=adjusted-command;j=int(np.argmax(abs(diff)))
        if abs(diff[j])<=3e-5:return None
        command[:]=adjusted
        return [j,float(front),float(shift),float(missing),float(diff[j])]
