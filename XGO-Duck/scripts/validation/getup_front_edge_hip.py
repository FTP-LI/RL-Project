"""Use one loaded hip-pitch joint to pull projected COM travel back from the supporting toe."""
import mujoco
import numpy as np

class FrontEdgeHip:
    def __init__(self,kin,names,addr,horizon_scale=1.):
        self.kin=kin
        self.names=names
        self.addr=addr
        self.horizon_scale=horizon_scale
        self.armed=False
        self.count=0

    def read(self,q,v,loads):
        kin=self.kin;d=kin.data;m=kin.model
        d.qpos[:]=q;d.qvel[:]=v
        mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
        R=d.xmat[kin.root].reshape(3,3)
        upright=R[2,2]>=np.cos(np.deg2rad(15)) and abs(q[2]-.139158)<=.02
        if upright and min(loads[1:])>=.1 and loads[0]<=.01:self.armed=True
        if not self.armed or loads[0]>.01 or R[2,2]<np.cos(np.deg2rad(25)):
            self.count=0;return None
        f=R[:2,0].copy();f/=max(np.linalg.norm(f),1e-9)
        c=d.subtree_com[kin.root];t=np.sqrt(max(.001,c[2])/abs(m.opt.gravity[2]))
        projected=(c[:2]+d.subtree_linvel[kin.root,:2]*t*self.horizon_scale)@f
        toes=[]
        for side,(load,mesh,g) in enumerate(zip(loads[1:],kin.vertices,kin.geoms)):
            if load<.01:continue
            cloud=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
            valid=np.flatnonzero(cloud[:,2]<=.001)
            if len(valid):
                i=valid[np.argmax(cloud[valid,:2]@f)]
                toes.append((float(cloud[i,:2]@f),side,mesh[i],g))
        if not toes:self.count=0;return None
        boundary,side,vertex,g=max(toes,key=lambda r:r[0])
        gap=projected-boundary
        self.count=self.count+1 if gap>.002 else 0
        if self.count<2:return None
        self.contact_frame=(side,vertex,g,f,gap)
        return self.joint_request(q,"hip_pitch")

    def joint_request(self,q,joint):
        side,vertex,g,f,gap=self.contact_frame
        kin=self.kin;d=kin.data;m=kin.model
        j=self.names.index(("left","right")[side]+"_"+joint);jac=[]
        for eps in (-.001,.001):
            d.qpos[:]=q;d.qpos[self.addr[j]]+=eps;mujoco.mj_forward(m,d)
            point=vertex@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
            jac.append((d.subtree_com[kin.root,:2]-point[:2])@f)
        derivative=(jac[1]-jac[0])/.002
        if abs(derivative)<1e-5:return None
        return j,float(np.clip(-gap/derivative,-.04,.04)),float(gap),float(derivative)
