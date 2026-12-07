"""Request a small downward shift of the unloaded foot when its footprint covers the forward demand."""
import mujoco
import numpy as np

class WeakFootLoad:
    def __init__(self,kin,names,addr):
        self.kin=kin
        self.names=names
        self.addr=addr
        self.armed=False
        self.count=0

    def read(self,q,v,loads):
        kin=self.kin;d=kin.data;m=kin.model
        d.qpos[:]=q;d.qvel[:]=v;mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
        R=d.xmat[kin.root].reshape(3,3);left,right=loads[1:]
        if R[2,2]>=np.cos(np.deg2rad(15)) and abs(q[2]-.139158)<=.02 and min(left,right)>=.1 and loads[0]<=.01:self.armed=True
        support=int(right>left);swing=1-support
        if (not self.armed or loads[0]>.01 or loads[1+support]<.10 or loads[1+swing]>=.02
                or R[2,2]<np.cos(np.deg2rad(25))):return None
        f=R[:2,0].copy();f/=np.linalg.norm(f);c=d.subtree_com[kin.root]
        demand=(c[:2]+d.subtree_linvel[kin.root,:2]*np.sqrt(max(c[2],.001)/abs(m.opt.gravity[2])))@f
        clouds=[mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g] for mesh,g in zip(kin.vertices,kin.geoms)]
        fixed=clouds[support];contact=fixed[fixed[:,2]<=.001]
        if not len(contact) or demand-max(contact[:,:2]@f)<=.002:return None
        foot=clouds[swing];clearance=foot[:,2].min()
        if not -.001<=clearance<=.001:return None
        bottom=foot[foot[:,2]<=clearance+.001]
        if max(bottom[:,:2]@f)<demand:return None
        joint=self.names.index(("left","right")[swing]+"_knee")
        g=kin.geoms[swing];heights=[]
        for eps in (-.001,.001):
            d.qpos[:]=q;d.qpos[self.addr[joint]]+=eps;mujoco.mj_forward(m,d)
            heights.append(float(d.geom_xpos[g,2]))
        jac=(heights[1]-heights[0])/.002
        if abs(jac)<1e-5:return None
        return joint,float(np.clip(-.001/jac,-.04,.04)),float(clearance),float(jac)
