"""A sagittal ankle correction computed from the measured foot edge and projected COM travel."""
import mujoco
import numpy as np


class ForwardSupportFeedback:
    def __init__(self,model,qpos_addresses,joint_names):
        self.model=model;self.data=mujoco.MjData(model)
        self.root=model.body('robot/trunk_base').id
        self.indices=[joint_names.index(side+'_ankle') for side in ('left','right')]
        self.joints=[int(np.flatnonzero(model.jnt_qposadr==qpos_addresses[i])[0]) for i in self.indices]
        self.geoms=[model.geom('robot/'+side+'_foot_collision').id for side in ('left','right')]
        self.vertices=[]
        for g in self.geoms:
            mesh=model.geom_dataid[g];a=model.mesh_vertadr[mesh]
            self.vertices.append(model.mesh_vert[a:a+model.mesh_vertnum[mesh]].copy())
        self.reference={}

    def measure(self,world,control,qpos,qvel,loads):
        d=self.data;m=self.model;d.qpos[:]=qpos;d.qvel[:]=qvel
        mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
        forward=d.xmat[self.root].reshape(3,3)[:2,0].copy()
        forward/=max(np.linalg.norm(forward),1e-9)
        points=[]
        for mesh,g in zip(self.vertices,self.geoms):
            cloud=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
            points.extend(cloud[cloud[:,2]<=.001,:2])
        com=d.subtree_com[self.root];velocity=float(d.subtree_linvel[self.root,:2]@forward)
        margin=float((np.asarray(points)@forward).max()-com[:2]@forward) if points else None
        if control==400:self.reference[world]=margin
        initial=self.reference[world]
        horizon=np.sqrt(max(com[2],.001)/abs(m.opt.gravity[2]))
        shortage=0. if initial is None or margin is None else max(0.,initial-margin+horizon*velocity)
        supported=bool(min(loads)>=.01 and margin is not None and initial is not None and qpos[2]>=.110 and 1-2*(qpos[4]**2+qpos[5]**2)>=np.cos(np.deg2rad(25)))
        offsets=[];levers=[]
        for j in self.joints:
            # With the supporting foot fixed, ankle rotation moves the trunk in the opposite direction.
            lever=float(-np.cross(d.xaxis[j],com-d.xanchor[j])[:2]@forward)
            levers.append(lever)
            offsets.append(float(np.clip(-shortage/lever,-.12,.12)) if supported and abs(lever)>=.025 else 0.)
        if min(map(abs,levers))<.025:
            offsets=[0.,0.];supported=False
        return dict(initial_margin_m=initial,margin_m=margin,forward_speed_m_s=velocity,
                    horizon_s=horizon,shortage_m=shortage,supported=supported,lever_m_rad=levers,offset_rad=offsets)
