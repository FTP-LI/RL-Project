"""Advance the right foot at its first unloaded control frame near 35 degrees."""
import argparse
import math
from unittest.mock import patch
import mujoco
import numpy as np
import torch
import warp as wp

from run_getup_support_moment import ROOT, common, main as run


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('actions',nargs='+',choices=['freeze','sample','score'])
    actions=ap.parse_args().actions
    original=common.collect
    def collect(env,plan,*args,**kwargs):
        cfg=plan['left_hip'];model=env.sim.mj_model;data=mujoco.MjData(model)
        foot=model.geom('robot/right_foot_collision').id;root=model.body('robot/trunk_base').id
        joints=[model.joint('robot/'+name) for name in cfg['swing_joints']]
        vel=[j.dofadr.item() for j in joints];pos=[j.qposadr.item() for j in joints]
        bounds=np.array([j.range for j in joints]);neck=model.joint('robot/neck_pitch').qposadr.item()
        entry=torch.full((env.num_envs,),-1,dtype=torch.int32,device=env.device)
        onset=entry.clone();finished=torch.zeros_like(entry,dtype=torch.bool)
        offsets=torch.zeros((env.num_envs,3),device=env.device)
        capped=torch.zeros_like(finished)
        def gate(env,k,meter):
            q=env.scene['robot'].data.root_link_quat_w
            below=(1-2*(q[:,1].square()+q[:,2].square()))>=math.cos(math.radians(35))
            first=(entry<0)&below
            entry[first]=k
            capped[first]=env.sim.data.qpos[first,neck]<cfg['neck_at_entry_max_rad']
            unloaded=wp.to_torch(meter.normal)[:,3]<=cfg['unloaded_bw']*meter.weight
            start=(onset<0)&(entry>=0)&(k-entry<=15)&capped&unloaded
            onset[start]=k
            finished.logical_or_((onset>=0)&~unloaded)
            return (onset>=0)&~finished&(k-onset<cfg['max_controls'])
        def swing(env,k,ids):
            new=ids[onset[ids]==k]
            if len(new):
                result=[]
                for q in env.sim.data.qpos[new].detach().cpu().numpy():
                    data.qpos[:]=q;mujoco.mj_forward(model,data)
                    fwd=data.xmat[root].reshape(3,3)[:,0].copy();fwd[2]=0;fwd/=np.linalg.norm(fwd)
                    jac=np.zeros((3,model.nv));mujoco.mj_jacGeom(model,data,jac,None,foot);a=jac[:,vel]
                    delta=a.T@np.linalg.solve(a@a.T+cfg['damping_m']**2*np.eye(3),cfg['advance_m']*fwd)
                    delta*=min(1,cfg['joint_cap_rad']/max(1e-12,max(abs(delta))))
                    result.append(np.clip(q[pos]+delta,bounds[:,0],bounds[:,1])-q[pos])
                offsets[new]=torch.as_tensor(np.array(result),device=env.device,dtype=offsets.dtype)
            return offsets[ids]
        return original(env,plan,*args,candidate_gate=gate,swing_offset=swing,**kwargs)
    with patch.object(common,'collect',collect):
        for action in actions:
            run('formal',action,family='getup_swing_step',out=ROOT/'records/reports/getup-swing-step',candidate='swing-step')


if __name__=='__main__':main()
