"""Limit the neck target only for deep-flexed supine recoveries between 85 and 60 degrees."""
import argparse
from unittest.mock import patch
import numpy as np
import torch
from run_getup_support_moment import common,ROOT,main as run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actions',nargs='+',choices=['freeze','sample','score'])
    args=parser.parse_args()
    original=common.collect
    def collect(env,plan,*a,**kw):
        cfg=plan['left_hip']
        joint=env.sim.mj_model.joint('robot/neck_pitch').qposadr[0]
        seen=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        armed=torch.zeros_like(seen)
        previous_above=torch.zeros_like(seen)
        def gate(env,k,meter):
            q=env.scene['robot'].data.root_link_quat_w
            up=1-2*(q[:,1].square()+q[:,2].square())
            inside=up>=np.cos(np.deg2rad(cfg['start_deg']))
            first=(~seen)&previous_above&inside
            seen.logical_or_(first)
            armed.logical_or_(first & (env.sim.data.qpos[:,joint]<cfg['neck_at_entry_max_rad']))
            armed.logical_and_(up<np.cos(np.deg2rad(cfg['end_deg'])))
            previous_above.copy_(~inside)
            return armed
        return original(env,plan,*a,candidate_gate=gate,**kw)
    with patch.object(common,'collect',collect):
        for action in args.actions:
            run('formal',action,family='getup_neck_limit',out=ROOT/'records/reports/getup-neck-limit',
                candidate='neck-limit',wrench_window=(115,132))

if __name__=='__main__':
    main()
