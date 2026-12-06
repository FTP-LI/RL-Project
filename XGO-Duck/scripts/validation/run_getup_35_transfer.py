"""Test one bounded hip yaw pulse during the first deeply flexed 35-degree crossing."""
import argparse
import math
from unittest.mock import patch
import torch
from run_getup_support_moment import main as run,ROOT,common

KEY='getup_35_transfer'
OUT=ROOT/'records/reports/getup-35-transfer'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actions',nargs='+',choices=['freeze','sample','score'])
    args=parser.parse_args()
    collect=common.collect

    def with_gate(env,plan,*a,**kw):
        cfg=plan['left_hip']
        neck=env.sim.mj_model.joint('robot/neck_pitch').qposadr[0]
        threshold=math.cos(math.radians(cfg['tilt_trigger_deg']))
        start=torch.full((env.num_envs,),-1000,device=env.device,dtype=torch.int32)
        was_above=torch.zeros_like(start,dtype=torch.bool)
        seen=torch.zeros_like(was_above)
        def gate(env,k,meter):
            q=env.scene['robot'].data.root_link_quat_w
            vertical=1-2*(q[:,1].square()+q[:,2].square())
            below=vertical>=threshold
            first=below & was_above & ~seen
            seen.logical_or_(first)
            first &= env.sim.data.qpos[:,neck]<cfg['neck_at_entry_max_rad']
            start[first]=k
            was_above.copy_(~below)
            return (k-start)<cfg['duration_controls']
        return collect(env,plan,*a,candidate_gate=gate,**kw)

    with patch.object(common,'collect',with_gate):
        for action in args.actions:
            run('formal',action,family=KEY,out=OUT,candidate='hip-yaw')

if __name__=='__main__':
    main()
