"""Test one bounded right-knee target pulse at the first 60-degree crossing."""
import argparse
from unittest.mock import patch
import torch
from run_getup_support_moment import main as run,ROOT,common

KEY='getup_tilt_knee'
OUT=ROOT/'records/reports/getup-tilt-knee'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actions',nargs='+',choices=['freeze','sample','score'])
    args=parser.parse_args()
    collect=common.collect

    def with_gate(env,plan,*a,**kw):
        cfg=plan['left_hip']
        assert cfg['tilt_trigger_deg']==60 and cfg['duration_controls']==4 and cfg['joint']=='right_knee'
        start=torch.full((env.num_envs,),-1000,device=env.device,dtype=torch.int32)
        was_above=torch.zeros_like(start,dtype=torch.bool)
        def gate(env,k,meter):
            q=env.scene['robot'].data.root_link_quat_w
            vertical=1-2*(q[:,1].square()+q[:,2].square())
            below=vertical>=.5
            first=below & was_above & (start==-1000)
            start[first]=k
            was_above.copy_(~below)
            return (k-start)<cfg['duration_controls']
        return collect(env,plan,*a,candidate_gate=gate,**kw)

    with patch.object(common,'collect',with_gate):
        for action in args.actions:
            run('formal',action,family=KEY,out=OUT,candidate='tilt-knee')

if __name__=='__main__':
    main()
