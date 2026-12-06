"""Test one gated, recorded full-body command at release +60ms; all weights remain frozen."""
import argparse
from unittest.mock import patch
import torch
from run_getup_support_moment import ROOT,common,main as run


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--paired-route',action='store_true')
    ap.add_argument('--velocity-gate',action='store_true')
    ap.add_argument('actions',nargs='+',choices=['freeze','sample','score']);args=ap.parse_args()
    original=common.collect
    def collect(env,plan,*args,**kwargs):
        cfg=plan['left_hip']
        assert cfg['commands']==[103]
        target=torch.tensor(cfg['target_raw'],device=env.device,dtype=torch.float32)
        def select(raw):return torch.linalg.vector_norm(raw-target,dim=1)>cfg['threshold']
        def substitute(x):return target.expand(len(x),-1)
        limit=None
        if 'velocity_threshold' in cfg:
            center=torch.tensor(cfg['velocity_center'],device=env.device,dtype=torch.float32)
            def limit(x):
                return torch.linalg.vector_norm(x[:,20:34]-center,dim=1)>cfg['velocity_threshold']
        middle=None;new_right=None
        if 'right_policy' in cfg:
            middle='velocity-only'
            new_right=common.parent.route.guarded_actor(cfg['right_policy'],env.device)
        return original(env,plan,*args,retry_policy=substitute,raw_selector=select,observation_selector=limit,
                        middle_role=middle,new_right_actor=new_right,**kwargs)
    with patch.object(common,'collect',collect):
        family='getup_release_velocity' if args.velocity_gate else 'getup_momentum_balance'
        if args.paired_route:family='getup_paired_route'
        for action in args.actions:
            run('formal',action,family=family,out=ROOT/'records/reports'/family.replace('_','-'),candidate='release-command',intermediate='velocity-only' if args.paired_route else None)


if __name__=='__main__':main()
