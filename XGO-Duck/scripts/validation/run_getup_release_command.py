"""Test one gated, recorded full-body command at release +60ms; all weights remain frozen."""
import argparse
from unittest.mock import patch
import torch
from run_getup_support_moment import ROOT,common,main as run


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('actions',nargs='+',choices=['freeze','sample','score']);actions=ap.parse_args().actions
    original=common.collect
    def collect(env,plan,*args,**kwargs):
        cfg=plan['left_hip']
        assert cfg['commands']==[103]
        target=torch.tensor(cfg['target_raw'],device=env.device,dtype=torch.float32)
        def select(raw):return torch.linalg.vector_norm(raw-target,dim=1)>cfg['threshold']
        def substitute(x):return target.expand(len(x),-1)
        return original(env,plan,*args,retry_policy=substitute,raw_selector=select,**kwargs)
    with patch.object(common,'collect',collect):
        for action in actions:
            run('formal',action,family='getup_momentum_balance',out=ROOT/'records/reports/getup-momentum-balance',candidate='release-command')


if __name__=='__main__':main()
