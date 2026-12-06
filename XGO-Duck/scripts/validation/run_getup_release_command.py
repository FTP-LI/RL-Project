"""Test one gated, recorded full-body command at release +60ms; all weights remain frozen."""
import argparse
from unittest.mock import patch
import torch
from run_getup_support_moment import ROOT,common,main as run


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stand-entry',action='store_true')
    ap.add_argument('--pivot-route',action='store_true')
    ap.add_argument('--paired-route',action='store_true')
    ap.add_argument('--velocity-gate',action='store_true')
    ap.add_argument('actions',nargs='+',choices=['freeze','sample','score']);args=ap.parse_args()
    original=common.collect
    def collect(env,plan,actors,folder,*rest,**kwargs):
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
        pivot=None;middle_pivot=None
        if 'pivot' in cfg:
            from getup_planted_shift_control import PlantedShift
            stand=actors['stand-and-base'] if 'stand_entry' in cfg else None
            pivot=PlantedShift(env,plan,folder,stand)
            middle='paired-route'
            if stand is not None:
                sub=folder/'middle-pivot';sub.mkdir(exist_ok=True)
                middle_pivot=PlantedShift(env,plan,sub);middle='pivot-getup'
        result=original(env,plan,actors,folder,*rest,retry_policy=substitute,raw_selector=select,observation_selector=limit,
                        middle_role=middle,new_right_actor=new_right,right_in_middle=pivot is not None,physical_override=pivot,middle_override=middle_pivot,**kwargs)
        if pivot is not None:
            pivot.save()
            import hashlib
            rest[-1]['pivot_dose_sha256']=hashlib.sha256((folder/'pivot-control.json').read_bytes()).hexdigest()
        if middle_pivot is not None:
            middle_pivot.save()
            for key,path in [('middle_pivot','middle-pivot/pivot-control.json'),('stand_entry','stand-entry.json')]:
                rest[-1][key+'_sha256']=hashlib.sha256((folder/path).read_bytes()).hexdigest()
        return result
    with patch.object(common,'collect',collect):
        family='getup_release_velocity' if args.velocity_gate else 'getup_momentum_balance'
        if args.paired_route:family='getup_paired_route'
        if args.pivot_route:family='getup_planted_pivot'
        if args.stand_entry:family='getup_pivot_stand_entry'
        for action in args.actions:
            run('formal',action,family=family,out=ROOT/'records/reports'/family.replace('_','-'),candidate='release-command',intermediate='pivot-getup' if args.stand_entry else 'paired-route' if args.pivot_route else 'velocity-only' if args.paired_route else None)


if __name__=='__main__':main()
