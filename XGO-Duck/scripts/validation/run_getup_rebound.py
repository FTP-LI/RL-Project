"""Test a single, bounded neck release after the first sustained rebound."""
import argparse
from unittest.mock import patch

import torch

from run_getup_support_moment import ROOT, common, main as run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actions', nargs='+', choices=('freeze', 'sample', 'score'))
    args = parser.parse_args()
    original = common.collect

    def collect(env, plan, *args, **kwargs):
        cfg = plan['left_hip']
        best = torch.full((env.num_envs,), 180., device=env.device)
        onset = torch.full_like(best, -1, dtype=torch.int32)
        pre_rebound = best.clone()
        recovered = torch.zeros_like(best, dtype=torch.bool)

        def gate(env, k, meter):
            q = env.scene['robot'].data.root_link_quat_w
            tilt = torch.rad2deg(torch.acos((1-2*(q[:,1].square()+q[:,2].square())).clamp(-1,1)))
            best.copy_(torch.minimum(best,tilt))
            first = (onset<0) & (k<=200) & (best<=35) & (best>15) & (tilt>=best+3)
            onset[first] = k
            pre_rebound[first] = best[first]
            elapsed = k-onset
            recovered.logical_or_((onset>=0) & (tilt<=pre_rebound))
            return (onset>=0) & ~recovered & (elapsed>=cfg['wait_controls']) & (elapsed<cfg['wait_controls']+cfg['duration_controls'])

        return original(env, plan, *args, candidate_gate=gate, **kwargs)

    with patch.object(common, 'collect', collect):
        for action in args.actions:
            run('formal',action,family='getup_rebound',out=ROOT/'records/reports/getup-rebound',candidate='late-neck')


if __name__ == '__main__':
    main()
