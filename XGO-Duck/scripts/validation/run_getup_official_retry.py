"""Test the official full-body policy after the first sustained rebound."""
import argparse
from unittest.mock import patch

import torch
import numpy as np
import hashlib
import onnxruntime as ort

from run_getup_support_moment import ROOT, common, main as run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--right-side',action='store_true')
    parser.add_argument('actions', nargs='+', choices=('freeze', 'sample', 'score'))
    args = parser.parse_args()
    original = common.collect

    def collect(env, plan, *args, **kwargs):
        cfg = plan['left_hip']
        path=ROOT/cfg['policy']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['sha256']
        options=ort.SessionOptions();options.intra_op_num_threads=1
        session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
        meta=session.get_modelmeta().custom_metadata_map
        np.testing.assert_allclose(np.fromstring(meta['default_joint_pos'],sep=','),plan['environment']['model_home'])
        assert float(meta['action_scale'])==1 and meta['joint_names'].split(',')==plan['walking']['joint_names']
        entry=session.get_inputs()[0]
        assert entry.shape==[1,61] and session.get_outputs()[0].shape==[1,14]
        def retry_policy(x):
            values=np.concatenate([session.run(None,{entry.name:row[None]})[0] for row in x.detach().cpu().numpy()])
            return torch.as_tensor(values,device=env.device)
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

        if cfg['actual_pose']=='right-side':
            latched=torch.zeros_like(recovered)
            def side_gate(env,k,meter):
                if k==cfg['command']:
                    q=env.scene['robot'].data.root_link_quat_w
                    tilt=torch.rad2deg(torch.acos((1-2*(q[:,1].square()+q[:,2].square())).clamp(-1,1)))
                    latched.copy_(tilt>=cfg['min_tilt_deg'])
                return latched
            gate=side_gate
        return original(env, plan, *args, candidate_gate=gate,retry_policy=retry_policy, **kwargs)

    with patch.object(common, 'collect', collect):
        family='getup_side_retry' if args.right_side else 'getup_official_retry'
        for action in args.actions:
            run('formal',action,family=family,out=ROOT/'records/reports'/family.replace('_','-'),candidate='official-retry')


if __name__ == '__main__':
    main()
