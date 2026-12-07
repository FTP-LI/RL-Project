"""Replay the second native entry and record the physical response of each paired forward loss."""
import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import replay_disk_roll_lateral_median as replay

STAGE="roll-entry-lateral-response"
WORLDS=np.array([27,82,244,312,448,766])


def main(arm, repeated_loss=False):
    worlds=np.array([553]) if repeated_loss else WORLDS
    stage='roll-entry-repeated-loss' if repeated_loss else STAGE
    duration=525 if repeated_loss else 160
    frames=[]
    targets=[]
    capture=replay.capture
    process=replay.composition.Composition.apply
    def observe(*args,**kwargs):
        frame=capture(*args,**kwargs)
        if len(frames)<duration:
            frames.append({k:frame[k][worlds].copy() for k in ("qpos","qvel","head_contact","foot_contact","ground_contact","height","angular_velocity","head_quaternion","quaternion","active","joint_envelope_ok","head_penetration_m")})
        return frame
    def apply(ctl,term,previous,k,action):
        process(ctl,term,previous,k,action)
        if 600<=k<600+duration:
            # Capture at the policy output. The established extra neck_pitch
            # offset at 627..631 is applied downstream and identical in all arms.
            targets.append(term._processed_actions[worlds.tolist()].cpu().numpy().copy())
    with patch.object(replay,"STAGE",stage),patch.object(replay,"capture",observe),patch.object(replay.composition.Composition,"apply",apply):
        replay.run("selected-repeat",arm)
    assert len(frames)==len(targets)
    out=replay.ROOT/"records/evaluations"/stage/"selected-repeat"/arm/"paired-motion.npz"
    np.savez_compressed(out,worlds=worlds,control=np.arange(600,600+len(frames)),state=np.arange(601,601+len(frames)),
                        policy_target=np.stack(targets),**{k:np.stack([f[k] for f in frames]) for k in frames[0]})
    print("Paired motion captured",arm,len(frames),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("arm",choices=("original-a","original-b","lateral-median"))
    parser.add_argument("--repeated-loss",action="store_true")
    args=parser.parse_args()
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(args.arm,args.repeated_loss)
