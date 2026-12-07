"""Measure solved contact forces for every world before and during mid-roll release."""
import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import replay_disk_roll_lateral_median as replay
from roll_contact_clock_capture import ContactClock

STAGE="roll-midturn-solved-loads"
FIRST,STOP=619,648


def main(arm):
    original_clock=replay.SolverClock
    samples=[]
    boundaries=[]
    capture_state=replay.capture
    boundary=600

    def capture_boundary(*args):
        nonlocal boundary
        frame=capture_state(*args)
        boundary+=1
        if FIRST<=boundary<=STOP:
            boundaries.append((boundary,frame["ground_contact"].copy(),frame["quaternion"].copy(),
                               frame["head_contact"].copy(),frame["foot_contact"].copy()))
        return frame


    class SamplingClock(original_clock):
        def __init__(self,env,folder,plan):
            super().__init__(env,folder,plan)
            read=ContactClock(env,dict(capture_seconds=(0,1),maximum_batched_substeps=1000,
                                       load_threshold_nominal_weight_fraction=.01))
            solve=self.solve
            def capture():
                # Solver launches before integration cover 1 ms each over this interval.
                # Count from the restored k600 state, independent of the environment counter.
                index=self.executed
                if not (20*(FIRST-600)<=index<20*(STOP-600)):
                    return solve()
                assert self.factor==4
                quat=self.sim.data.qpos[:,3:7].clone()
                solve()
                _,normal=read.read_contacts()
                q_after=self.sim.data.qpos[:,3:7].cpu().numpy().copy()
                samples.append((index,quat.cpu().numpy(),q_after,
                                (normal/read.weight).astype(np.float32),
                                self.sim.data.qvel[:,2].cpu().numpy().copy()))
            self.solve=capture

    with patch.object(replay,"STAGE",STAGE),patch.object(replay,"SolverClock",SamplingClock), patch.object(replay,"capture",capture_boundary):
        replay.run("selected-repeat",arm)
    assert len(samples)==20*(STOP-FIRST)
    index,before,after,loads,root_vz=map(np.stack,zip(*samples))
    np.testing.assert_array_equal(index,np.arange(20*(FIRST-600),20*(STOP-600)))
    assert np.isfinite(loads).all() and loads.min()>=0
    folder=replay.ROOT/"records/evaluations"/STAGE/"selected-repeat"/arm
    assert len(boundaries)==STOP-FIRST+1
    k,ground,orient,head,feet=map(np.stack,zip(*boundaries))
    np.savez_compressed(folder/"solver-window.npz",elapsed_ms=index+1,before=before,after=after,
                        normal_bw=loads,root_vz_m_s=root_vz,state=k,ground_contact=ground,
                        quaternion=orient,head_contact=head,foot_contact=feet)
    print("SOLVED_ROLL_WINDOW",arm,len(index),loads.shape,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=("original-a","original-b"))
    args=parser.parse_args()
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock, torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(args.arm)
