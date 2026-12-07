"""At a measured-state path's first feedback control, fork the live motors and compare one leg integral."""
from types import SimpleNamespace
from unittest.mock import patch
import json

import numpy as np
import torch
import warp as wp

from check_getup_early_settled_dwell import Replay
from evaluate_getup_dual_pose_route import guarded_actor
from getup_release_scene_state import SceneReleaseSnapshot
from screen_getup_terminal_height_reserve import ROOT


def compare(env,cfg,model,seed,k,begin,path,advance,addresses,last,previous,native,meter,folder,standing_ankle=False):
    mem=SimpleNamespace(previous=previous.clone())
    fork=SceneReleaseSnapshot(env,mem,2*1024**3)
    proof=fork.verify()
    names=cfg["walking"]["joint_names"]
    leg=[i for i,name in enumerate(names) if name.startswith(("left_","right_"))]
    home=np.asarray(cfg["environment"]["model_home"],np.float32)
    action=env.action_manager.get_term("joint_pos")
    np.testing.assert_allclose(action._offset.cpu().numpy().reshape(-1),home,atol=1e-5)
    common=dict(model=model,addr=np.array(addresses),names=names,home=home,
        stand=np.asarray(cfg["policy_home"]["stand-and-base"],np.float32),
        limits=np.asarray(cfg["environment"]["joint_limits"],np.float32),
        gate=cfg["upright_transfer"],actor=guarded_actor(cfg["models"]["stand-and-base"],"cpu"))
    assert k-begin+175+advance==335
    result={}
    from getup_standing_ankle_replay import StandingAnkleReplay
    arms=(("existing-first",True,Replay),("existing-repeat",True,Replay),("standing-ankle",True,StandingAnkleReplay)) if standing_ankle else (
        ("no-integral-first",False,Replay),("no-integral-repeat",False,Replay),("leg-integral",True,Replay))
    for arm,use,controller in arms:
        assert fork.restore()==proof
        replay=controller(dict(common,legs=leg if use else []))
        loads=np.array(last[4:6])
        rows=[];qpos=[];targets=[];offsets=[]
        def capture(*args,**kwargs):
            nonlocal loads
            out=native(*args,**kwargs)
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                meter.capture()
            bw=(wp.to_torch(meter.normal)[0]/meter.weight).cpu().numpy().copy()
            loads=bw[2:4]
            state=env.sim.data.qpos[0].cpu().numpy().copy()
            tilt=np.rad2deg(np.arccos(np.clip(1-2*(state[4]**2+state[5]**2),-1,1)))
            rows.append([control,*bw,state[2],tilt])
            qpos.append(state)
            return out
        # Ordinary tensors remain writable when the native snapshot is restored.
        with torch.no_grad(),patch.object(env.sim,"step",capture):
            for control in range(k,551):
                local=control-begin+175
                sensed=env.obs_buf["actor"][0].cpu().numpy().copy()
                head=bool(env.scene["head_ground_contact"].data.found[0].any())
                target=replay.step(0,local,advance,path[:,addresses].astype(np.float32),
                    env.sim.data.qpos[0].cpu().numpy().copy(),env.sim.data.qvel[0].cpu().numpy().copy(),
                    sensed,mem.previous[0].cpu().numpy(),loads,head)
                sent=torch.as_tensor(target,device=env.device)[None,:]
                targets.append(target.copy());offsets.append(replay.integral.copy())
                _,_,done,timeout,_=env.step((sent-action._offset)/action._scale)
                torch.testing.assert_close(action._processed_actions,sent,rtol=0,atol=1e-5)
                assert not (done|timeout).any()
                mem.previous=sent.clone()
        a=np.array(rows)
        np.savez_compressed(folder/f"seed-{seed}-{arm}.npz",measurements=a,qpos=qpos,targets=targets,integral=offsets)
        result[arm]=dict(physics_samples=len(a),end_tilt_deg=float(a[-1,-1]),entry=None if replay.entry is None else replay.entry+begin-175,
                         corrected_controls=int((np.abs(offsets).max(axis=1)>1e-5).sum()))
        print(seed,arm,result[arm],flush=True)
    assert fork.restore()==proof
    return dict(fork=proof,fork_control=k,path_start=begin,early_controls_saved=advance,arms=result)
