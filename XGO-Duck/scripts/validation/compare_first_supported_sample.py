"""Fork at the first real qualifying contact sample before any branch changes its control."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import warp as wp
from check_getup_early_settled_dwell import Replay
from evaluate_getup_dual_pose_route import guarded_actor
from getup_release_scene_state import SceneReleaseSnapshot

def compare(env,cfg,model,seed,k,begin,path,advance,addresses,last,previous,native,meter,folder):
    names=cfg["walking"]["joint_names"];addr=np.asarray(addresses)
    config=dict(model=model,names=names,addr=addr,legs=[i for i,n in enumerate(names) if n.startswith(("left_","right_"))],
        limits=np.asarray(cfg["environment"]["joint_limits"],np.float32),gate=cfg["upright_transfer"],
        home=np.asarray(cfg["environment"]["model_home"],np.float32),stand=np.asarray(cfg["policy_home"]["stand-and-base"],np.float32),
        actor=guarded_actor(cfg["models"]["stand-and-base"],"cpu"))
    joint_path=path[:,addr].astype(np.float32);gate=config["gate"]
    mem=SimpleNamespace(previous=previous.clone())
    term=env.action_manager.get_term("joint_pos");original=Replay(config)
    loads=np.asarray(last[4:6]);rows=[];poses=[];targets=[]
    def capture(*args,**kwargs):
        nonlocal loads
        result=native(*args,**kwargs)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):meter.capture()
        bw=(wp.to_torch(meter.normal)[0]/meter.weight).cpu().numpy().copy()
        loads=bw[2:4];q=env.sim.data.qpos[0].cpu().numpy().copy()
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
        rows.append([control,*bw,q[2],tilt]);poses.append(q)
        return result
    def inputs():
        return (env.sim.data.qpos[0].cpu().numpy(),env.sim.data.qvel[0].cpu().numpy(),
                env.obs_buf["actor"][0].cpu().numpy(),mem.previous[0].cpu().numpy(),loads,
                bool(env.scene["head_ground_contact"].data.found[0].any()))
    def apply(law,control):
        target=law.step(0,175+control-begin,advance,joint_path,*inputs())
        sent=torch.as_tensor(target,device=env.device)[None]
        _,_,done,timeout,_=env.step((sent-term._offset)/term._scale)
        torch.testing.assert_close(term._processed_actions,sent,rtol=0,atol=1e-5)
        assert not (done|timeout).any()
        mem.previous=sent.clone();targets.append(target.copy())
    with torch.no_grad(),patch.object(env.sim,"step",capture):
        start=SceneReleaseSnapshot(env,mem,2*1024**3);start_proof=start.verify()
        for control in range(k,550):
            q,v,x,prev,feet,head=inputs();g=x[3:6];norm=np.linalg.norm(g)
            if (175+control-begin+advance>=400 and not head and min(feet)>=gate["min_foot_bw"]
                and q[2]>=gate["min_height_m"] and np.linalg.norm(x[:3])<=gate["speed_rad_s"]
                and norm>0 and -g[2]>=norm*np.cos(np.deg2rad(gate["tilt_deg"]))):break
            apply(original,control)
        else:raise RuntimeError("No fully qualified standing sample before control 550")
        split=control;assert original.entry is None and original.count==0
        fork=SceneReleaseSnapshot(env,mem,2*1024**3);proof=fork.verify();held_load=loads.copy()
        result={}
        for name,count in (("two-first",2),("two-repeat",2),("first-supported",1)):
            assert fork.restore()==proof;loads=held_load.copy();rows=[];poses=[];targets=[]
            law=Replay(dict(config,gate=dict(gate,consecutive=count)))
            law.integral[:]=original.integral;law.history[:]=original.history
            law.law.reference=dict(original.law.reference)
            for control in range(split,551):apply(law,control)
            a=np.array(rows);assert len(a)==5*(551-split)
            np.savez_compressed(folder/f"seed-{seed}-{name}.npz",measurements=a,qpos=poses,targets=targets)
            result[name]=dict(physics_samples=len(a),entry=None if law.entry is None else begin+law.entry-175,end_tilt_deg=float(a[-1,-1]))
            print(seed,name,split,result[name],flush=True)
        assert fork.restore()==proof
        # The caller resumes its rollout from the initial feedback point, not from this later nested fork.
        assert start.restore()==start_proof
        return dict(warmup_fork=start_proof,fork=proof,fork_control=split,path_start=begin,arms=result)
