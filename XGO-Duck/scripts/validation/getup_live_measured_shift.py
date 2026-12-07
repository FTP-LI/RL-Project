"""Use native contact loads to select and run a supported rise in a full simulated route."""
import json
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from time import monotonic
import mujoco
import numpy as np
import torch
import warp as wp
from evaluate_getup_dual_pose_route import guarded_actor
from getup_measured_route_control import MeasuredRise
from getup_planted_shift_control import PlantedShift

def solve_packet(args):
    # Separate CPU processes own their MuJoCo data and numerical solver state.
    from plan_measured_getup_path import plan
    model_file,protocol,world,pose,load,mode=args
    model=mujoco.MjModel.from_binary_path(model_file)
    path,receipt=plan(model,protocol,pose,load,mode)
    if path is not None:np.testing.assert_allclose(path[0],pose,atol=1e-7,rtol=0)
    return world,path,receipt


class LiveMeasuredShift(PlantedShift):
    def __init__(self,env,plan,folder,*,observer):
        super().__init__(env,plan,folder)
        self.observer=observer
        self.protocol=plan
        names=plan["walking"]["joint_names"]
        self.config=dict(model=self.model,addr=np.asarray(self.addr),names=names,home=self.home.cpu().numpy(),
            stand=self.stand_home.cpu().numpy(),limits=self.limits.cpu().numpy(),gate=plan["upright_transfer"],
            actor=guarded_actor(plan["models"]["stand-and-base"],"cpu"),legs=[i for i,n in enumerate(names) if n.startswith(("left_","right_"))])
        self.rises={}
        self.audit=[]
        self.controls=[];self.worlds=[];self.targets=[]

    def __call__(self,env,k,action,previous,meter):
        original=super().__call__(env,k,action,previous,meter)
        if k!=175 and not self.rises:return original
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
            meter.capture()
        loads=wp.to_torch(meter.normal)[:,1:4]/meter.weight
        if k==175:
            # Screen the whole batch from current geometry and ground reaction forces.
            # The planner repeats these checks before solving with either foot fixed.
            q=env.sim.data.qpos
            tilt=torch.rad2deg(torch.acos((1-2*(q[:,4].square()+q[:,5].square())).clamp(-1,1)))
            criteria=self.protocol["environment"]["criteria"]
            mask=(tilt>=25)&(tilt<=40)&((q[:,2]-criteria["nominal_height_m"]).abs()<=criteria["height_tolerance_m"])
            mask&=(loads.min(dim=1).values>=.01)&torch.as_tensor(action.mode==0,device=env.device)
            ids=torch.where(mask)[0].tolist()
            np.savez_compressed(self.folder/"measured-entry.npz",worlds=ids,qpos=q[ids].cpu().numpy(),
                loads=loads[ids].cpu().numpy(),previous=previous[ids].cpu().numpy(),mode=np.asarray(action.mode)[ids])
            if ids:
                model_file=self.folder/"native-planner.mjb"
                mujoco.mj_saveModel(self.model,str(model_file),None)
                packets=[(str(model_file),self.protocol,w,q[w].cpu().numpy(),loads[w].cpu().numpy(),int(action.mode[w])) for w in ids]
                print("LIVE_RISE_PLAN_START",self.folder.parent.name,len(ids),flush=True)
                obs=self.observer
                started=monotonic();in_collect=obs.in_collect
                with obs.lock:
                    old_purpose=obs.state["purpose"]
                # Physics is paused at the actual entry pose while the CPU computes trajectories.
                # Keep stop and live-view checks active, and impose a separate planning deadline.
                obs.in_collect=False
                try:
                    with ProcessPoolExecutor(max_workers=min(3,len(ids)),mp_context=multiprocessing.get_context("spawn")) as pool:
                        pending={pool.submit(solve_packet,packet) for packet in packets}
                        while pending:
                            elapsed=monotonic()-started
                            assert elapsed<self.protocol["live_getup"]["planning_wall_seconds_per_release"]
                            with obs.lock:
                                obs.state["purpose"]=f"第175拍在线规划：已处理{len(ids)-len(pending)}/{len(ids)}，用时{int(elapsed)}秒"
                            assert obs.check(),obs.refusal
                            finished,pending=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                            for future in finished:
                                world,path,receipt=future.result()
                                if path is not None:
                                    src=self.folder/f"measured-path-{world}.npz"
                                    np.savez_compressed(src,planned_qpos=path)
                                    receipt["path_sha256"]=hashlib.sha256(src.read_bytes()).hexdigest()
                                    self.rises[world]=MeasuredRise(self.config,path,previous[world].cpu().numpy())
                                self.audit.append(dict(world=world,**receipt))
                                print("LIVE_RISE",self.folder.parent.name,world,receipt["status"],flush=True)
                finally:
                    with obs.lock:obs.state["purpose"]=old_purpose
                    obs.last_progress+=monotonic()-started
                    obs.in_collect=in_collect
        commands={} if original is None else dict(zip(*original))
        for world,state in self.rises.items():
            if action.mode[world]!=0:continue
            prev=previous[world].cpu().numpy()
            target=state.step(k-175,env.sim.data.qpos[world].cpu().numpy(),env.sim.data.qvel[world].cpu().numpy(),
                action.actor_input[world].cpu().numpy(),prev,loads[world,1:].cpu().numpy(),
                bool(env.scene["head_ground_contact"].data.found[world].any()))
            assert np.isfinite(target).all() and abs(target-prev).max()<=.040002
            commands[world]=torch.as_tensor(target,device=env.device,dtype=previous.dtype)-self.home
            self.controls.append(k);self.worlds.append(world);self.targets.append(target.copy())
        return (list(commands),torch.stack(list(commands.values()))) if commands else None

    def save(self):
        super().save()
        (self.folder/"measured-selection.json").write_text(json.dumps(self.audit,indent=2))
        np.savez_compressed(self.folder/"measured-targets.npz",control=self.controls,world=self.worlds,target=self.targets)
