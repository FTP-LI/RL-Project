"""Follow the frozen roll actor for 320ms after a one-channel motor-packet intervention."""
import csv
import json
import fcntl
from pathlib import Path
from copy import deepcopy
from dataclasses import fields
from unittest.mock import patch
import numpy as np
import torch
import warp as wp
import onnxruntime as ort
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointPositionActionCfg
from compare_world216_entry import ROOT, REPORT, verified
from collect_roll_confirmation import model_input
from getup_support_credit_device import SolvedFloorLoad
from render_getup_self_contact_physical import configured


def main(entry_comparison=False,warm_history=False):
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    def load(stage):
        node=nodes[stage]
        file=verified(ROOT/node["collection"],node["collection_sha256"])
        col=json.loads(file.read_bytes());b=col["branches"]["selected-first"]
        entry,=[p for p in b["boundaries"] if p["control"]==600]
        with np.load(verified(file.parent/"selected-first"/entry["file"],entry["sha256"])) as z:
            packet={k:z[k][216].copy() for k in ("actual_target","actor_input","raw")}
            packet["motor"]=z["motor"][:,216].copy()
        return file,col,b,packet
    file,col,branch,source=load("live_first_support_full_route")
    ref_file,_,ref_branch,reference=load("neck_contact_full_route")
    cfg=json.loads(verified(file.parent/"protocol.json",col["protocol_sha256"]).read_bytes())
    def states(t,file=file,branch=branch):
        p,=[p for p in branch["chunks"] if p["first"]<=t<=p["last"]]
        with np.load(verified(file.parent/"selected-first"/p["file"],p["sha256"])) as z:
            return {k:z[k][t-p["first"],216].copy() for k in ("qpos","qvel","foot_contact","head_contact")}
    start=states(600)
    policy=cfg["cross_comparison"]["roll_by_role"]["selected-first"]
    model=cfg["models"][policy]
    net=ort.InferenceSession(str(verified(ROOT/model["model"],model["model_sha256"])),providers=["CPUExecutionProvider"])
    def predict(x):return net.run(None,{net.get_inputs()[0].name:x})[0].reshape(1,14)
    np.testing.assert_allclose(predict(source["actor_input"][None,:])[0],source["raw"],rtol=1e-4,atol=1e-5)
    assert cfg["roll_route"]["cross_model_bridge_controls"]==0
    setup=configured(cfg)
    src=setup.actions["joint_pos"]
    setup.actions["joint_pos"]=JointPositionActionCfg(**{f.name:deepcopy(getattr(src,f.name)) for f in fields(JointPositionActionCfg) if f.init})
    setup.scene.num_envs=1;setup.seed=1257
    for event in setup.events.values():
        if event is not None and "pose_codes" in event.params:event.params["pose_codes"]=[event.params["pose_codes"][0]]
    traces=[]
    poses=[]
    endpoints=[]
    if entry_comparison or warm_history:
        ref_start=states(600,ref_file,ref_branch)
        arms=("original","repeat","pose","velocity","pose-and-velocity","reference-native")
    else:
        arms=("original","repeat","reference-yaw")
    if warm_history:
        arms=("original","repeat","reference-native")
        histories={}
        for key,(source_file,source_branch) in enumerate(((file,branch),(ref_file,ref_branch))):
            p,=[p for p in source_branch["chunks"] if p["first"]<=580<=599<=p["last"]]
            with np.load(verified(source_file.parent/"selected-first"/p["file"],p["sha256"])) as z:
                sl=slice(580-p["first"],600-p["first"])
                qs,vs=z["qpos"][sl,216].copy(),z["qvel"][sl,216].copy()
            with np.load(verified(source_file.parent/"selected-first"/"pre-roll-standing.npz",source_branch["standing_sha256"])) as z:
                targets=z["actual_target"][480:500,216].copy()
            histories[key]=list(zip(qs,vs,targets,strict=True))
    for arm in arms:
        env=ManagerBasedRlEnv(cfg=deepcopy(setup),device="cuda:0",render_mode=None)
        tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=env.device)
        try:
            env.reset(seed=1257)
            assert env.cfg.decimation==5 and np.isclose(env.physics_dt,.004)
            sim=env.sim;data=sim.data
            packet=reference if arm=="reference-native" else source
            pose_source=ref_start if arm in ("pose","pose-and-velocity","reference-native") else start
            velocity_source=ref_start if arm in ("velocity","pose-and-velocity","reference-native") else start
            if warm_history:
                term=env.action_manager.get_term("joint_pos")
                origin=env.scene.env_origins[0,:2].cpu().numpy()
                for q,v,requested in histories[int(arm=="reference-native")]:
                    q=q.copy();q[:2]=origin+(q[:2]-pose_source["qpos"][:2])
                    data.qpos[0]=tensor(q);data.qvel[0]=tensor(v);sim.forward()
                    target=tensor(requested)[None,:]
                    _,_,done,timeout,_=env.step((target-term._offset)/term._scale)
                    assert not (done|timeout).any()
            init=pose_source["qpos"].copy();init[:2]=env.scene.env_origins[0,:2].cpu().numpy()
            data.qpos[0]=tensor(init);data.qvel[0]=tensor(velocity_source["qvel"])
            sim.forward()
            wp_model=sim.wp_model
            with wp.ScopedDevice(sim.wp_device):wp_model.opt.timestep.fill_(.001)
            joint=sim.mj_model.joint("robot/head_yaw").id
            motor,=np.flatnonzero(sim.mj_model.actuator_trnid[:,0]==joint)
            meter=SolvedFloorLoad(env,single_foot_minimum=.10,both_feet_minimum=.20)
            term=env.action_manager.get_term("joint_pos")
            native=sim.step
            hist=tensor(packet["raw"])[None,:]
            model_home=tensor(cfg["policy_home"][policy])
            sim_home=tensor(cfg["environment"]["model_home"])
            bounds=tensor(cfg["environment"]["joint_limits"])
            def solve():
                nonlocal tick
                if control==600:
                    drive=packet["motor"][tick].copy()
                    if arm=="reference-yaw":drive[motor]=reference["motor"][tick,motor]
                    data.ctrl[0]=tensor(drive)
                for j in range(4):
                    native()
                    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                        meter.capture()
                    loads=(wp.to_torch(meter.normal)[0]/meter.weight).cpu().numpy()
                    q=data.qpos[0].cpu().numpy()
                    poses.append(q.copy())
                    traces.append(dict(arm=arm,control=control,ms=(control-600)*20+tick*4+j+1,
                        head_bw=float(loads[1]),left_bw=float(loads[2]),right_bw=float(loads[3]),
                        yaw_rad=float(q[sim.mj_model.jnt_qposadr[joint]]),height_m=float(q[2])))
                tick+=1
            with patch.object(sim,"step",solve):
                for control in range(600,616):
                    tick=0
                    if control==600:target=tensor(packet["actual_target"])[None,:]
                    else:
                        sensed=env.obs_buf["actor"].clone();sensed[:,48:]=0
                        x=model_input(sensed,sim_home,model_home,hist)
                        hist=tensor(predict(x.cpu().numpy()))
                        target=(model_home+hist).clamp(bounds[:,0],bounds[:,1])
                    _,_,done,timeout,_=env.step((target-term._offset)/term._scale)
                    assert tick==5 and not (done|timeout).any()
                    if entry_comparison or warm_history:
                        from roll_contact_endpoint import found_after_forward
                        feet=found_after_forward(env.scene["feet_ground_contact"],2)[0].tolist()
                        head=found_after_forward(env.scene["head_ground_contact"],1)[0].item()
                        endpoints.append(dict(arm=arm,control=control+1,left=int(feet[0]),right=int(feet[1]),head=int(head)))
            meter.check()
        finally:env.close()
    if endpoints:
        endname="world216-history-endpoints.csv" if warm_history else "world216-entry-endpoints.csv"
        with (REPORT/endname).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=endpoints[0]);writer.writeheader();writer.writerows(endpoints)
    prefix="world216-entry-state" if entry_comparison else "world216-closed-loop"
    if warm_history:prefix="world216-history"
    np.savez_compressed(REPORT/(prefix+"-poses.npz"),qpos=np.asarray(poses).reshape(len(arms),320,-1))
    path=REPORT/(prefix+".csv")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=traces[0]);w.writeheader();w.writerows(traces)
    for arm in arms:
        values=[r for r in traces if r["arm"]==arm]
        assert len(values)==320
        print(arm,[(i,round(values[i-1]["right_bw"],4),round(values[i-1]["left_bw"],4),round(values[i-1]["head_bw"],4)) for i in (20,240,300,320)],flush=True)


if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument("--compare-entry",action="store_true")
        parser.add_argument("--warm-history",action="store_true")
        args=parser.parse_args()
        main(args.compare_entry,args.warm_history)
